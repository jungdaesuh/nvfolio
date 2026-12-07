#define _GNU_SOURCE
#include "tier_arena.h"
#include "test_util.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Next-generation 10-workload adversarial benchmark suite (Wave 2, Roadmap §5.4).
 * Covers multi-thread poisoning, 4-stream DAXPY, relocated 3D AMR stencil,
 * FFT butterfly strides, Zipf B-tree, MoE+KV cache, scan+hotset pollution,
 * 8-phase dirty burst cliff, adversarial regime flip, and 16 GiB-capable graph.
 * Supports both R=1.0x incompressible and R~3.1x realistic compressible modes.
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

typedef enum {
    DATA_INCOMP = 0, /* R=1.0x high-entropy splitmix64 (L1.5 must bypass) */
    DATA_COMP3X = 1, /* R~3.1x realistic structured heap / PDE records */
} data_mode_t;

typedef enum {
    WL2_MT_POISON_MIXED = 0,
    WL2_ST_4STREAM_DAXPY = 1,
    WL2_RELOCATED_STENCIL_3D = 2,
    WL2_FFT_BUTTERFLY = 3,
    WL2_BTREE_ZIPF = 4,
    WL2_LLM_MOE_KV = 5,
    WL2_SCAN_PLUS_HOTSET = 6,
    WL2_DIRTY_BURST_CLIFF = 7,
    WL2_ADVERSARIAL_FLIP = 8,
    WL2_SCALE_LARGE_GRAPH = 9,
    WL2_COUNT = 10,
} wl2_t;

static const char *wl2_name(wl2_t w) {
    switch (w) {
    case WL2_MT_POISON_MIXED:      return "mt_poison_mixed_rw";
    case WL2_ST_4STREAM_DAXPY:     return "st_4stream_daxpy_rw";
    case WL2_RELOCATED_STENCIL_3D: return "relocated_stencil_3d_amr_rw";
    case WL2_FFT_BUTTERFLY:        return "fft_butterfly_twiddle_rw";
    case WL2_BTREE_ZIPF:           return "btree_zipf_hot_cold_rw";
    case WL2_LLM_MOE_KV:           return "llm_moe_kv_cache_mixed";
    case WL2_SCAN_PLUS_HOTSET:     return "scan_plus_hotset_pollution";
    case WL2_DIRTY_BURST_CLIFF:    return "dirty_burst_phase_cliff_rw";
    case WL2_ADVERSARIAL_FLIP:     return "adversarial_regime_flip";
    case WL2_SCALE_LARGE_GRAPH:    return "scale_16gib_large_graph";
    default:                       return "unknown";
    }
}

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

/* Populate arena with exact R=1.0x or R~3.1x payload before pass 1 / eviction. */
static void fill_page_data(uint64_t *pg, size_t wpp, uint64_t page_idx, data_mode_t dmode) {
    uint64_t rng = (page_idx + 1ULL) * 0x9e3779b97f4a7c15ULL ^ 0x12345678ULL;
    if (dmode == DATA_INCOMP) {
        for (size_t w = 0; w < wpp; w++) {
            pg[w] = splitmix64(&rng);
        }
    } else {
        size_t n_rec = wpp / 8u;
        for (size_t i = 0; i < n_rec; i++) {
            uint64_t *r = pg + i * 8u;
            r[0] = 0x00007f8a10000000ULL + ((page_idx & 0xffULL) << 16) + i * 64ULL;
            r[1] = r[0] + 64ULL;
            r[2] = (page_idx << 12) | i;
            r[3] = splitmix64(&rng) & 0xffffULL;
            r[4] = 0ULL;
            r[5] = page_idx & 63ULL;
            r[6] = (i % 7u == 0) ? splitmix64(&rng) : 0ULL;
            r[7] = 0x0000000100000004ULL;
        }
    }
}

/* Pre-built Zipf(alpha=1.1) CDF table for fast O(log K) sampling. */
typedef struct {
    double *cdf;
    uint64_t n;
} zipf_table_t;

static void zipf_init(zipf_table_t *z, uint64_t n, double alpha) {
    z->n = n;
    z->cdf = malloc(n * sizeof(double));
    if (!z->cdf) abort();
    double sum = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        sum += 1.0 / pow((double)(i + 1u), alpha);
        z->cdf[i] = sum;
    }
    for (uint64_t i = 0; i < n; i++) z->cdf[i] /= sum;
}

static uint64_t zipf_sample(const zipf_table_t *z, uint64_t *rng) {
    double u = (double)(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
    uint64_t lo = 0, hi = z->n - 1u;
    while (lo < hi) {
        uint64_t mid = lo + (hi - lo) / 2u;
        if (z->cdf[mid] < u) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

/* Multi-thread worker for WL2_MT_POISON_MIXED (8T: 4 strided R/W + 2 Markov + 2 random). */
typedef struct {
    uint64_t *base;
    uint64_t num_pages;
    size_t wpp;
    uint32_t tid_role; /* 0..3 strided R/W, 4..5 Markov RO, 6..7 uniform random RO */
    uint64_t ops;
    uint64_t pass_tag;
    uint32_t compute_iters;
    const uint64_t *markov_perm;
    uint64_t perm_len;
    pthread_barrier_t *bar;
    uint64_t checksum;
} mt_worker_t;

static void *mt_poison_worker(void *arg) {
    mt_worker_t *w = (mt_worker_t *)arg;
    pthread_barrier_wait(w->bar);
    uint64_t acc = 0;
    uint64_t region = w->num_pages / 8u;
    if (region < 16u) region = w->num_pages;
    uint64_t rbase = (w->tid_role * region) % w->num_pages;
    uint64_t rng = 0xfeedbeef0000ULL + (uint64_t)w->tid_role * 0x9e3779b9ULL + w->pass_tag * 777ULL;

    for (uint64_t i = 0; i < w->ops; i++) {
        uint64_t pg = 0;
        int do_w = 0;
        if (w->tid_role < 4u) {
            uint64_t stride = 1u + 2u * w->tid_role; /* strides 1, 3, 5, 7 */
            pg = (rbase + ((i * stride) % region)) % w->num_pages;
            do_w = 1;
        } else if (w->tid_role < 6u) {
            uint64_t idx = i % w->perm_len;
            pg = (rbase + (w->markov_perm[idx] % region)) % w->num_pages;
            do_w = 0;
        } else {
            /* Restrict random RO threads to the read-only upper half [4*region, num_pages)
             * so bench_memtier_v2 stays 100% data-race-free under TSan while still poisoning
             * shared predictor & DRAM eviction state across the whole arena. */
            uint64_t ro_base = (4u * region < w->num_pages) ? (4u * region) : 0u;
            uint64_t ro_span = w->num_pages - ro_base;
            pg = ro_base + (splitmix64(&rng) % ro_span);
            do_w = 0;
        }
        acc ^= touch_folio(w->base + pg * w->wpp, w->wpp, do_w, w->pass_tag, w->compute_iters);
    }
    w->checksum = acc;
    return NULL;
}

typedef struct {
    uint64_t *markov_perm;
    uint64_t perm_len;
    uint64_t *cliff_order;
    zipf_table_t zipf;
    int zipf_ready;
} wl2_plan_t;

static void wl2_plan_init(wl2_plan_t *pl, wl2_t wl, uint64_t num_pages) {
    memset(pl, 0, sizeof(*pl));
    if (wl == WL2_MT_POISON_MIXED || wl == WL2_ADVERSARIAL_FLIP || wl == WL2_SCALE_LARGE_GRAPH) {
        pl->perm_len = (wl == WL2_MT_POISON_MIXED) ? (num_pages / 8u ? num_pages / 8u : num_pages) : num_pages;
        pl->markov_perm = malloc(pl->perm_len * sizeof(uint64_t));
        if (!pl->markov_perm) abort();
        for (uint64_t i = 0; i < pl->perm_len; i++) pl->markov_perm[i] = i;
        uint64_t rng = 0xabcdef1234567890ULL;
        for (uint64_t i = pl->perm_len - 1u; i > 0; i--) {
            uint64_t j = splitmix64(&rng) % (i + 1u);
            uint64_t t = pl->markov_perm[i];
            pl->markov_perm[i] = pl->markov_perm[j];
            pl->markov_perm[j] = t;
        }
    }
    if (wl == WL2_DIRTY_BURST_CLIFF) {
        pl->cliff_order = malloc(num_pages * sizeof(uint64_t));
        if (!pl->cliff_order) abort();
        uint64_t phases = 8u;
        uint64_t psize = num_pages / phases;
        if (psize == 0) { phases = 1u; psize = num_pages; }
        uint64_t rng = 0x7777111122223333ULL;
        uint64_t idx = 0;
        for (uint64_t ph = 0; ph < phases; ph++) {
            uint64_t base = ph * psize;
            uint64_t cnt = (ph + 1u == phases) ? (num_pages - base) : psize;
            for (uint64_t i = 0; i < cnt; i++) pl->cliff_order[idx + i] = base + i;
            for (uint64_t i = cnt - 1u; i > 0; i--) {
                uint64_t j = splitmix64(&rng) % (i + 1u);
                uint64_t t = pl->cliff_order[idx + i];
                pl->cliff_order[idx + i] = pl->cliff_order[idx + j];
                pl->cliff_order[idx + j] = t;
            }
            idx += cnt;
        }
    }
    if (wl == WL2_BTREE_ZIPF) {
        uint64_t leaves = num_pages > 64u ? num_pages - 32u : num_pages;
        zipf_init(&pl->zipf, leaves, 1.1);
        pl->zipf_ready = 1;
    }
}

static void wl2_plan_free(wl2_plan_t *pl) {
    free(pl->markov_perm);
    free(pl->cliff_order);
    if (pl->zipf_ready) free(pl->zipf.cdf);
}

/* Execute one full pass of workload wl; returns total folio touches executed. */
static uint64_t run_wl2_pass(wl2_t wl,
                             const wl2_plan_t *pl,
                             uint64_t *base,
                             uint64_t num_pages,
                             size_t wpp,
                             uint64_t pass_tag,
                             uint32_t compute_iters,
                             uint64_t *out_checksum) {
    uint64_t acc = 0;
    uint64_t touches = 0;
    uint64_t rng = 0x55aa33cc11eeULL + pass_tag * 0x9e3779b97f4a7c15ULL;

    switch (wl) {
    case WL2_MT_POISON_MIXED: {
        pthread_t th[8];
        mt_worker_t wa[8];
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, 8u);
        uint64_t ops_per_th = num_pages / 8u;
        if (ops_per_th < 64u) ops_per_th = 64u;
        for (uint32_t t = 0; t < 8u; t++) {
            wa[t] = (mt_worker_t){
                .base = base, .num_pages = num_pages, .wpp = wpp,
                .tid_role = t, .ops = ops_per_th, .pass_tag = pass_tag,
                .compute_iters = compute_iters,
                .markov_perm = pl->markov_perm, .perm_len = pl->perm_len,
                .bar = &bar, .checksum = 0,
            };
            pthread_create(&th[t], NULL, mt_poison_worker, &wa[t]);
        }
        for (uint32_t t = 0; t < 8u; t++) {
            pthread_join(th[t], NULL);
            acc ^= wa[t].checksum;
            touches += wa[t].ops;
        }
        pthread_barrier_destroy(&bar);
        break;
    }

    case WL2_ST_4STREAM_DAXPY: {
        uint64_t q = num_pages / 4u;
        for (uint64_t i = 0; i < q; i++) {
            acc ^= touch_folio(base + (0u * q + i) * wpp, wpp, 0, pass_tag, compute_iters);
            acc ^= touch_folio(base + (1u * q + i) * wpp, wpp, 0, pass_tag, compute_iters);
            acc ^= touch_folio(base + (2u * q + i) * wpp, wpp, 0, pass_tag, compute_iters);
            acc ^= touch_folio(base + (3u * q + i) * wpp, wpp, 1, pass_tag, compute_iters);
            touches += 4u;
        }
        break;
    }

    case WL2_RELOCATED_STENCIL_3D: {
        /* 4 shifted AMR blocks of size Q = num_pages/4 covering 100% of the arena;
         * every block sweeps all Q centers with a 3D 4-point stencil (4*num_pages touches). */
        uint64_t q = num_pages / 4u;
        uint64_t nx = 8u, ny = 8u;
        uint64_t stride_y = nx, stride_z = nx * ny;
        for (uint64_t blk = 0; blk < 4u; blk++) {
            uint64_t b0 = blk * q;
            for (uint64_t i = 0; i < q; i++) {
                uint64_t p0 = b0 + i;
                uint64_t p1 = b0 + ((i + 1u) % q);
                uint64_t p2 = b0 + ((i + stride_y) % q);
                uint64_t p3 = b0 + ((i + stride_z) % q);
                acc ^= touch_folio(base + p0 * wpp, wpp, 1, pass_tag, compute_iters);
                acc ^= touch_folio(base + p1 * wpp, wpp, 0, pass_tag, 0);
                acc ^= touch_folio(base + p2 * wpp, wpp, 0, pass_tag, 0);
                acc ^= touch_folio(base + p3 * wpp, wpp, 0, pass_tag, 0);
                touches += 4u;
            }
        }
        break;
    }

    case WL2_FFT_BUTTERFLY: {
        /* Changing power-of-2 strides across stages, bounded to ~num_pages total touches. */
        uint64_t half = num_pages / 2u;
        uint64_t stages = 0;
        for (uint64_t s = 1u; s <= half && stages < 8u; s <<= 1, stages++) {
            uint64_t per_stage = num_pages / 8u;
            if (per_stage == 0) per_stage = 1u;
            for (uint64_t k = 0; k < per_stage; k++) {
                uint64_t a = (k * 2u * s) % num_pages;
                uint64_t b = (a + s) % num_pages;
                acc ^= touch_folio(base + a * wpp, wpp, 1, pass_tag, compute_iters);
                acc ^= touch_folio(base + b * wpp, wpp, 1, pass_tag, compute_iters);
                touches += 2u;
            }
        }
        break;
    }

    case WL2_BTREE_ZIPF: {
        /* 32 hot internal nodes (0..31) + Zipf(1.1) leaves (32..num_pages-1). */
        uint64_t queries = num_pages / 3u;
        if (queries < 64u) queries = 64u;
        for (uint64_t q = 0; q < queries; q++) {
            uint64_t leaf_off = zipf_sample(&pl->zipf, &rng);
            uint64_t root = 0u;
            uint64_t mid = 1u + (leaf_off % 31u);
            uint64_t leaf = (num_pages > 64u) ? (32u + leaf_off) : (leaf_off % num_pages);
            acc ^= touch_folio(base + root * wpp, wpp, 0, pass_tag, 0);
            acc ^= touch_folio(base + mid * wpp, wpp, 0, pass_tag, 0);
            acc ^= touch_folio(base + leaf * wpp, wpp, (q & 3u) == 0, pass_tag, compute_iters);
            touches += 3u;
        }
        break;
    }

    case WL2_LLM_MOE_KV: {
        /* Lower half: sequential KV-cache R/W; Upper half: 16 MoE expert clusters (Top-2 per token). */
        uint64_t half = num_pages / 2u;
        uint64_t expert_sz = half / 16u;
        if (expert_sz < 4u) expert_sz = 4u;
        for (uint64_t tok = 0; tok < half; tok++) {
            acc ^= touch_folio(base + tok * wpp, wpp, 1, pass_tag, compute_iters);
            touches++;
            if ((tok & 7u) == 0) {
                uint64_t e1 = (tok / 8u) % 16u;
                uint64_t e2 = (e1 + 5u) % 16u;
                uint64_t p1 = half + (e1 * expert_sz + (tok % expert_sz)) % half;
                uint64_t p2 = half + (e2 * expert_sz + (tok % expert_sz)) % half;
                acc ^= touch_folio(base + p1 * wpp, wpp, 0, pass_tag, compute_iters);
                acc ^= touch_folio(base + p2 * wpp, wpp, 0, pass_tag, compute_iters);
                touches += 2u;
            }
        }
        break;
    }

    case WL2_SCAN_PLUS_HOTSET: {
        /* 15% hot random working set interleaved 1:1 with a 100% cold sequential scan. */
        uint64_t hot_cnt = (num_pages * 15u) / 100u;
        if (hot_cnt < 16u) hot_cnt = 16u;
        uint64_t cold_cnt = num_pages - hot_cnt;
        for (uint64_t i = 0; i < cold_cnt; i++) {
            uint64_t hot_pg = splitmix64(&rng) % hot_cnt;
            uint64_t cold_pg = hot_cnt + i;
            acc ^= touch_folio(base + hot_pg * wpp, wpp, 0, pass_tag, compute_iters);
            acc ^= touch_folio(base + cold_pg * wpp, wpp, 0, pass_tag, compute_iters);
            touches += 2u;
        }
        break;
    }

    case WL2_DIRTY_BURST_CLIFF: {
        for (uint64_t i = 0; i < num_pages; i++) {
            uint64_t pg = pl->cliff_order[i];
            acc ^= touch_folio(base + pg * wpp, wpp, 1, pass_tag, compute_iters);
            touches++;
        }
        break;
    }

    case WL2_ADVERSARIAL_FLIP: {
        /* Alternates 256-folio regimes: sequential -> uniform random -> Markov. */
        const uint64_t seg = 256u;
        uint64_t pos = 0;
        for (uint64_t blk = 0; pos < num_pages; blk++) {
            uint64_t cnt = (num_pages - pos < seg) ? (num_pages - pos) : seg;
            uint64_t mode = blk % 3u;
            for (uint64_t i = 0; i < cnt; i++) {
                uint64_t pg = 0;
                if (mode == 0u) pg = (pos + i) % num_pages;
                else if (mode == 1u) pg = splitmix64(&rng) % num_pages;
                else pg = pl->markov_perm[(pos + i) % pl->perm_len];
                acc ^= touch_folio(base + pg * wpp, wpp, 0, pass_tag, compute_iters);
                touches++;
            }
            pos += cnt;
        }
        break;
    }

    case WL2_SCALE_LARGE_GRAPH: {
        for (uint64_t i = 0; i < num_pages; i++) {
            uint64_t pg = pl->markov_perm[i];
            acc ^= touch_folio(base + pg * wpp, wpp, 0, pass_tag, compute_iters);
            touches++;
        }
        break;
    }

    default:
        break;
    }

    if (out_checksum) *out_checksum = acc;
    return touches;
}

static double run_all_dram(wl2_t wl,
                           const wl2_plan_t *pl,
                           uint64_t num_pages,
                           size_t page_size,
                           data_mode_t dmode,
                           uint32_t compute_iters,
                           uint64_t *out_touches,
                           uint64_t *out_checksum) {
    size_t total_bytes = (size_t)num_pages * page_size;
    size_t wpp = page_size / sizeof(uint64_t);
    uint64_t *mem = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (mem == MAP_FAILED) abort();
    for (uint64_t p = 0; p < num_pages; p++) fill_page_data(mem + p * wpp, wpp, p, dmode);

    uint64_t cs = 0;
    (void)run_wl2_pass(wl, pl, mem, num_pages, wpp, 1, 0, &cs);
    double t0 = now_sec();
    uint64_t touches = run_wl2_pass(wl, pl, mem, num_pages, wpp, 2, compute_iters, &cs);
    double dt = now_sec() - t0;
    munmap(mem, total_bytes);
    if (out_touches) *out_touches = touches;
    if (out_checksum) *out_checksum = cs;
    return dt;
}

typedef struct {
    tier_engine_mode_t engine_mode;
    uint32_t num_shards;
    uint32_t l15_budget_pct;
    uint32_t stripe_files;
    uint32_t prefetch_depth;
} bench_w2_opts_t;

static void run_tiered(const char *dir,
                       wl2_t wl,
                       const wl2_plan_t *pl,
                       pred_policy_t pol,
                       const char *pol_name,
                       uint64_t num_pages,
                       size_t page_size,
                       uint64_t budget_pages,
                       data_mode_t dmode,
                       uint32_t compute_iters,
                       double dram_sec,
                       uint64_t dram_checksum,
                       const bench_w2_opts_t *opts) {
    char path[512];
    snprintf(path, sizeof(path), "%s/bench_v2_%s_%s_%s.bin",
             dir, wl2_name(wl), dmode == DATA_INCOMP ? "r1x" : "r3x", pol_name);

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget_pages,
        .policy = pol,
        .max_prefetch_depth = opts->prefetch_depth,
        .io_queue_depth = 128,
        .init_pattern_seed = 0x123456ULL,
        .materialize_pattern = 0,
        .unlink_on_close = 1,
        .engine_mode = opts->engine_mode,
        .num_shards = opts->num_shards,
        .l15_budget_pct = opts->l15_budget_pct,
        .backing_path2 = NULL,
        .stripe_files = opts->stripe_files,
    };
    tier_arena_t *arena = NULL;
    int rc = tier_arena_create(&cfg, &arena);
    if (rc != 0) {
        int err = rc < 0 ? -rc : rc;
        fprintf(stderr, "tier_arena_create failed (%s/%s): %s (%d)",
                wl2_name(wl), pol_name, strerror(err), rc);
        if (err == EPERM || err == EACCES) {
            fprintf(stderr, " (check vm.unprivileged_userfaultfd=1 or CAP_SYS_PTRACE)");
        }
        fprintf(stderr, "\n");
        exit(1);
    }

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);

    /* Materialize exact R=1.0x or R~3.1x pages into arena and flush cold to NVMe. */
    for (uint64_t p = 0; p < num_pages; p++) {
        fill_page_data(base + p * wpp, wpp, p, dmode);
    }
    if (tier_arena_evict_all(arena) != 0) {
        fprintf(stderr, "initial evict_all failed\n");
        exit(1);
    }

    /* Pass 1: warm-up / online predictor training (fast, compute_iters=0). */
    uint64_t cs = 0;
    (void)run_wl2_pass(wl, pl, base, num_pages, wpp, 1, 0, &cs);

    if (tier_arena_evict_all(arena) != 0) {
        fprintf(stderr, "pre-pass2 evict_all failed\n");
        exit(1);
    }
    tier_arena_reset_stats(arena);

    /* Pass 2: timed steady-state pass from cold NVMe. */
    double t0 = now_sec();
    uint64_t touches = run_wl2_pass(wl, pl, base, num_pages, wpp, 2, compute_iters, &cs);
    double dt = now_sec() - t0;
    volatile uint64_t sink = cs;
    (void)sink;

    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    uint64_t total_dram_used = st.peak_resident_pages * page_size + st.l15_dram_bytes;
    uint64_t total_dram_cap = budget_pages * page_size;
    if (st.io_errors != 0 || total_dram_used > total_dram_cap || cs != dram_checksum) {
        fprintf(stderr, "BENCH_V2 INVARIANT FAILED (%s/%s): io_errors=%" PRIu64 " peak_l1=%" PRIu64
                " l15_bytes=%" PRIu64 " cap_bytes=%" PRIu64 " cs=0x%016" PRIx64 " expect=0x%016" PRIx64 "\n",
                wl2_name(wl), pol_name, st.io_errors, st.peak_resident_pages, st.l15_dram_bytes,
                total_dram_cap, cs, dram_checksum);
        tier_arena_destroy(arena);
        exit(1);
    }

    double gib = ((double)touches * (double)page_size) / (1024.0 * 1024.0 * 1024.0);
    double bw = gib / dt;
    double pct_dram = (dram_sec / dt) * 100.0;
    printf("%-28s | %-4s | %-10s | %7.1f ms | %5.2f GiB/s | %5.1f%% DRAM | dem=%5" PRIu64
           " sent=%4" PRIu64 " wp=%4" PRIu64 " rd=%5" PRIu64 " wr=%5" PRIu64
           " l15h=%5" PRIu64 " crd=%4" PRIu64 " cmv=%4" PRIu64 " spw=%4" PRIu64 " sh=%u\n",
           wl2_name(wl), dmode == DATA_INCOMP ? "R1x" : "R3x", pol_name,
           dt * 1e3, bw, pct_dram,
           st.demand_missing_faults, st.sentinel_hits, st.wp_faults,
           st.ssd_reads, st.ssd_writes, st.l15_hits, st.coalesced_reads,
           st.coalesced_moves, st.sparse_subpage_writes, st.active_shards);
    fflush(stdout);

    tier_arena_destroy(arena);
}

static int is_forbidden_prefix(const char *p) {
    return strcmp(p, "/tmp") == 0 || strncmp(p, "/tmp/", 5) == 0;
}

/* Resolve dir (or its nearest existing ancestor) via realpath so relative/symlink paths cannot bypass. */
static int check_safe_backing_dir(const char *dir) {
    if (!dir || dir[0] == '\0' || is_forbidden_prefix(dir)) return 0;
    char probe[PATH_MAX];
    char resolved[PATH_MAX];
    if (strlen(dir) >= sizeof(probe)) return 0;
    strcpy(probe, dir);
    for (;;) {
        if (realpath(probe, resolved) != NULL) {
            return !is_forbidden_prefix(resolved);
        }
        char *slash = strrchr(probe, '/');
        if (!slash) {
            /* Relative path with non-existent leaf: resolve "." */
            if (realpath(".", resolved) != NULL) return !is_forbidden_prefix(resolved);
            return 0;
        }
        if (slash == probe) {
            probe[1] = '\0';
            if (realpath(probe, resolved) != NULL) return !is_forbidden_prefix(resolved);
            return 0;
        }
        *slash = '\0';
    }
}

static int parse_u64_flag(const char *flag, const char *val, uint64_t min_v, uint64_t max_v, uint64_t *out) {
    if (!val || val[0] == '\0' || !isdigit((unsigned char)val[0])) {
        fprintf(stderr, "ERROR: invalid value '%s' for %s (expected unsigned integer in %" PRIu64 "..%" PRIu64 ")\n",
                val ? val : "(null)", flag, min_v, max_v);
        return -1;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(val, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || v < min_v || v > max_v) {
        fprintf(stderr, "ERROR: %s '%s' out of range [%" PRIu64 "..%" PRIu64 "]\n",
                flag, val, min_v, max_v);
        return -1;
    }
    *out = (uint64_t)v;
    return 0;
}

static int is_valid_workload_filter(const char *wl_filter) {
    if (strcmp(wl_filter, "all") == 0) return 1;
    for (int wi = 0; wi < WL2_COUNT; wi++) {
        if (strcmp(wl_filter, wl2_name((wl2_t)wi)) == 0) return 1;
    }
    return 0;
}

static int is_valid_policy_filter(const char *pol_filter) {
    return strcmp(pol_filter, "all") == 0 ||
           strcmp(pol_filter, "none") == 0 ||
           strcmp(pol_filter, "reactive") == 0 ||
           strcmp(pol_filter, "readahead") == 0 ||
           strcmp(pol_filter, "predictive") == 0;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--dir PATH] [--arena-mib N] [--dram-pct P] [--iters N]\n"
            "          [--data-mode incomp|comp3x|both] [--workload all|NAME] [--policy all|none|reactive|readahead|predictive]\n"
            "          [--engine auto|copy|move] [--shards 0..%u] [--l15-pct 0..75] [--stripes 1|2] [--depth 0..64]\n",
            prog, TIER_ARENA_MAX_SHARDS);
}

int main(int argc, char **argv) {
    char default_dir[384];
    const char *dir = nvfolio_default_cache_dir(default_dir, sizeof(default_dir));
    uint64_t arena_mib = 256;
    uint64_t dram_pct = 25;
    uint32_t compute_iters = 0;
    int run_incomp = 1, run_comp3x = 0;
    const char *wl_filter = "all";
    const char *pol_filter = "all";
    bench_w2_opts_t opts = {
        .engine_mode = TIER_ENGINE_AUTO,
        .num_shards = 0,
        .l15_budget_pct = 0,
        .stripe_files = 1,
        .prefetch_depth = 64,
    };

    for (int i = 1; i < argc; i++) {
        uint64_t tmp = 0;
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            dir = argv[++i];
        } else if (strcmp(argv[i], "--arena-mib") == 0 && i + 1 < argc) {
            if (parse_u64_flag("--arena-mib", argv[++i], 16, 16384, &arena_mib) != 0) return 2;
        } else if (strcmp(argv[i], "--dram-pct") == 0 && i + 1 < argc) {
            if (parse_u64_flag("--dram-pct", argv[++i], 1, 99, &dram_pct) != 0) return 2;
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            if (parse_u64_flag("--iters", argv[++i], 0, UINT32_MAX, &tmp) != 0) return 2;
            compute_iters = (uint32_t)tmp;
        } else if (strcmp(argv[i], "--workload") == 0 && i + 1 < argc) {
            wl_filter = argv[++i];
        } else if (strcmp(argv[i], "--policy") == 0 && i + 1 < argc) {
            pol_filter = argv[++i];
            if (strcmp(pol_filter, "reactive") == 0) pol_filter = "none";
        } else if (strcmp(argv[i], "--shards") == 0 && i + 1 < argc) {
            if (parse_u64_flag("--shards", argv[++i], 0, TIER_ARENA_MAX_SHARDS, &tmp) != 0) return 2;
            opts.num_shards = (uint32_t)tmp;
        } else if (strcmp(argv[i], "--l15-pct") == 0 && i + 1 < argc) {
            if (parse_u64_flag("--l15-pct", argv[++i], 0, 75, &tmp) != 0) return 2;
            opts.l15_budget_pct = (uint32_t)tmp;
        } else if (strcmp(argv[i], "--stripes") == 0 && i + 1 < argc) {
            if (parse_u64_flag("--stripes", argv[++i], 1, 2, &tmp) != 0) return 2;
            opts.stripe_files = (uint32_t)tmp;
        } else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) {
            if (parse_u64_flag("--depth", argv[++i], 0, 64, &tmp) != 0) return 2;
            opts.prefetch_depth = (uint32_t)tmp;
        } else if (strcmp(argv[i], "--engine") == 0 && i + 1 < argc) {
            const char *e = argv[++i];
            if (strcmp(e, "auto") == 0) opts.engine_mode = TIER_ENGINE_AUTO;
            else if (strcmp(e, "copy") == 0) opts.engine_mode = TIER_ENGINE_COPY;
            else if (strcmp(e, "move") == 0) opts.engine_mode = TIER_ENGINE_MOVE;
            else { usage(argv[0]); return 2; }
        } else if (strcmp(argv[i], "--data-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "incomp") == 0) { run_incomp = 1; run_comp3x = 0; }
            else if (strcmp(m, "comp3x") == 0) { run_incomp = 0; run_comp3x = 1; }
            else if (strcmp(m, "both") == 0) { run_incomp = 1; run_comp3x = 1; }
            else { usage(argv[0]); return 2; }
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (!is_valid_workload_filter(wl_filter)) {
        fprintf(stderr, "ERROR: unknown --workload '%s' (valid: all", wl_filter);
        for (int wi = 0; wi < WL2_COUNT; wi++) fprintf(stderr, ", %s", wl2_name((wl2_t)wi));
        fprintf(stderr, ")\n");
        return 2;
    }
    if (!is_valid_policy_filter(pol_filter)) {
        fprintf(stderr, "ERROR: unknown --policy '%s' (valid: all, none, reactive, readahead, predictive)\n", pol_filter);
        return 2;
    }

    /* Safety guard: forbid writing backing files on /tmp (tmpfs rejects O_DIRECT),
     * including relative paths and symlinks resolved via realpath(). */
    if (!check_safe_backing_dir(dir)) {
        fprintf(stderr, "ERROR: refusing unsafe backing dir '%s' (tmpfs /tmp rejects O_DIRECT; use --dir $HOME/.cache/nvfolio)\n", dir);
        return 2;
    }
    if (arena_mib < 16 || arena_mib > 16384 || dram_pct == 0 || dram_pct >= 100) {
        fprintf(stderr, "ERROR: invalid arena_mib=%" PRIu64 " or dram_pct=%" PRIu64 "\n", arena_mib, dram_pct);
        return 2;
    }
    if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
        perror("mkdir backing dir");
        return 1;
    }

    const size_t page_size = 65536;
    const uint64_t num_pages = (arena_mib * 1024ULL * 1024ULL) / page_size;
    const uint64_t budget_pages = (num_pages * dram_pct) / 100ULL;

    printf("=== memtier v2 Brutal 10-Workload Benchmark Suite ===\n");
    printf("Dir: %s | Arena: %" PRIu64 " MiB (%" PRIu64 " x 64 KiB) | DRAM: %" PRIu64 "%% (%" PRIu64 " MiB) | iters=%u | eng=%d sh=%u l15=%u%% st=%u d=%u\n\n",
           dir, arena_mib, num_pages, dram_pct, (budget_pages * page_size) / (1024 * 1024),
           compute_iters, (int)opts.engine_mode, opts.num_shards, opts.l15_budget_pct, opts.stripe_files, opts.prefetch_depth);

    data_mode_t dmodes[2] = {DATA_INCOMP, DATA_COMP3X};
    int denabled[2] = {run_incomp, run_comp3x};
    uint64_t workloads_run = 0;
    uint64_t tiered_cases_run = 0;

    for (int dm = 0; dm < 2; dm++) {
        if (!denabled[dm]) continue;
        for (int wi = 0; wi < WL2_COUNT; wi++) {
            wl2_t wl = (wl2_t)wi;
            if (strcmp(wl_filter, "all") != 0 && strcmp(wl_filter, wl2_name(wl)) != 0) continue;
            workloads_run++;

            wl2_plan_t pl;
            wl2_plan_init(&pl, wl, num_pages);

            uint64_t touches = 0;
            uint64_t dram_cs = 0;
            double dram_sec = run_all_dram(wl, &pl, num_pages, page_size, dmodes[dm], compute_iters, &touches, &dram_cs);
            double gib = ((double)touches * (double)page_size) / (1024.0 * 1024.0 * 1024.0);
            printf("%-28s | %-4s | %-10s | %7.1f ms | %5.2f GiB/s | 100.0%% DRAM (baseline, %" PRIu64 " touches)\n",
                   wl2_name(wl), dmodes[dm] == DATA_INCOMP ? "R1x" : "R3x",
                   "all_dram", dram_sec * 1e3, gib / dram_sec, touches);

            if (strcmp(pol_filter, "all") == 0 || strcmp(pol_filter, "none") == 0) {
                run_tiered(dir, wl, &pl, PRED_POLICY_NONE, "reactive", num_pages, page_size, budget_pages, dmodes[dm], compute_iters, dram_sec, dram_cs, &opts);
                tiered_cases_run++;
            }
            if (strcmp(pol_filter, "all") == 0 || strcmp(pol_filter, "readahead") == 0) {
                run_tiered(dir, wl, &pl, PRED_POLICY_READAHEAD, "readahead", num_pages, page_size, budget_pages, dmodes[dm], compute_iters, dram_sec, dram_cs, &opts);
                tiered_cases_run++;
            }
            if (strcmp(pol_filter, "all") == 0 || strcmp(pol_filter, "predictive") == 0) {
                run_tiered(dir, wl, &pl, PRED_POLICY_PREDICTIVE, "predictive", num_pages, page_size, budget_pages, dmodes[dm], compute_iters, dram_sec, dram_cs, &opts);
                tiered_cases_run++;
            }
            printf("---------------------------------------------------------------------------------------------------------------------------------------------------\n");

            wl2_plan_free(&pl);
        }
    }
    if (workloads_run == 0 || tiered_cases_run == 0) {
        fprintf(stderr, "ERROR: matched %" PRIu64 " workloads and %" PRIu64 " tiered policies (expected >=1 each)\n",
                workloads_run, tiered_cases_run);
        return 2;
    }
    return 0;
}
