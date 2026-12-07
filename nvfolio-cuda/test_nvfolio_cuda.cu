#include "nvfolio_cuda.h"

#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHECK_CUDA(expr)                                                               \
    do {                                                                               \
        cudaError_t _ce = (expr);                                                      \
        if (_ce != cudaSuccess) {                                                      \
            fprintf(stderr, "CUDA FAIL at %s:%d: %s -> %s\n", __FILE__, __LINE__,      \
                    #expr, cudaGetErrorString(_ce));                                   \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

#define CHECK_COND(cond, fmt, ...)                                                     \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "ASSERT FAIL at %s:%d: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                                    \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const char *backend_name(nvfolio_cuda_backend_t b) {
    switch (b) {
    case NVFOLIO_CUDA_BACKEND_PINNED_URING:  return "PINNED_URING";
    case NVFOLIO_CUDA_BACKEND_CUFILE:        return "CUFILE_GDS";
    case NVFOLIO_CUDA_BACKEND_CUFILE_COMPAT: return "CUFILE_COMPAT";
    default:                                 return "UNKNOWN";
    }
}

static const char *resolve_test_dir(int argc, char **argv) {
    if (argc > 1 && argv[1] && argv[1][0] != '\0') return argv[1];
    const char *env = getenv("NVFOLIO_CUDA_TEST_DIR");
    if (env && env[0] != '\0') return env;
    env = getenv("NVFOLIO_CACHE_DIR");
    if (env && env[0] != '\0') return env;
    env = getenv("XDG_CACHE_HOME");
    if (env && env[0] != '\0') return env;
    return "/var/tmp";
}

static void make_test_path(char *buf, size_t len, const char *dir, const char *tag) {
    snprintf(buf, len, "%s/nvfolio_cuda_test_%ld_%s.bin", dir, (long)getpid(), tag);
}

/* ---------- GPU Kernels ---------- */

__host__ __device__ __forceinline__ uint64_t expected_word(uint64_t page_idx,
                                                           uint64_t word_idx,
                                                           uint64_t gen) {
    uint64_t x = (page_idx + 1ULL) * 0x9e3779b97f4a7c15ULL;
    x ^= (word_idx + 0x517cc1b727220a95ULL) * 0xbf58476d1ce4e5b9ULL;
    x ^= (gen + 0x94d049bb133111ebULL) * 0x94d049bb133111ebULL;
    x ^= (x >> 31);
    return x;
}

__global__ void fill_folios_kernel(uint64_t *base,
                                   uint64_t num_folios,
                                   uint64_t words_per_folio,
                                   uint64_t base_page_idx,
                                   uint64_t gen) {
    uint64_t total_words = num_folios * words_per_folio;
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = idx; i < total_words; i += stride) {
        uint64_t f = i / words_per_folio;
        uint64_t w = i % words_per_folio;
        base[i] = expected_word(base_page_idx + f, w, gen);
    }
}

__global__ void verify_folios_kernel(const uint64_t *base,
                                     uint64_t num_folios,
                                     uint64_t words_per_folio,
                                     uint64_t base_page_idx,
                                     uint64_t expected_gen,
                                     unsigned long long *out_mismatches) {
    __shared__ unsigned long long s_err[256];
    unsigned int tid = threadIdx.x;
    unsigned long long local_err = 0ULL;

    uint64_t total_words = num_folios * words_per_folio;
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)tid;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;

    for (uint64_t i = idx; i < total_words; i += stride) {
        uint64_t f = i / words_per_folio;
        uint64_t w = i % words_per_folio;
        uint64_t want = expected_word(base_page_idx + f, w, expected_gen);
        if (base[i] != want) local_err++;
    }

    s_err[tid] = local_err;
    for (unsigned int s = blockDim.x / 2u; s > 0u; s >>= 1u) {
        __syncthreads();
        if (tid < s) s_err[tid] += s_err[tid + s];
    }
    if (tid == 0u && s_err[0] > 0ULL) {
        atomicAdd(out_mismatches, s_err[0]);
    }
}

static void launch_fill(uint64_t *dev_base,
                        uint64_t num_folios,
                        size_t page_size,
                        uint64_t base_page_idx,
                        uint64_t gen,
                        cudaStream_t stream) {
    uint64_t wpp = page_size / sizeof(uint64_t);
    uint64_t total = num_folios * wpp;
    unsigned int threads = 256u;
    unsigned int blocks = (unsigned int)((total + threads - 1u) / threads);
    if (blocks > 1024u) blocks = 1024u;
    fill_folios_kernel<<<blocks, threads, 0, stream>>>(dev_base, num_folios, wpp, base_page_idx, gen);
    CHECK_CUDA(cudaGetLastError());
}

static void launch_verify(const uint64_t *dev_base,
                          uint64_t num_folios,
                          size_t page_size,
                          uint64_t base_page_idx,
                          uint64_t expected_gen,
                          unsigned long long *dev_errs,
                          cudaStream_t stream) {
    uint64_t wpp = page_size / sizeof(uint64_t);
    uint64_t total = num_folios * wpp;
    unsigned int threads = 256u;
    unsigned int blocks = (unsigned int)((total + threads - 1u) / threads);
    if (blocks > 1024u) blocks = 1024u;
    verify_folios_kernel<<<blocks, threads, 0, stream>>>(
        dev_base, num_folios, wpp, base_page_idx, expected_gen, dev_errs);
    CHECK_CUDA(cudaGetLastError());
}

/* ---------- Test 1: Validation & Boundary Checks ---------- */

static void test_1_validation(const char *test_dir) {
    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t1_val");

    nvfolio_cuda_t *ctx = NULL;
    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));

    /* NULL arguments */
    CHECK_COND(nvfolio_cuda_create(NULL, &ctx) == -EINVAL, "NULL cfg must fail");
    CHECK_COND(nvfolio_cuda_create(&cfg, NULL) == -EINVAL, "NULL out must fail");
    CHECK_COND(nvfolio_cuda_get_stats(NULL, NULL) == -EINVAL, "NULL stats args must fail");
    nvfolio_cuda_destroy(NULL); /* safe no-op */

    /* Missing path & zero pages */
    cfg.num_pages = 8;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == -EINVAL, "missing path must fail");

    cfg.backing_path = path;
    cfg.num_pages = 0;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == -EINVAL, "num_pages=0 must fail");

    /* Unaligned / too-small page_size */
    cfg.num_pages = 8;
    cfg.page_size = 2048;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == -EINVAL, "page_size < 4096 must fail");
    cfg.page_size = 5000;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == -EINVAL, "unaligned page_size must fail");

    /* Overflow num_pages * page_size */
    cfg.page_size = 65536;
    cfg.num_pages = (UINT64_MAX / 65536ULL) + 10ULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == -EOVERFLOW, "num_pages overflow must fail");

    /* Invalid device_id and prefer_cufile */
    cfg.num_pages = 8;
    cfg.device_id = 9999;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == -EINVAL, "bad device_id must fail");
    cfg.device_id = 0;
    cfg.prefer_cufile = 99;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == -EINVAL, "bad prefer_cufile must fail");

    /* Valid small pooled context to test runtime boundaries */
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = 8;
    cfg.page_size = 65536;
    cfg.vram_pool_pages = 4;
    cfg.unlink_on_close = 1;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "valid create failed");

    void *dummy_dev = NULL;
    CHECK_CUDA(cudaMalloc(&dummy_dev, 65536));
    nvfolio_cuda_xfer_t bad_xfer = {8, dummy_dev};
    nvfolio_cuda_xfer_t null_ptr_xfer = {0, NULL};
    nvfolio_cuda_batch_t *batch = NULL;

    CHECK_COND(nvfolio_cuda_submit_load(ctx, &bad_xfer, 1, 0, &batch) == -EINVAL,
               "page_idx >= num_pages load must fail");
    CHECK_COND(nvfolio_cuda_submit_store(ctx, &bad_xfer, 1, &batch) == -EINVAL,
               "page_idx >= num_pages store must fail");
    CHECK_COND(nvfolio_cuda_submit_load(ctx, &null_ptr_xfer, 1, 0, &batch) == -EINVAL,
               "NULL dev_ptr must fail");
    CHECK_COND(nvfolio_cuda_submit_load(ctx, &bad_xfer, 0, 0, &batch) == -EINVAL,
               "count=0 load must fail");
    CHECK_COND(nvfolio_cuda_submit_store(ctx, &bad_xfer, 0, &batch) == -EINVAL,
               "count=0 store must fail");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, NULL) == -EINVAL, "wait NULL batch must fail");
    CHECK_COND(nvfolio_cuda_poll_batch(ctx, NULL) == -EINVAL, "poll NULL batch must fail");
    CHECK_COND(nvfolio_cuda_stream_wait_batch(ctx, NULL, (cudaStream_t)0) == -EINVAL,
               "stream_wait NULL batch must fail");
    nvfolio_cuda_release_batch(ctx, NULL); /* safe no-op */

    /* Pin all 4 pool slots and verify 5th acquire returns -ENOSPC */
    void *pinned_ptrs[4] = {NULL, NULL, NULL, NULL};
    for (uint64_t p = 0; p < 4; p++) {
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &pinned_ptrs[p]) == 0 && pinned_ptrs[p],
                   "acquire page %" PRIu64 " failed", p);
    }
    void *overflow_ptr = NULL;
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 4, 0, &overflow_ptr) == -ENOSPC && overflow_ptr == NULL,
               "all-slots-pinned must return -ENOSPC");

    /* Release + double-release validation */
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "first release failed");
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == -EINVAL, "double release must return -EINVAL");
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 7) == -ENOENT, "release absent page must fail");
    CHECK_COND(nvfolio_cuda_pool_mark_dirty(ctx, 0) == -EINVAL, "mark_dirty unpinned must fail");

    for (uint64_t p = 1; p < 4; p++) {
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "release page %" PRIu64 " failed", p);
    }

    CHECK_CUDA(cudaFree(dummy_dev));
    nvfolio_cuda_destroy(ctx);
    CHECK_COND(access(path, F_OK) != 0, "unlink_on_close=1 left backing file behind");
    printf("[PASS] Test 1: Validation & boundary checks\n");
}

/* ---------- Test 2: Direct Async Store -> Mutate -> Load + Stream-Event Ordering ---------- */

static void test_2_direct_stream_ordering(const char *test_dir) {
    const uint64_t num_pages = 256;
    const size_t page_size = 65536;
    const size_t total_bytes = (size_t)num_pages * page_size; /* 16 MiB */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t2_stream");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.staging_slots = 16;
    cfg.queue_depth = 64;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "create failed");

    uint64_t *d_buf = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_buf, total_bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    cudaStream_t compute_stream = NULL;
    CHECK_CUDA(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));

    nvfolio_cuda_xfer_t *xfers = (nvfolio_cuda_xfer_t *)malloc(num_pages * sizeof(*xfers));
    CHECK_COND(xfers != NULL, "malloc xfers failed");
    for (uint64_t i = 0; i < num_pages; i++) {
        xfers[i].page_idx = i;
        xfers[i].dev_ptr = (uint8_t *)d_buf + (size_t)i * page_size;
    }

    /* Pass A: custom non-blocking stream store -> mutate -> async load + stream_wait_batch -> verify */
    launch_fill(d_buf, num_pages, page_size, 0, 101ULL, compute_stream);
    nvfolio_cuda_batch_t *b_store = NULL;
    CHECK_COND(nvfolio_cuda_submit_store_on_stream(ctx, xfers, num_pages, compute_stream, &b_store) == 0,
               "submit_store_on_stream failed");
    /* Order mutation after D2H finishes using stream_wait_batch (prevents WAR hazard!). */
    CHECK_COND(nvfolio_cuda_stream_wait_batch(ctx, b_store, compute_stream) == 0,
               "stream_wait_batch(store) failed");
    launch_fill(d_buf, num_pages, page_size, 0, 202ULL, compute_stream);
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_store) == 0, "wait_batch(store) failed");
    CHECK_COND(nvfolio_cuda_poll_batch(ctx, b_store) == 1, "poll_batch(store) should be 1");
    nvfolio_cuda_release_batch(ctx, b_store);

    /* Confirm VRAM currently holds mutated pattern 202 before load. */
    CHECK_CUDA(cudaMemsetAsync(d_errs, 0, sizeof(*d_errs), compute_stream));
    launch_verify(d_buf, num_pages, page_size, 0, 202ULL, d_errs, compute_stream);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpyAsync(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost, compute_stream));
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));
    CHECK_COND(h_errs == 0ULL, "pre-load mutated buffer check failed");

    /* Async load + stream_wait_batch + GPU verify WITHOUT host sync before verify launch! */
    nvfolio_cuda_batch_t *b_load = NULL;
    CHECK_COND(nvfolio_cuda_submit_load(ctx, xfers, num_pages, 0, &b_load) == 0,
               "submit_load failed");
    CHECK_COND(nvfolio_cuda_stream_wait_batch(ctx, b_load, compute_stream) == 0,
               "stream_wait_batch(load) failed");
    CHECK_CUDA(cudaMemsetAsync(d_errs, 0, sizeof(*d_errs), compute_stream));
    launch_verify(d_buf, num_pages, page_size, 0, 101ULL, d_errs, compute_stream);
    /* Early release of batch handle while GPU verification is still queued on compute_stream. */
    nvfolio_cuda_release_batch(ctx, b_load);

    CHECK_CUDA(cudaMemcpyAsync(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost, compute_stream));
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));
    CHECK_COND(h_errs == 0ULL, "stream-ordered load verification had %llu mismatched words", h_errs);

    /* Pass B: default stream 0 submit_store -> mutate -> prefetch load -> verify */
    launch_fill(d_buf, num_pages, page_size, 0, 303ULL, (cudaStream_t)0);
    CHECK_COND(nvfolio_cuda_submit_store(ctx, xfers, num_pages, &b_store) == 0,
               "submit_store(stream 0) failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_store) == 0, "wait_batch(store B) failed");
    nvfolio_cuda_release_batch(ctx, b_store);

    launch_fill(d_buf, num_pages, page_size, 0, 404ULL, compute_stream);
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));

    CHECK_COND(nvfolio_cuda_submit_load(ctx, xfers, num_pages, 1, &b_load) == 0,
               "submit_load(prefetch) failed");
    CHECK_COND(nvfolio_cuda_stream_wait_batch(ctx, b_load, compute_stream) == 0,
               "stream_wait_batch(prefetch) failed");
    CHECK_CUDA(cudaMemsetAsync(d_errs, 0, sizeof(*d_errs), compute_stream));
    launch_verify(d_buf, num_pages, page_size, 0, 303ULL, d_errs, compute_stream);
    CHECK_CUDA(cudaMemcpyAsync(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost, compute_stream));
    CHECK_CUDA(cudaStreamSynchronize(compute_stream));
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_load) == 0, "wait_batch(load B) failed");
    nvfolio_cuda_release_batch(ctx, b_load);
    CHECK_COND(h_errs == 0ULL, "prefetch load verification had %llu mismatched words", h_errs);

    nvfolio_cuda_stats_t st;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st) == 0, "get_stats failed");
    CHECK_COND(st.loads_submitted == num_pages * 2 && st.stores_submitted == num_pages * 2,
               "unexpected submit counts");
    CHECK_COND(st.bytes_h2d == (uint64_t)total_bytes * 2 && st.bytes_d2h == (uint64_t)total_bytes * 2,
               "unexpected byte counts");
    CHECK_COND(st.io_errors == 0 && st.cuda_errors == 0, "unexpected errors in stats");

    free(xfers);
    CHECK_CUDA(cudaStreamDestroy(compute_stream));
    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_buf));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 2: Direct async store -> mutate -> stream_wait_batch load (256x64 KiB bit-exact)\n");
}

/* ---------- Test 3: Persistent Reopen (unlink_on_close = 0) ---------- */

static void test_3_persistence(const char *test_dir) {
    const uint64_t num_pages = 64;
    const size_t page_size = 65536;
    const size_t total_bytes = (size_t)num_pages * page_size; /* 4 MiB */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t3_persist");
    unlink(path);

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.unlink_on_close = 0;

    uint64_t *d_buf = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_buf, total_bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    nvfolio_cuda_xfer_t xfers[64];
    for (uint64_t i = 0; i < num_pages; i++) {
        xfers[i].page_idx = i;
        xfers[i].dev_ptr = (uint8_t *)d_buf + (size_t)i * page_size;
    }

    /* Session 1: write GPU-generated pattern and destroy without unlink. */
    nvfolio_cuda_t *ctx1 = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx1) == 0, "create session 1 failed");
    launch_fill(d_buf, num_pages, page_size, 0, 777ULL, (cudaStream_t)0);
    nvfolio_cuda_batch_t *b = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx1, xfers, num_pages, &b) == 0, "store s1 failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx1, b) == 0, "wait s1 failed");
    nvfolio_cuda_release_batch(ctx1, b);
    nvfolio_cuda_destroy(ctx1);
    CHECK_COND(access(path, F_OK) == 0, "persistent backing file disappeared on close");

    /* Clobber VRAM completely before session 2. */
    launch_fill(d_buf, num_pages, page_size, 0, 999ULL, (cudaStream_t)0);
    CHECK_CUDA(cudaDeviceSynchronize());

    /* Session 2: reopen existing NVMe file with unlink_on_close=0 (persistent), verify gen=777. */
    nvfolio_cuda_t *ctx2 = NULL;
    cfg.unlink_on_close = 0;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx2) == 0, "reopen session 2 failed");
    CHECK_COND(nvfolio_cuda_submit_load(ctx2, xfers, num_pages, 0, &b) == 0, "load s2 failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx2, b) == 0, "wait s2 failed");
    nvfolio_cuda_release_batch(ctx2, b);

    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    launch_verify(d_buf, num_pages, page_size, 0, 777ULL, d_errs, (cudaStream_t)0);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "persistent reopen verification had %llu mismatches", h_errs);

    nvfolio_cuda_destroy(ctx2);
    CHECK_COND(unlink(path) == 0, "failed to unlink persistent test file");
    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_buf));
    printf("[PASS] Test 3: Persistent close/reopen across contexts (64x64 KiB bit-exact)\n");
}

/* ---------- Test 4: Managed VRAM Folio Pool (4x Oversubscription) ---------- */

static void test_4_managed_pool(const char *test_dir) {
    const uint64_t num_pages = 128;
    const uint64_t pool_pages = 32; /* 4x oversubscription */
    const size_t page_size = 65536;

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t4_pool");
    unlink(path);

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = pool_pages;
    cfg.staging_slots = 16;
    cfg.queue_depth = 64;
    cfg.unlink_on_close = 0; /* verify pool_flush persistence via reopen */

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "pool create failed");

    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    /* Seed initial backing pages via direct store so every backing byte has gen=10. */
    {
        uint64_t *d_init = NULL;
        CHECK_CUDA(cudaMalloc((void **)&d_init, (size_t)num_pages * page_size));
        launch_fill(d_init, num_pages, page_size, 0, 10ULL, (cudaStream_t)0);
        nvfolio_cuda_xfer_t xfers[128];
        for (uint64_t p = 0; p < num_pages; p++) {
            xfers[p].page_idx = p;
            xfers[p].dev_ptr = (uint8_t *)d_init + (size_t)p * page_size;
        }
        nvfolio_cuda_batch_t *b = NULL;
        CHECK_COND(nvfolio_cuda_submit_store(ctx, xfers, num_pages, &b) == 0, "seed store failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "seed wait failed");
        nvfolio_cuda_release_batch(ctx, b);
        CHECK_CUDA(cudaFree(d_init));
    }

    /* Warm first 32 pages at full async queue depth. */
    uint64_t warm_pages[32];
    for (uint64_t i = 0; i < 32; i++) warm_pages[i] = i;
    CHECK_COND(nvfolio_cuda_pool_warm(ctx, warm_pages, 32) == 0, "pool_warm failed");

    /* Acquire warmed pages (must hit) and verify gen=10. */
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    for (uint64_t i = 0; i < 32; i++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, i, 0, &ptr) == 0 && ptr != NULL,
                   "warm hit acquire failed");
        launch_verify((const uint64_t *)ptr, 1, page_size, i, 10ULL, d_errs, (cudaStream_t)0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, i) == 0, "warm release failed");
    }
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "warmed pool verify had %llu mismatches", h_errs);

    nvfolio_cuda_stats_t st_warm;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_warm) == 0, "stats warm failed");
    CHECK_COND(st_warm.pool_hits >= 32, "expected >= 32 hits after warm, got %" PRIu64,
               st_warm.pool_hits);

    /* Prefetch next 16 pages asynchronously + test duplicate suppression. */
    uint64_t pf_pages[16];
    for (uint64_t i = 0; i < 16; i++) pf_pages[i] = 32 + i;
    nvfolio_cuda_batch_t *b_pf = NULL;
    CHECK_COND(nvfolio_cuda_pool_prefetch_async(ctx, pf_pages, 16, &b_pf) == 0,
               "pool_prefetch_async failed");
    nvfolio_cuda_batch_t *b_pf_dup = NULL;
    CHECK_COND(nvfolio_cuda_pool_prefetch_async(ctx, pf_pages, 16, &b_pf_dup) == 0 &&
               b_pf_dup == NULL,
               "duplicate prefetch should skip in-flight pages and return NULL batch");
    /* Acquire page 32 while prefetch may still be in flight (tests POOL_SLOT_LOADING join). */
    void *p32 = NULL;
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 32, 0, &p32) == 0 && p32 != NULL,
               "acquire in-flight prefetched page failed");
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 32) == 0, "release p32 failed");
    if (b_pf) {
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_pf) == 0, "wait pf failed");
        nvfolio_cuda_release_batch(ctx, b_pf);
    }

    /* Dirty-write ALL 128 pages across the 32-slot pool (forces >= 96 dirty evictions). */
    for (uint64_t p = 0; p < num_pages; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 1, &ptr) == 0 && ptr != NULL,
                   "acquire(for_write) page %" PRIu64 " failed", p);
        launch_fill((uint64_t *)ptr, 1, page_size, p, 20ULL, (cudaStream_t)0);
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "release page %" PRIu64 " failed", p);
    }

    /* Re-acquire ALL 128 pages (forces another wave of dirty evictions > 96!), verify gen=20,
     * and update pages 0..15 via pool_mark_dirty to gen=21. */
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    for (uint64_t p = 0; p < num_pages; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &ptr) == 0 && ptr != NULL,
                   "re-acquire page %" PRIu64 " failed", p);
        launch_verify((const uint64_t *)ptr, 1, page_size, p, 20ULL, d_errs, (cudaStream_t)0);
        if (p < 16) {
            CHECK_COND(nvfolio_cuda_pool_mark_dirty(ctx, p) == 0, "mark_dirty failed");
            launch_fill((uint64_t *)ptr, 1, page_size, p, 21ULL, (cudaStream_t)0);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "re-release failed");
    }
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "evicted page verification had %llu mismatches", h_errs);

    CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "pool_flush failed");

    nvfolio_cuda_stats_t st;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st) == 0, "get_stats pool failed");
    CHECK_COND(st.pool_hits > 0 && st.pool_misses > 0, "expected hits & misses > 0");
    CHECK_COND(st.pool_evictions > 96, "expected > 96 evictions, got %" PRIu64, st.pool_evictions);
    CHECK_COND(st.pool_dirty_writebacks > 96, "expected > 96 dirty writebacks, got %" PRIu64,
               st.pool_dirty_writebacks);
    CHECK_COND(st.io_errors == 0 && st.cuda_errors == 0, "pool stats reported errors");
    nvfolio_cuda_destroy(ctx);

    /* Reopen persistent file (unlink_on_close=0) and verify ALL 128 pages. */
    cfg.unlink_on_close = 0;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "pool reopen failed");
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    for (uint64_t p = 0; p < num_pages; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &ptr) == 0, "reopen acquire failed");
        uint64_t want_gen = (p < 16) ? 21ULL : 20ULL;
        launch_verify((const uint64_t *)ptr, 1, page_size, p, want_gen, d_errs, (cudaStream_t)0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "reopen release failed");
    }
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "reopen pool verify had %llu mismatches", h_errs);

    nvfolio_cuda_destroy(ctx);
    CHECK_COND(unlink(path) == 0, "failed to unlink pool test file");
    CHECK_CUDA(cudaFree(d_errs));
    printf("[PASS] Test 4: Managed VRAM pool 4x oversub (hits=%" PRIu64 " misses=%" PRIu64
           " evict=%" PRIu64 " dirty_wb=%" PRIu64 ")\n",
           st.pool_hits, st.pool_misses, st.pool_evictions, st.pool_dirty_writebacks);
}

/* ---------- Test 5: Concurrent Overlap Stress + 2-File Striping + Pending Destroy ---------- */

static void test_5_overlap_and_striped_stress(const char *test_dir) {
    const uint64_t num_pages = 128;
    const size_t page_size = 65536;
    const size_t total_bytes = (size_t)num_pages * page_size; /* 8 MiB */

    char path0[512], path1[512];
    make_test_path(path0, sizeof(path0), test_dir, "t5_s0");
    make_test_path(path1, sizeof(path1), test_dir, "t5_s1");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_paths[0] = path0;
    cfg.backing_paths[1] = path1;
    cfg.num_backing_files = 2;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.staging_slots = 4; /* Deliberate pinned-slot pressure! */
    cfg.queue_depth = 32;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "2-file striped create failed");

    uint64_t *d_buf = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_buf, total_bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    launch_fill(d_buf, num_pages, page_size, 0, 505ULL, (cudaStream_t)0);

    /* Submit 16 overlapping 8-page store batches back-to-back under tight staging_slots=4. */
    nvfolio_cuda_xfer_t xfers[128];
    for (uint64_t i = 0; i < num_pages; i++) {
        xfers[i].page_idx = i;
        xfers[i].dev_ptr = (uint8_t *)d_buf + (size_t)i * page_size;
    }

    nvfolio_cuda_batch_t *stores[16];
    for (int k = 0; k < 16; k++) {
        CHECK_COND(nvfolio_cuda_submit_store(ctx, &xfers[k * 8], 8, &stores[k]) == 0,
                   "overlapping store %d failed", k);
    }
    for (int k = 0; k < 16; k++) {
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, stores[k]) == 0, "wait store %d failed", k);
        nvfolio_cuda_release_batch(ctx, stores[k]);
    }

    /* Clobber VRAM, then submit 16 overlapping load batches. */
    launch_fill(d_buf, num_pages, page_size, 0, 606ULL, (cudaStream_t)0);
    CHECK_CUDA(cudaDeviceSynchronize());

    nvfolio_cuda_batch_t *loads[16];
    for (int k = 0; k < 16; k++) {
        CHECK_COND(nvfolio_cuda_submit_load(ctx, &xfers[k * 8], 8, (k & 1), &loads[k]) == 0,
                   "overlapping load %d failed", k);
    }
    for (int k = 0; k < 16; k++) {
        int prc = 0;
        while ((prc = nvfolio_cuda_poll_batch(ctx, loads[k])) == 0) {
            usleep(50);
        }
        CHECK_COND(prc == 1, "poll load %d returned %d", k, prc);
        nvfolio_cuda_release_batch(ctx, loads[k]);
    }

    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    launch_verify(d_buf, num_pages, page_size, 0, 505ULL, d_errs, (cudaStream_t)0);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "striped overlap verify had %llu mismatches", h_errs);

    /* Submit fire-and-forget batches (out_batch=NULL) and immediately destroy to verify clean drain. */
    for (int k = 0; k < 8; k++) {
        CHECK_COND(nvfolio_cuda_submit_store(ctx, &xfers[k * 8], 8, NULL) == 0,
                   "fire-and-forget store failed");
        CHECK_COND(nvfolio_cuda_submit_load(ctx, &xfers[k * 8], 8, 1, NULL) == 0,
                   "fire-and-forget load failed");
    }
    nvfolio_cuda_destroy(ctx);
    CHECK_COND(access(path0, F_OK) != 0 && access(path1, F_OK) != 0,
               "striped backing files were not unlinked on destroy");

    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_buf));
    printf("[PASS] Test 5: Concurrent overlap stress + 2-file striping + pending-work destroy\n");
}

/* ---------- Test 6: Throughput Benchmark (64 MiB = 1024 x 64 KiB) ---------- */

static void test_6_throughput_bench(const char *test_dir) {
    const uint64_t num_pages = 1024;
    const size_t page_size = 65536;
    const size_t total_bytes = (size_t)num_pages * page_size; /* 64 MiB */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t6_bench");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.staging_slots = 32;
    cfg.queue_depth = 64;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "bench create failed");

    uint64_t *d_buf = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_buf, total_bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    nvfolio_cuda_xfer_t *xfers = (nvfolio_cuda_xfer_t *)malloc(num_pages * sizeof(*xfers));
    CHECK_COND(xfers != NULL, "malloc xfers failed");
    for (uint64_t i = 0; i < num_pages; i++) {
        xfers[i].page_idx = i;
        xfers[i].dev_ptr = (uint8_t *)d_buf + (size_t)i * page_size;
    }

    launch_fill(d_buf, num_pages, page_size, 0, 808ULL, (cudaStream_t)0);
    CHECK_CUDA(cudaDeviceSynchronize());

    /* Measure D2H + NVMe async store (64 MiB). */
    nvfolio_cuda_batch_t *b = NULL;
    double t0 = now_sec();
    CHECK_COND(nvfolio_cuda_submit_store(ctx, xfers, num_pages, &b) == 0, "bench store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "bench store wait failed");
    double t1 = now_sec();
    nvfolio_cuda_release_batch(ctx, b);
    double d2h_gibs = ((double)total_bytes / (1024.0 * 1024.0 * 1024.0)) / (t1 - t0);

    /* Poison VRAM before measuring NVMe -> VRAM H2D load. */
    launch_fill(d_buf, num_pages, page_size, 0, 909ULL, (cudaStream_t)0);
    CHECK_CUDA(cudaDeviceSynchronize());

    double t2 = now_sec();
    CHECK_COND(nvfolio_cuda_submit_load(ctx, xfers, num_pages, 0, &b) == 0, "bench load failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "bench load wait failed");
    double t3 = now_sec();
    nvfolio_cuda_release_batch(ctx, b);
    double h2d_gibs = ((double)total_bytes / (1024.0 * 1024.0 * 1024.0)) / (t3 - t2);

    /* Sanity-verify all 64 MiB loaded back bit-exact. */
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    launch_verify(d_buf, num_pages, page_size, 0, 808ULL, d_errs, (cudaStream_t)0);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "bench verify had %llu mismatches", h_errs);

    nvfolio_cuda_stats_t st;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st) == 0, "bench stats failed");
    printf("[PASS] Test 6: Throughput 64 MiB (1024x64 KiB) [%s]: D2H->NVMe=%.2f GiB/s (%.2f ms), "
           "NVMe->H2D=%.2f GiB/s (%.2f ms)\n",
           backend_name(st.backend), d2h_gibs, (t1 - t0) * 1e3, h2d_gibs, (t3 - t2) * 1e3);

    free(xfers);
    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_buf));
    nvfolio_cuda_destroy(ctx);
}

/* ---------- Test 7 (USE_CUFILE=1): Honest GDS Fallback & Compat Verification ---------- */

#ifdef NVFOLIO_CUDA_USE_CUFILE
static void run_cufile_mode_check(const char *test_dir, int prefer_mode, const char *label) {
    const uint64_t num_pages = 64;
    const size_t page_size = 65536;
    const size_t total_bytes = (size_t)num_pages * page_size; /* 4 MiB */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, label);

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = 16;
    cfg.unlink_on_close = 1;
    cfg.prefer_cufile = prefer_mode;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "cufile create (%s) failed", label);

    nvfolio_cuda_stats_t st;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st) == 0, "cufile stats failed");
    if (prefer_mode == NVFOLIO_CUDA_CUFILE_PREFER_GDS) {
        CHECK_COND(st.backend == NVFOLIO_CUDA_BACKEND_CUFILE ||
                   st.backend == NVFOLIO_CUDA_BACKEND_PINNED_URING,
                   "prefer_cufile=1 must never masquerade compat as native GDS (got %d)",
                   (int)st.backend);
    } else if (prefer_mode == NVFOLIO_CUDA_CUFILE_ALLOW_COMPAT) {
        CHECK_COND(st.backend == NVFOLIO_CUDA_BACKEND_CUFILE ||
                   st.backend == NVFOLIO_CUDA_BACKEND_CUFILE_COMPAT,
                   "prefer_cufile=2 must exercise cuFile backend (got %d)", (int)st.backend);
    }

    uint64_t *d_buf = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_buf, total_bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    nvfolio_cuda_xfer_t xfers[64];
    for (uint64_t i = 0; i < num_pages; i++) {
        xfers[i].page_idx = i;
        xfers[i].dev_ptr = (uint8_t *)d_buf + (size_t)i * page_size;
    }

    launch_fill(d_buf, num_pages, page_size, 0, 1111ULL, (cudaStream_t)0);
    nvfolio_cuda_batch_t *b = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx, xfers, num_pages, &b) == 0, "cufile store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "cufile store wait failed");
    nvfolio_cuda_release_batch(ctx, b);

    launch_fill(d_buf, num_pages, page_size, 0, 2222ULL, (cudaStream_t)0);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_COND(nvfolio_cuda_submit_load(ctx, xfers, num_pages, 0, &b) == 0, "cufile load failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "cufile load wait failed");
    nvfolio_cuda_release_batch(ctx, b);

    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    launch_verify(d_buf, num_pages, page_size, 0, 1111ULL, d_errs, (cudaStream_t)0);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "cufile (%s) direct verify had %llu mismatches", label, h_errs);

    /* Also verify managed pool path (registered buffer when cuFile active) on pages 0..31. */
    for (uint64_t p = 0; p < 32; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 1, &ptr) == 0, "cufile pool acquire failed");
        launch_fill((uint64_t *)ptr, 1, page_size, p, 3333ULL, (cudaStream_t)0);
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "cufile pool release failed");
    }
    CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "cufile pool flush failed");
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    for (uint64_t p = 0; p < 32; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &ptr) == 0, "cufile pool re-acquire failed");
        launch_verify((const uint64_t *)ptr, 1, page_size, p, 3333ULL, d_errs, (cudaStream_t)0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "cufile pool re-release failed");
    }
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "cufile (%s) pool verify had %llu mismatches", label, h_errs);

    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_buf));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 7 (%s): prefer_cufile=%d resolved backend=%s (direct + pool bit-exact)\n",
           label, prefer_mode, backend_name(st.backend));
}

static void test_7_cufile(const char *test_dir) {
    run_cufile_mode_check(test_dir, NVFOLIO_CUDA_CUFILE_PREFER_GDS, "t7_gds_fallback");
    run_cufile_mode_check(test_dir, NVFOLIO_CUDA_CUFILE_ALLOW_COMPAT, "t7_cufile_compat");
}
#endif

/* ---------- Test 8 (F-3): Load Error Must Drain H2D DMA Before Return ---------- */

static void test_8_f3_load_error_dma_drain(const char *test_dir) {
    const uint64_t num_pages = 256;
    const uint64_t valid_pages = 224;
    const size_t page_size = 65536;
    const size_t total_bytes = (size_t)num_pages * page_size; /* 16 MiB */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t8_f3_drain");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.staging_slots = 32;
    cfg.queue_depth = 64;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "F-3 create failed");

    uint64_t *d_buf = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_buf, total_bytes));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    cudaStream_t user_stream = NULL;
    CHECK_CUDA(cudaStreamCreateWithFlags(&user_stream, cudaStreamNonBlocking));

    nvfolio_cuda_xfer_t *xfers = (nvfolio_cuda_xfer_t *)malloc(num_pages * sizeof(*xfers));
    CHECK_COND(xfers != NULL, "F-3 malloc xfers failed");
    for (uint64_t i = 0; i < num_pages; i++) {
        xfers[i].page_idx = i;
        xfers[i].dev_ptr = (uint8_t *)d_buf + (size_t)i * page_size;
    }

    /* Seed full backing file with gen=111, then truncate so pages >= valid_pages hit EOF. */
    launch_fill(d_buf, num_pages, page_size, 0, 111ULL, (cudaStream_t)0);
    nvfolio_cuda_batch_t *b = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx, xfers, num_pages, &b) == 0, "F-3 seed store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "F-3 seed wait failed");
    nvfolio_cuda_release_batch(ctx, b);

    CHECK_COND(truncate(path, (off_t)(valid_pages * page_size)) == 0,
               "F-3 truncate failed: %s", strerror(errno));

    for (int trial = 0; trial < 10; trial++) {
        CHECK_COND(nvfolio_cuda_submit_load(ctx, xfers, num_pages, 0, &b) == 0,
                   "F-3 trial %d submit_load failed", trial);
        int wrc = nvfolio_cuda_wait_batch(ctx, b);
        nvfolio_cuda_release_batch(ctx, b);
        CHECK_COND(wrc == -EIO, "F-3 trial %d expected -EIO on truncated read, got %d", trial, wrc);

        /* Immediately reuse exact same dev_ptr on an independent stream; undrained H2D DMA
         * would overwrite trial_gen bytes with gen=111. */
        uint64_t trial_gen = 2000ULL + (uint64_t)trial;
        launch_fill(d_buf, num_pages, page_size, 0, trial_gen, user_stream);
        CHECK_CUDA(cudaStreamSynchronize(user_stream));
        usleep(1000);
        CHECK_CUDA(cudaMemsetAsync(d_errs, 0, sizeof(*d_errs), user_stream));
        launch_verify(d_buf, num_pages, page_size, 0, trial_gen, d_errs, user_stream);
        unsigned long long h_errs = 0ULL;
        CHECK_CUDA(cudaMemcpyAsync(&h_errs, d_errs, sizeof(h_errs),
                                   cudaMemcpyDeviceToHost, user_stream));
        CHECK_CUDA(cudaStreamSynchronize(user_stream));
        CHECK_COND(h_errs == 0ULL,
                   "F-3 trial %d: %llu clobbered 64-bit words after load error return",
                   trial, h_errs);
    }

    /* Confirm staging ring & h2d_stream remain healthy for subsequent valid loads. */
    CHECK_COND(nvfolio_cuda_submit_load(ctx, xfers, valid_pages, 0, &b) == 0,
               "F-3 post-error healthy load submit failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "F-3 post-error healthy load wait failed");
    nvfolio_cuda_release_batch(ctx, b);

    CHECK_CUDA(cudaMemsetAsync(d_errs, 0, sizeof(*d_errs), user_stream));
    launch_verify(d_buf, valid_pages, page_size, 0, 111ULL, d_errs, user_stream);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpyAsync(&h_errs, d_errs, sizeof(h_errs),
                               cudaMemcpyDeviceToHost, user_stream));
    CHECK_CUDA(cudaStreamSynchronize(user_stream));
    CHECK_COND(h_errs == 0ULL, "F-3 post-error healthy load verify had %llu mismatches", h_errs);

    nvfolio_cuda_stats_t st;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st) == 0, "F-3 stats failed");
    CHECK_COND(st.io_errors >= 10, "F-3 expected >= 10 io_errors, got %" PRIu64, st.io_errors);

    free(xfers);
    CHECK_CUDA(cudaStreamDestroy(user_stream));
    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_buf));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 8 (F-3): Load error drains H2D DMA (0 clobbered bytes across 10 trials)\n");
}

/* ---------- Test 9 (F-1): pool_warm Target Hot Window Preservation ---------- */

static void test_9_f1_pool_warm_hot_window(const char *test_dir) {
    const uint64_t num_pages = 16;
    const uint64_t pool_pages = 4;
    const size_t page_size = 65536;

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t9_f1_warm");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = pool_pages;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "F-1 create failed");

    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    /* Seed all 16 backing pages with gen=50. */
    {
        uint64_t *d_init = NULL;
        CHECK_CUDA(cudaMalloc((void **)&d_init, (size_t)num_pages * page_size));
        launch_fill(d_init, num_pages, page_size, 0, 50ULL, (cudaStream_t)0);
        nvfolio_cuda_xfer_t xfers[16];
        for (uint64_t p = 0; p < num_pages; p++) {
            xfers[p].page_idx = p;
            xfers[p].dev_ptr = (uint8_t *)d_init + (size_t)p * page_size;
        }
        nvfolio_cuda_batch_t *b = NULL;
        CHECK_COND(nvfolio_cuda_submit_store(ctx, xfers, num_pages, &b) == 0, "F-1 seed store failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "F-1 seed wait failed");
        nvfolio_cuda_release_batch(ctx, b);
        CHECK_CUDA(cudaFree(d_init));
    }

    /* (a) Warm-on-warm: calling pool_warm({0..7}, 8) twice on a 4-slot pool must keep {0..3}
     * with 0 evictions and 0 loads on the 2nd call, plus 4/4 hits. */
    const uint64_t hot8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    CHECK_COND(nvfolio_cuda_pool_warm(ctx, hot8, 8) == 0, "F-1 first pool_warm failed");

    nvfolio_cuda_stats_t st0, st1, st2;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st0) == 0, "F-1 stats0 failed");
    CHECK_COND(nvfolio_cuda_pool_warm(ctx, hot8, 8) == 0, "F-1 second pool_warm failed");
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st1) == 0, "F-1 stats1 failed");
    CHECK_COND(st1.pool_evictions == st0.pool_evictions,
               "F-1 warm-on-warm evicted %" PRIu64 " pages (expected 0)",
               st1.pool_evictions - st0.pool_evictions);
    CHECK_COND(st1.loads_submitted == st0.loads_submitted,
               "F-1 warm-on-warm submitted %" PRIu64 " loads (expected 0)",
               st1.loads_submitted - st0.loads_submitted);

    /* Duplicate entries before capping must still resolve to top-4 unique {0,1,2,3}. */
    const uint64_t dup_hot[8] = {0, 0, 1, 1, 2, 2, 3, 4};
    CHECK_COND(nvfolio_cuda_pool_warm(ctx, dup_hot, 8) == 0, "F-1 dup pool_warm failed");
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st1) == 0, "F-1 stats1b failed");
    CHECK_COND(st1.pool_evictions == st0.pool_evictions && st1.loads_submitted == st0.loads_submitted,
               "F-1 duplicate-prefixed warm should incur 0 evictions and 0 loads");

    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    for (uint64_t p = 0; p < 4; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &ptr) == 0 && ptr != NULL,
                   "F-1 acquire %" PRIu64 " failed", p);
        launch_verify((const uint64_t *)ptr, 1, page_size, p, 50ULL, d_errs, (cudaStream_t)0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "F-1 release %" PRIu64 " failed", p);
    }
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st2) == 0, "F-1 stats2 failed");
    CHECK_COND(st2.pool_hits - st1.pool_hits == 4 && st2.pool_misses == st1.pool_misses,
               "F-1 warm-on-warm expected 4/4 hits (hits+=%" PRIu64 ", misses+=%" PRIu64 ")",
               st2.pool_hits - st1.pool_hits, st2.pool_misses - st1.pool_misses);

    /* (b) Partial overlap with dirty page 0 sitting at LRU tail (oldest resident slot!). */
    void *p0 = NULL;
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 1, &p0) == 0 && p0 != NULL, "F-1 dirty acquire p0 failed");
    launch_fill((uint64_t *)p0, 1, page_size, 0, 77ULL, (cudaStream_t)0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "F-1 dirty release p0 failed");

    /* Push page 0 to LRU tail by loading cold clean pages 10, 11, 12. */
    for (uint64_t p = 10; p <= 12; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &ptr) == 0 && ptr != NULL,
                   "F-1 load cold %" PRIu64 " failed", p);
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "F-1 release cold %" PRIu64 " failed", p);
    }

    nvfolio_cuda_stats_t st_b0, st_b1, st_b2, st_b3;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_b0) == 0, "F-1 stats b0 failed");

    const uint64_t overlap5[5] = {0, 1, 2, 3, 4};
    CHECK_COND(nvfolio_cuda_pool_warm(ctx, overlap5, 5) == 0, "F-1 overlap pool_warm failed");
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_b1) == 0, "F-1 stats b1 failed");

    CHECK_COND(st_b1.pool_dirty_writebacks == st_b0.pool_dirty_writebacks,
               "F-1 overlap evicted/wrote back dirty page 0 (wb+=%" PRIu64 ")",
               st_b1.pool_dirty_writebacks - st_b0.pool_dirty_writebacks);
    CHECK_COND(st_b1.loads_submitted - st_b0.loads_submitted == 3,
               "F-1 overlap expected exactly 3 loads ({1,2,3}), got %" PRIu64,
               st_b1.loads_submitted - st_b0.loads_submitted);
    CHECK_COND(st_b1.pool_evictions - st_b0.pool_evictions == 3,
               "F-1 overlap expected 3 evictions ({10,11,12}), got %" PRIu64,
               st_b1.pool_evictions - st_b0.pool_evictions);

    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    for (uint64_t p = 0; p < 4; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &ptr) == 0 && ptr != NULL,
                   "F-1 overlap acquire %" PRIu64 " failed", p);
        uint64_t want_gen = (p == 0) ? 77ULL : 50ULL;
        launch_verify((const uint64_t *)ptr, 1, page_size, p, want_gen, d_errs, (cudaStream_t)0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "F-1 overlap release %" PRIu64 " failed", p);
    }
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "F-1 overlap data verification had %llu mismatches", h_errs);

    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_b2) == 0, "F-1 stats b2 failed");
    CHECK_COND(st_b2.pool_hits - st_b1.pool_hits == 4 && st_b2.pool_misses == st_b1.pool_misses,
               "F-1 overlap expected 4/4 hits (hits+=%" PRIu64 ", misses+=%" PRIu64 ")",
               st_b2.pool_hits - st_b1.pool_hits, st_b2.pool_misses - st_b1.pool_misses);

    CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "F-1 pool_flush failed");
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_b3) == 0, "F-1 stats b3 failed");
    CHECK_COND(st_b3.pool_dirty_writebacks == st_b0.pool_dirty_writebacks + 1,
               "F-1 expected dirty page 0 to flush once (wb+=%" PRIu64 ")",
               st_b3.pool_dirty_writebacks - st_b0.pool_dirty_writebacks);

    /* (c) Joining pre-existing POOL_SLOT_LOADING pages inside the target hot window. */
    nvfolio_cuda_stats_t st_c0, st_c1, st_c2;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_c0) == 0, "F-1 stats c0 failed");
    const uint64_t pf2[2] = {4, 5};
    nvfolio_cuda_batch_t *b_pf = NULL;
    CHECK_COND(nvfolio_cuda_pool_prefetch_async(ctx, pf2, 2, &b_pf) == 0,
               "F-1 prefetch_async {4,5} failed");
    const uint64_t warm_join[5] = {4, 5, 6, 7, 8};
    CHECK_COND(nvfolio_cuda_pool_warm(ctx, warm_join, 5) == 0,
               "F-1 pool_warm joining in-flight {4,5} failed");
    nvfolio_cuda_release_batch(ctx, b_pf);

    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_c1) == 0, "F-1 stats c1 failed");
    CHECK_COND(st_c1.loads_submitted - st_c0.loads_submitted == 4,
               "F-1 in-flight join expected 4 total loads ({4,5,6,7}), got %" PRIu64,
               st_c1.loads_submitted - st_c0.loads_submitted);

    for (uint64_t p = 4; p < 8; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &ptr) == 0 && ptr != NULL,
                   "F-1 join acquire %" PRIu64 " failed", p);
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "F-1 join release %" PRIu64 " failed", p);
    }
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_c2) == 0, "F-1 stats c2 failed");
    CHECK_COND(st_c2.pool_hits - st_c1.pool_hits == 4 && st_c2.pool_misses == st_c1.pool_misses,
               "F-1 join expected 4/4 hits (hits+=%" PRIu64 ", misses+=%" PRIu64 ")",
               st_c2.pool_hits - st_c1.pool_hits, st_c2.pool_misses - st_c1.pool_misses);

    CHECK_CUDA(cudaFree(d_errs));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 9 (F-1): pool_warm hot-window cap (warm-on-warm + dirty overlap + in-flight join)\n");
}

/* ---------- Test 10 (F-4): Transactional create() Rollback on VRAM OOM ---------- */

static void test_10_f4_create_oom_transactional(const char *test_dir) {
    const size_t page_size = 65536;
    const uint64_t impossible_pool_pages = 16777216ULL; /* 1 TiB -> guaranteed -ENOMEM on cudaMalloc */
    const size_t sentinel_len = 12345u;

    char sentinel_path[512], new_path[512];
    make_test_path(sentinel_path, sizeof(sentinel_path), test_dir, "t10_f4_sentinel");
    make_test_path(new_path, sizeof(new_path), test_dir, "t10_f4_new");
    unlink(sentinel_path);
    unlink(new_path);

    /* (a) unlink_on_close=1 with pre-existing sentinel file: OOM must NOT truncate or unlink it. */
    uint8_t *want = (uint8_t *)malloc(sentinel_len);
    uint8_t *got = (uint8_t *)malloc(sentinel_len);
    CHECK_COND(want != NULL && got != NULL, "F-4 malloc sentinel buffers failed");
    for (size_t i = 0; i < sentinel_len; i++) {
        want[i] = (uint8_t)((i * 37u + 19u) & 0xffu);
    }

    int fd = open(sentinel_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    CHECK_COND(fd >= 0, "F-4 create sentinel file failed: %s", strerror(errno));
    size_t written = 0;
    while (written < sentinel_len) {
        ssize_t w = write(fd, want + written, sentinel_len - written);
        CHECK_COND(w > 0, "F-4 write sentinel failed");
        written += (size_t)w;
    }
    CHECK_COND(close(fd) == 0, "F-4 close sentinel failed");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = sentinel_path;
    cfg.num_pages = 16;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = impossible_pool_pages;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = (nvfolio_cuda_t *)0x1;
    int rc = nvfolio_cuda_create(&cfg, &ctx);
    CHECK_COND(rc == -ENOMEM && ctx == NULL,
               "F-4(a) expected -ENOMEM & NULL ctx, got rc=%d ctx=%p", rc, (void *)ctx);

    struct stat st;
    CHECK_COND(stat(sentinel_path, &st) == 0,
               "F-4(a) pre-existing sentinel file was unlinked on OOM!");
    CHECK_COND((size_t)st.st_size == sentinel_len,
               "F-4(a) sentinel size changed from %zu to %lld!", sentinel_len, (long long)st.st_size);

    fd = open(sentinel_path, O_RDONLY | O_CLOEXEC);
    CHECK_COND(fd >= 0, "F-4(a) reopen sentinel failed");
    size_t got_len = 0;
    while (got_len < sentinel_len) {
        ssize_t r = read(fd, got + got_len, sentinel_len - got_len);
        CHECK_COND(r > 0, "F-4(a) read sentinel failed");
        got_len += (size_t)r;
    }
    CHECK_COND(close(fd) == 0, "F-4(a) close read sentinel failed");
    CHECK_COND(memcmp(want, got, sentinel_len) == 0, "F-4(a) sentinel bytes were modified!");
    CHECK_COND(unlink(sentinel_path) == 0, "F-4(a) cleanup sentinel failed");

    /* (b) unlink_on_close=0 with nonexistent path: OOM must clean up newly created file (ENOENT). */
    cfg.backing_path = new_path;
    cfg.unlink_on_close = 0;
    ctx = (nvfolio_cuda_t *)0x1;
    rc = nvfolio_cuda_create(&cfg, &ctx);
    CHECK_COND(rc == -ENOMEM && ctx == NULL,
               "F-4(b) expected -ENOMEM & NULL ctx, got rc=%d ctx=%p", rc, (void *)ctx);

    errno = 0;
    CHECK_COND(stat(new_path, &st) != 0 && errno == ENOENT,
               "F-4(b) leaked newly created backing file on OOM (errno=%d)", errno);
    CHECK_CUDA(cudaGetLastError());

    free(want);
    free(got);
    printf("[PASS] Test 10 (F-4): Transactional create() preserves existing sentinel and cleans up new file on OOM\n");
}

/* ---------- Test 11 (F-8): pool_release Rejects POOL_SLOT_LOADING Without Underflow ---------- */

typedef struct {
    nvfolio_cuda_t *ctx;
    uint64_t page_idx;
    void *dev_ptr;
    int rc;
    int done;
} f8_acquire_arg_t;

static void *f8_acquire_thread(void *p) {
    f8_acquire_arg_t *arg = (f8_acquire_arg_t *)p;
    arg->rc = nvfolio_cuda_pool_acquire(arg->ctx, arg->page_idx, 0, &arg->dev_ptr);
    __atomic_store_n(&arg->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static void test_11_f8_release_during_loading(const char *test_dir) {
    const uint64_t num_pages = 8;
    const uint64_t valid_pages = 4;
    const size_t page_size = 65536;
    const size_t delay_pages = 64; /* 4 MiB direct load to keep worker busy while racing */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t11_f8_release");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = 1; /* 1-slot pool: pin_count underflow permanently wedges pool with -ENOSPC */
    cfg.staging_slots = 4;
    cfg.queue_depth = 32;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "F-8 create failed");

    uint64_t *d_scratch = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_scratch, delay_pages * page_size));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    /* Seed valid pages 0..3 with gen=99, then truncate so page 7 fails with -EIO. */
    launch_fill(d_scratch, valid_pages, page_size, 0, 99ULL, (cudaStream_t)0);
    nvfolio_cuda_xfer_t seed_xfers[4];
    for (uint64_t i = 0; i < valid_pages; i++) {
        seed_xfers[i].page_idx = i;
        seed_xfers[i].dev_ptr = (uint8_t *)d_scratch + (size_t)i * page_size;
    }
    nvfolio_cuda_batch_t *b = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx, seed_xfers, valid_pages, &b) == 0, "F-8 seed store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b) == 0, "F-8 seed wait failed");
    nvfolio_cuda_release_batch(ctx, b);

    CHECK_COND(truncate(path, (off_t)(valid_pages * page_size)) == 0,
               "F-8 truncate failed: %s", strerror(errno));

    nvfolio_cuda_xfer_t delay_xfers[64];
    for (size_t i = 0; i < delay_pages; i++) {
        delay_xfers[i].page_idx = i % valid_pages;
        delay_xfers[i].dev_ptr = (uint8_t *)d_scratch + i * page_size;
    }

    /* Race out-of-order pool_release(7) against failing pool_acquire(7) on the 1-slot pool. */
    uint64_t einval_hits = 0;
    for (int attempt = 0; attempt < 8 && einval_hits == 0; attempt++) {
        nvfolio_cuda_batch_t *b_d1 = NULL, *b_d2 = NULL;
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d1) == 0,
                   "F-8 delay load 1 failed");
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d2) == 0,
                   "F-8 delay load 2 failed");

        f8_acquire_arg_t arg;
        memset(&arg, 0, sizeof(arg));
        arg.ctx = ctx;
        arg.page_idx = 7;

        pthread_t thr;
        CHECK_COND(pthread_create(&thr, NULL, f8_acquire_thread, &arg) == 0,
                   "F-8 pthread_create failed");

        while (!__atomic_load_n(&arg.done, __ATOMIC_ACQUIRE)) {
            int rrc = nvfolio_cuda_pool_release(ctx, 7);
            CHECK_COND(rrc != 0,
                       "F-8 FAIL: pool_release(7) returned 0 during POOL_SLOT_LOADING!");
            if (rrc == -EINVAL) {
                einval_hits++;
            } else {
                CHECK_COND(rrc == -ENOENT, "F-8 unexpected pool_release rc=%d", rrc);
            }
            sched_yield();
        }
        CHECK_COND(pthread_join(thr, NULL) == 0, "F-8 pthread_join failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d1) == 0, "F-8 delay 1 wait failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d2) == 0, "F-8 delay 2 wait failed");
        nvfolio_cuda_release_batch(ctx, b_d1);
        nvfolio_cuda_release_batch(ctx, b_d2);

        CHECK_COND(arg.rc == -EIO && arg.dev_ptr == NULL,
                   "F-8 expected failing acquire(7) -> -EIO, got rc=%d ptr=%p",
                   arg.rc, arg.dev_ptr);
    }
    CHECK_COND(einval_hits >= 1,
               "F-8 test failed to observe POOL_SLOT_LOADING -EINVAL (vacuous race)");

    /* Subsequent acquire of page 0 on the 1-slot pool must succeed (NOT -ENOSPC!). */
    void *ptr0 = NULL;
    int arc = nvfolio_cuda_pool_acquire(ctx, 0, 0, &ptr0);
    CHECK_COND(arc == 0 && ptr0 != NULL,
               "F-8 subsequent pool_acquire(0) failed with rc=%d (pool wedged?)", arc);
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    launch_verify((const uint64_t *)ptr0, 1, page_size, 0, 99ULL, d_errs, (cudaStream_t)0);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "F-8 page 0 verify had %llu mismatches", h_errs);
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "F-8 release(0) failed");

    /* Also verify pool_release rejects an unpinned prefetch slot in POOL_SLOT_LOADING. */
    nvfolio_cuda_batch_t *b_d3 = NULL, *b_pf = NULL;
    CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d3) == 0,
               "F-8 delay load 3 failed");
    uint64_t pg1 = 1;
    CHECK_COND(nvfolio_cuda_pool_prefetch_async(ctx, &pg1, 1, &b_pf) == 0,
               "F-8 prefetch(1) failed");
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == -EINVAL,
               "F-8 release on loading/unpinned prefetched page must return -EINVAL");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d3) == 0, "F-8 delay 3 wait failed");
    if (b_pf) {
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_pf) == 0, "F-8 prefetch(1) wait failed");
        nvfolio_cuda_release_batch(ctx, b_pf);
    }
    nvfolio_cuda_release_batch(ctx, b_d3);

    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_scratch));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 11 (F-8): pool_release rejects POOL_SLOT_LOADING (einval_hits=%" PRIu64
           ", zero underflow, 1-slot pool healthy)\n", einval_hits);
}

/* ---------- Test 12 (2A): pool_warm Propagates -EIO on In-Flight POOL_SLOT_LOADING ---------- */

static void test_12_2a_pool_warm_loading_eio(const char *test_dir) {
    const uint64_t num_pages = 8;
    const uint64_t valid_pages = 4;
    const size_t page_size = 65536;
    const size_t delay_pages = 128; /* 8 MiB direct load to keep worker busy while queuing */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t12_2a_eio");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = 4;
    cfg.staging_slots = 4;
    cfg.queue_depth = 32;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "2A create failed");

    uint64_t *d_scratch = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_scratch, delay_pages * page_size));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    launch_fill(d_scratch, valid_pages, page_size, 0, 120ULL, (cudaStream_t)0);
    nvfolio_cuda_xfer_t seed_xfers[4];
    for (uint64_t i = 0; i < valid_pages; i++) {
        seed_xfers[i].page_idx = i;
        seed_xfers[i].dev_ptr = (uint8_t *)d_scratch + (size_t)i * page_size;
    }
    nvfolio_cuda_batch_t *bs = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx, seed_xfers, valid_pages, &bs) == 0,
               "2A seed store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, bs) == 0, "2A seed wait failed");
    nvfolio_cuda_release_batch(ctx, bs);

    CHECK_COND(truncate(path, (off_t)(valid_pages * page_size)) == 0,
               "2A truncate failed: %s", strerror(errno));

    nvfolio_cuda_xfer_t delay_xfers[128];
    for (size_t i = 0; i < delay_pages; i++) {
        delay_xfers[i].page_idx = i % valid_pages;
        delay_xfers[i].dev_ptr = (uint8_t *)d_scratch + i * page_size;
    }

    uint64_t inflight_observed = 0;
    for (int attempt = 0; attempt < 8 && inflight_observed == 0; attempt++) {
        nvfolio_cuda_batch_t *b_d1 = NULL, *b_d2 = NULL, *b_pf = NULL;
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d1) == 0,
                   "2A delay load 1 failed");
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d2) == 0,
                   "2A delay load 2 failed");

        uint64_t pg7 = 7;
        CHECK_COND(nvfolio_cuda_pool_prefetch_async(ctx, &pg7, 1, &b_pf) == 0 && b_pf != NULL,
                   "2A prefetch_async({7}) failed");
        if (nvfolio_cuda_poll_batch(ctx, b_pf) == 0) {
            inflight_observed++;
        }

        const uint64_t warm_pair[2] = {7, 1};
        int warm_rc = nvfolio_cuda_pool_warm(ctx, warm_pair, 2);
        int pf_rc = nvfolio_cuda_wait_batch(ctx, b_pf);
        nvfolio_cuda_release_batch(ctx, b_pf);
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d1) == 0, "2A delay 1 wait failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d2) == 0, "2A delay 2 wait failed");
        nvfolio_cuda_release_batch(ctx, b_d1);
        nvfolio_cuda_release_batch(ctx, b_d2);

        CHECK_COND(pf_rc == -EIO, "2A expected pf_rc=-EIO, got %d", pf_rc);
        CHECK_COND(warm_rc == -EIO,
                   "2A FAIL: pool_warm({7,1}) swallowed -EIO on in-flight target (got %d)", warm_rc);
    }
    CHECK_COND(inflight_observed >= 1,
               "2A test failed to observe b_pf in-flight before pool_warm (vacuous)");

    /* Sibling valid page 1 must be cleanly resident & bit-exact after the -EIO return. */
    void *ptr1 = NULL;
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 0, &ptr1) == 0 && ptr1 != NULL,
               "2A post-EIO acquire(1) failed");
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    launch_verify((const uint64_t *)ptr1, 1, page_size, 1, 120ULL, d_errs, (cudaStream_t)0);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "2A page 1 verify had %llu mismatches", h_errs);
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == 0, "2A release(1) failed");

    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_scratch));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 12 (2A): pool_warm propagates -EIO on in-flight POOL_SLOT_LOADING target "
           "(inflight_observed=%" PRIu64 ")\n", inflight_observed);
}

/* ---------- Test 13 (2B): pool_warm Waits Through Concurrent POOL_SLOT_EVICTING ---------- */

typedef struct {
    nvfolio_cuda_t *ctx;
    uint64_t page_idx;
    void *dev_ptr;
    int rc;
    int done;
} t2b_acq_arg_t;

static void *t2b_acq_thread(void *p) {
    t2b_acq_arg_t *a = (t2b_acq_arg_t *)p;
    a->rc = nvfolio_cuda_pool_acquire(a->ctx, a->page_idx, 0, &a->dev_ptr);
    __atomic_store_n(&a->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static void test_13_2b_pool_warm_waits_evicting(const char *test_dir) {
    const uint64_t num_pages = 16;
    const uint64_t pool_pages = 3;
    const size_t page_size = 65536;
    const size_t delay_pages = 128; /* 8 MiB delay batch to keep worker occupied during eviction */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t13_2b_evict");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = pool_pages;
    cfg.staging_slots = 4;
    cfg.queue_depth = 32;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "2B create failed");

    uint64_t *d_scratch = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_scratch, delay_pages * page_size));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    launch_fill(d_scratch, num_pages, page_size, 0, 130ULL, (cudaStream_t)0);
    nvfolio_cuda_xfer_t seed_xfers[16];
    for (uint64_t i = 0; i < num_pages; i++) {
        seed_xfers[i].page_idx = i;
        seed_xfers[i].dev_ptr = (uint8_t *)d_scratch + (size_t)i * page_size;
    }
    nvfolio_cuda_batch_t *bs = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx, seed_xfers, num_pages, &bs) == 0,
               "2B seed store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, bs) == 0, "2B seed wait failed");
    nvfolio_cuda_release_batch(ctx, bs);

    nvfolio_cuda_xfer_t delay_xfers[128];
    for (size_t i = 0; i < delay_pages; i++) {
        delay_xfers[i].page_idx = 4 + (i % 12);
        delay_xfers[i].dev_ptr = (uint8_t *)d_scratch + i * page_size;
    }

    uint64_t evicting_observed = 0;
    for (int attempt = 0; attempt < 8 && evicting_observed == 0; attempt++) {
        /* Slot 0: dirty unacquired page 0 (gen=131+attempt); Slots 1,2: pinned pages 1,2. */
        void *p0 = NULL, *p1 = NULL, *p2 = NULL;
        uint64_t dirty_gen = 131ULL + (uint64_t)attempt;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 1, &p0) == 0 && p0 != NULL,
                   "2B acquire(0, write) failed");
        launch_fill((uint64_t *)p0, 1, page_size, 0, dirty_gen, (cudaStream_t)0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "2B release(0) failed");

        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 0, &p1) == 0 && p1 != NULL,
                   "2B pin(1) failed");
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 2, 0, &p2) == 0 && p2 != NULL,
                   "2B pin(2) failed");

        /* Occupy worker with delay batches before Thread 1 submits page 0's eviction store. */
        nvfolio_cuda_batch_t *b_d1 = NULL, *b_d2 = NULL;
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d1) == 0,
                   "2B delay load 1 failed");
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d2) == 0,
                   "2B delay load 2 failed");

        nvfolio_cuda_stats_t s_before;
        CHECK_COND(nvfolio_cuda_get_stats(ctx, &s_before) == 0, "2B stats before failed");

        t2b_acq_arg_t arg;
        memset(&arg, 0, sizeof(arg));
        arg.ctx = ctx;
        arg.page_idx = 3;
        pthread_t thr;
        CHECK_COND(pthread_create(&thr, NULL, t2b_acq_thread, &arg) == 0,
                   "2B pthread_create failed");

        /* Wait until Thread 1 has submitted page 0's eviction writeback store. */
        nvfolio_cuda_stats_t s_mid;
        do {
            CHECK_COND(nvfolio_cuda_get_stats(ctx, &s_mid) == 0, "2B stats mid failed");
            if (s_mid.stores_submitted > s_before.stores_submitted) break;
            sched_yield();
        } while (!__atomic_load_n(&arg.done, __ATOMIC_ACQUIRE));

        /* Release page 2 so a slot is available for pool_warm({0}) once eviction finishes. */
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 2) == 0, "2B release(2) failed");

        CHECK_COND(nvfolio_cuda_get_stats(ctx, &s_mid) == 0, "2B stats pre-warm failed");
        int in_evicting = (s_mid.stores_submitted > s_before.stores_submitted &&
                           s_mid.pool_dirty_writebacks == s_before.pool_dirty_writebacks);

        uint64_t pg0 = 0;
        int warm_rc = nvfolio_cuda_pool_warm(ctx, &pg0, 1);

        nvfolio_cuda_stats_t s_after_warm;
        CHECK_COND(nvfolio_cuda_get_stats(ctx, &s_after_warm) == 0, "2B stats after warm failed");

        CHECK_COND(pthread_join(thr, NULL) == 0, "2B pthread_join failed");
        CHECK_COND(arg.rc == 0 && arg.dev_ptr != NULL, "2B acquire(3) failed rc=%d", arg.rc);
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 3) == 0, "2B release(3) failed");
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == 0, "2B release(1) failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d1) == 0, "2B delay 1 wait failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d2) == 0, "2B delay 2 wait failed");
        nvfolio_cuda_release_batch(ctx, b_d1);
        nvfolio_cuda_release_batch(ctx, b_d2);

        CHECK_COND(warm_rc == 0, "2B pool_warm({0}) returned rc=%d (expected 0)", warm_rc);

        if (in_evicting) {
            evicting_observed++;
            CHECK_COND(s_after_warm.pool_dirty_writebacks > s_before.pool_dirty_writebacks,
                       "2B FAIL: pool_warm returned before page 0 eviction finished!");
        }

        /* Page 0 MUST now be a VRAM hit holding dirty_gen bit-exact! */
        nvfolio_cuda_stats_t s_hit0, s_hit1;
        CHECK_COND(nvfolio_cuda_get_stats(ctx, &s_hit0) == 0, "2B stats hit0 failed");
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0) == 0 && p0 != NULL,
                   "2B post-warm acquire(0) failed");
        CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
        launch_verify((const uint64_t *)p0, 1, page_size, 0, dirty_gen, d_errs, (cudaStream_t)0);
        unsigned long long h_errs = 0ULL;
        CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
        CHECK_COND(h_errs == 0ULL, "2B page 0 dirty_gen verify had %llu mismatches", h_errs);
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "2B post-warm release(0) failed");
        CHECK_COND(nvfolio_cuda_get_stats(ctx, &s_hit1) == 0, "2B stats hit1 failed");
        CHECK_COND(s_hit1.pool_misses == s_hit0.pool_misses &&
                   s_hit1.pool_hits == s_hit0.pool_hits + 1,
                   "2B FAIL: page 0 missed after pool_warm({0}) (misses+=%" PRIu64 ")",
                   s_hit1.pool_misses - s_hit0.pool_misses);
    }
    CHECK_COND(evicting_observed >= 1,
               "2B test failed to observe POOL_SLOT_EVICTING window (vacuous)");

    /* Also confirm pool_warm returns -ENOSPC when every slot is user-pinned. */
    void *pins[3] = {NULL, NULL, NULL};
    for (uint64_t p = 0; p < 3; p++) {
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &pins[p]) == 0, "2B all-pin acquire failed");
    }
    uint64_t cold_pg = 9;
    CHECK_COND(nvfolio_cuda_pool_warm(ctx, &cold_pg, 1) == -ENOSPC,
               "2B pool_warm on fully user-pinned pool must return -ENOSPC");
    for (uint64_t p = 0; p < 3; p++) {
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "2B all-pin release failed");
    }

    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_scratch));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 13 (2B): pool_warm waits through POOL_SLOT_EVICTING + reloads bit-exact "
           "(evicting_observed=%" PRIu64 ")\n", evicting_observed);
}

/* ---------- Test 14 (2C): internal_pin_count Isolation During Warm & Flush Writeback ---------- */

typedef struct {
    nvfolio_cuda_t *ctx;
    uint64_t pages[2];
    int rc;
    int done;
} t2c_warm_arg_t;

static void *t2c_warm_thread(void *p) {
    t2c_warm_arg_t *w = (t2c_warm_arg_t *)p;
    w->rc = nvfolio_cuda_pool_warm(w->ctx, w->pages, 2);
    __atomic_store_n(&w->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

typedef struct {
    nvfolio_cuda_t *ctx;
    int rc;
    int done;
} t2c_flush_arg_t;

static void *t2c_flush_thread(void *p) {
    t2c_flush_arg_t *f = (t2c_flush_arg_t *)p;
    f->rc = nvfolio_cuda_pool_flush(f->ctx);
    __atomic_store_n(&f->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

static void test_14_2c_internal_pin_isolation(const char *test_dir) {
    const uint64_t num_pages = 8;
    const uint64_t pool_pages = 2;
    const size_t page_size = 65536;
    const size_t delay_pages = 128; /* 8 MiB delay batch to stretch writeback window */

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t14_2c_pin");

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = pool_pages;
    cfg.staging_slots = 4;
    cfg.queue_depth = 32;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0, "2C create failed");

    uint64_t *d_scratch = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_scratch, delay_pages * page_size));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    launch_fill(d_scratch, num_pages, page_size, 0, 140ULL, (cudaStream_t)0);
    nvfolio_cuda_xfer_t seed_xfers[8];
    for (uint64_t i = 0; i < num_pages; i++) {
        seed_xfers[i].page_idx = i;
        seed_xfers[i].dev_ptr = (uint8_t *)d_scratch + (size_t)i * page_size;
    }
    nvfolio_cuda_batch_t *bs = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx, seed_xfers, num_pages, &bs) == 0,
               "2C seed store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, bs) == 0, "2C seed wait failed");
    nvfolio_cuda_release_batch(ctx, bs);

    nvfolio_cuda_xfer_t delay_xfers[128];
    for (size_t i = 0; i < delay_pages; i++) {
        delay_xfers[i].page_idx = 4 + (i % 4);
        delay_xfers[i].dev_ptr = (uint8_t *)d_scratch + i * page_size;
    }

    /* Part A: Race mark_dirty(0) / release(0) during pool_warm({0, 2}) dirty victim writeback. */
    uint64_t mid_wb_checks = 0;
    for (int attempt = 0; attempt < 8 && mid_wb_checks == 0; attempt++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &ptr) == 0, "2C acq(0) failed");
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "2C rel(0) failed");
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 1, &ptr) == 0, "2C acq(1,w) failed");
        launch_fill((uint64_t *)ptr, 1, page_size, 1, 141ULL + (uint64_t)attempt, (cudaStream_t)0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == 0, "2C rel(1) failed");

        CHECK_COND(nvfolio_cuda_pool_mark_dirty(ctx, 0) == -EINVAL, "2C base md(0) must fail");
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == -EINVAL, "2C base rel(0) must fail");

        nvfolio_cuda_batch_t *b_d1 = NULL, *b_d2 = NULL;
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d1) == 0,
                   "2C delay load 1 failed");
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d2) == 0,
                   "2C delay load 2 failed");

        nvfolio_cuda_stats_t s0;
        CHECK_COND(nvfolio_cuda_get_stats(ctx, &s0) == 0, "2C stats0 failed");

        t2c_warm_arg_t warg;
        memset(&warg, 0, sizeof(warg));
        warg.ctx = ctx;
        warg.pages[0] = 0;
        warg.pages[1] = 2;
        pthread_t thr;
        CHECK_COND(pthread_create(&thr, NULL, t2c_warm_thread, &warg) == 0,
                   "2C warm pthread_create failed");

        while (!__atomic_load_n(&warg.done, __ATOMIC_ACQUIRE)) {
            nvfolio_cuda_stats_t sm;
            CHECK_COND(nvfolio_cuda_get_stats(ctx, &sm) == 0, "2C stats mid failed");
            int in_wb = (sm.stores_submitted > s0.stores_submitted &&
                         sm.pool_dirty_writebacks == s0.pool_dirty_writebacks);
            int rmd = nvfolio_cuda_pool_mark_dirty(ctx, 0);
            int rrel = nvfolio_cuda_pool_release(ctx, 0);
            CHECK_COND(rmd == -EINVAL,
                       "2C FAIL: unacquired mark_dirty(0) returned %d during warm writeback!", rmd);
            CHECK_COND(rrel == -EINVAL,
                       "2C FAIL: unacquired release(0) returned %d during warm writeback!", rrel);
            if (in_wb) mid_wb_checks++;
            sched_yield();
        }
        CHECK_COND(pthread_join(thr, NULL) == 0, "2C warm pthread_join failed");
        CHECK_COND(warg.rc == 0, "2C pool_warm({0,2}) failed rc=%d", warg.rc);
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d1) == 0, "2C delay 1 wait failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d2) == 0, "2C delay 2 wait failed");
        nvfolio_cuda_release_batch(ctx, b_d1);
        nvfolio_cuda_release_batch(ctx, b_d2);
    }
    CHECK_COND(mid_wb_checks >= 1,
               "2C test failed to observe mid-warm-writeback window (vacuous)");

    /* Verify BOTH slots in the 2-slot pool remain evictable (zero pin_count underflow/wedge). */
    void *p3 = NULL, *p4 = NULL;
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 3, 0, &p3) == 0 && p3 != NULL,
               "2C post-warm acquire(3) failed");
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 4, 0, &p4) == 0 && p4 != NULL,
               "2C post-warm acquire(4) failed (slot wedged with -ENOSPC?)");
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    launch_verify((const uint64_t *)p3, 1, page_size, 3, 140ULL, d_errs, (cudaStream_t)0);
    launch_verify((const uint64_t *)p4, 1, page_size, 4, 140ULL, d_errs, (cudaStream_t)0);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "2C post-warm verify had %llu mismatches", h_errs);
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 3) == 0, "2C rel(3) failed");
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 4) == 0, "2C rel(4) failed");

    /* Part B (sibling): Race mark_dirty/release during nvfolio_cuda_pool_flush writeback. */
    uint64_t mid_flush_checks = 0;
    for (int attempt = 0; attempt < 8 && mid_flush_checks == 0; attempt++) {
        void *p0 = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 1, &p0) == 0, "2C flush acq(0,w) failed");
        launch_fill((uint64_t *)p0, 1, page_size, 0, 145ULL + (uint64_t)attempt, (cudaStream_t)0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "2C flush rel(0) failed");

        nvfolio_cuda_batch_t *b_d1 = NULL, *b_d2 = NULL;
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d1) == 0,
                   "2C flush delay 1 failed");
        CHECK_COND(nvfolio_cuda_submit_load(ctx, delay_xfers, delay_pages, 0, &b_d2) == 0,
                   "2C flush delay 2 failed");

        nvfolio_cuda_stats_t s0;
        CHECK_COND(nvfolio_cuda_get_stats(ctx, &s0) == 0, "2C flush stats0 failed");

        t2c_flush_arg_t farg;
        memset(&farg, 0, sizeof(farg));
        farg.ctx = ctx;
        pthread_t thr;
        CHECK_COND(pthread_create(&thr, NULL, t2c_flush_thread, &farg) == 0,
                   "2C flush pthread_create failed");

        while (!__atomic_load_n(&farg.done, __ATOMIC_ACQUIRE)) {
            nvfolio_cuda_stats_t sm;
            CHECK_COND(nvfolio_cuda_get_stats(ctx, &sm) == 0, "2C flush stats mid failed");
            int in_fl = (sm.stores_submitted > s0.stores_submitted &&
                         sm.pool_dirty_writebacks == s0.pool_dirty_writebacks);
            int rmd = nvfolio_cuda_pool_mark_dirty(ctx, 0);
            int rrel = nvfolio_cuda_pool_release(ctx, 0);
            CHECK_COND(rmd == -EINVAL,
                       "2C FAIL: unacquired mark_dirty(0) returned %d during pool_flush!", rmd);
            CHECK_COND(rrel == -EINVAL,
                       "2C FAIL: unacquired release(0) returned %d during pool_flush!", rrel);
            if (in_fl) mid_flush_checks++;
            sched_yield();
        }
        CHECK_COND(pthread_join(thr, NULL) == 0, "2C flush pthread_join failed");
        CHECK_COND(farg.rc == 0, "2C pool_flush failed rc=%d", farg.rc);
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d1) == 0, "2C flush delay 1 wait failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, b_d2) == 0, "2C flush delay 2 wait failed");
        nvfolio_cuda_release_batch(ctx, b_d1);
        nvfolio_cuda_release_batch(ctx, b_d2);
    }
    CHECK_COND(mid_flush_checks >= 1,
               "2C test failed to observe mid-pool_flush window (vacuous)");

    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_scratch));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 14 (2C): internal_pin_count isolated from caller pin_count "
           "(warm_wb_checks=%" PRIu64 ", flush_wb_checks=%" PRIu64 ", zero slot wedge)\n",
           mid_wb_checks, mid_flush_checks);
}

/* ---------- Test 15 (Finding 2): pool_flush Preserves Dirty When Caller Holds Write Pin ---------- */

static void test_15_f2_pool_flush_preserves_dirty_while_pinned(const char *test_dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/nvfolio_cuda_t15_flush_pin.bin", test_dir);
    unlink(path);

    const size_t page_size = 65536u;
    const uint64_t num_pages = 8u;
    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_paths[0] = path;
    cfg.num_backing_files = 1;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = 2;
    cfg.queue_depth = 32;
    cfg.staging_slots = 8;
    cfg.unlink_on_close = 0;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T15 create failed");

    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    /* Acquire page 0 for_write, write version A (gen=150), flush WHILE still pinned,
     * then write version B (gen=151), release, force eviction via pages 1..3, and reopen! */
    void *p0 = NULL, *p1 = NULL, *p2 = NULL;
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 1, &p0) == 0 && p0 != NULL, "T15 acquire(0,w) failed");
    launch_fill((uint64_t *)p0, 1, page_size, 0, 150ULL, (cudaStream_t)0);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "T15 mid-pin pool_flush failed");

    /* Write version B AFTER flush while still holding the original write pin. */
    launch_fill((uint64_t *)p0, 1, page_size, 0, 151ULL, (cudaStream_t)0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "T15 release(0) failed");

    /* Force eviction of page 0 from 2-slot pool by acquiring pages 1 and 2. */
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 0, &p1) == 0, "T15 acquire(1) failed");
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 2, 0, &p2) == 0, "T15 acquire(2) failed");
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == 0, "T15 release(1) failed");
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 2) == 0, "T15 release(2) failed");
    CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "T15 final flush failed");
    nvfolio_cuda_destroy(ctx);

    /* Reopen backing file and verify page 0 persisted version B (151), NOT stale version A (150). */
    ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T15 reopen failed");
    CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0) == 0 && p0 != NULL, "T15 reopen acquire(0) failed");
    CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
    launch_verify((const uint64_t *)p0, 1, page_size, 0, 151ULL, d_errs, (cudaStream_t)0);
    unsigned long long h_errs = 0ULL;
    CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
    CHECK_COND(h_errs == 0ULL, "T15 FAIL: post-flush write lost on eviction (mismatches=%llu)", h_errs);
    CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "T15 reopen release(0) failed");

    CHECK_CUDA(cudaFree(d_errs));
    nvfolio_cuda_destroy(ctx);
    unlink(path);
    printf("[PASS] Test 15 (Finding 2): pool_flush preserves dirty flag while caller holds write pin\n");
}

/* ---------- Test 16 (Finding 3): Clean Slot Reuse Ordered After Caller Reader Kernels ---------- */

__global__ static void slow_verify_kernel(const uint64_t *buf, size_t n_words, uint64_t page_idx,
                                          uint64_t gen, long long wait_cycles, unsigned long long *errs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_words) return;
    /* Real GPU clock64() delay (cannot be optimized away by nvcc) so an unsynchronized
     * H2D refill into this slot will clobber buf before the read below executes. */
    long long t0 = clock64();
    while (clock64() - t0 < wait_cycles) {
    }
    uint64_t got = buf[idx];
    uint64_t exp = expected_word(page_idx, idx, gen);
    if (got != exp) {
        atomicAdd(errs, 1ULL);
    }
}

static void test_16_f3_pool_release_orders_slot_reuse(const char *test_dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/nvfolio_cuda_t16_release_order.bin", test_dir);
    unlink(path);

    const size_t page_size = 65536u;
    const size_t n_words = page_size / sizeof(uint64_t);
    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_paths[0] = path;
    cfg.num_backing_files = 1;
    cfg.num_pages = 4;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = 1; /* Single slot forces immediate clean reuse on next acquire! */
    cfg.queue_depth = 16;
    cfg.staging_slots = 4;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T16 create failed");

    uint64_t *d_seed = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_seed, 2 * page_size));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    launch_fill(d_seed, 2, page_size, 0, 160ULL, (cudaStream_t)0);
    nvfolio_cuda_xfer_t sxf[2] = {
        {0, d_seed},
        {1, (uint8_t *)d_seed + page_size},
    };
    nvfolio_cuda_batch_t *bs = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx, sxf, 2, &bs) == 0, "T16 seed store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, bs) == 0, "T16 seed wait failed");
    nvfolio_cuda_release_batch(ctx, bs);

    cudaStream_t user_stream = NULL;
    CHECK_CUDA(cudaStreamCreateWithFlags(&user_stream, cudaStreamNonBlocking));

    /* Test BOTH default stream (pool_release) and non-default stream (pool_release_on_stream). */
    for (int mode = 0; mode < 2; mode++) {
        cudaStream_t st = (mode == 0) ? (cudaStream_t)0 : user_stream;
        for (int iter = 0; iter < 8; iter++) {
            uint64_t pg_a = (uint64_t)(iter & 1);
            uint64_t pg_b = pg_a ^ 1ULL;
            void *pa = NULL, *pb = NULL;
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, pg_a, 0, &pa) == 0 && pa != NULL,
                       "T16 acquire(a) failed");
            CHECK_CUDA(cudaMemsetAsync(d_errs, 0, sizeof(*d_errs), st));
            int blocks = (int)((n_words + 255u) / 256u);
            slow_verify_kernel<<<blocks, 256, 0, st>>>((const uint64_t *)pa, n_words, pg_a, 160ULL,
                                                       8000000LL, d_errs);
            CHECK_CUDA(cudaGetLastError());

            /* Release WITHOUT cudaDeviceSynchronize() and immediately refill sole slot with pg_b! */
            if (mode == 0) {
                CHECK_COND(nvfolio_cuda_pool_release(ctx, pg_a) == 0, "T16 pool_release failed");
            } else {
                CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, pg_a, user_stream) == 0,
                           "T16 pool_release_on_stream failed");
            }
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, pg_b, 0, &pb) == 0 && pb != NULL,
                       "T16 acquire(b) reuse failed");
            CHECK_CUDA(cudaStreamSynchronize(st));
            unsigned long long h_errs = 0ULL;
            CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
            CHECK_COND(h_errs == 0ULL,
                       "T16 FAIL (mode=%d iter=%d): clean slot reuse clobbered in-flight reader (%llu errs)",
                       mode, iter, h_errs);
            CHECK_COND(nvfolio_cuda_pool_release(ctx, pg_b) == 0, "T16 release(b) failed");
        }
    }

    CHECK_CUDA(cudaStreamDestroy(user_stream));
    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_seed));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 16 (Finding 3): pool_release & pool_release_on_stream order clean slot reuse after reader kernels\n");
}

/* ---------- Test 17 (N1): Per-Slot Release Events Prevent Cross-Slot Head-of-Line Stall ---------- */

__global__ static void long_reader_ns_kernel(const uint64_t *buf, uint64_t wait_ns,
                                             unsigned long long *sink) {
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    uint64_t now = t0;
    while (now - t0 < wait_ns) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    }
    *sink = buf[0];
}

static void test_17_n1_per_slot_release_no_hol_stall(const char *test_dir) {
    char path[512];
    snprintf(path, sizeof(path), "%s/nvfolio_cuda_t17_no_hol.bin", test_dir);
    unlink(path);

    const size_t page_size = 65536u;
    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_paths[0] = path;
    cfg.num_backing_files = 1;
    cfg.num_pages = 4;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = 2;
    cfg.queue_depth = 16;
    cfg.staging_slots = 4;
    cfg.unlink_on_close = 1;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T17 create failed");

    uint64_t *d_buf = NULL;
    unsigned long long *d_sink = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_buf, page_size));
    CHECK_CUDA(cudaMalloc((void **)&d_sink, sizeof(*d_sink)));
    CHECK_CUDA(cudaMemset(d_buf, 0x5A, page_size));

    /* Warm up long_reader_ns_kernel before timed measurement so lazy CUDA module load cannot mask a stall. */
    long_reader_ns_kernel<<<1, 1>>>((const uint64_t *)d_buf, 10000ULL, d_sink);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaStream_t sa = NULL, sb = NULL;
    CHECK_CUDA(cudaStreamCreateWithFlags(&sa, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));

    double max_reuse_s = 0.0, max_plain_s = 0.0;
    for (int round = 0; round < 2; round++) {
        void *p0 = NULL, *p1 = NULL, *p0b = NULL, *p2 = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0) == 0, "T17 acquire(0) failed");
        /* Launch a 400 ms reader on page 0 on stream sa and release stream-ordered. */
        long_reader_ns_kernel<<<1, 1, 0, sa>>>((const uint64_t *)p0, 400000000ULL, d_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 0, sa) == 0, "T17 release(0, sa) failed");

        /* Page 1 runs a trivial fast kernel on stream sb, releases, and completes immediately. */
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 0, &p1) == 0, "T17 acquire(1) failed");
        long_reader_ns_kernel<<<1, 1, 0, sb>>>((const uint64_t *)p1, 1000ULL, d_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 1, sb) == 0, "T17 release(1, sb) failed");
        CHECK_CUDA(cudaStreamSynchronize(sb));

        /* Touch page 0 so page 1 is LRU victim while page 0's 400 ms reader is still running. */
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0b) == 0, "T17 reacquire(0) failed");
        CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 0, sa) == 0, "T17 rerelease(0, sa) failed");

        /* Reuse page 1's slot for page 2: MUST NOT wait behind stream sa's 400 ms job! */
        double t0 = now_sec();
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 2, 0, &p2) == 0 && p2 == p1,
                   "T17 acquire(2) failed or did not reuse page 1's slot");
        double reuse_s = now_sec() - t0;
        if (reuse_s > max_reuse_s) max_reuse_s = reuse_s;

        /* Plain load of page 3 MUST ALSO NOT stall behind stream sa! */
        nvfolio_cuda_xfer_t lx = {3, d_buf};
        nvfolio_cuda_batch_t *lb = NULL;
        double t1 = now_sec();
        CHECK_COND(nvfolio_cuda_submit_load(ctx, &lx, 1, 0, &lb) == 0, "T17 submit_load(3) failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, lb) == 0, "T17 wait_batch(3) failed");
        double plain_s = now_sec() - t1;
        nvfolio_cuda_release_batch(ctx, lb);
        if (plain_s > max_plain_s) max_plain_s = plain_s;

        CHECK_COND(nvfolio_cuda_pool_release(ctx, 2) == 0, "T17 release(2) failed");
        CHECK_CUDA(cudaStreamSynchronize(sa));

        CHECK_COND(reuse_s < 0.15,
                   "T17 FAIL (round=%d): unrelated slot reuse stalled behind 400ms job (%.3f s)!",
                   round, reuse_s);
        CHECK_COND(plain_s < 0.15,
                   "T17 FAIL (round=%d): unrelated plain load stalled behind 400ms job (%.3f s)!",
                   round, plain_s);
    }

    CHECK_CUDA(cudaStreamDestroy(sa));
    CHECK_CUDA(cudaStreamDestroy(sb));
    CHECK_CUDA(cudaFree(d_sink));
    CHECK_CUDA(cudaFree(d_buf));
    nvfolio_cuda_destroy(ctx);
    printf("[PASS] Test 17 (N1): per-slot release events isolate unrelated loads from 400ms reader "
           "(max_reuse=%.1f ms, max_plain=%.1f ms)\n",
           max_reuse_s * 1e3, max_plain_s * 1e3);
}

/* ---------- Test 18 (N5 + N6 + N7): Per-Thread Stream ID, Dirty Eviction Stream-0 Isolation, Concurrent Flush ---------- */

__global__ static void timed_verify_ns_kernel(const uint64_t *buf, size_t n_words, uint64_t page_idx,
                                              uint64_t gen, uint64_t wait_ns, unsigned long long *errs) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_words) return;
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    uint64_t now = t0;
    while (now - t0 < wait_ns) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    }
    uint64_t got = buf[idx];
    uint64_t exp = expected_word(page_idx, idx, gen);
    if (got != exp) {
        atomicAdd(errs, 1ULL);
    }
}

__global__ static void delayed_fill_ns_kernel(uint64_t *buf, size_t n_words, uint64_t page_idx,
                                              uint64_t gen, uint64_t wait_ns) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_words) return;
    uint64_t t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    uint64_t now = t0;
    while (now - t0 < wait_ns) {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    }
    buf[idx] = expected_word(page_idx, idx, gen);
}

typedef struct {
    nvfolio_cuda_t *ctx;
    cudaStream_t st;
    uint64_t delay_ns;
    unsigned long long *d_errs;
    sem_t *post_after_release;
    sem_t *wait_before_sync;
    int rc;
} n5_reader_arg_t;

static void *n5_per_thread_reader(void *p) {
    n5_reader_arg_t *a = (n5_reader_arg_t *)p;
    const size_t page_size = 65536u;
    const size_t n_words = page_size / sizeof(uint64_t);
    void *pp = NULL;
    CHECK_CUDA(cudaMemsetAsync(a->d_errs, 0, sizeof(*a->d_errs), a->st));
    a->rc = nvfolio_cuda_pool_acquire(a->ctx, 0, 0, &pp);
    if (a->rc == 0) {
        timed_verify_ns_kernel<<<(unsigned)((n_words + 255u) / 256u), 256, 0, a->st>>>(
            (const uint64_t *)pp, n_words, 0, 180ULL, a->delay_ns, a->d_errs);
        CHECK_CUDA(cudaGetLastError());
        a->rc = nvfolio_cuda_pool_release_on_stream(a->ctx, 0, a->st);
    }
    if (!a->wait_before_sync) CHECK_CUDA(cudaStreamSynchronize(a->st));
    sem_post(a->post_after_release);
    if (a->wait_before_sync) {
        sem_wait(a->wait_before_sync);
        CHECK_CUDA(cudaStreamSynchronize(a->st));
    }
    return NULL;
}

#if defined(NVFOLIO_TEST_HOOKS) && NVFOLIO_TEST_HOOKS
extern "C" void nvfolio_cuda_test_set_flush_delay_ns(uint64_t delay_ns);
#endif

typedef struct {
    nvfolio_cuda_t *ctx;
    const char *path;
    size_t page_size;
    int rc;
    double elapsed_s;
    uint64_t got_w0;
    uint64_t got_wlast;
    int pread_ok;
} n6_flush_arg_t;

static void *n6_flush_worker(void *p) {
    n6_flush_arg_t *a = (n6_flush_arg_t *)p;
    double t0 = now_sec();
    a->rc = nvfolio_cuda_pool_flush(a->ctx);
    a->elapsed_s = now_sec() - t0;
    a->pread_ok = 0;
    a->got_w0 = 0;
    a->got_wlast = 0;
    int fd = open(a->path, O_RDONLY);
    if (fd >= 0) {
        uint64_t w0 = 0, wl = 0;
        ssize_t r0 = pread(fd, &w0, sizeof(w0), 0);
        ssize_t rl = pread(fd, &wl, sizeof(wl), (off_t)(a->page_size - sizeof(wl)));
        close(fd);
        if (r0 == (ssize_t)sizeof(w0) && rl == (ssize_t)sizeof(wl)) {
            a->got_w0 = w0;
            a->got_wlast = wl;
            a->pread_ok = 1;
        }
    }
    return NULL;
}

static void test_18_n5_n6_n7_stream_id_flush_and_dirty_isolation(const char *test_dir) {
    const size_t page_size = 65536u;
    const size_t n_words = page_size / sizeof(uint64_t);

    /* Part A (N5): Two threads releasing page 0 on cudaStreamPerThread (identical handle, distinct streams). */
    {
        char path[512];
        make_test_path(path, sizeof(path), test_dir, "t18_n5_per_thread");
        nvfolio_cuda_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.backing_path = path;
        cfg.num_pages = 2;
        cfg.page_size = page_size;
        cfg.vram_pool_pages = 1;
        cfg.staging_slots = 4;
        cfg.queue_depth = 16;
        cfg.unlink_on_close = 1;

        nvfolio_cuda_t *ctx = NULL;
        CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T18-A create failed");

        uint64_t *d_seed = NULL;
        unsigned long long *d_errs1 = NULL, *d_errs2 = NULL;
        CHECK_CUDA(cudaMalloc((void **)&d_seed, 2 * page_size));
        CHECK_CUDA(cudaMalloc((void **)&d_errs1, sizeof(*d_errs1)));
        CHECK_CUDA(cudaMalloc((void **)&d_errs2, sizeof(*d_errs2)));

        launch_fill(d_seed, 2, page_size, 0, 180ULL, (cudaStream_t)0);
        nvfolio_cuda_xfer_t sxf[2] = {{0, d_seed}, {1, (uint8_t *)d_seed + page_size}};
        nvfolio_cuda_batch_t *bs = NULL;
        CHECK_COND(nvfolio_cuda_submit_store(ctx, sxf, 2, &bs) == 0, "T18-A seed store failed");
        CHECK_COND(nvfolio_cuda_wait_batch(ctx, bs) == 0, "T18-A seed wait failed");
        nvfolio_cuda_release_batch(ctx, bs);

        /* Warm up kernel module before timed check so lazy load cannot mask a race. */
        timed_verify_ns_kernel<<<1, 1>>>((const uint64_t *)d_seed, 0, 0, 0ULL, 0ULL, d_errs1);
        CHECK_CUDA(cudaDeviceSynchronize());

        for (int round = 0; round < 3; round++) {
            sem_t t1_rel, t2_rel, main_done;
            sem_init(&t1_rel, 0, 0);
            sem_init(&t2_rel, 0, 0);
            sem_init(&main_done, 0, 0);
            n5_reader_arg_t a1 = {ctx, cudaStreamPerThread, 150000000ULL, d_errs1, &t1_rel, &main_done, -1};
            n5_reader_arg_t a2 = {ctx, cudaStreamPerThread, 0ULL, d_errs2, &t2_rel, NULL, -1};
            pthread_t th1, th2;
            CHECK_COND(pthread_create(&th1, NULL, n5_per_thread_reader, &a1) == 0, "T18-A th1 failed");
            sem_wait(&t1_rel);
            CHECK_COND(pthread_create(&th2, NULL, n5_per_thread_reader, &a2) == 0, "T18-A th2 failed");
            sem_wait(&t2_rel);

            void *p1 = NULL;
            double t0 = now_sec();
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 0, &p1) == 0 && p1 != NULL, "T18-A acquire(1) failed");
            double t_reuse = now_sec() - t0;
            sem_post(&main_done);
            pthread_join(th1, NULL);
            pthread_join(th2, NULL);

            unsigned long long e1 = 0, e2 = 0;
            CHECK_CUDA(cudaMemcpy(&e1, d_errs1, sizeof(e1), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&e2, d_errs2, sizeof(e2), cudaMemcpyDeviceToHost));
            CHECK_COND(a1.rc == 0 && a2.rc == 0 && e1 == 0ULL && e2 == 0ULL,
                       "T18-A FAIL (round=%d): cudaStreamPerThread alias clobbered reader (e1=%llu e2=%llu reuse=%.3fs)",
                       round, e1, e2, t_reuse);
            CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == 0, "T18-A release(1) failed");
            sem_destroy(&t1_rel);
            sem_destroy(&t2_rel);
            sem_destroy(&main_done);
        }

        /* Asymmetric slow-then-fast destroyed-stream ABA regression (catches pointer-reuse overwrite on old code). */
        CHECK_CUDA(cudaMemset(d_errs1, 0, sizeof(*d_errs1)));
        CHECK_CUDA(cudaMemset(d_errs2, 0, sizeof(*d_errs2)));
        CHECK_CUDA(cudaDeviceSynchronize());
        {
            cudaStream_t tmp_st0 = NULL, tmp_st1 = NULL;
            void *p0a = NULL, *p0b = NULL, *p1a = NULL;
            CHECK_CUDA(cudaStreamCreateWithFlags(&tmp_st0, cudaStreamNonBlocking));
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0a) == 0, "T18-A aba0 acquire(0) failed");
            timed_verify_ns_kernel<<<(unsigned)((n_words + 255u) / 256u), 256, 0, tmp_st0>>>(
                (const uint64_t *)p0a, n_words, 0, 180ULL, 150000000ULL, d_errs1);
            CHECK_CUDA(cudaGetLastError());
            CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 0, tmp_st0) == 0, "T18-A aba0 release failed");
            CHECK_CUDA(cudaStreamDestroy(tmp_st0));

            CHECK_CUDA(cudaStreamCreateWithFlags(&tmp_st1, cudaStreamNonBlocking));
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0b) == 0, "T18-A aba1 acquire(0) failed");
            timed_verify_ns_kernel<<<(unsigned)((n_words + 255u) / 256u), 256, 0, tmp_st1>>>(
                (const uint64_t *)p0b, n_words, 0, 180ULL, 0ULL, d_errs2);
            CHECK_CUDA(cudaGetLastError());
            CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 0, tmp_st1) == 0, "T18-A aba1 release failed");
            CHECK_CUDA(cudaStreamSynchronize(tmp_st1));
            CHECK_CUDA(cudaStreamDestroy(tmp_st1));

            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 0, &p1a) == 0, "T18-A aba refill(1) failed");
            CHECK_CUDA(cudaDeviceSynchronize());
            unsigned long long e_aba1 = 0, e_aba2 = 0;
            CHECK_CUDA(cudaMemcpy(&e_aba1, d_errs1, sizeof(e_aba1), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(&e_aba2, d_errs2, sizeof(e_aba2), cudaMemcpyDeviceToHost));
            CHECK_COND(e_aba1 == 0ULL && e_aba2 == 0ULL,
                       "T18-A FAIL: destroyed-stream ABA clobbered slow reader (e1=%llu e2=%llu)",
                       e_aba1, e_aba2);
            CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == 0, "T18-A aba release(1) failed");
        }

        /* Hot-slot completed-event reaping loop (race-free: single zero before loop + sync each completed stream). */
        CHECK_CUDA(cudaMemset(d_errs1, 0, sizeof(*d_errs1)));
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int iter = 0; iter < 16; iter++) {
            cudaStream_t tmp_st = NULL;
            CHECK_CUDA(cudaStreamCreateWithFlags(&tmp_st, cudaStreamNonBlocking));
            void *p0 = NULL;
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0) == 0, "T18-A reap acquire(0) failed");
            timed_verify_ns_kernel<<<(unsigned)((n_words + 255u) / 256u), 256, 0, tmp_st>>>(
                (const uint64_t *)p0, n_words, 0, 180ULL, 50000ULL, d_errs1);
            CHECK_CUDA(cudaGetLastError());
            CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 0, tmp_st) == 0, "T18-A reap release failed");
            CHECK_CUDA(cudaStreamSynchronize(tmp_st));
            CHECK_CUDA(cudaStreamDestroy(tmp_st));
        }
        void *p1b = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 0, &p1b) == 0, "T18-A reap refill(1) failed");
        CHECK_CUDA(cudaDeviceSynchronize());
        unsigned long long e_reap = 0;
        CHECK_CUDA(cudaMemcpy(&e_reap, d_errs1, sizeof(e_reap), cudaMemcpyDeviceToHost));
        CHECK_COND(e_reap == 0ULL, "T18-A FAIL: hot-slot reaping clobbered reader (%llu errs)", e_reap);
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == 0, "T18-A reap release(1) failed");

        CHECK_CUDA(cudaFree(d_errs2));
        CHECK_CUDA(cudaFree(d_errs1));
        CHECK_CUDA(cudaFree(d_seed));
        nvfolio_cuda_destroy(ctx);
    }

    /* Part B (N6): Two concurrent pool_flush() calls while a delayed writer kernel is in flight on non-blocking stream. */
    {
        char path[512];
        make_test_path(path, sizeof(path), test_dir, "t18_n6_conc_flush");
        unlink(path);
        nvfolio_cuda_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.backing_path = path;
        cfg.num_pages = 2;
        cfg.page_size = page_size;
        cfg.vram_pool_pages = 1;
        cfg.staging_slots = 4;
        cfg.queue_depth = 16;
        cfg.unlink_on_close = 0;

        nvfolio_cuda_t *ctx = NULL;
        CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T18-B create failed");

        unsigned long long *d_errs = NULL;
        CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));
        cudaStream_t sw = NULL;
        CHECK_CUDA(cudaStreamCreateWithFlags(&sw, cudaStreamNonBlocking));

        /* Warm up delayed_fill_ns_kernel. */
        void *p0 = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 1, &p0) == 0, "T18-B warmup acquire failed");
        delayed_fill_ns_kernel<<<(unsigned)((n_words + 255u) / 256u), 256, 0, sw>>>(
            (uint64_t *)p0, n_words, 0, 181ULL, 10000ULL);
        CHECK_CUDA(cudaGetLastError());
        CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 0, sw) == 0, "T18-B warmup release failed");
        CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "T18-B warmup flush failed");

#if defined(NVFOLIO_TEST_HOOKS) && NVFOLIO_TEST_HOOKS
        /* Widen the post-unlock preemption window (30ms) so an unserialized sibling flusher
         * deterministically overtakes Flusher 1 if ctx->flushing serialization regresses. */
        nvfolio_cuda_test_set_flush_delay_ns(30000000ULL);
#endif
        for (int round = 0; round < 4; round++) {
            uint64_t gen = 182ULL + (uint64_t)round;
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 1, &p0) == 0, "T18-B acquire(0) failed");
            /* Launch 80 ms delayed writer on sw, release immediately, then race two concurrent pool_flush() threads. */
            delayed_fill_ns_kernel<<<(unsigned)((n_words + 255u) / 256u), 256, 0, sw>>>(
                (uint64_t *)p0, n_words, 0, gen, 80000000ULL);
            CHECK_CUDA(cudaGetLastError());
            CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 0, sw) == 0, "T18-B release(0, sw) failed");

            n6_flush_arg_t f1 = {ctx, path, page_size, -1, 0.0, 0ULL, 0ULL, 0};
            n6_flush_arg_t f2 = {ctx, path, page_size, -1, 0.0, 0ULL, 0ULL, 0};
            pthread_t tf1, tf2;
            CHECK_COND(pthread_create(&tf1, NULL, n6_flush_worker, &f1) == 0, "T18-B tf1 failed");
            CHECK_COND(pthread_create(&tf2, NULL, n6_flush_worker, &f2) == 0, "T18-B tf2 failed");
            pthread_join(tf1, NULL);
            pthread_join(tf2, NULL);
            uint64_t exp_w0 = expected_word(0, 0, gen);
            uint64_t exp_wl = expected_word(0, n_words - 1u, gen);
            CHECK_COND(f1.rc == 0 && f2.rc == 0, "T18-B flush rc failed (%d/%d)", f1.rc, f2.rc);
            CHECK_COND(f1.elapsed_s >= 0.05 && f2.elapsed_s >= 0.05,
                       "T18-B FAIL (round=%d): flusher returned before 80ms writer completed (f1=%.3fs f2=%.3fs)",
                       round, f1.elapsed_s, f2.elapsed_s);
            CHECK_COND(f1.pread_ok && f2.pread_ok &&
                       f1.got_w0 == exp_w0 && f1.got_wlast == exp_wl &&
                       f2.got_w0 == exp_w0 && f2.got_wlast == exp_wl,
                       "T18-B FAIL (round=%d): flusher observed stale/torn NVMe upon return "
                       "(f1=%d/%#llx/%#llx f2=%d/%#llx/%#llx exp=%#llx/%#llx)",
                       round, f1.pread_ok, (unsigned long long)f1.got_w0, (unsigned long long)f1.got_wlast,
                       f2.pread_ok, (unsigned long long)f2.got_w0, (unsigned long long)f2.got_wlast,
                       (unsigned long long)exp_w0, (unsigned long long)exp_wl);

            /* Force clean eviction by acquiring page 1, then reload page 0 from NVMe and verify exact gen. */
            void *p1 = NULL;
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 0, &p1) == 0, "T18-B evict via acquire(1) failed");
            CHECK_COND(nvfolio_cuda_pool_release(ctx, 1) == 0, "T18-B release(1) failed");
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0) == 0, "T18-B reload(0) failed");
            CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
            launch_verify((const uint64_t *)p0, 1, page_size, 0, gen, d_errs, (cudaStream_t)0);
            unsigned long long h_errs = 0;
            CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
            CHECK_COND(h_errs == 0ULL, "T18-B FAIL (round=%d): concurrent flush wrote stale/torn data (%llu errs)",
                       round, h_errs);
            CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "T18-B release(0) failed");
        }
#if defined(NVFOLIO_TEST_HOOKS) && NVFOLIO_TEST_HOOKS
        nvfolio_cuda_test_set_flush_delay_ns(0ULL);
#endif

        CHECK_CUDA(cudaStreamDestroy(sw));
        CHECK_CUDA(cudaFree(d_errs));
        nvfolio_cuda_destroy(ctx);
        unlink(path);
    }

    /* Part C (N7): Dirty eviction of a non-blocking stream slot must NOT stall behind a 300ms job on Stream 0. */
    {
        char path[512];
        make_test_path(path, sizeof(path), test_dir, "t18_n7_dirty_stream0");
        nvfolio_cuda_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.backing_path = path;
        cfg.num_pages = 3;
        cfg.page_size = page_size;
        cfg.vram_pool_pages = 2;
        cfg.staging_slots = 4;
        cfg.queue_depth = 16;
        cfg.unlink_on_close = 1;

        nvfolio_cuda_t *ctx = NULL;
        CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T18-C create failed");

        unsigned long long *d_sink = NULL;
        CHECK_CUDA(cudaMalloc((void **)&d_sink, sizeof(*d_sink)));
        cudaStream_t sb = NULL;
        CHECK_CUDA(cudaStreamCreateWithFlags(&sb, cudaStreamNonBlocking));

        /* Warm up kernels before timing. */
        void *p0 = NULL, *p1 = NULL, *p0b = NULL, *p2 = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0) == 0, "T18-C warm acquire(0) failed");
        long_reader_ns_kernel<<<1, 1>>>((const uint64_t *)p0, 10000ULL, d_sink);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "T18-C warm release(0) failed");

        /* Dirty page 1 on non-blocking stream sb and finish sb cleanly. */
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 1, 1, &p1) == 0, "T18-C acquire(1,w) failed");
        launch_fill((uint64_t *)p1, 1, page_size, 1, 189ULL, sb);
        CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, 1, sb) == 0, "T18-C release(1,sb) failed");
        CHECK_CUDA(cudaStreamSynchronize(sb));

        /* Launch 300ms job on default Stream 0 reading page 0 (also makes page 0 MRU so page 1 is LRU victim). */
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 0, 0, &p0b) == 0, "T18-C acquire(0) failed");
        long_reader_ns_kernel<<<1, 1, 0, (cudaStream_t)0>>>((const uint64_t *)p0b, 300000000ULL, d_sink);
        CHECK_CUDA(cudaGetLastError());
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 0) == 0, "T18-C release(0,s0) failed");

        /* Evict dirty page 1 to load page 2: MUST NOT stall behind Stream 0's 300ms job! */
        double t0 = now_sec();
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, 2, 0, &p2) == 0 && p2 == p1,
                   "T18-C acquire(2) failed or did not evict dirty page 1");
        double dirty_evict_s = now_sec() - t0;
        CHECK_COND(nvfolio_cuda_pool_release(ctx, 2) == 0, "T18-C release(2) failed");
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_COND(dirty_evict_s < 0.12,
                   "T18-C FAIL: dirty non-blocking-stream eviction stalled behind Stream 0 (%.3f s)",
                   dirty_evict_s);

        CHECK_CUDA(cudaStreamDestroy(sb));
        CHECK_CUDA(cudaFree(d_sink));
        nvfolio_cuda_destroy(ctx);
        printf("[PASS] Test 18 (N5+N6+N7): cudaStreamPerThread ID isolation, concurrent flush serialization, "
               "and dirty eviction Stream-0 isolation (dirty_evict=%.1f ms)\n", dirty_evict_s * 1e3);
    }
}

/* ---------- Test 19 (Stateful Property Fuzzer with Independent Host Reference Oracle) ---------- */

static uint64_t prop_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void test_19_stateful_property_fuzzer(const char *test_dir) {
    const size_t page_size = 65536u;
    const size_t n_words = page_size / sizeof(uint64_t);
    const uint64_t num_pages = 6;
    const uint64_t pool_slots = 2;

    char path[512];
    make_test_path(path, sizeof(path), test_dir, "t19_prop_fuzz");
    unlink(path);

    nvfolio_cuda_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.backing_path = path;
    cfg.num_pages = num_pages;
    cfg.page_size = page_size;
    cfg.vram_pool_pages = pool_slots;
    cfg.staging_slots = 4;
    cfg.queue_depth = 16;
    cfg.unlink_on_close = 0;

    nvfolio_cuda_t *ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T19 create failed");

    /* Independent host reference oracle tracking ground-truth generation of every page. */
    uint64_t oracle_gen[6];
    uint64_t *d_seed = NULL;
    unsigned long long *d_errs = NULL;
    CHECK_CUDA(cudaMalloc((void **)&d_seed, num_pages * page_size));
    CHECK_CUDA(cudaMalloc((void **)&d_errs, sizeof(*d_errs)));

    nvfolio_cuda_xfer_t sxf[6];
    for (uint64_t p = 0; p < num_pages; p++) {
        oracle_gen[p] = 1000ULL + p;
        launch_fill((uint64_t *)((uint8_t *)d_seed + (size_t)p * page_size), 1, page_size, p,
                    oracle_gen[p], (cudaStream_t)0);
        sxf[p].page_idx = p;
        sxf[p].dev_ptr = (uint8_t *)d_seed + (size_t)p * page_size;
    }
    nvfolio_cuda_batch_t *bs = NULL;
    CHECK_COND(nvfolio_cuda_submit_store(ctx, sxf, num_pages, &bs) == 0, "T19 seed store failed");
    CHECK_COND(nvfolio_cuda_wait_batch(ctx, bs) == 0, "T19 seed wait failed");
    nvfolio_cuda_release_batch(ctx, bs);

    cudaStream_t s_nb1 = NULL, s_nb2 = NULL, s_blk = NULL;
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_nb1, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_nb2, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreate(&s_blk));
    cudaStream_t stream_table[5] = {(cudaStream_t)0, cudaStreamLegacy, cudaStreamPerThread, s_nb1, s_nb2};
    /* Per-page caller-side write-completion event orders cross-stream cache hits on a resident page
     * (per API contract), while leaving all slot eviction, slot reuse, and writeback fencing to nvfolio_cuda. */
    cudaEvent_t last_wr_ev[6];
    int has_wr_ev[6] = {0, 0, 0, 0, 0, 0};
    for (uint64_t p = 0; p < num_pages; p++) {
        CHECK_CUDA(cudaEventCreateWithFlags(&last_wr_ev[p], cudaEventDisableTiming));
    }

    uint64_t rng = 0x20261207c0defaceULL;
    uint64_t next_gen = 2000ULL;
    uint64_t ops_read = 0, ops_write = 0, ops_flush = 0, ops_warm = 0, ops_aba_pinned_flush = 0;

    for (int step = 0; step < 120; step++) {
        uint64_t r = prop_splitmix64(&rng);
        uint64_t op = r % 10ULL;
        uint64_t pg = (r >> 8) % num_pages;
        cudaStream_t st = stream_table[(r >> 16) % 5ULL];

        if (op <= 3ULL) {
            /* Async read on random stream (including cudaStreamPerThread and non-blocking), immediate release. */
            void *ptr = NULL;
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, pg, 0, &ptr) == 0 && ptr != NULL,
                       "T19 step=%d acquire read(%llu) failed", step, (unsigned long long)pg);
            if (has_wr_ev[pg]) CHECK_CUDA(cudaStreamWaitEvent(st, last_wr_ev[pg], 0));
            CHECK_CUDA(cudaMemsetAsync(d_errs, 0, sizeof(*d_errs), st));
            timed_verify_ns_kernel<<<(unsigned)((n_words + 255u) / 256u), 256, 0, st>>>(
                (const uint64_t *)ptr, n_words, pg, oracle_gen[pg], 200000ULL, d_errs);
            CHECK_CUDA(cudaGetLastError());
            CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, pg, st) == 0,
                       "T19 step=%d release read(%llu) failed", step, (unsigned long long)pg);
            /* Immediately force reuse on another page before synchronizing st! */
            uint64_t pg2 = (pg + 1ULL + ((r >> 24) % (num_pages - 1ULL))) % num_pages;
            void *ptr2 = NULL;
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, pg2, 0, &ptr2) == 0, "T19 step=%d force reuse failed", step);
            CHECK_CUDA(cudaStreamSynchronize(st));
            unsigned long long h_errs = 0;
            CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
            CHECK_COND(h_errs == 0ULL, "T19 FAIL step=%d read(%llu) clobbered (%llu errs)",
                       step, (unsigned long long)pg, h_errs);
            CHECK_COND(nvfolio_cuda_pool_release(ctx, pg2) == 0, "T19 step=%d release reuse failed", step);
            ops_read++;
        } else if (op <= 6ULL) {
            /* Async write on random stream (optionally ephemeral destroyed stream), update oracle. */
            int ephemeral = ((r >> 32) & 1ULL) != 0ULL;
            cudaStream_t wst = st;
            if (ephemeral) CHECK_CUDA(cudaStreamCreateWithFlags(&wst, cudaStreamNonBlocking));
            void *ptr = NULL;
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, pg, 1, &ptr) == 0 && ptr != NULL,
                       "T19 step=%d acquire write(%llu) failed", step, (unsigned long long)pg);
            if (has_wr_ev[pg]) CHECK_CUDA(cudaStreamWaitEvent(wst, last_wr_ev[pg], 0));
            uint64_t g = next_gen++;
            delayed_fill_ns_kernel<<<(unsigned)((n_words + 255u) / 256u), 256, 0, wst>>>(
                (uint64_t *)ptr, n_words, pg, g, 150000ULL);
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaEventRecord(last_wr_ev[pg], wst));
            has_wr_ev[pg] = 1;
            oracle_gen[pg] = g;
            CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, pg, wst) == 0,
                       "T19 step=%d release write(%llu) failed", step, (unsigned long long)pg);
            if (ephemeral) CHECK_CUDA(cudaStreamDestroy(wst));
            ops_write++;
        } else if (op == 7ULL) {
            /* ABA pinned write -> flush -> second write without releasing -> release -> evict. */
            void *ptr = NULL;
            CHECK_COND(nvfolio_cuda_pool_acquire(ctx, pg, 1, &ptr) == 0, "T19 aba acquire failed");
            if (has_wr_ev[pg]) CHECK_CUDA(cudaStreamWaitEvent(s_blk, last_wr_ev[pg], 0));
            uint64_t g1 = next_gen++;
            launch_fill((uint64_t *)ptr, 1, page_size, pg, g1, s_blk);
            CHECK_CUDA(cudaStreamSynchronize(s_blk));
            CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "T19 aba flush while pinned failed");
            uint64_t g2 = next_gen++;
            launch_fill((uint64_t *)ptr, 1, page_size, pg, g2, s_nb1);
            CHECK_CUDA(cudaEventRecord(last_wr_ev[pg], s_nb1));
            has_wr_ev[pg] = 1;
            oracle_gen[pg] = g2;
            CHECK_COND(nvfolio_cuda_pool_release_on_stream(ctx, pg, s_nb1) == 0, "T19 aba release failed");
            ops_aba_pinned_flush++;
        } else if (op == 8ULL) {
            CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "T19 step=%d flush failed", step);
            ops_flush++;
        } else {
            uint64_t wpages[2] = {pg, (pg + 2ULL) % num_pages};
            CHECK_COND(nvfolio_cuda_pool_warm(ctx, wpages, 2) == 0, "T19 step=%d warm failed", step);
            ops_warm++;
        }
    }

    CHECK_COND(nvfolio_cuda_pool_flush(ctx) == 0, "T19 final flush failed");
    for (uint64_t p = 0; p < num_pages; p++) {
        CHECK_CUDA(cudaEventDestroy(last_wr_ev[p]));
    }
    nvfolio_cuda_destroy(ctx);

    /* Reopen backing file cold and verify ALL 6 pages match independent host reference oracle byte-for-byte! */
    ctx = NULL;
    CHECK_COND(nvfolio_cuda_create(&cfg, &ctx) == 0 && ctx != NULL, "T19 reopen failed");
    for (uint64_t p = 0; p < num_pages; p++) {
        void *ptr = NULL;
        CHECK_COND(nvfolio_cuda_pool_acquire(ctx, p, 0, &ptr) == 0 && ptr != NULL,
                   "T19 verify acquire(%llu) failed", (unsigned long long)p);
        CHECK_CUDA(cudaMemset(d_errs, 0, sizeof(*d_errs)));
        launch_verify((const uint64_t *)ptr, 1, page_size, p, oracle_gen[p], d_errs, (cudaStream_t)0);
        unsigned long long h_errs = 0;
        CHECK_CUDA(cudaMemcpy(&h_errs, d_errs, sizeof(h_errs), cudaMemcpyDeviceToHost));
        CHECK_COND(h_errs == 0ULL, "T19 FAIL: reopened page %llu diverged from oracle gen=%llu (%llu errs)",
                   (unsigned long long)p, (unsigned long long)oracle_gen[p], h_errs);
        CHECK_COND(nvfolio_cuda_pool_release(ctx, p) == 0, "T19 verify release(%llu) failed", (unsigned long long)p);
    }

    nvfolio_cuda_stats_t st_final;
    CHECK_COND(nvfolio_cuda_get_stats(ctx, &st_final) == 0, "T19 stats failed");
    CHECK_COND(st_final.io_errors == 0 && st_final.cuda_errors == 0,
               "T19 unexpected errors: io=%llu cuda=%llu",
               (unsigned long long)st_final.io_errors, (unsigned long long)st_final.cuda_errors);

    CHECK_CUDA(cudaStreamDestroy(s_blk));
    CHECK_CUDA(cudaStreamDestroy(s_nb2));
    CHECK_CUDA(cudaStreamDestroy(s_nb1));
    CHECK_CUDA(cudaFree(d_errs));
    CHECK_CUDA(cudaFree(d_seed));
    nvfolio_cuda_destroy(ctx);
    unlink(path);
    printf("[PASS] Test 19 (Property Fuzzer): 120 stateful ops verified against independent oracle on reopen "
           "(rd=%" PRIu64 " wr=%" PRIu64 " fl=%" PRIu64 " warm=%" PRIu64 " aba=%" PRIu64 ", 0 errs)\n",
           ops_read, ops_write, ops_flush, ops_warm, ops_aba_pinned_flush);
}

int main(int argc, char **argv) {
    const char *test_dir = resolve_test_dir(argc, argv);

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("nvfolio-cuda test suite on GPU: %s (dir=%s, USE_CUFILE=%d)\n",
           prop.name, test_dir,
#ifdef NVFOLIO_CUDA_USE_CUFILE
           1
#else
           0
#endif
    );

    test_1_validation(test_dir);
    test_2_direct_stream_ordering(test_dir);
    test_3_persistence(test_dir);
    test_4_managed_pool(test_dir);
    test_5_overlap_and_striped_stress(test_dir);
    test_6_throughput_bench(test_dir);
#ifdef NVFOLIO_CUDA_USE_CUFILE
    test_7_cufile(test_dir);
#endif
    test_8_f3_load_error_dma_drain(test_dir);
    test_9_f1_pool_warm_hot_window(test_dir);
    test_10_f4_create_oom_transactional(test_dir);
    test_11_f8_release_during_loading(test_dir);
    test_12_2a_pool_warm_loading_eio(test_dir);
    test_13_2b_pool_warm_waits_evicting(test_dir);
    test_14_2c_internal_pin_isolation(test_dir);
    test_15_f2_pool_flush_preserves_dirty_while_pinned(test_dir);
    test_16_f3_pool_release_orders_slot_reuse(test_dir);
    test_17_n1_per_slot_release_no_hol_stall(test_dir);
    test_18_n5_n6_n7_stream_id_flush_and_dirty_isolation(test_dir);
    test_19_stateful_property_fuzzer(test_dir);

    CHECK_CUDA(cudaDeviceReset());
    printf("ALL nvfolio-cuda TESTS PASSED\n");
    return 0;
}
