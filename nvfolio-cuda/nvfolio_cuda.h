#ifndef NVFOLIO_CUDA_H
#define NVFOLIO_CUDA_H

#include <stddef.h>
#include <stdint.h>

#include <cuda_runtime.h>

#include "io_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Asynchronous NVMe <-> GPU VRAM folio tiering sidecar for nvfolio.
 * Supports O_DIRECT io_uring + pinned staging + CUDA streams/events (default)
 * and compile-time NVIDIA GPUDirect Storage (cuFile) with honest fallback.
 */

#define NVFOLIO_CUDA_DEFAULT_PAGE_SIZE     65536u
#define NVFOLIO_CUDA_DEFAULT_STAGING_SLOTS 16u
#define NVFOLIO_CUDA_DEFAULT_QUEUE_DEPTH   64u

/* prefer_cufile configuration modes. */
#define NVFOLIO_CUDA_CUFILE_OFF          0
#define NVFOLIO_CUDA_CUFILE_PREFER_GDS   1
#define NVFOLIO_CUDA_CUFILE_ALLOW_COMPAT 2

typedef struct nvfolio_cuda nvfolio_cuda_t;
typedef struct nvfolio_cuda_batch nvfolio_cuda_batch_t;

typedef enum {
    NVFOLIO_CUDA_BACKEND_PINNED_URING  = 0, /* O_DIRECT io_uring + pinned host staging */
    NVFOLIO_CUDA_BACKEND_CUFILE        = 1, /* Native GPUDirect Storage (nvidia-fs / P2PDMA) */
    NVFOLIO_CUDA_BACKEND_CUFILE_COMPAT = 2, /* cuFile POSIX compatibility mode (opt-in only) */
} nvfolio_cuda_backend_t;

typedef struct {
    const char *backing_path;                     /* Single backing path when num_backing_files == 0 */
    const char *backing_paths[IO_ENGINE_MAX_FILES]; /* 1..4 striped paths when num_backing_files > 0 */
    int num_backing_files;                        /* 0 = use backing_path; 1..4 = use backing_paths */
    uint64_t num_pages;                           /* Total backing folios (> 0) */
    size_t page_size;                             /* Folio size in bytes (0 -> 64 KiB; >=4096, 4 KiB-aligned) */
    uint32_t staging_slots;                       /* Pinned host staging ring depth (0 -> 16) */
    uint32_t queue_depth;                         /* io_uring SQ depth (0 -> 64) */
    uint64_t vram_pool_pages;                     /* 0 = direct-only; >0 = managed VRAM folio pool slots */
    int device_id;                                /* CUDA device ordinal (default 0) */
    int unlink_on_close;                          /* 0 = persistent (preserve existing); !=0 = ephemeral (zero & unlink) */
    int prefer_cufile;                            /* 0=off, 1=native GDS w/ fallback, 2=allow compat */
} nvfolio_cuda_config_t;

typedef struct {
    uint64_t page_idx; /* Backing folio index in [0, num_pages) */
    void *dev_ptr;     /* Caller GPU device pointer (>= page_size bytes) */
} nvfolio_cuda_xfer_t;

typedef struct {
    nvfolio_cuda_backend_t backend;
    uint64_t loads_submitted;
    uint64_t stores_submitted;
    uint64_t bytes_h2d;
    uint64_t bytes_d2h;
    uint64_t pool_hits;
    uint64_t pool_misses;
    uint64_t pool_evictions;
    uint64_t pool_dirty_writebacks;
    uint64_t io_errors;
    uint64_t cuda_errors;
} nvfolio_cuda_stats_t;

/*
 * Create a GPU/NVMe tiering context, open backing file(s), allocate pinned staging
 * (and optional VRAM pool), and start the single-issuer async I/O worker thread.
 * Returns 0 on success or negative -errno on failure (*out is NULL on failure).
 */
int nvfolio_cuda_create(const nvfolio_cuda_config_t *cfg, nvfolio_cuda_t **out);

/*
 * Drain queued async batches, synchronize internal transfer streams, release CUDA
 * and cuFile resources, and close (and optionally unlink) backing files.
 * Safe no-op on NULL; caller must release all retained batch handles first.
 */
void nvfolio_cuda_destroy(nvfolio_cuda_t *ctx);

/*
 * Asynchronously pipeline NVMe reads (IO_PRIO_PREFETCH if is_prefetch!=0 else
 * IO_PRIO_DEMAND) -> pinned staging -> VRAM H2D copy. Returns immediately.
 * If out_batch!=NULL, caller owns a handle to wait/poll/release; NULL cleans up internally.
 */
int nvfolio_cuda_submit_load(nvfolio_cuda_t *ctx,
                             const nvfolio_cuda_xfer_t *xfers,
                             size_t count,
                             int is_prefetch,
                             nvfolio_cuda_batch_t **out_batch);

/*
 * Asynchronously pipeline VRAM D2H copy (ordered after default stream 0) -> pinned
 * staging -> NVMe writes (IO_PRIO_WRITEBACK). Returns immediately.
 * If out_batch!=NULL, caller owns a handle to wait/poll/release; NULL cleans up internally.
 */
int nvfolio_cuda_submit_store(nvfolio_cuda_t *ctx,
                              const nvfolio_cuda_xfer_t *xfers,
                              size_t count,
                              nvfolio_cuda_batch_t **out_batch);

/*
 * Same as nvfolio_cuda_submit_store(), but orders D2H reads after prior GPU work on
 * src_stream (preventing WAR/RAW hazards against caller kernels on non-blocking streams).
 * Passing src_stream == NULL orders after default stream 0.
 */
int nvfolio_cuda_submit_store_on_stream(nvfolio_cuda_t *ctx,
                                        const nvfolio_cuda_xfer_t *xfers,
                                        size_t count,
                                        cudaStream_t src_stream,
                                        nvfolio_cuda_batch_t **out_batch);

/*
 * Non-blocking completion poll for a batch returned by submit_load/submit_store.
 * Returns 1 when both NVMe I/O and GPU copy finished, 0 if in progress, or < 0 (-errno).
 */
int nvfolio_cuda_poll_batch(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *batch);

/*
 * Block the host thread until both NVMe I/O and GPU transfer in batch complete.
 * Returns 0 on success or negative -errno if an I/O or CUDA error occurred.
 */
int nvfolio_cuda_wait_batch(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *batch);

/*
 * Order compute_stream to wait on batch's GPU transfer completion event via
 * cudaStreamWaitEvent() without blocking the host for PCIe transfer completion.
 * Returns 0 on success or negative -errno on error.
 */
int nvfolio_cuda_stream_wait_batch(nvfolio_cuda_t *ctx,
                                   nvfolio_cuda_batch_t *batch,
                                   cudaStream_t compute_stream);

/*
 * Release a caller-owned batch handle previously returned via out_batch.
 * Safe no-op on NULL; safe to call before or after the batch finishes.
 */
void nvfolio_cuda_release_batch(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *batch);

/*
 * Preload cold pages into free/evictable VRAM pool slots asynchronously at prefetch
 * priority, skipping already-resident or in-flight pages and refreshing LRU.
 * Sets *out_batch to NULL when no new NVMe loads are needed.
 */
int nvfolio_cuda_pool_prefetch_async(nvfolio_cuda_t *ctx,
                                     const uint64_t *pages,
                                     size_t count,
                                     nvfolio_cuda_batch_t **out_batch);

/*
 * Pin a folio in the managed VRAM pool (pin_count++), loading on miss and evicting
 * an unpinned LRU slot (with dirty NVMe writeback) if full.
 * Returns -ENOSPC if every pool slot is currently pinned, never corrupting pinned data.
 */
int nvfolio_cuda_pool_acquire(nvfolio_cuda_t *ctx,
                              uint64_t page_idx,
                              int for_write,
                              void **out_dev_ptr);

/*
 * Mark an acquired/resident VRAM pool folio dirty so future eviction or flush
 * writes its modified GPU bytes back to NVMe. Returns 0 or negative -errno.
 */
int nvfolio_cuda_pool_mark_dirty(nvfolio_cuda_t *ctx, uint64_t page_idx);

/*
 * Decrement pin_count on a previously acquired VRAM pool folio, making it eligible
 * for LRU eviction once pin_count reaches 0. Automatically orders subsequent clean
 * slot reuse and writeback after GPU work already queued on the legacy default CUDA
 * stream (0). Callers launching kernels on non-blocking streams, cudaStreamPerThread
 * (including --default-stream per-thread builds), or distinct streams MUST synchronize
 * or call nvfolio_cuda_pool_release_on_stream(). Returns -EINVAL if unpinned, -ENOENT if absent.
 */
int nvfolio_cuda_pool_release(nvfolio_cuda_t *ctx, uint64_t page_idx);

/*
 * Same as nvfolio_cuda_pool_release(), but orders subsequent slot reuse and writeback
 * after GPU work already queued on caller_stream (stream 0, cudaStreamPerThread, or any
 * caller stream). Per-slot fences are keyed by physical CUDA stream ID (cudaStreamGetId).
 * Note: libnvfolio_cuda is compiled in legacy default-stream mode, so callers compiled
 * with --default-stream per-thread MUST pass explicit cudaStreamPerThread rather than
 * literal (cudaStream_t)0 (which always names cudaStreamLegacy across the C ABI).
 */
int nvfolio_cuda_pool_release_on_stream(nvfolio_cuda_t *ctx,
                                        uint64_t page_idx,
                                        cudaStream_t caller_stream);

/*
 * Synchronously warm up to vram_pool_pages hot pages into the managed VRAM pool
 * at full async queue depth. Returns 0 on success or negative -errno on error.
 */
int nvfolio_cuda_pool_warm(nvfolio_cuda_t *ctx, const uint64_t *pages, size_t count);

/*
 * Write back all dirty VRAM pool slots to NVMe and call fdatasync() on all backing
 * files so updates survive close/reopen. Returns 0 or negative -errno on error.
 */
int nvfolio_cuda_pool_flush(nvfolio_cuda_t *ctx);

/*
 * Copy a snapshot of backend and transfer/pool statistics into *out_stats.
 * Returns 0 on success or -EINVAL on NULL arguments.
 */
int nvfolio_cuda_get_stats(const nvfolio_cuda_t *ctx, nvfolio_cuda_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* NVFOLIO_CUDA_H */
