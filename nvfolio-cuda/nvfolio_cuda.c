#define _GNU_SOURCE
#include "nvfolio_cuda.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef NVFOLIO_CUDA_USE_CUFILE
#include <cufile.h>
#endif

#define NVFOLIO_CUDA_MAX_PAGE_SIZE     0x7ffff000u
#define NVFOLIO_CUDA_MAX_QUEUE_DEPTH   16384u
#define NVFOLIO_CUDA_MAX_STAGING_SLOTS 1024u

typedef enum {
    STG_FREE     = 0,
    STG_IO_READ  = 1,
    STG_DMA_H2D  = 2,
    STG_DMA_D2H  = 3,
    STG_IO_WRITE = 4,
} staging_state_t;

typedef struct {
    staging_state_t state;
    cudaEvent_t ev;
    size_t xfer_idx;
    uint32_t byte_done;
} staging_slot_t;

typedef enum {
    POOL_SLOT_FREE     = 0,
    POOL_SLOT_LOADING  = 1,
    POOL_SLOT_RESIDENT = 2,
    POOL_SLOT_EVICTING = 3,
} pool_slot_state_t;

typedef struct {
    cudaEvent_t ev;
    unsigned long long stream_id;
    int has_stream_id;
} slot_rel_ev_t;

typedef struct {
    uint64_t page_idx;
    pool_slot_state_t state;
    uint32_t pin_count;
    uint32_t internal_pin_count; /* Internal pin (warm/prefetch/flush); isolated from caller pin_count */
    int dirty;
    uint64_t dirty_gen;
    nvfolio_cuda_batch_t *inflight_batch;
    slot_rel_ev_t *rel_evs;
    size_t rel_ev_cnt;
    size_t rel_ev_cap;
    int32_t lru_prev;
    int32_t lru_next;
    int32_t hash_next;
} pool_slot_t;

struct nvfolio_cuda_batch {
    nvfolio_cuda_t *owner;
    nvfolio_cuda_xfer_t *xfers;
    size_t count;
    int is_store;
    int is_prefetch;
    int has_src_event;
    int has_done_event;
    cudaEvent_t src_event;
    cudaEvent_t done_event;
    cudaEvent_t *wait_events; /* Per-slot release events owned by batch when owns_wait_events=1 */
    size_t wait_event_count;
    int owns_wait_events;
    int enqueued;
    int completed;
    int err;
    int caller_released;
    uint32_t refcount;
    struct nvfolio_cuda_batch *next;
};

struct nvfolio_cuda {
    nvfolio_cuda_backend_t backend;
    int device_id;
    int num_files;
    uint64_t num_pages;
    uint64_t stripe_pages;
    size_t page_size;
    uint32_t staging_slots_cnt;
    uint32_t queue_depth;
    uint32_t max_io_inflight;

    /* Owned by worker thread once started (SINGLE_ISSUER / DEFER_TASKRUN). */
    io_engine_t *eng;
    uint8_t *staging_base;
    size_t staging_bytes;
    staging_slot_t *stg_slots;
    uint32_t *h2d_ring;
    uint32_t h2d_ring_head;
    uint32_t h2d_ring_tail;
    uint32_t h2d_ring_cnt;
    uint32_t *d2h_ring;
    uint32_t d2h_ring_head;
    uint32_t d2h_ring_tail;
    uint32_t d2h_ring_cnt;

    cudaStream_t h2d_stream;
    cudaStream_t d2h_stream;
    cudaEvent_t last_h2d_event;
    int has_h2d_event;

    /* Leaf-locked free pool of cudaEventDisableTiming handles for per-slot release tracking. */
    pthread_mutex_t ev_pool_mu;
    cudaEvent_t *ev_free;
    size_t ev_free_cnt;
    size_t ev_free_cap;
    int ev_pool_destroying;

#ifdef NVFOLIO_CUDA_USE_CUFILE
    int cufile_active;
    int cufile_fds[IO_ENGINE_MAX_FILES];
    CUfileHandle_t cufile_handles[IO_ENGINE_MAX_FILES];
    int cufile_pool_registered;
#endif

    /* Async worker queue & batch completion sync. */
    pthread_mutex_t queue_mu;
    pthread_cond_t queue_cond;
    pthread_cond_t batch_cond;
    pthread_t worker_thread;
    int worker_started;
    int worker_ready;
    int worker_init_err;
    int stop_worker;
    nvfolio_cuda_batch_t *q_head;
    nvfolio_cuda_batch_t *q_tail;

    /* Managed VRAM folio pool (optional, when vram_pool_pages > 0). */
    pthread_mutex_t pool_mu;
    pthread_cond_t pool_cond;
    int shutting_down;
    int flushing;
    uint64_t vram_pool_pages;
    uint8_t *vram_pool_base;
    size_t vram_pool_bytes;
    pool_slot_t *pool_slots;
    int32_t *hash_buckets;
    size_t hash_mask;
    int32_t *free_stack;
    int32_t free_top;
    int32_t lru_head;
    int32_t lru_tail;

    /* Lock-free atomic stats counters. */
    uint64_t stat_loads_submitted;
    uint64_t stat_stores_submitted;
    uint64_t stat_bytes_h2d;
    uint64_t stat_bytes_d2h;
    uint64_t stat_pool_hits;
    uint64_t stat_pool_misses;
    uint64_t stat_pool_evictions;
    uint64_t stat_pool_dirty_writebacks;
    uint64_t stat_io_errors;
    uint64_t stat_cuda_errors;
};

/* ---------- Utility helpers ---------- */

typedef struct {
    int prev_dev;
    int switched;
} dev_guard_t;

static int cuda_err_to_errno(cudaError_t ce) {
    switch (ce) {
    case cudaSuccess:
        return 0;
    case cudaErrorMemoryAllocation:
        return -ENOMEM;
    case cudaErrorInvalidValue:
    case cudaErrorInvalidDevice:
    case cudaErrorInvalidDevicePointer:
    case cudaErrorInvalidMemcpyDirection:
    case cudaErrorInvalidResourceHandle:
        return -EINVAL;
    case cudaErrorNoDevice:
    case cudaErrorInsufficientDriver:
        return -ENODEV;
    case cudaErrorNotReady:
        return -EAGAIN;
    default:
        return -EIO;
    }
}

static int dev_guard_enter(int target_dev, dev_guard_t *g) {
    g->prev_dev = -1;
    g->switched = 0;
    int cur = -1;
    cudaError_t ce = cudaGetDevice(&cur);
    if (ce != cudaSuccess) {
        ce = cudaSetDevice(target_dev);
        return (ce == cudaSuccess) ? 0 : cuda_err_to_errno(ce);
    }
    if (cur != target_dev) {
        ce = cudaSetDevice(target_dev);
        if (ce != cudaSuccess) return cuda_err_to_errno(ce);
        g->prev_dev = cur;
        g->switched = 1;
    }
    return 0;
}

static void dev_guard_exit(const dev_guard_t *g) {
    if (g->switched && g->prev_dev >= 0) {
        (void)cudaSetDevice(g->prev_dev);
    }
}

static size_t next_pow2_sz(size_t v) {
    if (v <= 16u) return 16u;
    size_t p = 16u;
    while (p < v && p <= (SIZE_MAX >> 1)) p <<= 1;
    return p;
}

static inline uint64_t hash_page_idx(uint64_t pg) {
    pg ^= pg >> 33;
    pg *= 0xff51afd7ed558ccdULL;
    pg ^= pg >> 33;
    pg *= 0xc4ceb9fe1a85ec53ULL;
    pg ^= pg >> 33;
    return pg;
}

static inline uint8_t *staging_ptr(const nvfolio_cuda_t *ctx, uint32_t slot) {
    return ctx->staging_base + (size_t)slot * ctx->page_size;
}

static inline void *pool_slot_dev_ptr(const nvfolio_cuda_t *ctx, int32_t slot) {
    return (void *)(ctx->vram_pool_base + (size_t)slot * ctx->page_size);
}

/* Matches io_engine.c 128 KiB stripe mapping identically across backends. */
#ifdef NVFOLIO_CUDA_USE_CUFILE
static inline void map_page_location(const nvfolio_cuda_t *ctx, uint64_t pg,
                                     int *out_fi, uint64_t *out_file_off) {
    if (ctx->num_files <= 1) {
        *out_fi = 0;
        *out_file_off = pg * (uint64_t)ctx->page_size;
        return;
    }
    uint64_t sp = ctx->stripe_pages;
    uint64_t st = pg / sp;
    uint64_t in_st = pg % sp;
    *out_fi = (int)(st % (uint64_t)ctx->num_files);
    uint64_t local_st = st / (uint64_t)ctx->num_files;
    *out_file_off = (local_st * sp + in_st) * (uint64_t)ctx->page_size;
}
#endif

/* ---------- Optional static cuFile driver refcount & helpers ---------- */

#ifdef NVFOLIO_CUDA_USE_CUFILE
static pthread_mutex_t g_cufile_mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t g_cufile_refs = 0;

static int cufile_driver_acquire(void) {
    pthread_mutex_lock(&g_cufile_mu);
    if (g_cufile_refs == 0) {
        if (!getenv("CUFILE_ENV_PATH_JSON")) {
            (void)cuFileSetParameterString(CUFILE_PARAM_LOG_DIR, "/tmp");
        }
        CUfileError_t st = cuFileDriverOpen();
        if (st.err != CU_FILE_SUCCESS) {
            pthread_mutex_unlock(&g_cufile_mu);
            return -EOPNOTSUPP;
        }
    }
    g_cufile_refs++;
    pthread_mutex_unlock(&g_cufile_mu);
    return 0;
}

static void cufile_driver_release(void) {
    pthread_mutex_lock(&g_cufile_mu);
    if (g_cufile_refs > 0) {
        g_cufile_refs--;
        if (g_cufile_refs == 0) {
            (void)cuFileDriverClose();
        }
    }
    pthread_mutex_unlock(&g_cufile_mu);
}

static void cufile_teardown(nvfolio_cuda_t *ctx) {
    if (!ctx->cufile_active) return;
    if (ctx->cufile_pool_registered && ctx->vram_pool_base) {
        (void)cuFileBufDeregister(ctx->vram_pool_base);
        ctx->cufile_pool_registered = 0;
    }
    for (int i = 0; i < IO_ENGINE_MAX_FILES; i++) {
        if (ctx->cufile_handles[i]) {
            cuFileHandleDeregister(ctx->cufile_handles[i]);
            ctx->cufile_handles[i] = NULL;
        }
        if (ctx->cufile_fds[i] >= 0) {
            close(ctx->cufile_fds[i]);
            ctx->cufile_fds[i] = -1;
        }
    }
    cufile_driver_release();
    ctx->cufile_active = 0;
}

static void cufile_try_init(nvfolio_cuda_t *ctx, const char *const *paths, int prefer_cufile) {
    if (prefer_cufile == NVFOLIO_CUDA_CUFILE_OFF) return;

    if (cufile_driver_acquire() != 0) return;

    CUfileDrvProps_t props;
    memset(&props, 0, sizeof(props));
    CUfileError_t pst = cuFileDriverGetProperties(&props);
    int native_gds = 0;
    if (pst.err == CU_FILE_SUCCESS) {
        if (props.nvfs.major_version > 0u || props.nvfs.minor_version > 0u) {
            native_gds = 1;
        } else if ((props.fflags & (1u << CU_FILE_P2P_SUPPORTED)) != 0u) {
            CUfileP2PFlags_t p2p = (CUfileP2PFlags_t)0;
            CUfileError_t p2p_st = cuFileDriverGetP2PFlags(CU_FILE_NVME_SUPPORTED, &p2p);
            if (p2p_st.err == CU_FILE_SUCCESS && p2p != (CUfileP2PFlags_t)0) {
                native_gds = 1;
            }
        }
    }

    if (!native_gds && prefer_cufile != NVFOLIO_CUDA_CUFILE_ALLOW_COMPAT) {
        cufile_driver_release();
        return;
    }

    ctx->cufile_active = 1;
    /* cuFileHandleRegister rejects O_NOFOLLOW with CU_FILE_INVALID_FILE_OPEN_FLAG;
     * verify regular file via lstat + fstat (st_dev, st_ino) match instead. */
    int fl = O_RDWR | O_DIRECT | O_CLOEXEC;
    for (int i = 0; i < ctx->num_files; i++) {
        struct stat lst, fst;
        if (lstat(paths[i], &lst) != 0 || !S_ISREG(lst.st_mode)) {
            cufile_teardown(ctx);
            return;
        }
        int fd = open(paths[i], fl);
        if (fd < 0) {
            cufile_teardown(ctx);
            return;
        }
        if (fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) ||
            fst.st_dev != lst.st_dev || fst.st_ino != lst.st_ino) {
            close(fd);
            cufile_teardown(ctx);
            return;
        }
        ctx->cufile_fds[i] = fd;

        CUfileDescr_t descr;
        memset(&descr, 0, sizeof(descr));
        descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
        descr.handle.fd = fd;
        CUfileError_t hst = cuFileHandleRegister(&ctx->cufile_handles[i], &descr);
        if (hst.err != CU_FILE_SUCCESS) {
            cufile_teardown(ctx);
            return;
        }
    }

    if (ctx->vram_pool_base && ctx->vram_pool_bytes > 0) {
        CUfileError_t bst = cuFileBufRegister(ctx->vram_pool_base, ctx->vram_pool_bytes, 0);
        if (bst.err == CU_FILE_SUCCESS) {
            ctx->cufile_pool_registered = 1;
        }
    }

    ctx->backend = native_gds ? NVFOLIO_CUDA_BACKEND_CUFILE : NVFOLIO_CUDA_BACKEND_CUFILE_COMPAT;
}

static int cufile_sync_fds(const nvfolio_cuda_t *ctx) {
    for (int i = 0; i < ctx->num_files; i++) {
        if (ctx->cufile_fds[i] < 0) continue;
        while (fdatasync(ctx->cufile_fds[i]) != 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
    }
    return 0;
}

static int cufile_xfer_page(nvfolio_cuda_t *ctx, int is_store, uint64_t page_idx, void *dev_ptr) {
    int fi = 0;
    uint64_t file_off = 0;
    map_page_location(ctx, page_idx, &fi, &file_off);

    void *base_ptr = dev_ptr;
    off_t buf_off = 0;
    if (ctx->cufile_pool_registered && ctx->vram_pool_base) {
        uintptr_t p = (uintptr_t)dev_ptr;
        uintptr_t lo = (uintptr_t)ctx->vram_pool_base;
        uintptr_t hi = lo + ctx->vram_pool_bytes;
        if (p >= lo && p + ctx->page_size <= hi) {
            base_ptr = ctx->vram_pool_base;
            buf_off = (off_t)(p - lo);
        }
    }

    size_t done = 0;
    while (done < ctx->page_size) {
        size_t rem = ctx->page_size - done;
        ssize_t n = is_store
            ? cuFileWrite(ctx->cufile_handles[fi], base_ptr, rem,
                          (off_t)(file_off + done), buf_off + (off_t)done)
            : cuFileRead(ctx->cufile_handles[fi], base_ptr, rem,
                         (off_t)(file_off + done), buf_off + (off_t)done);
        if (n < 0) {
            __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
            if (n == -1 && errno != 0) return -errno;
            return -EIO;
        }
        if (n == 0) {
            __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
            return -EIO;
        }
        done += (size_t)n;
    }
    return 0;
}
#endif /* NVFOLIO_CUDA_USE_CUFILE */

/* ---------- Per-slot release event pool helpers ---------- */

static cudaError_t ev_pool_get(nvfolio_cuda_t *ctx, cudaEvent_t *out_ev) {
    pthread_mutex_lock(&ctx->ev_pool_mu);
    if (ctx->ev_free_cnt > 0) {
        *out_ev = ctx->ev_free[--ctx->ev_free_cnt];
        pthread_mutex_unlock(&ctx->ev_pool_mu);
        return cudaSuccess;
    }
    pthread_mutex_unlock(&ctx->ev_pool_mu);
    return cudaEventCreateWithFlags(out_ev, cudaEventDisableTiming);
}

static void ev_pool_put(nvfolio_cuda_t *ctx, cudaEvent_t ev) {
    if (!ev) return;
    pthread_mutex_lock(&ctx->ev_pool_mu);
    if (!ctx->ev_pool_destroying && ctx->ev_free && ctx->ev_free_cnt < ctx->ev_free_cap) {
        ctx->ev_free[ctx->ev_free_cnt++] = ev;
        pthread_mutex_unlock(&ctx->ev_pool_mu);
        return;
    }
    pthread_mutex_unlock(&ctx->ev_pool_mu);
    dev_guard_t g;
    int g_ok = (dev_guard_enter(ctx->device_id, &g) == 0);
    (void)cudaEventDestroy(ev);
    if (g_ok) dev_guard_exit(&g);
}

static int ev_list_detach_slot_locked(pool_slot_t *sl,
                                      cudaEvent_t **arr,
                                      size_t *cnt,
                                      size_t *cap) {
    if (sl->rel_ev_cnt == 0) return 0;
    size_t need = *cnt + sl->rel_ev_cnt;
    if (need > *cap) {
        size_t ncap = (*cap > 0) ? *cap : 4u;
        while (ncap < need) {
            if (ncap > SIZE_MAX / 2u) return -ENOMEM;
            ncap *= 2u;
        }
        cudaEvent_t *grown = realloc(*arr, ncap * sizeof(*grown));
        if (!grown) return -ENOMEM;
        *arr = grown;
        *cap = ncap;
    }
    for (size_t i = 0; i < sl->rel_ev_cnt; i++) {
        (*arr)[(*cnt)++] = sl->rel_evs[i].ev;
    }
    sl->rel_ev_cnt = 0;
    return 0;
}

static void ev_list_sync_and_recycle(nvfolio_cuda_t *ctx, cudaEvent_t *evs, size_t cnt) {
    if (!evs) return;
    if (cnt > 0) {
        dev_guard_t g;
        int g_ok = (dev_guard_enter(ctx->device_id, &g) == 0);
        for (size_t i = 0; i < cnt; i++) {
            if (g_ok && evs[i]) (void)cudaEventSynchronize(evs[i]);
            ev_pool_put(ctx, evs[i]);
        }
        if (g_ok) dev_guard_exit(&g);
    }
    free(evs);
}

static void batch_sync_wait_events(const nvfolio_cuda_batch_t *b) {
    if (!b || !b->wait_events) return;
    for (size_t i = 0; i < b->wait_event_count; i++) {
        if (b->wait_events[i]) (void)cudaEventSynchronize(b->wait_events[i]);
    }
}

/* ---------- Batch memory & refcount helpers ---------- */

static void batch_free(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *b) {
    if (!b) return;
    dev_guard_t g;
    int g_ok = (dev_guard_enter(ctx->device_id, &g) == 0);
    if (b->has_done_event) {
        (void)cudaEventDestroy(b->done_event);
        b->has_done_event = 0;
    }
    if (b->has_src_event) {
        (void)cudaEventDestroy(b->src_event);
        b->has_src_event = 0;
    }
    if (g_ok) dev_guard_exit(&g);
    if (b->owns_wait_events && b->wait_events) {
        for (size_t i = 0; i < b->wait_event_count; i++) {
            ev_pool_put(ctx, b->wait_events[i]);
        }
    }
    free(b->wait_events);
    free(b->xfers);
    free(b);
}

static void batch_retain(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *b) {
    pthread_mutex_lock(&ctx->queue_mu);
    b->refcount++;
    pthread_mutex_unlock(&ctx->queue_mu);
}

static void batch_unref(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *b) {
    if (!b) return;
    int do_free = 0;
    pthread_mutex_lock(&ctx->queue_mu);
    if (b->refcount > 0) {
        b->refcount--;
        if (b->refcount == 0) do_free = 1;
    }
    pthread_mutex_unlock(&ctx->queue_mu);
    if (do_free) batch_free(ctx, b);
}

/* ---------- Worker staging ring & pipeline ---------- */

static inline void h2d_ring_push(nvfolio_cuda_t *ctx, uint32_t slot) {
    ctx->h2d_ring[ctx->h2d_ring_tail] = slot;
    ctx->h2d_ring_tail = (ctx->h2d_ring_tail + 1u) % ctx->staging_slots_cnt;
    ctx->h2d_ring_cnt++;
}

static inline uint32_t h2d_ring_peek(const nvfolio_cuda_t *ctx) {
    return ctx->h2d_ring[ctx->h2d_ring_head];
}

static inline uint32_t h2d_ring_pop(nvfolio_cuda_t *ctx) {
    uint32_t s = ctx->h2d_ring[ctx->h2d_ring_head];
    ctx->h2d_ring_head = (ctx->h2d_ring_head + 1u) % ctx->staging_slots_cnt;
    ctx->h2d_ring_cnt--;
    return s;
}

static inline void d2h_ring_push(nvfolio_cuda_t *ctx, uint32_t slot) {
    ctx->d2h_ring[ctx->d2h_ring_tail] = slot;
    ctx->d2h_ring_tail = (ctx->d2h_ring_tail + 1u) % ctx->staging_slots_cnt;
    ctx->d2h_ring_cnt++;
}

static inline uint32_t d2h_ring_peek(const nvfolio_cuda_t *ctx) {
    return ctx->d2h_ring[ctx->d2h_ring_head];
}

static inline uint32_t d2h_ring_pop(nvfolio_cuda_t *ctx) {
    uint32_t s = ctx->d2h_ring[ctx->d2h_ring_head];
    ctx->d2h_ring_head = (ctx->d2h_ring_head + 1u) % ctx->staging_slots_cnt;
    ctx->d2h_ring_cnt--;
    return s;
}

static int find_free_staging_slot(const nvfolio_cuda_t *ctx) {
    for (uint32_t i = 0; i < ctx->staging_slots_cnt; i++) {
        if (ctx->stg_slots[i].state == STG_FREE) return (int)i;
    }
    return -1;
}

static int reap_h2d_slots(nvfolio_cuda_t *ctx) {
    int err = 0;
    while (ctx->h2d_ring_cnt > 0) {
        uint32_t s = h2d_ring_peek(ctx);
        cudaError_t ce = cudaEventQuery(ctx->stg_slots[s].ev);
        if (ce == cudaErrorNotReady) break;
        (void)h2d_ring_pop(ctx);
        ctx->stg_slots[s].state = STG_FREE;
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            if (err == 0) err = cuda_err_to_errno(ce);
        }
    }
    return err;
}

static int wait_oldest_h2d_slot(nvfolio_cuda_t *ctx) {
    if (ctx->h2d_ring_cnt == 0) return 0;
    uint32_t s = h2d_ring_pop(ctx);
    cudaError_t ce = cudaEventSynchronize(ctx->stg_slots[s].ev);
    ctx->stg_slots[s].state = STG_FREE;
    if (ce != cudaSuccess) {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
        return cuda_err_to_errno(ce);
    }
    return 0;
}

static int wait_oldest_d2h_slot(nvfolio_cuda_t *ctx) {
    if (ctx->d2h_ring_cnt == 0) return 0;
    uint32_t s = d2h_ring_pop(ctx);
    cudaError_t ce = cudaEventSynchronize(ctx->stg_slots[s].ev);
    ctx->stg_slots[s].state = STG_FREE;
    if (ce != cudaSuccess) {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
        return cuda_err_to_errno(ce);
    }
    return 0;
}

static void process_load_batch_uring(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *b) {
    const size_t n = b->count;
    const uint32_t page_sz = (uint32_t)ctx->page_size;
    const io_prio_t prio = b->is_prefetch ? IO_PRIO_PREFETCH : IO_PRIO_DEMAND;
    size_t next_idx = 0;
    uint32_t io_inflight = 0;
    int batch_err = 0;

    for (size_t i = 0; i < b->wait_event_count && batch_err == 0; i++) {
        cudaError_t ce = cudaStreamWaitEvent(ctx->h2d_stream, b->wait_events[i], 0);
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            batch_err = cuda_err_to_errno(ce);
        }
    }

    while ((next_idx < n && batch_err == 0) || io_inflight > 0) {
        int made_progress = 0;

        int rerr = reap_h2d_slots(ctx);
        if (rerr != 0 && batch_err == 0) batch_err = rerr;

        /* Submit NVMe reads into free staging slots up to max_io_inflight. */
        while (batch_err == 0 && next_idx < n && io_inflight < ctx->max_io_inflight) {
            int si = find_free_staging_slot(ctx);
            if (si < 0) break;
            uint32_t s = (uint32_t)si;

            io_engine_set_next_prio(ctx->eng, prio);
            int rc = io_engine_submit_read_ext(ctx->eng, b->xfers[next_idx].page_idx,
                                               staging_ptr(ctx, s), 0u, page_sz, (uint64_t)s);
            if (rc == -EAGAIN) break;
            if (rc < 0) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                batch_err = rc;
                break;
            }
            ctx->stg_slots[s].state = STG_IO_READ;
            ctx->stg_slots[s].xfer_idx = next_idx;
            ctx->stg_slots[s].byte_done = 0u;
            next_idx++;
            io_inflight++;
            made_progress = 1;
        }

        if (made_progress && io_inflight > 0) {
            int frc = io_engine_flush(ctx->eng);
            if (frc < 0 && frc != -EAGAIN && batch_err == 0) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                batch_err = frc;
            }
        }

        /* Reap ready NVMe read CQEs and immediately enqueue H2D DMA. */
        uint64_t tag = 0;
        int32_t res = 0;
        while (io_inflight > 0 && io_engine_poll_cqe(ctx->eng, &tag, &res) == 1) {
            made_progress = 1;
            io_inflight--;
            if (tag >= ctx->staging_slots_cnt || ctx->stg_slots[tag].state != STG_IO_READ) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                if (batch_err == 0) batch_err = -EIO;
                continue;
            }
            uint32_t s = (uint32_t)tag;
            if (res < 0) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                if (batch_err == 0) batch_err = res;
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }
            if (res == 0) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                if (batch_err == 0) batch_err = -EIO;
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }

            ctx->stg_slots[s].byte_done += (uint32_t)res;
            if (ctx->stg_slots[s].byte_done < page_sz) {
                if ((ctx->stg_slots[s].byte_done % 4096u) != 0u || batch_err != 0) {
                    __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                    if (batch_err == 0) batch_err = -EIO;
                    ctx->stg_slots[s].state = STG_FREE;
                    continue;
                }
                uint32_t off = ctx->stg_slots[s].byte_done;
                uint32_t rem = page_sz - off;
                io_engine_set_next_prio(ctx->eng, prio);
                int rrc = io_engine_submit_read_ext(
                    ctx->eng, b->xfers[ctx->stg_slots[s].xfer_idx].page_idx,
                    staging_ptr(ctx, s) + off, off, rem, (uint64_t)s);
                if (rrc < 0) {
                    __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                    batch_err = rrc;
                    ctx->stg_slots[s].state = STG_FREE;
                    continue;
                }
                io_inflight++;
                (void)io_engine_flush(ctx->eng);
                continue;
            }

            if (batch_err != 0) {
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }

            size_t xi = ctx->stg_slots[s].xfer_idx;
            cudaError_t ce = cudaMemcpyAsync(b->xfers[xi].dev_ptr, staging_ptr(ctx, s),
                                             ctx->page_size, cudaMemcpyHostToDevice,
                                             ctx->h2d_stream);
            if (ce == cudaSuccess) {
                ce = cudaEventRecord(ctx->stg_slots[s].ev, ctx->h2d_stream);
                if (ce != cudaSuccess) {
                    /* H2D DMA was enqueued without a fence event; drain h2d_stream
                     * before recycling staging slot s back to STG_FREE. */
                    (void)cudaStreamSynchronize(ctx->h2d_stream);
                }
            }
            if (ce != cudaSuccess) {
                __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
                batch_err = cuda_err_to_errno(ce);
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }
            ctx->stg_slots[s].state = STG_DMA_H2D;
            h2d_ring_push(ctx, s);
            __atomic_fetch_add(&ctx->stat_bytes_h2d, ctx->page_size, __ATOMIC_RELAXED);
        }

        if (!made_progress) {
            if (io_inflight > 0) {
                int wrc = io_engine_wait_cqes(ctx->eng, 1u);
                if (wrc < 0 && wrc != -EINTR) {
                    __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                    if (batch_err == 0) batch_err = wrc;
                    /* Drain cannot proceed if ring failed fatally; reset inflight slots. */
                    for (uint32_t i = 0; i < ctx->staging_slots_cnt; i++) {
                        if (ctx->stg_slots[i].state == STG_IO_READ) {
                            ctx->stg_slots[i].state = STG_FREE;
                        }
                    }
                    io_inflight = 0;
                }
            } else if (next_idx < n && batch_err == 0) {
                int herr = wait_oldest_h2d_slot(ctx);
                if (herr != 0) batch_err = herr;
            }
        }
    }

    if (batch_err == 0) {
        cudaError_t ce = cudaSuccess;
        if (b->has_done_event) {
            ce = cudaEventRecord(b->done_event, ctx->h2d_stream);
        }
        if (ce == cudaSuccess) {
            ce = cudaEventRecord(ctx->last_h2d_event, ctx->h2d_stream);
            if (ce == cudaSuccess) ctx->has_h2d_event = 1;
        }
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            batch_err = cuda_err_to_errno(ce);
        }
    }

    if (batch_err != 0) {
        /* Drain all in-flight H2D DMA and any detached release wait events before publishing
         * the error so callers can safely reuse/free dev_ptr and no release fence is dropped. */
        while (ctx->h2d_ring_cnt > 0) {
            (void)wait_oldest_h2d_slot(ctx);
        }
        (void)cudaStreamSynchronize(ctx->h2d_stream);
        batch_sync_wait_events(b);
        ctx->has_h2d_event = 0;
    }

    pthread_mutex_lock(&ctx->queue_mu);
    b->err = batch_err;
    b->enqueued = 1;
    if (batch_err != 0 || !b->has_done_event) b->completed = 1;
    pthread_cond_broadcast(&ctx->batch_cond);
    pthread_mutex_unlock(&ctx->queue_mu);
}

static void process_store_batch_uring(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *b) {
    const size_t n = b->count;
    const uint32_t page_sz = (uint32_t)ctx->page_size;
    size_t next_d2h = 0;
    uint32_t io_inflight = 0;
    int d2h_done_recorded = 0;
    int batch_err = 0;

    if (ctx->has_h2d_event) {
        cudaError_t ce = cudaStreamWaitEvent(ctx->d2h_stream, ctx->last_h2d_event, 0);
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            batch_err = cuda_err_to_errno(ce);
        }
    }
    if (batch_err == 0 && b->has_src_event) {
        cudaError_t ce = cudaStreamWaitEvent(ctx->d2h_stream, b->src_event, 0);
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            batch_err = cuda_err_to_errno(ce);
        }
    }
    for (size_t i = 0; i < b->wait_event_count && batch_err == 0; i++) {
        cudaError_t ce = cudaStreamWaitEvent(ctx->d2h_stream, b->wait_events[i], 0);
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            batch_err = cuda_err_to_errno(ce);
        }
    }

    while ((next_d2h < n && batch_err == 0) || ctx->d2h_ring_cnt > 0 || io_inflight > 0) {
        int made_progress = 0;

        int rerr = reap_h2d_slots(ctx);
        if (rerr != 0 && batch_err == 0) batch_err = rerr;

        /* Enqueue VRAM -> pinned staging D2H copies into free slots. */
        while (batch_err == 0 && next_d2h < n) {
            int si = find_free_staging_slot(ctx);
            if (si < 0) break;
            uint32_t s = (uint32_t)si;

            cudaError_t ce = cudaMemcpyAsync(staging_ptr(ctx, s), b->xfers[next_d2h].dev_ptr,
                                             ctx->page_size, cudaMemcpyDeviceToHost,
                                             ctx->d2h_stream);
            if (ce == cudaSuccess) {
                ce = cudaEventRecord(ctx->stg_slots[s].ev, ctx->d2h_stream);
                if (ce != cudaSuccess) {
                    /* D2H DMA was enqueued without a fence event; drain d2h_stream
                     * before leaving staging slot s as STG_FREE. */
                    (void)cudaStreamSynchronize(ctx->d2h_stream);
                }
            }
            if (ce != cudaSuccess) {
                __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
                batch_err = cuda_err_to_errno(ce);
                ctx->stg_slots[s].state = STG_FREE;
                break;
            }
            ctx->stg_slots[s].state = STG_DMA_D2H;
            ctx->stg_slots[s].xfer_idx = next_d2h;
            ctx->stg_slots[s].byte_done = 0u;
            d2h_ring_push(ctx, s);
            next_d2h++;
            made_progress = 1;
            __atomic_fetch_add(&ctx->stat_bytes_d2h, ctx->page_size, __ATOMIC_RELAXED);
        }

        /* Once every D2H copy is enqueued, signal stream_wait_batch callers immediately. */
        if (!d2h_done_recorded && next_d2h == n && batch_err == 0) {
            cudaError_t ce = cudaSuccess;
            if (b->has_done_event) {
                ce = cudaEventRecord(b->done_event, ctx->d2h_stream);
            }
            if (ce != cudaSuccess) {
                __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
                batch_err = cuda_err_to_errno(ce);
            } else {
                d2h_done_recorded = 1;
                pthread_mutex_lock(&ctx->queue_mu);
                b->enqueued = 1;
                pthread_cond_broadcast(&ctx->batch_cond);
                pthread_mutex_unlock(&ctx->queue_mu);
            }
        }

        /* Promote completed D2H slots to async NVMe writes. */
        int submitted_io = 0;
        while (ctx->d2h_ring_cnt > 0 && (batch_err != 0 || io_inflight < ctx->max_io_inflight)) {
            uint32_t s = d2h_ring_peek(ctx);
            cudaError_t ce = cudaEventQuery(ctx->stg_slots[s].ev);
            if (ce == cudaErrorNotReady) break;
            (void)d2h_ring_pop(ctx);
            made_progress = 1;

            if (ce != cudaSuccess) {
                __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
                if (batch_err == 0) batch_err = cuda_err_to_errno(ce);
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }
            if (batch_err != 0) {
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }

            io_engine_set_next_prio(ctx->eng, IO_PRIO_WRITEBACK);
            int rc = io_engine_submit_write_ext(
                ctx->eng, b->xfers[ctx->stg_slots[s].xfer_idx].page_idx,
                staging_ptr(ctx, s), 0u, page_sz, (uint64_t)s);
            if (rc == -EAGAIN) {
                (void)io_engine_flush(ctx->eng);
                io_engine_set_next_prio(ctx->eng, IO_PRIO_WRITEBACK);
                rc = io_engine_submit_write_ext(
                    ctx->eng, b->xfers[ctx->stg_slots[s].xfer_idx].page_idx,
                    staging_ptr(ctx, s), 0u, page_sz, (uint64_t)s);
            }
            if (rc < 0) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                batch_err = rc;
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }
            ctx->stg_slots[s].state = STG_IO_WRITE;
            io_inflight++;
            submitted_io = 1;
        }

        if (submitted_io) {
            int frc = io_engine_flush(ctx->eng);
            if (frc < 0 && frc != -EAGAIN && batch_err == 0) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                batch_err = frc;
            }
        }

        /* Reap completed NVMe write CQEs and recycle staging slots. */
        uint64_t tag = 0;
        int32_t res = 0;
        while (io_inflight > 0 && io_engine_poll_cqe(ctx->eng, &tag, &res) == 1) {
            made_progress = 1;
            io_inflight--;
            if (tag >= ctx->staging_slots_cnt || ctx->stg_slots[tag].state != STG_IO_WRITE) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                if (batch_err == 0) batch_err = -EIO;
                continue;
            }
            uint32_t s = (uint32_t)tag;
            if (res < 0) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                if (batch_err == 0) batch_err = res;
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }
            if (res == 0) {
                __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                if (batch_err == 0) batch_err = -EIO;
                ctx->stg_slots[s].state = STG_FREE;
                continue;
            }

            ctx->stg_slots[s].byte_done += (uint32_t)res;
            if (ctx->stg_slots[s].byte_done < page_sz) {
                if ((ctx->stg_slots[s].byte_done % 4096u) != 0u || batch_err != 0) {
                    __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                    if (batch_err == 0) batch_err = -EIO;
                    ctx->stg_slots[s].state = STG_FREE;
                    continue;
                }
                uint32_t off = ctx->stg_slots[s].byte_done;
                uint32_t rem = page_sz - off;
                io_engine_set_next_prio(ctx->eng, IO_PRIO_WRITEBACK);
                int rrc = io_engine_submit_write_ext(
                    ctx->eng, b->xfers[ctx->stg_slots[s].xfer_idx].page_idx,
                    staging_ptr(ctx, s) + off, off, rem, (uint64_t)s);
                if (rrc < 0) {
                    __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                    batch_err = rrc;
                    ctx->stg_slots[s].state = STG_FREE;
                    continue;
                }
                io_inflight++;
                (void)io_engine_flush(ctx->eng);
                continue;
            }
            ctx->stg_slots[s].state = STG_FREE;
        }

        if (!made_progress) {
            if (io_inflight > 0 && (ctx->d2h_ring_cnt == 0 || io_inflight >= ctx->max_io_inflight)) {
                int wrc = io_engine_wait_cqes(ctx->eng, 1u);
                if (wrc < 0 && wrc != -EINTR) {
                    __atomic_fetch_add(&ctx->stat_io_errors, 1, __ATOMIC_RELAXED);
                    if (batch_err == 0) batch_err = wrc;
                    for (uint32_t i = 0; i < ctx->staging_slots_cnt; i++) {
                        if (ctx->stg_slots[i].state == STG_IO_WRITE) {
                            ctx->stg_slots[i].state = STG_FREE;
                        }
                    }
                    io_inflight = 0;
                }
            } else if (ctx->d2h_ring_cnt > 0) {
                uint32_t s = d2h_ring_peek(ctx);
                cudaError_t ce = cudaEventSynchronize(ctx->stg_slots[s].ev);
                if (ce != cudaSuccess) {
                    __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
                    if (batch_err == 0) batch_err = cuda_err_to_errno(ce);
                    (void)d2h_ring_pop(ctx);
                    ctx->stg_slots[s].state = STG_FREE;
                }
            } else if (ctx->h2d_ring_cnt > 0) {
                int herr = wait_oldest_h2d_slot(ctx);
                if (herr != 0 && batch_err == 0) batch_err = herr;
            }
        }
    }

    if (batch_err != 0) {
        /* Drain any remaining D2H DMA and detached release wait events before publishing
         * the error so caller VRAM is never read after wait_batch() returns -errno. */
        while (ctx->d2h_ring_cnt > 0) {
            (void)wait_oldest_d2h_slot(ctx);
        }
        (void)cudaStreamSynchronize(ctx->d2h_stream);
        batch_sync_wait_events(b);
    }

    pthread_mutex_lock(&ctx->queue_mu);
    b->err = batch_err;
    b->enqueued = 1;
    b->completed = 1;
    pthread_cond_broadcast(&ctx->batch_cond);
    pthread_mutex_unlock(&ctx->queue_mu);
}

#ifdef NVFOLIO_CUDA_USE_CUFILE
static void process_batch_cufile(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *b) {
    int batch_err = 0;

    if (b->is_store) {
        if (ctx->has_h2d_event) {
            cudaError_t ce = cudaEventSynchronize(ctx->last_h2d_event);
            if (ce != cudaSuccess) {
                __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
                batch_err = cuda_err_to_errno(ce);
            }
        }
        if (batch_err == 0 && b->has_src_event) {
            cudaError_t ce = cudaEventSynchronize(b->src_event);
            if (ce != cudaSuccess) {
                __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
                batch_err = cuda_err_to_errno(ce);
            }
        }
    }
    for (size_t i = 0; i < b->wait_event_count && batch_err == 0; i++) {
        cudaError_t ce = cudaEventSynchronize(b->wait_events[i]);
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            batch_err = cuda_err_to_errno(ce);
        }
    }

    for (size_t i = 0; i < b->count && batch_err == 0; i++) {
        int rc = cufile_xfer_page(ctx, b->is_store, b->xfers[i].page_idx, b->xfers[i].dev_ptr);
        if (rc != 0) {
            batch_err = rc;
            break;
        }
        if (b->is_store) {
            __atomic_fetch_add(&ctx->stat_bytes_d2h, ctx->page_size, __ATOMIC_RELAXED);
        } else {
            __atomic_fetch_add(&ctx->stat_bytes_h2d, ctx->page_size, __ATOMIC_RELAXED);
        }
    }

    if (batch_err == 0 && b->has_done_event) {
        cudaStream_t st = b->is_store ? ctx->d2h_stream : ctx->h2d_stream;
        cudaError_t ce = cudaEventRecord(b->done_event, st);
        if (ce == cudaSuccess && !b->is_store) {
            ce = cudaEventRecord(ctx->last_h2d_event, ctx->h2d_stream);
            if (ce == cudaSuccess) ctx->has_h2d_event = 1;
        }
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            batch_err = cuda_err_to_errno(ce);
        }
    }

    if (batch_err != 0) {
        batch_sync_wait_events(b);
    }

    pthread_mutex_lock(&ctx->queue_mu);
    b->err = batch_err;
    b->enqueued = 1;
    if (b->is_store || batch_err != 0 || !b->has_done_event) b->completed = 1;
    pthread_cond_broadcast(&ctx->batch_cond);
    pthread_mutex_unlock(&ctx->queue_mu);
}
#endif

static void *worker_main(void *arg) {
    nvfolio_cuda_t *ctx = (nvfolio_cuda_t *)arg;

    cudaError_t ce = cudaSetDevice(ctx->device_id);
    pthread_mutex_lock(&ctx->queue_mu);
    ctx->worker_init_err = (ce == cudaSuccess) ? 0 : cuda_err_to_errno(ce);
    ctx->worker_ready = 1;
    pthread_cond_broadcast(&ctx->queue_cond);
    if (ctx->worker_init_err != 0) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return NULL;
    }

    for (;;) {
        while (!ctx->q_head && !ctx->stop_worker) {
            pthread_cond_wait(&ctx->queue_cond, &ctx->queue_mu);
        }
        if (!ctx->q_head && ctx->stop_worker) {
            pthread_mutex_unlock(&ctx->queue_mu);
            break;
        }
        nvfolio_cuda_batch_t *b = ctx->q_head;
        ctx->q_head = b->next;
        if (!ctx->q_head) ctx->q_tail = NULL;
        b->next = NULL;
        pthread_mutex_unlock(&ctx->queue_mu);

#ifdef NVFOLIO_CUDA_USE_CUFILE
        if (ctx->cufile_active) {
            process_batch_cufile(ctx, b);
        } else
#endif
        if (b->is_store) {
            process_store_batch_uring(ctx, b);
        } else {
            process_load_batch_uring(ctx, b);
        }

        batch_unref(ctx, b);
        pthread_mutex_lock(&ctx->queue_mu);
    }

    return NULL;
}

/* ---------- Core batch submission & sync ---------- */

static int submit_batch_internal(nvfolio_cuda_t *ctx,
                                 const nvfolio_cuda_xfer_t *xfers,
                                 size_t count,
                                 int is_store,
                                 int is_prefetch,
                                 int use_src_stream,
                                 cudaStream_t src_stream,
                                 int caller_handle,
                                 const cudaEvent_t *wait_events,
                                 size_t wait_event_count,
                                 int owns_wait_events,
                                 nvfolio_cuda_batch_t **out_batch) {
    if (out_batch) *out_batch = NULL;
    if (!ctx || !xfers || count == 0) return -EINVAL;
    if (count > SIZE_MAX / sizeof(nvfolio_cuda_xfer_t)) return -EOVERFLOW;
    if (wait_event_count > SIZE_MAX / sizeof(cudaEvent_t)) return -EOVERFLOW;

    for (size_t i = 0; i < count; i++) {
        if (xfers[i].page_idx >= ctx->num_pages || !xfers[i].dev_ptr) {
            return -EINVAL;
        }
    }

    nvfolio_cuda_batch_t *b = calloc(1, sizeof(*b));
    if (!b) return -ENOMEM;

    b->owner = ctx;
    b->count = count;
    b->is_store = is_store ? 1 : 0;
    b->is_prefetch = is_prefetch ? 1 : 0;
    b->xfers = malloc(count * sizeof(*b->xfers));
    if (!b->xfers) {
        free(b);
        return -ENOMEM;
    }
    memcpy(b->xfers, xfers, count * sizeof(*b->xfers));
    if (wait_events && wait_event_count > 0) {
        b->wait_events = malloc(wait_event_count * sizeof(*b->wait_events));
        if (!b->wait_events) {
            free(b->xfers);
            free(b);
            return -ENOMEM;
        }
        memcpy(b->wait_events, wait_events, wait_event_count * sizeof(*b->wait_events));
        b->wait_event_count = wait_event_count;
        /* Set owns_wait_events only once enqueue succeeds so caller retains ownership on error. */
    }

    dev_guard_t g;
    int err = dev_guard_enter(ctx->device_id, &g);
    if (err != 0) {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
        batch_free(ctx, b);
        return err;
    }

    int want_done_event = (out_batch != NULL);
    if (want_done_event) {
        cudaError_t ce = cudaEventCreateWithFlags(&b->done_event, cudaEventDisableTiming);
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            dev_guard_exit(&g);
            batch_free(ctx, b);
            return cuda_err_to_errno(ce);
        }
        b->has_done_event = 1;
    }

    if (is_store && use_src_stream) {
        cudaError_t ce = cudaEventCreateWithFlags(&b->src_event, cudaEventDisableTiming);
        if (ce == cudaSuccess) {
            b->has_src_event = 1;
            ce = cudaEventRecord(b->src_event, src_stream);
        }
        if (ce != cudaSuccess) {
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            dev_guard_exit(&g);
            batch_free(ctx, b);
            return cuda_err_to_errno(ce);
        }
    }
    dev_guard_exit(&g);

    /* Worker holds 1 ref; caller/internal handle holds 1 ref when out_batch != NULL. */
    b->refcount = (out_batch != NULL) ? 2u : 1u;
    b->caller_released = (out_batch != NULL && caller_handle) ? 0 : 1;

    pthread_mutex_lock(&ctx->queue_mu);
    if (ctx->stop_worker) {
        pthread_mutex_unlock(&ctx->queue_mu);
        batch_free(ctx, b);
        return -ECANCELED;
    }
    b->owns_wait_events = (owns_wait_events && b->wait_event_count > 0) ? 1 : 0;
    if (ctx->q_tail) {
        ctx->q_tail->next = b;
        ctx->q_tail = b;
    } else {
        ctx->q_head = ctx->q_tail = b;
    }
    pthread_cond_signal(&ctx->queue_cond);
    pthread_mutex_unlock(&ctx->queue_mu);

    if (is_store) {
        __atomic_fetch_add(&ctx->stat_stores_submitted, count, __ATOMIC_RELAXED);
    } else {
        __atomic_fetch_add(&ctx->stat_loads_submitted, count, __ATOMIC_RELAXED);
    }
    if (out_batch) *out_batch = b;
    return 0;
}

int nvfolio_cuda_submit_load(nvfolio_cuda_t *ctx,
                             const nvfolio_cuda_xfer_t *xfers,
                             size_t count,
                             int is_prefetch,
                             nvfolio_cuda_batch_t **out_batch) {
    return submit_batch_internal(ctx, xfers, count, 0, is_prefetch, 0, (cudaStream_t)0, 1,
                                 NULL, 0, 0, out_batch);
}

int nvfolio_cuda_submit_store(nvfolio_cuda_t *ctx,
                              const nvfolio_cuda_xfer_t *xfers,
                              size_t count,
                              nvfolio_cuda_batch_t **out_batch) {
    return submit_batch_internal(ctx, xfers, count, 1, 0, 1, (cudaStream_t)0, 1,
                                 NULL, 0, 0, out_batch);
}

int nvfolio_cuda_submit_store_on_stream(nvfolio_cuda_t *ctx,
                                        const nvfolio_cuda_xfer_t *xfers,
                                        size_t count,
                                        cudaStream_t src_stream,
                                        nvfolio_cuda_batch_t **out_batch) {
    return submit_batch_internal(ctx, xfers, count, 1, 0, 1, src_stream, 1,
                                 NULL, 0, 0, out_batch);
}

int nvfolio_cuda_poll_batch(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *batch) {
    if (!ctx || !batch || batch->owner != ctx) return -EINVAL;

    pthread_mutex_lock(&ctx->queue_mu);
    if (batch->err != 0) {
        int rc = batch->err;
        pthread_mutex_unlock(&ctx->queue_mu);
        return rc;
    }
    if (batch->is_store) {
        int done = batch->completed ? 1 : 0;
        pthread_mutex_unlock(&ctx->queue_mu);
        return done;
    }
    if (!batch->enqueued) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return 0;
    }
    if (batch->completed) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return 1;
    }
    cudaEvent_t ev = batch->done_event;
    int has_ev = batch->has_done_event;
    pthread_mutex_unlock(&ctx->queue_mu);

    if (!has_ev) return 1;

    dev_guard_t g;
    int gerr = dev_guard_enter(ctx->device_id, &g);
    if (gerr != 0) {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
        return gerr;
    }
    cudaError_t ce = cudaEventQuery(ev);
    dev_guard_exit(&g);

    if (ce == cudaSuccess) {
        pthread_mutex_lock(&ctx->queue_mu);
        batch->completed = 1;
        pthread_mutex_unlock(&ctx->queue_mu);
        return 1;
    }
    if (ce == cudaErrorNotReady) return 0;

    __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
    int rc = cuda_err_to_errno(ce);
    pthread_mutex_lock(&ctx->queue_mu);
    if (batch->err == 0) batch->err = rc;
    batch->completed = 1;
    pthread_mutex_unlock(&ctx->queue_mu);
    return rc;
}

int nvfolio_cuda_wait_batch(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *batch) {
    if (!ctx || !batch || batch->owner != ctx) return -EINVAL;

    pthread_mutex_lock(&ctx->queue_mu);
    if (batch->is_store) {
        while (!batch->completed && batch->err == 0) {
            pthread_cond_wait(&ctx->batch_cond, &ctx->queue_mu);
        }
        int rc = batch->err;
        pthread_mutex_unlock(&ctx->queue_mu);
        return rc;
    }

    while (!batch->enqueued && batch->err == 0) {
        pthread_cond_wait(&ctx->batch_cond, &ctx->queue_mu);
    }
    if (batch->err != 0) {
        int rc = batch->err;
        pthread_mutex_unlock(&ctx->queue_mu);
        return rc;
    }
    if (batch->completed || !batch->has_done_event) {
        batch->completed = 1;
        pthread_mutex_unlock(&ctx->queue_mu);
        return 0;
    }
    cudaEvent_t ev = batch->done_event;
    pthread_mutex_unlock(&ctx->queue_mu);

    dev_guard_t g;
    int gerr = dev_guard_enter(ctx->device_id, &g);
    if (gerr != 0) {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
        return gerr;
    }
    cudaError_t ce = cudaEventSynchronize(ev);
    dev_guard_exit(&g);

    if (ce != cudaSuccess) {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
        int rc = cuda_err_to_errno(ce);
        pthread_mutex_lock(&ctx->queue_mu);
        if (batch->err == 0) batch->err = rc;
        batch->completed = 1;
        pthread_mutex_unlock(&ctx->queue_mu);
        return rc;
    }

    pthread_mutex_lock(&ctx->queue_mu);
    batch->completed = 1;
    pthread_mutex_unlock(&ctx->queue_mu);
    return 0;
}

int nvfolio_cuda_stream_wait_batch(nvfolio_cuda_t *ctx,
                                   nvfolio_cuda_batch_t *batch,
                                   cudaStream_t compute_stream) {
    if (!ctx || !batch || batch->owner != ctx) return -EINVAL;

    pthread_mutex_lock(&ctx->queue_mu);
    while (!batch->enqueued && batch->err == 0) {
        pthread_cond_wait(&ctx->batch_cond, &ctx->queue_mu);
    }
    if (batch->err != 0) {
        int rc = batch->err;
        pthread_mutex_unlock(&ctx->queue_mu);
        return rc;
    }
    if (!batch->has_done_event) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return -EINVAL;
    }
    cudaEvent_t ev = batch->done_event;
    pthread_mutex_unlock(&ctx->queue_mu);

    dev_guard_t g;
    int gerr = dev_guard_enter(ctx->device_id, &g);
    if (gerr != 0) {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
        return gerr;
    }
    cudaError_t ce = cudaStreamWaitEvent(compute_stream, ev, 0);
    dev_guard_exit(&g);

    if (ce != cudaSuccess) {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
        return cuda_err_to_errno(ce);
    }
    return 0;
}

void nvfolio_cuda_release_batch(nvfolio_cuda_t *ctx, nvfolio_cuda_batch_t *batch) {
    if (!ctx || !batch || batch->owner != ctx) return;
    int do_free = 0;
    pthread_mutex_lock(&ctx->queue_mu);
    if (batch->caller_released) {
        pthread_mutex_unlock(&ctx->queue_mu);
        return;
    }
    batch->caller_released = 1;
    if (batch->refcount > 0) {
        batch->refcount--;
        if (batch->refcount == 0) do_free = 1;
    }
    pthread_mutex_unlock(&ctx->queue_mu);
    if (do_free) batch_free(ctx, batch);
}

/* ---------- Managed VRAM folio pool helpers (called under pool_mu) ---------- */

static int32_t pool_hash_find_locked(const nvfolio_cuda_t *ctx, uint64_t page_idx) {
    size_t b = (size_t)(hash_page_idx(page_idx) & ctx->hash_mask);
    int32_t s = ctx->hash_buckets[b];
    while (s >= 0) {
        if (ctx->pool_slots[s].page_idx == page_idx) return s;
        s = ctx->pool_slots[s].hash_next;
    }
    return -1;
}

static void pool_hash_insert_locked(nvfolio_cuda_t *ctx, uint64_t page_idx, int32_t slot) {
    size_t b = (size_t)(hash_page_idx(page_idx) & ctx->hash_mask);
    ctx->pool_slots[slot].page_idx = page_idx;
    ctx->pool_slots[slot].hash_next = ctx->hash_buckets[b];
    ctx->hash_buckets[b] = slot;
}

static void pool_hash_remove_locked(nvfolio_cuda_t *ctx, uint64_t page_idx, int32_t slot) {
    size_t b = (size_t)(hash_page_idx(page_idx) & ctx->hash_mask);
    int32_t *pp = &ctx->hash_buckets[b];
    while (*pp >= 0) {
        if (*pp == slot) {
            *pp = ctx->pool_slots[slot].hash_next;
            ctx->pool_slots[slot].hash_next = -1;
            return;
        }
        pp = &ctx->pool_slots[*pp].hash_next;
    }
}

static void pool_lru_remove_locked(nvfolio_cuda_t *ctx, int32_t s) {
    pool_slot_t *sl = &ctx->pool_slots[s];
    if (sl->lru_prev >= 0) ctx->pool_slots[sl->lru_prev].lru_next = sl->lru_next;
    else if (ctx->lru_head == s) ctx->lru_head = sl->lru_next;

    if (sl->lru_next >= 0) ctx->pool_slots[sl->lru_next].lru_prev = sl->lru_prev;
    else if (ctx->lru_tail == s) ctx->lru_tail = sl->lru_prev;

    sl->lru_prev = -1;
    sl->lru_next = -1;
}

static void pool_lru_push_mru_locked(nvfolio_cuda_t *ctx, int32_t s) {
    pool_slot_t *sl = &ctx->pool_slots[s];
    sl->lru_prev = -1;
    sl->lru_next = ctx->lru_head;
    if (ctx->lru_head >= 0) ctx->pool_slots[ctx->lru_head].lru_prev = s;
    else ctx->lru_tail = s;
    ctx->lru_head = s;
}

static void pool_lru_touch_locked(nvfolio_cuda_t *ctx, int32_t s) {
    if (ctx->lru_head == s) return;
    pool_lru_remove_locked(ctx, s);
    pool_lru_push_mru_locked(ctx, s);
}

static void pool_push_free_locked(nvfolio_cuda_t *ctx, int32_t s) {
    pool_slot_t *sl = &ctx->pool_slots[s];
    sl->state = POOL_SLOT_FREE;
    sl->pin_count = 0;
    sl->internal_pin_count = 0;
    sl->dirty = 0;
    sl->dirty_gen = 0;
    sl->inflight_batch = NULL;
    sl->lru_prev = -1;
    sl->lru_next = -1;
    sl->hash_next = -1;
    ctx->free_stack[ctx->free_top++] = s;
}

static int32_t pool_pop_free_locked(nvfolio_cuda_t *ctx) {
    if (ctx->free_top <= 0) return -1;
    return ctx->free_stack[--ctx->free_top];
}

/* Non-blockingly settle any completed/failed POOL_SLOT_LOADING slots. */
static void pool_reap_loading_locked(nvfolio_cuda_t *ctx) {
    for (uint64_t i = 0; i < ctx->vram_pool_pages; i++) {
        int32_t s = (int32_t)i;
        pool_slot_t *sl = &ctx->pool_slots[s];
        if (sl->state != POOL_SLOT_LOADING || !sl->inflight_batch) continue;

        int prc = nvfolio_cuda_poll_batch(ctx, sl->inflight_batch);
        if (prc == 0) continue;

        nvfolio_cuda_batch_t *done_b = sl->inflight_batch;
        if (prc == 1) {
            sl->inflight_batch = NULL;
            sl->state = POOL_SLOT_RESIDENT;
            batch_unref(ctx, done_b);
        } else if (sl->pin_count == 0 && sl->internal_pin_count == 0) {
            /* Failed prefetch with no waiters or internal pins: drop failed slot cleanly. */
            sl->inflight_batch = NULL;
            pool_hash_remove_locked(ctx, sl->page_idx, s);
            pool_lru_remove_locked(ctx, s);
            pool_push_free_locked(ctx, s);
            batch_unref(ctx, done_b);
        }
    }
}

static int32_t pool_find_evictable_locked(const nvfolio_cuda_t *ctx, int clean_only) {
    for (int32_t s = ctx->lru_tail; s >= 0; s = ctx->pool_slots[s].lru_prev) {
        const pool_slot_t *sl = &ctx->pool_slots[s];
        if (sl->state != POOL_SLOT_RESIDENT || sl->pin_count > 0 || sl->internal_pin_count > 0) {
            continue;
        }
        if (clean_only && sl->dirty) continue;
        return s;
    }
    return -1;
}

static int32_t pool_find_unpinned_loading_locked(const nvfolio_cuda_t *ctx) {
    for (int32_t s = ctx->lru_tail; s >= 0; s = ctx->pool_slots[s].lru_prev) {
        const pool_slot_t *sl = &ctx->pool_slots[s];
        if (sl->state == POOL_SLOT_LOADING && sl->pin_count == 0 &&
            sl->internal_pin_count == 0 && sl->inflight_batch) {
            return s;
        }
    }
    return -1;
}

static int pool_has_evicting_locked(const nvfolio_cuda_t *ctx) {
    for (uint64_t i = 0; i < ctx->vram_pool_pages; i++) {
        if (ctx->pool_slots[i].state == POOL_SLOT_EVICTING) return 1;
    }
    return 0;
}

static int pool_has_transient_internal_pin_locked(const nvfolio_cuda_t *ctx) {
    for (uint64_t i = 0; i < ctx->vram_pool_pages; i++) {
        const pool_slot_t *sl = &ctx->pool_slots[i];
        if (sl->pin_count == 0 && sl->internal_pin_count > 0) return 1;
    }
    return 0;
}

static void record_joined_batch_locked(nvfolio_cuda_t *ctx,
                                       nvfolio_cuda_batch_t *lb,
                                       nvfolio_cuda_batch_t **out_joined_batches,
                                       size_t *io_n_joined,
                                       size_t cap) {
    if (!lb || !out_joined_batches || !io_n_joined) return;
    size_t n = *io_n_joined;
    for (size_t i = 0; i < n; i++) {
        if (out_joined_batches[i] == lb) return;
    }
    if (n < cap) {
        batch_retain(ctx, lb);
        out_joined_batches[n] = lb;
        *io_n_joined = n + 1u;
    }
}

static int sync_backing_files(nvfolio_cuda_t *ctx) {
#ifdef NVFOLIO_CUDA_USE_CUFILE
    if (ctx->cufile_active) {
        return cufile_sync_fds(ctx);
    }
#endif
    return io_engine_sync(ctx->eng);
}

/* ---------- Managed VRAM folio pool public API ---------- */

/*
 * Deduplicate caller's hot-to-cold page list into at most cap unique entries
 * (preserving priority order) before comparing against pool residency.
 */
static int dedup_target_window(const uint64_t *pages, size_t count, size_t cap,
                               uint64_t *out_unique, size_t *out_n) {
    size_t n = 0;
    if (cap <= 64u) {
        for (size_t i = 0; i < count && n < cap; i++) {
            uint64_t pg = pages[i];
            int dup = 0;
            for (size_t j = 0; j < n; j++) {
                if (out_unique[j] == pg) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) out_unique[n++] = pg;
        }
        *out_n = n;
        return 0;
    }

    size_t tsz = next_pow2_sz(cap * 2u);
    if (tsz > SIZE_MAX / sizeof(uint64_t)) return -ENOMEM;
    uint64_t *seen = malloc(tsz * sizeof(*seen));
    if (!seen) return -ENOMEM;
    for (size_t i = 0; i < tsz; i++) seen[i] = UINT64_MAX;
    size_t mask = tsz - 1u;

    for (size_t i = 0; i < count && n < cap; i++) {
        uint64_t pg = pages[i];
        size_t idx = (size_t)(hash_page_idx(pg) & mask);
        int dup = 0;
        while (seen[idx] != UINT64_MAX) {
            if (seen[idx] == pg) {
                dup = 1;
                break;
            }
            idx = (idx + 1u) & mask;
        }
        if (!dup) {
            seen[idx] = pg;
            out_unique[n++] = pg;
        }
    }
    free(seen);
    *out_n = n;
    return 0;
}

/*
 * Prefetch cold pages in a deduplicated top-K window (n_target <= vram_pool_pages),
 * protecting window slots via internal_pin_count. When wait_evicting != 0, waits
 * for evicting targets and fills optional out_joined_batches (caller unrefs),
 * out_unplaced, and out_evicting_race; non-zero return leaves all outputs empty.
 */
static int pool_prefetch_window_internal(nvfolio_cuda_t *ctx,
                                         const uint64_t *target_pages,
                                         size_t n_target,
                                         int wait_evicting,
                                         nvfolio_cuda_batch_t **out_batch,
                                         nvfolio_cuda_batch_t **out_joined_batches,
                                         size_t *out_n_joined,
                                         size_t *out_unplaced,
                                         int *out_evicting_race) {
    if (out_batch) *out_batch = NULL;
    if (out_n_joined) *out_n_joined = 0;
    if (out_unplaced) *out_unplaced = 0;
    if (out_evicting_race) *out_evicting_race = 0;
    if (n_target == 0) return 0;

    nvfolio_cuda_xfer_t *load_xfers = malloc(n_target * sizeof(*load_xfers));
    int32_t *load_slots = malloc(n_target * sizeof(*load_slots));
    nvfolio_cuda_xfer_t *evict_xfers = malloc(n_target * sizeof(*evict_xfers));
    int32_t *evict_slots = malloc(n_target * sizeof(*evict_slots));
    uint64_t *cand_pages = malloc(n_target * sizeof(*cand_pages));
    int32_t *protected_slots = malloc(n_target * sizeof(*protected_slots));
    if (!load_xfers || !load_slots || !evict_xfers || !evict_slots ||
        !cand_pages || !protected_slots) {
        free(load_xfers);
        free(load_slots);
        free(evict_xfers);
        free(evict_slots);
        free(cand_pages);
        free(protected_slots);
        return -ENOMEM;
    }

    int rc = 0;
    size_t n_joined = 0;
    pthread_mutex_lock(&ctx->pool_mu);

retry_phase1:
    pool_reap_loading_locked(ctx);

    if (wait_evicting) {
        for (size_t i = 0; i < n_target; i++) {
            int32_t existing = pool_hash_find_locked(ctx, target_pages[i]);
            if (existing >= 0 && ctx->pool_slots[existing].state == POOL_SLOT_EVICTING) {
                if (ctx->shutting_down) {
                    rc = -ECANCELED;
                    pthread_mutex_unlock(&ctx->pool_mu);
                    goto out_free;
                }
                pthread_cond_wait(&ctx->pool_cond, &ctx->pool_mu);
                goto retry_phase1;
            }
        }
    }

    /* Phase 1: Classify the bounded target hot window into kept/in-flight vs cold. */
    size_t n_cand = 0;
    size_t n_protected = 0;
    for (size_t i = 0; i < n_target; i++) {
        uint64_t pg = target_pages[i];
        int32_t existing = pool_hash_find_locked(ctx, pg);
        if (existing >= 0) {
            pool_slot_t *sl = &ctx->pool_slots[existing];
            if (sl->state == POOL_SLOT_RESIDENT || sl->state == POOL_SLOT_LOADING) {
                protected_slots[n_protected++] = existing;
            }
            continue;
        }
        cand_pages[n_cand++] = pg;
    }

    /* Before taking internal pins, wait out transient evictions / internal pins /
     * unpinned non-window loads if free+evictable capacity is below n_cand. */
    if (wait_evicting && n_cand > 0) {
        size_t total_evictable = 0;
        for (uint64_t i = 0; i < ctx->vram_pool_pages; i++) {
            const pool_slot_t *sl = &ctx->pool_slots[i];
            if (sl->state == POOL_SLOT_RESIDENT && sl->pin_count == 0 &&
                sl->internal_pin_count == 0) {
                total_evictable++;
            }
        }
        size_t prot_evictable = 0;
        for (size_t i = 0; i < n_protected; i++) {
            const pool_slot_t *sl = &ctx->pool_slots[protected_slots[i]];
            if (sl->state == POOL_SLOT_RESIDENT && sl->pin_count == 0 &&
                sl->internal_pin_count == 0) {
                prot_evictable++;
            }
        }
        size_t avail_slots = (size_t)ctx->free_top + (total_evictable - prot_evictable);
        if (avail_slots < n_cand) {
            if (pool_has_evicting_locked(ctx) || pool_has_transient_internal_pin_locked(ctx)) {
                if (ctx->shutting_down) {
                    rc = -ECANCELED;
                    pthread_mutex_unlock(&ctx->pool_mu);
                    goto out_free;
                }
                pthread_cond_wait(&ctx->pool_cond, &ctx->pool_mu);
                goto retry_phase1;
            }
            for (size_t i = 0; i < n_protected; i++) {
                ctx->pool_slots[protected_slots[i]].internal_pin_count++;
            }
            int32_t loading_s = pool_find_unpinned_loading_locked(ctx);
            nvfolio_cuda_batch_t *lb =
                (loading_s >= 0) ? ctx->pool_slots[loading_s].inflight_batch : NULL;
            if (lb) batch_retain(ctx, lb);
            for (size_t i = 0; i < n_protected; i++) {
                ctx->pool_slots[protected_slots[i]].internal_pin_count--;
            }
            if (lb) {
                pthread_mutex_unlock(&ctx->pool_mu);
                (void)nvfolio_cuda_wait_batch(ctx, lb);
                batch_unref(ctx, lb);
                pthread_mutex_lock(&ctx->pool_mu);
                goto retry_phase1;
            }
        }
    }

    /* Capture retained refs to every pre-existing POOL_SLOT_LOADING target batch
     * before any early exit or unlocked Phase-2 writeback so callers never miss -EIO. */
    if (out_joined_batches && out_n_joined) {
        for (size_t i = 0; i < n_protected; i++) {
            pool_slot_t *sl = &ctx->pool_slots[protected_slots[i]];
            if (sl->state == POOL_SLOT_LOADING && sl->inflight_batch) {
                record_joined_batch_locked(ctx, sl->inflight_batch,
                                           out_joined_batches, &n_joined, n_target);
            }
        }
    }

    if (n_cand == 0) {
        /* Refresh LRU in reverse hot-to-cold order so target_pages[0] sits at MRU head. */
        for (size_t i = n_protected; i > 0; i--) {
            int32_t s = protected_slots[i - 1];
            if (ctx->pool_slots[s].state == POOL_SLOT_RESIDENT) {
                pool_lru_touch_locked(ctx, s);
            }
        }
        if (out_n_joined) *out_n_joined = n_joined;
        pthread_mutex_unlock(&ctx->pool_mu);
        goto out_free;
    }

    /* Temporarily protect resident/loading slots in the target hot window using
     * internal_pin_count (never aliasing caller pin_count) across Phase-2 eviction. */
    for (size_t i = 0; i < n_protected; i++) {
        ctx->pool_slots[protected_slots[i]].internal_pin_count++;
    }

    /* Phase 2: Acquire free / clean-evictable slots, or batch-evict dirty victims
     * strictly outside the protected target hot window. */
    size_t n_ready_slots = 0;
    size_t n_dirty_victims = 0;
    while (n_ready_slots < n_cand) {
        int32_t s = pool_pop_free_locked(ctx);
        if (s >= 0) {
            load_slots[n_ready_slots++] = s;
            continue;
        }
        s = pool_find_evictable_locked(ctx, 1);
        if (s >= 0) {
            pool_hash_remove_locked(ctx, ctx->pool_slots[s].page_idx, s);
            pool_lru_remove_locked(ctx, s);
            ctx->pool_slots[s].state = POOL_SLOT_FREE;
            ctx->pool_slots[s].dirty = 0;
            __atomic_fetch_add(&ctx->stat_pool_evictions, 1, __ATOMIC_RELAXED);
            load_slots[n_ready_slots++] = s;
            continue;
        }
        break;
    }

    while (n_ready_slots + n_dirty_victims < n_cand) {
        int32_t s = pool_find_evictable_locked(ctx, 0);
        if (s < 0) break;
        ctx->pool_slots[s].state = POOL_SLOT_EVICTING;
        evict_slots[n_dirty_victims] = s;
        evict_xfers[n_dirty_victims].page_idx = ctx->pool_slots[s].page_idx;
        evict_xfers[n_dirty_victims].dev_ptr = pool_slot_dev_ptr(ctx, s);
        n_dirty_victims++;
    }

    if (n_dirty_victims > 0) {
        cudaEvent_t *evict_wait = NULL;
        size_t n_evict_wait = 0, cap_evict_wait = 0;
        int ev_rc = 0;
        for (size_t i = 0; i < n_dirty_victims && ev_rc == 0; i++) {
            ev_rc = ev_list_detach_slot_locked(&ctx->pool_slots[evict_slots[i]],
                                               &evict_wait, &n_evict_wait, &cap_evict_wait);
        }
        pthread_mutex_unlock(&ctx->pool_mu);

        nvfolio_cuda_batch_t *wb = NULL;
        int wb_rc = ev_rc;
        if (wb_rc == 0) {
            /* All dirty victims have pin_count==0, so every writer stream is already in evict_wait;
             * omit use_src_stream=1 to avoid stalling unrelated dirty evictions on stream 0. */
            wb_rc = submit_batch_internal(ctx, evict_xfers, n_dirty_victims, 1, 0, 0,
                                          (cudaStream_t)0, 0,
                                          evict_wait, n_evict_wait, 1, &wb);
        }
        if (wb_rc != 0) {
            ev_list_sync_and_recycle(ctx, evict_wait, n_evict_wait);
        } else {
            free(evict_wait);
            wb_rc = nvfolio_cuda_wait_batch(ctx, wb);
            batch_unref(ctx, wb);
        }
        pthread_mutex_lock(&ctx->pool_mu);

        if (wb_rc != 0) {
            for (size_t i = 0; i < n_dirty_victims; i++) {
                ctx->pool_slots[evict_slots[i]].state = POOL_SLOT_RESIDENT;
            }
            for (size_t i = 0; i < n_ready_slots; i++) {
                pool_push_free_locked(ctx, load_slots[i]);
            }
            for (size_t i = 0; i < n_protected; i++) {
                ctx->pool_slots[protected_slots[i]].internal_pin_count--;
            }
            if (n_protected > 0) pool_reap_loading_locked(ctx);
            pthread_cond_broadcast(&ctx->pool_cond);
            pthread_mutex_unlock(&ctx->pool_mu);
            rc = wb_rc;
            goto out_free;
        }

        for (size_t i = 0; i < n_dirty_victims; i++) {
            int32_t s = evict_slots[i];
            pool_hash_remove_locked(ctx, ctx->pool_slots[s].page_idx, s);
            pool_lru_remove_locked(ctx, s);
            ctx->pool_slots[s].state = POOL_SLOT_FREE;
            ctx->pool_slots[s].dirty = 0;
            load_slots[n_ready_slots++] = s;
        }
        __atomic_fetch_add(&ctx->stat_pool_evictions, n_dirty_victims, __ATOMIC_RELAXED);
        __atomic_fetch_add(&ctx->stat_pool_dirty_writebacks, n_dirty_victims, __ATOMIC_RELAXED);
        pool_reap_loading_locked(ctx);
        pthread_cond_broadcast(&ctx->pool_cond);
    }

    /* Phase 3: Re-check candidates (another thread may have loaded while we unlocked). */
    size_t n_load = 0;
    size_t slot_cursor = 0;
    size_t n_unplaced = 0;
    int evicting_race = 0;
    for (size_t i = 0; i < n_cand; i++) {
        uint64_t pg = cand_pages[i];
        int32_t ex = pool_hash_find_locked(ctx, pg);
        if (ex >= 0) {
            pool_slot_t *esl = &ctx->pool_slots[ex];
            if (esl->state == POOL_SLOT_LOADING && esl->inflight_batch) {
                record_joined_batch_locked(ctx, esl->inflight_batch,
                                           out_joined_batches, &n_joined, n_target);
            } else if (esl->state == POOL_SLOT_EVICTING) {
                evicting_race = 1;
            }
            continue;
        }
        if (slot_cursor >= n_ready_slots) {
            n_unplaced++;
            continue;
        }

        int32_t s = load_slots[slot_cursor++];
        pool_slot_t *sl = &ctx->pool_slots[s];
        pool_hash_insert_locked(ctx, pg, s);
        sl->state = POOL_SLOT_LOADING;
        sl->pin_count = 0;
        sl->internal_pin_count = 0;
        sl->dirty = 0;
        sl->dirty_gen = 0;
        sl->inflight_batch = NULL;
        pool_lru_push_mru_locked(ctx, s);

        load_xfers[n_load].page_idx = pg;
        load_xfers[n_load].dev_ptr = pool_slot_dev_ptr(ctx, s);
        load_slots[n_load] = s;
        n_load++;
    }
    /* Return any unused pre-allocated slots back to free stack. */
    for (size_t i = slot_cursor; i < n_ready_slots; i++) {
        pool_push_free_locked(ctx, load_slots[i]);
    }

    nvfolio_cuda_batch_t *batch = NULL;
    if (n_load > 0) {
        cudaEvent_t *load_wait = NULL;
        size_t n_load_wait = 0, cap_load_wait = 0;
        int ev_rc = 0;
        for (size_t i = 0; i < n_load && ev_rc == 0; i++) {
            ev_rc = ev_list_detach_slot_locked(&ctx->pool_slots[load_slots[i]],
                                               &load_wait, &n_load_wait, &cap_load_wait);
        }
        rc = (ev_rc == 0)
            ? submit_batch_internal(ctx, load_xfers, n_load, 0, 1, 0, (cudaStream_t)0, 0,
                                    load_wait, n_load_wait, 1, &batch)
            : ev_rc;
        if (rc != 0) {
            ev_list_sync_and_recycle(ctx, load_wait, n_load_wait);
            for (size_t i = 0; i < n_load; i++) {
                int32_t s = load_slots[i];
                pool_hash_remove_locked(ctx, ctx->pool_slots[s].page_idx, s);
                pool_lru_remove_locked(ctx, s);
                pool_push_free_locked(ctx, s);
            }
        } else {
            free(load_wait);
            for (size_t i = 0; i < n_load; i++) {
                batch_retain(ctx, batch);
                ctx->pool_slots[load_slots[i]].inflight_batch = batch;
            }
            if (out_batch) {
                /* Transfer our local ref to caller as caller-owned handle. */
                pthread_mutex_lock(&ctx->queue_mu);
                batch->caller_released = 0;
                pthread_mutex_unlock(&ctx->queue_mu);
                *out_batch = batch;
            } else {
                batch_unref(ctx, batch);
            }
        }
    }

    for (size_t i = 0; i < n_protected; i++) {
        ctx->pool_slots[protected_slots[i]].internal_pin_count--;
    }
    if (n_protected > 0 || slot_cursor < n_ready_slots || (rc != 0 && n_load > 0)) {
        pool_reap_loading_locked(ctx);
        pthread_cond_broadcast(&ctx->pool_cond);
    }

    if (rc == 0) {
        /* Preserve hot-to-cold LRU priority across kept and newly loaded window pages. */
        for (size_t i = n_target; i > 0; i--) {
            int32_t s = pool_hash_find_locked(ctx, target_pages[i - 1]);
            if (s >= 0 && (ctx->pool_slots[s].state == POOL_SLOT_RESIDENT ||
                           ctx->pool_slots[s].state == POOL_SLOT_LOADING)) {
                pool_lru_touch_locked(ctx, s);
            }
        }
        if (out_n_joined) *out_n_joined = n_joined;
        if (out_unplaced) *out_unplaced = n_unplaced;
        if (out_evicting_race) *out_evicting_race = evicting_race;
    }

    pthread_mutex_unlock(&ctx->pool_mu);

out_free:
    if (rc != 0 && out_joined_batches) {
        for (size_t i = 0; i < n_joined; i++) {
            batch_unref(ctx, out_joined_batches[i]);
            out_joined_batches[i] = NULL;
        }
    }
    free(load_xfers);
    free(load_slots);
    free(evict_xfers);
    free(evict_slots);
    free(cand_pages);
    free(protected_slots);
    return rc;
}

int nvfolio_cuda_pool_prefetch_async(nvfolio_cuda_t *ctx,
                                     const uint64_t *pages,
                                     size_t count,
                                     nvfolio_cuda_batch_t **out_batch) {
    if (out_batch) *out_batch = NULL;
    if (!ctx || !pages || count == 0 || ctx->vram_pool_pages == 0) return -EINVAL;

    for (size_t i = 0; i < count; i++) {
        if (pages[i] >= ctx->num_pages) return -EINVAL;
    }

    size_t max_take = count;
    if ((uint64_t)max_take > ctx->vram_pool_pages) max_take = (size_t)ctx->vram_pool_pages;

    uint64_t *target_pages = malloc(max_take * sizeof(*target_pages));
    if (!target_pages) return -ENOMEM;

    size_t n_target = 0;
    int rc = dedup_target_window(pages, count, max_take, target_pages, &n_target);
    if (rc == 0) {
        rc = pool_prefetch_window_internal(ctx, target_pages, n_target, 0,
                                           out_batch, NULL, NULL, NULL, NULL);
    }
    free(target_pages);
    return rc;
}

int nvfolio_cuda_pool_acquire(nvfolio_cuda_t *ctx,
                              uint64_t page_idx,
                              int for_write,
                              void **out_dev_ptr) {
    if (out_dev_ptr) *out_dev_ptr = NULL;
    if (!ctx || !out_dev_ptr || ctx->vram_pool_pages == 0 || page_idx >= ctx->num_pages) {
        return -EINVAL;
    }

    pthread_mutex_lock(&ctx->pool_mu);

    for (;;) {
        int32_t s = pool_hash_find_locked(ctx, page_idx);
        if (s >= 0) {
            pool_slot_t *sl = &ctx->pool_slots[s];
            if (sl->state == POOL_SLOT_RESIDENT) {
                sl->pin_count++;
                if (for_write) {
                    sl->dirty = 1;
                    sl->dirty_gen++;
                }
                pool_lru_touch_locked(ctx, s);
                __atomic_fetch_add(&ctx->stat_pool_hits, 1, __ATOMIC_RELAXED);
                *out_dev_ptr = pool_slot_dev_ptr(ctx, s);
                pthread_mutex_unlock(&ctx->pool_mu);
                return 0;
            }
            if (sl->state == POOL_SLOT_LOADING) {
                nvfolio_cuda_batch_t *b = sl->inflight_batch;
                batch_retain(ctx, b);
                sl->pin_count++;
                pthread_mutex_unlock(&ctx->pool_mu);

                int rc = nvfolio_cuda_wait_batch(ctx, b);

                pthread_mutex_lock(&ctx->pool_mu);
                if (rc == 0) {
                    if (sl->state == POOL_SLOT_LOADING && sl->inflight_batch == b) {
                        sl->inflight_batch = NULL;
                        sl->state = POOL_SLOT_RESIDENT;
                        batch_unref(ctx, b);
                    }
                    if (for_write) {
                        sl->dirty = 1;
                        sl->dirty_gen++;
                    }
                    pool_lru_touch_locked(ctx, s);
                    __atomic_fetch_add(&ctx->stat_pool_hits, 1, __ATOMIC_RELAXED);
                    *out_dev_ptr = pool_slot_dev_ptr(ctx, s);
                    pthread_mutex_unlock(&ctx->pool_mu);
                    batch_unref(ctx, b);
                    return 0;
                }
                sl->pin_count--;
                if (sl->pin_count == 0 && sl->internal_pin_count == 0 &&
                    sl->state == POOL_SLOT_LOADING && sl->inflight_batch == b) {
                    sl->inflight_batch = NULL;
                    pool_hash_remove_locked(ctx, sl->page_idx, s);
                    pool_lru_remove_locked(ctx, s);
                    pool_push_free_locked(ctx, s);
                    batch_unref(ctx, b);
                }
                pthread_cond_broadcast(&ctx->pool_cond);
                pthread_mutex_unlock(&ctx->pool_mu);
                batch_unref(ctx, b);
                return rc;
            }
            /* POOL_SLOT_EVICTING: wait for eviction writeback to complete, then retry. */
            if (ctx->shutting_down) {
                pthread_mutex_unlock(&ctx->pool_mu);
                return -ECANCELED;
            }
            pthread_cond_wait(&ctx->pool_cond, &ctx->pool_mu);
            continue;
        }

        /* Cache miss: reap completed prefetches first to maximize free/evictable slots. */
        pool_reap_loading_locked(ctx);

        int32_t slot = pool_pop_free_locked(ctx);
        if (slot < 0) {
            int32_t victim = pool_find_evictable_locked(ctx, 0);
            if (victim >= 0) {
                pool_slot_t *vsl = &ctx->pool_slots[victim];
                if (!vsl->dirty) {
                    pool_hash_remove_locked(ctx, vsl->page_idx, victim);
                    pool_lru_remove_locked(ctx, victim);
                    __atomic_fetch_add(&ctx->stat_pool_evictions, 1, __ATOMIC_RELAXED);
                    slot = victim;
                } else {
                    uint64_t evict_pg = vsl->page_idx;
                    nvfolio_cuda_xfer_t wb_xfer = {
                        .page_idx = evict_pg,
                        .dev_ptr = pool_slot_dev_ptr(ctx, victim),
                    };
                    cudaEvent_t *evict_evs = NULL;
                    size_t n_evict_evs = 0, cap_evict_evs = 0;
                    int ev_rc = ev_list_detach_slot_locked(vsl, &evict_evs, &n_evict_evs, &cap_evict_evs);
                    vsl->state = POOL_SLOT_EVICTING;
                    pthread_mutex_unlock(&ctx->pool_mu);

                    nvfolio_cuda_batch_t *wb = NULL;
                    /* Unpinned dirty victim already recorded every writer stream in evict_evs;
                     * omit use_src_stream=1 to prevent cross-slot HOL stalls behind stream 0. */
                    int wb_rc = (ev_rc == 0)
                        ? submit_batch_internal(ctx, &wb_xfer, 1, 1, 0, 0,
                                                (cudaStream_t)0, 0,
                                                evict_evs, n_evict_evs, 1, &wb)
                        : ev_rc;
                    if (wb_rc != 0) {
                        ev_list_sync_and_recycle(ctx, evict_evs, n_evict_evs);
                    } else {
                        free(evict_evs);
                        wb_rc = nvfolio_cuda_wait_batch(ctx, wb);
                        batch_unref(ctx, wb);
                    }

                    pthread_mutex_lock(&ctx->pool_mu);
                    if (wb_rc != 0) {
                        vsl->state = POOL_SLOT_RESIDENT;
                        pthread_cond_broadcast(&ctx->pool_cond);
                        pthread_mutex_unlock(&ctx->pool_mu);
                        return wb_rc;
                    }
                    pool_hash_remove_locked(ctx, evict_pg, victim);
                    pool_lru_remove_locked(ctx, victim);
                    vsl->dirty = 0;
                    __atomic_fetch_add(&ctx->stat_pool_evictions, 1, __ATOMIC_RELAXED);
                    __atomic_fetch_add(&ctx->stat_pool_dirty_writebacks, 1, __ATOMIC_RELAXED);
                    pthread_cond_broadcast(&ctx->pool_cond);

                    /* Re-check if another thread inserted page_idx while we wrote back. */
                    if (pool_hash_find_locked(ctx, page_idx) >= 0) {
                        pool_push_free_locked(ctx, victim);
                        continue;
                    }
                    slot = victim;
                }
            } else {
                if (pool_has_evicting_locked(ctx) || pool_has_transient_internal_pin_locked(ctx)) {
                    if (ctx->shutting_down) {
                        pthread_mutex_unlock(&ctx->pool_mu);
                        return -ECANCELED;
                    }
                    pthread_cond_wait(&ctx->pool_cond, &ctx->pool_mu);
                    continue;
                }
                int32_t loading_s = pool_find_unpinned_loading_locked(ctx);
                if (loading_s >= 0) {
                    nvfolio_cuda_batch_t *lb = ctx->pool_slots[loading_s].inflight_batch;
                    batch_retain(ctx, lb);
                    pthread_mutex_unlock(&ctx->pool_mu);
                    (void)nvfolio_cuda_wait_batch(ctx, lb);
                    batch_unref(ctx, lb);
                    pthread_mutex_lock(&ctx->pool_mu);
                    pool_reap_loading_locked(ctx);
                    continue;
                }
                /* Every slot in the VRAM pool is currently pinned. */
                pthread_mutex_unlock(&ctx->pool_mu);
                return -ENOSPC;
            }
        }

        /* Install slot in POOL_SLOT_LOADING and issue demand NVMe read. */
        pool_slot_t *sl = &ctx->pool_slots[slot];
        pool_hash_insert_locked(ctx, page_idx, slot);
        sl->state = POOL_SLOT_LOADING;
        sl->pin_count = 1;
        sl->internal_pin_count = 0;
        sl->dirty = for_write ? 1 : 0;
        sl->dirty_gen = for_write ? 1u : 0u;
        sl->inflight_batch = NULL;
        pool_lru_push_mru_locked(ctx, slot);
        __atomic_fetch_add(&ctx->stat_pool_misses, 1, __ATOMIC_RELAXED);

        nvfolio_cuda_xfer_t ld_xfer = {
            .page_idx = page_idx,
            .dev_ptr = pool_slot_dev_ptr(ctx, slot),
        };
        cudaEvent_t *load_evs = NULL;
        size_t n_load_evs = 0, cap_load_evs = 0;
        int ev_rc = ev_list_detach_slot_locked(sl, &load_evs, &n_load_evs, &cap_load_evs);
        nvfolio_cuda_batch_t *b = NULL;
        int rc = (ev_rc == 0)
            ? submit_batch_internal(ctx, &ld_xfer, 1, 0, 0, 0, (cudaStream_t)0, 0,
                                    load_evs, n_load_evs, 1, &b)
            : ev_rc;
        if (rc != 0) {
            ev_list_sync_and_recycle(ctx, load_evs, n_load_evs);
            pool_hash_remove_locked(ctx, page_idx, slot);
            pool_lru_remove_locked(ctx, slot);
            pool_push_free_locked(ctx, slot);
            pthread_cond_broadcast(&ctx->pool_cond);
            pthread_mutex_unlock(&ctx->pool_mu);
            return rc;
        }
        free(load_evs);
        batch_retain(ctx, b);
        sl->inflight_batch = b;
        pthread_mutex_unlock(&ctx->pool_mu);

        rc = nvfolio_cuda_wait_batch(ctx, b);

        pthread_mutex_lock(&ctx->pool_mu);
        if (rc == 0) {
            if (sl->state == POOL_SLOT_LOADING && sl->inflight_batch == b) {
                sl->inflight_batch = NULL;
                sl->state = POOL_SLOT_RESIDENT;
                batch_unref(ctx, b);
            }
            *out_dev_ptr = pool_slot_dev_ptr(ctx, slot);
            pthread_mutex_unlock(&ctx->pool_mu);
            batch_unref(ctx, b);
            return 0;
        }

        sl->pin_count--;
        if (sl->pin_count == 0 && sl->internal_pin_count == 0 &&
            sl->state == POOL_SLOT_LOADING && sl->inflight_batch == b) {
            sl->inflight_batch = NULL;
            pool_hash_remove_locked(ctx, page_idx, slot);
            pool_lru_remove_locked(ctx, slot);
            pool_push_free_locked(ctx, slot);
            batch_unref(ctx, b);
        }
        pthread_cond_broadcast(&ctx->pool_cond);
        pthread_mutex_unlock(&ctx->pool_mu);
        batch_unref(ctx, b);
        return rc;
    }
}

int nvfolio_cuda_pool_mark_dirty(nvfolio_cuda_t *ctx, uint64_t page_idx) {
    if (!ctx || ctx->vram_pool_pages == 0 || page_idx >= ctx->num_pages) return -EINVAL;

    pthread_mutex_lock(&ctx->pool_mu);
    pool_reap_loading_locked(ctx);
    int32_t s = pool_hash_find_locked(ctx, page_idx);
    if (s < 0) {
        pthread_mutex_unlock(&ctx->pool_mu);
        return -ENOENT;
    }
    pool_slot_t *sl = &ctx->pool_slots[s];
    if (sl->state != POOL_SLOT_RESIDENT || sl->pin_count == 0) {
        pthread_mutex_unlock(&ctx->pool_mu);
        return -EINVAL;
    }
    sl->dirty = 1;
    sl->dirty_gen++;
    pthread_mutex_unlock(&ctx->pool_mu);
    return 0;
}

int nvfolio_cuda_pool_release_on_stream(nvfolio_cuda_t *ctx,
                                        uint64_t page_idx,
                                        cudaStream_t caller_stream) {
    if (!ctx || ctx->vram_pool_pages == 0 || page_idx >= ctx->num_pages) return -EINVAL;

    dev_guard_t g;
    int g_ok = (dev_guard_enter(ctx->device_id, &g) == 0);

    pthread_mutex_lock(&ctx->pool_mu);
    pool_reap_loading_locked(ctx);
    int32_t s = pool_hash_find_locked(ctx, page_idx);
    if (s < 0) {
        pthread_mutex_unlock(&ctx->pool_mu);
        if (g_ok) dev_guard_exit(&g);
        return -ENOENT;
    }
    pool_slot_t *sl = &ctx->pool_slots[s];
    if (sl->state != POOL_SLOT_RESIDENT || sl->pin_count == 0) {
        pthread_mutex_unlock(&ctx->pool_mu);
        if (g_ok) dev_guard_exit(&g);
        return -EINVAL;
    }
    if (g_ok) {
        cudaEvent_t ev = NULL;
        cudaError_t ce = ev_pool_get(ctx, &ev);
        if (ce == cudaSuccess) {
            ce = cudaEventRecord(ev, caller_stream);
        }
        if (ce == cudaSuccess) {
            /* Key by physical stream ID (cudaStreamGetId) rather than raw cudaStream_t handle:
             * cudaStreamPerThread aliases one sentinel handle across distinct per-thread streams,
             * and cudaStreamDestroy+Create can reuse handle addresses. When ID query is unavailable,
             * append without deduplicating so no active stream's release fence is ever overwritten. */
            unsigned long long sid = 0ULL;
            int has_sid = 0;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
            if (cudaStreamGetId(caller_stream, &sid) == cudaSuccess) {
                has_sid = 1;
            }
#endif
            int replaced = 0;
            if (has_sid) {
                for (size_t i = 0; i < sl->rel_ev_cnt; i++) {
                    if (sl->rel_evs[i].has_stream_id && sl->rel_evs[i].stream_id == sid) {
                        cudaEvent_t old_ev = sl->rel_evs[i].ev;
                        sl->rel_evs[i].ev = ev;
                        ev_pool_put(ctx, old_ev);
                        replaced = 1;
                        break;
                    }
                }
            }
            if (!replaced) {
                /* Reap already-completed events before growing so hot slots touched by
                 * many ephemeral threads/streams stay bounded in memory. */
                if (sl->rel_ev_cnt == sl->rel_ev_cap && sl->rel_ev_cnt > 0) {
                    size_t w = 0;
                    for (size_t i = 0; i < sl->rel_ev_cnt; i++) {
                        if (cudaEventQuery(sl->rel_evs[i].ev) == cudaSuccess) {
                            ev_pool_put(ctx, sl->rel_evs[i].ev);
                        } else {
                            sl->rel_evs[w++] = sl->rel_evs[i];
                        }
                    }
                    sl->rel_ev_cnt = w;
                }
                if (sl->rel_ev_cnt == sl->rel_ev_cap) {
                    size_t ncap = (sl->rel_ev_cap > 0) ? (sl->rel_ev_cap * 2u) : 2u;
                    slot_rel_ev_t *grown = realloc(sl->rel_evs, ncap * sizeof(*grown));
                    if (grown) {
                        sl->rel_evs = grown;
                        sl->rel_ev_cap = ncap;
                    }
                }
                if (sl->rel_ev_cnt < sl->rel_ev_cap) {
                    sl->rel_evs[sl->rel_ev_cnt].ev = ev;
                    sl->rel_evs[sl->rel_ev_cnt].stream_id = sid;
                    sl->rel_evs[sl->rel_ev_cnt].has_stream_id = has_sid;
                    sl->rel_ev_cnt++;
                } else {
                    ev_pool_put(ctx, ev);
                    (void)cudaStreamSynchronize(caller_stream);
                }
            }
        } else {
            if (ev) ev_pool_put(ctx, ev);
            __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
            (void)cudaStreamSynchronize(caller_stream);
        }
    } else {
        __atomic_fetch_add(&ctx->stat_cuda_errors, 1, __ATOMIC_RELAXED);
    }
    sl->pin_count--;
    pool_lru_touch_locked(ctx, s);
    pthread_cond_broadcast(&ctx->pool_cond);
    pthread_mutex_unlock(&ctx->pool_mu);
    if (g_ok) dev_guard_exit(&g);
    return 0;
}

int nvfolio_cuda_pool_release(nvfolio_cuda_t *ctx, uint64_t page_idx) {
    return nvfolio_cuda_pool_release_on_stream(ctx, page_idx, (cudaStream_t)0);
}

int nvfolio_cuda_pool_warm(nvfolio_cuda_t *ctx, const uint64_t *pages, size_t count) {
    if (!ctx || !pages || count == 0 || ctx->vram_pool_pages == 0) return -EINVAL;
    for (size_t i = 0; i < count; i++) {
        if (pages[i] >= ctx->num_pages) return -EINVAL;
    }

    size_t max_take = count;
    if ((uint64_t)max_take > ctx->vram_pool_pages) max_take = (size_t)ctx->vram_pool_pages;
    uint64_t *target_pages = malloc(max_take * sizeof(*target_pages));
    nvfolio_cuda_batch_t **joined_batches = malloc(max_take * sizeof(*joined_batches));
    if (!target_pages || !joined_batches) {
        free(joined_batches);
        free(target_pages);
        return -ENOMEM;
    }

    size_t n_target = 0;
    int rc = dedup_target_window(pages, count, max_take, target_pages, &n_target);
    if (rc != 0) {
        free(joined_batches);
        free(target_pages);
        return rc;
    }

    int first_err = 0;
    for (;;) {
        nvfolio_cuda_batch_t *batch = NULL;
        size_t n_joined = 0;
        size_t n_unplaced = 0;
        int evicting_race = 0;

        rc = pool_prefetch_window_internal(ctx, target_pages, n_target, 1,
                                           &batch, joined_batches, &n_joined,
                                           &n_unplaced, &evicting_race);
        if (rc != 0) {
            if (first_err == 0) first_err = rc;
            break;
        }

        if (batch) {
            int brc = nvfolio_cuda_wait_batch(ctx, batch);
            nvfolio_cuda_release_batch(ctx, batch);
            if (brc != 0 && first_err == 0) first_err = brc;
        }

        /* Wait on every pre-existing POOL_SLOT_LOADING target batch captured before
         * reaping so I/O failures on joined targets are never swallowed. */
        for (size_t i = 0; i < n_joined; i++) {
            int jrc = nvfolio_cuda_wait_batch(ctx, joined_batches[i]);
            batch_unref(ctx, joined_batches[i]);
            if (jrc != 0 && first_err == 0) first_err = jrc;
        }

        pthread_mutex_lock(&ctx->pool_mu);
        pool_reap_loading_locked(ctx);
        if (first_err == 0) {
            for (size_t i = n_target; i > 0; i--) {
                int32_t s = pool_hash_find_locked(ctx, target_pages[i - 1]);
                if (s >= 0 && ctx->pool_slots[s].state == POOL_SLOT_RESIDENT) {
                    pool_lru_touch_locked(ctx, s);
                }
            }
        }
        pthread_mutex_unlock(&ctx->pool_mu);

        if (first_err == 0 && evicting_race) {
            continue;
        }
        if (first_err == 0 && n_unplaced > 0) {
            first_err = -ENOSPC;
        }
        break;
    }

    free(joined_batches);
    free(target_pages);
    return first_err;
}

#if defined(NVFOLIO_TEST_HOOKS) && NVFOLIO_TEST_HOOKS
static uint64_t g_test_flush_post_unlock_delay_ns = 0;

void nvfolio_cuda_test_set_flush_delay_ns(uint64_t delay_ns) {
    __atomic_store_n(&g_test_flush_post_unlock_delay_ns, delay_ns, __ATOMIC_RELEASE);
}
#endif

int nvfolio_cuda_pool_flush(nvfolio_cuda_t *ctx) {
    if (!ctx || ctx->vram_pool_pages == 0) return -EINVAL;

    size_t cap = (size_t)ctx->vram_pool_pages;
    nvfolio_cuda_xfer_t *xfers = malloc(cap * sizeof(*xfers));
    int32_t *slot_ids = malloc(cap * sizeof(*slot_ids));
    uint64_t *snap_gens = malloc(cap * sizeof(*snap_gens));
    uint8_t *snap_pinned = malloc(cap * sizeof(*snap_pinned));
    if (!xfers || !slot_ids || !snap_gens || !snap_pinned) {
        free(xfers);
        free(slot_ids);
        free(snap_gens);
        free(snap_pinned);
        return -ENOMEM;
    }

    pthread_mutex_lock(&ctx->pool_mu);
    /* Serialize concurrent pool_flush() calls (ctx->flushing) so a second flusher cannot
     * observe an emptied rel_evs list after the first detached wait events and overtake it. */
    while (pool_has_evicting_locked(ctx) || ctx->flushing) {
        if (ctx->shutting_down) {
            pthread_mutex_unlock(&ctx->pool_mu);
            free(xfers);
            free(slot_ids);
            free(snap_gens);
            free(snap_pinned);
            return -ECANCELED;
        }
        pthread_cond_wait(&ctx->pool_cond, &ctx->pool_mu);
    }
    pool_reap_loading_locked(ctx);

    size_t n_dirty = 0;
    int any_snap_pinned = 0;
    cudaEvent_t *flush_wait = NULL;
    size_t n_flush_wait = 0, cap_flush_wait = 0;
    int ev_rc = 0;
    for (uint64_t i = 0; i < ctx->vram_pool_pages; i++) {
        int32_t s = (int32_t)i;
        pool_slot_t *sl = &ctx->pool_slots[s];
        if (sl->state == POOL_SLOT_RESIDENT && sl->dirty) {
            if (ev_rc == 0) {
                ev_rc = ev_list_detach_slot_locked(sl, &flush_wait, &n_flush_wait, &cap_flush_wait);
            }
            sl->internal_pin_count++;
            xfers[n_dirty].page_idx = sl->page_idx;
            xfers[n_dirty].dev_ptr = pool_slot_dev_ptr(ctx, s);
            slot_ids[n_dirty] = s;
            snap_gens[n_dirty] = sl->dirty_gen;
            snap_pinned[n_dirty] = (sl->pin_count > 0u) ? 1u : 0u;
            if (snap_pinned[n_dirty]) any_snap_pinned = 1;
            n_dirty++;
        }
    }
    if (n_dirty > 0) {
        ctx->flushing = 1;
    }
    pthread_mutex_unlock(&ctx->pool_mu);
#if defined(NVFOLIO_TEST_HOOKS) && NVFOLIO_TEST_HOOKS
    {
        uint64_t delay_ns = __atomic_load_n(&g_test_flush_post_unlock_delay_ns, __ATOMIC_ACQUIRE);
        if (delay_ns > 0 && n_flush_wait > 0) {
            struct timespec ts = {
                (time_t)(delay_ns / 1000000000ULL),
                (long)(delay_ns % 1000000000ULL),
            };
            struct timespec rem;
            while (nanosleep(&ts, &rem) == -1 && errno == EINTR) {
                ts = rem;
            }
        }
    }
#endif

    int rc = ev_rc;
    if (rc == 0 && n_dirty > 0) {
        nvfolio_cuda_batch_t *wb = NULL;
        rc = submit_batch_internal(ctx, xfers, n_dirty, 1, 0, any_snap_pinned, (cudaStream_t)0, 0,
                                   flush_wait, n_flush_wait, 1, &wb);
        if (rc == 0) {
            free(flush_wait);
            flush_wait = NULL;
            n_flush_wait = 0;
            rc = nvfolio_cuda_wait_batch(ctx, wb);
            batch_unref(ctx, wb);
        }
    }
    if (flush_wait) {
        ev_list_sync_and_recycle(ctx, flush_wait, n_flush_wait);
    }
    if (rc == 0) {
        rc = sync_backing_files(ctx);
    }

    if (n_dirty > 0) {
        pthread_mutex_lock(&ctx->pool_mu);
        for (size_t i = 0; i < n_dirty; i++) {
            pool_slot_t *sl = &ctx->pool_slots[slot_ids[i]];
            sl->internal_pin_count--;
            /* Clear dirty ONLY if no caller held a pin at snapshot time or completion time
             * and no new dirty_gen was issued while writeback was in flight. */
            if (rc == 0 && sl->dirty_gen == snap_gens[i] &&
                !snap_pinned[i] && sl->pin_count == 0u) {
                sl->dirty = 0;
            }
        }
        if (rc == 0) {
            __atomic_fetch_add(&ctx->stat_pool_dirty_writebacks, n_dirty, __ATOMIC_RELAXED);
        }
        ctx->flushing = 0;
        pthread_cond_broadcast(&ctx->pool_cond);
        pthread_mutex_unlock(&ctx->pool_mu);
    }

    free(xfers);
    free(slot_ids);
    free(snap_gens);
    free(snap_pinned);
    return rc;
}

/* ---------- Lifecycle & Stats ---------- */

int nvfolio_cuda_create(const nvfolio_cuda_config_t *cfg, nvfolio_cuda_t **out) {
    if (out) *out = NULL;
    if (!cfg || !out) return -EINVAL;

    if (cfg->num_pages == 0) return -EINVAL;
    if (cfg->num_backing_files < 0 || cfg->num_backing_files > IO_ENGINE_MAX_FILES) return -EINVAL;
    if (cfg->prefer_cufile < NVFOLIO_CUDA_CUFILE_OFF ||
        cfg->prefer_cufile > NVFOLIO_CUDA_CUFILE_ALLOW_COMPAT) {
        return -EINVAL;
    }

    const char *paths[IO_ENGINE_MAX_FILES];
    int num_files = 0;
    if (cfg->num_backing_files == 0) {
        if (!cfg->backing_path || cfg->backing_path[0] == '\0') return -EINVAL;
        paths[0] = cfg->backing_path;
        num_files = 1;
    } else {
        num_files = cfg->num_backing_files;
        for (int i = 0; i < num_files; i++) {
            if (!cfg->backing_paths[i] || cfg->backing_paths[i][0] == '\0') return -EINVAL;
            paths[i] = cfg->backing_paths[i];
        }
    }

    size_t page_size = (cfg->page_size == 0) ? NVFOLIO_CUDA_DEFAULT_PAGE_SIZE : cfg->page_size;
    if (page_size < 4096u || (page_size % 4096u) != 0u || page_size > NVFOLIO_CUDA_MAX_PAGE_SIZE) {
        return -EINVAL;
    }

    uint64_t total_backing_bytes = 0;
    if (__builtin_mul_overflow(cfg->num_pages, (uint64_t)page_size, &total_backing_bytes) ||
        cfg->num_pages > (uint64_t)INT64_MAX / (uint64_t)page_size) {
        return -EOVERFLOW;
    }

    uint32_t staging_slots =
        (cfg->staging_slots == 0) ? NVFOLIO_CUDA_DEFAULT_STAGING_SLOTS : cfg->staging_slots;
    if (staging_slots > NVFOLIO_CUDA_MAX_STAGING_SLOTS) return -EINVAL;

    size_t staging_bytes = 0;
    if (__builtin_mul_overflow((size_t)staging_slots, page_size, &staging_bytes)) {
        return -EOVERFLOW;
    }

    uint32_t queue_depth =
        (cfg->queue_depth == 0) ? NVFOLIO_CUDA_DEFAULT_QUEUE_DEPTH : cfg->queue_depth;
    if (queue_depth > NVFOLIO_CUDA_MAX_QUEUE_DEPTH) return -EINVAL;

    size_t vram_bytes = 0;
    if (cfg->vram_pool_pages > 0) {
        if (cfg->vram_pool_pages > (uint64_t)INT32_MAX ||
            __builtin_mul_overflow((size_t)cfg->vram_pool_pages, page_size, &vram_bytes)) {
            return -EOVERFLOW;
        }
    }

    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce != cudaSuccess) return cuda_err_to_errno(ce);
    if (cfg->device_id < 0 || cfg->device_id >= dev_count) return -EINVAL;

    nvfolio_cuda_t *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return -ENOMEM;

    ctx->backend = NVFOLIO_CUDA_BACKEND_PINNED_URING;
    ctx->device_id = cfg->device_id;
    ctx->num_files = num_files;
    ctx->num_pages = cfg->num_pages;
    ctx->page_size = page_size;
    ctx->stripe_pages = (page_size <= 65536u) ? (131072u / page_size) : 1u;
    ctx->staging_slots_cnt = staging_slots;
    ctx->staging_bytes = staging_bytes;
    ctx->queue_depth = queue_depth;
    ctx->max_io_inflight = (staging_slots < queue_depth) ? staging_slots : queue_depth;
    ctx->vram_pool_pages = cfg->vram_pool_pages;
    ctx->vram_pool_bytes = vram_bytes;
    ctx->lru_head = -1;
    ctx->lru_tail = -1;
#ifdef NVFOLIO_CUDA_USE_CUFILE
    for (int i = 0; i < IO_ENGINE_MAX_FILES; i++) ctx->cufile_fds[i] = -1;
#endif

    pthread_mutex_init(&ctx->queue_mu, NULL);
    pthread_cond_init(&ctx->queue_cond, NULL);
    pthread_cond_init(&ctx->batch_cond, NULL);
    pthread_mutex_init(&ctx->pool_mu, NULL);
    pthread_cond_init(&ctx->pool_cond, NULL);
    pthread_mutex_init(&ctx->ev_pool_mu, NULL);

    /* Transactional two-phase open: open/create backing files without touching
     * pre-existing files until all CUDA and pool allocations succeed. */
    int err = io_engine_open_striped_deferred(paths, num_files, cfg->num_pages, page_size,
                                              queue_depth, 1, 0, &ctx->eng);
    if (err != 0) goto fail;

    dev_guard_t g;
    err = dev_guard_enter(ctx->device_id, &g);
    if (err != 0) goto fail;

    ce = cudaHostAlloc((void **)&ctx->staging_base, staging_bytes, cudaHostAllocDefault);
    if (ce != cudaSuccess) {
        (void)cudaGetLastError();
        err = cuda_err_to_errno(ce);
        dev_guard_exit(&g);
        goto fail;
    }
    if (((uintptr_t)ctx->staging_base % 4096u) != 0u) {
        err = -EIO;
        dev_guard_exit(&g);
        goto fail;
    }
    memset(ctx->staging_base, 0, staging_bytes);

    ctx->stg_slots = calloc(staging_slots, sizeof(*ctx->stg_slots));
    ctx->h2d_ring = calloc(staging_slots, sizeof(*ctx->h2d_ring));
    ctx->d2h_ring = calloc(staging_slots, sizeof(*ctx->d2h_ring));
    if (!ctx->stg_slots || !ctx->h2d_ring || !ctx->d2h_ring) {
        err = -ENOMEM;
        dev_guard_exit(&g);
        goto fail;
    }

    for (uint32_t i = 0; i < staging_slots; i++) {
        ce = cudaEventCreateWithFlags(&ctx->stg_slots[i].ev, cudaEventDisableTiming);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            err = cuda_err_to_errno(ce);
            dev_guard_exit(&g);
            goto fail;
        }
    }

    ce = cudaStreamCreateWithFlags(&ctx->h2d_stream, cudaStreamNonBlocking);
    if (ce == cudaSuccess) {
        ce = cudaStreamCreateWithFlags(&ctx->d2h_stream, cudaStreamNonBlocking);
    }
    if (ce == cudaSuccess) {
        ce = cudaEventCreateWithFlags(&ctx->last_h2d_event, cudaEventDisableTiming);
    }
    if (ce != cudaSuccess) {
        (void)cudaGetLastError();
        err = cuda_err_to_errno(ce);
        dev_guard_exit(&g);
        goto fail;
    }

    if (ctx->vram_pool_pages > 0) {
        size_t vram_free = 0;
        size_t vram_total = 0;
        if (cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess && vram_bytes > vram_total) {
            err = -ENOMEM;
            dev_guard_exit(&g);
            goto fail;
        }
        ce = cudaMalloc((void **)&ctx->vram_pool_base, vram_bytes);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            err = cuda_err_to_errno(ce);
            dev_guard_exit(&g);
            goto fail;
        }

        size_t nbuckets = next_pow2_sz((size_t)ctx->vram_pool_pages * 2u);
        ctx->hash_mask = nbuckets - 1u;
        ctx->pool_slots = calloc((size_t)ctx->vram_pool_pages, sizeof(*ctx->pool_slots));
        ctx->hash_buckets = malloc(nbuckets * sizeof(*ctx->hash_buckets));
        ctx->free_stack = malloc((size_t)ctx->vram_pool_pages * sizeof(*ctx->free_stack));
        if (!ctx->pool_slots || !ctx->hash_buckets || !ctx->free_stack) {
            err = -ENOMEM;
            dev_guard_exit(&g);
            goto fail;
        }
        for (size_t i = 0; i < nbuckets; i++) ctx->hash_buckets[i] = -1;
        for (uint64_t i = 0; i < ctx->vram_pool_pages; i++) {
            int32_t s = (int32_t)(ctx->vram_pool_pages - 1u - i);
            ctx->pool_slots[i].lru_prev = -1;
            ctx->pool_slots[i].lru_next = -1;
            ctx->pool_slots[i].hash_next = -1;
            ctx->free_stack[i] = s;
        }
        ctx->free_top = (int32_t)ctx->vram_pool_pages;

        size_t ev_cap = (size_t)ctx->vram_pool_pages * 2u;
        if (ev_cap < 16u) ev_cap = 16u;
        if (ev_cap > 4096u) ev_cap = 4096u;
        ctx->ev_free = calloc(ev_cap, sizeof(*ctx->ev_free));
        if (!ctx->ev_free) {
            err = -ENOMEM;
            dev_guard_exit(&g);
            goto fail;
        }
        ctx->ev_free_cap = ev_cap;
        size_t prefill = (size_t)ctx->vram_pool_pages;
        if (prefill > ev_cap) prefill = ev_cap;
        for (size_t i = 0; i < prefill; i++) {
            ce = cudaEventCreateWithFlags(&ctx->ev_free[i], cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                (void)cudaGetLastError();
                err = cuda_err_to_errno(ce);
                dev_guard_exit(&g);
                goto fail;
            }
            ctx->ev_free_cnt++;
        }
    }

    err = io_engine_commit_backing(ctx->eng, cfg->unlink_on_close ? 1 : 0);
    if (err != 0) {
        dev_guard_exit(&g);
        goto fail;
    }

#ifdef NVFOLIO_CUDA_USE_CUFILE
    cufile_try_init(ctx, paths, cfg->prefer_cufile);
#endif

    dev_guard_exit(&g);

    int prc = pthread_create(&ctx->worker_thread, NULL, worker_main, ctx);
    if (prc != 0) {
        err = -prc;
        goto fail;
    }
    ctx->worker_started = 1;

    pthread_mutex_lock(&ctx->queue_mu);
    while (!ctx->worker_ready) {
        pthread_cond_wait(&ctx->queue_cond, &ctx->queue_mu);
    }
    err = ctx->worker_init_err;
    pthread_mutex_unlock(&ctx->queue_mu);
    if (err != 0) goto fail;

    io_engine_set_unlink_on_close(ctx->eng, cfg->unlink_on_close ? 1 : 0);

    *out = ctx;
    return 0;

fail:
    nvfolio_cuda_destroy(ctx);
    return err;
}

void nvfolio_cuda_destroy(nvfolio_cuda_t *ctx) {
    if (!ctx) return;

    pthread_mutex_lock(&ctx->pool_mu);
    ctx->shutting_down = 1;
    pthread_cond_broadcast(&ctx->pool_cond);
    pthread_mutex_unlock(&ctx->pool_mu);

    if (ctx->worker_started) {
        pthread_mutex_lock(&ctx->queue_mu);
        ctx->stop_worker = 1;
        pthread_cond_broadcast(&ctx->queue_cond);
        pthread_mutex_unlock(&ctx->queue_mu);
        (void)pthread_join(ctx->worker_thread, NULL);
        ctx->worker_started = 0;
    }

    pthread_mutex_lock(&ctx->ev_pool_mu);
    ctx->ev_pool_destroying = 1;
    pthread_mutex_unlock(&ctx->ev_pool_mu);

    dev_guard_t g;
    int g_ok = (dev_guard_enter(ctx->device_id, &g) == 0);

    if (ctx->h2d_stream) (void)cudaStreamSynchronize(ctx->h2d_stream);
    if (ctx->d2h_stream) (void)cudaStreamSynchronize(ctx->d2h_stream);

    if (ctx->pool_slots) {
        for (uint64_t i = 0; i < ctx->vram_pool_pages; i++) {
            if (ctx->pool_slots[i].inflight_batch) {
                batch_unref(ctx, ctx->pool_slots[i].inflight_batch);
                ctx->pool_slots[i].inflight_batch = NULL;
            }
            for (size_t j = 0; j < ctx->pool_slots[i].rel_ev_cnt; j++) {
                if (ctx->pool_slots[i].rel_evs[j].ev) {
                    if (g_ok) (void)cudaEventSynchronize(ctx->pool_slots[i].rel_evs[j].ev);
                    (void)cudaEventDestroy(ctx->pool_slots[i].rel_evs[j].ev);
                }
            }
            free(ctx->pool_slots[i].rel_evs);
            ctx->pool_slots[i].rel_evs = NULL;
            ctx->pool_slots[i].rel_ev_cnt = 0;
            ctx->pool_slots[i].rel_ev_cap = 0;
        }
    }
    if (ctx->ev_free) {
        for (size_t i = 0; i < ctx->ev_free_cnt; i++) {
            if (ctx->ev_free[i]) (void)cudaEventDestroy(ctx->ev_free[i]);
        }
        free(ctx->ev_free);
        ctx->ev_free = NULL;
        ctx->ev_free_cnt = 0;
        ctx->ev_free_cap = 0;
    }

#ifdef NVFOLIO_CUDA_USE_CUFILE
    cufile_teardown(ctx);
#endif

    if (ctx->vram_pool_base) {
        (void)cudaFree(ctx->vram_pool_base);
        ctx->vram_pool_base = NULL;
    }
    if (ctx->last_h2d_event) {
        (void)cudaEventDestroy(ctx->last_h2d_event);
        ctx->last_h2d_event = NULL;
    }
    if (ctx->h2d_stream) {
        (void)cudaStreamDestroy(ctx->h2d_stream);
        ctx->h2d_stream = NULL;
    }
    if (ctx->d2h_stream) {
        (void)cudaStreamDestroy(ctx->d2h_stream);
        ctx->d2h_stream = NULL;
    }
    if (ctx->stg_slots) {
        for (uint32_t i = 0; i < ctx->staging_slots_cnt; i++) {
            if (ctx->stg_slots[i].ev) {
                (void)cudaEventDestroy(ctx->stg_slots[i].ev);
                ctx->stg_slots[i].ev = NULL;
            }
        }
    }
    if (ctx->staging_base) {
        (void)cudaFreeHost(ctx->staging_base);
        ctx->staging_base = NULL;
    }

    if (g_ok) dev_guard_exit(&g);

    if (ctx->eng) {
        io_engine_close(ctx->eng);
        ctx->eng = NULL;
    }

    free(ctx->pool_slots);
    free(ctx->hash_buckets);
    free(ctx->free_stack);
    free(ctx->stg_slots);
    free(ctx->h2d_ring);
    free(ctx->d2h_ring);

    pthread_mutex_destroy(&ctx->ev_pool_mu);
    pthread_cond_destroy(&ctx->pool_cond);
    pthread_mutex_destroy(&ctx->pool_mu);
    pthread_cond_destroy(&ctx->batch_cond);
    pthread_cond_destroy(&ctx->queue_cond);
    pthread_mutex_destroy(&ctx->queue_mu);
    free(ctx);
}

int nvfolio_cuda_get_stats(const nvfolio_cuda_t *ctx, nvfolio_cuda_stats_t *out_stats) {
    if (!ctx || !out_stats) return -EINVAL;

    out_stats->backend = ctx->backend;
    out_stats->loads_submitted = __atomic_load_n(&ctx->stat_loads_submitted, __ATOMIC_RELAXED);
    out_stats->stores_submitted = __atomic_load_n(&ctx->stat_stores_submitted, __ATOMIC_RELAXED);
    out_stats->bytes_h2d = __atomic_load_n(&ctx->stat_bytes_h2d, __ATOMIC_RELAXED);
    out_stats->bytes_d2h = __atomic_load_n(&ctx->stat_bytes_d2h, __ATOMIC_RELAXED);
    out_stats->pool_hits = __atomic_load_n(&ctx->stat_pool_hits, __ATOMIC_RELAXED);
    out_stats->pool_misses = __atomic_load_n(&ctx->stat_pool_misses, __ATOMIC_RELAXED);
    out_stats->pool_evictions = __atomic_load_n(&ctx->stat_pool_evictions, __ATOMIC_RELAXED);
    out_stats->pool_dirty_writebacks =
        __atomic_load_n(&ctx->stat_pool_dirty_writebacks, __ATOMIC_RELAXED);
    out_stats->io_errors = __atomic_load_n(&ctx->stat_io_errors, __ATOMIC_RELAXED);
    out_stats->cuda_errors = __atomic_load_n(&ctx->stat_cuda_errors, __ATOMIC_RELAXED);
    return 0;
}
