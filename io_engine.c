#define _GNU_SOURCE
#include "io_engine.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/io_uring.h>
#include <linux/ioprio.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#define IO_ENGINE_MAX_PAGE_SIZE   0x7ffff000u
#define IO_ENGINE_MAX_QUEUE_DEPTH 16384u

struct io_engine {
    int ring_fd, fixed_file, ring_disabled, defer_taskrun, has_ext_arg, num_files;
    io_prio_t next_prio;
    uint32_t created_mask;
    uint32_t unlink_mask;
    int file_fds[IO_ENGINE_MAX_FILES];
    char *paths[IO_ENGINE_MAX_FILES];
    uint64_t num_pages, stripe_pages;
    size_t page_size, ring_mmap_len, sqes_mmap_len;
    uint32_t pool_size, sq_entries, sq_pending;
    void *ring_ptr;
    struct io_uring_sqe *sqes;
    struct io_uring_cqe *cqes;
    uint32_t *sq_head, *sq_tail, *sq_ring_mask, *sq_flags;
    uint32_t *cq_head, *cq_tail, *cq_ring_mask;
    uint8_t *buf_base, *slot_in_use;
    int *free_stack, free_top;
    struct __kernel_timespec timeout_ts[4]; /* Stable ring storage for IORING_OP_TIMEOUT */
    uint32_t timeout_idx;
    io_engine_stats_t stats;
};

static inline int sys_io_uring_enter(int fd, uint32_t to_sub, uint32_t min_c, uint32_t fl) {
    return (int)syscall(__NR_io_uring_enter, fd, to_sub, min_c, fl, NULL, 0);
}

static uint32_t next_pow2(uint32_t v) {
    return (v <= 2u) ? 2u : (1u << (32 - __builtin_clz(v - 1u)));
}

static inline void map_page_location(const io_engine_t *eng, uint64_t pg,
                                     int *out_fi, uint64_t *out_file_off) {
    if (eng->num_files <= 1) {
        *out_fi = 0;
        *out_file_off = pg * (uint64_t)eng->page_size;
        return;
    }
    uint64_t sp = eng->stripe_pages;
    uint64_t st = pg / sp;
    uint64_t in_st = pg % sp;
    int fi = (int)(st % (uint64_t)eng->num_files);
    uint64_t local_st = st / (uint64_t)eng->num_files;
    *out_fi = fi;
    *out_file_off = (local_st * sp + in_st) * (uint64_t)eng->page_size;
}

int io_engine_open_striped_deferred(const char *const *paths,
                                    int num_files,
                                    uint64_t num_pages,
                                    size_t page_size,
                                    uint32_t queue_depth,
                                    int enable_defer_taskrun,
                                    int alloc_internal_pool,
                                    io_engine_t **out_eng) {
    if (out_eng) *out_eng = NULL;
    if (!paths || !out_eng || num_files < 1 || num_files > IO_ENGINE_MAX_FILES ||
        num_pages == 0 || page_size < 4096 || (page_size % 4096) != 0 ||
        page_size > IO_ENGINE_MAX_PAGE_SIZE || queue_depth > IO_ENGINE_MAX_QUEUE_DEPTH)
        return -EINVAL;
    for (int i = 0; i < num_files; i++) {
        if (!paths[i] || paths[i][0] == '\0') return -EINVAL;
        for (int j = 0; j < i; j++) {
            if (strcmp(paths[i], paths[j]) == 0) return -EINVAL;
        }
    }
    if (num_pages > (uint64_t)INT64_MAX / (uint64_t)page_size) return -EOVERFLOW;

    uint32_t qd = next_pow2(queue_depth < 16u ? 16u : queue_depth);
    if (qd > IO_ENGINE_MAX_QUEUE_DEPTH) return -EINVAL;
    size_t pool_bytes = 0;
    if (__builtin_mul_overflow((size_t)(qd * 2u), page_size, &pool_bytes)) return -EOVERFLOW;

    io_engine_t *eng = calloc(1, sizeof(*eng));
    if (!eng) return -ENOMEM;
    eng->ring_fd = -1;
    for (int i = 0; i < IO_ENGINE_MAX_FILES; i++) eng->file_fds[i] = -1;
    eng->num_files = num_files;
    eng->num_pages = num_pages;
    eng->page_size = page_size;
    eng->pool_size = qd * 2u;
    /* 128 KiB stripe unit matches typical NVMe max_hw_sectors_kb=128. */
    eng->stripe_pages = (page_size <= 65536u) ? (131072u / page_size) : 1u;
    eng->defer_taskrun = enable_defer_taskrun ? 1 : 0;
    /* Track newly created files in created_mask & initial unlink_mask so failure cleanup
     * ONLY unlinks files created during this open, leaving pre-existing files untouched (M3/M7). */
    eng->created_mask = 0u;
    eng->unlink_mask = 0u;

    int err = -ENOMEM;
    int base_fl = O_RDWR | O_DIRECT | O_CLOEXEC | O_NOFOLLOW;

    struct stat sts[IO_ENGINE_MAX_FILES];
    for (int i = 0; i < num_files; i++) {
        if (!(eng->paths[i] = strdup(paths[i]))) { err = -ENOMEM; goto fail; }
    }
    /* M7: Open all files WITHOUT O_TRUNC first and reject duplicate (st_dev, st_ino)
     * across all pairs BEFORE any ftruncate()/fallocate(). */
    for (int i = 0; i < num_files; i++) {
        /* CE-14: O_NOFOLLOW blocks symlink truncation; try existing first without O_TRUNC. */
        int fd = open(paths[i], base_fl);
        if (fd < 0 && errno == ENOENT) {
            fd = open(paths[i], base_fl | O_CREAT | O_EXCL, 0600);
            if (fd >= 0) {
                eng->created_mask |= (1u << i);
                eng->unlink_mask |= (1u << i);
            } else if (errno == EEXIST) {
                fd = open(paths[i], base_fl);
            }
        }
        if (fd < 0) { err = -errno; goto fail; }
        eng->file_fds[i] = fd;
        if (fstat(fd, &sts[i]) != 0) { err = -errno; goto fail; }
        for (int j = 0; j < i; j++) {
            if (sts[i].st_dev == sts[j].st_dev && sts[i].st_ino == sts[j].st_ino) {
                err = -EINVAL;
                goto fail;
            }
        }
    }

    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_R_DISABLED |
              IORING_SETUP_NO_SQARRAY | IORING_SETUP_CQSIZE;
    if (eng->defer_taskrun) p.flags |= IORING_SETUP_DEFER_TASKRUN;
    /* Reserve extra CQ headroom for multishot polls + timeouts + full pool. */
    p.cq_entries = eng->pool_size + 64u;
    if ((eng->ring_fd = (int)syscall(__NR_io_uring_setup, qd, &p)) < 0) { err = -errno; goto fail; }
    eng->ring_disabled = 1;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP) || p.cq_entries < eng->pool_size + 64u) {
        err = -EOPNOTSUPP; goto fail;
    }
#ifdef IORING_FEAT_EXT_ARG
    eng->has_ext_arg = (p.features & IORING_FEAT_EXT_ARG) != 0;
#endif

    size_t ring_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (ring_sz < 4096u) ring_sz = 4096u;
    eng->ring_ptr = mmap(NULL, ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         eng->ring_fd, IORING_OFF_SQ_RING);
    if (eng->ring_ptr == MAP_FAILED) { eng->ring_ptr = NULL; err = -errno; goto fail; }
    eng->ring_mmap_len = ring_sz;

    eng->sqes_mmap_len = p.sq_entries * sizeof(struct io_uring_sqe);
    eng->sqes = mmap(NULL, eng->sqes_mmap_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                     eng->ring_fd, IORING_OFF_SQES);
    if (eng->sqes == MAP_FAILED) { eng->sqes = NULL; err = -errno; goto fail; }

    uint8_t *rb = (uint8_t *)eng->ring_ptr;
    eng->sq_head = (uint32_t *)(rb + p.sq_off.head);
    eng->sq_tail = (uint32_t *)(rb + p.sq_off.tail);
    eng->sq_ring_mask = (uint32_t *)(rb + p.sq_off.ring_mask);
    eng->sq_flags = (uint32_t *)(rb + p.sq_off.flags);
    eng->sq_entries = p.sq_entries;
    eng->cq_head = (uint32_t *)(rb + p.cq_off.head);
    eng->cq_tail = (uint32_t *)(rb + p.cq_off.tail);
    eng->cq_ring_mask = (uint32_t *)(rb + p.cq_off.ring_mask);
    eng->cqes = (struct io_uring_cqe *)(rb + p.cq_off.cqes);

    if (syscall(__NR_io_uring_register, eng->ring_fd, IORING_REGISTER_FILES,
                eng->file_fds, (unsigned)num_files) == 0) {
        eng->fixed_file = 1;
    }

    if (alloc_internal_pool) {
        err = -ENOMEM;
        if (posix_memalign((void **)&eng->buf_base, 4096, pool_bytes) != 0) goto fail;
        memset(eng->buf_base, 0, pool_bytes);
        eng->free_stack = malloc(eng->pool_size * sizeof(int));
        eng->slot_in_use = calloc(eng->pool_size, 1);
        if (!eng->free_stack || !eng->slot_in_use) goto fail;
        for (uint32_t i = 0; i < eng->pool_size; i++) {
            eng->free_stack[i] = (int)(eng->pool_size - 1u - i);
        }
        eng->free_top = (int)eng->pool_size;
    }

    *out_eng = eng;
    return 0;
fail:
    io_engine_close(eng);
    return err;
}

int io_engine_commit_backing(io_engine_t *eng, int zero_existing) {
    if (!eng) return -EINVAL;
    uint64_t total_stripes = (eng->num_pages + eng->stripe_pages - 1u) / eng->stripe_pages;
    for (int i = 0; i < eng->num_files; i++) {
        uint64_t f_stripes =
            (total_stripes + (uint64_t)(eng->num_files - 1 - i)) / (uint64_t)eng->num_files;
        if (f_stripes == 0) f_stripes = 1u;
        uint64_t f_pages = (eng->num_files == 1) ? eng->num_pages : (f_stripes * eng->stripe_pages);
        off_t f_bytes = (off_t)(f_pages * (uint64_t)eng->page_size);
        if (zero_existing && !(eng->created_mask & (1u << i))) {
            /* Ephemeral arena reusing an existing path: zero stale bytes cleanly. */
            if (ftruncate(eng->file_fds[i], 0) != 0) return -errno;
        }
        if (ftruncate(eng->file_fds[i], f_bytes) != 0) return -errno;
        if (fallocate(eng->file_fds[i], 0, 0, f_bytes) != 0 && errno != EOPNOTSUPP) {
            return -errno;
        }
    }
    return 0;
}

void io_engine_set_unlink_on_close(io_engine_t *eng, int unlink_on_close) {
    if (!eng) return;
    eng->unlink_mask = unlink_on_close ? ((1u << eng->num_files) - 1u) : 0u;
}

int io_engine_open_striped(const char *const *paths,
                           int num_files,
                           uint64_t num_pages,
                           size_t page_size,
                           uint32_t queue_depth,
                           int unlink_on_close,
                           int enable_defer_taskrun,
                           int alloc_internal_pool,
                           io_engine_t **out_eng) {
    io_engine_t *eng = NULL;
    int rc = io_engine_open_striped_deferred(paths, num_files, num_pages, page_size, queue_depth,
                                             enable_defer_taskrun, alloc_internal_pool, &eng);
    if (rc != 0) return rc;
    rc = io_engine_commit_backing(eng, unlink_on_close);
    if (rc != 0) {
        io_engine_close(eng);
        return rc;
    }
    io_engine_set_unlink_on_close(eng, unlink_on_close);
    *out_eng = eng;
    return 0;
}

int io_engine_open(const char *path, uint64_t num_pages, size_t page_size,
                   uint32_t queue_depth, int unlink_on_close, io_engine_t **out_eng) {
    return io_engine_open_striped(&path, 1, num_pages, page_size, queue_depth,
                                  unlink_on_close, 0, 1, out_eng);
}

void io_engine_close(io_engine_t *eng) {
    if (!eng) return;
    if (eng->sqes) munmap(eng->sqes, eng->sqes_mmap_len);
    if (eng->ring_ptr) munmap(eng->ring_ptr, eng->ring_mmap_len);
    if (eng->ring_fd >= 0) close(eng->ring_fd);
    for (int i = 0; i < eng->num_files; i++) {
        int was_open = (eng->file_fds[i] >= 0);
        if (was_open) {
            close(eng->file_fds[i]);
            eng->file_fds[i] = -1;
        }
        if ((eng->unlink_mask & (1u << i)) && was_open && eng->paths[i]) unlink(eng->paths[i]);
        free(eng->paths[i]);
        eng->paths[i] = NULL;
    }
    free(eng->buf_base);
    free(eng->free_stack);
    free(eng->slot_in_use);
    free(eng);
}

int io_engine_fd(const io_engine_t *eng) { return eng ? eng->ring_fd : -1; }
uint32_t io_engine_pool_size(const io_engine_t *eng) { return eng ? eng->pool_size : 0; }
int io_engine_num_files(const io_engine_t *eng) { return eng ? eng->num_files : 0; }
uint32_t io_engine_free_count(const io_engine_t *eng) {
    return (eng && eng->free_top > 0) ? (uint32_t)eng->free_top : 0;
}

int io_engine_can_coalesce(const io_engine_t *eng, uint64_t pg0, uint64_t pg1) {
    if (!eng || pg1 != pg0 + 1u || pg1 >= eng->num_pages) return 0;
    if (eng->page_size * 2u > 131072u) return 0; /* Match max_hw_sectors_kb = 128 KiB */
    int fi0 = 0, fi1 = 0;
    uint64_t off0 = 0, off1 = 0;
    map_page_location(eng, pg0, &fi0, &off0);
    map_page_location(eng, pg1, &fi1, &off1);
    return (fi0 == fi1 && off1 == off0 + (uint64_t)eng->page_size);
}

int io_engine_alloc_buf(io_engine_t *eng) {
    if (!eng || !eng->buf_base || eng->free_top <= 0) return -1;
    int slot = eng->free_stack[eng->free_top - 1];
    if (slot < 0 || (uint32_t)slot >= eng->pool_size || eng->slot_in_use[slot]) return -1;
    eng->free_top--;
    eng->slot_in_use[slot] = 1;
    return slot;
}

void io_engine_free_buf(io_engine_t *eng, int slot) {
    if (!eng || !eng->buf_base || slot < 0 || (uint32_t)slot >= eng->pool_size) return;
    if (!eng->slot_in_use[slot]) { /* CE-12: reject double-free DMA aliasing */
#ifdef MEMTIER_DEBUG_INVARIANTS
        fprintf(stderr, "INVARIANT FAIL: double-free io_engine slot %d\n", slot);
        abort();
#endif
        return;
    }
    eng->slot_in_use[slot] = 0;
    if ((uint32_t)eng->free_top < eng->pool_size) eng->free_stack[eng->free_top++] = slot;
}

void *io_engine_buf_ptr(io_engine_t *eng, int slot) {
    if (!eng || !eng->buf_base || slot < 0 || (uint32_t)slot >= eng->pool_size) return NULL;
    return eng->buf_base + (size_t)slot * eng->page_size;
}

static int ensure_ring_enabled(io_engine_t *eng) {
    if (!eng->ring_disabled) return 0;
    if (syscall(__NR_io_uring_register, eng->ring_fd, IORING_REGISTER_ENABLE_RINGS, NULL, 0) < 0)
        return -errno;
    eng->ring_disabled = 0;
    return 0;
}

static struct io_uring_sqe *acquire_sqe(io_engine_t *eng, int *out_err) {
    uint32_t tail = *eng->sq_tail;
    uint32_t head = __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
    if (tail - head >= eng->sq_entries) {
        int rc = io_engine_flush(eng);
        if (rc < 0) { *out_err = rc; return NULL; }
        head = __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
        if (tail - head >= eng->sq_entries) { *out_err = -EAGAIN; return NULL; }
    }
    *out_err = 0;
    return &eng->sqes[tail & (*eng->sq_ring_mask)];
}

static inline void commit_sqe(io_engine_t *eng) {
    __atomic_store_n(eng->sq_tail, (*eng->sq_tail) + 1u, __ATOMIC_RELEASE);
    eng->sq_pending++;
}

void io_engine_set_next_prio(io_engine_t *eng, io_prio_t prio) {
    if (!eng) return;
    if ((int)prio < (int)IO_PRIO_DEFAULT || (int)prio > (int)IO_PRIO_WRITEBACK) {
        eng->next_prio = IO_PRIO_DEFAULT;
        return;
    }
    eng->next_prio = prio;
}

static inline io_prio_t consume_next_prio(io_engine_t *eng) {
    if (!eng) return IO_PRIO_DEFAULT;
    io_prio_t prio = eng->next_prio;
    eng->next_prio = IO_PRIO_DEFAULT;
    return prio;
}

static inline uint16_t prio_to_sqe_ioprio(io_prio_t prio) {
#ifdef IOPRIO_PRIO_VALUE
    switch (prio) {
    case IO_PRIO_DEMAND:    return IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE, 0);
    case IO_PRIO_PREFETCH:  return IOPRIO_PRIO_VALUE(IOPRIO_CLASS_BE, 4);
    case IO_PRIO_WRITEBACK: return IOPRIO_PRIO_VALUE(IOPRIO_CLASS_IDLE, 0);
    case IO_PRIO_DEFAULT:
    default:                return 0u;
    }
#else
    (void)prio;
    return 0u;
#endif
}

static int enqueue_rw(io_engine_t *eng, uint8_t op, uint64_t pg, const void *buf,
                      uint32_t byte_off, uint32_t len, uint64_t tag, io_prio_t prio) {
    if (!eng || !buf || pg >= eng->num_pages || len < 4096u || (len % 4096u) != 0 ||
        (byte_off % 4096u) != 0)
        return -EINVAL;
    if (len > eng->page_size) {
        if (byte_off != 0 || len != eng->page_size * 2u || !io_engine_can_coalesce(eng, pg, pg + 1u))
            return -EINVAL;
    } else if ((size_t)byte_off + (size_t)len > eng->page_size) {
        return -EINVAL;
    }

    int err = 0;
    struct io_uring_sqe *sqe = acquire_sqe(eng, &err);
    if (!sqe) return err;

    int fi = 0;
    uint64_t file_off = 0;
    map_page_location(eng, pg, &fi, &file_off);

    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = op;
    sqe->flags = eng->fixed_file ? IOSQE_FIXED_FILE : 0;
    sqe->ioprio = prio_to_sqe_ioprio(prio);
    sqe->fd = eng->fixed_file ? fi : eng->file_fds[fi];
    sqe->off = file_off + (uint64_t)byte_off;
    sqe->addr = (uint64_t)(uintptr_t)buf;
    sqe->len = len;
    sqe->user_data = tag;
    commit_sqe(eng);

    if (op == IORING_OP_READ) eng->stats.reads_submitted++;
    else eng->stats.writes_submitted++;
    if (prio == IO_PRIO_DEMAND) eng->stats.prio_demand_ops++;
    else if (prio == IO_PRIO_PREFETCH) eng->stats.prio_prefetch_ops++;
    else if (prio == IO_PRIO_WRITEBACK) eng->stats.prio_writeback_ops++;
    return 0;
}

int io_engine_submit_read(io_engine_t *e, uint64_t pg, int slot, uint64_t tag) {
    io_prio_t prio = consume_next_prio(e);
    if (!e || !e->buf_base || slot < 0 || (uint32_t)slot >= e->pool_size || !e->slot_in_use[slot])
        return -EINVAL;
    return enqueue_rw(e, IORING_OP_READ, pg, io_engine_buf_ptr(e, slot), 0u, (uint32_t)e->page_size, tag, prio);
}

int io_engine_submit_write(io_engine_t *e, uint64_t pg, int slot, uint64_t tag) {
    io_prio_t prio = consume_next_prio(e);
    if (!e || !e->buf_base || slot < 0 || (uint32_t)slot >= e->pool_size || !e->slot_in_use[slot])
        return -EINVAL;
    return enqueue_rw(e, IORING_OP_WRITE, pg, io_engine_buf_ptr(e, slot), 0u, (uint32_t)e->page_size, tag, prio);
}

int io_engine_submit_read_ext(io_engine_t *e, uint64_t pg, void *buf,
                              uint32_t byte_off, uint32_t len, uint64_t tag) {
    io_prio_t prio = consume_next_prio(e);
    return enqueue_rw(e, IORING_OP_READ, pg, buf, byte_off, len, tag, prio);
}

int io_engine_submit_write_ext(io_engine_t *e, uint64_t pg, const void *buf,
                               uint32_t byte_off, uint32_t len, uint64_t tag) {
    io_prio_t prio = consume_next_prio(e);
    return enqueue_rw(e, IORING_OP_WRITE, pg, buf, byte_off, len, tag, prio);
}

int io_engine_pwrite_sync(io_engine_t *eng, uint64_t pg, const void *buf,
                          uint32_t byte_off, uint32_t len) {
    if (!eng || !buf || pg >= eng->num_pages || len < 4096u || (len % 4096u) != 0 ||
        (byte_off % 4096u) != 0 || (size_t)byte_off + (size_t)len > eng->page_size)
        return -EINVAL;
    int fi = 0;
    uint64_t file_off = 0;
    map_page_location(eng, pg, &fi, &file_off);
    int fd = eng->file_fds[fi];
    size_t done = 0;
    while (done < (size_t)len) {
        ssize_t w = pwrite(fd, (const uint8_t *)buf + done, (size_t)len - done,
                           (off_t)(file_off + byte_off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            eng->stats.io_errors++;
            return -errno;
        }
        if (w == 0) { eng->stats.io_errors++; return -EIO; }
        done += (size_t)w;
    }
    eng->stats.writes_submitted++;
    eng->stats.ops_completed++;
    return 0;
}

int io_engine_arm_poll_multi(io_engine_t *eng, int fd, uint64_t user_tag) {
    if (!eng || fd < 0) return -EINVAL;
    int err = 0;
    struct io_uring_sqe *sqe = acquire_sqe(eng, &err);
    if (!sqe) return err;
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_POLL_ADD;
    sqe->fd = fd;
    sqe->poll32_events = POLLIN;
    sqe->len = IORING_POLL_ADD_MULTI;
    sqe->user_data = user_tag;
    commit_sqe(eng);
    return 0;
}

int io_engine_arm_timeout_ms(io_engine_t *eng, uint32_t ms, uint64_t user_tag) {
    if (!eng) return -EINVAL;
    int err = 0;
    struct io_uring_sqe *sqe = acquire_sqe(eng, &err);
    if (!sqe) return err;
    struct __kernel_timespec *ts = &eng->timeout_ts[eng->timeout_idx & 3u];
    eng->timeout_idx++;
    ts->tv_sec = (long long)(ms / 1000u);
    ts->tv_nsec = (long long)(ms % 1000u) * 1000000LL;
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_TIMEOUT;
    sqe->fd = -1;
    sqe->addr = (uint64_t)(uintptr_t)ts;
    sqe->len = 1;
    sqe->user_data = user_tag;
    commit_sqe(eng);
    return 0;
}

int io_engine_flush(io_engine_t *eng) {
    if (!eng) return 0;
    eng->sq_pending = (*eng->sq_tail) - __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
    if (eng->sq_pending == 0) return 0;
    int erc = ensure_ring_enabled(eng);
    if (erc < 0) return erc;
    while (eng->sq_pending > 0) {
        int rc = sys_io_uring_enter(eng->ring_fd, eng->sq_pending, 0, 0);
        int saved_errno = (rc < 0) ? errno : 0;
        eng->sq_pending = (*eng->sq_tail) - __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
        if (rc < 0) { if (saved_errno == EINTR) continue; return -saved_errno; }
        if (rc == 0) return -EAGAIN; /* CE-4: never spin forever */
    }
    return 0;
}

int io_engine_wait_cqes(io_engine_t *eng, uint32_t min_complete) {
    if (!eng) return -EINVAL;
    int erc = ensure_ring_enabled(eng);
    if (erc < 0) return erc;
    uint32_t sub = (*eng->sq_tail) - __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
    eng->sq_pending = sub;
    int rc = sys_io_uring_enter(eng->ring_fd, sub, min_complete, IORING_ENTER_GETEVENTS);
    int saved_errno = (rc < 0) ? errno : 0;
    eng->sq_pending = (*eng->sq_tail) - __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
    if (rc < 0) return -saved_errno;
    return rc;
}

int io_engine_wait_cqes_timeout(io_engine_t *eng, uint32_t min_complete, uint32_t timeout_us) {
    if (!eng) return -EINVAL;
    int erc = ensure_ring_enabled(eng);
    if (erc < 0) return erc;
    uint32_t sub = (*eng->sq_tail) - __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
    eng->sq_pending = sub;
    if (timeout_us == 0u || min_complete == 0u) {
        int rc = sys_io_uring_enter(eng->ring_fd, sub, 0u, IORING_ENTER_GETEVENTS);
        int saved_errno = (rc < 0) ? errno : 0;
        eng->sq_pending = (*eng->sq_tail) - __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
        if (rc < 0) return -saved_errno;
        return rc;
    }
#if defined(IORING_ENTER_EXT_ARG)
    if (eng->has_ext_arg) {
        struct __kernel_timespec ts;
        ts.tv_sec = (long long)(timeout_us / 1000000u);
        ts.tv_nsec = (long long)(timeout_us % 1000000u) * 1000LL;
        struct io_uring_getevents_arg arg;
        memset(&arg, 0, sizeof(arg));
        arg.ts = (uint64_t)(uintptr_t)&ts;
        int rc = (int)syscall(__NR_io_uring_enter, eng->ring_fd, sub, min_complete,
                              IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG,
                              &arg, sizeof(arg));
        int saved_errno = (rc < 0) ? errno : 0;
        eng->sq_pending = (*eng->sq_tail) - __atomic_load_n(eng->sq_head, __ATOMIC_ACQUIRE);
        if (rc < 0) return -saved_errno;
        return rc;
    }
#endif
    /* Fallback for kernels without IORING_FEAT_EXT_ARG: submit, poll ring_fd, then reap. */
    if (sub > 0u) {
        int fl_rc = io_engine_flush(eng);
        if (fl_rc < 0) return fl_rc;
    }
    uint32_t avail = __atomic_load_n(eng->cq_tail, __ATOMIC_ACQUIRE) - *eng->cq_head;
    if (avail >= min_complete) return 0;
    struct pollfd pfd = {.fd = eng->ring_fd, .events = POLLIN};
    int ms = (int)((timeout_us + 999u) / 1000u);
    int prc = poll(&pfd, 1, ms);
    if (prc < 0) return -errno;
    int rc = sys_io_uring_enter(eng->ring_fd, 0u, 0u, IORING_ENTER_GETEVENTS);
    int saved_errno = (rc < 0) ? errno : 0;
    if (rc < 0) return -saved_errno;
    return (prc == 0) ? -ETIME : rc;
}

int io_engine_poll_cqe_ex(io_engine_t *eng, uint64_t *out_tag, int32_t *out_res, uint32_t *out_flags) {
    if (!eng) return 0;
    uint32_t head = *eng->cq_head;
    uint32_t tail = __atomic_load_n(eng->cq_tail, __ATOMIC_ACQUIRE);
    if (head == tail) {
        uint32_t fl = __atomic_load_n(eng->sq_flags, __ATOMIC_ACQUIRE);
        if (fl & (IORING_SQ_CQ_OVERFLOW | IORING_SQ_TASKRUN)) { /* CE-4 + DEFER_TASKRUN reaping */
            while (sys_io_uring_enter(eng->ring_fd, 0, 0, IORING_ENTER_GETEVENTS) < 0 &&
                   errno == EINTR) {}
            tail = __atomic_load_n(eng->cq_tail, __ATOMIC_ACQUIRE);
        }
        if (head == tail) return 0;
    }
    struct io_uring_cqe *cqe = &eng->cqes[head & (*eng->cq_ring_mask)];
    uint64_t tag = cqe->user_data;
    int32_t res = cqe->res;
    uint32_t flags = cqe->flags;
    __atomic_store_n(eng->cq_head, head + 1u, __ATOMIC_RELEASE);
    eng->stats.ops_completed++;
    /* Normal IORING_OP_TIMEOUT expiration returns -ETIME; do not count as an I/O error. */
    if (res < 0 && res != -ETIME) eng->stats.io_errors++;
    if (out_tag) *out_tag = tag;
    if (out_res) *out_res = res;
    if (out_flags) *out_flags = flags;
    return 1;
}

int io_engine_poll_cqe(io_engine_t *eng, uint64_t *out_tag, int32_t *out_res) {
    return io_engine_poll_cqe_ex(eng, out_tag, out_res, NULL);
}

int io_engine_sync(io_engine_t *eng) {
    if (!eng) return -EINVAL;
    for (int i = 0; i < eng->num_files; i++) {
        if (eng->file_fds[i] < 0) return -EINVAL;
        while (fdatasync(eng->file_fds[i]) != 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
    }
    return 0;
}

int memtier_materialize_fd(int fd, uint64_t num_pages, size_t page_size, uint64_t seed) {
    if (fd < 0 || num_pages == 0 || page_size < 4096 || (page_size % 4096) != 0) return -EINVAL;

    size_t chunk_pages = (4u * 1024u * 1024u) / page_size;
    if (chunk_pages == 0) chunk_pages = 1;
    if (chunk_pages > num_pages) chunk_pages = (size_t)num_pages;
    size_t chunk_bytes = chunk_pages * page_size;

    uint64_t *buf = NULL;
    if (posix_memalign((void **)&buf, 4096, chunk_bytes) != 0) return -ENOMEM;

    size_t wpp = page_size / sizeof(uint64_t);
    for (uint64_t p = 0; p < num_pages; p += chunk_pages) {
        uint64_t cnt = num_pages - p;
        if (cnt > chunk_pages) cnt = chunk_pages;
        for (uint64_t i = 0; i < cnt; i++) {
            uint64_t pg = p + i;
            uint64_t *dst = buf + i * wpp;
            uint64_t tag = (pg ^ seed) * 0x9e3779b97f4a7c15ULL;
            dst[0] = tag;
            dst[1] = pg;
            for (size_t w = 2; w + 1 < wpp; w++) dst[w] = tag ^ (uint64_t)w;
            dst[wpp - 1] = ~tag;
        }
        size_t bytes = (size_t)cnt * page_size;
        off_t off = (off_t)(p * (uint64_t)page_size);
        size_t done = 0;
        while (done < bytes) {
            ssize_t wr = pwrite(fd, (uint8_t *)buf + done, bytes - done, off + (off_t)done);
            if (wr < 0) {
                if (errno == EINTR) continue;
                int err = -errno;
                free(buf);
                return err;
            }
            if (wr == 0) { /* CE-14: prevent infinite loop on zero-byte write */
                free(buf);
                return -EIO;
            }
            done += (size_t)wr;
        }
    }
    free(buf);
    while (fdatasync(fd) != 0) {
        if (errno == EINTR) continue;
        return -errno;
    }
    return 0;
}

int io_engine_materialize_pattern(io_engine_t *eng, uint64_t seed) {
    if (!eng) return -EINVAL;
    if (eng->num_files == 1) {
        return memtier_materialize_fd(eng->file_fds[0], eng->num_pages, eng->page_size, seed);
    }
    /* Striped materialization: write deterministic pattern to each global page's stripe file/offset. */
    uint64_t *buf = NULL;
    if (posix_memalign((void **)&buf, 4096, eng->page_size) != 0 || !buf) return -ENOMEM;
    size_t wpp = eng->page_size / sizeof(uint64_t);
    int rc = 0;
    for (uint64_t p = 0; p < eng->num_pages; p++) {
        uint64_t tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        buf[0] = tag;
        buf[1] = p;
        for (size_t w = 2; w + 1 < wpp; w++) buf[w] = tag ^ (uint64_t)w;
        buf[wpp - 1] = ~tag;
        rc = io_engine_pwrite_sync(eng, p, buf, 0u, (uint32_t)eng->page_size);
        if (rc != 0) break;
    }
    free(buf);
    if (rc == 0) rc = io_engine_sync(eng);
    return rc;
}

void io_engine_get_stats(const io_engine_t *eng, io_engine_stats_t *out) {
    if (eng && out) *out = eng->stats;
}
