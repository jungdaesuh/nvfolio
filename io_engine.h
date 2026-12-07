#ifndef MEMTIER_IO_ENGINE_H
#define MEMTIER_IO_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Asynchronous O_DIRECT NVMe I/O engine built directly on Linux io_uring
 * (SINGLE_MMAP, SINGLE_ISSUER, R_DISABLED, NO_SQARRAY, CQSIZE, registered files).
 * Supports single-file and 128 KiB-striped multi-file backing, external frame
 * buffers (for zero-copy UFFDIO_MOVE without FOLL_PIN), sub-folio sparse writes,
 * and unified DEFER_TASKRUN + multishot POLL_ADD event loops.
 */

#define IO_ENGINE_MAX_FILES 4

typedef struct io_engine io_engine_t;

typedef enum {
    IO_PRIO_DEFAULT   = 0, /* Kernel default priority (IOPRIO_CLASS_NONE, 0) */
    IO_PRIO_DEMAND    = 1, /* Foreground demand page-in read (IOPRIO_CLASS_BE, 0) */
    IO_PRIO_PREFETCH  = 2, /* Speculative prefetch read (IOPRIO_CLASS_BE, 4) */
    IO_PRIO_WRITEBACK = 3, /* Background dirty writeback (IOPRIO_CLASS_IDLE, 0) */
} io_prio_t;

typedef struct {
    uint64_t reads_submitted;
    uint64_t writes_submitted;
    uint64_t ops_completed;
    uint64_t io_errors;
    uint64_t prio_demand_ops;
    uint64_t prio_prefetch_ops;
    uint64_t prio_writeback_ops;
} io_engine_stats_t;

int io_engine_open(const char *path,
                   uint64_t num_pages,
                   size_t page_size,
                   uint32_t queue_depth,
                   int unlink_on_close,
                   io_engine_t **out_eng);

/* Open a 1..4 file 128 KiB-striped O_DIRECT engine. When enable_defer_taskrun!=0,
 * configures DEFER_TASKRUN (caller waits via io_engine_wait_cqes + multishot POLL_ADD). */
int io_engine_open_striped(const char *const *paths,
                           int num_files,
                           uint64_t num_pages,
                           size_t page_size,
                           uint32_t queue_depth,
                           int unlink_on_close,
                           int enable_defer_taskrun,
                           int alloc_internal_pool,
                           io_engine_t **out_eng);

/* Transactional two-phase open for multi-shard callers: opens/creates files (recording
 * newly created files separately), sets up io_uring, and leaves pre-existing files
 * untouched (no ftruncate/fallocate) until io_engine_commit_backing() succeeds. If
 * closed before io_engine_set_unlink_on_close(), ONLY newly created files are unlinked. */
int io_engine_open_striped_deferred(const char *const *paths,
                                    int num_files,
                                    uint64_t num_pages,
                                    size_t page_size,
                                    uint32_t queue_depth,
                                    int enable_defer_taskrun,
                                    int alloc_internal_pool,
                                    io_engine_t **out_eng);

/* Size/allocate backing files opened via io_engine_open_striped_deferred(). When
 * zero_existing!=0, pre-existing files are truncated to 0 before sizing. */
int io_engine_commit_backing(io_engine_t *eng, int zero_existing);

/* Commit final close-time unlink policy after all sibling shards finish initialization. */
void io_engine_set_unlink_on_close(io_engine_t *eng, int unlink_on_close);

void io_engine_close(io_engine_t *eng);

int io_engine_fd(const io_engine_t *eng);
uint32_t io_engine_pool_size(const io_engine_t *eng);
uint32_t io_engine_free_count(const io_engine_t *eng);
int io_engine_num_files(const io_engine_t *eng);

/* True iff page_idx and page_idx+1 map contiguously on the same stripe file (for 128K coalesce). */
int io_engine_can_coalesce(const io_engine_t *eng, uint64_t pg0, uint64_t pg1);

/* Internal bounce buffer pool (used by COPY mode & legacy tests; -1 if empty). */
int io_engine_alloc_buf(io_engine_t *eng);
void io_engine_free_buf(io_engine_t *eng, int slot);
void *io_engine_buf_ptr(io_engine_t *eng, int slot);

/* Set per-SQE I/O priority consumed (and reset to IO_PRIO_DEFAULT) by the next
 * io_engine_submit_{read,write}[_ext]() call on this single-issuer ring. */
void io_engine_set_next_prio(io_engine_t *eng, io_prio_t prio);

/* Enqueue async full-page read/write using internal bounce slot. */
int io_engine_submit_read(io_engine_t *eng, uint64_t page_idx, int buf_slot, uint64_t user_tag);
int io_engine_submit_write(io_engine_t *eng, uint64_t page_idx, int buf_slot, uint64_t user_tag);

/* Enqueue async read/write using caller-owned O_DIRECT buffer and 4 KiB-aligned sub/coalesced extent. */
int io_engine_submit_read_ext(io_engine_t *eng, uint64_t page_idx, void *buf,
                              uint32_t byte_off, uint32_t len, uint64_t user_tag);
int io_engine_submit_write_ext(io_engine_t *eng, uint64_t page_idx, const void *buf,
                               uint32_t byte_off, uint32_t len, uint64_t user_tag);

/* Synchronous O_DIRECT write fallback (used only when L1.5 spills a dirty page mid-evict). */
int io_engine_pwrite_sync(io_engine_t *eng, uint64_t page_idx, const void *buf,
                          uint32_t byte_off, uint32_t len);

/* Arm multishot POLL_ADD (POLLIN) on an external fd (uffd / eventfd) inside this ring. */
int io_engine_arm_poll_multi(io_engine_t *eng, int fd, uint64_t user_tag);

/* Arm a one-shot relative timeout (milliseconds) inside this ring for unified wait loops. */
int io_engine_arm_timeout_ms(io_engine_t *eng, uint32_t ms, uint64_t user_tag);

int io_engine_flush(io_engine_t *eng);

/* Submit pending SQEs and block in io_uring_enter(GETEVENTS) until >= min_complete CQEs ready. */
int io_engine_wait_cqes(io_engine_t *eng, uint32_t min_complete);

/* Submit pending SQEs and wait for >= min_complete CQEs up to timeout_us microseconds.
 * Returns >= 0 on completion, -ETIME on timeout, or negative -errno on error. */
int io_engine_wait_cqes_timeout(io_engine_t *eng, uint32_t min_complete, uint32_t timeout_us);

/* Pop one completed CQE (reaping CQ overflow if needed). Returns 1 or 0. */
int io_engine_poll_cqe(io_engine_t *eng, uint64_t *out_tag, int32_t *out_res);
int io_engine_poll_cqe_ex(io_engine_t *eng, uint64_t *out_tag, int32_t *out_res, uint32_t *out_flags);

/* Persist all backing-file writes to storage via fdatasync(). */
int io_engine_sync(io_engine_t *eng);

/* Deterministically materialize every byte of an open backing fd and fdatasync (EINTR-safe). */
int memtier_materialize_fd(int fd, uint64_t num_pages, size_t page_size, uint64_t seed);

/* Initialize every byte of every backing page deterministically (works for single or striped). */
int io_engine_materialize_pattern(io_engine_t *eng, uint64_t seed);
void io_engine_get_stats(const io_engine_t *eng, io_engine_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* MEMTIER_IO_ENGINE_H */
