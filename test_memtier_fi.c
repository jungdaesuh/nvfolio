#define _GNU_SOURCE
/*
 * Deterministic link-time fault-injection & invariant verification suite for
 * nvfolio (built via Makefile.fi with -DMEMTIER_DEBUG_INVARIANTS
 * and -Wl,--wrap=ioctl,--wrap=madvise,--wrap=poll,--wrap=pwrite,--wrap=write,--wrap=syscall).
 *
 * Exercises every verified live counterexample (CE-1..CE-8, CE-11, CE-12, CE-14)
 * and historical regression against real kernel userfaultfd + io_uring O_DIRECT
 * under a non-tmpfs backing directory, asserting both fault activation
 * (hits > 0, preventing vacuous passes) and strict observable postconditions.
 */

#include "io_engine.h"
#include "predictor.h"
#include "tier_arena.h"
#include "test_util.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/fs.h>
#include <linux/io_uring.h>
#include <linux/userfaultfd.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

/* ---------------- Watchdog & assertion helpers ---------------- */

static volatile const char *g_current_test = "init";

/* M6: Track active test backing paths so even a failing CHECK() unlinks them cleanly. */
#define FI_MAX_CLEANUP_PATHS 16
static char g_cleanup_paths[FI_MAX_CLEANUP_PATHS][528];
static int g_cleanup_count = 0;

static void fi_cleanup_atexit(void) {
    for (int i = 0; i < g_cleanup_count; i++) {
        if (g_cleanup_paths[i][0] != '\0') unlink(g_cleanup_paths[i]);
    }
    g_cleanup_count = 0;
}

static void fi_track_path(const char *path) {
    if (!path || !path[0] || g_cleanup_count >= FI_MAX_CLEANUP_PATHS) return;
    snprintf(g_cleanup_paths[g_cleanup_count], sizeof(g_cleanup_paths[0]), "%s", path);
    g_cleanup_count++;
}

static void fi_clear_tracked_paths(void) {
    g_cleanup_count = 0;
}

static void on_watchdog(int sig) {
    (void)sig;
    const char *msg1 = "\nFAIL [WATCHDOG TIMEOUT]: hang/deadlock/spin detected in test: ";
    const char *name = (const char *)g_current_test;
    const char *msg2 = "\n";
    ssize_t r1 = write(STDERR_FILENO, msg1, strlen(msg1));
    ssize_t r2 = write(STDERR_FILENO, name, strlen(name));
    ssize_t r3 = write(STDERR_FILENO, msg2, strlen(msg2));
    (void)r1;
    (void)r2;
    (void)r3;
    _exit(124);
}

#define CHECK(cond, fmt, ...)                                                      \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d in %s]: " fmt "\n",                       \
                    __FILE__, __LINE__, (const char *)g_current_test,              \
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

/* ---------------- Link-time syscall & module wrapper controls ---------------- */

int __real_ioctl(int fd, unsigned long request, ...);
int __real_madvise(void *addr, size_t length, int advice);
int __real_poll(struct pollfd *fds, nfds_t nfds, int timeout);
ssize_t __real_pread(int fd, void *buf, size_t count, off_t offset);
ssize_t __real_pwrite(int fd, const void *buf, size_t count, off_t offset);
ssize_t __real_write(int fd, const void *buf, size_t count);
long __real_syscall(long number, ...);

predictor_t *__real_predictor_create(pred_policy_t policy, uint64_t num_pages,
                                     uint32_t max_depth, uint32_t table_bits);
int __real_io_engine_submit_write(io_engine_t *eng, uint64_t page_idx, int buf_slot,
                                  uint64_t user_tag);
int __real_io_engine_submit_write_ext(io_engine_t *eng, uint64_t page_idx, const void *buf,
                                      uint32_t byte_off, uint32_t len, uint64_t user_tag);
int __real_io_engine_poll_cqe(io_engine_t *eng, uint64_t *out_tag, int32_t *out_res);
int __real_io_engine_poll_cqe_ex(io_engine_t *eng, uint64_t *out_tag, int32_t *out_res,
                                 uint32_t *out_flags);
int __real_io_engine_pwrite_sync(io_engine_t *eng, uint64_t page_idx, const void *buf,
                                 uint32_t byte_off, uint32_t len);

static _Atomic int fi_madvise_enomem_left = 0;
static _Atomic int fi_madvise_enomem_hits = 0;
static _Atomic uint64_t fi_madvise_partial_addr = 0;
static _Atomic int fi_madvise_partial_active = 0;
static _Atomic int fi_madvise_partial_hits = 0;
static _Atomic int fi_event_seq = 0;
static _Atomic int fi_first_pwrite_seq = 0;
static _Atomic uint64_t fi_pwrite_seq_page_idx = UINT64_MAX;
static _Atomic int fi_first_madv_partial_seq = 0;

static _Atomic int fi_wp_eagain_left = 0;
static _Atomic int fi_wp_eagain_hits = 0;
static _Atomic int fi_wp_disarm_enomem_left = 0;
static _Atomic int fi_wp_disarm_enomem_hits = 0;

static _Atomic int fi_copy_partial_left = 0;
static _Atomic int fi_copy_partial_hits = 0;
static _Atomic int fi_copy_check_dontwake = 0;
static _Atomic int fi_copy_missing_dontwake = 0;
static _Atomic int fi_copy_eexist_left = 0;
static _Atomic int fi_copy_eexist_hits = 0;
static _Atomic int fi_copy_eexist_arm_madvise = 0;
static _Atomic int fi_copy_pure_eexist_left = 0;
static _Atomic int fi_copy_pure_eexist_hits = 0;
static _Atomic uint64_t fi_copy_pure_eexist_addr = 0;
static _Atomic int fi_copy_pure_eexist_once_per_page = 0;
static uint8_t fi_copy_pure_eexist_seen[256];
static _Atomic uint64_t fi_copy_pure_eexist_base = 0;
static _Atomic int fi_copy_mid_enomem_left = 0;
static _Atomic int fi_copy_mid_enomem_hits = 0;
static _Atomic int fi_copy_mid_armed = 0;
static _Atomic int fi_copy_iobuf_enomem = 0;
static _Atomic int fi_copy_iobuf_enomem_hits = 0;
static _Atomic uint64_t fi_wp_arm_iobuf_enomem_addr = 0;

static _Atomic int fi_move_partial_left = 0;
static _Atomic int fi_move_partial_hits = 0;
static _Atomic int fi_move_check_dontwake = 0;
static _Atomic int fi_move_missing_dontwake = 0;
static _Atomic int fi_move_ebusy_left = 0;
static _Atomic int fi_move_ebusy_hits = 0;
static _Atomic uint64_t fi_move_pin_ebusy_addr = 0;
static _Atomic uint64_t fi_move_pin_ebusy_addr2 = 0;
static _Atomic int fi_move_pin_ebusy_hits = 0;
static _Atomic int fi_move_rev_enoent_left = 0;
static _Atomic int fi_move_rev_enoent_hits = 0;
static _Atomic int fi_move_allow_src_holes_hits = 0;
static _Atomic int fi_move_holes_eopnotsupp_left = 0;
static _Atomic int fi_move_holes_eopnotsupp_hits = 0;
static _Atomic int fi_pread_pagemap_eio_left = 0;
static _Atomic int fi_pread_pagemap_eio_hits = 0;
static _Atomic int fi_pread_pagemap_arm_on_rb_fail = 0;
static _Atomic int fi_pagemap_scan_hits = 0;
static _Atomic int fi_pagemap_scan_enotty_left = 0;
static _Atomic int fi_pagemap_scan_enotty_hits = 0;
static _Atomic int fi_move_mid_enomem_left = 0;
static _Atomic int fi_move_mid_enomem_hits = 0;
static _Atomic int fi_move_mid_armed = 0;
static _Atomic int fi_move_mid_dir = 0; /* 0=any, 1=forward (dst in arena), 2=reverse (src in arena) */
#define FI_MOVE_TGT_MAX 8
static _Atomic uint64_t fi_move_target_dsts[FI_MOVE_TGT_MAX];
static _Atomic int fi_move_target_active = 0;
static _Atomic uint64_t fi_move_arena_lo = 0;
static _Atomic uint64_t fi_move_arena_hi = 0;
static _Atomic uint64_t fi_move_mid_dst_end = 0;
static _Atomic uint64_t fi_move_rb_src_lo = 0;
static _Atomic uint64_t fi_move_rb_src_hi = 0;
static _Atomic int fi_move_rb_fail_left = 0;
static _Atomic int fi_move_rb_fail_hits = 0;
static _Atomic uint64_t fi_move_last_rb_fail_dst = 0;
static _Atomic int fi_move_eexist_left = 0;
static _Atomic int fi_move_eexist_hits = 0;
static _Atomic int fi_move_rev_eexist_left = 0;
static _Atomic int fi_move_rev_eexist_hits = 0;

static _Atomic int fi_uring_zero_left = 0;
static _Atomic int fi_uring_zero_hits = 0;
static _Atomic int fi_uring_partial_left = 0;
static _Atomic int fi_uring_partial_hits = 0;
static _Atomic int fi_uring_ebusy_left = 0;
static _Atomic int fi_uring_ebusy_hits = 0;
static _Atomic int fi_uring_enomem_left = 0;
static _Atomic int fi_uring_enomem_hits = 0;

static _Atomic int fi_poll_enomem_left = 0;
static _Atomic int fi_poll_enomem_hits = 0;

static _Atomic int fi_write_eintr_left = 0;
static _Atomic int fi_write_eintr_hits = 0;

static _Atomic int fi_pwrite_zero_left = 0;
static _Atomic int fi_pwrite_zero_hits = 0;

static _Atomic int fi_pred_fail_on_call = 0;
static _Atomic int fi_pred_call_seq = 0;
static _Atomic int fi_pred_fail_hits = 0;

static _Atomic int fi_pwrite_sync_eio_left = 0;
static _Atomic int fi_pwrite_sync_permanent = 0;
static _Atomic int fi_pwrite_sync_eio_hits = 0;
static _Atomic int fi_pwrite_sync_rescue_eio_hits = 0;
static _Atomic uint64_t fi_rescued_pages_mask = 0;

/* Stale-disk-restoring write-CQE -EIO injector (M4, B3, M6). */
#define FI_WCQE_SLOTS 32
typedef struct {
    int active;
    uint64_t tag;
    uint64_t page_idx;
    uint32_t byte_off;
    uint32_t len;
    uint8_t *old_buf;
} fi_wcqe_entry_t;

static pthread_mutex_t fi_wcqe_mu = PTHREAD_MUTEX_INITIALIZER;
static fi_wcqe_entry_t fi_wcqe_tbl[FI_WCQE_SLOTS];
static int fi_wcqe_shadow_fd = -1;
static size_t fi_wcqe_page_size = 65536;
static _Atomic int fi_wcqe_eio_left = 0;
static _Atomic int fi_wcqe_permanent = 0;
static _Atomic int fi_wcqe_eio_hits = 0;
static _Atomic uint64_t fi_wcqe_arm_fwd_base = 0;
static _Atomic int fi_wcqe_arm_fwd_rb_fail = 0;
static _Atomic int fi_wcqe_arm_fwd_count = 0;

/* Phase 1 (FI-21) controls: write-CQE hold, UFFDIO_WAKE counter, range madvise fail, WP-armed pagemap skip. */
static _Atomic int fi_hold_write_cqe = 0;
static _Atomic int fi_held_wcqe_valid = 0;
static uint64_t fi_held_wcqe_tag = 0;
static int32_t fi_held_wcqe_res = 0;
static _Atomic uint64_t fi_count_wake_addr = 0;
static _Atomic int fi_count_wake_hits = 0;
static _Atomic uint64_t fi_madv_range_lo = 0;
static _Atomic uint64_t fi_madv_range_hi = 0;
static _Atomic int fi_madv_range_hits = 0;
static _Atomic uint64_t fi_wp_arm_pagemap_skip_addr = 0;
static _Atomic int fi_pread_pagemap_skip = 0;

static void fi_wcqe_close_shadow(void) {
    pthread_mutex_lock(&fi_wcqe_mu);
    if (fi_wcqe_shadow_fd >= 0) {
        close(fi_wcqe_shadow_fd);
        fi_wcqe_shadow_fd = -1;
    }
    for (int i = 0; i < FI_WCQE_SLOTS; i++) {
        fi_wcqe_tbl[i].active = 0;
    }
    pthread_mutex_unlock(&fi_wcqe_mu);
}

static void fi_wcqe_open_shadow(const char *path, size_t page_size) {
    fi_wcqe_close_shadow();
    int fd = open(path, O_RDWR | O_DIRECT);
    CHECK(fd >= 0, "fi_wcqe_open_shadow(%s) failed: %s", path, strerror(errno));
    pthread_mutex_lock(&fi_wcqe_mu);
    fi_wcqe_shadow_fd = fd;
    fi_wcqe_page_size = page_size;
    pthread_mutex_unlock(&fi_wcqe_mu);
}

static void fi_wcqe_free_buffers(void) {
    fi_wcqe_close_shadow();
    pthread_mutex_lock(&fi_wcqe_mu);
    for (int i = 0; i < FI_WCQE_SLOTS; i++) {
        free(fi_wcqe_tbl[i].old_buf);
        fi_wcqe_tbl[i].old_buf = NULL;
    }
    pthread_mutex_unlock(&fi_wcqe_mu);
}

static void fi_reset_all(void) {
    fi_wcqe_close_shadow();
    atomic_store(&fi_madvise_enomem_left, 0);
    atomic_store(&fi_madvise_enomem_hits, 0);
    atomic_store(&fi_madvise_partial_addr, 0);
    atomic_store(&fi_madvise_partial_active, 0);
    atomic_store(&fi_madvise_partial_hits, 0);
    atomic_store(&fi_event_seq, 0);
    atomic_store(&fi_first_pwrite_seq, 0);
    atomic_store(&fi_pwrite_seq_page_idx, UINT64_MAX);
    atomic_store(&fi_first_madv_partial_seq, 0);
    atomic_store(&fi_wp_eagain_left, 0);
    atomic_store(&fi_wp_eagain_hits, 0);
    atomic_store(&fi_wp_disarm_enomem_left, 0);
    atomic_store(&fi_wp_disarm_enomem_hits, 0);
    atomic_store(&fi_copy_partial_left, 0);
    atomic_store(&fi_copy_partial_hits, 0);
    atomic_store(&fi_copy_check_dontwake, 0);
    atomic_store(&fi_copy_missing_dontwake, 0);
    atomic_store(&fi_copy_eexist_left, 0);
    atomic_store(&fi_copy_eexist_hits, 0);
    atomic_store(&fi_copy_eexist_arm_madvise, 0);
    atomic_store(&fi_copy_pure_eexist_left, 0);
    atomic_store(&fi_copy_pure_eexist_hits, 0);
    atomic_store(&fi_copy_pure_eexist_addr, 0);
    atomic_store(&fi_copy_pure_eexist_once_per_page, 0);
    atomic_store(&fi_copy_pure_eexist_base, 0);
    memset(fi_copy_pure_eexist_seen, 0, sizeof(fi_copy_pure_eexist_seen));
    atomic_store(&fi_copy_mid_enomem_left, 0);
    atomic_store(&fi_copy_mid_enomem_hits, 0);
    atomic_store(&fi_copy_mid_armed, 0);
    atomic_store(&fi_copy_iobuf_enomem, 0);
    atomic_store(&fi_copy_iobuf_enomem_hits, 0);
    atomic_store(&fi_wp_arm_iobuf_enomem_addr, 0);
    atomic_store(&fi_move_partial_left, 0);
    atomic_store(&fi_move_partial_hits, 0);
    atomic_store(&fi_move_check_dontwake, 0);
    atomic_store(&fi_move_missing_dontwake, 0);
    atomic_store(&fi_move_ebusy_left, 0);
    atomic_store(&fi_move_ebusy_hits, 0);
    atomic_store(&fi_move_pin_ebusy_addr, 0);
    atomic_store(&fi_move_pin_ebusy_addr2, 0);
    atomic_store(&fi_move_pin_ebusy_hits, 0);
    atomic_store(&fi_move_rev_enoent_left, 0);
    atomic_store(&fi_move_rev_enoent_hits, 0);
    atomic_store(&fi_move_allow_src_holes_hits, 0);
    atomic_store(&fi_move_holes_eopnotsupp_left, 0);
    atomic_store(&fi_move_holes_eopnotsupp_hits, 0);
    atomic_store(&fi_pread_pagemap_eio_left, 0);
    atomic_store(&fi_pread_pagemap_eio_hits, 0);
    atomic_store(&fi_pread_pagemap_arm_on_rb_fail, 0);
    atomic_store(&fi_pagemap_scan_hits, 0);
    atomic_store(&fi_pagemap_scan_enotty_left, 0);
    atomic_store(&fi_pagemap_scan_enotty_hits, 0);
    atomic_store(&fi_move_mid_enomem_left, 0);
    atomic_store(&fi_move_mid_enomem_hits, 0);
    atomic_store(&fi_move_mid_armed, 0);
    atomic_store(&fi_move_mid_dir, 0);
    for (int i = 0; i < FI_MOVE_TGT_MAX; i++) atomic_store(&fi_move_target_dsts[i], 0);
    atomic_store(&fi_move_target_active, 0);
    atomic_store(&fi_move_arena_lo, 0);
    atomic_store(&fi_move_arena_hi, 0);
    atomic_store(&fi_move_mid_dst_end, 0);
    atomic_store(&fi_move_rb_src_lo, 0);
    atomic_store(&fi_move_rb_src_hi, 0);
    atomic_store(&fi_move_rb_fail_left, 0);
    atomic_store(&fi_move_rb_fail_hits, 0);
    atomic_store(&fi_move_last_rb_fail_dst, 0);
    atomic_store(&fi_move_eexist_left, 0);
    atomic_store(&fi_move_eexist_hits, 0);
    atomic_store(&fi_move_rev_eexist_left, 0);
    atomic_store(&fi_move_rev_eexist_hits, 0);
    atomic_store(&fi_uring_zero_left, 0);
    atomic_store(&fi_uring_zero_hits, 0);
    atomic_store(&fi_uring_partial_left, 0);
    atomic_store(&fi_uring_partial_hits, 0);
    atomic_store(&fi_uring_ebusy_left, 0);
    atomic_store(&fi_uring_ebusy_hits, 0);
    atomic_store(&fi_uring_enomem_left, 0);
    atomic_store(&fi_uring_enomem_hits, 0);
    atomic_store(&fi_poll_enomem_left, 0);
    atomic_store(&fi_poll_enomem_hits, 0);
    atomic_store(&fi_write_eintr_left, 0);
    atomic_store(&fi_write_eintr_hits, 0);
    atomic_store(&fi_pwrite_zero_left, 0);
    atomic_store(&fi_pwrite_zero_hits, 0);
    atomic_store(&fi_pred_fail_on_call, 0);
    atomic_store(&fi_pred_call_seq, 0);
    atomic_store(&fi_pred_fail_hits, 0);
    atomic_store(&fi_pwrite_sync_eio_left, 0);
    atomic_store(&fi_pwrite_sync_permanent, 0);
    atomic_store(&fi_pwrite_sync_eio_hits, 0);
    atomic_store(&fi_pwrite_sync_rescue_eio_hits, 0);
    atomic_store(&fi_rescued_pages_mask, 0);
    atomic_store(&fi_wcqe_eio_left, 0);
    atomic_store(&fi_wcqe_permanent, 0);
    atomic_store(&fi_wcqe_eio_hits, 0);
    atomic_store(&fi_wcqe_arm_fwd_base, 0);
    atomic_store(&fi_wcqe_arm_fwd_rb_fail, 0);
    atomic_store(&fi_wcqe_arm_fwd_count, 0);
    atomic_store(&fi_hold_write_cqe, 0);
    atomic_store(&fi_held_wcqe_valid, 0);
    atomic_store(&fi_count_wake_addr, 0);
    atomic_store(&fi_count_wake_hits, 0);
    atomic_store(&fi_madv_range_lo, 0);
    atomic_store(&fi_madv_range_hi, 0);
    atomic_store(&fi_madv_range_hits, 0);
    atomic_store(&fi_wp_arm_pagemap_skip_addr, 0);
    atomic_store(&fi_pread_pagemap_skip, 0);
}

static int consume_budget(_Atomic int *left, _Atomic int *hits) {
    int cur = atomic_load(left);
    while (cur > 0) {
        if (atomic_compare_exchange_weak(left, &cur, cur - 1)) {
            atomic_fetch_add(hits, 1);
            return 1;
        }
    }
    return 0;
}

int __wrap_madvise(void *addr, size_t length, int advice) {
    if (advice == MADV_DONTNEED) {
        uint64_t rlo = atomic_load(&fi_madv_range_lo);
        uint64_t rhi = atomic_load(&fi_madv_range_hi);
        uint64_t a = (uint64_t)(uintptr_t)addr;
        uint64_t b = a + length;
        if (rlo != 0 && a < rhi && b > rlo) {
            atomic_fetch_add(&fi_madv_range_hits, 1);
            errno = ENOMEM;
            return -1;
        }
    }
    if (advice == MADV_DONTNEED && atomic_load(&fi_madvise_partial_active)) {
        uint64_t pa = atomic_load(&fi_madvise_partial_addr);
        uint64_t a = (uint64_t)(uintptr_t)addr;
        if (pa != 0 && a >= pa && a < pa + 65536u) {
            /* Real partial unmap: reject whole-folio madvise and subpages 4..15, while genuinely
             * unmapping subpages 0..3 in the kernel page tables! */
            if (length == 4096u && a < pa + 4u * 4096u) {
                return __real_madvise(addr, length, advice);
            }
            int seq = atomic_fetch_add(&fi_event_seq, 1) + 1;
            int z = 0;
            atomic_compare_exchange_strong(&fi_first_madv_partial_seq, &z, seq);
            atomic_fetch_add(&fi_madvise_partial_hits, 1);
            errno = ENOMEM;
            return -1;
        }
    }
    if (advice == MADV_DONTNEED && consume_budget(&fi_madvise_enomem_left, &fi_madvise_enomem_hits)) {
        errno = ENOMEM;
        return -1;
    }
    return __real_madvise(addr, length, advice);
}

int __wrap_poll(struct pollfd *fds, nfds_t nfds, int timeout) {
    if (nfds >= 1 && consume_budget(&fi_poll_enomem_left, &fi_poll_enomem_hits)) {
        errno = ENOMEM;
        return -1;
    }
    return __real_poll(fds, nfds, timeout);
}

ssize_t __wrap_pread(int fd, void *buf, size_t count, off_t offset) {
    /* Only intercept /proc/<pid>/pagemap reads when explicitly armed (FI-19c Minor 2 test). */
    if (fd > 2 && atomic_load(&fi_pread_pagemap_eio_left) > 0) {
        char lp[64], target[256];
        snprintf(lp, sizeof(lp), "/proc/self/fd/%d", fd);
        ssize_t rl = readlink(lp, target, sizeof(target) - 1);
        if (rl > 0) {
            target[rl] = '\0';
            if (strstr(target, "/pagemap") != NULL) {
                int sk = atomic_load(&fi_pread_pagemap_skip);
                while (sk > 0) {
                    if (atomic_compare_exchange_weak(&fi_pread_pagemap_skip, &sk, sk - 1)) {
                        return __real_pread(fd, buf, count, offset);
                    }
                }
                if (consume_budget(&fi_pread_pagemap_eio_left, &fi_pread_pagemap_eio_hits)) {
                    errno = EIO;
                    return -1;
                }
            }
        }
    }
    return __real_pread(fd, buf, count, offset);
}

ssize_t __wrap_pwrite(int fd, const void *buf, size_t count, off_t offset) {
    if (fd > 2 && consume_budget(&fi_pwrite_zero_left, &fi_pwrite_zero_hits)) {
        return 0;
    }
    return __real_pwrite(fd, buf, count, offset);
}

ssize_t __wrap_write(int fd, const void *buf, size_t count) {
    /* Only inject EINTR on 8-byte eventfd writes (never stdout/stderr/files). */
    if (fd > 2 && count == sizeof(uint64_t) &&
        consume_budget(&fi_write_eintr_left, &fi_write_eintr_hits)) {
        errno = EINTR;
        return -1;
    }
    return __real_write(fd, buf, count);
}

int __wrap_ioctl(int fd, unsigned long request, ...) {
    va_list ap;
    va_start(ap, request);
    void *arg = va_arg(ap, void *);
    va_end(ap);

#ifdef PAGEMAP_SCAN
    if (request == PAGEMAP_SCAN && fd > 2) {
        atomic_fetch_add(&fi_pagemap_scan_hits, 1);
        if (consume_budget(&fi_pagemap_scan_enotty_left, &fi_pagemap_scan_enotty_hits)) {
            errno = ENOTTY;
            return -1;
        }
        if (atomic_load(&fi_pread_pagemap_eio_left) > 0) {
            char lp[64], target[256];
            snprintf(lp, sizeof(lp), "/proc/self/fd/%d", fd);
            ssize_t rl = readlink(lp, target, sizeof(target) - 1);
            if (rl > 0) {
                target[rl] = '\0';
                if (strstr(target, "/pagemap") != NULL) {
                    int sk = atomic_load(&fi_pread_pagemap_skip);
                    while (sk > 0) {
                        if (atomic_compare_exchange_weak(&fi_pread_pagemap_skip, &sk, sk - 1)) {
                            return __real_ioctl(fd, request, arg);
                        }
                    }
                    if (consume_budget(&fi_pread_pagemap_eio_left, &fi_pread_pagemap_eio_hits)) {
                        errno = EIO;
                        return -1;
                    }
                }
            }
        }
        return __real_ioctl(fd, request, arg);
    }
#endif

    if (request == UFFDIO_WRITEPROTECT && arg != NULL) {
        struct uffdio_writeprotect *wp = (struct uffdio_writeprotect *)arg;
        if (consume_budget(&fi_wp_eagain_left, &fi_wp_eagain_hits)) {
            errno = EAGAIN;
            return -1;
        }
        if (wp->mode == 0 && consume_budget(&fi_wp_disarm_enomem_left, &fi_wp_disarm_enomem_hits)) {
            errno = ENOMEM;
            return -1;
        }
        uint64_t arm_a = atomic_load(&fi_wp_arm_iobuf_enomem_addr);
        if (arm_a != 0 && (wp->mode & UFFDIO_WRITEPROTECT_MODE_WP) != 0 && wp->range.start == arm_a) {
            atomic_store(&fi_copy_iobuf_enomem, 1);
        }
        uint64_t pm_a = atomic_load(&fi_wp_arm_pagemap_skip_addr);
        if (pm_a != 0 && (wp->mode & UFFDIO_WRITEPROTECT_MODE_WP) != 0 && wp->range.start == pm_a) {
            atomic_store(&fi_wp_arm_pagemap_skip_addr, 0);
            atomic_store(&fi_pread_pagemap_skip, 1);
            atomic_store(&fi_pread_pagemap_eio_left, 1);
        }
        return __real_ioctl(fd, request, arg);
    }

    if (request == UFFDIO_WAKE && arg != NULL) {
        struct uffdio_range *rg = (struct uffdio_range *)arg;
        uint64_t waddr = atomic_load(&fi_count_wake_addr);
        if (waddr != 0 && rg->start == waddr) {
            atomic_fetch_add(&fi_count_wake_hits, 1);
        }
        return __real_ioctl(fd, request, arg);
    }

    if (request == UFFDIO_COPY && arg != NULL) {
        struct uffdio_copy *cp = (struct uffdio_copy *)arg;
        if (atomic_load(&fi_copy_check_dontwake) && cp->len > 4096) {
            if ((cp->mode & UFFDIO_COPY_MODE_DONTWAKE) == 0) {
                atomic_fetch_add(&fi_copy_missing_dontwake, 1);
            }
        }
        /* Fail UFFDIO_COPY targeting iobuf (not arena) to force FL_RESCUE_HEAP slot exhaustion! */
        if (atomic_load(&fi_copy_iobuf_enomem)) {
            uint64_t alo = atomic_load(&fi_move_arena_lo);
            uint64_t ahi = atomic_load(&fi_move_arena_hi);
            if (alo != 0 && (cp->dst < alo || cp->dst >= ahi)) {
                atomic_fetch_add(&fi_copy_iobuf_enomem_hits, 1);
                cp->copy = -ENOMEM;
                errno = ENOMEM;
                return -1;
            }
        }
        /* Mid-copy ENOMEM after first 4 KiB chunk succeeded: tests rollback madvise (CE-7). */
        if (atomic_load(&fi_copy_mid_armed) && cp->len < 65536) {
            atomic_store(&fi_copy_mid_armed, 0);
            atomic_fetch_add(&fi_copy_mid_enomem_hits, 1);
            cp->copy = -ENOMEM;
            errno = ENOMEM;
            return -1;
        }
        if (cp->len > 4096 && atomic_load(&fi_copy_mid_enomem_left) > 0) {
            int cur = atomic_load(&fi_copy_mid_enomem_left);
            if (cur > 0 && atomic_compare_exchange_strong(&fi_copy_mid_enomem_left, &cur, cur - 1)) {
                struct uffdio_copy sub = *cp;
                sub.len = 4096;
                int r = __real_ioctl(fd, UFFDIO_COPY, &sub);
                if (r == 0) {
                    atomic_store(&fi_copy_mid_armed, 1);
                    cp->copy = sub.copy;
                    errno = EAGAIN;
                    return -1;
                }
                cp->copy = sub.copy;
                return r;
            }
        }
        /* Synthetic transient EEXIST (no partial copy) to test Finding 4 per-page batch retries & -EBUSY. */
        if (cp->len == 65536 && atomic_load(&fi_copy_pure_eexist_left) > 0) {
            int fire = 0;
            uint64_t tgt = atomic_load(&fi_copy_pure_eexist_addr);
            if (tgt != 0) {
                fire = (cp->dst == tgt);
            } else if (atomic_load(&fi_copy_pure_eexist_once_per_page)) {
                uint64_t b = atomic_load(&fi_copy_pure_eexist_base);
                if (b != 0 && cp->dst >= b) {
                    uint64_t p = (cp->dst - b) / 65536u;
                    if (p < 256u && !fi_copy_pure_eexist_seen[p]) {
                        fi_copy_pure_eexist_seen[p] = 1u;
                        fire = 1;
                    }
                }
            } else {
                fire = 1;
            }
            if (fire && consume_budget(&fi_copy_pure_eexist_left, &fi_copy_pure_eexist_hits)) {
                cp->copy = 0;
                errno = EEXIST;
                return -1;
            }
        }
        /* Real kernel EEXIST: pre-populate first 4 KiB subpage preserving caller WP mode,
         * then let kernel return EEXIST! (Fixed C1 mock: never inject synthetic WP when arm_wp=0.) */
        if (cp->len == 65536 && consume_budget(&fi_copy_eexist_left, &fi_copy_eexist_hits)) {
            struct uffdio_copy pre = *cp;
            pre.len = 4096;
            pre.mode = (cp->mode & UFFDIO_COPY_MODE_WP) | UFFDIO_COPY_MODE_DONTWAKE;
            int rpre = __real_ioctl(fd, UFFDIO_COPY, &pre);
            (void)rpre;
            int r = __real_ioctl(fd, UFFDIO_COPY, cp);
            if (r < 0 && errno == EEXIST) {
                int arm = atomic_exchange(&fi_copy_eexist_arm_madvise, 0);
                if (arm > 0) {
                    atomic_fetch_add(&fi_madvise_enomem_left, arm);
                }
            }
            return r;
        }
        /* Real kernel partial 4 KiB copy + EAGAIN (CE-7). */
        if (cp->len > 4096 && consume_budget(&fi_copy_partial_left, &fi_copy_partial_hits)) {
            struct uffdio_copy sub = *cp;
            sub.len = 4096;
            int r = __real_ioctl(fd, UFFDIO_COPY, &sub);
            if (r == 0) {
                cp->copy = sub.copy;
                errno = EAGAIN;
                return -1;
            }
            cp->copy = sub.copy;
            return r;
        }
        return __real_ioctl(fd, request, arg);
    }

#ifdef UFFDIO_MOVE
    if (request == UFFDIO_MOVE && arg != NULL) {
        struct uffdio_move *mv = (struct uffdio_move *)arg;
        if (atomic_load(&fi_move_check_dontwake)) {
            if ((mv->mode & UFFDIO_MOVE_MODE_DONTWAKE) == 0) {
                atomic_fetch_add(&fi_move_missing_dontwake, 1);
            }
        }
        /* Rollback of our injected mid-move -ENOMEM: either let single-fault rollback succeed
         * OR inject double-fault rb_failed == 1 (B2/B3) with true partial rollback split! */
        uint64_t rb_lo = atomic_load(&fi_move_rb_src_lo);
        uint64_t rb_hi = atomic_load(&fi_move_rb_src_hi);
        if (rb_lo != 0 && mv->src >= rb_lo && mv->src < rb_hi) {
            if (consume_budget(&fi_move_rb_fail_left, &fi_move_rb_fail_hits)) {
                atomic_store(&fi_move_last_rb_fail_dst, mv->dst);
                atomic_store(&fi_move_rb_src_lo, 0);
                atomic_store(&fi_move_rb_src_hi, 0);
                if (mv->len >= 8192) {
                    struct uffdio_move sub = *mv;
                    sub.len = 4096;
                    int r = __real_ioctl(fd, UFFDIO_MOVE, &sub);
                    mv->move = (r == 0 && sub.move > 0) ? sub.move : -ENOMEM;
                } else {
                    mv->move = -ENOMEM;
                }
                int arm_pm = atomic_exchange(&fi_pread_pagemap_arm_on_rb_fail, 0);
                if (arm_pm > 0) {
                    atomic_fetch_add(&fi_pread_pagemap_eio_left, arm_pm);
                }
                errno = ENOMEM;
                return -1;
            }
            if (mv->src + mv->len >= rb_hi) {
                atomic_store(&fi_move_rb_src_lo, 0);
                atomic_store(&fi_move_rb_src_hi, 0);
            }
            return __real_ioctl(fd, request, arg);
        }
        /* Mid-move ENOMEM after first chunk already moved: tests Wave 2 partial-MOVE rollback! */
        if (atomic_load(&fi_move_mid_armed) &&
            (mv->dst + mv->len) == atomic_load(&fi_move_mid_dst_end)) {
            atomic_store(&fi_move_mid_armed, 0);
            atomic_fetch_add(&fi_move_mid_enomem_hits, 1);
            mv->move = -ENOMEM;
            errno = ENOMEM;
            return -1;
        }
        uint64_t alo = atomic_load(&fi_move_arena_lo);
        uint64_t ahi = atomic_load(&fi_move_arena_hi);
        int is_fwd = (alo != 0 && mv->dst >= alo && mv->dst < ahi);
        int is_rev = (alo != 0 && mv->src >= alo && mv->src < ahi);
#ifdef UFFDIO_MOVE_MODE_ALLOW_SRC_HOLES
        if (is_rev && (mv->mode & UFFDIO_MOVE_MODE_ALLOW_SRC_HOLES) != 0) {
            atomic_fetch_add(&fi_move_allow_src_holes_hits, 1);
            if (consume_budget(&fi_move_holes_eopnotsupp_left, &fi_move_holes_eopnotsupp_hits)) {
                mv->move = -EOPNOTSUPP;
                errno = EOPNOTSUPP;
                return -1;
            }
        }
#endif
        /* Persistent -EBUSY pinned to specific victim page addresses (M2/F2 WP+copy fallback!). */
        uint64_t pin_ebusy = atomic_load(&fi_move_pin_ebusy_addr);
        uint64_t pin_ebusy2 = atomic_load(&fi_move_pin_ebusy_addr2);
        if (is_rev &&
            ((pin_ebusy != 0 && pin_ebusy >= mv->src && pin_ebusy < mv->src + mv->len) ||
             (pin_ebusy2 != 0 && pin_ebusy2 >= mv->src && pin_ebusy2 < mv->src + mv->len))) {
            atomic_fetch_add(&fi_move_pin_ebusy_hits, 1);
            mv->move = -EBUSY;
            errno = EBUSY;
            return -1;
        }
        /* Injected reverse -ENOENT (when ALLOW_SRC_HOLES not yet set) -> tests Fable F1 retry path! */
#ifdef UFFDIO_MOVE_MODE_ALLOW_SRC_HOLES
        if (is_rev && (mv->mode & UFFDIO_MOVE_MODE_ALLOW_SRC_HOLES) == 0 &&
            consume_budget(&fi_move_rev_enoent_left, &fi_move_rev_enoent_hits)) {
            mv->move = -ENOENT;
            errno = ENOENT;
            return -1;
        }
#endif
        int dir_req = atomic_load(&fi_move_mid_dir);
        int dir_ok = (dir_req == 0) ||
                     (dir_req == 1 && is_fwd) ||
                     (dir_req == 2 && is_rev);
        int matched_tgt = -1;
        if (atomic_load(&fi_move_target_active) > 0) {
            dir_ok = 0;
            if (is_fwd) {
                for (int ti = 0; ti < FI_MOVE_TGT_MAX; ti++) {
                    if (atomic_load(&fi_move_target_dsts[ti]) == mv->dst) {
                        matched_tgt = ti;
                        dir_ok = 1;
                        break;
                    }
                }
            }
        }
        if (dir_ok && mv->len > 4096 && atomic_load(&fi_move_mid_enomem_left) > 0) {
            int cur = atomic_load(&fi_move_mid_enomem_left);
            if (cur > 0 && atomic_compare_exchange_strong(&fi_move_mid_enomem_left, &cur, cur - 1)) {
                struct uffdio_move sub = *mv;
                if (atomic_load(&fi_move_rb_fail_left) > 0) {
                    /* Split across subpages (12K single / 80K batch) to test full 3-region stitching! */
                    sub.len = (mv->len > 65536) ? (65536u + 16384u) : 12288u;
                } else {
                    sub.len = (mv->len > 65536) ? 65536u : 4096u;
                }
                int r = __real_ioctl(fd, UFFDIO_MOVE, &sub);
                if (r == 0) {
                    uint64_t moved = (sub.move > 0) ? (uint64_t)sub.move : (uint64_t)sub.len;
                    if (matched_tgt >= 0) {
                        uint64_t exp_t = mv->dst;
                        if (atomic_compare_exchange_strong(&fi_move_target_dsts[matched_tgt], &exp_t, 0)) {
                            atomic_fetch_sub(&fi_move_target_active, 1);
                        }
                    }
                    atomic_store(&fi_move_mid_dst_end, mv->dst + mv->len);
                    atomic_store(&fi_move_rb_src_lo, mv->dst);
                    atomic_store(&fi_move_rb_src_hi, mv->dst + moved);
                    atomic_store(&fi_move_mid_armed, 1);
                    mv->move = sub.move;
                    errno = EAGAIN;
                    return -1;
                }
                atomic_fetch_add(&fi_move_mid_enomem_left, 1);
                mv->move = sub.move;
                return r;
            }
        }
        /* Real kernel reverse -EEXIST (> pool_size times) to verify M8 slot unmap & reuse! */
        if (is_rev && mv->len >= 65536 &&
            consume_budget(&fi_move_rev_eexist_left, &fi_move_rev_eexist_hits)) {
            struct uffdio_copy pre = {
                .dst = mv->dst, .src = mv->src, .len = 4096,
                .mode = UFFDIO_COPY_MODE_DONTWAKE,
            };
            int rpre = __real_ioctl(fd, UFFDIO_COPY, &pre);
            (void)rpre;
            return __real_ioctl(fd, UFFDIO_MOVE, mv);
        }
        /* Transient -EBUSY injection (simulates FOLL_PIN / concurrent page refcount spike). */
        if (consume_budget(&fi_move_ebusy_left, &fi_move_ebusy_hits)) {
            mv->move = -EBUSY;
            errno = EBUSY;
            return -1;
        }
        /* Real kernel EEXIST on single-page forward UFFDIO_MOVE: pre-populate 4K dst subpage. */
        if (is_fwd && mv->len == 65536 && consume_budget(&fi_move_eexist_left, &fi_move_eexist_hits)) {
            struct uffdio_copy pre = {
                .dst = mv->dst, .src = mv->src, .len = 4096,
                .mode = UFFDIO_COPY_MODE_DONTWAKE,
            };
            int rpre = __real_ioctl(fd, UFFDIO_COPY, &pre);
            (void)rpre;
            return __real_ioctl(fd, UFFDIO_MOVE, mv);
        }
        /* Real kernel partial 4 KiB UFFDIO_MOVE + EAGAIN (tests retry loop + DONTWAKE). */
        if (mv->len > 4096 && consume_budget(&fi_move_partial_left, &fi_move_partial_hits)) {
            struct uffdio_move sub = *mv;
            sub.len = 4096;
            int r = __real_ioctl(fd, UFFDIO_MOVE, &sub);
            if (r == 0) {
                mv->move = sub.move;
                errno = EAGAIN;
                return -1;
            }
            mv->move = sub.move;
            return r;
        }
        return __real_ioctl(fd, request, arg);
    }
#endif

    return __real_ioctl(fd, request, arg);
}

long __wrap_syscall(long number, ...) {
    va_list ap;
    va_start(ap, number);
    long a1 = va_arg(ap, long);
    long a2 = va_arg(ap, long);
    long a3 = va_arg(ap, long);
    long a4 = va_arg(ap, long);
    long a5 = va_arg(ap, long);
    long a6 = va_arg(ap, long);
    va_end(ap);

    if (number == __NR_io_uring_enter && a2 > 0) {
        if (consume_budget(&fi_uring_enomem_left, &fi_uring_enomem_hits)) {
            errno = ENOMEM;
            return -1;
        }
        if (consume_budget(&fi_uring_zero_left, &fi_uring_zero_hits)) {
            return 0;
        }
        if (consume_budget(&fi_uring_ebusy_left, &fi_uring_ebusy_hits)) {
            errno = EBUSY;
            return -1;
        }
        if (a2 > 1 && consume_budget(&fi_uring_partial_left, &fi_uring_partial_hits)) {
            return __real_syscall(number, a1, 1L, a3, a4, a5, a6);
        }
    }

    return __real_syscall(number, a1, a2, a3, a4, a5, a6);
}

predictor_t *__wrap_predictor_create(pred_policy_t policy, uint64_t num_pages,
                                     uint32_t max_depth, uint32_t table_bits) {
    int target = atomic_load(&fi_pred_fail_on_call);
    if (target > 0) {
        int seq = atomic_fetch_add(&fi_pred_call_seq, 1) + 1;
        if (seq == target) {
            atomic_fetch_add(&fi_pred_fail_hits, 1);
            return NULL;
        }
    }
    return __real_predictor_create(policy, num_pages, max_depth, table_bits);
}

static void fi_wcqe_record_submit(uint64_t page_idx, uint32_t byte_off, uint32_t len, uint64_t tag) {
    if (len == 0 || len > 65536u) return;
    int perm = atomic_load(&fi_wcqe_permanent);
    if (!perm && atomic_load(&fi_wcqe_eio_left) <= 0) return;
    pthread_mutex_lock(&fi_wcqe_mu);
    if (fi_wcqe_shadow_fd >= 0) {
        int do_arm = perm;
        if (!perm) {
            int cur = atomic_load(&fi_wcqe_eio_left);
            if (cur > 0 && atomic_compare_exchange_strong(&fi_wcqe_eio_left, &cur, cur - 1)) {
                do_arm = 1;
            }
        }
        if (do_arm) {
            for (int i = 0; i < FI_WCQE_SLOTS; i++) {
                if (!fi_wcqe_tbl[i].active) {
                    if (!fi_wcqe_tbl[i].old_buf) {
                        void *p = NULL;
                        CHECK(posix_memalign(&p, 4096, 65536) == 0 && p != NULL, "posix_memalign failed");
                        fi_wcqe_tbl[i].old_buf = (uint8_t *)p;
                    }
                    off_t off = (off_t)(page_idx * fi_wcqe_page_size + byte_off);
                    ssize_t r = __real_pread(fi_wcqe_shadow_fd, fi_wcqe_tbl[i].old_buf, len, off);
                    if (r == (ssize_t)len) {
                        fi_wcqe_tbl[i].active = 1;
                        fi_wcqe_tbl[i].tag = tag;
                        fi_wcqe_tbl[i].page_idx = page_idx;
                        fi_wcqe_tbl[i].byte_off = byte_off;
                        fi_wcqe_tbl[i].len = len;
                    }
                    break;
                }
            }
        }
    }
    pthread_mutex_unlock(&fi_wcqe_mu);
}

static void fi_wcqe_maybe_fail_cqe(uint64_t tag, int32_t *out_res) {
    if (!out_res) return;
    pthread_mutex_lock(&fi_wcqe_mu);
    for (int i = 0; i < FI_WCQE_SLOTS; i++) {
        if (fi_wcqe_tbl[i].active && fi_wcqe_tbl[i].tag == tag) {
            if (*out_res >= 0 && fi_wcqe_shadow_fd >= 0 && fi_wcqe_tbl[i].old_buf) {
                off_t off = (off_t)(fi_wcqe_tbl[i].page_idx * fi_wcqe_page_size +
                                    fi_wcqe_tbl[i].byte_off);
                ssize_t w = __real_pwrite(fi_wcqe_shadow_fd, fi_wcqe_tbl[i].old_buf,
                                          fi_wcqe_tbl[i].len, off);
                (void)w;
            }
            *out_res = -EIO;
            atomic_fetch_add(&fi_wcqe_eio_hits, 1);
            if (fi_wcqe_tbl[i].page_idx < 64u) {
                atomic_fetch_or(&fi_rescued_pages_mask, 1ULL << fi_wcqe_tbl[i].page_idx);
            }
            uint64_t base = atomic_load(&fi_wcqe_arm_fwd_base);
            int rem = atomic_load(&fi_wcqe_arm_fwd_count);
            if (base != 0 && rem > 0 &&
                atomic_compare_exchange_strong(&fi_wcqe_arm_fwd_count, &rem, rem - 1)) {
                uint64_t dst_addr = base + fi_wcqe_tbl[i].page_idx * fi_wcqe_page_size;
                for (int ti = 0; ti < FI_MOVE_TGT_MAX; ti++) {
                    uint64_t z = 0;
                    if (atomic_compare_exchange_strong(&fi_move_target_dsts[ti], &z, dst_addr)) {
                        atomic_fetch_add(&fi_move_target_active, 1);
                        atomic_store(&fi_move_mid_dir, 1);
                        atomic_fetch_add(&fi_move_mid_enomem_left, 1);
                        if (atomic_load(&fi_wcqe_arm_fwd_rb_fail)) {
                            atomic_fetch_add(&fi_move_rb_fail_left, 1);
                        }
                        break;
                    }
                }
            }
            fi_wcqe_tbl[i].active = 0;
            break;
        }
    }
    pthread_mutex_unlock(&fi_wcqe_mu);
}

int __wrap_io_engine_submit_write(io_engine_t *eng, uint64_t page_idx, int buf_slot,
                                  uint64_t user_tag) {
    fi_wcqe_record_submit(page_idx, 0u, (uint32_t)fi_wcqe_page_size, user_tag);
    return __real_io_engine_submit_write(eng, page_idx, buf_slot, user_tag);
}

int __wrap_io_engine_submit_write_ext(io_engine_t *eng, uint64_t page_idx, const void *buf,
                                      uint32_t byte_off, uint32_t len, uint64_t user_tag) {
    fi_wcqe_record_submit(page_idx, byte_off, len, user_tag);
    return __real_io_engine_submit_write_ext(eng, page_idx, buf, byte_off, len, user_tag);
}

int __wrap_io_engine_poll_cqe(io_engine_t *eng, uint64_t *out_tag, int32_t *out_res) {
    if (!atomic_load(&fi_hold_write_cqe) && atomic_load(&fi_held_wcqe_valid)) {
        atomic_store(&fi_held_wcqe_valid, 0);
        if (out_tag) *out_tag = fi_held_wcqe_tag;
        if (out_res) *out_res = fi_held_wcqe_res;
        if (out_tag && out_res) fi_wcqe_maybe_fail_cqe(*out_tag, out_res);
        return 1;
    }
    for (;;) {
        int r = __real_io_engine_poll_cqe(eng, out_tag, out_res);
        if (r != 1) return r;
        if (atomic_load(&fi_hold_write_cqe) && out_tag && (*out_tag & (1ULL << 63)) != 0 &&
            !atomic_load(&fi_held_wcqe_valid)) {
            fi_held_wcqe_tag = *out_tag;
            fi_held_wcqe_res = out_res ? *out_res : 0;
            atomic_store(&fi_held_wcqe_valid, 1);
            continue;
        }
        if (out_tag && out_res) fi_wcqe_maybe_fail_cqe(*out_tag, out_res);
        return 1;
    }
}

int __wrap_io_engine_poll_cqe_ex(io_engine_t *eng, uint64_t *out_tag, int32_t *out_res,
                                 uint32_t *out_flags) {
    int r = __real_io_engine_poll_cqe_ex(eng, out_tag, out_res, out_flags);
    if (r == 1 && out_tag && out_res) fi_wcqe_maybe_fail_cqe(*out_tag, out_res);
    return r;
}

int __wrap_io_engine_pwrite_sync(io_engine_t *eng, uint64_t page_idx, const void *buf,
                                 uint32_t byte_off, uint32_t len) {
    int is_rescued = (page_idx < 64u) &&
                     ((atomic_load(&fi_rescued_pages_mask) & (1ULL << page_idx)) != 0);
    if (atomic_load(&fi_pwrite_sync_permanent)) {
        uint64_t tgt = atomic_load(&fi_pwrite_seq_page_idx);
        if (tgt == UINT64_MAX || page_idx == tgt) {
            int seq = atomic_fetch_add(&fi_event_seq, 1) + 1;
            int z = 0;
            atomic_compare_exchange_strong(&fi_first_pwrite_seq, &z, seq);
        }
        atomic_fetch_add(&fi_pwrite_sync_eio_hits, 1);
        if (is_rescued) atomic_fetch_add(&fi_pwrite_sync_rescue_eio_hits, 1);
        return -EIO;
    }
    if (consume_budget(&fi_pwrite_sync_eio_left, &fi_pwrite_sync_eio_hits)) {
        if (is_rescued) atomic_fetch_add(&fi_pwrite_sync_rescue_eio_hits, 1);
        return -EIO;
    }
    return __real_io_engine_pwrite_sync(eng, page_idx, buf, byte_off, len);
}

/* ---------------- Fault-Injection Test Cases ---------------- */

/* FI-1 (CE-1 + CE-3): madvise(MADV_DONTNEED) -> -ENOMEM after dirty writeback succeeds.
 * Must NEVER create a permanent zombie PG_EVICTING_DIRTY, must NEVER breach dram_budget_pages,
 * and evict_all MUST succeed once the transient failure clears with 100% data intact. */
static void test_fi1_ce1_madvise_fail_dirty_wb(const char *dir) {
    g_current_test = "FI-1_ce1_madvise_dirty_wb";
    alarm(15);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi1_ce1.bin", dir);

    const uint64_t num_pages = 64;
    const size_t page_size = 65536;
    const uint64_t budget = 16;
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
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "arena create failed");

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);

    /* Fill DRAM budget with dirty pages (re-touch once so any proactively cleaned pages re-dirty). */
    for (int pass = 0; pass < 2; pass++) {
        for (uint64_t p = 0; p < budget; p++) {
            uint64_t *pg = base + p * wpp;
            uint64_t v = (p + 1) * 0x100000001b3ULL;
            pg[0] = v;
            pg[wpp - 1] = ~v;
        }
    }

    /* Inject 80 transient madvise(MADV_DONTNEED) failures (>68 retries inside unmap_range_verified)
     * so at least one PG_EVICTING_DIRTY unmap genuinely fails closed into Q_CLEAN_OLD | FL_GHOST_MAPPED! */
    atomic_store(&fi_madvise_enomem_left, 80);
    for (uint64_t p = budget; p < num_pages; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t v = (p + 1) * 0x100000001b3ULL;
        pg[0] = v;
        pg[wpp - 1] = ~v;
    }

    int hits = atomic_load(&fi_madvise_enomem_hits);
    CHECK(hits == 80, "vacuous FI-1: expected 80 injected madvise faults, got %d", hits);

    /* Once transient faults clear, evict_all MUST succeed (0 zombies!). */
    int ev_rc = tier_arena_evict_all(arena);
    CHECK(ev_rc == 0, "CE-1 REGRESSION: evict_all failed (%d) due to zombie PG_EVICTING_DIRTY!", ev_rc);

    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.peak_resident_pages <= budget,
          "CE-1/CE-3 REGRESSION: peak_resident_pages=%" PRIu64 " > budget=%" PRIu64,
          st.peak_resident_pages, budget);
    CHECK(st.io_errors >= 80, "expected io_errors >= 80 after madvise failures, got %" PRIu64, st.io_errors);
    CHECK(st.evictions_dirty > 0, "vacuous FI-1: expected dirty evictions > 0");

    /* Read back all 64 pages from NVMe and verify zero lost writes. */
    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t v = (p + 1) * 0x100000001b3ULL;
        CHECK(pg[0] == v && pg[wpp - 1] == ~v,
              "data mismatch on page %" PRIu64 ": got %" PRIx64 "/%" PRIx64, p, pg[0], pg[wpp - 1]);
    }

    tier_arena_destroy(arena);
    printf("  [PASS] FI-1 (CE-1): dirty-wb madvise(-ENOMEM) x%d -> 0 zombies, peak=%" PRIu64 "/%" PRIu64 ", evict_all=0\n",
           hits, st.peak_resident_pages, budget);
}

/* FI-2 (CE-2): Persistent backing file (unlink_on_close=0) MUST persist all PG_RESIDENT_DIRTY
 * pages on tier_arena_destroy() even when caller never calls tier_arena_evict_all(). */
static void test_fi2_ce2_persistent_destroy_reopen(const char *dir) {
    g_current_test = "FI-2_ce2_persistent_destroy";
    alarm(15);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi2_ce2_persist.bin", dir);
    unlink(path);

    const uint64_t num_pages = 32;
    const size_t page_size = 65536;
    const uint64_t budget = 16;
    const uint64_t seed_tag = 0xDEADBEEF42ULL;

    tier_arena_config_t cfg1 = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = 0,
        .materialize_pattern = 0,
        .unlink_on_close = 0, /* Persistent! */
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *a1 = NULL;
    CHECK(tier_arena_create(&cfg1, &a1) == 0 && a1 != NULL, "a1 create failed");

    uint64_t *base1 = (uint64_t *)tier_arena_base(a1);
    size_t wpp = page_size / sizeof(uint64_t);
    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t *pg = base1 + p * wpp;
        uint64_t v = (p * 7919ULL) ^ seed_tag;
        pg[0] = v;
        pg[wpp / 2] = v ^ 0x5555AAAA5555AAAAULL;
        pg[wpp - 1] = ~v;
    }
    /* Deliberately call destroy WITHOUT evict_all: the last ~16 dirty pages are still in DRAM! */
    tier_arena_destroy(a1);

    /* Reopen same backing file with unlink_on_close=0 (per H2, unlink_on_close=1 passes O_TRUNC!)
     * and verify ALL 32 pages survived destroy! */
    tier_arena_config_t cfg2 = cfg1;
    cfg2.unlink_on_close = 0;
    tier_arena_t *a2 = NULL;
    CHECK(tier_arena_create(&cfg2, &a2) == 0 && a2 != NULL, "a2 reopen failed");

    uint64_t *base2 = (uint64_t *)tier_arena_base(a2);
    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t *pg = base2 + p * wpp;
        uint64_t v = (p * 7919ULL) ^ seed_tag;
        CHECK(pg[0] == v && pg[wpp / 2] == (v ^ 0x5555AAAA5555AAAAULL) && pg[wpp - 1] == ~v,
              "CE-2 REGRESSION: dirty page %" PRIu64 " lost on persistent tier_arena_destroy()!", p);
    }
    tier_arena_destroy(a2);
    unlink(path);
    printf("  [PASS] FI-2 (CE-2): unlink_on_close=0 destroy -> reopen preserved 32/32 dirty pages\n");
}

/* FI-3 (CE-3): Clean eviction madvise(MADV_DONTNEED) -> -ENOMEM must increment io_errors
 * and NEVER allow resident_pages to exceed dram_budget_pages. */
static void test_fi3_ce3_madvise_fail_clean_evict(const char *dir) {
    g_current_test = "FI-3_ce3_madvise_clean_evict";
    alarm(15);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi3_ce3.bin", dir);

    const uint64_t num_pages = 48;
    const size_t page_size = 65536;
    const uint64_t budget = 16;
    const uint64_t seed = 0xCAFE1234ULL;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = seed,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "arena create failed");

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);

    for (uint64_t p = 0; p < budget; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(pg[0] == tag && pg[wpp - 1] == ~tag, "warm read mismatch on %" PRIu64, p);
    }

    atomic_store(&fi_madvise_enomem_left, 4);
    for (uint64_t p = budget; p < num_pages; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(pg[0] == tag && pg[wpp - 1] == ~tag, "post-fault read mismatch on %" PRIu64, p);
    }

    int hits = atomic_load(&fi_madvise_enomem_hits);
    CHECK(hits == 4, "vacuous FI-3: expected 4 clean madvise faults, got %d", hits);

    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.io_errors >= 4, "CE-3 REGRESSION: clean madvise failures silently ignored (io_errors=%" PRIu64 ")", st.io_errors);
    CHECK(st.peak_resident_pages <= budget,
          "CE-3 REGRESSION: peak_resident_pages=%" PRIu64 " > budget=%" PRIu64,
          st.peak_resident_pages, budget);

    tier_arena_destroy(arena);
    printf("  [PASS] FI-3 (CE-3): clean madvise(-ENOMEM) x%d -> io_errors=%" PRIu64 ", peak=%" PRIu64 "/%" PRIu64 "\n",
           hits, st.io_errors, st.peak_resident_pages, budget);
}

/* FI-4 (CE-4 + CE-12): io_uring_enter returning 0 (no infinite spin!), partial submit (1),
 * -EBUSY (retried cleanly), -ENOMEM (propagated), plus io_engine double-free protection. */
static void test_fi4_ce4_io_uring_and_slot_bitmap(const char *dir) {
    g_current_test = "FI-4a_ce4_io_engine_flush";
    alarm(15);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi4_io.bin", dir);

    io_engine_t *eng = NULL;
    CHECK(io_engine_open(path, 32, 65536, 16, 1, &eng) == 0 && eng != NULL, "io_engine_open failed");

    /* 4a: Submit 4 reads, inject io_uring_enter == 0 -> MUST return -EAGAIN (not spin forever!). */
    int slots[4];
    for (int i = 0; i < 4; i++) {
        slots[i] = io_engine_alloc_buf(eng);
        CHECK(slots[i] >= 0, "alloc_buf failed");
        CHECK(io_engine_submit_read(eng, (uint64_t)i, slots[i], (uint64_t)i) == 0, "submit_read failed");
    }
    atomic_store(&fi_uring_zero_left, 1);
    int rc_zero = io_engine_flush(eng);
    CHECK(atomic_load(&fi_uring_zero_hits) == 1, "vacuous FI-4a: uring_enter==0 not hit");
    CHECK(rc_zero == -EAGAIN, "CE-4 REGRESSION: io_engine_flush on rc==0 returned %d (expected -EAGAIN)", rc_zero);

    /* 4b: Inject -ENOMEM -> MUST propagate -ENOMEM cleanly. */
    atomic_store(&fi_uring_enomem_left, 1);
    int rc_enomem = io_engine_flush(eng);
    CHECK(atomic_load(&fi_uring_enomem_hits) == 1, "vacuous FI-4b: uring_enter ENOMEM not hit");
    CHECK(rc_enomem == -ENOMEM, "CE-4 REGRESSION: io_engine_flush on ENOMEM returned %d", rc_enomem);

    /* 4c: Inject partial submit (1 SQE at a time) + -EBUSY, then flush remainder and drain all 4 CQEs! */
    atomic_store(&fi_uring_partial_left, 2);
    atomic_store(&fi_uring_ebusy_left, 1);
    int rc_fl = io_engine_flush(eng);
    if (rc_fl == -EBUSY) {
        rc_fl = io_engine_flush(eng);
    }
    CHECK(rc_fl == 0, "io_engine_flush after partial+EBUSY failed: %d", rc_fl);
    CHECK(atomic_load(&fi_uring_partial_hits) >= 1, "vacuous FI-4c: partial submit not hit");
    CHECK(atomic_load(&fi_uring_ebusy_hits) == 1, "vacuous FI-4c: EBUSY not hit");

    int reaped = 0;
    while (reaped < 4) {
        uint64_t tag = 0;
        int32_t res = 0;
        if (io_engine_poll_cqe(eng, &tag, &res)) {
            CHECK(res == 65536, "bad CQE res=%d", res);
            reaped++;
        } else {
            struct pollfd pfd = {.fd = io_engine_fd(eng), .events = POLLIN};
            (void)poll(&pfd, 1, 10);
        }
    }
    for (int i = 0; i < 4; i++) io_engine_free_buf(eng, slots[i]);

    /* 4d (CE-12): Verify io_engine_free_buf rejects duplicate slot double-free!
     * Run in a forked child so MEMTIER_DEBUG_INVARIANTS abort() counts as PASS too. */
    uint32_t ps = io_engine_pool_size(eng);
    int s0 = io_engine_alloc_buf(eng);
    CHECK(s0 >= 0, "alloc s0 failed");
    io_engine_free_buf(eng, s0);
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    CHECK(pid >= 0, "fork failed");
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            dup2(devnull, STDERR_FILENO);
            close(devnull);
        }
        io_engine_free_buf(eng, s0); /* Intentional double-free! */
        int *all = calloc(ps + 2, sizeof(int));
        uint8_t *seen = calloc(ps, sizeof(uint8_t));
        if (!all || !seen) _exit(2);
        uint32_t got = 0;
        for (;;) {
            int s = io_engine_alloc_buf(eng);
            if (s < 0) break;
            if ((uint32_t)s >= ps || seen[s]) _exit(3);
            seen[s] = 1;
            all[got++] = s;
        }
        if (got != ps) _exit(4);
        _exit(0);
    }
    int wstatus = 0;
    CHECK(waitpid(pid, &wstatus, 0) == pid, "waitpid failed");
    int df_ok = (WIFSIGNALED(wstatus) && WTERMSIG(wstatus) == SIGABRT) ||
                (WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    CHECK(df_ok, "CE-12 REGRESSION: double-free child failed (status=0x%x)", wstatus);
    io_engine_close(eng);

    /* 4e: End-to-end tier_arena under transient io_uring_enter 0 / partial / -EBUSY. */
    g_current_test = "FI-4e_ce4_arena_ebusy_zero";
    alarm(15);
    fi_reset_all();
    snprintf(path, sizeof(path), "%s/fi4_arena.bin", dir);
    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = 64,
        .page_size = 65536,
        .dram_budget_pages = 16,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 8,
        .io_queue_depth = 64,
        .init_pattern_seed = 0x9988ULL,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "fi4 arena create failed");
    atomic_store(&fi_uring_zero_left, 2);
    atomic_store(&fi_uring_partial_left, 3);
    atomic_store(&fi_uring_ebusy_left, 3);

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = 65536 / sizeof(uint64_t);
    for (uint64_t p = 0; p < 64; p++) {
        uint64_t *pg = base + p * wpp;
        pg[0] = p * 17ULL + 5ULL;
        pg[wpp - 1] = ~(p * 17ULL + 5ULL);
    }
    CHECK(tier_arena_evict_all(arena) == 0, "CE-4 REGRESSION: evict_all failed under transient uring faults");
    for (uint64_t p = 0; p < 64; p++) {
        uint64_t *pg = base + p * wpp;
        CHECK(pg[0] == p * 17ULL + 5ULL && pg[wpp - 1] == ~(p * 17ULL + 5ULL),
              "fi4 data mismatch on page %" PRIu64, p);
    }
    CHECK(atomic_load(&fi_uring_zero_hits) == 2 && atomic_load(&fi_uring_ebusy_hits) == 3,
          "vacuous FI-4e: zero_hits=%d ebusy_hits=%d",
          atomic_load(&fi_uring_zero_hits), atomic_load(&fi_uring_ebusy_hits));
    tier_arena_destroy(arena);
    printf("  [PASS] FI-4 (CE-4/CE-12): uring_enter(0/partial/-EBUSY/-ENOMEM) + slot_in_use double-free guard\n");
}

/* FI-5 (H3 + CE-5): UFFDIO_WRITEPROTECT EAGAIN retry & transient disarm -ENOMEM (no livelock!). */
static void test_fi5_ce5_uffd_wp_eagain_and_enomem(const char *dir) {
    g_current_test = "FI-5_ce5_uffd_wp";
    alarm(15);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi5_wp.bin", dir);
    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = 32,
        .page_size = 65536,
        .dram_budget_pages = 16,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = 0x1122ULL,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "fi5 arena create failed");

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = 65536 / sizeof(uint64_t);

    /* Read first so pages are mapped PG_RESIDENT_CLEAN with WP armed (even with Wave 1A write-intent!). */
    volatile uint64_t sink = 0;
    for (uint64_t p = 0; p < 16; p++) {
        sink ^= base[p * wpp];
    }
    (void)sink;

    /* Now inject 5 EAGAIN + 2 transient -ENOMEM on WP disarm, then write to those clean WP pages! */
    atomic_store(&fi_wp_eagain_left, 5);
    atomic_store(&fi_wp_disarm_enomem_left, 2);
    for (uint64_t p = 0; p < 16; p++) {
        uint64_t *pg = base + p * wpp;
        pg[0] = p * 31ULL + 7ULL;
        pg[wpp - 1] = ~(p * 31ULL + 7ULL);
    }
    CHECK(atomic_load(&fi_wp_eagain_hits) == 5,
          "vacuous FI-5: wp_eagain_hits=%d", atomic_load(&fi_wp_eagain_hits));
    CHECK(atomic_load(&fi_wp_disarm_enomem_hits) == 2,
          "vacuous FI-5: wp_disarm_enomem_hits=%d", atomic_load(&fi_wp_disarm_enomem_hits));

    CHECK(tier_arena_evict_all(arena) == 0, "fi5 evict_all failed");
    for (uint64_t p = 0; p < 16; p++) {
        uint64_t *pg = base + p * wpp;
        CHECK(pg[0] == p * 31ULL + 7ULL && pg[wpp - 1] == ~(p * 31ULL + 7ULL),
              "fi5 data mismatch on page %" PRIu64, p);
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.io_errors >= 2, "CE-5 REGRESSION: WP disarm -ENOMEM not recorded (io_errors=%" PRIu64 ")", st.io_errors);
    tier_arena_destroy(arena);
    printf("  [PASS] FI-5 (H3/CE-5): UFFDIO_WRITEPROTECT EAGAIN x5 + disarm -ENOMEM x2 -> 0 livelocks, 0 lost writes\n");
}

/* FI-6 (H4 + CE-7): UFFDIO_COPY partial 4 KiB chunks + EAGAIN, DONTWAKE check,
 * mid-copy ENOMEM + rollback madvise, and real kernel EEXIST recovery. */
static void test_fi6_ce7_uffd_copy_partial_eexist(const char *dir) {
    g_current_test = "FI-6_ce7_uffd_copy";
    alarm(15);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi6_copy.bin", dir);
    const uint64_t seed = 0x77778888ULL;
    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = 32,
        .page_size = 65536,
        .dram_budget_pages = 16,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = seed,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "fi6 arena create failed");

    atomic_store(&fi_copy_check_dontwake, 1);
    atomic_store(&fi_copy_partial_left, 6);
    atomic_store(&fi_copy_mid_enomem_left, 2);
    atomic_store(&fi_copy_eexist_left, 2);
    atomic_store(&fi_copy_eexist_arm_madvise, 1);

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = 65536 / sizeof(uint64_t);
    for (uint64_t p = 0; p < 32; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        /* Verify ALL 16 4 KiB subpages of the 64 KiB folio! */
        CHECK(pg[0] == tag && pg[1] == p && pg[wpp - 1] == ~tag,
              "fi6 header/tail mismatch on page %" PRIu64, p);
        for (size_t sp = 1; sp < 16; sp++) {
            size_t idx = sp * (4096 / sizeof(uint64_t));
            CHECK(pg[idx] == (tag ^ (uint64_t)idx),
                  "fi6 torn subpage %zu on page %" PRIu64, sp, p);
        }
    }

    CHECK(atomic_load(&fi_copy_partial_hits) == 6, "vacuous FI-6: partial_hits=%d", atomic_load(&fi_copy_partial_hits));
    CHECK(atomic_load(&fi_copy_mid_enomem_hits) == 2, "vacuous FI-6: mid_enomem_hits=%d", atomic_load(&fi_copy_mid_enomem_hits));
    CHECK(atomic_load(&fi_copy_eexist_hits) == 2, "vacuous FI-6: eexist_hits=%d", atomic_load(&fi_copy_eexist_hits));
    CHECK(atomic_load(&fi_madvise_enomem_hits) == 1,
          "vacuous FI-6: expected 1 EEXIST rollback madvise(-ENOMEM) hit, got %d",
          atomic_load(&fi_madvise_enomem_hits));
    CHECK(atomic_load(&fi_copy_missing_dontwake) == 0,
          "CE-7 REGRESSION: %d UFFDIO_COPY calls lacked UFFDIO_COPY_MODE_DONTWAKE!",
          atomic_load(&fi_copy_missing_dontwake));

    /* Phase 6b (M3): Exhaust all 8 unmap_range_verified() retries on EEXIST rollback
     * (12x madvise(-ENOMEM)) -> creates genuine FL_GHOST_MAPPED WP-protected 4K subpage,
     * then WRITES directly to offset 0 of every page -> verifies 0 WP-fault livelock
     * and 100% written data integrity after evict_all + readback! */
    CHECK(tier_arena_evict_all(arena) == 0, "fi6 pre-6b evict_all failed");
    atomic_store(&fi_madvise_enomem_hits, 0);
    atomic_store(&fi_copy_eexist_left, 1);
    atomic_store(&fi_copy_eexist_arm_madvise, 12);
    for (uint64_t p = 0; p < 32; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t wval = (p + 1ULL) * 0xA5A5F00DULL ^ 0x6B6BULL;
        pg[0] = wval;
        pg[wpp - 1] = ~wval;
    }
    CHECK(atomic_load(&fi_madvise_enomem_hits) == 12,
          "vacuous FI-6b (M3): expected 12 madvise(-ENOMEM) hits (8 rollback + 4 ghost WP), got %d",
          atomic_load(&fi_madvise_enomem_hits));
    CHECK(tier_arena_evict_all(arena) == 0, "fi6b evict_all failed after ghost write");
    for (uint64_t p = 0; p < 32; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t wval = (p + 1ULL) * 0xA5A5F00DULL ^ 0x6B6BULL;
        CHECK(pg[0] == wval && pg[wpp - 1] == ~wval,
              "M3 REGRESSION: ghost-write data mismatch on page %" PRIu64, p);
    }

    tier_arena_stats_t st6;
    tier_arena_get_stats(arena, &st6);
    CHECK(st6.io_errors >= 4, "CE-7/M3 REGRESSION: expected >=4 io_errors, got %" PRIu64, st6.io_errors);
    CHECK(st6.wp_faults > 0, "vacuous FI-6b (M3): expected wp_faults>0 on WP ghost page");

    tier_arena_destroy(arena);
    printf("  [PASS] FI-6 (H4/CE-7/M3): partial-4K x6 + mid-ENOMEM x2 + EEXIST + 12x ghost-madvise write (0 WP livelock)\n");
}

/* FI-7 (CE-8): poll() -> -ENOMEM and write(cmd_efd) -> EINTR must never kill or hang manager_loop. */
static void test_fi7_ce8_poll_enomem_and_write_eintr(const char *dir) {
    g_current_test = "FI-7_ce8_poll_and_cmd_efd";
    alarm(15);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi7_poll.bin", dir);
    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = 32,
        .page_size = 65536,
        .dram_budget_pages = 16,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = 0,
        .materialize_pattern = 0,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "fi7 arena create failed");

    atomic_store(&fi_poll_enomem_left, 3);
    atomic_store(&fi_write_eintr_left, 3);

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = 65536 / sizeof(uint64_t);
    for (uint64_t p = 0; p < 24; p++) {
        base[p * wpp] = p + 100ULL;
        if ((p % 4) == 0) {
            tier_arena_stats_t snap;
            tier_arena_get_stats(arena, &snap);
        }
    }
    CHECK(tier_arena_evict_all(arena) == 0, "fi7 evict_all failed after poll/write faults");
    for (uint64_t p = 0; p < 24; p++) {
        CHECK(base[p * wpp] == p + 100ULL, "fi7 data mismatch on page %" PRIu64, p);
    }

    CHECK(atomic_load(&fi_poll_enomem_hits) == 3, "vacuous FI-7: poll_hits=%d", atomic_load(&fi_poll_enomem_hits));
    CHECK(atomic_load(&fi_write_eintr_hits) == 3, "vacuous FI-7: write_hits=%d", atomic_load(&fi_write_eintr_hits));

    tier_arena_destroy(arena);
    printf("  [PASS] FI-7 (CE-8): poll(-ENOMEM) x3 + write(cmd_efd, EINTR) x3 -> manager alive, 0 hangs\n");
}

/* FI-8 (CE-14): pwrite() returning 0 fails with -EIO (no infinite loop), and
 * io_engine_open(..., unlink_on_close=1) refuses symlinks via O_NOFOLLOW. */
static void test_fi8_ce14_pwrite_zero_and_nofollow(const char *dir) {
    g_current_test = "FI-8_ce14_pwrite_zero_nofollow";
    alarm(15);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi8_pwrite.bin", dir);

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = 8,
        .page_size = 65536,
        .dram_budget_pages = 4,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = 0x42ULL,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
    };
    atomic_store(&fi_pwrite_zero_left, 1);
    tier_arena_t *arena = NULL;
    int rc = tier_arena_create(&cfg, &arena);
    CHECK(atomic_load(&fi_pwrite_zero_hits) == 1, "vacuous FI-8a: pwrite==0 not hit");
    CHECK(rc == -EIO && arena == NULL,
          "CE-14 REGRESSION: pwrite==0 returned rc=%d (expected -EIO)", rc);
    unlink(path);

    /* 8b: Symlink refusal on unlink_on_close=1 + O_TRUNC (must NOT clobber target!). */
    char target[512], linkpath[512];
    snprintf(target, sizeof(target), "%s/fi8_victim_target.bin", dir);
    snprintf(linkpath, sizeof(linkpath), "%s/fi8_symlink.bin", dir);
    unlink(linkpath);
    unlink(target);

    int tfd = open(target, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    CHECK(tfd >= 0, "create victim target failed");
    const char *guard = "KEEP_ME_SAFE";
    CHECK(write(tfd, guard, strlen(guard)) == (ssize_t)strlen(guard), "write guard failed");
    close(tfd);
    CHECK(symlink(target, linkpath) == 0, "symlink failed");

    io_engine_t *eng = NULL;
    int orc = io_engine_open(linkpath, 4, 65536, 16, 1, &eng);
    CHECK(orc == -ELOOP && eng == NULL,
          "CE-14 REGRESSION: io_engine_open followed symlink with O_TRUNC! rc=%d", orc);

    char buf[32] = {0};
    tfd = open(target, O_RDONLY);
    CHECK(tfd >= 0, "reopen victim failed");
    ssize_t n = read(tfd, buf, sizeof(buf) - 1);
    close(tfd);
    CHECK(n == (ssize_t)strlen(guard) && strcmp(buf, guard) == 0,
          "CE-14 REGRESSION: symlink target was modified: '%s'", buf);

    unlink(linkpath);
    unlink(target);
    printf("  [PASS] FI-8 (CE-14): pwrite==0 -> -EIO (0 spin) + O_NOFOLLOW rejected symlink (-ELOOP)\n");
}

/* FI-9 (CE-6 + CE-11): Invalid policy enum rejected safely (no SIGSEGV!),
 * duplicate observation preserves M2 context, and UINT32_MAX depth never wraps. */
static void test_fi9_ce6_ce11_predictor_hostile(const char *dir) {
    g_current_test = "FI-9_ce6_ce11_predictor";
    alarm(15);
    fi_reset_all();

    /* CE-6: invalid policy rejected cleanly in both predictor_create and tier_arena_create. */
    CHECK(predictor_create((pred_policy_t)99, 100, 4, 10) == NULL,
          "CE-6 REGRESSION: predictor_create accepted invalid policy=99!");
    CHECK(predictor_create((pred_policy_t)-1, 100, 4, 10) == NULL,
          "CE-6 REGRESSION: predictor_create accepted invalid policy=-1!");

    char path[512];
    snprintf(path, sizeof(path), "%s/fi9_badpol.bin", dir);
    tier_arena_config_t bad_cfg = {
        .backing_path = path,
        .num_pages = 16,
        .page_size = 65536,
        .dram_budget_pages = 8,
        .policy = (pred_policy_t)99,
        .max_prefetch_depth = 4,
        .io_queue_depth = 64,
        .unlink_on_close = 1,
    };
    tier_arena_t *bad_arena = NULL;
    CHECK(tier_arena_create(&bad_cfg, &bad_arena) == -EINVAL && bad_arena == NULL,
          "CE-6 REGRESSION: tier_arena_create accepted invalid policy=99!");

    /* CE-11a: duplicate observation (page_idx == prev1) preserves (prev2, prev1) M2 context. */
    predictor_t *p = predictor_create(PRED_POLICY_PREDICTIVE, 1000, 4, 12);
    CHECK(p != NULL, "predictor_create failed");
    uint64_t out[8];
    (void)predictor_observe_and_predict(p, 1, out, 4);
    (void)predictor_observe_and_predict(p, 5, out, 4);
    (void)predictor_observe_and_predict(p, 42, out, 4);
    (void)predictor_observe_and_predict(p, 9, out, 4);
    (void)predictor_observe_and_predict(p, 5, out, 4);
    (void)predictor_observe_and_predict(p, 77, out, 4);

    (void)predictor_observe_and_predict(p, 1, out, 4);
    size_t n1 = predictor_observe_and_predict(p, 5, out, 4);
    CHECK(n1 >= 1 && out[0] == 42, "fresh M2(1,5) expected 42, got n=%zu out[0]=%" PRIu64, n1, n1 ? out[0] : 0);
    size_t n2 = predictor_observe_and_predict(p, 5, out, 4);
    CHECK(n2 >= 1 && out[0] == 42,
          "CE-11 REGRESSION: duplicate obs(5) corrupted M2 context (got %" PRIu64 " instead of 42)",
          n2 ? out[0] : 0);
    predictor_destroy(p);

    /* CE-11b: predictor_feedback saturating depth with huge max_depth (no u32 wrap). */
    predictor_t *p3 = predictor_create(PRED_POLICY_PREDICTIVE, 100, UINT32_MAX, 10);
    CHECK(p3 != NULL, "predictor_create(UINT32_MAX) failed");
    uint32_t prev_d = 0;
    for (int i = 0; i < 64; i++) {
        predictor_feedback(p3, 1);
        predictor_stats_t ps;
        predictor_get_stats(p3, &ps);
        CHECK(ps.current_depth >= prev_d, "depth regressed under positive feedback");
        prev_d = ps.current_depth;
    }
    predictor_destroy(p3);
    printf("  [PASS] FI-9 (CE-6/CE-11): invalid policy rejected, dup-obs M2=42 preserved, depth monotonic\n");
}

/* FI-10: Multi-threaded combined fault-injection stress oracle (4 threads + live faults). */
typedef struct {
    tier_arena_t *arena;
    uint64_t *base;
    uint64_t num_pages;
    size_t wpp;
    int tid;
    int iters;
} fi_worker_arg_t;

static void *fi_worker(void *varg) {
    fi_worker_arg_t *arg = (fi_worker_arg_t *)varg;
    uint64_t rng = 0xabcde0000ULL + (uint64_t)arg->tid * 7919ULL;
    for (int it = 0; it < arg->iters; it++) {
        uint64_t pg_idx = splitmix64(&rng) % arg->num_pages;
        uint64_t *pg = arg->base + pg_idx * arg->wpp;
        size_t slot = (size_t)arg->tid * 16;
        uint64_t cur = __atomic_load_n(&pg[slot], __ATOMIC_RELAXED);
        uint64_t next = cur + 1;
        __atomic_store_n(&pg[slot], next, __ATOMIC_RELAXED);
        __atomic_store_n(&pg[arg->wpp - 1 - (size_t)arg->tid], next, __ATOMIC_RELAXED);
        if ((it % 100) == 50) {
            tier_arena_stats_t snap;
            tier_arena_get_stats(arg->arena, &snap);
        }
    }
    return NULL;
}

static void test_fi10_multithread_combined_fi_stress(const char *dir) {
    g_current_test = "FI-10_mt_combined_stress";
    alarm(25);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi10_mt.bin", dir);
    const uint64_t num_pages = 96;
    const size_t page_size = 65536;
    const uint64_t budget = 20;
    const int n_threads = 4;
    const int iters = 600;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 8,
        .io_queue_depth = 64,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "fi10 arena create failed");

    atomic_store(&fi_copy_check_dontwake, 1);
    atomic_store(&fi_copy_partial_left, 8);
    atomic_store(&fi_wp_eagain_left, 6);
    atomic_store(&fi_madvise_enomem_left, 3);
    atomic_store(&fi_uring_ebusy_left, 4);
    atomic_store(&fi_poll_enomem_left, 2);
    atomic_store(&fi_write_eintr_left, 2);

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);

    pthread_t th[4];
    fi_worker_arg_t args[4];
    for (int t = 0; t < n_threads; t++) {
        args[t] = (fi_worker_arg_t){
            .arena = arena, .base = base, .num_pages = num_pages,
            .wpp = wpp, .tid = t, .iters = iters,
        };
        CHECK(pthread_create(&th[t], NULL, fi_worker, &args[t]) == 0, "pthread_create failed");
    }
    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);

    CHECK(tier_arena_evict_all(arena) == 0, "fi10 final evict_all failed");

    for (int t = 0; t < n_threads; t++) {
        uint64_t sum_h = 0, sum_t = 0;
        for (uint64_t p = 0; p < num_pages; p++) {
            uint64_t *pg = base + p * wpp;
            uint64_t vh = pg[(size_t)t * 16];
            uint64_t vt = pg[wpp - 1 - (size_t)t];
            CHECK(vh == vt, "fi10 torn page tid=%d pg=%" PRIu64, t, p);
            sum_h += vh;
            sum_t += vt;
        }
        CHECK(sum_h == (uint64_t)iters && sum_t == (uint64_t)iters,
              "fi10 LOST WRITE tid=%d: expected=%d got=%" PRIu64, t, iters, sum_h);
    }

    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.peak_resident_pages <= budget,
          "fi10 budget breach: peak=%" PRIu64 " > budget=%" PRIu64, st.peak_resident_pages, budget);
    CHECK(atomic_load(&fi_copy_missing_dontwake) == 0, "fi10 missing DONTWAKE");
    CHECK(atomic_load(&fi_copy_partial_hits) > 0 &&
          atomic_load(&fi_madvise_enomem_hits) > 0 &&
          atomic_load(&fi_uring_ebusy_hits) > 0,
          "vacuous FI-10: copy=%d madvise=%d ebusy=%d",
          atomic_load(&fi_copy_partial_hits),
          atomic_load(&fi_madvise_enomem_hits),
          atomic_load(&fi_uring_ebusy_hits));

    tier_arena_destroy(arena);
    printf("  [PASS] FI-10: 4T combined FI stress -> ZERO lost writes, ZERO torn pages, peak=%" PRIu64 "/%" PRIu64 "\n",
           st.peak_resident_pages, budget);
}

/* ---------------- Wave 2 Bidirectional UFFDIO_MOVE + VAES + L1.5 + K=4 FI Gates ---------------- */

/* Fill all 16 4 KiB subpages of a 64 KiB folio with unique deterministic words (plus ~2x
 * compressible body when compressible != 0 so LZ4 genuinely uses ~26-32 KiB per page). */
static void fill_folio_16sp(uint64_t *pg, size_t wpp, uint64_t p, uint64_t salt, int compressible) {
    uint64_t base_v = (p * 0x9e3779b97f4a7c15ULL) ^ salt;
    if (compressible) {
        /* Per-subpage 128-byte PRNG pattern repeated 4x per 512 B (passes LZ4 accel=8 prefilter
         * while compressing to ~18-24 KiB/folio so L1.5 genuinely fills and spills!). */
        uint64_t rng = base_v | 1ULL;
        for (size_t blk = 0; blk < wpp; blk += 64) {
            uint64_t pat[16];
            for (size_t j = 0; j < 16; j++) pat[j] = splitmix64(&rng);
            for (size_t r = 0; r < 4; r++) {
                memcpy(&pg[blk + r * 16], pat, sizeof(pat));
            }
        }
    }
    for (size_t sp = 0; sp < 16; sp++) {
        size_t off = sp * (4096 / sizeof(uint64_t));
        uint64_t sv = base_v ^ ((uint64_t)(sp + 1) * 0xBF58476D1CE4E5B9ULL);
        pg[off] = sv;
        pg[off + 511] = ~sv;
    }
}

static void verify_folio_16sp(const uint64_t *pg, size_t wpp, uint64_t p, uint64_t salt, const char *ctx) {
    (void)wpp;
    uint64_t base_v = (p * 0x9e3779b97f4a7c15ULL) ^ salt;
    for (size_t sp = 0; sp < 16; sp++) {
        size_t off = sp * (4096 / sizeof(uint64_t));
        uint64_t sv = base_v ^ ((uint64_t)(sp + 1) * 0xBF58476D1CE4E5B9ULL);
        CHECK(pg[off] == sv && pg[off + 511] == ~sv,
              "%s: torn/lost 4K subpage %zu on page %" PRIu64 " (got %" PRIx64 "/%" PRIx64 " exp %" PRIx64 ")",
              ctx, sp, p, pg[off], pg[off + 511], sv);
    }
}

/* FI-11 (Wave 2A + B2 + B3):
 *  Phase 1: Forward single-fault partial-4K UFFDIO_MOVE + mid-ENOMEM rollback.
 *  Phase 2: Reverse single-fault partial UFFDIO_MOVE (incl. coalesced) + mid-ENOMEM rollback.
 *  Phase 3 (B2): Reverse DOUBLE-FAULT rb_failed == 1 (12K/80K split + 4K rollback fail!) on
 *                dirty & L1.5-promoted victims -> stitch_split_folio + 0 livelock + 100% 16-subpage integrity.
 *  Phase 4 (B3): Forward DOUBLE-FAULT rb_failed == 1 on FL_RESCUE_SLOT | FL_KNOWN_DIRTY pages
 *                (triggered via stale-restoring write CQE -EIO) -> stitch + persist + 100% integrity. */
static void test_fi11_w2_move_partial_and_mid_enomem_rollback(const char *dir) {
    g_current_test = "FI-11_w2_move_partial_b2_b3";
    alarm(30);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi11_w2_move.bin", dir);
    const uint64_t num_pages = 96;
    const size_t page_size = 65536;
    const uint64_t budget = 32;
    const size_t wpp = page_size / sizeof(uint64_t);

    /* Phases 1 & 2: Single-fault forward & reverse partial-MOVE rollback. */
    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "fi11 MOVE arena create failed");

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base + num_pages * page_size);
    atomic_store(&fi_move_check_dontwake, 1);
    atomic_store(&fi_move_partial_left, 8);
    atomic_store(&fi_move_mid_dir, 1); /* Phase 1: forward */
    atomic_store(&fi_move_mid_enomem_left, 2);

    for (uint64_t p = 0; p < budget; p++) {
        fill_folio_16sp(base + p * wpp, wpp, p, 0xF111ULL, 0);
    }
    CHECK(atomic_load(&fi_move_mid_enomem_hits) == 2,
          "vacuous FI-11 phase 1: expected 2 forward mid-ENOMEM hits, got %d",
          atomic_load(&fi_move_mid_enomem_hits));

    atomic_store(&fi_move_mid_dir, 2); /* Phase 2: reverse */
    atomic_store(&fi_move_mid_enomem_left, 2);
    for (uint64_t p = budget; p < num_pages; p++) {
        fill_folio_16sp(base + p * wpp, wpp, p, 0xF111ULL, 0);
    }
    CHECK(tier_arena_evict_all(arena) == 0, "fi11 phase 1/2 evict_all failed");
    for (uint64_t p = 0; p < num_pages; p++) {
        verify_folio_16sp(base + p * wpp, wpp, p, 0xF111ULL, "FI-11 ph1/2");
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.active_engine == TIER_ENGINE_MOVE, "expected MOVE engine");
    CHECK(st.peak_resident_pages <= budget, "fi11 budget breach");
    CHECK(atomic_load(&fi_move_partial_hits) == 8, "vacuous FI-11 partial_hits=%d", atomic_load(&fi_move_partial_hits));
    CHECK(atomic_load(&fi_move_mid_enomem_hits) == 4, "vacuous FI-11 mid_hits=%d", atomic_load(&fi_move_mid_enomem_hits));
    CHECK(atomic_load(&fi_move_missing_dontwake) == 0, "fi11 missing DONTWAKE");
    tier_arena_destroy(arena);

    /* Phase 3 (B2): Reverse DOUBLE-FAULT rb_failed == 1 on dirty + L1.5-promoted victims! */
    fi_reset_all();
    char path_b2[512];
    snprintf(path_b2, sizeof(path_b2), "%s/fi11_b2_rev_rbfail.bin", dir);
    unlink(path_b2);
    const uint64_t b2_pages = 64, b2_budget = 24;
    tier_arena_config_t cfg_b2 = {
        .backing_path = path_b2,
        .num_pages = b2_pages,
        .page_size = page_size,
        .dram_budget_pages = b2_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 50,
    };
    tier_arena_t *a_b2 = NULL;
    CHECK(tier_arena_create(&cfg_b2, &a_b2) == 0 && a_b2 != NULL, "fi11 B2 create failed");
    uint64_t *base_b2 = (uint64_t *)tier_arena_base(a_b2);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_b2);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_b2 + b2_pages * page_size);
    atomic_store(&fi_move_check_dontwake, 1);

    /* Populate dirty compressible pages (absorbing evicted pages into L1.5 as dirty). */
    for (uint64_t p = 0; p < 36; p++) {
        fill_folio_16sp(base_b2 + p * wpp, wpp, p, 0xB2B2ULL, 1);
    }
    /* Promote dirty L1.5 pages back to L1, then arm 4x reverse double-fault rb_failed == 1! */
    for (uint64_t p = 0; p < 16; p++) {
        verify_folio_16sp(base_b2 + p * wpp, wpp, p, 0xB2B2ULL, "FI-11 B2 pre-promote");
    }
    atomic_store(&fi_move_mid_dir, 2);
    atomic_store(&fi_move_mid_enomem_left, 4);
    atomic_store(&fi_move_rb_fail_left, 4);
    for (uint64_t p = 36; p < b2_pages; p++) {
        fill_folio_16sp(base_b2 + p * wpp, wpp, p, 0xB2B2ULL, 1);
    }
    CHECK(tier_arena_evict_all(a_b2) == 0, "B2 REGRESSION: evict_all failed after reverse rb_failed!");
    CHECK(atomic_load(&fi_move_rb_fail_hits) == 4,
          "vacuous FI-11 B2: expected 4 reverse rb_failed hits, got %d",
          atomic_load(&fi_move_rb_fail_hits));
    CHECK(atomic_load(&fi_move_missing_dontwake) == 0, "fi11 B2 missing DONTWAKE");
    tier_arena_stats_t st_b2;
    tier_arena_get_stats(a_b2, &st_b2);
    CHECK(st_b2.l15_puts > 0 && st_b2.l15_hits > 0,
          "vacuous FI-11 B2: expected l15_puts>0 && l15_hits>0 (puts=%" PRIu64 " hits=%" PRIu64 " bypass=%" PRIu64 ")",
          st_b2.l15_puts, st_b2.l15_hits, st_b2.l15_bypasses);
    CHECK(tier_arena_destroy_checked(a_b2) == 0, "fi11 B2 destroy_checked failed");

    /* Reopen in independent COPY engine and verify all 16 4K subpages of all 64 pages! */
    tier_arena_config_t cfg_chk = cfg_b2;
    cfg_chk.engine_mode = TIER_ENGINE_COPY;
    cfg_chk.l15_budget_pct = 0;
    tier_arena_t *a_chk = NULL;
    CHECK(tier_arena_create(&cfg_chk, &a_chk) == 0 && a_chk != NULL, "fi11 B2 reopen failed");
    uint64_t *base_chk = (uint64_t *)tier_arena_base(a_chk);
    for (uint64_t p = 0; p < b2_pages; p++) {
        verify_folio_16sp(base_chk + p * wpp, wpp, p, 0xB2B2ULL, "FI-11 B2 COPY reopen");
    }
    tier_arena_destroy(a_chk);
    unlink(path_b2);

    /* Phase 4 (B3): Forward DOUBLE-FAULT rb_failed == 1 on FL_RESCUE_SLOT | FL_KNOWN_DIRTY! */
    fi_reset_all();
    char path_b3[512];
    snprintf(path_b3, sizeof(path_b3), "%s/fi11_b3_rescue_rbfail.bin", dir);
    unlink(path_b3);
    const uint64_t b3_pages = 48, b3_budget = 16;
    tier_arena_config_t cfg_b3 = {
        .backing_path = path_b3,
        .num_pages = b3_pages,
        .page_size = page_size,
        .dram_budget_pages = b3_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 0,
    };
    tier_arena_t *a_b3 = NULL;
    CHECK(tier_arena_create(&cfg_b3, &a_b3) == 0 && a_b3 != NULL, "fi11 B3 create failed");
    uint64_t *base_b3 = (uint64_t *)tier_arena_base(a_b3);
    fi_wcqe_open_shadow(path_b3, page_size);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_b3);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_b3 + b3_pages * page_size);
    atomic_store(&fi_move_check_dontwake, 1);

    /* Fill budget with dirty pages, then arm stale-restoring write CQE -EIO -> FL_RESCUE_SLOT
     * -> surgical forward install rb_failed == 1 on those EXACT rescued dirty pages! */
    for (uint64_t p = 0; p < b3_budget; p++) {
        fill_folio_16sp(base_b3 + p * wpp, wpp, p, 0xB3B3ULL, 0);
    }
    atomic_store(&fi_wcqe_arm_fwd_base, (uint64_t)(uintptr_t)base_b3);
    atomic_store(&fi_wcqe_arm_fwd_rb_fail, 1);
    atomic_store(&fi_wcqe_arm_fwd_count, 2);
    atomic_store(&fi_wcqe_eio_left, 2);

    for (uint64_t p = b3_budget; p < b3_pages; p++) {
        fill_folio_16sp(base_b3 + p * wpp, wpp, p, 0xB3B3ULL, 0);
    }
    CHECK(tier_arena_evict_all(a_b3) == 0, "B3 REGRESSION: evict_all failed after rescue rb_failed!");
    CHECK(atomic_load(&fi_wcqe_eio_hits) == 2,
          "vacuous FI-11 B3: expected 2 write-CQE -EIO hits, got %d", atomic_load(&fi_wcqe_eio_hits));
    CHECK(atomic_load(&fi_move_rb_fail_hits) == 2,
          "vacuous FI-11 B3: expected 2 forward rescue rb_failed hits, got %d",
          atomic_load(&fi_move_rb_fail_hits));
    CHECK(atomic_load(&fi_move_missing_dontwake) == 0, "fi11 B3 missing DONTWAKE");
    fi_wcqe_close_shadow();
    CHECK(tier_arena_destroy_checked(a_b3) == 0, "fi11 B3 destroy_checked failed");

    tier_arena_config_t cfg_b3_chk = cfg_b3;
    cfg_b3_chk.engine_mode = TIER_ENGINE_COPY;
    tier_arena_t *a_b3_chk = NULL;
    CHECK(tier_arena_create(&cfg_b3_chk, &a_b3_chk) == 0 && a_b3_chk != NULL, "fi11 B3 reopen failed");
    uint64_t *base_b3_chk = (uint64_t *)tier_arena_base(a_b3_chk);
    for (uint64_t p = 0; p < b3_pages; p++) {
        verify_folio_16sp(base_b3_chk + p * wpp, wpp, p, 0xB3B3ULL, "FI-11 B3 COPY reopen");
    }
    tier_arena_destroy(a_b3_chk);
    unlink(path_b3);

    /* Phase 5 (Fable F1 + DS-Arena Major 2):
     *  5a: Injected reverse UFFDIO_MOVE -ENOENT x4 -> verifies ALLOW_SRC_HOLES retry path.
     *  5b: Live real-kernel MOVE whole-folio (4x) & partial-4K (4x2) MADV_DONTNEED hole-punch
     *      eviction under pressure + evict_all + destroy_checked -> COPY reopen verifies all
     *      non-punched dirty sibling 4K subpages preserved 100% & 0 livelock!
     *  5c: Live real-kernel COPY partial-4K MADV_DONTNEED hole fault -> read/write 0 livelock! */
    fi_reset_all();
    char path_f1[512];
    snprintf(path_f1, sizeof(path_f1), "%s/fi11_f1_holes.bin", dir);
    unlink(path_f1);
    const uint64_t f1_pages = 48, f1_budget = 16;
    tier_arena_config_t cfg_f1 = {
        .backing_path = path_f1,
        .num_pages = f1_pages,
        .page_size = page_size,
        .dram_budget_pages = f1_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 0,
    };
    tier_arena_t *a_f1 = NULL;
    CHECK(tier_arena_create(&cfg_f1, &a_f1) == 0 && a_f1 != NULL, "fi11 F1 create failed");
    uint64_t *base_f1 = (uint64_t *)tier_arena_base(a_f1);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_f1);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_f1 + f1_pages * page_size);
    atomic_store(&fi_move_check_dontwake, 1);

    /* 5a: Injected reverse -ENOENT x4 on healthy dirty pages before live holes. */
    atomic_store(&fi_move_rev_enoent_left, 4);
    for (uint64_t p = 0; p < 24; p++) {
        fill_folio_16sp(base_f1 + p * wpp, wpp, p, 0xF15AULL, 0);
    }
    CHECK(tier_arena_evict_all(a_f1) == 0, "F1 REGRESSION (5a): evict_all failed after injected -ENOENT!");
    CHECK(atomic_load(&fi_move_rev_enoent_hits) == 4 &&
          atomic_load(&fi_move_allow_src_holes_hits) >= 4,
          "vacuous FI-11 5a: enoent=%d allow_holes=%d",
          atomic_load(&fi_move_rev_enoent_hits), atomic_load(&fi_move_allow_src_holes_hits));
    for (uint64_t p = 0; p < 24; p++) {
        verify_folio_16sp(base_f1 + p * wpp, wpp, p, 0xF15AULL, "FI-11 5a injected -ENOENT");
    }
    CHECK(tier_arena_evict_all(a_f1) == 0, "fi11 5a clean evict_all failed");

    /* 5b: Live real-kernel MOVE whole-folio & partial-4K MADV_DONTNEED hole-punch eviction! */
    atomic_store(&fi_move_allow_src_holes_hits, 0);
    for (uint64_t p = 0; p < f1_budget; p++) {
        fill_folio_16sp(base_f1 + p * wpp, wpp, p, 0xF15BULL, 0);
    }
    /* Punch 4 whole folios (0..3) and 4 partial-4K folios (4..7, subpages 2 and 12). */
    for (uint64_t p = 0; p < 4; p++) {
        CHECK(__real_madvise(base_f1 + p * wpp, page_size, MADV_DONTNEED) == 0,
              "fi11 5b whole hole punch failed");
    }
    for (uint64_t p = 4; p < 8; p++) {
        uint8_t *pgb = (uint8_t *)(base_f1 + p * wpp);
        CHECK(__real_madvise(pgb + 2u * 4096u, 4096u, MADV_DONTNEED) == 0, "fi11 5b 4K hole A failed");
        CHECK(__real_madvise(pgb + 12u * 4096u, 4096u, MADV_DONTNEED) == 0, "fi11 5b 4K hole B failed");
    }
    /* Fault & dirty pages 16..47 to force eviction of hole-punched resident pages 0..7! */
    for (uint64_t p = f1_budget; p < f1_pages; p++) {
        fill_folio_16sp(base_f1 + p * wpp, wpp, p, 0xF15BULL, 0);
    }
    CHECK(tier_arena_evict_all(a_f1) == 0, "F1 REGRESSION (5b): evict_all failed on live hole-punched MOVE folios!");
    CHECK(atomic_load(&fi_move_allow_src_holes_hits) >= 4,
          "vacuous FI-11 5b: expected >=4 real ALLOW_SRC_HOLES moves, got %d",
          atomic_load(&fi_move_allow_src_holes_hits));
    CHECK(atomic_load(&fi_move_missing_dontwake) == 0, "fi11 5b missing DONTWAKE");
    CHECK(tier_arena_destroy_checked(a_f1) == 0, "fi11 5b destroy_checked failed");

    /* Reopen in COPY mode: verify 5b sibling survival + run 5c COPY partial-4K hole test! */
    tier_arena_config_t cfg_f1_chk = cfg_f1;
    cfg_f1_chk.engine_mode = TIER_ENGINE_COPY;
    tier_arena_t *a_f1_chk = NULL;
    CHECK(tier_arena_create(&cfg_f1_chk, &a_f1_chk) == 0 && a_f1_chk != NULL, "fi11 F1 COPY reopen failed");
    uint64_t *base_f1_chk = (uint64_t *)tier_arena_base(a_f1_chk);
    for (uint64_t p = 4; p < 8; p++) {
        const uint64_t *pg = base_f1_chk + p * wpp;
        uint64_t base_v = (p * 0x9e3779b97f4a7c15ULL) ^ 0xF15BULL;
        for (size_t sp = 0; sp < 16; sp++) {
            size_t off = sp * (4096 / sizeof(uint64_t));
            if (sp == 2 || sp == 12) {
                CHECK(pg[off] == 0 && pg[off + 511] == 0,
                      "F1 5b punched 4K sp=%zu on pg=%" PRIu64 " not zeroed!", sp, p);
            } else {
                uint64_t sv = base_v ^ ((uint64_t)(sp + 1) * 0xBF58476D1CE4E5B9ULL);
                CHECK(pg[off] == sv && pg[off + 511] == ~sv,
                      "F1 REGRESSION (5b): sibling 4K sp=%zu lost on pg=%" PRIu64, sp, p);
            }
        }
    }
    for (uint64_t p = 8; p < f1_pages; p++) {
        verify_folio_16sp(base_f1_chk + p * wpp, wpp, p, 0xF15BULL, "FI-11 5b COPY reopen");
    }

    /* 5c (DS-Arena Major 2): COPY mode partial-4K MADV_DONTNEED hole fault (clean + dirty)! */
    CHECK(tier_arena_evict_all(a_f1_chk) == 0, "fi11 5c pre-evict failed");
    /* Make page 10 clean-resident (read) and page 11 dirty-resident (write). */
    verify_folio_16sp(base_f1_chk + 10 * wpp, wpp, 10, 0xF15BULL, "FI-11 5c clean read");
    fill_folio_16sp(base_f1_chk + 11 * wpp, wpp, 11, 0xF15CULL, 0);
    CHECK(__real_madvise((uint8_t *)(base_f1_chk + 10 * wpp) + 5u * 4096u, 4096u, MADV_DONTNEED) == 0,
          "fi11 5c clean 4K hole punch failed");
    CHECK(__real_madvise((uint8_t *)(base_f1_chk + 11 * wpp) + 5u * 4096u, 4096u, MADV_DONTNEED) == 0,
          "fi11 5c dirty 4K hole punch failed");
    /* Read then write punched 4K subpage 5 on BOTH clean & dirty COPY folios (must NOT livelock!). */
    size_t sp5 = 5u * (4096u / sizeof(uint64_t));
    CHECK(base_f1_chk[10 * wpp + sp5] == 0, "DS-Maj2 clean punched 4K not zero");
    CHECK(base_f1_chk[11 * wpp + sp5] == 0, "DS-Maj2 dirty punched 4K not zero");
    base_f1_chk[10 * wpp + sp5] = 0xC09110ULL;
    base_f1_chk[11 * wpp + sp5] = 0xC09111ULL;
    CHECK(tier_arena_evict_all(a_f1_chk) == 0, "DS-Maj2 COPY evict_all after partial hole failed");
    CHECK(base_f1_chk[10 * wpp + sp5] == 0xC09110ULL && base_f1_chk[11 * wpp + sp5] == 0xC09111ULL,
          "DS-Maj2 COPY punched-hole write lost!");
    /* Verify sibling 4K subpage 0 on page 11 survived untouched! */
    uint64_t sv11_0 = ((11ULL * 0x9e3779b97f4a7c15ULL) ^ 0xF15CULL) ^ (1ULL * 0xBF58476D1CE4E5B9ULL);
    CHECK(base_f1_chk[11 * wpp] == sv11_0, "DS-Maj2 COPY dirty sibling lost!");
    tier_arena_destroy(a_f1_chk);
    unlink(path_f1);

    printf("  [PASS] FI-11 (W2A/B2/B3/F1/DS-Maj2): single-rb x4 + B2 x4 + B3 x2 + F1 -ENOENT/holes + COPY 4K hole OK\n");
}

/* FI-12 (Wave 2A + M8 + M2):
 *  - Transient fwd UFFDIO_MOVE -EBUSY x4 + real fwd -EEXIST x2
 *  - M8: 150x real kernel REVERSE UFFDIO_MOVE -EEXIST (> pool_size=128) -> 0 slot leaks/exhaustion
 *  - M2: Persistent pinned-victim reverse -EBUSY -> WP+copy fallback evicts & persists dirty page! */
static void test_fi12_w2_move_ebusy_and_eexist(const char *dir) {
    g_current_test = "FI-12_w2_move_ebusy_m8_m2";
    alarm(25);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi12_w2_ebusy.bin", dir);
    const uint64_t num_pages = 256;
    const size_t page_size = 65536;
    const uint64_t budget = 16;
    const uint64_t seed = 0xF112FACEULL;
    const size_t wpp = page_size / sizeof(uint64_t);

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64, /* pool_size = 128 */
        .init_pattern_seed = seed,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "fi12 MOVE arena create failed");

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base + num_pages * page_size);
    atomic_store(&fi_move_check_dontwake, 1);
    atomic_store(&fi_move_ebusy_left, 4);
    atomic_store(&fi_move_eexist_left, 2);
    atomic_store(&fi_move_rev_eexist_left, 150); /* M8: > pool_size (128)! */

    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(pg[0] == tag && pg[wpp - 1] == ~tag, "fi12 read mismatch on page %" PRIu64, p);
        pg[0] = tag ^ 0x12345678ULL;
    }
    CHECK(tier_arena_evict_all(arena) == 0, "fi12 evict_all failed after M8 reverse -EEXIST x150");
    CHECK(atomic_load(&fi_move_ebusy_hits) == 4, "vacuous FI-12: ebusy_hits=%d",
          atomic_load(&fi_move_ebusy_hits));
    CHECK(atomic_load(&fi_move_eexist_hits) == 2, "vacuous FI-12: fwd eexist_hits=%d",
          atomic_load(&fi_move_eexist_hits));
    CHECK(atomic_load(&fi_move_rev_eexist_hits) == 150,
          "vacuous FI-12 (M8): expected 150 reverse -EEXIST hits (> pool_size=128), got %d",
          atomic_load(&fi_move_rev_eexist_hits));

    /* M2 + Fable F2: Persistent reverse -EBUSY pinned to BOTH:
     *  - dirty victim page 3 WITH real 4 KiB MADV_DONTNEED holes (subpages 2 & 11) -> proves
     *    evict_victim_wp_copy_fallback uses snapshot_arena_folio_safe() with 0 self-fault deadlock
     *    and preserves all 14 non-punched dirty sibling 4K subpages!
     *  - whole-folio hole-punched page 4 -> proves unconditional range_any_resident==0 detach! */
    const uint64_t pinned_pg = 3;
    const uint64_t pinned_whole_pg = 4;
    for (uint64_t p = 0; p < 24; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(pg[0] == (tag ^ 0x12345678ULL) && pg[wpp - 1] == ~tag,
              "fi12 post-M8 mismatch on page %" PRIu64, p);
    }
    atomic_store(&fi_move_pin_ebusy_addr, (uint64_t)(uintptr_t)(base + pinned_pg * wpp));
    atomic_store(&fi_move_pin_ebusy_addr2, (uint64_t)(uintptr_t)(base + pinned_whole_pg * wpp));
    fill_folio_16sp(base + pinned_pg * wpp, wpp, pinned_pg, 0xE8051ULL, 0);
    fill_folio_16sp(base + pinned_whole_pg * wpp, wpp, pinned_whole_pg, 0xE8052ULL, 0);
    /* Punch partial 4K holes (sp 2 & 11) on page 3 and a whole-folio hole on page 4! */
    CHECK(__real_madvise((uint8_t *)(base + pinned_pg * wpp) + 2u * 4096u, 4096u, MADV_DONTNEED) == 0,
          "fi12 F2 partial hole A failed");
    CHECK(__real_madvise((uint8_t *)(base + pinned_pg * wpp) + 11u * 4096u, 4096u, MADV_DONTNEED) == 0,
          "fi12 F2 partial hole B failed");
    CHECK(__real_madvise(base + pinned_whole_pg * wpp, page_size, MADV_DONTNEED) == 0,
          "fi12 F2 whole hole failed");

    CHECK(tier_arena_evict_all(arena) == 0,
          "M2/F2 REGRESSION: evict_all failed with persistent -EBUSY on hole-punched folios!");
    int pin_hits = atomic_load(&fi_move_pin_ebusy_hits);
    CHECK(pin_hits >= 2, "vacuous FI-12 (M2/F2): pinned reverse -EBUSY hits=%d (expected >=2)", pin_hits);
    atomic_store(&fi_move_pin_ebusy_addr, 0);
    atomic_store(&fi_move_pin_ebusy_addr2, 0);

    /* Reload page 3 from NVMe: punched subpages 2 & 11 zeroed, ALL 14 dirty siblings preserved! */
    {
        const uint64_t *pg3 = base + pinned_pg * wpp;
        uint64_t base_v = (pinned_pg * 0x9e3779b97f4a7c15ULL) ^ 0xE8051ULL;
        for (size_t sp = 0; sp < 16; sp++) {
            size_t off = sp * (4096 / sizeof(uint64_t));
            if (sp == 2 || sp == 11) {
                CHECK(pg3[off] == 0 && pg3[off + 511] == 0,
                      "F2 punched 4K sp=%zu on page 3 not zero!", sp);
            } else {
                uint64_t sv = base_v ^ ((uint64_t)(sp + 1) * 0xBF58476D1CE4E5B9ULL);
                CHECK(pg3[off] == sv && pg3[off + 511] == ~sv,
                      "F2 REGRESSION: dirty sibling sp=%zu lost under -EBUSY + 4K hole!", sp);
            }
        }
    }
    for (uint64_t p = 24; p < num_pages; p++) {
        uint64_t *pg = base + p * wpp;
        uint64_t tag = (p ^ seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(pg[0] == (tag ^ 0x12345678ULL) && pg[wpp - 1] == ~tag,
              "fi12 post-evict mismatch on page %" PRIu64, p);
    }

    CHECK(atomic_load(&fi_move_missing_dontwake) == 0, "fi12 missing DONTWAKE");
    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.peak_resident_pages <= budget, "fi12 budget breach");
    tier_arena_destroy(arena);
    printf("  [PASS] FI-12 (W2A/M8/M2/F2): rev -EEXIST x150 (>pool) + persistent -EBUSY on 4K-hole & whole-hole folios (hits=%d)\n",
           pin_hits);
}

/* Worker for FI-13 M1 multi-threaded heavy L1.5 spill stress: updates per-thread counters
 * while keeping every 64 KiB page ~2x-compressible so L1.5 fills & spills continuously! */
typedef struct {
    tier_arena_t *arena;
    uint64_t *base;
    uint64_t num_pages;
    size_t wpp;
    int tid;
    int iters;
} fi13_m1_arg_t;

static void *fi13_m1_worker(void *varg) {
    fi13_m1_arg_t *arg = (fi13_m1_arg_t *)varg;
    uint64_t rng = 0x13130000ULL + (uint64_t)arg->tid * 65537ULL;
    for (int it = 0; it < arg->iters; it++) {
        uint64_t p = splitmix64(&rng) % arg->num_pages;
        uint64_t *pg = arg->base + p * arg->wpp;
        size_t slot = (size_t)arg->tid * 8;
        uint64_t cur = __atomic_load_n(&pg[slot], __ATOMIC_RELAXED);
        uint64_t nxt = cur + 1;
        __atomic_store_n(&pg[slot], nxt, __ATOMIC_RELAXED);
        __atomic_store_n(&pg[arg->wpp - 1 - (size_t)arg->tid], nxt, __ATOMIC_RELAXED);
    }
    return NULL;
}

/* FI-13 (Wave 2D + #50 + M1 + CE-2):
 *  - Uses real 2x-compressible varied-entropy pages (~28 KiB compressed, NEVER constant memset)
 *    exceeding L1 + L1.5 capacity under 4-thread demand-fault pressure, forcing heavy real L1.5
 *    spills (M1 re-entrancy stress with -DMEMTIER_DEBUG_INVARIANTS), plus #50 dirty-promote
 *    carryover and persistent COPY reopen verification! */
static void test_fi13_w2_l15_dirty_promote_and_persist(const char *dir) {
    g_current_test = "FI-13_w2_l15_m1_spill_persist";
    alarm(30);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi13_w2_l15.bin", dir);
    unlink(path);

    const uint64_t num_pages = 128; /* 8 MiB working set >> 1.5 MiB total DRAM -> heavy real L1.5 spills! */
    const size_t page_size = 65536;
    const uint64_t budget = 24;     /* L1=12 (768 KiB) + L1.5=768 KiB (~24 compressed pages max) */
    const size_t wpp = page_size / sizeof(uint64_t);

    tier_arena_config_t cfg1 = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0, /* Persistent CE-2 test! */
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 50,
    };
    tier_arena_t *a1 = NULL;
    CHECK(tier_arena_create(&cfg1, &a1) == 0 && a1 != NULL, "fi13 a1 create failed");

    uint64_t *base1 = (uint64_t *)tier_arena_base(a1);

    /* Initialize all 128 pages with ~2x-compressible varied-entropy content + zeroed per-thread counters. */
    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t *pg = base1 + p * wpp;
        fill_folio_16sp(pg, wpp, p, 0x1313CAFEULL, 1);
        for (int t = 0; t < 4; t++) {
            pg[(size_t)t * 8] = 0;
            pg[wpp - 1 - (size_t)t] = 0;
        }
    }

    /* Read-only sweep: promotes dirty pages from L1.5 -> L1 WITHOUT writing (#50 carryover). */
    for (uint64_t p = 0; p < num_pages; p++) {
        uint64_t *pg = base1 + p * wpp;
        uint64_t exp = ((p * 0x9e3779b97f4a7c15ULL) ^ 0x1313CAFEULL) ^ (2ULL * 0xBF58476D1CE4E5B9ULL);
        CHECK(pg[512] == exp, "fi13 #50 promote mismatch on page %" PRIu64, p);
    }

    /* M1 Stress: 4 threads concurrently faulting & mutating across all 128 pages while L1.5 spills! */
    const int n_threads = 4;
    const int iters = 800;
    pthread_t th[4];
    fi13_m1_arg_t args[4];
    for (int t = 0; t < n_threads; t++) {
        args[t] = (fi13_m1_arg_t){
            .arena = a1, .base = base1, .num_pages = num_pages,
            .wpp = wpp, .tid = t, .iters = iters,
        };
        CHECK(pthread_create(&th[t], NULL, fi13_m1_worker, &args[t]) == 0, "fi13 pthread_create failed");
    }
    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);

    tier_arena_stats_t st;
    tier_arena_get_stats(a1, &st);
    CHECK(st.l15_puts > 200 && st.l15_hits > 50 && st.ssd_writes > 50,
          "vacuous FI-13 (M1): expected heavy L1.5 spills (puts=%" PRIu64 " hits=%" PRIu64 " ssd_wr=%" PRIu64 ")",
          st.l15_puts, st.l15_hits, st.ssd_writes);
    CHECK(st.peak_resident_pages * page_size + st.l15_dram_bytes <= budget * page_size,
          "W2D BUDGET BREACH: L1=%" PRIu64 " + L1.5=%" PRIu64 " > budget=%" PRIu64,
          st.peak_resident_pages * page_size, st.l15_dram_bytes, budget * page_size);

    /* Persistent destroy WITHOUT evict_all: MUST flush BOTH L1 dirty AND L1.5 dirty to NVMe! */
    CHECK(tier_arena_destroy_checked(a1) == 0, "fi13 destroy_checked failed");

    /* Reopen in independent COPY engine and verify ALL 4 threads' write sums + 0 torn pages! */
    tier_arena_config_t cfg2 = cfg1;
    cfg2.engine_mode = TIER_ENGINE_COPY;
    cfg2.l15_budget_pct = 0;
    tier_arena_t *a2 = NULL;
    CHECK(tier_arena_create(&cfg2, &a2) == 0 && a2 != NULL, "fi13 reopen failed");

    uint64_t *base2 = (uint64_t *)tier_arena_base(a2);
    for (int t = 0; t < n_threads; t++) {
        uint64_t sum = 0;
        for (uint64_t p = 0; p < num_pages; p++) {
            uint64_t *pg = base2 + p * wpp;
            uint64_t vh = pg[(size_t)t * 8];
            uint64_t vt = pg[wpp - 1 - (size_t)t];
            CHECK(vh == vt, "FI-13 M1 torn page tid=%d pg=%" PRIu64, t, p);
            sum += vh;
        }
        CHECK(sum == (uint64_t)iters,
              "FI-13 REGRESSION (M1/#50/CE-2): LOST WRITES tid=%d expected=%d got=%" PRIu64,
              t, iters, sum);
    }
    tier_arena_destroy(a2);
    unlink(path);
    printf("  [PASS] FI-13 (W2D/M1/#50/CE-2): 4T 2x-comp L1.5 spill stress (puts=%" PRIu64 " hits=%" PRIu64 " wr=%" PRIu64 ") + COPY reopen OK\n",
           st.l15_puts, st.l15_hits, st.ssd_writes);
}

/* FI-14 (Wave 2B): K=4 disjoint shards + 2-file 128K striping + L1.5 + 4T combined FI stress. */
static void test_fi14_w2_k4_shards_2file_stripe_fi(const char *dir) {
    g_current_test = "FI-14_w2_k4_2stripe_fi";
    alarm(25);
    fi_reset_all();

    char path[512], path_s1[520];
    snprintf(path, sizeof(path), "%s/fi14_k4.bin", dir);
    snprintf(path_s1, sizeof(path_s1), "%s.s1", path);

    const uint64_t num_pages = 256; /* 16 MiB -> 8x 2 MiB stripes across K=4 shards */
    const size_t page_size = 65536;
    const uint64_t budget = 64;
    const int n_threads = 4;
    const int iters = 500;

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_PREDICTIVE,
        .max_prefetch_depth = 16,
        .io_queue_depth = 64,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 4,
        .l15_budget_pct = 25,
        .stripe_files = 2,
    };
    tier_arena_t *arena = NULL;
    CHECK(tier_arena_create(&cfg, &arena) == 0 && arena != NULL, "fi14 K=4 arena create failed");

    atomic_store(&fi_move_check_dontwake, 1);
    atomic_store(&fi_move_partial_left, 8);
    atomic_store(&fi_uring_ebusy_left, 4);
    atomic_store(&fi_write_eintr_left, 3);

    uint64_t *base = (uint64_t *)tier_arena_base(arena);
    size_t wpp = page_size / sizeof(uint64_t);

    pthread_t th[4];
    fi_worker_arg_t args[4];
    for (int t = 0; t < n_threads; t++) {
        args[t] = (fi_worker_arg_t){
            .arena = arena, .base = base, .num_pages = num_pages,
            .wpp = wpp, .tid = t, .iters = iters,
        };
        CHECK(pthread_create(&th[t], NULL, fi_worker, &args[t]) == 0, "fi14 pthread_create failed");
    }
    for (int k = 0; k < 4; k++) {
        usleep(4000);
        CHECK(tier_arena_evict_all(arena) == 0, "fi14 concurrent evict_all(%d) failed", k);
    }
    for (int t = 0; t < n_threads; t++) pthread_join(th[t], NULL);

    CHECK(tier_arena_evict_all(arena) == 0, "fi14 final evict_all failed");

    for (int t = 0; t < n_threads; t++) {
        uint64_t sum_h = 0, sum_t = 0;
        for (uint64_t p = 0; p < num_pages; p++) {
            uint64_t *pg = base + p * wpp;
            uint64_t vh = pg[(size_t)t * 16];
            uint64_t vt = pg[wpp - 1 - (size_t)t];
            CHECK(vh == vt, "fi14 torn page tid=%d pg=%" PRIu64, t, p);
            sum_h += vh;
            sum_t += vt;
        }
        CHECK(sum_h == (uint64_t)iters && sum_t == (uint64_t)iters,
              "fi14 LOST WRITE tid=%d: expected=%d got=%" PRIu64, t, iters, sum_h);
    }

    tier_arena_stats_t st;
    tier_arena_get_stats(arena, &st);
    CHECK(st.active_shards == 4 && st.active_engine == TIER_ENGINE_MOVE,
          "fi14 expected shards=4 MOVE, got shards=%u eng=%u", st.active_shards, st.active_engine);
    CHECK(st.peak_resident_pages * page_size + st.l15_dram_bytes <= budget * page_size,
          "fi14 combined DRAM breach");
    CHECK(atomic_load(&fi_move_missing_dontwake) == 0, "fi14 missing DONTWAKE");
    CHECK(atomic_load(&fi_move_partial_hits) > 0 && atomic_load(&fi_uring_ebusy_hits) > 0,
          "vacuous FI-14: move_partial=%d uring_ebusy=%d",
          atomic_load(&fi_move_partial_hits), atomic_load(&fi_uring_ebusy_hits));

    tier_arena_destroy(arena);
    struct stat sb;
    CHECK(stat(path, &sb) != 0 && stat(path_s1, &sb) != 0,
          "fi14 leftover stripe backing files not unlinked on destroy!");
    printf("  [PASS] FI-14 (W2B): K=4 shards + 2-file stripe + L1.5 + 4T FI -> 0 lost writes, 0 torn pages\n");
}

/* FI-15 (B1): Fail shard-1 predictor_create() AFTER io_engine_open_striped() & materialize_pattern()
 * succeeded -> verify tier_arena_create() returns < 0 (-ENOMEM), *out_arena == NULL, and zero
 * leaked backing files (.bin / .bin.s1)! */
static void test_fi15_b1_shard1_alloc_fail(const char *dir) {
    g_current_test = "FI-15_b1_shard1_alloc_fail";
    alarm(20);
    fi_reset_all();

    for (int mat = 0; mat <= 1; mat++) {
        fi_reset_all();
        char path[512], path_s1[520];
        snprintf(path, sizeof(path), "%s/fi15_b1_m%d.bin", dir, mat);
        snprintf(path_s1, sizeof(path_s1), "%s.s1", path);
        unlink(path);
        unlink(path_s1);

        tier_arena_config_t cfg = {
            .backing_path = path,
            .num_pages = 128,
            .page_size = 65536,
            .dram_budget_pages = 32,
            .policy = PRED_POLICY_PREDICTIVE,
            .max_prefetch_depth = 8,
            .io_queue_depth = 64,
            .init_pattern_seed = 0xB1B1ULL,
            .materialize_pattern = mat,
            .unlink_on_close = 1,
            .engine_mode = TIER_ENGINE_MOVE,
            .num_shards = 4,
            .stripe_files = 2,
        };
        atomic_store(&fi_pred_fail_on_call, 2); /* Fail shard 1 right after shard 0 & io_engine open! */
        tier_arena_t *arena = (tier_arena_t *)(uintptr_t)0xdeadbeefULL;
        int rc = tier_arena_create(&cfg, &arena);
        CHECK(atomic_load(&fi_pred_fail_hits) == 1,
              "vacuous FI-15 (mat=%d): predictor_create fail not hit", mat);
        CHECK(rc < 0 && arena == NULL,
              "B1 REGRESSION (mat=%d): shard-1 failure returned rc=%d arena=%p (expected <0, NULL)!",
              mat, rc, (void *)arena);
        struct stat sb;
        CHECK(stat(path, &sb) != 0 && stat(path_s1, &sb) != 0,
              "B1 REGRESSION (mat=%d): leaked stripe backing files after shard-1 fail!", mat);
    }
    printf("  [PASS] FI-15 (B1): shard-1 predictor_create fail (mat=0 & mat=1, 2-file stripe) -> rc<0, NULL, 0 leaked files\n");
}

/* FI-16 (M4): Stale-disk-restoring write CQE -EIO during MOVE & COPY evict_all() and
 * tier_arena_destroy_checked(): transient errors MUST converge with 100% dirty survival;
 * permanent errors MUST faithfully return < 0 instead of silently claiming 0! */
static void test_fi16_m4_write_cqe_eio_convergence(const char *dir) {
    g_current_test = "FI-16_m4_write_cqe_eio";
    alarm(30);
    fi_reset_all();

    const uint64_t num_pages = 32;
    const size_t page_size = 65536;
    const uint64_t budget = 16;
    const size_t wpp = page_size / sizeof(uint64_t);

    /* 16a (MOVE) and 16b (COPY): transient write CQE -EIO x4 -> convergence retries -> 100% durable! */
    for (int mode_idx = 0; mode_idx < 2; mode_idx++) {
        fi_reset_all();
        tier_engine_mode_t mode = (mode_idx == 0) ? TIER_ENGINE_MOVE : TIER_ENGINE_COPY;
        char path[512];
        snprintf(path, sizeof(path), "%s/fi16_m4_%s.bin", dir, mode_idx == 0 ? "move" : "copy");
        unlink(path);

        tier_arena_config_t cfg = {
            .backing_path = path,
            .num_pages = num_pages,
            .page_size = page_size,
            .dram_budget_pages = budget,
            .policy = PRED_POLICY_NONE,
            .max_prefetch_depth = 0,
            .io_queue_depth = 64,
            .init_pattern_seed = 0x57A1EULL,
            .materialize_pattern = 1,
            .unlink_on_close = 0,
            .engine_mode = mode,
            .num_shards = 1,
            .l15_budget_pct = 0,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi16 create failed");
        uint64_t *base = (uint64_t *)tier_arena_base(a);
        fi_wcqe_open_shadow(path, page_size);

        for (uint64_t p = 0; p < num_pages; p++) {
            fill_folio_16sp(base + p * wpp, wpp, p, 0x16A0ULL + (uint64_t)mode_idx, 0);
        }
        /* Arm 4 stale-restoring write CQE -EIOs right before evict_all()! */
        atomic_store(&fi_wcqe_eio_left, 4);
        CHECK(tier_arena_evict_all(a) == 0,
              "M4 REGRESSION (%s): transient write CQE -EIO did not converge in evict_all()!",
              mode_idx == 0 ? "MOVE" : "COPY");
        CHECK(atomic_load(&fi_wcqe_eio_hits) == 4,
              "vacuous FI-16 (%s): expected 4 write CQE -EIO hits, got %d",
              mode_idx == 0 ? "MOVE" : "COPY", atomic_load(&fi_wcqe_eio_hits));
        fi_wcqe_close_shadow();
        CHECK(tier_arena_destroy_checked(a) == 0, "fi16 destroy_checked failed");

        /* Reopen and verify ALL 32/32 dirty pages physically landed on NVMe (stale restore defeated!). */
        tier_arena_config_t cfg_chk = cfg;
        cfg_chk.materialize_pattern = 0;
        cfg_chk.engine_mode = TIER_ENGINE_COPY;
        tier_arena_t *chk = NULL;
        CHECK(tier_arena_create(&cfg_chk, &chk) == 0 && chk != NULL, "fi16 reopen failed");
        uint64_t *bchk = (uint64_t *)tier_arena_base(chk);
        for (uint64_t p = 0; p < num_pages; p++) {
            verify_folio_16sp(bchk + p * wpp, wpp, p, 0x16A0ULL + (uint64_t)mode_idx, "FI-16 M4 reopen");
        }
        tier_arena_destroy(chk);
        unlink(path);
    }

    /* 16c: Permanent write CQE -EIO + pwrite_sync -EIO -> evict_all() AND destroy_checked() MUST return < 0! */
    fi_reset_all();
    char path_perm[512];
    snprintf(path_perm, sizeof(path_perm), "%s/fi16_m4_perm.bin", dir);
    unlink(path_perm);
    tier_arena_config_t cfg_p = {
        .backing_path = path_perm,
        .num_pages = 24,
        .page_size = page_size,
        .dram_budget_pages = 16,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 0,
    };
    tier_arena_t *ap = NULL;
    CHECK(tier_arena_create(&cfg_p, &ap) == 0 && ap != NULL, "fi16c create failed");
    uint64_t *bp = (uint64_t *)tier_arena_base(ap);
    fi_wcqe_open_shadow(path_perm, page_size);
    for (uint64_t p = 0; p < 12; p++) {
        fill_folio_16sp(bp + p * wpp, wpp, p, 0x16CCULL, 0);
    }
    atomic_store(&fi_wcqe_permanent, 1);
    atomic_store(&fi_pwrite_sync_permanent, 1);
    int ev_rc = tier_arena_evict_all(ap);
    CHECK(ev_rc < 0, "M4 REGRESSION: evict_all() returned %d under permanent write -EIO (expected <0)!", ev_rc);
    int dst_rc = tier_arena_destroy_checked(ap);
    CHECK(dst_rc < 0, "M4 REGRESSION: tier_arena_destroy_checked() returned %d under permanent write -EIO (expected <0)!", dst_rc);
    CHECK(atomic_load(&fi_wcqe_eio_hits) > 0, "vacuous FI-16c: permanent write CQE -EIO not hit");
    fi_wcqe_close_shadow();
    unlink(path_perm);

    printf("  [PASS] FI-16 (M4): stale-restoring write CQE -EIO (MOVE+COPY converge x4 + permanent err rc=%d/%d)\n",
           ev_rc, dst_rc);
}

/* FI-17 (M5): Inject io_engine_pwrite_sync -EIO during L1.5 drain in evict_all() ->
 * verify evict_all() returns < 0, dirty entries remain intact in L1.5 (NOT popped/dropped!),
 * and retry evict_all() + COPY reopen preserves 48/48 dirty pages! */
static void test_fi17_m5_l15_drain_pwrite_eio(const char *dir) {
    g_current_test = "FI-17_m5_l15_drain_eio";
    alarm(25);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi17_m5_l15.bin", dir);
    unlink(path);

    const uint64_t num_pages = 48;
    const size_t page_size = 65536;
    const uint64_t budget = 24;
    const size_t wpp = page_size / sizeof(uint64_t);

    tier_arena_config_t cfg = {
        .backing_path = path,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 50,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi17 create failed");
    uint64_t *base = (uint64_t *)tier_arena_base(a);

    /* Fill compressible dirty pages so many dirty pages sit inside L1.5. */
    for (uint64_t p = 0; p < num_pages; p++) {
        fill_folio_16sp(base + p * wpp, wpp, p, 0x1717ULL, 1);
    }
    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.l15_puts > 0 && st.l15_dram_bytes > 0, "vacuous FI-17: L1.5 has no live dirty entries");

    /* Fail pwrite_sync during L1.5 drain in evict_all() -> MUST return < 0 AND preserve entries! */
    atomic_store(&fi_pwrite_sync_eio_left, 2);
    int rc1 = tier_arena_evict_all(a);
    CHECK(rc1 < 0, "M5 REGRESSION: evict_all() returned %d despite L1.5 drain pwrite -EIO!", rc1);
    CHECK(atomic_load(&fi_pwrite_sync_eio_hits) >= 1, "vacuous FI-17: pwrite_sync -EIO not hit");

    /* Retry evict_all() with I/O healthy -> MUST drain preserved L1.5 dirty entries to NVMe! */
    atomic_store(&fi_pwrite_sync_eio_left, 0);
    CHECK(tier_arena_evict_all(a) == 0, "M5 REGRESSION: retry evict_all() failed!");
    CHECK(tier_arena_destroy_checked(a) == 0, "fi17 destroy_checked failed");

    /* Reopen in independent COPY engine and verify ALL 48/48 dirty pages survived! */
    tier_arena_config_t cfg_chk = cfg;
    cfg_chk.engine_mode = TIER_ENGINE_COPY;
    cfg_chk.l15_budget_pct = 0;
    tier_arena_t *chk = NULL;
    CHECK(tier_arena_create(&cfg_chk, &chk) == 0 && chk != NULL, "fi17 reopen failed");
    uint64_t *bchk = (uint64_t *)tier_arena_base(chk);
    for (uint64_t p = 0; p < num_pages; p++) {
        verify_folio_16sp(bchk + p * wpp, wpp, p, 0x1717ULL, "FI-17 M5 COPY reopen");
    }
    tier_arena_destroy(chk);
    unlink(path);
    printf("  [PASS] FI-17 (M5): L1.5 drain pwrite -EIO (rc1=%d, hits=%d) -> entries preserved & 48/48 verified on COPY reopen\n",
           rc1, atomic_load(&fi_pwrite_sync_eio_hits));
}

/* FI-18 (M6): With l15_budget_pct=0, trigger persist_rescued_dirty() failure on rescued dirty
 * pages -> Subtest 18a: transient pwrite -EIO retains dirty pages in Q_RESCUE and persists 100%
 * on retry + COPY reopen; Subtest 18b: permanent pwrite -EIO surfaces < 0 from destroy_checked()! */
static void test_fi18_m6_persist_rescued_dirty_fail(const char *dir) {
    g_current_test = "FI-18_m6_persist_rescued_fail";
    alarm(30);
    fi_reset_all();

    const uint64_t num_pages = 48;
    const size_t page_size = 65536;
    const uint64_t budget = 16;
    const size_t wpp = page_size / sizeof(uint64_t);

    /* Subtest 18a: transient persist_rescued_dirty -EIO -> Q_RESCUE retains -> converges on evict_all! */
    char path_a[512];
    snprintf(path_a, sizeof(path_a), "%s/fi18_m6_transient.bin", dir);
    unlink(path_a);
    tier_arena_config_t cfg_a = {
        .backing_path = path_a,
        .num_pages = num_pages,
        .page_size = page_size,
        .dram_budget_pages = budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 0, /* L1.5 disabled -> persist_rescued_dirty has NO L1.5 fallback! */
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg_a, &a) == 0 && a != NULL, "fi18a create failed");
    uint64_t *base_a = (uint64_t *)tier_arena_base(a);
    fi_wcqe_open_shadow(path_a, page_size);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_a);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_a + num_pages * page_size);

    for (uint64_t p = 0; p < budget; p++) {
        fill_folio_16sp(base_a + p * wpp, wpp, p, 0x18A0ULL, 0);
    }
    /* Trigger 2 stale-restoring write CQE -EIOs -> FL_RESCUE_SLOT -> surgical forward install
     * mid-ENOMEM -> persist_rescued_dirty() hits pwrite_sync -EIO (x2) -> MUST retain in Q_RESCUE! */
    atomic_store(&fi_wcqe_arm_fwd_base, (uint64_t)(uintptr_t)base_a);
    atomic_store(&fi_wcqe_arm_fwd_rb_fail, 0);
    atomic_store(&fi_wcqe_arm_fwd_count, 2);
    atomic_store(&fi_wcqe_eio_left, 2);
    atomic_store(&fi_pwrite_sync_eio_left, 2);

    for (uint64_t p = budget; p < num_pages; p++) {
        fill_folio_16sp(base_a + p * wpp, wpp, p, 0x18A0ULL, 0);
    }
    CHECK(tier_arena_evict_all(a) == 0, "M6 REGRESSION (18a): evict_all failed after transient Q_RESCUE retention!");
    int m6_hits_a = atomic_load(&fi_pwrite_sync_rescue_eio_hits);
    CHECK(atomic_load(&fi_wcqe_eio_hits) == 2, "vacuous FI-18a: wcqe_eio_hits=%d", atomic_load(&fi_wcqe_eio_hits));
    CHECK(m6_hits_a == 2, "vacuous FI-18a: expected 2 rescue-specific persist_rescued_dirty -EIO hits, got %d",
          m6_hits_a);
    fi_wcqe_close_shadow();
    CHECK(tier_arena_destroy_checked(a) == 0, "fi18a destroy_checked failed");

    tier_arena_config_t cfg_chk = cfg_a;
    cfg_chk.engine_mode = TIER_ENGINE_COPY;
    tier_arena_t *chk = NULL;
    CHECK(tier_arena_create(&cfg_chk, &chk) == 0 && chk != NULL, "fi18a reopen failed");
    uint64_t *bchk = (uint64_t *)tier_arena_base(chk);
    for (uint64_t p = 0; p < num_pages; p++) {
        verify_folio_16sp(bchk + p * wpp, wpp, p, 0x18A0ULL, "FI-18a M6 COPY reopen");
    }
    tier_arena_destroy(chk);
    unlink(path_a);

    /* Subtest 18b: permanent rescue-path persist_rescued_dirty -EIO through destroy_checked() -> MUST return < 0! */
    fi_reset_all();
    char path_b[512];
    snprintf(path_b, sizeof(path_b), "%s/fi18_m6_perm.bin", dir);
    unlink(path_b);
    tier_arena_config_t cfg_b = cfg_a;
    cfg_b.backing_path = path_b;
    tier_arena_t *ab = NULL;
    CHECK(tier_arena_create(&cfg_b, &ab) == 0 && ab != NULL, "fi18b create failed");
    uint64_t *base_b = (uint64_t *)tier_arena_base(ab);
    fi_wcqe_open_shadow(path_b, page_size);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_b);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_b + num_pages * page_size);

    for (uint64_t p = 0; p < budget; p++) {
        fill_folio_16sp(base_b + p * wpp, wpp, p, 0x18B0ULL, 0);
    }
    atomic_store(&fi_wcqe_arm_fwd_base, (uint64_t)(uintptr_t)base_b);
    atomic_store(&fi_wcqe_arm_fwd_rb_fail, 1);
    atomic_store(&fi_wcqe_arm_fwd_count, 2);
    atomic_store(&fi_wcqe_eio_left, 2);
    atomic_store(&fi_pwrite_sync_permanent, 1);

    for (uint64_t p = budget; p < budget + 8; p++) {
        fill_folio_16sp(base_b + p * wpp, wpp, p, 0x18B0ULL, 0);
    }
    int drc = tier_arena_destroy_checked(ab);
    CHECK(drc < 0, "M6 REGRESSION (18b): destroy_checked() returned %d with unpersisted Q_RESCUE pages (expected <0)!", drc);
    int m6_hits_b = atomic_load(&fi_pwrite_sync_rescue_eio_hits);
    CHECK(m6_hits_b >= 2,
          "vacuous FI-18b: expected >=2 rescue-specific pwrite_sync -EIO hits, got %d", m6_hits_b);
    fi_wcqe_close_shadow();
    unlink(path_b);

    /* Subtest 18c (Fable R3 Minor 1 + DS-Arena Major 1 — TRUE FL_RESCUE_HEAP overflow):
     * shard_create() floors io_queue_depth at 64 (pool_size=128). Retain >128 dirty pages
     * simultaneously via two phases:
     *   (1) Write pages 0..175 with budget=64 + reverse rb_fail + pwrite_sync -EIO + iobuf
     *       UFFDIO_COPY -ENOMEM (retains ~112 dirty pages while still leaving read slots!).
     *   (2) Call evict_all() with faults STILL armed -> evicts remaining 64 resident dirty
     *       pages -> exhausts ALL 128 iobuf slots and spills >20 dirty pages onto FL_RESCUE_HEAP!
     * Assert st.rescue_heap_spills > 0 BEFORE draining, demand-fault heap pages asserting
     * st.rescue_heap_installs > 0, then clear pwrite fault -> evict_all()==0 -> destroy_checked()==0
     * -> COPY reopen verifies 100% of all 176 pages! */
    fi_reset_all();
    char path_c[512];
    snprintf(path_c, sizeof(path_c), "%s/fi18_maj1_heap.bin", dir);
    unlink(path_c);
    const uint64_t c_pages = 176, c_budget = 64;
    tier_arena_config_t cfg_c = {
        .backing_path = path_c,
        .num_pages = c_pages,
        .page_size = page_size,
        .dram_budget_pages = c_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64, /* pool_size = 128; 176 > 128 forces genuine FL_RESCUE_HEAP spill! */
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 0,
    };
    tier_arena_t *ac = NULL;
    CHECK(tier_arena_create(&cfg_c, &ac) == 0 && ac != NULL, "fi18c create failed");
    uint64_t *base_c = (uint64_t *)tier_arena_base(ac);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_c);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_c + c_pages * page_size);

    for (uint64_t p = 0; p < c_budget; p++) {
        fill_folio_16sp(base_c + p * wpp, wpp, p, 0x18C0ULL, 0);
    }
    atomic_store(&fi_pwrite_sync_permanent, 1);
    atomic_store(&fi_move_mid_dir, 2);
    atomic_store(&fi_move_mid_enomem_left, 160);
    atomic_store(&fi_move_rb_fail_left, 160);

    /* Phase 1: write pages 64..155 with iobuf UFFDIO_COPY enabled so reads never starve
     * while ~92 dirty pages fill Q_RESCUE slots. */
    for (uint64_t p = c_budget; p < 156; p++) {
        fill_folio_16sp(base_c + p * wpp, wpp, p, 0x18C0ULL, 0);
    }
    /* Phase 2: NOW arm iobuf UFFDIO_COPY -ENOMEM (no app reads running!) and call evict_all():
     * prefer_slot returns to empty_bm, remaining full_bm drains to 0, move_refill_full_batch fails,
     * and remaining resident dirty pages spill directly into FL_RESCUE_HEAP! */
    atomic_store(&fi_copy_iobuf_enomem, 1);
    int ev_spill_rc = tier_arena_evict_all(ac);
    CHECK(ev_spill_rc < 0, "DS-Maj1 REGRESSION (18c): evict_all returned %d under permanent pwrite -EIO!", ev_spill_rc);

    tier_arena_stats_t st_c;
    tier_arena_get_stats(ac, &st_c);
    uint64_t heap_spills_c = st_c.rescue_heap_spills;
    CHECK(heap_spills_c > 0,
          "vacuous FI-18c (Fable Minor 1): expected rescue_heap_spills > 0 (pool_size=128), got %" PRIu64,
          heap_spills_c);

    /* Demand-read rescued pages BEFORE clearing pwrite_sync fault -> proves install_rescue_heap_move()! */
    atomic_store(&fi_move_mid_enomem_left, 0);
    atomic_store(&fi_move_rb_fail_left, 0);
    atomic_store(&fi_copy_iobuf_enomem, 0);
    for (uint64_t p = 155; p >= 96; p--) {
        verify_folio_16sp(base_c + p * wpp, wpp, p, 0x18C0ULL, "FI-18c live demand-install from FL_RESCUE_HEAP");
        tier_arena_get_stats(ac, &st_c);
        if (st_c.rescue_heap_installs > 0) break;
    }
    uint64_t heap_inst_c = st_c.rescue_heap_installs;
    CHECK(heap_inst_c > 0,
          "vacuous FI-18c (Fable Minor 1): expected rescue_heap_installs > 0 after demand fault, got %" PRIu64,
          heap_inst_c);

    /* Write remaining pages 156..175 cleanly, clear pwrite fault -> drain ALL heap+slot rescues to NVMe! */
    atomic_store(&fi_pwrite_sync_permanent, 0);
    for (uint64_t p = 156; p < c_pages; p++) {
        fill_folio_16sp(base_c + p * wpp, wpp, p, 0x18C0ULL, 0);
    }
    CHECK(tier_arena_evict_all(ac) == 0, "DS-Maj1 REGRESSION (18c): evict_all failed draining FL_RESCUE_HEAP!");
    CHECK(tier_arena_destroy_checked(ac) == 0, "fi18c destroy_checked failed");

    tier_arena_config_t cfg_c_chk = cfg_c;
    cfg_c_chk.engine_mode = TIER_ENGINE_COPY;
    tier_arena_t *c_chk = NULL;
    CHECK(tier_arena_create(&cfg_c_chk, &c_chk) == 0 && c_chk != NULL, "fi18c COPY reopen failed");
    uint64_t *bc_chk = (uint64_t *)tier_arena_base(c_chk);
    for (uint64_t p = 0; p < c_pages; p++) {
        verify_folio_16sp(bc_chk + p * wpp, wpp, p, 0x18C0ULL, "FI-18c FL_RESCUE_HEAP COPY reopen");
    }
    tier_arena_destroy(c_chk);
    unlink(path_c);

    /* Subtest 18d: TRUE FL_RESCUE_HEAP (rescue_heap_spills > 0) + persistent -EIO -> destroy_checked() == -EIO! */
    fi_reset_all();
    char path_d[512];
    snprintf(path_d, sizeof(path_d), "%s/fi18_maj1_heap_perm.bin", dir);
    unlink(path_d);
    tier_arena_config_t cfg_d = cfg_c;
    cfg_d.backing_path = path_d;
    tier_arena_t *ad = NULL;
    CHECK(tier_arena_create(&cfg_d, &ad) == 0 && ad != NULL, "fi18d create failed");
    uint64_t *base_d = (uint64_t *)tier_arena_base(ad);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_d);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_d + c_pages * page_size);
    for (uint64_t p = 0; p < c_budget; p++) {
        fill_folio_16sp(base_d + p * wpp, wpp, p, 0x18D0ULL, 0);
    }
    atomic_store(&fi_pwrite_sync_permanent, 1);
    atomic_store(&fi_move_mid_dir, 2);
    atomic_store(&fi_move_mid_enomem_left, 160);
    atomic_store(&fi_move_rb_fail_left, 160);
    for (uint64_t p = c_budget; p < 156; p++) {
        fill_folio_16sp(base_d + p * wpp, wpp, p, 0x18D0ULL, 0);
    }
    atomic_store(&fi_copy_iobuf_enomem, 1);
    (void)tier_arena_evict_all(ad);
    tier_arena_stats_t st_d;
    tier_arena_get_stats(ad, &st_d);
    CHECK(st_d.rescue_heap_spills > 0,
          "vacuous FI-18d (Fable Minor 1): expected rescue_heap_spills > 0 before destroy, got %" PRIu64,
          st_d.rescue_heap_spills);
    atomic_store(&fi_move_mid_enomem_left, 0);
    atomic_store(&fi_move_rb_fail_left, 0);
    atomic_store(&fi_copy_iobuf_enomem, 0);
    int drc_heap = tier_arena_destroy_checked(ad);
    CHECK(drc_heap == -EIO,
          "DS-Maj1 REGRESSION (18d): destroy_checked() with unflushed FL_RESCUE_HEAP returned %d (expected -EIO)!",
          drc_heap);
    unlink(path_d);

    printf("  [PASS] FI-18 (M6/DS-Maj1/Fable-m1): rescue pwrite -EIO (18a=%d 18b=%d rc=%d) + TRUE FL_RESCUE_HEAP (spills=%" PRIu64 "/%" PRIu64 " inst=%" PRIu64 " 176/176 OK, perm=%d)\n",
           m6_hits_a, m6_hits_b, drc, heap_spills_c, st_d.rescue_heap_spills, heap_inst_c, drc_heap);
}

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

static uint64_t fi_swap_free_kib(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t val = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "SwapFree:", 9) == 0) {
            (void)sscanf(line + 9, "%" SCNu64, &val);
            break;
        }
    }
    fclose(f);
    return val;
}

static void fi_count_swapped_4k(const void *addr, size_t len, int *out_swapped, int *out_mc0) {
    int sw = 0, mc0 = 0;
    int pm_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    CHECK(pm_fd >= 0, "open(/proc/self/pagemap) failed: %s", strerror(errno));
    const uint8_t *p = (const uint8_t *)addr;
    for (size_t off = 0; off < len; off += 4096u) {
        uintptr_t va = (uintptr_t)(p + off);
        uint64_t ent = 0;
        ssize_t n = __real_pread(pm_fd, &ent, sizeof(ent), (off_t)((va >> 12) * 8u));
        CHECK(n == (ssize_t)sizeof(ent), "pagemap pread failed");
        unsigned char mc = 0;
        int mrc = mincore((void *)(p + off), 4096u, &mc);
        /* M6: Check exact swap-PTE condition (present==0 && swapped==1). On async disk swapfiles,
         * kernel swap-cache retention can keep mincore()==1 even while the PTE is swapped. */
        if ((ent & (1ULL << 63)) == 0 && (ent & (1ULL << 62)) != 0) {
            sw++;
            if (mrc == 0 && (mc & 1u) == 0) mc0++;
        }
    }
    close(pm_fd);
    if (out_swapped) *out_swapped = sw;
    if (out_mc0) *out_mc0 = mc0;
}

/* FI-19 (Fable R3 M-1 + Minor 2 + Adv #3):
 *  - 19a: COPY engine dirty folio with MADV_PAGEOUT swapped 4K subpages (pagemap bit62==1 && mincore==0)
 *         -> evict_all == 0 + destroy_checked == 0 -> reopen verifies 100% non-zero bytes!
 *  - 19b: MOVE engine dirty folios with:
 *         (i)  sp2 swapped (MADV_PAGEOUT) + sp3 punched (MADV_DONTNEED) under normal eviction AND
 *              under injected ALLOW_SRC_HOLES -EOPNOTSUPP -> WP+copy fallback preserves sp2 & zeroes sp3!
 *         (ii) ALL 16 subpages swapped (MADV_PAGEOUT) under injected reverse -EBUSY -> NEVER dropped as whole hole!
 *         (iii) swapped subpages under persistent reverse -EBUSY WP+copy fallback -> 0 deadlock, 100% preserved!
 *  - 19c: Inject /proc/self/pagemap pread -EIO during stitch_split_folio (reverse rb_fail) ->
 *         0 corrupt zero overwrites to SSD (prior SSD pattern intact on reopen!) AND destroy_checked() == -EIO! */
static void test_fi19_r3_madv_pageout_and_pagemap_eio(const char *dir) {
    g_current_test = "FI-19_r3_pageout_pagemap_eio";
    alarm(30);
    fi_reset_all();

    const size_t page_size = 65536;
    const size_t wpp = page_size / sizeof(uint64_t);
    int sw_a = 0, mc0_a = 0, sw_b = 0, mc0_b = 0;
    int eop_hits = 0, b_pin_hits = 0;
    uint64_t swap_free_kib = fi_swap_free_kib();
    if (swap_free_kib >= 4096u) {
    /* 19a: COPY engine dirty folio with MADV_PAGEOUT swapped 4 KiB subpages! */
    char path_a[512];
    snprintf(path_a, sizeof(path_a), "%s/fi19a_copy_pageout.bin", dir);
    unlink(path_a);
    fi_track_path(path_a);
    const uint64_t a_pages = 32, a_budget = 16;
    tier_arena_config_t cfg_a = {
        .backing_path = path_a,
        .num_pages = a_pages,
        .page_size = page_size,
        .dram_budget_pages = a_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
        .l15_budget_pct = 0,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg_a, &a) == 0 && a != NULL, "fi19a COPY create failed");
    uint64_t *base_a = (uint64_t *)tier_arena_base(a);

    for (uint64_t p = 0; p < 12; p++) {
        fill_folio_16sp(base_a + p * wpp, wpp, p, 0x19A0ULL, 0);
    }
    /* Page out partial 4K subpages (0..7) on pages 0..5 and whole folios on pages 6..11! */
    for (uint64_t p = 0; p < 6; p++) {
        CHECK(__real_madvise(base_a + p * wpp, 8u * 4096u, MADV_PAGEOUT) == 0, "fi19a partial PAGEOUT failed");
    }
    for (uint64_t p = 6; p < 12; p++) {
        CHECK(__real_madvise(base_a + p * wpp, page_size, MADV_PAGEOUT) == 0, "fi19a whole PAGEOUT failed");
    }
    fi_count_swapped_4k(base_a, 12u * page_size, &sw_a, &mc0_a);
    CHECK(sw_a > 0,
          "vacuous FI-19a: expected swapped 4K via pagemap bit62==1 (sw=%d mc0=%d)", sw_a, mc0_a);

    /* Evict under pressure, then evict_all + destroy_checked -> reopen verifies 100% non-zero! */
    for (uint64_t p = 12; p < a_pages; p++) {
        fill_folio_16sp(base_a + p * wpp, wpp, p, 0x19A0ULL, 0);
    }
    CHECK(tier_arena_evict_all(a) == 0, "Fable M-1 REGRESSION (19a): COPY evict_all failed on swapped folios!");
    CHECK(tier_arena_destroy_checked(a) == 0, "fi19a destroy_checked failed");

    tier_arena_t *a_chk = NULL;
    CHECK(tier_arena_create(&cfg_a, &a_chk) == 0 && a_chk != NULL, "fi19a reopen failed");
    uint64_t *ba_chk = (uint64_t *)tier_arena_base(a_chk);
    for (uint64_t p = 0; p < a_pages; p++) {
        verify_folio_16sp(ba_chk + p * wpp, wpp, p, 0x19A0ULL, "FI-19a COPY MADV_PAGEOUT reopen");
    }
    tier_arena_destroy(a_chk);
    unlink(path_a);

    /* 19b: MOVE engine MADV_PAGEOUT + hole + ALLOW_SRC_HOLES -EOPNOTSUPP + whole-swapped -EBUSY! */
    fi_reset_all();
    char path_b[512];
    snprintf(path_b, sizeof(path_b), "%s/fi19b_move_pageout.bin", dir);
    unlink(path_b);
    fi_track_path(path_b);
    const uint64_t b_pages = 40, b_budget = 16;
    tier_arena_config_t cfg_b = {
        .backing_path = path_b,
        .num_pages = b_pages,
        .page_size = page_size,
        .dram_budget_pages = b_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 0,
    };
    tier_arena_t *b = NULL;
    CHECK(tier_arena_create(&cfg_b, &b) == 0 && b != NULL, "fi19b MOVE create failed");
    uint64_t *base_b = (uint64_t *)tier_arena_base(b);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_b);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_b + b_pages * page_size);
    atomic_store(&fi_move_check_dontwake, 1);

    for (uint64_t p = 0; p < 12; p++) {
        fill_folio_16sp(base_b + p * wpp, wpp, p, 0x19B0ULL, 0);
    }
    /* (i) Pages 0..3: sp2 swapped (MADV_PAGEOUT) + sp3 punched (MADV_DONTNEED).
     *     Arm 2x ALLOW_SRC_HOLES -EOPNOTSUPP so 2 go via normal ALLOW_SRC_HOLES and 2 via Adv#3 WP+copy! */
    for (uint64_t p = 0; p < 4; p++) {
        uint8_t *pgb = (uint8_t *)(base_b + p * wpp);
        CHECK(__real_madvise(pgb + 2u * 4096u, 4096u, MADV_PAGEOUT) == 0, "fi19b sp2 PAGEOUT failed");
        CHECK(__real_madvise(pgb + 3u * 4096u, 4096u, MADV_DONTNEED) == 0, "fi19b sp3 DONTNEED failed");
    }
    /* (ii) Page 4: ALL 16 subpages swapped (MADV_PAGEOUT) + pinned reverse -EBUSY (must NOT drop as hole!). */
    CHECK(__real_madvise(base_b + 4u * wpp, page_size, MADV_PAGEOUT) == 0, "fi19b whole PAGEOUT failed");
    /* (iii) Page 5: partial swapped (sp0..sp7) + pinned reverse -EBUSY (WP+copy fallback with swapped subpages!). */
    CHECK(__real_madvise(base_b + 5u * wpp, 8u * 4096u, MADV_PAGEOUT) == 0, "fi19b partial PAGEOUT failed");

    for (int retry = 0; retry < 4; retry++) {
        sw_b = 0; mc0_b = 0;
        fi_count_swapped_4k(base_b, 6u * page_size, &sw_b, &mc0_b);
        if (sw_b >= 24) break;
        for (uint64_t p = 0; p < 4; p++) {
            uint8_t *pgb = (uint8_t *)(base_b + p * wpp);
            (void)__real_madvise(pgb + 2u * 4096u, 4096u, MADV_PAGEOUT);
        }
        (void)__real_madvise(base_b + 4u * wpp, page_size, MADV_PAGEOUT);
        (void)__real_madvise(base_b + 5u * wpp, 8u * 4096u, MADV_PAGEOUT);
    }
    CHECK(sw_b >= 24,
          "vacuous FI-19b: expected >=24 swapped 4K subpages via pagemap bit62==1 (sw=%d mc0=%d)", sw_b, mc0_b);

    atomic_store(&fi_move_holes_eopnotsupp_left, 2);
    atomic_store(&fi_move_pin_ebusy_addr, (uint64_t)(uintptr_t)(base_b + 4u * wpp));
    atomic_store(&fi_move_pin_ebusy_addr2, (uint64_t)(uintptr_t)(base_b + 5u * wpp));

    for (uint64_t p = 12; p < b_pages; p++) {
        fill_folio_16sp(base_b + p * wpp, wpp, p, 0x19B0ULL, 0);
    }
    CHECK(tier_arena_evict_all(b) == 0, "Fable M-1/Adv#3 REGRESSION (19b): MOVE evict_all failed!");
    eop_hits = atomic_load(&fi_move_holes_eopnotsupp_hits);
    b_pin_hits = atomic_load(&fi_move_pin_ebusy_hits);
    CHECK(eop_hits == 2 && b_pin_hits >= 2,
          "vacuous FI-19b: expected eopnotsupp==2 && pin_ebusy>=2, got eop=%d pin=%d",
          eop_hits, b_pin_hits);
    atomic_store(&fi_move_pin_ebusy_addr, 0);
    atomic_store(&fi_move_pin_ebusy_addr2, 0);
    CHECK(atomic_load(&fi_move_missing_dontwake) == 0, "fi19b missing DONTWAKE");
    CHECK(tier_arena_destroy_checked(b) == 0, "fi19b destroy_checked failed");

    /* Reopen in COPY mode: verify sp2 preserved & sp3 zeroed on 0..3, ALL 16 subpages on 4..39! */
    tier_arena_config_t cfg_b_chk = cfg_b;
    cfg_b_chk.engine_mode = TIER_ENGINE_COPY;
    tier_arena_t *b_chk = NULL;
    CHECK(tier_arena_create(&cfg_b_chk, &b_chk) == 0 && b_chk != NULL, "fi19b reopen failed");
    uint64_t *bb_chk = (uint64_t *)tier_arena_base(b_chk);
    for (uint64_t p = 0; p < 4; p++) {
        const uint64_t *pg = bb_chk + p * wpp;
        uint64_t base_v = (p * 0x9e3779b97f4a7c15ULL) ^ 0x19B0ULL;
        for (size_t sp = 0; sp < 16; sp++) {
            size_t off = sp * (4096u / sizeof(uint64_t));
            if (sp == 3) {
                CHECK(pg[off] == 0 && pg[off + 511] == 0, "FI-19b punched sp3 not zero on pg=%" PRIu64, p);
            } else {
                uint64_t sv = base_v ^ ((uint64_t)(sp + 1) * 0xBF58476D1CE4E5B9ULL);
                CHECK(pg[off] == sv && pg[off + 511] == ~sv,
                      "Fable M-1 REGRESSION (19b): swapped/sibling sp=%zu lost on pg=%" PRIu64, sp, p);
            }
        }
    }
    for (uint64_t p = 4; p < b_pages; p++) {
        verify_folio_16sp(bb_chk + p * wpp, wpp, p, 0x19B0ULL, "FI-19b whole-swapped/sibling reopen");
    }
    tier_arena_destroy(b_chk);
    unlink(path_b);
    } else {
        printf("  [SKIP] FI-19a/b MADV_PAGEOUT skipped (SwapFree=%" PRIu64 " KiB < 4096 KiB)\n",
               swap_free_kib);
    }

    /* 19c (Fable Minor 2 + DS-Arena A1): Inject /proc/self/pagemap pread -EIO during stitch_split_folio
     * (reverse rb_fail) -> MUST NOT overwrite SSD with corrupt zeros (prior materialized pattern stays
     * intact on SSD!) AND MUST set sticky_data_loss so destroy_checked() returns -EIO! */
    fi_reset_all();
    char path_c[512];
    snprintf(path_c, sizeof(path_c), "%s/fi19c_pagemap_eio.bin", dir);
    unlink(path_c);
    fi_track_path(path_c);
    const uint64_t c_pages = 32, c_budget = 16;
    const uint64_t prior_seed = 0x19C5EEDULL;
    tier_arena_config_t cfg_c = {
        .backing_path = path_c,
        .num_pages = c_pages,
        .page_size = page_size,
        .dram_budget_pages = c_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = prior_seed,
        .materialize_pattern = 1,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 0,
    };
    tier_arena_t *c = NULL;
    CHECK(tier_arena_create(&cfg_c, &c) == 0 && c != NULL, "fi19c create failed");
    uint64_t *base_c = (uint64_t *)tier_arena_base(c);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base_c);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base_c + c_pages * page_size);

    /* Dirty page 0..15 in DRAM (SSD still holds deterministic prior_seed pattern!). */
    for (uint64_t p = 0; p < c_budget; p++) {
        fill_folio_16sp(base_c + p * wpp, wpp, p, 0x19C0ULL, 0);
    }
    /* Arm 1 reverse rb_fail that immediately arms pagemap pread -EIO x4 inside stitch_split_folio! */
    atomic_store(&fi_move_mid_dir, 2);
    atomic_store(&fi_move_mid_enomem_left, 1);
    atomic_store(&fi_move_rb_fail_left, 1);
    atomic_store(&fi_pread_pagemap_arm_on_rb_fail, 4);

    /* Trigger eviction of pages 0..1 by faulting pages 16..19. */
    for (uint64_t p = c_budget; p < c_budget + 4; p++) {
        fill_folio_16sp(base_c + p * wpp, wpp, p, 0x19C0ULL, 0);
    }
    int pm_eio_hits = atomic_load(&fi_pread_pagemap_eio_hits);
    CHECK(atomic_load(&fi_move_rb_fail_hits) == 1 && pm_eio_hits >= 1,
          "vacuous FI-19c: expected rb_fail==1 && pagemap_eio>=1, got rb=%d pm_eio=%d",
          atomic_load(&fi_move_rb_fail_hits), pm_eio_hits);
#ifdef PAGEMAP_SCAN
    CHECK(atomic_load(&fi_pagemap_scan_hits) >= 2,
          "vacuous FI-19c: expected PAGEMAP_SCAN fast path hits>=2, got %d",
          atomic_load(&fi_pagemap_scan_hits));
#endif
    atomic_store(&fi_pread_pagemap_eio_left, 0);

    int drc_c = tier_arena_destroy_checked(c);
    CHECK(drc_c == -EIO,
          "Fable Minor 2 REGRESSION (19c): destroy_checked() returned %d after stitch pagemap -EIO (expected -EIO)!",
          drc_c);

    /* Reopen in COPY mode and verify the EXACT failed-stitch folio STILL holds its exact
     * prior_seed pattern (ZERO fabricated all-zero corruption written to SSD!). */
    uint64_t rb_dst = atomic_load(&fi_move_last_rb_fail_dst);
    uint64_t base_c_u = (uint64_t)(uintptr_t)base_c;
    CHECK(rb_dst >= base_c_u && rb_dst < base_c_u + c_pages * page_size,
          "vacuous FI-19c: failed rb_dst %" PRIx64 " outside arena", rb_dst);
    uint64_t failed_pg = (rb_dst - base_c_u) / page_size;
    tier_arena_config_t cfg_c_chk = cfg_c;
    cfg_c_chk.materialize_pattern = 0;
    cfg_c_chk.engine_mode = TIER_ENGINE_COPY;
    tier_arena_t *c_chk = NULL;
    CHECK(tier_arena_create(&cfg_c_chk, &c_chk) == 0 && c_chk != NULL, "fi19c reopen failed");
    uint64_t *bc_chk = (uint64_t *)tier_arena_base(c_chk);
    uint64_t pf_tag = (failed_pg ^ prior_seed) * 0x9e3779b97f4a7c15ULL;
    CHECK(bc_chk[failed_pg * wpp] == pf_tag && bc_chk[failed_pg * wpp + wpp - 1] == ~pf_tag,
          "Fable Minor 2 REGRESSION (19c): failed-stitch page %" PRIu64 " on SSD was corrupted! got %" PRIx64 " exp prior %" PRIx64,
          failed_pg, bc_chk[failed_pg * wpp], pf_tag);
    tier_arena_destroy(c_chk);
    unlink(path_c);
    fi_clear_tracked_paths();

#ifdef PAGEMAP_SCAN
    /* 19d: PAGEMAP_SCAN returning -ENOTTY at runtime falls back cleanly to pread(/proc/self/pagemap). */
    fi_reset_all();
    char path_d[512];
    snprintf(path_d, sizeof(path_d), "%s/fi19d_scan_fallback.bin", dir);
    unlink(path_d);
    fi_track_path(path_d);
    tier_arena_config_t cfg_d = {
        .backing_path = path_d, .num_pages = 16, .page_size = page_size,
        .dram_budget_pages = 8, .policy = PRED_POLICY_NONE, .io_queue_depth = 16,
        .init_pattern_seed = 0x19D5EEDULL, .materialize_pattern = 1,
        .unlink_on_close = 1, .engine_mode = TIER_ENGINE_COPY, .num_shards = 1,
    };
    tier_arena_t *ad = NULL;
    CHECK(tier_arena_create(&cfg_d, &ad) == 0 && ad != NULL, "fi19d create failed");
    uint64_t *bd = (uint64_t *)tier_arena_base(ad);
    atomic_store(&fi_pagemap_scan_enotty_left, 1);
    for (uint64_t p = 0; p < 16; p++) {
        uint64_t tag = (p ^ 0x19D5EEDULL) * 0x9e3779b97f4a7c15ULL;
        CHECK(bd[p * wpp] == tag && bd[p * wpp + wpp - 1] == ~tag, "fi19d read mismatch p=%" PRIu64, p);
        bd[p * wpp] ^= 0x55AAULL;
    }
    CHECK(tier_arena_evict_all(ad) == 0, "fi19d evict_all failed");
    CHECK(atomic_load(&fi_pagemap_scan_enotty_hits) == 1,
          "vacuous FI-19d: expected ENOTTY fallback hit==1, got %d",
          atomic_load(&fi_pagemap_scan_enotty_hits));
    tier_arena_stats_t st_d;
    tier_arena_get_stats(ad, &st_d);
    CHECK(st_d.io_errors == 0, "FI-19d ENOTTY fallback recorded io_errors=%" PRIu64, st_d.io_errors);
    tier_arena_destroy(ad);
    fi_clear_tracked_paths();
#endif

    printf("  [PASS] FI-19 (R3 M-1/Min2/Adv#3): COPY+MOVE MADV_PAGEOUT (sw=%d/%d mc0=%d/%d eop=%d pin=%d) + pagemap -EIO (pg=%" PRIu64 " hits=%d, SSD prior intact, rc=%d)\n",
           sw_a, sw_b, mc0_a, mc0_b, eop_hits, b_pin_hits, failed_pg, pm_eio_hits, drc_c);
}

/* FI-20 (DS-Arena R4 Major): Partial/failed unmap_range_verified() inside evict_victim_wp_copy_fallback()
 * (BOTH copy-slot AND no-slot paths, with L1.5 + pwrite_sync -EIO and double-fail Q_RESCUE) AND COPY
 * evict_clean_one_copy() partial unmap failure. Verifies ZERO silent zero-fill or L1.5 deletion! */
static void test_fi20_r4_wp_copy_partial_unmap_no_loss(const char *dir) {
    g_current_test = "FI-20 (R4 WP+copy partial unmap + L1.5 + COPY clean ghost)";
    alarm(90);
    const size_t page_size = 65536;
    const size_t wpp = page_size / sizeof(uint64_t);

    /* 20a: MOVE copy-slot path — dirty pinned page 0, L1.5 enabled, pwrite_sync -EIO (forces L1.5 fallback)
     * + real partial unmap (sp0..sp3 genuinely unmapped, sp4..sp15 fail ENOMEM). */
    fi_reset_all();
    char path_a[512];
    snprintf(path_a, sizeof(path_a), "%s/fi20a_copyslot_partial_unmap.bin", dir);
    unlink(path_a);
    fi_track_path(path_a);
    const uint64_t a_pages = 32, a_budget = 16;
    tier_arena_config_t cfg_a = {
        .backing_path = path_a,
        .num_pages = a_pages,
        .page_size = page_size,
        .dram_budget_pages = a_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 25,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg_a, &a) == 0 && a != NULL, "fi20a create failed");
    uint64_t *ba = (uint64_t *)tier_arena_base(a);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)ba);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)ba + a_pages * page_size);
    /* Fill 8 pages (< L1 budget = 16 - 4 L1.5 pages) so page 0 stays resident in L1
     * until the pin/partial-unmap/pwrite fault injectors are armed. */
    for (uint64_t p = 0; p < 8; p++) fill_folio_16sp(ba + p * wpp, wpp, p, 0x20A0ULL, 0);

    atomic_store(&fi_move_pin_ebusy_addr, (uint64_t)(uintptr_t)ba);
    atomic_store(&fi_madvise_partial_addr, (uint64_t)(uintptr_t)ba);
    atomic_store(&fi_madvise_partial_active, 1);
    atomic_store(&fi_pwrite_sync_permanent, 1);

    /* Drive eviction pressure onto pinned page 0 while partial unmap + pwrite -EIO are armed! */
    for (uint64_t p = 8; p < a_pages; p++) fill_folio_16sp(ba + p * wpp, wpp, p, 0x20A0ULL, 0);
    tier_arena_stats_t st_20a;
    tier_arena_get_stats(a, &st_20a);
    CHECK(st_20a.l15_dram_bytes > 0 && st_20a.l15_puts > 0,
          "M4 vacuous FI-20a: expected active L1.5 pool (dram=%" PRIu64 " puts=%" PRIu64 ")",
          st_20a.l15_dram_bytes, st_20a.l15_puts);
    int ev_blocked = tier_arena_evict_all(a);
    CHECK(ev_blocked == -EIO, "FI-20a REGRESSION: evict_all returned %d while partial unmap blocked!", ev_blocked);
    int a_madv_hits = atomic_load(&fi_madvise_partial_hits);
    int a_pw_hits = atomic_load(&fi_pwrite_sync_eio_hits);
    int a_pin_hits = atomic_load(&fi_move_pin_ebusy_hits);
    CHECK(a_madv_hits >= 1 && a_pw_hits >= 1 && a_pin_hits >= 1,
          "vacuous FI-20a: expected madv>=1 pw>=1 pin>=1, got madv=%d pw=%d pin=%d",
          a_madv_hits, a_pw_hits, a_pin_hits);

    /* Release faults: demanding sp0 of page 0 MUST NOT zero-fill; MUST reload 100% intact dirty data! */
    atomic_store(&fi_madvise_partial_active, 0);
    atomic_store(&fi_pwrite_sync_permanent, 0);
    atomic_store(&fi_move_pin_ebusy_addr, 0);
    verify_folio_16sp(ba, wpp, 0, 0x20A0ULL, "FI-20a copy-slot L1.5 post-partial-unmap demand read");
    CHECK(tier_arena_evict_all(a) == 0, "fi20a recovery evict_all failed");
    CHECK(tier_arena_destroy_checked(a) == 0, "fi20a destroy_checked failed");

    tier_arena_config_t cfg_a_chk = cfg_a;
    cfg_a_chk.engine_mode = TIER_ENGINE_COPY;
    cfg_a_chk.l15_budget_pct = 0;
    tier_arena_t *a_chk = NULL;
    CHECK(tier_arena_create(&cfg_a_chk, &a_chk) == 0 && a_chk != NULL, "fi20a reopen failed");
    uint64_t *ba_chk = (uint64_t *)tier_arena_base(a_chk);
    for (uint64_t p = 0; p < a_pages; p++) {
        verify_folio_16sp(ba_chk + p * wpp, wpp, p, 0x20A0ULL, "FI-20a reopen");
    }
    tier_arena_destroy(a_chk);
    unlink(path_a);
    fi_clear_tracked_paths();

    /* 20a2: MOVE copy-slot double-fail (l15_budget_pct=0 + pwrite_sync -EIO + partial unmap) ->
     * retains copy_slot in Q_RESCUE with FL_GHOST_MAPPED! */
    fi_reset_all();
    char path_a2[512];
    snprintf(path_a2, sizeof(path_a2), "%s/fi20a2_copyslot_rescue_ghost.bin", dir);
    unlink(path_a2);
    fi_track_path(path_a2);
    tier_arena_config_t cfg_a2 = cfg_a;
    cfg_a2.backing_path = path_a2;
    cfg_a2.l15_budget_pct = 0;
    tier_arena_t *a2 = NULL;
    CHECK(tier_arena_create(&cfg_a2, &a2) == 0 && a2 != NULL, "fi20a2 create failed");
    uint64_t *ba2 = (uint64_t *)tier_arena_base(a2);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)ba2);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)ba2 + a_pages * page_size);
    for (uint64_t p = 0; p < 8; p++) fill_folio_16sp(ba2 + p * wpp, wpp, p, 0x20A2ULL, 0);
    atomic_store(&fi_move_pin_ebusy_addr, (uint64_t)(uintptr_t)ba2);
    atomic_store(&fi_madvise_partial_addr, (uint64_t)(uintptr_t)ba2);
    atomic_store(&fi_madvise_partial_active, 1);
    atomic_store(&fi_pwrite_sync_permanent, 1);
    for (uint64_t p = 8; p < a_pages; p++) fill_folio_16sp(ba2 + p * wpp, wpp, p, 0x20A2ULL, 0);
    CHECK(tier_arena_evict_all(a2) == -EIO, "FI-20a2 expected -EIO while rescue+ghost blocked");
    int a2_madv_hits = atomic_load(&fi_madvise_partial_hits);
    int a2_pw_hits = atomic_load(&fi_pwrite_sync_eio_hits);
    CHECK(a2_madv_hits >= 1 && a2_pw_hits >= 1,
          "vacuous FI-20a2: expected madv>=1 pw>=1, got madv=%d pw=%d", a2_madv_hits, a2_pw_hits);
    atomic_store(&fi_madvise_partial_active, 0);
    atomic_store(&fi_pwrite_sync_permanent, 0);
    atomic_store(&fi_move_pin_ebusy_addr, 0);
    verify_folio_16sp(ba2, wpp, 0, 0x20A2ULL, "FI-20a2 copy-slot Q_RESCUE+ghost post-unblock");
    CHECK(tier_arena_destroy_checked(a2) == 0, "fi20a2 destroy_checked failed");
    unlink(path_a2);
    fi_clear_tracked_paths();

    /* 20b: MOVE NO-SLOT path (copy_slot < 0 via exhausted full_bm + fi_copy_iobuf_enomem) ->
     * persist_dirty_buf() runs BEFORE unmap_range_verified(), pwrite_sync returns -EIO so L1.5 holds
     * the ONLY durable copy, then partial unmap fails. Must NOT remove L1.5 entry or zero-fill!
     * Geometry: b_budget=24, l15=33% -> l1_budget=17 (Q_CLEAN_OLD<=9), init_full=96.
     * Incompressible pages 0..95 (except compressible target_pg) evict via write CQE -EIO -> Q_RESCUE
     * without refilling full_bm; on p=95 the last full_bm slot is popped so full_bm==0 when
     * enforce_budget_move(for_evict_all=0) hits target_pg (already FL_EBUSY_SEEN) -> copy_slot==-1! */
    fi_reset_all();
    char path_b[512];
    snprintf(path_b, sizeof(path_b), "%s/fi20b_noslot_l15_partial_unmap.bin", dir);
    unlink(path_b);
    fi_track_path(path_b);
    const uint64_t b_pages = 128, b_budget = 24;
    const uint64_t target_pg = 77;
    tier_arena_config_t cfg_b = {
        .backing_path = path_b,
        .num_pages = b_pages,
        .page_size = page_size,
        .dram_budget_pages = b_budget,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .unlink_on_close = 0,
        .engine_mode = TIER_ENGINE_MOVE,
        .num_shards = 1,
        .l15_budget_pct = 33,
    };
    tier_arena_t *b = NULL;
    CHECK(tier_arena_create(&cfg_b, &b) == 0 && b != NULL, "fi20b create failed");
    uint64_t *bb = (uint64_t *)tier_arena_base(b);
    fi_wcqe_open_shadow(path_b, page_size);
    atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)bb);
    atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)bb + b_pages * page_size);
    atomic_store(&fi_move_mid_dir, 2);
    atomic_store(&fi_move_mid_enomem_left, 110);
    atomic_store(&fi_move_rb_fail_left, 110);
    atomic_store(&fi_pwrite_sync_permanent, 1);
    atomic_store(&fi_move_pin_ebusy_addr, (uint64_t)(uintptr_t)(bb + target_pg * wpp));
    atomic_store(&fi_madvise_partial_addr, (uint64_t)(uintptr_t)(bb + target_pg * wpp));
    atomic_store(&fi_madvise_partial_active, 1);

    /* Phase 1 (p=0..83): retain ~71 incompressible pages in Q_RESCUE via rb_fail (leaving full_bm
     * draining steadily 96 -> 12). Pin target_pg=78 so when p=84..95 exhaust the remaining 12
     * full_bm slots, UFFDIO_WRITEPROTECT(target_pg) on p=95+ arms fi_copy_iobuf_enomem with
     * full_bm==0 -> copy_slot==-1 -> no-slot path! */
    atomic_store(&fi_move_pin_ebusy_addr, 0);
    atomic_store(&fi_madvise_partial_active, 0);
    uint64_t rng = 0x20B5EED123456789ULL;
    for (uint64_t p = 0; p < 84; p++) {
        if (p == target_pg) {
            fill_folio_16sp(bb + p * wpp, wpp, p, 0x20B0ULL, 0);
        } else {
            uint64_t *pg = bb + p * wpp;
            for (size_t w = 0; w < wpp; w++) pg[w] = splitmix64(&rng);
        }
    }
    /* Phase 2 (p=84..111): keep rb_fail active so ZERO slots return to full_bm! */
    atomic_store(&fi_move_pin_ebusy_addr, (uint64_t)(uintptr_t)(bb + target_pg * wpp));
    atomic_store(&fi_madvise_partial_addr, (uint64_t)(uintptr_t)(bb + target_pg * wpp));
    atomic_store(&fi_madvise_partial_active, 1);
    atomic_store(&fi_wp_arm_iobuf_enomem_addr, (uint64_t)(uintptr_t)(bb + target_pg * wpp));
    atomic_store(&fi_pwrite_seq_page_idx, target_pg);
    atomic_store(&fi_first_pwrite_seq, 0);
    atomic_store(&fi_first_madv_partial_seq, 0);
    uint64_t hit_p = 999;
    for (uint64_t p = 84; p < 112; p++) {
        uint64_t *pg = bb + p * wpp;
        for (size_t w = 0; w < wpp; w++) pg[w] = splitmix64(&rng);
        /* At p=95 all 96 initial full_bm slots are popped (full_bm==0); pause briefly so
         * proactive_evict_move() hits target_pg BEFORE p=96 refills full_bm! */
        if (p == 95) usleep(30000);
        if (atomic_load(&fi_madvise_partial_hits) > 0) {
            hit_p = p;
            atomic_store(&fi_copy_iobuf_enomem, 0);
            atomic_store(&fi_wp_arm_iobuf_enomem_addr, 0);
            break;
        }
    }
    atomic_store(&fi_move_mid_enomem_left, 0);
    atomic_store(&fi_move_rb_fail_left, 0);
    atomic_store(&fi_copy_iobuf_enomem, 0);
    atomic_store(&fi_wp_arm_iobuf_enomem_addr, 0);
    int b_iob_hits = atomic_load(&fi_copy_iobuf_enomem_hits);
    int b_pw_seq = atomic_load(&fi_first_pwrite_seq);
    int b_madv_seq = atomic_load(&fi_first_madv_partial_seq);
    int b_madv_hits = atomic_load(&fi_madvise_partial_hits);
    CHECK(b_iob_hits >= 1 && b_madv_hits >= 1 && b_pw_seq > 0 && b_madv_seq > 0 && b_pw_seq < b_madv_seq,
          "vacuous FI-20b: no-slot order not proven (hit_p=%" PRIu64 " rb=%d wcqe=%d iob=%d madv=%d pw_seq=%d madv_seq=%d)",
          hit_p, atomic_load(&fi_move_rb_fail_hits), atomic_load(&fi_wcqe_eio_hits),
          b_iob_hits, b_madv_hits, b_pw_seq, b_madv_seq);

    /* Unblock faults -> target_pg MUST reload 100% intact from L1.5 (NOT zero-filled)! */
    atomic_store(&fi_copy_iobuf_enomem, 0);
    atomic_store(&fi_wcqe_permanent, 0);
    atomic_store(&fi_madvise_partial_active, 0);
    atomic_store(&fi_pwrite_sync_permanent, 0);
    atomic_store(&fi_move_pin_ebusy_addr, 0);
    verify_folio_16sp(bb + target_pg * wpp, wpp, target_pg, 0x20B0ULL,
                      "FI-20b no-slot L1.5-only post-partial-unmap demand read");
    CHECK(tier_arena_evict_all(b) == 0, "fi20b evict_all failed");
    CHECK(tier_arena_destroy_checked(b) == 0, "fi20b destroy_checked failed");
    fi_wcqe_close_shadow();

    tier_arena_config_t cfg_b_chk = cfg_b;
    cfg_b_chk.engine_mode = TIER_ENGINE_COPY;
    cfg_b_chk.l15_budget_pct = 0;
    tier_arena_t *b_chk = NULL;
    CHECK(tier_arena_create(&cfg_b_chk, &b_chk) == 0 && b_chk != NULL, "fi20b reopen failed");
    uint64_t *bb_chk = (uint64_t *)tier_arena_base(b_chk);
    verify_folio_16sp(bb_chk + target_pg * wpp, wpp, target_pg, 0x20B0ULL, "FI-20b no-slot reopen target_pg");
    tier_arena_destroy(b_chk);
    unlink(path_b);
    fi_clear_tracked_paths();

    /* 20c: COPY evict_clean_one_copy() partial unmap -> marks FL_GHOST_MAPPED so demand read reloads
     * materialized SSD pattern (NEVER zero-fills dropped subpages!). */
    fi_reset_all();
    char path_c[512];
    snprintf(path_c, sizeof(path_c), "%s/fi20c_copy_clean_partial_unmap.bin", dir);
    unlink(path_c);
    fi_track_path(path_c);
    const uint64_t c_seed = 0x20C5EEDULL;
    tier_arena_config_t cfg_c = {
        .backing_path = path_c,
        .num_pages = 32,
        .page_size = page_size,
        .dram_budget_pages = 16,
        .policy = PRED_POLICY_NONE,
        .max_prefetch_depth = 0,
        .io_queue_depth = 64,
        .init_pattern_seed = c_seed,
        .materialize_pattern = 1,
        .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY,
        .num_shards = 1,
    };
    tier_arena_t *c = NULL;
    CHECK(tier_arena_create(&cfg_c, &c) == 0 && c != NULL, "fi20c create failed");
    uint64_t *bc = (uint64_t *)tier_arena_base(c);
    uint64_t tag0 = (0ULL ^ c_seed) * 0x9e3779b97f4a7c15ULL;
    CHECK(bc[0] == tag0 && bc[wpp - 1] == ~tag0, "fi20c p0 init mismatch");
    atomic_store(&fi_madvise_partial_addr, (uint64_t)(uintptr_t)bc);
    atomic_store(&fi_madvise_partial_active, 1);
    for (uint64_t p = 1; p < 24; p++) {
        uint64_t tp = (p ^ c_seed) * 0x9e3779b97f4a7c15ULL;
        CHECK(bc[p * wpp] == tp, "fi20c read p=%" PRIu64, p);
    }
    int c_madv_hits = atomic_load(&fi_madvise_partial_hits);
    CHECK(c_madv_hits >= 1, "vacuous FI-20c: expected partial madvise hit on clean COPY evict");
    atomic_store(&fi_madvise_partial_active, 0);
    CHECK(bc[0] == tag0 && bc[wpp - 1] == ~tag0,
          "FI-20c REGRESSION: COPY evict_clean_one_copy partial unmap zero-filled sp0 (got %" PRIx64 " exp %" PRIx64 ")!",
          bc[0], tag0);
    CHECK(tier_arena_destroy_checked(c) == 0, "fi20c destroy_checked failed");

    printf("  [PASS] FI-20 (DS-Arena R4 Major): WP+copy copy-slot(L1.5=%d/rescue=%d) + no-slot(pw_seq=%d<madv_seq=%d) + COPY clean(%d) partial-unmap 0 data loss\n",
           a_madv_hits, a2_madv_hits, b_pw_seq, b_madv_seq, c_madv_hits);
}

/* ---------------- FI-21 Helpers & Phase 1 (v0.1.1) Regressions ---------------- */
struct fi21_writer_arg {
    volatile uint64_t *ptr;
    uint64_t val;
    _Atomic int done;
};

static void *fi21_writer_thread(void *arg) {
    struct fi21_writer_arg *w = (struct fi21_writer_arg *)arg;
    *w->ptr = w->val;
    atomic_store(&w->done, 1);
    return NULL;
}

static void *fi21_release_wcqe_thread(void *arg) {
    (void)arg;
    usleep(50000);
    atomic_store(&fi_hold_write_cqe, 0);
    return NULL;
}

static uint64_t fi21_read_disk_u64(const char *path, off_t byte_off) {
    int fd = open(path, O_RDONLY);
    CHECK(fd >= 0, "fi21 open(%s) failed: %s", path, strerror(errno));
    uint64_t v = 0;
    ssize_t n = __real_pread(fd, &v, sizeof(v), byte_off);
    close(fd);
    CHECK(n == (ssize_t)sizeof(v), "fi21 pread(%s) short: %zd", path, n);
    return v;
}

/* FI-21 (Phase 1 v0.1.1): C1 (COPY + MOVE dirty-L1.5 writable-ghost WP enforcement),
 * M1 (zero-FI COPY hole + PG_CLEANING hole split-brain), M2 (handle_wp_move ENOMEM wake),
 * M3 (K=2 init pre-existing file preservation + zero leak), M5 (cancelled WB no wake storm),
 * BUG-arch-2 (COPY PG_CLEANING partial 4K hole), BUG-arena-7b (COPY queue placement). */
static void test_fi21_phase1_c1_m1_m2_m3_m5(const char *dir) {
    g_current_test = "FI-21_phase1_c1_m1_m2_m3_m5";
    alarm(60);
    const size_t page_size = 65536;
    const size_t wpp = page_size / sizeof(uint64_t);

    /* 21a (C1): COPY write-intent partial UFFDIO_COPY (arm_wp=0) + madvise fail MUST arm WP on ghost! */
    {
        fi_reset_all();
        char path[512];
        snprintf(path, sizeof(path), "%s/fi21a_c1_copy.bin", dir);
        unlink(path);
        fi_track_path(path);
        tier_arena_config_t cfg = {
            .backing_path = path, .num_pages = 8, .page_size = page_size,
            .dram_budget_pages = 4, .policy = PRED_POLICY_NONE, .io_queue_depth = 8,
            .init_pattern_seed = 0x1111222233334444ULL, .materialize_pattern = 1,
            .unlink_on_close = 0, .engine_mode = TIER_ENGINE_COPY, .num_shards = 1,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi21a create failed");
        uint8_t *base = (uint8_t *)tier_arena_base(a);
        atomic_store(&fi_copy_mid_enomem_left, 1);
        atomic_store(&fi_madv_range_lo, (uint64_t)(uintptr_t)base);
        atomic_store(&fi_madv_range_hi, (uint64_t)(uintptr_t)base + page_size);

        const uint64_t expected = 0xCAFEBABE11112222ULL;
        struct fi21_writer_arg warg = {.ptr = (volatile uint64_t *)base, .val = expected, .done = 0};
        pthread_t th;
        CHECK(pthread_create(&th, NULL, fi21_writer_thread, &warg) == 0, "fi21a pthread_create failed");
        /* While madvise fails, writer MUST remain WP-trapped (never commit into unprotected ghost!). */
        usleep(40000);
        CHECK(atomic_load(&fi_copy_mid_enomem_hits) >= 1 && atomic_load(&fi_madv_range_hits) >= 1,
              "vacuous fi21a: copy_mid=%d madv=%d",
              atomic_load(&fi_copy_mid_enomem_hits), atomic_load(&fi_madv_range_hits));
        CHECK(atomic_load(&warg.done) == 0,
              "C1 REGRESSION (21a): writer committed into half-mapped COPY ghost without WP!");
        atomic_store(&fi_madv_range_lo, 0);
        atomic_store(&fi_madv_range_hi, 0);
        CHECK(pthread_join(th, NULL) == 0 && atomic_load(&warg.done) == 1, "fi21a writer join failed");
        CHECK(tier_arena_evict_all(a) == 0, "fi21a evict_all failed");
        CHECK(tier_arena_destroy_checked(a) == 0, "fi21a destroy_checked failed");
        uint64_t on_disk = fi21_read_disk_u64(path, 0);
        CHECK(on_disk == expected, "C1 REGRESSION (21a): disk=0x%" PRIx64 " exp=0x%" PRIx64, on_disk, expected);
        unlink(path);
        fi_clear_tracked_paths();
    }

    /* 21b (C1): MOVE dirty-L1.5 promotion forward rb_failed + madvise fail MUST arm WP on ghost! */
    {
        fi_reset_all();
        char path[512];
        snprintf(path, sizeof(path), "%s/fi21b_c1_move_l15.bin", dir);
        unlink(path);
        fi_track_path(path);
        tier_arena_config_t cfg = {
            .backing_path = path, .num_pages = 64, .page_size = page_size,
            .dram_budget_pages = 32, .policy = PRED_POLICY_NONE, .io_queue_depth = 16,
            .init_pattern_seed = 0x5555666677778888ULL, .materialize_pattern = 1,
            .unlink_on_close = 0, .engine_mode = TIER_ENGINE_MOVE, .num_shards = 1,
            .l15_budget_pct = 50,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi21b create failed");
        uint8_t *base = (uint8_t *)tier_arena_base(a);
        const uint64_t v1 = 0x1111222233334444ULL, v2 = 0xDEAD7777BEEF8888ULL;
        *(volatile uint64_t *)base = v1;
        for (uint64_t p = 1; p <= 20; p++) *(volatile uint64_t *)(base + p * page_size) = 0xABC00000ULL + p;
        tier_arena_stats_t st;
        tier_arena_get_stats(a, &st);
        CHECK(st.l15_puts >= 1 && st.ssd_writes == 0, "vacuous fi21b: expected dirty page 0 in L1.5");

        atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base);
        atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base + 64u * page_size);
        atomic_store(&fi_move_mid_dir, 1);
        atomic_store(&fi_move_mid_enomem_left, 1);
        atomic_store(&fi_move_rb_fail_left, 1);
        atomic_store(&fi_madv_range_lo, (uint64_t)(uintptr_t)base);
        atomic_store(&fi_madv_range_hi, (uint64_t)(uintptr_t)base + page_size);

        struct fi21_writer_arg warg = {.ptr = (volatile uint64_t *)base, .val = v2, .done = 0};
        pthread_t th;
        CHECK(pthread_create(&th, NULL, fi21_writer_thread, &warg) == 0, "fi21b pthread_create failed");
        usleep(40000);
        CHECK(atomic_load(&fi_move_rb_fail_hits) >= 1 && atomic_load(&fi_madv_range_hits) >= 1,
              "vacuous fi21b: rb_fail=%d madv=%d",
              atomic_load(&fi_move_rb_fail_hits), atomic_load(&fi_madv_range_hits));
        CHECK(atomic_load(&warg.done) == 0,
              "C1 REGRESSION (21b): writer committed V2 into un-WP'd MOVE L1.5 ghost!");
        atomic_store(&fi_madv_range_lo, 0);
        atomic_store(&fi_madv_range_hi, 0);
        CHECK(pthread_join(th, NULL) == 0 && atomic_load(&warg.done) == 1, "fi21b writer join failed");
        CHECK(tier_arena_evict_all(a) == 0, "fi21b evict_all failed");
        CHECK(tier_arena_destroy_checked(a) == 0, "fi21b destroy_checked failed");
        uint64_t on_disk = fi21_read_disk_u64(path, 0);
        CHECK(on_disk == v2, "C1 REGRESSION (21b): disk=0x%" PRIx64 " (stale V1=0x%" PRIx64 " exp V2=0x%" PRIx64 ")",
              on_disk, v1, v2);
        unlink(path);
        fi_clear_tracked_paths();
    }

    /* 21c (M1 + M5 + BUG-arch-2): Zero-FI COPY hole, PG_CLEANING hole, cancelled WB no wake storm, partial hole! */
    {
        /* (i) Zero-FI COPY whole-folio MADV_DONTNEED must NOT overwrite V1 on NVMe with zeros. */
        fi_reset_all();
        char path[512];
        snprintf(path, sizeof(path), "%s/fi21c_copy_hole.bin", dir);
        unlink(path);
        fi_track_path(path);
        tier_arena_config_t cfg = {
            .backing_path = path, .num_pages = 16, .page_size = page_size,
            .dram_budget_pages = 8, .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0,
            .io_queue_depth = 16, .unlink_on_close = 0, .engine_mode = TIER_ENGINE_COPY, .num_shards = 1,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi21c-i create failed");
        uint8_t *base = (uint8_t *)tier_arena_base(a);
        const uint64_t v1 = 0xA1A2A3A4B1B2B3B4ULL;
        *(volatile uint64_t *)base = v1;
        CHECK(tier_arena_evict_all(a) == 0, "fi21c-i evict V1 failed");
        *(volatile uint64_t *)base = 0x2222000000000000ULL;
        CHECK(__real_madvise(base, page_size, MADV_DONTNEED) == 0, "fi21c-i madvise failed");
        for (uint64_t p = 1; p < 7; p++) *(volatile uint64_t *)(base + p * page_size) = 0x2222ULL + p;
        usleep(30000);
        uint64_t rf = *(volatile uint64_t *)base;
        CHECK(tier_arena_destroy_checked(a) == 0, "fi21c-i destroy failed");
        uint64_t dv = fi21_read_disk_u64(path, 0);
        CHECK(rf == v1 && dv == v1, "M1 REGRESSION (21c-i): rf=0x%" PRIx64 " disk=0x%" PRIx64 " exp=0x%" PRIx64, rf, dv, v1);

        /* (ii) PG_CLEANING whole-folio hole + re-fault: must wait for WB CQE and reload V2 (RAM==SSD==V2). */
        fi_reset_all();
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi21c-ii create failed");
        base = (uint8_t *)tier_arena_base(a);
        atomic_store(&fi_hold_write_cqe, 1);
        const uint64_t v2 = 0xBBBBCCCCDDDDEEEEULL;
        *(volatile uint64_t *)base = v2;
        for (uint64_t p = 1; p < 7; p++) *(volatile uint64_t *)(base + p * page_size) = 0x3333ULL + p;
        usleep(70000);
        CHECK(atomic_load(&fi_held_wcqe_valid) == 1, "vacuous fi21c-ii: expected held WB CQE");
        CHECK(__real_madvise(base, page_size, MADV_DONTNEED) == 0, "fi21c-ii madvise failed");
        pthread_t rel_th;
        CHECK(pthread_create(&rel_th, NULL, fi21_release_wcqe_thread, NULL) == 0, "fi21c-ii rel thread failed");
        uint64_t ram_v = *(volatile uint64_t *)base;
        CHECK(pthread_join(rel_th, NULL) == 0, "fi21c-ii join failed");
        CHECK(tier_arena_destroy_checked(a) == 0, "fi21c-ii destroy failed");
        uint64_t disk_v = fi21_read_disk_u64(path, 0);
        CHECK(ram_v == v2 && disk_v == v2,
              "M1 REGRESSION (21c-ii): PG_CLEANING hole split-brain ram=0x%" PRIx64 " disk=0x%" PRIx64 " exp=0x%" PRIx64,
              ram_v, disk_v, v2);

        /* (iii) M5: Cancelled WB (PG_RESIDENT_DIRTY+FL_WB_IN_FLIGHT) + whole-folio hole -> NO wake storm! */
        fi_reset_all();
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi21c-iii create failed");
        base = (uint8_t *)tier_arena_base(a);
        atomic_store(&fi_hold_write_cqe, 1);
        for (uint64_t p = 0; p < 7; p++) *(volatile uint64_t *)(base + p * page_size) = 0x6600ULL + p;
        usleep(70000);
        CHECK(atomic_load(&fi_held_wcqe_valid) == 1, "vacuous fi21c-iii: expected held WB CQE");
        *(volatile uint64_t *)base = 0x6699ULL; /* Cancel PG_CLEANING -> PG_RESIDENT_DIRTY */
        CHECK(__real_madvise(base, page_size, MADV_DONTNEED) == 0, "fi21c-iii madvise failed");
        atomic_store(&fi_count_wake_addr, (uint64_t)(uintptr_t)base);
        atomic_store(&fi_count_wake_hits, 0);
        CHECK(pthread_create(&rel_th, NULL, fi21_release_wcqe_thread, NULL) == 0, "fi21c-iii rel thread failed");
        volatile uint64_t sink = *(volatile uint64_t *)base;
        (void)sink;
        CHECK(pthread_join(rel_th, NULL) == 0, "fi21c-iii join failed");
        int wakes = atomic_load(&fi_count_wake_hits);
        CHECK(wakes <= 8, "M5 REGRESSION (21c-iii): unmapped UFFDIO_WAKE storm=%d!", wakes);
        CHECK(tier_arena_destroy_checked(a) == 0, "fi21c-iii destroy failed");

        /* (iv) BUG-arch-2: Partial 4 KiB hole during PG_CLEANING promotes dirty so sp0 stays zero on reopen! */
        fi_reset_all();
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi21c-iv create failed");
        base = (uint8_t *)tier_arena_base(a);
        atomic_store(&fi_hold_write_cqe, 1);
        *(volatile uint64_t *)(base + 0) = v2;
        *(volatile uint64_t *)(base + 4096) = ~v2;
        for (uint64_t p = 1; p < 7; p++) *(volatile uint64_t *)(base + p * page_size) = 0x4444ULL + p;
        usleep(70000);
        CHECK(atomic_load(&fi_held_wcqe_valid) == 1, "vacuous fi21c-iv: expected held WB CQE");
        CHECK(__real_madvise(base, 4096u, MADV_DONTNEED) == 0, "fi21c-iv partial madvise failed");
        uint64_t sp0_z = *(volatile uint64_t *)base;
        CHECK(sp0_z == 0ULL, "fi21c-iv sp0 not zeroed");
        atomic_store(&fi_hold_write_cqe, 0);
        usleep(50000);
        CHECK(tier_arena_evict_all(a) == 0 && tier_arena_destroy_checked(a) == 0, "fi21c-iv close failed");
        CHECK(fi21_read_disk_u64(path, 0) == 0ULL && fi21_read_disk_u64(path, 4096) == ~v2,
              "BUG-arch-2 REGRESSION (21c-iv): partial hole in PG_CLEANING resurrected pre-hole bytes!");
        unlink(path);
        fi_clear_tracked_paths();
    }

    /* 21d (M2): MOVE handle_wp_move transient UFFDIO_WRITEPROTECT(0) -ENOMEM MUST NOT deadlock writer! */
    {
        fi_reset_all();
        char path[512];
        snprintf(path, sizeof(path), "%s/fi21d_m2_wp_move.bin", dir);
        unlink(path);
        fi_track_path(path);
        tier_arena_config_t cfg = {
            .backing_path = path, .num_pages = 8, .page_size = page_size,
            .dram_budget_pages = 2, .policy = PRED_POLICY_NONE, .io_queue_depth = 8,
            .unlink_on_close = 1, .engine_mode = TIER_ENGINE_MOVE, .num_shards = 1,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi21d create failed");
        uint8_t *base = (uint8_t *)tier_arena_base(a);
        atomic_store(&fi_move_arena_lo, (uint64_t)(uintptr_t)base);
        atomic_store(&fi_move_arena_hi, (uint64_t)(uintptr_t)base + 8u * page_size);
        *(volatile uint64_t *)(base + 0) = 0x1111ULL;
        *(volatile uint64_t *)(base + page_size) = 0x2222ULL;

        atomic_store(&fi_move_pin_ebusy_addr, (uint64_t)(uintptr_t)base);
        atomic_store(&fi_wp_arm_pagemap_skip_addr, (uint64_t)(uintptr_t)base);
        atomic_store(&fi_wp_disarm_enomem_left, 2); /* #1 fallback, #2 handle_wp_move */
        *(volatile uint64_t *)(base + 2u * page_size) = 0x3333ULL;
        CHECK(atomic_load(&fi_wp_disarm_enomem_hits) == 1,
              "vacuous fi21d: expected 1 fallback wp_disarm hit, got %d",
              atomic_load(&fi_wp_disarm_enomem_hits));
        atomic_store(&fi_move_pin_ebusy_addr, 0);

        struct fi21_writer_arg warg = {.ptr = (volatile uint64_t *)base, .val = 0x777788889999AAAAULL, .done = 0};
        pthread_t th;
        CHECK(pthread_create(&th, NULL, fi21_writer_thread, &warg) == 0, "fi21d pthread_create failed");
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 2;
        CHECK(pthread_timedjoin_np(th, NULL, &ts) == 0 && atomic_load(&warg.done) == 1,
              "M2 REGRESSION (21d): handle_wp_move stranded writer on transient ENOMEM!");
        CHECK(atomic_load(&fi_wp_disarm_enomem_hits) == 2, "vacuous fi21d: expected 2nd wp_disarm hit");
        CHECK(*(volatile uint64_t *)base == 0x777788889999AAAAULL, "fi21d write lost");
        tier_arena_destroy(a);
        fi_clear_tracked_paths();
    }

    /* 21e (M3): K=2 init failure MUST preserve pre-existing user file AND unlink newly created file! */
    {
        fi_reset_all();
        char path_a[512], path_b[512];
        snprintf(path_a, sizeof(path_a), "%s/fi21e_precious.dat", dir);
        snprintf(path_b, sizeof(path_b), "%s/fi21e_new_persist.bin", dir);
        unlink(path_a);
        unlink(path_b);
        fi_track_path(path_a);
        fi_track_path(path_b);

        const char *secret = "PRECIOUS_EXISTING_USER_DATASET_DO_NOT_DELETE";
        int fd = open(path_a, O_CREAT | O_TRUNC | O_WRONLY, 0600);
        CHECK(fd >= 0, "fi21e open precious failed");
        CHECK(__real_write(fd, secret, strlen(secret)) == (ssize_t)strlen(secret), "fi21e write failed");
        close(fd);

        atomic_store(&fi_pred_fail_on_call, 2);
        tier_arena_config_t cfg_a = {
            .backing_path = path_a, .num_pages = 64, .page_size = page_size,
            .dram_budget_pages = 16, .unlink_on_close = 1, .engine_mode = TIER_ENGINE_MOVE, .num_shards = 2,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg_a, &a) == -ENOMEM && a == NULL, "fi21e-a expected -ENOMEM");
        struct stat st_a;
        CHECK(stat(path_a, &st_a) == 0 && (size_t)st_a.st_size == strlen(secret),
              "M3 REGRESSION (21e-a): pre-existing user file was truncated or deleted on failed K=2 init!");
        char rbuf[64] = {0};
        fd = open(path_a, O_RDONLY);
        CHECK(fd >= 0 && __real_pread(fd, rbuf, strlen(secret), 0) == (ssize_t)strlen(secret) &&
              strcmp(rbuf, secret) == 0, "M3 REGRESSION (21e-a): pre-existing file bytes altered!");
        close(fd);
        unlink(path_a);

        fi_reset_all();
        atomic_store(&fi_pred_fail_on_call, 2);
        tier_arena_config_t cfg_b = cfg_a;
        cfg_b.backing_path = path_b;
        cfg_b.unlink_on_close = 0;
        CHECK(tier_arena_create(&cfg_b, &a) == -ENOMEM && a == NULL, "fi21e-b expected -ENOMEM");
        struct stat st_b;
        CHECK(stat(path_b, &st_b) != 0 && errno == ENOENT,
              "M3 REGRESSION (21e-b): newly created persistent file leaked after failed K=2 init!");
        fi_clear_tracked_paths();
    }

    /* 21f (BUG-arena-7b): COPY demand pages enter Q_CLEAN_GUARD, speculative prefetches enter Q_CLEAN_OLD. */
    {
        fi_reset_all();
        char path[512];
        snprintf(path, sizeof(path), "%s/fi21f_copy_lru.bin", dir);
        unlink(path);
        fi_track_path(path);
        tier_arena_config_t cfg = {
            .backing_path = path, .num_pages = 8, .page_size = page_size,
            .dram_budget_pages = 3, .policy = PRED_POLICY_READAHEAD, .max_prefetch_depth = 1,
            .io_queue_depth = 8, .materialize_pattern = 1, .init_pattern_seed = 0x42ULL,
            .unlink_on_close = 1, .engine_mode = TIER_ENGINE_COPY, .num_shards = 1,
        };
        tier_arena_t *a = NULL;
        CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "fi21f create failed");
        uint8_t *base = (uint8_t *)tier_arena_base(a);
        /* Fault 0 -> 0 in Q_CLEAN_GUARD, prefetch 1 in Q_CLEAN_OLD (2/3 resident).
         * Fault 7 (last page: no prefetch -> 3/3 resident: guard=[0,7], old=[1]).
         * Fault 6 (prefetch 7 already resident -> forces 1 eviction): MUST evict old=[1], NOT guard=[0]! */
        volatile uint64_t sink = *(volatile uint64_t *)(base + 0 * page_size);
        usleep(20000);
        sink ^= *(volatile uint64_t *)(base + 7 * page_size);
        sink ^= *(volatile uint64_t *)(base + 6 * page_size);
        tier_arena_stats_t sb, sa;
        tier_arena_get_stats(a, &sb);
        sink ^= *(volatile uint64_t *)(base + 0 * page_size);
        tier_arena_get_stats(a, &sa);
        CHECK(sa.demand_missing_faults == sb.demand_missing_faults,
              "BUG-arena-7b REGRESSION (21f): COPY evicted demand page 0 before untouched prefetch page 1!");
        sink ^= *(volatile uint64_t *)(base + 1 * page_size);
        (void)sink;
        tier_arena_get_stats(a, &sb);
        CHECK(sb.demand_missing_faults == sa.demand_missing_faults + 1u,
              "vacuous 21f: expected untouched prefetch page 1 to have been evicted");
        tier_arena_destroy(a);
        fi_clear_tracked_paths();
    }

    (void)wpp;
    printf("  [PASS] FI-21 (v0.1.1 C1/M1/M2/M3/M5/arch-2/7b): ghost-WP, COPY holes, WP-move wake, K=2 init safety, 0 wake storm\n");
}

/* ============================================================================
 * FI-22 (Finding 4): Per-page batch retry budget (80 transient -EAGAIN across
 * 80 distinct pages in 1 batch succeeds rc=0; >64 on 1 page returns -EBUSY, not -EIO)
 * ============================================================================ */
static void test_fi22_f4_batch_per_page_retries_and_ebusy(const char *dir) {
    g_current_test = "FI-22";
    alarm(30);
    fi_reset_all();

    char path[512];
    snprintf(path, sizeof(path), "%s/fi22_f4_batch_retry.bin", dir);
    fi_track_path(path);

    const size_t ps = 65536u;
    const uint64_t N = 96u;
    tier_arena_config_t cfg = {
        .backing_path = path, .num_pages = N, .page_size = ps, .dram_budget_pages = 80u,
        .policy = PRED_POLICY_NONE, .max_prefetch_depth = 0, .io_queue_depth = 32,
        .init_pattern_seed = 0xF422ULL, .materialize_pattern = 1, .unlink_on_close = 1,
        .engine_mode = TIER_ENGINE_COPY, .num_shards = 1,
    };
    tier_arena_t *a = NULL;
    CHECK(tier_arena_create(&cfg, &a) == 0 && a != NULL, "FI-22 create failed");
    uint64_t base_addr = (uint64_t)(uintptr_t)tier_arena_base(a);

    /* Phase A: 80 distinct pages in 1 batch, 1 transient EEXIST (-EAGAIN) on EACH page
     * -> 80 total retries > old 64 per-batch limit, 1 per page -> MUST succeed (rc=0)! */
    uint64_t pgs[80];
    for (uint64_t i = 0; i < 80u; i++) pgs[i] = i;
    atomic_store(&fi_copy_pure_eexist_base, base_addr);
    atomic_store(&fi_copy_pure_eexist_once_per_page, 1);
    atomic_store(&fi_copy_pure_eexist_left, 80);

    tier_prefetch_batch_t *b1 = NULL;
    CHECK(tier_arena_prefetch_batch(a, pgs, 80u, &b1) == 0 && b1 != NULL, "FI-22A submit failed");
    int rc1 = tier_arena_wait_batch(a, b1, 15ULL * 1000000000ULL);
    tier_arena_release_batch(a, b1);
    int hits_a = atomic_load(&fi_copy_pure_eexist_hits);
    CHECK(hits_a == 80, "FI-22A vacuous: expected 80 injected -EAGAIN retries, got %d", hits_a);
    CHECK(rc1 == 0, "FI-22A FAIL: 80 distinct-page retries failed with rc=%d (expected 0)", rc1);

    /* Phase B: evict all, then inject 70 consecutive transient EEXIST (-EAGAIN) on page 85
     * -> exhausts page 85's per-page 64-retry cap -> MUST return -EBUSY (NOT -EIO)! */
    fi_reset_all();
    CHECK(tier_arena_evict_all(a) == 0, "FI-22B evict_all failed");
    uint64_t single_pg = 85u;
    atomic_store(&fi_copy_pure_eexist_addr, base_addr + single_pg * ps);
    atomic_store(&fi_copy_pure_eexist_left, 70);

    tier_prefetch_batch_t *b2 = NULL;
    CHECK(tier_arena_prefetch_batch(a, &single_pg, 1u, &b2) == 0 && b2 != NULL, "FI-22B submit failed");
    int rc2 = tier_arena_wait_batch(a, b2, 15ULL * 1000000000ULL);
    tier_arena_release_batch(a, b2);
    int hits_b = atomic_load(&fi_copy_pure_eexist_hits);
    CHECK(hits_b == 65, "FI-22B vacuous: expected 65 per-page retries before exhaustion, got %d", hits_b);
    CHECK(rc2 == -EBUSY, "FI-22B FAIL: expected -EBUSY (%d) on retry exhaustion, got %d", -EBUSY, rc2);

    fi_reset_all();
    tier_arena_stats_t st;
    tier_arena_get_stats(a, &st);
    CHECK(st.io_errors == 0, "FI-22 unexpected io_errors=%" PRIu64, st.io_errors);
    CHECK(tier_arena_destroy_checked(a) == 0, "FI-22 destroy failed");
    fi_clear_tracked_paths();
    printf("  [PASS] FI-22 (Finding 4): 80 distinct-page -EAGAIN batch rc=0 (hits=%d); 65 same-page retries rc=-EBUSY (hits=%d, io_errors=0)\n",
           hits_a, hits_b);
}

int main(int argc, char **argv) {
    char default_dir[384];
    const char *dir = (argc > 1) ? argv[1] : nvfolio_default_cache_dir(default_dir, sizeof(default_dir));
    const char *only = (argc > 2) ? argv[2] : NULL;
    mkdir(dir, 0755);

    atexit(fi_cleanup_atexit);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_watchdog;
    sigaction(SIGALRM, &sa, NULL);

    printf("=== memtier Deterministic Fault-Injection Gate (dir: %s) ===\n", dir);
#define RUN_FI(tag, fn) do { if (!only || strstr((tag), only)) fn(dir); } while (0)
    RUN_FI("FI-1", test_fi1_ce1_madvise_fail_dirty_wb);
    RUN_FI("FI-2", test_fi2_ce2_persistent_destroy_reopen);
    RUN_FI("FI-3", test_fi3_ce3_madvise_fail_clean_evict);
    RUN_FI("FI-4", test_fi4_ce4_io_uring_and_slot_bitmap);
    RUN_FI("FI-5", test_fi5_ce5_uffd_wp_eagain_and_enomem);
    RUN_FI("FI-6", test_fi6_ce7_uffd_copy_partial_eexist);
    RUN_FI("FI-7", test_fi7_ce8_poll_enomem_and_write_eintr);
    RUN_FI("FI-8", test_fi8_ce14_pwrite_zero_and_nofollow);
    RUN_FI("FI-9", test_fi9_ce6_ce11_predictor_hostile);
    RUN_FI("FI-10", test_fi10_multithread_combined_fi_stress);
    RUN_FI("FI-11", test_fi11_w2_move_partial_and_mid_enomem_rollback);
    RUN_FI("FI-12", test_fi12_w2_move_ebusy_and_eexist);
    RUN_FI("FI-13", test_fi13_w2_l15_dirty_promote_and_persist);
    RUN_FI("FI-14", test_fi14_w2_k4_shards_2file_stripe_fi);
    RUN_FI("FI-15", test_fi15_b1_shard1_alloc_fail);
    RUN_FI("FI-16", test_fi16_m4_write_cqe_eio_convergence);
    RUN_FI("FI-17", test_fi17_m5_l15_drain_pwrite_eio);
    RUN_FI("FI-18", test_fi18_m6_persist_rescued_dirty_fail);
    RUN_FI("FI-19", test_fi19_r3_madv_pageout_and_pagemap_eio);
    RUN_FI("FI-20", test_fi20_r4_wp_copy_partial_unmap_no_loss);
    RUN_FI("FI-21", test_fi21_phase1_c1_m1_m2_m3_m5);
    RUN_FI("FI-22", test_fi22_f4_batch_per_page_retries_and_ebusy);
#undef RUN_FI
    alarm(0);
    fi_wcqe_free_buffers();
    printf("ALL 22 FAULT-INJECTION GATES PASSED.\n");
    return 0;
}
