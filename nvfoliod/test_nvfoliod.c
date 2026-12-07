#define _GNU_SOURCE
#include "nvfoliod.h"
#include "nvfoliod_shared.h"
#include "../predictor.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

static int g_passed = 0;
static int g_skipped = 0;
static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                   \
    do {                                                                        \
        if (!(cond)) {                                                          \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n",                          \
                    __func__, __LINE__, ##__VA_ARGS__);                         \
            g_failures++;                                                       \
        } else {                                                                \
            g_passed++;                                                         \
        }                                                                       \
    } while (0)

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* --- 1. Hostile /proc/<pid>/maps VMA whitelist tests --- */

static void test_vma_whitelist_rejects_gpu_and_unsafe(void) {
    const char *sample_maps =
        "555555554000-555555558000 r--p 00000000 103:04 99123 /usr/bin/python3\n"
        "555555558000-555555580000 r-xp 00004000 103:04 99123 /usr/bin/python3\n"
        "555555600000-555555700000 rw-p 00000000 00:00 0      [heap]\n"
        "7f0000000000-7f0001000000 rw-s 00000000 00:06 42     /dev/nvidia0\n"
        "7f0001000000-7f0002000000 rw-p 00000000 00:06 43     /dev/nvidia-uvm\n"
        "7f0002000000-7f0003000000 rw-s 00000000 00:06 44     /dev/dri/renderD128\n"
        "7f0003000000-7f0004000000 rw-p 00000000 00:00 0      [anon:cuda_pinned]\n"
        "7f0003800000-7f0003900000 rw-p 00000000 00:00 0      [anon:nvidia_uvm]\n"
        "7f0004000000-7f0005000000 rw-p 00000000 00:00 0      [anon:nvfolio_buf]\n"
        "7f0005000000-7f0006000000 rw-p 00000000 00:00 0\n"
        "7f0006000000-7f0007000000 rw-s 00000000 00:00 0\n"
        "7f0007000000-7f0008000000 ---p 00000000 00:00 0\n"
        "7f0008000000-7f0009000000 rw-p 00000000 103:04 555   /tmp/mmap_file.bin\n"
        "7f0009000000-7f000a000000 rw-p 00000000 00:01 12     /memfd:foo (deleted)\n"
        "7f000a000123-7f000a010000 rw-p 00000000 00:00 0\n"
        "7f000b000000-7f000b010000 rw-p 00000000 00:00 0[anon:smuggled]\n"
        "7ffffffde000-7ffffffff000 rw-p 00000000 00:00 0      [stack]\n"
        "ffffffffff600000-ffffffffff601000 --xp 00000000 00:00 0 [vsyscall]\n";

    FILE *fp = fmemopen((void *)sample_maps, strlen(sample_maps), "r");
    CHECK(fp != NULL, "fmemopen failed");
    nvfoliod_vma_table_t tbl;
    memset(&tbl, 0, sizeof(tbl));
    CHECK(nvfoliod_parse_maps_fp(fp, &tbl) == 0, "parse_maps failed");
    fclose(fp);

    /* Only [heap], [anon:nvfolio_buf], and pure unnamed rw-p anon should survive (3 VMAs). */
    CHECK(tbl.count == 3, "expected 3 eligible VMAs, got %zu", tbl.count);
    CHECK(tbl.truncated == 0, "expected truncated==0, got %u", tbl.truncated);
    CHECK(tbl.fingerprint != 0, "expected non-zero VMA fingerprint");

    /* Eligible ranges allowed */
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x555555600000ULL, 65536) == 1, "[heap] should be allowed");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0004000000ULL, 65536) == 1, "[anon:nvfolio_buf] allowed");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0005000000ULL, 65536) == 1, "unnamed rw-p anon allowed");

    /* Hostile / GPU / device / stack / shared / file / boundary-crossing rejected */
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0000000000ULL, 65536) == 0, "/dev/nvidia0 must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0001000000ULL, 65536) == 0, "/dev/nvidia-uvm must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0002000000ULL, 65536) == 0, "/dev/dri must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0003000000ULL, 65536) == 0, "[anon:cuda_pinned] must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0003800000ULL, 65536) == 0, "[anon:nvidia_uvm] must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0006000000ULL, 65536) == 0, "rw-s shared must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0007000000ULL, 65536) == 0, "---p guard must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0008000000ULL, 65536) == 0, "file-backed must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0009000000ULL, 65536) == 0, "memfd must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f000b000000ULL, 65536) == 0, "no-space smuggled path must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7ffffffde000ULL, 4096) == 0, "[stack] must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0004ff0000ULL, 131072) == 0, "cross-VMA span must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, UINT64_MAX - 4095ULL, 65536) == 0, "overflow must be rejected");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0005000000ULL, 0) == 0, "zero len must be rejected");

    nvfoliod_vma_table_free(&tbl);
}

/* --- 2. M16: VMA refresh cursor reset, ferror(fp) atomicity, and truncation telemetry --- */

typedef struct {
    const char *first_chunk;
    int stage;
} failing_cookie_t;

static ssize_t failing_cookie_read(void *vcookie, char *buf, size_t size) {
    failing_cookie_t *c = (failing_cookie_t *)vcookie;
    if (c->stage == 0) {
        c->stage = 1;
        size_t n = strlen(c->first_chunk);
        if (n > size) n = size;
        memcpy(buf, c->first_chunk, n);
        return (ssize_t)n;
    }
    errno = EIO;
    return -1;
}

static void test_vma_refresh_cursor_reset_and_ferror(void) {
    const char *maps_v1 =
        "7f0004000000-7f0005000000 rw-p 00000000 00:00 0\n"
        "7f0005000000-7f0006000000 rw-p 00000000 00:00 0\n";
    /* Second VMA remapped from private anon to a GPU/file-backed mapping! */
    const char *maps_v2 =
        "7f0004000000-7f0005000000 rw-p 00000000 00:00 0\n"
        "7f0005000000-7f0006000000 rw-s 00000000 00:06 42 /dev/nvidia0\n";

    nvfoliod_vma_table_t tbl;
    memset(&tbl, 0, sizeof(tbl));
    size_t vma_cur = 0;
    uint64_t off_cur = 0;
    int changed = 0;

    FILE *fp1 = fmemopen((void *)maps_v1, strlen(maps_v1), "r");
    CHECK(fp1 != NULL, "fmemopen maps_v1 failed");
    CHECK(nvfoliod_vma_refresh_from_fp(fp1, &tbl, &vma_cur, &off_cur, &changed) == 0,
          "initial VMA refresh failed");
    fclose(fp1);
    CHECK(tbl.count == 2 && changed == 1, "expected 2 VMAs and changed=1 on initial load");
    uint64_t fp_v1 = tbl.fingerprint;

    /* Advance demotion cursors into VMA #1. */
    vma_cur = 1;
    off_cur = 131072ULL;

    /* Identical refresh must preserve cursors and report changed == 0. */
    FILE *fp_same = fmemopen((void *)maps_v1, strlen(maps_v1), "r");
    CHECK(fp_same != NULL, "fmemopen maps_v1 (same) failed");
    CHECK(nvfoliod_vma_refresh_from_fp(fp_same, &tbl, &vma_cur, &off_cur, &changed) == 0,
          "no-op VMA refresh failed");
    fclose(fp_same);
    CHECK(changed == 0 && vma_cur == 1 && off_cur == 131072ULL,
          "unchanged VMA refresh must preserve cursors (changed=%d vma=%zu off=%" PRIu64 ")",
          changed, vma_cur, off_cur);

    /* Mid-stream I/O error (ferror(fp)) must return -EIO and NOT clobber existing table or cursors. */
    failing_cookie_t fc = {
        .first_chunk = "7f0004000000-7f0005000000 rw-p 00000000 00:00 0\n",
        .stage = 0,
    };
    cookie_io_functions_t iof = { .read = failing_cookie_read };
    FILE *efp = fopencookie(&fc, "r", iof);
    CHECK(efp != NULL, "fopencookie failed");
    int erc = nvfoliod_vma_refresh_from_fp(efp, &tbl, &vma_cur, &off_cur, &changed);
    fclose(efp);
    CHECK(erc == -EIO, "expected -EIO on mid-read ferror(fp), got %d", erc);
    CHECK(changed == 0 && tbl.count == 2 && tbl.fingerprint == fp_v1 &&
          vma_cur == 1 && off_cur == 131072ULL,
          "ferror(fp) must leave prior VMA table and cursors untouched (count=%zu vma=%zu)",
          tbl.count, vma_cur);

    /* Direct nvfoliod_parse_maps_fp on a failing stream must also return -EIO and leave *out intact. */
    failing_cookie_t fc2 = {
        .first_chunk = "7f0008000000-7f0009000000 rw-p 00000000 00:00 0\n",
        .stage = 0,
    };
    FILE *efp2 = fopencookie(&fc2, "r", iof);
    CHECK(efp2 != NULL, "fopencookie 2 failed");
    CHECK(nvfoliod_parse_maps_fp(efp2, &tbl) == -EIO, "nvfoliod_parse_maps_fp must detect ferror(fp)");
    fclose(efp2);
    CHECK(tbl.count == 2 && tbl.fingerprint == fp_v1,
          "nvfoliod_parse_maps_fp error must not publish partial VMA table");

    /* Remap of VMA #1 to /dev/nvidia0 must reset cursors to (0, 0) and reject 0x7f0005000000. */
    FILE *fp2 = fmemopen((void *)maps_v2, strlen(maps_v2), "r");
    CHECK(fp2 != NULL, "fmemopen maps_v2 failed");
    CHECK(nvfoliod_vma_refresh_from_fp(fp2, &tbl, &vma_cur, &off_cur, &changed) == 0,
          "remapped VMA refresh failed");
    fclose(fp2);
    CHECK(changed == 1 && vma_cur == 0 && off_cur == 0,
          "VMA layout change must reset cursors (changed=%d vma=%zu off=%" PRIu64 ")",
          changed, vma_cur, off_cur);
    CHECK(tbl.count == 1 && tbl.fingerprint != fp_v1,
          "expected 1 surviving VMA with new fingerprint (count=%zu)", tbl.count);
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0004000000ULL, 65536) == 1,
          "unchanged anon VMA should stay allowed");
    CHECK(nvfoliod_vma_allows_range(&tbl, 0x7f0005000000ULL, 65536) == 0,
          "newly remapped /dev/nvidia0 VMA MUST be rejected");

    nvfoliod_vma_table_free(&tbl);

    /* Truncation telemetry: > NVFOLIOD_MAX_VMAS eligible VMAs sets truncated=1; exact cap sets 0. */
    size_t max_lines = NVFOLIOD_MAX_VMAS + 5u;
    size_t buf_cap = max_lines * 64u;
    char *big_maps = malloc(buf_cap);
    CHECK(big_maps != NULL, "malloc big_maps failed");
    if (big_maps) {
        size_t pos = 0;
        for (size_t i = 0; i < NVFOLIOD_MAX_VMAS; i++) {
            uint64_t a = UINT64_C(0x100000000) + (uint64_t)i * UINT64_C(0x20000);
            uint64_t b = a + UINT64_C(0x10000);
            pos += (size_t)snprintf(big_maps + pos, buf_cap - pos,
                                    "%" PRIx64 "-%" PRIx64 " rw-p 00000000 00:00 0\n",
                                    a, b);
        }
        FILE *f_exact = fmemopen(big_maps, pos, "r");
        CHECK(f_exact != NULL, "fmemopen exact failed");
        CHECK(nvfoliod_parse_maps_fp(f_exact, &tbl) == 0, "parse exact NVFOLIOD_MAX_VMAS failed");
        fclose(f_exact);
        CHECK(tbl.count == NVFOLIOD_MAX_VMAS && tbl.truncated == 0,
              "exact NVFOLIOD_MAX_VMAS should not flag truncated (count=%zu trunc=%u)",
              tbl.count, tbl.truncated);

        for (size_t i = NVFOLIOD_MAX_VMAS; i < max_lines; i++) {
            uint64_t a = UINT64_C(0x100000000) + (uint64_t)i * UINT64_C(0x20000);
            uint64_t b = a + UINT64_C(0x10000);
            pos += (size_t)snprintf(big_maps + pos, buf_cap - pos,
                                    "%" PRIx64 "-%" PRIx64 " rw-p 00000000 00:00 0\n",
                                    a, b);
        }
        FILE *f_over = fmemopen(big_maps, pos, "r");
        CHECK(f_over != NULL, "fmemopen over failed");
        CHECK(nvfoliod_parse_maps_fp(f_over, &tbl) == 0, "parse >NVFOLIOD_MAX_VMAS failed");
        fclose(f_over);
        CHECK(tbl.count == NVFOLIOD_MAX_VMAS && tbl.truncated == 1,
              "expected truncated=1 when >NVFOLIOD_MAX_VMAS eligible VMAs (count=%zu trunc=%u)",
              tbl.count, tbl.truncated);
        nvfoliod_vma_table_free(&tbl);
        free(big_maps);
    }
}

/* --- 3. iovec sorting, dedup, clamping, and coalescing --- */

static void test_iov_clamping_and_coalescing(void) {
    nvfoliod_vma_t vmas[2] = {
        { 0x10000000ULL, 0x10200000ULL }, /* 2 MiB */
        { 0x10200000ULL, 0x10300000ULL }, /* adjacent separate VMA, 1 MiB */
    };
    nvfoliod_vma_table_t tbl = { .vmas = vmas, .count = 2, .cap = 2 };

    uint64_t addrs[] = {
        0x10020000ULL,
        0x10000000ULL,
        0x10010000ULL,
        0x10010000ULL, /* dup */
        0x20000000ULL, /* outside VMA -> dropped */
        0x101f0000ULL, /* last folio of VMA 0 */
        0x10200000ULL, /* first folio of VMA 1 -> must NOT coalesce across VMA boundary */
    };
    struct iovec iovs[16];
    size_t n = nvfoliod_build_clamped_iovs(&tbl, addrs, 7, 65536, 1024 * 1024, iovs, 16);
    CHECK(n == 3, "expected 3 coalesced iovs, got %zu", n);
    if (n == 3) {
        CHECK((uint64_t)(uintptr_t)iovs[0].iov_base == 0x10000000ULL && iovs[0].iov_len == 3 * 65536,
              "iov[0] mismatch: base=0x%llx len=%zu",
              (unsigned long long)(uintptr_t)iovs[0].iov_base, iovs[0].iov_len);
        CHECK((uint64_t)(uintptr_t)iovs[1].iov_base == 0x101f0000ULL && iovs[1].iov_len == 65536,
              "iov[1] mismatch (must not cross VMA boundary)");
        CHECK((uint64_t)(uintptr_t)iovs[2].iov_base == 0x10200000ULL && iovs[2].iov_len == 65536,
              "iov[2] mismatch");
    }

    n = nvfoliod_build_clamped_iovs(&tbl, addrs, 3, 65536, 131072, iovs, 16);
    CHECK(n == 2 && iovs[0].iov_len == 131072 && iovs[1].iov_len == 65536,
          "max_iov_bytes cap failed: n=%zu", n);

    nvfoliod_vma_t big_vma = { 0x20000000ULL, 0x24000000ULL }; /* 64 MiB */
    nvfoliod_vma_table_t big_tbl = { .vmas = &big_vma, .count = 1, .cap = 1 };
    uint64_t many[128];
    for (size_t i = 0; i < 128; i++) {
        many[i] = 0x20000000ULL + (i * 2u) * 65536ULL;
    }
    struct iovec big_iovs[256];
    size_t bn = nvfoliod_build_clamped_iovs(&big_tbl, many, 128, 65536, 1024 * 1024, big_iovs, 256);
    CHECK(bn == 128, "expected 128 non-contiguous iovs, got %zu", bn);
}

/* --- 4. M17 + DS3 Minor 10: Dual PSI gate, global demotion rate cap, and zero overshoot --- */

static void test_dual_psi_and_global_demote_budget(void) {
    const char *psi_zero = "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n";
    const char *psi_low  = "some avg10=0.40 avg60=0.20 avg300=0.10 total=50\n";
    const char *psi_high = "some avg10=2.50 avg60=1.20 avg300=0.50 total=999\n";
    const char *psi_eq   = "some avg10=1.00 avg60=0.00 avg300=0.00 total=10\n";
    const char *psi_bad  = "full avg10=0.00\n";
    const char *reason = NULL;

    /* Host PSI above cap MUST halt demotion even when target cgroup PSI is 0.00! */
    CHECK(nvfoliod_psi_gate_allows(psi_high, psi_zero, 1.0, &reason) == 0 &&
          strcmp(reason, "host_psi_exceeded") == 0,
          "host PSI > cap must halt demotion even with cgroup PSI=0.0 (reason=%s)",
          reason ? reason : "(null)");
    /* Cgroup PSI at/above cap must halt even when host PSI is 0.00. */
    CHECK(nvfoliod_psi_gate_allows(psi_zero, psi_eq, 1.0, &reason) == 0 &&
          strcmp(reason, "cgroup_psi_exceeded") == 0,
          "cgroup PSI >= cap must halt demotion (reason=%s)", reason ? reason : "(null)");
    /* Both below cap allowed; absent cgroup falls back cleanly to verified host PSI. */
    CHECK(nvfoliod_psi_gate_allows(psi_low, psi_zero, 1.0, &reason) == 1 &&
          strcmp(reason, "ok") == 0, "both PSI below cap should allow demotion");
    CHECK(nvfoliod_psi_gate_allows(psi_low, NULL, 1.0, &reason) == 1 &&
          strcmp(reason, "ok") == 0, "host-only PSI below cap should allow demotion");
    /* Corrupt host or cgroup PSI fails closed. */
    CHECK(nvfoliod_psi_gate_allows(psi_bad, psi_zero, 1.0, &reason) == 0 &&
          strcmp(reason, "host_psi_parse_error") == 0, "corrupt host PSI must fail closed");
    CHECK(nvfoliod_psi_gate_allows(psi_zero, psi_bad, 1.0, &reason) == 0 &&
          strcmp(reason, "cgroup_psi_parse_error") == 0, "corrupt cgroup PSI must fail closed");
    CHECK(nvfoliod_psi_gate_allows(psi_zero, psi_zero, NAN, &reason) == 0,
          "NaN psi_cap must fail closed");

    /* DS3 Minor 10: zero single-folio budget overshoot on non-multiple and sub-folio budgets. */
    nvfoliod_vma_t vma = { 0x10000000ULL, 0x11000000ULL }; /* 16 MiB */
    nvfoliod_vma_table_t tbl = { .vmas = &vma, .count = 1, .cap = 1 };
    struct iovec iovs[32];
    size_t vcur = 0;
    uint64_t ocur = 0;
    uint64_t queued = 0;

    size_t ni = nvfoliod_plan_demote_iovs(&tbl, 65536, 100000ULL, &vcur, &ocur,
                                       NULL, NULL, iovs, 32, &queued);
    CHECK(ni == 1 && queued == 65536ULL && queued <= 100000ULL,
          "non-multiple 100000 B budget must queue 65536 B with zero overshoot (ni=%zu q=%" PRIu64 ")",
          ni, queued);
    CHECK(vcur == 0 && ocur == 65536ULL, "cursor should advance exactly 1 folio (off=%" PRIu64 ")", ocur);

    ni = nvfoliod_plan_demote_iovs(&tbl, 65536, 65535ULL, &vcur, &ocur,
                                NULL, NULL, iovs, 32, &queued);
    CHECK(ni == 0 && queued == 0 && ocur == 65536ULL,
          "sub-folio budget (65535 B) must queue 0 bytes (ni=%zu q=%" PRIu64 ")", ni, queued);

    /* Global rate scaling proportional to interval_ms & round-robin cap across 64 targets. */
    uint64_t tick_100ms = nvfoliod_compute_demote_tick_bytes(16, 100);
    uint64_t tick_15ms  = nvfoliod_compute_demote_tick_bytes(16, 15);
    CHECK(tick_100ms == (16ULL * 1048576ULL * 100ULL) / 1000ULL,
          "unexpected 100ms tick budget: %" PRIu64, tick_100ms);
    CHECK(tick_15ms == (16ULL * 1048576ULL * 15ULL) / 1000ULL && tick_15ms < tick_100ms,
          "tick budget must scale proportionally with interval_ms: %" PRIu64, tick_15ms);

    const size_t n_targets = 64u;
    size_t curs_vma[64] = {0};
    uint64_t curs_off[64] = {0};
    uint64_t target_served[64] = {0};
    size_t rr_cursor = 0;

    for (int tick = 0; tick < 3; tick++) {
        uint64_t rem = (tick_100ms / 65536ULL) * 65536ULL; /* 25 folios = 1,638,400 B */
        uint64_t tick_total = 0;
        size_t start_rr = rr_cursor % n_targets;
        size_t next_rr = (start_rr + 1u) % n_targets;
        size_t alive_left = n_targets;

        for (size_t step = 0; step < n_targets && rem >= 65536ULL && alive_left > 0; step++) {
            size_t idx = (start_rr + step) % n_targets;
            uint64_t share = nvfoliod_demote_target_share(rem, 65536u, alive_left);
            alive_left--;
            uint64_t q = 0;
            size_t cnt = nvfoliod_plan_demote_iovs(&tbl, 65536u, share,
                                                &curs_vma[idx], &curs_off[idx],
                                                NULL, NULL, iovs, 32, &q);
            CHECK(cnt > 0 && q <= share && q <= rem,
                  "target %zu overshot share %" PRIu64 " (q=%" PRIu64 ")", idx, share, q);
            rem -= q;
            tick_total += q;
            target_served[idx] += q;
            next_rr = (idx + 1u) % n_targets;
        }
        rr_cursor = next_rr;
        CHECK(tick_total <= tick_100ms && tick_total == 25ULL * 65536ULL,
              "tick %d global aggregate %" PRIu64 " must stay bounded by %" PRIu64,
              tick, tick_total, tick_100ms);
    }
    /* Across 3 ticks (75 folios total) every one of the 64 targets must have been served fairly. */
    size_t served_targets = 0;
    for (size_t i = 0; i < n_targets; i++) {
        if (target_served[i] >= 65536ULL) served_targets++;
    }
    CHECK(served_targets == n_targets,
          "round-robin fairness failed: only %zu / %zu targets served across 3 ticks",
          served_targets, n_targets);
}

typedef struct {
    size_t calls;
    uint64_t allow_from_addr;
} bounded_scan_ctx_t;

static int bounded_scan_skip_cb(uint64_t folio_vaddr, void *vctx) {
    bounded_scan_ctx_t *sc = (bounded_scan_ctx_t *)vctx;
    sc->calls++;
    if (sc->allow_from_addr != 0 && folio_vaddr >= sc->allow_from_addr) {
        return 0;
    }
    return 1;
}

static void test_swap_floor_cap_and_bounded_scan(void) {
    /* 1. Swap headroom capping against min_swap_free_bytes (never overshoot floor by even 1 folio). */
    const uint64_t floor_b = 3ULL * 1024ULL * 1024ULL * 1024ULL; /* 3 GiB */
    const size_t fs = 65536u;
    const uint64_t tick_1m = 1048576ULL; /* 1 MiB */

    CHECK(nvfoliod_cap_demote_budget_swap(tick_1m, floor_b - 65536ULL, floor_b, fs) == 0,
          "swap_free < floor must cap budget to 0");
    CHECK(nvfoliod_cap_demote_budget_swap(tick_1m, floor_b, floor_b, fs) == 0,
          "swap_free == floor must cap budget to 0");
    CHECK(nvfoliod_cap_demote_budget_swap(tick_1m, floor_b + 32768ULL, floor_b, fs) == 0,
          "headroom < 1 folio (32 KiB) must cap budget to 0");
    CHECK(nvfoliod_cap_demote_budget_swap(tick_1m, floor_b + 2ULL * fs + 12000ULL, floor_b, fs) ==
              2ULL * fs,
          "headroom 2*64K + 12K must cap tick_budget to exactly 128 KiB");
    CHECK(nvfoliod_cap_demote_budget_swap(2ULL * fs + 4096ULL, floor_b + 10ULL * fs, floor_b, fs) ==
              2ULL * fs,
          "abundant swap headroom must still respect folio-aligned tick_budget");
    CHECK(nvfoliod_cap_demote_budget_swap(tick_1m, floor_b + 10ULL * fs, floor_b, 0u) == 0,
          "folio_size==0 must return 0");

    /* 2. Bounded scan cap inside nvfoliod_plan_demote_iovs() on a 64 GiB all-skipped VMA. */
    const uint64_t base = UINT64_C(0x100000000);
    const uint64_t span = UINT64_C(64) * 1024ULL * 1024ULL * 1024ULL; /* 64 GiB = 1,048,576 folios */
    nvfoliod_vma_t huge_vma = { base, base + span };
    nvfoliod_vma_table_t huge_tbl = { .vmas = &huge_vma, .count = 1, .cap = 1 };

    struct iovec iovs[32];
    size_t vcur = 0;
    uint64_t ocur = 0;
    uint64_t queued = 0;
    bounded_scan_ctx_t sctx = { .calls = 0, .allow_from_addr = 0 };

    size_t ni = nvfoliod_plan_demote_iovs(&huge_tbl, fs, 16ULL * 1024ULL * 1024ULL,
                                       &vcur, &ocur, bounded_scan_skip_cb, &sctx,
                                       iovs, 32u, &queued);
    CHECK(ni == 0 && queued == 0, "all-skipped scan should queue 0 folios (ni=%zu q=%" PRIu64 ")",
          ni, queued);
    CHECK(sctx.calls == NVFOLIOD_MAX_DEMOTE_SCAN_FOLIOS,
          "expected scan capped at %u folios (not 1,048,576), got %zu",
          NVFOLIOD_MAX_DEMOTE_SCAN_FOLIOS, sctx.calls);
    uint64_t expected_off = (uint64_t)NVFOLIOD_MAX_DEMOTE_SCAN_FOLIOS * (uint64_t)fs;
    CHECK(vcur == 0 && ocur == expected_off,
          "cursor must advance to %" PRIu64 " after bounded scan (vcur=%zu ocur=%" PRIu64 ")",
          expected_off, vcur, ocur);

    /* Next tick must resume right where the bounded scan paused and demote eligible folios. */
    sctx.calls = 0;
    sctx.allow_from_addr = base + expected_off;
    ni = nvfoliod_plan_demote_iovs(&huge_tbl, fs, 2ULL * fs,
                                &vcur, &ocur, bounded_scan_skip_cb, &sctx,
                                iovs, 32u, &queued);
    CHECK(ni == 1 && queued == 2ULL * fs && sctx.calls == 2u,
          "resumed scan should immediately queue 2 folios at resume point (ni=%zu q=%" PRIu64 " calls=%zu)",
          ni, queued, sctx.calls);
    CHECK((uint64_t)(uintptr_t)iovs[0].iov_base == base + expected_off &&
          iovs[0].iov_len == 2ULL * fs,
          "resumed iov base/len mismatch");
    CHECK(ocur == expected_off + 2ULL * fs, "resumed cursor offset mismatch");
}

/* --- 5. DS3 Minors 9 & 12: Idle prefetch monotonic TTL + intra-folio non-inflation --- */

static void test_pf_idle_ttl_and_intra_folio_separation(void) {
    nvfoliod_pf_tracker_t tr;
    nvfoliod_stats_t st;
    memset(&tr, 0, sizeof(tr));
    memset(&st, 0, sizeof(st));

    const uint64_t t0 = 1000000000ULL;
    const uint64_t ttl = NVFOLIOD_PF_TTL_NS;
    const uint64_t spec_addr = 0x40000000ULL;
    const uint64_t intra_addr = 0x50000000ULL;
    const uint64_t hit_addr = 0x60000000ULL;

    /* 1. Speculative prefetch on an idle target (tr.seq stays constant!) expires by monotonic TTL. */
    nvfoliod_pf_record_issued(&tr, 16u, spec_addr, 101u, t0, ttl, 0u, &st, NULL);
    CHECK(st.prefetch_folios_issued == 1 && st.intra_folio_completions == 0 && st.prefetch_wasted == 0,
          "speculative issue accounting wrong");
    CHECK(nvfoliod_pf_is_recent(&tr, 16u, spec_addr, t0 + ttl, ttl) == 1,
          "slot at exact TTL boundary should still be recent");
    nvfoliod_pf_expire_idle(&tr, t0 + ttl, ttl, &st, NULL);
    CHECK(st.prefetch_wasted == 0, "slot at exact TTL boundary must not expire yet");

    /* 1 ns past TTL with ZERO seq progress -> unshielded immediately and wasted on idle sweep. */
    CHECK(nvfoliod_pf_is_recent(&tr, 16u, spec_addr, t0 + ttl + 1ULL, ttl) == 0,
          "idle slot past monotonic TTL must no longer be recent (blocks demotion otherwise)");
    nvfoliod_pf_expire_idle(&tr, t0 + ttl + 1ULL, ttl, &st, NULL);
    CHECK(st.prefetch_wasted == 1, "idle sweep must account expired speculative slot as wasted");
    /* Repeated idle sweep must not double-count. */
    nvfoliod_pf_expire_idle(&tr, t0 + ttl + 1000ULL, ttl, &st, NULL);
    CHECK(st.prefetch_wasted == 1, "repeated idle sweep must not double-count waste");

    /* 2. Demand-miss intra-folio completion MUST NOT inflate prefetch_hits or prefetch_wasted. */
    nvfoliod_pf_record_issued(&tr, 16u, intra_addr, 101u, t0, ttl, 1u, &st, NULL);
    CHECK(st.intra_folio_completions == 1 && st.prefetch_folios_issued == 1,
          "intra-folio completion must increment intra_folio_completions only");
    CHECK(nvfoliod_pf_is_recent(&tr, 16u, intra_addr, t0 + 1000ULL, ttl) == 1,
          "fresh intra-folio completion should remain shielded briefly");
    int was_pf = nvfoliod_pf_lookup_hit(&tr, 16u, intra_addr, t0 + 2000ULL, ttl, &st, NULL);
    CHECK(was_pf == 0 && st.prefetch_hits == 0,
          "intra-folio completion MUST NOT return was_prefetched=1 or inflate prefetch_hits (was=%d hits=%" PRIu64 ")",
          was_pf, st.prefetch_hits);
    nvfoliod_pf_expire_idle(&tr, t0 + ttl + 5ULL, ttl, &st, NULL);
    CHECK(st.prefetch_wasted == 1,
          "expired intra-folio completion MUST NOT inflate prefetch_wasted (got %" PRIu64 ")",
          st.prefetch_wasted);

    /* 3. Genuine speculative hit increments prefetch_hits exactly once and never wastes on expiry. */
    nvfoliod_pf_record_issued(&tr, 16u, hit_addr, 102u, t0, ttl, 0u, &st, NULL);
    CHECK(nvfoliod_pf_lookup_hit(&tr, 16u, hit_addr, t0 + 1000ULL, ttl, &st, NULL) == 1 &&
          st.prefetch_hits == 1, "genuine speculative hit must increment prefetch_hits");
    CHECK(nvfoliod_pf_lookup_hit(&tr, 16u, hit_addr, t0 + 2000ULL, ttl, &st, NULL) == 1 &&
          st.prefetch_hits == 1, "second lookup on hit slot must not double-count prefetch_hits");
    nvfoliod_pf_expire_idle(&tr, t0 + ttl + 5ULL, ttl, &st, NULL);
    CHECK(st.prefetch_wasted == 1, "already-hit slot must not count as wasted upon expiry");
}

/* --- 6. Depth-64 predictor integration under ASan/UBSan (M9 guard) --- */

static void test_predictor_depth64_asan(void) {
    uint64_t num_pages = 1ULL << (57u - 16u);
    predictor_t *pred = predictor_create(PRED_POLICY_HYBRID_H4, num_pages, 64u, 16u);
    CHECK(pred != NULL, "predictor_create(depth=64) failed");
    if (!pred) return;

    /* Exact 64-element heap buffer catches any 1-byte OOB write under ASan; canaries catch under -O3. */
    uint64_t *heap_preds = malloc(64u * sizeof(uint64_t));
    CHECK(heap_preds != NULL, "malloc heap_preds failed");
    struct {
        uint64_t pre_canary;
        uint64_t buf[64];
        uint64_t post_canary;
    } guarded;
    const uint64_t CANARY = 0xdeadbeefcafebabeULL;
    guarded.pre_canary = CANARY;
    guarded.post_canary = CANARY;

    nvfoliod_vma_t vma = { 0x10000000ULL, 0x20000000ULL };
    nvfoliod_vma_table_t tbl = { .vmas = &vma, .count = 1, .cap = 1 };

    size_t max_seen = 0;
    const uint64_t base_idx = 0x10000000ULL >> 16u;
    /* Period-7 delta chain (exceeds stride period_k<=4 so Tier-1 DCPT owns it) with a secondary
     * branch after (+2, +5) so d2 has c2 >= 2 when Pythia bandit explores arm 7 (dual-branch 64). */
    const int64_t main_deltas[7] = { 2, 5, 11, 3, 7, 13, 19 };
    uint64_t cur = base_idx;
    uint64_t lin = base_idx;

    for (uint32_t step = 0; step < 1024u; step++) {
        int64_t d = main_deltas[step % 7u];
        if ((step % 7u) == 2u && ((step / 7u) % 5u) == 0u) {
            d = 17; /* Alternate branch after (+2, +5) -> populates d2 with c2 >= 2 */
        }
        cur += (uint64_t)d;
        size_t n1 = predictor_observe_tid(pred, 77u, cur, (step & 1u), heap_preds, 64u);
        CHECK(n1 <= 64u, "predictor_observe_tid(depth=64) returned n=%zu > 64", n1);
        if (n1 > max_seen) max_seen = n1;

        lin += 1ULL;
        size_t n2 = predictor_observe_tid(pred, 88u, lin, 0, guarded.buf, 64u);
        CHECK(n2 <= 64u, "guarded predictor_observe_tid returned n=%zu > 64", n2);
        CHECK(guarded.pre_canary == CANARY && guarded.post_canary == CANARY,
              "stack canary corrupted at step %u!", step);
        if (n2 > max_seen) max_seen = n2;

        /* Positive feedback drives Pythia bandit up to full depth=64 + dual_branch arm 7. */
        if ((step % 3u) == 0u) {
            predictor_feedback_tid(pred, 77u, 1);
            predictor_feedback_tid(pred, 88u, 1);
        }

        if (n1 > 0 && (step & 31u) == 0u) {
            uint64_t addrs[64];
            for (size_t i = 0; i < n1; i++) addrs[i] = heap_preds[i] << 16u;
            struct iovec iovs[64];
            size_t ni = nvfoliod_build_clamped_iovs(&tbl, addrs, n1, 65536u, 1024u * 1024u, iovs, 64u);
            CHECK(ni <= 64u, "clamped iovs out of range: %zu", ni);
        }
    }
    predictor_stats_t pstats;
    predictor_get_stats(pred, &pstats);
    CHECK(pstats.dcpt_predictions > 0, "depth-64 test must exercise Tier-1 DCPT (got 0)");
    CHECK(max_seen == 64u, "expected depth-64 test to reach full 64 predictions, got %zu", max_seen);

    free(heap_preds);
    predictor_destroy(pred);
}

/* --- 7. Hostile PSI, SwapFree, cgroup traversal, start_ticks, and CLI parsers --- */

static void test_parsers_hostile_boundaries(void) {
    double v = -1.0;
    CHECK(nvfoliod_parse_psi_some_avg10("some avg10=0.42 avg60=1.20 avg300=0.00 total=123\n", &v) == 0 &&
          fabs(v - 0.42) < 1e-9, "valid PSI parse failed");
    CHECK(nvfoliod_parse_psi_some_avg10("full avg10=0.10\n", &v) != 0, "missing 'some' must fail");
    CHECK(nvfoliod_parse_psi_some_avg10("some avg10=NaN avg60=0.0\n", &v) != 0, "NaN PSI must fail");
    CHECK(nvfoliod_parse_psi_some_avg10("some avg10=inf avg60=0.0\n", &v) != 0, "Inf PSI must fail");
    CHECK(nvfoliod_parse_psi_some_avg10("some avg10=-0.1 avg60=0.0\n", &v) != 0, "negative PSI must fail");
    CHECK(nvfoliod_parse_psi_some_avg10("some avg10=1.5bad\n", &v) != 0, "trailing junk PSI must fail");
    CHECK(nvfoliod_parse_psi_some_avg10("some avg10=\n", &v) != 0, "empty PSI must fail");

    uint64_t sb = 0;
    CHECK(nvfoliod_parse_swap_free_bytes("MemTotal: 1000 kB\nSwapFree: 4096 kB\n", &sb) == 0 &&
          sb == 4096ULL * 1024ULL, "valid SwapFree failed");
    CHECK(nvfoliod_parse_swap_free_bytes("SwapFree: -100 kB\n", &sb) != 0, "negative SwapFree must fail");
    CHECK(nvfoliod_parse_swap_free_bytes("SwapFree: abc kB\n", &sb) != 0, "non-numeric SwapFree must fail");
    CHECK(nvfoliod_parse_swap_free_bytes("SwapFree: 4096bad\n", &sb) != 0, "trailing junk SwapFree must fail");
    CHECK(nvfoliod_parse_swap_free_bytes("SwapFree: 4096 MB\n", &sb) != 0, "wrong unit SwapFree must fail");
    CHECK(nvfoliod_parse_swap_free_bytes("SwapFree: 4096.5 kB\n", &sb) != 0, "float SwapFree must fail");
    CHECK(nvfoliod_parse_swap_free_bytes("SwapFree: 4096 kBextra\n", &sb) != 0, "suffix junk SwapFree must fail");
    CHECK(nvfoliod_parse_swap_free_bytes("SwapFree: 99999999999999999999 kB\n", &sb) != 0, "overflow SwapFree must fail");
    CHECK(nvfoliod_parse_swap_free_bytes("MemTotal: 1000 kB\n", &sb) != 0, "missing SwapFree must fail");

    CHECK(nvfoliod_gib_to_bytes_saturated(1e12) == UINT64_MAX, "1e12 GiB must saturate to UINT64_MAX");
    CHECK(nvfoliod_gib_to_bytes_saturated(INFINITY) == 0, "Inf GiB returns 0");
    CHECK(nvfoliod_gib_to_bytes_saturated(NAN) == 0, "NaN GiB returns 0");
    CHECK(nvfoliod_gib_to_bytes_saturated(3.0) == 3ULL * 1024ULL * 1024ULL * 1024ULL, "3.0 GiB exact");

    char pbuf[128];
    CHECK(nvfoliod_resolve_cgroup_psi_path("0::/user.slice/app.scope\n", pbuf, sizeof(pbuf)) == 0 &&
          strcmp(pbuf, "/sys/fs/cgroup/user.slice/app.scope/memory.pressure") == 0,
          "valid cgroup PSI resolve failed");
    CHECK(nvfoliod_resolve_cgroup_psi_path("0::/user.slice/../../etc\n", pbuf, sizeof(pbuf)) != 0,
          "path traversal must fail");
    CHECK(nvfoliod_resolve_cgroup_psi_path("0::relative/path\n", pbuf, sizeof(pbuf)) != 0,
          "relative cgroup path must fail");

    /* Deep (>512 byte) systemd/container cgroup v2 path must resolve cleanly into 4096-byte buffer. */
    {
        char deep_cg[1024];
        size_t pos = (size_t)snprintf(deep_cg, sizeof(deep_cg), "0::/kubepods.slice");
        for (int k = 0; k < 20 && pos + 40 < sizeof(deep_cg); k++) {
            pos += (size_t)snprintf(deep_cg + pos, sizeof(deep_cg) - pos,
                                    "/nested-workload-segment-%02d.slice", k);
        }
        snprintf(deep_cg + pos, sizeof(deep_cg) - pos, "/app-worker.scope\n");
        CHECK(strlen(deep_cg) > 600u, "test deep cgroup string should exceed 600 bytes");

        char small_out[512];
        CHECK(nvfoliod_resolve_cgroup_psi_path(deep_cg, small_out, sizeof(small_out)) == -ENAMETOOLONG,
              "512-byte buffer must reject >600-byte cgroup path with -ENAMETOOLONG");

        char deep_out[4096];
        int drc = nvfoliod_resolve_cgroup_psi_path(deep_cg, deep_out, sizeof(deep_out));
        size_t dlen = strlen(deep_out);
        CHECK(drc == 0 && dlen > 600u &&
              strncmp(deep_out, "/sys/fs/cgroup/kubepods.slice/", 30) == 0 &&
              dlen >= 16u && strcmp(deep_out + dlen - 16u, "/memory.pressure") == 0,
              "4096-byte buffer must cleanly resolve deep >512-byte cgroup PSI path (rc=%d len=%zu)",
              drc, dlen);
    }

    uint64_t ticks = 0;
    CHECK(nvfoliod_read_proc_start_ticks(getpid(), &ticks) == 0 && ticks > 0, "self start_ticks failed");
    CHECK(nvfoliod_read_proc_start_ticks(0, &ticks) != 0, "pid 0 must fail");
    CHECK(nvfoliod_read_proc_start_ticks(-1, &ticks) != 0, "pid -1 must fail");

    /* Invalid nvfoliod_run configs rejected loudly without BPF side effects */
    nvfoliod_config_t bad;
    memset(&bad, 0, sizeof(bad));
    CHECK(nvfoliod_run(&bad, NULL) == -EINVAL, "empty config must return -EINVAL");

    bad.bpf_obj_path = "./nvfoliod_bpf.o";
    bad.folio_shift = 16;
    bad.max_prefetch_depth = 16;
    bad.num_pids = 2;
    bad.pids[0] = 999999;
    bad.pids[1] = 999999;
    CHECK(nvfoliod_run(&bad, NULL) == -EINVAL, "duplicate PID must return -EINVAL");

    bad.num_pids = 1;
    bad.pids[0] = getpid();
    CHECK(nvfoliod_run(&bad, NULL) == -EINVAL, "self PID must return -EINVAL");

    bad.pids[0] = 999999;
    bad.demote_cold_mb = 16;
    bad.psi_cap_avg10 = NAN;
    bad.min_swap_free_gib = 3.0;
    CHECK(nvfoliod_run(&bad, NULL) == -EINVAL, "NaN psi_cap must return -EINVAL");

    bad.psi_cap_avg10 = 1.0;
    bad.min_swap_free_gib = -1.0;
    CHECK(nvfoliod_run(&bad, NULL) == -EINVAL, "negative min_swap_free_gib must return -EINVAL");

    bad.min_swap_free_gib = 3.0;
    bad.psi_cap_avg10 = 101.0;
    CHECK(nvfoliod_run(&bad, NULL) == -EINVAL, "psi_cap > 100 must return -EINVAL");

    bad.psi_cap_avg10 = 1.0;
    bad.demote_interval_ms = UINT32_MAX;
    CHECK(nvfoliod_run(&bad, NULL) == -EINVAL, "demote_interval_ms > 5000 must return -EINVAL");

    bad.demote_interval_ms = 100;
    bad.table_bits = 5;
    CHECK(nvfoliod_run(&bad, NULL) == -EINVAL, "table_bits < 10 must return -EINVAL");

    /* DS3 Minor 14: signal handlers MUST be restored on early nvfoliod_run failure. */
    {
        struct sigaction prev_int, prev_term, check_int, check_term, ign;
        memset(&ign, 0, sizeof(ign));
        ign.sa_handler = SIG_IGN;
        CHECK(sigaction(SIGINT, &ign, &prev_int) == 0, "set test SIGINT failed");
        CHECK(sigaction(SIGTERM, &ign, &prev_term) == 0, "set test SIGTERM failed");

        nvfoliod_config_t missing_bpf;
        memset(&missing_bpf, 0, sizeof(missing_bpf));
        missing_bpf.bpf_obj_path = "/nonexistent/nvfoliod_missing_bpf.o";
        missing_bpf.folio_shift = 16;
        missing_bpf.max_prefetch_depth = 16;
        missing_bpf.table_bits = 16;
        missing_bpf.num_pids = 1;
        missing_bpf.pids[0] = 999999;
        int mrc = nvfoliod_run(&missing_bpf, NULL);
        CHECK(mrc < 0, "missing BPF object must fail (rc=%d)", mrc);

        CHECK(sigaction(SIGINT, NULL, &check_int) == 0 && check_int.sa_handler == SIG_IGN,
              "SIGINT handler was not restored after nvfoliod_run failure");
        CHECK(sigaction(SIGTERM, NULL, &check_term) == 0 && check_term.sa_handler == SIG_IGN,
              "SIGTERM handler was not restored after nvfoliod_run failure");

        (void)sigaction(SIGINT, &prev_int, NULL);
        (void)sigaction(SIGTERM, &prev_term, NULL);
    }

    if (access("./nvfoliod", X_OK) == 0) {
        const char *bad_cmds[3][6] = {
            {"./nvfoliod", "--pid", "999999", "--min-swap-free-gib", "", NULL},
            {"./nvfoliod", "--pid", "999999", "--demote-cold-mb", "", NULL},
            {"./nvfoliod", "--pid", "999999", "--psi-cap", "105", NULL},
        };
        for (int c = 0; c < 3; c++) {
            pid_t p = fork();
            if (p == 0) {
                int devnull = open("/dev/null", O_WRONLY);
                if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
                execv("./nvfoliod", (char *const *)bad_cmds[c]);
                _exit(127);
            }
            int st = 0;
            waitpid(p, &st, 0);
            CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 2,
                  "bad CLI case %d should exit 2 (got status=%d)", c, st);
        }
    }

    char long_maps[2048];
    int pfx = snprintf(long_maps, sizeof(long_maps),
                       "7f1000000000-7f1001000000 rw-p 00000000 00:00 0 [anon:");
    for (int i = pfx; i < 1100; i++) long_maps[i] = 'a';
    snprintf(long_maps + 1100, sizeof(long_maps) - 1100,
             "]\n7f2000000000-7f2001000000 rw-p 00000000 00:00 0\n");
    FILE *lfp = fmemopen(long_maps, strlen(long_maps), "r");
    CHECK(lfp != NULL, "fmemopen long_maps failed");
    nvfoliod_vma_table_t ltbl;
    memset(&ltbl, 0, sizeof(ltbl));
    CHECK(nvfoliod_parse_maps_fp(lfp, &ltbl) == 0, "parse long_maps failed");
    fclose(lfp);
    CHECK(ltbl.count == 1 && ltbl.vmas[0].start == 0x7f2000000000ULL,
          "overlong maps line should be skipped fail-closed while preserving next line (count=%zu)",
          ltbl.count);
    nvfoliod_vma_table_free(&ltbl);
}

/* --- 8. Live Isolated End-to-End BPF + process_madvise Tests --- */

typedef struct {
    long majflt;
    long minflt;
    uint64_t checksum;
} worker_result_t;

static void wait_paged_out(void *addr, size_t len) {
    size_t npg = len / 4096u;
    unsigned char *vec = malloc(npg);
    if (!vec) return;
    for (int attempt = 0; attempt < 50; attempt++) {
        if (mincore(addr, len, vec) == 0) {
            size_t res = 0;
            for (size_t i = 0; i < npg; i++) res += (vec[i] & 1u);
            if (res == 0) break;
        }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 10000000L };
        nanosleep(&ts, NULL);
    }
    free(vec);
}

static uint64_t run_swap_pattern(uint64_t *arena,
                                 size_t num_folios,
                                 size_t folio_bytes,
                                 int mode,
                                 uint32_t compute_iters) {
    size_t wpf = folio_bytes / sizeof(uint64_t);
    uint64_t acc = 0;
    uint64_t *order = malloc(num_folios * sizeof(uint64_t));
    if (!order) _exit(99);
    if (mode == 0) {
        for (size_t i = 0; i < num_folios; i++) order[i] = i;
    } else {
        for (size_t i = 0; i < num_folios; i++) order[i] = (i * 7u) % num_folios;
    }
    for (size_t i = 0; i < num_folios; i++) {
        uint64_t *pg = arena + order[i] * wpf;
        for (size_t w = 0; w < wpf; w += 8) {
            acc += pg[w] * 3ULL + 1ULL;
        }
        uint64_t x = acc ^ i;
        for (uint32_t c = 0; c < compute_iters; c++) {
            x = (x * 6364136223846793005ULL + 1442695040888963407ULL) ^ (x >> 17);
        }
        acc += x;
    }
    free(order);
    return acc;
}

static int run_isolated_e2e_case(int with_nvfoliod,
                                 int demote_cold,
                                 size_t arena_mib,
                                 worker_result_t *out_res,
                                 char *nvfoliod_json_out,
                                 size_t json_cap) {
    int go_pipe[2], done_pipe[2], ready_pipe[2], json_pipe[2];
    if (pipe(go_pipe) != 0 || pipe(done_pipe) != 0 ||
        pipe(ready_pipe) != 0 || pipe(json_pipe) != 0) return -1;

    pid_t worker = fork();
    if (worker < 0) return -1;
    if (worker == 0) {
        close(go_pipe[1]);
        close(done_pipe[0]);
        close(ready_pipe[0]);
        close(ready_pipe[1]);
        close(json_pipe[0]);
        close(json_pipe[1]);

        size_t folio_bytes = 65536;
        size_t total_bytes = arena_mib * 1024ULL * 1024ULL;
        size_t num_folios = total_bytes / folio_bytes;
        uint64_t *arena = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        void *unsafe_vma = mmap(NULL, 65536, PROT_READ, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (arena == MAP_FAILED || unsafe_vma == MAP_FAILED) _exit(90);

        uint64_t rng = 0x123456789abcdef0ULL;
        size_t wpf = folio_bytes / sizeof(uint64_t);
        for (size_t f = 0; f < num_folios; f++) {
            uint64_t *pg = arena + f * wpf;
            for (size_t w = 0; w < wpf; w += 8) {
                pg[w] = splitmix64(&rng);
            }
        }
        if (madvise(arena, total_bytes, MADV_PAGEOUT) != 0) _exit(91);
        wait_paged_out(arena, total_bytes);

        char ok = '1';
        if (write(done_pipe[1], &ok, 1) != 1) _exit(92);
        char go = 0;
        if (read(go_pipe[0], &go, 1) != 1) _exit(93);

        struct rusage r0, r1;
        getrusage(RUSAGE_SELF, &r0);
        uint64_t c1 = run_swap_pattern(arena, num_folios, folio_bytes, 0, 20000);
        if (madvise(arena, total_bytes, MADV_PAGEOUT) != 0) _exit(94);
        wait_paged_out(arena, total_bytes);
        uint64_t c2 = run_swap_pattern(arena, num_folios, folio_bytes, 1, 20000);
        getrusage(RUSAGE_SELF, &r1);
        if (demote_cold) {
            /* Keep isolated worker alive briefly so multiple global-rate demote ticks execute. */
            struct timespec ts = { .tv_sec = 0, .tv_nsec = 80000000L }; /* 80 ms */
            nanosleep(&ts, NULL);
        }

        worker_result_t wr = {
            .majflt = r1.ru_majflt - r0.ru_majflt,
            .minflt = r1.ru_minflt - r0.ru_minflt,
            .checksum = c1 ^ c2,
        };
        if (write(done_pipe[1], &wr, sizeof(wr)) != (ssize_t)sizeof(wr)) _exit(95);
        munmap(arena, total_bytes);
        munmap(unsafe_vma, 65536);
        _exit(0);
    }

    close(go_pipe[0]);
    close(done_pipe[1]);

    char paged_ok = 0;
    if (read(done_pipe[0], &paged_ok, 1) != 1) {
        close(ready_pipe[0]); close(ready_pipe[1]);
        close(json_pipe[0]); close(json_pipe[1]);
        close(go_pipe[1]); close(done_pipe[0]);
        kill(worker, SIGKILL);
        waitpid(worker, NULL, 0);
        return -1;
    }

    pid_t daemon_pid = -1;
    if (with_nvfoliod) {
        daemon_pid = fork();
        if (daemon_pid == 0) {
            close(ready_pipe[0]);
            close(json_pipe[0]);
            dup2(ready_pipe[1], STDERR_FILENO);
            dup2(json_pipe[1], STDOUT_FILENO);
            close(ready_pipe[1]);
            close(json_pipe[1]);
            char pid_str[32];
            snprintf(pid_str, sizeof(pid_str), "%d", (int)worker);
            if (demote_cold) {
                execl("./nvfoliod", "./nvfoliod", "--pid", pid_str, "--bpf", "./nvfoliod_bpf.o",
                      "--folio-kb", "64", "--depth", "32",
                      "--demote-cold-mb", "64", "--demote-mode", "cold",
                      "--demote-interval-ms", "15", "--psi-cap", "100.0",
                      "--ready", "--json", (char *)NULL);
            } else {
                execl("./nvfoliod", "./nvfoliod", "--pid", pid_str, "--bpf", "./nvfoliod_bpf.o",
                      "--folio-kb", "64", "--depth", "32", "--ready", "--json", (char *)NULL);
            }
            _exit(127);
        }
        close(ready_pipe[1]);
        close(json_pipe[1]);

        /* DS3 Minor 13: READY\n arrives on stderr so stdout remains pure valid JSON. */
        FILE *err_fp = fdopen(ready_pipe[0], "r");
        FILE *out_fp = fdopen(json_pipe[0], "r");
        char line[1024];
        int got_ready = 0;
        while (err_fp && fgets(line, sizeof(line), err_fp) != NULL) {
            if (strcmp(line, "READY\n") == 0 || strcmp(line, "READY") == 0) {
                got_ready = 1;
                break;
            }
        }
        if (!got_ready) {
            if (err_fp) fclose(err_fp);
            if (out_fp) fclose(out_fp);
            close(go_pipe[1]); close(done_pipe[0]);
            kill(worker, SIGKILL);
            kill(daemon_pid, SIGKILL);
            waitpid(worker, NULL, 0);
            waitpid(daemon_pid, NULL, 0);
            return -2;
        }

        char go = 'G';
        if (write(go_pipe[1], &go, 1) != 1) {
            if (out_fp) fclose(out_fp);
            if (err_fp) fclose(err_fp);
            close(go_pipe[1]); close(done_pipe[0]);
            kill(worker, SIGKILL);
            kill(daemon_pid, SIGTERM);
            waitpid(worker, NULL, 0);
            waitpid(daemon_pid, NULL, 0);
            return -3;
        }

        ssize_t nr = read(done_pipe[0], out_res, sizeof(*out_res));
        int wst = 0;
        waitpid(worker, &wst, 0);

        int dst = 0;
        if (nvfoliod_json_out && json_cap > 0) nvfoliod_json_out[0] = '\0';
        if (out_fp) {
            if (fgets(line, sizeof(line), out_fp) != NULL && nvfoliod_json_out) {
                snprintf(nvfoliod_json_out, json_cap, "%s", line);
            }
            fclose(out_fp);
        }
        if (err_fp) {
            while (fgets(line, sizeof(line), err_fp) != NULL) {}
            fclose(err_fp);
        }
        waitpid(daemon_pid, &dst, 0);
        close(go_pipe[1]);
        close(done_pipe[0]);
        if (nr != (ssize_t)sizeof(*out_res) || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) return -4;
        if (!WIFEXITED(dst) || WEXITSTATUS(dst) != 0) return -5;
        return 0;
    } else {
        close(ready_pipe[0]); close(ready_pipe[1]);
        close(json_pipe[0]); close(json_pipe[1]);
        char go = 'G';
        if (write(go_pipe[1], &go, 1) != 1) {
            close(go_pipe[1]); close(done_pipe[0]);
            kill(worker, SIGKILL);
            waitpid(worker, NULL, 0);
            return -3;
        }
        ssize_t nr = read(done_pipe[0], out_res, sizeof(*out_res));
        int wst = 0;
        waitpid(worker, &wst, 0);
        close(go_pipe[1]);
        close(done_pipe[0]);
        if (nr != (ssize_t)sizeof(*out_res) || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) return -4;
        return 0;
    }
}

static int count_lingering_nvfoliod_bpf_progs(void) {
    FILE *fp = popen("/usr/sbin/bpftool prog show 2>/dev/null | grep -c nvfoliod_do_swap_page || true", "r");
    if (!fp) return -1;
    int cnt = -1;
    if (fscanf(fp, "%d", &cnt) != 1) cnt = -1;
    pclose(fp);
    return cnt;
}

static void test_live_e2e_and_teardown(void) {
    worker_result_t base = {0}, nvf = {0}, demote = {0};
    char json1[1024] = {0}, json2[1024] = {0};

    int rc0 = run_isolated_e2e_case(0, 0, 32, &base, NULL, 0);
    CHECK(rc0 == 0, "baseline isolated swap run failed: rc=%d", rc0);

    int rc1 = run_isolated_e2e_case(1, 0, 32, &nvf, json1, sizeof(json1));
    CHECK(rc1 == 0, "nvfoliod isolated swap run failed: rc=%d", rc1);

    printf("  [E2E 32 MiB seq+stride7] baseline: majflt=%ld minflt=%ld | nvfoliod: majflt=%ld minflt=%ld\n",
           base.majflt, base.minflt, nvf.majflt, nvf.minflt);
    printf("  [E2E nvfoliod JSON] %s", json1[0] ? json1 : "(empty)\n");

    CHECK(base.checksum == nvf.checksum, "data checksum mismatch! base=%" PRIx64 " nvf=%" PRIx64,
          base.checksum, nvf.checksum);
    CHECK(base.majflt > 1000, "baseline should incur major faults (got %ld)", base.majflt);
    CHECK(nvf.majflt * 4 < base.majflt,
          "nvfoliod should cut majflt by >75%% (base=%ld, nvf=%ld)", base.majflt, nvf.majflt);
    /* DS3 Minor 13: stdout must be pure valid JSON starting with '{' (no READY prefix). */
    CHECK(json1[0] == '{' && strstr(json1, "READY") == NULL,
          "stdout with --ready --json must be pure JSON without READY: %s", json1);
    CHECK(strstr(json1, "\"pf_errors\":0") != NULL, "expected zero prefetch syscall errors in %s", json1);
    CHECK(strstr(json1, "\"bpf_dropped\":0") != NULL, "expected zero BPF ringbuf drops in %s", json1);
    CHECK(strstr(json1, "\"events\":0") == NULL, "expected non-zero BPF events in %s", json1);
    CHECK(strstr(json1, "\"intra_folio\":") != NULL, "expected intra_folio telemetry in %s", json1);

    /* Dual-PSI-gated global-rate MADV_COLD demotion path on isolated child. */
    int rc2 = run_isolated_e2e_case(1, 1, 16, &demote, json2, sizeof(json2));
    CHECK(rc2 == 0, "nvfoliod demote-cold isolated run failed: rc=%d", rc2);
    printf("  [E2E demote-cold JSON] %s", json2[0] ? json2 : "(empty)\n");
    CHECK(json2[0] == '{', "demote-cold stdout must be pure JSON: %s", json2);
    uint64_t demoted_b = 0;
    const char *dp = strstr(json2, "\"demote_advised_bytes\":");
    if (dp) demoted_b = strtoull(dp + 23, NULL, 10);
    CHECK(demoted_b >= 1048576ULL,
          "expected demote_advised_bytes >= 1 MiB (past [heap] into 16 MiB arena), got %" PRIu64 " in %s",
          demoted_b, json2);

    /* Explicit SIGTERM clean shutdown while target is still alive (zero BPF leaks / orphans). */
    {
        int rpipe[2], jpipe[2];
        CHECK(pipe(rpipe) == 0 && pipe(jpipe) == 0, "pipe failed");
        pid_t sleeper = fork();
        if (sleeper == 0) {
            close(rpipe[0]); close(rpipe[1]);
            close(jpipe[0]); close(jpipe[1]);
            sleep(30);
            _exit(0);
        }
        pid_t dpid = fork();
        if (dpid == 0) {
            close(rpipe[0]); close(jpipe[0]);
            dup2(rpipe[1], STDERR_FILENO);
            dup2(jpipe[1], STDOUT_FILENO);
            close(rpipe[1]); close(jpipe[1]);
            char ps[32];
            snprintf(ps, sizeof(ps), "%d", (int)sleeper);
            execl("./nvfoliod", "./nvfoliod", "--pid", ps, "--bpf", "./nvfoliod_bpf.o",
                  "--ready", "--json", (char *)NULL);
            _exit(127);
        }
        close(rpipe[1]); close(jpipe[1]);
        FILE *efp = fdopen(rpipe[0], "r");
        FILE *ofp = fdopen(jpipe[0], "r");
        char line[512] = {0};
        int got_ready = 0;
        while (efp && fgets(line, sizeof(line), efp) != NULL) {
            if (strcmp(line, "READY\n") == 0 || strcmp(line, "READY") == 0) {
                got_ready = 1;
                break;
            }
        }
        CHECK(got_ready == 1, "SIGTERM test: nvfoliod did not emit READY on stderr");
        CHECK(kill(dpid, SIGTERM) == 0, "SIGTERM send failed");
        char jline[512] = {0};
        if (ofp) {
            if (!fgets(jline, sizeof(jline), ofp)) jline[0] = '\0';
            fclose(ofp);
        }
        if (efp) {
            while (fgets(line, sizeof(line), efp) != NULL) {}
            fclose(efp);
        }
        int dst = 0;
        waitpid(dpid, &dst, 0);
        kill(sleeper, SIGKILL);
        waitpid(sleeper, NULL, 0);
        CHECK(WIFEXITED(dst) && WEXITSTATUS(dst) == 0,
              "nvfoliod did not exit cleanly (0) on SIGTERM (status=%d)", dst);
        CHECK(jline[0] == '{', "SIGTERM test: stdout should be pure JSON (got '%s')", jline);
    }

    int lingering = count_lingering_nvfoliod_bpf_progs();
    CHECK(lingering == 0, "expected 0 lingering nvfoliod BPF progs, found %d", lingering);
}

int main(int argc, char **argv) {
    int unit_only = (argc > 1 && strcmp(argv[1], "--unit-only") == 0);

    printf("=== nvfoliod Unit & Hostile-Boundary Tests ===\n");
    test_vma_whitelist_rejects_gpu_and_unsafe();
    test_vma_refresh_cursor_reset_and_ferror();
    test_iov_clamping_and_coalescing();
    test_dual_psi_and_global_demote_budget();
    test_swap_floor_cap_and_bounded_scan();
    test_pf_idle_ttl_and_intra_folio_separation();
    test_predictor_depth64_asan();
    test_parsers_hostile_boundaries();

    if (unit_only) {
        fprintf(stderr, "SKIP live BPF E2E tests (--unit-only)\n");
        g_skipped++;
    } else if (geteuid() != 0) {
        fprintf(stderr, "SKIP live BPF E2E tests (run with sudo or --unit-only)\n");
        g_skipped++;
    } else {
        printf("=== nvfoliod Live Isolated E2E BPF + process_madvise Tests ===\n");
        test_live_e2e_and_teardown();
    }

    if (g_failures == 0 && g_skipped == 0) {
        printf("ALL NVFOLIOD TESTS PASSED (%d passed, 0 skipped, 0 failures)\n", g_passed);
        return 0;
    }
    if (g_failures == 0) {
        printf("NVFOLIOD TESTS: %d passed, %d skipped (0 failures)\n", g_passed, g_skipped);
        return 0;
    }
    fprintf(stderr, "NVFOLIOD TESTS FAILED (%d passed, %d skipped, %d failures)\n",
            g_passed, g_skipped, g_failures);
    return 1;
}
