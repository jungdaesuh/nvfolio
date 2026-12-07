#define _GNU_SOURCE
#include "nvfoliod_shared.h"

#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif

/*
 * Isolated self-contained benchmark comparing stock Linux 7.0 swap (no daemon)
 * vs. Wave 3 Zero-UFFD nvfoliod attached strictly to the benchmark worker PID.
 * Never touches any host process, /etc, /sys, or /data.
 */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

typedef enum {
    WL_SEQ_RO = 0,
    WL_STRIDE7_RW = 1,
    WL_MARKOV_RO = 2,
    WL_RANDOM_RO = 3,
} wl_t;

static const char *wl_name(wl_t w) {
    switch (w) {
    case WL_SEQ_RO: return "seq_sweep_ro";
    case WL_STRIDE7_RW: return "stride7_rw";
    case WL_MARKOV_RO: return "markov_graph_ro";
    case WL_RANDOM_RO: return "uniform_random_ro";
    }
    return "?";
}

static uint64_t *build_order(wl_t wl, size_t n, uint64_t seed) {
    uint64_t *ord = malloc(n * sizeof(uint64_t));
    if (!ord) abort();
    if (wl == WL_SEQ_RO) {
        for (size_t i = 0; i < n; i++) ord[i] = i;
    } else if (wl == WL_STRIDE7_RW) {
        uint64_t s = 7;
        while (gcd_u64(s, n) != 1) s += 2;
        for (size_t i = 0; i < n; i++) ord[i] = (i * s) % n;
    } else if (wl == WL_MARKOV_RO) {
        for (size_t i = 0; i < n; i++) ord[i] = i;
        uint64_t r = 0xabcdef1234567890ULL;
        for (size_t i = n - 1; i > 0; i--) {
            size_t j = (size_t)(splitmix64(&r) % (i + 1));
            uint64_t tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
        }
    } else {
        uint64_t r = seed;
        for (size_t i = 0; i < n; i++) ord[i] = splitmix64(&r) % n;
    }
    return ord;
}

static void wait_paged_out(void *addr, size_t len) {
    size_t npg = len / 4096u;
    unsigned char *vec = malloc(npg);
    if (!vec) return;
    for (int attempt = 0; attempt < 100; attempt++) {
        if (mincore(addr, len, vec) == 0) {
            size_t res = 0;
            for (size_t i = 0; i < npg; i++) res += (vec[i] & 1u);
            if (res == 0) break;
        }
        struct timespec ts = { .tv_sec = 0, .tv_nsec = 10000000L }; /* 10 ms */
        nanosleep(&ts, NULL);
    }
    free(vec);
}

static uint64_t touch_folio(uint64_t *pg, size_t wpf, int do_write, uint64_t tag, uint32_t iters) {
    uint64_t acc = 0;
    for (size_t i = 0; i < wpf; i += 8) {
        acc += pg[i] * 3ULL + 1ULL;
    }
    if (iters > 0) {
        uint64_t x = acc ^ tag;
        for (uint32_t c = 0; c < iters; c++) {
            x = (x * 6364136223846793005ULL + 1442695040888963407ULL) ^ (x >> 17);
        }
        acc += x;
    }
    if (do_write) pg[0] = acc ^ tag;
    return acc;
}

typedef struct {
    double wall_sec;
    long majflt;
    long minflt;
    uint64_t checksum;
} bench_res_t;

static int run_one(wl_t wl,
                   size_t arena_mib,
                   uint32_t compute_iters,
                   int compressible,
                   int use_nvfoliod,
                   int intra_folio,
                   bench_res_t *out,
                   char *json_out,
                   size_t json_cap) {
    int go_pipe[2], res_pipe[2], ready_pipe[2], json_pipe[2];
    if (pipe(go_pipe) != 0 || pipe(res_pipe) != 0 ||
        pipe(ready_pipe) != 0 || pipe(json_pipe) != 0) return -1;

    pid_t worker = fork();
    if (worker < 0) return -1;
    if (worker == 0) {
        close(go_pipe[1]);
        close(res_pipe[0]);
        close(ready_pipe[0]);
        close(ready_pipe[1]);
        close(json_pipe[0]);
        close(json_pipe[1]);

        const size_t folio_bytes = 65536;
        const size_t total_bytes = arena_mib * 1024ULL * 1024ULL;
        const size_t num_folios = total_bytes / folio_bytes;
        const size_t wpf = folio_bytes / sizeof(uint64_t);
        const int do_write = (wl == WL_STRIDE7_RW);

        uint64_t *arena = mmap(NULL, total_bytes, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (arena == MAP_FAILED) _exit(90);

        /* Deterministic non-zero fill: realistic ~3x compressible scientific/heap
         * structure (matching live zram0 2.59x) or 1.0x incompressible splitmix64. */
        uint64_t rng = 0xfeedbeef99887766ULL;
        for (size_t f = 0; f < num_folios; f++) {
            uint64_t *pg = arena + f * wpf;
            if (compressible) {
                uint64_t base = splitmix64(&rng) & 0x0000ffffffff0000ULL;
                for (size_t w = 0; w < wpf; w++) {
                    pg[w] = base + ((w & 15u) ? (uint64_t)(w & 63u) : (splitmix64(&rng) & 0xffffULL));
                }
            } else {
                for (size_t w = 0; w < wpf; w++) {
                    pg[w] = splitmix64(&rng);
                }
            }
        }
        if (madvise(arena, total_bytes, MADV_PAGEOUT) != 0) _exit(91);
        wait_paged_out(arena, total_bytes);

        char ready = '1';
        if (write(res_pipe[1], &ready, 1) != 1) _exit(92);
        char go = 0;
        if (read(go_pipe[0], &go, 1) != 1) _exit(93);

        uint64_t *ord1 = build_order(wl, num_folios, 0x1111222233334444ULL);
        uint64_t *ord2 = build_order(wl, num_folios, 0x9999888877776666ULL);
        volatile uint64_t sink = 0;

        /* Pass 1: online training pass (forces real swap faults so predictor learns graph). */
        for (size_t i = 0; i < num_folios; i++) {
            sink ^= touch_folio(arena + ord1[i] * wpf, wpf, do_write, 1, 0);
        }
        /* Page out again and wait for swap-cache drain so Pass 2 starts 100% cold! */
        if (madvise(arena, total_bytes, MADV_PAGEOUT) != 0) _exit(94);
        wait_paged_out(arena, total_bytes);

        struct rusage r0, r1;
        getrusage(RUSAGE_SELF, &r0);
        double t0 = now_sec();
        uint64_t csum = 0;
        for (size_t i = 0; i < num_folios; i++) {
            csum ^= touch_folio(arena + ord2[i] * wpf, wpf, do_write, 2, compute_iters);
        }
        double dt = now_sec() - t0;
        getrusage(RUSAGE_SELF, &r1);
        (void)sink;

        bench_res_t br = {
            .wall_sec = dt,
            .majflt = r1.ru_majflt - r0.ru_majflt,
            .minflt = r1.ru_minflt - r0.ru_minflt,
            .checksum = csum,
        };
        if (write(res_pipe[1], &br, sizeof(br)) != (ssize_t)sizeof(br)) _exit(95);

        free(ord1);
        free(ord2);
        munmap(arena, total_bytes);
        _exit(0);
    }

    close(go_pipe[0]);
    close(res_pipe[1]);
    char ready = 0;
    if (read(res_pipe[0], &ready, 1) != 1) {
        close(ready_pipe[0]); close(ready_pipe[1]);
        close(json_pipe[0]); close(json_pipe[1]);
        close(go_pipe[1]); close(res_pipe[0]);
        kill(worker, SIGKILL);
        waitpid(worker, NULL, 0);
        return -1;
    }

    pid_t dpid = -1;
    FILE *err_fp = NULL;
    FILE *out_fp = NULL;
    if (use_nvfoliod) {
        dpid = fork();
        if (dpid == 0) {
            close(ready_pipe[0]);
            close(json_pipe[0]);
            dup2(ready_pipe[1], STDERR_FILENO);
            dup2(json_pipe[1], STDOUT_FILENO);
            close(ready_pipe[1]);
            close(json_pipe[1]);
            char pid_str[32];
            snprintf(pid_str, sizeof(pid_str), "%d", (int)worker);
            if (intra_folio) {
                execl("./nvfoliod", "./nvfoliod", "--pid", pid_str, "--bpf", "./nvfoliod_bpf.o",
                      "--folio-kb", "64", "--depth", "32", "--ready", "--json", (char *)NULL);
            } else {
                execl("./nvfoliod", "./nvfoliod", "--pid", pid_str, "--bpf", "./nvfoliod_bpf.o",
                      "--folio-kb", "64", "--depth", "32", "--no-intra-folio",
                      "--ready", "--json", (char *)NULL);
            }
            _exit(127);
        }
        close(ready_pipe[1]);
        close(json_pipe[1]);
        err_fp = fdopen(ready_pipe[0], "r");
        out_fp = fdopen(json_pipe[0], "r");
        char line[512];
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
            kill(worker, SIGKILL);
            kill(dpid, SIGKILL);
            waitpid(worker, NULL, 0);
            waitpid(dpid, NULL, 0);
            return -2;
        }
    } else {
        close(ready_pipe[0]);
        close(ready_pipe[1]);
        close(json_pipe[0]);
        close(json_pipe[1]);
    }

    char go = 'G';
    if (write(go_pipe[1], &go, 1) != 1) {
        kill(worker, SIGKILL);
        if (dpid > 0) kill(dpid, SIGTERM);
        if (out_fp) fclose(out_fp);
        if (err_fp) fclose(err_fp);
        waitpid(worker, NULL, 0);
        if (dpid > 0) waitpid(dpid, NULL, 0);
        return -3;
    }

    ssize_t nr = read(res_pipe[0], out, sizeof(*out));
    int wst = 0;
    waitpid(worker, &wst, 0);
    if (dpid > 0) {
        char line[1024] = {0};
        if (out_fp) {
            if (fgets(line, sizeof(line), out_fp) != NULL && json_out && json_cap > 0) {
                snprintf(json_out, json_cap, "%s", line);
            }
            fclose(out_fp);
        }
        if (err_fp) {
            while (fgets(line, sizeof(line), err_fp) != NULL) {}
            fclose(err_fp);
        }
        int dst = 0;
        waitpid(dpid, &dst, 0);
        if (!WIFEXITED(dst) || WEXITSTATUS(dst) != 0) return -5;
    }
    close(go_pipe[1]);
    close(res_pipe[0]);
    if (nr != (ssize_t)sizeof(*out) || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) return -4;
    return 0;
}

int main(int argc, char **argv) {
    if (geteuid() != 0) {
        fprintf(stderr, "bench_nvfoliod requires root/CAP_BPF+CAP_SYS_PTRACE (run via sudo)\n");
        return 1;
    }
    size_t arena_mib = (argc > 1) ? (size_t)strtoull(argv[1], NULL, 10) : 64u;
    uint32_t compute_iters = (argc > 2) ? (uint32_t)strtoul(argv[2], NULL, 10) : 25000u;
    int compressible = (argc > 3) ? atoi(argv[3]) : 1;
    if (arena_mib < 4 || arena_mib > 512) {
        fprintf(stderr, "bench_nvfoliod: keep arena_mib in [4, 512] for host safety\n");
        return 2;
    }

    printf("=== Wave 3 Zero-UFFD nvfoliod Isolated Swap Benchmark ===\n");
    printf("Arena: %zu MiB (%zu x 64 KiB folios) | compute_iters=%u | data=%s | cold MADV_PAGEOUT\n\n",
           arena_mib, (arena_mib * 1024u) / 64u, compute_iters,
           compressible ? "compressible(~3x)" : "incompressible(1x)");

    wl_t wls[] = { WL_SEQ_RO, WL_STRIDE7_RW, WL_MARKOV_RO, WL_RANDOM_RO };
    for (size_t i = 0; i < 4; i++) {
        bench_res_t stock = {0}, nvf = {0};
        char json[1024] = {0};
        if (run_one(wls[i], arena_mib, compute_iters, compressible, 0, 1, &stock, NULL, 0) != 0) {
            fprintf(stderr, "stock run failed for %s\n", wl_name(wls[i]));
            return 1;
        }
        if (run_one(wls[i], arena_mib, compute_iters, compressible, 1, 1, &nvf, json, sizeof(json)) != 0) {
            fprintf(stderr, "nvfoliod run failed for %s\n", wl_name(wls[i]));
            return 1;
        }
        if (stock.checksum != nvf.checksum) {
            fprintf(stderr, "CHECKSUM MISMATCH on %s!\n", wl_name(wls[i]));
            return 1;
        }
        double maj_cut = stock.majflt > 0
            ? (100.0 * (double)(stock.majflt - nvf.majflt) / (double)stock.majflt)
            : 0.0;
        double speedup = nvf.wall_sec > 0.0 ? (stock.wall_sec / nvf.wall_sec) : 0.0;
        printf("%-18s | stock: %6.1f ms (%6.1f MiB/s) maj=%6ld min=%6ld\n",
               wl_name(wls[i]), stock.wall_sec * 1000.0, (double)arena_mib / stock.wall_sec,
               stock.majflt, stock.minflt);
        printf("%-18s | nvfoliod: %6.1f ms (%6.1f MiB/s) maj=%6ld min=%6ld | majflt %+.1f%% | %.2fx\n",
               "", nvf.wall_sec * 1000.0, (double)arena_mib / nvf.wall_sec,
               nvf.majflt, nvf.minflt, -maj_cut, speedup);
        if (json[0]) printf("  stats: %s", json);
        printf("------------------------------------------------------------------------------------------------\n");
    }
    return 0;
}
