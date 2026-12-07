#define _GNU_SOURCE
#include "nvfoliod.h"
#include "nvfoliod_libbpf.h"
#include "nvfoliod_shared.h"
#include "../predictor.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <linux/fs.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifndef MADV_WILLNEED
#define MADV_WILLNEED 3
#endif
#ifndef MADV_COLD
#define MADV_COLD 20
#endif
#ifndef MADV_PAGEOUT
#define MADV_PAGEOUT 21
#endif
#ifndef UIO_MAXIOV
#define UIO_MAXIOV 1024
#endif

#define PF_MAX_BATCH         64u
#define MAX_IOV_BYTES        (1024u * 1024u)
#define PSI_LOG_COOLDOWN_NS  5000000000ULL /* Throttle repetitive host-PSI stderr notices to 5 s */

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int sys_pidfd_open(pid_t pid, unsigned int flags) {
    return (int)syscall(__NR_pidfd_open, pid, flags);
}

static ssize_t sys_process_madvise(int pidfd,
                                   const struct iovec *iovec,
                                   size_t vlen,
                                   int advice,
                                   unsigned int flags) {
    return (ssize_t)syscall(__NR_process_madvise, pidfd, iovec, vlen, advice, flags);
}

static int poll_pidfd_dead(int pidfd) {
    if (pidfd < 0) return 1;
    struct pollfd pfd = { .fd = pidfd, .events = POLLIN };
    int prc;
    do {
        prc = poll(&pfd, 1, 0);
    } while (prc < 0 && errno == EINTR);
    if (prc < 0) return 1;
    return (prc > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR))) ? 1 : 0;
}

/* --- Pure parsing, VMA safety, dual PSI, and demotion planning helpers --- */

static inline uint64_t mix_u64(uint64_t h, uint64_t x) {
    h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

uint64_t nvfoliod_vma_table_fingerprint(const nvfoliod_vma_table_t *tbl) {
    if (!tbl || tbl->count == 0) return 0ULL;
    uint64_t h = 0xcbf29ce484222325ULL;
    h = mix_u64(h, (uint64_t)tbl->count);
    for (size_t i = 0; i < tbl->count; i++) {
        h = mix_u64(h, tbl->vmas[i].start);
        h = mix_u64(h, tbl->vmas[i].end);
    }
    return h ? h : 1ULL;
}

static int str_contains_ci(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    for (const char *p = hay; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static int is_eligible_anon_path(const char *path) {
    while (*path == ' ' || *path == '\t') path++;
    if (*path == '\0') return 1;
    if (strcmp(path, "[heap]") == 0) return 1;
    if (strncmp(path, "[anon:", 6) == 0) {
        if (str_contains_ci(path, "nvidia") || str_contains_ci(path, "cuda") ||
            str_contains_ci(path, "dri") || str_contains_ci(path, "gpu")) {
            return 0;
        }
        return 1;
    }
    return 0;
}

static int vma_cmp(const void *a, const void *b) {
    const nvfoliod_vma_t *va = (const nvfoliod_vma_t *)a;
    const nvfoliod_vma_t *vb = (const nvfoliod_vma_t *)b;
    if (va->start < vb->start) return -1;
    if (va->start > vb->start) return 1;
    return (va->end > vb->end) - (va->end < vb->end);
}

static int vmflags_line_has_unsafe(const char *flags_str) {
    const char *p = flags_str;
    while (*p) {
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0') break;
        const char *tok = p;
        while (*p && *p != ' ' && *p != '\t') p++;
        size_t tlen = (size_t)(p - tok);
        if (tlen == 2u) {
            /* Reject userfaultfd (um/uw/ui/uf), mlock (lo/lf), device/IO/PFN/mixed
             * (io/pf/mm), shared (sh/ms), hugetlb (ht), stack (gd), exec (ex),
             * and shadow stack (ss). */
            if ((tok[0] == 'u' && (tok[1] == 'm' || tok[1] == 'w' ||
                                   tok[1] == 'i' || tok[1] == 'f')) ||
                (tok[0] == 'l' && (tok[1] == 'o' || tok[1] == 'f')) ||
                (tok[0] == 'i' && tok[1] == 'o') ||
                (tok[0] == 'p' && tok[1] == 'f') ||
                (tok[0] == 's' && (tok[1] == 'h' || tok[1] == 's')) ||
                (tok[0] == 'm' && (tok[1] == 's' || tok[1] == 'm')) ||
                (tok[0] == 'h' && tok[1] == 't') ||
                (tok[0] == 'g' && tok[1] == 'd') ||
                (tok[0] == 'e' && tok[1] == 'x')) {
                return 1;
            }
        }
    }
    return 0;
}

static int line_starts_vma_header(const char *line) {
    const char *p = line;
    if (!isxdigit((unsigned char)*p)) return 0;
    while (isxdigit((unsigned char)*p)) p++;
    if (*p != '-') return 0;
    p++;
    if (!isxdigit((unsigned char)*p)) return 0;
    while (isxdigit((unsigned char)*p)) p++;
    return (*p == ' ' || *p == '\t') ? 1 : 0;
}

static int append_pending_vma(nvfoliod_vma_table_t *tmp,
                              const nvfoliod_vma_t *pending,
                              int *has_pending,
                              int *pending_rejected,
                              int *pending_saw_vmflags,
                              int require_vmflags) {
    int eligible = (*has_pending && !*pending_rejected &&
                    (!require_vmflags || *pending_saw_vmflags));
    *has_pending = 0;
    *pending_rejected = 0;
    *pending_saw_vmflags = 0;
    if (!eligible) return 0;

    if (tmp->count >= NVFOLIOD_MAX_VMAS) {
        tmp->truncated = 1;
        return 1;
    }
    if (tmp->count == tmp->cap) {
        size_t new_cap = tmp->cap ? tmp->cap * 2u : 64u;
        if (new_cap > NVFOLIOD_MAX_VMAS) new_cap = NVFOLIOD_MAX_VMAS;
        nvfoliod_vma_t *nv = realloc(tmp->vmas, new_cap * sizeof(*nv));
        if (!nv) return -ENOMEM;
        tmp->vmas = nv;
        tmp->cap = new_cap;
    }
    tmp->vmas[tmp->count++] = *pending;
    return 0;
}

static int parse_proc_maps_internal(FILE *fp, int require_vmflags, nvfoliod_vma_table_t *out) {
    if (!fp || !out) return -EINVAL;
    if (ferror(fp)) return -EIO;

    nvfoliod_vma_table_t tmp;
    memset(&tmp, 0, sizeof(tmp));

    nvfoliod_vma_t pending = { 0, 0 };
    int has_pending = 0;
    int pending_rejected = 0;
    int pending_saw_vmflags = 0;

    char line[1024];
    while (fgets(line, sizeof(line), fp) != NULL) {
        size_t len = strlen(line);
        int line_trunc = (len == sizeof(line) - 1u && line[len - 1] != '\n');
        if (line_trunc) {
            int ch;
            while ((ch = fgetc(fp)) != '\n' && ch != EOF) {}
            if (ferror(fp)) {
                nvfoliod_vma_table_free(&tmp);
                return -EIO;
            }
        }
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        if (line_trunc) {
            if (strncmp(line, "VmFlags:", 8) == 0 || strncmp(line, "Locked:", 7) == 0) {
                /* Fail closed if VmFlags/Locked metadata for the active VMA was truncated. */
                if (has_pending) pending_rejected = 1;
            } else if (line_starts_vma_header(line)) {
                /* Flush prior VMA cleanly, then skip this truncated header fail-closed. */
                int frc = append_pending_vma(&tmp, &pending, &has_pending,
                                             &pending_rejected, &pending_saw_vmflags,
                                             require_vmflags);
                if (frc < 0) {
                    nvfoliod_vma_table_free(&tmp);
                    return frc;
                }
                if (frc > 0) break;
            }
            continue;
        }

        if (strncmp(line, "VmFlags:", 8) == 0) {
            if (has_pending) {
                pending_saw_vmflags = 1;
                if (vmflags_line_has_unsafe(line + 8)) {
                    pending_rejected = 1;
                }
            }
            continue;
        }
        if (strncmp(line, "Locked:", 7) == 0) {
            if (has_pending) {
                const char *q = line + 7;
                while (*q == ' ' || *q == '\t') q++;
                char *end = NULL;
                errno = 0;
                unsigned long long locked_kb = strtoull(q, &end, 10);
                if (errno != 0 || end == q || locked_kb > 0) {
                    pending_rejected = 1;
                }
            }
            continue;
        }

        if (!isxdigit((unsigned char)line[0])) continue;

        unsigned long long start = 0, end = 0, offset = 0, inode = 0;
        char perms[8] = {0};
        char dev[32] = {0};
        int consumed = 0;
        int n = sscanf(line, "%llx-%llx %7s %llx %31s %llu%n",
                       &start, &end, perms, &offset, dev, &inode, &consumed);
        if (n < 6) continue;

        /* Any new VMA header terminates the preceding VMA block (even if ineligible). */
        int frc = append_pending_vma(&tmp, &pending, &has_pending,
                                     &pending_rejected, &pending_saw_vmflags,
                                     require_vmflags);
        if (frc < 0) {
            nvfoliod_vma_table_free(&tmp);
            return frc;
        }
        if (frc > 0) break;

        if (line[consumed] != '\0' && !isspace((unsigned char)line[consumed])) continue;
        if (start >= end || (start & 4095ULL) != 0 || (end & 4095ULL) != 0) continue;
        if (strcmp(perms, "rw-p") != 0) continue;
        if (strcmp(dev, "00:00") != 0 || inode != 0) continue;
        if (!is_eligible_anon_path(line + consumed)) continue;

        pending.start = (uint64_t)start;
        pending.end = (uint64_t)end;
        has_pending = 1;
        pending_rejected = 0;
        pending_saw_vmflags = 0;
    }

    if (ferror(fp)) {
        nvfoliod_vma_table_free(&tmp);
        return -EIO;
    }

    int final_rc = append_pending_vma(&tmp, &pending, &has_pending,
                                      &pending_rejected, &pending_saw_vmflags,
                                      require_vmflags);
    if (final_rc < 0) {
        nvfoliod_vma_table_free(&tmp);
        return final_rc;
    }

    if (tmp.count > 1) {
        qsort(tmp.vmas, tmp.count, sizeof(nvfoliod_vma_t), vma_cmp);
    }
    tmp.fingerprint = nvfoliod_vma_table_fingerprint(&tmp);

    /* Atomic swap: *out is only replaced after full error-free parse. */
    nvfoliod_vma_table_free(out);
    *out = tmp;
    return 0;
}

int nvfoliod_parse_maps_fp(FILE *fp, nvfoliod_vma_table_t *out) {
    return parse_proc_maps_internal(fp, 0, out);
}

int nvfoliod_parse_smaps_fp(FILE *fp, nvfoliod_vma_table_t *out) {
    return parse_proc_maps_internal(fp, 1, out);
}

static void vma_commit_update(nvfoliod_vma_table_t *dst,
                              nvfoliod_vma_table_t *fresh,
                              int *out_changed) {
    int changed = (fresh->count != dst->count ||
                   fresh->fingerprint != dst->fingerprint ||
                   fresh->truncated != dst->truncated ||
                   (fresh->count > 0 &&
                    memcmp(fresh->vmas, dst->vmas, fresh->count * sizeof(nvfoliod_vma_t)) != 0));
    nvfoliod_vma_table_free(dst);
    *dst = *fresh;
    memset(fresh, 0, sizeof(*fresh));
    if (out_changed) *out_changed = changed;
}

int nvfoliod_vma_refresh_from_fp(FILE *fp,
                              nvfoliod_vma_table_t *tbl,
                              int *out_changed) {
    if (out_changed) *out_changed = 0;
    if (!fp || !tbl) return -EINVAL;

    nvfoliod_vma_table_t fresh;
    memset(&fresh, 0, sizeof(fresh));
    int rc = nvfoliod_parse_maps_fp(fp, &fresh);
    if (rc != 0) {
        nvfoliod_vma_table_free(&fresh);
        return rc;
    }
    vma_commit_update(tbl, &fresh, out_changed);
    return 0;
}

void nvfoliod_vma_table_free(nvfoliod_vma_table_t *tbl) {
    if (!tbl) return;
    free(tbl->vmas);
    tbl->vmas = NULL;
    tbl->count = 0;
    tbl->cap = 0;
    tbl->fingerprint = 0;
    tbl->truncated = 0;
}

static int vma_table_has_exact_bounds(const nvfoliod_vma_table_t *tbl,
                                      uint64_t start,
                                      uint64_t end) {
    if (!tbl || tbl->count == 0 || start >= end) return 0;
    size_t lo = 0, hi = tbl->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (tbl->vmas[mid].start < start) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo < tbl->count && tbl->vmas[lo].start == start && tbl->vmas[lo].end == end) ? 1 : 0;
}

int nvfoliod_vma_allows_range(const nvfoliod_vma_table_t *tbl, uint64_t addr, size_t len) {
    if (!tbl || tbl->count == 0 || len == 0) return 0;
    if (addr > UINT64_MAX - (uint64_t)len) return 0;
    uint64_t end = addr + (uint64_t)len;

    size_t lo = 0, hi = tbl->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (tbl->vmas[mid].end <= addr) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < tbl->count && tbl->vmas[lo].start <= addr && end <= tbl->vmas[lo].end) {
        return 1;
    }
    return 0;
}

static int range_within_bounds(uint64_t addr, size_t len, uint64_t lo, uint64_t hi) {
    if (len == 0 || lo >= hi) return 0;
    if (addr < lo || addr > UINT64_MAX - (uint64_t)len) return 0;
    return (addr + (uint64_t)len <= hi) ? 1 : 0;
}

#ifdef PROCMAP_QUERY
static uint64_t get_base_page_size(void) {
    static uint64_t cached_pgsz = 0;
    uint64_t pgsz = __atomic_load_n(&cached_pgsz, __ATOMIC_RELAXED);
    if (pgsz == 0) {
        long sc = sysconf(_SC_PAGESIZE);
        pgsz = (sc > 0 && (sc & (sc - 1)) == 0) ? (uint64_t)sc : 4096ULL;
        __atomic_store_n(&cached_pgsz, pgsz, __ATOMIC_RELAXED);
    }
    return pgsz;
}
#endif

int nvfoliod_procmap_query_probe(int maps_fd) {
    if (maps_fd < 0) return -EBADF;
#ifdef PROCMAP_QUERY
    struct procmap_query q;
    memset(&q, 0, sizeof(q));
    q.size = sizeof(q);
    q.query_flags = PROCMAP_QUERY_COVERING_OR_NEXT_VMA;
    q.query_addr = 0;
    int rc;
    do {
        rc = ioctl(maps_fd, PROCMAP_QUERY, &q);
    } while (rc < 0 && errno == EINTR);
    if (rc == 0) return 1;
    int err = errno;
    if (err == ENOENT) return 1; /* Empty address space still proves ioctl is supported. */
    if (err == ENOTTY || err == EINVAL || err == EOPNOTSUPP || err == ENOSYS) return 0;
    return -err;
#else
    (void)maps_fd;
    return 0;
#endif
}

int nvfoliod_procmap_query_vma(int maps_fd,
                               uint64_t addr,
                               size_t len,
                               nvfoliod_vma_t *out_vma) {
    if (maps_fd < 0) return -EBADF;
    if (len == 0 || addr > UINT64_MAX - (uint64_t)len) return 0;
#ifdef PROCMAP_QUERY
    char vma_name[512];
    struct procmap_query q;
    memset(&q, 0, sizeof(q));
    q.size = sizeof(q);
    q.query_flags = 0;
    q.query_addr = addr;
    q.vma_name_addr = (uint64_t)(uintptr_t)vma_name;
    q.vma_name_size = (uint32_t)sizeof(vma_name);
    vma_name[0] = '\0';

    int rc;
    do {
        rc = ioctl(maps_fd, PROCMAP_QUERY, &q);
    } while (rc < 0 && errno == EINTR);

    if (rc < 0) {
        int err = errno;
        if (err == ENOENT || err == E2BIG || err == ENAMETOOLONG) return 0;
        return -err;
    }

    uint64_t base_pgsz = get_base_page_size();
    uint64_t pmask = base_pgsz - 1ULL;
    if (q.vma_start >= q.vma_end ||
        (q.vma_start & pmask) != 0 || (q.vma_end & pmask) != 0 ||
        q.vma_page_size != base_pgsz) {
        return 0;
    }
    if (!range_within_bounds(addr, len, q.vma_start, q.vma_end)) return 0;

    const uint64_t perm_mask =
        (uint64_t)PROCMAP_QUERY_VMA_READABLE |
        (uint64_t)PROCMAP_QUERY_VMA_WRITABLE |
        (uint64_t)PROCMAP_QUERY_VMA_EXECUTABLE |
        (uint64_t)PROCMAP_QUERY_VMA_SHARED;
    const uint64_t perm_want =
        (uint64_t)PROCMAP_QUERY_VMA_READABLE |
        (uint64_t)PROCMAP_QUERY_VMA_WRITABLE;
    if ((q.vma_flags & perm_mask) != perm_want) return 0;

    if (q.inode != 0 || q.dev_major != 0 || q.dev_minor != 0) return 0;

    if (q.vma_name_size > 0) {
        if (q.vma_name_size > sizeof(vma_name)) return 0;
        vma_name[q.vma_name_size - 1u] = '\0';
        if (strlen(vma_name) + 1u != q.vma_name_size) return 0;
        if (!is_eligible_anon_path(vma_name)) return 0;
    }

    if (out_vma) {
        out_vma->start = q.vma_start;
        out_vma->end = q.vma_end;
    }
    return 1;
#else
    (void)addr;
    (void)len;
    (void)out_vma;
    return -EOPNOTSUPP;
#endif
}

static int u64_cmp(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va > vb) - (va < vb);
}

size_t nvfoliod_build_clamped_iovs(const nvfoliod_vma_table_t *tbl,
                                const uint64_t *addrs,
                                size_t n_addrs,
                                size_t folio_size,
                                size_t max_iov_bytes,
                                struct iovec *out_iovs,
                                size_t max_iovs) {
    if (!tbl || !addrs || !out_iovs || n_addrs == 0 || folio_size == 0 || max_iovs == 0) {
        return 0;
    }
    if (max_iovs > UIO_MAXIOV) max_iovs = UIO_MAXIOV;
    if (max_iov_bytes < folio_size) max_iov_bytes = folio_size;

    uint64_t valid[UIO_MAXIOV];
    size_t nv = 0;
    for (size_t i = 0; i < n_addrs && nv < UIO_MAXIOV; i++) {
        uint64_t a = addrs[i];
        if (!nvfoliod_vma_allows_range(tbl, a, folio_size)) continue;
        valid[nv++] = a;
    }
    if (nv == 0) return 0;

    if (nv > 1) {
        qsort(valid, nv, sizeof(uint64_t), u64_cmp);
    }

    size_t ni = 0;
    for (size_t i = 0; i < nv; i++) {
        uint64_t a = valid[i];
        if (i > 0 && a == valid[i - 1]) continue;
        if (ni > 0) {
            uint64_t prev_base = (uint64_t)(uintptr_t)out_iovs[ni - 1].iov_base;
            size_t prev_len = out_iovs[ni - 1].iov_len;
            if (prev_base + prev_len == a &&
                prev_len + folio_size <= max_iov_bytes &&
                nvfoliod_vma_allows_range(tbl, prev_base, prev_len + folio_size)) {
                out_iovs[ni - 1].iov_len = prev_len + folio_size;
                continue;
            }
        }
        if (ni >= max_iovs) break;
        out_iovs[ni].iov_base = (void *)(uintptr_t)a;
        out_iovs[ni].iov_len = folio_size;
        ni++;
    }
    return ni;
}

int nvfoliod_parse_psi_some_avg10(const char *text, double *out_avg10) {
    if (!text || !out_avg10) return -EINVAL;
    const char *p = text;
    while (*p) {
        const char *eol = strchr(p, '\n');
        if (strncmp(p, "some ", 5) == 0) {
            const char *tok = strstr(p, "avg10=");
            if (tok && (!eol || tok < eol)) {
                tok += 6;
                if (*tok == '\0' || isspace((unsigned char)*tok)) return -EINVAL;
                char *end = NULL;
                errno = 0;
                double v = strtod(tok, &end);
                if (errno != 0 || end == tok || !isfinite(v) || v < 0.0) {
                    return -EINVAL;
                }
                if (*end != '\0' && !isspace((unsigned char)*end)) {
                    return -EINVAL;
                }
                *out_avg10 = v;
                return 0;
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    return -EINVAL;
}

int nvfoliod_psi_gate_allows(const char *host_psi_text,
                          const char *cgroup_psi_text,
                          double psi_cap_avg10,
                          const char **out_reason) {
    if (!isfinite(psi_cap_avg10) || psi_cap_avg10 <= 0.0 || psi_cap_avg10 > 100.0) {
        if (out_reason) *out_reason = "invalid_cap";
        return 0;
    }
    double host_avg10 = 0.0;
    if (!host_psi_text || nvfoliod_parse_psi_some_avg10(host_psi_text, &host_avg10) != 0) {
        if (out_reason) *out_reason = "host_psi_parse_error";
        return 0;
    }
    if (host_avg10 >= psi_cap_avg10) {
        if (out_reason) *out_reason = "host_psi_exceeded";
        return 0;
    }
    if (cgroup_psi_text != NULL) {
        double cg_avg10 = 0.0;
        if (nvfoliod_parse_psi_some_avg10(cgroup_psi_text, &cg_avg10) != 0) {
            if (out_reason) *out_reason = "cgroup_psi_parse_error";
            return 0;
        }
        if (cg_avg10 >= psi_cap_avg10) {
            if (out_reason) *out_reason = "cgroup_psi_exceeded";
            return 0;
        }
    }
    if (out_reason) *out_reason = "ok";
    return 1;
}

uint64_t nvfoliod_compute_demote_tick_bytes(int demote_cold_mb_per_sec, uint32_t interval_ms) {
    if (demote_cold_mb_per_sec <= 0 || interval_ms == 0) return 0;
    uint64_t mb = (uint64_t)demote_cold_mb_per_sec;
    if (mb > 1024ULL) mb = 1024ULL;
    uint64_t ms = (uint64_t)interval_ms;
    if (ms > 5000ULL) ms = 5000ULL;
    uint64_t tick_b = (mb * 1024ULL * 1024ULL * ms) / 1000ULL;
    if (tick_b > NVFOLIOD_DEMOTE_CHUNK_BYTES) tick_b = NVFOLIOD_DEMOTE_CHUNK_BYTES;
    return tick_b;
}

uint64_t nvfoliod_cap_demote_budget_swap(uint64_t tick_budget,
                                      uint64_t swap_free_bytes,
                                      uint64_t min_swap_free_bytes,
                                      size_t folio_size) {
    if (folio_size == 0 || tick_budget < folio_size || swap_free_bytes <= min_swap_free_bytes) {
        return 0;
    }
    uint64_t headroom = swap_free_bytes - min_swap_free_bytes;
    uint64_t max_swap_b = (headroom / (uint64_t)folio_size) * (uint64_t)folio_size;
    uint64_t aligned_tick = (tick_budget / (uint64_t)folio_size) * (uint64_t)folio_size;
    return aligned_tick < max_swap_b ? aligned_tick : max_swap_b;
}

uint64_t nvfoliod_demote_target_share(uint64_t remaining_budget,
                                   size_t folio_size,
                                   size_t remaining_targets) {
    if (folio_size == 0 || remaining_targets == 0 || remaining_budget < folio_size) return 0;
    uint64_t rem_folios = remaining_budget / (uint64_t)folio_size;
    uint64_t share_folios = (rem_folios + (uint64_t)remaining_targets - 1ULL) /
                            (uint64_t)remaining_targets;
    if (share_folios > rem_folios) share_folios = rem_folios;
    return share_folios * (uint64_t)folio_size;
}

size_t nvfoliod_plan_demote_iovs(const nvfoliod_vma_table_t *tbl,
                              size_t folio_size,
                              uint64_t budget_bytes,
                              uint64_t *next_vaddr_cursor,
                              nvfoliod_addr_skip_fn should_skip,
                              void *skip_ctx,
                              struct iovec *out_iovs,
                              size_t max_iovs,
                              uint64_t *out_queued_bytes) {
    if (out_queued_bytes) *out_queued_bytes = 0;
    if (!tbl || tbl->count == 0 || !next_vaddr_cursor || !out_iovs ||
        folio_size == 0 || (folio_size & (folio_size - 1u)) != 0 ||
        max_iovs == 0 || budget_bytes < folio_size) {
        return 0;
    }

    uint64_t fmask = (uint64_t)folio_size - 1ULL;
    size_t ni = 0;
    uint64_t queued = 0;
    size_t scanned = 0;

    /* Locate first VMA whose end lies strictly above *next_vaddr_cursor. */
    size_t lo = 0, hi = tbl->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (tbl->vmas[mid].end <= *next_vaddr_cursor) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    size_t idx = lo;
    if (idx >= tbl->count) {
        *next_vaddr_cursor = 0;
        idx = 0;
    }

    for (size_t visited = 0;
         visited < tbl->count &&
         queued <= budget_bytes - folio_size &&
         scanned < NVFOLIOD_MAX_DEMOTE_SCAN_FOLIOS;
         visited++) {
        nvfoliod_vma_t v = tbl->vmas[idx];
        uint64_t cur = v.end;
        if (v.start <= UINT64_MAX - fmask) {
            uint64_t astart = (v.start + fmask) & ~fmask;
            uint64_t start_at = (*next_vaddr_cursor > astart) ? *next_vaddr_cursor : astart;
            if (start_at <= UINT64_MAX - fmask) {
                cur = (start_at + fmask) & ~fmask;
            }
        }

        int stop_early = 0;
        int vma_has_iov = 0; /* Never coalesce across distinct VMA boundaries (BUG-ebpf-7a). */
        while (cur < v.end && (v.end - cur) >= folio_size &&
               queued <= budget_bytes - folio_size &&
               scanned < NVFOLIOD_MAX_DEMOTE_SCAN_FOLIOS) {
            scanned++;
            if (should_skip && should_skip(cur, skip_ctx)) {
                cur += folio_size;
                continue;
            }
            int can_coalesce = (vma_has_iov &&
                                (uint64_t)(uintptr_t)out_iovs[ni - 1].iov_base +
                                    out_iovs[ni - 1].iov_len == cur &&
                                out_iovs[ni - 1].iov_len + folio_size <= MAX_IOV_BYTES);
            if (can_coalesce) {
                out_iovs[ni - 1].iov_len += folio_size;
            } else {
                if (ni >= max_iovs) {
                    stop_early = 1;
                    break;
                }
                out_iovs[ni].iov_base = (void *)(uintptr_t)cur;
                out_iovs[ni].iov_len = folio_size;
                ni++;
                vma_has_iov = 1;
            }
            queued += folio_size;
            cur += folio_size;
        }
        if (scanned >= NVFOLIOD_MAX_DEMOTE_SCAN_FOLIOS) {
            stop_early = 1;
        }

        if (cur >= v.end || (v.end - cur) < folio_size) {
            idx++;
            if (idx >= tbl->count) {
                idx = 0;
                *next_vaddr_cursor = 0; /* Wrapped past highest VMA end */
            } else {
                *next_vaddr_cursor = tbl->vmas[idx].start;
            }
            if (stop_early) break;
        } else {
            *next_vaddr_cursor = cur;
            break;
        }
    }

    if (out_queued_bytes) *out_queued_bytes = queued;
    return ni;
}

uint64_t nvfoliod_gib_to_bytes_saturated(double gib) {
    if (!isfinite(gib) || gib <= 0.0) return 0;
    /* 17179869183.0 GiB is strictly below UINT64_MAX (17179869184.0 GiB - 1 B),
     * preventing IEEE-754 double->uint64_t undefined behavior for huge inputs. */
    if (gib >= 17179869183.0) return UINT64_MAX;
    return (uint64_t)(gib * 1073741824.0);
}

int nvfoliod_parse_swap_free_bytes(const char *text, uint64_t *out_bytes) {
    if (!text || !out_bytes) return -EINVAL;
    const char *p = text;
    while (*p) {
        const char *eol = strchr(p, '\n');
        if (strncmp(p, "SwapFree:", 9) == 0) {
            const char *q = p + 9;
            while (*q == ' ' || *q == '\t') q++;
            if (*q == '-' || !isdigit((unsigned char)*q)) return -EINVAL;
            char *end = NULL;
            errno = 0;
            unsigned long long kib = strtoull(q, &end, 10);
            if (errno != 0 || end == q) return -EINVAL;
            if (*end != ' ' && *end != '\t') return -EINVAL;
            while (*end == ' ' || *end == '\t') end++;
            if (end[0] != 'k' || end[1] != 'B') return -EINVAL;
            char after = end[2];
            if (after != '\0' && after != '\n' && after != '\r' &&
                after != ' ' && after != '\t') {
                return -EINVAL;
            }
            if (kib > UINT64_MAX / 1024ULL) return -EOVERFLOW;
            *out_bytes = (uint64_t)kib * 1024ULL;
            return 0;
        }
        if (!eol) break;
        p = eol + 1;
    }
    return -EINVAL;
}

int nvfoliod_read_proc_start_ticks(pid_t pid, uint64_t *out_ticks) {
    if (pid <= 0 || !out_ticks) return -EINVAL;
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -errno;
    char buf[1024];
    ssize_t n;
    do {
        n = read(fd, buf, sizeof(buf) - 1);
    } while (n < 0 && errno == EINTR);
    int saved = errno;
    close(fd);
    if (n <= 0) return n < 0 ? -saved : -EIO;
    buf[n] = '\0';

    /* Parse past last ')' in comm so spaces/parens inside comm never break fields. */
    char *rparen = strrchr(buf, ')');
    if (!rparen || rparen[1] != ' ') return -EINVAL;
    char *p = rparen + 2;
    /* Field 3 is state; field 22 is starttime (19 whitespace-delimited fields later). */
    for (int field = 3; field < 22; field++) {
        while (*p && *p != ' ') p++;
        if (*p != ' ') return -EINVAL;
        while (*p == ' ') p++;
    }
    if (!isdigit((unsigned char)*p)) return -EINVAL;
    char *end = NULL;
    errno = 0;
    unsigned long long ticks = strtoull(p, &end, 10);
    if (errno != 0 || end == p) return -EINVAL;
    *out_ticks = (uint64_t)ticks;
    return 0;
}

int nvfoliod_resolve_cgroup_psi_path(const char *cgroup_text, char *out_path, size_t out_cap) {
    if (!cgroup_text || !out_path || out_cap < 32) return -EINVAL;
    const char *p = cgroup_text;
    while (*p) {
        const char *eol = strchr(p, '\n');
        if (strncmp(p, "0::", 3) == 0) {
            const char *rel = p + 3;
            size_t rlen = eol ? (size_t)(eol - rel) : strlen(rel);
            while (rlen > 0 && (rel[rlen - 1] == '\r' || rel[rlen - 1] == '\n')) rlen--;
            if (rlen == 0 || rel[0] != '/') return -EINVAL;
            /* Reject any path traversal segment (".."), while allowing benign cgroup
             * names containing ".." inside a filename (e.g. "ci-job-v1..v2.scope"). */
            size_t i = 0;
            while (i < rlen) {
                while (i < rlen && rel[i] == '/') i++;
                size_t seg_start = i;
                while (i < rlen && rel[i] != '/') i++;
                size_t seg_len = i - seg_start;
                if (seg_len == 2u && rel[seg_start] == '.' && rel[seg_start + 1u] == '.') {
                    return -EINVAL;
                }
            }
            while (rlen > 0 && rel[rlen - 1u] == '/') rlen--;
            int w = snprintf(out_path, out_cap, "/sys/fs/cgroup%.*s/memory.pressure",
                             (int)rlen, rel);
            if (w < 0 || (size_t)w >= out_cap) return -ENAMETOOLONG;
            return 0;
        }
        if (!eol) break;
        p = eol + 1;
    }
    return -ENOENT;
}

static int read_small_file_nofollow(const char *path, char *buf, size_t cap) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -errno;
    ssize_t n;
    do {
        n = read(fd, buf, cap - 1);
    } while (n < 0 && errno == EINTR);
    int saved = errno;
    close(fd);
    if (n < 0) return -saved;
    buf[n] = '\0';
    return 0;
}

/* --- Recent-prefetch tracker (per-TID seq + monotonic TTL, strict intra-folio separation) --- */

static inline uint32_t pf_set_idx(uint64_t vaddr, uint32_t shift) {
    uint64_t x = vaddr >> shift;
    x ^= x >> 17;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 31;
    return (uint32_t)(x & (NVFOLIOD_PF_SETS - 1u));
}

static inline uint32_t pf_tid_set_idx(uint32_t tid) {
    uint32_t x = tid * 2654435761u;
    x ^= x >> 16;
    return x & (NVFOLIOD_PF_TID_SETS - 1u);
}

static inline const nvfoliod_pf_tid_slot_t *pf_tid_lookup_const(const nvfoliod_pf_tracker_t *tr,
                                                                uint32_t tid) {
    uint32_t s = pf_tid_set_idx(tid);
    for (uint32_t w = 0; w < NVFOLIOD_PF_TID_WAYS; w++) {
        const nvfoliod_pf_tid_slot_t *ts = &tr->tids[s][w];
        if (ts->valid && ts->tid == tid) return ts;
    }
    return NULL;
}

static inline nvfoliod_pf_tid_slot_t *pf_tid_get_or_alloc(nvfoliod_pf_tracker_t *tr,
                                                          uint32_t tid,
                                                          uint64_t cur_ns) {
    uint32_t s = pf_tid_set_idx(tid);
    uint32_t victim = 0;
    uint64_t oldest_ns = UINT64_MAX;
    for (uint32_t w = 0; w < NVFOLIOD_PF_TID_WAYS; w++) {
        nvfoliod_pf_tid_slot_t *ts = &tr->tids[s][w];
        if (ts->valid && ts->tid == tid) {
            ts->last_seen_ns = cur_ns;
            return ts;
        }
        if (!ts->valid) {
            victim = w;
            oldest_ns = 0;
            break;
        }
        if (ts->last_seen_ns < oldest_ns) {
            oldest_ns = ts->last_seen_ns;
            victim = w;
        }
    }
    nvfoliod_pf_tid_slot_t *slot = &tr->tids[s][victim];
    slot->tid = tid;
    slot->seq = 0;
    slot->last_seen_ns = cur_ns;
    slot->valid = 1;
    return slot;
}

uint32_t nvfoliod_pf_tid_advance(nvfoliod_pf_tracker_t *tr,
                              uint32_t tid,
                              uint64_t cur_ns) {
    if (!tr) return 0;
    tr->seq++;
    nvfoliod_pf_tid_slot_t *ts = pf_tid_get_or_alloc(tr, tid, cur_ns);
    ts->seq++;
    ts->last_seen_ns = cur_ns;
    return ts->seq;
}

static inline int pf_slot_expired(const nvfoliod_pf_tracker_t *tr,
                                  const nvfoliod_pf_slot_t *sl,
                                  uint64_t cur_ns,
                                  uint64_t ttl_ns) {
    if (ttl_ns > 0 && cur_ns >= sl->issued_ns && (cur_ns - sl->issued_ns) > ttl_ns) return 1;
    const nvfoliod_pf_tid_slot_t *ts = pf_tid_lookup_const(tr, sl->tid);
    if (ts) {
        if ((uint32_t)(ts->seq - sl->seq) > NVFOLIOD_PF_TTL_SEQS) return 1;
        return 0;
    }
    /* If sl->tid was evicted from the 512-entry TID table (>512 concurrent threads),
     * rely on monotonic ttl_ns (or expire immediately if ttl_ns == 0). */
    return (ttl_ns == 0) ? 1 : 0;
}

static inline uint32_t pf_slot_seq_age(const nvfoliod_pf_tracker_t *tr,
                                       const nvfoliod_pf_slot_t *sl) {
    const nvfoliod_pf_tid_slot_t *ts = pf_tid_lookup_const(tr, sl->tid);
    if (!ts) return NVFOLIOD_PF_TTL_SEQS + 1u;
    return (uint32_t)(ts->seq - sl->seq);
}

static inline void pf_account_wasted_if_spec(const nvfoliod_pf_slot_t *sl,
                                             nvfoliod_stats_t *stats,
                                             struct predictor *pred) {
    if (!sl->is_intra && !sl->hit) {
        if (stats) stats->prefetch_wasted++;
        if (pred) predictor_feedback_tid(pred, sl->tid, 0);
    }
}

int nvfoliod_pf_lookup_hit(nvfoliod_pf_tracker_t *tr,
                        uint32_t folio_shift,
                        uint64_t vaddr,
                        uint64_t cur_ns,
                        uint64_t ttl_ns,
                        nvfoliod_stats_t *stats,
                        struct predictor *pred) {
    if (!tr || tr->live_count == 0) return 0;
    uint32_t s = pf_set_idx(vaddr, folio_shift);
    for (uint32_t w = 0; w < NVFOLIOD_PF_WAYS; w++) {
        nvfoliod_pf_slot_t *sl = &tr->tab[s][w];
        if (!sl->valid || sl->vaddr != vaddr) continue;
        if (pf_slot_expired(tr, sl, cur_ns, ttl_ns)) {
            pf_account_wasted_if_spec(sl, stats, pred);
            sl->valid = 0;
            if (tr->live_count > 0) tr->live_count--;
            continue;
        }
        /* Demand-miss intra-folio completions are NEVER counted as speculative hits. */
        if (sl->is_intra) return 0;
        if (!sl->hit) {
            sl->hit = 1;
            if (stats) stats->prefetch_hits++;
            if (pred) predictor_feedback_tid(pred, sl->tid, 1);
        }
        return 1;
    }
    return 0;
}

int nvfoliod_pf_is_recent(const nvfoliod_pf_tracker_t *tr,
                       uint32_t folio_shift,
                       uint64_t vaddr,
                       uint64_t cur_ns,
                       uint64_t ttl_ns) {
    if (!tr || tr->live_count == 0) return 0;
    uint32_t s = pf_set_idx(vaddr, folio_shift);
    for (uint32_t w = 0; w < NVFOLIOD_PF_WAYS; w++) {
        const nvfoliod_pf_slot_t *sl = &tr->tab[s][w];
        if (sl->valid && sl->vaddr == vaddr &&
            !pf_slot_expired(tr, sl, cur_ns, ttl_ns)) {
            return 1;
        }
    }
    return 0;
}

void nvfoliod_pf_record_issued(nvfoliod_pf_tracker_t *tr,
                            uint32_t folio_shift,
                            uint64_t vaddr,
                            uint32_t tid,
                            uint64_t cur_ns,
                            uint64_t ttl_ns,
                            uint8_t is_intra,
                            nvfoliod_stats_t *stats,
                            struct predictor *pred) {
    if (!tr) return;
    if (stats) {
        if (is_intra) stats->intra_folio_completions++;
        else stats->prefetch_folios_issued++;
    }

    nvfoliod_pf_tid_slot_t *tentry = pf_tid_get_or_alloc(tr, tid, cur_ns);
    uint32_t tid_seq = tentry->seq;

    uint32_t s = pf_set_idx(vaddr, folio_shift);
    uint32_t victim = 0;
    int best_exp = -1;
    uint64_t best_age_ns = 0;
    uint32_t best_seq_age = 0;

    for (uint32_t w = 0; w < NVFOLIOD_PF_WAYS; w++) {
        nvfoliod_pf_slot_t *sl = &tr->tab[s][w];
        if (!sl->valid) {
            victim = w;
            goto place;
        }
        if (sl->vaddr == vaddr) {
            /* Always account a displaced active unhit speculative slot so
             * prefetch_hits + prefetch_wasted + active_unhit_spec == prefetch_folios_issued. */
            pf_account_wasted_if_spec(sl, stats, pred);
            victim = w;
            goto place;
        }
        int exp = pf_slot_expired(tr, sl, cur_ns, ttl_ns);
        uint64_t age_ns = (cur_ns >= sl->issued_ns) ? (cur_ns - sl->issued_ns) : 0ULL;
        uint32_t seq_age = pf_slot_seq_age(tr, sl);
        if (best_exp < 0 || exp > best_exp ||
            (exp == best_exp && (age_ns > best_age_ns ||
                                 (age_ns == best_age_ns && seq_age > best_seq_age)))) {
            best_exp = exp;
            best_age_ns = age_ns;
            best_seq_age = seq_age;
            victim = w;
        }
    }

    if (tr->tab[s][victim].valid) {
        pf_account_wasted_if_spec(&tr->tab[s][victim], stats, pred);
    }

place:
    if (!tr->tab[s][victim].valid) {
        tr->live_count++;
    }
    tr->tab[s][victim].vaddr = vaddr;
    tr->tab[s][victim].issued_ns = cur_ns;
    tr->tab[s][victim].tid = tid;
    tr->tab[s][victim].seq = tid_seq;
    tr->tab[s][victim].valid = 1;
    tr->tab[s][victim].hit = 0;
    tr->tab[s][victim].is_intra = is_intra ? 1u : 0u;
}

void nvfoliod_pf_expire_step(nvfoliod_pf_tracker_t *tr,
                          uint64_t cur_ns,
                          uint64_t ttl_ns,
                          nvfoliod_stats_t *stats,
                          struct predictor *pred) {
    if (!tr || tr->live_count == 0) return;
    /* Bounded O(1) incremental sweep so unused prefetches report waste promptly on hot path. */
    for (uint32_t k = 0; k < 4u && tr->live_count > 0; k++) {
        uint32_t s = tr->sweep_cursor & (NVFOLIOD_PF_SETS - 1u);
        tr->sweep_cursor++;
        for (uint32_t w = 0; w < NVFOLIOD_PF_WAYS; w++) {
            nvfoliod_pf_slot_t *sl = &tr->tab[s][w];
            if (sl->valid && pf_slot_expired(tr, sl, cur_ns, ttl_ns)) {
                pf_account_wasted_if_spec(sl, stats, pred);
                sl->valid = 0;
                if (tr->live_count > 0) tr->live_count--;
                if (tr->live_count == 0) return;
            }
        }
    }
}

void nvfoliod_pf_expire_idle(nvfoliod_pf_tracker_t *tr,
                          uint64_t cur_ns,
                          uint64_t ttl_ns,
                          nvfoliod_stats_t *stats,
                          struct predictor *pred) {
    if (!tr || tr->live_count == 0) return;
    /* Full monotonic-TTL sweep during housekeeping so idle targets release stale slots. */
    for (uint32_t s = 0; s < NVFOLIOD_PF_SETS && tr->live_count > 0; s++) {
        for (uint32_t w = 0; w < NVFOLIOD_PF_WAYS; w++) {
            nvfoliod_pf_slot_t *sl = &tr->tab[s][w];
            if (sl->valid && pf_slot_expired(tr, sl, cur_ns, ttl_ns)) {
                pf_account_wasted_if_spec(sl, stats, pred);
                sl->valid = 0;
                if (tr->live_count > 0) tr->live_count--;
                if (tr->live_count == 0) return;
            }
        }
    }
}

/* --- Per-PID daemon state --- */

typedef struct {
    pid_t pid;
    int pidfd;
    int maps_fd;                 /* Persistent /proc/<pid>/maps FD for PROCMAP_QUERY (-1 if off) */
    int alive;
    uint64_t target_id;
    uint64_t start_ticks;
    predictor_t *pred;
    nvfoliod_vma_table_t vmas;
    uint64_t last_vma_refresh_ns;
    uint64_t last_miss_refresh_ns;
    uint64_t last_psi_refresh_ns;
    char psi_path[4096];
    uint8_t logged_vma_trunc;
    uint8_t logged_psi_fallback;

    nvfoliod_pf_tracker_t pf;
    uint64_t demote_next_vaddr;
} target_proc_t;

typedef struct {
    const nvfoliod_config_t *cfg;
    size_t folio_size;
    target_proc_t targets[NVFOLIOD_MAX_TARGET_PIDS];
    size_t num_targets;
    uint64_t next_target_id;
    nvfoliod_stats_t stats;
    int target_map_fd;
    int procmap_query_state;     /* 0 = untested, 1 = supported, -1 = unsupported (fallback smaps) */
    size_t demote_rr_cursor;
    uint64_t demote_credit_bytes;
    uint64_t last_host_psi_log_ns;
} daemon_ctx_t;

static int target_identity_valid(const target_proc_t *tp) {
    if (!tp || tp->pidfd < 0 || tp->pid <= 1) return 0;
    if (poll_pidfd_dead(tp->pidfd)) return 0;
    uint64_t cur_ticks = 0;
    if (nvfoliod_read_proc_start_ticks(tp->pid, &cur_ticks) != 0) return 0;
    return cur_ticks == tp->start_ticks;
}

static int refresh_vmas(daemon_ctx_t *ctx,
                        target_proc_t *tp,
                        uint64_t ts_ns,
                        int force,
                        int *out_changed) {
    if (out_changed) *out_changed = 0;
    /* Always check pidfd liveness BEFORE -EAGAIN miss backoff so exited targets
     * are reaped immediately instead of staying alive across recycled-PID faults. */
    if (!tp || tp->pidfd < 0 || poll_pidfd_dead(tp->pidfd)) {
        if (tp) nvfoliod_vma_table_free(&tp->vmas);
        return -ESRCH;
    }
    if (!force && tp->last_miss_refresh_ns != 0 &&
        ts_ns >= tp->last_miss_refresh_ns &&
        (ts_ns - tp->last_miss_refresh_ns) < NVFOLIOD_VMA_MISS_MIN_NS) {
        return -EAGAIN;
    }
    if (!force) {
        /* Advance attempt timestamp before open/parse so persistent errors never storm. */
        tp->last_miss_refresh_ns = ts_ns;
    }
    if (!target_identity_valid(tp)) {
        nvfoliod_vma_table_free(&tp->vmas);
        return -ESRCH;
    }

    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/smaps", (int)tp->pid);
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -errno;
    FILE *fp = fdopen(fd, "r");
    if (!fp) {
        int err = -errno;
        close(fd);
        return err;
    }

    nvfoliod_vma_table_t fresh;
    memset(&fresh, 0, sizeof(fresh));
    int rc = nvfoliod_parse_smaps_fp(fp, &fresh);
    fclose(fp);
    if (rc != 0) {
        nvfoliod_vma_table_free(&fresh);
        return rc;
    }
    if (!target_identity_valid(tp)) {
        nvfoliod_vma_table_free(&fresh);
        nvfoliod_vma_table_free(&tp->vmas);
        return -ESRCH;
    }

    vma_commit_update(&tp->vmas, &fresh, out_changed);
    tp->last_vma_refresh_ns = ts_ns;

    if (tp->vmas.truncated) {
        if (ctx) ctx->stats.vma_truncations++;
        if (!tp->logged_vma_trunc) {
            tp->logged_vma_trunc = 1;
            fprintf(stderr,
                    "nvfoliod: warning: pid %d has >%u eligible VMAs; list truncated (fail-closed)\n",
                    (int)tp->pid, NVFOLIOD_MAX_VMAS);
        }
    }
    return 0;
}

static target_proc_t *find_target_by_id(daemon_ctx_t *ctx, uint64_t target_id) {
    if (target_id == 0) return NULL;
    for (size_t i = 0; i < ctx->num_targets; i++) {
        if (ctx->targets[i].alive && ctx->targets[i].target_id == target_id) {
            return &ctx->targets[i];
        }
    }
    return NULL;
}

static void retire_target(daemon_ctx_t *ctx, target_proc_t *tp) {
    if (!tp->alive) return;
    tp->alive = 0;
    /* Delete task-storage entry BEFORE closing pidfd (task storage keys on open pidfd). */
    if (ctx->target_map_fd >= 0 && tp->pidfd >= 0) {
        int key_pidfd = tp->pidfd;
        (void)bpf_map_delete_elem(ctx->target_map_fd, &key_pidfd);
    }
    if (tp->maps_fd >= 0) {
        close(tp->maps_fd);
        tp->maps_fd = -1;
    }
    if (tp->pidfd >= 0) {
        close(tp->pidfd);
        tp->pidfd = -1;
    }
    predictor_destroy(tp->pred);
    tp->pred = NULL;
    nvfoliod_vma_table_free(&tp->vmas);
}

static int on_ringbuf_sample(void *vctx, void *data, size_t size) {
    daemon_ctx_t *ctx = (daemon_ctx_t *)vctx;
    if (size < sizeof(struct nvfoliod_swap_evt)) return 0;

    const struct nvfoliod_swap_evt *evt = (const struct nvfoliod_swap_evt *)data;
    target_proc_t *tp = find_target_by_id(ctx, evt->target_id);
    if (!tp) return 0;
    if (poll_pidfd_dead(tp->pidfd)) {
        retire_target(ctx, tp);
        return 0;
    }
    ctx->stats.events_received++;

    if (evt->vma_start > evt->vma_end) {
        ctx->stats.events_ignored_vma++;
        return 0;
    }
    int has_bpf_vma = (evt->vma_start < evt->vma_end);
    if (has_bpf_vma &&
        !range_within_bounds(evt->folio_vaddr, ctx->folio_size, evt->vma_start, evt->vma_end)) {
        ctx->stats.events_ignored_vma++;
        return 0;
    }

    uint64_t ts = now_ns();
    nvfoliod_vma_t fast_vma = { 0, 0 };
    nvfoliod_vma_table_t fast_tbl = { &fast_vma, 1, 1, 0, 0 };
    const nvfoliod_vma_table_t *active_vmas = &tp->vmas;
    int used_procmap_fast = 0;

    /* O(log N) PROCMAP_QUERY fast path strictly on prefetch after BPF vm_flags filtering
     * (never used for cold demotion, which always uses smaps VmFlags parsing). */
    if (has_bpf_vma && tp->maps_fd >= 0 && ctx->procmap_query_state == 1) {
        nvfoliod_vma_t q_vma = { 0, 0 };
        int qrc = nvfoliod_procmap_query_vma(tp->maps_fd, evt->folio_vaddr, ctx->folio_size, &q_vma);
        if (qrc == 1) {
            uint64_t eff_start = q_vma.start > evt->vma_start ? q_vma.start : evt->vma_start;
            uint64_t eff_end = q_vma.end < evt->vma_end ? q_vma.end : evt->vma_end;
            if (eff_start >= eff_end ||
                !range_within_bounds(evt->folio_vaddr, ctx->folio_size, eff_start, eff_end)) {
                ctx->stats.events_ignored_vma++;
                return 0;
            }
            fast_vma.start = eff_start;
            fast_vma.end = eff_end;
            active_vmas = &fast_tbl;
            used_procmap_fast = 1;
        } else if (qrc == 0) {
            ctx->stats.events_ignored_vma++;
            return 0;
        } else if (qrc == -ESRCH) {
            retire_target(ctx, tp);
            return 0;
        } else if (qrc == -ENOTTY || qrc == -EINVAL || qrc == -EOPNOTSUPP || qrc == -ENOSYS) {
            for (size_t ti = 0; ti < ctx->num_targets; ti++) {
                if (ctx->targets[ti].maps_fd >= 0) {
                    close(ctx->targets[ti].maps_fd);
                    ctx->targets[ti].maps_fd = -1;
                }
            }
            ctx->procmap_query_state = -1;
        } else {
            ctx->stats.events_ignored_vma++;
            return 0;
        }
    }

    if (!used_procmap_fast) {
        int vma_stale = (tp->last_vma_refresh_ns == 0 ||
                         (ts >= tp->last_vma_refresh_ns &&
                          (ts - tp->last_vma_refresh_ns) >= NVFOLIOD_VMA_REFRESH_TTL_NS));
        if (vma_stale) {
            int vrc = refresh_vmas(ctx, tp, ts, 0, NULL);
            if (vrc == -ESRCH) {
                retire_target(ctx, tp);
                return 0;
            }
            if (vrc != 0) {
                /* Fail closed while VMA table is past refresh TTL (rate-limited by NVFOLIOD_VMA_MISS_MIN_NS). */
                ctx->stats.events_ignored_vma++;
                return 0;
            }
        }
        /* Detect VMA layout drift (split/shrink/remap inside 1s TTL) or VMA miss immediately. */
        int bounds_drifted = (has_bpf_vma &&
                              !vma_table_has_exact_bounds(&tp->vmas, evt->vma_start, evt->vma_end));
        if (!nvfoliod_vma_allows_range(&tp->vmas, evt->folio_vaddr, ctx->folio_size) ||
            bounds_drifted) {
            if (!vma_stale) {
                int vrc = refresh_vmas(ctx, tp, ts, 0, NULL);
                if (vrc == -ESRCH) {
                    retire_target(ctx, tp);
                    return 0;
                }
            }
            if (!nvfoliod_vma_allows_range(&tp->vmas, evt->folio_vaddr, ctx->folio_size)) {
                ctx->stats.events_ignored_vma++;
                return 0;
            }
        }
        active_vmas = &tp->vmas;
    }

    (void)nvfoliod_pf_tid_advance(&tp->pf, evt->tid, ts);
    nvfoliod_pf_expire_step(&tp->pf, ts, NVFOLIOD_PF_TTL_NS, &ctx->stats, tp->pred);

    int is_write = (evt->fault_flags & 1u) != 0; /* FAULT_FLAG_WRITE = 1 */
    uint64_t folio_idx = evt->folio_vaddr >> ctx->cfg->folio_shift;
    int was_prefetched = nvfoliod_pf_lookup_hit(&tp->pf, ctx->cfg->folio_shift,
                                             evt->folio_vaddr, ts, NVFOLIOD_PF_TTL_NS,
                                             &ctx->stats, tp->pred);

    uint64_t pred_idxs[PF_MAX_BATCH];
    size_t max_d = ctx->cfg->max_prefetch_depth;
    if (max_d > PF_MAX_BATCH) max_d = PF_MAX_BATCH;
    size_t n_preds = predictor_observe_tid(tp->pred, evt->tid, folio_idx, is_write,
                                           pred_idxs, max_d);

    uint64_t cand_addrs[PF_MAX_BATCH + 2u];
    size_t n_cands = 0;
    size_t n_spec = 0;
    int did_intra_folio = 0;

    /* Complete remaining 4 KiB subpages of the faulting folio on a cold miss
     * ONLY when the stream is predictable (n_preds > 0), avoiding random overhead. */
    if (!was_prefetched && n_preds > 0 &&
        ctx->cfg->intra_folio_complete && ctx->folio_size > 4096u) {
        cand_addrs[n_cands++] = evt->folio_vaddr;
        did_intra_folio = 1;
    }

    uint64_t max_idx = 1ULL << (63u - ctx->cfg->folio_shift);
    for (size_t i = 0; i < n_preds && n_cands < PF_MAX_BATCH + 1u; i++) {
        if (pred_idxs[i] >= max_idx) continue;
        uint64_t vaddr = pred_idxs[i] << ctx->cfg->folio_shift;
        if (vaddr == evt->folio_vaddr) continue;
        if (nvfoliod_pf_is_recent(&tp->pf, ctx->cfg->folio_shift, vaddr, ts, NVFOLIOD_PF_TTL_NS)) {
            continue;
        }
        /* Intersect with BOTH kernel-reported faulting VMA bounds AND active VMA bounds
         * (PROCMAP_QUERY intersection on fast path, or smaps allowlist on fallback). */
        if (has_bpf_vma &&
            !range_within_bounds(vaddr, ctx->folio_size, evt->vma_start, evt->vma_end)) {
            continue;
        }
        if (!nvfoliod_vma_allows_range(active_vmas, vaddr, ctx->folio_size)) continue;
        cand_addrs[n_cands++] = vaddr;
        n_spec++;
    }

    if (n_cands == 0) return 0;

    /* Half-wave batching on prefetch hits: wait until >= n_preds/2 new folios are
     * ready before calling process_madvise(), slashing mmap_lock contention ~16x
     * across any adaptive predictor depth while keeping demand misses immediate. */
    size_t min_wave = n_preds >= 4u ? (n_preds / 2u) : 1u;
    if (was_prefetched && n_spec < min_wave) {
        return 0;
    }

    struct iovec iovs[PF_MAX_BATCH + 2u];
    size_t n_iovs = nvfoliod_build_clamped_iovs(active_vmas, cand_addrs, n_cands,
                                             ctx->folio_size, MAX_IOV_BYTES,
                                             iovs, PF_MAX_BATCH + 2u);
    if (n_iovs == 0) return 0;

    size_t total_iov_bytes = 0;
    for (size_t k = 0; k < n_iovs; k++) total_iov_bytes += iovs[k].iov_len;

    ssize_t rc = sys_process_madvise(tp->pidfd, iovs, n_iovs, MADV_WILLNEED, 0);
    ctx->stats.prefetch_syscalls++;
    if (rc < 0) {
        int err = errno;
        if (err == ESRCH || poll_pidfd_dead(tp->pidfd)) {
            retire_target(ctx, tp);
        } else if (err == ENOMEM) {
            /* Benign concurrent VMA unmap/remap: refresh smaps cleanly on fallback path. */
            if (!used_procmap_fast && refresh_vmas(ctx, tp, ts, 1, NULL) == -ESRCH) {
                retire_target(ctx, tp);
            }
        } else {
            ctx->stats.prefetch_syscall_errors++;
            if (!used_procmap_fast && (err == EINVAL || err == EFAULT) &&
                refresh_vmas(ctx, tp, ts, 1, NULL) == -ESRCH) {
                retire_target(ctx, tp);
            }
        }
    } else {
        size_t adv_total = (size_t)rc;
        if (adv_total > total_iov_bytes) adv_total = total_iov_bytes;
        /* Record ONLY folios covered by the actual rc bytes advised (no phantom hits/waste). */
        size_t rem = adv_total;
        for (size_t k = 0; k < n_iovs && rem >= ctx->folio_size; k++) {
            size_t adv = iovs[k].iov_len < rem ? iovs[k].iov_len : rem;
            uint64_t base = (uint64_t)(uintptr_t)iovs[k].iov_base;
            for (size_t off = 0; off + ctx->folio_size <= adv; off += ctx->folio_size) {
                uint64_t fa = base + off;
                uint8_t is_intra = (did_intra_folio && fa == evt->folio_vaddr) ? 1u : 0u;
                nvfoliod_pf_record_issued(&tp->pf, ctx->cfg->folio_shift, fa, evt->tid,
                                       ts, NVFOLIOD_PF_TTL_NS, is_intra, &ctx->stats, tp->pred);
            }
            rem -= adv;
        }
        /* Partial return (0 <= rc < total_iov_bytes) signals a VMA hole/remap: refresh fallback table. */
        if ((size_t)rc < total_iov_bytes) {
            if (!used_procmap_fast && refresh_vmas(ctx, tp, ts, 1, NULL) == -ESRCH) {
                retire_target(ctx, tp);
            }
        }
    }
    return 0;
}

typedef struct {
    const nvfoliod_pf_tracker_t *pf;
    uint32_t folio_shift;
    uint64_t cur_ns;
} demote_skip_ctx_t;

static int demote_should_skip_recent(uint64_t folio_vaddr, void *vctx) {
    const demote_skip_ctx_t *sc = (const demote_skip_ctx_t *)vctx;
    return nvfoliod_pf_is_recent(sc->pf, sc->folio_shift, folio_vaddr,
                              sc->cur_ns, NVFOLIOD_PF_TTL_NS);
}

static void refresh_target_psi_path(target_proc_t *tp, uint64_t cur_ns, int log_missing) {
    if (!tp || !target_identity_valid(tp)) return;
    tp->last_psi_refresh_ns = cur_ns;
    char cg_path[64];
    char cg_buf[4096];
    snprintf(cg_path, sizeof(cg_path), "/proc/%d/cgroup", (int)tp->pid);
    char resolved[sizeof(tp->psi_path)];
    if (read_small_file_nofollow(cg_path, cg_buf, sizeof(cg_buf)) == 0 &&
        nvfoliod_resolve_cgroup_psi_path(cg_buf, resolved, sizeof(resolved)) == 0) {
        if (strcmp(tp->psi_path, resolved) != 0) {
            snprintf(tp->psi_path, sizeof(tp->psi_path), "%s", resolved);
            tp->logged_psi_fallback = 0;
        }
        return;
    }
    tp->psi_path[0] = '\0';
    if (log_missing && !tp->logged_psi_fallback) {
        tp->logged_psi_fallback = 1;
        fprintf(stderr,
                "nvfoliod: info: pid %d has no cgroup v2 PSI path; using host PSI gate\n",
                (int)tp->pid);
    }
}

/* Attempt cold demotion on one target within target_budget bytes (caller has already
 * passed the host PSI and SwapFree gates). Returns bytes charged against the global
 * tick budget (0 if skipped/nothing queued). */
static uint64_t maybe_demote_cold(daemon_ctx_t *ctx,
                                  target_proc_t *tp,
                                  uint64_t cur_ns,
                                  const char *host_psi_buf,
                                  uint64_t target_budget) {
    if (!tp->alive || target_budget < ctx->folio_size) return 0;

    /* Periodically re-resolve /proc/<pid>/cgroup so migrated targets stay under dual PSI. */
    if (tp->last_psi_refresh_ns == 0 ||
        (cur_ns >= tp->last_psi_refresh_ns &&
         (cur_ns - tp->last_psi_refresh_ns) >= NVFOLIOD_PSI_PATH_REFRESH_NS)) {
        refresh_target_psi_path(tp, cur_ns, 1);
    }

    /* Per-target cgroup PSI check layered on top of already-verified host PSI. */
    if (tp->psi_path[0]) {
        char cg_buf[4096];
        int prc = read_small_file_nofollow(tp->psi_path, cg_buf, sizeof(cg_buf));
        if (prc == -ENOENT || prc == -ENOTDIR) {
            /* Target may have migrated or recreated its cgroup: re-resolve immediately. */
            refresh_target_psi_path(tp, cur_ns, 1);
            if (tp->psi_path[0]) {
                prc = read_small_file_nofollow(tp->psi_path, cg_buf, sizeof(cg_buf));
            }
        }
        if (tp->psi_path[0]) {
            if (prc == 0) {
                const char *reason = NULL;
                if (!nvfoliod_psi_gate_allows(host_psi_buf, cg_buf, ctx->cfg->psi_cap_avg10, &reason)) {
                    ctx->stats.demote_skipped_psi++;
                    return 0;
                }
            } else if (prc == -ENOENT || prc == -ENOTDIR) {
                if (!tp->logged_psi_fallback) {
                    tp->logged_psi_fallback = 1;
                    fprintf(stderr,
                            "nvfoliod: info: pid %d cgroup PSI (%s) unavailable (%d); using host PSI gate\n",
                            (int)tp->pid, tp->psi_path, prc);
                }
            } else {
                ctx->stats.demote_skipped_psi++;
                return 0;
            }
        }
    }

    /* Always refresh /proc/<pid>/smaps before demoting so remapped file/GPU/uffd/mlock
     * VMAs are never advised. Monotonic demote_next_vaddr survives VMA churn cleanly. */
    int vrc = refresh_vmas(ctx, tp, cur_ns, 1, NULL);
    if (vrc == -ESRCH) {
        retire_target(ctx, tp);
        return 0;
    }
    if (vrc != 0 || tp->vmas.count == 0) {
        return 0;
    }

    demote_skip_ctx_t sctx = {
        .pf = &tp->pf,
        .folio_shift = ctx->cfg->folio_shift,
        .cur_ns = cur_ns,
    };
    struct iovec iovs[32];
    uint64_t queued = 0;
    size_t ni = nvfoliod_plan_demote_iovs(&tp->vmas, ctx->folio_size, target_budget,
                                       &tp->demote_next_vaddr,
                                       demote_should_skip_recent, &sctx,
                                       iovs, 32u, &queued);
    if (ni == 0 || queued == 0) return 0;

    int advice = ctx->cfg->demote_use_pageout ? MADV_PAGEOUT : MADV_COLD;
    ssize_t rc = sys_process_madvise(tp->pidfd, iovs, ni, advice, 0);
    if (rc > 0) {
        uint64_t advised = (uint64_t)rc;
        ctx->stats.demote_advised_bytes += advised;
        if (advised < queued) {
            if (refresh_vmas(ctx, tp, now_ns(), 1, NULL) == -ESRCH) retire_target(ctx, tp);
        }
        return advised;
    }
    if (rc == 0) {
        if (refresh_vmas(ctx, tp, now_ns(), 1, NULL) == -ESRCH) retire_target(ctx, tp);
        return 0;
    }
    int err = errno;
    if (err == ESRCH || poll_pidfd_dead(tp->pidfd)) {
        retire_target(ctx, tp);
    } else if (err == ENOMEM || err == EINVAL || err == EFAULT) {
        if (refresh_vmas(ctx, tp, now_ns(), 1, NULL) == -ESRCH) retire_target(ctx, tp);
    }
    return 0;
}

static void run_demote_housekeeping_tick(daemon_ctx_t *ctx,
                                         uint64_t cur_ns,
                                         uint32_t hk_ms,
                                         size_t alive_cnt) {
    if (ctx->cfg->demote_cold_mb <= 0 || alive_cnt == 0 || ctx->num_targets == 0) return;

    uint64_t tick_b = nvfoliod_compute_demote_tick_bytes(ctx->cfg->demote_cold_mb, hk_ms);
    if (tick_b == 0) return;

    /* Bounded credit accumulator prevents starvation when tick_b < folio_size while capping
     * single-tick burst strictly to max(tick_b, folio_size) <= NVFOLIOD_DEMOTE_CHUNK_BYTES. */
    uint64_t cap_b = tick_b >= ctx->folio_size ? tick_b : (uint64_t)ctx->folio_size;
    if (cap_b > NVFOLIOD_DEMOTE_CHUNK_BYTES) cap_b = NVFOLIOD_DEMOTE_CHUNK_BYTES;
    ctx->demote_credit_bytes += tick_b;
    if (ctx->demote_credit_bytes > cap_b) ctx->demote_credit_bytes = cap_b;
    if (ctx->demote_credit_bytes < ctx->folio_size) return;

    /* Host /proc/pressure/memory PSI is ALWAYS checked (fail-closed) before any target demotion. */
    char host_psi_buf[4096];
    const char *psi_reason = NULL;
    int hrc = read_small_file_nofollow("/proc/pressure/memory", host_psi_buf, sizeof(host_psi_buf));
    if (hrc != 0 ||
        !nvfoliod_psi_gate_allows(host_psi_buf, NULL, ctx->cfg->psi_cap_avg10, &psi_reason)) {
        ctx->stats.demote_skipped_psi++;
        if (ctx->last_host_psi_log_ns == 0 ||
            (cur_ns >= ctx->last_host_psi_log_ns &&
             cur_ns - ctx->last_host_psi_log_ns >= PSI_LOG_COOLDOWN_NS)) {
            ctx->last_host_psi_log_ns = cur_ns;
            fprintf(stderr, "nvfoliod: demotion halted by host PSI gate (%s, read_rc=%d, cap=%.2f%%)\n",
                    psi_reason ? psi_reason : "host_psi_read_error", hrc, ctx->cfg->psi_cap_avg10);
        }
        return;
    }

    uint64_t tick_budget = (ctx->demote_credit_bytes / ctx->folio_size) * ctx->folio_size;
    if (ctx->cfg->demote_use_pageout) {
        char meminfo_buf[4096];
        uint64_t swap_free = 0;
        if (read_small_file_nofollow("/proc/meminfo", meminfo_buf, sizeof(meminfo_buf)) != 0 ||
            nvfoliod_parse_swap_free_bytes(meminfo_buf, &swap_free) != 0) {
            ctx->stats.demote_skipped_swap++;
            return;
        }
        uint64_t floor_b = nvfoliod_gib_to_bytes_saturated(ctx->cfg->min_swap_free_gib);
        tick_budget = nvfoliod_cap_demote_budget_swap(tick_budget, swap_free, floor_b, ctx->folio_size);
        if (tick_budget < ctx->folio_size) {
            ctx->stats.demote_skipped_swap++;
            return;
        }
    }
    size_t start_rr = ctx->demote_rr_cursor % ctx->num_targets;
    size_t next_rr = (start_rr + 1u) % ctx->num_targets;
    size_t alive_left = alive_cnt;

    for (size_t step = 0;
         step < ctx->num_targets && tick_budget >= ctx->folio_size && alive_left > 0;
         step++) {
        size_t idx = (start_rr + step) % ctx->num_targets;
        target_proc_t *tp = &ctx->targets[idx];
        if (!tp->alive) continue;

        uint64_t target_budget = nvfoliod_demote_target_share(tick_budget, ctx->folio_size, alive_left);
        alive_left--;
        if (target_budget < ctx->folio_size) break;

        uint64_t spent = maybe_demote_cold(ctx, tp, cur_ns, host_psi_buf, target_budget);
        if (spent > 0) {
            if (spent > tick_budget) spent = tick_budget;
            tick_budget -= spent;
            ctx->demote_credit_bytes = (ctx->demote_credit_bytes > spent)
                                           ? (ctx->demote_credit_bytes - spent)
                                           : 0;
            next_rr = (idx + 1u) % ctx->num_targets;
        }
    }
    ctx->demote_rr_cursor = next_rr;
}

static void read_bpf_percpu_stats(int stats_fd, nvfoliod_stats_t *st) {
    if (stats_fd < 0 || !st) return;
    int ncpu = libbpf_num_possible_cpus();
    if (ncpu <= 0 || ncpu > 4096) return;
    uint64_t *vals = calloc((size_t)ncpu, sizeof(uint64_t));
    if (!vals) return;
    uint64_t totals[NVFOLIOD_STAT_MAX] = {0};
    for (uint32_t k = 0; k < NVFOLIOD_STAT_MAX; k++) {
        memset(vals, 0, (size_t)ncpu * sizeof(uint64_t));
        if (bpf_map_lookup_elem(stats_fd, &k, vals) == 0) {
            for (int c = 0; c < ncpu; c++) totals[k] += vals[c];
        }
    }
    free(vals);
    st->bpf_emitted = totals[NVFOLIOD_STAT_EMITTED];
    st->bpf_dropped = totals[NVFOLIOD_STAT_DROPPED];
    st->bpf_deduped = totals[NVFOLIOD_STAT_DEDUPED];
    st->bpf_filtered = totals[NVFOLIOD_STAT_FILTERED];
}

static int libbpf_quiet_print(enum libbpf_print_level level, const char *fmt, va_list ap) {
    if (level > LIBBPF_WARN) return 0;
    return vfprintf(stderr, fmt, ap);
}

int nvfoliod_run(const nvfoliod_config_t *cfg, nvfoliod_stats_t *out_stats) {
    if (!cfg || cfg->num_pids == 0 || cfg->num_pids > NVFOLIOD_MAX_TARGET_PIDS || !cfg->bpf_obj_path) {
        return -EINVAL;
    }
    if (cfg->folio_shift < NVFOLIOD_MIN_FOLIO_SHIFT || cfg->folio_shift > NVFOLIOD_MAX_FOLIO_SHIFT) {
        return -EINVAL;
    }
    if (cfg->max_prefetch_depth == 0 || cfg->max_prefetch_depth > PF_MAX_BATCH) {
        return -EINVAL;
    }
    if (cfg->table_bits != 0 && (cfg->table_bits < 10u || cfg->table_bits > 20u)) {
        return -EINVAL;
    }
    if (cfg->demote_interval_ms != 0 &&
        (cfg->demote_interval_ms < 10u || cfg->demote_interval_ms > 5000u)) {
        return -EINVAL;
    }
    if (cfg->demote_cold_mb < 0 || cfg->demote_cold_mb > 1024) {
        return -EINVAL;
    }
    if (cfg->demote_cold_mb > 0 &&
        (!isfinite(cfg->psi_cap_avg10) || cfg->psi_cap_avg10 <= 0.0 ||
         cfg->psi_cap_avg10 > 100.0 ||
         !isfinite(cfg->min_swap_free_gib) || cfg->min_swap_free_gib < 0.0)) {
        return -EINVAL;
    }
    pid_t self_pid = getpid();
    for (size_t i = 0; i < cfg->num_pids; i++) {
        if (cfg->pids[i] <= 1 || cfg->pids[i] == self_pid) return -EINVAL;
        for (size_t j = i + 1u; j < cfg->num_pids; j++) {
            if (cfg->pids[i] == cfg->pids[j]) return -EINVAL;
        }
    }

    /* Allocate context BEFORE mutating signal dispositions or libbpf callbacks (DS3 Minor 14). */
    daemon_ctx_t *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return -ENOMEM;
    ctx->cfg = cfg;
    ctx->folio_size = (size_t)1u << cfg->folio_shift;
    ctx->target_map_fd = -1;
    for (size_t i = 0; i < NVFOLIOD_MAX_TARGET_PIDS; i++) {
        ctx->targets[i].pidfd = -1;
        ctx->targets[i].maps_fd = -1;
    }

    g_stop = 0;
    struct sigaction sa, old_sigint, old_sigterm;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    int saved_sigint = (sigaction(SIGINT, &sa, &old_sigint) == 0);
    int saved_sigterm = (sigaction(SIGTERM, &sa, &old_sigterm) == 0);

    libbpf_print_fn_t prev_print = NULL;
    if (!cfg->verbose) {
        prev_print = libbpf_set_print(libbpf_quiet_print);
    }

    struct bpf_object *obj = NULL;
    struct bpf_link *link = NULL;
    struct ring_buffer *rb = NULL;
    int stats_fd = -1;
    int rc = 0;

    obj = bpf_object__open_file(cfg->bpf_obj_path, NULL);
    if (!obj) {
        rc = errno ? -errno : -ENOENT;
        fprintf(stderr, "nvfoliod: bpf_object__open_file(%s) failed: %d\n", cfg->bpf_obj_path, rc);
        goto cleanup;
    }
    rc = bpf_object__load(obj);
    if (rc != 0) {
        fprintf(stderr, "nvfoliod: bpf_object__load failed: %d\n", rc);
        goto cleanup;
    }

    int cfg_fd = bpf_object__find_map_fd_by_name(obj, "cfg_map");
    int ev_fd = bpf_object__find_map_fd_by_name(obj, "events");
    ctx->target_map_fd = bpf_object__find_map_fd_by_name(obj, "target_tasks");
    stats_fd = bpf_object__find_map_fd_by_name(obj, "stats_map");
    struct bpf_program *prog = bpf_object__find_program_by_name(obj, "nvfoliod_do_swap_page");
    if (cfg_fd < 0 || ev_fd < 0 || ctx->target_map_fd < 0 || !prog) {
        rc = -ENOENT;
        fprintf(stderr, "nvfoliod: missing BPF program or map in %s\n", cfg->bpf_obj_path);
        goto cleanup;
    }

    uint32_t zero_key = 0;
    struct nvfoliod_bpf_cfg bcfg = {
        .folio_shift = cfg->folio_shift,
        .dedup_enable = cfg->dedup_enable ? 1u : 0u,
    };
    if (bpf_map_update_elem(cfg_fd, &zero_key, &bcfg, 0) != 0) {
        rc = -errno;
        goto cleanup;
    }

    /* Bind each authorized target PID by pidfd + start_ticks BEFORE attaching BPF. */
    uint64_t num_pages = 1ULL << (57u - cfg->folio_shift);
    uint64_t ts = now_ns();
    for (size_t i = 0; i < cfg->num_pids; i++) {
        pid_t pid = cfg->pids[i];
        int pfd = sys_pidfd_open(pid, 0);
        if (pfd < 0) {
            rc = -errno;
            fprintf(stderr, "nvfoliod: pidfd_open(%d) failed: %d\n", (int)pid, rc);
            goto cleanup;
        }
        uint64_t ticks = 0;
        if (nvfoliod_read_proc_start_ticks(pid, &ticks) != 0) {
            close(pfd);
            rc = -ESRCH;
            goto cleanup;
        }
        target_proc_t *tp = &ctx->targets[ctx->num_targets];
        tp->pid = pid;
        tp->pidfd = pfd;
        tp->maps_fd = -1;
        tp->start_ticks = ticks;
        tp->target_id = ++ctx->next_target_id;
        tp->alive = 1;
        tp->pred = predictor_create(PRED_POLICY_HYBRID_H4, num_pages,
                                    cfg->max_prefetch_depth,
                                    cfg->table_bits ? cfg->table_bits : 16u);
        if (!tp->pred) {
            close(pfd);
            tp->pidfd = -1;
            tp->alive = 0;
            rc = -ENOMEM;
            goto cleanup;
        }
        if (ctx->procmap_query_state >= 0) {
            char mpath[64];
            snprintf(mpath, sizeof(mpath), "/proc/%d/maps", (int)pid);
            int mfd = open(mpath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            if (mfd >= 0) {
                if (ctx->procmap_query_state == 0) {
                    int prc = nvfoliod_procmap_query_probe(mfd);
                    if (prc == 1) {
                        ctx->procmap_query_state = 1;
                        tp->maps_fd = mfd;
                    } else if (prc == 0) {
                        ctx->procmap_query_state = -1;
                        close(mfd);
                    } else {
                        close(mfd);
                        if (prc == -ESRCH) {
                            retire_target(ctx, tp);
                            rc = -ESRCH;
                            goto cleanup;
                        }
                    }
                } else {
                    tp->maps_fd = mfd;
                }
            } else if (errno == ENOENT || errno == ESRCH) {
                retire_target(ctx, tp);
                rc = -ESRCH;
                goto cleanup;
            }
        }
        int vrc = refresh_vmas(ctx, tp, ts, 1, NULL);
        if (vrc != 0) {
            retire_target(ctx, tp);
            rc = vrc;
            goto cleanup;
        }
        refresh_target_psi_path(tp, ts, cfg->demote_cold_mb > 0);
        /* Re-verify (pid, start_ticks) + pidfd liveness before exposing task to BPF. */
        if (!target_identity_valid(tp)) {
            retire_target(ctx, tp);
            rc = -ESRCH;
            goto cleanup;
        }
        ctx->num_targets++;

        /* Key BPF_MAP_TYPE_TASK_STORAGE directly on the open pidfd (thread-group leader). */
        int key_pidfd = tp->pidfd;
        uint64_t val_id = tp->target_id;
        if (bpf_map_update_elem(ctx->target_map_fd, &key_pidfd, &val_id, 0) != 0) {
            rc = -errno;
            goto cleanup;
        }
    }

    rb = ring_buffer__new(ev_fd, on_ringbuf_sample, ctx, NULL);
    if (!rb) {
        rc = errno ? -errno : -ENOMEM;
        fprintf(stderr, "nvfoliod: ring_buffer__new failed: %d\n", rc);
        goto cleanup;
    }

    link = bpf_program__attach(prog);
    if (!link) {
        rc = errno ? -errno : -EPERM;
        fprintf(stderr, "nvfoliod: bpf_program__attach(fentry/do_swap_page) failed: %d\n", rc);
        goto cleanup;
    }

    if (cfg->emit_ready_line) {
        /* When --json is requested, emit READY on stderr so stdout remains pure valid JSON. */
        FILE *ready_stream = cfg->emit_json ? stderr : stdout;
        fprintf(ready_stream, "READY\n");
        fflush(ready_stream);
    }

    uint32_t hk_ms = cfg->demote_interval_ms >= 10u ? cfg->demote_interval_ms : 100u;
    uint64_t hk_ns = (uint64_t)hk_ms * 1000000ULL;
    int poll_ms = (int)(hk_ms < 25u ? hk_ms : 25u);
    uint64_t last_housekeep_ns = now_ns();
    while (!g_stop) {
        int prc = ring_buffer__poll(rb, poll_ms);
        if (prc < 0 && prc != -EINTR) {
            rc = prc;
            break;
        }

        uint64_t cur_ns = now_ns();
        if (cur_ns - last_housekeep_ns >= hk_ns) {
            last_housekeep_ns = cur_ns;
            size_t alive_cnt = 0;
            for (size_t i = 0; i < ctx->num_targets; i++) {
                target_proc_t *tp = &ctx->targets[i];
                if (!tp->alive) continue;
                if (poll_pidfd_dead(tp->pidfd)) {
                    retire_target(ctx, tp);
                    continue;
                }
                /* Expire idle targets' prefetch slots via monotonic timestamp TTL. */
                nvfoliod_pf_expire_idle(&tp->pf, cur_ns, NVFOLIOD_PF_TTL_NS, &ctx->stats, tp->pred);
                alive_cnt++;
            }
            if (alive_cnt == 0) break;
            run_demote_housekeeping_tick(ctx, cur_ns, hk_ms, alive_cnt);
        }
    }

    /* Final drain before teardown. */
    (void)ring_buffer__poll(rb, 0);
    read_bpf_percpu_stats(stats_fd, &ctx->stats);

cleanup:
    for (size_t i = 0; i < ctx->num_targets; i++) {
        retire_target(ctx, &ctx->targets[i]);
    }
    if (link) (void)bpf_link__destroy(link);
    if (rb) ring_buffer__free(rb);
    if (obj) bpf_object__close(obj);

    if (out_stats) *out_stats = ctx->stats;
    free(ctx);
    if (!cfg->verbose) {
        (void)libbpf_set_print(prev_print);
    }
    if (saved_sigint) (void)sigaction(SIGINT, &old_sigint, NULL);
    if (saved_sigterm) (void)sigaction(SIGTERM, &old_sigterm, NULL);
    return rc;
}

#ifndef NVFOLIOD_NO_MAIN
static int parse_long_strict(const char *s, long *out) {
    if (!s || *s == '\0' || isspace((unsigned char)*s)) return -EINVAL;
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -EINVAL;
    *out = v;
    return 0;
}

static int parse_ulong_strict(const char *s, unsigned long *out) {
    if (!s || *s == '\0' || *s == '-' || isspace((unsigned char)*s)) return -EINVAL;
    char *end = NULL;
    errno = 0;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -EINVAL;
    *out = v;
    return 0;
}

static int parse_double_strict(const char *s, double *out) {
    if (!s || *s == '\0' || isspace((unsigned char)*s)) return -EINVAL;
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v)) return -EINVAL;
    *out = v;
    return 0;
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "Usage: %s --pid <pid> [--pid <pid2> ...] [options]\n"
            "  --bpf <path>              Path to nvfoliod_bpf.o (default: ./nvfoliod_bpf.o)\n"
            "  --folio-kb <4..2048>      Folio granularity in KiB (power of 2, default: 64)\n"
            "  --depth <1..64>           Max prefetch depth in folios (default: 32)\n"
            "  --no-dedup                Disable in-kernel per-TID sub-folio dedup\n"
            "  --no-intra-folio          Do not WILLNEED remainder of faulting folio\n"
            "  --demote-cold-mb <N>      Global cold-demotion rate limit in MiB/sec across all targets\n"
            "                            (scaled per --demote-interval-ms, capped at 64 MiB/tick; 0=off)\n"
            "  --demote-mode <cold|pageout> Advice for demotion (default: cold; advisory bytes)\n"
            "  --demote-interval-ms <ms> Housekeeping/demotion interval [10,5000] (default: 100)\n"
            "  --psi-cap <pct>           Dual host+cgroup PSI some avg10 cap in (0,100] (default: 1.0)\n"
            "  --min-swap-free-gib <G>   SwapFree floor for pageout (default: 3.0)\n"
            "  --ready                   Emit READY\\n after BPF attach (stderr with --json, else stdout)\n"
            "  --stats / --json          Print final telemetry summary (human on stderr or pure JSON on stdout)\n"
            "  --verbose                 Enable libbpf debug logging\n",
            argv0);
}

static int parse_folio_shift(unsigned long kb, uint32_t *out_shift) {
    if (kb < 4 || kb > 2048 || (kb & (kb - 1)) != 0) return -EINVAL;
    uint32_t s = 10u;
    while ((1UL << (s - 10u)) < kb) s++;
    *out_shift = s;
    return 0;
}

int main(int argc, char **argv) {
    nvfoliod_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.bpf_obj_path = "./nvfoliod_bpf.o";
    cfg.folio_shift = NVFOLIOD_DEFAULT_FOLIO_SHIFT;
    cfg.max_prefetch_depth = 32u;
    cfg.table_bits = 16u;
    cfg.dedup_enable = 1;
    cfg.intra_folio_complete = 1;
    cfg.demote_interval_ms = 100u;
    cfg.psi_cap_avg10 = 1.0;
    cfg.min_swap_free_gib = 3.0;
    int show_stats = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--pid") == 0 && i + 1 < argc) {
            if (cfg.num_pids >= NVFOLIOD_MAX_TARGET_PIDS) {
                fprintf(stderr, "nvfoliod: too many --pid targets (max %u)\n", NVFOLIOD_MAX_TARGET_PIDS);
                return 2;
            }
            long v = 0;
            if (parse_long_strict(argv[++i], &v) != 0 || v <= 1 || v > INT_MAX) {
                fprintf(stderr, "nvfoliod: invalid --pid value\n");
                return 2;
            }
            cfg.pids[cfg.num_pids++] = (pid_t)v;
        } else if (strcmp(argv[i], "--bpf") == 0 && i + 1 < argc) {
            cfg.bpf_obj_path = argv[++i];
        } else if (strcmp(argv[i], "--folio-kb") == 0 && i + 1 < argc) {
            unsigned long kb = 0;
            if (parse_ulong_strict(argv[++i], &kb) != 0 || parse_folio_shift(kb, &cfg.folio_shift) != 0) {
                fprintf(stderr, "nvfoliod: --folio-kb must be power-of-2 in [4, 2048]\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--depth") == 0 && i + 1 < argc) {
            unsigned long d = 0;
            if (parse_ulong_strict(argv[++i], &d) != 0 || d == 0 || d > PF_MAX_BATCH) {
                fprintf(stderr, "nvfoliod: --depth must be in [1, %u]\n", PF_MAX_BATCH);
                return 2;
            }
            cfg.max_prefetch_depth = (uint32_t)d;
        } else if (strcmp(argv[i], "--no-dedup") == 0) {
            cfg.dedup_enable = 0;
        } else if (strcmp(argv[i], "--no-intra-folio") == 0) {
            cfg.intra_folio_complete = 0;
        } else if (strcmp(argv[i], "--demote-cold-mb") == 0 && i + 1 < argc) {
            long mb = 0;
            if (parse_long_strict(argv[++i], &mb) != 0 || mb < 0 || mb > 1024) {
                fprintf(stderr, "nvfoliod: --demote-cold-mb must be in [0, 1024]\n");
                return 2;
            }
            cfg.demote_cold_mb = (int)mb;
        } else if (strcmp(argv[i], "--demote-mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "cold") == 0) cfg.demote_use_pageout = 0;
            else if (strcmp(m, "pageout") == 0) cfg.demote_use_pageout = 1;
            else {
                fprintf(stderr, "nvfoliod: --demote-mode must be 'cold' or 'pageout'\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--demote-interval-ms") == 0 && i + 1 < argc) {
            unsigned long ms = 0;
            if (parse_ulong_strict(argv[++i], &ms) != 0 || ms < 10 || ms > 5000) {
                fprintf(stderr, "nvfoliod: --demote-interval-ms must be in [10, 5000]\n");
                return 2;
            }
            cfg.demote_interval_ms = (uint32_t)ms;
        } else if (strcmp(argv[i], "--psi-cap") == 0 && i + 1 < argc) {
            double v = 0.0;
            if (parse_double_strict(argv[++i], &v) != 0 || v <= 0.0 || v > 100.0) {
                fprintf(stderr, "nvfoliod: --psi-cap must be in (0.0, 100.0]\n");
                return 2;
            }
            cfg.psi_cap_avg10 = v;
        } else if (strcmp(argv[i], "--min-swap-free-gib") == 0 && i + 1 < argc) {
            double v = 0.0;
            if (parse_double_strict(argv[++i], &v) != 0 || v < 0.0) {
                fprintf(stderr, "nvfoliod: invalid --min-swap-free-gib\n");
                return 2;
            }
            cfg.min_swap_free_gib = v;
        } else if (strcmp(argv[i], "--ready") == 0) {
            cfg.emit_ready_line = 1;
        } else if (strcmp(argv[i], "--stats") == 0) {
            show_stats = 1;
        } else if (strcmp(argv[i], "--json") == 0) {
            show_stats = 1;
            cfg.emit_json = 1;
        } else if (strcmp(argv[i], "--verbose") == 0) {
            cfg.verbose = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "nvfoliod: unknown argument '%s'\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }

    if (cfg.num_pids == 0) {
        usage(argv[0]);
        return 2;
    }

    nvfoliod_stats_t st;
    memset(&st, 0, sizeof(st));
    int rc = nvfoliod_run(&cfg, &st);
    if (show_stats) {
        if (cfg.emit_json) {
            printf("{\"rc\":%d,\"events\":%" PRIu64 ",\"ignored_vma\":%" PRIu64
                   ",\"pf_hits\":%" PRIu64 ",\"pf_wasted\":%" PRIu64
                   ",\"pf_folios\":%" PRIu64 ",\"intra_folio\":%" PRIu64
                   ",\"pf_syscalls\":%" PRIu64 ",\"pf_errors\":%" PRIu64
                   ",\"demote_advised_bytes\":%" PRIu64 ",\"demote_bytes\":%" PRIu64
                   ",\"demote_skipped_psi\":%" PRIu64 ",\"demote_skipped_swap\":%" PRIu64
                   ",\"vma_truncations\":%" PRIu64
                   ",\"bpf_emitted\":%" PRIu64 ",\"bpf_dropped\":%" PRIu64
                   ",\"bpf_deduped\":%" PRIu64 ",\"bpf_filtered\":%" PRIu64 "}\n",
                   rc, st.events_received, st.events_ignored_vma,
                   st.prefetch_hits, st.prefetch_wasted,
                   st.prefetch_folios_issued, st.intra_folio_completions,
                   st.prefetch_syscalls, st.prefetch_syscall_errors,
                   st.demote_advised_bytes, st.demote_advised_bytes,
                   st.demote_skipped_psi, st.demote_skipped_swap,
                   st.vma_truncations,
                   st.bpf_emitted, st.bpf_dropped, st.bpf_deduped, st.bpf_filtered);
        } else {
            fprintf(stderr,
                    "[nvfoliod] rc=%d events=%" PRIu64 " ignored_vma=%" PRIu64
                    " pf_hits=%" PRIu64 " pf_wasted=%" PRIu64
                    " pf_folios=%" PRIu64 " intra_folio=%" PRIu64
                    " syscalls=%" PRIu64 " errs=%" PRIu64
                    " demote_advised_bytes=%" PRIu64
                    " skip_psi=%" PRIu64 " skip_swap=%" PRIu64
                    " vma_trunc=%" PRIu64
                    " bpf(emit=%" PRIu64 " drop=%" PRIu64 " dedup=%" PRIu64 " filt=%" PRIu64 ")\n",
                    rc, st.events_received, st.events_ignored_vma,
                    st.prefetch_hits, st.prefetch_wasted,
                    st.prefetch_folios_issued, st.intra_folio_completions,
                    st.prefetch_syscalls, st.prefetch_syscall_errors,
                    st.demote_advised_bytes,
                    st.demote_skipped_psi, st.demote_skipped_swap,
                    st.vma_truncations,
                    st.bpf_emitted, st.bpf_dropped, st.bpf_deduped, st.bpf_filtered);
        }
    }
    return rc == 0 ? 0 : 1;
}
#endif /* NVFOLIOD_NO_MAIN */
