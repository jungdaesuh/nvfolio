#ifndef MEMTIER_TEST_UTIL_H
#define MEMTIER_TEST_UTIL_H

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

/*
 * Portable default backing directory for O_DIRECT tests and benchmarks.
 * Uses $NVFOLIO_CACHE_DIR, then $XDG_CACHE_HOME/nvfolio, then $HOME/.cache/nvfolio,
 * falling back to /var/tmp/nvfolio-<uid> (never /tmp, as tmpfs rejects O_DIRECT).
 */
static inline const char *nvfolio_default_cache_dir(char *buf, size_t cap) {
    const char *env = getenv("NVFOLIO_CACHE_DIR");
    if (env && env[0] != '\0') {
        snprintf(buf, cap, "%s", env);
        return buf;
    }
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] != '\0') {
        mkdir(xdg, 0755);
        snprintf(buf, cap, "%s/nvfolio", xdg);
        return buf;
    }
    const char *home = getenv("HOME");
    if (home && home[0] != '\0') {
        char parent[512];
        snprintf(parent, sizeof(parent), "%s/.cache", home);
        mkdir(parent, 0755);
        snprintf(buf, cap, "%s/.cache/nvfolio", home);
        return buf;
    }
    snprintf(buf, cap, "/var/tmp/nvfolio-%lu", (unsigned long)getuid());
    return buf;
}

/*
 * Deterministic full-page backing-file materialization helper for tests and
 * benchmarks. Writes non-zero words across every byte of every page and syncs
 * so ext4 unwritten-extent zeroing cannot bypass real NVMe reads.
 */
static inline int memtier_materialize_fd(int fd, uint64_t num_pages, size_t page_size, uint64_t seed) {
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
    return (fdatasync(fd) == 0) ? 0 : -errno;
}

#endif /* MEMTIER_TEST_UTIL_H */
