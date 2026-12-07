#ifndef MEMTIER_TEST_UTIL_H
#define MEMTIER_TEST_UTIL_H

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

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
        (void)mkdir(xdg, 0755);
        snprintf(buf, cap, "%s/nvfolio", xdg);
        return buf;
    }
    const char *home = getenv("HOME");
    if (home && home[0] != '\0') {
        char parent[512];
        snprintf(parent, sizeof(parent), "%s/.cache", home);
        (void)mkdir(parent, 0755);
        snprintf(buf, cap, "%s/.cache/nvfolio", home);
        return buf;
    }
    snprintf(buf, cap, "/var/tmp/nvfolio-%lu", (unsigned long)getuid());
    return buf;
}

#ifdef __cplusplus
}
#endif

#endif /* MEMTIER_TEST_UTIL_H */
