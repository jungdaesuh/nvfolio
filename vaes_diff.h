#ifndef MEMTIER_VAES_DIFF_H
#define MEMTIER_VAES_DIFF_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Sub-page (4 KiB) 128-bit content digest & dirty-bitmask diff engine.
 * Computes position-dependent, keyed 2-round Davies-Meyer AES-ENC 128-bit
 * digests with runtime CPUID dispatch (AVX-512 VAES -> AES-NI -> portable
 * scalar AES-128 fallback, all 100% bit-exact) to detect modified 4 KiB
 * subpages after atomic reverse UFFDIO_MOVE with zero WP traps and zero
 * TOCTOU races.
 */

#define VAES_SUBPAGE_BYTES 4096u
#define VAES_MAX_SUBPAGES  64u
#define VAES_64K_SUBPAGES  16u

typedef struct {
    uint64_t lo;
    uint64_t hi;
} vaes_digest128_t;

typedef struct {
    vaes_digest128_t sub[VAES_64K_SUBPAGES];
} vaes_folio64k_digest_t;

/* Compute a 128-bit position-dependent keyed digest over one 4 KiB subpage.
 * When key == NULL, uses a built-in non-zero 128-bit default key.
 * If page4k == NULL && out != NULL, zeroes *out. */
void vaes_hash_4k_keyed(const void *page4k, const vaes_digest128_t *key, vaes_digest128_t *out);

/* Bit-exact portable software AES-ENC 4 KiB keyed digest (parity tests & fallback).
 * Produces 100% bit-for-bit identical output to vaes_hash_4k_keyed().
 * If page4k == NULL && out != NULL, zeroes *out. */
void vaes_hash_4k_scalar_keyed(const void *page4k, const vaes_digest128_t *key, vaes_digest128_t *out);

/* Compute a 128-bit position-dependent digest over one 4 KiB subpage (default key).
 * If page4k == NULL && out != NULL, zeroes *out. */
void vaes_hash_4k(const void *page4k, vaes_digest128_t *out);

/* Portable scalar 4 KiB digest (default key; bit-exact with vaes_hash_4k). */
void vaes_hash_4k_scalar(const void *page4k, vaes_digest128_t *out);

/* Digest n_subpages contiguous 4 KiB subpages (1..64) into out_digests[0..n-1]
 * using key (or built-in default key if key == NULL). Returns 0 or -EINVAL. */
int vaes_digest_folio_keyed(const void *folio,
                            size_t n_subpages,
                            const vaes_digest128_t *key,
                            vaes_digest128_t *out_digests);

/* Digest n_subpages contiguous 4 KiB subpages (1..64) into out_digests[0..n-1]
 * using default key. Returns 0 or -EINVAL. */
int vaes_digest_folio(const void *folio, size_t n_subpages, vaes_digest128_t *out_digests);

/* Checked keyed diff of folio against baseline[0..n-1]; sets bit i in *out_mask
 * iff subpage i changed. If out_new != NULL (may alias baseline), writes fresh digests.
 * On invalid args (folio == NULL, baseline == NULL, out_mask == NULL,
 * n_subpages == 0 or > VAES_MAX_SUBPAGES), sets *out_mask = UINT64_MAX (if non-NULL,
 * fail-safe all-dirty) and returns -EINVAL. Returns 0 on success. */
int vaes_diff_folio_checked(const void *folio,
                            size_t n_subpages,
                            const vaes_digest128_t *baseline,
                            vaes_digest128_t *out_new,
                            const vaes_digest128_t *key,
                            uint64_t *out_mask);

/* Diff folio against baseline[0..n-1] (default key); bit i is 1 iff subpage i changed.
 * If out_new != NULL (may alias baseline), writes the fresh digests.
 * Fail-safe: returns UINT64_MAX (all-dirty) on invalid arguments (NULL pointers,
 * n_subpages == 0 or > VAES_MAX_SUBPAGES) — NEVER returns 0 ("clean") on error. */
uint64_t vaes_diff_folio(const void *folio,
                         size_t n_subpages,
                         const vaes_digest128_t *baseline,
                         vaes_digest128_t *out_new);

/* Digest a 64 KiB folio (16 x 4 KiB subpages) using the default key.
 * If folio64k == NULL && out != NULL, zeroes *out (matching vaes_hash_4k). */
static inline void vaes_digest_64k(const void *folio64k, vaes_folio64k_digest_t *out) {
    if (!out) return;
    if (!folio64k) {
        memset(out, 0, sizeof(*out));
        return;
    }
    (void)vaes_digest_folio(folio64k, VAES_64K_SUBPAGES, out->sub);
}

/* Diff a 64 KiB folio (16 x 4 KiB subpages). Fail-safe: returns 0xFFFFu on invalid args. */
static inline uint16_t vaes_diff_64k(const void *folio64k,
                                     const vaes_folio64k_digest_t *baseline,
                                     vaes_folio64k_digest_t *out_new) {
    return (uint16_t)vaes_diff_folio(folio64k,
                                     VAES_64K_SUBPAGES,
                                     baseline ? baseline->sub : NULL,
                                     out_new ? out_new->sub : NULL);
}

/* Active runtime backend identifier ("avx512-vaes2", "aesni-aes128", or "scalar-aes128"). */
const char *vaes_diff_backend_name(void);

typedef enum {
    VAES_BACKEND_AUTO   = 0,
    VAES_BACKEND_SCALAR = 1,
    VAES_BACKEND_AESNI  = 2,
    VAES_BACKEND_AVX512 = 3,
} vaes_backend_t;

/* Return 1 if backend is supported on the current CPU, 0 otherwise. */
int vaes_backend_supported(vaes_backend_t backend);

/* Compute a 4 KiB keyed digest using an explicit backend (for cross-backend parity tests).
 * Returns 0 on success, -ENOTSUP if unsupported on this CPU, or -EINVAL if out == NULL
 * or backend is invalid. If page4k == NULL && out != NULL, zeroes *out and returns 0. */
int vaes_hash_4k_with_backend(vaes_backend_t backend,
                              const void *page4k,
                              const vaes_digest128_t *key,
                              vaes_digest128_t *out);

#ifdef __cplusplus
}
#endif

#endif /* MEMTIER_VAES_DIFF_H */
