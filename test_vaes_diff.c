#define _GNU_SOURCE
#include "vaes_diff.h"

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                     \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++;                                                         \
        }                                                                         \
    } while (0)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void fill_deterministic(uint8_t *buf, size_t len, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < len; i += 8) {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        memcpy(buf + i, &z, 8);
    }
}

static void test_single_bit_flips_all_subpages(void) {
    uint8_t *folio = aligned_alloc(4096, 65536);
    CHECK(folio != NULL, "aligned_alloc 64K failed");
    if (!folio) return;

    fill_deterministic(folio, 65536, 0x123456789abcdef0ULL);
    vaes_folio64k_digest_t base;
    vaes_digest_64k(folio, &base);

    /* Clean fast-path must return 0. */
    uint16_t clean_mask = vaes_diff_64k(folio, &base, NULL);
    CHECK(clean_mask == 0, "clean folio reported dirty mask 0x%04x", clean_mask);

    /* Single-bit flips in every 4K subpage at start, middle, and end bytes. */
    const size_t offsets[3] = {0, 2047, 4095};
    for (size_t s = 0; s < 16; s++) {
        for (size_t oi = 0; oi < 3; oi++) {
            size_t pos = s * 4096 + offsets[oi];
            for (unsigned bit = 0; bit < 8; bit += 3) {
                folio[pos] ^= (uint8_t)(1u << bit);
                uint16_t mask = vaes_diff_64k(folio, &base, NULL);
                uint16_t expect = (uint16_t)(1u << s);
                CHECK(mask == expect,
                      "subpage %zu off %zu bit %u: got mask 0x%04x, expect 0x%04x",
                      s, offsets[oi], bit, mask, expect);
                folio[pos] ^= (uint8_t)(1u << bit);
            }
        }
    }

    /* Full-dirty check (0xFFFF) + aliasing out_new == baseline update. */
    for (size_t s = 0; s < 16; s++) {
        folio[s * 4096 + s * 17] ^= 0x80;
    }
    vaes_folio64k_digest_t updated = base;
    uint16_t full_mask = vaes_diff_64k(folio, &updated, &updated);
    CHECK(full_mask == 0xFFFFu, "full-dirty got 0x%04x, expect 0xFFFF", full_mask);
    uint16_t after_update = vaes_diff_64k(folio, &updated, NULL);
    CHECK(after_update == 0, "post-update clean check got 0x%04x, expect 0", after_update);

    /* Checkerboard pattern 0xAAAA. */
    for (size_t s = 1; s < 16; s += 2) {
        folio[s * 4096 + 123] ^= 0x01;
    }
    uint16_t cb_mask = vaes_diff_64k(folio, &updated, NULL);
    CHECK(cb_mask == 0xAAAAu, "checkerboard got 0x%04x, expect 0xAAAA", cb_mask);

    free(folio);
}

static void test_non_commutativity_and_scalar(void) {
    uint8_t *page = aligned_alloc(4096, 4096);
    CHECK(page != NULL, "alloc 4K failed");
    if (!page) return;

    fill_deterministic(page, 4096, 0xfeedfacecafebeefULL);
    vaes_digest128_t d0, d1, s0, s1;
    vaes_hash_4k(page, &d0);
    vaes_hash_4k_scalar(page, &s0);

    /* Swap two 64-byte stripes (0 and 64) -> must change BOTH VAES and scalar digests. */
    uint8_t tmp[64];
    memcpy(tmp, page, 64);
    memcpy(page, page + 64, 64);
    memcpy(page + 64, tmp, 64);
    vaes_hash_4k(page, &d1);
    vaes_hash_4k_scalar(page, &s1);
    CHECK(d0.lo != d1.lo || d0.hi != d1.hi, "VAES collided on 64B stripe swap");
    CHECK(s0.lo != s1.lo || s0.hi != s1.hi, "scalar collided on 64B stripe swap");

    /* Restore and swap two 16-byte lanes within the first 64B vector. */
    memcpy(tmp, page, 64);
    memcpy(page, page + 64, 64);
    memcpy(page + 64, tmp, 64);
    uint8_t ltmp[16];
    memcpy(ltmp, page, 16);
    memcpy(page, page + 16, 16);
    memcpy(page + 16, ltmp, 16);
    vaes_hash_4k(page, &d1);
    vaes_hash_4k_scalar(page, &s1);
    CHECK(d0.lo != d1.lo || d0.hi != d1.hi, "VAES collided on 16B lane swap");
    CHECK(s0.lo != s1.lo || s0.hi != s1.hi, "scalar collided on 16B lane swap");

    /* Swap two 256-byte outer-loop blocks (0 and 256) -> tests outer counter sensitivity. */
    memcpy(ltmp, page, 16);
    memcpy(page, page + 16, 16);
    memcpy(page + 16, ltmp, 16);
    uint8_t btmp[256];
    memcpy(btmp, page, 256);
    memcpy(page, page + 256, 256);
    memcpy(page + 256, btmp, 256);
    vaes_hash_4k(page, &d1);
    vaes_hash_4k_scalar(page, &s1);
    CHECK(d0.lo != d1.lo || d0.hi != d1.hi, "VAES collided on 256B block swap");
    CHECK(s0.lo != s1.lo || s0.hi != s1.hi, "scalar collided on 256B block swap");

    /* Single-bit flip on scalar backend. */
    page[4095] ^= 0x01;
    vaes_digest128_t s2;
    vaes_hash_4k_scalar(page, &s2);
    CHECK(s1.lo != s2.lo || s1.hi != s2.hi, "scalar missed single-bit flip at byte 4095");

    free(page);
}

static void test_boundary_and_large_subpages(void) {
    vaes_digest128_t d[64];
    uint8_t *buf = aligned_alloc(4096, 64 * 4096);
    CHECK(buf != NULL, "alloc 256K failed");
    if (!buf) return;
    fill_deterministic(buf, 64 * 4096, 0xabcdef0123456789ULL);

    /* Invalid args on digest -> -EINVAL. */
    CHECK(vaes_digest_folio(NULL, 16, d) == -EINVAL, "NULL folio must return -EINVAL");
    CHECK(vaes_digest_folio(buf, 16, NULL) == -EINVAL, "NULL out must return -EINVAL");
    CHECK(vaes_digest_folio(buf, 0, d) == -EINVAL, "0 subpages must return -EINVAL");
    CHECK(vaes_digest_folio(buf, 65, d) == -EINVAL, "65 subpages must return -EINVAL");
    CHECK(vaes_digest_folio_keyed(NULL, 16, NULL, d) == -EINVAL, "keyed NULL folio must return -EINVAL");

    /* M12 fail-safe: invalid args on diff MUST return UINT64_MAX (0xFFFFu for 64K), NEVER 0! */
    CHECK(vaes_diff_folio(NULL, 16, d, NULL) == UINT64_MAX, "NULL diff must return UINT64_MAX");
    CHECK(vaes_diff_folio(buf, 16, NULL, NULL) == UINT64_MAX, "NULL baseline diff must return UINT64_MAX");
    CHECK(vaes_diff_folio(buf, 0, d, NULL) == UINT64_MAX, "0-subpage diff must return UINT64_MAX");
    CHECK(vaes_diff_folio(buf, 65, d, NULL) == UINT64_MAX, "65-subpage diff must return UINT64_MAX");
    CHECK(vaes_diff_64k(NULL, NULL, NULL) == 0xFFFFu, "vaes_diff_64k(NULL) must return 0xFFFF");

    /* M12 checked diff: invalid args return -EINVAL AND set *out_mask = UINT64_MAX. */
    uint64_t mask = 0;
    CHECK(vaes_diff_folio_checked(NULL, 16, d, NULL, NULL, &mask) == -EINVAL && mask == UINT64_MAX,
          "checked NULL folio must return -EINVAL and UINT64_MAX mask");
    mask = 0;
    CHECK(vaes_diff_folio_checked(buf, 0, d, NULL, NULL, &mask) == -EINVAL && mask == UINT64_MAX,
          "checked 0 subpages must return -EINVAL and UINT64_MAX mask");
    mask = 0;
    CHECK(vaes_diff_folio_checked(buf, 65, d, NULL, NULL, &mask) == -EINVAL && mask == UINT64_MAX,
          "checked 65 subpages must return -EINVAL and UINT64_MAX mask");
    mask = 0;
    CHECK(vaes_diff_folio_checked(buf, 16, NULL, NULL, NULL, &mask) == -EINVAL && mask == UINT64_MAX,
          "checked NULL baseline must return -EINVAL and UINT64_MAX mask");
    CHECK(vaes_diff_folio_checked(buf, 16, d, NULL, NULL, NULL) == -EINVAL,
          "checked NULL out_mask must return -EINVAL");

    /* DS2 Minor 2: NULL page4k with non-NULL out MUST zero *out. */
    const vaes_digest128_t k = {0x1122334455667788ULL, 0x99aabbccddeeff00ULL};
    vaes_digest128_t z = {0xdeadbeefULL, 0xcafebabeULL};
    vaes_hash_4k(NULL, &z);
    CHECK(z.lo == 0 && z.hi == 0, "vaes_hash_4k(NULL) did not zero *out");
    z = (vaes_digest128_t){0xdeadbeefULL, 0xcafebabeULL};
    vaes_hash_4k_keyed(NULL, &k, &z);
    CHECK(z.lo == 0 && z.hi == 0, "vaes_hash_4k_keyed(NULL) did not zero *out");
    z = (vaes_digest128_t){0xdeadbeefULL, 0xcafebabeULL};
    vaes_hash_4k_scalar(NULL, &z);
    CHECK(z.lo == 0 && z.hi == 0, "vaes_hash_4k_scalar(NULL) did not zero *out");
    z = (vaes_digest128_t){0xdeadbeefULL, 0xcafebabeULL};
    vaes_hash_4k_scalar_keyed(NULL, &k, &z);
    CHECK(z.lo == 0 && z.hi == 0, "vaes_hash_4k_scalar_keyed(NULL) did not zero *out");

    /* BUG-subsys-6: vaes_digest_64k(NULL, &d64) MUST deterministically zero *out (matching vaes_hash_4k). */
    vaes_folio64k_digest_t d64;
    memset(&d64, 0xAA, sizeof(d64));
    vaes_digest_64k(NULL, &d64);
    for (size_t s = 0; s < VAES_64K_SUBPAGES; s++) {
        CHECK(d64.sub[s].lo == 0 && d64.sub[s].hi == 0,
              "vaes_digest_64k(NULL) did not zero sub[%zu]", s);
    }
    vaes_digest_64k(NULL, NULL);

    CHECK(vaes_digest_folio(buf, 64, d) == 0, "64-subpage digest failed");
    buf[63 * 4096 + 7] ^= 0x40;
    uint64_t m64 = vaes_diff_folio(buf, 64, d, NULL);
    CHECK(m64 == (1ULL << 63), "bit 63 diff got 0x%016" PRIx64, m64);

    free(buf);
}

static void test_bitexact_vaes_vs_scalar_and_keying(void) {
    uint8_t *page = aligned_alloc(4096, 4096);
    uint8_t *folio = aligned_alloc(4096, 65536);
    CHECK(page != NULL && folio != NULL, "alloc failed");
    if (!page || !folio) {
        free(page);
        free(folio);
        return;
    }

    const vaes_digest128_t keys[4] = {
        {0ULL, 0ULL},
        {0x0123456789abcdefULL, 0xfedcba9876543210ULL},
        {0xdeadbeefcafebabeULL, 0xfeedface13572468ULL},
        {0xffffffffffffffffULL, 0x0000000000000001ULL},
    };

    /* Test all-zero, all-0xFF, ramp, and 32 deterministic random 4 KiB pages across NULL + 4 keys. */
    for (int pat = 0; pat < 35; pat++) {
        if (pat == 0) {
            memset(page, 0x00, 4096);
        } else if (pat == 1) {
            memset(page, 0xff, 4096);
        } else if (pat == 2) {
            for (size_t i = 0; i < 4096; i++) page[i] = (uint8_t)(i * 131u + 7u);
        } else {
            fill_deterministic(page, 4096, 0x100000000ULL + (uint64_t)pat * 0x9e3779b97f4a7c15ULL);
        }

        vaes_digest128_t hw_def, sw_def;
        vaes_hash_4k(page, &hw_def);
        vaes_hash_4k_scalar(page, &sw_def);
        CHECK(hw_def.lo == sw_def.lo && hw_def.hi == sw_def.hi,
              "pat=%d default-key HW/scalar mismatch: HW=(%016" PRIx64 ",%016" PRIx64 ") SW=(%016" PRIx64 ",%016" PRIx64 ")",
              pat, hw_def.lo, hw_def.hi, sw_def.lo, sw_def.hi);

        vaes_digest128_t prev_k = hw_def;
        for (int ki = 0; ki < 4; ki++) {
            vaes_digest128_t hw_k, sw_k;
            vaes_hash_4k_keyed(page, &keys[ki], &hw_k);
            vaes_hash_4k_scalar_keyed(page, &keys[ki], &sw_k);
            CHECK(hw_k.lo == sw_k.lo && hw_k.hi == sw_k.hi,
                  "pat=%d key=%d HW/scalar mismatch: HW=(%016" PRIx64 ",%016" PRIx64 ") SW=(%016" PRIx64 ",%016" PRIx64 ")",
                  pat, ki, hw_k.lo, hw_k.hi, sw_k.lo, sw_k.hi);
            CHECK(hw_k.lo != prev_k.lo || hw_k.hi != prev_k.hi,
                  "pat=%d key=%d collided with previous key digest!", pat, ki);
            prev_k = hw_k;
        }
    }

    /* Keyed folio digest & checked diff round-trip + cross-key separation. */
    fill_deterministic(folio, 65536, 0x777788889999aaaaULL);
    vaes_digest128_t base_k1[16];
    CHECK(vaes_digest_folio_keyed(folio, 16, &keys[1], base_k1) == 0, "keyed folio digest failed");

    uint64_t mask = UINT64_MAX;
    CHECK(vaes_diff_folio_checked(folio, 16, base_k1, NULL, &keys[1], &mask) == 0 && mask == 0,
          "checked clean keyed diff got mask=0x%" PRIx64, mask);

    /* Different key on same unmodified folio must flag every subpage as different. */
    CHECK(vaes_diff_folio_checked(folio, 16, base_k1, NULL, &keys[2], &mask) == 0 && mask == 0xFFFFu,
          "cross-key checked diff expected 0xFFFF, got 0x%" PRIx64, mask);

    /* Flip 1 bit in subpages 0 and 15 and check exact mask 0x8001. */
    folio[0] ^= 0x01;
    folio[15 * 4096 + 4095] ^= 0x80;
    CHECK(vaes_diff_folio_checked(folio, 16, base_k1, NULL, &keys[1], &mask) == 0 && mask == 0x8001u,
          "checked keyed diff expected 0x8001, got 0x%" PRIx64, mask);

    free(page);
    free(folio);
}

/* M11 regression: 2-block forgery test (modifying two 16-byte blocks 256 B apart that broke
 * the old 1-round unkeyed AES-ENC construction) MUST produce non-zero digest diffs. */
static void test_two_block_forgery_resistance(void) {
    uint8_t *page = aligned_alloc(4096, 4096);
    uint8_t *forged = aligned_alloc(4096, 4096);
    CHECK(page != NULL && forged != NULL, "alloc failed");
    if (!page || !forged) {
        free(page);
        free(forged);
        return;
    }

    fill_deterministic(page, 4096, 0x3141592653589793ULL);
    const vaes_digest128_t rkey = {0x9f8e7d6c5b4a3928ULL, 0x1726354453627180ULL};

    vaes_digest128_t orig_def, orig_key;
    vaes_hash_4k(page, &orig_def);
    vaes_hash_4k_keyed(page, &rkey, &orig_key);

    /* Sweep 2-block modifications 256 B apart across all 4 stripes x 4 lanes and multiple deltas
     * (including identical delta cancellation, inverted delta, and bit-shifted deltas). */
    for (size_t st = 0; st < 4; st++) {
        for (size_t ln = 0; ln < 4; ln++) {
            size_t off0 = st * 64u + ln * 16u;
            size_t off1 = off0 + 256u;
            for (uint32_t trial = 1; trial <= 16; trial++) {
                memcpy(forged, page, 4096);
                uint64_t d_lo = (uint64_t)trial * 0x9e3779b97f4a7c15ULL;
                uint64_t d_hi = (uint64_t)trial * 0xbf58476d1ce4e5b9ULL;
                uint64_t a0, a1, b0, b1;
                memcpy(&a0, forged + off0, 8);
                memcpy(&a1, forged + off0 + 8, 8);
                memcpy(&b0, forged + off1, 8);
                memcpy(&b1, forged + off1 + 8, 8);
                a0 ^= d_lo;
                a1 ^= d_hi;
                /* Try equal XOR on block+256 (simple cancel) or rotated XOR (1-round approx). */
                b0 ^= (trial & 1u) ? d_lo : ((d_lo << 13) | (d_lo >> 51));
                b1 ^= (trial & 1u) ? d_hi : ((d_hi << 17) | (d_hi >> 47));
                memcpy(forged + off0, &a0, 8);
                memcpy(forged + off0 + 8, &a1, 8);
                memcpy(forged + off1, &b0, 8);
                memcpy(forged + off1 + 8, &b1, 8);

                vaes_digest128_t f_def, f_def_sw, f_key, f_key_sw;
                vaes_hash_4k(forged, &f_def);
                vaes_hash_4k_scalar(forged, &f_def_sw);
                vaes_hash_4k_keyed(forged, &rkey, &f_key);
                vaes_hash_4k_scalar_keyed(forged, &rkey, &f_key_sw);

                CHECK(f_def.lo == f_def_sw.lo && f_def.hi == f_def_sw.hi,
                      "forgery trial HW/SW mismatch (default key)");
                CHECK(f_key.lo == f_key_sw.lo && f_key.hi == f_key_sw.hi,
                      "forgery trial HW/SW mismatch (random key)");
                CHECK(f_def.lo != orig_def.lo || f_def.hi != orig_def.hi,
                      "2-block forgery collided on default key (st=%zu ln=%zu trial=%u)!",
                      st, ln, trial);
                CHECK(f_key.lo != orig_key.lo || f_key.hi != orig_key.hi,
                      "2-block forgery collided on random key (st=%zu ln=%zu trial=%u)!",
                      st, ln, trial);
            }
        }
    }

    /* Explicit exact v1 1-round AES cancellation vector on an all-zero page:
     * In old v1, s1 = AESENC(s0, M0^ctr0) and s2 = AESENC(s1, M1^ctr1), so flipping byte 0 by 0x01
     * and bytes 256..259 by {0x5e, 0x2f, 0x2f, 0x71} (= MixColumns(SBOX[s1[0]^1] ^ SBOX[s1[0]]))
     * yielded s2' == s2 (exact 128-bit collision, 0 diff). Verify v2 rejects it! */
    static const uint8_t v1_exact_cancel[4] = {0x5e, 0x2f, 0x2f, 0x71};
    memset(page, 0, 4096);
    memset(forged, 0, 4096);
    vaes_hash_4k(page, &orig_def);
    forged[0] ^= 0x01;
    memcpy(forged + 256, v1_exact_cancel, sizeof(v1_exact_cancel));
    vaes_digest128_t f_zero, f_zero_sw;
    vaes_hash_4k(forged, &f_zero);
    vaes_hash_4k_scalar(forged, &f_zero_sw);
    CHECK(f_zero.lo == f_zero_sw.lo && f_zero.hi == f_zero_sw.hi,
          "v1 exact forgery vector HW/SW mismatch!");
    CHECK(f_zero.lo != orig_def.lo || f_zero.hi != orig_def.hi,
          "all-zero exact v1 2-block forgery collided!");

    free(page);
    free(forged);
}

/* M9: 100% bit-exact parity across AVX-512 VAES, AES-NI, and scalar backends on
 * random, boundary, and all-zero 64 KiB folios (plus NULL/invalid backend edge cases). */
static void test_cross_backend_64k_parity(void) {
    uint8_t *folio = aligned_alloc(4096, 65536 + 4096);
    CHECK(folio != NULL, "alloc 64K+4K failed");
    if (!folio) return;

    const int has_aesni  = vaes_backend_supported(VAES_BACKEND_AESNI);
    const int has_avx512 = vaes_backend_supported(VAES_BACKEND_AVX512);
    CHECK(vaes_backend_supported(VAES_BACKEND_SCALAR) == 1, "scalar backend must be supported");
    CHECK(vaes_backend_supported(VAES_BACKEND_AUTO) == 1, "auto backend must be supported");
    CHECK(vaes_backend_supported((vaes_backend_t)99) == 0, "invalid backend must report unsupported");
    const char *active_name = vaes_diff_backend_name();
    if (has_avx512) {
        CHECK(strcmp(active_name, "avx512-vaes2") == 0,
              "CPU supports AVX-512 VAES but active backend is '%s'", active_name);
    } else if (has_aesni) {
        CHECK(strcmp(active_name, "aesni-aes128") == 0,
              "CPU supports AES-NI but active backend is '%s'", active_name);
    } else {
        CHECK(strcmp(active_name, "scalar-aes128") == 0,
              "expected scalar-aes128 fallback, got '%s'", active_name);
    }

    /* Verify error & NULL semantics on vaes_hash_4k_with_backend. */
    vaes_digest128_t tmp = {0xdeadbeefULL, 0xcafebabeULL};
    CHECK(vaes_hash_4k_with_backend(VAES_BACKEND_SCALAR, folio, NULL, NULL) == -EINVAL,
          "NULL out must return -EINVAL");
    CHECK(vaes_hash_4k_with_backend((vaes_backend_t)99, folio, NULL, &tmp) == -EINVAL,
          "invalid backend must return -EINVAL");
    CHECK(vaes_hash_4k_with_backend(VAES_BACKEND_SCALAR, NULL, NULL, &tmp) == 0 &&
          tmp.lo == 0 && tmp.hi == 0,
          "NULL page4k must zero *out and return 0");
    if (has_aesni) {
        tmp = (vaes_digest128_t){0x1111ULL, 0x2222ULL};
        CHECK(vaes_hash_4k_with_backend(VAES_BACKEND_AESNI, NULL, NULL, &tmp) == 0 &&
              tmp.lo == 0 && tmp.hi == 0,
              "AES-NI NULL page4k must zero *out");
    }
    if (has_avx512) {
        tmp = (vaes_digest128_t){0x3333ULL, 0x4444ULL};
        CHECK(vaes_hash_4k_with_backend(VAES_BACKEND_AVX512, NULL, NULL, &tmp) == 0 &&
              tmp.lo == 0 && tmp.hi == 0,
              "AVX-512 NULL page4k must zero *out");
    }

    const vaes_digest128_t keys[3] = {
        {0ULL, 0ULL},
        {0x0123456789abcdefULL, 0xfedcba9876543210ULL},
        {0xffffffffffffffffULL, 0x8000000000000001ULL},
    };

    /* 8 full 64 KiB folio patterns:
     * 0: all-zero, 1: all-0xFF, 2: boundary single-bit offsets per subpage,
     * 3: byte ramp, 4..6: deterministic random, 7: unaligned (+7B) random folio. */
    for (int pat = 0; pat < 8; pat++) {
        uint8_t *f = (pat == 7) ? (folio + 7) : folio;
        if (pat == 0) {
            memset(f, 0x00, 65536);
        } else if (pat == 1) {
            memset(f, 0xff, 65536);
        } else if (pat == 2) {
            memset(f, 0x00, 65536);
            static const size_t b_offs[16] = {
                0, 1, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 1024, 2047, 4094, 4095
            };
            for (size_t s = 0; s < VAES_64K_SUBPAGES; s++) {
                f[s * VAES_SUBPAGE_BYTES + b_offs[s]] = (uint8_t)(1u << (s & 7u));
            }
        } else if (pat == 3) {
            for (size_t i = 0; i < 65536; i++) f[i] = (uint8_t)((i * 131u + 17u) & 0xffu);
        } else {
            fill_deterministic(f, 65536, 0xa5a5000000000000ULL + (uint64_t)pat * 0x9e3779b97f4a7c15ULL);
        }

        for (int ki = -1; ki < 3; ki++) {
            const vaes_digest128_t *kp = (ki < 0) ? NULL : &keys[ki];
            vaes_digest128_t auto_folio[VAES_64K_SUBPAGES];
            CHECK(vaes_digest_folio_keyed(f, VAES_64K_SUBPAGES, kp, auto_folio) == 0,
                  "vaes_digest_folio_keyed failed pat=%d ki=%d", pat, ki);

            for (size_t s = 0; s < VAES_64K_SUBPAGES; s++) {
                const uint8_t *sp = f + s * VAES_SUBPAGE_BYTES;
                vaes_digest128_t d_scalar, d_auto;
                CHECK(vaes_hash_4k_with_backend(VAES_BACKEND_SCALAR, sp, kp, &d_scalar) == 0,
                      "scalar hash failed");
                CHECK(vaes_hash_4k_with_backend(VAES_BACKEND_AUTO, sp, kp, &d_auto) == 0,
                      "auto hash failed");
                CHECK(d_auto.lo == d_scalar.lo && d_auto.hi == d_scalar.hi,
                      "pat=%d ki=%d sub=%zu AUTO vs SCALAR mismatch", pat, ki, s);
                CHECK(auto_folio[s].lo == d_scalar.lo && auto_folio[s].hi == d_scalar.hi,
                      "pat=%d ki=%d sub=%zu folio AUTO vs SCALAR mismatch", pat, ki, s);

                if (has_aesni) {
                    vaes_digest128_t d_aesni;
                    CHECK(vaes_hash_4k_with_backend(VAES_BACKEND_AESNI, sp, kp, &d_aesni) == 0,
                          "aesni hash failed");
                    CHECK(d_aesni.lo == d_scalar.lo && d_aesni.hi == d_scalar.hi,
                          "pat=%d ki=%d sub=%zu AESNI vs SCALAR mismatch: (%016" PRIx64 ",%016" PRIx64 ") vs (%016" PRIx64 ",%016" PRIx64 ")",
                          pat, ki, s, d_aesni.lo, d_aesni.hi, d_scalar.lo, d_scalar.hi);
                }
                if (has_avx512) {
                    vaes_digest128_t d_avx512;
                    CHECK(vaes_hash_4k_with_backend(VAES_BACKEND_AVX512, sp, kp, &d_avx512) == 0,
                          "avx512 hash failed");
                    CHECK(d_avx512.lo == d_scalar.lo && d_avx512.hi == d_scalar.hi,
                          "pat=%d ki=%d sub=%zu AVX512 vs SCALAR mismatch: (%016" PRIx64 ",%016" PRIx64 ") vs (%016" PRIx64 ",%016" PRIx64 ")",
                          pat, ki, s, d_avx512.lo, d_avx512.hi, d_scalar.lo, d_scalar.hi);
                }
            }
        }
    }

    free(folio);
}

typedef struct {
    const uint8_t *folio;
    const vaes_digest128_t *expected;
    vaes_digest128_t key;
    int tid;
    int errs;
} vaes_mt_arg_t;

static void *vaes_mt_worker(void *arg) {
    vaes_mt_arg_t *a = (vaes_mt_arg_t *)arg;
    const char *name = vaes_diff_backend_name();
    if (!name || name[0] == '\0') a->errs++;

    for (int iter = 0; iter < 64; iter++) {
        vaes_digest128_t out[VAES_64K_SUBPAGES];
        uint64_t mask = UINT64_MAX;
        if (vaes_digest_folio_keyed(a->folio, VAES_64K_SUBPAGES, &a->key, out) != 0) a->errs++;
        if (vaes_diff_folio_checked(a->folio, VAES_64K_SUBPAGES, a->expected, NULL, &a->key, &mask) != 0 || mask != 0) {
            a->errs++;
        }
        for (size_t s = 0; s < VAES_64K_SUBPAGES; s++) {
            if (out[s].lo != a->expected[s].lo || out[s].hi != a->expected[s].hi) {
                a->errs++;
            }
        }
        if (vaes_backend_supported(VAES_BACKEND_AESNI)) {
            vaes_digest128_t d;
            if (vaes_hash_4k_with_backend(VAES_BACKEND_AESNI, a->folio, &a->key, &d) != 0 ||
                d.lo != a->expected[0].lo || d.hi != a->expected[0].hi) {
                a->errs++;
            }
        }
    }
    return NULL;
}

static void test_concurrent_dispatch_safety(void) {
    uint8_t *folio = aligned_alloc(4096, 65536);
    CHECK(folio != NULL, "alloc mt folio failed");
    if (!folio) return;

    fill_deterministic(folio, 65536, 0x20261207deadbeefULL);
    const vaes_digest128_t key = {0x13579bdf2468ace0ULL, 0xfdb97531eca86420ULL};
    vaes_digest128_t expected[VAES_64K_SUBPAGES];
    for (size_t s = 0; s < VAES_64K_SUBPAGES; s++) {
        vaes_hash_4k_scalar_keyed(folio + s * VAES_SUBPAGE_BYTES, &key, &expected[s]);
    }

    pthread_t th[4];
    vaes_mt_arg_t args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (vaes_mt_arg_t){.folio = folio, .expected = expected, .key = key, .tid = i, .errs = 0};
        CHECK(pthread_create(&th[i], NULL, vaes_mt_worker, &args[i]) == 0, "pthread_create %d failed", i);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].errs == 0, "mt worker %d had %d errors", i, args[i].errs);
    }
    free(folio);
}

static void bench_tier(const char *label, size_t n_folios, int reps) {
    const size_t bytes = n_folios * 65536;
    uint8_t *buf = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (buf == MAP_FAILED) {
        fprintf(stderr, "mmap %zu failed\n", bytes);
        g_failures++;
        return;
    }
    for (size_t i = 0; i < bytes; i += 4096) buf[i] = (uint8_t)(i >> 12);
    vaes_folio64k_digest_t *digs = calloc(n_folios, sizeof(*digs));
    for (size_t f = 0; f < n_folios; f++) vaes_digest_64k(buf + f * 65536, &digs[f]);

    volatile uint64_t sink = 0;
    double t0 = now_sec();
    for (int r = 0; r < reps; r++) {
        for (size_t f = 0; f < n_folios; f++) {
            sink ^= vaes_diff_64k(buf + f * 65536, &digs[f], NULL);
        }
    }
    double dt = now_sec() - t0;
    (void)sink;

    double tot = (double)reps * (double)n_folios;
    double us1 = (dt * 1e6) / tot;
    double gib_s = ((tot * 65536.0) / (1024.0 * 1024.0 * 1024.0)) / dt;
    printf("  %-22s: 1-pass = %5.2f us/folio (%5.2f GiB/s) | 2-pass = %5.2f us/folio\n",
           label, us1, gib_s, 2.0 * us1);

    free(digs);
    munmap(buf, bytes);
}

int main(void) {
    printf("=== test_vaes_diff (backend=%s) ===\n", vaes_diff_backend_name());
    test_single_bit_flips_all_subpages();
    test_non_commutativity_and_scalar();
    test_boundary_and_large_subpages();
    test_bitexact_vaes_vs_scalar_and_keying();
    test_two_block_forgery_resistance();
    test_cross_backend_64k_parity();
    test_concurrent_dispatch_safety();
    if (g_failures == 0) {
        printf("Functional tests: PASS (0 failures)\n");
        bench_tier("L1/L2 hot (64 KiB)", 1, 4096);
        bench_tier("L3 resident (64 MiB)", 1024, 6);
        bench_tier("Cold DDR5 (256 MiB)", 4096, 2);
    } else {
        printf("Functional tests: FAIL (%d failures)\n", g_failures);
    }
    return g_failures ? 1 : 0;
}
