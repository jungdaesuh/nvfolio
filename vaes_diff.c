#include "vaes_diff.h"

#include <errno.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VAES_HAVE_X86_DISPATCH 1
#else
#define VAES_HAVE_X86_DISPATCH 0
#endif

/* Built-in non-zero default 128-bit key when caller passes key == NULL. */
static const vaes_digest128_t VAES_DEFAULT_KEY = {
    0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL
};

/* Key-schedule domain constants (SHA-512 fractional roots). */
static const vaes_digest128_t VAES_CK[5] = {
    {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL},
    {0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL},
    {0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL},
    {0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL},
    {0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL},
};

/* Stripe-fold asymmetric domain constants. */
static const vaes_digest128_t VAES_FOLD_S[3] = {
    {0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL},
    {0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL},
    {0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL},
};

/* 64-byte aligned per-stripe/per-lane IVs in natural little-endian memory order:
 * [lane0.lo, lane0.hi, lane1.lo, lane1.hi, lane2.lo, lane2.hi, lane3.lo, lane3.hi]. */
alignas(64) static const uint64_t VAES_IV[4][8] = {
    {
        0x082efa98ec4e6c89ULL, 0xa4093822299f31d0ULL,
        0x13198a2e03707344ULL, 0x243f6a8885a308d3ULL,
        0x517cc1b727220a95ULL, 0x94d049bb133111ebULL,
        0xbf58476d1ce4e5b9ULL, 0x9e3779b97f4a7c15ULL,
    },
    {
        0xb8e1afed6a267e96ULL, 0x2ffd72dbd01adfb7ULL,
        0xd1310ba698dfb5acULL, 0x9216d5d98979fb1bULL,
        0x3f84d5b5b5470917ULL, 0xc0ac29b7c97c50ddULL,
        0xbe5466cf34e90c6cULL, 0x452821e638d01377ULL,
    },
    {
        0x7b54a41dc25a59b5ULL, 0x718bcd5882154aeeULL,
        0x0d95748f728eb658ULL, 0xa458fea3f4933d7eULL,
        0x636920d871574e69ULL, 0x0801f2e2858efc16ULL,
        0x24a19947b3916cf7ULL, 0xba7c9045f12c7f99ULL,
    },
    {
        0xe65525f3aa55ab94ULL, 0x78af2fda55605c60ULL,
        0xd71577c1bd314b27ULL, 0x6c9e0e8bb01e8a3eULL,
        0x8e79dcb0603a180eULL, 0xca417918b8db38efULL,
        0xc5d1b023286085f0ULL, 0x9c30d5392af26013ULL,
    },
};

/* Distinct per-stripe/per-lane round-0 and round-1 key tweaks (breaks all stripe/lane symmetry). */
alignas(64) static const uint64_t VAES_STRIPE_K0[4][8] = {
    {
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL,
        0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL,
        0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    },
    {
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL,
        0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL,
        0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    },
    {
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL,
        0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL,
        0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    },
    {
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL,
        0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL,
        0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    },
};

alignas(64) static const uint64_t VAES_STRIPE_K1[4][8] = {
    {
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL,
        0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL,
        0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    },
    {
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL,
        0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL,
        0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    },
    {
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL,
        0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL,
        0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    },
    {
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL,
        0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL,
        0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    },
};

alignas(64) static const uint64_t VAES_CTR_INIT[8] = {
    0ULL, 1ULL, 2ULL, 3ULL, 4ULL, 5ULL, 6ULL, 7ULL
};

#define VAES_CTR_STEP 0x9e3779b97f4a7c15ULL

/* Standard FIPS-197 AES SubBytes S-box. */
static const uint8_t AES_SBOX[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
};

typedef struct {
    vaes_digest128_t rk0;
    vaes_digest128_t rk1;
    vaes_digest128_t fk0;
    vaes_digest128_t fk1;
    vaes_digest128_t fk2;
} vaes_key_sched_t;

static inline uint8_t gf_xtime(uint8_t x) {
    return (uint8_t)((x << 1) ^ ((x & 0x80u) ? 0x1bu : 0x00u));
}

static inline vaes_digest128_t d128_xor(vaes_digest128_t a, vaes_digest128_t b) {
    vaes_digest128_t r = {a.lo ^ b.lo, a.hi ^ b.hi};
    return r;
}

/* Bit-exact software equivalent of x86 AESENC:
 * AddRoundKey(MixColumns(ShiftRows(SubBytes(state))), rk). */
static inline vaes_digest128_t aesenc128_scalar(vaes_digest128_t state, vaes_digest128_t rk) {
    uint8_t s[16];
    uint8_t k[16];
    uint8_t t[16];
    uint8_t out[16];

    memcpy(s, &state.lo, 8);
    memcpy(s + 8, &state.hi, 8);
    memcpy(k, &rk.lo, 8);
    memcpy(k + 8, &rk.hi, 8);

    /* ShiftRows + SubBytes (column-major 4x4 state). */
    t[0]  = AES_SBOX[s[0]];
    t[1]  = AES_SBOX[s[5]];
    t[2]  = AES_SBOX[s[10]];
    t[3]  = AES_SBOX[s[15]];

    t[4]  = AES_SBOX[s[4]];
    t[5]  = AES_SBOX[s[9]];
    t[6]  = AES_SBOX[s[14]];
    t[7]  = AES_SBOX[s[3]];

    t[8]  = AES_SBOX[s[8]];
    t[9]  = AES_SBOX[s[13]];
    t[10] = AES_SBOX[s[2]];
    t[11] = AES_SBOX[s[7]];

    t[12] = AES_SBOX[s[12]];
    t[13] = AES_SBOX[s[1]];
    t[14] = AES_SBOX[s[6]];
    t[15] = AES_SBOX[s[11]];

    /* MixColumns + AddRoundKey. */
    for (int c = 0; c < 4; c++) {
        int i = c * 4;
        uint8_t a0 = t[i + 0];
        uint8_t a1 = t[i + 1];
        uint8_t a2 = t[i + 2];
        uint8_t a3 = t[i + 3];
        uint8_t x = (uint8_t)(a0 ^ a1 ^ a2 ^ a3);
        out[i + 0] = (uint8_t)(a0 ^ x ^ gf_xtime((uint8_t)(a0 ^ a1)) ^ k[i + 0]);
        out[i + 1] = (uint8_t)(a1 ^ x ^ gf_xtime((uint8_t)(a1 ^ a2)) ^ k[i + 1]);
        out[i + 2] = (uint8_t)(a2 ^ x ^ gf_xtime((uint8_t)(a2 ^ a3)) ^ k[i + 2]);
        out[i + 3] = (uint8_t)(a3 ^ x ^ gf_xtime((uint8_t)(a3 ^ a0)) ^ k[i + 3]);
    }

    vaes_digest128_t r;
    memcpy(&r.lo, out, 8);
    memcpy(&r.hi, out + 8, 8);
    return r;
}

/* Single shared key-schedule expansion used across AVX-512 VAES, AES-NI, and scalar backends. */
static void vaes_expand_key(const vaes_digest128_t *key, vaes_key_sched_t *ks) {
    vaes_digest128_t k = key ? *key : VAES_DEFAULT_KEY;
    ks->rk0 = aesenc128_scalar(k,       VAES_CK[0]);
    ks->rk1 = aesenc128_scalar(ks->rk0, VAES_CK[1]);
    ks->fk0 = aesenc128_scalar(ks->rk1, VAES_CK[2]);
    ks->fk1 = aesenc128_scalar(ks->fk0, VAES_CK[3]);
    ks->fk2 = aesenc128_scalar(ks->fk1, VAES_CK[4]);
}

typedef uint64_t (*vaes_folio_fn)(const uint8_t *base,
                                  size_t n_subpages,
                                  const vaes_key_sched_t *ks,
                                  const vaes_digest128_t *baseline,
                                  vaes_digest128_t *out_digests);

static uint64_t vaes_folio_scalar(const uint8_t *base,
                                  size_t n_subpages,
                                  const vaes_key_sched_t *ks,
                                  const vaes_digest128_t *baseline,
                                  vaes_digest128_t *out_digests) {
    vaes_digest128_t s_init[4][4];
    vaes_digest128_t rk0_s[4][4];
    vaes_digest128_t rk1_s[4][4];
    for (int st = 0; st < 4; st++) {
        for (int ln = 0; ln < 4; ln++) {
            vaes_digest128_t iv = {VAES_IV[st][2 * ln], VAES_IV[st][2 * ln + 1]};
            vaes_digest128_t k0 = {VAES_STRIPE_K0[st][2 * ln], VAES_STRIPE_K0[st][2 * ln + 1]};
            vaes_digest128_t k1 = {VAES_STRIPE_K1[st][2 * ln], VAES_STRIPE_K1[st][2 * ln + 1]};
            rk0_s[st][ln] = d128_xor(ks->rk0, k0);
            rk1_s[st][ln] = d128_xor(ks->rk1, k1);
            s_init[st][ln] = aesenc128_scalar(d128_xor(iv, ks->rk0), ks->rk1);
        }
    }

    const vaes_digest128_t fs0 = d128_xor(VAES_FOLD_S[0], ks->fk0);
    const vaes_digest128_t fs1 = d128_xor(VAES_FOLD_S[1], ks->fk1);
    const vaes_digest128_t fs2 = d128_xor(VAES_FOLD_S[2], ks->fk2);

    uint64_t mask = 0;
    for (size_t sub = 0; sub < n_subpages; sub++) {
        const uint8_t *p = base + sub * VAES_SUBPAGE_BYTES;
        vaes_digest128_t s[4][4];
        memcpy(s, s_init, sizeof(s));

        vaes_digest128_t ctr[4];
        for (int ln = 0; ln < 4; ln++) {
            ctr[ln].lo = VAES_CTR_INIT[2 * ln];
            ctr[ln].hi = VAES_CTR_INIT[2 * ln + 1];
        }

        for (size_t off = 0; off < VAES_SUBPAGE_BYTES; off += 256u) {
            for (int st = 0; st < 4; st++) {
                const uint8_t *sp = p + off + (size_t)st * 64u;
                for (int ln = 0; ln < 4; ln++) {
                    vaes_digest128_t m;
                    memcpy(&m.lo, sp + (size_t)ln * 16u, 8);
                    memcpy(&m.hi, sp + (size_t)ln * 16u + 8u, 8);

                    /* Keyed 2-round Davies-Meyer AES-ENC:
                     * t = AESENC(M ^ ctr, s ^ rk0_s)
                     * s = AESENC(t, M ^ rk1_s) ^ s */
                    vaes_digest128_t t = aesenc128_scalar(d128_xor(m, ctr[ln]),
                                                          d128_xor(s[st][ln], rk0_s[st][ln]));
                    vaes_digest128_t u = aesenc128_scalar(t, d128_xor(m, rk1_s[st][ln]));
                    s[st][ln] = d128_xor(u, s[st][ln]);
                }
            }
            for (int ln = 0; ln < 4; ln++) {
                ctr[ln].lo += VAES_CTR_STEP;
                ctr[ln].hi += VAES_CTR_STEP;
            }
        }

        /* Asymmetric fold across 4 stripes per 128-bit lane. */
        vaes_digest128_t lane[4];
        for (int ln = 0; ln < 4; ln++) {
            vaes_digest128_t m01 = aesenc128_scalar(aesenc128_scalar(s[0][ln], fs0), s[1][ln]);
            vaes_digest128_t m23 = aesenc128_scalar(aesenc128_scalar(s[2][ln], fs1), s[3][ln]);
            lane[ln] = aesenc128_scalar(aesenc128_scalar(m01, fs2), m23);
        }

        /* Asymmetric fold across 4x128-bit lanes + 4 keyed finalization rounds. */
        vaes_digest128_t a = aesenc128_scalar(aesenc128_scalar(lane[0], ks->fk0), lane[1]);
        vaes_digest128_t b = aesenc128_scalar(aesenc128_scalar(lane[2], ks->fk1), lane[3]);
        vaes_digest128_t h = aesenc128_scalar(aesenc128_scalar(a, b), ks->fk2);
        h = aesenc128_scalar(h, ks->fk0);
        h = aesenc128_scalar(h, ks->fk1);
        h = aesenc128_scalar(h, ks->fk2);

        if (baseline && (h.lo != baseline[sub].lo || h.hi != baseline[sub].hi)) {
            mask |= (1ULL << sub);
        }
        if (out_digests) {
            out_digests[sub] = h;
        }
    }
    return mask;
}

#if VAES_HAVE_X86_DISPATCH
#define VAES_LOAD_D128(d) _mm_set_epi64x((long long)(d).hi, (long long)(d).lo)
#define VAES_STORE_D128(v, out_d)                                 \
    do {                                                          \
        uint64_t vaes_tmp_[2];                                    \
        _mm_storeu_si128((__m128i *)vaes_tmp_, (v));              \
        (out_d).lo = vaes_tmp_[0];                                \
        (out_d).hi = vaes_tmp_[1];                                \
    } while (0)

__attribute__((target("sse2,aes")))
static uint64_t vaes_folio_aesni(const uint8_t *base,
                                 size_t n_subpages,
                                 const vaes_key_sched_t *ks,
                                 const vaes_digest128_t *baseline,
                                 vaes_digest128_t *out_digests) {
    const __m128i rk0_v = VAES_LOAD_D128(ks->rk0);
    const __m128i rk1_v = VAES_LOAD_D128(ks->rk1);
    const __m128i fk0   = VAES_LOAD_D128(ks->fk0);
    const __m128i fk1   = VAES_LOAD_D128(ks->fk1);
    const __m128i fk2   = VAES_LOAD_D128(ks->fk2);

    const __m128i fs0   = _mm_xor_si128(VAES_LOAD_D128(VAES_FOLD_S[0]), fk0);
    const __m128i fs1   = _mm_xor_si128(VAES_LOAD_D128(VAES_FOLD_S[1]), fk1);
    const __m128i fs2   = _mm_xor_si128(VAES_LOAD_D128(VAES_FOLD_S[2]), fk2);
    const __m128i step  = _mm_set1_epi64x((long long)VAES_CTR_STEP);

    uint64_t mask = 0;
    for (size_t sub = 0; sub < n_subpages; sub++) {
        const uint8_t *p = base + sub * VAES_SUBPAGE_BYTES;
        __m128i lane[4];

        for (int ln = 0; ln < 4; ln++) {
            const size_t idx = (size_t)ln * 2u;
            const __m128i rk0_s0 = _mm_xor_si128(rk0_v, _mm_loadu_si128((const __m128i *)&VAES_STRIPE_K0[0][idx]));
            const __m128i rk0_s1 = _mm_xor_si128(rk0_v, _mm_loadu_si128((const __m128i *)&VAES_STRIPE_K0[1][idx]));
            const __m128i rk0_s2 = _mm_xor_si128(rk0_v, _mm_loadu_si128((const __m128i *)&VAES_STRIPE_K0[2][idx]));
            const __m128i rk0_s3 = _mm_xor_si128(rk0_v, _mm_loadu_si128((const __m128i *)&VAES_STRIPE_K0[3][idx]));

            const __m128i rk1_s0 = _mm_xor_si128(rk1_v, _mm_loadu_si128((const __m128i *)&VAES_STRIPE_K1[0][idx]));
            const __m128i rk1_s1 = _mm_xor_si128(rk1_v, _mm_loadu_si128((const __m128i *)&VAES_STRIPE_K1[1][idx]));
            const __m128i rk1_s2 = _mm_xor_si128(rk1_v, _mm_loadu_si128((const __m128i *)&VAES_STRIPE_K1[2][idx]));
            const __m128i rk1_s3 = _mm_xor_si128(rk1_v, _mm_loadu_si128((const __m128i *)&VAES_STRIPE_K1[3][idx]));

            __m128i s0 = _mm_aesenc_si128(_mm_xor_si128(_mm_loadu_si128((const __m128i *)&VAES_IV[0][idx]), rk0_v), rk1_v);
            __m128i s1 = _mm_aesenc_si128(_mm_xor_si128(_mm_loadu_si128((const __m128i *)&VAES_IV[1][idx]), rk0_v), rk1_v);
            __m128i s2 = _mm_aesenc_si128(_mm_xor_si128(_mm_loadu_si128((const __m128i *)&VAES_IV[2][idx]), rk0_v), rk1_v);
            __m128i s3 = _mm_aesenc_si128(_mm_xor_si128(_mm_loadu_si128((const __m128i *)&VAES_IV[3][idx]), rk0_v), rk1_v);

            __m128i ctr = _mm_loadu_si128((const __m128i *)&VAES_CTR_INIT[idx]);
            const uint8_t *lp = p + (size_t)ln * 16u;

            for (size_t off = 0; off < VAES_SUBPAGE_BYTES; off += 256u) {
                __m128i m0 = _mm_loadu_si128((const __m128i *)(lp + off));
                __m128i m1 = _mm_loadu_si128((const __m128i *)(lp + off + 64u));
                __m128i m2 = _mm_loadu_si128((const __m128i *)(lp + off + 128u));
                __m128i m3 = _mm_loadu_si128((const __m128i *)(lp + off + 192u));

                __m128i t0 = _mm_aesenc_si128(_mm_xor_si128(m0, ctr), _mm_xor_si128(s0, rk0_s0));
                __m128i t1 = _mm_aesenc_si128(_mm_xor_si128(m1, ctr), _mm_xor_si128(s1, rk0_s1));
                __m128i t2 = _mm_aesenc_si128(_mm_xor_si128(m2, ctr), _mm_xor_si128(s2, rk0_s2));
                __m128i t3 = _mm_aesenc_si128(_mm_xor_si128(m3, ctr), _mm_xor_si128(s3, rk0_s3));

                s0 = _mm_xor_si128(_mm_aesenc_si128(t0, _mm_xor_si128(m0, rk1_s0)), s0);
                s1 = _mm_xor_si128(_mm_aesenc_si128(t1, _mm_xor_si128(m1, rk1_s1)), s1);
                s2 = _mm_xor_si128(_mm_aesenc_si128(t2, _mm_xor_si128(m2, rk1_s2)), s2);
                s3 = _mm_xor_si128(_mm_aesenc_si128(t3, _mm_xor_si128(m3, rk1_s3)), s3);

                ctr = _mm_add_epi64(ctr, step);
            }

            __m128i m01 = _mm_aesenc_si128(_mm_aesenc_si128(s0, fs0), s1);
            __m128i m23 = _mm_aesenc_si128(_mm_aesenc_si128(s2, fs1), s3);
            lane[ln]    = _mm_aesenc_si128(_mm_aesenc_si128(m01, fs2), m23);
        }

        __m128i a = _mm_aesenc_si128(_mm_aesenc_si128(lane[0], fk0), lane[1]);
        __m128i b = _mm_aesenc_si128(_mm_aesenc_si128(lane[2], fk1), lane[3]);
        __m128i h = _mm_aesenc_si128(_mm_aesenc_si128(a, b), fk2);
        h = _mm_aesenc_si128(h, fk0);
        h = _mm_aesenc_si128(h, fk1);
        h = _mm_aesenc_si128(h, fk2);

        vaes_digest128_t cur;
        VAES_STORE_D128(h, cur);
        if (baseline && (cur.lo != baseline[sub].lo || cur.hi != baseline[sub].hi)) {
            mask |= (1ULL << sub);
        }
        if (out_digests) {
            out_digests[sub] = cur;
        }
    }
    return mask;
}

__attribute__((target("avx512f,vaes,aes")))
static uint64_t vaes_folio_avx512(const uint8_t *base,
                                  size_t n_subpages,
                                  const vaes_key_sched_t *ks,
                                  const vaes_digest128_t *baseline,
                                  vaes_digest128_t *out_digests) {
    const __m128i rk0_128 = VAES_LOAD_D128(ks->rk0);
    const __m128i rk1_128 = VAES_LOAD_D128(ks->rk1);
    const __m512i rk0_v = _mm512_broadcast_i32x4(rk0_128);
    const __m512i rk1_v = _mm512_broadcast_i32x4(rk1_128);

    const __m512i rk0_s0 = _mm512_xor_si512(rk0_v, _mm512_loadu_si512((const void *)VAES_STRIPE_K0[0]));
    const __m512i rk0_s1 = _mm512_xor_si512(rk0_v, _mm512_loadu_si512((const void *)VAES_STRIPE_K0[1]));
    const __m512i rk0_s2 = _mm512_xor_si512(rk0_v, _mm512_loadu_si512((const void *)VAES_STRIPE_K0[2]));
    const __m512i rk0_s3 = _mm512_xor_si512(rk0_v, _mm512_loadu_si512((const void *)VAES_STRIPE_K0[3]));

    const __m512i rk1_s0 = _mm512_xor_si512(rk1_v, _mm512_loadu_si512((const void *)VAES_STRIPE_K1[0]));
    const __m512i rk1_s1 = _mm512_xor_si512(rk1_v, _mm512_loadu_si512((const void *)VAES_STRIPE_K1[1]));
    const __m512i rk1_s2 = _mm512_xor_si512(rk1_v, _mm512_loadu_si512((const void *)VAES_STRIPE_K1[2]));
    const __m512i rk1_s3 = _mm512_xor_si512(rk1_v, _mm512_loadu_si512((const void *)VAES_STRIPE_K1[3]));

    const __m512i s0_init = _mm512_aesenc_epi128(_mm512_xor_si512(_mm512_loadu_si512((const void *)VAES_IV[0]), rk0_v), rk1_v);
    const __m512i s1_init = _mm512_aesenc_epi128(_mm512_xor_si512(_mm512_loadu_si512((const void *)VAES_IV[1]), rk0_v), rk1_v);
    const __m512i s2_init = _mm512_aesenc_epi128(_mm512_xor_si512(_mm512_loadu_si512((const void *)VAES_IV[2]), rk0_v), rk1_v);
    const __m512i s3_init = _mm512_aesenc_epi128(_mm512_xor_si512(_mm512_loadu_si512((const void *)VAES_IV[3]), rk0_v), rk1_v);

    const __m512i step = _mm512_set1_epi64((long long)VAES_CTR_STEP);
    const __m512i ctr_init = _mm512_loadu_si512((const void *)VAES_CTR_INIT);

    const __m128i fk0 = VAES_LOAD_D128(ks->fk0);
    const __m128i fk1 = VAES_LOAD_D128(ks->fk1);
    const __m128i fk2 = VAES_LOAD_D128(ks->fk2);

    const __m512i fs0 = _mm512_broadcast_i32x4(_mm_xor_si128(VAES_LOAD_D128(VAES_FOLD_S[0]), fk0));
    const __m512i fs1 = _mm512_broadcast_i32x4(_mm_xor_si128(VAES_LOAD_D128(VAES_FOLD_S[1]), fk1));
    const __m512i fs2 = _mm512_broadcast_i32x4(_mm_xor_si128(VAES_LOAD_D128(VAES_FOLD_S[2]), fk2));

    uint64_t mask = 0;
    for (size_t sub = 0; sub < n_subpages; sub++) {
        const uint8_t *p = base + sub * VAES_SUBPAGE_BYTES;
        __m512i s0 = s0_init;
        __m512i s1 = s1_init;
        __m512i s2 = s2_init;
        __m512i s3 = s3_init;
        __m512i ctr = ctr_init;

        for (size_t off = 0; off < VAES_SUBPAGE_BYTES; off += 256u) {
            __m512i m0 = _mm512_loadu_si512((const void *)(p + off));
            __m512i m1 = _mm512_loadu_si512((const void *)(p + off + 64u));
            __m512i m2 = _mm512_loadu_si512((const void *)(p + off + 128u));
            __m512i m3 = _mm512_loadu_si512((const void *)(p + off + 192u));

            __m512i t0 = _mm512_aesenc_epi128(_mm512_xor_si512(m0, ctr), _mm512_xor_si512(s0, rk0_s0));
            __m512i t1 = _mm512_aesenc_epi128(_mm512_xor_si512(m1, ctr), _mm512_xor_si512(s1, rk0_s1));
            __m512i t2 = _mm512_aesenc_epi128(_mm512_xor_si512(m2, ctr), _mm512_xor_si512(s2, rk0_s2));
            __m512i t3 = _mm512_aesenc_epi128(_mm512_xor_si512(m3, ctr), _mm512_xor_si512(s3, rk0_s3));

            s0 = _mm512_xor_si512(_mm512_aesenc_epi128(t0, _mm512_xor_si512(m0, rk1_s0)), s0);
            s1 = _mm512_xor_si512(_mm512_aesenc_epi128(t1, _mm512_xor_si512(m1, rk1_s1)), s1);
            s2 = _mm512_xor_si512(_mm512_aesenc_epi128(t2, _mm512_xor_si512(m2, rk1_s2)), s2);
            s3 = _mm512_xor_si512(_mm512_aesenc_epi128(t3, _mm512_xor_si512(m3, rk1_s3)), s3);

            ctr = _mm512_add_epi64(ctr, step);
        }

        /* Asymmetric fold across 4 stripes (512-bit). */
        __m512i m01 = _mm512_aesenc_epi128(_mm512_aesenc_epi128(s0, fs0), s1);
        __m512i m23 = _mm512_aesenc_epi128(_mm512_aesenc_epi128(s2, fs1), s3);
        __m512i m   = _mm512_aesenc_epi128(_mm512_aesenc_epi128(m01, fs2), m23);

        /* Asymmetric fold across 4x128-bit lanes + 4 keyed finalization rounds. */
        __m128i l0 = _mm512_extracti32x4_epi32(m, 0);
        __m128i l1 = _mm512_extracti32x4_epi32(m, 1);
        __m128i l2 = _mm512_extracti32x4_epi32(m, 2);
        __m128i l3 = _mm512_extracti32x4_epi32(m, 3);

        __m128i a = _mm_aesenc_si128(_mm_aesenc_si128(l0, fk0), l1);
        __m128i b = _mm_aesenc_si128(_mm_aesenc_si128(l2, fk1), l3);
        __m128i h = _mm_aesenc_si128(_mm_aesenc_si128(a, b), fk2);
        h = _mm_aesenc_si128(h, fk0);
        h = _mm_aesenc_si128(h, fk1);
        h = _mm_aesenc_si128(h, fk2);

        vaes_digest128_t cur;
        VAES_STORE_D128(h, cur);
        if (baseline && (cur.lo != baseline[sub].lo || cur.hi != baseline[sub].hi)) {
            mask |= (1ULL << sub);
        }
        if (out_digests) {
            out_digests[sub] = cur;
        }
    }
    return mask;
}
#endif /* VAES_HAVE_X86_DISPATCH */

/* Thread-safe one-time runtime dispatch state (0 = uninit, 1 = initializing, 2 = ready). */
static _Atomic int g_vaes_init_state = 0;
static vaes_backend_t g_vaes_backend = VAES_BACKEND_SCALAR;
static vaes_folio_fn g_vaes_folio_fn = vaes_folio_scalar;
static int g_vaes_has_avx512 = 0;
static int g_vaes_has_aesni = 0;
static vaes_key_sched_t g_default_ks;

static void vaes_init_impl(void) {
    vaes_expand_key(&VAES_DEFAULT_KEY, &g_default_ks);
#if VAES_HAVE_X86_DISPATCH
    __builtin_cpu_init();
    g_vaes_has_avx512 = __builtin_cpu_supports("avx512f") &&
                        __builtin_cpu_supports("vaes") &&
                        __builtin_cpu_supports("aes");
    g_vaes_has_aesni = __builtin_cpu_supports("aes");
    if (g_vaes_has_avx512) {
        g_vaes_backend = VAES_BACKEND_AVX512;
        g_vaes_folio_fn = vaes_folio_avx512;
    } else if (g_vaes_has_aesni) {
        g_vaes_backend = VAES_BACKEND_AESNI;
        g_vaes_folio_fn = vaes_folio_aesni;
    } else {
        g_vaes_backend = VAES_BACKEND_SCALAR;
        g_vaes_folio_fn = vaes_folio_scalar;
    }
#else
    g_vaes_has_avx512 = 0;
    g_vaes_has_aesni = 0;
    g_vaes_backend = VAES_BACKEND_SCALAR;
    g_vaes_folio_fn = vaes_folio_scalar;
#endif
}

static void vaes_ensure_init_slow(void) {
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_vaes_init_state, &expected, 1,
            memory_order_acq_rel, memory_order_acquire)) {
        vaes_init_impl();
        atomic_store_explicit(&g_vaes_init_state, 2, memory_order_release);
        return;
    }
    while (atomic_load_explicit(&g_vaes_init_state, memory_order_acquire) != 2) {
        /* Wait for winning initializer thread to publish dispatch state. */
    }
}

static inline void vaes_ensure_init(void) {
    if (__builtin_expect(
            atomic_load_explicit(&g_vaes_init_state, memory_order_acquire) != 2, 0)) {
        vaes_ensure_init_slow();
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor))
static void vaes_ctor_init(void) {
    vaes_ensure_init();
}
#endif

static inline const vaes_key_sched_t *vaes_resolve_ks(const vaes_digest128_t *key,
                                                      vaes_key_sched_t *local_ks) {
    if (!key) return &g_default_ks;
    vaes_expand_key(key, local_ks);
    return local_ks;
}

int vaes_backend_supported(vaes_backend_t backend) {
    vaes_ensure_init();
    switch (backend) {
    case VAES_BACKEND_AUTO:
    case VAES_BACKEND_SCALAR:
        return 1;
    case VAES_BACKEND_AESNI:
        return g_vaes_has_aesni;
    case VAES_BACKEND_AVX512:
        return g_vaes_has_avx512;
    default:
        return 0;
    }
}

int vaes_hash_4k_with_backend(vaes_backend_t backend,
                              const void *page4k,
                              const vaes_digest128_t *key,
                              vaes_digest128_t *out) {
    if (!out) return -EINVAL;
    vaes_ensure_init();

    vaes_folio_fn fn = NULL;
    switch (backend) {
    case VAES_BACKEND_AUTO:
        fn = g_vaes_folio_fn;
        break;
    case VAES_BACKEND_SCALAR:
        fn = vaes_folio_scalar;
        break;
#if VAES_HAVE_X86_DISPATCH
    case VAES_BACKEND_AESNI:
        if (!g_vaes_has_aesni) return -ENOTSUP;
        fn = vaes_folio_aesni;
        break;
    case VAES_BACKEND_AVX512:
        if (!g_vaes_has_avx512) return -ENOTSUP;
        fn = vaes_folio_avx512;
        break;
#else
    case VAES_BACKEND_AESNI:
    case VAES_BACKEND_AVX512:
        return -ENOTSUP;
#endif
    default:
        return -EINVAL;
    }

    if (!page4k) {
        out->lo = 0;
        out->hi = 0;
        return 0;
    }

    vaes_key_sched_t local_ks;
    const vaes_key_sched_t *ks = vaes_resolve_ks(key, &local_ks);
    (void)fn((const uint8_t *)page4k, 1u, ks, NULL, out);
    return 0;
}

void vaes_hash_4k_scalar_keyed(const void *page4k,
                               const vaes_digest128_t *key,
                               vaes_digest128_t *out) {
    (void)vaes_hash_4k_with_backend(VAES_BACKEND_SCALAR, page4k, key, out);
}

void vaes_hash_4k_keyed(const void *page4k,
                        const vaes_digest128_t *key,
                        vaes_digest128_t *out) {
    (void)vaes_hash_4k_with_backend(VAES_BACKEND_AUTO, page4k, key, out);
}

void vaes_hash_4k(const void *page4k, vaes_digest128_t *out) {
    vaes_hash_4k_keyed(page4k, NULL, out);
}

void vaes_hash_4k_scalar(const void *page4k, vaes_digest128_t *out) {
    vaes_hash_4k_scalar_keyed(page4k, NULL, out);
}

int vaes_digest_folio_keyed(const void *folio,
                            size_t n_subpages,
                            const vaes_digest128_t *key,
                            vaes_digest128_t *out_digests) {
    if (!folio || !out_digests || n_subpages == 0 || n_subpages > VAES_MAX_SUBPAGES) {
        return -EINVAL;
    }
    vaes_ensure_init();
    vaes_key_sched_t local_ks;
    const vaes_key_sched_t *ks = vaes_resolve_ks(key, &local_ks);
    (void)g_vaes_folio_fn((const uint8_t *)folio, n_subpages, ks, NULL, out_digests);
    return 0;
}

int vaes_digest_folio(const void *folio, size_t n_subpages, vaes_digest128_t *out_digests) {
    return vaes_digest_folio_keyed(folio, n_subpages, NULL, out_digests);
}

int vaes_diff_folio_checked(const void *folio,
                            size_t n_subpages,
                            const vaes_digest128_t *baseline,
                            vaes_digest128_t *out_new,
                            const vaes_digest128_t *key,
                            uint64_t *out_mask) {
    if (out_mask) {
        *out_mask = UINT64_MAX; /* Fail-safe all-dirty until proven otherwise. */
    }
    if (!folio || !baseline || !out_mask || n_subpages == 0 || n_subpages > VAES_MAX_SUBPAGES) {
        return -EINVAL;
    }
    vaes_ensure_init();
    vaes_key_sched_t local_ks;
    const vaes_key_sched_t *ks = vaes_resolve_ks(key, &local_ks);
    *out_mask = g_vaes_folio_fn((const uint8_t *)folio, n_subpages, ks, baseline, out_new);
    return 0;
}

uint64_t vaes_diff_folio(const void *folio,
                         size_t n_subpages,
                         const vaes_digest128_t *baseline,
                         vaes_digest128_t *out_new) {
    uint64_t mask = UINT64_MAX;
    if (vaes_diff_folio_checked(folio, n_subpages, baseline, out_new, NULL, &mask) != 0) {
        return UINT64_MAX;
    }
    return mask;
}

const char *vaes_diff_backend_name(void) {
    vaes_ensure_init();
    switch (g_vaes_backend) {
    case VAES_BACKEND_AVX512:
        return "avx512-vaes2";
    case VAES_BACKEND_AESNI:
        return "aesni-aes128";
    default:
        return "scalar-aes128";
    }
}
