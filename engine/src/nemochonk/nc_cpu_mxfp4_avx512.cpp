// engine/src/nemochonk/nc_cpu_mxfp4_avx512.cpp - AVX-512 (F, BW, VL, VNNI) MXFP4 CPU expert rows.
// Compiled ONLY on x86_64 with the AVX-512 flags; called strictly behind the runtime check nc_cpu_has_avx512_vnni().
//
// The activations are quantized to int16 per 32-element block (x ~= q * s, |q| <= 32767; error about 1.5e-5 of the
// block's max, far under BF16 rounding), laid out per block as [16 even elements][16 odd elements] so that the low and
// high nibbles of the 16 packed weight bytes line up with them. The weights are decoded to int16 with a 16-entry
// table (E2M1 values doubled: 0 1 2 3 4 6 8 12 and negatives) and multiplied with vpdpwssd: every block's dot is
// exact in int32 (32 x 12 x 32767 < 2^31), then scaled by e8m0 x s in fp32. About half the instructions per weight of
// the fp32 AVX2 kernel, which is compute-bound at 42-46 GB/s on 13 Zen 4 threads; this one reaches 54-60 GB/s.
#include "nc_cpu_mxfp4.hpp"

#include <cstdint>
#include <cstring>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#include <immintrin.h>
#define NC_Q16_OK 1
#endif

namespace strata::nemochonk {

#if defined(NC_Q16_OK)
namespace {

inline float hsum8_ps(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

inline float e8m0_f32(uint8_t e) noexcept {
    const uint32_t b = static_cast<uint32_t>(e) << 23;   // e == 0 -> 0.0f, as in the fp32 kernels
    float f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

// NR rows x NT tokens; out[t * ots + r]
template <int NR, int NT>
inline void mx_q16_tile(const uint8_t* p, size_t ps, const uint8_t* sc, size_t ss,
                        const int16_t* const* xq, const float* const* xs, int K, float* out, size_t ots) noexcept {
    const __m256i lut = _mm256_setr_epi16(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m256i m4 = _mm256_set1_epi16(0x0F);
    __m256 acc[NR][NT];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NT; ++t) acc[r][t] = _mm256_setzero_ps();
    for (int b = 0; b < (K >> 5); ++b) {
        __m256i xe[NT], xo[NT];
        for (int t = 0; t < NT; ++t) {
            xe[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t] + 32 * b));
            xo[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq[t] + 32 * b + 16));
        }
        for (int r = 0; r < NR; ++r) {
            const __m256i w = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + r * ps + 16 * b)));
            const __m256i wl = _mm256_permutexvar_epi16(_mm256_and_si256(w, m4), lut);
            const __m256i wh = _mm256_permutexvar_epi16(_mm256_srli_epi16(w, 4), lut);
            const float sw = e8m0_f32(sc[r * ss + b]);
            for (int t = 0; t < NT; ++t) {
                __m256i a = _mm256_dpwssd_epi32(_mm256_setzero_si256(), wl, xe[t]);
                a = _mm256_dpwssd_epi32(a, wh, xo[t]);
                acc[r][t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(sw * xs[t][b]), acc[r][t]);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NT; ++t) out[t * ots + r] = 0.5f * hsum8_ps(acc[r][t]);
}

template <int NR, int NT>
inline int mx_q16_rows(const uint8_t* p, size_t ps, const uint8_t* sc, size_t ss, int nrows,
                       const int16_t* const* xq, const float* const* xs, int K, float* out, size_t ots) noexcept {
    int r = 0;
    for (; r + NR <= nrows; r += NR)
        mx_q16_tile<NR, NT>(p + r * ps, ps, sc + r * ss, ss, xq, xs, K, out + r, ots);
    for (; r < nrows; ++r)
        mx_q16_tile<1, NT>(p + r * ps, ps, sc + r * ss, ss, xq, xs, K, out + r, ots);
    return r;
}

}  // namespace
#endif

void nc_q16_prep_avx512_impl(const float* x, int K, int16_t* q, float* s) noexcept {
#if defined(NC_Q16_OK)
    const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    for (int b = 0; b < (K >> 5); ++b) {
        const __m512 v0 = _mm512_loadu_ps(x + 32 * b), v1 = _mm512_loadu_ps(x + 32 * b + 16);
        const float m = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
        if (!(m > 0.0f)) {
            s[b] = 0.0f;
            _mm512_storeu_si512(q + 32 * b, _mm512_setzero_si512());
            continue;
        }
        s[b] = m / 32767.0f;
        const __m512 inv = _mm512_set1_ps(32767.0f / m);
        const __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, inv));
        const __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, inv));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + 32 * b),
                            _mm512_cvtsepi32_epi16(_mm512_permutex2var_epi32(i0, ie, i1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + 32 * b + 16),
                            _mm512_cvtsepi32_epi16(_mm512_permutex2var_epi32(i0, io, i1)));
    }
#else
    (void)x; (void)K; (void)q; (void)s;
#endif
}

void nc_mxfp4_rows_q16_avx512_impl(const uint8_t* packed, size_t pstride, const uint8_t* scale, size_t sstride,
                                   int nrows, const int16_t* const* xq, const float* const* xs, int cnt, int K,
                                   float* out, size_t ots) noexcept {
#if defined(NC_Q16_OK)
    // tile shapes measured best on Zen 4 (13 threads): 4x1, 4x2, 3 tokens as 2 rows at K 768 and 4 rows at K 4096;
    // more than 3 tokens go in chunks of 3 (the tile's weights stay in L1/L2 for the next chunk)
    int t0 = 0;
    while (t0 < cnt) {
        const int nt = cnt - t0 >= 3 ? 3 : cnt - t0;
        float* o = out + static_cast<size_t>(t0) * ots;
        if (nt == 1) mx_q16_rows<4, 1>(packed, pstride, scale, sstride, nrows, xq + t0, xs + t0, K, o, ots);
        else if (nt == 2) mx_q16_rows<4, 2>(packed, pstride, scale, sstride, nrows, xq + t0, xs + t0, K, o, ots);
        else if (K >= 2048) mx_q16_rows<4, 3>(packed, pstride, scale, sstride, nrows, xq + t0, xs + t0, K, o, ots);
        else mx_q16_rows<2, 3>(packed, pstride, scale, sstride, nrows, xq + t0, xs + t0, K, o, ots);
        t0 += nt;
    }
#else
    (void)packed; (void)pstride; (void)scale; (void)sstride; (void)nrows; (void)xq; (void)xs; (void)cnt; (void)K;
    (void)out; (void)ots;
#endif
}

}  // namespace strata::nemochonk
