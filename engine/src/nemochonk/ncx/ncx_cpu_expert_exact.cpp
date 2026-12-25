// ncx_cpu_expert_exact.cpp - AVX-512 (VNNI + VBMI) copy of the GPU's int8 expert path (sm86q::k_w1q<false> / k_w2q<false>, ncx_sm86_experts.cuh),
// bit for bit: an expert gives the same float32 output whether the GPU or the CPU computes it.
//   GPU                                              here
//   one 128-block of activations -> int8, one scale  quant128
//   lane = 8 weights: integer dot * weight scale     one int32 of a zmm (vpdpbusd), the 32 lanes of a wave = 2 zmm
//   fmaf(unit, activation scale, acc) per superblock  vfmadd, same order
//   warp_sum: lanes 16, 8, 4, 2, 1 apart             wave_sum, same tree
// Built without FP contraction; denormals are flushed as in the GPU build (ExactFtz).
#include "ncx_cpu_expert_impl.hpp"

#include <immintrin.h>

#include <initializer_list>

namespace ncx::cpux {

ExactFtz::ExactFtz() : saved(_mm_getcsr()) { _mm_setcsr(saved | 0x8040u); }  // FTZ | DAZ
ExactFtz::~ExactFtz() { _mm_setcsr(saved); }

namespace {

// warp_fwht128
inline void fwht128(__m512 (&v)[8]) {
    const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int len = 1; len < 16; len <<= 1) {
        const __m512i idx = _mm512_xor_si512(iota, _mm512_set1_epi32(len));
        const __mmask16 up = _mm512_test_epi32_mask(iota, _mm512_set1_epi32(len));
        for (auto& x : v) {
            const __m512 p = _mm512_permutexvar_ps(idx, x);
            x = _mm512_mask_sub_ps(_mm512_add_ps(x, p), up, p, x);
        }
    }
    for (int d = 1; d < 8; d <<= 1)
        for (int i = 0; i < 8; ++i)
            if (!(i & d)) {
                const __m512 a = v[i], b = v[i + d];
                v[i] = _mm512_add_ps(a, b);
                v[i + d] = _mm512_sub_ps(a, b);
            }
    for (auto& x : v) x = _mm512_mul_ps(x, _mm512_set1_ps(0.08838834764831845f));
}

// quant128<false>, then the 8 activations of each lane split in two groups of 4 in the order the weight decoder of `code` gives
inline void quant128(const __m512 (&v)[8], int code, ExactBlk& o) {
    __m512 mx = _mm512_abs_ps(v[0]);
    for (int i = 1; i < 8; ++i) mx = _mm512_max_ps(mx, _mm512_abs_ps(v[i]));
    const float m = _mm512_reduce_max_ps(mx);
    o.d = m > 0.f ? m * (1.0f / 127.0f) : 1.0f;
    const __m512 inv = _mm512_set1_ps(m > 0.f ? 127.0f / m : 0.f);
    alignas(64) int8_t q[128];
    const __m512i lim = _mm512_set1_epi32(127), nlim = _mm512_set1_epi32(-127);
    for (int i = 0; i < 8; ++i) {
        const __m512i r = _mm512_cvtps_epi32(_mm512_mul_ps(v[i], inv));  // nearest even
        _mm_store_si128((__m128i*)(q + 16 * i), _mm512_cvtepi32_epi8(_mm512_max_epi32(nlim, _mm512_min_epi32(lim, r))));
    }
    __m512i a = _mm512_load_si512(q), b = _mm512_load_si512(q + 64);
    const __m512i sum8 = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_set1_epi8(1), a), _mm512_set1_epi16(1));
    const __m512i sum8b = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_set1_epi8(1), b), _mm512_set1_epi16(1));
    const __m512i ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i sum = _mm512_add_epi32(_mm512_permutex2var_epi32(sum8, ev, sum8b), _mm512_permutex2var_epi32(sum8, od, sum8b));
    if (code != DC_E8P) {
        if (code == DC_MX) {  // even elements first: the low nibbles
            const __m512i sh = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15));
            a = _mm512_shuffle_epi8(a, sh);
            b = _mm512_shuffle_epi8(b, sh);
        }
        const __m512i lo = _mm512_permutex2var_epi32(a, ev, b), hi = _mm512_permutex2var_epi32(a, od, b);
        a = lo;
        b = hi;
    }
    _mm512_storeu_si512(o.a, a);
    _mm512_storeu_si512(o.b, b);
    _mm512_storeu_si512(o.bias, _mm512_mullo_epi32(sum, _mm512_set1_epi32(code == DC_MX ? -12 : -7)));  // the decoders give weights + 12 / + 7
}

// tanh for the inputs of the table (the approximation of post128_avx512); the table holds the distance to the GPU's result
inline __m512 tanh_base(__m512 x) {
    x = _mm512_min_ps(x, _mm512_set1_ps(7.90531110763549805f));
    const __m512 x2 = _mm512_mul_ps(x, x);
    __m512 p = _mm512_fmadd_ps(x2, _mm512_set1_ps(-2.76076847742355e-16f), _mm512_set1_ps(2.00018790482477e-13f));
    for (float c : {-8.60467152213735e-11f, 5.12229709037114e-08f, 1.48572235717979e-05f, 6.37261928875436e-04f, 4.89352455891786e-03f})
        p = _mm512_fmadd_ps(p, x2, _mm512_set1_ps(c));
    __m512 q = _mm512_fmadd_ps(x2, _mm512_set1_ps(1.19825839466702e-06f), _mm512_set1_ps(1.18534705686654e-04f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(2.26843463243900e-03f));
    q = _mm512_fmadd_ps(q, x2, _mm512_set1_ps(4.89352518554385e-03f));
    return _mm512_div_ps(_mm512_mul_ps(p, x), q);
}
inline __m512 relu2(__m512 t) {
    const __m512 r = _mm512_max_ps(_mm512_mul_ps(_mm512_set1_ps(16.0f), t), _mm512_setzero_ps());
    return _mm512_mul_ps(r, r);
}
// act_relu2(x, 16): the GPU's tanhf is this polynomial below 0.625 (x < 10); above, it uses the hardware's approximate exp and rcp
inline __m512 act(__m512 x, const int8_t* tab) {
    const __m512 y = _mm512_mul_ps(x, _mm512_set1_ps(1.0f / 16.0f)), y2 = _mm512_mul_ps(y, y);
    __m512 p = _mm512_castsi512_ps(_mm512_set1_epi32((int)0xBBBAC73Du));
    for (uint32_t c : {0x3CA908C9u, 0xBD5C1C4Eu, 0x3E088382u, 0xBEAAAA99u}) p = _mm512_fmadd_ps(y2, p, _mm512_castsi512_ps(_mm512_set1_epi32((int)c)));
    // negative inputs give 0; the polynomial can turn positive far below -10
    __m512 r = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GT_OQ), relu2(_mm512_fmadd_ps(y2, _mm512_mul_ps(y, p), y)));
    const __mmask16 big = _mm512_cmp_ps_mask(x, _mm512_set1_ps(10.0f), _CMP_GE_OQ);
    if (big && tab) {
        alignas(64) uint32_t xb[16], rb[16];
        _mm512_store_ps((float*)xb, x);
        _mm512_store_ps((float*)rb, relu2(tanh_base(y)));
        for (unsigned m = big; m; m &= m - 1) {
            const int i = (int)_tzcnt_u32(m);
            const uint32_t k = xb[i] - EXACT_X0;
            rb[i] = k < EXACT_N ? rb[i] + (uint32_t)(int32_t)tab[k] : 0x43800000u;  // 256
        }
        r = _mm512_mask_load_ps(r, big, (const float*)rb);
    } else if (big) {
        r = _mm512_mask_mov_ps(r, big, relu2(tanh_base(y)));
    }
    return r;
}

inline float wave_sum(__m512 lo, __m512 hi) {
    const __m512 a = _mm512_add_ps(lo, hi);
    const __m256 b = _mm256_add_ps(_mm512_castps512_ps256(a), _mm512_extractf32x8_ps(a, 1));
    const __m128 c = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
    const __m128 d = _mm_add_ps(c, _mm_movehl_ps(c, c));
    return _mm_cvtss_f32(_mm_add_ss(d, _mm_movehdup_ps(d)));
}

// scales of a 128-block (2 groups of 64 weights, 8 lanes each) of the S3_K / S2_E8P superblock header
inline __m512 sb_eff2(const uint8_t* sb, int half, float mul) {
    const float D = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(sb[0] | (sb[1] << 8))));
    const float e0 = mul * (D * ((float)sb[2 + 2 * half] * (1.0f / 255.0f))), e1 = mul * (D * ((float)sb[3 + 2 * half] * (1.0f / 255.0f)));
    return _mm512_insertf32x8(_mm512_set1_ps(e0), _mm256_set1_ps(e1), 1);
}

template <int C, int M>
void rows_exact(const Tables& T, const uint8_t* base, int rows, int K, int r0, int nrows, const ExactBlk* const* xs, float* const* outs) {
    const int nblk = K >> 7;
    const size_t rowb = C == DC_MX ? (size_t)(K >> 1) : (size_t)(K >> 8) * (size_t)sb_bytes(C);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i nib = _mm512_set1_epi8(15);
    const __m512i mxlut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));  // 2 x E2M1 + 12
    const __m512i mxs = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    // S3_K, dword per lane = 16 bits of 2-bit fields | 8 high bits << 16: bit offsets of weights 0..3 and 4..7 (field to bit 0, high bit to bit 2)
    const __m512i l0 = _mm512_set1_epi64(0x2624222006040200ll), l1 = _mm512_set1_epi64(0x2E2C2A280E0C0A08ll);
    const __m512i h0 = _mm512_set1_epi64(0x31302F2E11100F0Ell), h1 = _mm512_set1_epi64(0x3534333215141312ll);
    const __m512i three = _mm512_set1_epi8(3), seven = _mm512_set1_epi8(7);
    const __m128i split = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    for (int i = 0; i < nrows; ++i) {
        const uint8_t* w = base + (size_t)(r0 + i) * rowb;
        const uint8_t* mxsc = base + (size_t)rows * (size_t)(K >> 1) + (size_t)(r0 + i) * (size_t)(K >> 5);
        __m512 acc[M][2];
        for (auto& a : acc) a[0] = a[1] = _mm512_setzero_ps();
        for (int b = 0; b < nblk; ++b) {
            const int half = b & 1;
            __m512i wa, wb;
            __m512 sc;
            __mmask64 na = 0, nb = 0;
            if constexpr (C == DC_MX) {
                const __m512i v = _mm512_loadu_si512(w + (size_t)b * 64);
                wa = _mm512_shuffle_epi8(mxlut, _mm512_and_si512(v, nib));
                wb = _mm512_shuffle_epi8(mxlut, _mm512_and_si512(_mm512_srli_epi16(v, 4), nib));
                uint32_t e4;
                std::memcpy(&e4, mxsc + (size_t)b * 4, 4);
                const __m512i e = _mm512_permutexvar_epi32(mxs, _mm512_castsi128_si512(_mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)e4))));
                sc = _mm512_maskz_mul_ps(_mm512_cmpneq_epi32_mask(e, _mm512_set1_epi32(255)), _mm512_castsi512_ps(_mm512_slli_epi32(e, 23)), _mm512_set1_ps(0.5f));
            } else {
                const uint8_t* sb = w + (size_t)(b >> 1) * (size_t)sb_bytes(C);
                if constexpr (C == DC_S3) {
                    const __m512i c = _mm512_or_si512(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(sb + 6 + 32 * half))),
                                                      _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(sb + 70 + 16 * half))), 16));
                    wa = _mm512_and_si512(_mm512_ternarylogic_epi32(_mm512_multishift_epi64_epi8(l0, c), _mm512_multishift_epi64_epi8(h0, c), three, 0xE4), seven);
                    wb = _mm512_and_si512(_mm512_ternarylogic_epi32(_mm512_multishift_epi64_epi8(l1, c), _mm512_multishift_epi64_epi8(h1, c), three, 0xE4), seven);
                    sc = sb_eff2(sb, half, 0.5f);
                } else {
                    const uint64_t* t64 = (const uint64_t*)T.e8p_raw;
                    alignas(64) uint64_t mg[16];
                    const uint8_t* g = sb + 6 + 32 * half;
                    for (int k = 0; k < 16; ++k) mg[k] = t64[g[2 * k]];
                    wa = _mm512_load_si512(mg);
                    wb = _mm512_load_si512(mg + 8);
                    na = _cvtu64_mask64((uint64_t)_mm_extract_epi64(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)g), split), 1));
                    nb = _cvtu64_mask64((uint64_t)_mm_extract_epi64(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(g + 16)), split), 1));
                    sc = sb_eff2(sb, half, 1.0f);
                }
            }
            for (int m = 0; m < M; ++m) {
                const ExactBlk& x = xs[m][b];
                const __m512i xa = _mm512_loadu_si512(x.a), xb = _mm512_loadu_si512(x.b);
                __m512i d;
                if constexpr (C == DC_MX) {
                    d = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_loadu_si512(x.bias), wa, xa), wb, xb);
                } else if constexpr (C == DC_S3) {
                    d = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, wa, xa), wb, xb);
                    d = _mm512_add_epi32(_mm512_add_epi32(d, d), _mm512_loadu_si512(x.bias));
                } else {
                    const __m512i p = _mm512_dpbusd_epi32(zero, wa, _mm512_mask_sub_epi8(xa, na, zero, xa));
                    const __m512i q = _mm512_dpbusd_epi32(zero, wb, _mm512_mask_sub_epi8(xb, nb, zero, xb));
                    d = _mm512_add_epi32(_mm512_permutex2var_epi32(p, ev, q), _mm512_permutex2var_epi32(p, od, q));
                }
                acc[m][half] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(d), sc), _mm512_set1_ps(x.d), acc[m][half]);
            }
        }
        for (int m = 0; m < M; ++m) outs[m][i] = wave_sum(acc[m][0], acc[m][1]);
    }
}

template <int C>
void rows_exact_m(const Tables& T, const uint8_t* base, int rows, int K, int r0, int nrows, const ExactBlk* const* xs, int M, float* const* outs) {
    switch (M) {
        case 1: return rows_exact<C, 1>(T, base, rows, K, r0, nrows, xs, outs);
        case 2: return rows_exact<C, 2>(T, base, rows, K, r0, nrows, xs, outs);
        case 3: return rows_exact<C, 3>(T, base, rows, K, r0, nrows, xs, outs);
        case 4: return rows_exact<C, 4>(T, base, rows, K, r0, nrows, xs, outs);
        case 5: return rows_exact<C, 5>(T, base, rows, K, r0, nrows, xs, outs);
        case 6: return rows_exact<C, 6>(T, base, rows, K, r0, nrows, xs, outs);
        case 7: return rows_exact<C, 7>(T, base, rows, K, r0, nrows, xs, outs);
        default: return rows_exact<C, 8>(T, base, rows, K, r0, nrows, xs, outs);
    }
}

}  // namespace

void exact_rows_dot(const Tables& T, int code, const uint8_t* base, int rows, int K, int r0, int nrows, const ExactBlk* const* xs, int M, float* const* outs) {
    if (code == DC_MX) rows_exact_m<DC_MX>(T, base, rows, K, r0, nrows, xs, M, outs);
    else if (code == DC_S3) rows_exact_m<DC_S3>(T, base, rows, K, r0, nrows, xs, M, outs);
    else rows_exact_m<DC_E8P>(T, base, rows, K, r0, nrows, xs, M, outs);
}

void exact_prep128(const float* h, int mode, int code, const int8_t* tab, ExactBlk* out) {
    __m512 v[8];
    for (int i = 0; i < 8; ++i) v[i] = _mm512_loadu_ps(h + 16 * i);
    if (mode & 1) for (auto& x : v) x = act(x, tab);
    if (mode & 2) fwht128(v);
    quant128(v, code, *out);
}

void exact_act16(const float* x, const int8_t* tab, float* out) { _mm512_storeu_ps(out, act(_mm512_loadu_ps(x), tab)); }

}  // namespace ncx::cpux
