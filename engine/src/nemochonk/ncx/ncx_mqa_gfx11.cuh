// ncx_mqa_gfx11.cuh - RDNA3 (gfx11xx) prefill attention of the DSA layers over the 8-bit K/V cache, on BF16 WMMA (the BF16 cache has
// k_mqa_prefill_hip_wmma). Included by ncx_dsa_prefill.cuh (namespace ncx::dsapp).
//
// One block per token: its 16 query heads are the 16 rows of a WMMA tile, 16 cached positions the 16 columns. Each of the 8 waves walks its own
// positions (chunks w, w + 8, ...) with a running softmax (max, sum, 16 x 256 fp32 accumulators), and the 8 partial results are merged at the end.
// The probabilities enter the value product as BF16 hi + lo parts, so they keep about 16 bits; both products accumulate in fp32.
// 8-bit K/V rows (272 bytes: 8 blocks of [fp16 scale | 32 int8]): the int8 values are exact in BF16, the K scale is applied to each block's partial score and
// the V scale to the probabilities, so nothing is rounded beyond what the cache itself did.
// NCX_MQA_G11=0 selects nc_mqa_attention.
// At the end: the DSA indexer scores of decode steps and verify windows at long context (NCX_IDX_G11=0 selects k_dsa_indexer_scores_vec).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define NCX_MQA_G11 1
typedef __bf16 g11_b16 __attribute__((ext_vector_type(16)));
typedef float g11_f8 __attribute__((ext_vector_type(8)));
typedef uint32_t g11_u8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ g11_f8 g11_mma(const g11_u8& a, const g11_u8& b, const g11_f8& c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(g11_b16, a), __builtin_bit_cast(g11_b16, b), c);
}
__device__ __forceinline__ uint32_t g11_i8x2_bf(uint32_t v) {  // two int8 (bits 0-15) -> two BF16, exact
    const float a = (float)(int8_t)(v & 0xff), b = (float)(int8_t)((v >> 8) & 0xff);
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
}
__device__ __forceinline__ void g11_set4(g11_u8& f, int o, const uint4& v) { f[o] = v.x; f[o + 1] = v.y; f[o + 2] = v.z; f[o + 3] = v.w; }
#endif

template <bool Sparse>
__global__ void __launch_bounds__(256) k_g11_mqa(const __nv_bfloat16* __restrict__ q, const void* __restrict__ kcv, const void* __restrict__ vcv,
                                                 const int32_t* __restrict__ idx, int top, __nv_bfloat16* __restrict__ out, int pos) {
#if defined(NCX_MQA_G11)
    constexpr float NINF = -3.402823466e+38f;
    const int t = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int kv_len = Sparse ? top : pos + t + 1;
    const int32_t* row = Sparse ? idx + (size_t)t * top : nullptr;
    alignas(16) __shared__ uint4 s_q[16][32];            // 16-byte chunk c of head r at c ^ (r & 7)
    constexpr int RB = 272;                              // bytes of an 8-bit row
    alignas(16) __shared__ uint8_t s_vb[8][16][RB];      // per wave: 16 whole 8-bit rows; the merge reuses it as fp32
    alignas(16) __shared__ uint16_t s_p[8][2][16][16];   // per wave: hi | lo probabilities, head x position
    __shared__ float s_m[8][16], s_l[8][16];

    #pragma unroll 1
    for (int i = tid; i < 512; i += 256) {
        const int r = i >> 5, c = i & 31;
        uint4 x = *reinterpret_cast<const uint4*>(q + ((size_t)t * 16 + r) * 256 + c * 8);
        __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&x);
        #pragma unroll
        for (int j = 0; j < 8; ++j) xb[j] = __float2bfloat16_rn(__bfloat162float(xb[j]) * 0.0625f);
        s_q[r][c ^ (r & 7)] = x;
    }
    __syncthreads();

    g11_f8 acc[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m[8], l[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { m[i] = NINF; l[i] = 0.f; }

    #pragma unroll 1
    for (int base = w * 16; base < kv_len; base += 128) {
        int pv = base + (lane >> 1);
        bool ok = base + n < kv_len, okv = pv < kv_len;
        if constexpr (Sparse) {
            ok = ok && row[base + n] >= 0;
            pv = okv ? row[pv] : -1;
            okv = pv >= 0;
        }
        pv = okv ? pv : 0;
        // scores: heads x positions
        g11_f8 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        // an 8-bit row goes through LDS: two lanes load the 17 chunks of position lane >> 1
        auto load_row = [&](const void* cache) {
            const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(cache) + (size_t)pv * RB);
            uint4 b[9];
            #pragma unroll
            for (int j = 0; j < 9; ++j) b[j] = src[min(2 * j + (lane & 1), 16)];
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 9; ++j) *reinterpret_cast<uint4*>(&s_vb[w][lane >> 1][min(2 * j + (lane & 1), 16) * 16]) = b[j];
            asm volatile("" ::: "memory");
        };
        load_row(kcv);
        #pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const uint16_t* rb = reinterpret_cast<const uint16_t*>(&s_vb[w][n][j * 34]);
            const float sk = __half2float(__ushort_as_half(rb[0]));
            g11_f8 t = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = j * 4 + u * 2;
                g11_u8 a, b;
                g11_set4(a, 0, s_q[n][c ^ (n & 7)]);
                g11_set4(a, 4, s_q[n][(c + 1) ^ (n & 7)]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) b[k] = g11_i8x2_bf(rb[1 + u * 8 + k]);
                t = g11_mma(a, b, t);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = fmaf(t[i], sk, s[i]);
        }
        // running softmax per head; l is this lane's share of the sum (position n)
        float al[8], prb[8];
        bool moved = false;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = ok ? s[i] : NINF;
            float mx = x;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float nm = fmaxf(m[i], mx);
            al[i] = (m[i] <= -3.0e38f) ? 0.f : expf(m[i] - nm);
            moved |= al[i] != 1.f;
            m[i] = nm;
            const float pr = ok ? expf(x - nm) : 0.f;
            l[i] = fmaf(l[i], al[i], pr);
            prb[i] = pr;
        }
        g11_u8 ph, pl;
        // the probabilities times f (this lane's position) as BF16 hi + lo, heads x positions
        auto set_p = [&](float f) {
            asm volatile("" ::: "memory");
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = prb[i] * f;
                const __nv_bfloat16 hi = __float2bfloat16_rn(x), lo = __float2bfloat16_rn(x - __bfloat162float(hi));
                s_p[w][0][2 * i + hh][n] = __bfloat16_as_ushort(hi);
                s_p[w][1][2 * i + hh][n] = __bfloat16_as_ushort(lo);
            }
            asm volatile("" ::: "memory");  // the lanes of one wave run in lockstep: its own LDS writes are visible to all of them from here on
            const uint4* h4 = reinterpret_cast<const uint4*>(&s_p[w][0][n][0]);
            const uint4* l4 = reinterpret_cast<const uint4*>(&s_p[w][1][n][0]);
            g11_set4(ph, 0, h4[0]); g11_set4(ph, 4, h4[1]);
            g11_set4(pl, 0, l4[0]); g11_set4(pl, 4, l4[1]);
        };
        if (moved) {
            #pragma unroll
            for (int d = 0; d < 16; ++d)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[d][i] *= al[i];
        }
        // values: heads x dims, the 16 positions as the inner dimension (V goes through LDS to be read by column)
        load_row(vcv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            set_p(__half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(&s_vb[w][n][j * 34]))));
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                g11_u8 b;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int o = j * 34 + 2 + u * 16 + n;
                    b[k] = g11_i8x2_bf((uint32_t)s_vb[w][2 * k][o] | ((uint32_t)s_vb[w][2 * k + 1][o] << 8));
                }
                acc[2 * j + u] = g11_mma(ph, b, acc[2 * j + u]);
                acc[2 * j + u] = g11_mma(pl, b, acc[2 * j + u]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float x = l[i];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
        if (n == 0) { s_m[w][2 * i + hh] = m[i]; s_l[w][2 * i + hh] = x; }
    }
    __syncthreads();
    float f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 2 * i + hh;
        float gm = NINF, tot = 0.f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) gm = fmaxf(gm, s_m[u][h]);
        #pragma unroll
        for (int u = 0; u < 8; ++u) tot += (s_m[u][h] <= -3.0e38f) ? 0.f : s_l[u][h] * expf(s_m[u][h] - gm);
        f[i] = (m[i] <= -3.0e38f || tot <= 0.f) ? 0.f : expf(m[i] - gm) / tot;
    }
    float* mg = reinterpret_cast<float*>(s_vb);  // [8 waves][2 tiles][8][32]
    #pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 2; ++u)
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float x = 0.f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) if (d == r) x = acc[2 * d + u][i];
                mg[((w * 2 + u) * 8 + i) * 32 + lane] = x * f[i];
            }
        __syncthreads();
        const int u = w & 1, d0 = (2 * r + u) * 16 + n;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = (w >> 1) * 2 + j;
            float x = 0.f;
            #pragma unroll
            for (int v = 0; v < 8; ++v) x += mg[((v * 2 + u) * 8 + i) * 32 + lane];
            out[((size_t)t * 16 + 2 * i + hh) * 256 + d0] = __float2bfloat16_rn(x);
        }
    }
#endif
}

static bool g11_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp p{};
    return cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
}
static bool g11_env(const char* name) { const char* e = std::getenv(name); return (!e || std::atoi(e) != 0) && g11_device(); }
static bool idx_g11_on() { static const bool on = g11_env("NCX_IDX_G11"); return on; }
static bool mqa_g11_on() { static const bool on = g11_env("NCX_MQA_G11"); return on; }

// v summed over each 16-lane row of a wave: the additions of __shfl_xor_sync(v, 8 / 4 / 2 / 1) in the same order, as DPP moves
__device__ __forceinline__ float2 g11_bf2(uint32_t v) { return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)); }
template <int OFF>
__device__ __forceinline__ float g11_xor_row(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x160 | OFF, 0xf, 0xf, false));
#else
    return v;
#endif
}
__device__ __forceinline__ float g11_row16_sum(float v) {
    v += g11_xor_row<8>(v);
    v += g11_xor_row<4>(v);
    v += g11_xor_row<2>(v);
    v += g11_xor_row<1>(v);
    return v;
}

// The decode scorer for 1..15 query rows (decode, MTP verify): each block walks n_it groups of 8 keys for up to TR
// rows, with the rows' queries in registers, so a key is read once per TR rows and the queries once per block (with
// 8 keys per block the query loads cost more than the keys). Per row and key the arithmetic is
// k_dsa_indexer_scores_vec's (nc_kernels.cu), in the same order, so the scores are bit-identical. idx_heads <= 4 (Nano: 4).
template <int TR>
__global__ void __launch_bounds__(128, 4)
k_g11_idx_scores_dec(const __nv_bfloat16* __restrict__ q_idx,
                         const __nv_bfloat16* __restrict__ w_idx,
                         const __nv_bfloat16* __restrict__ idx_k_cache,
                         float* __restrict__ scores,
                         int pos_start, int T, int score_stride, int idx_heads, float w_scale, int n_it) {
    const int t0 = blockIdx.y * TR;
    const int tn = min(TR, T - t0);
    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7 (8 keys per step)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    float qr[TR][4][8];
    float wr[TR][4];
    #pragma unroll
    for (int tt = 0; tt < TR; ++tt) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const bool use = tt < tn && h < idx_heads;
            const uint4 qb = use ? __ldg(reinterpret_cast<const uint4*>(q_idx + ((int64_t)(t0 + tt) * idx_heads + h) * 128) + slane)
                                 : make_uint4(0u, 0u, 0u, 0u);
            const float2 q01 = g11_bf2(qb.x);
            const float2 q23 = g11_bf2(qb.y);
            const float2 q45 = g11_bf2(qb.z);
            const float2 q67 = g11_bf2(qb.w);
            qr[tt][h][0] = q01.x; qr[tt][h][1] = q01.y; qr[tt][h][2] = q23.x; qr[tt][h][3] = q23.y;
            qr[tt][h][4] = q45.x; qr[tt][h][5] = q45.y; qr[tt][h][6] = q67.x; qr[tt][h][7] = q67.y;
            wr[tt][h] = use ? __bfloat162float(w_idx[(int64_t)(t0 + tt) * idx_heads + h]) * w_scale : 0.0f;
        }
    }

    const int q_pos0 = pos_start + t0;
    const int j_end = q_pos0 + tn;   // keys [0, j_end) are read
    int j = blockIdx.x * n_it * 8 + hw;
    uint4 kb = (j < j_end) ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
                           : make_uint4(0u, 0u, 0u, 0u);
    for (int it = 0; it < n_it; ++it, j += 8) {
        if (j - hw >= j_end) break;
        const int jn = j + 8;
        const uint4 kn = (it + 1 < n_it && jn < j_end)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)jn * 128) + slane)
            : make_uint4(0u, 0u, 0u, 0u);
        const float2 k01 = g11_bf2(kb.x);
        const float2 k23 = g11_bf2(kb.y);
        const float2 k45 = g11_bf2(kb.z);
        const float2 k67 = g11_bf2(kb.w);
        #pragma unroll
        for (int tt = 0; tt < TR; ++tt) {
            if (tt >= tn) break;
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                if (h >= idx_heads) break;
                const float* q = qr[tt][h];
                float dot = q[0] * k01.x + q[1] * k01.y
                          + q[2] * k23.x + q[3] * k23.y
                          + q[4] * k45.x + q[5] * k45.y
                          + q[6] * k67.x + q[7] * k67.y;
                dot = g11_row16_sum(dot);
                if (slane == 0) {
                    total = fmaf(wr[tt][h], fmaxf(0.0f, dot), total);
                }
            }
            if (j <= q_pos0 + tt && slane == 0) {
                scores[(int64_t)(t0 + tt) * score_stride + j] = total;
            }
        }
        kb = kn;
    }
}
