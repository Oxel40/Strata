// ncx_expert_grouped_gfx11.inc - RDNA3 (gfx11xx) grouped prefill routed experts, second generation.
// Included by ncx_expert_grouped.inc after ncx_expert_grouped_hip.inc (inside namespace ncx).
//
// Same arithmetic, in the same order, as k_expert_w1_i8w + k_expert_act_q8_hip + k_expert_w2_i8w (bit-identical results), but:
//   - the latent rows are transformed and quantised once per token (k_g11_zprep), not once per 128-row block of every expert;
//   - activation + FWHT + quantisation run at the end of w1 on the block's own 128 rows in LDS, so the [P, 4096] fp32 buffer is not written or read;
//   - weights are loaded a 64-byte line (MXFP4: 128 weights; S3_K / E8P: 64 weights) at a time and one step ahead of their use, and the E8P
//     magnitude table is in LDS: a wave does not wait for memory once per 16-32 weights.
// NCX_HIP_G11=0 selects the first-generation kernels.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

constexpr int G11_ZQ = 2 * 768;      // bytes per token: plain | FWHT128 latent, int8
constexpr int G11_ZS = 2 * 6;        // floats per token: their per-128 scales
constexpr size_t G11_ZTOK = G11_ZQ + G11_ZS * 4;

// one token per block, one 128-chunk per warp
__global__ void __launch_bounds__(192) k_g11_zprep(const __nv_bfloat16* __restrict__ zb, int8_t* __restrict__ zq, float* __restrict__ zs) {
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = warp * 128 + lane * 4;
    const __nv_bfloat16* zr = zb + (size_t)tok * 768 + col;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        if (f) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<false>(v, sc, wh, wl);
        *reinterpret_cast<uint32_t*>(zq + (size_t)tok * G11_ZQ + f * 768 + col) = wh;
        if (lane == 0) zs[(size_t)tok * G11_ZS + f * 6 + warp] = sc;
    }
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define NCX_G11 1
struct __attribute__((packed, aligned(2))) g11_u4 { uint32_t v[4]; };
struct __attribute__((packed, aligned(2))) g11_u2 { uint32_t v[2]; };

struct G11Mx { uint4 w[4]; uint32_t e; };           // 128 MXFP4 weights of one row + their 4 block scales
struct G11Sk { uint32_t lo[4]; uint32_t hi[2]; float eff; };  // 64 S3_K / E8P weights of one row

__device__ __forceinline__ void g11_load_mx(const uint8_t* wb, const uint8_t* sb, int cols, int row, int ch, G11Mx& r) {
    const uint4* p = reinterpret_cast<const uint4*>(wb + (size_t)row * (cols >> 1) + ch * 64);
    #pragma unroll
    for (int i = 0; i < 4; ++i) r.w[i] = p[i];
    r.e = *reinterpret_cast<const uint32_t*>(sb + (size_t)row * (cols >> 5) + ch * 4);
}
template <int CODE>
__device__ __forceinline__ void g11_load_sk(const uint8_t* base, int cols, int row, int g64, G11Sk& r) {
    constexpr size_t SB = CODE == DC_E8P ? 70 : 102;
    const uint8_t* sb = base + ((size_t)row * (cols >> 8) + (size_t)(g64 >> 2)) * SB;
    const int k = g64 & 3;
    r.eff = ld_half_le(sb) * ((float)sb[2 + k] * (1.0f / 255.0f));
    const g11_u4 lo = *reinterpret_cast<const g11_u4*>(sb + 6 + 16 * k);
    #pragma unroll
    for (int i = 0; i < 4; ++i) r.lo[i] = lo.v[i];
    if constexpr (CODE == DC_S3) {
        const g11_u2 hi = *reinterpret_cast<const g11_u2*>(sb + 70 + 8 * k);
        r.hi[0] = hi.v[0];
        r.hi[1] = hi.v[1];
    }
}
template <int CODE>
__device__ __forceinline__ void g11_dec8(uint32_t v16, uint32_t h8, const uint2* lut, int& w0, int& w1) {
    if constexpr (CODE == DC_E8P) {
        const uint2 m = lut[v16 & 255u];
        const uint32_t sg = v16 >> 8;
        w0 = (int)neg_bytes(m.x, sign_mask4(sg & 0xFu));
        w1 = (int)neg_bytes(m.y, sign_mask4((sg >> 4) & 0xFu));
    } else {
        w0 = ncx_s3_unpack4(v16 & 0xFFu, h8 & 0xFu);
        w1 = ncx_s3_unpack4((v16 >> 8) & 0xFFu, (h8 >> 4) & 0xFu);
    }
}

template <int NT_M>
__device__ __forceinline__ void g11_acc(const ncx_i8 (&it)[NT_M], float wsc, const float* xsc, int nch, int ch, int hh, float (&facc)[NT_M][8]) {
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = fmaf((float)it[mi][i], wsc * xsc[(mi * 16 + ncx_tok(i, hh)) * nch + ch], facc[mi][i]);
}
// 128 MXFP4 weights of row r0 + n against the GM activation rows; lcol = column of the chunk inside xs, xs rows are STR bytes
template <int NT_M, int STR>
__device__ __forceinline__ void g11_mx_step(const G11Mx& r, const int8_t* xs, const float* xsc, int lcol, int n, int hh, float (&facc)[NT_M][8]) {
    #pragma unroll 1
    for (int g = 0; g < 4; ++g) {
        const uint32_t e = (r.e >> (8 * g)) & 255u;
        const float wsc = (e == 255u) ? 0.f : 0.5f * __uint_as_float(e << 23);
        const uint4 q = r.w[g];
        ncx_i8 it[NT_M];
        #pragma unroll
        for (int mi = 0; mi < NT_M; ++mi) it[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t a0 = t ? q.z : q.x, a1 = t ? q.w : q.y;
            const ncx_ifrag b = {sm86q::mx4_i8(a0 & 0xFFFFu), sm86q::mx4_i8(a0 >> 16), sm86q::mx4_i8(a1 & 0xFFFFu), sm86q::mx4_i8(a1 >> 16)};
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi) it[mi] = ncx_wmma_i8(ncx_load_a_i8_swz(xs, STR, mi * 16 + n, lcol + 32 * g + 16 * t, hh), b, it[mi]);
        }
        g11_acc<NT_M>(it, wsc, xsc, STR / 128, lcol >> 7, hh, facc);
    }
}
template <int CODE, int NT_M, int STR>
__device__ __forceinline__ void g11_sk_step(const G11Sk& r, const uint2* lut, const int8_t* xs, const float* xsc, int lcol, int n, int hh, float (&facc)[NT_M][8]) {
    const float wsc = CODE == DC_S3 ? 0.5f * r.eff : r.eff;
    ncx_i8 it[NT_M];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi) it[mi] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll 1
    for (int t = 0; t < 4; ++t) {
        const uint32_t lo = r.lo[t];
        const uint32_t hi = CODE == DC_S3 ? (r.hi[t >> 1] >> (16 * (t & 1))) & 0xFFFFu : 0u;
        int w0, w1, w2, w3;
        g11_dec8<CODE>(lo & 0xFFFFu, hi & 255u, lut, w0, w1);
        g11_dec8<CODE>(lo >> 16, hi >> 8, lut, w2, w3);
        const ncx_ifrag b = {w0, w1, w2, w3};
        #pragma unroll
        for (int mi = 0; mi < NT_M; ++mi) it[mi] = ncx_wmma_i8(ncx_load_a_i8_swz(xs, STR, mi * 16 + n, lcol + 16 * t, hh), b, it[mi]);
    }
    g11_acc<NT_M>(it, wsc, xsc, STR / 128, lcol >> 7, hh, facc);
}
// columns [c0, c0 + STR) of one weight row; xs / xsc hold the same columns
template <int NT_M, int STR>
__device__ __forceinline__ void g11_cols(int code, const uint8_t* base, int rows, int cols, int row, int c0, const uint2* lut, const int8_t* xs, const float* xsc,
                                         int n, int hh, float (&facc)[NT_M][8]) {
    if (code == DC_MX) {
        const uint8_t* sb = base + (size_t)rows * (cols >> 1);
        const int ch0 = c0 >> 7;
        constexpr int NCH = STR / 128;
        G11Mx cur, nxt;
        g11_load_mx(base, sb, cols, row, ch0, cur);
        #pragma unroll 1
        for (int c = 0; c < NCH; ++c) {
            if (c + 1 < NCH) g11_load_mx(base, sb, cols, row, ch0 + c + 1, nxt);
            g11_mx_step<NT_M, STR>(cur, xs, xsc, c * 128, n, hh, facc);
            cur = nxt;
        }
    } else {
        constexpr int NG = STR / 64;
        const int g0 = c0 >> 6;
        G11Sk cur, nxt;
        if (code == DC_E8P) {
            g11_load_sk<DC_E8P>(base, cols, row, g0, cur);
            #pragma unroll 1
            for (int g = 0; g < NG; ++g) {
                if (g + 1 < NG) g11_load_sk<DC_E8P>(base, cols, row, g0 + g + 1, nxt);
                g11_sk_step<DC_E8P, NT_M, STR>(cur, lut, xs, xsc, g * 64, n, hh, facc);
                cur = nxt;
            }
        } else {
            g11_load_sk<DC_S3>(base, cols, row, g0, cur);
            #pragma unroll 1
            for (int g = 0; g < NG; ++g) {
                if (g + 1 < NG) g11_load_sk<DC_S3>(base, cols, row, g0 + g + 1, nxt);
                g11_sk_step<DC_S3, NT_M, STR>(cur, lut, xs, xsc, g * 64, n, hh, facc);
                cur = nxt;
            }
        }
    }
}
#endif

// First matrix + activation. Grid: (4096 / 128, items), block: 8 warps x 16 weight rows.
template <int NT_M>
__global__ void __launch_bounds__(256) k_g11_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ zq, const float* __restrict__ zs,
                                                const uint8_t* __restrict__ e8p, int K10, float clamp_scale, int8_t* __restrict__ aq, float* __restrict__ asc) {
#if defined(NCX_G11)
    constexpr int ROWS = 4096, COLS = 768, GM = 16 * NT_M;
    const int item = blockIdx.y;
    if (item >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * COLS];  // epilogue: [GM][128] fp32 outputs
    __shared__ float xsc[GM * (COLS / 128)];
    __shared__ uint2 lut[256];
    const int cnt = wl_c[item], s0 = wl_s[item];
    const ExpDesc d = tab[wl_e[item]];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int fw = d.flags & 1;
    if (d.c1 == DC_E8P) lut[tid] = reinterpret_cast<const uint2*>(e8p)[tid];
    #pragma unroll 1
    for (int i = tid; i < GM * 48; i += 256) {
        const int q = i / 48, c16 = i - q * 48;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (q < cnt) v = *reinterpret_cast<const uint4*>(zq + (size_t)(order[s0 + q] / K10) * G11_ZQ + fw * 768 + c16 * 16);
        *reinterpret_cast<uint4*>(xs + q * COLS + ((c16 ^ (q & 7)) << 4)) = v;
    }
    #pragma unroll 1
    for (int i = tid; i < GM * 6; i += 256) {
        const int q = i / 6;
        xsc[i] = q < cnt ? zs[(size_t)(order[s0 + q] / K10) * G11_ZS + fw * 6 + (i - q * 6)] : 0.f;
    }
    __syncthreads();

    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;
    g11_cols<NT_M, COLS>(d.c1, d.base, ROWS, COLS, blockIdx.x * 128 + warp * 16 + n, 0, lut, xs, xsc, n, hh, facc);
    __syncthreads();

    float* hs = reinterpret_cast<float*>(xs);
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) hs[(mi * 16 + ncx_tok(i, hh)) * 128 + warp * 16 + n] = facc[mi][i];
    __syncthreads();
    const int ch = blockIdx.x;
    const bool fw2 = (d.flags & 2) != 0;
    #pragma unroll 1
    for (int m = warp; m < cnt; m += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hs + m * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (fw2) warp_fwht128(v, lane);
        float sc;
        uint32_t wh, wl;
        sm86q::quant128<false>(v, sc, wh, wl);
        const size_t p = (size_t)order[s0 + m];
        *reinterpret_cast<uint32_t*>(aq + p * 4096 + ch * 128 + lane * 4) = wh;
        if (lane == 0) asc[p * 32 + ch] = sc;
    }
#endif
}

// Second matrix. Grid: (768 / 128, items), block: 8 warps x 16 weight rows; the 4096 activation columns pass through LDS KT at a time.
template <int NT_M, int KT>
__global__ void __launch_bounds__(256) k_g11_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ order, const int* __restrict__ wl_e, const int* __restrict__ wl_s,
                                                const int* __restrict__ wl_c, const int* __restrict__ ng, const int8_t* __restrict__ aq, const float* __restrict__ asc,
                                                const uint8_t* __restrict__ e8p, float* __restrict__ y) {
#if defined(NCX_G11)
    constexpr int ROWS = 768, COLS = 4096, GM = 16 * NT_M;
    const int item = blockIdx.y;
    if (item >= *ng) return;
    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * (KT / 128)];
    __shared__ uint2 lut[256];
    const int cnt = wl_c[item], s0 = wl_s[item];
    const ExpDesc d = tab[wl_e[item]];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int row = blockIdx.x * 128 + warp * 16 + n;
    if (d.c2 == DC_E8P) lut[tid] = reinterpret_cast<const uint2*>(e8p)[tid];
    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;
    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        __syncthreads();
        #pragma unroll 1
        for (int i = tid; i < GM * (KT / 16); i += 256) {
            const int q = i / (KT / 16), c16 = i % (KT / 16);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (q < cnt) v = *reinterpret_cast<const uint4*>(aq + (size_t)order[s0 + q] * COLS + kt * KT + c16 * 16);
            *reinterpret_cast<uint4*>(xs + q * KT + ((c16 ^ (q & 7)) << 4)) = v;
        }
        #pragma unroll 1
        for (int i = tid; i < GM * (KT / 128); i += 256) {
            const int q = i / (KT / 128);
            xsc[i] = q < cnt ? asc[(size_t)order[s0 + q] * 32 + kt * (KT / 128) + i % (KT / 128)] : 0.f;
        }
        __syncthreads();
        g11_cols<NT_M, KT>(d.c2, d.base + d.w2off, ROWS, COLS, row, kt * KT, lut, xs, xsc, n, hh, facc);
    }
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = mi * 16 + ncx_tok(i, hh);
            if (m < cnt) y[(size_t)order[s0 + m] * ROWS + row] = facc[mi][i];
        }
#endif
}

static bool g11_enabled() {
    static const bool on = !std::getenv("NCX_HIP_G11") || std::atoi(std::getenv("NCX_HIP_G11")) != 0;
    return on && hip_grouped_arch_gen() == 11;
}

// buckets as built by k_group_pairs_bucket_hip; zq / zs live in the fp32 w1 output buffer, which this path does not use
static void launch_g11(const ExpDesc* tab, int np, int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, const int* order,
                       const int* b_e, const int* b_s, const int* b_c, int stride, const int* ng, int T, cudaStream_t st) {
    int8_t* zq = reinterpret_cast<int8_t*>(sc.h);
    float* zs = reinterpret_cast<float*>(zq + (size_t)T * G11_ZQ);
    k_g11_zprep<<<T, 192, 0, st>>>(sc.z, zq, zs);
    const int g0 = std::min(512, np), g1 = std::min(512, np / 17 + 1), g2 = np / 33 + 1;
    k_g11_w1<1><<<dim3(32, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, zq, zs, e8p, K10, clamp_scale, sc.aq, sc.as);
    if (np > 16) k_g11_w1<2><<<dim3(32, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, zq, zs, e8p, K10, clamp_scale, sc.aq, sc.as);
    if (np > 32) k_g11_w1<4><<<dim3(32, g2), 256, 0, st>>>(tab, order, b_e + 2 * stride, b_s + 2 * stride, b_c + 2 * stride, ng + 2, zq, zs, e8p, K10, clamp_scale, sc.aq, sc.as);
    if (g_probe) g_probe("x_w1");
    k_g11_w2<1, 1024><<<dim3(6, g0), 256, 0, st>>>(tab, order, b_e, b_s, b_c, ng + 0, sc.aq, sc.as, e8p, sc.y);
    if (np > 16) k_g11_w2<2, 1024><<<dim3(6, g1), 256, 0, st>>>(tab, order, b_e + stride, b_s + stride, b_c + stride, ng + 1, sc.aq, sc.as, e8p, sc.y);
    if (np > 32) k_g11_w2<4, 512><<<dim3(6, g2), 256, 0, st>>>(tab, order, b_e + 2 * stride, b_s + 2 * stride, b_c + 2 * stride, ng + 2, sc.aq, sc.as, e8p, sc.y);
    if (g_probe) g_probe("x_w2");
}
