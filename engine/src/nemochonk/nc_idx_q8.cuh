// engine/src/nemochonk/nc_idx_q8.cuh - 8-bit DSA indexer keys (--idx-kv q8): layout and quantizer, shared by the
// cache append, the decode scorer (nc_kernels.cu) and the WMMA prefill scorer (nc_kquant_kernels.cu).
//
// A key is 128 int8 values and an fp32 scale (amax / 127), the cache stores them in groups of NC_IDXQ8_GROUP tokens:
// the group's 32 x 128 value bytes, then its 32 scales (NC_IDXQ8_GROUP_BYTES = 4,224 bytes, 132 per token instead of
// 256 for BF16). The query rows are quantized the same way per head when they are scored. The dot product of two
// int8 vectors is exact in int32, so every kernel that scores with these helpers gives the same score for a key:
//   s = (float)dot * q_scale;  s = s * k_scale;  total = fmaf(w_h, fmaxf(0, s), total)   (heads in order)
#pragma once

#include "nc_kernels.cuh"

namespace strata {
namespace nemochonk {

__device__ __forceinline__ const uint8_t* idxq8_row(const uint8_t* base, int j) {
    return base + (size_t)(j / NC_IDXQ8_GROUP) * NC_IDXQ8_GROUP_BYTES + (size_t)(j % NC_IDXQ8_GROUP) * 128;
}
__device__ __forceinline__ uint8_t* idxq8_row(uint8_t* base, int j) {
    return base + (size_t)(j / NC_IDXQ8_GROUP) * NC_IDXQ8_GROUP_BYTES + (size_t)(j % NC_IDXQ8_GROUP) * 128;
}
__device__ __forceinline__ size_t idxq8_scale_off(int j) {
    return (size_t)(j / NC_IDXQ8_GROUP) * NC_IDXQ8_GROUP_BYTES + (size_t)NC_IDXQ8_GROUP * 128 +
           (size_t)(j % NC_IDXQ8_GROUP) * 4;
}

// two packed BF16 values -> floats (exact)
__device__ __forceinline__ float2 idxq8_bf2(uint32_t v) {
    return make_float2(__uint_as_float(v << 16), __uint_as_float(v & 0xFFFF0000u));
}

// amax -> the reciprocal used to quantize and the scale stored with the values (0 for an all-zero vector)
__device__ __forceinline__ void idxq8_scales(float amax, float& inv, float& scale) {
    inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    scale = amax * (1.0f / 127.0f);
}
__device__ __forceinline__ int idxq8_q(float x, float inv) {
    return max(-127, min(127, __float2int_rn(x * inv)));
}
__device__ __forceinline__ uint32_t idxq8_pack4(float a, float b, float c, float d, float inv) {
    return (uint32_t)(idxq8_q(a, inv) & 0xFF) | ((uint32_t)(idxq8_q(b, inv) & 0xFF) << 8) |
           ((uint32_t)(idxq8_q(c, inv) & 0xFF) << 16) | ((uint32_t)(idxq8_q(d, inv) & 0xFF) << 24);
}
// the score of one head from the exact int32 dot product (both kernels use this)
__device__ __forceinline__ float idxq8_head_score(int dot, float q_scale, float k_scale, float w, float total) {
    float s = (float)dot * q_scale;
    s = s * k_scale;
    return fmaf(w, fmaxf(0.0f, s), total);
}

}  // namespace nemochonk
}  // namespace strata
