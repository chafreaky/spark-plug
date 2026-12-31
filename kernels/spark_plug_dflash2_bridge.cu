#include <queue>
#include <cmath>
#include <unordered_map>
#include <cuda_bf16.h>
#include "kv12s.cuh"
#include "sector_moe_tr32.cuh"
#include "sector_moe_mxfp8_tr32.cuh"
#include "inkling_prefill_attn.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <vector>

#include "kernels/common/pico12.cuh"
#include "kernels/dense/dense.h"
#include "kernels/head/nvfp4_head.h"
#include "kernels/moe/moe.h"
#include "model/dflash2.h"
#include "model/batch_dflash2.h"
#include "kernels/prefill/prefill.h"
#include "kernels/batch/moe.h"
#include "kernels/batch/dense.h"
#include "model/model_data.h"

namespace {

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void k_f32_to_bf16_vec4(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<uint32_t*>(&a);
        out.y = *reinterpret_cast<uint32_t*>(&b);
        reinterpret_cast<uint2*>(dst)[i] = out;
    }
}

__global__ void k_scale_f32_div(const float* __restrict__ src, float denom, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] / denom;
}

__global__ void k_interleave_4taps(
    const __nv_bfloat16* __restrict__ a0,
    const __nv_bfloat16* __restrict__ a1,
    const __nv_bfloat16* __restrict__ a2,
    const __nv_bfloat16* __restrict__ a3,
    __nv_bfloat16* __restrict__ dst,
    int n, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * H;
    if (idx >= total) return;
    int row = idx / H;
    int col = idx % H;
    size_t out_base = (size_t)row * (size_t)(4 * H);
    dst[out_base + 0 * H + col] = a0[idx];
    dst[out_base + 1 * H + col] = a1[idx];
    dst[out_base + 2 * H + col] = a2[idx];
    dst[out_base + 3 * H + col] = a3[idx];
}

__global__ void k_mul_sigmoid_out_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xv = __bfloat162float(x[i]);
    float gv = __bfloat162float(g[i]);
    out[i] = __float2bfloat16(xv / (1.0f + __expf(-gv)));
}

__global__ void k_split_qkv_proj_f32(
    const float* __restrict__ src, // [M, R]
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_r,
    __nv_bfloat16* __restrict__ out_gate,
    float* __restrict__ out_sink_f32,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    __nv_bfloat16* __restrict__ out_k_dyn,
    __nv_bfloat16* __restrict__ out_v_dyn,
    int M, int n_q, int n_r, int n_gate, int n_sink, int n_kv, int n_dyn, int R)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * R;
    if (idx >= total) return;
    int m = idx / R;
    int c = idx % R;
    float v = src[idx];
    int o0 = n_q;
    int o1 = o0 + n_r;
    int o2 = o1 + n_gate;
    int o3 = o2 + n_sink;
    int o4 = o3 + n_kv;
    int o5 = o4 + n_kv;
    int o6 = o5 + n_dyn;
    if (c < o0) {
        out_q[(size_t)m * n_q + c] = __float2bfloat16(v);
    } else if (c < o1) {
        out_r[(size_t)m * n_r + (c - o0)] = __float2bfloat16(v);
    } else if (c < o2) {
        out_gate[(size_t)m * n_gate + (c - o1)] = __float2bfloat16(v);
    } else if (c < o3) {
        out_sink_f32[(size_t)m * n_sink + (c - o2)] = v;
    } else if (c < o4) {
        out_k[(size_t)m * n_kv + (c - o3)] = __float2bfloat16(v);
    } else if (c < o5) {
        out_v[(size_t)m * n_kv + (c - o4)] = __float2bfloat16(v);
    } else if (c < o6) {
        if (out_k_dyn) out_k_dyn[(size_t)m * n_dyn + (c - o5)] = __float2bfloat16(v);
    } else {
        if (out_v_dyn) out_v_dyn[(size_t)m * n_dyn + (c - o6)] = __float2bfloat16(v);
    }
}

static __device__ __forceinline__ float spark_bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
static __device__ __forceinline__ float spark_bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

static __device__ __forceinline__ uint32_t spark_pack_e4m3_x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Vectorized split of [M, q_end] BF16 (q_end = n_q + n_r + n_gate + n_sink, all multiples of 8)
// into out_q, out_r, out_gate (BF16) and out_sink_f32 (FP32).
__global__ void k_split_qrgs_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_r,
    __nv_bfloat16* __restrict__ out_gate,
    float* __restrict__ out_sink_f32,
    int M, int n_q, int n_r, int n_gate, int n_sink, int q_end)
{
    int vecs_per_row = q_end >> 3;
    int vidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vidx >= M * vecs_per_row) return;
    int m = vidx / vecs_per_row;
    int c = (vidx % vecs_per_row) << 3;
    uint4 val = *reinterpret_cast<const uint4*>(src + (size_t)m * q_end + c);
    int o0 = n_q;
    int o1 = o0 + n_r;
    int o2 = o1 + n_gate;
    if (c < o0) {
        *reinterpret_cast<uint4*>(out_q + (size_t)m * n_q + c) = val;
    } else if (c < o1) {
        *reinterpret_cast<uint4*>(out_r + (size_t)m * n_r + (c - o0)) = val;
    } else if (c < o2) {
        *reinterpret_cast<uint4*>(out_gate + (size_t)m * n_gate + (c - o1)) = val;
    } else {
        float* dst = out_sink_f32 + (size_t)m * n_sink + (c - o2);
        dst[0] = spark_bf_lo(val.x); dst[1] = spark_bf_hi(val.x);
        dst[2] = spark_bf_lo(val.y); dst[3] = spark_bf_hi(val.y);
        dst[4] = spark_bf_lo(val.z); dst[5] = spark_bf_hi(val.z);
        dst[6] = spark_bf_lo(val.w); dst[7] = spark_bf_hi(val.w);
    }
}

__global__ void k_split_kv_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    int M, int n_kv)
{
    int kv2 = n_kv * 2;
    int vecs_per_row = kv2 >> 3;
    int vidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vidx >= M * vecs_per_row) return;
    int m = vidx / vecs_per_row;
    int c = (vidx % vecs_per_row) << 3;
    uint4 val = *reinterpret_cast<const uint4*>(src + (size_t)m * kv2 + c);
    if (c < n_kv) {
        *reinterpret_cast<uint4*>(out_k + (size_t)m * n_kv + c) = val;
    } else {
        *reinterpret_cast<uint4*>(out_v + (size_t)m * n_kv + (c - n_kv)) = val;
    }
}

__global__ void k_split_qrg_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_r,
    __nv_bfloat16* __restrict__ out_gate,
    int M, int n_q, int n_r, int n_gate, int qrg_end)
{
    int vecs_per_row = qrg_end >> 3;
    int vidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vidx >= M * vecs_per_row) return;
    int m = vidx / vecs_per_row;
    int c = (vidx % vecs_per_row) << 3;
    uint4 val = *reinterpret_cast<const uint4*>(src + (size_t)m * qrg_end + c);
    int o0 = n_q;
    int o1 = o0 + n_r;
    if (c < o0) {
        *reinterpret_cast<uint4*>(out_q + (size_t)m * n_q + c) = val;
    } else if (c < o1) {
        *reinterpret_cast<uint4*>(out_r + (size_t)m * n_r + (c - o0)) = val;
    } else {
        *reinterpret_cast<uint4*>(out_gate + (size_t)m * n_gate + (c - o1)) = val;
    }
}

__device__ __forceinline__ float e4m3_to_f32_fast(uint8_t b) {
    uint16_t h;
    uint16_t b16 = (uint16_t)b;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(*(uint32_t*)&h) : "h"(b16));
    return __half2float(__ushort_as_half(h));
}

// 1 warp per (m, h) output of out_sink_f32 [M, 24] = (A_q[m] * a_sc[m]) . (B_q[h] * b_sc[h]):
// Eliminates 1-CTA N=24 GEMM stall AND preserves 100% exact FP32 sink logits!
__global__ void k_fp8_sink_f32(
    const uint8_t* __restrict__ a_q,
    const float* __restrict__ a_sc,
    const uint8_t* __restrict__ b_q,
    const float* __restrict__ b_sc,
    float* __restrict__ out_f32,
    int M, int N, int K)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= M * N) return;
    int m = warp_id / N;
    int n = warp_id % N;
    const uint4* ap = reinterpret_cast<const uint4*>(a_q + (size_t)m * K);
    const uint4* bp = reinterpret_cast<const uint4*>(b_q + (size_t)n * K);
    int k16 = K >> 4;
    float acc = 0.0f;
    for (int i = lane; i < k16; i += 32) {
        uint4 av = ap[i];
        uint4 bv = bp[i];
        const uint32_t* aw = &av.x;
        const uint32_t* bw = &bv.x;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t a32 = aw[w], b32 = bw[w];
            uint32_t ah0, ah1, bh0, bh1;
            uint16_t a_lo = (uint16_t)(a32 & 0xffffu), a_hi = (uint16_t)(a32 >> 16);
            uint16_t b_lo = (uint16_t)(b32 & 0xffffu), b_hi = (uint16_t)(b32 >> 16);
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ah0) : "h"(a_lo));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(ah1) : "h"(a_hi));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(bh0) : "h"(b_lo));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(bh1) : "h"(b_hi));
            float2 fa0 = __half22float2(*reinterpret_cast<__half2*>(&ah0));
            float2 fb0 = __half22float2(*reinterpret_cast<__half2*>(&bh0));
            float2 fa1 = __half22float2(*reinterpret_cast<__half2*>(&ah1));
            float2 fb1 = __half22float2(*reinterpret_cast<__half2*>(&bh1));
            acc = fmaf(fa0.x, fb0.x, acc);
            acc = fmaf(fa0.y, fb0.y, acc);
            acc = fmaf(fa1.x, fb1.x, acc);
            acc = fmaf(fa1.y, fb1.y, acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        out_f32[(size_t)m * N + n] = acc * a_sc[m] * b_sc[n];
    }
}

// Single-pass fused (attn_out * sigmoid(gate)) + per-row dynamic FP8 E4M3 quantization (K <= 4096, K % 8 == 0).
__global__ void k_mul_sigmoid_quant_fp8_rows(
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate,
    int K,
    uint8_t* __restrict__ dst,
    float* __restrict__ scale_out)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const uint16_t* a_in = reinterpret_cast<const uint16_t*>(attn_out + (size_t)row * K);
    const uint16_t* g_in = gate ? reinterpret_cast<const uint16_t*>(gate + (size_t)row * K) : nullptr;
    uint8_t* out = dst + (size_t)row * K;

    float v[2][8];
    float amax = 0.f;
    const int k0 = tid * 8;
    const int k1 = k0 + 256 * 8;

    auto load_chunk = [&](int idx, int k) {
        const uint4 ua = *reinterpret_cast<const uint4*>(a_in + k);
        v[idx][0] = spark_bf_lo(ua.x); v[idx][1] = spark_bf_hi(ua.x);
        v[idx][2] = spark_bf_lo(ua.y); v[idx][3] = spark_bf_hi(ua.y);
        v[idx][4] = spark_bf_lo(ua.z); v[idx][5] = spark_bf_hi(ua.z);
        v[idx][6] = spark_bf_lo(ua.w); v[idx][7] = spark_bf_hi(ua.w);
        if (g_in) {
            const uint4 ug = *reinterpret_cast<const uint4*>(g_in + k);
            float g[8] = {
                spark_bf_lo(ug.x), spark_bf_hi(ug.x),
                spark_bf_lo(ug.y), spark_bf_hi(ug.y),
                spark_bf_lo(ug.z), spark_bf_hi(ug.z),
                spark_bf_lo(ug.w), spark_bf_hi(ug.w)
            };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[idx][i] *= 1.0f / (1.0f + __expf(-g[i]));
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[idx][i]));
    };

    if (k0 < K) load_chunk(0, k0);
    if (k1 < K) load_chunk(1, k1);

    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float smax[8];
    if (lane == 0) smax[warp] = amax;
    __syncthreads();
    float row_max = (lane < 8) ? smax[lane] : 0.f;
    for (int off = 4; off > 0; off >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));
    row_max = __shfl_sync(0xffffffffu, row_max, 0);

    const float sc = row_max > 0.f ? (row_max * (1.f / 448.f)) : 1.f;
    const float inv = row_max > 0.f ? (448.f / row_max) : 0.f;
    if (tid == 0) scale_out[row] = sc;

    if (k0 < K) {
        uint2 p = make_uint2(
            spark_pack_e4m3_x4(v[0][0] * inv, v[0][1] * inv, v[0][2] * inv, v[0][3] * inv),
            spark_pack_e4m3_x4(v[0][4] * inv, v[0][5] * inv, v[0][6] * inv, v[0][7] * inv));
        *reinterpret_cast<uint2*>(out + k0) = p;
    }
    if (k1 < K) {
        uint2 p = make_uint2(
            spark_pack_e4m3_x4(v[1][0] * inv, v[1][1] * inv, v[1][2] * inv, v[1][3] * inv),
            spark_pack_e4m3_x4(v[1][4] * inv, v[1][5] * inv, v[1][6] * inv, v[1][7] * inv));
        *reinterpret_cast<uint2*>(out + k1) = p;
    }
}

// Exact Inkling-2-Mini Full-Attention Dynamic ShortConv1D (L5, L11, L17, L23):
// w_eff[lag] = static_w[ch, k_size - 1 - lag] + dyn_w[t, (ch / head_dim) * k_size + lag]
// out = (sum_{lag=0..k_size-1} w_eff[lag] * x[t - lag] + x[t]) * (1 / 3)
__global__ void k_short_conv1d_dyn_multi_bf16(
    __nv_bfloat16* __restrict__ states,       // [max_slots, H, k_size]
    const int32_t* __restrict__ slot_ids,     // [B]
    const __nv_bfloat16* __restrict__ weight, // [H, k_size] (tap k_size-1 = lag 0)
    const __nv_bfloat16* __restrict__ dyn_w,  // [B, n_kv_heads * k_size] (lag 0 = current)
    __nv_bfloat16* __restrict__ io,           // [B, H]
    int B, int H, int head_dim, int k_size)
{
    int b = (int)blockIdx.y;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (b >= B || i >= H) return;
    int slot = slot_ids[b];
    if (slot < 0) return;
    __nv_bfloat16* st = states + ((size_t)slot * H + i) * k_size;
    const __nv_bfloat16* w = weight + (size_t)i * k_size;
    int kv_h = i / head_dim;
    int n_dyn = (H / head_dim) * k_size;
    const __nv_bfloat16* dw = dyn_w + (size_t)b * n_dyn + (size_t)kv_h * k_size;

    for (int k = 0; k < k_size - 1; ++k) st[k] = st[k + 1];
    float cur = __bfloat162float(io[(size_t)b * H + i]);
    st[k_size - 1] = __float2bfloat16(cur);
    float acc = 0.0f;
    for (int lag = 0; lag < k_size; ++lag) {
        int tap = k_size - 1 - lag;
        float wl = __bfloat162float(w[tap]) + __bfloat162float(dw[lag]);
        acc += wl * __bfloat162float(st[tap]);
    }
    io[(size_t)b * H + i] = __float2bfloat16((acc + cur) * (1.0f / 3.0f));
}

__global__ void k_short_conv1d_dyn_varlen_bf16(
    __nv_bfloat16* __restrict__ states,       // [max_slots, H, k_size]
    const int32_t* __restrict__ seq_starts,   // [num_seqs + 1]
    const int32_t* __restrict__ slot_ids,     // [num_seqs]
    const __nv_bfloat16* __restrict__ weight, // [H, k_size] (tap k_size-1 = lag 0)
    const __nv_bfloat16* __restrict__ dyn_w,  // [T_total, n_kv_heads * k_size]
    const __nv_bfloat16* __restrict__ x,      // [T_total, H]
    __nv_bfloat16* __restrict__ out,          // [T_total, H] (may alias x)
    int num_seqs, int H, int head_dim, int k_size)
{
    int s = (int)blockIdx.y;
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (s >= num_seqs || i >= H) return;
    int slot = slot_ids[s];
    if (slot < 0) return;
    int t_beg = seq_starts[s];
    int t_end = seq_starts[s + 1];
    if (t_beg >= t_end) return;

    __nv_bfloat16* st = states + ((size_t)slot * H + i) * k_size;
    const __nv_bfloat16* w = weight + (size_t)i * k_size;
    int kv_h = i / head_dim;
    int n_dyn = (H / head_dim) * k_size;
    constexpr float kInv3 = 1.0f / 3.0f;

    if (k_size == 4) {
        float s0 = __bfloat162float(st[0]), s1 = __bfloat162float(st[1]);
        float s2 = __bfloat162float(st[2]), s3 = __bfloat162float(st[3]);
        // w[3]=lag0, w[2]=lag1, w[1]=lag2, w[0]=lag3
        float ws0 = __bfloat162float(w[3]), ws1 = __bfloat162float(w[2]);
        float ws2 = __bfloat162float(w[1]), ws3 = __bfloat162float(w[0]);
        for (int t = t_beg; t < t_end; ++t) {
            float cur = __bfloat162float(x[(size_t)t * H + i]);
            s0 = s1; s1 = s2; s2 = s3; s3 = cur;
            const __nv_bfloat16* dw = dyn_w + (size_t)t * n_dyn + (size_t)kv_h * 4;
            float w0 = ws0 + __bfloat162float(dw[0]); // lag 0 -> s3
            float w1 = ws1 + __bfloat162float(dw[1]); // lag 1 -> s2
            float w2 = ws2 + __bfloat162float(dw[2]); // lag 2 -> s1
            float w3 = ws3 + __bfloat162float(dw[3]); // lag 3 -> s0
            float acc = w0 * s3 + w1 * s2 + w2 * s1 + w3 * s0;
            out[(size_t)t * H + i] = __float2bfloat16((acc + cur) * kInv3);
        }
        st[0] = __float2bfloat16(s0); st[1] = __float2bfloat16(s1);
        st[2] = __float2bfloat16(s2); st[3] = __float2bfloat16(s3);
    } else {
        for (int t = t_beg; t < t_end; ++t) {
            for (int k = 0; k < k_size - 1; ++k) st[k] = st[k + 1];
            float cur = __bfloat162float(x[(size_t)t * H + i]);
            st[k_size - 1] = __float2bfloat16(cur);
            const __nv_bfloat16* dw = dyn_w + (size_t)t * n_dyn + (size_t)kv_h * k_size;
            float acc = 0.0f;
            for (int lag = 0; lag < k_size; ++lag) {
                int tap = k_size - 1 - lag;
                acc += (__bfloat162float(w[tap]) + __bfloat162float(dw[lag])) * __bfloat162float(st[tap]);
            }
            out[(size_t)t * H + i] = __float2bfloat16((acc + cur) * kInv3);
        }
    }
}

struct Pico12Entry {
    void* dev_blob = nullptr;
    ingine::kernels::pico12::Layout layout{};
    uint8_t* fp8_q = nullptr;
    float* fp8_sc = nullptr;
    int rows = 0;
    int cols = 0;
    bool has_dyn = false;
    ~Pico12Entry() {
        if (dev_blob) cudaFree(dev_blob);
        if (fp8_q) cudaFree(fp8_q);
        if (fp8_sc) cudaFree(fp8_sc);
    }
    ingine::kernels::dense::Matrix matrix() const {
        ingine::kernels::dense::Matrix m{};
        m.w = dev_blob;
        m.rows = rows;
        m.cols = cols;
        m.pico12 = &layout;
        m.pico12_exact = false;
        return m;
    }
};

struct SparkGateLayer {
    __nv_bfloat16* qkv_down = nullptr;   // [3, 64, 4608]
    __nv_bfloat16* qkv_forget = nullptr; // [3, 2304, 64]
    __nv_bfloat16* qkv_gain = nullptr;   // [3, 2304, 64]
    float* qkv_norm_f32 = nullptr;       // [3, 2304]
    const __nv_bfloat16* mlp_down = nullptr;
    const __nv_bfloat16* mlp_forget = nullptr;
    const __nv_bfloat16* mlp_gain = nullptr;
    float* mlp_norm_f32 = nullptr;       // [2304]
    bool ready = false;
    ~SparkGateLayer() {
        if (qkv_down) cudaFree(qkv_down);
        if (qkv_forget) cudaFree(qkv_forget);
        if (qkv_gain) cudaFree(qkv_gain);
        if (qkv_norm_f32) cudaFree(qkv_norm_f32);
        if (mlp_norm_f32) cudaFree(mlp_norm_f32);
    }
};

struct SparkFastState {
    std::vector<std::unique_ptr<Pico12Entry>> qkv_pico;
    std::vector<std::unique_ptr<Pico12Entry>> wo_pico;
    std::vector<std::unique_ptr<SparkGateLayer>> gates;
    __nv_bfloat16* d_xin3 = nullptr;          // [3, 4096, 2304]
    float* d_msg_qkv = nullptr;               // [3, 4096, 2304]
    float* d_h_qkv = nullptr;                 // [3, 16, 2304]
    __nv_bfloat16* d_pf_h_bf16 = nullptr;     // [3, 4096, 2304]
    __nv_bfloat16* d_pf_msg_bf16 = nullptr;
    float2* d_pf_msg_w = nullptr;
    float2* d_pf_pass_msg_w = nullptr; // [48, max_gate_m] for 12 core layers x (q,k,v,mlp)
    const float* h_pass_q_ptrs[48] = {};
    const float** d_pass_q_ptrs = nullptr;
    int pass_q_count = 0;
    bool pass_q_ready = false;
    const void* hoisted_bank0 = nullptr;
    const void* hoisted_bank1 = nullptr;
    int hoisted_M = 0;   // [3, 4096, 2304]
    bool pf_gate_warmed = false;
    int max_gate_m = 16384;
    float* d_proj_f32 = nullptr;              // [64, 8664]
    __nv_bfloat16* d_gated_o = nullptr;       // [64, 3072]
    uint8_t* d_pf_xq = nullptr;               // [3, 4096, 3072]
    float* d_pf_xsc = nullptr;                // [3, 4096]
    __nv_bfloat16* d_pf_proj_bf16 = nullptr;  // [4096, 6552]
    int pf_xq_ready_layer = -1;
    int pf_xq_ready_m = 0;
    const void* last_pf_gate_ptr = nullptr;
    int last_pf_gate_m = 0;
    const void* gate_fused_out_ptr = nullptr;
    int gate_fused_m = 0;
    int32_t* d_segs_shared = nullptr;         // [1, 3] (8600)
    int32_t* d_segs_split = nullptr;          // [3, 3] (8600)
    int32_t* d_segs_full_shared = nullptr;    // [1, 3] (8664)
    int32_t* d_segs_full_split = nullptr;     // [5, 3] (8664)
    int n_q = 3072, n_r = 384, n_gate = 3072, n_sink = 24, n_kv = 1024, n_dyn = 32, R_slide = 8600, R_full = 8664, H = 2304;
    bool ready = false;

    ~SparkFastState() {
        if (d_xin3) cudaFree(d_xin3);
        if (d_pf_h_bf16) cudaFree(d_pf_h_bf16);
        if (d_pf_msg_bf16) cudaFree(d_pf_msg_bf16);
        if (d_msg_qkv) cudaFree(d_msg_qkv);
        if (d_h_qkv) cudaFree(d_h_qkv);
        if (d_proj_f32) cudaFree(d_proj_f32);
        if (d_gated_o) cudaFree(d_gated_o);
        if (d_pf_xq) cudaFree(d_pf_xq);
        if (d_pf_xsc) cudaFree(d_pf_xsc);
        if (d_pf_proj_bf16) cudaFree(d_pf_proj_bf16);
        if (d_segs_shared) cudaFree(d_segs_shared);
        if (d_segs_split) cudaFree(d_segs_split);
        if (d_segs_full_shared) cudaFree(d_segs_full_shared);
        if (d_segs_full_split) cudaFree(d_segs_full_split);
    }
};

static SparkFastState g_fast;

struct BridgeState {
    std::unique_ptr<ingine::model::DFlash2> df;
    std::unique_ptr<ingine::model::BatchDFlash2> bdf;
    int bdf_max_slots = 16;
    int bdf_slot_len[32];
    float bdf_dp_rate = 0.12f;
    int32_t* h_bdf_toks = nullptr;
    float* h_bdf_conf = nullptr;
    int32_t* h_bdf_sup_ids = nullptr;
    float* h_bdf_sup_probs = nullptr;
    uint8_t* head_codes = nullptr;
    uint8_t* head_scales = nullptr;
    float* embed_norm_f32 = nullptr;
    __nv_bfloat16* taps_buf = nullptr;
    int taps_cap = 0;
    int H = 2304;
    int block_size = 8;
    int active_slot = -1;
    int pos_offset = 0;
    // GB10 (48 SMs) calibrated PICO12 + sm_121a MoE + AffQ4 verify step costs (ms) for M=1..16
    std::array<float, 17> cost_ms{
        0.f,
        17.5f, 23.0f, 28.0f, 33.0f, 37.8f, 42.5f, 47.0f, 51.0f,
        54.0f, 56.8f, 59.5f, 62.0f, 64.5f, 67.0f, 69.5f, 72.0f
    };
    float dp_rate = 0.095f;
    int* h_pin_toks = nullptr;
    float* h_pin_conf = nullptr;
    int32_t* h_pin_ids = nullptr;
    float* h_pin_lattice = nullptr;
    int32_t* h_pin_ids1 = nullptr;
    float* h_pin_lattice1 = nullptr;

    ~BridgeState() {
        if (h_pin_toks) cudaFreeHost(h_pin_toks);
        if (h_pin_conf) cudaFreeHost(h_pin_conf);
        if (h_pin_ids) cudaFreeHost(h_pin_ids);
        if (h_pin_lattice) cudaFreeHost(h_pin_lattice);
        if (h_pin_ids1) cudaFreeHost(h_pin_ids1);
        if (h_pin_lattice1) cudaFreeHost(h_pin_lattice1);
        if (h_bdf_toks) cudaFreeHost(h_bdf_toks);
        if (h_bdf_conf) cudaFreeHost(h_bdf_conf);
        if (h_bdf_sup_ids) cudaFreeHost(h_bdf_sup_ids);
        if (h_bdf_sup_probs) cudaFreeHost(h_bdf_sup_probs);
        if (head_codes) cudaFree(head_codes);
        if (head_scales) cudaFree(head_scales);
        if (embed_norm_f32) cudaFree(embed_norm_f32);
        if (taps_buf) cudaFree(taps_buf);
    }
};

static int select_dp_width(const BridgeState& st, const float* conf, int max_draft_k, bool cumulative) {
    int max_m = std::min(st.block_size, max_draft_k + 1);
    if (max_m <= 2) return max_m;
    float surv = 1.0f;
    float expected = 1.0f;
    int best_m = 2;
    float best_score = -1e30f;
    for (int m = 2; m <= max_m; ++m) {
        float c = conf[m - 2];
        if (!std::isfinite(c)) c = 0.0f;
        c = std::clamp(c, 0.0f, 1.0f);
        surv = cumulative ? std::min(surv, c) : (surv * c);
        expected += surv;
        float score = expected - st.dp_rate * st.cost_ms[m];
        if (score > best_score) {
            best_score = score;
            best_m = m;
        }
    }
    return best_m;
}

} // namespace

// =========================================================================
// Spark-only sm_121a Tensor-Core MoE + Bit-Exact PICO12 Dense + DynConv C ABI
// =========================================================================


namespace {
struct SparkBatchMoeWS {
    bool ready = false;
    int max_t = 0;
    int* counts = nullptr;
    int* tiles_n = nullptr;
    int4* tiles = nullptr;
    int* ptok = nullptr;
    int* pdst = nullptr;
    int* cursors = nullptr;
    __nv_bfloat16* act = nullptr;
    __nv_bfloat16* down = nullptr;
    float* acc = nullptr;
    float* sector_acc = nullptr;
    uint8_t* a_codes = nullptr;
    uint8_t* a_scales = nullptr;
    float* a_factors = nullptr;
    int* d_active_t = nullptr;
    unsigned* nvfp4_tile_done = nullptr;
    int* inv_perm = nullptr;
};
SparkBatchMoeWS g_bmoe;

__global__ void k_bmoe_set_active_t(int* dst, int val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

__global__ void k_bmoe_count_experts(const int32_t* __restrict__ idx, int n, int* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int e = idx[i];
        if ((unsigned)e < 128u) atomicAdd(counts + e, 1);
    }
}

__global__ void __launch_bounds__(1024) k_bmoe_route(
    const int32_t* __restrict__ idx, int T, int TR, ingine::kernels::prefill::MoeWork w,
    const int* __restrict__ d_active_t)
{
    __shared__ int cnt[128], offs[128], tile0[128], cursor[128];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    int T_eff = T;
    if (d_active_t) {
        int at = *d_active_t;
        if (at > 0 && at < T) T_eff = at;
    }
    if (tid < 128) { cnt[tid] = 0; cursor[tid] = 0; }
    __syncthreads();
    for (int p = tid; p < T_eff * 8; p += blockDim.x) {
        int e = idx[p];
        if ((unsigned)e < 128u) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();
    if (warp == 0) {
        int c4[4], pairs = 0, tiles = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            c4[i] = cnt[4 * lane + i];
            pairs += c4[i];
            tiles += (c4[i] + TR - 1) / TR;
        }
        int p_incl = pairs, t_incl = tiles;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int p = __shfl_up_sync(0xffffffffu, p_incl, o);
            int tt = __shfl_up_sync(0xffffffffu, t_incl, o);
            if (lane >= o) { p_incl += p; t_incl += tt; }
        }
        int p = p_incl - pairs, tl = t_incl - tiles;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int e = 4 * lane + i;
            offs[e] = p; tile0[e] = tl;
            w.counts[e] = c4[i];
            p += c4[i]; tl += (c4[i] + TR - 1) / TR;
        }
        if (lane == 31) *w.tiles_n = t_incl;
    }
    __syncthreads();
    if (tid < 128) {
        int c = cnt[tid];
        for (int i = 0; i * TR < c; ++i) {
            w.tiles[tile0[tid] + i] = make_int4(tid, offs[tid] + i * TR, min(TR, c - i * TR), 0);
        }
    }
    for (int p = tid; p < T_eff * 8; p += blockDim.x) {
        int e = idx[p];
        if ((unsigned)e < 128u) {
            int pos = offs[e] + atomicAdd(&cursor[e], 1);
            w.pair_token[pos] = p >> 3;
            w.pair_dst[pos] = p;
        }
    }
}

void init_bmoe_ws(int max_t) {
    if (g_bmoe.ready) return;
    namespace pk = ingine::kernels::prefill;
    namespace kb = ingine::kernels::batch;
    const int E = 128, K = 8, H = 2304, I = 1152;
    int max_tiles = std::max(kb::moe_tiles_capacity(max_t), pk::moe_tiles_capacity(max_t)) + 256;
    cudaMalloc(&g_bmoe.counts, (size_t)E * sizeof(int));
    cudaMalloc(&g_bmoe.tiles_n, sizeof(int));
    cudaMalloc(&g_bmoe.tiles, (size_t)max_tiles * sizeof(int4));
    cudaMalloc(&g_bmoe.ptok, (size_t)max_t * K * sizeof(int));
    cudaMalloc(&g_bmoe.pdst, (size_t)max_t * K * sizeof(int));
    cudaMalloc(&g_bmoe.inv_perm, (size_t)max_t * K * sizeof(int));
    cudaMalloc(&g_bmoe.cursors, (size_t)E * sizeof(int));
    cudaMalloc(&g_bmoe.act, (size_t)max_t * K * I * sizeof(__nv_bfloat16));
    const char* det_env = std::getenv("SPARK_PLUG_PREFILL_MOE_DET");
    size_t down_rows = (det_env && *det_env && std::atoi(det_env) != 0) ? (size_t)max_t : (size_t)512;
    cudaMalloc(&g_bmoe.down, down_rows * K * H * sizeof(__nv_bfloat16));
    cudaMalloc(&g_bmoe.acc, (size_t)max_t * H * sizeof(float));
    cudaMemset(g_bmoe.acc, 0, (size_t)max_t * H * sizeof(float));
    cudaMalloc(&g_bmoe.sector_acc, (size_t)64 * H * sizeof(float));
    cudaMemset(g_bmoe.sector_acc, 0, (size_t)64 * H * sizeof(float));
    // Native Blackwell sm_121a block-scaled activation scratch for NVFP4/MXFP8 prefill & batch MoE!
    size_t codes_bytes = std::max((size_t)max_t * H, (size_t)max_t * K * I);
    size_t scales_bytes = std::max((size_t)max_t * (H / 16), (size_t)max_t * K * (I / 16));
    cudaMalloc(&g_bmoe.a_codes, codes_bytes);
    cudaMalloc(&g_bmoe.a_scales, scales_bytes);
    cudaMalloc(&g_bmoe.a_factors, (size_t)max_t * K * sizeof(float));
    cudaMalloc(&g_bmoe.d_active_t, sizeof(int));
    cudaMemset(g_bmoe.d_active_t, 0, sizeof(int));
    cudaMalloc(&g_bmoe.nvfp4_tile_done, (size_t)max_tiles * sizeof(unsigned));
    cudaMemset(g_bmoe.nvfp4_tile_done, 0, (size_t)max_tiles * sizeof(unsigned));
    cudaMemset(g_bmoe.down, 0, down_rows * K * H * sizeof(__nv_bfloat16));
    g_bmoe.max_t = max_t;
    g_bmoe.ready = (cudaGetLastError() == cudaSuccess);
}
} // namespace

extern "C" void spark_plug_moe_set_active_t(int active_t, cudaStream_t stream) {
    if (!g_bmoe.ready || !g_bmoe.d_active_t) return;
    k_bmoe_set_active_t<<<1, 1, 0, stream>>>(g_bmoe.d_active_t, active_t);
}

extern "C" void* spark_plug_bmoe_acc_ptr() {
    return g_bmoe.ready ? (void*)g_bmoe.acc : nullptr;
}


__global__ void k_invert_pair_dst(const int* __restrict__ pair_dst, int* __restrict__ inv_perm, int N) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair < N) {
        inv_perm[pair_dst[pair]] = pair;
    }
}

// Coalesced 16B (uint4 = 8 BF16) gather-combine over pair-ordered down_linear[pair, 2304].
// Accumulates k=0..7 in exact order with __fmul_rn / __fadd_rn -> 0-ULP bit-identical to pk::moe_combine.
__global__ void __launch_bounds__(2304 / 8) k_moe_combine_linear_gather(
    const uint4* __restrict__ down_linear,
    const int* __restrict__ inv_perm,
    const float* __restrict__ wts,
    uint4* __restrict__ out)
{
    const int t = blockIdx.x;
    const int c = threadIdx.x;
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int pair = inv_perm[(size_t)t * 8 + k];
        const float wk = wts[(size_t)t * 8 + k];
        const uint4 d = down_linear[(size_t)pair * (2304 / 8) + c];
        const float p[8] = {
            __fmul_rn(__uint_as_float(d.x << 16), wk),
            __fmul_rn(__uint_as_float(d.x & 0xffff0000u), wk),
            __fmul_rn(__uint_as_float(d.y << 16), wk),
            __fmul_rn(__uint_as_float(d.y & 0xffff0000u), wk),
            __fmul_rn(__uint_as_float(d.z << 16), wk),
            __fmul_rn(__uint_as_float(d.z & 0xffff0000u), wk),
            __fmul_rn(__uint_as_float(d.w << 16), wk),
            __fmul_rn(__uint_as_float(d.w & 0xffff0000u), wk),
        };
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = (k == 0) ? p[i] : __fadd_rn(acc[i], p[i]);
        }
    }
    auto pack2 = [](float lo, float hi) -> uint32_t {
        return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
               (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
    };
    out[(size_t)t * (2304 / 8) + c] = make_uint4(
        pack2(acc[0], acc[1]), pack2(acc[2], acc[3]),
        pack2(acc[4], acc[5]), pack2(acc[6], acc[7]));
}

__global__ void k_sector_f32_to_bf16(float4* __restrict__ acc, uint2* __restrict__ out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const size_t i = (size_t)blockIdx.x * (2304 / 4) + threadIdx.x;
    const float4 v = acc[i];
    acc[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint32_t a, b;
    memcpy(&a, &lo, 4);
    memcpy(&b, &hi, 4);
    out[i] = make_uint2(a, b);
}

extern "C" int spark_plug_moe_batch_bf16(
    const void* x_bf16, int T,
    const int32_t* topk_ids, const float* topk_weights,
    int fmt,
    const void* w13, const void* w13_sc, const float* w13_factor,
    const void* w2, const void* w2_sc, const float* w2_factor,
    void* out_bf16, int inter_size, cudaStream_t stream)
{
    namespace pk = ingine::kernels::prefill;
    namespace kb = ingine::kernels::batch;
    if (!g_bmoe.ready || T < 1 || T > g_bmoe.max_t || inter_size != 1152 || (fmt != 0 && fmt != 1)) return -1;
    pk::MoeExperts me{fmt, w13, w13_sc, w13_factor, w2, w2_sc, w2_factor, inter_size};
    static const int pf_native = [] {
        const char* e = std::getenv("SPARK_PLUG_PREFILL_NATIVE_MMA");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    static const int b_native = [] {
        const char* e = std::getenv("SPARK_PLUG_BATCH_NATIVE_MMA");
        return (e && *e) ? std::atoi(e) : 1;
    }();
    if (T <= 512) {
        static const bool native_ok = kb::native_moe_supported();
        static const int native_rows = [] {
            const char* e = std::getenv("INGINE_BATCH_MOE_NATIVE_ROWS");
            int v = (e && *e) ? std::atoi(e) : 128;
            return (v == 64 || v == 128) ? v : 128;
        }();
        static const int native_min_t = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_NATIVE_MIN_T");
            return (e && *e) ? std::atoi(e) : 8;
        }();
        static const bool sector_down_env = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_DOWN");
            return e && *e && std::atoi(e) != 0;
        }();
        static const bool sector_up_env = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_UP");
            return e && *e && std::atoi(e) != 0;
        }();
        static const bool sector_skip_env = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_SKIP");
            return !(e && *e && std::atoi(e) == 0);
        }();
        static const int sector_max_t = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_MAX_T");
            return (e && *e) ? std::atoi(e) : 64;
        }();
        static const int sector_up_max_t = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_UP_MAX_T");
            return (e && *e) ? std::atoi(e) : sector_max_t;
        }();
        static const int sector_down_max_t = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_DOWN_MAX_T");
            return (e && *e) ? std::atoi(e) : sector_max_t;
        }();
        static const bool sector_fuse_up_quant = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_FUSE_UP_QUANT");
            return !(e && *e && std::atoi(e) == 0);
        }();
        static const bool sector_mxfp8_env = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_MXFP8");
            return e && *e && std::atoi(e) != 0;
        }();
        static const int sector_mxfp8_max_t = [] {
            const char* e = std::getenv("SPARK_PLUG_SECTOR_MXFP8_MAX_T");
            return (e && *e) ? std::atoi(e) : sector_max_t;
        }();
        const bool want_sec_down    = sector_down_env && (me.fmt == 0) && (T <= sector_down_max_t);
        const bool want_sec_up      = sector_up_env   && (me.fmt == 0) && (T <= sector_up_max_t);
        const bool want_sec_mx_down = sector_down_env && sector_mxfp8_env && (me.fmt == 1) && (T <= sector_mxfp8_max_t);
        const bool want_sec_mx_up   = sector_up_env   && sector_mxfp8_env && (me.fmt == 1) && (T <= sector_mxfp8_max_t);
        const bool use_sector       = want_sec_down || want_sec_up || want_sec_mx_down || want_sec_mx_up;
        int tr = use_sector ? 32 : kb::moe_tile_rows(T);
        if ((b_native && native_ok && T >= native_min_t) || (native_ok && use_sector)) {
            pk::MoeWork w{g_bmoe.counts, g_bmoe.tiles_n, g_bmoe.tiles, g_bmoe.ptok, g_bmoe.pdst,
                          g_bmoe.a_codes, g_bmoe.a_scales, g_bmoe.a_factors,
                          g_bmoe.cursors, tr, true};
            static const bool fuse_nv4q = [] {
                const char* e = std::getenv("SPARK_PLUG_BMOE_FUSED_NVFP4_QUANT");
                return e && *e && std::atoi(e) != 0;
            }();
            const bool do_sec_fuse_uq = want_sec_up && want_sec_down && sector_fuse_up_quant && (g_bmoe.nvfp4_tile_done != nullptr);
            const bool do_fuse_nv4q = !want_sec_up && fuse_nv4q && (me.fmt == 0) && (g_bmoe.nvfp4_tile_done != nullptr);
            auto input = kb::native_input_work(me.fmt, T, w, g_bmoe.act);
            if (do_fuse_nv4q || do_sec_fuse_uq) {
                input.a_codes   = g_bmoe.a_codes   + (4u << 20);
                input.a_scales  = g_bmoe.a_scales  + (512u << 10);
                input.a_factors = g_bmoe.a_factors + 4096;
            }
            pk::quantize_moe_rows((const __nv_bfloat16*)x_bf16, T, 2304, me.fmt, input, stream);
            static const bool bmoe_padx = [] {
                const char* e = std::getenv("SPARK_PLUG_MOE_PADX");
                return !(e && *e && std::atoi(e) == 0);
            }();
            const int* d_at = (bmoe_padx && T <= 512) ? g_bmoe.d_active_t : nullptr;
            k_bmoe_route<<<1, 1024, 0, stream>>>(topk_ids, T, tr, w, d_at);
            const int max_sec_tiles = std::min(128 + (T * 8) / 32, T * 8);
            bool sec_up_done = false;
            bool sec_up_prequant_down = false;
            if (want_sec_up) {
                if (do_sec_fuse_uq) {
                    sec_up_done = sector_skip_env
                        ? spark_plug_sector_moe_tr32::launch_sector_up_fused_quant_tr32<true>(
                            input.a_codes, input.a_scales, input.a_factors,
                            me.w13, me.w13_scale, me.w13_factor,
                            w.tiles, w.tiles_n, max_sec_tiles,
                            w.pair_token, g_bmoe.act,
                            g_bmoe.nvfp4_tile_done, w.a_codes, w.a_scales, w.a_factors, stream)
                        : spark_plug_sector_moe_tr32::launch_sector_up_fused_quant_tr32<false>(
                            input.a_codes, input.a_scales, input.a_factors,
                            me.w13, me.w13_scale, me.w13_factor,
                            w.tiles, w.tiles_n, max_sec_tiles,
                            w.pair_token, g_bmoe.act,
                            g_bmoe.nvfp4_tile_done, w.a_codes, w.a_scales, w.a_factors, stream);
                    sec_up_prequant_down = sec_up_done;
                } else {
                    sec_up_done = sector_skip_env
                        ? spark_plug_sector_moe_tr32::launch_sector_gemm_tr32<2304, true, true, false>(
                            input.a_codes, input.a_scales, input.a_factors,
                            me.w13, me.w13_scale, me.w13_factor,
                            w.tiles, w.tiles_n, max_sec_tiles,
                            w.pair_token, nullptr, nullptr, g_bmoe.act, nullptr, stream)
                        : spark_plug_sector_moe_tr32::launch_sector_gemm_tr32<2304, true, false, false>(
                            input.a_codes, input.a_scales, input.a_factors,
                            me.w13, me.w13_scale, me.w13_factor,
                            w.tiles, w.tiles_n, max_sec_tiles,
                            w.pair_token, nullptr, nullptr, g_bmoe.act, nullptr, stream);
                }
                if (sec_up_done && !want_sec_down) pk::quantize_moe_rows(g_bmoe.act, T * 8, me.inter, me.fmt, w, stream);
            } else if (want_sec_mx_up) {
                sec_up_done = spark_plug_sector_mxfp8_tr32::launch_sector_up_fused_quant_tr32<false>(
                    input.a_codes, input.a_scales,
                    me.w13, me.w13_scale,
                    w.tiles, w.tiles_n, max_sec_tiles,
                    w.pair_token, w.a_codes, w.a_scales, stream);
                sec_up_prequant_down = sec_up_done;
            }
            if (!sec_up_done) {
                if (do_fuse_nv4q && !want_sec_down) {
                    kb::native_gate_up_quant(me, T, tr, native_rows, input, w, g_bmoe.act, g_bmoe.nvfp4_tile_done, stream);
                } else {
                    kb::native_gate_up(me, T, tr, native_rows, input, w, g_bmoe.act, stream);
                    if ((me.fmt == 0 && !want_sec_down) || (me.fmt == 1 && want_sec_mx_down)) pk::quantize_moe_rows(g_bmoe.act, T * 8, me.inter, me.fmt, w, stream);
                }
            }
            static const bool fuse_bcomb = [] {
                const char* e = std::getenv("SPARK_PLUG_BMOE_FUSED_COMBINE");
                return !(e && *e && std::atoi(e) == 0);
            }();
            static const int comb_min_t = [] {
                const char* e = std::getenv("SPARK_PLUG_BMOE_COMB_MIN_T");
                return (e && *e) ? std::clamp(std::atoi(e), 1, 65) : 17;
            }();
            static const int comb_max_t = [] {
                const char* e = std::getenv("SPARK_PLUG_BMOE_COMB_MAX_T");
                return (e && *e) ? std::clamp(std::atoi(e), 0, 64) : 64;
            }();
            bool sec_down_done = false;
            if (want_sec_down) {
                if (fuse_bcomb && T >= comb_min_t && T <= comb_max_t && g_bmoe.sector_acc) {
                    if (sec_up_prequant_down) {
                        sec_down_done = sector_skip_env
                            ? spark_plug_sector_moe_tr32::launch_sector_down_prequant_tr32<true, true>(
                                w.a_codes, w.a_scales, w.a_factors,
                                me.w2, me.w2_scale, me.w2_factor,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                w.pair_dst, topk_weights, nullptr, g_bmoe.sector_acc, stream)
                            : spark_plug_sector_moe_tr32::launch_sector_down_prequant_tr32<false, true>(
                                w.a_codes, w.a_scales, w.a_factors,
                                me.w2, me.w2_scale, me.w2_factor,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                w.pair_dst, topk_weights, nullptr, g_bmoe.sector_acc, stream);
                    } else {
                        pk::quantize_moe_rows(g_bmoe.act, T * 8, me.inter, me.fmt, w, stream);
                        sec_down_done = sector_skip_env
                            ? spark_plug_sector_moe_tr32::launch_sector_gemm_tr32<1152, false, true, true>(
                                w.a_codes, w.a_scales, w.a_factors,
                                me.w2, me.w2_scale, me.w2_factor,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                nullptr, w.pair_dst, topk_weights, nullptr, g_bmoe.sector_acc, stream)
                            : spark_plug_sector_moe_tr32::launch_sector_gemm_tr32<1152, false, false, true>(
                                w.a_codes, w.a_scales, w.a_factors,
                                me.w2, me.w2_scale, me.w2_factor,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                nullptr, w.pair_dst, topk_weights, nullptr, g_bmoe.sector_acc, stream);
                    }
                    if (sec_down_done) {
                        spark_plug_sector_moe_tr32::launch_pdl(
                            k_sector_f32_to_bf16, dim3(T), dim3(2304 / 4), stream,
                            reinterpret_cast<float4*>(g_bmoe.sector_acc),
                            reinterpret_cast<uint2*>(out_bf16));
                    }
                } else {
                    if (sec_up_prequant_down) {
                        sec_down_done = sector_skip_env
                            ? spark_plug_sector_moe_tr32::launch_sector_down_prequant_tr32<true, false>(
                                w.a_codes, w.a_scales, w.a_factors,
                                me.w2, me.w2_scale, me.w2_factor,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                w.pair_dst, nullptr, g_bmoe.down, nullptr, stream)
                            : spark_plug_sector_moe_tr32::launch_sector_down_prequant_tr32<false, false>(
                                w.a_codes, w.a_scales, w.a_factors,
                                me.w2, me.w2_scale, me.w2_factor,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                w.pair_dst, nullptr, g_bmoe.down, nullptr, stream);
                    } else {
                        pk::quantize_moe_rows(g_bmoe.act, T * 8, me.inter, me.fmt, w, stream);
                        sec_down_done = sector_skip_env
                            ? spark_plug_sector_moe_tr32::launch_sector_gemm_tr32<1152, false, true, false>(
                                w.a_codes, w.a_scales, w.a_factors,
                                me.w2, me.w2_scale, me.w2_factor,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                nullptr, w.pair_dst, nullptr, g_bmoe.down, nullptr, stream)
                            : spark_plug_sector_moe_tr32::launch_sector_gemm_tr32<1152, false, false, false>(
                                w.a_codes, w.a_scales, w.a_factors,
                                me.w2, me.w2_scale, me.w2_factor,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                nullptr, w.pair_dst, nullptr, g_bmoe.down, nullptr, stream);
                    }
                    if (sec_down_done) pk::moe_combine(g_bmoe.down, topk_weights, T, (__nv_bfloat16*)out_bf16, stream);
                }
                if (!sec_down_done) {
                    pk::quantize_moe_rows(g_bmoe.act, T * 8, me.inter, me.fmt, w, stream);
                }
            } else if (want_sec_mx_down) {
                if (fuse_bcomb && T >= comb_min_t && T <= comb_max_t && g_bmoe.sector_acc) {
                    if (sec_up_prequant_down) {
                        sec_down_done = sector_skip_env
                            ? spark_plug_sector_mxfp8_tr32::launch_sector_down_prequant_tr32<true, true>(
                                w.a_codes, w.a_scales, me.w2, me.w2_scale,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                w.pair_dst, topk_weights, nullptr, g_bmoe.sector_acc, stream)
                            : spark_plug_sector_mxfp8_tr32::launch_sector_down_prequant_tr32<false, true>(
                                w.a_codes, w.a_scales, me.w2, me.w2_scale,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                w.pair_dst, topk_weights, nullptr, g_bmoe.sector_acc, stream);
                    } else {
                        sec_down_done = sector_skip_env
                            ? spark_plug_sector_mxfp8_tr32::launch_sector_gemm_tr32<1152, false, true, true>(
                                w.a_codes, w.a_scales, me.w2, me.w2_scale,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                nullptr, w.pair_dst, topk_weights, nullptr, g_bmoe.sector_acc, stream)
                            : spark_plug_sector_mxfp8_tr32::launch_sector_gemm_tr32<1152, false, false, true>(
                                w.a_codes, w.a_scales, me.w2, me.w2_scale,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                nullptr, w.pair_dst, topk_weights, nullptr, g_bmoe.sector_acc, stream);
                    }
                    if (sec_down_done) {
                        spark_plug_sector_moe_tr32::launch_pdl(
                            k_sector_f32_to_bf16, dim3(T), dim3(2304 / 4), stream,
                            reinterpret_cast<float4*>(g_bmoe.sector_acc),
                            reinterpret_cast<uint2*>(out_bf16));
                    }
                } else {
                    if (sec_up_prequant_down) {
                        sec_down_done = sector_skip_env
                            ? spark_plug_sector_mxfp8_tr32::launch_sector_down_prequant_tr32<true, false>(
                                w.a_codes, w.a_scales, me.w2, me.w2_scale,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                w.pair_dst, nullptr, g_bmoe.down, nullptr, stream)
                            : spark_plug_sector_mxfp8_tr32::launch_sector_down_prequant_tr32<false, false>(
                                w.a_codes, w.a_scales, me.w2, me.w2_scale,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                w.pair_dst, nullptr, g_bmoe.down, nullptr, stream);
                    } else {
                        sec_down_done = sector_skip_env
                            ? spark_plug_sector_mxfp8_tr32::launch_sector_gemm_tr32<1152, false, true, false>(
                                w.a_codes, w.a_scales, me.w2, me.w2_scale,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                nullptr, w.pair_dst, nullptr, g_bmoe.down, nullptr, stream)
                            : spark_plug_sector_mxfp8_tr32::launch_sector_gemm_tr32<1152, false, false, false>(
                                w.a_codes, w.a_scales, me.w2, me.w2_scale,
                                w.tiles, w.tiles_n, max_sec_tiles,
                                nullptr, w.pair_dst, nullptr, g_bmoe.down, nullptr, stream);
                    }
                    if (sec_down_done) pk::moe_combine(g_bmoe.down, topk_weights, T, (__nv_bfloat16*)out_bf16, stream);
                }
            }
            if (!sec_down_done) {
                if (fuse_bcomb && T >= comb_min_t && T <= comb_max_t) {
                    kb::native_down_combine(me, T, tr, native_rows, w, topk_weights, g_bmoe.acc, (__nv_bfloat16*)out_bf16, stream);
                } else {
                    kb::native_down(me, T, tr, native_rows, w, g_bmoe.down, nullptr, stream);
                    pk::moe_combine(g_bmoe.down, topk_weights, T, (__nv_bfloat16*)out_bf16, stream);
                }
            }
        } else {
            pk::MoeWork w{g_bmoe.counts, g_bmoe.tiles_n, g_bmoe.tiles, g_bmoe.ptok, g_bmoe.pdst,
                          nullptr, nullptr, nullptr,
                          g_bmoe.cursors, tr, false};
            static const bool bmoe_padx = [] {
                const char* e = std::getenv("SPARK_PLUG_MOE_PADX");
                return !(e && *e && std::atoi(e) == 0);
            }();
            const int* d_at = (bmoe_padx && T <= 512) ? g_bmoe.d_active_t : nullptr;
            k_bmoe_route<<<1, 1024, 0, stream>>>(topk_ids, T, tr, w, d_at);
            kb::moe_gate_up(me, (const __nv_bfloat16*)x_bf16, T, w, g_bmoe.act, stream);
            kb::moe_down(me, g_bmoe.act, T, w, g_bmoe.down, stream);
            pk::moe_combine(g_bmoe.down, topk_weights, T, (__nv_bfloat16*)out_bf16, stream);
        }
    } else {
        cudaMemsetAsync(g_bmoe.counts, 0, 128 * sizeof(int), stream);
        k_bmoe_count_experts<<<(T * 8 + 255) / 256, 256, 0, stream>>>(topk_ids, T * 8, g_bmoe.counts);
        pk::MoeWork w{g_bmoe.counts, g_bmoe.tiles_n, g_bmoe.tiles, g_bmoe.ptok, g_bmoe.pdst,
                      pf_native ? g_bmoe.a_codes : nullptr,
                      pf_native ? g_bmoe.a_scales : nullptr,
                      pf_native ? g_bmoe.a_factors : nullptr,
                      g_bmoe.cursors, 0, pf_native != 0};
        pk::moe_route(topk_ids, T, w, stream);
        static const bool pf_moe_det = [] {
            const char* e = std::getenv("SPARK_PLUG_PREFILL_MOE_DET");
            return e && *e && std::atoi(e) != 0;
        }();
        static const bool pf_moe_linear = [] {
            const char* e = std::getenv("SPARK_PLUG_PREFILL_MOE_LINEAR");
            return !(e && *e && std::atoi(e) == 0);
        }();
        if (pf_native) {
            const __nv_bfloat16* act_for_down = pk::moe_gate_up_for_down(me, (const __nv_bfloat16*)x_bf16, T, w, g_bmoe.act, stream);
            if (pf_moe_det) {
                if (pf_moe_linear && g_bmoe.inv_perm) {
                    pk::moe_down_linear(me, act_for_down, T, w, g_bmoe.down, stream);
                    k_invert_pair_dst<<<(T * 8 + 255) / 256, 256, 0, stream>>>(w.pair_dst, g_bmoe.inv_perm, T * 8);
                    k_moe_combine_linear_gather<<<T, 2304 / 8, 0, stream>>>(
                        reinterpret_cast<const uint4*>(g_bmoe.down), g_bmoe.inv_perm, topk_weights,
                        reinterpret_cast<uint4*>(out_bf16));
                } else {
                    pk::moe_down(me, act_for_down, T, w, g_bmoe.down, stream);
                    pk::moe_combine(g_bmoe.down, topk_weights, T, (__nv_bfloat16*)out_bf16, stream);
                }
            } else {
                pk::moe_down_combine(me, act_for_down, T, w, topk_weights, g_bmoe.acc, (__nv_bfloat16*)out_bf16, stream);
            }
        } else {
            pk::moe_gate_up(me, (const __nv_bfloat16*)x_bf16, T, w, g_bmoe.act, stream);
            pk::moe_down_combine(me, g_bmoe.act, T, w, topk_weights, g_bmoe.acc, (__nv_bfloat16*)out_bf16, stream);
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_fast_init(int num_layers, int n_q, int n_r, int n_gate, int n_sink, int n_kv, int H, cudaStream_t stream) {
    try {
        g_fast.qkv_pico.clear();
        g_fast.wo_pico.clear();
        g_fast.qkv_pico.resize(num_layers);
        g_fast.wo_pico.resize(num_layers);
        g_fast.gates.clear();
        g_fast.gates.resize(num_layers);
        g_fast.n_q = n_q;
        g_fast.n_r = n_r;
        g_fast.n_gate = n_gate;
        g_fast.n_sink = n_sink;
        g_fast.n_kv = n_kv;
        g_fast.n_dyn = 32; // 8 kv_heads * 4 taps
        g_fast.H = H;
        g_fast.R_slide = n_q + n_r + n_gate + n_sink + 2 * n_kv;
        g_fast.R_full = g_fast.R_slide + 2 * g_fast.n_dyn;

        if (!g_fast.d_xin3) cudaMalloc(&g_fast.d_xin3, (size_t)3 * g_fast.max_gate_m * H * sizeof(__nv_bfloat16));
        if (!g_fast.d_msg_qkv) cudaMalloc(&g_fast.d_msg_qkv, (size_t)3 * g_fast.max_gate_m * H * sizeof(float));
        if (!g_fast.d_pf_h_bf16) cudaMalloc(&g_fast.d_pf_h_bf16, (size_t)3 * g_fast.max_gate_m * H * sizeof(__nv_bfloat16));
        if (!g_fast.d_pf_msg_bf16) cudaMalloc(&g_fast.d_pf_msg_bf16, (size_t)3 * g_fast.max_gate_m * H * sizeof(__nv_bfloat16));
        cudaMalloc(&g_fast.d_pf_msg_w, (size_t)3 * g_fast.max_gate_m * sizeof(float2));
        cudaMalloc(&g_fast.d_pf_pass_msg_w, (size_t)48 * g_fast.max_gate_m * sizeof(float2));
        cudaMalloc(&g_fast.d_pass_q_ptrs, 48 * sizeof(const float*));
        if (!g_fast.d_h_qkv) cudaMalloc(&g_fast.d_h_qkv, (size_t)3 * 16 * H * sizeof(float));
        if (!g_fast.d_proj_f32) cudaMalloc(&g_fast.d_proj_f32, (size_t)64 * g_fast.R_full * sizeof(float));
        if (!g_fast.d_gated_o) cudaMalloc(&g_fast.d_gated_o, (size_t)64 * n_q * sizeof(__nv_bfloat16));
        if (!g_fast.d_pf_xq) cudaMalloc(&g_fast.d_pf_xq, (size_t)3 * g_fast.max_gate_m * (size_t)(n_q > H ? n_q : H));
        if (!g_fast.d_pf_xsc) cudaMalloc(&g_fast.d_pf_xsc, (size_t)3 * g_fast.max_gate_m * sizeof(float));
        if (!g_fast.d_pf_proj_bf16) cudaMalloc(&g_fast.d_pf_proj_bf16, (size_t)g_fast.max_gate_m * (size_t)(n_q + n_r + n_gate + n_sink) * sizeof(__nv_bfloat16));
        if (!g_fast.d_segs_shared) cudaMalloc(&g_fast.d_segs_shared, 3 * sizeof(int32_t));
        if (!g_fast.d_segs_split) cudaMalloc(&g_fast.d_segs_split, 9 * sizeof(int32_t));
        if (!g_fast.d_segs_full_shared) cudaMalloc(&g_fast.d_segs_full_shared, 3 * sizeof(int32_t));
        if (!g_fast.d_segs_full_split) cudaMalloc(&g_fast.d_segs_full_split, 15 * sizeof(int32_t));

        int q_end = n_q + n_r + n_gate + n_sink;
        int32_t seg_sh[3] = {0, g_fast.R_slide, 0};
        int32_t seg_sp[9] = {
            0, q_end, 0,
            q_end, q_end + n_kv, 1,
            q_end + n_kv, g_fast.R_slide, 2
        };
        int32_t seg_fsh[3] = {0, g_fast.R_full, 0};
        int32_t seg_fsp[15] = {
            0, q_end, 0,
            q_end, q_end + n_kv, 1,
            q_end + n_kv, g_fast.R_slide, 2,
            g_fast.R_slide, g_fast.R_slide + g_fast.n_dyn, 1,
            g_fast.R_slide + g_fast.n_dyn, g_fast.R_full, 2
        };
        cudaMemcpyAsync(g_fast.d_segs_shared, seg_sh, sizeof(seg_sh), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(g_fast.d_segs_split, seg_sp, sizeof(seg_sp), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(g_fast.d_segs_full_shared, seg_fsh, sizeof(seg_fsh), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(g_fast.d_segs_full_split, seg_fsp, sizeof(seg_fsp), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        init_bmoe_ws(16384);
    g_fast.ready = true;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_fast_init failed: %s\n", e.what());
        return -1;
    }
}

extern "C" int spark_plug_pico12_pack_layer(
    int layer_idx,
    const void* wq, const void* wr, const void* wgate, const void* wsink,
    const void* wk, const void* wv, const void* wk_dyn, const void* wv_dyn,
    const void* wo,
    cudaStream_t stream)
{
    try {
        if (!g_fast.ready || layer_idx < 0 || layer_idx >= (int)g_fast.qkv_pico.size()) return -1;
        int H = g_fast.H;
        bool has_dyn = (wk_dyn != nullptr && wv_dyn != nullptr);
        int R = has_dyn ? g_fast.R_full : g_fast.R_slide;
        std::vector<uint16_t> h_qkv((size_t)R * H);
        size_t off = 0;
        auto dl = [&](const void* dev, int rows) {
            cudaMemcpyAsync(h_qkv.data() + off * H, dev, (size_t)rows * H * 2, cudaMemcpyDeviceToHost, stream);
            off += rows;
        };
        dl(wq, g_fast.n_q);
        dl(wr, g_fast.n_r);
        dl(wgate, g_fast.n_gate);
        dl(wsink, g_fast.n_sink);
        dl(wk, g_fast.n_kv);
        dl(wv, g_fast.n_kv);
        if (has_dyn) {
            dl(wk_dyn, g_fast.n_dyn);
            dl(wv_dyn, g_fast.n_dyn);
        }

        std::vector<uint16_t> h_wo((size_t)H * g_fast.n_q);
        cudaMemcpyAsync(h_wo.data(), wo, (size_t)H * g_fast.n_q * 2, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        auto p_qkv = ingine::kernels::pico12::pack_pico12_host(h_qkv.data(), R, H);
        auto e_qkv = std::make_unique<Pico12Entry>();
        e_qkv->rows = R;
        e_qkv->cols = H;
        e_qkv->has_dyn = has_dyn;
        e_qkv->layout = p_qkv.layout;
        cudaMalloc(&e_qkv->dev_blob, p_qkv.bytes);
        cudaMemcpyAsync(e_qkv->dev_blob, p_qkv.data.get(), p_qkv.bytes, cudaMemcpyHostToDevice, stream);

        auto p_wo = ingine::kernels::pico12::pack_pico12_host(h_wo.data(), H, g_fast.n_q);
        auto e_wo = std::make_unique<Pico12Entry>();
        e_wo->rows = H;
        e_wo->cols = g_fast.n_q;
        e_wo->layout = p_wo.layout;
        cudaMalloc(&e_wo->dev_blob, p_wo.bytes);
        cudaMemcpyAsync(e_wo->dev_blob, p_wo.data.get(), p_wo.bytes, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);

        // Boot-time per-row FP8 E4M3 pack for prefill dense projections (strictly lossless: pure BF16 decode & KV)
        cudaMalloc(&e_qkv->fp8_q, (size_t)R * H);
        cudaMalloc(&e_qkv->fp8_sc, (size_t)R * sizeof(float));
        {
            namespace pk = ingine::kernels::prefill;
            size_t poff = 0;
            auto qpack = [&](const void* dev, int rows) {
                pk::quantize_fp8_rows((const __nv_bfloat16*)dev, H, rows, H,
                                      e_qkv->fp8_q + poff * H, e_qkv->fp8_sc + poff, stream);
                poff += rows;
            };
            qpack(wq, g_fast.n_q);
            qpack(wr, g_fast.n_r);
            qpack(wgate, g_fast.n_gate);
            qpack(wsink, g_fast.n_sink);
            qpack(wk, g_fast.n_kv);
            qpack(wv, g_fast.n_kv);
            if (has_dyn) {
                qpack(wk_dyn, g_fast.n_dyn);
                qpack(wv_dyn, g_fast.n_dyn);
            }
            cudaMalloc(&e_wo->fp8_q, (size_t)H * g_fast.n_q);
            cudaMalloc(&e_wo->fp8_sc, (size_t)H * sizeof(float));
            pk::quantize_fp8_rows((const __nv_bfloat16*)wo, g_fast.n_q, H, g_fast.n_q,
                                  e_wo->fp8_q, e_wo->fp8_sc, stream);
        }
        cudaStreamSynchronize(stream);

        g_fast.qkv_pico[layer_idx] = std::move(e_qkv);
        g_fast.wo_pico[layer_idx] = std::move(e_wo);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_pico12_pack_layer(%d) failed: %s\n", layer_idx, e.what());
        return -1;
    }
}

static int g_fp8_dense_min_m_batched = 0; // 0 => solo SPARK_PLUG_FP8_DENSE_MIN_M
extern "C" void spark_plug_set_batched_fp8_mode(int batched) {
    static const int batch_min_m = [] {
        const char* e = std::getenv("SPARK_PLUG_BATCH_FP8_DENSE_MIN_M");
        if (e && *e) return std::clamp(std::atoi(e), 9, 65);
        const char* e2 = std::getenv("SPARK_PLUG_FP8_DENSE_MIN_M");
        return (e2 && *e2) ? std::clamp(std::atoi(e2), 9, 65) : 17;
    }();
    g_fp8_dense_min_m_batched = batched ? batch_min_m : 0;
}
static inline int effective_fp8_dense_min_m() {
    if (g_fp8_dense_min_m_batched > 0) return g_fp8_dense_min_m_batched;
    static const int solo_min_m = [] {
        const char* e = std::getenv("SPARK_PLUG_FP8_DENSE_MIN_M");
        return (e && *e) ? std::clamp(std::atoi(e), 9, 65) : 17;
    }();
    return solo_min_m;
}

extern "C" int spark_plug_pico12_qkv_bf16(
    int layer_idx,
    const void* x_q, const void* x_k, const void* x_v,
    int M,
    void* out_q, void* out_r, void* out_gate, float* out_sink_f32,
    void* out_k, void* out_v, void* out_k_dyn, void* out_v_dyn,
    cudaStream_t stream)
{
    static const bool dis_qkv = std::getenv("SPARK_NO_PICO_QKV") && std::atoi(std::getenv("SPARK_NO_PICO_QKV")) != 0;
    if (dis_qkv) return -1;
    static const bool batch_pico = [] {
        const char* e = std::getenv("SPARK_PLUG_BATCH_PICO12");
        return (e && *e && std::atoi(e) != 0);
    }();
    if (!g_fast.ready || M < 1 || layer_idx < 0 || layer_idx >= (int)g_fast.qkv_pico.size()) return -1;
    const auto& entry = g_fast.qkv_pico[layer_idx];
    if (!entry) return -1;
    const bool shared = (x_k == x_q && x_v == x_q);
    const bool full = entry->has_dyn;

    // Fast sm_121a FP8 E4M3 Tensor Core dense projections for M >= fp8_min_m (default 17: M<=16 stays 100% bit-exact PICO12)
    const int fp8_min_m_qkv = effective_fp8_dense_min_m();
    static const bool pf_global_bf16_qkv = [] {
        const char* e = std::getenv("SPARK_PLUG_PF_GLOBAL_BF16_QKV");
        return e && *e && std::atoi(e) != 0;
    }();
    if (pf_global_bf16_qkv && full && M >= 512) return -1;
    // V38: gate fusion is now stateless via explicit gate_opt + PiecewiseGraphKey.gate_fused
    if (M >= fp8_min_m_qkv && M <= g_fast.max_gate_m) {
        static const bool pf_fp8 = [] {
            const char* e = std::getenv("SPARK_PLUG_PREFILL_FP8_DENSE");
            return !e || !*e || std::atoi(e) != 0;
        }();
        const bool direct_ready = (!shared && g_fast.pf_xq_ready_layer == layer_idx && g_fast.pf_xq_ready_m == M);
        g_fast.pf_xq_ready_layer = -1;
        if (!pf_fp8 || !entry->fp8_q || !g_fast.d_pf_xq) return -1;
        namespace pk = ingine::kernels::prefill;
        const int H = g_fast.H;
        const int o_r = g_fast.n_q;
        const int o_gate = o_r + g_fast.n_r;
        const int o_sink = o_gate + g_fast.n_gate;
        const int q_end = o_sink + g_fast.n_sink;
        const uint8_t* xk_q = g_fast.d_pf_xq;
        const float* xk_sc = g_fast.d_pf_xsc;
        const uint8_t* xv_q = g_fast.d_pf_xq;
        const float* xv_sc = g_fast.d_pf_xsc;
        if (direct_ready) {
            xk_q = g_fast.d_pf_xq + (size_t)M * H;
            xk_sc = g_fast.d_pf_xsc + M;
            xv_q = g_fast.d_pf_xq + (size_t)2 * M * H;
            xv_sc = g_fast.d_pf_xsc + 2 * M;
        } else {
            pk::quantize_fp8_rows((const __nv_bfloat16*)x_q, H, M, H, g_fast.d_pf_xq, g_fast.d_pf_xsc, stream);
            if (!shared) {
                xk_q = g_fast.d_pf_xq + (size_t)M * H;
                xk_sc = g_fast.d_pf_xsc + M;
                xv_q = g_fast.d_pf_xq + (size_t)2 * M * H;
                xv_sc = g_fast.d_pf_xsc + 2 * M;
                pk::quantize_fp8_rows((const __nv_bfloat16*)x_k, H, M, H, const_cast<uint8_t*>(xk_q), const_cast<float*>(xk_sc), stream);
                pk::quantize_fp8_rows((const __nv_bfloat16*)x_v, H, M, H, const_cast<uint8_t*>(xv_q), const_cast<float*>(xv_sc), stream);
            }
        }
        static const int fuse_qrgs_max_m = [] {
            const char* e = std::getenv("SPARK_PLUG_FP8_FUSE_QRGS_MAX_M");
            return (e && *e) ? std::atoi(e) : 128;
        }();
        if (M <= fuse_qrgs_max_m && g_fast.d_pf_proj_bf16 != nullptr) {
            // L2-resident fused Q|R|Gate (N=6528) + warp-parallel exact FP32 sink: kills 1-CTA N=24 stall & preserves FP32 sink!
            const int qrg_end = o_sink;
            pk::fp8_dense_gemm(g_fast.d_pf_xq, g_fast.d_pf_xsc, H,
                               entry->fp8_q, entry->fp8_sc, H,
                               g_fast.d_pf_proj_bf16, qrg_end, false, M, qrg_end, H, stream);
            int total_v = M * (qrg_end >> 3);
            k_split_qrg_bf16<<<(total_v + 255) / 256, 256, 0, stream>>>(
                g_fast.d_pf_proj_bf16,
                (__nv_bfloat16*)out_q, (__nv_bfloat16*)out_r, (__nv_bfloat16*)out_gate,
                M, g_fast.n_q, g_fast.n_r, g_fast.n_gate, qrg_end);
            int sink_warps = M * g_fast.n_sink;
            k_fp8_sink_f32<<<(sink_warps + 7) / 8, 256, 0, stream>>>(
                g_fast.d_pf_xq, g_fast.d_pf_xsc,
                (const uint8_t*)entry->fp8_q + (size_t)o_sink * H, entry->fp8_sc + o_sink,
                out_sink_f32, M, g_fast.n_sink, H);
            if (shared) {
                pk::fp8_dense_gemm(xk_q, xk_sc, H,
                                   entry->fp8_q + (size_t)q_end * H, entry->fp8_sc + q_end, H,
                                   g_fast.d_pf_proj_bf16, 2 * g_fast.n_kv, false, M, 2 * g_fast.n_kv, H, stream);
                int kv_v = M * ((2 * g_fast.n_kv) >> 3);
                k_split_kv_bf16<<<(kv_v + 255) / 256, 256, 0, stream>>>(
                    g_fast.d_pf_proj_bf16, (__nv_bfloat16*)out_k, (__nv_bfloat16*)out_v, M, g_fast.n_kv);
            } else {
                pk::fp8_dense_gemm(xk_q, xk_sc, H,
                                   entry->fp8_q + (size_t)q_end * H, entry->fp8_sc + q_end, H,
                                   out_k, g_fast.n_kv, false, M, g_fast.n_kv, H, stream);
                pk::fp8_dense_gemm(xv_q, xv_sc, H,
                                   entry->fp8_q + (size_t)(q_end + g_fast.n_kv) * H, entry->fp8_sc + q_end + g_fast.n_kv, H,
                                   out_v, g_fast.n_kv, false, M, g_fast.n_kv, H, stream);
            }
        } else {
            // Direct FP8 GEMMs into output buffers — eliminates 107 MB/visit k_split_qrgs_bf16 copy!
            pk::fp8_dense_gemm(g_fast.d_pf_xq, g_fast.d_pf_xsc, H,
                               entry->fp8_q, entry->fp8_sc, H,
                               out_q, g_fast.n_q, false, M, g_fast.n_q, H, stream);
            pk::fp8_dense_gemm(g_fast.d_pf_xq, g_fast.d_pf_xsc, H,
                               entry->fp8_q + (size_t)o_r * H, entry->fp8_sc + o_r, H,
                               out_r, g_fast.n_r, false, M, g_fast.n_r, H, stream);
            pk::fp8_dense_gemm(g_fast.d_pf_xq, g_fast.d_pf_xsc, H,
                               entry->fp8_q + (size_t)o_gate * H, entry->fp8_sc + o_gate, H,
                               out_gate, g_fast.n_gate, false, M, g_fast.n_gate, H, stream);
            pk::fp8_dense_gemm(g_fast.d_pf_xq, g_fast.d_pf_xsc, H,
                               entry->fp8_q + (size_t)o_sink * H, entry->fp8_sc + o_sink, H,
                               out_sink_f32, g_fast.n_sink, true, M, g_fast.n_sink, H, stream);
            pk::fp8_dense_gemm(xk_q, xk_sc, H,
                               entry->fp8_q + (size_t)q_end * H, entry->fp8_sc + q_end, H,
                               out_k, g_fast.n_kv, false, M, g_fast.n_kv, H, stream);
            pk::fp8_dense_gemm(xv_q, xv_sc, H,
                               entry->fp8_q + (size_t)(q_end + g_fast.n_kv) * H, entry->fp8_sc + q_end + g_fast.n_kv, H,
                               out_v, g_fast.n_kv, false, M, g_fast.n_kv, H, stream);
        }
        if (full && out_k_dyn != nullptr && out_v_dyn != nullptr) {
            pk::fp8_dense_gemm(xk_q, xk_sc, H,
                               entry->fp8_q + (size_t)g_fast.R_slide * H, entry->fp8_sc + g_fast.R_slide, H,
                               out_k_dyn, g_fast.n_dyn, false, M, g_fast.n_dyn, H, stream);
            pk::fp8_dense_gemm(xv_q, xv_sc, H,
                               entry->fp8_q + (size_t)(g_fast.R_slide + g_fast.n_dyn) * H, entry->fp8_sc + g_fast.R_slide + g_fast.n_dyn, H,
                               out_v_dyn, g_fast.n_dyn, false, M, g_fast.n_dyn, H, stream);
        }
        return (int)cudaGetLastError();
    }

    static const int pico_max_m = [] {
        const char* e = std::getenv("SPARK_PLUG_PICO12_MAX_M");
        return (e && *e) ? std::clamp(std::atoi(e), 16, 32) : 24;
    }();
    const int max_m = batch_pico ? 64 : pico_max_m;
    if (M > max_m) return -1;
    if (M <= pico_max_m) {
        const __nv_bfloat16* xin = (const __nv_bfloat16*)x_q;
        const int32_t* segs = full ? g_fast.d_segs_full_shared : g_fast.d_segs_shared;
        int nseg = 1;
        if (!shared) {
            const bool already_in_xin3 =
                (x_q == (const void*)g_fast.d_xin3) &&
                (x_k == (const void*)(g_fast.d_xin3 + (size_t)M * g_fast.H)) &&
                (x_v == (const void*)(g_fast.d_xin3 + (size_t)2 * M * g_fast.H));
            if (!already_in_xin3) {
                size_t bytes = (size_t)M * g_fast.H * sizeof(__nv_bfloat16);
                cudaMemcpyAsync(g_fast.d_xin3, x_q, bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(g_fast.d_xin3 + (size_t)M * g_fast.H, x_k, bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(g_fast.d_xin3 + (size_t)2 * M * g_fast.H, x_v, bytes, cudaMemcpyDeviceToDevice, stream);
            }
            xin = g_fast.d_xin3;
            segs = full ? g_fast.d_segs_full_split : g_fast.d_segs_split;
            nseg = full ? 5 : 3;
        }
        ingine::kernels::dense::proj(xin, M, entry->matrix(), segs, nseg, g_fast.d_proj_f32, true, stream, 0);
    } else {
        namespace kb = ingine::kernels::batch;
        if (shared) {
            kb::pico12_gemm((const __nv_bfloat16*)x_q, g_fast.H, entry->dev_blob, entry->layout,
                            0, g_fast.d_proj_f32, entry->rows, true, M, entry->rows, g_fast.H, stream);
        } else {
            const int q_end = g_fast.n_q + g_fast.n_r + g_fast.n_gate + g_fast.n_sink;
            kb::pico12_gemm((const __nv_bfloat16*)x_q, g_fast.H, entry->dev_blob, entry->layout,
                            0, g_fast.d_proj_f32, entry->rows, true, M, q_end, g_fast.H, stream);
            kb::pico12_gemm((const __nv_bfloat16*)x_k, g_fast.H, entry->dev_blob, entry->layout,
                            q_end, g_fast.d_proj_f32 + q_end, entry->rows, true, M, g_fast.n_kv, g_fast.H, stream);
            kb::pico12_gemm((const __nv_bfloat16*)x_v, g_fast.H, entry->dev_blob, entry->layout,
                            q_end + g_fast.n_kv, g_fast.d_proj_f32 + q_end + g_fast.n_kv, entry->rows, true, M, g_fast.n_kv, g_fast.H, stream);
            if (full) {
                kb::pico12_gemm((const __nv_bfloat16*)x_k, g_fast.H, entry->dev_blob, entry->layout,
                                g_fast.R_slide, g_fast.d_proj_f32 + g_fast.R_slide, entry->rows, true, M, g_fast.n_dyn, g_fast.H, stream);
                kb::pico12_gemm((const __nv_bfloat16*)x_v, g_fast.H, entry->dev_blob, entry->layout,
                                g_fast.R_slide + g_fast.n_dyn, g_fast.d_proj_f32 + g_fast.R_slide + g_fast.n_dyn, entry->rows, true, M, g_fast.n_dyn, g_fast.H, stream);
            }
        }
    }
    int total = M * entry->rows;
    k_split_qkv_proj_f32<<<(total + 255) / 256, 256, 0, stream>>>(
        g_fast.d_proj_f32,
        (__nv_bfloat16*)out_q, (__nv_bfloat16*)out_r, (__nv_bfloat16*)out_gate,
        out_sink_f32, (__nv_bfloat16*)out_k, (__nv_bfloat16*)out_v,
        (__nv_bfloat16*)out_k_dyn, (__nv_bfloat16*)out_v_dyn,
        M, g_fast.n_q, g_fast.n_r, g_fast.n_gate, g_fast.n_sink, g_fast.n_kv,
        full ? g_fast.n_dyn : 0, entry->rows
    );
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_pico12_wo_bf16(
    int layer_idx,
    const void* attn_out, const void* gate, void* out_bf16,
    int M, cudaStream_t stream)
{
    static const bool dis_wo = std::getenv("SPARK_NO_PICO_WO") && std::atoi(std::getenv("SPARK_NO_PICO_WO")) != 0;
    if (dis_wo) return -1;
    static const bool batch_pico = [] {
        const char* e = std::getenv("SPARK_PLUG_BATCH_PICO12");
        return (e && *e && std::atoi(e) != 0);
    }();
    if (!g_fast.ready || M < 1 || layer_idx < 0 || layer_idx >= (int)g_fast.wo_pico.size()) return -1;
    const auto& entry = g_fast.wo_pico[layer_idx];
    if (!entry) return -1;

    // Fast sm_121a FP8 E4M3 Tensor Core WO for M >= fp8_min_m (default 17: M<=16 stays 100% bit-exact PICO12)
    const int fp8_min_m_wo = effective_fp8_dense_min_m();
    const void* eff_gate = gate;
    if (M >= fp8_min_m_wo && M <= g_fast.max_gate_m) {
        static const bool pf_fp8 = [] {
            const char* e = std::getenv("SPARK_PLUG_PREFILL_FP8_DENSE");
            return !e || !*e || std::atoi(e) != 0;
        }();
        if (!pf_fp8 || !entry->fp8_q || !g_fast.d_pf_xq) return -1;
        namespace pk = ingine::kernels::prefill;
        k_mul_sigmoid_quant_fp8_rows<<<M, 256, 0, stream>>>(
            (const __nv_bfloat16*)attn_out, (const __nv_bfloat16*)eff_gate,
            g_fast.n_q, g_fast.d_pf_xq, g_fast.d_pf_xsc);
        pk::fp8_dense_gemm(g_fast.d_pf_xq, g_fast.d_pf_xsc, g_fast.n_q,
                           entry->fp8_q, entry->fp8_sc, g_fast.n_q,
                           out_bf16, g_fast.H, false, M, g_fast.H, g_fast.n_q, stream);
        return (int)cudaGetLastError();
    }

    static const int pico_max_m = [] {
        const char* e = std::getenv("SPARK_PLUG_PICO12_MAX_M");
        return (e && *e) ? std::clamp(std::atoi(e), 16, 32) : 24;
    }();
    const int max_m = batch_pico ? 64 : pico_max_m;
    if (M > max_m) return -1;
    const __nv_bfloat16* wo_in = (const __nv_bfloat16*)attn_out;
    if (gate != nullptr) {
        int total = M * g_fast.n_q;
        k_mul_sigmoid_out_bf16<<<(total + 255) / 256, 256, 0, stream>>>(
            (const __nv_bfloat16*)attn_out, (const __nv_bfloat16*)gate, g_fast.d_gated_o, total);
        wo_in = g_fast.d_gated_o;
    }
    if (M <= pico_max_m) {
        ingine::kernels::dense::proj_raw(wo_in, M, entry->matrix(), nullptr, (__nv_bfloat16*)out_bf16, true, stream);
    } else {
        ingine::kernels::batch::pico12_gemm(wo_in, g_fast.n_q, entry->dev_blob, entry->layout,
                                            0, out_bf16, g_fast.H, false, M, g_fast.H, g_fast.n_q, stream);
    }
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_short_conv1d_dyn_multi_bf16(
    void* states, const int32_t* slot_ids, const void* static_w, const void* dyn_w,
    void* io, int B, int H, int head_dim, int k_size, cudaStream_t stream)
{
    if (B <= 0 || H <= 0) return 0;
    k_short_conv1d_dyn_multi_bf16<<<dim3((H + 255) / 256, B), dim3(256), 0, stream>>>(
        (__nv_bfloat16*)states, slot_ids, (const __nv_bfloat16*)static_w,
        (const __nv_bfloat16*)dyn_w, (__nv_bfloat16*)io, B, H, head_dim, k_size);
    return (int)cudaGetLastError();
}


__global__ void k_short_conv1d_dyn_prefill_2d_bf16(
    const __nv_bfloat16* __restrict__ states,
    int slot,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int head_dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t_base = blockIdx.y * 16;
    if (i >= H || t_base >= T) return;
    int kv_h = i / head_dim;
    int n_dyn = (H / head_dim) * 4;
    const __nv_bfloat16* st = states + ((size_t)slot * H + i) * 4;
    const __nv_bfloat16* w = weight + (size_t)i * 4;
    float ws0 = __bfloat162float(w[3]), ws1 = __bfloat162float(w[2]);
    float ws2 = __bfloat162float(w[1]), ws3 = __bfloat162float(w[0]);
    constexpr float kInv3 = 1.0f / 3.0f;

    auto read_x = [&](int t) -> float {
        if (t >= 0) return __bfloat162float(x[(size_t)t * H + i]);
        if (t == -1) return __bfloat162float(st[3]);
        if (t == -2) return __bfloat162float(st[2]);
        return __bfloat162float(st[1]);
    };

    float s0 = read_x(t_base - 3);
    float s1 = read_x(t_base - 2);
    float s2 = read_x(t_base - 1);
    int t_end = (t_base + 16 < T) ? (t_base + 16) : T;
    for (int t = t_base; t < t_end; ++t) {
        float cur = __bfloat162float(x[(size_t)t * H + i]);
        const __nv_bfloat16* dw = dyn_w + (size_t)t * n_dyn + (size_t)kv_h * 4;
        float w0 = ws0 + __bfloat162float(dw[0]);
        float w1 = ws1 + __bfloat162float(dw[1]);
        float w2 = ws2 + __bfloat162float(dw[2]);
        float w3 = ws3 + __bfloat162float(dw[3]);
        float acc = w0 * cur + w1 * s2 + w2 * s1 + w3 * s0;
        out[(size_t)t * H + i] = __float2bfloat16((acc + cur) * kInv3);
        s0 = s1; s1 = s2; s2 = cur;
    }
}

__global__ void k_short_conv1d_dyn_update_state_bf16(
    __nv_bfloat16* __restrict__ states,
    int slot,
    const __nv_bfloat16* __restrict__ x,
    int T, int H)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    __nv_bfloat16* st = states + ((size_t)slot * H + i) * 4;
    __nv_bfloat16 old1 = st[1], old2 = st[2], old3 = st[3];
    auto get = [&](int idx) -> __nv_bfloat16 {
        if (idx >= 0) return x[(size_t)idx * H + i];
        if (idx == -1) return old3;
        if (idx == -2) return old2;
        return old1;
    };
    st[0] = get(T - 4);
    st[1] = get(T - 3);
    st[2] = get(T - 2);
    st[3] = get(T - 1);
}

static __nv_bfloat16* g_dyn_pf_tmp = nullptr;
static size_t g_dyn_pf_tmp_elems = 0;

extern "C" int spark_plug_short_conv1d_dyn_varlen_bf16(
    void* states, const int32_t* seq_starts, const int32_t* slot_ids,
    const void* static_w, const void* dyn_w, const void* x, void* out,
    int num_seqs, int H, int head_dim, int k_size, cudaStream_t stream)
{
    if (num_seqs <= 0 || H <= 0) return 0;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    if (!capturing && num_seqs == 1 && k_size == 4) {
        int32_t h_se[2] = {0, 0};
        int32_t h_sl = -1;
        cudaMemcpyAsync(h_se, seq_starts, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(&h_sl, slot_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        int T = h_se[1] - h_se[0];
        if (T > 32 && h_sl >= 0) {
            const __nv_bfloat16* x_src = (const __nv_bfloat16*)x + (size_t)h_se[0] * H;
            __nv_bfloat16* out_dst = (__nv_bfloat16*)out + (size_t)h_se[0] * H;
            const __nv_bfloat16* x_ro = x_src;
            if (x == out) {
                size_t need = (size_t)T * H;
                if (need > g_dyn_pf_tmp_elems) {
                    if (g_dyn_pf_tmp) cudaFree(g_dyn_pf_tmp);
                    cudaMalloc(&g_dyn_pf_tmp, need * sizeof(__nv_bfloat16));
                    g_dyn_pf_tmp_elems = need;
                }
                cudaMemcpyAsync(g_dyn_pf_tmp, x_src, need * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream);
                x_ro = g_dyn_pf_tmp;
            }
            const __nv_bfloat16* dw_src = (const __nv_bfloat16*)dyn_w + (size_t)h_se[0] * ((H / head_dim) * 4);
            k_short_conv1d_dyn_prefill_2d_bf16<<<dim3((H + 255) / 256, (T + 15) / 16), 256, 0, stream>>>(
                (const __nv_bfloat16*)states, h_sl, (const __nv_bfloat16*)static_w, dw_src, x_ro, out_dst, T, H, head_dim);
            k_short_conv1d_dyn_update_state_bf16<<<(H + 255) / 256, 256, 0, stream>>>(
                (__nv_bfloat16*)states, h_sl, x_ro, T, H);
            return (int)cudaGetLastError();
        }
    }
    k_short_conv1d_dyn_varlen_bf16<<<dim3((H + 255) / 256, num_seqs), dim3(256), 0, stream>>>(
        (__nv_bfloat16*)states, seq_starts, slot_ids,
        (const __nv_bfloat16*)static_w, (const __nv_bfloat16*)dyn_w,
        (const __nv_bfloat16*)x, (__nv_bfloat16*)out, num_seqs, H, head_dim, k_size);
    return (int)cudaGetLastError();
}

extern "C" void* spark_plug_make_nvfp4_factor(const float* amax_dev, float denom, int n_experts, cudaStream_t stream) {
    float* out = nullptr;
    if (cudaMalloc(&out, (size_t)n_experts * sizeof(float)) != cudaSuccess) return nullptr;
    k_scale_f32_div<<<(n_experts + 255) / 256, 256, 0, stream>>>(amax_dev, denom, out, n_experts);
    return out;
}

extern "C" int spark_plug_moe_nvfp4_bf16(
    const void* x_bf16, int M,
    const int32_t* topk_ids, const float* topk_weights,
    const void* w13, const void* w13_sc, const float* w13_factor,
    const void* w2, const void* w2_sc, const float* w2_factor,
    void* inter_bf16, void* out_bf16, int inter_size, cudaStream_t stream)
{
    if (M < 1 || M > 16) return -1;
    static const int bmoe_min_m = [] {
        const char* sd = std::getenv("SPARK_PLUG_SECTOR_DOWN");
        const char* su = std::getenv("SPARK_PLUG_SECTOR_UP");
        const bool sec = (sd && *sd && std::atoi(sd) != 0) || (su && *su && std::atoi(su) != 0);
        if (sec) {
            const char* sm = std::getenv("SPARK_PLUG_SECTOR_MIN_M");
            return (sm && *sm) ? std::atoi(sm) : 1;
        }
        const char* e = std::getenv("SPARK_PLUG_BMOE_MIN_M");
        return (e && *e) ? std::atoi(e) : 9;
    }();
    if (M >= bmoe_min_m && g_bmoe.ready && inter_size == 1152) {
        return spark_plug_moe_batch_bf16(
            x_bf16, M, topk_ids, topk_weights, 0,
            w13, w13_sc, w13_factor, w2, w2_sc, w2_factor,
            out_bf16, inter_size, stream);
    }
    ingine::kernels::moe::moe_up(
        (const __nv_bfloat16*)x_bf16, M, topk_ids, w13, w13_sc, w13_factor,
        ingine::kernels::moe::Format::NVFP4, (__nv_bfloat16*)inter_bf16, true, stream, inter_size);
    ingine::kernels::moe::moe_down_partial(
        (const __nv_bfloat16*)inter_bf16, M, topk_ids, topk_weights, w2, w2_sc, w2_factor,
        ingine::kernels::moe::Format::NVFP4, inter_size, (__nv_bfloat16*)out_bf16, nullptr, nullptr, true, stream, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_moe_mxfp8_bf16(
    const void* x_bf16, int M,
    const int32_t* topk_ids, const float* topk_weights,
    const void* w13, const void* w13_sc,
    const void* w2, const void* w2_sc,
    void* inter_bf16, void* out_bf16, int inter_size, cudaStream_t stream)
{
    if (M < 1 || M > 16) return -1;
    static const bool sector_mx_on = [] {
        const char* smx = std::getenv("SPARK_PLUG_SECTOR_MXFP8");
        if (!(smx && *smx && std::atoi(smx) != 0)) return false;
        const char* sd = std::getenv("SPARK_PLUG_SECTOR_DOWN");
        const char* su = std::getenv("SPARK_PLUG_SECTOR_UP");
        return (sd && *sd && std::atoi(sd) != 0) || (su && *su && std::atoi(su) != 0);
    }();
    static const int sector_min_m = [] {
        const char* smx = std::getenv("SPARK_PLUG_SECTOR_MXFP8_MIN_M");
        if (smx && *smx) return std::atoi(smx);
        const char* sm = std::getenv("SPARK_PLUG_SECTOR_MIN_M");
        return (sm && *sm) ? std::atoi(sm) : 1;
    }();
    static const int sector_mxfp8_max_t = [] {
        const char* e = std::getenv("SPARK_PLUG_SECTOR_MXFP8_MAX_T");
        if (e && *e) return std::atoi(e);
        const char* sm = std::getenv("SPARK_PLUG_SECTOR_MAX_T");
        return (sm && *sm) ? std::atoi(sm) : 64;
    }();
    static const int bmoe_min_m = [] {
        const char* e = std::getenv("SPARK_PLUG_BMOE_MIN_M");
        return (e && *e) ? std::atoi(e) : 9;
    }();
    const bool use_bmoe = (M >= bmoe_min_m) ||
                          (sector_mx_on && M >= sector_min_m && M <= sector_mxfp8_max_t);
    if (use_bmoe && g_bmoe.ready && inter_size == 1152) {
        return spark_plug_moe_batch_bf16(
            x_bf16, M, topk_ids, topk_weights, 1,
            w13, w13_sc, nullptr, w2, w2_sc, nullptr,
            out_bf16, inter_size, stream);
    }
    ingine::kernels::moe::moe_up(
        (const __nv_bfloat16*)x_bf16, M, topk_ids, w13, w13_sc, nullptr,
        ingine::kernels::moe::Format::MXFP8, (__nv_bfloat16*)inter_bf16, true, stream, inter_size);
    ingine::kernels::moe::moe_down_partial(
        (const __nv_bfloat16*)inter_bf16, M, topk_ids, topk_weights, w2, w2_sc, nullptr,
        ingine::kernels::moe::Format::MXFP8, inter_size, (__nv_bfloat16*)out_bf16, nullptr, nullptr, true, stream, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_router_bf16(
    const void* x_bf16, int M,
    const void* router_w_bf16, const float* router_bias_f32,
    int32_t* topk_ids, float* topk_weights,
    cudaStream_t stream)
{
    if (M < 1 || M > 16) return -1;
    ingine::kernels::dense::router(
        (const __nv_bfloat16*)x_bf16, M, router_w_bf16, /*w_fp32=*/false,
        router_bias_f32, topk_ids, topk_weights, false, stream);
    return (int)cudaGetLastError();
}

// =========================================================================
// Native DFlash2 Drafter Bridge C ABI
// =========================================================================

extern "C" void* spark_plug_dflash2_create(
    const char* dflash2_dir,
    const void* lm_head_bf16,
    int vocab, int H,
    const void* embed_bf16,
    const void* embed_norm_bf16,
    cudaStream_t stream)
{
    try {
        auto st = std::make_unique<BridgeState>();
        st->H = H;
        if (const char* r = std::getenv("SPARK_PLUG_DFLASH2_DP_RATE"); r && *r) {
            st->dp_rate = std::strtof(r, nullptr);
        }
        cudaMalloc(&st->embed_norm_f32, (size_t)H * sizeof(float));
        k_bf16_to_f32<<<(H + 255) / 256, 256, 0, stream>>>(
            (const __nv_bfloat16*)embed_norm_bf16, st->embed_norm_f32, H);

        const auto* lm = (const __nv_bfloat16*)lm_head_bf16;
        float outer = ingine::kernels::head::nvfp4_outer_scale(lm, (size_t)vocab * (size_t)H, stream);
        cudaMalloc(&st->head_codes, (size_t)vocab * (size_t)(H / 2));
        cudaMalloc(&st->head_scales, (size_t)vocab * (size_t)(H / 16));
        ingine::kernels::head::nvfp4_pack_rows(lm, vocab, H, outer, st->head_codes, st->head_scales, stream);
        ingine::kernels::head::Nvfp4Matrix head{st->head_codes, st->head_scales, outer, vocab, 0};

        const char* tree_env = std::getenv("SPARK_PLUG_TREE");
        if (!tree_env || std::atoi(tree_env) != 0) {
            setenv("INGINE_DFLASH2_FUSED_SELECTOR", "0", 1);
        }
        const char* nvfp4_env = std::getenv("SPARK_PLUG_DFLASH2_NVFP4");
        const bool use_nvfp4 = (nvfp4_env && *nvfp4_env && std::atoi(nvfp4_env) != 0);
        st->df = std::make_unique<ingine::model::DFlash2>(
            std::filesystem::path(dflash2_dir), stream, /*nvfp4=*/use_nvfp4);
        st->block_size = st->df->block_size();
        st->df->bind_head(head, (const __nv_bfloat16*)embed_bf16, st->embed_norm_f32);
        st->df->warmup();
        for (int i = 0; i < 32; ++i) st->bdf_slot_len[i] = -1;
        if (const char* br = std::getenv("SPARK_PLUG_BATCH_DFLASH2_DP_RATE"); br && *br) {
            st->bdf_dp_rate = std::strtof(br, nullptr);
        }
        const char* no_bdf = std::getenv("SPARK_PLUG_NO_BATCH_DFLASH2");
        if ((st->block_size == 8 || st->block_size == 16) && (!no_bdf || std::atoi(no_bdf) == 0)) {
            try {
                ingine::model::Weights bw{};
                bw.embed.data = const_cast<void*>(embed_bf16);
                bw.embed_norm.data = st->embed_norm_f32;
                bw.unembed_nvfp4 = head;
                const char* bdf_dir = std::getenv("SPARK_PLUG_BATCH_DFLASH2_DIR");
                if (!bdf_dir || !*bdf_dir) bdf_dir = dflash2_dir;
                st->bdf = std::make_unique<ingine::model::BatchDFlash2>(
                    std::filesystem::path(bdf_dir), bw, 16, 16, stream,
                    ingine::model::BatchDFlash2::default_precision(),
                    ingine::model::BatchDFlash2::default_kv_fp8(), &head);
                cudaHostAlloc(&st->h_bdf_toks, 16 * ingine::model::BatchDFlash2::GAMMA * sizeof(int32_t), cudaHostAllocDefault);
                cudaHostAlloc(&st->h_bdf_conf, 16 * ingine::model::BatchDFlash2::GAMMA * sizeof(float), cudaHostAllocDefault);
                cudaHostAlloc(&st->h_bdf_sup_ids, 16 * ingine::model::BatchDFlash2::GAMMA * 16 * sizeof(int32_t), cudaHostAllocDefault);
                cudaHostAlloc(&st->h_bdf_sup_probs, 16 * ingine::model::BatchDFlash2::GAMMA * 16 * sizeof(float), cudaHostAllocDefault);
                std::fprintf(stderr, "[spark-plug] Initialized BatchDFlash2 (16 slots, FP8, dp_rate=%.3f)\n",
                             st->bdf_dp_rate);
            } catch (const std::exception& be) {
                std::fprintf(stderr, "[spark-plug] BatchDFlash2 init skipped: %s\n", be.what());
            }
        }
        cudaStreamSynchronize(stream);
        const char* skip_bdf_env = std::getenv("SPARK_PLUG_SKIP_SOLO_BDF_COMMIT");
        const int skip_bdf = !(skip_bdf_env && *skip_bdf_env && std::atoi(skip_bdf_env) == 0) ? 1 : 0;
        std::fprintf(stderr, "[spark-plug] Loaded native DFlash2 bridge (%s, block_size=%d, solo_prec=%s, dp_rate=%.3f, batch=%d, skip_solo_bdf_commit=%d)\n",
                     dflash2_dir, st->block_size, use_nvfp4 ? "nvfp4" : "fp8", st->dp_rate, st->bdf ? 1 : 0, skip_bdf);
        return st.release();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_dflash2_create failed: %s\n", e.what());
        return nullptr;
    }
}

extern "C" int spark_plug_dflash2_block_size(void* handle) {
    if (!handle) return 0;
    return static_cast<BridgeState*>(handle)->block_size;
}

extern "C" int spark_plug_dflash2_length(void* handle) {
    if (!handle) return -1;
    auto* st = static_cast<BridgeState*>(handle);
    return st->df->length() + st->pos_offset;
}

extern "C" void spark_plug_dflash2_reset(void* handle, int slot_id) {
    if (!handle) return;
    auto* st = static_cast<BridgeState*>(handle);
    st->df->reset();
    st->active_slot = slot_id;
    st->pos_offset = 0;
}

extern "C" void spark_plug_dflash2_ingest_tokens(
    void* handle, int slot_id, const int32_t* tokens, int n, int reset_first)
{
    if (!handle) return;
    auto* st = static_cast<BridgeState*>(handle);
    if (st->bdf && slot_id >= 0 && slot_id < st->bdf_max_slots) {
        if (reset_first) st->bdf->reset_slot_vocab(slot_id);
        if (tokens && n > 0) st->bdf->ingest_tokens(slot_id, tokens, n);
    }
    if (st->df && (slot_id == st->active_slot || st->active_slot < 0)) {
        if (reset_first) st->df->reset_vocab();
        if (tokens && n > 0) st->df->ingest_tokens(tokens, n);
    }
}

extern "C" int spark_plug_dflash2_active_slot(void* handle) {
    if (!handle) return -1;
    return static_cast<BridgeState*>(handle)->active_slot;
}

__global__ void k_interleave_8taps(
    const __nv_bfloat16* a0, const __nv_bfloat16* a1, const __nv_bfloat16* a2, const __nv_bfloat16* a3,
    const __nv_bfloat16* a4, const __nv_bfloat16* a5, const __nv_bfloat16* a6, const __nv_bfloat16* a7,
    __nv_bfloat16* dst, int n, int H)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * H) return;
    int row = idx / H;
    int col = idx % H;
    size_t base = (size_t)row * (size_t)(8 * H) + col;
    dst[base + 0 * H] = a0[idx];
    dst[base + 1 * H] = a1[idx];
    dst[base + 2 * H] = a2[idx];
    dst[base + 3 * H] = a3[idx];
    dst[base + 4 * H] = a4[idx];
    dst[base + 5 * H] = a5[idx];
    dst[base + 6 * H] = a6[idx];
    dst[base + 7 * H] = a7[idx];
}

extern "C" int spark_plug_dflash2_is_8tap(void* handle) {
    static const int dump8 = [] {
        const char* e = std::getenv("SPARK_PLUG_DUMP_TAPS_8");
        return (e && std::atoi(e) != 0) ? 1 : 0;
    }();
    if (dump8) return 1;
    if (!handle) return 0;
    return static_cast<BridgeState*>(handle)->df->has_dflare8() ? 1 : 0;
}

extern "C" int spark_plug_dflash2_commit_aux8(
    void* handle,
    int slot_id,
    const void* a0, const void* a1, const void* a2, const void* a3,
    const void* a4, const void* a5, const void* a6, const void* a7,
    int n, int start, int decode, cudaStream_t stream)
{
    if (!handle || n <= 0) return 0;
    auto* st = static_cast<BridgeState*>(handle);
    try {
        if (decode == 0) {
            if (st->active_slot != slot_id || start == 0 || (st->df->length() + st->pos_offset) != start) {
                st->df->reset();
                st->active_slot = slot_id;
                st->pos_offset = start;
            }
        } else {
            if (st->active_slot != slot_id) return -2;
        }
        int adj_start = start - st->pos_offset;
        if (adj_start < 0 || st->df->length() != adj_start) return -2;

        static const char* dump_dir = std::getenv("SPARK_PLUG_DUMP_TAPS_DIR");
        static const int dump8 = [] {
            const char* e = std::getenv("SPARK_PLUG_DUMP_TAPS_8");
            return (e && std::atoi(e) != 0) ? 1 : 0;
        }();
        static int dump8_seq_idx = 0;
        if (dump_dir && *dump_dir && dump8 && decode == 0 && start == 0 && n >= 16) {
            size_t need_el = (size_t)n * (size_t)(8 * st->H);
            __nv_bfloat16* d_tmp8 = nullptr;
            cudaMalloc(&d_tmp8, need_el * sizeof(__nv_bfloat16));
            int total = n * st->H;
            k_interleave_8taps<<<(total + 255) / 256, 256, 0, stream>>>(
                (const __nv_bfloat16*)a0, (const __nv_bfloat16*)a1, (const __nv_bfloat16*)a2, (const __nv_bfloat16*)a3,
                (const __nv_bfloat16*)a4, (const __nv_bfloat16*)a5, (const __nv_bfloat16*)a6, (const __nv_bfloat16*)a7,
                d_tmp8, n, st->H);
            cudaStreamSynchronize(stream);
            size_t bytes = need_el * sizeof(__nv_bfloat16);
            std::vector<uint8_t> hbuf(bytes);
            cudaMemcpy(hbuf.data(), d_tmp8, bytes, cudaMemcpyDeviceToHost);
            cudaFree(d_tmp8);
            char fname[512];
            std::snprintf(fname, sizeof(fname), "%s/taps_%06d.bin", dump_dir, dump8_seq_idx++);
            if (FILE* f = std::fopen(fname, "wb")) {
                int32_t hdr[2] = {n, 8 * st->H};
                std::fwrite(hdr, sizeof(int32_t), 2, f);
                std::fwrite(hbuf.data(), 1, bytes, f);
                std::fclose(f);
            }
        }

        if (st->df->has_dflare8()) {
            const __nv_bfloat16* ptrs[8] = {
                (const __nv_bfloat16*)a0, (const __nv_bfloat16*)a1, (const __nv_bfloat16*)a2, (const __nv_bfloat16*)a3,
                (const __nv_bfloat16*)a4, (const __nv_bfloat16*)a5, (const __nv_bfloat16*)a6, (const __nv_bfloat16*)a7
            };
            static const bool skip_solo_bdf_commit = [] {
                const char* e = std::getenv("SPARK_PLUG_SKIP_SOLO_BDF_COMMIT");
                return !(e && *e && std::atoi(e) == 0);
            }();
            st->df->commit8(ptrs, n, adj_start, decode != 0);
            if (st->bdf && slot_id >= 0 && slot_id < st->bdf_max_slots && !(decode != 0 && skip_solo_bdf_commit)) {
                if (n > st->taps_cap) {
                    if (st->taps_buf) cudaFree(st->taps_buf);
                    st->taps_cap = std::max(n, 2048);
                    cudaMalloc(&st->taps_buf, (size_t)st->taps_cap * (size_t)(4 * st->H) * sizeof(__nv_bfloat16));
                }
                int total = n * st->H;
                k_interleave_4taps<<<(total + 255) / 256, 256, 0, stream>>>(
                    (const __nv_bfloat16*)a0, (const __nv_bfloat16*)a3, (const __nv_bfloat16*)a6, (const __nv_bfloat16*)a7,
                    st->taps_buf, n, st->H);
                if (start == 0) { st->bdf->reset_slot(slot_id); st->bdf_slot_len[slot_id] = 0; }
                int32_t sl = slot_id; int64_t sp = (int64_t)start; int32_t cn = n;
                st->bdf->commit(1, &sl, &sp, &cn, st->taps_buf);
                st->bdf_slot_len[slot_id] = start + n;
            }
            return 0;
        }
        // Fallback for 4-tap checkpoints when SPARK_PLUG_DUMP_TAPS_8=1 was used just for dumping!
        if (n > st->taps_cap) {
            if (st->taps_buf) cudaFree(st->taps_buf);
            st->taps_cap = std::max(n, 2048);
            cudaMalloc(&st->taps_buf, (size_t)st->taps_cap * (size_t)(4 * st->H) * sizeof(__nv_bfloat16));
        }
        int total = n * st->H;
        k_interleave_4taps<<<(total + 255) / 256, 256, 0, stream>>>(
            (const __nv_bfloat16*)a0, (const __nv_bfloat16*)a3, (const __nv_bfloat16*)a6, (const __nv_bfloat16*)a7,
            st->taps_buf, n, st->H);
        if (decode == 0 && n > 2048) {
            int drop = n - 2048;
            st->df->commit(st->taps_buf + (size_t)drop * (size_t)(4 * st->H), 2048, adj_start + drop, false);
        } else {
            st->df->commit(st->taps_buf, n, adj_start, decode != 0);
        }
        static const bool skip_solo_bdf_commit = [] {
            const char* e = std::getenv("SPARK_PLUG_SKIP_SOLO_BDF_COMMIT");
            return !(e && *e && std::atoi(e) == 0);
        }();
        if (st->bdf && slot_id >= 0 && slot_id < st->bdf_max_slots && !(decode != 0 && skip_solo_bdf_commit)) {
            if (start == 0) { st->bdf->reset_slot(slot_id); st->bdf_slot_len[slot_id] = 0; }
            int32_t sl = slot_id; int64_t sp = (int64_t)start; int32_t cn = n;
            st->bdf->commit(1, &sl, &sp, &cn, st->taps_buf);
            st->bdf_slot_len[slot_id] = start + n;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_dflash2_commit_aux8 error: %s\n", e.what());
        return -1;
    }
}

extern "C" int spark_plug_dflash2_commit_aux(
    void* handle,
    int slot_id,
    const void* aux0, const void* aux1, const void* aux2, const void* aux3,
    int n, int start, int decode, cudaStream_t stream)
{
    if (!handle || n <= 0) return 0;
    auto* st = static_cast<BridgeState*>(handle);
    try {
        if (decode == 0) {
            // Prefill (cold start==0 OR APC prefix-hit start>0):
            // RoPE in DFlash2 is purely relative, so resetting at pos_offset=start keeps DFlash2
            // 100% active instead of returning -2 and falling back to 31 tok/s DSpark!
            if (st->active_slot != slot_id || start == 0 || (st->df->length() + st->pos_offset) != start) {
                st->df->reset();
                st->active_slot = slot_id;
                st->pos_offset = start;
            }
        } else {
            if (st->active_slot != slot_id) {
                return -2;
            }
        }
        int adj_start = start - st->pos_offset;
        if (adj_start < 0 || st->df->length() != adj_start) {
            return -2;
        }
        if (n > st->taps_cap) {
            if (st->taps_buf) cudaFree(st->taps_buf);
            st->taps_cap = std::max(n, 2048);
            cudaMalloc(&st->taps_buf, (size_t)st->taps_cap * (size_t)(4 * st->H) * sizeof(__nv_bfloat16));
        }
        int total = n * st->H;
        k_interleave_4taps<<<(total + 255) / 256, 256, 0, stream>>>(
            (const __nv_bfloat16*)aux0, (const __nv_bfloat16*)aux1,
            (const __nv_bfloat16*)aux2, (const __nv_bfloat16*)aux3,
            st->taps_buf, n, st->H);
        static const char* dump_dir = std::getenv("SPARK_PLUG_DUMP_TAPS_DIR");
        static int dump_seq_idx = 0;
        if (dump_dir && *dump_dir && decode == 0 && start == 0 && n >= 16) {
            cudaStreamSynchronize(stream);
            size_t bytes = (size_t)n * (size_t)(4 * st->H) * sizeof(__nv_bfloat16);
            std::vector<uint8_t> hbuf(bytes);
            cudaMemcpy(hbuf.data(), st->taps_buf, bytes, cudaMemcpyDeviceToHost);
            char fname[512];
            std::snprintf(fname, sizeof(fname), "%s/taps_%06d.bin", dump_dir, dump_seq_idx++);
            if (FILE* f = std::fopen(fname, "wb")) {
                int32_t hdr[2] = {n, 4 * st->H};
                std::fwrite(hdr, sizeof(int32_t), 2, f);
                std::fwrite(hbuf.data(), 1, bytes, f);
                std::fclose(f);
            }
        }
        static const bool skip_solo_bdf_commit = [] {
            const char* e = std::getenv("SPARK_PLUG_SKIP_SOLO_BDF_COMMIT");
            return !(e && *e && std::atoi(e) == 0);
        }();
        st->df->commit(st->taps_buf, n, adj_start, decode != 0);
        if (st->bdf && slot_id >= 0 && slot_id < st->bdf_max_slots && !(decode != 0 && skip_solo_bdf_commit)) {
            if (start == 0) {
                st->bdf->reset_slot(slot_id);
                st->bdf_slot_len[slot_id] = 0;
            }
            {
                int32_t sl = slot_id;
                int64_t sp = (int64_t)start;
                int32_t cn = n;
                st->bdf->commit(1, &sl, &sp, &cn, st->taps_buf);
                st->bdf_slot_len[slot_id] = start + n;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_dflash2_commit_aux error: %s\n", e.what());
        return -1;
    }
}

extern "C" int spark_plug_dflash2_propose_dp(
    void* handle,
    int anchor_tok,
    float temperature,
    uint64_t seed,
    int max_draft_k,
    int* out_draft_tokens,
    int* out_draft_len,
    cudaStream_t stream)
{
    if (!handle || !out_draft_tokens || !out_draft_len) return -1;
    auto* st = static_cast<BridgeState*>(handle);
    try {
        st->df->ingest_tokens(&anchor_tok, 1);
        const int* d_toks = st->df->propose(anchor_tok, temperature, seed);
        const float* d_conf = st->df->confidence();
        int prop_n = st->block_size - 1;
        if (!st->h_pin_toks) cudaHostAlloc(&st->h_pin_toks, 16 * sizeof(int), cudaHostAllocDefault);
        if (!st->h_pin_conf) cudaHostAlloc(&st->h_pin_conf, 16 * sizeof(float), cudaHostAllocDefault);
        int* h_toks = st->h_pin_toks;
        float* h_conf = st->h_pin_conf;
        cudaMemcpyAsync(h_toks, d_toks, prop_n * sizeof(int), cudaMemcpyDeviceToHost, stream);
        if (d_conf) {
            cudaMemcpyAsync(h_conf, d_conf, prop_n * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        cudaStreamSynchronize(stream);
        static const float dloop_thresh_env = [] {
            const char* e = std::getenv("SPARK_PLUG_DLOOP_THRESH");
            return (e && *e) ? std::strtof(e, nullptr) : -1.0f;
        }();
        static const int dloop_min_p_env = [] {
            const char* e = std::getenv("SPARK_PLUG_DLOOP_MIN_P");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        static const int dloop_passes_env = [] {
            const char* e = std::getenv("SPARK_PLUG_DLOOP_PASSES");
            return (e && *e) ? std::clamp(std::atoi(e), 1, 4) : -1;
        }();
        static const int dloop_always_env = [] {
            const char* e = std::getenv("SPARK_PLUG_LOOP_ALWAYS");
            return (e && *e) ? std::atoi(e) : 1;
        }();
        static const int fixed_m = [] {
            const char* e = std::getenv("SPARK_PLUG_FIXED_M");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const std::vector<float> evict_ms = [] {
            std::vector<float> v;
            const char* e = std::getenv("SPARK_PLUG_EVICT_MS");
            if (e && *e) {
                const char* p = e;
                while (*p) {
                    char* end = nullptr;
                    float x = std::strtof(p, &end);
                    if (end == p) break;
                    v.push_back(x);
                    p = (*end == ',') ? (end + 1) : end;
                }
            }
            return v;
        }();
        int cap_k = std::min(prop_n, max_draft_k);
        const bool has_loop_ctrl = st->df->has_loop_controller();
        const float dloop_thresh = (dloop_thresh_env >= 0.0f) ? dloop_thresh_env : (has_loop_ctrl ? 0.85f : 0.0f);
        const int dloop_min_p = (dloop_min_p_env >= 0) ? dloop_min_p_env : (has_loop_ctrl ? 0 : 1);
        const int dloop_passes = (dloop_passes_env >= 1) ? dloop_passes_env : (has_loop_ctrl ? 2 : 1);
        const bool run_loop = has_loop_ctrl
            ? (dloop_passes >= 2 && d_conf && cap_k >= 2)
            : (dloop_thresh > 0.0f && dloop_passes >= 2 && d_conf && cap_k >= 2);
        if (run_loop) {
            bool is_cum = st->df->cumulative_confidence();
            int cur_p = 0;
            for (int pass = 2; pass <= dloop_passes && cur_p < cap_k - 1; ++pass) {
                int new_p = cur_p;
                if (dloop_thresh > 0.0f) {
                    float prev = (cur_p > 0 && is_cum) ? h_conf[cur_p - 1] : 1.0f;
                    for (int i = cur_p; i < cap_k - 1; ++i) {
                        float marg = is_cum ? (prev > 1e-6f ? h_conf[i] / prev : 0.0f) : h_conf[i];
                        prev = is_cum ? h_conf[i] : (prev * h_conf[i]);
                        if (marg >= dloop_thresh) new_p = i + 1;
                        else break;
                    }
                }
                const bool allow_cont = has_loop_ctrl && (dloop_always_env != 0);
                if (!allow_cont && (new_p <= cur_p || new_p < dloop_min_p)) break;
                cur_p = new_p;
                const int loop_r = std::min(pass - 1, 2);
                const int* d_toks2 = st->df->propose_dloop(anchor_tok, h_toks, cur_p, temperature, seed, loop_r);
                const float* d_conf2 = st->df->confidence();
                int h_toks2[16];
                float h_conf2[16];
                cudaMemcpyAsync(h_toks2, d_toks2, prop_n * sizeof(int), cudaMemcpyDeviceToHost, stream);
                if (d_conf2) cudaMemcpyAsync(h_conf2, d_conf2, prop_n * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
                float base_cum = (is_cum && cur_p > 0) ? h_conf[cur_p - 1] : 1.0f;
                float denom_cum = (is_cum && cur_p > 0) ? std::max(1e-6f, h_conf2[cur_p - 1]) : 1.0f;
                for (int i = cur_p; i < prop_n; ++i) {
                    h_toks[i] = h_toks2[i];
                    if (d_conf2) {
                        h_conf[i] = is_cum ? (base_cum * (h_conf2[i] / denom_cum)) : h_conf2[i];
                    }
                }
            }
        }
        int use_k = cap_k;
        if (fixed_m >= 2) {
            use_k = std::clamp(fixed_m - 1, 1, cap_k);
        } else if (!evict_ms.empty() && d_conf) {
            static const float evict_pow = [] {
                const char* e = std::getenv("SPARK_PLUG_EVICT_CONF_POW");
                return (e && *e) ? std::strtof(e, nullptr) : 1.0f;
            }();
            bool is_cum = st->df->cumulative_confidence();
            float best_tps = -1.0f;
            int best_k = 1;
            float exp_tok = 1.0f;
            float prod = 1.0f;
            for (int k = 1; k <= cap_k; ++k) {
                float c = std::clamp(h_conf[k - 1], 0.0f, 1.0f);
                if (is_cum) prod = (evict_pow != 1.0f) ? std::pow(c, evict_pow) : c;
                else prod *= (evict_pow != 1.0f) ? std::pow(c, evict_pow) : c;
                exp_tok += prod;
                int m = k + 1;
                float ms = (m < (int)evict_ms.size()) ? evict_ms[m] : evict_ms.back();
                float tps = exp_tok / std::max(ms, 1.0f);
                if (tps > best_tps) { best_tps = tps; best_k = k; }
            }
            use_k = best_k;
        } else if (d_conf) {
            int opt_m = select_dp_width(*st, h_conf, cap_k, st->df->cumulative_confidence());
            use_k = std::clamp(opt_m - 1, 1, cap_k);
        }
        for (int i = 0; i < use_k; ++i) out_draft_tokens[i] = h_toks[i];
        *out_draft_len = use_k;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_dflash2_propose_dp error: %s\n", e.what());
        return -1;
    }
}

// =========================================================================
// Spark-only 1-launch fused conv snapshot, restore+replay, and verify meta
// =========================================================================

struct SparkConvTableState {
    void** d_multi = nullptr;   // [eff_layers * 4]
    void** d_single = nullptr;  // [eff_layers * 4]
    void** d_verify = nullptr;  // [eff_layers * 4]
    int eff_layers = 0;
    int kv_dim = 0;
    int h_dim = 0;
    int k_conv = 4;
    bool ready = false;
    ~SparkConvTableState() {
        if (d_multi) cudaFree(d_multi);
        if (d_single) cudaFree(d_single);
        if (d_verify) cudaFree(d_verify);
    }
};

static SparkConvTableState g_conv_tbl;

struct VerifyMeta16 {
    int32_t toks[16];
    int32_t t_len;
    int32_t slot_id;
    int32_t start_pos;
};

__global__ void k_write_verify_meta_16(
    VerifyMeta16 m,
    int32_t* __restrict__ d_toks,
    int32_t* __restrict__ d_tok_slots,
    int32_t* __restrict__ d_tok_pos,
    int32_t* __restrict__ d_seq_starts,
    int32_t* __restrict__ d_kv_lens,
    int32_t* __restrict__ d_seq_slots)
{
    int i = (int)threadIdx.x;
    if (i < m.t_len) {
        d_toks[i] = m.toks[i];
        d_tok_slots[i] = m.slot_id;
        d_tok_pos[i] = m.start_pos + i;
    }
    if (i == 0) {
        d_seq_starts[0] = 0;
        d_seq_starts[1] = m.t_len;
        d_kv_lens[0] = m.start_pos + m.t_len;
        d_seq_slots[0] = m.slot_id;
    }
}

__global__ void k_conv_snapshot_all(
    void* const* __restrict__ multi_ptrs,
    void* const* __restrict__ single_ptrs,
    int slot_id, int kv_dim, int h_dim, int k_conv)
{
    int b = (int)blockIdx.x; // 0 .. eff_layers*4 - 1
    int kind = b & 3;
    int H = (kind < 2) ? kv_dim : h_dim;
    int n_u4 = (H * k_conv) >> 3; // 8 bf16s = 16 bytes = 1 uint4
    const uint4* src = reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(multi_ptrs[b]) + (size_t)slot_id * (size_t)H * (size_t)k_conv
    );
    uint4* dst = reinterpret_cast<uint4*>(single_ptrs[b]);
    for (int i = (int)threadIdx.x; i < n_u4; i += (int)blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void k_conv_restore_replay_all(
    void* const* __restrict__ multi_ptrs,
    void* const* __restrict__ single_ptrs,
    void* const* __restrict__ verify_ptrs,
    int slot_id, int q_len, int kv_dim, int h_dim, int k_conv)
{
    int b = (int)blockIdx.x; // 0 .. eff_layers*4 - 1
    int kind = b & 3;
    int H = (kind < 2) ? kv_dim : h_dim;
    __nv_bfloat16* dst_base = reinterpret_cast<__nv_bfloat16*>(multi_ptrs[b])
        + (size_t)slot_id * (size_t)H * (size_t)k_conv;
    const __nv_bfloat16* snap_base = reinterpret_cast<const __nv_bfloat16*>(single_ptrs[b]);
    const __nv_bfloat16* vx_base   = reinterpret_cast<const __nv_bfloat16*>(verify_ptrs[b]);

    for (int i = (int)threadIdx.x; i < H; i += (int)blockDim.x) {
        __nv_bfloat16* st = dst_base + (size_t)i * k_conv;
        if (q_len >= k_conv) {
            for (int k = 0; k < k_conv; ++k) {
                st[k] = vx_base[(size_t)(q_len - k_conv + k) * H + i];
            }
        } else {
            const __nv_bfloat16* sp = snap_base + (size_t)i * k_conv;
            int keep = k_conv - q_len;
            for (int k = 0; k < keep; ++k) {
                st[k] = sp[k + q_len];
            }
            for (int k = 0; k < q_len; ++k) {
                st[keep + k] = vx_base[(size_t)k * H + i];
            }
        }
    }
}

extern "C" int spark_plug_conv_init_tables(
    int eff_layers, int kv_dim, int h_dim, int k_conv,
    void* const* multi_4x, void* const* single_4x, void* const* verify_4x,
    cudaStream_t stream)
{
    if (eff_layers <= 0) return -1;
    int n = eff_layers * 4;
    if (g_conv_tbl.d_multi) cudaFree(g_conv_tbl.d_multi);
    if (g_conv_tbl.d_single) cudaFree(g_conv_tbl.d_single);
    if (g_conv_tbl.d_verify) cudaFree(g_conv_tbl.d_verify);
    cudaMalloc(&g_conv_tbl.d_multi,  n * sizeof(void*));
    cudaMalloc(&g_conv_tbl.d_single, n * sizeof(void*));
    cudaMalloc(&g_conv_tbl.d_verify, n * sizeof(void*));
    cudaMemcpyAsync(g_conv_tbl.d_multi,  multi_4x,  n * sizeof(void*), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(g_conv_tbl.d_single, single_4x, n * sizeof(void*), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(g_conv_tbl.d_verify, verify_4x, n * sizeof(void*), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    g_conv_tbl.eff_layers = eff_layers;
    g_conv_tbl.kv_dim = kv_dim;
    g_conv_tbl.h_dim = h_dim;
    g_conv_tbl.k_conv = k_conv;
    g_conv_tbl.ready = true;
    return 0;
}

extern "C" int spark_plug_conv_snapshot_all(int slot_id, cudaStream_t stream) {
    if (!g_conv_tbl.ready || slot_id < 0) return -1;
    k_conv_snapshot_all<<<g_conv_tbl.eff_layers * 4, 256, 0, stream>>>(
        g_conv_tbl.d_multi, g_conv_tbl.d_single,
        slot_id, g_conv_tbl.kv_dim, g_conv_tbl.h_dim, g_conv_tbl.k_conv);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_conv_restore_replay_all(int slot_id, int q_len, cudaStream_t stream) {
    if (!g_conv_tbl.ready || slot_id < 0 || q_len <= 0) return -1;
    k_conv_restore_replay_all<<<g_conv_tbl.eff_layers * 4, 256, 0, stream>>>(
        g_conv_tbl.d_multi, g_conv_tbl.d_single, g_conv_tbl.d_verify,
        slot_id, q_len, g_conv_tbl.kv_dim, g_conv_tbl.h_dim, g_conv_tbl.k_conv);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_write_verify_meta_16(
    const int32_t* h_toks, int t_len, int slot_id, int start_pos,
    int32_t* d_toks, int32_t* d_tok_slots, int32_t* d_tok_pos,
    int32_t* d_seq_starts, int32_t* d_kv_lens, int32_t* d_seq_slots,
    cudaStream_t stream)
{
    if (t_len <= 0 || t_len > 16) return -1;
    VerifyMeta16 m{};
    for (int i = 0; i < t_len; ++i) m.toks[i] = h_toks[i];
    m.t_len = t_len;
    m.slot_id = slot_id;
    m.start_pos = start_pos;
    k_write_verify_meta_16<<<1, 32, 0, stream>>>(
        m, d_toks, d_tok_slots, d_tok_pos, d_seq_starts, d_kv_lens, d_seq_slots);
    return (int)cudaGetLastError();
}

// =========================================================================
// Spark-only sm_121a cluster Tensor-Core Loop Controllers (gates.cu)
// =========================================================================

extern "C" int spark_plug_gates_pack_layer(
    int layer_idx,
    const void* q_down, const void* q_forget, const void* q_gain, const void* q_norm_bf16,
    const void* k_down, const void* k_forget, const void* k_gain, const void* k_norm_bf16,
    const void* v_down, const void* v_forget, const void* v_gain, const void* v_norm_bf16,
    const void* mlp_down, const void* mlp_forget, const void* mlp_gain, const void* mlp_norm_bf16,
    cudaStream_t stream)
{
    if (!g_fast.ready || layer_idx < 0 || layer_idx >= (int)g_fast.gates.size()) return -1;
    const int H = g_fast.H;
    const int R = 64;
    auto e = std::make_unique<SparkGateLayer>();
    size_t down_bytes = (size_t)R * (2 * H) * sizeof(__nv_bfloat16);
    size_t fg_bytes   = (size_t)H * R * sizeof(__nv_bfloat16);
    cudaMalloc(&e->qkv_down, 3 * down_bytes);
    cudaMalloc(&e->qkv_forget, 3 * fg_bytes);
    cudaMalloc(&e->qkv_gain, 3 * fg_bytes);
    cudaMalloc(&e->qkv_norm_f32, 3 * H * sizeof(float));
    cudaMalloc(&e->mlp_norm_f32, H * sizeof(float));

    cudaMemcpyAsync((uint8_t*)e->qkv_down + 0 * down_bytes, q_down, down_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync((uint8_t*)e->qkv_down + 1 * down_bytes, k_down, down_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync((uint8_t*)e->qkv_down + 2 * down_bytes, v_down, down_bytes, cudaMemcpyDeviceToDevice, stream);

    cudaMemcpyAsync((uint8_t*)e->qkv_forget + 0 * fg_bytes, q_forget, fg_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync((uint8_t*)e->qkv_forget + 1 * fg_bytes, k_forget, fg_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync((uint8_t*)e->qkv_forget + 2 * fg_bytes, v_forget, fg_bytes, cudaMemcpyDeviceToDevice, stream);

    cudaMemcpyAsync((uint8_t*)e->qkv_gain + 0 * fg_bytes, q_gain, fg_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync((uint8_t*)e->qkv_gain + 1 * fg_bytes, k_gain, fg_bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync((uint8_t*)e->qkv_gain + 2 * fg_bytes, v_gain, fg_bytes, cudaMemcpyDeviceToDevice, stream);

    int blks = (H + 255) / 256;
    k_bf16_to_f32<<<blks, 256, 0, stream>>>((const __nv_bfloat16*)q_norm_bf16, e->qkv_norm_f32 + 0 * H, H);
    k_bf16_to_f32<<<blks, 256, 0, stream>>>((const __nv_bfloat16*)k_norm_bf16, e->qkv_norm_f32 + 1 * H, H);
    k_bf16_to_f32<<<blks, 256, 0, stream>>>((const __nv_bfloat16*)v_norm_bf16, e->qkv_norm_f32 + 2 * H, H);
    k_bf16_to_f32<<<blks, 256, 0, stream>>>((const __nv_bfloat16*)mlp_norm_bf16, e->mlp_norm_f32, H);

    e->mlp_down   = (const __nv_bfloat16*)mlp_down;
    e->mlp_forget = (const __nv_bfloat16*)mlp_forget;
    e->mlp_gain   = (const __nv_bfloat16*)mlp_gain;
    e->ready = true;
    if (!g_fast.pf_gate_warmed && g_fast.d_pf_h_bf16 && g_fast.d_pf_msg_bf16 && g_fast.d_xin3) {
        cudaMemsetAsync(g_fast.d_pf_h_bf16, 0, (size_t)g_fast.H * 2, stream);
        cudaMemsetAsync(g_fast.d_pf_msg_bf16, 0, (size_t)g_fast.H * 2, stream);
        ingine::kernels::prefill::GateRowsBf16 wr{};
        wr.h[0] = g_fast.d_pf_h_bf16;
        wr.msg[0] = g_fast.d_pf_msg_bf16;
        ingine::kernels::prefill::gate_fused_bf16(
            wr, 1, e->mlp_down, e->mlp_forget, e->mlp_gain, e->mlp_norm_f32,
            1, g_fast.d_xin3, nullptr, nullptr, stream);
        g_fast.pf_gate_warmed = true;
    }
    cudaStreamSynchronize(stream);
    g_fast.gates[layer_idx] = std::move(e);
    return 0;
}

extern "C" float* spark_plug_gates_msg_qkv_ptr(int g, int M) {
    if (!g_fast.ready || g < 0 || g >= 3 || M < 1 || M > g_fast.max_gate_m) return nullptr;
    return g_fast.d_msg_qkv + (size_t)g * (size_t)M * (size_t)g_fast.H;
}

extern "C" void* spark_plug_gates_xin3_ptr(int g, int M) {
    if (!g_fast.ready || g < 0 || g >= 3 || M < 1 || M > g_fast.max_gate_m) return nullptr;
    return g_fast.d_xin3 + (size_t)g * (size_t)M * (size_t)g_fast.H;
}


namespace {

__device__ __forceinline__ float spark_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Single-pass register-resident 2-source (bank0, bank1) 3-way Q/K/V message mix -> BF16 directly!
// Reads bank0 and bank1 ONCE per token (5x less DRAM than 3x FP32 + f32_to_bf16).
__global__ void k_spark_msg2_mix_bf16_3way(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    const float* __restrict__ q0_ptr,
    const float* __restrict__ q1_ptr,
    const float* __restrict__ q2_ptr,
    __nv_bfloat16* __restrict__ out3_bf16, // [3, T, H]
    int T, int H, float eps)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5; // 288 / 32 = 9
    const float q_scale = rsqrtf((float)H);
    const size_t t_off = (size_t)t * H;
    const int i8 = tid << 3;

    uint4 b0p = __ldg((const uint4*)(bank0 + t_off + i8));
    uint4 b1p = __ldg((const uint4*)(bank1 + t_off + i8));
    float2 u0 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.x);
    float2 u1 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.y);
    float2 u2 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.z);
    float2 u3 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.w);
    float2 l0 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.x);
    float2 l1 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.y);
    float2 l2 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.z);
    float2 l3 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.w);

    __shared__ float s_sq[2][16];
    __shared__ float s_dot[3][2][16];
    __shared__ float s_w[3][2];

    float sq0 = u0.x*u0.x + u0.y*u0.y + u1.x*u1.x + u1.y*u1.y + u2.x*u2.x + u2.y*u2.y + u3.x*u3.x + u3.y*u3.y;
    float sq1 = l0.x*l0.x + l0.y*l0.y + l1.x*l1.x + l1.y*l1.y + l2.x*l2.x + l2.y*l2.y + l3.x*l3.x + l3.y*l3.y;
    sq0 = spark_warp_sum(sq0);
    sq1 = spark_warp_sum(sq1);
    if (lane == 0) { s_sq[0][wid] = sq0; s_sq[1][wid] = sq1; }

    const float* qs[3] = { q0_ptr, q1_ptr, q2_ptr };
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float4 qa = __ldg((const float4*)(qs[c] + i8));
        float4 qb = __ldg((const float4*)(qs[c] + i8 + 4));
        float d0 = (u0.x*qa.x + u0.y*qa.y + u1.x*qa.z + u1.y*qa.w + u2.x*qb.x + u2.y*qb.y + u3.x*qb.z + u3.y*qb.w) * q_scale;
        float d1 = (l0.x*qa.x + l0.y*qa.y + l1.x*qa.z + l1.y*qa.w + l2.x*qb.x + l2.y*qb.y + l3.x*qb.z + l3.y*qb.w) * q_scale;
        d0 = spark_warp_sum(d0);
        d1 = spark_warp_sum(d1);
        if (lane == 0) { s_dot[c][0][wid] = d0; s_dot[c][1][wid] = d1; }
    }
    __syncthreads();

    if (tid == 0) {
        float tsq0 = 0.f, tsq1 = 0.f;
        for (int w = 0; w < nwarps; ++w) { tsq0 += s_sq[0][w]; tsq1 += s_sq[1][w]; }
        float ir0 = rsqrtf(tsq0 / (float)H + eps);
        float ir1 = rsqrtf(tsq1 / (float)H + eps);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float td0 = 0.f, td1 = 0.f;
            for (int w = 0; w < nwarps; ++w) { td0 += s_dot[c][0][w]; td1 += s_dot[c][1][w]; }
            float lg0 = td0 * ir0, lg1 = td1 * ir1;
            float m = fmaxf(lg0, lg1);
            float e0 = __expf(lg0 - m), e1 = __expf(lg1 - m);
            float inv = 1.f / fmaxf(e0 + e1, 1e-12f);
            s_w[c][0] = e0 * inv * ir0;
            s_w[c][1] = e1 * inv * ir1;
        }
    }
    __syncthreads();

    const size_t plane = (size_t)T * H;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float w0 = s_w[c][0], w1 = s_w[c][1];
        __nv_bfloat162 r0 = __floats2bfloat162_rn(u0.x*w0 + l0.x*w1, u0.y*w0 + l0.y*w1);
        __nv_bfloat162 r1 = __floats2bfloat162_rn(u1.x*w0 + l1.x*w1, u1.y*w0 + l1.y*w1);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(u2.x*w0 + l2.x*w1, u2.y*w0 + l2.y*w1);
        __nv_bfloat162 r3 = __floats2bfloat162_rn(u3.x*w0 + l3.x*w1, u3.y*w0 + l3.y*w1);
        uint4 outv;
        outv.x = *reinterpret_cast<uint32_t*>(&r0);
        outv.y = *reinterpret_cast<uint32_t*>(&r1);
        outv.z = *reinterpret_cast<uint32_t*>(&r2);
        outv.w = *reinterpret_cast<uint32_t*>(&r3);
        *reinterpret_cast<uint4*>(out3_bf16 + (size_t)c * plane + t_off + i8) = outv;
    }
}

// Single-pass register-resident 2-source (bank0, bank1) 1-way MLP message mix -> BF16 directly!
__global__ void k_spark_msg2_mix_bf16_1way(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    const float* __restrict__ q_ptr,
    __nv_bfloat16* __restrict__ out_bf16,
    int T, int H, float eps)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    const float q_scale = rsqrtf((float)H);
    const size_t t_off = (size_t)t * H;
    const int i8 = tid << 3;

    uint4 b0p = __ldg((const uint4*)(bank0 + t_off + i8));
    uint4 b1p = __ldg((const uint4*)(bank1 + t_off + i8));
    float2 u0 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.x);
    float2 u1 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.y);
    float2 u2 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.z);
    float2 u3 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.w);
    float2 l0 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.x);
    float2 l1 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.y);
    float2 l2 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.z);
    float2 l3 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.w);
    float4 qa = __ldg((const float4*)(q_ptr + i8));
    float4 qb = __ldg((const float4*)(q_ptr + i8 + 4));

    __shared__ float s_sq[2][16];
    __shared__ float s_dot[2][16];
    __shared__ float s_w[2];

    float sq0 = spark_warp_sum(u0.x*u0.x + u0.y*u0.y + u1.x*u1.x + u1.y*u1.y + u2.x*u2.x + u2.y*u2.y + u3.x*u3.x + u3.y*u3.y);
    float sq1 = spark_warp_sum(l0.x*l0.x + l0.y*l0.y + l1.x*l1.x + l1.y*l1.y + l2.x*l2.x + l2.y*l2.y + l3.x*l3.x + l3.y*l3.y);
    float d0  = spark_warp_sum((u0.x*qa.x + u0.y*qa.y + u1.x*qa.z + u1.y*qa.w + u2.x*qb.x + u2.y*qb.y + u3.x*qb.z + u3.y*qb.w) * q_scale);
    float d1  = spark_warp_sum((l0.x*qa.x + l0.y*qa.y + l1.x*qa.z + l1.y*qa.w + l2.x*qb.x + l2.y*qb.y + l3.x*qb.z + l3.y*qb.w) * q_scale);
    if (lane == 0) { s_sq[0][wid] = sq0; s_sq[1][wid] = sq1; s_dot[0][wid] = d0; s_dot[1][wid] = d1; }
    __syncthreads();

    if (tid == 0) {
        float tsq0 = 0.f, tsq1 = 0.f, td0 = 0.f, td1 = 0.f;
        for (int w = 0; w < nwarps; ++w) { tsq0 += s_sq[0][w]; tsq1 += s_sq[1][w]; td0 += s_dot[0][w]; td1 += s_dot[1][w]; }
        float ir0 = rsqrtf(tsq0 / (float)H + eps);
        float ir1 = rsqrtf(tsq1 / (float)H + eps);
        float lg0 = td0 * ir0, lg1 = td1 * ir1;
        float m = fmaxf(lg0, lg1);
        float e0 = __expf(lg0 - m), e1 = __expf(lg1 - m);
        float inv = 1.f / fmaxf(e0 + e1, 1e-12f);
        s_w[0] = e0 * inv * ir0;
        s_w[1] = e1 * inv * ir1;
    }
    __syncthreads();

    float w0 = s_w[0], w1 = s_w[1];
    __nv_bfloat162 r0 = __floats2bfloat162_rn(u0.x*w0 + l0.x*w1, u0.y*w0 + l0.y*w1);
    __nv_bfloat162 r1 = __floats2bfloat162_rn(u1.x*w0 + l1.x*w1, u1.y*w0 + l1.y*w1);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(u2.x*w0 + l2.x*w1, u2.y*w0 + l2.y*w1);
    __nv_bfloat162 r3 = __floats2bfloat162_rn(u3.x*w0 + l3.x*w1, u3.y*w0 + l3.y*w1);
    uint4 outv;
    outv.x = *reinterpret_cast<uint32_t*>(&r0);
    outv.y = *reinterpret_cast<uint32_t*>(&r1);
    outv.z = *reinterpret_cast<uint32_t*>(&r2);
    outv.w = *reinterpret_cast<uint32_t*>(&r3);
    *reinterpret_cast<uint4*>(out_bf16 + t_off + i8) = outv;
}

// General AttnRes mix (1-way or 3-way, optional addend) -> BF16 directly!
template <bool HAS_ADDEND, int NWAYS>
__global__ void k_spark_attn_res_mix_bf16(
    const __nv_bfloat16* __restrict__ stack,
    const __nv_bfloat16* __restrict__ last,
    const __nv_bfloat16* __restrict__ addend,
    const float* __restrict__ queries, // [NWAYS, H]
    __nv_bfloat16* __restrict__ out_bf16, // [NWAYS, T, H]
    int n_stack, int T, int H, float eps)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    const int n_src = n_stack + 1;
    const float q_scale = rsqrtf((float)H);
    const size_t t_off = (size_t)t * H;
    const size_t blk_bytes = (size_t)T * H * sizeof(__nv_bfloat16);
    const int i8 = tid << 3;

    __shared__ float s_sq[16][16];
    __shared__ float s_dot[NWAYS][16][16];
    __shared__ float s_prob[NWAYS][16];
    __shared__ uint4 s_blk[8][288];

    float4 qa[NWAYS], qb[NWAYS];
    #pragma unroll
    for (int c = 0; c < NWAYS; ++c) {
        qa[c] = __ldg((const float4*)(queries + (size_t)c * H + i8));
        qb[c] = __ldg((const float4*)(queries + (size_t)c * H + i8 + 4));
        qa[c].x *= q_scale; qa[c].y *= q_scale; qa[c].z *= q_scale; qa[c].w *= q_scale;
        qb[c].x *= q_scale; qb[c].y *= q_scale; qb[c].z *= q_scale; qb[c].w *= q_scale;
    }

    uint4 lp = __ldg((const uint4*)(last + t_off + i8));
    float2 l0 = __bfloat1622float2(*(const __nv_bfloat162*)&lp.x);
    float2 l1 = __bfloat1622float2(*(const __nv_bfloat162*)&lp.y);
    float2 l2 = __bfloat1622float2(*(const __nv_bfloat162*)&lp.z);
    float2 l3 = __bfloat1622float2(*(const __nv_bfloat162*)&lp.w);
    if constexpr (HAS_ADDEND) {
        uint4 ap = __ldg((const uint4*)(addend + t_off + i8));
        float2 a0 = __bfloat1622float2(*(const __nv_bfloat162*)&ap.x);
        float2 a1 = __bfloat1622float2(*(const __nv_bfloat162*)&ap.y);
        float2 a2 = __bfloat1622float2(*(const __nv_bfloat162*)&ap.z);
        float2 a3 = __bfloat1622float2(*(const __nv_bfloat162*)&ap.w);
        l0.x += a0.x; l0.y += a0.y; l1.x += a1.x; l1.y += a1.y;
        l2.x += a2.x; l2.y += a2.y; l3.x += a3.x; l3.y += a3.y;
    }

    const uint8_t* stack_row = (const uint8_t*)(stack + t_off + i8);
    #pragma unroll 1
    for (int s = 0; s < n_stack; ++s) {
        uint4 sp = __ldg((const uint4*)(stack_row + (size_t)s * blk_bytes));
        if (s < 8 && tid < 288) s_blk[s][tid] = sp;
        float2 v0 = __bfloat1622float2(*(const __nv_bfloat162*)&sp.x);
        float2 v1 = __bfloat1622float2(*(const __nv_bfloat162*)&sp.y);
        float2 v2 = __bfloat1622float2(*(const __nv_bfloat162*)&sp.z);
        float2 v3 = __bfloat1622float2(*(const __nv_bfloat162*)&sp.w);
        float sq = spark_warp_sum(v0.x*v0.x + v0.y*v0.y + v1.x*v1.x + v1.y*v1.y + v2.x*v2.x + v2.y*v2.y + v3.x*v3.x + v3.y*v3.y);
        if (lane == 0) s_sq[s][wid] = sq;
        #pragma unroll
        for (int c = 0; c < NWAYS; ++c) {
            float dt = spark_warp_sum(v0.x*qa[c].x + v0.y*qa[c].y + v1.x*qa[c].z + v1.y*qa[c].w
                                    + v2.x*qb[c].x + v2.y*qb[c].y + v3.x*qb[c].z + v3.y*qb[c].w);
            if (lane == 0) s_dot[c][s][wid] = dt;
        }
    }
    {
        float sq = spark_warp_sum(l0.x*l0.x + l0.y*l0.y + l1.x*l1.x + l1.y*l1.y + l2.x*l2.x + l2.y*l2.y + l3.x*l3.x + l3.y*l3.y);
        if (lane == 0) s_sq[n_stack][wid] = sq;
        #pragma unroll
        for (int c = 0; c < NWAYS; ++c) {
            float dt = spark_warp_sum(l0.x*qa[c].x + l0.y*qa[c].y + l1.x*qa[c].z + l1.y*qa[c].w
                                    + l2.x*qb[c].x + l2.y*qb[c].y + l3.x*qb[c].z + l3.y*qb[c].w);
            if (lane == 0) s_dot[c][n_stack][wid] = dt;
        }
    }
    __syncthreads();

    if (wid < NWAYS) {
        const int c = wid;
        float logit = -1e30f;
        float ir = 0.f;
        if (lane < n_src) {
            float tsq = 0.f, tdt = 0.f;
            for (int w = 0; w < nwarps; ++w) { tsq += s_sq[lane][w]; tdt += s_dot[c][lane][w]; }
            ir = rsqrtf(tsq / (float)H + eps);
            logit = tdt * ir;
        }
        float m = logit;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        float ex = (lane < n_src) ? __expf(logit - m) : 0.f;
        float denom = ex;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) denom += __shfl_xor_sync(0xffffffffu, denom, off);
        if (lane < n_src) s_prob[c][lane] = ex * (1.f / fmaxf(denom, 1e-12f)) * ir;
    }
    __syncthreads();

    float a0x[NWAYS], a0y[NWAYS], a1x[NWAYS], a1y[NWAYS], a2x[NWAYS], a2y[NWAYS], a3x[NWAYS], a3y[NWAYS];
    #pragma unroll
    for (int c = 0; c < NWAYS; ++c) {
        float wl = s_prob[c][n_stack];
        a0x[c] = l0.x * wl; a0y[c] = l0.y * wl; a1x[c] = l1.x * wl; a1y[c] = l1.y * wl;
        a2x[c] = l2.x * wl; a2y[c] = l2.y * wl; a3x[c] = l3.x * wl; a3y[c] = l3.y * wl;
    }
    #pragma unroll 1
    for (int s = 0; s < n_stack; ++s) {
        uint4 sp = (s < 8 && tid < 288) ? s_blk[s][tid] : __ldg((const uint4*)(stack_row + (size_t)s * blk_bytes));
        float2 v0 = __bfloat1622float2(*(const __nv_bfloat162*)&sp.x);
        float2 v1 = __bfloat1622float2(*(const __nv_bfloat162*)&sp.y);
        float2 v2 = __bfloat1622float2(*(const __nv_bfloat162*)&sp.z);
        float2 v3 = __bfloat1622float2(*(const __nv_bfloat162*)&sp.w);
        #pragma unroll
        for (int c = 0; c < NWAYS; ++c) {
            float ws = s_prob[c][s];
            a0x[c] += v0.x * ws; a0y[c] += v0.y * ws; a1x[c] += v1.x * ws; a1y[c] += v1.y * ws;
            a2x[c] += v2.x * ws; a2y[c] += v2.y * ws; a3x[c] += v3.x * ws; a3y[c] += v3.y * ws;
        }
    }
    const size_t plane = (size_t)T * H;
    #pragma unroll
    for (int c = 0; c < NWAYS; ++c) {
        __nv_bfloat162 r0 = __floats2bfloat162_rn(a0x[c], a0y[c]);
        __nv_bfloat162 r1 = __floats2bfloat162_rn(a1x[c], a1y[c]);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(a2x[c], a2y[c]);
        __nv_bfloat162 r3 = __floats2bfloat162_rn(a3x[c], a3y[c]);
        uint4 outv;
        outv.x = *reinterpret_cast<uint32_t*>(&r0);
        outv.y = *reinterpret_cast<uint32_t*>(&r1);
        outv.z = *reinterpret_cast<uint32_t*>(&r2);
        outv.w = *reinterpret_cast<uint32_t*>(&r3);
        *reinterpret_cast<uint4*>(out_bf16 + (size_t)c * plane + t_off + i8) = outv;
    }
}

} // namespace


__global__ void k_spark_msg2_weights_3way(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    const float* __restrict__ q0_ptr,
    const float* __restrict__ q1_ptr,
    const float* __restrict__ q2_ptr,
    float2* __restrict__ out_w3, // [3, T]
    int T, int H, float eps)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    const float q_scale = rsqrtf((float)H);
    const size_t t_off = (size_t)t * H;
    const int i8 = tid << 3;

    uint4 b0p = __ldg((const uint4*)(bank0 + t_off + i8));
    uint4 b1p = __ldg((const uint4*)(bank1 + t_off + i8));
    float2 u0 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.x);
    float2 u1 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.y);
    float2 u2 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.z);
    float2 u3 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.w);
    float2 l0 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.x);
    float2 l1 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.y);
    float2 l2 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.z);
    float2 l3 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.w);

    __shared__ float s_sq[2][16];
    __shared__ float s_dot[3][2][16];

    float sq0 = u0.x*u0.x + u0.y*u0.y + u1.x*u1.x + u1.y*u1.y + u2.x*u2.x + u2.y*u2.y + u3.x*u3.x + u3.y*u3.y;
    float sq1 = l0.x*l0.x + l0.y*l0.y + l1.x*l1.x + l1.y*l1.y + l2.x*l2.x + l2.y*l2.y + l3.x*l3.x + l3.y*l3.y;
    sq0 = spark_warp_sum(sq0);
    sq1 = spark_warp_sum(sq1);
    if (lane == 0) { s_sq[0][wid] = sq0; s_sq[1][wid] = sq1; }

    const float* qs[3] = { q0_ptr, q1_ptr, q2_ptr };
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float4 qa = __ldg((const float4*)(qs[c] + i8));
        float4 qb = __ldg((const float4*)(qs[c] + i8 + 4));
        float d0 = (u0.x*qa.x + u0.y*qa.y + u1.x*qa.z + u1.y*qa.w + u2.x*qb.x + u2.y*qb.y + u3.x*qb.z + u3.y*qb.w) * q_scale;
        float d1 = (l0.x*qa.x + l0.y*qa.y + l1.x*qa.z + l1.y*qa.w + l2.x*qb.x + l2.y*qb.y + l3.x*qb.z + l3.y*qb.w) * q_scale;
        d0 = spark_warp_sum(d0);
        d1 = spark_warp_sum(d1);
        if (lane == 0) { s_dot[c][0][wid] = d0; s_dot[c][1][wid] = d1; }
    }
    __syncthreads();

    if (tid == 0) {
        float tsq0 = 0.f, tsq1 = 0.f;
        for (int w = 0; w < nwarps; ++w) { tsq0 += s_sq[0][w]; tsq1 += s_sq[1][w]; }
        float ir0 = rsqrtf(tsq0 / (float)H + eps);
        float ir1 = rsqrtf(tsq1 / (float)H + eps);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float td0 = 0.f, td1 = 0.f;
            for (int w = 0; w < nwarps; ++w) { td0 += s_dot[c][0][w]; td1 += s_dot[c][1][w]; }
            float lg0 = td0 * ir0, lg1 = td1 * ir1;
            float m = fmaxf(lg0, lg1);
            float e0 = __expf(lg0 - m), e1 = __expf(lg1 - m);
            float inv = 1.f / fmaxf(e0 + e1, 1e-12f);
            out_w3[(size_t)c * T + t] = make_float2(e0 * inv * ir0, e1 * inv * ir1);
        }
    }
}

__global__ void k_spark_msg2_weights_1way(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    const float* __restrict__ q_ptr,
    float2* __restrict__ out_w1, // [T]
    int T, int H, float eps)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5;
    const float q_scale = rsqrtf((float)H);
    const size_t t_off = (size_t)t * H;
    const int i8 = tid << 3;

    uint4 b0p = __ldg((const uint4*)(bank0 + t_off + i8));
    uint4 b1p = __ldg((const uint4*)(bank1 + t_off + i8));
    float2 u0 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.x);
    float2 u1 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.y);
    float2 u2 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.z);
    float2 u3 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.w);
    float2 l0 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.x);
    float2 l1 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.y);
    float2 l2 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.z);
    float2 l3 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.w);

    __shared__ float s_sq[2][16];
    __shared__ float s_dot[2][16];

    float sq0 = u0.x*u0.x + u0.y*u0.y + u1.x*u1.x + u1.y*u1.y + u2.x*u2.x + u2.y*u2.y + u3.x*u3.x + u3.y*u3.y;
    float sq1 = l0.x*l0.x + l0.y*l0.y + l1.x*l1.x + l1.y*l1.y + l2.x*l2.x + l2.y*l2.y + l3.x*l3.x + l3.y*l3.y;
    sq0 = spark_warp_sum(sq0);
    sq1 = spark_warp_sum(sq1);
    if (lane == 0) { s_sq[0][wid] = sq0; s_sq[1][wid] = sq1; }

    float4 qa = __ldg((const float4*)(q_ptr + i8));
    float4 qb = __ldg((const float4*)(q_ptr + i8 + 4));
    float d0 = (u0.x*qa.x + u0.y*qa.y + u1.x*qa.z + u1.y*qa.w + u2.x*qb.x + u2.y*qb.y + u3.x*qb.z + u3.y*qb.w) * q_scale;
    float d1 = (l0.x*qa.x + l0.y*qa.y + l1.x*qa.z + l1.y*qa.w + l2.x*qb.x + l2.y*qb.y + l3.x*qb.z + l3.y*qb.w) * q_scale;
    d0 = spark_warp_sum(d0);
    d1 = spark_warp_sum(d1);
    if (lane == 0) { s_dot[0][wid] = d0; s_dot[1][wid] = d1; }
    __syncthreads();

    if (tid == 0) {
        float tsq0 = 0.f, tsq1 = 0.f, td0 = 0.f, td1 = 0.f;
        for (int w = 0; w < nwarps; ++w) { tsq0 += s_sq[0][w]; tsq1 += s_sq[1][w]; td0 += s_dot[0][w]; td1 += s_dot[1][w]; }
        float ir0 = rsqrtf(tsq0 / (float)H + eps);
        float ir1 = rsqrtf(tsq1 / (float)H + eps);
        float lg0 = td0 * ir0, lg1 = td1 * ir1;
        float m = fmaxf(lg0, lg1);
        float e0 = __expf(lg0 - m), e1 = __expf(lg1 - m);
        float inv = 1.f / fmaxf(e0 + e1, 1e-12f);
        out_w1[t] = make_float2(e0 * inv * ir0, e1 * inv * ir1);
    }
}


// Pass-hoisted 48-query msg2 weight kernel: reads bank0+bank1 ONCE for all 12 core layers x 4 queries!
// Replaces 48 separate bank0+bank1 reads (3.62 GB/chunk) with 2 reads (151 MB/chunk) per 8K chunk!
__global__ void k_spark_msg2_weights_all_48(
    const __nv_bfloat16* __restrict__ bank0,
    const __nv_bfloat16* __restrict__ bank1,
    const float* const* __restrict__ q_ptrs, // [48]
    float2* __restrict__ out_w48,            // [48, T]
    int T, int H, float eps)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int nwarps = (int)blockDim.x >> 5; // 9
    const float q_scale = rsqrtf((float)H);
    const size_t t_off = (size_t)t * H;
    const int i8 = tid << 3;

    uint4 b0p = __ldg((const uint4*)(bank0 + t_off + i8));
    uint4 b1p = __ldg((const uint4*)(bank1 + t_off + i8));
    float2 u0 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.x);
    float2 u1 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.y);
    float2 u2 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.z);
    float2 u3 = __bfloat1622float2(*(const __nv_bfloat162*)&b0p.w);
    float2 l0 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.x);
    float2 l1 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.y);
    float2 l2 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.z);
    float2 l3 = __bfloat1622float2(*(const __nv_bfloat162*)&b1p.w);

    __shared__ float s_sq[2][16];
    __shared__ float s_ir[2];
    __shared__ float s_dot[4][2][16];

    float sq0 = u0.x*u0.x + u0.y*u0.y + u1.x*u1.x + u1.y*u1.y + u2.x*u2.x + u2.y*u2.y + u3.x*u3.x + u3.y*u3.y;
    float sq1 = l0.x*l0.x + l0.y*l0.y + l1.x*l1.x + l1.y*l1.y + l2.x*l2.x + l2.y*l2.y + l3.x*l3.x + l3.y*l3.y;
    sq0 = spark_warp_sum(sq0);
    sq1 = spark_warp_sum(sq1);
    if (lane == 0) { s_sq[0][wid] = sq0; s_sq[1][wid] = sq1; }
    __syncthreads();
    if (tid == 0) {
        float tsq0 = 0.f, tsq1 = 0.f;
        for (int w = 0; w < nwarps; ++w) { tsq0 += s_sq[0][w]; tsq1 += s_sq[1][w]; }
        s_ir[0] = rsqrtf(tsq0 / (float)H + eps);
        s_ir[1] = rsqrtf(tsq1 / (float)H + eps);
    }
    __syncthreads();
    const float ir0 = s_ir[0], ir1 = s_ir[1];

    // Process 48 queries in 12 batches of 4 (1 layer per batch)
    for (int base = 0; base < 48; base += 4) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float* qp = q_ptrs[base + c];
            float d0 = 0.f, d1 = 0.f;
            if (qp) {
                float4 qa = __ldg((const float4*)(qp + i8));
                float4 qb = __ldg((const float4*)(qp + i8 + 4));
                d0 = (u0.x*qa.x + u0.y*qa.y + u1.x*qa.z + u1.y*qa.w + u2.x*qb.x + u2.y*qb.y + u3.x*qb.z + u3.y*qb.w) * q_scale;
                d1 = (l0.x*qa.x + l0.y*qa.y + l1.x*qa.z + l1.y*qa.w + l2.x*qb.x + l2.y*qb.y + l3.x*qb.z + l3.y*qb.w) * q_scale;
                d0 = spark_warp_sum(d0);
                d1 = spark_warp_sum(d1);
            }
            if (lane == 0) { s_dot[c][0][wid] = d0; s_dot[c][1][wid] = d1; }
        }
        __syncthreads();
        if (tid < 4) {
            int c = tid;
            if (q_ptrs[base + c]) {
                float td0 = 0.f, td1 = 0.f;
                for (int w = 0; w < nwarps; ++w) { td0 += s_dot[c][0][w]; td1 += s_dot[c][1][w]; }
                float lg0 = td0 * ir0, lg1 = td1 * ir1;
                float m = fmaxf(lg0, lg1);
                float e0 = __expf(lg0 - m), e1 = __expf(lg1 - m);
                float inv = 1.f / fmaxf(e0 + e1, 1e-12f);
                out_w48[(size_t)(base + c) * T + t] = make_float2(e0 * inv * ir0, e1 * inv * ir1);
            }
        }
        __syncthreads();
    }
}

static void spark_upload_pass_q_ptrs() {
    if (g_fast.pass_q_ready || g_fast.pass_q_count != 48) return;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    cudaError_t err = cudaSuccess;
    if (!g_fast.d_pass_q_ptrs) {
        err = cudaMalloc(&g_fast.d_pass_q_ptrs, 48 * sizeof(const float*));
    }
    if (err == cudaSuccess && g_fast.d_pass_q_ptrs) {
        err = cudaMemcpy(g_fast.d_pass_q_ptrs, g_fast.h_pass_q_ptrs,
                         48 * sizeof(const float*), cudaMemcpyHostToDevice);
    }
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (err == cudaSuccess && g_fast.d_pass_q_ptrs) {
        g_fast.pass_q_ready = true;
    }
}

extern "C" int spark_plug_pf_gates_qkv_bf16(
    int layer_idx,
    const void* stack, const void* partial, const float* q0_ptr, int has_kv_norms, int num_blocks,
    const void* bank0, const void* bank1,
    const float* mq_attn, const float* mq_k, const float* mq_v,
    int M, float eps, cudaStream_t stream)
{
    if (!g_fast.ready || M < effective_fp8_dense_min_m() || M > g_fast.max_gate_m || layer_idx < 0 || layer_idx >= (int)g_fast.gates.size()) return -1;
    const auto& e = g_fast.gates[layer_idx];
    if (!e || !e->ready || g_fast.H != 2304 || num_blocks < 0 || num_blocks >= 15) return -1;
    const size_t mh = (size_t)M * (size_t)g_fast.H;
    ingine::kernels::prefill::GateRowsBf16 rows{};
    if (has_kv_norms) {
        k_spark_attn_res_mix_bf16<false, 3><<<M, 288, 0, stream>>>(
            (const __nv_bfloat16*)stack, (const __nv_bfloat16*)partial, nullptr,
            q0_ptr, g_fast.d_pf_h_bf16, num_blocks, M, g_fast.H, eps);
        rows.h[0] = g_fast.d_pf_h_bf16;
        rows.h[1] = g_fast.d_pf_h_bf16 + mh;
        rows.h[2] = g_fast.d_pf_h_bf16 + 2 * mh;
    } else {
        k_spark_attn_res_mix_bf16<false, 1><<<M, 288, 0, stream>>>(
            (const __nv_bfloat16*)stack, (const __nv_bfloat16*)partial, nullptr,
            q0_ptr, g_fast.d_pf_h_bf16, num_blocks, M, g_fast.H, eps);
        rows.h[0] = g_fast.d_pf_h_bf16;
        rows.h[1] = g_fast.d_pf_h_bf16;
        rows.h[2] = g_fast.d_pf_h_bf16;
    }
    static const bool pf_fuse_msg2 = [] {
        const char* e_env = std::getenv("SPARK_PLUG_PF_FUSE_MSG2");
        return !e_env || !*e_env || std::atoi(e_env) != 0;
    }();
    if (pf_fuse_msg2 && g_fast.d_pf_msg_w) {
        const int core_i = layer_idx - 6;
        if (!g_fast.pass_q_ready && core_i >= 0 && core_i < 12) {
            int b = core_i * 4;
            if (mq_attn && !g_fast.h_pass_q_ptrs[b + 0]) { g_fast.h_pass_q_ptrs[b + 0] = mq_attn; g_fast.pass_q_count++; }
            if (mq_k    && !g_fast.h_pass_q_ptrs[b + 1]) { g_fast.h_pass_q_ptrs[b + 1] = mq_k;    g_fast.pass_q_count++; }
            if (mq_v    && !g_fast.h_pass_q_ptrs[b + 2]) { g_fast.h_pass_q_ptrs[b + 2] = mq_v;    g_fast.pass_q_count++; }
            if (g_fast.pass_q_count == 48 && !g_fast.pass_q_ready) {
                spark_upload_pass_q_ptrs();
            }
        }
        static const bool pf_hoist_msg2 = [] {
            const char* e_env = std::getenv("SPARK_PLUG_PF_HOIST_MSG2");
            return !e_env || !*e_env || std::atoi(e_env) != 0;
        }();
        if (pf_hoist_msg2 && g_fast.pass_q_ready && g_fast.d_pf_pass_msg_w && M >= 512 && core_i >= 0 && core_i < 12) {
            if (core_i == 0) {
                k_spark_msg2_weights_all_48<<<M, 288, 0, stream>>>(
                    (const __nv_bfloat16*)bank0, (const __nv_bfloat16*)bank1,
                    g_fast.d_pass_q_ptrs, g_fast.d_pf_pass_msg_w, M, g_fast.H, eps);
                g_fast.hoisted_bank0 = bank0;
                g_fast.hoisted_bank1 = bank1;
                g_fast.hoisted_M = M;
            }
            if (g_fast.hoisted_bank0 == bank0 && g_fast.hoisted_bank1 == bank1 && g_fast.hoisted_M == M) {
                int b = core_i * 4;
                rows.bank0 = (const __nv_bfloat16*)bank0;
                rows.bank1 = (const __nv_bfloat16*)bank1;
                rows.msg_w[0] = g_fast.d_pf_pass_msg_w + (size_t)(b + 0) * M;
                rows.msg_w[1] = g_fast.d_pf_pass_msg_w + (size_t)(b + 1) * M;
                rows.msg_w[2] = g_fast.d_pf_pass_msg_w + (size_t)(b + 2) * M;
            } else {
                k_spark_msg2_weights_3way<<<M, 288, 0, stream>>>(
                    (const __nv_bfloat16*)bank0, (const __nv_bfloat16*)bank1,
                    mq_attn, mq_k, mq_v, g_fast.d_pf_msg_w, M, g_fast.H, eps);
                rows.bank0 = (const __nv_bfloat16*)bank0;
                rows.bank1 = (const __nv_bfloat16*)bank1;
                rows.msg_w[0] = g_fast.d_pf_msg_w;
                rows.msg_w[1] = g_fast.d_pf_msg_w + M;
                rows.msg_w[2] = g_fast.d_pf_msg_w + 2 * M;
            }
        } else {
            k_spark_msg2_weights_3way<<<M, 288, 0, stream>>>(
                (const __nv_bfloat16*)bank0, (const __nv_bfloat16*)bank1,
                mq_attn, mq_k, mq_v, g_fast.d_pf_msg_w, M, g_fast.H, eps);
            rows.bank0 = (const __nv_bfloat16*)bank0;
            rows.bank1 = (const __nv_bfloat16*)bank1;
            rows.msg_w[0] = g_fast.d_pf_msg_w;
            rows.msg_w[1] = g_fast.d_pf_msg_w + M;
            rows.msg_w[2] = g_fast.d_pf_msg_w + 2 * M;
        }
    } else {
        k_spark_msg2_mix_bf16_3way<<<M, 288, 0, stream>>>(
            (const __nv_bfloat16*)bank0, (const __nv_bfloat16*)bank1,
            mq_attn, mq_k, mq_v, g_fast.d_pf_msg_bf16, M, g_fast.H, eps);
        rows.msg[0] = g_fast.d_pf_msg_bf16;
        rows.msg[1] = g_fast.d_pf_msg_bf16 + mh;
        rows.msg[2] = g_fast.d_pf_msg_bf16 + 2 * mh;
    }
    static const bool pf_fp8 = [] {
        const char* e_env = std::getenv("SPARK_PLUG_PREFILL_FP8_DENSE");
        return !e_env || !*e_env || std::atoi(e_env) != 0;
    }();
    const int fp8_min_m_g = effective_fp8_dense_min_m();
    static const bool pf_global_bf16_g = [] {
        const char* e_env = std::getenv("SPARK_PLUG_PF_GLOBAL_BF16_QKV");
        return e_env && *e_env && std::atoi(e_env) != 0;
    }();
    const bool skip_fp8_for_global = pf_global_bf16_g && M >= 512 &&
        layer_idx < (int)g_fast.qkv_pico.size() && g_fast.qkv_pico[layer_idx] && g_fast.qkv_pico[layer_idx]->has_dyn;
    if (!skip_fp8_for_global && M >= fp8_min_m_g && pf_fp8 && g_fast.d_pf_xq && g_fast.d_pf_xsc &&
        layer_idx < (int)g_fast.qkv_pico.size() && g_fast.qkv_pico[layer_idx] && g_fast.qkv_pico[layer_idx]->fp8_q) {
        ingine::kernels::prefill::gate_fused_bf16(
            rows, 3, e->qkv_down, e->qkv_forget, e->qkv_gain, e->qkv_norm_f32,
            M, nullptr, g_fast.d_pf_xq, g_fast.d_pf_xsc, stream);
        g_fast.pf_xq_ready_layer = layer_idx;
        g_fast.pf_xq_ready_m = M;
    } else {
        ingine::kernels::prefill::gate_fused_bf16(
            rows, 3, e->qkv_down, e->qkv_forget, e->qkv_gain, e->qkv_norm_f32,
            M, g_fast.d_xin3, nullptr, nullptr, stream);
        g_fast.pf_xq_ready_layer = -1;
    }
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_pf_gates_mlp_bf16(
    int layer_idx,
    const void* stack, const void* last, const void* addend, const float* mlp_q, int n_stack,
    const void* bank0, const void* bank1, const float* mq_mlp,
    int M, float eps, void* out_mlp_bf16, cudaStream_t stream)
{
    if (!g_fast.ready || M < 17 || M > g_fast.max_gate_m || layer_idx < 0 || layer_idx >= (int)g_fast.gates.size()) return -1;
    const auto& e = g_fast.gates[layer_idx];
    if (!e || !e->ready || g_fast.H != 2304 || n_stack < 0 || n_stack >= 15) return -1;
    if (addend != nullptr) {
        k_spark_attn_res_mix_bf16<true, 1><<<M, 288, 0, stream>>>(
            (const __nv_bfloat16*)stack, (const __nv_bfloat16*)last, (const __nv_bfloat16*)addend,
            mlp_q, g_fast.d_pf_h_bf16, n_stack, M, g_fast.H, eps);
    } else {
        k_spark_attn_res_mix_bf16<false, 1><<<M, 288, 0, stream>>>(
            (const __nv_bfloat16*)stack, (const __nv_bfloat16*)last, nullptr,
            mlp_q, g_fast.d_pf_h_bf16, n_stack, M, g_fast.H, eps);
    }
    static const bool pf_fuse_msg2_mlp = [] {
        const char* e_env = std::getenv("SPARK_PLUG_PF_FUSE_MSG2");
        return !e_env || !*e_env || std::atoi(e_env) != 0;
    }();
    ingine::kernels::prefill::GateRowsBf16 rows{};
    rows.h[0] = g_fast.d_pf_h_bf16;
    if (pf_fuse_msg2_mlp && g_fast.d_pf_msg_w) {
        const int core_i = layer_idx - 6;
        if (!g_fast.pass_q_ready && core_i >= 0 && core_i < 12) {
            int b = core_i * 4;
            if (mq_mlp && !g_fast.h_pass_q_ptrs[b + 3]) { g_fast.h_pass_q_ptrs[b + 3] = mq_mlp; g_fast.pass_q_count++; }
            if (g_fast.pass_q_count == 48 && !g_fast.pass_q_ready) {
                spark_upload_pass_q_ptrs();
            }
        }
        static const bool pf_hoist_msg2_m = [] {
            const char* e_env = std::getenv("SPARK_PLUG_PF_HOIST_MSG2");
            return !e_env || !*e_env || std::atoi(e_env) != 0;
        }();
        if (pf_hoist_msg2_m && g_fast.pass_q_ready && g_fast.d_pf_pass_msg_w && M >= 512 && core_i >= 0 && core_i < 12 &&
            g_fast.hoisted_bank0 == bank0 && g_fast.hoisted_bank1 == bank1 && g_fast.hoisted_M == M) {
            rows.bank0 = (const __nv_bfloat16*)bank0;
            rows.bank1 = (const __nv_bfloat16*)bank1;
            rows.msg_w[0] = g_fast.d_pf_pass_msg_w + (size_t)(core_i * 4 + 3) * M;
        } else {
            k_spark_msg2_weights_1way<<<M, 288, 0, stream>>>(
                (const __nv_bfloat16*)bank0, (const __nv_bfloat16*)bank1,
                mq_mlp, g_fast.d_pf_msg_w, M, g_fast.H, eps);
            rows.bank0 = (const __nv_bfloat16*)bank0;
            rows.bank1 = (const __nv_bfloat16*)bank1;
            rows.msg_w[0] = g_fast.d_pf_msg_w;
        }
    } else {
        k_spark_msg2_mix_bf16_1way<<<M, 288, 0, stream>>>(
            (const __nv_bfloat16*)bank0, (const __nv_bfloat16*)bank1,
            mq_mlp, g_fast.d_pf_msg_bf16, M, g_fast.H, eps);
        rows.msg[0] = g_fast.d_pf_msg_bf16;
    }
    ingine::kernels::prefill::gate_fused_bf16(
        rows, 1, e->mlp_down, e->mlp_forget, e->mlp_gain, e->mlp_norm_f32,
        M, (__nv_bfloat16*)out_mlp_bf16, nullptr, nullptr, stream);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_gates_qkv_bf16(
    int layer_idx,
    const float* h_q, const float* h_k, const float* h_v,
    int M, cudaStream_t stream)
{
    if (!g_fast.ready || M < 1 || M > g_fast.max_gate_m || layer_idx < 0 || layer_idx >= (int)g_fast.gates.size()) return -1;
    const auto& e = g_fast.gates[layer_idx];
    if (!e || !e->ready) return -1;
    const bool h_shared = (h_k == h_q && h_v == h_q);
    if (M > 16 && M < 128) return -1;
    if (M <= 16) {
        const float* h_ptr = h_q;
        if (!h_shared) {
            size_t bytes = (size_t)M * (size_t)g_fast.H * sizeof(float);
            cudaMemcpyAsync(g_fast.d_h_qkv, h_q, bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(g_fast.d_h_qkv + (size_t)M * g_fast.H, h_k, bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(g_fast.d_h_qkv + (size_t)2 * M * g_fast.H, h_v, bytes, cudaMemcpyDeviceToDevice, stream);
            h_ptr = g_fast.d_h_qkv;
        }
        ingine::kernels::dense::message_gates(
            h_ptr, h_shared, g_fast.d_msg_qkv, 3, M,
            e->qkv_down, e->qkv_forget, e->qkv_gain, false, e->qkv_norm_f32,
            g_fast.d_xin3, nullptr, true, stream);
        return (int)cudaGetLastError();
    }
    const size_t mh = (size_t)M * (size_t)g_fast.H;
    const size_t mh4 = mh >> 2;
    k_f32_to_bf16_vec4<<<(int)((mh4 + 255) >> 8), 256, 0, stream>>>(h_q, g_fast.d_pf_h_bf16, mh4);
    ingine::kernels::prefill::GateRowsBf16 rows{};
    rows.h[0] = g_fast.d_pf_h_bf16;
    if (h_shared) {
        rows.h[1] = g_fast.d_pf_h_bf16;
        rows.h[2] = g_fast.d_pf_h_bf16;
    } else {
        k_f32_to_bf16_vec4<<<(int)((mh4 + 255) >> 8), 256, 0, stream>>>(h_k, g_fast.d_pf_h_bf16 + mh, mh4);
        k_f32_to_bf16_vec4<<<(int)((mh4 + 255) >> 8), 256, 0, stream>>>(h_v, g_fast.d_pf_h_bf16 + 2 * mh, mh4);
        rows.h[1] = g_fast.d_pf_h_bf16 + mh;
        rows.h[2] = g_fast.d_pf_h_bf16 + 2 * mh;
    }
    const size_t msg3_4 = (3 * mh) >> 2;
    k_f32_to_bf16_vec4<<<(int)((msg3_4 + 255) >> 8), 256, 0, stream>>>(g_fast.d_msg_qkv, g_fast.d_pf_msg_bf16, msg3_4);
    rows.msg[0] = g_fast.d_pf_msg_bf16;
    rows.msg[1] = g_fast.d_pf_msg_bf16 + mh;
    rows.msg[2] = g_fast.d_pf_msg_bf16 + 2 * mh;
    ingine::kernels::prefill::gate_fused_bf16(
        rows, 3, e->qkv_down, e->qkv_forget, e->qkv_gain, e->qkv_norm_f32,
        M, g_fast.d_xin3, nullptr, nullptr, stream);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_gates_mlp_bf16(
    int layer_idx,
    const float* h_mlp, const float* msg_mlp,
    int M, void* out_mlp_bf16, cudaStream_t stream)
{
    if (!g_fast.ready || M < 1 || M > g_fast.max_gate_m || layer_idx < 0 || layer_idx >= (int)g_fast.gates.size()) return -1;
    const auto& e = g_fast.gates[layer_idx];
    if (!e || !e->ready) return -1;
    if (M > 16 && M < 128) return -1;
    if (M <= 16) {
        ingine::kernels::dense::message_gates(
            h_mlp, true, msg_mlp, 1, M,
            e->mlp_down, e->mlp_forget, e->mlp_gain, false, e->mlp_norm_f32,
            (__nv_bfloat16*)out_mlp_bf16, nullptr, true, stream);
        return (int)cudaGetLastError();
    }
    const size_t mh4 = ((size_t)M * (size_t)g_fast.H) >> 2;
    k_f32_to_bf16_vec4<<<(int)((mh4 + 255) >> 8), 256, 0, stream>>>(h_mlp, g_fast.d_pf_h_bf16, mh4);
    k_f32_to_bf16_vec4<<<(int)((mh4 + 255) >> 8), 256, 0, stream>>>(msg_mlp, g_fast.d_pf_msg_bf16, mh4);
    ingine::kernels::prefill::GateRowsBf16 rows{};
    rows.h[0] = g_fast.d_pf_h_bf16;
    rows.msg[0] = g_fast.d_pf_msg_bf16;
    ingine::kernels::prefill::gate_fused_bf16(
        rows, 1, e->mlp_down, e->mlp_forget, e->mlp_gain, e->mlp_norm_f32,
        M, (__nv_bfloat16*)out_mlp_bf16, nullptr, nullptr, stream);
    return (int)cudaGetLastError();
}

// =========================================================================
// Spark-only DFlash2-DDTree + Suffix Automaton (SAM) Graft + MoE Tree-DP
// =========================================================================
namespace {

struct TreeHeapNode {
    float joint_p;
    int32_t parent;
    int32_t tok;
    int8_t depth;
    int8_t cand; // 0..15 for DFlash2 neural candidate, -1 for SAM grafted node
    int32_t sam_pos; // index into history for next SAM token, or -1
    int8_t sam_match_len;
    bool use_pass1; // true if node lies in Pass-1 subtree rooted at locked_p tip
    bool operator<(const TreeHeapNode& o) const { return joint_p < o.joint_p; }
};

inline float sam_prob_for_match(int mlen) {
    if (mlen >= 6) return 0.88f;
    if (mlen == 5) return 0.82f;
    if (mlen == 4) return 0.74f;
    if (mlen == 3) return 0.56f;
    return 0.0f;
}

// Find longest recent suffix match in history[0..hlen-1] matching tail[0..tlen-1] (last token = tail[tlen-1]).
// Returns {next_pos_in_history, match_len}, or {-1, 0} if no match >= min_len.
inline std::pair<int, int> find_sam_match(
    const int32_t* hist, int hlen,
    const int32_t* tail, int tlen, int min_len)
{
    if (!hist || hlen < min_len + 1 || tlen < min_len) return {-1, 0};
    int scan_beg = std::max(min_len - 1, hlen - 4096);
    int32_t last = tail[tlen - 1];
    int32_t prev1 = tail[tlen - 2];
    int32_t prev2 = tail[tlen - 3];
    int best_next = -1;
    int best_len = 0;
    // Search backwards (most recent match wins ties!)
    for (int pos = hlen - 2; pos >= scan_beg; --pos) {
        if (hist[pos] == last && hist[pos - 1] == prev1 && hist[pos - 2] == prev2) {
            int ml = 3;
            int max_ml = std::min(12, std::min(tlen, pos + 1));
            while (ml < max_ml && hist[pos - ml] == tail[tlen - 1 - ml]) ++ml;
            if (ml > best_len) {
                best_len = ml;
                best_next = pos + 1;
                if (best_len >= 8) break;
            }
        }
    }
    if (best_len >= min_len) return {best_next, best_len};
    return {-1, 0};
}

} // namespace

extern "C" int spark_plug_dflash2_propose_tree(
    void* handle,
    int anchor_tok,
    float temperature,
    uint64_t seed,
    int max_m,
    const int32_t* history,
    int history_len,
    int32_t* out_tokens,      // [16] (out_tokens[0] = anchor_tok)
    int32_t* out_parent,      // [16] (out_parent[0] = -1)
    int8_t*  out_depth,       // [16]
    uint16_t* out_anc_mask,   // [16]
    int8_t*  out_conv_lags,   // [16 * 3]
    int32_t* out_m,
    cudaStream_t stream)
{
    if (!handle || !out_tokens || !out_parent || !out_depth || !out_anc_mask || !out_conv_lags || !out_m) return -1;
    auto* st = static_cast<BridgeState*>(handle);
    if (max_m < 2) max_m = 2;
    if (max_m > 16) max_m = 16;

    try {
        // SAM-Decoding fast-path (arXiv:2411.10666): at T=0, if exact suffix match >= min_len with
        // >= min_cont continuation tokens exists in history, bypass GPU DFlash2 completely (<5 us)!
        static const int sam_bypass_len = [] {
            const char* e = std::getenv("SPARK_PLUG_SAM_BYPASS_LEN");
            return (e && *e) ? std::atoi(e) : 5;
        }();
        static const int sam_bypass_cont = [] {
            const char* e = std::getenv("SPARK_PLUG_SAM_BYPASS_CONT");
            return (e && *e) ? std::atoi(e) : 8;
        }();
        if (sam_bypass_len > 0 && temperature <= 0.0f && history && history_len >= sam_bypass_len + 1) {
            int32_t tail[16];
            int take_h = std::min(11, history_len);
            for (int i = 0; i < take_h; ++i) tail[i] = history[history_len - take_h + i];
            tail[take_h] = anchor_tok;
            auto [npos, ml] = find_sam_match(history, history_len, tail, take_h + 1, sam_bypass_len);
            if (npos >= 0 && ml >= sam_bypass_len && (history_len - npos) >= sam_bypass_cont) {
                int m = std::min(max_m, 1 + (history_len - npos));
                for (int i = 0; i < m; ++i) {
                    out_tokens[i] = (i == 0) ? anchor_tok : history[npos + i - 1];
                    out_parent[i] = i - 1;
                    out_depth[i]  = (int8_t)i;
                    out_anc_mask[i] = (uint16_t)((1u << (i + 1)) - 1u);
                    out_conv_lags[i * 3 + 0] = (int8_t)(i - 1);
                    out_conv_lags[i * 3 + 1] = (int8_t)(i - 2);
                    out_conv_lags[i * 3 + 2] = (int8_t)(i - 3);
                }
                *out_m = m;
                return 0;
            }
        }

        // LOOPTREE_2PASS: Confidence-Gated 2-Pass LoopDFlash2 + Adaptive LiteTree!
        st->df->ingest_tokens(&anchor_tok, 1);
        const int* d_toks0 = st->df->propose(anchor_tok, temperature, seed);
        const float* d_conf0 = st->df->confidence();
        const int32_t* d_ids = st->df->candidate_ids();
        const float* d_lat = st->df->lattice();
        int slots = st->block_size - 1;
        if (!d_ids || !d_lat || slots <= 0 || slots > 15) return -1;

        if (!st->h_pin_toks) cudaHostAlloc(&st->h_pin_toks, 16 * sizeof(int), cudaHostAllocDefault);
        if (!st->h_pin_conf) cudaHostAlloc(&st->h_pin_conf, 16 * sizeof(float), cudaHostAllocDefault);
        if (!st->h_pin_ids) cudaHostAlloc(&st->h_pin_ids, 16 * 16 * sizeof(int32_t), cudaHostAllocDefault);
        if (!st->h_pin_lattice) cudaHostAlloc(&st->h_pin_lattice, 16 * 16 * 16 * sizeof(float), cudaHostAllocDefault);
        if (!st->h_pin_ids1) cudaHostAlloc(&st->h_pin_ids1, 16 * 16 * sizeof(int32_t), cudaHostAllocDefault);
        if (!st->h_pin_lattice1) cudaHostAlloc(&st->h_pin_lattice1, 16 * 16 * 16 * sizeof(float), cudaHostAllocDefault);

        static const int lt_passes = [] {
            const char* e = std::getenv("SPARK_PLUG_DLOOP_PASSES");
            return (e && *e) ? std::clamp(std::atoi(e), 1, 3) : 2;
        }();
        static const float lt_thresh = [] {
            const char* e = std::getenv("SPARK_PLUG_DLOOP_THRESH");
            return (e && *e) ? std::strtof(e, nullptr) : 0.94f;
        }();
        static const int lt_min_p = [] {
            const char* e = std::getenv("SPARK_PLUG_DLOOP_MIN_P");
            return (e && *e) ? std::atoi(e) : 6;
        }();
        static const int lt_max_p = [] {
            const char* e = std::getenv("SPARK_PLUG_DLOOP_MAX_P");
            return (e && *e) ? std::atoi(e) : 11;
        }();

        int locked_p = 0;
        int locked_toks[16]{};
        float locked_conf[16]{};
        bool want_loop = st->df->has_loop_controller() && lt_passes >= 2 && d_toks0 && d_conf0 && max_m > lt_min_p + 1;
        if (want_loop) {
            // Single-sync D2H batch: copy toks+conf+ids+lattice together so 1-pass steps never sync twice!
            cudaMemcpyAsync(st->h_pin_toks, d_toks0, (size_t)slots * sizeof(int), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(st->h_pin_conf, d_conf0, (size_t)slots * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(st->h_pin_ids, d_ids, (size_t)slots * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(st->h_pin_lattice, d_lat, (size_t)slots * 16 * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            bool is_cum = st->df->cumulative_confidence();
            float prev = 1.0f;
            float margs[16]{};
            int p0 = 0;
            for (int i = 0; i < std::min(slots, max_m - 2); ++i) {
                float marg = is_cum ? (prev > 1e-6f ? st->h_pin_conf[i] / prev : 0.0f) : st->h_pin_conf[i];
                marg = std::clamp(marg, 0.0f, 1.0f);
                prev = is_cum ? st->h_pin_conf[i] : (prev * marg);
                margs[i] = marg;
                if (marg >= lt_thresh) p0 = i + 1;
                else break;
            }
            if (p0 >= lt_min_p && p0 <= lt_max_p) {
                locked_p = p0;
                for (int i = 0; i < locked_p; ++i) {
                    locked_toks[i] = st->h_pin_toks[i];
                    locked_conf[i] = margs[i];
                }
                // Run 10-layer refined LoopDFlash2 Pass 1 into separate buffers, keeping Pass-0 (h_pin_ids/h_pin_lattice) intact!
                (void)st->df->propose_dloop(anchor_tok, locked_toks, locked_p, temperature, seed, 1);
                const int32_t* d_ids1 = st->df->candidate_ids();
                const float* d_lat1 = st->df->lattice();
                cudaMemcpyAsync(st->h_pin_ids1, d_ids1, (size_t)slots * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                cudaMemcpyAsync(st->h_pin_lattice1, d_lat1, (size_t)slots * 16 * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
        } else {
            cudaMemcpyAsync(st->h_pin_ids, d_ids, (size_t)slots * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(st->h_pin_lattice, d_lat, (size_t)slots * 16 * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
        }

        const int32_t* ids0 = st->h_pin_ids;
        const float* lat0 = st->h_pin_lattice;
        const int32_t* ids1 = (locked_p > 0) ? st->h_pin_ids1 : ids0;
        const float* lat1 = (locked_p > 0) ? st->h_pin_lattice1 : lat0;

        static float s_t0 = -1.0f;
        static float s_alpha = -1.0f;
        static int s_use_sam = -1;
        static int s_max_branch = -1;
        static float s_conf_pow = 1.0f;
        static float s_branch_thr = 0.88f;
        static std::vector<float> s_evict_ms;
        if (s_t0 < 0.0f) {
            const char* e0 = std::getenv("SPARK_PLUG_TREE_T0");
            const char* e1 = std::getenv("SPARK_PLUG_TREE_ALPHA");
            const char* e2 = std::getenv("SPARK_PLUG_TREE_SAM");
            const char* e3 = std::getenv("SPARK_PLUG_TREE_MAX_BRANCH");
            const char* e4 = std::getenv("SPARK_PLUG_TREE_CONF_POW");
            const char* e5 = std::getenv("SPARK_PLUG_TREE_BRANCH_THR");
            const char* e6 = std::getenv("SPARK_PLUG_EVICT_MS");
            s_t0 = (e0 && *e0) ? std::strtof(e0, nullptr) : 15.0f;
            s_alpha = (e1 && *e1) ? std::strtof(e1, nullptr) : 0.65f;
            s_use_sam = (e2 && *e2) ? std::atoi(e2) : 1;
            s_max_branch = (e3 && *e3) ? std::atoi(e3) : 3;
            s_conf_pow = (e4 && *e4) ? std::strtof(e4, nullptr) : 1.6f;
            s_branch_thr = (e5 && *e5) ? std::strtof(e5, nullptr) : 0.88f;
            if (e6 && *e6) {
                const char* p = e6;
                while (*p) {
                    char* end = nullptr;
                    float x = std::strtof(p, &end);
                    if (end == p) break;
                    s_evict_ms.push_back(x);
                    p = (*end == ',') ? (end + 1) : end;
                }
            }
        }

        // Node arrays (max 16 nodes)
        int32_t tok_arr[16];
        int32_t par_arr[16];
        int8_t  dep_arr[16];
        int8_t  cnd_arr[16];
        float   jp_arr[16];
        int32_t sam_pos_arr[16];
        int8_t  sam_ml_arr[16];
        bool    use_pass1_arr[16]{};

        tok_arr[0] = anchor_tok;
        par_arr[0] = -1;
        dep_arr[0] = 0;
        cnd_arr[0] = 0;
        jp_arr[0]  = 1.0f;
        sam_pos_arr[0] = -1;
        sam_ml_arr[0]  = 0;
        use_pass1_arr[0] = false;

        std::priority_queue<TreeHeapNode> pq;

        // Helper: reconstruct trailing up to 12 tokens ending at node u
        auto get_tail = [&](int u, int32_t* buf, int cap) -> int {
            int32_t rev[16];
            int rn = 0;
            int cur = u;
            while (cur >= 0 && rn < cap) {
                rev[rn++] = tok_arr[cur];
                cur = par_arr[cur];
            }
            // Note: history ends right BEFORE anchor_tok (or may already include anchor_tok at history[history_len-1];
            // runner passes committed tokens BEFORE anchor_tok, so rev[rn-1] == anchor_tok!)
            int need_hist = std::min(cap - rn, history_len);
            int out_n = 0;
            for (int i = history_len - need_hist; i < history_len; ++i) buf[out_n++] = history[i];
            for (int i = rn - 1; i >= 0; --i) buf[out_n++] = rev[i];
            return out_n;
        };

        auto expand_node = [&](int u) {
            int d = dep_arr[u];
            if (d >= max_m - 1) return;

            // Optional SAM lookup for this node
            int sam_next_pos = -1;
            int sam_ml = 0;
            int32_t sam_tok = -1;
            if (s_use_sam && history && history_len >= 4) {
                if (sam_pos_arr[u] >= 0 && sam_pos_arr[u] < history_len) {
                    sam_next_pos = sam_pos_arr[u];
                    sam_ml = sam_ml_arr[u];
                    sam_tok = history[sam_next_pos];
                } else {
                    int32_t tail[16];
                    int tlen = get_tail(u, tail, 12);
                    auto [npos, ml] = find_sam_match(history, history_len, tail, tlen, (d >= slots) ? 3 : 4);
                    if (npos >= 0 && npos < history_len) {
                        sam_next_pos = npos;
                        sam_ml = ml;
                        sam_tok = history[npos];
                    }
                }
            }

            const bool p1 = use_pass1_arr[u];
            const int32_t* cur_ids = p1 ? ids1 : ids0;
            const float* cur_lat = p1 ? lat1 : lat0;
            bool sam_merged = false;
            if (d < slots && cnd_arr[u] >= 0) {
                int prev_c = (d == 0) ? 0 : (int)cnd_arr[u];
                const int32_t* row_ids = cur_ids + d * 16;
                const float* scores = cur_lat + (d * 16 + prev_c) * 16;
                float mx = scores[0];
                for (int c = 1; c < 16; ++c) if (scores[c] > mx) mx = scores[c];
                float probs[16];
                float sum_e = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    probs[c] = std::exp(scores[c] - mx);
                    sum_e += probs[c];
                }
                float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                // Deduplicate identical token IDs (fold probs into first occurrence)
                float uniq_p[16]{};
                int uniq_c[16]{};
                int n_uniq = 0;
                for (int c = 0; c < 16; ++c) {
                    float pc = probs[c] * inv;
                    int found = -1;
                    for (int j = 0; j < n_uniq; ++j) {
                        if (row_ids[uniq_c[j]] == row_ids[c]) { found = j; break; }
                    }
                    if (found >= 0) {
                        uniq_p[found] += pc;
                    } else {
                        uniq_c[n_uniq] = c;
                        uniq_p[n_uniq] = pc;
                        ++n_uniq;
                    }
                }
                // Sort top s_max_branch candidates
                int take = std::min(n_uniq, s_max_branch);
                for (int i = 0; i < take; ++i) {
                    int best = i;
                    for (int j = i + 1; j < n_uniq; ++j) {
                        if (uniq_p[j] > uniq_p[best]) best = j;
                    }
                    if (best != i) {
                        std::swap(uniq_p[i], uniq_p[best]);
                        std::swap(uniq_c[i], uniq_c[best]);
                    }
                    int c = uniq_c[i];
                    int32_t cid = row_ids[c];
                    float p_edge = uniq_p[i];
                    int next_sp = -1;
                    int8_t next_ml = 0;
                    if (sam_tok >= 0 && cid == sam_tok) {
                        sam_merged = true;
                        float ps = sam_prob_for_match(sam_ml);
                        p_edge = std::max(p_edge, 0.5f * p_edge + 0.5f * ps);
                        next_sp = sam_next_pos + 1;
                        next_ml = (int8_t)std::min(12, sam_ml + 1);
                    }
                    // Confidence-adaptive LiteTree: skip secondary branches when top-1 is already high-confidence!
                    if (i > 0 && uniq_p[0] >= s_branch_thr) continue;
                    if (p_edge >= 0.06f || i == 0) {
                        float p_cal = (s_conf_pow != 1.0f) ? std::pow(std::clamp(p_edge, 0.0f, 1.0f), s_conf_pow) : p_edge;
                        pq.push(TreeHeapNode{
                            jp_arr[u] * p_cal, u, cid, (int8_t)(d + 1), (int8_t)c, next_sp, next_ml, p1
                        });
                    }
                }
            }
            // Graft SAM continuation if not already merged into neural children!
            if (sam_tok >= 0 && !sam_merged) {
                float ps = sam_prob_for_match(sam_ml);
                if (ps > 0.0f) {
                    pq.push(TreeHeapNode{
                        jp_arr[u] * ps, u, sam_tok, (int8_t)(d + 1), (int8_t)-1,
                        sam_next_pos + 1, (int8_t)std::min(12, sam_ml + 1), p1
                    });
                }
            }
        };

        int n_nodes = 1;
        if (locked_p > 0) {
            float jp = 1.0f;
            for (int i = 0; i < locked_p && n_nodes < max_m; ++i) {
                float pc = (s_conf_pow != 1.0f) ? std::pow(std::clamp(locked_conf[i], 0.0f, 1.0f), s_conf_pow) : locked_conf[i];
                jp *= pc;
                int idx = n_nodes++;
                tok_arr[idx] = locked_toks[i];
                par_arr[idx] = idx - 1;
                dep_arr[idx] = (int8_t)(i + 1);
                const bool is_tip = (i == locked_p - 1);
                use_pass1_arr[idx] = is_tip;
                // Prefix interior nodes match in Pass-0 ids0[i*16..] for calibrated backup branches.
                // Boundary tip node matches in Pass-1 ids1[i*16..] (patched to c=0 by k_patch_loop_boundary_pred).
                int8_t ci = 0;
                const int32_t* r_ids = (is_tip ? ids1 : ids0) + i * 16;
                for (int c = 0; c < 16; ++c) { if (r_ids[c] == locked_toks[i]) { ci = (int8_t)c; break; } }
                cnd_arr[idx] = ci;
                jp_arr[idx] = jp;
                sam_pos_arr[idx] = -1;
                sam_ml_arr[idx] = 0;
            }
            // Offer Pass-0 backup branches for depths 0..locked_p-1 AND exact Pass-1 continuation from tip locked_p!
            for (int u = 0; u < n_nodes; ++u) {
                expand_node(u);
            }
        } else {
            expand_node(0);
        }
        while (n_nodes < max_m && !pq.empty()) {
            TreeHeapNode top = pq.top();
            pq.pop();
            // Skip duplicate sibling under same parent
            bool dup = false;
            for (int i = 1; i < n_nodes; ++i) {
                if (par_arr[i] == top.parent && tok_arr[i] == top.tok) { dup = true; break; }
            }
            if (dup) continue;
            int idx = n_nodes++;
            tok_arr[idx] = top.tok;
            par_arr[idx] = top.parent;
            dep_arr[idx] = top.depth;
            cnd_arr[idx] = top.cand;
            jp_arr[idx]  = top.joint_p;
            sam_pos_arr[idx] = top.sam_pos;
            sam_ml_arr[idx]  = top.sam_match_len;
            use_pass1_arr[idx] = top.use_pass1;
            expand_node(idx);
        }

        // Exact GB10 EVICT optimal tree size M* in [2..n_nodes]
        int best_m = std::min(2, n_nodes);
        float best_rate = -1.0f;
        float exp_acc = 1.0f;
        for (int m = 2; m <= n_nodes; ++m) {
            exp_acc += jp_arr[m - 1];
            float cost_m;
            if (!s_evict_ms.empty()) {
                cost_m = (m < (int)s_evict_ms.size()) ? s_evict_ms[m] : s_evict_ms.back();
            } else {
                float u_m = 128.0f * (1.0f - std::pow(120.0f / 128.0f, (float)m));
                cost_m = s_t0 + s_alpha * u_m;
            }
            float rate = exp_acc / std::max(cost_m, 1.0f);
            if (rate > best_rate) {
                best_rate = rate;
                best_m = m;
            }
        }

        // Emit topological arrays, ancestor bitmasks, and 4-tap conv lags
        for (int i = 0; i < best_m; ++i) {
            out_tokens[i] = tok_arr[i];
            out_parent[i] = par_arr[i];
            out_depth[i]  = dep_arr[i];
            if (i == 0) {
                out_anc_mask[0] = 1u;
            } else {
                out_anc_mask[i] = (uint16_t)(out_anc_mask[par_arr[i]] | (1u << i));
            }
            int8_t p1 = (i == 0) ? (int8_t)-1 : (int8_t)par_arr[i];
            int8_t p2 = (p1 >= 0) ? (int8_t)par_arr[p1] : (int8_t)(p1 - 1);
            int8_t p3 = (p2 >= 0) ? (int8_t)par_arr[p2] : (int8_t)(p2 - 1);
            out_conv_lags[i * 3 + 0] = p1;
            out_conv_lags[i * 3 + 1] = p2;
            out_conv_lags[i * 3 + 2] = p3;
        }
        *out_m = best_m;
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_dflash2_propose_tree error: %s\n", e.what());
        return -1;
    }
}

// =========================================================================
// Spark-only BatchDFlash2 Multi-Seq SpecDec + Zero-Replay Batched Conv ABI
// =========================================================================
__global__ void k_interleave_4taps_varlen(
    const __nv_bfloat16* __restrict__ a0,
    const __nv_bfloat16* __restrict__ a1,
    const __nv_bfloat16* __restrict__ a2,
    const __nv_bfloat16* __restrict__ a3,
    const int32_t* __restrict__ src_rows,
    __nv_bfloat16* __restrict__ dst,
    int total_out, int H)
{
    int row = blockIdx.x;
    if (row >= total_out) return;
    int srow = src_rows[row];
    int h8 = H >> 3;
    uint4* d_base = (uint4*)(dst + (size_t)row * 4 * H);
    const uint4* s0 = (const uint4*)(a0 + (size_t)srow * H);
    const uint4* s1 = (const uint4*)(a1 + (size_t)srow * H);
    const uint4* s2 = (const uint4*)(a2 + (size_t)srow * H);
    const uint4* s3 = (const uint4*)(a3 + (size_t)srow * H);
    for (int i = threadIdx.x; i < h8; i += blockDim.x) {
        d_base[0 * h8 + i] = s0[i];
        d_base[1 * h8 + i] = s1[i];
        d_base[2 * h8 + i] = s2[i];
        d_base[3 * h8 + i] = s3[i];
    }
}

static int32_t* g_bdf_src_rows = nullptr;
static int g_bdf_src_rows_cap = 0;

extern "C" int spark_plug_batch_dflash2_has_batch(void* handle) {
    if (!handle) return 0;
    return static_cast<BridgeState*>(handle)->bdf ? 1 : 0;
}

extern "C" int spark_plug_batch_dflash2_slot_len(void* handle, int slot_id) {
    if (!handle || slot_id < 0 || slot_id >= 32) return -1;
    auto* st = static_cast<BridgeState*>(handle);
    if (!st->bdf) return -1;
    return st->bdf_slot_len[slot_id];
}

extern "C" int spark_plug_batch_dflash2_reset_slot(void* handle, int slot_id) {
    if (!handle || slot_id < 0 || slot_id >= 32) return -1;
    auto* st = static_cast<BridgeState*>(handle);
    if (st->bdf && slot_id < st->bdf_max_slots) {
        st->bdf->reset_slot(slot_id);
        st->bdf_slot_len[slot_id] = 0;
    }
    return 0;
}

extern "C" int spark_plug_batch_dflash2_commit_varlen(
    void* handle,
    int n,
    const int32_t* slots,
    const int32_t* start_pos,
    const int32_t* aux_row_start,
    const int32_t* counts,
    const void* aux0, const void* aux1, const void* aux2, const void* aux3,
    cudaStream_t stream)
{
    if (!handle || n <= 0) return 0;
    auto* st = static_cast<BridgeState*>(handle);
    if (!st->bdf) return -1;
    try {
        int32_t c_slots[16];
        int64_t c_starts[16];
        int32_t c_counts[16];
        int cn = 0;
        std::vector<int32_t> h_src_rows;
        for (int i = 0; i < n && cn < 16; ++i) {
            int sl = slots[i];
            int sp = start_pos[i];
            int cnt = counts[i];
            if (sl < 0 || sl >= st->bdf_max_slots || cnt <= 0) continue;
            if (sp == 0) {
                st->bdf->reset_slot(sl);
                st->bdf_slot_len[sl] = 0;
            }
            // BatchDFlash2 natively tracks [valid_begin, valid_end), so APC partial prefills (sp > 0) work seamlessly!
            c_slots[cn] = sl;
            c_starts[cn] = (int64_t)sp;
            c_counts[cn] = cnt;
            for (int r = 0; r < cnt; ++r) h_src_rows.push_back(aux_row_start[i] + r);
            ++cn;
        }
        if (cn == 0) return 0;
        int total_rows = (int)h_src_rows.size();
        if (total_rows > st->taps_cap) {
            if (st->taps_buf) cudaFree(st->taps_buf);
            st->taps_cap = std::max(total_rows, 2048);
            cudaMalloc(&st->taps_buf, (size_t)st->taps_cap * (size_t)(4 * st->H) * sizeof(__nv_bfloat16));
        }
        static int32_t* g_bdf_h_src_rows = nullptr;
        static int g_bdf_h_src_rows_cap = 0;
        if (total_rows > g_bdf_src_rows_cap) {
            if (g_bdf_src_rows) cudaFree(g_bdf_src_rows);
            cudaMalloc(&g_bdf_src_rows, (size_t)total_rows * sizeof(int32_t));
            g_bdf_src_rows_cap = total_rows;
        }
        if (total_rows > g_bdf_h_src_rows_cap) {
            if (g_bdf_h_src_rows) cudaFreeHost(g_bdf_h_src_rows);
            int cap_h = std::max(total_rows, 256);
            cudaMallocHost(&g_bdf_h_src_rows, (size_t)cap_h * sizeof(int32_t));
            g_bdf_h_src_rows_cap = cap_h;
        }
        std::memcpy(g_bdf_h_src_rows, h_src_rows.data(), (size_t)total_rows * sizeof(int32_t));
        cudaMemcpyAsync(g_bdf_src_rows, g_bdf_h_src_rows, (size_t)total_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        k_interleave_4taps_varlen<<<total_rows, 256, 0, stream>>>(
            (const __nv_bfloat16*)aux0, (const __nv_bfloat16*)aux1,
            (const __nv_bfloat16*)aux2, (const __nv_bfloat16*)aux3,
            g_bdf_src_rows, st->taps_buf, total_rows, st->H);
        st->bdf->commit(cn, c_slots, c_starts, c_counts, st->taps_buf);
        for (int i = 0; i < cn; ++i) {
            st->bdf_slot_len[c_slots[i]] = (int)c_starts[i] + c_counts[i];
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_batch_dflash2_commit_varlen error: %s\n", e.what());
        return -1;
    }
}

extern "C" int spark_plug_batch_dflash2_propose(
    void* handle,
    int n,
    const int32_t* slots,
    const int32_t* anchors,
    const int32_t* pos,
    const int32_t* max_drafts,
    int32_t* out_tokens,
    int32_t* out_lens,
    cudaStream_t stream)
{
    if (!handle || n <= 0 || n > 16 || !out_tokens || !out_lens) return -1;
    auto* st = static_cast<BridgeState*>(handle);
    if (!st->bdf) return -1;
    try {
        int64_t pos64[16];
        int32_t md[16];
        static constexpr int kBdfG = ingine::model::BatchDFlash2::GAMMA;
        static const int c4_maxk = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_C4_MAXK");
            return (e && *e) ? std::clamp(std::atoi(e), 1, kBdfG) : kBdfG;
        }();
        static const int c4_long_maxk = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_C4_LONG_MAXK");
            return (e && *e) ? std::clamp(std::atoi(e), 1, kBdfG) : kBdfG;
        }();
        static const int long_ctx_thr = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_LONG_CTX");
            return (e && *e) ? std::atoi(e) : 4096;
        }();
        static const int c16_maxk = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_C16_MAXK");
            return (e && *e) ? std::clamp(std::atoi(e), 1, kBdfG) : std::min(11, kBdfG);
        }();
        int64_t pos_sum = 0;
        for (int i = 0; i < n; ++i) pos_sum += (int64_t)pos[i];
        const bool is_long_ctx = (long_ctx_thr > 0) && ((pos_sum / n) >= long_ctx_thr);
        static const bool use_dfcap = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFCAP");
            return !(e && *e && std::atoi(e) == 0);
        }();
        static const bool c4_maxk_set = (std::getenv("SPARK_PLUG_BATCH_DFLASH2_C4_MAXK") != nullptr);
        static const bool c16_maxk_set = (std::getenv("SPARK_PLUG_BATCH_DFLASH2_C16_MAXK") != nullptr);
        const int eff_c4_maxk = (use_dfcap && !c4_maxk_set) ? kBdfG : c4_maxk;
        const int eff_c16_maxk = (use_dfcap && !c16_maxk_set) ? std::min(11, kBdfG) : c16_maxk;
        const int cap_n = (n <= 4) ? (is_long_ctx ? c4_long_maxk : eff_c4_maxk) : eff_c16_maxk;
        for (int i = 0; i < n; ++i) {
            pos64[i] = (int64_t)pos[i];
            md[i] = std::clamp(max_drafts[i], 1, cap_n);
            st->bdf->ingest_tokens(slots[i], &anchors[i], 1);
        }
        auto dr = st->bdf->propose(n, slots, anchors, pos64, md, nullptr, 0);
        cudaMemcpyAsync(st->h_bdf_toks, dr.tokens, (size_t)n * kBdfG * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        if (dr.conf) {
            cudaMemcpyAsync(st->h_bdf_conf, dr.conf, (size_t)n * kBdfG * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        cudaStreamSynchronize(stream);
        static const bool dp_force = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_DP_RATE_FORCE");
            return !(e && *e && std::atoi(e) == 0);
        }();
        static const float c4_long_dp_rate = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_C4_LONG_DP_RATE");
            return (e && *e) ? std::strtof(e, nullptr) : 0.10f;
        }();
        static const float c16_dp_rate = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_C16_DP_RATE");
            return (e && *e) ? std::strtof(e, nullptr) : 0.05f;
        }();
        static const bool allow_k0 = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_ALLOW_K0");
            return (e && *e && std::atoi(e) != 0);
        }();
        static const int c4_max_total = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_C4_MAX_TOTAL");
            return (e && *e) ? std::atoi(e) : 32;
        }();
        static const int c16_max_total = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DFLASH2_C16_MAX_TOTAL");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const float kDfEdgesM[8] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
        static const float kDfCalibGreedy[63] = {0.2584381f, 0.4268104f, 0.5868501f, 0.7221502f, 0.8287054f, 0.8947611f, 0.9229860f, 0.9422738f, 0.9908338f, 0.2242145f, 0.3518534f, 0.5393911f, 0.6571936f, 0.7431484f, 0.8086356f, 0.8748884f, 0.9273024f, 0.9855770f, 0.2667315f, 0.3355087f, 0.5099692f, 0.6545328f, 0.7370672f, 0.8021681f, 0.8803018f, 0.9289225f, 0.9834646f, 0.2910823f, 0.3306663f, 0.4865062f, 0.6235843f, 0.7026386f, 0.8234854f, 0.8719171f, 0.8993445f, 0.9764281f, 0.2627505f, 0.3400897f, 0.4914645f, 0.6265703f, 0.7180506f, 0.7916190f, 0.8976427f, 0.9128375f, 0.9826900f, 0.2946889f, 0.3267504f, 0.4702827f, 0.5919949f, 0.7526397f, 0.7995052f, 0.8547952f, 0.8903356f, 0.9789578f, 0.3914209f, 0.4011714f, 0.5281909f, 0.5962466f, 0.6503813f, 0.7756170f, 0.8869930f, 0.8996768f, 0.9807722f};
        static const float kDfRowCost[5][7] = {
            {4.097364f, 3.215750f, 2.729358f, 2.376344f, 2.095339f, 1.868589f, 1.677998f},
            {2.904315f, 2.033108f, 1.612193f, 1.380548f, 1.141268f, 0.974612f, 0.814963f},
            {1.581147f, 1.043749f, 0.817483f, 0.661007f, 0.545546f, 0.460510f, 0.392533f},
            {1.127216f, 0.685127f, 0.508302f, 0.400502f, 0.325611f, 0.262111f, 0.221247f},
            {0.412382f, 0.239565f, 0.170306f, 0.130245f, 0.102298f, 0.083301f, 0.067553f}
        };
        static const float kDfTheta[5] = {0.09498087f, 0.09498087f, 0.20346261f, 0.26228136f, 0.56184419f};
        static const float dfcap_c2_scale = [] {
            const char* e = std::getenv("SPARK_PLUG_DFCAP_C2_SCALE");
            return (e && *e) ? std::strtof(e, nullptr) : 1.0f;
        }();
        static const float dfcap_c4_scale = [] {
            const char* e = std::getenv("SPARK_PLUG_DFCAP_C4_SCALE");
            return (e && *e) ? std::strtof(e, nullptr) : 1.0f;
        }();
        static const float dfcap_c4_long_scale = [] {
            const char* e = std::getenv("SPARK_PLUG_DFCAP_C4_LONG_SCALE");
            return (e && *e) ? std::strtof(e, nullptr) : -1.0f;
        }();
        static const float dfcap_c8_scale = [] {
            const char* e = std::getenv("SPARK_PLUG_DFCAP_C8_SCALE");
            return (e && *e) ? std::strtof(e, nullptr) : 1.0f;
        }();
        static const bool dfcap_allow_k0 = [] {
            const char* e = std::getenv("SPARK_PLUG_DFCAP_ALLOW_K0");
            return !(e && *e && std::atoi(e) == 0);
        }();

        float surv[16][kBdfG + 1]{};
        int sel_k[16]{};
        int total_m = 0;
        const int df_band = (n <= 1) ? 0 : (n <= 2) ? 1 : (n <= 4) ? 2 : (n <= 8) ? 3 : 4;
        for (int i = 0; i < n; ++i) {
            int cap = md[i];
            int use_k = cap;
            surv[i][0] = 1.0f;
            if (use_dfcap && dr.conf) {
                const float* cf = st->h_bdf_conf + i * kBdfG;
                float prod = 1.0f;
                for (int k = 0; k < cap; ++k) {
                    float m_val = std::clamp(cf[k], 0.0f, 1.0f);
                    int m_bin = 0;
                    for (int eb = 0; eb < 8; ++eb) {
                        if (m_val >= kDfEdgesM[eb]) m_bin = eb + 1;
                    }
                    static const float raw_calib = [] {
                        const char* e = std::getenv("SPARK_PLUG_BATCH_DF_RAW_CALIB");
                        return (e && *e) ? std::clamp(std::strtof(e, nullptr), 0.0f, 1.0f) : 0.0f;
                    }();
                    int ck = (k < 7) ? k : 6;
                    float tbl_p = kDfCalibGreedy[ck * 9 + m_bin];
                    float a = (raw_calib >= 1.0f) ? m_val : ((raw_calib <= 0.0f) ? tbl_p : (raw_calib * m_val + (1.0f - raw_calib) * tbl_p));
                    prod *= a;
                    surv[i][k + 1] = prod;
                }
                float th = kDfTheta[df_band];
                if (df_band == 0 && pos[i] >= 65536) th = 0.0572f;
                float eff_c4_sc = (is_long_ctx && dfcap_c4_long_scale > 0.0f) ? dfcap_c4_long_scale : dfcap_c4_scale;
                th *= (n <= 2) ? dfcap_c2_scale : ((n <= 4) ? eff_c4_sc : dfcap_c8_scale);
                int run_k = 0;
                while (run_k < cap) {
                    float rcost = (run_k < 7) ? kDfRowCost[df_band][run_k]
                                              : (kDfRowCost[df_band][6] * std::pow(0.90f, (float)(run_k - 6)));
                    if (surv[i][run_k + 1] < th * rcost) break;
                    ++run_k;
                }
                if (!dfcap_allow_k0 && run_k < 1) run_k = 1;
                use_k = run_k;
            } else {
                float base_rate = (n <= 4) ? (is_long_ctx ? c4_long_dp_rate : st->bdf_dp_rate) : c16_dp_rate;
                float eff_rate = (n >= 4 && !dp_force) ? 0.0f : base_rate;
                if (dr.conf) {
                    const float* cf = st->h_bdf_conf + i * kBdfG;
                    float prod = 1.0f;
                    for (int k = 1; k <= cap; ++k) {
                        prod *= std::clamp(cf[k - 1], 0.0f, 1.0f);
                        surv[i][k] = prod;
                    }
                } else {
                    for (int k = 1; k <= cap; ++k) surv[i][k] = 1.0f;
                }
                if (dr.conf && eff_rate > 0.0f) {
                    float exp_acc = 1.0f;
                    const bool k0_ok = allow_k0 && (n <= 4);
                    int best_k = k0_ok ? 0 : 1;
                    float best_obj = k0_ok ? (1.0f / (1.0f + eff_rate * 1.0f))
                                           : ((1.0f + surv[i][1]) / (1.0f + eff_rate * 2.0f));
                    for (int k = (k0_ok ? 1 : 2); k <= cap; ++k) {
                        exp_acc += surv[i][k];
                        float obj = exp_acc / (1.0f + eff_rate * (float)(k + 1));
                        if (obj > best_obj) { best_obj = obj; best_k = k; }
                    }
                    use_k = best_k;
                }
            }
            sel_k[i] = use_k;
            total_m += (use_k + 1);
        }
        // D-cut cross-request tail pruning (arXiv:2607.14647): drop lowest-survival tail token
        // across the batch until total_m <= max_total (keeps C4 strictly <=32 for bit-exact PICO12!).
        const int max_total = (n <= 4) ? c4_max_total : c16_max_total;
        if (dr.conf && max_total > n && total_m > max_total) {
            while (total_m > max_total) {
                int worst_i = -1;
                float worst_s = 1e30f;
                for (int i = 0; i < n; ++i) {
                    if (sel_k[i] > 0 && surv[i][sel_k[i]] < worst_s) {
                        worst_s = surv[i][sel_k[i]];
                        worst_i = i;
                    }
                }
                if (worst_i < 0) break;
                sel_k[worst_i]--;
                total_m--;
            }
        }
        static const int dfcap_bucket = [] {
            const char* e = std::getenv("SPARK_PLUG_DFCAP_BUCKET");
            return (e && *e) ? std::atoi(e) : 8;
        }();
        static const float dfcap_fill_min = [] {
            const char* e = std::getenv("SPARK_PLUG_DFCAP_FILL_MIN");
            return (e && *e) ? std::strtof(e, nullptr) : 0.06f;
        }();
        if (dr.conf && dfcap_bucket > 1 && n >= 2 && (total_m % dfcap_bucket) != 0) {
            int rem = total_m % dfcap_bucket;
            int bucket_dn = total_m - rem;
            // If barely over a bucket boundary (1-2 rows) and marginal survival is tiny, trim down to save a bucket!
            if (rem <= 2 && bucket_dn >= n) {
                int tmp_k[16];
                for (int i = 0; i < n; ++i) tmp_k[i] = sel_k[i];
                float drop_surv = 0.0f;
                bool ok_dn = true;
                for (int step = 0; step < rem; ++step) {
                    int wi = -1; float ws = 1e30f;
                    for (int i = 0; i < n; ++i) {
                        if (tmp_k[i] > 0 && surv[i][tmp_k[i]] < ws) { ws = surv[i][tmp_k[i]]; wi = i; }
                    }
                    if (wi < 0) { ok_dn = false; break; }
                    drop_surv += ws;
                    tmp_k[wi]--;
                }
                float th_dn = kDfTheta[df_band] * ((n <= 2) ? dfcap_c2_scale : ((n <= 4) ? dfcap_c4_scale : dfcap_c8_scale));
                if (ok_dn && drop_surv < 0.35f * th_dn * (float)rem) {
                    for (int i = 0; i < n; ++i) sel_k[i] = tmp_k[i];
                    total_m = bucket_dn;
                }
            }
            // Otherwise greedily fill free slack slots up to next bucket multiple!
            if ((total_m % dfcap_bucket) != 0) {
                int bucket_up = ((total_m + dfcap_bucket - 1) / dfcap_bucket) * dfcap_bucket;
                if (max_total > n && bucket_up > max_total) bucket_up = max_total;
                while (total_m < bucket_up) {
                    int bi = -1; float bs = dfcap_fill_min;
                    for (int i = 0; i < n; ++i) {
                        if (sel_k[i] < md[i] && surv[i][sel_k[i] + 1] > bs) {
                            bs = surv[i][sel_k[i] + 1];
                            bi = i;
                        }
                    }
                    if (bi < 0) break;
                    sel_k[bi]++;
                    total_m++;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            int use_k = sel_k[i];
            for (int j = 0; j < use_k; ++j) out_tokens[i * kBdfG + j] = st->h_bdf_toks[i * kBdfG + j];
            out_lens[i] = use_k;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_batch_dflash2_propose error: %s\n", e.what());
        return -1;
    }
}

extern "C" int spark_plug_batch_dflash2_propose_tree(
    void* handle,
    int n,
    const int32_t* slots,
    const int32_t* anchors,
    const int32_t* pos,
    const int32_t* max_drafts,
    int32_t* out_tokens_16,
    int32_t* out_parents_16,
    int32_t* out_depths_16,
    int32_t* out_lens,
    int32_t* out_is_tree,
    cudaStream_t stream)
{
    if (!handle || n <= 0 || n > 16) return -1;
    auto* st = static_cast<BridgeState*>(handle);
    if (!st->bdf) return -1;
    static constexpr int kBdfG = ingine::model::BatchDFlash2::GAMMA;
    try {
        int64_t pos64[16];
        int32_t md[16];
        static const int c4_max_nodes = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MAX_NODES_C4");
            return (e && *e) ? std::clamp(std::atoi(e), 2, 16) : 8;
        }();
        static const int c2_max_nodes = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MAX_NODES_C2");
            return (e && *e) ? std::clamp(std::atoi(e), 2, 16) : 16;
        }();
        static const int c8_max_nodes = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MAX_NODES_C8");
            return (e && *e) ? std::clamp(std::atoi(e), 2, 16) : 8;
        }();
        static const int c4_max_total = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MAX_TOTAL_C4");
            return (e && *e) ? std::clamp(std::atoi(e), 4, 64) : 32;
        }();
        static const int c8_max_total = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MAX_TOTAL_C8");
            return (e && *e) ? std::clamp(std::atoi(e), 8, 64) : 64;
        }();
        static const float fork_scale = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_FORK_SCALE");
            return (e && *e) ? std::strtof(e, nullptr) : 0.90f;
        }();
        static const int max_fork_depth = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MAX_FORK_DEPTH");
            return (e && *e) ? std::clamp(std::atoi(e), 0, 7) : 3;
        }();
        static const int max_fork_width = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MAX_FORK_WIDTH");
            return (e && *e) ? std::clamp(std::atoi(e), 1, 4) : 3;
        }();
        static const bool fork_child_en = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_FORK_CHILD");
            return !(e && *e && std::atoi(e) == 0);
        }();
        static const float fork_child_scale = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_FORK_CHILD_SCALE");
            return (e && *e) ? std::strtof(e, nullptr) : 0.55f;
        }();
        static const float min_score_c2 = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MIN_SCORE_C2");
            return (e && *e) ? std::strtof(e, nullptr) : 0.08f;
        }();
        static const float min_score_c4 = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MIN_SCORE_C4");
            return (e && *e) ? std::strtof(e, nullptr) : 0.12f;
        }();
        static const float min_score_c4_long = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MIN_SCORE_C4_LONG");
            return (e && *e) ? std::strtof(e, nullptr) : 0.08f;
        }();
        static const float min_score_c8 = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MIN_SCORE_C8");
            return (e && *e) ? std::strtof(e, nullptr) : 0.18f;
        }();

        int64_t pos_sum = 0;
        for (int i = 0; i < n; ++i) pos_sum += (int64_t)pos[i];
        const bool is_long_ctx = ((pos_sum / n) >= 4096);
        const int max_per_seq = (n <= 2) ? c2_max_nodes : ((n <= 4) ? c4_max_nodes : c8_max_nodes);
        const int cap_n = std::min(kBdfG, max_per_seq - 1);
        for (int i = 0; i < n; ++i) {
            pos64[i] = (int64_t)pos[i];
            md[i] = std::clamp(max_drafts[i], 1, cap_n);
            st->bdf->ingest_tokens(slots[i], &anchors[i], 1);
        }
        auto dr = st->bdf->propose(n, slots, anchors, pos64, md, nullptr, 0);
        cudaMemcpyAsync(st->h_bdf_toks, dr.tokens, (size_t)n * kBdfG * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        if (dr.conf) {
            cudaMemcpyAsync(st->h_bdf_conf, dr.conf, (size_t)n * kBdfG * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        if (dr.support_ids && dr.support_probs) {
            cudaMemcpyAsync(st->h_bdf_sup_ids, dr.support_ids, (size_t)n * kBdfG * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(st->h_bdf_sup_probs, dr.support_probs, (size_t)n * kBdfG * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream);
        }
        cudaStreamSynchronize(stream);

        static const float kDfEdgesM[8] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
        static const float kDfCalibGreedy[63] = {0.2584381f, 0.4268104f, 0.5868501f, 0.7221502f, 0.8287054f, 0.8947611f, 0.9229860f, 0.9422738f, 0.9908338f, 0.2242145f, 0.3518534f, 0.5393911f, 0.6571936f, 0.7431484f, 0.8086356f, 0.8748884f, 0.9273024f, 0.9855770f, 0.2667315f, 0.3355087f, 0.5099692f, 0.6545328f, 0.7370672f, 0.8021681f, 0.8803018f, 0.9289225f, 0.9834646f, 0.2910823f, 0.3306663f, 0.4865062f, 0.6235843f, 0.7026386f, 0.8234854f, 0.8719171f, 0.8993445f, 0.9764281f, 0.2627505f, 0.3400897f, 0.4914645f, 0.6265703f, 0.7180506f, 0.7916190f, 0.8976427f, 0.9128375f, 0.9826900f, 0.2946889f, 0.3267504f, 0.4702827f, 0.5919949f, 0.7526397f, 0.7995052f, 0.8547952f, 0.8903356f, 0.9789578f, 0.3914209f, 0.4011714f, 0.5281909f, 0.5962466f, 0.6503813f, 0.7756170f, 0.8869930f, 0.8996768f, 0.9807722f};
        static const float raw_calib = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_DF_RAW_CALIB");
            return (e && *e) ? std::clamp(std::strtof(e, nullptr), 0.0f, 1.0f) : 0.0f;
        }();
        auto calib_p = [&](int k, float raw_p) -> float {
            float m_val = std::clamp(raw_p, 0.0f, 1.0f);
            if (raw_calib >= 1.0f) return m_val;
            int m_bin = 0;
            for (int eb = 0; eb < 8; ++eb) if (m_val >= kDfEdgesM[eb]) m_bin = eb + 1;
            int ck = (k < 7) ? k : 6;
            float tbl_p = kDfCalibGreedy[ck * 9 + m_bin];
            return (raw_calib <= 0.0f) ? tbl_p : (raw_calib * m_val + (1.0f - raw_calib) * tbl_p);
        };

        float surv[16][kBdfG + 1]{};
        int cnt[16]{};
        int has_fork[16]{};
        int total_m = 0;
        for (int i = 0; i < n; ++i) {
            out_tokens_16[i * 16 + 0] = anchors[i];
            out_parents_16[i * 16 + 0] = -1;
            out_depths_16[i * 16 + 0] = 0;
            cnt[i] = 1;
            total_m += 1;
            surv[i][0] = 1.0f;
            float prod = 1.0f;
            for (int k = 0; k < md[i]; ++k) {
                float cf = dr.conf ? st->h_bdf_conf[i * kBdfG + k] : 0.8f;
                prod *= calib_p(k, cf);
                surv[i][k + 1] = prod;
            }
        }

        struct Cand {
            float score;
            int seq;
            int depth;
            int parent;
            int token;
            bool is_spine;
        };
        Cand pool[512];
        int pool_n = 0;
        auto push_cand = [&](const Cand& c) {
            if (pool_n < 512 && c.token >= 0) pool[pool_n++] = c;
        };
        auto push_forks_for = [&](int i, int edge_d, int par_node, int spine_tok) {
            if (!dr.support_ids || !dr.support_probs || edge_d >= max_fork_depth || max_fork_width <= 1) return;
            const int32_t* sids = st->h_bdf_sup_ids + (i * kBdfG + edge_d) * 16;
            const float* sprobs = st->h_bdf_sup_probs + (i * kBdfG + edge_d) * 16;
            int picked_tok[4]{};
            int n_pick = 0;
            for (int f = 0; f < max_fork_width - 1; ++f) {
                int best_k = -1;
                float best_p = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    int tid = sids[k];
                    if (tid < 0 || tid == spine_tok) continue;
                    bool dup = false;
                    for (int p = 0; p < n_pick; ++p) if (picked_tok[p] == tid) dup = true;
                    if (dup) continue;
                    if (sprobs[k] > best_p) { best_p = sprobs[k]; best_k = k; }
                }
                if (best_k < 0 || best_p < 0.03f) break;
                picked_tok[n_pick++] = sids[best_k];
                float sc = surv[i][edge_d] * fork_scale * best_p;
                push_cand(Cand{sc, i, edge_d + 1, par_node, sids[best_k], false});
            }
        };

        for (int i = 0; i < n; ++i) {
            if (md[i] >= 1) {
                int tok0 = st->h_bdf_toks[i * kBdfG + 0];
                push_cand(Cand{surv[i][1], i, 1, 0, tok0, true});
                push_forks_for(i, 0, 0, tok0);
            }
        }

        static const bool opt_en = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_OPT");
            return e && *e && std::atoi(e) != 0;
        }();
        static const int dfcost_mode = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_DFCOST");
            return (e && *e) ? std::atoi(e) : 0;
        }();
        static const float df_sc_c2 = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_DF_SCALE_C2");
            return (e && *e) ? std::strtof(e, nullptr) : 1.0f;
        }();
        static const float df_sc_c4 = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_DF_SCALE_C4");
            return (e && *e) ? std::strtof(e, nullptr) : 1.0f;
        }();
        static const float df_sc_c4_long = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_DF_SCALE_C4_LONG");
            return (e && *e) ? std::strtof(e, nullptr) : 0.75f;
        }();
        static const float df_sc_c8 = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_DF_SCALE_C8");
            return (e && *e) ? std::strtof(e, nullptr) : 1.0f;
        }();
        static const float kDfRowCostT[5][7] = {
            {4.097364f, 3.215750f, 2.729358f, 2.376344f, 2.095339f, 1.868589f, 1.677998f},
            {2.904315f, 2.033108f, 1.612193f, 1.380548f, 1.141268f, 0.974612f, 0.814963f},
            {1.581147f, 1.043749f, 0.817483f, 0.661007f, 0.545546f, 0.460510f, 0.392533f},
            {1.127216f, 0.685127f, 0.508302f, 0.400502f, 0.325611f, 0.262111f, 0.221247f},
            {0.412382f, 0.239565f, 0.170306f, 0.130245f, 0.102298f, 0.083301f, 0.067553f}
        };
        static const float kDfThetaT[5] = {0.09498087f, 0.09498087f, 0.20346261f, 0.26228136f, 0.56184419f};
        const int df_band = (n <= 1) ? 0 : (n <= 2) ? 1 : (n <= 4) ? 2 : (n <= 8) ? 3 : 4;
        const float df_th = kDfThetaT[df_band] * ((n <= 2) ? df_sc_c2 : ((n <= 4) ? (is_long_ctx ? df_sc_c4_long : df_sc_c4) : df_sc_c8));
        auto df_rcost = [&](int total_drafts) -> float {
            float rk = (float)total_drafts / (float)n;
            if (rk <= 0.0f) return kDfRowCostT[df_band][0];
            if (rk < 6.0f) {
                int lo = (int)rk;
                float frac = rk - (float)lo;
                return kDfRowCostT[df_band][lo] * (1.0f - frac) + kDfRowCostT[df_band][lo + 1] * frac;
            }
            return kDfRowCostT[df_band][6] * powf(0.90f, rk - 6.0f);
        };
        static const int c2_max_total = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_MAX_TOTAL_C2");
            return (e && *e) ? std::clamp(std::atoi(e), 2, 32) : 32;
        }();
        static const float opt_c_moe = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_C_MOE");
            return (e && *e) ? std::strtof(e, nullptr) : 65.9f;
        }();
        static const float opt_l_base = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_L_BASE");
            return (e && *e) ? std::strtof(e, nullptr) : 17.5f;
        }();
        static const float opt_l_swa = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_L_SWA");
            return (e && *e) ? std::strtof(e, nullptr) : 0.85f;
        }();
        static const float opt_l_ctx = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_L_CTX");
            return (e && *e) ? std::strtof(e, nullptr) : 0.12f;
        }();
        static const float opt_c_lin = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_C_LIN");
            return (e && *e) ? std::strtof(e, nullptr) : 0.12f;
        }();
        static const float opt_floor = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_OPT_FLOOR");
            return (e && *e) ? std::strtof(e, nullptr) : 0.03f;
        }();
        static const float opt_exp_base = [] {
            const char* e = std::getenv("SPARK_PLUG_BATCH_TREE_EXP_BASE");
            return (e && *e) ? std::strtof(e, nullptr) : (120.0f / 128.0f);
        }();

        const int max_total = (n <= 2) ? std::min(n * c2_max_nodes, c2_max_total) : ((n <= 4) ? c4_max_total : c8_max_total);
        const float min_sc = opt_en ? opt_floor : ((n <= 2) ? min_score_c2 : ((n <= 4) ? (is_long_ctx ? min_score_c4_long : min_score_c4) : min_score_c8));

        struct ChosenNode {
            int seq;
            int u;
            int parent;
            float score;
        };
        ChosenNode chosen[64];
        int chosen_n = 0;

        while (total_m < max_total && pool_n > 0) {
            int bi = -1;
            float bsc = (dfcost_mode == 1) ? (df_th * df_rcost(total_m - n)) : min_sc;
            for (int p = 0; p < pool_n; ++p) {
                int sq = pool[p].seq;
                if (cnt[sq] >= std::min(max_per_seq, 1 + md[sq])) continue;
                if (pool[p].score >= bsc) { bsc = pool[p].score; bi = p; }
            }
            if (bi < 0) break;
            Cand c = pool[bi];
            pool[bi] = pool[--pool_n];
            int i = c.seq;
            bool dup_child = false;
            for (int u = 1; u < cnt[i]; ++u) {
                if (out_parents_16[i * 16 + u] == c.parent && out_tokens_16[i * 16 + u] == c.token) {
                    dup_child = true; break;
                }
            }
            if (dup_child) continue;
            int u = cnt[i]++;
            total_m++;
            out_tokens_16[i * 16 + u] = c.token;
            out_parents_16[i * 16 + u] = c.parent;
            out_depths_16[i * 16 + u] = c.depth;
            if (c.parent != u - 1) has_fork[i] = 1;
            if (chosen_n < 64) chosen[chosen_n++] = ChosenNode{i, u, c.parent, c.score};
            if (c.is_spine) {
                if (c.depth < md[i]) {
                    int next_tok = st->h_bdf_toks[i * kBdfG + c.depth];
                    push_cand(Cand{surv[i][c.depth + 1], i, c.depth + 1, u, next_tok, true});
                    push_forks_for(i, c.depth, u, next_tok);
                }
            } else if (fork_child_en && c.depth == 1 && md[i] >= 2 && dr.support_ids && dr.support_probs) {
                int tok1 = st->h_bdf_toks[i * kBdfG + 1];
                float cf1 = dr.conf ? st->h_bdf_conf[i * kBdfG + 1] : 0.6f;
                float child_sc = c.score * fork_child_scale * calib_p(1, cf1);
                push_cand(Cand{child_sc, i, 2, u, tok1, false});
            }
        }

        if ((opt_en || dfcost_mode == 2) && chosen_n > 0) {
            const float l_fixed = opt_l_base + opt_l_swa * (float)n + opt_l_ctx * ((float)pos_sum * 1e-3f);
            float pow_t = powf(opt_exp_base, (float)n);
            float cum_g = (float)n;
            float lat_emp = l_fixed + opt_c_moe * (1.0f - pow_t) + opt_c_lin * (float)n;
            float best_val = cum_g / lat_emp;
            int best_k = 0;
            for (int k = 0; k < chosen_n; ++k) {
                cum_g += chosen[k].score;
                pow_t *= opt_exp_base;
                int T = n + k + 1;
                float lat = 0.0f;
                if (dfcost_mode == 2) {
                    lat_emp += df_rcost(k);
                    lat = lat_emp;
                } else {
                    lat = l_fixed + opt_c_moe * (1.0f - pow_t) + opt_c_lin * (float)T;
                }
                float val = cum_g / lat;
                if (val > best_val) {
                    best_val = val;
                    best_k = k + 1;
                }
            }
            // Trim back to exact topological prefix chosen[0..best_k-1]
            for (int i = 0; i < n; ++i) {
                cnt[i] = 1;
                has_fork[i] = 0;
            }
            for (int k = 0; k < best_k; ++k) {
                int sq = chosen[k].seq;
                int u = chosen[k].u;
                cnt[sq] = u + 1;
                if (chosen[k].parent != u - 1) has_fork[sq] = 1;
            }
        }

        for (int i = 0; i < n; ++i) {
            out_lens[i] = cnt[i];
            out_is_tree[i] = has_fork[i];
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_batch_dflash2_propose_tree error: %s\n", e.what());
        return -1;
    }
}

struct SparkBatchConvState {
    void** d_multi = nullptr;
    void** d_snap = nullptr;
    void** d_verify = nullptr;
    std::vector<void*> h_snap;
    std::vector<void*> h_verify;
    int eff_layers = 0;
    int max_slots = 0;
    int max_t = 0;
    int kv_dim = 0;
    int h_dim = 0;
    bool ready = false;
    ~SparkBatchConvState() {
        for (void* p : h_snap) if (p) cudaFree(p);
        for (void* p : h_verify) if (p) cudaFree(p);
        if (d_multi) cudaFree(d_multi);
        if (d_snap) cudaFree(d_snap);
        if (d_verify) cudaFree(d_verify);
    }
};
static SparkBatchConvState g_bconv;

struct BatchConvDesc16 {
    int32_t slots[16];
    int32_t starts[16];
    int32_t keeps[16];
    int32_t n;
};

__global__ void k_batch_conv_snapshot_all(
    void* const* __restrict__ d_multi,
    void* const* __restrict__ d_snap,
    int eff_layers, int kv_dim, int h_dim,
    BatchConvDesc16 desc)
{
    int idx = blockIdx.x;
    int eff = idx >> 2;
    int kind = idx & 3;
    if (eff >= eff_layers) return;
    int dim = (kind < 2) ? kv_dim : h_dim;
    int b = blockIdx.z;
    if (b >= desc.n) return;
    int slot = desc.slots[b];
    if (slot < 0) return;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const uint64_t* src = (const uint64_t*)(((const __nv_bfloat16*)d_multi[idx]) + ((size_t)slot * dim + i) * 4);
    uint64_t* dst = (uint64_t*)(((__nv_bfloat16*)d_snap[idx]) + ((size_t)slot * dim + i) * 4);
    *dst = *src;
}

__global__ void k_batch_conv_restore_replay_all(
    void* const* __restrict__ d_multi,
    void* const* __restrict__ d_snap,
    void* const* __restrict__ d_verify,
    int eff_layers, int kv_dim, int h_dim,
    BatchConvDesc16 desc)
{
    int idx = blockIdx.x;
    int eff = idx >> 2;
    int kind = idx & 3;
    if (eff >= eff_layers) return;
    int dim = (kind < 2) ? kv_dim : h_dim;
    int b = blockIdx.z;
    if (b >= desc.n) return;
    int slot = desc.slots[b];
    if (slot < 0) return;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= dim) return;

    __nv_bfloat16* st = ((__nv_bfloat16*)d_multi[idx]) + ((size_t)slot * dim + i) * 4;
    const __nv_bfloat16* sn = ((const __nv_bfloat16*)d_snap[idx]) + ((size_t)slot * dim + i) * 4;
    const __nv_bfloat16* vx = (const __nv_bfloat16*)d_verify[idx];

    __nv_bfloat16 s0 = sn[0], s1 = sn[1], s2 = sn[2], s3 = sn[3];
    int beg = desc.starts[b];
    int keep = desc.keeps[b];
    for (int t = 0; t < keep; ++t) {
        s0 = s1; s1 = s2; s2 = s3;
        s3 = vx[(size_t)(beg + t) * dim + i];
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
}

extern "C" int spark_plug_batch_conv_init(
    int eff_layers, int max_slots, int max_t, int kv_dim, int h_dim,
    void* const* h_multi)
{
    if (eff_layers <= 0 || max_slots <= 0 || max_t <= 0) return -1;
    if (g_bconv.ready) return 0;
    int n4 = eff_layers * 4;
    g_bconv.h_snap.assign(n4, nullptr);
    g_bconv.h_verify.assign(n4, nullptr);
    for (int idx = 0; idx < n4; ++idx) {
        int dim = ((idx & 3) < 2) ? kv_dim : h_dim;
        cudaMalloc(&g_bconv.h_snap[idx], (size_t)max_slots * dim * 4 * sizeof(__nv_bfloat16));
        cudaMalloc(&g_bconv.h_verify[idx], (size_t)max_t * dim * sizeof(__nv_bfloat16));
    }
    cudaMalloc(&g_bconv.d_multi, (size_t)n4 * sizeof(void*));
    cudaMalloc(&g_bconv.d_snap, (size_t)n4 * sizeof(void*));
    cudaMalloc(&g_bconv.d_verify, (size_t)n4 * sizeof(void*));
    cudaMemcpy(g_bconv.d_multi, h_multi, (size_t)n4 * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(g_bconv.d_snap, g_bconv.h_snap.data(), (size_t)n4 * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(g_bconv.d_verify, g_bconv.h_verify.data(), (size_t)n4 * sizeof(void*), cudaMemcpyHostToDevice);
    g_bconv.eff_layers = eff_layers;
    g_bconv.max_slots = max_slots;
    g_bconv.max_t = max_t;
    g_bconv.kv_dim = kv_dim;
    g_bconv.h_dim = h_dim;
    g_bconv.ready = true;
    return (int)cudaGetLastError();
}

extern "C" void* spark_plug_batch_conv_verify_ptr(int eff_idx, int kind) {
    int idx = eff_idx * 4 + kind;
    if (!g_bconv.ready || idx < 0 || idx >= (int)g_bconv.h_verify.size()) return nullptr;
    return g_bconv.h_verify[idx];
}

extern "C" int spark_plug_batch_conv_snapshot(
    const int32_t* slots, int n, cudaStream_t stream)
{
    if (!g_bconv.ready || n <= 0 || n > 16) return -1;
    BatchConvDesc16 desc{};
    desc.n = n;
    for (int i = 0; i < n; ++i) desc.slots[i] = slots[i];
    int max_dim = (g_bconv.h_dim > g_bconv.kv_dim) ? g_bconv.h_dim : g_bconv.kv_dim;
    k_batch_conv_snapshot_all<<<dim3(g_bconv.eff_layers * 4, (max_dim + 255) / 256, n), 256, 0, stream>>>(
        g_bconv.d_multi, g_bconv.d_snap, g_bconv.eff_layers, g_bconv.kv_dim, g_bconv.h_dim, desc);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_batch_conv_restore_replay(
    const int32_t* slots, const int32_t* starts, const int32_t* keeps, int n, cudaStream_t stream)
{
    if (!g_bconv.ready || n <= 0 || n > 16) return -1;
    BatchConvDesc16 desc{};
    desc.n = n;
    for (int i = 0; i < n; ++i) {
        desc.slots[i] = slots[i];
        desc.starts[i] = starts[i];
        desc.keeps[i] = keeps[i];
    }
    int max_dim = (g_bconv.h_dim > g_bconv.kv_dim) ? g_bconv.h_dim : g_bconv.kv_dim;
    k_batch_conv_restore_replay_all<<<dim3(g_bconv.eff_layers * 4, (max_dim + 255) / 256, n), 256, 0, stream>>>(
        g_bconv.d_multi, g_bconv.d_snap, g_bconv.d_verify,
        g_bconv.eff_layers, g_bconv.kv_dim, g_bconv.h_dim, desc);
    return (int)cudaGetLastError();
}

struct BatchConvPathDesc16 {
    int32_t n;
    int32_t slots[16];
    int32_t starts[16];
    int32_t lens[16];
    int8_t  last4[16][4];
};

__global__ void k_batch_conv_restore_replay_paths_all(
    void* const* __restrict__ d_multi,
    void* const* __restrict__ d_snap,
    void* const* __restrict__ d_verify,
    int eff_layers, int kv_dim, int h_dim,
    BatchConvPathDesc16 desc)
{
    int idx = blockIdx.x;
    int eff = idx >> 2;
    int kind = idx & 3;
    if (eff >= eff_layers) return;
    int dim = (kind < 2) ? kv_dim : h_dim;
    int b = blockIdx.z;
    if (b >= desc.n) return;
    int slot = desc.slots[b];
    if (slot < 0) return;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= dim) return;

    const __nv_bfloat16* snap = ((const __nv_bfloat16*)d_snap[idx]) + ((size_t)slot * dim + i) * 4;
    __nv_bfloat16* dst = ((__nv_bfloat16*)d_multi[idx]) + ((size_t)slot * dim + i) * 4;
    const __nv_bfloat16* vx = (const __nv_bfloat16*)d_verify[idx];

    __nv_bfloat16 s0 = snap[0], s1 = snap[1], s2 = snap[2], s3 = snap[3];
    int row0 = desc.starts[b];
    int k_use = desc.lens[b];
    if (k_use > 4) k_use = 4;
    for (int t = 0; t < k_use; ++t) {
        int node = (int)desc.last4[b][t];
        s0 = s1; s1 = s2; s2 = s3;
        s3 = vx[(size_t)(row0 + node) * dim + i];
    }
    dst[0] = s0; dst[1] = s1; dst[2] = s2; dst[3] = s3;
}

extern "C" int spark_plug_batch_conv_restore_replay_paths(
    const int32_t* slots, const int32_t* starts, const int32_t* path_lens, const int32_t* paths_16x16,
    int n, cudaStream_t stream)
{
    if (!g_bconv.ready || n <= 0 || n > 16) return -1;
    BatchConvPathDesc16 desc{};
    desc.n = n;
    for (int i = 0; i < n; ++i) {
        desc.slots[i] = slots[i];
        desc.starts[i] = starts[i];
        int plen = path_lens[i];
        if (plen < 0) plen = 0;
        if (plen > 16) plen = 16;
        desc.lens[i] = plen;
        int k_use = (plen > 4) ? 4 : plen;
        int off = plen - k_use;
        for (int t = 0; t < k_use; ++t) {
            desc.last4[i][t] = (int8_t)paths_16x16[i * 16 + off + t];
        }
    }
    int max_dim = (g_bconv.h_dim > g_bconv.kv_dim) ? g_bconv.h_dim : g_bconv.kv_dim;
    k_batch_conv_restore_replay_paths_all<<<dim3(g_bconv.eff_layers * 4, (max_dim + 255) / 256, n), 256, 0, stream>>>(
        g_bconv.d_multi, g_bconv.d_snap, g_bconv.d_verify,
        g_bconv.eff_layers, g_bconv.kv_dim, g_bconv.h_dim, desc);
    return (int)cudaGetLastError();
}


// =========================================================================
// Spark-only Prefill FlashAttention (pf_attention.cu) Bridge for Paged BF16 KV
// =========================================================================
namespace {

struct SparkPrefillAttnWS {
    __nv_bfloat16* d_swa_k = nullptr;      // [5184, 1024] BF16
    __half*        d_swa_v = nullptr;      // [5184, 1024] FP16
    int32_t*       d_kpos = nullptr;       // [5184]
    int4*          d_bounds = nullptr;     // [144]
    __nv_bfloat16* d_full_k = nullptr;     // [full_cap, 1024] BF16
    __nv_bfloat16* d_full_v = nullptr;     // [full_cap, 1024] BF16
    int            full_cap = 0;
    struct GlobalLayerContig {
        __nv_bfloat16* k = nullptr;
        __nv_bfloat16* v = nullptr;
        int cap = 0;
        int slot_id = -1;
        int valid_len = 0;
    };
    std::unordered_map<const void*, GlobalLayerContig> global_contig;

    static int kv12s_contig_max_l() {
        static const int v = [] {
            const char* e = std::getenv("SPARK_PLUG_PF_KV12S_CONTIG_MAX_L");
            return (e && *e) ? std::atoi(e) : 135168;
        }();
        return v;
    }
    static int kv12s_contig_init_cap() {
        static const int v = [] {
            const char* e = std::getenv("SPARK_PLUG_PF_KV12S_CONTIG_INIT_CAP");
            return (e && *e) ? std::atoi(e) : 135168;
        }();
        return v;
    }
    void release_global_contig() {
        for (auto& kv : global_contig) {
            if (kv.second.k) { cudaFree(kv.second.k); kv.second.k = nullptr; }
            if (kv.second.v) { cudaFree(kv.second.v); kv.second.v = nullptr; }
            kv.second.cap = 0;
            kv.second.slot_id = -1;
            kv.second.valid_len = 0;
        }
    }
    GlobalLayerContig* ensure_global_contig(const void* k_cache, int need_L, int keep_len, cudaStream_t stream) {
        const int max_l = kv12s_contig_max_l();
        if (need_L > max_l) return nullptr;
        auto& gl = global_contig[k_cache];
        if (need_L <= gl.cap) return &gl;
        if (keep_len <= 0 || keep_len > gl.cap) {
            if (gl.k) { cudaFree(gl.k); gl.k = nullptr; }
            if (gl.v) { cudaFree(gl.v); gl.v = nullptr; }
            gl.cap = 0;
            gl.slot_id = -1;
            gl.valid_len = 0;
        }
        int init_c = kv12s_contig_init_cap();
        if (init_c < 16384) init_c = 16384;
        if (init_c > max_l) init_c = max_l;
        int cap = (need_L <= init_c) ? init_c : 16384;
        while (cap < need_L) cap *= 2;
        if (cap > max_l) cap = max_l;
        __nv_bfloat16* nk = nullptr;
        __nv_bfloat16* nv = nullptr;
        auto try_alloc = [&](int c) -> bool {
            nk = nullptr; nv = nullptr;
            if (cudaMalloc(&nk, (size_t)c * 1024 * sizeof(__nv_bfloat16)) != cudaSuccess) {
                cudaGetLastError();
                nk = nullptr;
                return false;
            }
            if (cudaMalloc(&nv, (size_t)c * 1024 * sizeof(__nv_bfloat16)) != cudaSuccess) {
                cudaGetLastError();
                cudaFree(nk);
                nk = nullptr; nv = nullptr;
                return false;
            }
            return true;
        };
        if (!try_alloc(cap)) {
            int min_c = 16384;
            while (min_c < need_L) min_c *= 2;
            if (min_c > max_l) min_c = max_l;
            if (min_c >= cap || !try_alloc(min_c)) return nullptr;
            cap = min_c;
        }
        if (gl.k && gl.v && keep_len > 0 && keep_len <= gl.cap) {
            size_t bytes = (size_t)keep_len * 1024 * sizeof(__nv_bfloat16);
            cudaMemcpyAsync(nk, gl.k, bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(nv, gl.v, bytes, cudaMemcpyDeviceToDevice, stream);
            cudaStreamSynchronize(stream);
        } else {
            gl.slot_id = -1;
            gl.valid_len = 0;
        }
        if (gl.k) cudaFree(gl.k);
        if (gl.v) cudaFree(gl.v);
        gl.k = nk;
        gl.v = nv;
        gl.cap = cap;
        return &gl;
    }
    __nv_bfloat16* d_q_scaled = nullptr;   // [16384, 3072] BF16
    __nv_bfloat16* d_rel_logits = nullptr; // lazily allocated [rel_logits_cap, 24, 1024] BF16
    int            rel_logits_cap = 0;
    std::unordered_map<const void*, __nv_bfloat16*> rel_proj_T_cache;
    std::unordered_map<const void*, float*>         rel_proj_f32_cache;
    std::unordered_map<const void*, __nv_bfloat16*> rel_proj_packed_cache;
    int32_t*       d_id_pt = nullptr;      // dynamically grown identity page table (default 16384 -> 1M tokens)
    int            id_pt_cap = 0;
    int32_t*       d_cu_q = nullptr;       // [2] {0, q_len}
    int32_t*       d_seq_k = nullptr;      // [1] {L}
    bool           ia_attr_set = false;
    bool ready = false;
    const void* swa_ready_k_cache = nullptr;
    int swa_ready_slot = -1;
    int swa_ready_start = -1;
    int swa_ready_len = 0;
    const void* full_ready_k_cache = nullptr;
    int full_ready_slot = -1;
    int full_ready_start = -1;
    int full_ready_len = 0;
    const void* q_log_scaled_ptr = nullptr;
    int q_log_scaled_start = -1;
    int q_log_scaled_len = 0;

    void ensure_base() {
        if (ready) return;
        const size_t swa_rows = 17408;
        cudaMalloc(&d_swa_k, swa_rows * 1024 * sizeof(__nv_bfloat16));
        cudaMalloc(&d_swa_v, swa_rows * 1024 * sizeof(__half));
        cudaMalloc(&d_kpos, swa_rows * sizeof(int32_t));
        cudaMalloc(&d_bounds, 272 * sizeof(int4));
        cudaMalloc(&d_q_scaled, (size_t)16384 * 3072 * sizeof(__nv_bfloat16));
        { const char* es = std::getenv("SPARK_PLUG_INKLING_PF_SWA"); if (es && *es && std::atoi(es) == 0) ensure_rel_logits(8192); }
        ensure_id_pt(16384);
        cudaMalloc(&d_cu_q, 2 * sizeof(int32_t));
        cudaMalloc(&d_seq_k, sizeof(int32_t));
        ready = true;
    }

    bool ensure_id_pt(int need_pages) {
        if (need_pages <= 0) return true;
        if (d_id_pt != nullptr && need_pages <= id_pt_cap) return true;
        int cap = 16384; // covers up to 1,048,576 tokens (64 KB)
        while (cap < need_pages) cap *= 2;
        int32_t* np = nullptr;
        if (cudaMalloc(&np, (size_t)cap * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        std::vector<int32_t> h_pt((size_t)cap);
        for (int i = 0; i < cap; ++i) h_pt[i] = i;
        if (cudaMemcpy(np, h_pt.data(), (size_t)cap * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(np);
            return false;
        }
        if (d_id_pt) cudaFree(d_id_pt);
        d_id_pt = np;
        id_pt_cap = cap;
        return true;
    }

    bool ensure_rel_logits(int need_q) {
        int want = std::max(need_q, 8192);
        if (d_rel_logits != nullptr && want <= rel_logits_cap) return true;
        __nv_bfloat16* nr = nullptr;
        if (cudaMalloc(&nr, (size_t)want * 24 * 1024 * sizeof(__nv_bfloat16)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (d_rel_logits) cudaFree(d_rel_logits);
        d_rel_logits = nr;
        rel_logits_cap = want;
        return true;
    }

    bool ensure_full(int need_L) {
        if (need_L <= full_cap) return true;
        int cap = 16384;
        while (cap < need_L) cap *= 2;
        if (cap > 270336 && need_L <= 270336) cap = 270336;
        if (d_full_k) { cudaFree(d_full_k); d_full_k = nullptr; }
        if (d_full_v) { cudaFree(d_full_v); d_full_v = nullptr; }
        full_cap = 0;
        auto try_alloc_full = [&]() -> bool {
            if (cudaMalloc(&d_full_k, (size_t)cap * 1024 * sizeof(__nv_bfloat16)) != cudaSuccess) {
                cudaGetLastError(); d_full_k = nullptr; return false;
            }
            if (cudaMalloc(&d_full_v, (size_t)cap * 1024 * sizeof(__nv_bfloat16)) != cudaSuccess) {
                cudaGetLastError(); cudaFree(d_full_k); d_full_k = nullptr; d_full_v = nullptr; return false;
            }
            return true;
        };
        if (!try_alloc_full()) {
            release_global_contig();
            if (!try_alloc_full()) return false;
        }
        full_cap = cap;
        return true;
    }
};

static SparkPrefillAttnWS g_pf_attn;

template <bool V_FP16>
__global__ void k_gather_paged_kv_rows(
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ slot_bt,
    int max_bps,
    int p_start,
    int L_eff,
    int L_pad,
    __nv_bfloat16* __restrict__ dst_k,
    void* __restrict__ dst_v,
    int32_t* __restrict__ kpos)
{
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (row >= L_pad) return;
    if (kpos && tid == 0) {
        kpos[row] = (row < L_eff) ? (p_start + row) : -1;
    }
    if (row >= L_eff) return;
    int pos = p_start + row;
    int log_blk = pos >> 4;
    int blk = (pos >= 0 && log_blk < max_bps) ? slot_bt[log_blk] : -1;
    if (blk < 0) {
        if (kpos && tid == 0) kpos[row] = -1;
        return;
    }
    int off = pos & 15;
    size_t src_row = ((size_t)blk * 16 + off) * 1024;
    size_t dst_row = (size_t)row * 1024;

    uint4 kv = reinterpret_cast<const uint4*>(k_cache + src_row)[tid];
    reinterpret_cast<uint4*>(dst_k + dst_row)[tid] = kv;

    uint4 vv = reinterpret_cast<const uint4*>(v_cache + src_row)[tid];
    if constexpr (V_FP16) {
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        uint4 hv;
        __half2* h2 = reinterpret_cast<__half2*>(&hv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(b2[i]);
            h2[i] = __float22half2_rn(f);
        }
        reinterpret_cast<uint4*>(reinterpret_cast<__half*>(dst_v) + dst_row)[tid] = hv;
    } else {
        reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(dst_v) + dst_row)[tid] = vv;
    }
}

static inline bool spark_global_kv12s_enabled() {
    static const bool enabled = [] {
        const char* e = std::getenv("SPARK_PLUG_GLOBAL_KV12S");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return enabled;
}

// 64 threads/CTA = 2 warps = 16 heads (0..7 K, 8..15 V) x 4 consecutive lanes/head (-25% DRAM!)
__global__ void k_gather_paged_kv12s_rows(
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ slot_bt,
    int max_bps,
    int p_start,
    int L_eff,
    __nv_bfloat16* __restrict__ dst_k,
    __nv_bfloat16* __restrict__ dst_v)
{
    int row = (int)blockIdx.x;
    if (row >= L_eff) return;
    int tid = (int)threadIdx.x; // 0..63
    int is_v = tid >> 5;        // 0=K (warp 0), 1=V (warp 1)
    int kvh  = (tid & 31) >> 2; // 0..7
    int q4   = tid & 3;         // 0..3
    int pos = p_start + row;
    int log_blk = pos >> 4;
    int blk = (pos >= 0 && log_blk < max_bps) ? slot_bt[log_blk] : -1;
    bool ok = (blk >= 0);
    const uint8_t* cache_u8 = (const uint8_t*)(is_v ? v_cache : k_cache);
    const uint8_t* tok_base = ok ? (cache_u8 + ((size_t)blk * 16 + (pos & 15)) * 2048) : nullptr;
    auto r = spark_plug_kv12s::load_lane4_regs(tok_base, kvh, q4, ok);
    uint4 out4[4];
    spark_plug_kv12s::unpack_lane4_regs(r, q4, out4);
    __nv_bfloat16* dst = is_v ? dst_v : dst_k;
    uint4* dp = reinterpret_cast<uint4*>(dst + (size_t)row * 1024 + kvh * 128);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        dp[q4 * 4 + c] = out4[c];
    }
}

__global__ void k_scale_q_log_bf16(
    const __nv_bfloat16* __restrict__ q_in,
    __nv_bfloat16* __restrict__ q_out,
    int T, int start_pos, int n_floor, float alpha)
{
    int t = (int)blockIdx.y;
    int idx = ((int)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (t >= T || idx >= 3072) return;
    int cur_seq_len = start_pos + t + 1;
    float sc = (cur_seq_len > n_floor) ? (1.0f + alpha * logf((float)cur_seq_len / (float)n_floor)) : 1.0f;
    size_t off = (size_t)t * 3072 + idx;
    __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(q_in + off);
    float2 f = __bfloat1622float2(v);
    f.x *= sc; f.y *= sc;
    *reinterpret_cast<__nv_bfloat162*>(q_out + off) = __float22bfloat162_rn(f);
}

__global__ void k_transpose_rel_proj_bf16_to_t(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 16 * 1024) {
        int c = idx / 1024;
        int d = idx % 1024;
        dst[d * 16 + c] = src[c * 1024 + d];
    }
}

} // namespace


template <bool IS_DYN, bool WRITE_SWA, bool WRITE_FULL, bool KV12S = false, bool SWA_V_BF16 = false, bool APPLY_LOG_N = WRITE_FULL>
__global__ void k_spark_pf_attn_prep_bf16(
    __nv_bfloat16* __restrict__ q,               // [T, 24, 128] in-place
    const __nv_bfloat16* __restrict__ q_scale,   // [24, 128] nullable
    __nv_bfloat16* __restrict__ r,               // [T, 24, 16] in-place
    const __nv_bfloat16* __restrict__ r_scale,   // [24, 16] nullable
    const __nv_bfloat16* __restrict__ k_raw,     // [T, 8, 128] read-only
    const __nv_bfloat16* __restrict__ v_raw,     // [T, 8, 128] read-only
    const __nv_bfloat16* __restrict__ k_sconv,   // [1024, 4]
    const __nv_bfloat16* __restrict__ v_sconv,   // [1024, 4]
    const __nv_bfloat16* __restrict__ k_dyn,     // [T, 32] nullable (IS_DYN)
    const __nv_bfloat16* __restrict__ v_dyn,     // [T, 32] nullable (IS_DYN)
    const __nv_bfloat16* __restrict__ k_state,   // [max_slots, 1024, 4]
    const __nv_bfloat16* __restrict__ v_state,   // [max_slots, 1024, 4]
    __nv_bfloat16* __restrict__ k_cache,         // paged [num_blks, 16, 1024]
    __nv_bfloat16* __restrict__ v_cache,         // paged [num_blks, 16, 1024]
    const int32_t* __restrict__ slot_bt,         // [max_bps]
    __nv_bfloat16* __restrict__ dst_swa_k,       // [5184, 1024] BF16 (WRITE_SWA)
    __half* __restrict__ dst_swa_v,              // [5184, 1024] FP16 (WRITE_SWA)
    int32_t* __restrict__ dst_kpos,              // [5184] (WRITE_SWA)
    __nv_bfloat16* __restrict__ dst_full_k,      // [full_cap, 1024] BF16 (WRITE_FULL)
    __nv_bfloat16* __restrict__ dst_full_v,      // [full_cap, 1024] BF16 (WRITE_FULL)
    int slot_id, int start_pos, int T, int max_bps, int pre_len, int L_pad,
    float qk_clip, float rel_clip, float v_eps,
    int log_n_floor, float log_alpha)
{
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int pos = start_pos + t;

    // 1. Q: scale + L2 clip (+ fused log_n scaling for full attention!)
    float q_log_sc = 1.0f;
    if constexpr (APPLY_LOG_N) {
        int cur_seq_len = pos + 1;
        if (log_n_floor > 0 && log_alpha != 0.0f && cur_seq_len > log_n_floor) {
            q_log_sc = 1.0f + log_alpha * logf((float)cur_seq_len / (float)log_n_floor);
        }
    }
#pragma unroll
    for (int qh = wid; qh < 24; qh += 8) {
        uint2* q_row = reinterpret_cast<uint2*>(q + ((size_t)t * 24 + qh) * 128);
        uint2 raw = q_row[lane];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        if (q_scale) {
            uint2 sr = __ldg(reinterpret_cast<const uint2*>(q_scale + (size_t)qh * 128) + lane);
            float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.x));
            float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sr.y));
            f0.x *= s0.x; f0.y *= s0.y; f1.x *= s1.x; f1.y *= s1.y;
        }
        float ss = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        float norm = sqrtf(ss + 1e-12f);
        float mult = ((norm > qk_clip) ? (qk_clip / (norm + 1e-6f)) : 1.0f);
        if constexpr (APPLY_LOG_N) {
            // Round to BF16 after clip then apply log_n scale (exact match to separate clip + k_scale_q_log_bf16!)
            if (q_log_sc != 1.0f) {
                __nv_bfloat162 c0 = __floats2bfloat162_rn(f0.x * mult, f0.y * mult);
                __nv_bfloat162 c1 = __floats2bfloat162_rn(f1.x * mult, f1.y * mult);
                float2 g0 = __bfloat1622float2(c0);
                float2 g1 = __bfloat1622float2(c1);
                __nv_bfloat162 o0 = __floats2bfloat162_rn(g0.x * q_log_sc, g0.y * q_log_sc);
                __nv_bfloat162 o1 = __floats2bfloat162_rn(g1.x * q_log_sc, g1.y * q_log_sc);
                q_row[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
            } else {
                __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x * mult, f0.y * mult);
                __nv_bfloat162 o1 = __floats2bfloat162_rn(f1.x * mult, f1.y * mult);
                q_row[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
            }
        } else {
            __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x * mult, f0.y * mult);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(f1.x * mult, f1.y * mult);
            q_row[lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
        }
    }

    // 2. R: scale + L2 clip (24 heads x 16 dim)
    if (lane < 16) {
#pragma unroll
        for (int qh = wid; qh < 24; qh += 8) {
            __nv_bfloat16* r_row = r + ((size_t)t * 24 + qh) * 16;
            float val = __bfloat162float(r_row[lane]);
            if (r_scale) val *= __bfloat162float(__ldg(r_scale + (size_t)qh * 16 + lane));
            float ss = val * val;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) ss += __shfl_xor_sync(0x0000ffffu, ss, off);
            float norm = sqrtf(ss + 1e-12f);
            float mult = (norm > rel_clip) ? (rel_clip / (norm + 1e-6f)) : 1.0f;
            r_row[lane] = __float2bfloat16_rn(val * mult);
        }
    }

    // Paged destination offset for this token
    const int log_blk = pos >> 4;
    const int blk_id = (log_blk < max_bps) ? slot_bt[log_blk] : -1;
    const int blk_off = pos & 15;
    const int kvh = wid;
    const int ch_base = kvh * 128 + lane * 4;

    auto load_kv4 = [&](const __nv_bfloat16* raw_buf, const __nv_bfloat16* st_buf, int tt, float dst[4]) {
        if (tt >= 0) {
            uint2 u = *reinterpret_cast<const uint2*>(raw_buf + (size_t)tt * 1024 + ch_base);
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y;
        } else {
            int st_idx = 4 + tt; // 1, 2, or 3
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dst[i] = __bfloat162float(st_buf[((size_t)slot_id * 1024 + ch_base + i) * 4 + st_idx]);
            }
        }
    };

    auto apply_conv4 = [&](const __nv_bfloat16* raw_buf, const __nv_bfloat16* st_buf,
                           const __nv_bfloat16* w_buf, const __nv_bfloat16* dyn_buf, float out4[4]) {
        float x0[4], x1[4], x2[4], x3[4];
        load_kv4(raw_buf, st_buf, t - 3, x0);
        load_kv4(raw_buf, st_buf, t - 2, x1);
        load_kv4(raw_buf, st_buf, t - 1, x2);
        load_kv4(raw_buf, st_buf, t,     x3);
        if constexpr (IS_DYN) {
            const __nv_bfloat16* dw = dyn_buf + (size_t)t * 32 + kvh * 4;
            float d0 = __bfloat162float(dw[0]);
            float d1 = __bfloat162float(dw[1]);
            float d2 = __bfloat162float(dw[2]);
            float d3 = __bfloat162float(dw[3]);
            constexpr float kInv3 = 1.0f / 3.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint2 wu = __ldg(reinterpret_cast<const uint2*>(w_buf + (size_t)(ch_base + i) * 4));
                float ws3 = __uint_as_float(wu.x << 16);
                float ws2 = __uint_as_float(wu.x & 0xffff0000u);
                float ws1 = __uint_as_float(wu.y << 16);
                float ws0 = __uint_as_float(wu.y & 0xffff0000u);
                float acc = (ws0 + d0) * x3[i] + (ws1 + d1) * x2[i] + (ws2 + d2) * x1[i] + (ws3 + d3) * x0[i];
                out4[i] = __bfloat162float(__float2bfloat16_rn((acc + x3[i]) * kInv3));
            }
        } else {
            constexpr float kSc = 0.44721359549995793f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint2 wu = __ldg(reinterpret_cast<const uint2*>(w_buf + (size_t)(ch_base + i) * 4));
                float w0 = __uint_as_float(wu.x << 16);
                float w1 = __uint_as_float(wu.x & 0xffff0000u);
                float w2 = __uint_as_float(wu.y << 16);
                float w3 = __uint_as_float(wu.y & 0xffff0000u) + 1.0f;
                out4[i] = __bfloat162float(__float2bfloat16_rn((x0[i]*w0 + x1[i]*w1 + x2[i]*w2 + x3[i]*w3) * kSc));
            }
        }
    };

    // 3. K: 4-tap conv + L2 clip + paged write (+ SWA / Full direct write!)
    {
        float kv[4];
        apply_conv4(k_raw, k_state, k_sconv, k_dyn, kv);
        float ss = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        float norm = sqrtf(ss + 1e-12f);
        float mult = (norm > qk_clip) ? (qk_clip / (norm + 1e-6f)) : 1.0f;
        __nv_bfloat162 o0 = __floats2bfloat162_rn(kv[0] * mult, kv[1] * mult);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(kv[2] * mult, kv[3] * mult);
        uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
        if (blk_id >= 0) {
            if constexpr (KV12S) {
                uint8_t* tok_base = reinterpret_cast<uint8_t*>(k_cache) + ((size_t)blk_id * 16 + blk_off) * 2048;
                spark_plug_kv12s::pack_head_warp(packed, tok_base, kvh);
            } else {
                *reinterpret_cast<uint2*>(k_cache + (((size_t)blk_id * 16 + blk_off) * 1024 + ch_base)) = packed;
            }
        }
        if constexpr (WRITE_SWA) {
            *reinterpret_cast<uint2*>(dst_swa_k + (size_t)(pre_len + t) * 1024 + ch_base) = packed;
        }
        if constexpr (WRITE_FULL) {
            *reinterpret_cast<uint2*>(dst_full_k + (size_t)(start_pos + t) * 1024 + ch_base) = packed;
        }
    }

    // 4. V: 4-tap conv + RMSNorm + paged write (+ SWA FP16 / Full BF16 direct write!)
    {
        float vv[4];
        apply_conv4(v_raw, v_state, v_sconv, v_dyn, vv);
        float ss = vv[0]*vv[0] + vv[1]*vv[1] + vv[2]*vv[2] + vv[3]*vv[3];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        float mult = rsqrtf(ss * (1.0f / 128.0f) + v_eps);
        __nv_bfloat162 o0 = __floats2bfloat162_rn(vv[0] * mult, vv[1] * mult);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(vv[2] * mult, vv[3] * mult);
        uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
        if (blk_id >= 0) {
            if constexpr (KV12S) {
                uint8_t* tok_base = reinterpret_cast<uint8_t*>(v_cache) + ((size_t)blk_id * 16 + blk_off) * 2048;
                spark_plug_kv12s::pack_head_warp(packed, tok_base, kvh);
            } else {
                *reinterpret_cast<uint2*>(v_cache + (((size_t)blk_id * 16 + blk_off) * 1024 + ch_base)) = packed;
            }
        }
        if constexpr (WRITE_SWA) {
            if constexpr (SWA_V_BF16) {
                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(dst_swa_v) + (size_t)(pre_len + t) * 1024 + ch_base) = packed;
            } else {
                // Match k_gather_paged_kv_rows<true>: BF16 -> FP16 conversion
                float2 f0 = __bfloat1622float2(o0);
                float2 f1 = __bfloat1622float2(o1);
                __half2 h0 = __float22half2_rn(f0);
                __half2 h1 = __float22half2_rn(f1);
                uint2 hpacked = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
                *reinterpret_cast<uint2*>(dst_swa_v + (size_t)(pre_len + t) * 1024 + ch_base) = hpacked;
            }
        }
        if constexpr (WRITE_FULL) {
            *reinterpret_cast<uint2*>(dst_full_v + (size_t)(start_pos + t) * 1024 + ch_base) = packed;
        }
    }

    if constexpr (WRITE_SWA) {
        if (tid == 0) dst_kpos[pre_len + t] = pos;
        if (t == T - 1) {
            int L_eff = pre_len + T;
            if (L_eff + tid < L_pad) dst_kpos[L_eff + tid] = -1;
        }
    }
}

__global__ void k_spark_pf_update_kv_conv_states(
    __nv_bfloat16* __restrict__ k_state,
    __nv_bfloat16* __restrict__ v_state,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_raw,
    int slot_id, int T)
{
    int i = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1024) return;
    __nv_bfloat16* ks = k_state + ((size_t)slot_id * 1024 + i) * 4;
    __nv_bfloat16* vs = v_state + ((size_t)slot_id * 1024 + i) * 4;
    if (T >= 4) {
        for (int k = 0; k < 4; ++k) {
            ks[k] = k_raw[(size_t)(T - 4 + k) * 1024 + i];
            vs[k] = v_raw[(size_t)(T - 4 + k) * 1024 + i];
        }
    } else {
        for (int k = 0; k < 4 - T; ++k) { ks[k] = ks[k + T]; vs[k] = vs[k + T]; }
        for (int k = 0; k < T; ++k) {
            ks[4 - T + k] = k_raw[(size_t)k * 1024 + i];
            vs[4 - T + k] = v_raw[(size_t)k * 1024 + i];
        }
    }
}

static bool spark_inkling_pf_swa_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("SPARK_PLUG_INKLING_PF_SWA");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return en;
}

static bool spark_inkling_pf_kv12s_direct_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("SPARK_PLUG_INKLING_PF_KV12S_DIRECT");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return en;
}

static bool spark_inkling_pf_swa_direct_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("SPARK_PLUG_INKLING_PF_SWA_DIRECT");
        return e && *e && std::atoi(e) != 0;
    }();
    return en;
}

static bool spark_inkling_pf_global_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("SPARK_PLUG_INKLING_PF_GLOBAL");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return en;
}

static bool spark_pf_kv12s_contig_cache_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("SPARK_PLUG_PF_KV12S_CONTIG_CACHE");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return en;
}

static bool spark_inkling_pf_bf16_direct_enabled() {
    static const bool en = [] {
        const char* e = std::getenv("SPARK_PLUG_INKLING_PF_BF16_DIRECT");
        return spark_inkling_pf_global_enabled() && e && *e && std::atoi(e) != 0;
    }();
    return en;
}

static bool spark_use_direct_kv12s_for_L(int L) {
    if (!spark_global_kv12s_enabled() || !spark_inkling_pf_global_enabled()) return false;
    if (spark_inkling_pf_kv12s_direct_enabled()) return true;
    if (!spark_pf_kv12s_contig_cache_enabled()) return true;
    static const int direct_from = [] {
        const char* e = std::getenv("SPARK_PLUG_PF_KV12S_DIRECT_FROM_L");
        return (e && *e) ? std::atoi(e) : 270336;
    }();
    return L > direct_from;
}

static bool spark_use_direct_bf16_for_L(int L) {
    (void)L;
    if (spark_global_kv12s_enabled() || !spark_inkling_pf_global_enabled()) return false;
    if (spark_inkling_pf_bf16_direct_enabled()) return true;
    // Direct paged BF16 avoids 1-4 GiB contiguous buffer allocation and extra gather traffic up to 1M tokens.
    return true;
}

extern "C" int spark_plug_pf_attn_prep_bf16(
    void* q, const void* q_scale,
    void* r, const void* r_scale,
    const void* k_raw, const void* v_raw,
    const void* k_sconv, const void* v_sconv,
    const void* k_dyn, const void* v_dyn,
    void* k_state, void* v_state,
    void* k_cache, void* v_cache,
    const int32_t* block_tables,
    int slot_id, int start_pos, int T, int max_bps, int swa_window,
    float qk_clip, float rel_clip, float v_eps,
    int log_n_floor, float log_alpha,
    cudaStream_t stream)
{
    if (T <= 0 || T > 16384 || slot_id < 0 || start_pos < 0) return -1;
    try {
        g_pf_attn.ensure_base();
        const int32_t* slot_bt = block_tables + (size_t)slot_id * max_bps;
        const bool is_dyn = (k_dyn != nullptr && v_dyn != nullptr);
        g_pf_attn.swa_ready_k_cache = nullptr;
        g_pf_attn.full_ready_k_cache = nullptr;
        g_pf_attn.q_log_scaled_ptr = nullptr;

        if (swa_window == 1024) {
            int pre_len = (start_pos < 1023) ? start_pos : 1023;
            int L_eff = pre_len + T;
            int L_pad = ((L_eff + 63) / 64) * 64;
            if (L_pad > 17408) return -2;
            const bool swa_bf16 = spark_inkling_pf_swa_enabled();
            const bool swa_direct = swa_bf16 && spark_inkling_pf_swa_direct_enabled();
            if (is_dyn) {
                if (swa_direct) {
                    k_spark_pf_attn_prep_bf16<true, false, false, false, false, false><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        (const __nv_bfloat16*)k_dyn, (const __nv_bfloat16*)v_dyn,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else if (swa_bf16) {
                    k_spark_pf_attn_prep_bf16<true, true, false, false, true><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        (const __nv_bfloat16*)k_dyn, (const __nv_bfloat16*)v_dyn,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        g_pf_attn.d_swa_k, g_pf_attn.d_swa_v, g_pf_attn.d_kpos, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, pre_len, L_pad,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else {
                    k_spark_pf_attn_prep_bf16<true, true, false, false, false><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        (const __nv_bfloat16*)k_dyn, (const __nv_bfloat16*)v_dyn,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        g_pf_attn.d_swa_k, g_pf_attn.d_swa_v, g_pf_attn.d_kpos, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, pre_len, L_pad,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                }
            } else {
                if (swa_direct) {
                    k_spark_pf_attn_prep_bf16<false, false, false, false, false, false><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        nullptr, nullptr,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else if (swa_bf16) {
                    k_spark_pf_attn_prep_bf16<false, true, false, false, true><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        nullptr, nullptr,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        g_pf_attn.d_swa_k, g_pf_attn.d_swa_v, g_pf_attn.d_kpos, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, pre_len, L_pad,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else {
                    k_spark_pf_attn_prep_bf16<false, true, false, false, false><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        nullptr, nullptr,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        g_pf_attn.d_swa_k, g_pf_attn.d_swa_v, g_pf_attn.d_kpos, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, pre_len, L_pad,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                }
            }
            g_pf_attn.swa_ready_k_cache = k_cache;
            g_pf_attn.swa_ready_slot = slot_id;
            g_pf_attn.swa_ready_start = start_pos;
            g_pf_attn.swa_ready_len = T;
        } else if (swa_window == 0) {
            int L = start_pos + T;
            const bool kv12s = spark_global_kv12s_enabled();
            const bool kv12s_direct = spark_use_direct_kv12s_for_L(L);
            const bool bf16_direct = spark_use_direct_bf16_for_L(L);
            const bool use_kv12s_cache = spark_pf_kv12s_contig_cache_enabled();
            __nv_bfloat16* dst_fk = nullptr;
            __nv_bfloat16* dst_fv = nullptr;
            if (!kv12s_direct && !bf16_direct) {
                SparkPrefillAttnWS::GlobalLayerContig* gl = nullptr;
                if (kv12s && use_kv12s_cache && L <= SparkPrefillAttnWS::kv12s_contig_max_l()) {
                    auto it_g = g_pf_attn.global_contig.find(k_cache);
                    int keep = (it_g != g_pf_attn.global_contig.end() && it_g->second.slot_id == slot_id && it_g->second.valid_len == start_pos) ? start_pos : 0;
                    gl = g_pf_attn.ensure_global_contig(k_cache, L, keep, stream);
                }
                if (gl) {
                    dst_fk = gl->k;
                    dst_fv = gl->v;
                    if (start_pos == 0 || (gl->slot_id == slot_id && gl->valid_len == start_pos)) {
                        gl->slot_id = slot_id;
                        gl->valid_len = L;
                    } else {
                        gl->slot_id = slot_id;
                        gl->valid_len = -1;
                    }
                } else {
                    if (!g_pf_attn.ensure_full(L)) return -3;
                    dst_fk = g_pf_attn.d_full_k;
                    dst_fv = g_pf_attn.d_full_v;
                }
            }
            if (is_dyn) {
                if (bf16_direct) {
                    k_spark_pf_attn_prep_bf16<true, false, false, false, false, true><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        (const __nv_bfloat16*)k_dyn, (const __nv_bfloat16*)v_dyn,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else if (kv12s && kv12s_direct) {
                    k_spark_pf_attn_prep_bf16<true, false, false, true, false, true><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        (const __nv_bfloat16*)k_dyn, (const __nv_bfloat16*)v_dyn,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else if (kv12s) {
                    k_spark_pf_attn_prep_bf16<true, false, true, true><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        (const __nv_bfloat16*)k_dyn, (const __nv_bfloat16*)v_dyn,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, dst_fk, dst_fv,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else {
                    k_spark_pf_attn_prep_bf16<true, false, true, false><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        (const __nv_bfloat16*)k_dyn, (const __nv_bfloat16*)v_dyn,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, dst_fk, dst_fv,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                }
            } else {
                if (bf16_direct) {
                    k_spark_pf_attn_prep_bf16<false, false, false, false, false, true><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        nullptr, nullptr,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else if (kv12s && kv12s_direct) {
                    k_spark_pf_attn_prep_bf16<false, false, false, true, false, true><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        nullptr, nullptr,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, nullptr, nullptr,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else if (kv12s) {
                    k_spark_pf_attn_prep_bf16<false, false, true, true><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        nullptr, nullptr,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, dst_fk, dst_fv,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                } else {
                    k_spark_pf_attn_prep_bf16<false, false, true, false><<<T, 256, 0, stream>>>(
                        (__nv_bfloat16*)q, (const __nv_bfloat16*)q_scale,
                        (__nv_bfloat16*)r, (const __nv_bfloat16*)r_scale,
                        (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
                        (const __nv_bfloat16*)k_sconv, (const __nv_bfloat16*)v_sconv,
                        nullptr, nullptr,
                        (const __nv_bfloat16*)k_state, (const __nv_bfloat16*)v_state,
                        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, slot_bt,
                        nullptr, nullptr, nullptr, dst_fk, dst_fv,
                        slot_id, start_pos, T, max_bps, 0, 0,
                        qk_clip, rel_clip, v_eps, log_n_floor, log_alpha);
                }
            }
            g_pf_attn.full_ready_k_cache = k_cache;
            g_pf_attn.full_ready_slot = slot_id;
            g_pf_attn.full_ready_start = start_pos;
            g_pf_attn.full_ready_len = T;
            g_pf_attn.q_log_scaled_ptr = q;
            g_pf_attn.q_log_scaled_start = start_pos;
            g_pf_attn.q_log_scaled_len = T;
        } else {
            return -4;
        }
        k_spark_pf_update_kv_conv_states<<<4, 256, 0, stream>>>(
            (__nv_bfloat16*)k_state, (__nv_bfloat16*)v_state,
            (const __nv_bfloat16*)k_raw, (const __nv_bfloat16*)v_raw,
            slot_id, T);
        return (int)cudaGetLastError();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_pf_attn_prep_bf16 error: %s\n", e.what());
        return -5;
    }
}

__global__ void k_set_ia_single_seq(int32_t* cu_q, int32_t* seq_k, int q_len, int L) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        cu_q[0] = 0;
        cu_q[1] = q_len;
        seq_k[0] = L;
    }
}

extern "C" int spark_plug_prefill_attn_seq_bf16(
    const void* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_tables,
    int slot_id,
    int start_pos,
    int q_len,
    const void* r,
    const void* rel_proj_bf16,
    const float* sink_f32,
    void* out,
    int max_bps,
    int swa_window,
    int log_n_floor,
    float log_alpha,
    const void* gate_opt,
    cudaStream_t stream)
{
    if (q_len <= 0 || q_len > 16384 || slot_id < 0 || start_pos < 0) return -1;
    try {
        g_pf_attn.ensure_base();
        const int32_t* slot_bt = block_tables + (size_t)slot_id * max_bps;

        if (swa_window == 1024) {
            int pre_len = (start_pos < 1023) ? start_pos : 1023;
            int p_start = start_pos - pre_len;
            int L_eff = pre_len + q_len;
            int L_pad = ((L_eff + 63) / 64) * 64;
            if (L_pad > 17408) return -2;

            auto it = g_pf_attn.rel_proj_T_cache.find(rel_proj_bf16);
            __nv_bfloat16* rp_t = nullptr;
            if (it == g_pf_attn.rel_proj_T_cache.end()) {
                cudaMalloc(&rp_t, 1024 * 16 * sizeof(__nv_bfloat16));
                k_transpose_rel_proj_bf16_to_t<<<(16 * 1024 + 255) / 256, 256, 0, stream>>>(
                    (const __nv_bfloat16*)rel_proj_bf16, rp_t);
                g_pf_attn.rel_proj_T_cache[rel_proj_bf16] = rp_t;
            } else {
                rp_t = it->second;
            }

            const bool swa_pre_ready = (g_pf_attn.swa_ready_k_cache == k_cache &&
                g_pf_attn.swa_ready_slot == slot_id && g_pf_attn.swa_ready_start == start_pos &&
                g_pf_attn.swa_ready_len == q_len);
            g_pf_attn.swa_ready_k_cache = nullptr;
            if (spark_inkling_pf_swa_enabled()) {
                static const bool use_swa_direct = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_SWA_DIRECT");
                    return e && *e && std::atoi(e) != 0;
                }();
                if (!use_swa_direct) {
                    if (swa_pre_ready) {
                        if (pre_len > 0) {
                            k_gather_paged_kv_rows<false><<<pre_len, 128, 0, stream>>>(
                                (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                                slot_bt, max_bps, p_start, pre_len, pre_len,
                                g_pf_attn.d_swa_k, g_pf_attn.d_swa_v, nullptr);
                        }
                    } else {
                        k_gather_paged_kv_rows<false><<<L_eff, 128, 0, stream>>>(
                            (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                            slot_bt, max_bps, p_start, L_eff, L_eff,
                            g_pf_attn.d_swa_k, g_pf_attn.d_swa_v, nullptr);
                    }
                }
                auto itp = g_pf_attn.rel_proj_packed_cache.find(rel_proj_bf16);
                __nv_bfloat16* projp = nullptr;
                if (itp == g_pf_attn.rel_proj_packed_cache.end()) {
                    cudaMalloc(&projp, 1025 * 16 * sizeof(__nv_bfloat16));
                    inkling_attn::pack_proj<<<(1025 * 16 + 255) / 256, 256, 0, stream>>>(
                        (const __nv_bfloat16*)rel_proj_bf16, projp, 1024);
                    g_pf_attn.rel_proj_packed_cache[rel_proj_bf16] = projp;
                } else {
                    projp = itp->second;
                }
                static bool swa_ia_attr = false;
                if (!swa_ia_attr) {
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<true, true, 4, false, false, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(4));
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<true, true, 4, false, true, false>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(4));
                    swa_ia_attr = true;
                }
                static const bool fuse_pf_gate = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_FUSE_GATE");
                    return !(e && *e && std::atoi(e) == 0);
                }();
                const void* pf_gate_ptr = gate_opt;
                static const int fuse_gate_min_q = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_FUSE_GATE_MIN_Q");
                    return (e && *e) ? std::max(65, std::atoi(e)) : 1024;
                }();
                const bool do_fuse_gate = fuse_pf_gate && q_len >= fuse_gate_min_q && pf_gate_ptr != nullptr;
                const int L_swa_seq = use_swa_direct ? (start_pos + q_len) : L_eff;
                k_set_ia_single_seq<<<1, 1, 0, stream>>>(g_pf_attn.d_cu_q, g_pf_attn.d_seq_k, q_len, L_swa_seq);
                const int num_pages = (L_eff + 63) / 64;
                inkling_attn::Params ip{};
                ip.q = (const __nv_bfloat16*)q;
                ip.q_st = 3072; ip.q_sh = 128;
                if (use_swa_direct) {
                    ip.k = (const __nv_bfloat16*)k_cache;
                    ip.k_sp = 16 * 1024; ip.k_ss = 1024; ip.k_sh = 128;
                    ip.v = (const __nv_bfloat16*)v_cache;
                    ip.v_sp = 16 * 1024; ip.v_ss = 1024; ip.v_sh = 128;
                    ip.page_table = slot_bt;
                    ip.pt_s = max_bps;
                    ip.page_size = 16;
                    ip.pt_cols = max_bps;
                    ip.num_pages = 1 << 24;
                } else {
                    ip.k = g_pf_attn.d_swa_k;
                    ip.k_sp = 64 * 1024; ip.k_ss = 1024; ip.k_sh = 128;
                    ip.v = reinterpret_cast<const __nv_bfloat16*>(g_pf_attn.d_swa_v);
                    ip.v_sp = 64 * 1024; ip.v_ss = 1024; ip.v_sh = 128;
                    if (!g_pf_attn.ensure_id_pt(num_pages)) return -3;
                    ip.page_table = g_pf_attn.d_id_pt;
                    ip.pt_s = num_pages;
                    ip.page_size = 64;
                    ip.pt_cols = num_pages;
                    ip.num_pages = num_pages;
                }
                ip.cu_q = g_pf_attn.d_cu_q;
                ip.seq_k = g_pf_attn.d_seq_k;
                ip.n_req = 1;
                ip.r = (const __nv_bfloat16*)r;
                ip.r_st = 384; ip.r_sh = 16;
                ip.proj = (const __nv_bfloat16*)rel_proj_bf16;
                ip.projp = projp;
                ip.rel_extent = 1024;
                ip.heads = 24; ip.group = 3;
                ip.total_q = q_len;
                ip.scale = 0.08838834764831845f;
                ip.window_left = 1023;
                ip.sel_mode = 0; ip.sel_keys = 0;
                ip.sink_f32 = sink_f32;
                ip.out_bf16 = (__nv_bfloat16*)out;
                ip.o_st = 3072; ip.o_sh = 128;
                const int tiles = (q_len + 63) / 64;
                if (do_fuse_gate) {
                    ip.gate = (const __nv_bfloat16*)pf_gate_ptr;
                    ip.g_st = 3072;
                    ip.y = (__nv_bfloat16*)out;
                    ip.y_st = 3072;
                    ip.lse = nullptr;
                    inkling_attn::cutlass_inkling_prefill_fwd<true, true, 4, false, true, false>
                        <<<dim3(tiles * 24), 128, inkling_attn::tstage_bytes(4), stream>>>(ip);
                } else {
                    inkling_attn::cutlass_inkling_prefill_fwd<true, true, 4, false, false, true>
                        <<<dim3(tiles * 24), 128, inkling_attn::tstage_bytes(4), stream>>>(ip);
                }
                cudaError_t ce_swa = cudaGetLastError();
                return (ce_swa == cudaSuccess) ? (do_fuse_gate ? 1 : 0) : -(int)ce_swa;
            }
            if (swa_pre_ready) {
                if (pre_len > 0) {
                    k_gather_paged_kv_rows<true><<<pre_len, 128, 0, stream>>>(
                        (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                        slot_bt, max_bps, p_start, pre_len, pre_len,
                        g_pf_attn.d_swa_k, g_pf_attn.d_swa_v, g_pf_attn.d_kpos);
                }
            } else {
                k_gather_paged_kv_rows<true><<<L_pad, 128, 0, stream>>>(
                    (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                    slot_bt, max_bps, p_start, L_eff, L_pad,
                    g_pf_attn.d_swa_k, g_pf_attn.d_swa_v, g_pf_attn.d_kpos);
            }
            ingine::kernels::prefill::key_tile_bounds(g_pf_attn.d_kpos, L_pad, g_pf_attn.d_bounds, stream);

            ingine::kernels::prefill::AttnParams ap{};
            ap.q = (const __nv_bfloat16*)q;
            ap.k = g_pf_attn.d_swa_k;
            ap.v = g_pf_attn.d_swa_v;
            ap.kpos = g_pf_attn.d_kpos;
            ap.bounds = g_pf_attn.d_bounds;
            ap.L = L_pad;
            ap.T = q_len;
            ap.pos0 = start_pos;
            ap.hkv = 8;
            ap.window = 1024;
            ap.rel_query = (const __nv_bfloat16*)r;
            ap.rel_proj = rp_t;
            ap.v_fp16 = true;
            ap.sink_f32_override = sink_f32;
            ap.out = (__nv_bfloat16*)out;
            ingine::kernels::prefill::attention(ap, stream);
            return (int)cudaGetLastError();
        } else if (swa_window == 0) {
            int L = start_pos + q_len;
            const bool kv12s = spark_global_kv12s_enabled();
            const bool kv12s_direct = spark_use_direct_kv12s_for_L(L);
            const bool bf16_direct = spark_use_direct_bf16_for_L(L);
            if (bf16_direct) {
                g_pf_attn.full_ready_k_cache = nullptr;
                const __nv_bfloat16* q_use = (const __nv_bfloat16*)q;
                const bool already_q_scaled = (g_pf_attn.q_log_scaled_ptr == q &&
                    g_pf_attn.q_log_scaled_start == start_pos && g_pf_attn.q_log_scaled_len == q_len);
                g_pf_attn.q_log_scaled_ptr = nullptr;
                if (!already_q_scaled && log_n_floor > 0 && log_alpha != 0.0f && (start_pos + q_len) > log_n_floor) {
                    dim3 g((3072 / 2 + 255) / 256, q_len);
                    k_scale_q_log_bf16<<<g, 256, 0, stream>>>(q_use, g_pf_attn.d_q_scaled, q_len, start_pos, log_n_floor, log_alpha);
                    q_use = g_pf_attn.d_q_scaled;
                }
                auto itp = g_pf_attn.rel_proj_packed_cache.find(rel_proj_bf16);
                __nv_bfloat16* projp = nullptr;
                if (itp == g_pf_attn.rel_proj_packed_cache.end()) {
                    cudaMalloc(&projp, 1025 * 16 * sizeof(__nv_bfloat16));
                    inkling_attn::pack_proj<<<(1025 * 16 + 255) / 256, 256, 0, stream>>>(
                        (const __nv_bfloat16*)rel_proj_bf16, projp, 1024);
                    g_pf_attn.rel_proj_packed_cache[rel_proj_bf16] = projp;
                } else {
                    projp = itp->second;
                }
                if (!g_pf_attn.ia_attr_set) {
                    cudaFuncSetAttribute(inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(4));
                    cudaFuncSetAttribute(inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(8));
                    cudaFuncSetAttribute(inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(4));
                    cudaFuncSetAttribute(inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(8));
                    g_pf_attn.ia_attr_set = true;
                }
                static const int ia_w8_from_b = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_W8_FROM");
                    return (e && *e) ? std::atoi(e) : 16384;
                }();
                static const bool fuse_pf_gate_b = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_FUSE_GATE");
                    return !(e && *e && std::atoi(e) == 0);
                }();
                static const int fuse_gate_min_q_b = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_FUSE_GATE_MIN_Q");
                    return (e && *e) ? std::max(65, std::atoi(e)) : 1024;
                }();
                static const bool w8_fuse_gate_b = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_W8_FUSE_GATE");
                    return e && *e && std::atoi(e) != 0;
                }();
                const bool use_w8_b = (ia_w8_from_b >= 0 && L >= ia_w8_from_b && q_len >= 128);
                const bool do_fuse_gate_b = fuse_pf_gate_b && (!use_w8_b || w8_fuse_gate_b) && q_len >= fuse_gate_min_q_b && gate_opt != nullptr;
                k_set_ia_single_seq<<<1, 1, 0, stream>>>(g_pf_attn.d_cu_q, g_pf_attn.d_seq_k, q_len, L);
                inkling_attn::Params ip{};
                ip.q = q_use;
                ip.q_st = 3072; ip.q_sh = 128;
                ip.k = (const __nv_bfloat16*)k_cache;
                ip.k_sp = 16 * 1024; ip.k_ss = 1024; ip.k_sh = 128;
                ip.v = (const __nv_bfloat16*)v_cache;
                ip.v_sp = 16 * 1024; ip.v_ss = 1024; ip.v_sh = 128;
                ip.page_table = slot_bt;
                ip.pt_s = max_bps;
                ip.cu_q = g_pf_attn.d_cu_q;
                ip.seq_k = g_pf_attn.d_seq_k;
                ip.n_req = 1;
                ip.r = (const __nv_bfloat16*)r;
                ip.r_st = 384; ip.r_sh = 16;
                ip.proj = (const __nv_bfloat16*)rel_proj_bf16;
                ip.projp = projp;
                ip.rel_extent = 1024;
                ip.heads = 24; ip.group = 3; ip.page_size = 16;
                ip.total_q = q_len;
                ip.pt_cols = max_bps;
                ip.num_pages = 1 << 24;
                ip.scale = 0.08838834764831845f;
                ip.window_left = -1;
                ip.sel_mode = 0; ip.sel_keys = 0;
                ip.sink_f32 = sink_f32;
                ip.out_bf16 = (__nv_bfloat16*)out;
                ip.o_st = 3072; ip.o_sh = 128;
                if (do_fuse_gate_b) {
                    ip.gate = (const __nv_bfloat16*)gate_opt;
                    ip.g_st = 3072;
                    ip.y = (__nv_bfloat16*)out;
                    ip.y_st = 3072;
                    if (ia_w8_from_b >= 0 && L >= ia_w8_from_b && q_len >= 128) {
                        const int tiles = (q_len + 127) / 128;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, true, false, false>
                            <<<dim3(tiles * 24), 256, inkling_attn::tstage_bytes(8), stream>>>(ip);
                    } else {
                        const int tiles = (q_len + 63) / 64;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, true, false, false>
                            <<<dim3(tiles * 24), 128, inkling_attn::tstage_bytes(4), stream>>>(ip);
                    }
                    return (int)cudaGetLastError() == 0 ? 1 : -1;
                } else {
                    if (ia_w8_from_b >= 0 && L >= ia_w8_from_b && q_len >= 128) {
                        const int tiles = (q_len + 127) / 128;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, false, true, false>
                            <<<dim3(tiles * 24), 256, inkling_attn::tstage_bytes(8), stream>>>(ip);
                    } else {
                        const int tiles = (q_len + 63) / 64;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, false, true, false>
                            <<<dim3(tiles * 24), 128, inkling_attn::tstage_bytes(4), stream>>>(ip);
                    }
                    return (int)cudaGetLastError();
                }
            }
            if (kv12s_direct) {
                g_pf_attn.full_ready_k_cache = nullptr;
                const __nv_bfloat16* q_use = (const __nv_bfloat16*)q;
                const bool already_q_scaled = (g_pf_attn.q_log_scaled_ptr == q &&
                    g_pf_attn.q_log_scaled_start == start_pos && g_pf_attn.q_log_scaled_len == q_len);
                g_pf_attn.q_log_scaled_ptr = nullptr;
                if (!already_q_scaled && log_n_floor > 0 && log_alpha != 0.0f && (start_pos + q_len) > log_n_floor) {
                    dim3 g((3072 / 2 + 255) / 256, q_len);
                    k_scale_q_log_bf16<<<g, 256, 0, stream>>>(q_use, g_pf_attn.d_q_scaled, q_len, start_pos, log_n_floor, log_alpha);
                    q_use = g_pf_attn.d_q_scaled;
                }
                auto itp = g_pf_attn.rel_proj_packed_cache.find(rel_proj_bf16);
                __nv_bfloat16* projp = nullptr;
                if (itp == g_pf_attn.rel_proj_packed_cache.end()) {
                    cudaMalloc(&projp, 1025 * 16 * sizeof(__nv_bfloat16));
                    inkling_attn::pack_proj<<<(1025 * 16 + 255) / 256, 256, 0, stream>>>(
                        (const __nv_bfloat16*)rel_proj_bf16, projp, 1024);
                    g_pf_attn.rel_proj_packed_cache[rel_proj_bf16] = projp;
                } else {
                    projp = itp->second;
                }
                static bool ia_kv12s_attr = false;
                if (!ia_kv12s_attr) {
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, false, true, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(4));
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, false, true, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(8));
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, true, false, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(4));
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, true, false, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(8));
                    ia_kv12s_attr = true;
                }
                static const int ia_w8_from_d = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_W8_FROM");
                    return (e && *e) ? std::atoi(e) : 16384;
                }();
                static const bool fuse_pf_gate_d = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_FUSE_GATE");
                    return !(e && *e && std::atoi(e) == 0);
                }();
                static const int fuse_gate_min_q_d = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_FUSE_GATE_MIN_Q");
                    return (e && *e) ? std::max(65, std::atoi(e)) : 1024;
                }();
                static const bool w8_fuse_gate_d = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_W8_FUSE_GATE");
                    return e && *e && std::atoi(e) != 0;
                }();
                const bool use_w8_d = (ia_w8_from_d >= 0 && L >= ia_w8_from_d && q_len >= 128);
                const bool do_fuse_gate_d = fuse_pf_gate_d && (!use_w8_d || w8_fuse_gate_d) && q_len >= fuse_gate_min_q_d && gate_opt != nullptr;
                k_set_ia_single_seq<<<1, 1, 0, stream>>>(g_pf_attn.d_cu_q, g_pf_attn.d_seq_k, q_len, L);
                inkling_attn::Params ip{};
                ip.q = q_use;
                ip.q_st = 3072; ip.q_sh = 128;
                ip.kv12s_k = (const uint8_t*)k_cache;
                ip.kv12s_v = (const uint8_t*)v_cache;
                ip.page_table = slot_bt;
                ip.pt_s = max_bps;
                ip.cu_q = g_pf_attn.d_cu_q;
                ip.seq_k = g_pf_attn.d_seq_k;
                ip.n_req = 1;
                ip.r = (const __nv_bfloat16*)r;
                ip.r_st = 384; ip.r_sh = 16;
                ip.proj = (const __nv_bfloat16*)rel_proj_bf16;
                ip.projp = projp;
                ip.rel_extent = 1024;
                ip.heads = 24; ip.group = 3; ip.page_size = 16;
                ip.total_q = q_len;
                ip.pt_cols = max_bps;
                ip.num_pages = 1 << 24;
                ip.scale = 0.08838834764831845f;
                ip.window_left = -1;
                ip.sel_mode = 0; ip.sel_keys = 0;
                ip.sink_f32 = sink_f32;
                ip.out_bf16 = (__nv_bfloat16*)out;
                ip.o_st = 3072; ip.o_sh = 128;
                if (do_fuse_gate_d) {
                    ip.gate = (const __nv_bfloat16*)gate_opt;
                    ip.g_st = 3072;
                    ip.y = (__nv_bfloat16*)out;
                    ip.y_st = 3072;
                    if (ia_w8_from_d >= 0 && L >= ia_w8_from_d && q_len >= 128) {
                        const int tiles = (q_len + 127) / 128;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, true, false, true>
                            <<<dim3(tiles * 24), 256, inkling_attn::tstage_bytes(8), stream>>>(ip);
                    } else {
                        const int tiles = (q_len + 63) / 64;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, true, false, true>
                            <<<dim3(tiles * 24), 128, inkling_attn::tstage_bytes(4), stream>>>(ip);
                    }
                    return (int)cudaGetLastError() == 0 ? 1 : -1;
                } else {
                    if (ia_w8_from_d >= 0 && L >= ia_w8_from_d && q_len >= 128) {
                        const int tiles = (q_len + 127) / 128;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, false, true, true>
                            <<<dim3(tiles * 24), 256, inkling_attn::tstage_bytes(8), stream>>>(ip);
                    } else {
                        const int tiles = (q_len + 63) / 64;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, false, true, true>
                            <<<dim3(tiles * 24), 128, inkling_attn::tstage_bytes(4), stream>>>(ip);
                    }
                    return (int)cudaGetLastError();
                }
            }
            static const bool use_kv12s_cache_a = [] {
                const char* e = std::getenv("SPARK_PLUG_PF_KV12S_CONTIG_CACHE");
                return !(e && *e && std::atoi(e) == 0);
            }();
            __nv_bfloat16* full_k_buf = nullptr;
            __nv_bfloat16* full_v_buf = nullptr;
            bool skip_prefix_gather = false;
            SparkPrefillAttnWS::GlobalLayerContig* gl_cur = nullptr;
            if (kv12s && use_kv12s_cache_a && L <= SparkPrefillAttnWS::kv12s_contig_max_l()) {
                auto it_g = g_pf_attn.global_contig.find(k_cache);
                int keep = (it_g != g_pf_attn.global_contig.end() && it_g->second.slot_id == slot_id && it_g->second.valid_len == L) ? L : 0;
                gl_cur = g_pf_attn.ensure_global_contig(k_cache, L, keep, stream);
            }
            if (gl_cur) {
                full_k_buf = gl_cur->k;
                full_v_buf = gl_cur->v;
                skip_prefix_gather = (gl_cur->slot_id == slot_id && gl_cur->valid_len == L);
            } else {
                if (!g_pf_attn.ensure_full(L)) return -3;
                full_k_buf = g_pf_attn.d_full_k;
                full_v_buf = g_pf_attn.d_full_v;
            }
            const bool full_pre_ready = (g_pf_attn.full_ready_k_cache == k_cache &&
                g_pf_attn.full_ready_slot == slot_id && g_pf_attn.full_ready_start == start_pos &&
                g_pf_attn.full_ready_len == q_len);
            g_pf_attn.full_ready_k_cache = nullptr;
            if (full_pre_ready) {
                if (start_pos > 0 && !skip_prefix_gather) {
                    if (kv12s) {
                        k_gather_paged_kv12s_rows<<<start_pos, 64, 0, stream>>>(
                            k_cache, v_cache, slot_bt, max_bps, 0, start_pos,
                            full_k_buf, full_v_buf);
                    } else {
                        k_gather_paged_kv_rows<false><<<start_pos, 128, 0, stream>>>(
                            (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                            slot_bt, max_bps, 0, start_pos, start_pos,
                            full_k_buf, full_v_buf, nullptr);
                    }
                    if (gl_cur) { gl_cur->slot_id = slot_id; gl_cur->valid_len = L; }
                }
            } else {
                if (kv12s) {
                    k_gather_paged_kv12s_rows<<<L, 64, 0, stream>>>(
                        k_cache, v_cache, slot_bt, max_bps, 0, L,
                        full_k_buf, full_v_buf);
                } else {
                    k_gather_paged_kv_rows<false><<<L, 128, 0, stream>>>(
                        (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                        slot_bt, max_bps, 0, L, L,
                        full_k_buf, full_v_buf, nullptr);
                }
                if (gl_cur) { gl_cur->slot_id = slot_id; gl_cur->valid_len = L; }
            }

            auto it = g_pf_attn.rel_proj_f32_cache.find(rel_proj_bf16);
            float* rp_f32 = nullptr;
            if (it == g_pf_attn.rel_proj_f32_cache.end()) {
                cudaMalloc(&rp_f32, 16 * 1024 * sizeof(float));
                k_bf16_to_f32<<<(16 * 1024 + 255) / 256, 256, 0, stream>>>(
                    (const __nv_bfloat16*)rel_proj_bf16, rp_f32, 16 * 1024);
                g_pf_attn.rel_proj_f32_cache[rel_proj_bf16] = rp_f32;
            } else {
                rp_f32 = it->second;
            }

            const __nv_bfloat16* q_use = (const __nv_bfloat16*)q;
            const bool already_q_scaled = (g_pf_attn.q_log_scaled_ptr == q &&
                g_pf_attn.q_log_scaled_start == start_pos && g_pf_attn.q_log_scaled_len == q_len);
            g_pf_attn.q_log_scaled_ptr = nullptr;
            if (!already_q_scaled && log_n_floor > 0 && log_alpha != 0.0f && (start_pos + q_len) > log_n_floor) {
                dim3 g((3072 / 2 + 255) / 256, q_len);
                k_scale_q_log_bf16<<<g, 256, 0, stream>>>(q_use, g_pf_attn.d_q_scaled, q_len, start_pos, log_n_floor, log_alpha);
                q_use = g_pf_attn.d_q_scaled;
            }

            static const bool use_ia_global = [] {
                const char* e = std::getenv("SPARK_PLUG_INKLING_PF_GLOBAL");
                return !(e && *e && std::atoi(e) == 0);
            }();
            static const int ia_w8_from = [] {
                const char* e = std::getenv("SPARK_PLUG_INKLING_PF_W8_FROM");
                return (e && *e) ? std::atoi(e) : 16384;
            }();
            if (use_ia_global && g_pf_attn.ensure_id_pt((L + 63) / 64)) {
                auto itp = g_pf_attn.rel_proj_packed_cache.find(rel_proj_bf16);
                __nv_bfloat16* projp = nullptr;
                if (itp == g_pf_attn.rel_proj_packed_cache.end()) {
                    cudaMalloc(&projp, 1025 * 16 * sizeof(__nv_bfloat16));
                    inkling_attn::pack_proj<<<(1025 * 16 + 255) / 256, 256, 0, stream>>>(
                        (const __nv_bfloat16*)rel_proj_bf16, projp, 1024);
                    g_pf_attn.rel_proj_packed_cache[rel_proj_bf16] = projp;
                } else {
                    projp = itp->second;
                }
                if (!g_pf_attn.ia_attr_set) {
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, false, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(4));
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, false, true>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(8));
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, true, false>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(4));
                    cudaFuncSetAttribute(
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, true, false>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize, inkling_attn::tstage_bytes(8));
                    g_pf_attn.ia_attr_set = true;
                }
                static const bool fuse_pf_gate_g = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_FUSE_GATE");
                    return !(e && *e && std::atoi(e) == 0);
                }();
                const void* pf_gate_ptr_g = gate_opt;
                static const int fuse_gate_min_q_g = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_FUSE_GATE_MIN_Q");
                    return (e && *e) ? std::max(65, std::atoi(e)) : 1024;
                }();
                static const bool w8_fuse_gate_g = [] {
                    const char* e = std::getenv("SPARK_PLUG_INKLING_PF_W8_FUSE_GATE");
                    return e && *e && std::atoi(e) != 0;
                }();
                const bool use_w8_g = (ia_w8_from >= 0 && L >= ia_w8_from && q_len >= 128);
                const bool do_fuse_gate_g = fuse_pf_gate_g && (!use_w8_g || w8_fuse_gate_g) && q_len >= fuse_gate_min_q_g && pf_gate_ptr_g != nullptr;
                k_set_ia_single_seq<<<1, 1, 0, stream>>>(g_pf_attn.d_cu_q, g_pf_attn.d_seq_k, q_len, L);
                const int num_pages = (L + 63) / 64;
                inkling_attn::Params ip{};
                ip.q = q_use;
                ip.q_st = 3072; ip.q_sh = 128;
                ip.k = full_k_buf;
                ip.k_sp = 64 * 1024; ip.k_ss = 1024; ip.k_sh = 128;
                ip.v = full_v_buf;
                ip.v_sp = 64 * 1024; ip.v_ss = 1024; ip.v_sh = 128;
                ip.page_table = g_pf_attn.d_id_pt;
                ip.pt_s = num_pages;
                ip.cu_q = g_pf_attn.d_cu_q;
                ip.seq_k = g_pf_attn.d_seq_k;
                ip.n_req = 1;
                ip.r = (const __nv_bfloat16*)r;
                ip.r_st = 384; ip.r_sh = 16;
                ip.proj = (const __nv_bfloat16*)rel_proj_bf16;
                ip.projp = projp;
                ip.rel_extent = 1024;
                ip.heads = 24; ip.group = 3; ip.page_size = 64;
                ip.total_q = q_len;
                ip.pt_cols = num_pages;
                ip.num_pages = num_pages;
                ip.scale = 0.08838834764831845f; // 1 / sqrt(128)
                ip.window_left = -1;
                ip.sel_mode = 0; ip.sel_keys = 0;
                ip.sink_f32 = sink_f32;
                ip.out_bf16 = (__nv_bfloat16*)out;
                ip.o_st = 3072; ip.o_sh = 128;
                if (do_fuse_gate_g) {
                    ip.gate = (const __nv_bfloat16*)pf_gate_ptr_g;
                    ip.g_st = 3072;
                    ip.y = (__nv_bfloat16*)out;
                    ip.y_st = 3072;
                    ip.lse = nullptr;
                    if (ia_w8_from > 0 && L >= ia_w8_from && q_len >= 128) {
                        const int tiles = (q_len + 127) / 128;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, true, false>
                            <<<dim3(tiles * 24), 256, inkling_attn::tstage_bytes(8), stream>>>(ip);
                    } else {
                        const int tiles = (q_len + 63) / 64;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, true, false>
                            <<<dim3(tiles * 24), 128, inkling_attn::tstage_bytes(4), stream>>>(ip);
                    }
                } else {
                    if (ia_w8_from > 0 && L >= ia_w8_from && q_len >= 128) {
                        const int tiles = (q_len + 127) / 128;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 8, false, false, true>
                            <<<dim3(tiles * 24), 256, inkling_attn::tstage_bytes(8), stream>>>(ip);
                    } else {
                        const int tiles = (q_len + 63) / 64;
                        inkling_attn::cutlass_inkling_prefill_fwd<false, true, 4, false, false, true>
                            <<<dim3(tiles * 24), 128, inkling_attn::tstage_bytes(4), stream>>>(ip);
                    }
                }
                cudaError_t ce_g = cudaGetLastError();
                return (ce_g == cudaSuccess) ? (do_fuse_gate_g ? 1 : 0) : -(int)ce_g;
            }

            if (!g_pf_attn.ensure_rel_logits(q_len)) return -3;
            ingine::kernels::prefill::rel_logits(
                (const __nv_bfloat16*)r, rp_f32, q_len, g_pf_attn.d_rel_logits, stream, 24);

            ingine::kernels::prefill::AttnParams ap{};
            ap.q = q_use;
            ap.k = full_k_buf;
            ap.v = full_v_buf;
            ap.L = L;
            ap.T = q_len;
            ap.pos0 = start_pos;
            ap.hkv = 8;
            ap.window = 0;
            ap.rel = g_pf_attn.d_rel_logits;
            ap.sink_f32_override = sink_f32;
            ap.out = (__nv_bfloat16*)out;
            ingine::kernels::prefill::attention(ap, stream);
            return (int)cudaGetLastError();
        }
        return -4;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[spark-plug] spark_plug_prefill_attn_seq_bf16 error: %s\n", e.what());
        return -5;
    }
}


// =========================================================================
// Bit-Exact Per-Token KV12S Writers for Global Visits (varlen + multi)
// =========================================================================
__global__ void k_write_kv12s_varlen(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ tok_slots,
    const int32_t* __restrict__ tok_pos,
    int T, int max_bps)
{
    int t = (int)blockIdx.x;
    if (t >= T) return;
    int slot = tok_slots[t];
    int pos = tok_pos[t];
    if (slot < 0 || pos < 0) return;
    int log_blk = pos >> 4;
    if (log_blk >= max_bps) return;
    int blk = block_tables[(size_t)slot * max_bps + log_blk];
    if (blk < 0) return;
    int off = pos & 15;
    int kvh = threadIdx.x >> 5;   // 0..7
    int lane = threadIdx.x & 31;  // 0..31
    size_t src_idx = ((size_t)t * 8 + kvh) * 128 + lane * 4;
    uint2 kb = *reinterpret_cast<const uint2*>(k_in + src_idx);
    uint2 vb = *reinterpret_cast<const uint2*>(v_in + src_idx);
    size_t tok_byte = ((size_t)blk * 16 + off) * 2048;
    spark_plug_kv12s::pack_head_warp(kb, reinterpret_cast<uint8_t*>(k_cache) + tok_byte, kvh);
    spark_plug_kv12s::pack_head_warp(vb, reinterpret_cast<uint8_t*>(v_cache) + tok_byte, kvh);
}

extern "C" int spark_plug_write_kv12s_varlen(
    const void* k_in, const void* v_in,
    void* k_cache, void* v_cache,
    const int32_t* block_tables,
    const int32_t* tok_slots, const int32_t* tok_pos,
    int T, int max_bps, cudaStream_t stream)
{
    if (T <= 0) return 0;
    k_write_kv12s_varlen<<<T, 256, 0, stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in,
        k_cache, v_cache, block_tables, tok_slots, tok_pos, T, max_bps);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_write_kv12s_multi(
    const void* k_in, const void* v_in,
    void* k_cache, void* v_cache,
    const int32_t* block_tables,
    const int32_t* multi_pos, const int32_t* slot_ids,
    int B, int max_bps, cudaStream_t stream)
{
    if (B <= 0) return 0;
    k_write_kv12s_varlen<<<B, 256, 0, stream>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in,
        k_cache, v_cache, block_tables, slot_ids, multi_pos, B, max_bps);
    return (int)cudaGetLastError();
}

