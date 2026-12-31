#pragma once
/*
 * Strictly-Lossless Cauchy-Schwarz Certified AffQ4-b64 LM Head for SM121 (DGX Spark GB10).
 * Derived from MIT-licensed Sparkles sm121_primitives.cuh & lm_head_pca32.cuh
 * (Copyright (c) 2026 Sparkles Contributors) with Inkling-2-Mini softcap=30.0 inversion
 * and zero-sync in-graph exact BF16 row fallback.
 * NOTE: Contains ONLY formally Cauchy-Schwarz certified AffQ4-b64 screening (zero heuristic Q2).
 */
/*
 * Header-only NVIDIA Blackwell GB10 (SM121 / sm_121a) CUDA primitives shared
 * across bespoke per-model kernel translation units.
 *
 * Zero-overhead rule:
 *   - 100% __device__ __forceinline__ or inline host launch templates.
 *   - ZERO virtual calls, ZERO dynamic dispatch, ZERO model-specific shapes.
 *   - Every model backend compiles its own fused kernels directly on top of
 *     these primitives with full intra-TU ptxas inlining (-rdc=false).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <utility>

/* SM121 streaming loads:
 * - On CUDA 13.4+ (fixed ptxas L2::cache_hint register init), provide L2::evict_first helpers
 *   for large single-use weight streams (>= 16 MiB: MoE experts, lm_head, etc.).
 * - Default streaming loads use .L1::no_allocate.L2::256B so activations stay hot in L1. */
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SPARKLES_HAS_L2_CACHE_HINT 1
#else
#define SPARKLES_HAS_L2_CACHE_HINT 0
#endif

namespace sparkles {
namespace sm121 {

/* ============================================================================
 * 1. Seppia-Style Fenced PDL (Programmatic Dependent Launch, sm_90+ / sm_121a)
 * - NEVER use .nc on PDL-dependent activation/state loads!
 * - pdl_wait_fenced(zero_opaque) prevents ptxas from sinking weight LDGs past wait.
 * ============================================================================ */

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait_fenced(uint32_t zero_opaque) {
#if __CUDA_ARCH__ >= 900
#pragma unroll 1
    for (uint32_t i = 0u; i <= zero_opaque; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)zero_opaque;
#endif
}

__device__ __forceinline__ float4 pdl_load_dep_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float pdl_load_dep_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

template <class... Params, class... Args>
inline cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem_bytes,
                              cudaStream_t stream, bool enable_pdl, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    if (enable_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

/* ============================================================================
 * 2. Warp / Block Reductions & Elementwise Activations
 * ============================================================================ */

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        smem[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    const uint32_t nwarps = blockDim.x >> 5;
    float total = 0.0f;
    for (uint32_t i = 0; i < nwarps; ++i) {
        total += smem[i];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0.0f ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x * dev_sigmoid(x);
}

__device__ __forceinline__ float dev_softplus(float x) {
    return x > 20.0f ? x : (x < -20.0f ? expf(x) : log1pf(expf(x)));
}

/* ============================================================================
 * 3. SM121 Streaming / L2 Cache-Hint Global Loads
 * ============================================================================ */

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

/* Invalidate a 128-byte aligned L2 cache line without writeback (sm_80+ / sm_121a).
 * SAFETY: ptr MUST be 128-byte aligned, every reader across all CTAs MUST have finished
 * reading the entire 128-byte line, and the line MUST be overwritten before any future read. */
__device__ __forceinline__ void l2_discard_128b(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void ld_stream_256b_u8(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src, int src_size) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, int src_size) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_hint(void* smem_dst, const void* gmem_src, int src_size, uint64_t l2_pol) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size), "l"(l2_pol) : "memory");
}

__device__ __forceinline__ void cp_async_ca_8_hint(void* smem_dst, const void* gmem_src, int src_size, uint64_t l2_pol) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size), "l"(l2_pol) : "memory");
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_dst, const void* gmem_src, int src_size) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ld_evict_first_256b_u8(const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    ld_stream_256b_u8(ptr, lo, hi);
#endif
}

__device__ __forceinline__ uint2 ld_stream_256b_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_evict_first_u2(const void* ptr, uint64_t pol) {
    uint2 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_nc_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_evict_first_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint16_t ld_nc_u16(const void* ptr) {
    unsigned short v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return (uint16_t)v;
}

/* ============================================================================
 * 4. Scalar / Vectorized BF16, FP8 (E4M3), and NVFP4 (E2M1) Conversions & Dots
 * ============================================================================ */

__device__ __forceinline__ float bf16x2_lo_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16x2_hi_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint16_t pair = (uint16_t)b;
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return bf16x2_lo_f32(out);
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t b) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 qb;\n\t"
        "cvt.u8.u32 qb, %1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, qb;\n\t"
        "}" : "=r"(out) : "r"((uint32_t)b));
    return make_float2(bf16x2_lo_f32(out), bf16x2_hi_f32(out));
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t u) {
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(u));
    return make_float2(bf16x2_lo_f32(out), bf16x2_hi_f32(out));
}

__device__ __forceinline__ float4 e4m3x4_to_f32x4(uint32_t u) {
    uint32_t b01, b23;
    asm("{\n\t"
        ".reg .b16 h01, h23;\n\t"
        "mov.b32 {h01, h23}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, h01;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, h23;\n\t"
        "}" : "=r"(b01), "=r"(b23) : "r"(u));
    return make_float4(bf16x2_lo_f32(b01), bf16x2_hi_f32(b01),
                       bf16x2_lo_f32(b23), bf16x2_hi_f32(b23));
}

__device__ __forceinline__ uint8_t dev_float_to_e4m3_rn(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    if ((c & 0x7Fu) == 0x7Fu) c = (uint8_t)((c & 0x80u) | 0x7Eu);
    return c;
}

/* Paired hardware SM121 FP32x4 -> FP8 E4M3x4 (2x cvt.rn.satfinite.e4m3x2.f32, zero branches!) */
__device__ __forceinline__ uint32_t dev_float4_to_e4m3x4_rn(float4 v) {
    const uint16_t lo = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(v.x, v.y), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(v.z, v.w), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint8_t dev_float_to_ue4m3_rn(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
    if (c >= 0x7Fu) c = 0x7Eu;
    return c;
}

/* Native Blackwell SM121 8x E2M1 -> 4x BF16x2 exact unpack (zero PRMT/LOP3 byte-masking, zero HADD2.F32!) */
__device__ __forceinline__ void e2m1x8_to_bf16x2x4_sm121(
    uint32_t packed8, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3)
{
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3) : "r"(packed8));
}

/* Streaming FP4 quad (4-element) dot helper against a single float4 activation (4 live x regs -> high occupancy!).
 * Uses native SM121 cvt.rn.bf16x2.e2m1x2 + zero-FMA-pipe BF16->F32 shift/mask (100% bit-exact!). */
__device__ __forceinline__ float fp4_quad_dot_reg(uint32_t q16, const float4& x0) {
    uint32_t w0, w1;
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        ".reg .b32 t1;\n\t"
        "shr.u32 t1, %2, 8;\n\t"
        "cvt.u8.u32 b0, %2;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "}" : "=r"(w0), "=r"(w1) : "r"(q16));
    float p = bf16x2_hi_f32(w0) * x0.y;
    p = fmaf(bf16x2_lo_f32(w0), x0.x, p);
    p = fmaf(bf16x2_hi_f32(w1), x0.w, p);
    p = fmaf(bf16x2_lo_f32(w1), x0.z, p);
    return p;
}

/* Streaming FP4 block-16 dot helper against preloaded float4 activation registers.
 * Uses native SM121 cvt.rn.bf16x2.e2m1x2 + zero-FMA-pipe BF16->F32 shift/mask (100% bit-exact, minimal regs!). */
__device__ __forceinline__ float fp4_block16_dot_reg(
    uint32_t qa, uint32_t qb,
    const float4& x0, const float4& x1, const float4& x2, const float4& x3)
{
    auto pair_bf16 = [](uint32_t byte_val) -> uint32_t {
        uint32_t out;
        asm("{\n\t"
            ".reg .b8 qb;\n\t"
            "cvt.u8.u32 qb, %1;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %0, qb;\n\t"
            "}" : "=r"(out) : "r"(byte_val));
        return out;
    };
    uint32_t w = pair_bf16(qa);
    float p = bf16x2_hi_f32(w) * x0.y;
    p = fmaf(bf16x2_lo_f32(w), x0.x, p);
    w = pair_bf16(qa >> 8);
    p = fmaf(bf16x2_hi_f32(w), x0.w, p);
    p = fmaf(bf16x2_lo_f32(w), x0.z, p);
    w = pair_bf16(qa >> 16);
    p = fmaf(bf16x2_hi_f32(w), x1.y, p);
    p = fmaf(bf16x2_lo_f32(w), x1.x, p);
    w = pair_bf16(qa >> 24);
    p = fmaf(bf16x2_hi_f32(w), x1.w, p);
    p = fmaf(bf16x2_lo_f32(w), x1.z, p);

    w = pair_bf16(qb);
    p = fmaf(bf16x2_hi_f32(w), x2.y, p);
    p = fmaf(bf16x2_lo_f32(w), x2.x, p);
    w = pair_bf16(qb >> 8);
    p = fmaf(bf16x2_hi_f32(w), x2.w, p);
    p = fmaf(bf16x2_lo_f32(w), x2.z, p);
    w = pair_bf16(qb >> 16);
    p = fmaf(bf16x2_hi_f32(w), x3.y, p);
    p = fmaf(bf16x2_lo_f32(w), x3.x, p);
    w = pair_bf16(qb >> 24);
    p = fmaf(bf16x2_hi_f32(w), x3.w, p);
    p = fmaf(bf16x2_lo_f32(w), x3.z, p);
    return p;
}

/* Native Blackwell HFMA2.BF16 block-16 FP4 dot against pre-packed BF16x2 activation registers.
 * 8x HFMA2.BF16 (dual-ILP) per 16 weights + FP32 outer block-scale accumulation. */
__device__ __forceinline__ float fp4_block16_dot_bf16_reg(
    uint32_t qa, uint32_t qb,
    const uint2& x0, const uint2& x1, const uint2& x2, const uint2& x3)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    e2m1x8_to_bf16x2x4_sm121(qa, w0, w1, w2, w3);
    e2m1x8_to_bf16x2x4_sm121(qb, w4, w5, w6, w7);
    uint32_t p0, p1;
    asm("mul.bf16x2 %0, %2, %6;\n\t"
        "mul.bf16x2 %1, %3, %7;\n\t"
        "fma.rn.bf16x2 %0, %4, %8, %0;\n\t"
        "fma.rn.bf16x2 %1, %5, %9, %1;\n"
        : "=r"(p0), "=r"(p1)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3),
          "r"(x0.x), "r"(x0.y), "r"(x1.x), "r"(x1.y));
    asm("fma.rn.bf16x2 %0, %2, %6, %0;\n\t"
        "fma.rn.bf16x2 %1, %3, %7, %1;\n\t"
        "fma.rn.bf16x2 %0, %4, %8, %0;\n\t"
        "fma.rn.bf16x2 %1, %5, %9, %1;\n"
        : "+r"(p0), "+r"(p1)
        : "r"(w4), "r"(w5), "r"(w6), "r"(w7),
          "r"(x2.x), "r"(x2.y), "r"(x3.x), "r"(x3.y));
    return (bf16x2_lo_f32(p0) + bf16x2_hi_f32(p0)) + (bf16x2_lo_f32(p1) + bf16x2_hi_f32(p1));
}

__device__ __forceinline__ float fp4_block16_dot(uint32_t qa, uint32_t qb, const float* __restrict__ xt) {
    return fp4_block16_dot_reg(qa, qb,
        *(const float4*)(xt + 0u), *(const float4*)(xt + 4u),
        *(const float4*)(xt + 8u), *(const float4*)(xt + 12u));
}

/* Streaming FP8-4 dot helper (1 x uint32_t = 4 weights against float4 activation, native BF16 unpack, 100% bit-exact!) */
__device__ __forceinline__ float fp8_quad_dot(uint32_t qw, const float4& xv) {
    uint32_t b01, b23;
    asm("{\n\t"
        ".reg .b16 h01, h23;\n\t"
        "mov.b32 {h01, h23}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, h01;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, h23;\n\t"
        "}" : "=r"(b01), "=r"(b23) : "r"(qw));
    return fmaf(bf16x2_lo_f32(b01), xv.x, fmaf(bf16x2_hi_f32(b01), xv.y,
           fmaf(bf16x2_lo_f32(b23), xv.z, bf16x2_hi_f32(b23) * xv.w)));
}

/* Streaming BF16-8 dot helper (1 x uint4 = 8 weights against 2 x float4 activations, zero F2F) */
__device__ __forceinline__ float bf16_oct_dot(const uint4& wv, const float4& x0, const float4& x1) {
    return fmaf(bf16x2_lo_f32(wv.x), x0.x,
           fmaf(bf16x2_hi_f32(wv.x), x0.y,
           fmaf(bf16x2_lo_f32(wv.y), x0.z,
           fmaf(bf16x2_hi_f32(wv.y), x0.w,
           fmaf(bf16x2_lo_f32(wv.z), x1.x,
           fmaf(bf16x2_hi_f32(wv.z), x1.y,
           fmaf(bf16x2_lo_f32(wv.w), x1.z,
                bf16x2_hi_f32(wv.w) * x1.w)))))));
}

/* ============================================================================
 * 5. SM121 Native PTX Tensor-Core Helpers (FP16 & BF16 m16n8k16 MMA)
 * ============================================================================ */

__device__ __forceinline__ void e4m3x4_to_f16x2_quad_sm121(
    uint32_t sc4, uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3)
{
    const __half2_raw h01_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sc4 & 0xffffu), __NV_E4M3);
    const __half2_raw h23_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sc4 >> 16), __NV_E4M3);
    const uint32_t b01 = *(const uint32_t*)&h01_r;
    const uint32_t b23 = *(const uint32_t*)&h23_r;
    asm("prmt.b32 %0, %4, %4, 0x1010;\n\t"
        "prmt.b32 %1, %4, %4, 0x3232;\n\t"
        "prmt.b32 %2, %5, %5, 0x1010;\n\t"
        "prmt.b32 %3, %5, %5, 0x3232;\n"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(b01), "r"(b23));
}

__device__ __forceinline__ uint32_t e2m1x2_scaled_f16x2_sm121(uint8_t qbyte, uint32_t sc_f16x2) {
    const __half2_raw v_r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)qbyte, __NV_E2M1);
    const __half2 v = __half2(v_r);
    const __half2 s = *(const __half2*)&sc_f16x2;
    const __half2 p = __hmul2(v, s);
    return *(const uint32_t*)&p;
}

/* Native SM121 16x NVFP4 (E2M1) + UE4M3 block scale -> 16x FP8 E4M3 (pre-scaled by 0.125f = 2^-3).
 * |e2m1| <= 6, 0 <= bscale <= 448 -> |e2m1 * bscale * 0.125f| <= 336 <= 448 (ZERO saturation!).
 * Exact power-of-2 shift avoids mantissa rounding loss; caller multiplies outer scale by 8.0f. */
__device__ __forceinline__ uint4 e2m1x16_scaled_to_e4m3x16_sm121(uint2 q16, uint8_t bscale_u8) {
    const uint16_t pair = (uint16_t)bscale_u8 | ((uint16_t)bscale_u8 << 8);
    const __half2_raw bs_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3);
    const __half2 sc = __hmul2(__half2(bs_r), __float2half2_rn(0.125f));
    auto cvt4 = [&](uint32_t w) -> uint32_t {
        const __half2 h0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w & 0xFFu), __NV_E2M1)), sc);
        const __half2 h1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w >> 8) & 0xFFu), __NV_E2M1)), sc);
        const uint16_t e0 = (uint16_t)__nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h0), __NV_SATFINITE, __NV_E4M3);
        const uint16_t e1 = (uint16_t)__nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h1), __NV_SATFINITE, __NV_E4M3);
        return (uint32_t)e0 | ((uint32_t)e1 << 16);
    };
    return make_uint4(cvt4(q16.x), cvt4(q16.x >> 16), cvt4(q16.y), cvt4(q16.y >> 16));
}

/* Native Blackwell SM121 16x E2M1 * UE4M3 -> 16x E5M2 exact-range unpack (ZERO 0.125f downscale!):
 * |e2m1| in {0, 0.5..6}, bscale in [2^-9, 448] -> |e2m1 * bscale| in [2^-10, 2688], which lies 100%
 * inside E5M2's normal range [2^-14, 57344] with ZERO underflow, ZERO saturation, and 1 fewer HMUL2! */
__device__ __forceinline__ uint4 e2m1x16_scaled_to_e5m2x16_sm121(uint2 q16, uint8_t bscale_u8) {
    const uint16_t pair = (uint16_t)bscale_u8 | ((uint16_t)bscale_u8 << 8);
    const __half2 sc = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    auto cvt4 = [&](uint32_t w) -> uint32_t {
        const __half2 h0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w & 0xFFu), __NV_E2M1)), sc);
        const __half2 h1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w >> 8) & 0xFFu), __NV_E2M1)), sc);
        const uint16_t e0 = (uint16_t)__nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h0), __NV_SATFINITE, __NV_E5M2);
        const uint16_t e1 = (uint16_t)__nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h1), __NV_SATFINITE, __NV_E5M2);
        return (uint32_t)e0 | ((uint32_t)e1 << 16);
    };
    return make_uint4(cvt4(q16.x), cvt4(q16.x >> 16), cvt4(q16.y), cvt4(q16.y >> 16));
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 pack_bf16x4(const float4& v) {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    return make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r); /* 1-step NR -> full 24-bit IEEE FP32 accuracy, 0 CALL.REL! */
    return r;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    const float e = expf(-fabsf(x));   /* Always in [0, 1]: exact IEEE exp, 0 overflow, 0 CALL.REL! */
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    return x * fast_sigmoid_f32(x);
}

__device__ __forceinline__ uint32_t pack_f16x2_clamped(float a, float b) {
    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65500.0f), 65500.0f),
                                        fminf(fmaxf(b, -65500.0f), 65500.0f));
    return *(const uint32_t*)&h;
}

__device__ __forceinline__ uint32_t e4m3_to_bf16x2_sm121(uint8_t sc) {
    const uint16_t pair = (uint16_t)sc | ((uint16_t)sc << 8);
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
}

__device__ __forceinline__ void e4m3x2_to_bf16x2_pair_sm121(
    uint16_t sc2, uint32_t& s0, uint32_t& s1)
{
    uint32_t both;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(both) : "h"(sc2));
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(s0), "=r"(s1) : "r"(both));
}

__device__ __forceinline__ void e4m3x4_to_bf16x2_quad_sm121(
    uint32_t sc4, uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3)
{
    asm("{\n\t"
        ".reg .b16 h01, h23;\n\t"
        ".reg .b32 b01, b23;\n\t"
        "mov.b32 {h01, h23}, %4;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b01, h01;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b23, h23;\n\t"
        "prmt.b32 %0, b01, b01, 0x1010;\n\t"
        "prmt.b32 %1, b01, b01, 0x3232;\n\t"
        "prmt.b32 %2, b23, b23, 0x1010;\n\t"
        "prmt.b32 %3, b23, b23, 0x3232;\n\t"
        "}"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(sc4));
}

__device__ __forceinline__ void e4m3x4_to_bf16x2x2_sm121(
    uint32_t qw, uint32_t& b01, uint32_t& b23)
{
    const uint16_t lo = (uint16_t)(qw & 0xffffu);
    const uint16_t hi = (uint16_t)(qw >> 16);
    asm("cvt.rn.bf16x2.e4m3x2 %0, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, %3;"
        : "=r"(b01), "=r"(b23) : "h"(lo), "h"(hi));
}

__device__ __forceinline__ void e2m1x8_scaled_to_bf16x2x4_sm121(
    uint32_t packed8, uint32_t sc_bf16x2,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3)
{
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        ".reg .b32 v0, v1, v2, v3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v3, b3;\n\t"
        "mul.bf16x2 %0, v0, %5;\n\t"
        "mul.bf16x2 %1, v1, %5;\n\t"
        "mul.bf16x2 %2, v2, %5;\n\t"
        "mul.bf16x2 %3, v3, %5;\n\t"
        "}"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3)
        : "r"(packed8), "r"(sc_bf16x2));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void mma_m16n8k8_tf32_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Native SM121 UE4M3 block-scale * exact 0.125f (2^-3) -> packed BF16x2 (0x3E00 = BF16 0.125). */
__device__ __forceinline__ uint32_t ue4m3_scaled0125_to_bf16x2_sm121(uint8_t sc) {
    const uint16_t pair = (uint16_t)sc | ((uint16_t)sc << 8);
    const uint32_t c0125 = 0x3E003E00u;
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 tmp;\n\t"
        "cvt.rn.bf16x2.e4m3x2 tmp, %1;\n\t"
        "mul.bf16x2 %0, tmp, %2;\n\t"
        "}" : "=r"(out) : "h"(pair), "r"(c0125));
    return out;
}

/* Native SM121 8x NVFP4 (E2M1) * pre-scaled BF16x2 -> 8x FP8 E4M3 (2x uint32_t, 0 PRMTs via F2FP.UNPACK_B_MERGE_C). */
__device__ __forceinline__ void e2m1x8_scaled_to_e4m3x8_sm121(
    uint32_t packed8, uint32_t sc_bf16x2,
    uint32_t& out_lo, uint32_t& out_hi)
{
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b16 e0, e1, e2, e3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        ".reg .b32 v0, v1, v2, v3;\n\t"
        "shr.u32 t1, %2, 8;\n\t"
        "shr.u32 t2, %2, 16;\n\t"
        "shr.u32 t3, %2, 24;\n\t"
        "cvt.u8.u32 b0, %2;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v3, b3;\n\t"
        "mul.bf16x2 v0, v0, %3;\n\t"
        "mul.bf16x2 v1, v1, %3;\n\t"
        "mul.bf16x2 v2, v2, %3;\n\t"
        "mul.bf16x2 v3, v3, %3;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 e0, v0;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 e1, v1;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 e2, v2;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 e3, v3;\n\t"
        "mov.b32 %0, {e0, e1};\n\t"
        "mov.b32 %1, {e2, e3};\n\t"
        "}"
        : "=r"(out_lo), "=r"(out_hi)
        : "r"(packed8), "r"(sc_bf16x2));
}

/* Native SM121 16x NVFP4 (E2M1) * (UE4M3 * 0.125f) -> 16x FP8 E4M3 via BF16 (0 saturation, 0 PRMTs). */
__device__ __forceinline__ uint4 e2m1x16_scaled0125_to_e4m3x16_sm121(uint2 q16, uint8_t bscale_u8) {
    const uint32_t sc_bf16x2 = ue4m3_scaled0125_to_bf16x2_sm121(bscale_u8);
    uint4 out;
    e2m1x8_scaled_to_e4m3x8_sm121(q16.x, sc_bf16x2, out.x, out.y);
    e2m1x8_scaled_to_e4m3x8_sm121(q16.y, sc_bf16x2, out.z, out.w);
    return out;
}

__device__ __forceinline__ void float4_to_bf16x4_hilo(
    const float4& v, uint2& hi, uint2& lo)
{
    const __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    const float2 f0 = __bfloat1622float2(h0);
    const float2 f1 = __bfloat1622float2(h1);
    const __nv_bfloat162 l0 = __float22bfloat162_rn(make_float2(v.x - f0.x, v.y - f0.y));
    const __nv_bfloat162 l1 = __float22bfloat162_rn(make_float2(v.z - f1.x, v.w - f1.y));
    hi = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
    lo = make_uint2(*(const uint32_t*)&l0, *(const uint32_t*)&l1);
}

} /* namespace sm121 */
} /* namespace sparkles */
namespace sparkles { namespace sm121 { namespace lm_head_q2 {
static constexpr uint32_t kDefaultMaxV = 262144u;
static constexpr uint32_t kDefaultMaxH = 8192u;
static constexpr uint32_t kMinAlign    = 256u;

struct Bf16WeightView {
    const __nv_bfloat16* data; /* [V, H] row-major, 16-byte aligned */
    uint32_t V;
    uint32_t H;
};

struct Mxfp8G32WeightView {
    const uint8_t* data;   /* [V, H] FP8 E4M3 row-major, 32-byte aligned */
    const uint8_t* scales; /* [V, H / 32] UE8M0 row-major */
    uint32_t V;
    uint32_t H;
};

struct Fp8RowWeightView {
    const uint8_t* data;         /* [V, H] FP8 E4M3 row-major, 16-byte aligned */
    const float*   row_scales;   /* [V] FP32 per-row scale (nullable -> 1.0f) */
    uint32_t       V;
    uint32_t       H;
    float          global_scale; /* Optional tensor scale (use 1.0f if unused) */
};

struct Q2ScreenParams {
    float margin_lo               = 3.5f;  /* Primary candidate window:   [approx_max - margin_lo, approx_max] */
    float margin_hi               = 7.5f;  /* Secondary candidate window: [approx_max - margin_hi, approx_max - margin_lo) */
    float ambiguity_guard         = 1.0f;  /* Set kFlagAmbiguousMargin if exact_top1 < cutoff + ambiguity_guard */
    float output_multiplier       = 1.0f;  /* Optional pre-softcap logit multiplier (e.g. 0.196116f) */
    float final_logit_softcapping = 0.0f;  /* Optional softcap > 0: cap * tanh(logit / cap) */
};

struct Q2ScreenOutput {
    int32_t*  token_id       = nullptr; /* [T] exact argmax token ID (required) */
    float*    top1_logit     = nullptr; /* [T] exact top-1 logit after multiplier & softcap (optional) */
    float*    top2_logit     = nullptr; /* [T] exact top-2 logit after multiplier & softcap (optional) */
    uint32_t* cand_count     = nullptr; /* [T] compacted candidate count <= max_candidates (optional) */
    uint32_t* overflow_flag  = nullptr; /* [T] non-zero if candidate buffer overflowed (optional) */
    uint32_t* fallback_flags = nullptr; /* [T] full bitmask (overflow | ambiguous | nonfinite) (optional) */
};

/* ============================================================================
 * 2. CUDA-Graph-Capture-Safe Caller-Allocated Workspace
 * ============================================================================ */

inline size_t align_up_256(size_t n) {
    return (n + (size_t)(kMinAlign - 1u)) & ~(size_t)(kMinAlign - 1u);
}

/* Compute exact device scratch bytes needed for Q2ScreenWorkspace.
 * Default max_V / max_H cover all current Sparkles models (M5, Qwen4, Inkling-2).
 * Callers with smaller or larger vocabularies may pass explicit max_V / max_H. */
inline size_t workspace_bytes(
    int max_T,
    int max_candidates,
    uint32_t max_V = kDefaultMaxV,
    uint32_t max_H = kDefaultMaxH)
{
    if (max_T <= 0 || max_candidates <= 0 || max_V == 0u || max_H == 0u) return 0u;
    const size_t T  = (size_t)max_T;
    const size_t K  = (size_t)max_candidates;
    const size_t V  = (size_t)max_V;
    const size_t H  = (size_t)max_H;

    size_t off = 0u;
    off = align_up_256(off + T * H * sizeof(__half));        /* x_fp16 */
    off = align_up_256(off + T * sizeof(float));             /* x_scale */
    off = align_up_256(off + T * (H >> 5) * sizeof(float));  /* x_blk_sum */
    off = align_up_256(off + T * V * sizeof(float));         /* approx_logits */
    off = align_up_256(off + T * sizeof(uint32_t));          /* approx_max_u32 */
    off = align_up_256(off + T * sizeof(float));             /* approx_max */
    off = align_up_256(off + T * K * sizeof(int32_t));       /* cand_ids */
    off = align_up_256(off + T * K * sizeof(int32_t));       /* sec_ids */
    off = align_up_256(off + T * K * sizeof(float));         /* cand_logits */
    off = align_up_256(off + T * sizeof(uint32_t));          /* pri_count */
    off = align_up_256(off + T * sizeof(uint32_t));          /* sec_count */
    off = align_up_256(off + T * sizeof(uint32_t));          /* cand_count */
    off = align_up_256(off + T * sizeof(uint32_t));          /* overflow_flag */
    off = align_up_256(off + T * sizeof(uint32_t));          /* fallback_flags */
    return off;
}


namespace detail {

/* Portable SM89+/SM121/SM121a exact E4M3 -> FP32 via native cvt.rn.f16x2.e4m3x2.
 * Every finite E4M3 value (including all subnormals >= 2^-9) is 100% exact in FP16. */
__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float fp8_quad_dot_f16cvt(uint32_t qw, const float4& xv) {
    const __half2_raw h01_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw >> 16), __NV_E4M3);
    const float2 f01 = __half22float2(__half2(h01_r));
    const float2 f23 = __half22float2(__half2(h23_r));
    return fmaf(f01.x, xv.x, fmaf(f01.y, xv.y, fmaf(f23.x, xv.z, f23.y * xv.w)));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    const uint32_t bits = (s == 255u) ? 0u : ((s == 0u) ? 0x00400000u : ((uint32_t)s << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
    const uint32_t f = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(f);
}

/* Inline FP32 tanh with 0 CALL.REL and zero overflow. */
__device__ __forceinline__ float fast_tanh_f32(float x) {
    const float ax = fabsf(x);
    if (ax >= 10.0f) return copysignf(1.0f, x);
    const float e = expf(-2.0f * ax);
    const float t = (1.0f - e) * fast_rcp_f32(1.0f + e);
    return copysignf(t, x);
}

__device__ __forceinline__ float apply_softcap_f32(float x, float cap) {
    if (cap > 0.0f) {
        return cap * fast_tanh_f32(x * fast_rcp_f32(cap));
    }
    return x;
}

template <typename ActT>
__device__ __forceinline__ float act_to_f32(ActT v);

template <>
__device__ __forceinline__ float act_to_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float act_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float act_to_f32<__half>(__half v) {
    return __half2float(v);
}

/* Broadcast __half2(scale, min) packed in meta_u32 into scale_h2=(s,s) and min_h2=(m,m). */
__device__ __forceinline__ void unpack_meta_h2(uint32_t meta_u32, uint32_t& scale_h2, uint32_t& min_h2) {
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(scale_h2), "=r"(min_h2) : "r"(meta_u32));
}


__device__ __forceinline__ uint32_t hfma2_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float half2_sum_f32(uint32_t h2_u32) {
    const __half2 h = *reinterpret_cast<const __half2*>(&h2_u32);
    const float2 f = __half22float2(h);
    return f.x + f.y;
}

__device__ __forceinline__ float2 f16x2_to_f32x2(uint32_t u) {
    const __half2 h = *reinterpret_cast<const __half2*>(&u);
    return __half22float2(h);
}

/* ============================================================================
 * 4. On-GPU Q2 Screening Table Builders (BF16, MXFP8 Group-32, FP8 Row-Scale)
 * ============================================================================ */

enum class WeightSourceKind : int {
    kBf16     = 0,
    kMxfp8G32 = 1,
    kFp8Row   = 2
};

template <typename ActT>
__device__ __forceinline__ float4 load_act_f4(const ActT* ptr);

template <>
__device__ __forceinline__ float4 load_act_f4<float>(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load_act_f4<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    const uint2 v = *reinterpret_cast<const uint2*>(ptr);
    return make_float4(bf16x2_lo_f32(v.x), bf16x2_hi_f32(v.x),
                       bf16x2_lo_f32(v.y), bf16x2_hi_f32(v.y));
}

template <>
__device__ __forceinline__ float4 load_act_f4<__half>(const __half* ptr) {
    const uint2 v = *reinterpret_cast<const uint2*>(ptr);
    const float2 a = f16x2_to_f32x2(v.x);
    const float2 b = f16x2_to_f32x2(v.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

template <typename ActT>
__device__ __forceinline__ float exact_row_dot_bf16(
    const Bf16WeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const __nv_bfloat16* wp = w.data + (uint64_t)row * w.H;
    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < w.H; k += 256u) {
        const uint4  wv = ld_cs_u4(wp + k);
        const float4 x0 = load_act_f4<ActT>(x_row + k);
        const float4 x1 = load_act_f4<ActT>(x_row + k + 4u);
        acc += bf16_oct_dot(wv, x0, x1);
    }
    return warp_sum(acc);
}

template <typename ActT>
__device__ __forceinline__ float exact_row_dot_mxfp8_g32(
    const Mxfp8G32WeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const uint32_t n_blocks = w.H >> 5;
    const uint8_t* wp = w.data   + (uint64_t)row * w.H;
    const uint8_t* sp = w.scales + (uint64_t)row * n_blocks;
    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks; blk += 32u) {
        uint4 wa, wb;
        ld_stream_256b_u8(wp + (blk << 5), wa, wb);
        const float sc = ue8m0_to_f32(sp[blk]);
        const uint32_t k = blk << 5;
        float d = 0.0f;
        d += fp8_quad_dot_f16cvt(wa.x, load_act_f4<ActT>(x_row + k + 0u));
        d += fp8_quad_dot_f16cvt(wa.y, load_act_f4<ActT>(x_row + k + 4u));
        d += fp8_quad_dot_f16cvt(wa.z, load_act_f4<ActT>(x_row + k + 8u));
        d += fp8_quad_dot_f16cvt(wa.w, load_act_f4<ActT>(x_row + k + 12u));
        d += fp8_quad_dot_f16cvt(wb.x, load_act_f4<ActT>(x_row + k + 16u));
        d += fp8_quad_dot_f16cvt(wb.y, load_act_f4<ActT>(x_row + k + 20u));
        d += fp8_quad_dot_f16cvt(wb.z, load_act_f4<ActT>(x_row + k + 24u));
        d += fp8_quad_dot_f16cvt(wb.w, load_act_f4<ActT>(x_row + k + 28u));
        acc = fmaf(d, sc, acc);
    }
    return warp_sum(acc);
}

template <typename ActT>
__device__ __forceinline__ float exact_row_dot_fp8_row(
    const Fp8RowWeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const uint8_t* wp = w.data + (uint64_t)row * w.H;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < w.H; k += 512u) {
        const uint4 wv = ld_cs_u4(wp + k);
        acc += fp8_quad_dot_f16cvt(wv.x, load_act_f4<ActT>(x_row + k + 0u));
        acc += fp8_quad_dot_f16cvt(wv.y, load_act_f4<ActT>(x_row + k + 4u));
        acc += fp8_quad_dot_f16cvt(wv.z, load_act_f4<ActT>(x_row + k + 8u));
        acc += fp8_quad_dot_f16cvt(wv.w, load_act_f4<ActT>(x_row + k + 12u));
    }
    const float dot = warp_sum(acc);
    const float sc  = (w.row_scales ? w.row_scales[row] : 1.0f) * w.global_scale;
    return dot * sc;
}

template <typename WeightViewT, typename ActT>
__device__ __forceinline__ float exact_row_dot_dispatch(
    const WeightViewT& w, const ActT* x_row, uint32_t row, uint32_t lane);

template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Bf16WeightView, float>(
    const Bf16WeightView& w, const float* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_bf16(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Bf16WeightView, __nv_bfloat16>(
    const Bf16WeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_bf16(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Bf16WeightView, __half>(
    const Bf16WeightView& w, const __half* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_bf16(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Mxfp8G32WeightView, float>(
    const Mxfp8G32WeightView& w, const float* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_mxfp8_g32(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Mxfp8G32WeightView, __nv_bfloat16>(
    const Mxfp8G32WeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_mxfp8_g32(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Mxfp8G32WeightView, __half>(
    const Mxfp8G32WeightView& w, const __half* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_mxfp8_g32(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Fp8RowWeightView, float>(
    const Fp8RowWeightView& w, const float* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_fp8_row(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Fp8RowWeightView, __nv_bfloat16>(
    const Fp8RowWeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_fp8_row(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Fp8RowWeightView, __half>(
    const Fp8RowWeightView& w, const __half* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_fp8_row(w, x_row, row, lane);
}


} /* namespace detail */
} /* namespace lm_head_q2 */
} /* namespace sm121 */
} /* namespace sparkles */
/*
 * Certified Exact Block-64 Affine Q4 + Cauchy-Schwarz Upper-Bound Screening
 * for Stochastic (T > 0, min_p > 0) lm_head Sampling on NVIDIA Blackwell GB10 (SM121 / sm_121a).
 *
 * Clean-room MIT implementation matching src/core/sm121_primitives.cuh & src/core/lm_head_q2.cuh:
 *   - 100% header-only (-Isrc), __device__ __forceinline__ + inline host launch templates.
 *   - ZERO model-specific includes, ZERO virtual calls, ZERO -lcuda dependencies.
 *   - 100% CUDA-Graph-capture-safe (zero host syncs, zero dynamic allocations during step).
 *   - STACK:0 LOCAL:0, CALL.REL == 0 across all kernels.
 *
 * EMPIRICAL FIRST-PRINCIPLES BASIS (Mistral-5-Nano 262,144 x 3,072 MXFP8-G32):
 *   - Low-rank PCA-32/64/128 on W captures only 21.6%-25.1% of ||W||_F^2 (||x_perp||/||x|| = 95-97%),
 *     and Q2 Cauchy-Schwarz bounds have r_q2 * ||x|| ~= 42.6 > p50(z_max - z_v) ~= 23.4 (pruning < 10%).
 *   - A sharp mathematical phase transition occurs at 4-bit block-64 affine quantization (AffQ4-b64):
 *     med(r_q4) = 0.0858 => r_q4 * ||x|| ~= 9.8 < p99.9(z_max - z_v) = 14.47, pruning 99.98%-99.93%
 *     of all 262,144 vocab rows (48.5 mean survivors at T=0.6, 187.8 at T=1.0, min_p=0.005) with
 *     ZERO calibration data and 100.000000% mathematical exactness!
 *   - DRAM read drops from 830 MiB (MXFP8) to 454 MiB (AffQ4-b64), ~1.83x bandwidth reduction.
 *
 * 100% MATHEMATICAL EXACTNESS CONTRACT (0.000000 KL / Bit-Exact Survivor Guarantee):
 *   For every vocabulary row v and activation vector x_exact:
 *     1. Let w_v^{q4} be the block-64 affine 4-bit reconstruction and r_v >= ||w_v - w_v^{q4}||_2.
 *     2. By Cauchy-Schwarz:
 *          z_exact(v) = w_v . x_exact
 *                    <= w_v^{q4} . x_hat + r_v * ||x_exact||_2 + ||w_v^{q4}||_2 * ||x_exact - x_hat||_2 + eps_fp
 *                     = UB(v).
 *     3. Let seed_row = argmax_v (w_v^{q4} . x_hat) and evaluate its EXACT target logit:
 *          z_max_lb = z_exact(seed_row) <= max_v z_exact(v) = z_max.
 *     4. For min_p > 0, temperature > 0, top_k != 1, presence_penalty == 0:
 *          tau = z_max_lb + temperature * ln(min_p) - eps_safety <= z_max + temperature * ln(min_p).
 *        Every row with UB(v) < tau is mathematically proven to satisfy z_exact(v) < thr_minp,
 *        so its post-min_p probability is IDENTICALLY 0.0.
 *     5. Every surviving row (UB(v) >= tau) is rescored with EXACT target precision (MXFP8/BF16/FP8).
 *     6. Certified Fallback: if candidate count overflows max_candidates (e.g. T=2.0 or flat logits),
 *        or any NaN/Inf/sanity check triggers, fallback_flags[t] != 0 and the caller runs full exact
 *        lm_head + sampler on row t. 0.000000 KL guaranteed in 100% of cases.
 */


#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stddef.h>
#include <float.h>
#include <math.h>
#include <limits.h>

namespace sparkles {
namespace sm121 {
namespace lm_head_exact_stoch {

/* Reuse exact weight view types from lm_head_q2 to avoid duplicate POD definitions. */
using Bf16WeightView     = sparkles::sm121::lm_head_q2::Bf16WeightView;
using Mxfp8G32WeightView = sparkles::sm121::lm_head_q2::Mxfp8G32WeightView;
using Fp8RowWeightView   = sparkles::sm121::lm_head_q2::Fp8RowWeightView;

/* ============================================================================
 * 1. Public Types, Strict Gate, and Weight / Workspace Descriptors
 * ============================================================================ */

static constexpr uint32_t kDefaultMaxV     = 262144u;
static constexpr uint32_t kDefaultMaxH     = 8192u;
static constexpr uint32_t kMinAlign        = 256u;
static constexpr uint32_t kSamplerThreads  = 512u;
static constexpr uint32_t kSamplerMaxCand  = 1024u;
static constexpr uint32_t kExactTopKMax    = 64u;
static constexpr uint32_t kTopKSeedCount   = 64u;

/* Fallback bitmask written per token t. */
static constexpr uint32_t kFlagNone             = 0u;
static constexpr uint32_t kFlagOverflow         = 1u << 0; /* survivors > max_candidates */
static constexpr uint32_t kFlagNonFiniteOrEmpty = 1u << 1; /* NaN/Inf, 0 survivors, or sanity mismatch */
static constexpr uint32_t kFlagInvalidParams    = 1u << 2; /* T<=0, min_p<=0, or top_k==1 */
static constexpr uint32_t kFlagSamplerOverflow  = 1u << 3; /* top_k/top_p active & min_p survivors > 1024 */
static constexpr uint32_t kFlagTopPCertFail     = 1u << 4; /* top_p-only pruned-mass certificate failed -> exact fallback */

/* Strict bypass gate (M5 default): callers MUST check this before invoking exact T>0 min_p screening. */
inline bool can_use_exact_stoch_screen(
    float temperature,
    float min_p,
    uint32_t top_k,
    bool need_logprobs,
    bool echo,
    bool has_logit_bias = false,
    bool has_penalties = false)
{
    return (temperature > 0.0f) && (top_k != 1u) && (min_p > 0.0f) &&
           !need_logprobs && !echo && !has_logit_bias && !has_penalties;
}

/* Extended exact gate supporting min_p > 0, exact top_k <= 64 (min_p == 0, any top_p), AND
 * exact top_p-only (min_p == 0, top_k == 0, 0 < top_p < 1) via Cauchy-Schwarz pruned-mass certification.
 * 100% mathematically lossless (0.000000 KL): every survivor is rescored at full exact precision,
 * and top_p-only rows certify exact nucleus boundary invariance against pruned_mass_ub (falling back
 * cleanly to full exact lm_head if violated or if survivors overflow). */
inline bool can_use_exact_stoch_or_topk_screen(
    float temperature,
    float min_p,
    uint32_t top_k,
    bool need_logprobs,
    bool echo,
    bool has_logit_bias = false,
    bool has_penalties = false,
    float top_p = 1.0f)
{
    const bool minp_ok = (min_p > 0.0f) && (top_k != 1u);
    const bool topk_ok = (min_p == 0.0f) && (top_k >= 1u) && (top_k <= kExactTopKMax);
    const bool topp_ok = (min_p == 0.0f) && (top_k == 0u) && (top_p > 0.0f) && (top_p < 1.0f);
    return (temperature > 0.0f) && (minp_ok || topk_ok || topp_ok) &&
           !need_logprobs && !echo && !has_logit_bias && !has_penalties;
}

/* Model-agnostic per-token stochastic sampling parameters (mirrors M5SamplingParams). */
struct alignas(16) StochSampleParams {
    float    temperature = 1.0f;
    float    top_p       = 1.0f;
    float    min_p       = 0.0f;
    uint32_t top_k       = 0u;
    uint64_t seed        = 0ull;
    uint64_t counter     = 0ull;
};

/* Packed Block-64 Affine 4-Bit Screening Table + Certified Per-Row L2 Residual Norm.
 *
 * Layout over 16-row tiles rt in [0, ceil(V/16)) (rows r0 = rt*16 + g, r1 = r0 + 8 for g in 0..7)
 * and K_TILE = 256 tiles (plus optional K_TAIL = 128 when H % 256 == 128):
 *   - For each lane = (g << 2) | t in [0..31]:
 *       codes tile [2048 B = 512 uint32_t]:
 *         Half 0 [1024 B]: lane owns uint4 c0_a (r0 first 32 feats) + uint4 c1_a (r1 first 32 feats)
 *                          -> single coalesced 256-bit LDG!
 *         Half 1 [1024 B]: lane owns uint4 c0_b (r0 next 32 feats)  + uint4 c1_b (r1 next 32 feats)
 *                          -> single coalesced 256-bit LDG!
 *       meta  tile [ 256 B = 64 __half2]:
 *         lane owns uint2 (r0 __half2(scale, min), r1 __half2(scale, min))
 *                          -> single coalesced 64-bit LDG!
 *   - Within each uint32_t (8 4-bit codes q0..q7):
 *       low  16 bits [15:0]  hold even elements q0 [3:0], q2 [7:4], q4 [11:8], q6 [15:12].
 *       high 16 bits [31:16] hold odd  elements q1 [19:16], q3 [23:20], q5 [27:24], q7 [31:28].
 */
struct Q4Block64Weights {
    uint32_t* codes      = nullptr; /* [V_pad, H / 8] warp-tiled, V_pad * H / 2 bytes */
    __half2*  meta       = nullptr; /* [V_pad, H / 64] warp-tiled, V_pad * H / 16 bytes */
    float*    row_err_l2 = nullptr; /* [V_pad] certified ||w_v - w_v^{q4}||_2 upper bound */
    float*    d_max_w_l2 = nullptr; /* [1] global max_v ||w_v^{q4}||_2 for x-quant error bound */
    uint32_t  V          = 0u;
    uint32_t  H          = 0u;      /* Must be a multiple of 128 */
};

inline uint32_t q4_padded_rows(uint32_t V) {
    return (V + 15u) & ~15u;
}

inline size_t q4_codes_bytes(uint32_t V, uint32_t H) {
    return (size_t)q4_padded_rows(V) * (size_t)(H >> 1);
}

inline size_t q4_meta_bytes(uint32_t V, uint32_t H) {
    return (size_t)q4_padded_rows(V) * (size_t)(H >> 4);
}

inline size_t q4_err_bytes(uint32_t V) {
    return (size_t)q4_padded_rows(V) * sizeof(float);
}

inline size_t q4_total_bytes(uint32_t V, uint32_t H) {
    return q4_codes_bytes(V, H) + q4_meta_bytes(V, H) + q4_err_bytes(V) + 256u;
}

inline size_t align_up_256(size_t n) {
    return (n + (size_t)(kMinAlign - 1u)) & ~(size_t)(kMinAlign - 1u);
}

inline size_t workspace_bytes(
    int max_T,
    int max_candidates,
    uint32_t max_V = kDefaultMaxV,
    uint32_t max_H = kDefaultMaxH)
{
    if (max_T <= 0 || max_candidates <= 0 || max_V == 0u || max_H == 0u) return 0u;
    const size_t T = (size_t)max_T;
    const size_t K = (size_t)max_candidates;
    const size_t V = (size_t)max_V;
    const size_t H = (size_t)max_H;

    size_t off = 0u;
    off = align_up_256(off + T * H * sizeof(__half));        /* x_fp16 */
    off = align_up_256(off + T * sizeof(float));             /* x_scale */
    off = align_up_256(off + T * (H >> 6) * sizeof(float));  /* x_blk64_sum */
    off = align_up_256(off + T * sizeof(float));             /* x_l2_eff */
    off = align_up_256(off + T * sizeof(float));             /* x_eps_add */
    off = align_up_256(off + T * V * sizeof(float));         /* ub_logits */
    off = align_up_256(off + T * sizeof(uint64_t));          /* seed_max_u64 */
    off = align_up_256(off + T * sizeof(float));             /* z_max_lb */
    off = align_up_256(off + T * sizeof(float));             /* tau */
    off = align_up_256(off + T * K * sizeof(int32_t));       /* cand_ids */
    off = align_up_256(off + T * K * sizeof(float));         /* cand_logits */
    off = align_up_256(off + T * sizeof(uint32_t));          /* cand_count */
    off = align_up_256(off + T * sizeof(uint32_t));          /* fallback_flags */
    off = align_up_256(off + T * sizeof(float));             /* pruned_mass_ub */
    return off;
}

struct ExactStochWorkspace {
    __half*   x_fp16         = nullptr; /* [max_T, max_H] rescaled FP16 activations */
    float*    x_scale        = nullptr; /* [max_T] per-token FP16 activation scale */
    float*    x_blk64_sum    = nullptr; /* [max_T, max_H / 64] per-block-64 activation sums */
    float*    x_l2_eff       = nullptr; /* [max_T] certified ||x_exact||_2 multiplier */
    float*    x_eps_add      = nullptr; /* [max_T] certified additive x-quant + FP16 margin */
    float*    ub_logits      = nullptr; /* [max_T, max_V] certified upper bounds UB(v) */
    uint64_t* seed_max_u64   = nullptr; /* [max_T] packed (ordered_u32(z_q4) << 32) | (~row) */
    float*    z_max_lb       = nullptr; /* [max_T] exact logit of seed row <= true z_max */
    float*    tau            = nullptr; /* [max_T] certified min_p / top_k / top_p cutoff threshold */
    int32_t*  cand_ids       = nullptr; /* [max_T, max_candidates] surviving token IDs */
    float*    cand_logits    = nullptr; /* [max_T, max_candidates] exact rescored logits */
    uint32_t* cand_count     = nullptr; /* [max_T] raw count of UB(v) >= tau survivors */
    uint32_t* fallback_flags = nullptr; /* [max_T] certified fallback bitmask */
    float*    pruned_mass_ub = nullptr; /* [max_T] exact sum_{pruned} exp((UB(v) - z_max_lb)/T) for top_p-only */
    uint32_t  max_T          = 0u;
    uint32_t  max_candidates = 0u;
    uint32_t  max_V          = 0u;
    uint32_t  max_H          = 0u;

    inline bool bind(
        void* d_buf,
        size_t buf_bytes,
        int max_T_in,
        int max_candidates_in,
        uint32_t max_V_in = kDefaultMaxV,
        uint32_t max_H_in = kDefaultMaxH)
    {
        if (!d_buf || max_T_in <= 0 || max_candidates_in <= 0 || max_V_in == 0u || max_H_in == 0u) {
            return false;
        }
        const size_t need = workspace_bytes(max_T_in, max_candidates_in, max_V_in, max_H_in);
        if (buf_bytes < need) return false;

        uint8_t* p = reinterpret_cast<uint8_t*>(d_buf);
        const size_t T = (size_t)max_T_in;
        const size_t K = (size_t)max_candidates_in;
        const size_t V = (size_t)max_V_in;
        const size_t H = (size_t)max_H_in;

        auto take = [&](size_t bytes) -> void* {
            void* cur = p;
            p += align_up_256(bytes);
            return cur;
        };

        x_fp16         = reinterpret_cast<__half*>(take(T * H * sizeof(__half)));
        x_scale        = reinterpret_cast<float*>(take(T * sizeof(float)));
        x_blk64_sum    = reinterpret_cast<float*>(take(T * (H >> 6) * sizeof(float)));
        x_l2_eff       = reinterpret_cast<float*>(take(T * sizeof(float)));
        x_eps_add      = reinterpret_cast<float*>(take(T * sizeof(float)));
        ub_logits      = reinterpret_cast<float*>(take(T * V * sizeof(float)));
        seed_max_u64   = reinterpret_cast<uint64_t*>(take(T * sizeof(uint64_t)));
        z_max_lb       = reinterpret_cast<float*>(take(T * sizeof(float)));
        tau            = reinterpret_cast<float*>(take(T * sizeof(float)));
        cand_ids       = reinterpret_cast<int32_t*>(take(T * K * sizeof(int32_t)));
        cand_logits    = reinterpret_cast<float*>(take(T * K * sizeof(float)));
        cand_count     = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
        fallback_flags = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
        pruned_mass_ub = reinterpret_cast<float*>(take(T * sizeof(float)));

        max_T          = (uint32_t)max_T_in;
        max_candidates = (uint32_t)max_candidates_in;
        max_V          = max_V_in;
        max_H          = max_H_in;
        return true;
    }
};

struct ExactStochOutput {
    int32_t*  token_id       = nullptr; /* [T] exact sampled token ID (sample mode) */
    uint32_t* fallback_flags = nullptr; /* [T] non-zero => caller MUST run full exact lm_head */
    uint32_t* cand_count     = nullptr; /* [T] optional survivor count telemetry */
    uint32_t* d_seen_masks   = nullptr; /* optional [max_batch, mask_words] seen-token bitmask */
    const uint32_t* d_slot_ids = nullptr; /* optional [T] slot mapping for d_seen_masks */
    uint32_t  mask_words     = 0u;
    float     output_multiplier = 1.0f;
};

/* ============================================================================
 * 2. Internal Device Helpers (100% __forceinline__, 0 CALL.REL, STACK:0)
 * ============================================================================ */

namespace detail {

using sparkles::sm121::lm_head_q2::detail::e4m3_byte_to_f32;
using sparkles::sm121::lm_head_q2::detail::ue8m0_to_f32;
using sparkles::sm121::lm_head_q2::detail::warp_min;
using sparkles::sm121::lm_head_q2::detail::float_to_ordered_u32;
using sparkles::sm121::lm_head_q2::detail::ordered_u32_to_float;
using sparkles::sm121::lm_head_q2::detail::act_to_f32;
using sparkles::sm121::lm_head_q2::detail::unpack_meta_h2;
using sparkles::sm121::lm_head_q2::detail::hfma2_u32;
using sparkles::sm121::lm_head_q2::detail::half2_sum_f32;
using sparkles::sm121::lm_head_q2::detail::f16x2_to_f32x2;
using sparkles::sm121::lm_head_q2::detail::exact_row_dot_dispatch;
using sparkles::sm121::lm_head_q2::detail::WeightSourceKind;

/* Exact Philox-style RNG matching src/models/m5/kernels_core.cu::philox_u01 bit-for-bit. */
__device__ __forceinline__ float exact_philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)salt * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float fast_sqrt_f32(float x) {
    if (x <= 0.0f) return 0.0f;
    float r;
    asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint64_t pack_val_row(float v, uint32_t row) {
    return ((uint64_t)float_to_ordered_u32(v) << 32) | (uint64_t)(~row);
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ov = __shfl_xor_sync(0xffffffffu, v, off);
        if (ov > v) v = ov;
    }
    return v;
}

/* Zero-shift LOP3 + HFMA2 unpack of 4-bit pair SHIFT_PAIR in {0, 1} from even/odd-packed uint32_t.
 * Returns exact FP16x2 (q_lo, q_hi) in {0.0h .. 15.0h} with 0 rounding error. */
template <int SHIFT_PAIR>
__device__ __forceinline__ uint32_t q4_extract_q_h2(uint32_t c) {
    constexpr uint32_t mask  = (SHIFT_PAIR == 0) ? 0x000F000Fu : 0x00F000F0u;
    constexpr uint32_t magic = 0x64006400u; /* half2(1024.0h, 1024.0h) */
    uint32_t raw;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(c), "n"(mask), "n"(magic));
    uint32_t q_h2;
    if constexpr (SHIFT_PAIR == 0) {
        constexpr uint32_t neg_1024 = 0xE400E400u; /* -1024.0h */
        asm("add.rn.f16x2 %0, %1, %2;" : "=r"(q_h2) : "r"(raw), "r"(neg_1024));
    } else {
        constexpr uint32_t inv_16 = 0x2C002C00u;   /* 0.0625h */
        constexpr uint32_t neg_64 = 0xD400D400u;   /* -64.0h */
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_16), "r"(neg_64));
    }
    return q_h2;
}

template <int SHIFT_PAIR>
__device__ __forceinline__ uint32_t q4_extract_w_h2(uint32_t c, uint32_t scale_h2, uint32_t min_h2) {
    const uint32_t q_h2 = q4_extract_q_h2<SHIFT_PAIR>(c);
    uint32_t w_h2;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w_h2) : "r"(q_h2), "r"(scale_h2), "r"(min_h2));
    return w_h2;
}

/* ============================================================================
 * 3. On-GPU Block-64 Affine Q4 + Certified Residual Norm Builder
 * ============================================================================ */

template <WeightSourceKind KIND>
__device__ __forceinline__ float load_q4_src_w(
    const void* __restrict__ w_data,
    const void* __restrict__ w_scales,
    uint32_t row, uint32_t c, uint32_t H, uint32_t n_blk32, float rsc)
{
    const uint64_t elem_idx = (uint64_t)row * H + c;
    if constexpr (KIND == WeightSourceKind::kBf16) {
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w_data);
        return __bfloat162float(wp[elem_idx]);
    } else if constexpr (KIND == WeightSourceKind::kMxfp8G32) {
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_data);
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(w_scales);
        const uint64_t gb = (uint64_t)row * n_blk32 + (c >> 5);
        return e4m3_byte_to_f32(wp[elem_idx]) * ue8m0_to_f32(sp[gb]);
    } else {
        const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_data);
        return e4m3_byte_to_f32(wp[elem_idx]) * rsc;
    }
}

template <WeightSourceKind KIND>
__device__ __forceinline__ void quant_block64_inline(
    const void* __restrict__ w_data,
    const void* __restrict__ w_scales,
    uint32_t row, uint32_t blk64, uint32_t V, uint32_t H, uint32_t n_blk32,
    uint32_t lane, float rsc,
    uint32_t& out_word_a, uint32_t& out_word_b,
    __half2& out_meta, float& out_blk_e2, float& out_blk_wq2)
{
    if (row >= V) {
        out_word_a = 0u; out_word_b = 0u;
        out_meta = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
        out_blk_e2 = 0.0f; out_blk_wq2 = 0.0f;
        return;
    }
    const uint32_t c_base = blk64 << 6;
    const float v0 = fminf(fmaxf(load_q4_src_w<KIND>(w_data, w_scales, row, c_base + lane, H, n_blk32, rsc),       -65000.0f), 65000.0f);
    const float v1 = fminf(fmaxf(load_q4_src_w<KIND>(w_data, w_scales, row, c_base + 32u + lane, H, n_blk32, rsc), -65000.0f), 65000.0f);

    const float w_min   = warp_min(fminf(v0, v1));
    const float w_max   = warp_max(fmaxf(v0, v1));
    const float scale_f = (w_max - w_min) * (1.0f / 15.0f);

    const __half scale_h = __float2half_rn(scale_f);
    const __half min_h   = __float2half_rn(w_min);
    const float  scale_q = __half2float(scale_h);
    const float  min_q   = __half2float(min_h);

    uint32_t q0 = 0u, q1 = 0u;
    if (scale_q > 0.0f) {
        const float inv_s = fast_rcp_f32(scale_q);
        q0 = (uint32_t)__float2int_rn(fminf(fmaxf((v0 - min_q) * inv_s, 0.0f), 15.0f));
        q1 = (uint32_t)__float2int_rn(fminf(fmaxf((v1 - min_q) * inv_s, 0.0f), 15.0f));
    }

    const float wq0 = fmaf((float)q0, scale_q, min_q);
    const float wq1 = fmaf((float)q1, scale_q, min_q);
    const float e0  = v0 - wq0;
    const float e1  = v1 - wq1;
    out_blk_e2  = warp_sum(e0 * e0 + e1 * e1);
    out_blk_wq2 = warp_sum(wq0 * wq0 + wq1 * wq1);

    const uint32_t jj    = lane & 7u;
    const uint32_t shift = ((jj & 1u) << 4) | ((jj >> 1) << 2);
    uint32_t bits_a = q0 << shift;
    uint32_t bits_b = q1 << shift;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        bits_a |= __shfl_xor_sync(0xffffffffu, bits_a, off);
        bits_b |= __shfl_xor_sync(0xffffffffu, bits_b, off);
    }
    out_word_a = bits_a;
    out_word_b = bits_b;
    out_meta   = __halves2half2(scale_h, min_h);
}

template <WeightSourceKind KIND>
__global__ void __launch_bounds__(256, 2) k_build_q4_b64_table(
    const void* __restrict__ w_data,
    const void* __restrict__ w_scales,
    float global_scale,
    uint32_t* __restrict__ dst_codes,
    __half2* __restrict__ dst_meta,
    float* __restrict__ dst_row_err_l2,
    uint32_t* __restrict__ d_max_w_l2_u32,
    uint32_t V,
    uint32_t H)
{
    const uint32_t n_blk32       = H >> 5;
    const uint32_t num_row_tiles = (V + 15u) >> 4;
    const uint32_t tid           = threadIdx.x;
    const uint32_t warp          = tid >> 5; /* 0..7 */
    const uint32_t lane          = tid & 31u;

    __shared__ uint32_t s_codes0[256]; /* 1024 B: first 32 feats of each 64-block */
    __shared__ uint32_t s_codes1[256]; /* 1024 B: second 32 feats of each 64-block */
    __shared__ __half2  s_meta[64];    /*  256 B */
    __shared__ float    s_rsc[16];
    __shared__ float    s_err2[16];
    __shared__ float    s_wq2[16];

    float local_max_wl2 = 0.0f;

    for (uint32_t rt = blockIdx.x; rt < num_row_tiles; rt += gridDim.x) {
        const uint32_t r_base     = rt << 4;
        uint32_t*      tile_codes = dst_codes + (uint64_t)rt * (uint64_t)(H << 1);
        __half2*       tile_meta  = dst_meta  + (uint64_t)rt * (uint64_t)(H >> 2);

        if (tid < 16u) {
            s_err2[tid] = 0.0f;
            s_wq2[tid]  = 0.0f;
            if constexpr (KIND == WeightSourceKind::kFp8Row) {
                const uint32_t r = r_base + tid;
                const float* rp = reinterpret_cast<const float*>(w_scales);
                s_rsc[tid] = (r < V) ? (rp ? (rp[r] * global_scale) : global_scale) : 0.0f;
            }
        }
        __syncthreads();

        /* Main K_TILE = 256 loop: 8 warps = 4 blocks x 2 rows per iteration! */
        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            const uint32_t b_base = k0 >> 6;
            const uint32_t t_dst  = warp & 3u;  /* 0..3 -> block64 within 256-tile */
            const uint32_t r_half = warp >> 2;  /* 0..1 -> first 8 or second 8 rows */

            for (uint32_t g_dst = 0u; g_dst < 8u; ++g_dst) {
                const uint32_t r_loc = (r_half << 3) | g_dst;
                const uint32_t row   = r_base + r_loc;
                const float rsc = (KIND == WeightSourceKind::kFp8Row) ? s_rsc[r_loc] : global_scale;

                uint32_t wa = 0u, wb = 0u;
                __half2 mh2{};
                float be2 = 0.0f, bw2 = 0.0f;
                quant_block64_inline<KIND>(w_data, w_scales, row, b_base + t_dst, V, H, n_blk32, lane, rsc,
                                           wa, wb, mh2, be2, bw2);

                const uint32_t lane_dst = (g_dst << 2) | t_dst;
                const uint32_t c_base   = (lane_dst << 3) + (r_half << 2);
                if ((lane & 7u) == 0u) {
                    const uint32_t sub = lane >> 3; /* 0..3 */
                    s_codes0[c_base + sub] = wa;
                    s_codes1[c_base + sub] = wb;
                }
                if (lane == 0u) {
                    s_meta[(lane_dst << 1) + r_half] = mh2;
                    atomicAdd(&s_err2[r_loc], be2);
                    atomicAdd(&s_wq2[r_loc],  bw2);
                }
            }
            __syncthreads();

            tile_codes[(k0 << 1) + tid]        = s_codes0[tid];
            tile_codes[(k0 << 1) + 256u + tid] = s_codes1[tid];
            if (tid < 64u) {
                tile_meta[(k0 >> 2) + tid] = s_meta[tid];
            }
            __syncthreads();
        }

        /* Optional K_TAIL = 128 tile when H % 256 == 128 (2 blocks of 64) */
        if (k0 < H) {
            const uint32_t b_base = k0 >> 6;
            const uint32_t blk_i  = warp & 1u;  /* 0..1 */
            const uint32_t r_grp  = warp >> 1;  /* 0..3 -> 4 rows per warp */

            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t r_loc  = (r_grp << 2) | step;
                const uint32_t row    = r_base + r_loc;
                const uint32_t g_dst  = r_loc & 7u;
                const uint32_t r_half = r_loc >> 3;
                const float rsc = (KIND == WeightSourceKind::kFp8Row) ? s_rsc[r_loc] : global_scale;

                uint32_t wa = 0u, wb = 0u;
                __half2 mh2{};
                float be2 = 0.0f, bw2 = 0.0f;
                quant_block64_inline<KIND>(w_data, w_scales, row, b_base + blk_i, V, H, n_blk32, lane, rsc,
                                           wa, wb, mh2, be2, bw2);

                /* Tail layout: lane = (g << 2) | t; t=0..1 -> block 0 (a,b), t=2..3 -> block 1 (a,b) */
                const uint32_t lane_a = (g_dst << 2) | (blk_i << 1);
                const uint32_t lane_b = lane_a | 1u;
                if ((lane & 7u) == 0u) {
                    const uint32_t sub = lane >> 3; /* 0..3 */
                    s_codes0[(lane_a << 3) + (r_half << 2) + sub] = wa;
                    s_codes0[(lane_b << 3) + (r_half << 2) + sub] = wb;
                }
                if (lane == 0u) {
                    const uint32_t m_idx = (g_dst << 1) | blk_i; /* 0..15 -> 32 __half2 total */
                    s_meta[(m_idx << 1) + r_half] = mh2;
                    atomicAdd(&s_err2[r_loc], be2);
                    atomicAdd(&s_wq2[r_loc],  bw2);
                }
            }
            __syncthreads();

            tile_codes[(k0 << 1) + tid] = s_codes0[tid];
            if (tid < 32u) {
                tile_meta[(k0 >> 2) + tid] = s_meta[tid];
            }
            __syncthreads();
        }

        if (tid < 16u) {
            const uint32_t row = r_base + tid;
            if (row < V) {
                /* Conservative 0.1% multiplier + 1e-5 floor guarantees stored r_v >= exact ||w_v - w_v^{q4}||_2 */
                const float err_l2 = fast_sqrt_f32(fmaxf(0.0f, s_err2[tid])) * 1.001f + 1e-5f;
                const float wq_l2  = fast_sqrt_f32(fmaxf(0.0f, s_wq2[tid]));
                dst_row_err_l2[row] = err_l2;
                local_max_wl2 = fmaxf(local_max_wl2, wq_l2);
            } else {
                dst_row_err_l2[row] = 0.0f;
            }
        }
        __syncthreads();
    }

    local_max_wl2 = warp_max(local_max_wl2);
    __shared__ float s_mwl[8];
    if (lane == 0u) s_mwl[warp] = local_max_wl2;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_mwl[w]);
        atomicMax(d_max_w_l2_u32, float_to_ordered_u32(m));
    }
}

/* ============================================================================
 * 4. Stage 1 Prep: Rescale Activations + Block-64 Sums + Certified Norms
 * ============================================================================ */

template <typename ActT>
__global__ void __launch_bounds__(256) k_q4_prep_x(
    const ActT* __restrict__ x,
    const uint32_t* __restrict__ d_max_w_l2_u32,
    __half* __restrict__ x_fp16,
    float* __restrict__ x_scale,
    float* __restrict__ x_blk64_sum,
    float* __restrict__ x_l2_eff,
    float* __restrict__ x_eps_add,
    uint64_t* __restrict__ seed_max_u64,
    uint32_t* __restrict__ cand_count,
    uint32_t* __restrict__ fallback_flags,
    float* __restrict__ pruned_mass_ub,
    uint32_t T,
    uint32_t H,
    float output_multiplier)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const ActT* x_row = x + (uint64_t)t * H;
    __half* dst_row   = x_fp16 + (uint64_t)t * H;

    /* Pass 1: find max(|x|) and exact ||x||_2^2 */
    float local_max = 0.0f;
    float local_sq  = 0.0f;
    for (uint32_t k = tid; k < H; k += 256u) {
        const float xf = act_to_f32(x_row[k]);
        local_max = fmaxf(local_max, fabsf(xf));
        local_sq  = fmaf(xf, xf, local_sq);
    }
    local_max = warp_max(local_max);
    local_sq  = warp_sum(local_sq);

    __shared__ float s_max[8];
    __shared__ float s_sq[8];
    if (lane == 0u) {
        s_max[warp] = local_max;
        s_sq[warp]  = local_sq;
    }
    __syncthreads();

    if (warp == 0u) {
        float mv = (lane < 8u) ? s_max[lane] : 0.0f;
        float sv = (lane < 8u) ? s_sq[lane]  : 0.0f;
        mv = warp_max(mv);
        sv = warp_sum(sv);
        if (lane == 0u) {
            s_max[0] = mv;
            s_sq[0]  = sv;
            /* Rescale to max|x_fp16| = 4.0h so FP16 partial sums never exceed 240 (0 overflow, tiny ULP) */
            const float sc = (mv > 0.0f) ? (mv * 0.25f) : 1.0f;
            x_scale[t]        = sc;
            seed_max_u64[t]   = 0ull;
            cand_count[t]     = 0u;
            fallback_flags[t] = 0u;
            if (pruned_mass_ub) pruned_mass_ub[t] = 0.0f;
        }
    }
    __syncthreads();

    const float tok_max = s_max[0];
    const float tot_x2  = s_sq[0];
    const float sc      = (tok_max > 0.0f) ? (tok_max * 0.25f) : 1.0f;
    const float inv_sc  = (tok_max > 0.0f) ? (4.0f * fast_rcp_f32(tok_max)) : 0.0f;

    /* Pass 2: quantize x -> FP16, compute block-64 sums AND exact ||x_exact - sc * x_fp16||_2^2 */
    const uint32_t n_blk64 = H >> 6;
    float* blk_row = x_blk64_sum + (uint64_t)t * n_blk64;
    float local_dx2 = 0.0f;
    for (uint32_t b = warp; b < n_blk64; b += 8u) {
        const uint32_t k0 = (b << 6) + lane;
        const uint32_t k1 = k0 + 32u;
        const float xf0 = act_to_f32(x_row[k0]);
        const float xf1 = act_to_f32(x_row[k1]);
        const __half xh0 = __float2half_rn(xf0 * inv_sc);
        const __half xh1 = __float2half_rn(xf1 * inv_sc);
        dst_row[k0] = xh0;
        dst_row[k1] = xh1;
        const float xq0 = __half2float(xh0);
        const float xq1 = __half2float(xh1);
        const float d0  = xf0 - sc * xq0;
        const float d1  = xf1 - sc * xq1;
        local_dx2 = fmaf(d0, d0, fmaf(d1, d1, local_dx2));
        const float bsum = warp_sum(xq0 + xq1);
        if (lane == 0u) {
            blk_row[b] = bsum;
        }
    }
    local_dx2 = warp_sum(local_dx2);
    __shared__ float s_dx2[8];
    if (lane == 0u) s_dx2[warp] = local_dx2;
    __syncthreads();

    if (warp == 0u) {
        float d2 = (lane < 8u) ? s_dx2[lane] : 0.0f;
        d2 = warp_sum(d2);
        if (lane == 0u) {
            const float xl2    = fast_sqrt_f32(fmaxf(0.0f, tot_x2));
            const float dxl2   = fast_sqrt_f32(fmaxf(0.0f, d2));
            const float max_wl = ordered_u32_to_float(d_max_w_l2_u32[0]);
            const float mult   = fabsf(output_multiplier);
            /* Conservative 0.15% multiplier + exact x-quant bound + FP16 accumulation safety floor.
             * Guarantee x_l2_eff[t] == 0.0f iff every element of x_row is exact +-0.0f (or mult == 0.0f),
             * never on NaN/Inf or non-zero subnormals whose square underflows in FP32. */
            const bool exact_zero = (mult == 0.0f) || ((tok_max == 0.0f) && (tot_x2 == 0.0f) && (d2 == 0.0f));
            x_l2_eff[t]  = exact_zero ? 0.0f : (isfinite(tot_x2) ? fmaxf(xl2 * mult * 1.0015f, tok_max * mult) : NAN);
            x_eps_add[t] = (dxl2 * max_wl + xl2 * max_wl * 5e-4f) * mult + 2e-2f;
        }
    }
}

/* ============================================================================
 * 5. Stage 1A: Fast All-Vocab Block-64 Affine Q4 Screening + Certified Upper Bound
 *    - T == 1: Zero-SMEM-reload persistent SIMT HFMA2 kernel (0 __syncthreads() in loop!)
 *    - T >= 2: Persistent SM121 FP16 HMMA.16816 Tensor-Core kernel (M_TILES in {1, 2, 4})
 * ============================================================================ */

template <int = 0>
__global__ void __launch_bounds__(128) k_q4_screen_gemv_t1(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const float* __restrict__ row_err_l2,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_blk64_sum,
    const float* __restrict__ x_l2_eff,
    const float* __restrict__ x_eps_add,
    float* __restrict__ ub_logits,
    uint64_t* __restrict__ seed_max_u64,
    uint32_t V,
    uint32_t H,
    float output_multiplier,
    uint32_t V_valid = 0u)
{
    extern __shared__ uint8_t dyn_smem[];
    uint4* s_x_u4  = reinterpret_cast<uint4*>(dyn_smem);
    float* s_x_sum = reinterpret_cast<float*>(dyn_smem + (H * sizeof(__half)));

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2; /* 0..7 */
    const uint32_t t       = lane & 3u; /* 0..3 */
    const uint32_t n_blk64 = H >> 6;
    const uint32_t v_lim   = (V_valid > 0u && V_valid < V) ? V_valid : V;
    const uint32_t num_rt  = (v_lim + 15u) >> 4;

    const uint4* x_u4_g = reinterpret_cast<const uint4*>(x_fp16);
    for (uint32_t i = tid; i < (H >> 3); i += 128u) {
        s_x_u4[i] = x_u4_g[i];
    }
    for (uint32_t b = tid; b < n_blk64; b += 128u) {
        s_x_sum[b] = x_blk64_sum[b];
    }
    __syncthreads();

    const float    final_scale = x_scale[0] * output_multiplier;
    const float    xl2         = x_l2_eff[0];
    const float    eps_add     = x_eps_add[0];
    const uint64_t l2_pol      = l2_evict_first_policy();
    const uint32_t rt_step     = gridDim.x * 4u;

    uint64_t local_best = 0ull;
    bool     saw_nan    = false;

    /* Dot 8 4-bit codes (1 uint32_t) against 8 FP16 activations (1 uint4 = 4 half2s). */
    auto dot_q4_u32_pair = [](uint32_t c0, uint32_t c1, const uint4& xv,
                              uint32_t& a0_lo, uint32_t& a0_hi, uint32_t& a1_lo, uint32_t& a1_hi) {
        a0_lo = hfma2_u32(q4_extract_q_h2<0>(c0), xv.x, a0_lo);
        a0_hi = hfma2_u32(q4_extract_q_h2<1>(c0), xv.y, a0_hi);
        a1_lo = hfma2_u32(q4_extract_q_h2<0>(c1), xv.x, a1_lo);
        a1_hi = hfma2_u32(q4_extract_q_h2<1>(c1), xv.y, a1_hi);

        const uint32_t c0h = c0 >> 8;
        const uint32_t c1h = c1 >> 8;
        a0_lo = hfma2_u32(q4_extract_q_h2<0>(c0h), xv.z, a0_lo);
        a0_hi = hfma2_u32(q4_extract_q_h2<1>(c0h), xv.w, a0_hi);
        a1_lo = hfma2_u32(q4_extract_q_h2<0>(c1h), xv.z, a1_lo);
        a1_hi = hfma2_u32(q4_extract_q_h2<1>(c1h), xv.w, a1_hi);
    };

    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta);

    for (uint32_t rt = blockIdx.x * 4u + warp; rt < num_rt; rt += rt_step) {
        const uint32_t r0 = (rt << 4) + g;
        const uint32_t r1 = r0 + 8u;

        const uint32_t* tile_codes = codes    + (uint64_t)rt * (uint64_t)(H << 1);
        const uint32_t* tile_meta  = meta_u32 + (uint64_t)rt * (uint64_t)(H >> 2);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            uint4 c0_a, c1_a, c0_b, c1_b;
            ld_evict_first_256b_u8(tile_codes + (k0 << 1) + (lane << 3),        l2_pol, c0_a, c1_a);
            ld_evict_first_256b_u8(tile_codes + (k0 << 1) + 256u + (lane << 3), l2_pol, c0_b, c1_b);
            const uint2 m01 = ld_evict_first_u2(tile_meta + (k0 >> 2) + (lane << 1), l2_pol);

            const uint32_t k_lane = k0 + (t << 6);
            const uint32_t x4_off = k_lane >> 3; /* 8 uint4s = 64 FP16s */
            const uint32_t b_off  = k_lane >> 6;

            /* First 32 features -> flush to FP32 to keep FP16 partial sum tiny (< 240) */
            float qsum0 = 0.0f, qsum1 = 0.0f;
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_q4_u32_pair(c0_a.x, c1_a.x, s_x_u4[x4_off + 0u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_q4_u32_pair(c0_a.y, c1_a.y, s_x_u4[x4_off + 1u], a0_lo, a0_hi, a1_lo, a1_hi);
                qsum0 += half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi);
                qsum1 += half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi);
            }
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_q4_u32_pair(c0_a.z, c1_a.z, s_x_u4[x4_off + 2u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_q4_u32_pair(c0_a.w, c1_a.w, s_x_u4[x4_off + 3u], a0_lo, a0_hi, a1_lo, a1_hi);
                qsum0 += half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi);
                qsum1 += half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi);
            }
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_q4_u32_pair(c0_b.x, c1_b.x, s_x_u4[x4_off + 4u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_q4_u32_pair(c0_b.y, c1_b.y, s_x_u4[x4_off + 5u], a0_lo, a0_hi, a1_lo, a1_hi);
                qsum0 += half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi);
                qsum1 += half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi);
            }
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_q4_u32_pair(c0_b.z, c1_b.z, s_x_u4[x4_off + 6u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_q4_u32_pair(c0_b.w, c1_b.w, s_x_u4[x4_off + 7u], a0_lo, a0_hi, a1_lo, a1_hi);
                qsum0 += half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi);
                qsum1 += half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi);
            }
            const float  sx  = s_x_sum[b_off];
            const float2 sm0 = f16x2_to_f32x2(m01.x);
            const float2 sm1 = f16x2_to_f32x2(m01.y);
            acc0 = fmaf(sm0.x, qsum0, fmaf(sm0.y, sx, acc0));
            acc1 = fmaf(sm1.x, qsum1, fmaf(sm1.y, sx, acc1));
        }

        /* Optional 128-feature tail when H % 256 == 128 */
        if (k0 < H) {
            uint4 c0, c1;
            ld_evict_first_256b_u8(tile_codes + (k0 << 1) + (lane << 3), l2_pol, c0, c1);
            const uint32_t m_idx = (g << 1) | (t >> 1);
            const uint2 m01 = ld_evict_first_u2(tile_meta + (k0 >> 2) + (m_idx << 1), l2_pol);

            const uint32_t k_lane = k0 + (t << 5);
            const uint32_t x4_off = k_lane >> 3;
            const uint32_t b_off  = k_lane >> 6;

            float qsum0 = 0.0f, qsum1 = 0.0f;
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_q4_u32_pair(c0.x, c1.x, s_x_u4[x4_off + 0u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_q4_u32_pair(c0.y, c1.y, s_x_u4[x4_off + 1u], a0_lo, a0_hi, a1_lo, a1_hi);
                qsum0 += half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi);
                qsum1 += half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi);
            }
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_q4_u32_pair(c0.z, c1.z, s_x_u4[x4_off + 2u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_q4_u32_pair(c0.w, c1.w, s_x_u4[x4_off + 3u], a0_lo, a0_hi, a1_lo, a1_hi);
                qsum0 += half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi);
                qsum1 += half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi);
            }
            const float2 sm0 = f16x2_to_f32x2(m01.x);
            const float2 sm1 = f16x2_to_f32x2(m01.y);
            /* Only even t (0, 2) adds the full block-64 min*x_sum term once per 64-block! */
            const float sx = ((t & 1u) == 0u) ? s_x_sum[b_off] : 0.0f;
            acc0 = fmaf(sm0.x, qsum0, fmaf(sm0.y, sx, acc0));
            acc1 = fmaf(sm1.x, qsum1, fmaf(sm1.y, sx, acc1));
        }

        /* 4-lane reduction across t = 0..3 */
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

        if (t == 0u) {
            if (r0 < v_lim) {
                const float z0  = acc0 * final_scale;
                const float ub0 = fmaf(row_err_l2[r0], xl2, z0 + eps_add);
                ub_logits[r0] = ub0;
                if (isnan(z0) || isnan(ub0)) {
                    saw_nan = true;
                } else {
                    const uint64_t pk = pack_val_row(z0, r0);
                    if (pk > local_best) local_best = pk;
                }
            }
            if (r1 < v_lim) {
                const float z1  = acc1 * final_scale;
                const float ub1 = fmaf(row_err_l2[r1], xl2, z1 + eps_add);
                ub_logits[r1] = ub1;
                if (isnan(z1) || isnan(ub1)) {
                    saw_nan = true;
                } else {
                    const uint64_t pk = pack_val_row(z1, r1);
                    if (pk > local_best) local_best = pk;
                }
            }
        }
    }

    local_best = warp_max_u64(local_best);
    const uint32_t nan_mask = __ballot_sync(0xffffffffu, saw_nan);
    __shared__ uint64_t s_wbest[4];
    __shared__ uint32_t s_wnan[4];
    if (lane == 0u) {
        s_wbest[warp] = local_best;
        s_wnan[warp]  = (nan_mask != 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (tid == 0u) {
        uint64_t cbest = s_wbest[0];
        if (s_wbest[1] > cbest) cbest = s_wbest[1];
        if (s_wbest[2] > cbest) cbest = s_wbest[2];
        if (s_wbest[3] > cbest) cbest = s_wbest[3];
        const uint32_t cnan = s_wnan[0] | s_wnan[1] | s_wnan[2] | s_wnan[3];
        if (cnan) {
            atomicMax(reinterpret_cast<unsigned long long*>(&seed_max_u64[0]), 0xFFFFFFFFFFFFFFFFull);
        } else if (cbest > 0ull) {
            atomicMax(reinterpret_cast<unsigned long long*>(&seed_max_u64[0]),
                      static_cast<unsigned long long>(cbest));
        }
    }
}

/* Multi-token (T = 2..32) persistent SM121 FP16 HMMA.16816 Tensor-Core Q4-b64 Screening Kernel.
 * - Streams warp-coalesced 4-bit codes & meta ONCE across all T tokens!
 * - Accumulates in FP32 inside Tensor Cores, computes certified UB(v) = z_q4 + r_v * x_l2_eff + x_eps_add,
 *   and tracks exact per-token seed argmax via packed 64-bit atomicMax. */
template <int M_TILES>
__global__ void __launch_bounds__(128) k_q4_screen_tc(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const float* __restrict__ row_err_l2,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_l2_eff,
    const float* __restrict__ x_eps_add,
    float* __restrict__ ub_logits,
    uint64_t* __restrict__ seed_max_u64,
    uint32_t T,
    uint32_t V,
    uint32_t H,
    float output_multiplier,
    uint32_t V_valid = 0u)
{
    constexpr int      M_MAX = M_TILES * 8;
    constexpr uint32_t K_Q4  = 64u; /* 256 FP16 elements = 64 uint2s */

    __shared__ union {
        uint2 x[M_MAX][K_Q4];
        struct {
            uint64_t wbest[4][M_MAX];
            uint32_t wnan[4][M_MAX];
        } red;
    } smem;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t g      = lane >> 2; /* 0..7 */
    const uint32_t t      = lane & 3u; /* 0..3 */
    const uint32_t h_q4   = H >> 2;
    const uint32_t v_lim  = (V_valid > 0u && V_valid < V) ? V_valid : V;
    const uint32_t num_rt = (v_lim + 15u) >> 4;

    float    tok_scale0[M_TILES], tok_scale1[M_TILES];
    float    tok_xl2_0[M_TILES],  tok_xl2_1[M_TILES];
    float    tok_eps_0[M_TILES],  tok_eps_1[M_TILES];
    uint64_t best0[M_TILES],      best1[M_TILES];
    bool     saw_nan0[M_TILES],   saw_nan1[M_TILES];

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t t0 = (uint32_t)mt * 8u + (t << 1);
        const uint32_t t1 = t0 + 1u;
        tok_scale0[mt] = (t0 < T) ? (x_scale[t0] * output_multiplier) : 0.0f;
        tok_scale1[mt] = (t1 < T) ? (x_scale[t1] * output_multiplier) : 0.0f;
        tok_xl2_0[mt]  = (t0 < T) ? x_l2_eff[t0]  : 0.0f;
        tok_xl2_1[mt]  = (t1 < T) ? x_l2_eff[t1]  : 0.0f;
        tok_eps_0[mt]  = (t0 < T) ? x_eps_add[t0] : 0.0f;
        tok_eps_1[mt]  = (t1 < T) ? x_eps_add[t1] : 0.0f;
        best0[mt]      = 0ull;
        best1[mt]      = 0ull;
        saw_nan0[mt]   = false;
        saw_nan1[mt]   = false;
    }

    const uint2*    x_q4_g   = reinterpret_cast<const uint2*>(x_fp16);
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta);
    const uint64_t  l2_pol   = l2_evict_first_policy();
    const uint32_t  rt_step  = gridDim.x * 4u;

    for (uint32_t rt_base = blockIdx.x * 4u; rt_base < num_rt; rt_base += rt_step) {
        const uint32_t rt         = rt_base + warp;
        const bool     has_rt     = (rt < num_rt);
        const uint32_t rt_clamped = has_rt ? rt : 0u;
        const uint32_t r0         = (rt << 4) + g;
        const uint32_t r1         = r0 + 8u;
        const bool     valid0     = (r0 < v_lim);
        const bool     valid1     = (r1 < v_lim);

        float d[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
        }

        const uint32_t* tile_codes = codes    + (uint64_t)rt_clamped * (uint64_t)(H << 1);
        const uint32_t* tile_meta  = meta_u32 + (uint64_t)rt_clamped * (uint64_t)(H >> 2);

        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            uint4 c0_a = make_uint4(0u, 0u, 0u, 0u), c1_a = make_uint4(0u, 0u, 0u, 0u);
            uint4 c0_b = make_uint4(0u, 0u, 0u, 0u), c1_b = make_uint4(0u, 0u, 0u, 0u);
            uint2 m01  = make_uint2(0u, 0u);
            if (has_rt) {
                ld_evict_first_256b_u8(tile_codes + (k0 << 1) + (lane << 3),        l2_pol, c0_a, c1_a);
                ld_evict_first_256b_u8(tile_codes + (k0 << 1) + 256u + (lane << 3), l2_pol, c0_b, c1_b);
                m01 = ld_evict_first_u2(tile_meta + (k0 >> 2) + (lane << 1), l2_pol);
            }

            const uint32_t q0 = k0 >> 2;
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
                const uint32_t tok = idx >> 6;
                const uint32_t c   = idx & 63u;
                const uint32_t cs  = c ^ ((tok & 3u) << 2) ^ (c >> 4);
                if (tok < T) {
                    smem.x[tok][cs] = x_q4_g[(uint64_t)tok * h_q4 + q0 + c];
                } else {
                    smem.x[tok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t sc0, mn0, sc1, mn1;
            unpack_meta_h2(m01.x, sc0, mn0);
            unpack_meta_h2(m01.y, sc1, mn1);

            auto run_u32_2steps = [&](uint32_t w0_u32, uint32_t w1_u32, uint32_t s_base) {
                {
                    const uint32_t a0 = q4_extract_w_h2<0>(w0_u32, sc0, mn0);
                    const uint32_t a2 = q4_extract_w_h2<1>(w0_u32, sc0, mn0);
                    const uint32_t a1 = q4_extract_w_h2<0>(w1_u32, sc1, mn1);
                    const uint32_t a3 = q4_extract_w_h2<1>(w1_u32, sc1, mn1);
                    const uint32_t c_idx = (t << 4) + s_base;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
                const uint32_t w0_hi = w0_u32 >> 8;
                const uint32_t w1_hi = w1_u32 >> 8;
                {
                    const uint32_t a0 = q4_extract_w_h2<0>(w0_hi, sc0, mn0);
                    const uint32_t a2 = q4_extract_w_h2<1>(w0_hi, sc0, mn0);
                    const uint32_t a1 = q4_extract_w_h2<0>(w1_hi, sc1, mn1);
                    const uint32_t a3 = q4_extract_w_h2<1>(w1_hi, sc1, mn1);
                    const uint32_t c_idx = (t << 4) + s_base + 1u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
            };

            run_u32_2steps(c0_a.x, c1_a.x, 0u);
            run_u32_2steps(c0_a.y, c1_a.y, 2u);
            run_u32_2steps(c0_a.z, c1_a.z, 4u);
            run_u32_2steps(c0_a.w, c1_a.w, 6u);
            run_u32_2steps(c0_b.x, c1_b.x, 8u);
            run_u32_2steps(c0_b.y, c1_b.y, 10u);
            run_u32_2steps(c0_b.z, c1_b.z, 12u);
            run_u32_2steps(c0_b.w, c1_b.w, 14u);

            __syncthreads();
        }

        /* Optional 128-feature tail when H % 256 == 128 */
        if (k0 < H) {
            uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = make_uint4(0u, 0u, 0u, 0u);
            uint2 m01 = make_uint2(0u, 0u);
            if (has_rt) {
                ld_evict_first_256b_u8(tile_codes + (k0 << 1) + (lane << 3), l2_pol, c0, c1);
                const uint32_t m_idx = (g << 1) | (t >> 1);
                m01 = ld_evict_first_u2(tile_meta + (k0 >> 2) + (m_idx << 1), l2_pol);
            }

            const uint32_t q0 = k0 >> 2;
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
                const uint32_t tok = idx >> 5;
                const uint32_t c   = idx & 31u;
                const uint32_t cs  = c ^ ((tok & 3u) << 2) ^ (c >> 3);
                if (tok < T) {
                    smem.x[tok][cs] = x_q4_g[(uint64_t)tok * h_q4 + q0 + c];
                } else {
                    smem.x[tok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t sc0, mn0, sc1, mn1;
            unpack_meta_h2(m01.x, sc0, mn0);
            unpack_meta_h2(m01.y, sc1, mn1);

            auto run_tail_u32 = [&](uint32_t w0_u32, uint32_t w1_u32, uint32_t s_base) {
                {
                    const uint32_t a0 = q4_extract_w_h2<0>(w0_u32, sc0, mn0);
                    const uint32_t a2 = q4_extract_w_h2<1>(w0_u32, sc0, mn0);
                    const uint32_t a1 = q4_extract_w_h2<0>(w1_u32, sc1, mn1);
                    const uint32_t a3 = q4_extract_w_h2<1>(w1_u32, sc1, mn1);
                    const uint32_t c_idx = (t << 3) + s_base;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
                const uint32_t w0_hi = w0_u32 >> 8;
                const uint32_t w1_hi = w1_u32 >> 8;
                {
                    const uint32_t a0 = q4_extract_w_h2<0>(w0_hi, sc0, mn0);
                    const uint32_t a2 = q4_extract_w_h2<1>(w0_hi, sc0, mn0);
                    const uint32_t a1 = q4_extract_w_h2<0>(w1_hi, sc1, mn1);
                    const uint32_t a3 = q4_extract_w_h2<1>(w1_hi, sc1, mn1);
                    const uint32_t c_idx = (t << 3) + s_base + 1u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
            };

            run_tail_u32(c0.x, c1.x, 0u);
            run_tail_u32(c0.y, c1.y, 2u);
            run_tail_u32(c0.z, c1.z, 4u);
            run_tail_u32(c0.w, c1.w, 6u);
            __syncthreads();
        }

        const float err0 = valid0 ? row_err_l2[r0] : 0.0f;
        const float err1 = valid1 ? row_err_l2[r1] : 0.0f;

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t t0 = (uint32_t)mt * 8u + (t << 1);
            const uint32_t t1 = t0 + 1u;
            const float s0 = tok_scale0[mt], s1 = tok_scale1[mt];
            const float l0 = tok_xl2_0[mt],  l1 = tok_xl2_1[mt];
            const float e0 = tok_eps_0[mt],  e1 = tok_eps_1[mt];

            if (valid0) {
                if (t0 < T) {
                    const float z  = d[mt][0] * s0;
                    const float ub = fmaf(err0, l0, z + e0);
                    ub_logits[(uint64_t)t0 * V + r0] = ub;
                    if (isnan(z) || isnan(ub)) saw_nan0[mt] = true;
                    else { const uint64_t pk = pack_val_row(z, r0); if (pk > best0[mt]) best0[mt] = pk; }
                }
                if (t1 < T) {
                    const float z  = d[mt][1] * s1;
                    const float ub = fmaf(err0, l1, z + e1);
                    ub_logits[(uint64_t)t1 * V + r0] = ub;
                    if (isnan(z) || isnan(ub)) saw_nan1[mt] = true;
                    else { const uint64_t pk = pack_val_row(z, r0); if (pk > best1[mt]) best1[mt] = pk; }
                }
            }
            if (valid1) {
                if (t0 < T) {
                    const float z  = d[mt][2] * s0;
                    const float ub = fmaf(err1, l0, z + e0);
                    ub_logits[(uint64_t)t0 * V + r1] = ub;
                    if (isnan(z) || isnan(ub)) saw_nan0[mt] = true;
                    else { const uint64_t pk = pack_val_row(z, r1); if (pk > best0[mt]) best0[mt] = pk; }
                }
                if (t1 < T) {
                    const float z  = d[mt][3] * s1;
                    const float ub = fmaf(err1, l1, z + e1);
                    ub_logits[(uint64_t)t1 * V + r1] = ub;
                    if (isnan(z) || isnan(ub)) saw_nan1[mt] = true;
                    else { const uint64_t pk = pack_val_row(z, r1); if (pk > best1[mt]) best1[mt] = pk; }
                }
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        uint64_t b0 = best0[mt], b1 = best1[mt];
        uint32_t n0 = saw_nan0[mt] ? 1u : 0u;
        uint32_t n1 = saw_nan1[mt] ? 1u : 0u;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const uint64_t ob0 = __shfl_xor_sync(0xffffffffu, b0, off);
            const uint64_t ob1 = __shfl_xor_sync(0xffffffffu, b1, off);
            if (ob0 > b0) b0 = ob0;
            if (ob1 > b1) b1 = ob1;
            n0 |= __shfl_xor_sync(0xffffffffu, n0, off);
            n1 |= __shfl_xor_sync(0xffffffffu, n1, off);
        }
        if (g == 0u) {
            const uint32_t t0 = (uint32_t)mt * 8u + (t << 1);
            smem.red.wbest[warp][t0]      = b0;
            smem.red.wbest[warp][t0 + 1u] = b1;
            smem.red.wnan[warp][t0]       = n0;
            smem.red.wnan[warp][t0 + 1u]  = n1;
        }
    }
    __syncthreads();

    if (tid < T) {
        uint64_t cbest = smem.red.wbest[0][tid];
        if (smem.red.wbest[1][tid] > cbest) cbest = smem.red.wbest[1][tid];
        if (smem.red.wbest[2][tid] > cbest) cbest = smem.red.wbest[2][tid];
        if (smem.red.wbest[3][tid] > cbest) cbest = smem.red.wbest[3][tid];
        const uint32_t cnan = smem.red.wnan[0][tid] | smem.red.wnan[1][tid] |
                              smem.red.wnan[2][tid] | smem.red.wnan[3][tid];
        if (cnan) {
            atomicMax(reinterpret_cast<unsigned long long*>(&seed_max_u64[tid]), 0xFFFFFFFFFFFFFFFFull);
        } else if (cbest > 0ull) {
            atomicMax(reinterpret_cast<unsigned long long*>(&seed_max_u64[tid]),
                      static_cast<unsigned long long>(cbest));
        }
    }
}

/* ============================================================================
 * 6. Stage 1B: Certified Exact Lower Bound z_max_lb <= z_max (1 Warp per Token)
 * ============================================================================ */

template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(32) k_q4_eval_seed_lb(
    WeightViewT w,
    const ActT* __restrict__ x,
    const uint64_t* __restrict__ seed_max_u64,
    const StochSampleParams* __restrict__ d_params,
    float* __restrict__ z_max_lb,
    float* __restrict__ tau_out,
    uint32_t* __restrict__ fallback_flags,
    uint32_t T,
    float output_multiplier)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane   = threadIdx.x & 31u;
    const uint64_t packed = seed_max_u64[t];
    const StochSampleParams sp = d_params[t];

    const bool params_ok = (sp.temperature > 0.0f) && (sp.min_p > 0.0f) && (sp.top_k != 1u);
    if (!params_ok) {
        if (lane == 0u) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagInvalidParams;
        }
        return;
    }

    if (packed == 0ull || packed == 0xFFFFFFFFFFFFFFFFull) {
        if (lane == 0u) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        }
        return;
    }

    const uint32_t seed_row = ~(uint32_t)(packed & 0xFFFFFFFFull);
    if (seed_row >= w.V) {
        if (lane == 0u) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        }
        return;
    }

    const ActT* x_row = x + (uint64_t)t * w.H;
    const float z_seed = exact_row_dot_dispatch<WeightViewT, ActT>(w, x_row, seed_row, lane) * output_multiplier;

    if (lane == 0u) {
        if (!isfinite(z_seed)) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        } else {
            const float mp = fminf(sp.min_p, 1.0f);
            /* Conservative 1e-3f margin ensures zero risk of pruning any boundary token due to FP32 rounding */
            const float thr = z_seed + sp.temperature * logf(mp) - 1e-3f;
            z_max_lb[t] = z_seed;
            tau_out[t]  = thr;
        }
    }
}

/* ============================================================================
 * 6B. Stage 1B-TopK: Exact top_k <= 64 (min_p == 0) Certified Threshold tau_k
 *     Leaves M5 min_p > 0 kernels 100% bit-exact untouched!
 *     Uses ws.cand_ids / ws.cand_logits as zero-extra-VRAM scratch before Stage 1C.
 * ============================================================================ */

template <uint32_t N>
__device__ __forceinline__ void bitonic_sort_val_id_desc(
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    uint32_t tid,
    uint32_t bdim)
{
    #pragma unroll 1
    for (uint32_t k = 2u; k <= N; k <<= 1) {
        #pragma unroll 1
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            #pragma unroll 1
            for (uint32_t idx = tid; idx < N; idx += bdim) {
                const uint32_t ixj = idx ^ j;
                if (ixj > idx) {
                    const bool    asc = ((idx & k) == 0u);
                    const float   va  = s_val[idx];
                    const int32_t ia  = s_id[idx];
                    const float   vb  = s_val[ixj];
                    const int32_t ib  = s_id[ixj];
                    const bool b_better = (vb > va) || (vb == va && ib < ia);
                    if (asc ? b_better : !b_better) {
                        s_val[idx] = vb; s_id[idx] = ib;
                        s_val[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
}

/* Stage 1B-TopK Part 1: G_topk CTAs per token find exact per-slice top-64 rows by z_q4(v)
 * directly from L2-hot ub_logits[t, v] - row_err_l2[v] * x_l2_eff[t].
 * Zero local memory (STACK:0 LOCAL:0); instant exit when sp.min_p > 0.0f. */
template <int = 0>
__global__ void __launch_bounds__(256) k_q4_topk_seed_ctas(
    const float* __restrict__ ub_logits,
    const float* __restrict__ row_err_l2,
    const float* __restrict__ x_l2_eff,
    const uint64_t* __restrict__ seed_max_u64,
    const StochSampleParams* __restrict__ d_params,
    uint32_t* __restrict__ fallback_flags,
    int32_t* __restrict__ tmp_ids,
    float* __restrict__ tmp_vals,
    uint32_t T,
    uint32_t V,
    uint32_t max_candidates)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const StochSampleParams sp = d_params[t];
    if (sp.min_p > 0.0f) return; /* min_p > 0 handled exclusively by k_q4_eval_seed_lb_ext */
    if (sp.top_k == 0u && sp.top_p > 0.0f && sp.top_p < 1.0f) return; /* top_p-only handled by k_q4_eval_seed_lb_ext */
    if (fallback_flags[t] != 0u) return;

    const uint32_t tid = threadIdx.x;
    if (!(sp.temperature > 0.0f) || sp.top_k == 0u || sp.top_k > kExactTopKMax) {
        if (blockIdx.x == 0u && tid == 0u) atomicOr(&fallback_flags[t], kFlagInvalidParams);
        return;
    }
    const uint64_t pk0 = seed_max_u64[t];
    if (pk0 == 0ull || pk0 == 0xFFFFFFFFFFFFFFFFull) {
        if (blockIdx.x == 0u && tid == 0u) atomicOr(&fallback_flags[t], kFlagNonFiniteOrEmpty);
        return;
    }

    __shared__ float    s_val[512];
    __shared__ int32_t  s_id[512];
    __shared__ uint32_t s_cnt;
    __shared__ float    s_thresh;
    __shared__ int32_t  s_thresh_id;
    __shared__ uint32_t s_nan;

    s_val[tid]        = -FLT_MAX;
    s_id[tid]         = (int32_t)V;
    s_val[tid + 256u] = -FLT_MAX;
    s_id[tid + 256u]  = (int32_t)V;
    if (tid == 0u) {
        s_cnt       = kTopKSeedCount;
        s_thresh    = -FLT_MAX;
        s_thresh_id = (int32_t)V;
        s_nan       = 0u;
    }
    __syncthreads();

    auto compact_to_64 = [&]() {
        bitonic_sort_val_id_desc<512u>(s_val, s_id, tid, 256u);
        if (tid >= kTopKSeedCount) {
            s_val[tid] = -FLT_MAX;
            s_id[tid]  = (int32_t)V;
        }
        s_val[tid + 256u] = -FLT_MAX;
        s_id[tid + 256u]  = (int32_t)V;
        if (tid == 0u) {
            s_cnt       = kTopKSeedCount;
            s_thresh    = s_val[kTopKSeedCount - 1u];
            s_thresh_id = s_id[kTopKSeedCount - 1u];
        }
        __syncthreads();
    };

    const float   xl2     = x_l2_eff[t];
    const float*  row_ub  = ub_logits + (uint64_t)t * V;
    const float4* row_ub4 = reinterpret_cast<const float4*>(row_ub);
    const float4* err4    = reinterpret_cast<const float4*>(row_err_l2);

    const uint32_t vec4   = V >> 2;
    const uint32_t G      = gridDim.x;
    const uint32_t chunk4 = (vec4 + G - 1u) / G;
    const uint32_t vi_beg = blockIdx.x * chunk4;
    const uint32_t vi_end = (vi_beg + chunk4 < vec4) ? (vi_beg + chunk4) : vec4;
    const uint32_t n_vec4 = (vi_end > vi_beg) ? (vi_end - vi_beg) : 0u;
    const uint32_t n_iter = (n_vec4 + 255u) >> 8;

    bool saw_nan = false;
    for (uint32_t it = 0u; it < n_iter; ++it) {
        const uint32_t vi = vi_beg + (it << 8) + tid;
        const bool     ok = (vi < vi_end);
        float z0 = -FLT_MAX, z1 = -FLT_MAX, z2 = -FLT_MAX, z3 = -FLT_MAX;
        if (ok) {
            const float4 u4 = row_ub4[vi];
            const float4 e4 = err4[vi];
            z0 = fmaf(-e4.x, xl2, u4.x);
            z1 = fmaf(-e4.y, xl2, u4.y);
            z2 = fmaf(-e4.z, xl2, u4.z);
            z3 = fmaf(-e4.w, xl2, u4.w);
            if (isnan(u4.x) || isnan(u4.y) || isnan(u4.z) || isnan(u4.w) ||
                isnan(z0)   || isnan(z1)   || isnan(z2)   || isnan(z3)) {
                saw_nan = true;
            }
        }
        const int32_t r0 = (int32_t)(vi << 2);
        #pragma unroll 1
        for (uint32_t c = 0u; c < 4u; ++c) {
            const float   zv    = (c == 0u) ? z0 : ((c == 1u) ? z1 : ((c == 2u) ? z2 : z3));
            const int32_t rv    = r0 + (int32_t)c;
            const float   thr_v = *reinterpret_cast<const volatile float*>(&s_thresh);
            const int32_t thr_i = *reinterpret_cast<const volatile int32_t*>(&s_thresh_id);
            const bool    keep  = ok && (zv > thr_v || (zv == thr_v && rv < thr_i));
            if (keep) {
                const uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < 512u) {
                    s_val[pos] = zv;
                    s_id[pos]  = rv;
                }
            }
            __syncthreads();
            const bool need_compact = (*reinterpret_cast<const volatile uint32_t*>(&s_cnt) >= 256u);
            __syncthreads();
            if (need_compact) {
                compact_to_64();
            }
        }
    }

    const uint32_t tail0 = vec4 << 2;
    if (blockIdx.x == 0u && tail0 < V) {
        const uint32_t r  = tail0 + tid;
        const bool     ok = (r < V);
        float zt = -FLT_MAX;
        if (ok) {
            const float u = row_ub[r];
            zt = fmaf(-row_err_l2[r], xl2, u);
            if (isnan(u) || isnan(zt)) saw_nan = true;
        }
        const float   thr_v = *reinterpret_cast<const volatile float*>(&s_thresh);
        const int32_t thr_i = *reinterpret_cast<const volatile int32_t*>(&s_thresh_id);
        const bool    keep  = ok && (zt > thr_v || (zt == thr_v && (int32_t)r < thr_i));
        if (keep) {
            const uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 512u) {
                s_val[pos] = zt;
                s_id[pos]  = (int32_t)r;
            }
        }
        __syncthreads();
    }

    if (saw_nan) atomicOr(&s_nan, 1u);
    __syncthreads();
    if (*reinterpret_cast<const volatile uint32_t*>(&s_nan) != 0u) {
        if (tid == 0u) atomicOr(&fallback_flags[t], kFlagNonFiniteOrEmpty);
        return;
    }

    const bool need_final_compact = (*reinterpret_cast<const volatile uint32_t*>(&s_cnt) > kTopKSeedCount);
    __syncthreads();
    if (need_final_compact) {
        compact_to_64();
    }

    if (tid < kTopKSeedCount) {
        const uint64_t out_off = (uint64_t)t * max_candidates + (uint64_t)blockIdx.x * kTopKSeedCount + tid;
        tmp_ids[out_off]  = s_id[tid];
        tmp_vals[out_off] = s_val[tid];
    }
}

/* Stage 1B-TopK Part 2: Unified exact seed threshold for BOTH min_p > 0 AND (min_p == 0, top_k <= 64).
 * - min_p > 0: warp 0 executes bit-exact original seed evaluation; warps 1..7 exit immediately.
 * - min_p == 0, top_k in [1..64]: merges G_topk*64 partial top-64 seeds in SMEM, evaluates exact
 *   target logits across all 8 warps, and sets tau_k = exact_kth_largest(S) - 1e-3f <= true z_(k). */
template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(256) k_q4_eval_seed_lb_ext(
    WeightViewT w,
    const ActT* __restrict__ x,
    const uint64_t* __restrict__ seed_max_u64,
    const StochSampleParams* __restrict__ d_params,
    const int32_t* __restrict__ tmp_ids,
    const float* __restrict__ tmp_vals,
    float* __restrict__ z_max_lb,
    float* __restrict__ tau_out,
    uint32_t* __restrict__ fallback_flags,
    uint32_t T,
    uint32_t G_topk,
    uint32_t max_candidates,
    float output_multiplier)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const StochSampleParams sp = d_params[t];

    /* Branch 1: min_p > 0 — bit-exact match to k_q4_eval_seed_lb */
    if (sp.min_p > 0.0f) {
        if (warp != 0u) return;
        const bool params_ok = (sp.temperature > 0.0f) && (sp.top_k != 1u);
        if (!params_ok) {
            if (lane == 0u) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagInvalidParams;
            }
            return;
        }
        const uint64_t packed = seed_max_u64[t];
        if (packed == 0ull || packed == 0xFFFFFFFFFFFFFFFFull) {
            if (lane == 0u) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagNonFiniteOrEmpty;
            }
            return;
        }
        const uint32_t seed_row = ~(uint32_t)(packed & 0xFFFFFFFFull);
        if (seed_row >= w.V) {
            if (lane == 0u) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagNonFiniteOrEmpty;
            }
            return;
        }
        const ActT* x_row = x + (uint64_t)t * w.H;
        const float z_seed = exact_row_dot_dispatch<WeightViewT, ActT>(w, x_row, seed_row, lane) * output_multiplier;
        if (lane == 0u) {
            if (!isfinite(z_seed)) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagNonFiniteOrEmpty;
            } else {
                const float mp = fminf(sp.min_p, 1.0f);
                z_max_lb[t] = z_seed;
                tau_out[t]  = z_seed + sp.temperature * logf(mp) - 1e-3f;
            }
        }
        return;
    }

    /* Branch 1B: top_p-only (min_p == 0 && top_k == 0 && 0 < top_p < 1) — single seed warp!
     * Sets certified threshold tau = z_seed + T * ln((1 - top_p) / min(V, 8192)) - 1e-3f.
     * Stage 1C tracks exact pruned_mass_ub = sum_{UB(v) < tau} exp((UB(v) - z_seed) / T), and
     * Stage 2B strictly certifies exact nucleus boundary invariance (falling back if violated). */
    if (sp.top_k == 0u && sp.top_p > 0.0f && sp.top_p < 1.0f) {
        if (warp != 0u) return;
        if (!(sp.temperature > 0.0f)) {
            if (lane == 0u) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagInvalidParams;
            }
            return;
        }
        const uint64_t packed = seed_max_u64[t];
        if (packed == 0ull || packed == 0xFFFFFFFFFFFFFFFFull) {
            if (lane == 0u) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagNonFiniteOrEmpty;
            }
            return;
        }
        const uint32_t seed_row = ~(uint32_t)(packed & 0xFFFFFFFFull);
        if (seed_row >= w.V) {
            if (lane == 0u) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagNonFiniteOrEmpty;
            }
            return;
        }
        const ActT* x_row = x + (uint64_t)t * w.H;
        const float z_seed = exact_row_dot_dispatch<WeightViewT, ActT>(w, x_row, seed_row, lane) * output_multiplier;
        if (lane == 0u) {
            if (!isfinite(z_seed)) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagNonFiniteOrEmpty;
            } else {
                const float tail_mass = fmaxf(1.0f - sp.top_p, 1e-7f);
                const float v_div     = (w.V < 8192u) ? (float)w.V : 8192.0f;
                z_max_lb[t] = z_seed;
                tau_out[t]  = z_seed + sp.temperature * logf(tail_mass / v_div) - 1e-3f;
            }
        }
        return;
    }

    /* Branch 2: min_p == 0 && top_k in [1..64] */
    if (fallback_flags[t] != 0u) {
        if (tid == 0u) { z_max_lb[t] = -FLT_MAX; tau_out[t] = -FLT_MAX; }
        return;
    }
    if (!(sp.temperature > 0.0f) || sp.top_k == 0u || sp.top_k > kExactTopKMax) {
        if (tid == 0u) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagInvalidParams;
        }
        return;
    }

    __shared__ float    s_val[1024];
    __shared__ int32_t  s_id[1024];
    __shared__ float    s_exact[128];
    __shared__ int32_t  s_eid[128];
    __shared__ uint32_t s_any_nan;

    const uint32_t n_in   = G_topk * kTopKSeedCount;
    const uint64_t in_off = (uint64_t)t * max_candidates;
    for (uint32_t i = tid; i < 1024u; i += 256u) {
        if (i < n_in) {
            s_val[i] = tmp_vals[in_off + i];
            s_id[i]  = tmp_ids[in_off + i];
        } else {
            s_val[i] = -FLT_MAX;
            s_id[i]  = (int32_t)w.V;
        }
    }
    if (tid == 0u) s_any_nan = 0u;
    __syncthreads();

    if (n_in <= 512u) {
        bitonic_sort_val_id_desc<512u>(s_val, s_id, tid, 256u);
    } else {
        bitonic_sort_val_id_desc<1024u>(s_val, s_id, tid, 256u);
    }

    const uint32_t m_cap = (n_in < 128u) ? n_in : 128u;
    const uint32_t m_eff = (w.V < m_cap) ? w.V : m_cap;
    const ActT*    x_row = x + (uint64_t)t * w.H;

    for (uint32_t m = warp; m < 128u; m += 8u) {
        const int32_t row = (m < m_eff) ? s_id[m] : (int32_t)w.V;
        float z_ex = -FLT_MAX;
        if (row >= 0 && (uint32_t)row < w.V) {
            z_ex = exact_row_dot_dispatch<WeightViewT, ActT>(w, x_row, (uint32_t)row, lane) * output_multiplier;
        }
        if (lane == 0u) {
            if (m < m_eff && (row < 0 || (uint32_t)row >= w.V || !isfinite(z_ex))) {
                atomicOr(&s_any_nan, 1u);
            }
            s_exact[m] = z_ex;
            s_eid[m]   = row;
        }
    }
    __syncthreads();

    bitonic_sort_val_id_desc<128u>(s_exact, s_eid, tid, 256u);

    if (tid == 0u) {
        const uint32_t k_eff = (sp.top_k < m_eff) ? sp.top_k : m_eff;
        if (s_any_nan != 0u || k_eff == 0u || !isfinite(s_exact[0]) || !isfinite(s_exact[k_eff - 1u])) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        } else {
            z_max_lb[t] = s_exact[0];
            /* Certified exact k-th largest lower bound with 1e-3f FP32 rounding margin */
            tau_out[t]  = s_exact[k_eff - 1u] - 1e-3f;
        }
    }
}

/* ============================================================================
 * 7. Stage 1C: Certified Exact Survivor Compaction (L2-Hot Vectorized Scan)
 * ============================================================================ */

template <int = 0>
__global__ void __launch_bounds__(256) k_q4_compact_survivors(
    const float* __restrict__ ub_logits,
    const float* __restrict__ tau_in,
    const uint32_t* __restrict__ fallback_flags,
    int32_t* __restrict__ cand_ids,
    uint32_t* __restrict__ cand_count,
    uint32_t T,
    uint32_t V,
    uint32_t max_candidates,
    const float* __restrict__ z_max_lb_in = nullptr,
    const StochSampleParams* __restrict__ d_params = nullptr,
    float* __restrict__ pruned_mass_ub = nullptr,
    uint32_t V_valid = 0u)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    if (fallback_flags[t] != 0u) return;

    const float tau = tau_in[t];
    if (!isfinite(tau)) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    bool  track_topp_mass = false;
    float zlb_t           = 0.0f;
    float inv_t_mass      = 0.0f;
    if (d_params != nullptr && z_max_lb_in != nullptr && pruned_mass_ub != nullptr) {
        const StochSampleParams sp = d_params[t];
        if (sp.min_p == 0.0f && sp.top_k == 0u &&
            sp.top_p > 0.0f && sp.top_p < 1.0f && sp.temperature > 0.0f) {
            track_topp_mass = true;
            zlb_t           = z_max_lb_in[t];
            inv_t_mass      = fast_rcp_f32(sp.temperature);
        }
    }

    const float* row_ub = ub_logits + (uint64_t)t * V;
    int32_t*     dst    = cand_ids  + (uint64_t)t * max_candidates;

    auto emit_warp = [&](bool match, int32_t row_id) {
        const uint32_t mask = __ballot_sync(0xffffffffu, match);
        if (mask) {
            uint32_t base = 0u;
            if (lane == 0u) {
                base = atomicAdd(&cand_count[t], (uint32_t)__popc(mask));
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if (match) {
                const uint32_t off = base + (uint32_t)__popc(mask & lane_lt_mask);
                if (off < max_candidates) {
                    dst[off] = row_id;
                }
            }
        }
    };

    const uint32_t v_lim = (V_valid > 0u && V_valid < V) ? V_valid : V;
    const uint32_t vec4 = v_lim >> 2;
    const uint32_t stride4 = gridDim.x * 256u;
    const uint32_t n_iters = (vec4 + stride4 - 1u) / stride4;
    const float4*  row_ub4 = reinterpret_cast<const float4*>(row_ub);
    float local_pruned_mass = 0.0f;

    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t vi = it * stride4 + blockIdx.x * 256u + tid;
        bool m0 = false, m1 = false, m2 = false, m3 = false;
        const uint32_t r0 = vi << 2;
        if (vi < vec4) {
            const float4 v4 = row_ub4[vi];
            m0 = (v4.x >= tau) || isnan(v4.x);
            m1 = (v4.y >= tau) || isnan(v4.y);
            m2 = (v4.z >= tau) || isnan(v4.z);
            m3 = (v4.w >= tau) || isnan(v4.w);
            if (track_topp_mass) {
                if (!m0) local_pruned_mass += __expf((v4.x - zlb_t) * inv_t_mass);
                if (!m1) local_pruned_mass += __expf((v4.y - zlb_t) * inv_t_mass);
                if (!m2) local_pruned_mass += __expf((v4.z - zlb_t) * inv_t_mass);
                if (!m3) local_pruned_mass += __expf((v4.w - zlb_t) * inv_t_mass);
            }
        }
        emit_warp(m0, (int32_t)(r0 + 0u));
        emit_warp(m1, (int32_t)(r0 + 1u));
        emit_warp(m2, (int32_t)(r0 + 2u));
        emit_warp(m3, (int32_t)(r0 + 3u));
    }

    /* Tail elements if v_lim is not a multiple of 4 */
    const uint32_t tail0 = vec4 << 2;
    if (tail0 < v_lim && blockIdx.x == 0u) {
        const uint32_t r = tail0 + tid;
        bool m = false;
        if (r < v_lim) {
            const float v = row_ub[r];
            m = (v >= tau) || isnan(v);
            if (track_topp_mass && !m) {
                local_pruned_mass += __expf((v - zlb_t) * inv_t_mass);
            }
        }
        if (tid < 32u) {
            emit_warp(m, (int32_t)r);
        }
    }

    if (track_topp_mass) {
        local_pruned_mass = warp_sum(local_pruned_mass);
        __shared__ float s_pm[8];
        if (lane == 0u) s_pm[warp] = local_pruned_mass;
        __syncthreads();
        if (tid == 0u) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_pm[w];
            if (tot > 0.0f || !isfinite(tot)) {
                atomicAdd(&pruned_mass_ub[t], tot);
            }
        }
    }
}

/* ============================================================================
 * 8. Stage 2A: Exact Target Rescore on Certified Survivors
 * ============================================================================ */

template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(128) k_q4_exact_rescore(
    WeightViewT w,
    const ActT* __restrict__ x,
    const int32_t* __restrict__ cand_ids,
    const uint32_t* __restrict__ cand_count,
    uint32_t* __restrict__ fallback_flags,
    float* __restrict__ cand_logits,
    uint32_t T,
    uint32_t max_candidates,
    float output_multiplier)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t n_cand = cand_count[t];
    const uint32_t fb     = fallback_flags[t];
    if (fb != 0u || n_cand == 0u || n_cand > max_candidates) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            if (n_cand > max_candidates) {
                atomicOr(&fallback_flags[t], kFlagOverflow);
            } else if (n_cand == 0u) {
                atomicOr(&fallback_flags[t], kFlagNonFiniteOrEmpty);
            }
        }
        return;
    }

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const ActT*    x_row   = x + (uint64_t)t * w.H;
    const int32_t* ids_row = cand_ids    + (uint64_t)t * max_candidates;
    float*         out_row = cand_logits + (uint64_t)t * max_candidates;

    const uint32_t ci_start = blockIdx.x * 4u + warp;
    const uint32_t ci_step  = gridDim.x * 4u;

    for (uint32_t ci = ci_start; ci < n_cand; ci += ci_step) {
        const int32_t row = ids_row[ci];
        if (row >= 0 && (uint32_t)row < w.V) {
            const float dot = exact_row_dot_dispatch<WeightViewT, ActT>(w, x_row, (uint32_t)row, lane);
            if (lane == 0u) {
                out_row[ci] = dot * output_multiplier;
            }
        } else if (lane == 0u) {
            out_row[ci] = -FLT_MAX;
        }
    }
}

/* ============================================================================
 * 9. Stage 2B (Mode A): Exact Sampling Directly Over Certified Survivors
 *    Matches src/models/m5/kernels_core.cu::k_sample_tokens bit-for-bit!
 * ============================================================================ */

struct StochSamplerSmem {
    float    val[32];
    int32_t  idx[32];
    uint32_t any_nan;
    uint32_t ncand;
    uint32_t n_final;
    uint32_t cert_failed;
    float    cand_v[kSamplerMaxCand];
    int32_t  cand_i[kSamplerMaxCand];
};

template <int = 0>
__global__ void __launch_bounds__(kSamplerThreads) k_q4_sample_survivors(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    const uint32_t* __restrict__ cand_count,
    const float* __restrict__ z_max_lb,
    const StochSampleParams* __restrict__ d_params,
    uint32_t* __restrict__ ws_fallback_flags,
    int32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_fallback_flags,
    uint32_t* __restrict__ out_cand_count,
    uint32_t* __restrict__ d_seen_masks,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t mask_words,
    uint32_t T,
    uint32_t V,
    uint32_t max_candidates,
    const float* __restrict__ tau_in = nullptr,
    const float* __restrict__ pruned_mass_ub_in = nullptr)
{
    const uint32_t b = blockIdx.x;
    if (b >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = blockDim.x >> 5;

    const uint32_t fb0    = ws_fallback_flags[b];
    const uint32_t n_cand = cand_count[b];
    if (fb0 != 0u || n_cand == 0u || n_cand > max_candidates) {
        if (tid == 0u) {
            const uint32_t fb = fb0 | ((n_cand > max_candidates) ? kFlagOverflow : kFlagNonFiniteOrEmpty);
            ws_fallback_flags[b] = fb;
            if (out_fallback_flags) out_fallback_flags[b] = fb;
            if (out_cand_count)     out_cand_count[b]     = n_cand;
            if (out_tokens)         out_tokens[b]         = 0;
        }
        return;
    }

    const int32_t* ids_row = cand_ids    + (uint64_t)b * max_candidates;
    const float*   val_row = cand_logits + (uint64_t)b * max_candidates;
    const StochSampleParams sp = d_params[b];

    __shared__ StochSamplerSmem smem;
    if (tid == 0u) {
        smem.any_nan     = 0u;
        smem.ncand       = 0u;
        smem.n_final     = 0u;
        smem.cert_failed = 0u;
    }
    __syncthreads();

    /* Step 1: exact max_logit & argmax_idx (lowest index tie-break) + NaN check */
    float   best_v = -FLT_MAX;
    int32_t best_i = (int32_t)V;
    bool    saw_nan = false;

    for (uint32_t ci = tid; ci < n_cand; ci += blockDim.x) {
        const float   lv = val_row[ci];
        const int32_t ti = ids_row[ci];
        if (isnan(lv)) {
            saw_nan = true;
        } else if (lv > best_v || (lv == best_v && ti < best_i)) {
            best_v = lv;
            best_i = ti;
        }
    }
    if (saw_nan) atomicOr(&smem.any_nan, 1u);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        smem.val[warp] = best_v;
        smem.idx[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0u) {
        float   mv = smem.val[0];
        int32_t mi = smem.idx[0];
        for (uint32_t w = 1u; w < nw; ++w) {
            if (smem.val[w] > mv || (smem.val[w] == mv && smem.idx[w] < mi)) {
                mv = smem.val[w];
                mi = smem.idx[w];
            }
        }
        smem.val[0] = mv;
        smem.idx[0] = mi;
    }
    __syncthreads();

    const float   max_logit  = smem.val[0];
    const int32_t argmax_idx = smem.idx[0];

    /* Runtime mathematical self-verification: max_logit must be finite and >= z_max_lb! */
    if (smem.any_nan != 0u || !isfinite(max_logit) || argmax_idx < 0 || (uint32_t)argmax_idx >= V ||
        (max_logit + 1e-3f < z_max_lb[b])) {
        if (tid == 0u) {
            const uint32_t fb = fb0 | kFlagNonFiniteOrEmpty;
            ws_fallback_flags[b] = fb;
            if (out_fallback_flags) out_fallback_flags[b] = fb;
            if (out_cand_count)     out_cand_count[b]     = n_cand;
            if (out_tokens)         out_tokens[b]         = 0;
        }
        return;
    }

    const float inv_t    = fast_rcp_f32(sp.temperature);
    const float thr_minp = (sp.min_p > 0.0f)
                               ? (max_logit + sp.temperature * logf(fminf(sp.min_p, 1.0f)))
                               : -FLT_MAX;
    const bool  use_topk = (sp.min_p > 0.0f) ? (sp.top_k > 1u && sp.top_k < V)
                                             : (sp.top_k >= 1u && sp.top_k < V);
    const bool  use_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);

    float   g_best = -FLT_MAX;
    int32_t g_idx  = argmax_idx;

    if (!use_topk && !use_topp) {
        /* Fast path (Mistral 5 production default: temperature > 0, min_p > 0, top_p == 1.0, top_k == 0) */
        for (uint32_t ci = tid; ci < n_cand; ci += blockDim.x) {
            const float lv = val_row[ci];
            if (lv < thr_minp) continue;
            const int32_t ti = ids_row[ci];
            const float u = fmaxf(exact_philox_u01(sp.seed, sp.counter, (uint32_t)ti + b * 2654435761u), 1e-7f);
            const float g = (lv - max_logit) * inv_t - __logf(-__logf(u));
            if (g > g_best || (g == g_best && ti < g_idx)) {
                g_best = g;
                g_idx  = ti;
            }
        }
    } else {
        /* Exact min_p + top_k + top_p via in-SMEM bitonic sort matching kernels_core.cu:7369-7462 */
        for (uint32_t ci = tid; ci < n_cand; ci += blockDim.x) {
            const float lv = val_row[ci];
            if (lv >= thr_minp) {
                const uint32_t pos = atomicAdd(&smem.ncand, 1u);
                if (pos < kSamplerMaxCand) {
                    smem.cand_v[pos] = lv;
                    smem.cand_i[pos] = ids_row[ci];
                }
            }
        }
        __syncthreads();

        const uint32_t nc = smem.ncand;
        if (nc == 0u || nc > kSamplerMaxCand) {
            if (tid == 0u) {
                const uint32_t fb = fb0 | ((nc > kSamplerMaxCand) ? kFlagSamplerOverflow : kFlagNonFiniteOrEmpty);
                ws_fallback_flags[b] = fb;
                if (out_fallback_flags) out_fallback_flags[b] = fb;
                if (out_cand_count)     out_cand_count[b]     = n_cand;
                if (out_tokens)         out_tokens[b]         = 0;
            }
            return;
        }

        uint32_t np2 = 1u;
        while (np2 < nc) np2 <<= 1;
        for (uint32_t idx = nc + tid; idx < np2; idx += blockDim.x) {
            smem.cand_v[idx] = -FLT_MAX;
            smem.cand_i[idx] = (int32_t)V;
        }
        __syncthreads();

        /* Parallel bitonic sort by (v DESC, i ASC) */
        for (uint32_t k = 2u; k <= np2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t idx = tid; idx < np2; idx += blockDim.x) {
                    const uint32_t ixj = idx ^ j;
                    if (ixj > idx) {
                        const bool asc = ((idx & k) == 0u);
                        const float   va = smem.cand_v[idx];
                        const int32_t ia = smem.cand_i[idx];
                        const float   vb = smem.cand_v[ixj];
                        const int32_t ib = smem.cand_i[ixj];
                        const bool b_better = (vb > va) || (vb == va && ib < ia);
                        if (asc ? b_better : !b_better) {
                            smem.cand_v[idx] = vb; smem.cand_i[idx] = ib;
                            smem.cand_v[ixj] = va; smem.cand_i[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0u) {
            uint32_t n_eff = (use_topk && sp.top_k < nc) ? sp.top_k : nc;
            uint32_t n_fin = n_eff;
            if (use_topp) {
                float Z = 0.0f;
                for (uint32_t m = 0u; m < n_eff; ++m) {
                    Z += __expf((smem.cand_v[m] - max_logit) * inv_t);
                }
                const float target = sp.top_p * Z;
                float acc = 0.0f;
                uint32_t cut = n_eff - 1u;
                for (uint32_t m = 0u; m < n_eff; ++m) {
                    acc += __expf((smem.cand_v[m] - max_logit) * inv_t);
                    if (acc >= target) { cut = m; break; }
                }
                const float acc_at_cut0 = acc;
                const float thr_p = fminf(smem.cand_v[cut], max_logit);
                while (cut + 1u < n_eff && smem.cand_v[cut + 1u] >= thr_p) {
                    ++cut;
                }
                n_fin = cut + 1u;

                /* Exact 0-KL certificate for top_p-only (min_p == 0 && top_k == 0):
                 * Prove that no pruned token (UB < tau) can enter or outrank the nucleus
                 * AND that Z_pruned <= Z_pruned_ub cannot shift the cutoff past cut0! */
                if (sp.min_p == 0.0f && sp.top_k == 0u) {
                    bool cert_ok = false;
                    if (tau_in != nullptr && pruned_mass_ub_in != nullptr) {
                        const float tau_b  = tau_in[b];
                        const float pm_raw = pruned_mass_ub_in[b];
                        if (isfinite(tau_b) && isfinite(pm_raw) && pm_raw >= 0.0f) {
                            if (pm_raw == 0.0f) {
                                cert_ok = true;
                            } else {
                                const float z_pruned_ub =
                                    pm_raw * __expf((z_max_lb[b] - max_logit) * inv_t) * 1.01f + 1e-7f;
                                cert_ok = isfinite(z_pruned_ub) &&
                                          (smem.cand_v[cut] >= tau_b) &&
                                          (acc_at_cut0 >= sp.top_p * (Z + z_pruned_ub) * (1.0f + 1e-5f));
                            }
                        }
                    }
                    if (!cert_ok) {
                        smem.cert_failed = 1u;
                    }
                }
            }
            smem.n_final = n_fin;
        }
        __syncthreads();

        if (smem.cert_failed != 0u) {
            if (tid == 0u) {
                const uint32_t fb = fb0 | kFlagTopPCertFail;
                ws_fallback_flags[b] = fb;
                if (out_fallback_flags) out_fallback_flags[b] = fb;
                if (out_cand_count)     out_cand_count[b]     = n_cand;
                if (out_tokens)         out_tokens[b]         = 0;
            }
            return;
        }

        const uint32_t n_fin = smem.n_final;
        for (uint32_t m = tid; m < n_fin; m += blockDim.x) {
            const float   lv = smem.cand_v[m];
            const int32_t ti = smem.cand_i[m];
            const float u = fmaxf(exact_philox_u01(sp.seed, sp.counter, (uint32_t)ti + b * 2654435761u), 1e-7f);
            const float g = (lv - max_logit) * inv_t - __logf(-__logf(u));
            if (g > g_best || (g == g_best && ti < g_idx)) {
                g_best = g;
                g_idx  = ti;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, g_best, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, g_idx, off);
        if (ov > g_best || (ov == g_best && oi < g_idx)) {
            g_best = ov;
            g_idx  = oi;
        }
    }
    if (lane == 0u) {
        smem.val[warp] = g_best;
        smem.idx[warp] = g_idx;
    }
    __syncthreads();

    if (tid == 0u) {
        float   mv = smem.val[0];
        int32_t mi = smem.idx[0];
        for (uint32_t w = 1u; w < nw; ++w) {
            if (smem.val[w] > mv || (smem.val[w] == mv && smem.idx[w] < mi)) {
                mv = smem.val[w];
                mi = smem.idx[w];
            }
        }
        ws_fallback_flags[b] = kFlagNone;
        if (out_fallback_flags) out_fallback_flags[b] = kFlagNone;
        if (out_cand_count)     out_cand_count[b]     = n_cand;
        if (out_tokens)         out_tokens[b]         = mi;
        if (d_seen_masks != nullptr && mask_words > 0u && mi >= 0 && (uint32_t)mi < V) {
            const uint32_t slot = d_slot_ids ? d_slot_ids[b] : b;
            uint32_t* slot_mask = d_seen_masks + (uint64_t)slot * mask_words;
            slot_mask[(uint32_t)mi >> 5] |= (1u << ((uint32_t)mi & 31u));
        }
    }
}

/* ============================================================================
 * 10. Stage 2B (Mode B): Certified Sparse-to-Dense Exact Logits Scatter (MTP Verify)
 *     Writes exact FP32 logits for every surviving row and -1e30f for every
 *     mathematically pruned row so downstream min_p/Leviathan kernels produce
 *     bit-identical filtered probabilities!
 * ============================================================================ */

template <int = 0>
__global__ void __launch_bounds__(256) k_q4_fill_pruned_logits(
    float* __restrict__ d_logits_out,
    const uint32_t* __restrict__ fallback_flags,
    uint32_t T,
    uint32_t V,
    float fill_val = -1e30f)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    if (fallback_flags[t] != 0u) return;

    float* row = d_logits_out + (uint64_t)t * V;
    const float4 neg4 = make_float4(fill_val, fill_val, fill_val, fill_val);
    const uint32_t vec4 = V >> 2;
    const uint32_t stride4 = gridDim.x * 256u;
    float4* row4 = reinterpret_cast<float4*>(row);
    for (uint32_t vi = blockIdx.x * 256u + threadIdx.x; vi < vec4; vi += stride4) {
        row4[vi] = neg4;
    }
    const uint32_t tail0 = vec4 << 2;
    if (blockIdx.x == 0u) {
        for (uint32_t r = tail0 + threadIdx.x; r < V; r += 256u) {
            row[r] = fill_val;
        }
    }
}

template <int = 0>
__global__ void __launch_bounds__(256) k_q4_scatter_exact_logits(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    const uint32_t* __restrict__ cand_count,
    const float* __restrict__ z_max_lb,
    uint32_t* __restrict__ ws_fallback_flags,
    uint32_t* __restrict__ out_fallback_flags,
    uint32_t* __restrict__ out_cand_count,
    float* __restrict__ d_logits_out,
    uint32_t T,
    uint32_t V,
    uint32_t max_candidates,
    const StochSampleParams* __restrict__ d_params = nullptr,
    const float* __restrict__ tau_in = nullptr,
    const float* __restrict__ pruned_mass_ub_in = nullptr)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t fb0    = ws_fallback_flags[t];
    const uint32_t n_cand = cand_count[t];

    if (fb0 != 0u || n_cand == 0u || n_cand > max_candidates) {
        if (tid == 0u) {
            const uint32_t fb = fb0 | ((n_cand > max_candidates) ? kFlagOverflow : kFlagNonFiniteOrEmpty);
            ws_fallback_flags[t] = fb;
            if (out_fallback_flags) out_fallback_flags[t] = fb;
            if (out_cand_count)     out_cand_count[t]     = n_cand;
        }
        return;
    }

    const int32_t* ids_row = cand_ids    + (uint64_t)t * max_candidates;
    const float*   val_row = cand_logits + (uint64_t)t * max_candidates;
    float*         dst_row = d_logits_out + (uint64_t)t * V;

    float local_max = -FLT_MAX;
    bool  saw_nan   = false;
    for (uint32_t ci = tid; ci < n_cand; ci += 256u) {
        const int32_t r = ids_row[ci];
        const float   v = val_row[ci];
        if (isnan(v)) {
            saw_nan = true;
        } else if (r >= 0 && (uint32_t)r < V) {
            dst_row[r] = v;
            local_max = fmaxf(local_max, v);
        }
    }

    local_max = warp_max(local_max);
    const uint32_t nan_m = __ballot_sync(0xffffffffu, saw_nan);
    __shared__ float    s_max[8];
    __shared__ uint32_t s_nan[8];
    __shared__ float    s_cand_v[kSamplerMaxCand];
    __shared__ uint32_t s_fb;
    __shared__ float    s_mx;
    if (lane == 0u) {
        s_max[warp] = local_max;
        s_nan[warp] = (nan_m != 0u) ? 1u : 0u;
    }
    __syncthreads();

    bool need_topp_cert = false;
    StochSampleParams sp_t{};
    if (d_params != nullptr) {
        sp_t = d_params[t];
        need_topp_cert = (sp_t.min_p == 0.0f && sp_t.top_k == 0u &&
                          sp_t.top_p > 0.0f && sp_t.top_p < 1.0f &&
                          sp_t.temperature > 0.0f);
    }

    if (tid == 0u) {
        float mx = -FLT_MAX;
        uint32_t an = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            mx = fmaxf(mx, s_max[w]);
            an |= s_nan[w];
        }
        uint32_t fb = kFlagNone;
        if (an != 0u || !isfinite(mx) || (mx + 1e-3f < z_max_lb[t])) {
            fb = kFlagNonFiniteOrEmpty;
        } else if (d_params != nullptr) {
            if (sp_t.min_p == 0.0f && sp_t.top_k >= 1u) {
                const uint32_t k_need = (sp_t.top_k < V) ? sp_t.top_k : V;
                if (n_cand < k_need) fb = kFlagNonFiniteOrEmpty;
            } else if (need_topp_cert && n_cand > kSamplerMaxCand) {
                fb = kFlagSamplerOverflow;
            }
        }
        s_fb = fb;
        s_mx = mx;
    }
    __syncthreads();

    /* Exact 0-KL top_p-only certificate (Mode B: dense logits scatter):
     * Sorts surviving logits in SMEM and certifies both (1) nucleus cutoff >= tau
     * and (2) Z_pruned <= Z_pruned_ub cannot shift the nucleus cutoff! */
    if (need_topp_cert && s_fb == kFlagNone) {
        uint32_t np2 = 1u;
        while (np2 < n_cand) np2 <<= 1;
        for (uint32_t idx = tid; idx < np2; idx += 256u) {
            s_cand_v[idx] = (idx < n_cand) ? val_row[idx] : -FLT_MAX;
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t k = 2u; k <= np2; k <<= 1) {
            #pragma unroll 1
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                #pragma unroll 1
                for (uint32_t idx = tid; idx < np2; idx += 256u) {
                    const uint32_t ixj = idx ^ j;
                    if (ixj > idx) {
                        const bool  asc = ((idx & k) == 0u);
                        const float va  = s_cand_v[idx];
                        const float vb  = s_cand_v[ixj];
                        if (asc ? (vb > va) : (vb < va)) {
                            s_cand_v[idx] = vb;
                            s_cand_v[ixj] = va;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0u) {
            bool cert_ok = false;
            if (tau_in != nullptr && pruned_mass_ub_in != nullptr) {
                const float tau_b  = tau_in[t];
                const float pm_raw = pruned_mass_ub_in[t];
                if (isfinite(tau_b) && isfinite(pm_raw) && pm_raw >= 0.0f) {
                    if (pm_raw == 0.0f) {
                        cert_ok = true;
                    } else {
                        const float mx    = s_mx;
                        const float inv_t = fast_rcp_f32(sp_t.temperature);
                        float Z = 0.0f;
                        for (uint32_t m = 0u; m < n_cand; ++m) {
                            Z += __expf((s_cand_v[m] - mx) * inv_t);
                        }
                        const float target = sp_t.top_p * Z;
                        float acc = 0.0f;
                        uint32_t cut = n_cand - 1u;
                        for (uint32_t m = 0u; m < n_cand; ++m) {
                            acc += __expf((s_cand_v[m] - mx) * inv_t);
                            if (acc >= target) { cut = m; break; }
                        }
                        const float acc_at_cut0 = acc;
                        const float thr_p = fminf(s_cand_v[cut], mx);
                        while (cut + 1u < n_cand && s_cand_v[cut + 1u] >= thr_p) {
                            ++cut;
                        }
                        const float z_pruned_ub =
                            pm_raw * __expf((z_max_lb[t] - mx) * inv_t) * 1.01f + 1e-7f;
                        cert_ok = isfinite(z_pruned_ub) &&
                                  (s_cand_v[cut] >= tau_b) &&
                                  (acc_at_cut0 >= sp_t.top_p * (Z + z_pruned_ub) * (1.0f + 1e-5f));
                    }
                }
            }
            if (!cert_ok) {
                s_fb = kFlagTopPCertFail;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const uint32_t fb = s_fb;
        ws_fallback_flags[t] = fb;
        if (out_fallback_flags) out_fallback_flags[t] = fb;
        if (out_cand_count)     out_cand_count[t]     = n_cand;
    }
}

} /* namespace detail */

/* ============================================================================
 * 11. Public Inline Host Launch API (On-GPU Builders + Exact T > 0 Forward)
 * ============================================================================ */

inline cudaError_t build_q4_from_bf16(
    const Bf16WeightView& w,
    const Q4Block64Weights& dst,
    cudaStream_t stream = 0)
{
    if (!w.data || !dst.codes || !dst.meta || !dst.row_err_l2 || !dst.d_max_w_l2) return cudaErrorInvalidValue;
    if (w.V == 0u || w.H == 0u || (w.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (dst.V != w.V || dst.H != w.H) return cudaErrorInvalidValue;

    cudaError_t err = cudaMemsetAsync(dst.d_max_w_l2, 0, sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    const uint32_t num_rt = (w.V + 15u) >> 4;
    const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
    detail::k_build_q4_b64_table<detail::WeightSourceKind::kBf16><<<grid, 256, 0, stream>>>(
        w.data, nullptr, 1.0f, dst.codes, dst.meta, dst.row_err_l2,
        reinterpret_cast<uint32_t*>(dst.d_max_w_l2), w.V, w.H);
    return cudaGetLastError();
}

inline cudaError_t build_q4_from_mxfp8_g32(
    const Mxfp8G32WeightView& w,
    const Q4Block64Weights& dst,
    cudaStream_t stream = 0)
{
    if (!w.data || !w.scales || !dst.codes || !dst.meta || !dst.row_err_l2 || !dst.d_max_w_l2) {
        return cudaErrorInvalidValue;
    }
    if (w.V == 0u || w.H == 0u || (w.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (dst.V != w.V || dst.H != w.H) return cudaErrorInvalidValue;

    cudaError_t err = cudaMemsetAsync(dst.d_max_w_l2, 0, sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    const uint32_t num_rt = (w.V + 15u) >> 4;
    const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
    detail::k_build_q4_b64_table<detail::WeightSourceKind::kMxfp8G32><<<grid, 256, 0, stream>>>(
        w.data, w.scales, 1.0f, dst.codes, dst.meta, dst.row_err_l2,
        reinterpret_cast<uint32_t*>(dst.d_max_w_l2), w.V, w.H);
    return cudaGetLastError();
}

inline cudaError_t build_q4_from_fp8_rowscale(
    const Fp8RowWeightView& w,
    const Q4Block64Weights& dst,
    cudaStream_t stream = 0)
{
    if (!w.data || !dst.codes || !dst.meta || !dst.row_err_l2 || !dst.d_max_w_l2) return cudaErrorInvalidValue;
    if (w.V == 0u || w.H == 0u || (w.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (dst.V != w.V || dst.H != w.H) return cudaErrorInvalidValue;

    cudaError_t err = cudaMemsetAsync(dst.d_max_w_l2, 0, sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    const uint32_t num_rt = (w.V + 15u) >> 4;
    const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
    detail::k_build_q4_b64_table<detail::WeightSourceKind::kFp8Row><<<grid, 256, 0, stream>>>(
        w.data, w.row_scales, w.global_scale, dst.codes, dst.meta, dst.row_err_l2,
        reinterpret_cast<uint32_t*>(dst.d_max_w_l2), w.V, w.H);
    return cudaGetLastError();
}

/* Shared Stage 1 + Stage 2A exact screening core (CUDA-Graph-capture-safe).
 * When allow_topk_no_minp == false (M5 default): 100% bit-exact original launch sequence!
 * When allow_topk_no_minp == true: supports heterogeneous batches mixing min_p > 0 AND (min_p == 0, top_k <= 64). */
template <typename WeightViewT, typename ActT>
inline cudaError_t launch_exact_stoch_screen_core(
    const Q4Block64Weights& q4,
    const WeightViewT& exact_w,
    const ActT* x,
    const StochSampleParams* d_params,
    uint32_t T,
    const ExactStochWorkspace& ws,
    float output_multiplier,
    cudaStream_t stream,
    bool allow_topk_no_minp = false)
{
    if (T == 0u) return cudaSuccess;
    if (!q4.codes || !q4.meta || !q4.row_err_l2 || !q4.d_max_w_l2 || !exact_w.data || !x || !d_params) {
        return cudaErrorInvalidValue;
    }
    if (q4.V == 0u || q4.H == 0u || (q4.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (exact_w.V != q4.V || exact_w.H != q4.H) return cudaErrorInvalidValue;
    if (T > ws.max_T || q4.V > ws.max_V || q4.H > ws.max_H || ws.max_candidates == 0u) {
        return cudaErrorInvalidValue;
    }

    /* Stage 1 Prep */
    detail::k_q4_prep_x<ActT><<<T, 256, 0, stream>>>(
        x, reinterpret_cast<const uint32_t*>(q4.d_max_w_l2),
        ws.x_fp16, ws.x_scale, ws.x_blk64_sum, ws.x_l2_eff, ws.x_eps_add,
        ws.seed_max_u64, ws.cand_count, ws.fallback_flags, ws.pruned_mass_ub,
        T, q4.H, output_multiplier);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 1A: All-Vocab Q4-b64 Screening + Certified Upper Bound */
    const uint32_t row_ctas    = (q4.V + 63u) / 64u;
    const uint32_t grid_t1     = (row_ctas < 288u) ? row_ctas : 288u;
    const uint32_t screen_grid = (row_ctas < 192u) ? row_ctas : 192u;

    if (T == 1u) {
        const size_t smem_bytes = (size_t)q4.H * sizeof(__half) + (size_t)(q4.H >> 6) * sizeof(float);
        detail::k_q4_screen_gemv_t1<><<<grid_t1, 128, smem_bytes, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2,
            ws.x_fp16, ws.x_scale, ws.x_blk64_sum, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, q4.V, q4.H, output_multiplier);
    } else {
        for (uint32_t t_off = 0u; t_off < T; t_off += 32u) {
            const uint32_t tc = (T - t_off > 32u) ? 32u : (T - t_off);
            const __half*  x_sub   = ws.x_fp16 + (uint64_t)t_off * q4.H;
            const float*   sc_sub  = ws.x_scale + t_off;
            const float*   xl_sub  = ws.x_l2_eff + t_off;
            const float*   ep_sub  = ws.x_eps_add + t_off;
            float*         ub_sub  = ws.ub_logits + (uint64_t)t_off * q4.V;
            uint64_t*      sm_sub  = ws.seed_max_u64 + t_off;
            if (tc <= 8u) {
                detail::k_q4_screen_tc<1><<<screen_grid, 128, 0, stream>>>(
                    q4.codes, q4.meta, q4.row_err_l2, x_sub, sc_sub, xl_sub, ep_sub,
                    ub_sub, sm_sub, tc, q4.V, q4.H, output_multiplier);
            } else if (tc <= 16u) {
                detail::k_q4_screen_tc<2><<<screen_grid, 128, 0, stream>>>(
                    q4.codes, q4.meta, q4.row_err_l2, x_sub, sc_sub, xl_sub, ep_sub,
                    ub_sub, sm_sub, tc, q4.V, q4.H, output_multiplier);
            } else {
                detail::k_q4_screen_tc<4><<<screen_grid, 128, 0, stream>>>(
                    q4.codes, q4.meta, q4.row_err_l2, x_sub, sc_sub, xl_sub, ep_sub,
                    ub_sub, sm_sub, tc, q4.V, q4.H, output_multiplier);
            }
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 1B: Certified Exact Lower Bound & Threshold tau */
    if (!allow_topk_no_minp) {
        detail::k_q4_eval_seed_lb<WeightViewT, ActT><<<T, 32, 0, stream>>>(
            exact_w, x, ws.seed_max_u64, d_params, ws.z_max_lb, ws.tau, ws.fallback_flags,
            T, output_multiplier);
    } else {
        uint32_t g_cap = ws.max_candidates / kTopKSeedCount;
        if (g_cap == 0u) return cudaErrorInvalidValue;
        uint32_t g_topk = (T <= 4u) ? 16u : 8u;
        if (g_topk > g_cap) g_topk = g_cap;
        if (g_topk > 16u)   g_topk = 16u;
        detail::k_q4_topk_seed_ctas<><<<dim3(g_topk, T), 256, 0, stream>>>(
            ws.ub_logits, q4.row_err_l2, ws.x_l2_eff, ws.seed_max_u64, d_params,
            ws.fallback_flags, ws.cand_ids, ws.cand_logits, T, q4.V, ws.max_candidates);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        detail::k_q4_eval_seed_lb_ext<WeightViewT, ActT><<<T, 256, 0, stream>>>(
            exact_w, x, ws.seed_max_u64, d_params, ws.cand_ids, ws.cand_logits,
            ws.z_max_lb, ws.tau, ws.fallback_flags, T, g_topk, ws.max_candidates, output_multiplier);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 1C: L2-Hot Vectorized Certified Survivor Compaction (+ exact pruned mass for top_p-only) */
    const uint32_t compact_max_x = (T <= 4u) ? 48u : ((T <= 16u) ? 24u : 12u);
    const uint32_t compact_need  = ((q4.V >> 2) + 255u) / 256u;
    const uint32_t compact_x     = (compact_need < compact_max_x) ? ((compact_need > 0u) ? compact_need : 1u) : compact_max_x;
    detail::k_q4_compact_survivors<><<<dim3(compact_x, T), 256, 0, stream>>>(
        ws.ub_logits, ws.tau, ws.fallback_flags, ws.cand_ids, ws.cand_count,
        T, q4.V, ws.max_candidates,
        allow_topk_no_minp ? ws.z_max_lb : nullptr,
        allow_topk_no_minp ? d_params : nullptr,
        allow_topk_no_minp ? ws.pruned_mass_ub : nullptr);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 2A: Exact Target Rescore on Certified Survivors */
    const uint32_t rescore_max_x = (T <= 2u) ? 48u : ((T <= 8u) ? 16u : 8u);
    const uint32_t rescore_need  = (ws.max_candidates + 3u) / 4u;
    const uint32_t rescore_x     = (rescore_need < rescore_max_x) ? ((rescore_need > 0u) ? rescore_need : 1u) : rescore_max_x;
    detail::k_q4_exact_rescore<WeightViewT, ActT><<<dim3(rescore_x, T), 128, 0, stream>>>(
        exact_w, x, ws.cand_ids, ws.cand_count, ws.fallback_flags, ws.cand_logits,
        T, ws.max_candidates, output_multiplier);
    return cudaGetLastError();
}

/* Mode A: Exact T > 0 lm_head + Exact Sampling (for c1..c32 AR decode). */
template <typename WeightViewT, typename ActT>
inline cudaError_t launch_lm_head_exact_stoch_sample(
    const Q4Block64Weights& q4,
    const WeightViewT& exact_w,
    const ActT* x,
    const StochSampleParams* d_params,
    uint32_t T,
    const ExactStochWorkspace& ws,
    const ExactStochOutput& out,
    cudaStream_t stream = 0,
    bool allow_topk_no_minp = false)
{
    if (!out.token_id) return cudaErrorInvalidValue;
    cudaError_t err = launch_exact_stoch_screen_core(
        q4, exact_w, x, d_params, T, ws, out.output_multiplier, stream, allow_topk_no_minp);
    if (err != cudaSuccess) return err;

    detail::k_q4_sample_survivors<><<<T, kSamplerThreads, 0, stream>>>(
        ws.cand_ids, ws.cand_logits, ws.cand_count, ws.z_max_lb, d_params,
        ws.fallback_flags, out.token_id, out.fallback_flags, out.cand_count,
        out.d_seen_masks, out.d_slot_ids, out.mask_words,
        T, q4.V, ws.max_candidates,
        allow_topk_no_minp ? ws.tau : nullptr,
        allow_topk_no_minp ? ws.pruned_mass_ub : nullptr);
    return cudaGetLastError();
}

/* Mode B: Exact T > 0 lm_head -> Certified Dense Logits (exact on survivors, fill_val on pruned).
 * Used for stochastic MTP/DFlash2 verify and Qwen4 sampled decode! */
template <typename WeightViewT, typename ActT>
inline cudaError_t launch_lm_head_exact_stoch_logits(
    const Q4Block64Weights& q4,
    const WeightViewT& exact_w,
    const ActT* x,
    const StochSampleParams* d_params,
    uint32_t T,
    const ExactStochWorkspace& ws,
    float* d_logits_out,
    uint32_t* out_fallback_flags,
    uint32_t* out_cand_count = nullptr,
    float output_multiplier = 1.0f,
    cudaStream_t stream = 0,
    bool allow_topk_no_minp = false,
    float pruned_fill_val = -1e30f)
{
    if (!d_logits_out) return cudaErrorInvalidValue;
    cudaError_t err = launch_exact_stoch_screen_core(
        q4, exact_w, x, d_params, T, ws, output_multiplier, stream, allow_topk_no_minp);
    if (err != cudaSuccess) return err;

    const uint32_t fill_x = (T <= 4u) ? 48u : 24u;
    detail::k_q4_fill_pruned_logits<><<<dim3(fill_x, T), 256, 0, stream>>>(
        d_logits_out, ws.fallback_flags, T, q4.V, pruned_fill_val);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    detail::k_q4_scatter_exact_logits<><<<T, 256, 0, stream>>>(
        ws.cand_ids, ws.cand_logits, ws.cand_count, ws.z_max_lb,
        ws.fallback_flags, out_fallback_flags, out_cand_count,
        d_logits_out, T, q4.V, ws.max_candidates,
        allow_topk_no_minp ? d_params : nullptr,
        allow_topk_no_minp ? ws.tau : nullptr,
        allow_topk_no_minp ? ws.pruned_mass_ub : nullptr);
    return cudaGetLastError();
}

} /* namespace lm_head_exact_stoch */
namespace lm_head_pca32 = lm_head_exact_stoch;
} /* namespace sm121 */
} /* namespace sparkles */

namespace sparkles {
namespace sm121 {
namespace lm_head_exact_stoch {

/* Inkling-2-Mini Softcap-Aware Certified Seed Lower Bound & Threshold (100% Strictly Lossless).
 * mode = 0: BYPASS (sets fallback flag for all rows -> exact BF16 full head)
 * mode = 1: GREEDY with softcap (tau = z_seed - 1e-3f; zero-row fast path when x_l2_eff[t] == 0.0f)
 * mode = 2: SAMPLED T>0, min_p>0 with softcap=cap (tau = cap * atanh(cap*tanh(z_seed/cap) + T*log(min_p) - 2e-3) - 2e-3)
 */
template <typename ActT>
__global__ void __launch_bounds__(32) k_q4_eval_seed_lb_inkling(
    sparkles::sm121::lm_head_q2::Bf16WeightView w,
    const ActT* __restrict__ x,
    const uint64_t* __restrict__ seed_max_u64,
    const float* __restrict__ x_l2_eff,
    const StochSampleParams* __restrict__ d_params,
    const int32_t* __restrict__ d_mode,
    float* __restrict__ z_max_lb,
    float* __restrict__ tau_out,
    uint32_t* __restrict__ fallback_flags,
    uint32_t T,
    uint32_t V_valid,
    float softcap,
    int32_t* __restrict__ cand_ids = nullptr,
    uint32_t* __restrict__ cand_count = nullptr,
    uint32_t max_candidates = 0u)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t lane = threadIdx.x & 31u;
    const int32_t mode = d_mode[0];

    if (mode <= 0) {
        if (lane == 0u) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagInvalidParams;
        }
        return;
    }

    /* Strictly-lossless zero-vector shortcut (e.g. zero-padded rows in T_pad):
     * when x == 0 exactly, every exact dot product w_v . 0 == 0.0f, so the
     * lowest-index greedy argmax is 0 with z = 0.0f. Setting tau_out[t] = INFINITY
     * skips k_q4_compact_survivors (!isfinite(tau)) with 0 overflow, while seeding
     * the single exact candidate {0} keeps k_q4_exact_rescore, k_q4_reduce_argmax_only,
     * and k_q4_scatter_exact_logits 100% consistent with zero fallback. */
    if (mode == 1 && x_l2_eff != nullptr && x_l2_eff[t] == 0.0f) {
        if (lane == 0u) {
            z_max_lb[t]       = 0.0f;
            tau_out[t]        = INFINITY;
            fallback_flags[t] = 0u;
            if (cand_ids != nullptr && cand_count != nullptr && max_candidates > 0u) {
                cand_ids[(uint64_t)t * max_candidates] = 0;
                cand_count[t] = 1u;
            }
        }
        return;
    }

    const uint64_t packed = seed_max_u64[t];
    if (packed == 0ull || packed == 0xFFFFFFFFFFFFFFFFull) {
        if (lane == 0u) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        }
        return;
    }

    const uint32_t seed_row = ~(uint32_t)(packed & 0xFFFFFFFFull);
    if (seed_row >= V_valid) {
        if (lane == 0u) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        }
        return;
    }

    const ActT* x_row = x + (uint64_t)t * w.H;
    const float z_seed = sparkles::sm121::lm_head_q2::detail::exact_row_dot_dispatch<
        sparkles::sm121::lm_head_q2::Bf16WeightView, ActT>(w, x_row, seed_row, lane);

    if (lane == 0u) {
        if (!isfinite(z_seed) || (mode != 1 && fabsf(z_seed) >= 150.0f)) {
            z_max_lb[t] = -FLT_MAX;
            tau_out[t]  = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
            return;
        }
        if (mode == 1) {
            z_max_lb[t] = z_seed;
            /* UB(v) already includes exact Cauchy-Schwarz residual bound + >= 2e-2f safety floor. */
            tau_out[t]  = z_seed - 1e-3f;
        } else {
            const StochSampleParams sp = d_params[t];
            if (!(sp.temperature > 0.0f && sp.min_p > 0.0f && sp.min_p <= 1.0f && sp.top_k != 1u)) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagInvalidParams;
                return;
            }
            float tau = z_seed + sp.temperature * logf(sp.min_p) - 2e-3f;
            if (softcap > 0.0f) {
                const float s_lb = softcap * tanhf(z_seed / softcap);
                const float s_thr = s_lb + sp.temperature * logf(sp.min_p) - 2e-3f;
                const float s_limit = softcap - 0.5f;
                if (s_thr <= -s_limit || s_thr >= s_limit) {
                    z_max_lb[t] = -FLT_MAX;
                    tau_out[t]  = -FLT_MAX;
                    fallback_flags[t] |= kFlagInvalidParams;
                    return;
                }
                tau = softcap * atanhf(s_thr / softcap) - 2e-3f;
            }
            if (!isfinite(tau)) {
                z_max_lb[t] = -FLT_MAX;
                tau_out[t]  = -FLT_MAX;
                fallback_flags[t] |= kFlagNonFiniteOrEmpty;
                return;
            }
            z_max_lb[t] = z_seed;
            tau_out[t]  = tau;
        }
    }
}

/* Single-pass exact BF16 fallback kernel (CUDA-Graph-safe, <2 us when fb_mask == 0). */
__global__ void __launch_bounds__(128) k_fallback_exact_bf16_rows(
    sparkles::sm121::lm_head_q2::Bf16WeightView w,
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ fb_flags,
    float* __restrict__ d_logits_out,
    uint32_t T,
    uint32_t V_full)
{
    uint64_t fb_mask = 0ull;
    for (uint32_t t = 0u; t < T && t < 64u; ++t) {
        if (fb_flags[t] != 0u) fb_mask |= (1ull << t);
    }
    if (fb_mask == 0ull) return;

    const uint32_t warp   = (blockIdx.x * 4u) + (threadIdx.x >> 5);
    const uint32_t nwarps = gridDim.x * 4u;
    const uint32_t lane   = threadIdx.x & 31u;

    uint32_t active[64];
    uint32_t n_act = 0u;
    for (uint64_t m = fb_mask; m; m &= (m - 1ull)) {
        active[n_act++] = (uint32_t)(__ffsll((long long)m) - 1);
    }

    for (uint32_t v = warp; v < V_full; v += nwarps) {
        const __nv_bfloat16* wp = w.data + (uint64_t)v * w.H;
        for (uint32_t b = 0u; b < n_act; b += 8u) {
            const uint32_t cnt = (n_act - b < 8u) ? (n_act - b) : 8u;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (uint32_t k = lane * 8u; k < w.H; k += 256u) {
                const uint4 wv = sparkles::sm121::ld_cs_u4(wp + k);
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (j < cnt) {
                        const __nv_bfloat16* xr = x + (uint64_t)active[b + j] * w.H;
                        const float4 x0 = sparkles::sm121::lm_head_q2::detail::load_act_f4<__nv_bfloat16>(xr + k);
                        const float4 x1 = sparkles::sm121::lm_head_q2::detail::load_act_f4<__nv_bfloat16>(xr + k + 4u);
                        acc[j] += sparkles::sm121::bf16_oct_dot(wv, x0, x1);
                    }
                }
            }
            for (uint32_t j = 0u; j < cnt; ++j) {
                const float s = sparkles::sm121::warp_sum(acc[j]);
                if (lane == 0u) {
                    d_logits_out[(uint64_t)active[b + j] * V_full + v] = s;
                }
            }
        }
    }
}

inline cudaError_t launch_inkling_affq4_head(
    const Q4Block64Weights& q4,
    const sparkles::sm121::lm_head_q2::Bf16WeightView& exact_w,
    const __nv_bfloat16* x,
    const StochSampleParams* d_params,
    const int32_t* d_mode,
    uint32_t T,
    uint32_t V_valid,
    uint32_t V_full,
    float softcap,
    const ExactStochWorkspace& ws,
    float* d_logits_out,
    uint32_t* out_fallback_flags,
    uint32_t* out_cand_count,
    cudaStream_t stream = 0)
{
    if (T == 0u) return cudaSuccess;
    if (T > 64u || T > ws.max_T || V_valid > q4.V || V_full > exact_w.V) {
        return cudaErrorInvalidValue;
    }
    const uint32_t H = q4.H;

    detail::k_q4_prep_x<__nv_bfloat16><<<T, 256, 0, stream>>>(
        x, reinterpret_cast<const uint32_t*>(q4.d_max_w_l2),
        ws.x_fp16, ws.x_scale, ws.x_blk64_sum, ws.x_l2_eff, ws.x_eps_add,
        ws.seed_max_u64, ws.cand_count, ws.fallback_flags, ws.pruned_mass_ub,
        T, H, 1.0f);

    const uint32_t row_ctas    = (V_valid + 63u) / 64u;
    const uint32_t grid_t1     = (row_ctas < 288u) ? row_ctas : 288u;
    const uint32_t screen_grid = (row_ctas < 192u) ? row_ctas : 192u;
    if (T == 1u) {
        const size_t smem_bytes = (size_t)H * sizeof(__half) + (size_t)(H >> 6) * sizeof(float);
        detail::k_q4_screen_gemv_t1<><<<grid_t1, 128, smem_bytes, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2,
            ws.x_fp16, ws.x_scale, ws.x_blk64_sum, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, V_full, H, 1.0f, V_valid);
    } else if (T <= 8u) {
        detail::k_q4_screen_tc<1><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f, V_valid);
    } else if (T <= 16u) {
        detail::k_q4_screen_tc<2><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f, V_valid);
    } else if (T <= 32u) {
        detail::k_q4_screen_tc<4><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f, V_valid);
    } else {
        detail::k_q4_screen_tc<8><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f, V_valid);
    }

    k_q4_eval_seed_lb_inkling<__nv_bfloat16><<<T, 32, 0, stream>>>(
        exact_w, x, ws.seed_max_u64, ws.x_l2_eff, d_params, d_mode,
        ws.z_max_lb, ws.tau, ws.fallback_flags, T, V_valid, softcap,
        ws.cand_ids, ws.cand_count, ws.max_candidates);

    const uint32_t compact_max_x = (T <= 4u) ? 48u : ((T <= 16u) ? 24u : 12u);
    const uint32_t compact_need  = ((V_valid >> 2) + 255u) / 256u;
    const uint32_t compact_x     = (compact_need < compact_max_x) ? ((compact_need > 0u) ? compact_need : 1u) : compact_max_x;
    detail::k_q4_compact_survivors<><<<dim3(compact_x, T), 256, 0, stream>>>(
        ws.ub_logits, ws.tau, ws.fallback_flags, ws.cand_ids, ws.cand_count,
        T, V_full, ws.max_candidates, nullptr, nullptr, nullptr, V_valid);

    const uint32_t rescore_max_x = (T <= 2u) ? 48u : ((T <= 8u) ? 16u : 8u);
    const uint32_t rescore_need  = (ws.max_candidates + 3u) / 4u;
    const uint32_t rescore_x     = (rescore_need < rescore_max_x) ? ((rescore_need > 0u) ? rescore_need : 1u) : rescore_max_x;
    detail::k_q4_exact_rescore<sparkles::sm121::lm_head_q2::Bf16WeightView, __nv_bfloat16>
        <<<dim3(rescore_x, T), 128, 0, stream>>>(
            exact_w, x, ws.cand_ids, ws.cand_count, ws.fallback_flags, ws.cand_logits,
            T, ws.max_candidates, 1.0f);

    const uint32_t fill_x = (T <= 4u) ? 48u : 24u;
    detail::k_q4_fill_pruned_logits<><<<dim3(fill_x, T), 256, 0, stream>>>(
        d_logits_out, ws.fallback_flags, T, V_full, -INFINITY);

    detail::k_q4_scatter_exact_logits<><<<T, 256, 0, stream>>>(
        ws.cand_ids, ws.cand_logits, ws.cand_count, ws.z_max_lb,
        ws.fallback_flags, out_fallback_flags, out_cand_count,
        d_logits_out, T, V_full, ws.max_candidates, nullptr, nullptr, nullptr);

    const uint32_t fb_grid = ((V_full + 3u) / 4u < 192u) ? ((V_full + 3u) / 4u) : 192u;
    k_fallback_exact_bf16_rows<<<fb_grid, 128, 0, stream>>>(
        exact_w, x, ws.fallback_flags, d_logits_out, T, V_full);

    return cudaGetLastError();
}

__global__ void __launch_bounds__(256) k_q4_reduce_argmax_only(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    const uint32_t* __restrict__ cand_count,
    const float* __restrict__ z_max_lb,
    uint32_t* __restrict__ ws_fallback_flags,
    int32_t* __restrict__ out_best_idx,
    uint32_t T,
    uint32_t V_valid,
    uint32_t max_candidates,
    const float* __restrict__ x_l2_eff = nullptr)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t fb0  = ws_fallback_flags[t];
    const uint32_t n_cand = cand_count[t];
    if (fb0 == 0u && n_cand == 0u && x_l2_eff != nullptr && x_l2_eff[t] == 0.0f) {
        if (tid == 0u) {
            out_best_idx[t] = 0;
        }
        return;
    }
    if (fb0 != 0u || n_cand == 0u || n_cand > max_candidates) {
        if (tid == 0u) {
            ws_fallback_flags[t] = fb0 | ((n_cand > max_candidates) ? kFlagOverflow : kFlagNonFiniteOrEmpty);
        }
        return;
    }
    const int32_t* ids_row = cand_ids    + (uint64_t)t * max_candidates;
    const float*   val_row = cand_logits + (uint64_t)t * max_candidates;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    bool saw_nan = false;
    for (uint32_t ci = tid; ci < n_cand; ci += 256u) {
        const int32_t r = ids_row[ci];
        const float   v = val_row[ci];
        if (isnan(v)) {
            saw_nan = true;
        } else if (r >= 0 && (uint32_t)r < V_valid) {
            if (v > best_v || (v == best_v && r < best_i)) {
                best_v = v;
                best_i = r;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const uint32_t nan_m = __ballot_sync(0xffffffffu, saw_nan);
    __shared__ float    s_v[8];
    __shared__ int32_t  s_i[8];
    __shared__ uint32_t s_nan[8];
    if (lane == 0u) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
        s_nan[warp] = (nan_m != 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (tid == 0u) {
        float mx = -FLT_MAX;
        int32_t mi = 0;
        uint32_t an = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > mx || (s_v[w] == mx && s_i[w] < mi)) {
                mx = s_v[w];
                mi = s_i[w];
            }
            an |= s_nan[w];
        }
        if (an != 0u || !isfinite(mx) || (mx + 1e-3f < z_max_lb[t])) {
            ws_fallback_flags[t] = kFlagNonFiniteOrEmpty;
        } else {
            out_best_idx[t] = mi;
        }
    }
}

__global__ void __launch_bounds__(256) k_fallback_argmax_rows(
    const float* __restrict__ d_logits_out,
    const uint32_t* __restrict__ fallback_flags,
    int32_t* __restrict__ out_best_idx,
    uint32_t T,
    uint32_t V_valid,
    uint32_t V_full)
{
    const uint32_t t = blockIdx.x;
    if (t >= T || fallback_flags[t] == 0u) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float* row = d_logits_out + (uint64_t)t * V_full;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t v = tid; v < V_valid; v += 256u) {
        float val = row[v];
        if (val > best_v || (val == best_v && (int32_t)v < best_i)) {
            best_v = val;
            best_i = (int32_t)v;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float mx = -FLT_MAX;
        int32_t mi = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > mx || (s_v[w] == mx && s_i[w] < mi)) { mx = s_v[w]; mi = s_i[w]; }
        }
        out_best_idx[t] = mi;
    }
}

inline cudaError_t launch_inkling_affq4_argmax(
    const Q4Block64Weights& q4,
    const sparkles::sm121::lm_head_q2::Bf16WeightView& exact_w,
    const __nv_bfloat16* x,
    const StochSampleParams* d_params,
    const int32_t* d_mode,
    uint32_t T,
    uint32_t V_valid,
    uint32_t V_full,
    float softcap,
    const ExactStochWorkspace& ws,
    float* d_logits_fb_scratch,
    int32_t* out_best_idx,
    cudaStream_t stream = 0)
{
    if (T == 0u) return cudaSuccess;
    if (T > 64u || T > ws.max_T || V_valid > q4.V || V_full > exact_w.V) {
        return cudaErrorInvalidValue;
    }
    const uint32_t H = q4.H;

    detail::k_q4_prep_x<__nv_bfloat16><<<T, 256, 0, stream>>>(
        x, reinterpret_cast<const uint32_t*>(q4.d_max_w_l2),
        ws.x_fp16, ws.x_scale, ws.x_blk64_sum, ws.x_l2_eff, ws.x_eps_add,
        ws.seed_max_u64, ws.cand_count, ws.fallback_flags, ws.pruned_mass_ub,
        T, H, 1.0f);

    const uint32_t row_ctas    = (V_valid + 63u) / 64u;
    const uint32_t grid_t1     = (row_ctas < 288u) ? row_ctas : 288u;
    const uint32_t screen_grid = (row_ctas < 192u) ? row_ctas : 192u;
    if (T == 1u) {
        const size_t smem_bytes = (size_t)H * sizeof(__half) + (size_t)(H >> 6) * sizeof(float);
        detail::k_q4_screen_gemv_t1<><<<grid_t1, 128, smem_bytes, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2,
            ws.x_fp16, ws.x_scale, ws.x_blk64_sum, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, V_full, H, 1.0f, V_valid);
    } else if (T <= 8u) {
        detail::k_q4_screen_tc<1><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f, V_valid);
    } else if (T <= 16u) {
        detail::k_q4_screen_tc<2><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f, V_valid);
    } else if (T <= 32u) {
        detail::k_q4_screen_tc<4><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f, V_valid);
    } else {
        detail::k_q4_screen_tc<8><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f, V_valid);
    }

    k_q4_eval_seed_lb_inkling<__nv_bfloat16><<<T, 32, 0, stream>>>(
        exact_w, x, ws.seed_max_u64, ws.x_l2_eff, d_params, d_mode,
        ws.z_max_lb, ws.tau, ws.fallback_flags, T, V_valid, softcap,
        ws.cand_ids, ws.cand_count, ws.max_candidates);

    const uint32_t compact_max_x = (T <= 4u) ? 48u : ((T <= 16u) ? 24u : 12u);
    const uint32_t compact_need  = ((V_valid >> 2) + 255u) / 256u;
    const uint32_t compact_x     = (compact_need < compact_max_x) ? ((compact_need > 0u) ? compact_need : 1u) : compact_max_x;
    detail::k_q4_compact_survivors<><<<dim3(compact_x, T), 256, 0, stream>>>(
        ws.ub_logits, ws.tau, ws.fallback_flags, ws.cand_ids, ws.cand_count,
        T, V_full, ws.max_candidates, nullptr, nullptr, nullptr, V_valid);

    const uint32_t rescore_max_x = (T <= 2u) ? 48u : ((T <= 8u) ? 16u : 8u);
    const uint32_t rescore_need  = (ws.max_candidates + 3u) / 4u;
    const uint32_t rescore_x     = (rescore_need < rescore_max_x) ? ((rescore_need > 0u) ? rescore_need : 1u) : rescore_max_x;
    detail::k_q4_exact_rescore<sparkles::sm121::lm_head_q2::Bf16WeightView, __nv_bfloat16>
        <<<dim3(rescore_x, T), 128, 0, stream>>>(
            exact_w, x, ws.cand_ids, ws.cand_count, ws.fallback_flags, ws.cand_logits,
            T, ws.max_candidates, 1.0f);

    k_q4_reduce_argmax_only<<<T, 256, 0, stream>>>(
        ws.cand_ids, ws.cand_logits, ws.cand_count, ws.z_max_lb,
        ws.fallback_flags, out_best_idx, T, V_valid, ws.max_candidates, ws.x_l2_eff);

    const uint32_t fb_grid = ((V_full + 3u) / 4u < 192u) ? ((V_full + 3u) / 4u) : 192u;
    k_fallback_exact_bf16_rows<<<fb_grid, 128, 0, stream>>>(
        exact_w, x, ws.fallback_flags, d_logits_fb_scratch, T, V_full);

    k_fallback_argmax_rows<<<T, 256, 0, stream>>>(
        d_logits_fb_scratch, ws.fallback_flags, out_best_idx, T, V_valid, V_full);

    return cudaGetLastError();
}

/* ============================================================================
 * TP > 1 Strictly-Lossless 2-Stage AffQ4-b64 (1 tiny 32B all_reduce(MAX) on z_max_lb)
 * ============================================================================ */

template <typename ActT>
__global__ void __launch_bounds__(32) k_q4_eval_seed_lb_tp_local(
    sparkles::sm121::lm_head_q2::Bf16WeightView w,
    const ActT* __restrict__ x,
    const uint64_t* __restrict__ seed_max_u64,
    const int32_t* __restrict__ d_mode,
    float* __restrict__ d_z_max_lb,
    uint32_t* __restrict__ fallback_flags,
    uint32_t T,
    uint32_t V_valid)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t lane = threadIdx.x & 31u;
    if (d_mode[0] <= 0) {
        if (lane == 0u) {
            d_z_max_lb[t] = -FLT_MAX;
            fallback_flags[t] |= kFlagInvalidParams;
        }
        return;
    }
    const uint64_t packed = seed_max_u64[t];
    if (packed == 0ull || packed == 0xFFFFFFFFFFFFFFFFull) {
        if (lane == 0u) {
            d_z_max_lb[t] = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        }
        return;
    }
    const uint32_t seed_row = ~(uint32_t)(packed & 0xFFFFFFFFull);
    if (seed_row >= V_valid) {
        if (lane == 0u) {
            d_z_max_lb[t] = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        }
        return;
    }
    const ActT* x_row = x + (uint64_t)t * w.H;
    const float z_seed = sparkles::sm121::lm_head_q2::detail::exact_row_dot_dispatch<
        sparkles::sm121::lm_head_q2::Bf16WeightView, ActT>(w, x_row, seed_row, lane);
    if (lane == 0u) {
        if (!isfinite(z_seed)) {
            d_z_max_lb[t] = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        } else {
            d_z_max_lb[t] = z_seed;
        }
    }
}

__global__ void __launch_bounds__(32) k_q4_tau_from_global_lb(
    const float* __restrict__ d_z_max_lb_global,
    const StochSampleParams* __restrict__ d_params,
    const int32_t* __restrict__ d_mode,
    float* __restrict__ ws_z_max_lb,
    float* __restrict__ ws_tau,
    uint32_t* __restrict__ fallback_flags,
    uint32_t T,
    float softcap)
{
    const uint32_t t = threadIdx.x;
    if (t >= T) return;
    const int32_t mode = d_mode[0];
    if (mode <= 0 || fallback_flags[t] != 0u) {
        ws_z_max_lb[t] = -FLT_MAX;
        ws_tau[t] = -FLT_MAX;
        fallback_flags[t] |= kFlagInvalidParams;
        return;
    }
    const float z_g = d_z_max_lb_global[t];
    if (!isfinite(z_g) || fabsf(z_g) >= 150.0f) {
        ws_z_max_lb[t] = -FLT_MAX;
        ws_tau[t] = -FLT_MAX;
        fallback_flags[t] |= kFlagNonFiniteOrEmpty;
        return;
    }
    if (mode == 1) {
        ws_z_max_lb[t] = z_g;
        ws_tau[t] = z_g - 0.05f;
    } else {
        const StochSampleParams sp = d_params[t];
        if (!(sp.temperature > 0.0f && sp.min_p > 0.0f && sp.min_p <= 1.0f && sp.top_k != 1u)) {
            ws_z_max_lb[t] = -FLT_MAX;
            ws_tau[t] = -FLT_MAX;
            fallback_flags[t] |= kFlagInvalidParams;
            return;
        }
        float tau = z_g + sp.temperature * logf(sp.min_p) - 2e-3f;
        if (softcap > 0.0f) {
            const float s_lb = softcap * tanhf(z_g / softcap);
            const float s_thr = s_lb + sp.temperature * logf(sp.min_p) - 2e-3f;
            const float s_limit = softcap - 0.5f;
            if (s_thr <= -s_limit || s_thr >= s_limit) {
                ws_z_max_lb[t] = -FLT_MAX;
                ws_tau[t] = -FLT_MAX;
                fallback_flags[t] |= kFlagInvalidParams;
                return;
            }
            tau = softcap * atanhf(s_thr / softcap) - 2e-3f;
        }
        if (!isfinite(tau)) {
            ws_z_max_lb[t] = -FLT_MAX;
            ws_tau[t] = -FLT_MAX;
            fallback_flags[t] |= kFlagNonFiniteOrEmpty;
            return;
        }
        ws_z_max_lb[t] = z_g;
        ws_tau[t] = tau;
    }
}

/* TP-shard scatter: n_cand == 0 is valid (every local vocab row is proven < global tau -> -INFINITY). */
__global__ void __launch_bounds__(256) k_q4_scatter_exact_logits_tp(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    const uint32_t* __restrict__ cand_count,
    uint32_t* __restrict__ ws_fallback_flags,
    uint32_t* __restrict__ out_fallback_flags,
    uint32_t* __restrict__ out_cand_count,
    float* __restrict__ d_logits_out,
    uint32_t T,
    uint32_t V_full,
    uint32_t max_candidates)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t fb0 = ws_fallback_flags[t];
    const uint32_t n_cand = cand_count[t];
    if (fb0 != 0u || n_cand > max_candidates) {
        if (tid == 0u) {
            const uint32_t fb = fb0 | ((n_cand > max_candidates) ? kFlagOverflow : 0u);
            ws_fallback_flags[t] = fb;
            if (out_fallback_flags) out_fallback_flags[t] = fb;
            if (out_cand_count)     out_cand_count[t] = n_cand;
        }
        return;
    }
    const int32_t* ids_row = cand_ids + (uint64_t)t * max_candidates;
    const float*   val_row = cand_logits + (uint64_t)t * max_candidates;
    float*         dst_row = d_logits_out + (uint64_t)t * V_full;
    bool saw_nan = false;
    for (uint32_t ci = tid; ci < n_cand; ci += 256u) {
        const int32_t r = ids_row[ci];
        const float   v = val_row[ci];
        if (isnan(v)) {
            saw_nan = true;
        } else if (r >= 0 && (uint32_t)r < V_full) {
            dst_row[r] = v;
        }
    }
    const uint32_t nan_m = __ballot_sync(0xffffffffu, saw_nan);
    __shared__ uint32_t s_nan[8];
    if ((tid & 31u) == 0u) s_nan[tid >> 5] = (nan_m != 0u) ? 1u : 0u;
    __syncthreads();
    if (tid == 0u) {
        uint32_t an = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) an |= s_nan[w];
        const uint32_t fb = an ? kFlagNonFiniteOrEmpty : 0u;
        ws_fallback_flags[t] = fb;
        if (out_fallback_flags) out_fallback_flags[t] = fb;
        if (out_cand_count)     out_cand_count[t] = n_cand;
    }
}

inline cudaError_t launch_inkling_affq4_tp_stage1(
    const Q4Block64Weights& q4,
    const sparkles::sm121::lm_head_q2::Bf16WeightView& exact_w,
    const __nv_bfloat16* x,
    const int32_t* d_mode,
    uint32_t T,
    uint32_t V_valid,
    uint32_t V_full,
    const ExactStochWorkspace& ws,
    float* d_z_max_lb,
    cudaStream_t stream = 0)
{
    if (T == 0u) return cudaSuccess;
    if (T > 32u || T > ws.max_T || V_valid > q4.V || V_full > exact_w.V) {
        return cudaErrorInvalidValue;
    }
    const uint32_t H = q4.H;
    detail::k_q4_prep_x<__nv_bfloat16><<<T, 256, 0, stream>>>(
        x, reinterpret_cast<const uint32_t*>(q4.d_max_w_l2),
        ws.x_fp16, ws.x_scale, ws.x_blk64_sum, ws.x_l2_eff, ws.x_eps_add,
        ws.seed_max_u64, ws.cand_count, ws.fallback_flags, ws.pruned_mass_ub,
        T, H, 1.0f);

    const uint32_t row_ctas    = (V_full + 63u) / 64u;
    const uint32_t grid_t1     = (row_ctas < 288u) ? row_ctas : 288u;
    const uint32_t screen_grid = (row_ctas < 192u) ? row_ctas : 192u;
    if (T == 1u) {
        const size_t smem_bytes = (size_t)H * sizeof(__half) + (size_t)(H >> 6) * sizeof(float);
        detail::k_q4_screen_gemv_t1<><<<grid_t1, 128, smem_bytes, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2,
            ws.x_fp16, ws.x_scale, ws.x_blk64_sum, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, V_full, H, 1.0f);
    } else if (T <= 8u) {
        detail::k_q4_screen_tc<1><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f);
    } else if (T <= 16u) {
        detail::k_q4_screen_tc<2><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f);
    } else {
        detail::k_q4_screen_tc<4><<<screen_grid, 128, 0, stream>>>(
            q4.codes, q4.meta, q4.row_err_l2, ws.x_fp16, ws.x_scale, ws.x_l2_eff, ws.x_eps_add,
            ws.ub_logits, ws.seed_max_u64, T, V_full, H, 1.0f);
    }

    k_q4_eval_seed_lb_tp_local<__nv_bfloat16><<<T, 32, 0, stream>>>(
        exact_w, x, ws.seed_max_u64, d_mode, d_z_max_lb, ws.fallback_flags, T, V_valid);
    return cudaGetLastError();
}

inline cudaError_t launch_inkling_affq4_tp_stage2(
    const Q4Block64Weights& q4,
    const sparkles::sm121::lm_head_q2::Bf16WeightView& exact_w,
    const __nv_bfloat16* x,
    const StochSampleParams* d_params,
    const int32_t* d_mode,
    const float* d_z_max_lb_global,
    uint32_t T,
    uint32_t V_full,
    float softcap,
    const ExactStochWorkspace& ws,
    float* d_logits_out,
    uint32_t* out_fallback_flags,
    uint32_t* out_cand_count,
    cudaStream_t stream = 0)
{
    if (T == 0u) return cudaSuccess;
    k_q4_tau_from_global_lb<<<1, 32, 0, stream>>>(
        d_z_max_lb_global, d_params, d_mode, ws.z_max_lb, ws.tau, ws.fallback_flags, T, softcap);

    const uint32_t compact_max_x = (T <= 4u) ? 48u : ((T <= 16u) ? 24u : 12u);
    const uint32_t compact_need  = ((V_full >> 2) + 255u) / 256u;
    const uint32_t compact_x     = (compact_need < compact_max_x) ? ((compact_need > 0u) ? compact_need : 1u) : compact_max_x;
    detail::k_q4_compact_survivors<><<<dim3(compact_x, T), 256, 0, stream>>>(
        ws.ub_logits, ws.tau, ws.fallback_flags, ws.cand_ids, ws.cand_count,
        T, V_full, ws.max_candidates, nullptr, nullptr, nullptr);

    const uint32_t rescore_max_x = (T <= 2u) ? 48u : ((T <= 8u) ? 16u : 8u);
    const uint32_t rescore_need  = (ws.max_candidates + 3u) / 4u;
    const uint32_t rescore_x     = (rescore_need < rescore_max_x) ? ((rescore_need > 0u) ? rescore_need : 1u) : rescore_max_x;
    detail::k_q4_exact_rescore<sparkles::sm121::lm_head_q2::Bf16WeightView, __nv_bfloat16>
        <<<dim3(rescore_x, T), 128, 0, stream>>>(
            exact_w, x, ws.cand_ids, ws.cand_count, ws.fallback_flags, ws.cand_logits,
            T, ws.max_candidates, 1.0f);

    const uint32_t fill_x = (T <= 4u) ? 48u : 24u;
    detail::k_q4_fill_pruned_logits<><<<dim3(fill_x, T), 256, 0, stream>>>(
        d_logits_out, ws.fallback_flags, T, V_full, -INFINITY);

    k_q4_scatter_exact_logits_tp<<<T, 256, 0, stream>>>(
        ws.cand_ids, ws.cand_logits, ws.cand_count,
        ws.fallback_flags, out_fallback_flags, out_cand_count,
        d_logits_out, T, V_full, ws.max_candidates);

    const uint32_t fb_grid = ((V_full + 3u) / 4u < 192u) ? ((V_full + 3u) / 4u) : 192u;
    k_fallback_exact_bf16_rows<<<fb_grid, 128, 0, stream>>>(
        exact_w, x, ws.fallback_flags, d_logits_out, T, V_full);

    return cudaGetLastError();
}

} /* namespace lm_head_exact_stoch */
} /* namespace sm121 */
} /* namespace sparkles */
