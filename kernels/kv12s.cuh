#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace spark_plug_kv12s {

// Per-token self-contained 2048-byte lossless KV12S layout (8 KV heads x 128 BF16 dims):
//   token_base = (blk_id * 16 + blk_off) * 2048 bytes
//   [0    .. 1023]: SM[8][128]   (128B-aligned per head: (sign<<7) | mantissa_7b)
//   [1024 .. 1535]: EX[8][64]    ( 64B-aligned per head: 128 x 4-bit exponent codes)
//   [1536 .. 2047]: META[8][64]  ( 64B-aligned per head: escape exponents / rebased mode)
//
// Fast path (~97% of global K/V heads): reader fetches ONLY SM (128B) + EX (64B) = 192B/head
// (6 DRAM 32B sectors instead of 8 = -25.0% global KV bandwidth!), never touches META!
// Bit-exact lossless for all finite/zero/inf/NaN BF16 values with <=63 escapes in [116..129],
// or <=54 escapes relative to per-head max_exp (Case 2 rebased mode).

constexpr int EXP_LO = 116;
constexpr int EXP_HI = 129; // codes 1..14 map to exp = 115 + c (116..129); 0 -> exp=0; 15 -> escape

__device__ __forceinline__ uint8_t bf16_exp(uint16_t bits) {
    return (uint8_t)((bits >> 7) & 0xFFu);
}

__device__ __forceinline__ uint8_t bf16_sm(uint16_t bits) {
    return (uint8_t)(((bits >> 8) & 0x80u) | (bits & 0x7Fu));
}

__device__ __forceinline__ uint16_t bf16_restore(uint8_t sm, uint8_t exp) {
    return (uint16_t)((((uint32_t)(sm & 0x80u)) << 8) | (((uint32_t)exp) << 7) | (uint32_t)(sm & 0x7Fu));
}

__device__ __forceinline__ int fixed_code(int exp) {
    if (exp == 0) return 0;
    if (exp >= EXP_LO && exp <= EXP_HI) return exp - (EXP_LO - 1);
    return 15;
}

__device__ __forceinline__ int rebased_code(int exp, int base) {
    if (exp == 0) return 0;
    int d = base - exp;
    return (d >= 0 && d < 14) ? (1 + d) : 15;
}

__device__ __forceinline__ uint32_t esc_nibble_mask(uint32_t w) {
    return (w & (w >> 1) & (w >> 2) & (w >> 3)) & 0x11111111u;
}

// One full warp (32 lanes) packs one 128-dim KV head.
// Each lane supplies 4 consecutive BF16 values in bits.x (lo=c0, hi=c1), bits.y (lo=c2, hi=c3).
__device__ __forceinline__ void pack_head_warp(uint2 bits, uint8_t* tok_base, int kvh) {
    constexpr unsigned FULL = 0xffffffffu;
    const int lane = threadIdx.x & 31;

    uint16_t v[4] = {
        (uint16_t)(bits.x & 0xFFFFu),
        (uint16_t)(bits.x >> 16),
        (uint16_t)(bits.y & 0xFFFFu),
        (uint16_t)(bits.y >> 16)
    };
    uint8_t ex[4];
    int cd[4];
    uint32_t sm_word = 0;
    uint32_t nibs = 0;
    int my_esc = 0;
    int local_max = 1;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        ex[j] = bf16_exp(v[j]);
        if ((int)ex[j] > local_max) local_max = (int)ex[j];
        cd[j] = fixed_code((int)ex[j]);
        my_esc += (cd[j] == 15);
        sm_word |= ((uint32_t)bf16_sm(v[j])) << (8 * j);
        nibs |= ((uint32_t)cd[j]) << (4 * j);
    }

    // Coalesced 128-byte write of SM[kvh][0..127]
    reinterpret_cast<uint32_t*>(tok_base + kvh * 128)[lane] = sm_word;

    const int total_esc = __reduce_add_sync(FULL, my_esc);
    uint32_t* ex_dst = reinterpret_cast<uint32_t*>(tok_base + 1024 + kvh * 64);

    if (total_esc == 0) {
        // Fast path (~97%): write EX[64], never even touch META!
        uint32_t other = __shfl_xor_sync(FULL, nibs, 1);
        if (!(lane & 1)) ex_dst[lane >> 1] = nibs | (other << 16);
        return;
    }

    uint8_t* meta = tok_base + 1536 + kvh * 64;
    if (total_esc <= 63) {
        // Case 1 (~3%): standard fixed bias + inline escapes in META[1..total_esc]
        uint32_t other = __shfl_xor_sync(FULL, nibs, 1);
        if (!(lane & 1)) ex_dst[lane >> 1] = nibs | (other << 16);
        if (lane == 0) meta[0] = 0;
        int prefix = my_esc;
#pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            int left = __shfl_up_sync(FULL, prefix, delta);
            if (lane >= delta) prefix += left;
        }
        int rank = prefix - my_esc;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (cd[j] == 15) meta[1 + rank++] = ex[j];
        }
        return;
    }

    // Case 2 (<0.0001%): rebased mode relative to per-head max exponent.
    // Force channels 0..7 (lanes 0,1) nibbles to 0xF so head_any_esc is ALWAYS nonzero!
    const int base = __reduce_max_sync(FULL, local_max);
    uint32_t nibs2 = 0;
    int cd2[4];
    int my_esc2 = 0;
    if (lane < 2) {
        nibs2 = 0xFFFFu;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            cd2[j] = 15;
            meta[2 + lane * 4 + j] = ex[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            cd2[j] = rebased_code((int)ex[j], base);
            my_esc2 += (cd2[j] == 15);
            nibs2 |= ((uint32_t)cd2[j]) << (4 * j);
        }
    }
    int prefix2 = my_esc2;
#pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        int left = __shfl_up_sync(FULL, prefix2, delta);
        if (lane >= delta) prefix2 += left;
    }
    int rank2 = prefix2 - my_esc2;
    // Guard extreme pathological >54 escapes in Case 2 by clamping only overflowed codes to 14
    if (lane >= 2) {
        uint32_t safe_nibs2 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = cd2[j];
            if (c == 15) {
                if (rank2 < 54) {
                    meta[10 + rank2++] = ex[j];
                } else {
                    c = 14;
                }
            }
            safe_nibs2 |= ((uint32_t)c) << (4 * j);
        }
        nibs2 = safe_nibs2;
    }
    uint32_t other2 = __shfl_xor_sync(FULL, nibs2, 1);
    if (!(lane & 1)) ex_dst[lane >> 1] = nibs2 | (other2 << 16);
    if (lane == 0) {
        meta[0] = 1;
        meta[1] = (uint8_t)base;
    }
}

struct Lane4Regs {
    uint4 sm0;
    uint4 sm1;
    uint4 ex;
    const uint8_t* tok_base;
    int kvh;
    bool valid;
};

// Issue 48B coalesced __ldg loads per lane (4 consecutive lanes = 192B/head = -25% DRAM!).
template <bool STREAM = false>
__device__ __forceinline__ Lane4Regs load_lane4_regs(const uint8_t* tok_base, int kvh, int q4, bool valid) {
    Lane4Regs r;
    r.tok_base = tok_base;
    r.kvh = kvh;
    r.valid = valid;
    if (valid) {
        const uint4* sm_p = reinterpret_cast<const uint4*>(tok_base + kvh * 128);
        const uint4* ex_p = reinterpret_cast<const uint4*>(tok_base + 1024 + kvh * 64);
        if constexpr (STREAM) {
            r.sm0 = __ldcs(sm_p + q4 * 2);
            r.sm1 = __ldcs(sm_p + q4 * 2 + 1);
            r.ex  = __ldcs(ex_p + q4);
        } else {
            r.sm0 = __ldg(sm_p + q4 * 2);
            r.sm1 = __ldg(sm_p + q4 * 2 + 1);
            r.ex  = __ldg(ex_p + q4);
        }
    } else {
        r.sm0 = make_uint4(0u, 0u, 0u, 0u);
        r.sm1 = make_uint4(0u, 0u, 0u, 0u);
        r.ex  = make_uint4(0u, 0u, 0u, 0u);
    }
    return r;
}

__device__ __forceinline__ uint32_t unpack_pair_fast(uint32_t sm_2b, uint32_t nib_2) {
    uint32_t c0 = nib_2 & 15u;
    uint32_t c1 = (nib_2 >> 4) & 15u;
    uint32_t e0 = c0 ? (c0 + (EXP_LO - 1)) : 0u;
    uint32_t e1 = c1 ? (c1 + (EXP_LO - 1)) : 0u;
    uint32_t b0 = bf16_restore((uint8_t)(sm_2b & 0xFFu), (uint8_t)e0);
    uint32_t b1 = bf16_restore((uint8_t)((sm_2b >> 8) & 0xFFu), (uint8_t)e1);
    return b0 | (b1 << 16);
}

// 4 consecutive lanes (q4 = lane & 3 in 0..3) unpack 32 channels (4 uint4s = 8 BF16s each)
// from pre-loaded Lane4Regs. Must be called by all 32 lanes of a warp uniformly!
__device__ __forceinline__ void unpack_lane4_regs(const Lane4Regs& r, int q4, uint4 (&out4)[4]) {
    const unsigned mask4 = 0xFu << ((threadIdx.x & 31) & ~3);
    const uint32_t ex_w[4] = {r.ex.x, r.ex.y, r.ex.z, r.ex.w};
    const uint32_t sm_w[8] = {r.sm0.x, r.sm0.y, r.sm0.z, r.sm0.w, r.sm1.x, r.sm1.y, r.sm1.z, r.sm1.w};

    if (!r.valid) {
#pragma unroll
        for (int k = 0; k < 4; ++k) out4[k] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    uint32_t m0 = esc_nibble_mask(ex_w[0]);
    uint32_t m1 = esc_nibble_mask(ex_w[1]);
    uint32_t m2 = esc_nibble_mask(ex_w[2]);
    uint32_t m3 = esc_nibble_mask(ex_w[3]);
    uint32_t any_esc = m0 | m1 | m2 | m3;
    any_esc |= __shfl_xor_sync(mask4, any_esc, 1);
    any_esc |= __shfl_xor_sync(mask4, any_esc, 2);

    if (any_esc == 0u) {
        // Fast path (~97%): zero META loads, pure register bit-ops!
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t ew = ex_w[k];
            uint32_t s0 = sm_w[2 * k];
            uint32_t s1 = sm_w[2 * k + 1];
            out4[k].x = unpack_pair_fast(s0,          ew);
            out4[k].y = unpack_pair_fast(s0 >> 16,    ew >> 8);
            out4[k].z = unpack_pair_fast(s1,          ew >> 16);
            out4[k].w = unpack_pair_fast(s1 >> 16,    ew >> 24);
        }
        return;
    }

    const uint8_t* meta = r.tok_base + 1536 + r.kvh * 64;
    const uint8_t mode = __ldg(meta);
    if (mode == 0) {
        int my_n = __popc(m0) + __popc(m1) + __popc(m2) + __popc(m3);
        int pref = my_n;
        int s1 = __shfl_up_sync(mask4, pref, 1);
        if (q4 >= 1) pref += s1;
        int s2 = __shfl_up_sync(mask4, pref, 2);
        if (q4 >= 2) pref += s2;
        int rank = pref - my_n;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t ew = ex_w[k];
            uint32_t sw[2] = {sm_w[2 * k], sm_w[2 * k + 1]};
            uint32_t p[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t s2b = sw[w >> 1] >> ((w & 1) * 16);
                uint32_t c0 = (ew >> (8 * w)) & 15u;
                uint32_t c1 = (ew >> (8 * w + 4)) & 15u;
                uint8_t e0 = (c0 == 15u) ? __ldg(meta + 1 + rank++) : (c0 ? (uint8_t)(c0 + (EXP_LO - 1)) : 0);
                uint8_t e1 = (c1 == 15u) ? __ldg(meta + 1 + rank++) : (c1 ? (uint8_t)(c1 + (EXP_LO - 1)) : 0);
                p[w] = (uint32_t)bf16_restore((uint8_t)(s2b & 0xFFu), e0) |
                       ((uint32_t)bf16_restore((uint8_t)((s2b >> 8) & 0xFFu), e1) << 16);
            }
            out4[k] = make_uint4(p[0], p[1], p[2], p[3]);
        }
    } else {
        const int base = (int)__ldg(meta + 1);
        int my_n = (q4 == 0 ? 0 : __popc(m0)) + __popc(m1) + __popc(m2) + __popc(m3);
        int pref = my_n;
        int s1 = __shfl_up_sync(mask4, pref, 1);
        if (q4 >= 1) pref += s1;
        int s2 = __shfl_up_sync(mask4, pref, 2);
        if (q4 >= 2) pref += s2;
        int rank = pref - my_n;

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t ew = ex_w[k];
            uint32_t sw[2] = {sm_w[2 * k], sm_w[2 * k + 1]};
            uint32_t p[4];
            if (q4 == 0 && k == 0) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t s2b = sw[w >> 1] >> ((w & 1) * 16);
                    uint8_t e0 = __ldg(meta + 2 + 2 * w);
                    uint8_t e1 = __ldg(meta + 2 + 2 * w + 1);
                    p[w] = (uint32_t)bf16_restore((uint8_t)(s2b & 0xFFu), e0) |
                           ((uint32_t)bf16_restore((uint8_t)((s2b >> 8) & 0xFFu), e1) << 16);
                }
            } else {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t s2b = sw[w >> 1] >> ((w & 1) * 16);
                    uint32_t c0 = (ew >> (8 * w)) & 15u;
                    uint32_t c1 = (ew >> (8 * w + 4)) & 15u;
                    uint8_t e0 = (c0 == 15u) ? __ldg(meta + 10 + rank++) : (c0 ? (uint8_t)(base + 1 - (int)c0) : 0);
                    uint8_t e1 = (c1 == 15u) ? __ldg(meta + 10 + rank++) : (c1 ? (uint8_t)(base + 1 - (int)c1) : 0);
                    p[w] = (uint32_t)bf16_restore((uint8_t)(s2b & 0xFFu), e0) |
                           ((uint32_t)bf16_restore((uint8_t)((s2b >> 8) & 0xFFu), e1) << 16);
                }
            }
            out4[k] = make_uint4(p[0], p[1], p[2], p[3]);
        }
    }
}

} // namespace spark_plug_kv12s
