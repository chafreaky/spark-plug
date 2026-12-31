#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "kv12s.cuh"

namespace {

constexpr int HKV  = 8;
constexpr int GQA  = 3;
constexpr int HQ   = 24;
constexpr int D    = 128;
constexpr int DREL = 16;
constexpr int EXT  = 1024;
constexpr int BLK  = 16;
constexpr int MAX_SPLITS = 12;
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2   = 0.69314718055994530942f;

// Pass-by-value GPU tree metadata (M <= 16), uploaded once per step before CUDA graph replay!
struct SparkTreeMeta16 {
    int32_t is_tree;          // 0 = linear, 1 = tree
    int32_t skip_state_write; // 0 = update conv state linearly, 1 = read-only conv state (verify mode)
    int32_t M;
    int32_t _pad;
    int8_t  depth[16];        // depth[0] = 0, depth[m] = depth[parent[m]] + 1
    uint16_t anc_mask[16];    // bit k set iff k is ancestor of m (including m)
    int8_t  conv_lags[16][3]; // lag1, lag2, lag3: >=0 -> node idx, -1 -> st[3], -2 -> st[2], -3 -> st[1]
};

struct SparkPath16 {
    int32_t path[16];
    int32_t len;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp_async_16z(void* dst, const void* src, bool ok) {
    uint32_t a = smem_u32(dst);
    if (ok) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(src) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(a), "l"(src) : "memory");
    }
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t (&r)[2]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float eff_scale_fn(float base_scale, int swa_window, int cur_seq_len, int n_floor, float alpha) {
    if (swa_window == 0 && n_floor > 0 && cur_seq_len > n_floor) {
        return base_scale * (1.0f + alpha * logf((float)cur_seq_len / (float)n_floor));
    }
    return base_scale;
}

__global__ void k_set_tree_meta16(SparkTreeMeta16* dst, SparkTreeMeta16 val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

struct SparkBatchTreeMeta16 {
    SparkTreeMeta16 m[16];
    int32_t n;
};

__global__ void k_set_batch_tree_meta16(SparkTreeMeta16* dst, SparkBatchTreeMeta16 val) {
    int i = threadIdx.x;
    if (blockIdx.x == 0 && i < val.n && i < 16) dst[i] = val.m[i];
}

__global__ void k_transpose_rel_proj_16x1024(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < DREL * EXT) {
        int c = idx / EXT;
        int d = idx % EXT;
        dst[d * DREL + c] = src[c * EXT + d];
    }
}

// =========================================================================
// Tree-Aware & Linear Spark-only sm_121a 8-warp Transposed K@Q^T Attention
// =========================================================================
template <int MAX_M, bool KV12S = false>
__global__ void __launch_bounds__(256, 2)
spark_paged_gqa3_attn_d128_kernel(
    const __nv_bfloat16* __restrict__ q,          // [M, 24, 128]
    const __nv_bfloat16* __restrict__ k_cache,    // [num_blocks, 16, 8, 128]
    const __nv_bfloat16* __restrict__ v_cache,    // [num_blocks, 16, 8, 128]
    const int32_t* __restrict__ block_tables,     // [max_seqs, max_blocks_per_seq]
    const int32_t* __restrict__ kv_lens,          // [1]
    const int32_t* __restrict__ slot_ids,         // [1]
    const __nv_bfloat16* __restrict__ r,          // [M, 24, 16]
    const __nv_bfloat16* __restrict__ rel_proj_T, // [1024, 16]
    const float* __restrict__ sink_logits,        // [M, 24] or nullptr
    const __nv_bfloat16* __restrict__ gate,       // [M, 24, 128] or nullptr
    const SparkTreeMeta16* __restrict__ tree_meta,// GPU tree metadata
    __nv_bfloat16* __restrict__ out,              // [M, 24, 128]
    float* __restrict__ splitk_o,                 // [M * 24 * num_splits, 128]
    float* __restrict__ splitk_m,                 // [M * 24 * num_splits]
    float* __restrict__ splitk_l,                 // [M * 24 * num_splits]
    int M_in, int max_blocks_per_seq, int swa_window,
    int log_n_floor, float log_alpha, float base_scale,
    int num_splits,
    const int32_t* __restrict__ seq_starts = nullptr,
    float vskip_tau = 0.0f
) {
    constexpr int NT  = 256;
    constexpr int KT  = 32;
    constexpr int KM  = KT / 16; // 2
    constexpr int NRP = MAX_M * GQA; // 24 or 48
    constexpr int NTN = NRP / 8;     // 3 or 6
    constexpr int NE  = KT + MAX_M;  // 40 or 48

    const int kvh = blockIdx.x;
    const int sp  = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4  = lane & 3;

    const bool wide_tile = (seq_starts == nullptr && M_in > MAX_M);
    const int seq_i = (seq_starts != nullptr) ? (int)blockIdx.z : 0;
    const int q_beg = (seq_starts != nullptr) ? seq_starts[seq_i] : (wide_tile ? (int)blockIdx.z * MAX_M : 0);
    const int M = (seq_starts != nullptr) ? (seq_starts[seq_i + 1] - q_beg)
                                          : (wide_tile ? min(MAX_M, M_in - q_beg) : M_in);
    if (M <= 0 || M > MAX_M) return;
    if (q_beg > 0) {
        q += (size_t)q_beg * HQ * D;
        if (r != nullptr) r += (size_t)q_beg * HQ * DREL;
        if (sink_logits != nullptr) sink_logits += (size_t)q_beg * HQ;
        if (gate != nullptr) gate += (size_t)q_beg * HQ * D;
        out += (size_t)q_beg * HQ * D;
        if (splitk_o != nullptr) splitk_o += (size_t)q_beg * HQ * num_splits * D;
        if (splitk_m != nullptr) splitk_m += (size_t)q_beg * HQ * num_splits;
        if (splitk_l != nullptr) splitk_l += (size_t)q_beg * HQ * num_splits;
    }
    const int slot = slot_ids[seq_i];
    const int kv_len = kv_lens[seq_i];
    if (slot < 0 || kv_len <= 0) return;

    const int start_pos = wide_tile ? ((kv_len >= M_in) ? (kv_len - M_in + q_beg) : q_beg) : ((kv_len >= M) ? (kv_len - M) : 0);
    const int ROWS = M * GQA;
    const SparkTreeMeta16* tm = (tree_meta != nullptr) ? &tree_meta[(seq_starts != nullptr) ? seq_i : 0] : nullptr;
    const int is_tree = (tm != nullptr) ? tm->is_tree : 0;

    const int p_end_max = start_pos + M;
    const int min_seq_len = start_pos + 1;
    const int p_beg_min = (swa_window > 0 && min_seq_len > swa_window) ? (min_seq_len - swa_window) : 0;
    const int span = p_end_max - p_beg_min;
    const int total_tiles = (span + KT - 1) / KT;

    const int32_t* bt = block_tables + (size_t)slot * max_blocks_per_seq;

    extern __shared__ char smem_raw[];
    __nv_bfloat16* s_KV  = (__nv_bfloat16*)smem_raw;
    __nv_bfloat16* s_Q   = s_KV + 2 * 2 * KT * D;
    __nv_bfloat16* s_P   = s_Q  + NRP * D;
    __nv_bfloat16* s_RP  = s_P  + NRP * KT;
    float* s_R           = (float*)(s_RP + 2 * NE * DREL);
    float2* s_itm        = (float2*)(s_R + NRP * DREL);
    float* s_rbc         = (float*)(s_itm + KM * NRP);
    float* s_qsc         = s_rbc + NRP;

    auto off128 = [](int row, int ch8) -> int { return row * D + ((ch8 ^ (row & 7)) * 8); };
    auto kv_off = [](int st, int kv, int key, int ch8) -> int {
        return (((st * 2 + kv) * KT + key) * D) + ((ch8 ^ (key & 7)) * 8);
    };
    auto p_off = [](int row, int ch8) -> int { return row * KT + ((ch8 ^ (row & 3)) * 8); };

    if (sp >= total_tiles) {
        if (num_splits > 1) {
            if (warp == 0 && gid == 0) {
                #pragma unroll
                for (int nn = 0; nn < NTN; ++nn) {
                    int r0 = nn * 8 + 2 * t4;
                    if (r0 < ROWS) {
                        int m = r0 / GQA;
                        int qh = kvh * GQA + (r0 % GQA);
                        size_t sidx = (((size_t)m * HQ + qh) * num_splits) + sp;
                        splitk_m[sidx] = -1e30f;
                        splitk_l[sidx] = 0.0f;
                    }
                    if (r0 + 1 < ROWS) {
                        int m = (r0 + 1) / GQA;
                        int qh = kvh * GQA + ((r0 + 1) % GQA);
                        size_t sidx = (((size_t)m * HQ + qh) * num_splits) + sp;
                        splitk_m[sidx] = -1e30f;
                        splitk_l[sidx] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    // Load tiny tree depth & anc_mask into shared registers/smem
    __shared__ int8_t s_depth[16];
    __shared__ uint16_t s_anc[16];
    if (tid < 16) {
        if (is_tree) {
            s_depth[tid] = tm->depth[tid];
            s_anc[tid]   = tm->anc_mask[tid];
        } else {
            s_depth[tid] = (int8_t)tid;
            s_anc[tid]   = (uint16_t)((1u << (tid + 1)) - 1u);
        }
    }

    for (int i = tid; i < NRP * (D / 8); i += NT) {
        int row = i / (D / 8);
        int ch8 = i % (D / 8);
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row < ROWS) {
            int m = row / GQA;
            int qh = kvh * GQA + (row % GQA);
            val = __ldg((const uint4*)(q + ((size_t)m * HQ + qh) * D + ch8 * 8));
        }
        *(uint4*)(s_Q + off128(row, ch8)) = val;
    }
    for (int i = tid; i < NRP * DREL; i += NT) {
        int row = i / DREL;
        int c = i % DREL;
        float rv = 0.0f;
        if (row < ROWS && r != nullptr) {
            int m = row / GQA;
            int qh = kvh * GQA + (row % GQA);
            rv = __bfloat162float(__ldg(r + ((size_t)m * HQ + qh) * DREL + c));
        }
        s_R[row * DREL + c] = rv;
    }
    __syncthreads();

    if (tid < NRP) {
        if (tid < ROWS) {
            int m = tid / GQA;
            int cur_len = start_pos + (int)s_depth[m] + 1;
            s_qsc[tid] = eff_scale_fn(base_scale, swa_window, cur_len, log_n_floor, log_alpha) * kLog2E;
            // Exact Inkling-2-Mini semantics: rel_bias = 0.0f for dist >= EXT (1024),
            // matching third_party/native attention.cu & inkling_prefill_attn.cuh!
            s_rbc[tid] = 0.0f;
        } else {
            s_qsc[tid] = 0.0f;
            s_rbc[tid] = 0.0f;
        }
    }

    auto issue_tile = [&](int st, int tile_idx) {
        int tile_beg = p_beg_min + tile_idx * KT;
        for (int i = tid; i < 2 * KT * (D / 8); i += NT) {
            int kv  = i / (KT * (D / 8));
            int rem = i - kv * (KT * (D / 8));
            int key = rem / (D / 8);
            int ch8 = rem % (D / 8);
            int pos = tile_beg + key;
            bool ok = (pos >= p_beg_min && pos < p_end_max);
            int bi = ok ? __ldg(&bt[pos >> 4]) : -1;
            ok = ok && (bi >= 0);
            const __nv_bfloat16* base_ptr = kv ? v_cache : k_cache;
            size_t off = ok ? ((((size_t)bi * BLK + (pos & 15)) * HKV + kvh) * D + ch8 * 8) : 0;
            cp_async_16z(s_KV + kv_off(st, kv, key, ch8), base_ptr + off, ok);
        }
        int d_base = start_pos - (tile_beg + KT - 1);
        if (rel_proj_T != nullptr && r != nullptr && d_base < EXT) {
            int ne_cur = KT + M - 1;
            for (int i = tid; i < ne_cur * 2; i += NT) {
                int e = i >> 1;
                int h = i & 1;
                int d = d_base + e;
                bool ok = (d >= 0 && d < EXT);
                int dc = (d < 0) ? 0 : ((d >= EXT) ? (EXT - 1) : d);
                cp_async_16z(s_RP + ((st * NE + e) * DREL + h * 8), rel_proj_T + (size_t)dc * DREL + h * 8, ok);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto issue_tile_kv12s = [&](int st_rp, int tile_idx) -> spark_plug_kv12s::Lane4Regs {
        int tile_beg = p_beg_min + tile_idx * KT;
        int head_idx = tid >> 2; // 0..63
        int q4 = tid & 3;        // 0..3
        int kv = head_idx >> 5;  // 0=K, 1=V
        int key = head_idx & 31; // 0..31
        int pos = tile_beg + key;
        bool ok = (pos >= p_beg_min && pos < p_end_max);
        int bi = ok ? __ldg(&bt[pos >> 4]) : -1;
        ok = ok && (bi >= 0);
        const uint8_t* cache_u8 = (const uint8_t*)(kv ? v_cache : k_cache);
        const uint8_t* tok_base = ok ? (cache_u8 + ((size_t)bi * BLK + (pos & 15)) * 2048) : nullptr;
        auto regs = spark_plug_kv12s::load_lane4_regs<true>(tok_base, kvh, q4, ok);
        int d_base = start_pos - (tile_beg + KT - 1);
        if (rel_proj_T != nullptr && r != nullptr && d_base < EXT) {
            int ne_cur = KT + M - 1;
            for (int i = tid; i < ne_cur * 2; i += NT) {
                int e = i >> 1;
                int h = i & 1;
                int d = d_base + e;
                bool rok = (d >= 0 && d < EXT);
                int dc = (d < 0) ? 0 : ((d >= EXT) ? (EXT - 1) : d);
                cp_async_16z(s_RP + ((st_rp * NE + e) * DREL + h * 8), rel_proj_T + (size_t)dc * DREL + h * 8, rok);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }
        return regs;
    };

    auto unpack_tile_kv12s = [&](int st_kv, const spark_plug_kv12s::Lane4Regs& regs) {
        int head_idx = tid >> 2;
        int q4 = tid & 3;
        int kv = head_idx >> 5;
        int key = head_idx & 31;
        uint4 out4[4];
        spark_plug_kv12s::unpack_lane4_regs(regs, q4, out4);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            *(uint4*)(s_KV + kv_off(st_kv, kv, key, q4 * 4 + c)) = out4[c];
        }
    };

    float oacc[NTN][4];
    float mrow[NTN][2];
    float lrow[NTN][2];
    #pragma unroll
    for (int n = 0; n < NTN; ++n) {
        oacc[n][0] = oacc[n][1] = oacc[n][2] = oacc[n][3] = 0.0f;
        mrow[n][0] = mrow[n][1] = -1e30f;
        lrow[n][0] = lrow[n][1] = 0.0f;
    }

    auto score_qk_tile = [&](int cur_st, int tile_beg, bool write_p) {
        const int d_base = start_pos - (tile_beg + KT - 1);
        const bool all_clamped = (d_base >= EXT);
        const int ne_cur = KT + M - 1;
        constexpr int TOTAL_ITEMS = KM * NTN;
        constexpr int ITEMS_PER_WARP = (TOTAL_ITEMS + 7) / 8;

        #pragma unroll
        for (int it = 0; it < ITEMS_PER_WARP; ++it) {
            int item = warp + it * 8;
            if (item < TOTAL_ITEMS) {
                int km = item % KM;
                int nn = item / KM;

                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int ks = 0; ks < D / 16; ++ks) {
                    uint32_t af[4], bf[2];
                    int q_sub = lane >> 3;
                    int k_key = km * 16 + (q_sub & 1) * 8 + (lane & 7);
                    ldsm_x4(smem_u32(s_KV + kv_off(cur_st, 0, k_key, ks * 2 + (q_sub >> 1))), af);
                    int q_row = nn * 8 + (lane & 7);
                    ldsm_x2(smem_u32(s_Q + off128(q_row, ks * 2 + ((lane >> 3) & 1))), bf);
                    mma_bf16(acc, af, bf);
                }

                int r0 = nn * 8 + 2 * t4;
                float sv[4];
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    int key = km * 16 + gid + (v >> 1) * 8;
                    int row = r0 + (v & 1);
                    int m = row / GQA;
                    int pos = tile_beg + key;
                    bool ok = false;
                    int dist = 0;
                    if (row < ROWS && pos < p_end_max) {
                        int depth_m = (int)s_depth[m];
                        int cur_len = start_pos + depth_m + 1;
                        int p_beg_m = (swa_window > 0 && cur_len > swa_window) ? (cur_len - swa_window) : 0;
                        if (pos < start_pos) {
                            ok = (pos >= p_beg_m);
                            dist = (start_pos + depth_m) - pos;
                        } else {
                            int k_node = pos - start_pos;
                            ok = (k_node < M) && (((s_anc[m] >> k_node) & 1u) != 0);
                            dist = depth_m - (int)s_depth[k_node];
                        }
                    }
                    if (ok) {
                        float s = acc[v] * s_qsc[row];
                        if (rel_proj_T != nullptr && r != nullptr) {
                            if (all_clamped || dist >= EXT) {
                                s += s_rbc[row];
                            } else {
                                int e = dist - d_base;
                                const float* rl = s_R + row * DREL;
                                const __nv_bfloat16* rp = (e >= 0 && e < ne_cur)
                                    ? (s_RP + (cur_st * NE + e) * DREL)
                                    : (rel_proj_T + (size_t)dist * DREL);
                                float rb = 0.0f;
                                #pragma unroll
                                for (int c = 0; c < DREL; c += 2) {
                                    float2 fp = __bfloat1622float2(*(const __nv_bfloat162*)(rp + c));
                                    rb = fmaf(rl[c], fp.x, fmaf(rl[c + 1], fp.y, rb));
                                }
                                s = fmaf(rb, kLog2E, s);
                            }
                        }
                        sv[v] = s;
                    } else {
                        sv[v] = -1e30f;
                    }
                }

                float mx0 = fmaxf(sv[0], sv[2]);
                float mx1 = fmaxf(sv[1], sv[3]);
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 4));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 8));
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 16));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 4));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 8));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 16));

                float p0 = (sv[0] > -1e29f) ? fast_exp2(sv[0] - mx0) : 0.0f;
                float p1 = (sv[1] > -1e29f) ? fast_exp2(sv[1] - mx1) : 0.0f;
                float p2 = (sv[2] > -1e29f) ? fast_exp2(sv[2] - mx0) : 0.0f;
                float p3 = (sv[3] > -1e29f) ? fast_exp2(sv[3] - mx1) : 0.0f;

                if (write_p) {
                    int k0 = km * 16 + gid;
                    int k1 = k0 + 8;
                    s_P[p_off(r0,     k0 >> 3) + (k0 & 7)] = __float2bfloat16(p0);
                    s_P[p_off(r0 + 1, k0 >> 3) + (k0 & 7)] = __float2bfloat16(p1);
                    s_P[p_off(r0,     k1 >> 3) + (k1 & 7)] = __float2bfloat16(p2);
                    s_P[p_off(r0 + 1, k1 >> 3) + (k1 & 7)] = __float2bfloat16(p3);
                }

                float sum0 = p0 + p2;
                float sum1 = p1 + p3;
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 4);
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 8);
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, 16);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 4);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 8);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, 16);

                if (gid == 0) {
                    s_itm[km * NRP + r0]     = make_float2(mx0, sum0);
                    s_itm[km * NRP + r0 + 1] = make_float2(mx1, sum1);
                }
            }
        }
    };

    auto accum_pv_tile = [&](int cur_st) {
        #pragma unroll
        for (int km = 0; km < KM; ++km) {
            uint32_t vf[4];
            int q_sub = lane >> 3;
            int v_key = km * 16 + (q_sub >> 1) * 8 + (lane & 7);
            int v_ch8 = warp * 2 + (q_sub & 1);
            ldsm_x4_t(smem_u32(s_KV + kv_off(cur_st, 1, v_key, v_ch8)), vf);

            #pragma unroll
            for (int nn = 0; nn < NTN; ++nn) {
                int r0 = nn * 8 + 2 * t4;
                float2 it0 = s_itm[km * NRP + r0];
                float2 it1 = s_itm[km * NRP + r0 + 1];

                float new_m0 = fmaxf(mrow[nn][0], it0.x);
                float new_m1 = fmaxf(mrow[nn][1], it1.x);
                float f_old0 = (lrow[nn][0] > 0.f) ? fast_exp2(mrow[nn][0] - new_m0) : 0.0f;
                float f_old1 = (lrow[nn][1] > 0.f) ? fast_exp2(mrow[nn][1] - new_m1) : 0.0f;
                float f_new0 = (it0.y > 0.f) ? fast_exp2(it0.x - new_m0) : 0.0f;
                float f_new1 = (it1.y > 0.f) ? fast_exp2(it1.x - new_m1) : 0.0f;

                uint32_t pf[2];
                int p_row = nn * 8 + (lane & 7);
                int p_ch8 = km * 2 + ((lane >> 3) & 1);
                ldsm_x2(smem_u32(s_P + p_off(p_row, p_ch8)), pf);

                float pv[4] = {0.f, 0.f, 0.f, 0.f};
                mma_bf16(pv, vf, pf);

                oacc[nn][0] = fmaf(oacc[nn][0], f_old0, pv[0] * f_new0);
                oacc[nn][1] = fmaf(oacc[nn][1], f_old1, pv[1] * f_new1);
                oacc[nn][2] = fmaf(oacc[nn][2], f_old0, pv[2] * f_new0);
                oacc[nn][3] = fmaf(oacc[nn][3], f_old1, pv[3] * f_new1);

                lrow[nn][0] = fmaf(lrow[nn][0], f_old0, it0.y * f_new0);
                lrow[nn][1] = fmaf(lrow[nn][1], f_old1, it1.y * f_new1);
                mrow[nn][0] = new_m0;
                mrow[nn][1] = new_m1;
            }
        }
    };

    if (vskip_tau > 0.0f && total_tiles >= 6) {
        {
            // Provably-Exact Sink+Recent-First V-Tile Skipping (0-ULP BF16 exact, total omitted mass <= vskip_tau)
            // Works for BOTH KV12S and BF16 global attention!
            __shared__ float s_m_seed[NRP];
            __shared__ float s_l_seed[NRP];
            __shared__ float s_lse_lb[NRP];
            __shared__ float s_budget[NRP];
            __shared__ int   s_need_v;

            auto issue_k_only = [&](int st_rp, int tile_idx) -> spark_plug_kv12s::Lane4Regs {
                int tile_beg = p_beg_min + tile_idx * KT;
                spark_plug_kv12s::Lane4Regs regs{};
                if constexpr (KV12S) {
                    if (tid < 128) {
                        int key = tid >> 2;
                        int q4  = tid & 3;
                        int pos = tile_beg + key;
                        bool ok = (pos >= p_beg_min && pos < p_end_max);
                        int bi = ok ? __ldg(&bt[pos >> 4]) : -1;
                        ok = ok && (bi >= 0);
                        const uint8_t* tok_base = ok ? (((const uint8_t*)k_cache) + ((size_t)bi * BLK + (pos & 15)) * 2048) : nullptr;
                        regs = spark_plug_kv12s::load_lane4_regs<true>(tok_base, kvh, q4, ok);
                    }
                } else {
                    for (int i = tid; i < KT * (D / 8); i += NT) {
                        int key = i / (D / 8);
                        int ch8 = i % (D / 8);
                        int pos = tile_beg + key;
                        bool ok = (pos >= p_beg_min && pos < p_end_max);
                        int bi = ok ? __ldg(&bt[pos >> 4]) : -1;
                        ok = ok && (bi >= 0);
                        size_t off = ok ? ((((size_t)bi * BLK + (pos & 15)) * HKV + kvh) * D + ch8 * 8) : 0;
                        cp_async_16z(s_KV + kv_off(st_rp, 0, key, ch8), k_cache + off, ok);
                    }
                }
                int d_base = start_pos - (tile_beg + KT - 1);
                if (rel_proj_T != nullptr && r != nullptr && d_base < EXT) {
                    int ne_cur = KT + M - 1;
                    for (int i = tid; i < ne_cur * 2; i += NT) {
                        int e = i >> 1;
                        int h = i & 1;
                        int d = d_base + e;
                        bool rok = (d >= 0 && d < EXT);
                        int dc = (d < 0) ? 0 : ((d >= EXT) ? (EXT - 1) : d);
                        cp_async_16z(s_RP + ((st_rp * NE + e) * DREL + h * 8), rel_proj_T + (size_t)dc * DREL + h * 8, rok);
                    }
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
                return regs;
            };

            auto unpack_k_only = [&](int st_kv, const spark_plug_kv12s::Lane4Regs& regs) {
                if constexpr (KV12S) {
                    if (tid < 128) {
                        int key = tid >> 2;
                        int q4  = tid & 3;
                        uint4 out4[4];
                        spark_plug_kv12s::unpack_lane4_regs(regs, q4, out4);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            *(uint4*)(s_KV + kv_off(st_kv, 0, key, q4 * 4 + c)) = out4[c];
                        }
                    }
                }
            };

            // Seed lower-bound (m_seed, l_seed) from learned sink_logits + tile 0 (sink) + last tile (recent)
            if (tid < NRP) {
                if (tid < ROWS && sink_logits != nullptr) {
                    int m = tid / GQA;
                    int qh = kvh * GQA + (tid % GQA);
                    s_m_seed[tid] = sink_logits[m * HQ + qh] * kLog2E;
                    s_l_seed[tid] = 1.0f;
                } else {
                    s_m_seed[tid] = -1e30f;
                    s_l_seed[tid] = 0.0f;
                }
                s_budget[tid] = vskip_tau / (float)num_splits;
            }
            __syncthreads();

            for (int si = 0; si < 2; ++si) {
                int seed_t = (si == 0) ? 0 : (total_tiles - 1);
                auto sk = issue_k_only(0, seed_t);
                unpack_k_only(0, sk);
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();
                score_qk_tile(0, p_beg_min + seed_t * KT, false);
                __syncthreads();
                if (tid < ROWS) {
                    float ms = s_m_seed[tid], ls = s_l_seed[tid];
                    #pragma unroll
                    for (int km = 0; km < KM; ++km) {
                        float2 c = s_itm[km * NRP + tid];
                        if (c.y > 0.0f) {
                            float nm = fmaxf(ms, c.x);
                            float fo = (ls > 0.0f) ? fast_exp2(ms - nm) : 0.0f;
                            float fn = fast_exp2(c.x - nm);
                            ls = fmaf(ls, fo, c.y * fn);
                            ms = nm;
                        }
                    }
                    s_m_seed[tid] = ms;
                    s_l_seed[tid] = ls;
                }
                __syncthreads();
            }
            if (tid < ROWS) {
                s_lse_lb[tid] = (s_l_seed[tid] > 0.0f) ? (s_m_seed[tid] + log2f(s_l_seed[tid])) : -1e30f;
            }
            __syncthreads();

            // Reverse-order K-only pipelined loop with exact V-tile skip!
            if (sp < total_tiles) {
                int last_t = sp + ((total_tiles - 1 - sp) / num_splits) * num_splits;
                auto init_k = issue_k_only(0, last_t);
                unpack_k_only(0, init_k);
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                __syncthreads();

                int st = 0;
                for (int t_idx = last_t; t_idx >= 0; t_idx -= num_splits) {
                    int next_idx = t_idx - num_splits;
                    int next_st = st ^ 1;
                    spark_plug_kv12s::Lane4Regs next_k{};
                    if (next_idx >= 0) {
                        next_k = issue_k_only(next_st, next_idx);
                    }
                    const int tile_beg = p_beg_min + t_idx * KT;
                    score_qk_tile(st, tile_beg, true);
                    if (tid == 0) s_need_v = 0;
                    __syncthreads();

                    float my_mass = 0.0f;
                    if (tid < ROWS) {
                        float2 c0 = s_itm[0 * NRP + tid];
                        float2 c1 = s_itm[1 * NRP + tid];
                        float lse_lb = s_lse_lb[tid];
                        float m0 = (c0.y > 0.0f) ? (c0.y * fast_exp2(c0.x - lse_lb)) : 0.0f;
                        float m1 = (c1.y > 0.0f) ? (c1.y * fast_exp2(c1.x - lse_lb)) : 0.0f;
                        my_mass = m0 + m1;
                        if (!(my_mass <= s_budget[tid])) {
                            atomicOr(&s_need_v, 1);
                        }
                    }
                    __syncthreads();

                    if (s_need_v == 0) {
                        if (tid < ROWS) s_budget[tid] -= my_mass;
                    } else {
                        // Load V ONLY for tiles that need it!
                        if constexpr (KV12S) {
                            if (tid >= 128) {
                                int key = (tid - 128) >> 2;
                                int q4  = tid & 3;
                                int pos = tile_beg + key;
                                bool ok = (pos >= p_beg_min && pos < p_end_max);
                                int bi = ok ? __ldg(&bt[pos >> 4]) : -1;
                                ok = ok && (bi >= 0);
                                const uint8_t* tok_base = ok ? (((const uint8_t*)v_cache) + ((size_t)bi * BLK + (pos & 15)) * 2048) : nullptr;
                                auto v_regs = spark_plug_kv12s::load_lane4_regs<true>(tok_base, kvh, q4, ok);
                                uint4 out4[4];
                                spark_plug_kv12s::unpack_lane4_regs(v_regs, q4, out4);
                                #pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    *(uint4*)(s_KV + kv_off(st, 1, key, q4 * 4 + c)) = out4[c];
                                }
                            }
                        } else {
                            for (int i = tid; i < KT * (D / 8); i += NT) {
                                int key = i / (D / 8);
                                int ch8 = i % (D / 8);
                                int pos = tile_beg + key;
                                bool ok = (pos >= p_beg_min && pos < p_end_max);
                                int bi = ok ? __ldg(&bt[pos >> 4]) : -1;
                                ok = ok && (bi >= 0);
                                size_t off = ok ? ((((size_t)bi * BLK + (pos & 15)) * HKV + kvh) * D + ch8 * 8) : 0;
                                cp_async_16z(s_KV + kv_off(st, 1, key, ch8), v_cache + off, ok);
                            }
                            asm volatile("cp.async.commit_group;\n" ::: "memory");
                            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                        }
                        __syncthreads();
                        accum_pv_tile(st);
                        // Monotonically tighten lse_lb with disjoint non-seed tile mass
                        if (t_idx != 0 && t_idx != total_tiles - 1 && tid < ROWS) {
                            float ms = s_m_seed[tid], ls = s_l_seed[tid];
                            #pragma unroll
                            for (int km = 0; km < KM; ++km) {
                                float2 c = s_itm[km * NRP + tid];
                                if (c.y > 0.0f) {
                                    float nm = fmaxf(ms, c.x);
                                    float fo = (ls > 0.0f) ? fast_exp2(ms - nm) : 0.0f;
                                    float fn = fast_exp2(c.x - nm);
                                    ls = fmaf(ls, fo, c.y * fn);
                                    ms = nm;
                                }
                            }
                            s_m_seed[tid] = ms;
                            s_l_seed[tid] = ls;
                            if (ls > 0.0f) s_lse_lb[tid] = ms + log2f(ls);
                        }
                    }

                    if (next_idx >= 0) {
                        unpack_k_only(next_st, next_k);
                        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    }
                    __syncthreads();
                    st = next_st;
                }
            }
            goto finish_attention;
        }
    }

    {
        int t_idx = sp;
        if constexpr (KV12S) {
            auto init_regs = issue_tile_kv12s(0, t_idx);
            unpack_tile_kv12s(0, init_regs);
            if (rel_proj_T != nullptr && r != nullptr && (start_pos - (p_beg_min + t_idx * KT + KT - 1)) < EXT) {
                asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            }
            __syncthreads();
        } else {
            issue_tile(0, t_idx);
        }

        int st = 0;
        for (; t_idx < total_tiles; t_idx += num_splits) {
            int next_idx = t_idx + num_splits;
            int next_st = st ^ 1;
            spark_plug_kv12s::Lane4Regs next_regs{};
            if constexpr (KV12S) {
                if (next_idx < total_tiles) {
                    next_regs = issue_tile_kv12s(next_st, next_idx);
                }
            } else {
                if (next_idx < total_tiles) {
                    issue_tile(next_st, next_idx);
                    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                } else {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                __syncthreads();
            }

            score_qk_tile(st, p_beg_min + t_idx * KT, true);
            __syncthreads();
            accum_pv_tile(st);

            if constexpr (KV12S) {
                if (next_idx < total_tiles) {
                    unpack_tile_kv12s(next_st, next_regs);
                    if (rel_proj_T != nullptr && r != nullptr && (start_pos - (p_beg_min + next_idx * KT + KT - 1)) < EXT) {
                        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    }
                }
            }
            __syncthreads();
            st = next_st;
        }
    }

finish_attention:

    if (num_splits > 1) {
        #pragma unroll
        for (int nn = 0; nn < NTN; ++nn) {
            int r0 = nn * 8 + 2 * t4;
            int d0 = warp * 16 + gid;
            int d1 = d0 + 8;
            if (r0 < ROWS) {
                int m = r0 / GQA;
                int qh = kvh * GQA + (r0 % GQA);
                size_t sidx = (((size_t)m * HQ + qh) * num_splits) + sp;
                splitk_o[sidx * D + d0] = oacc[nn][0];
                splitk_o[sidx * D + d1] = oacc[nn][2];
                if (warp == 0 && gid == 0) {
                    splitk_m[sidx] = (lrow[nn][0] > 0.f) ? (mrow[nn][0] * kLn2) : -1e30f;
                    splitk_l[sidx] = lrow[nn][0];
                }
            }
            if (r0 + 1 < ROWS) {
                int m = (r0 + 1) / GQA;
                int qh = kvh * GQA + ((r0 + 1) % GQA);
                size_t sidx = (((size_t)m * HQ + qh) * num_splits) + sp;
                splitk_o[sidx * D + d0] = oacc[nn][1];
                splitk_o[sidx * D + d1] = oacc[nn][3];
                if (warp == 0 && gid == 0) {
                    splitk_m[sidx] = (lrow[nn][1] > 0.f) ? (mrow[nn][1] * kLn2) : -1e30f;
                    splitk_l[sidx] = lrow[nn][1];
                }
            }
        }
    } else {
        #pragma unroll
        for (int nn = 0; nn < NTN; ++nn) {
            int r0 = nn * 8 + 2 * t4;
            int d0 = warp * 16 + gid;
            int d1 = d0 + 8;
            if (r0 < ROWS) {
                int m = r0 / GQA;
                int qh = kvh * GQA + (r0 % GQA);
                size_t oidx = (size_t)m * HQ + qh;
                float m_nat = (lrow[nn][0] > 0.f) ? (mrow[nn][0] * kLn2) : -1e30f;
                float sl = (sink_logits != nullptr) ? sink_logits[oidx] : -1e30f;
                float mx = fmaxf(m_nat, sl);
                float w_o = (lrow[nn][0] > 0.f) ? expf(m_nat - mx) : 0.f;
                float w_s = (sink_logits != nullptr) ? expf(sl - mx) : 0.f;
                float inv = 1.0f / fmaxf(lrow[nn][0] * w_o + w_s, 1e-12f);
                float v0 = oacc[nn][0] * w_o * inv;
                float v1 = oacc[nn][2] * w_o * inv;
                if (gate != nullptr) {
                    v0 *= 1.0f / (1.0f + expf(-__bfloat162float(gate[oidx * D + d0])));
                    v1 *= 1.0f / (1.0f + expf(-__bfloat162float(gate[oidx * D + d1])));
                }
                out[oidx * D + d0] = __float2bfloat16(v0);
                out[oidx * D + d1] = __float2bfloat16(v1);
            }
            if (r0 + 1 < ROWS) {
                int m = (r0 + 1) / GQA;
                int qh = kvh * GQA + ((r0 + 1) % GQA);
                size_t oidx = (size_t)m * HQ + qh;
                float m_nat = (lrow[nn][1] > 0.f) ? (mrow[nn][1] * kLn2) : -1e30f;
                float sl = (sink_logits != nullptr) ? sink_logits[oidx] : -1e30f;
                float mx = fmaxf(m_nat, sl);
                float w_o = (lrow[nn][1] > 0.f) ? expf(m_nat - mx) : 0.f;
                float w_s = (sink_logits != nullptr) ? expf(sl - mx) : 0.f;
                float inv = 1.0f / fmaxf(lrow[nn][1] * w_o + w_s, 1e-12f);
                float v0 = oacc[nn][1] * w_o * inv;
                float v1 = oacc[nn][3] * w_o * inv;
                if (gate != nullptr) {
                    v0 *= 1.0f / (1.0f + expf(-__bfloat162float(gate[oidx * D + d0])));
                    v1 *= 1.0f / (1.0f + expf(-__bfloat162float(gate[oidx * D + d1])));
                }
                out[oidx * D + d0] = __float2bfloat16(v0);
                out[oidx * D + d1] = __float2bfloat16(v1);
            }
        }
    }
}

__global__ void spark_splitk_combine_sink_gate_kernel(
    const float* __restrict__ splitk_o,
    const float* __restrict__ splitk_m,
    const float* __restrict__ splitk_l,
    const float* __restrict__ sink_logits,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int M, int num_splits
) {
    int idx = blockIdx.x;
    int d = threadIdx.x;
    size_t base = (size_t)idx * num_splits;

    float mx = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (splitk_l[base + s] > 0.0f) {
            float ms = splitk_m[base + s];
            if (ms > mx) mx = ms;
        }
    }
    float sl = (sink_logits != nullptr) ? sink_logits[idx] : -1e30f;
    if (sink_logits != nullptr && sl > mx) mx = sl;

    float lsum = (sink_logits != nullptr) ? expf(sl - mx) : 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = splitk_l[base + s];
        if (ls > 0.0f) {
            float w = expf(splitk_m[base + s] - mx);
            lsum += ls * w;
            acc = fmaf(splitk_o[(base + s) * D + d], w, acc);
        }
    }
    float val = acc / fmaxf(lsum, 1e-12f);
    if (gate != nullptr) {
        float g = __bfloat162float(gate[(size_t)idx * D + d]);
        val *= (1.0f / (1.0f + expf(-g)));
    }
    out[(size_t)idx * D + d] = __float2bfloat16(val);
}

// =========================================================================
// Tree-Aware & save_x-Fused ShortConv1D Kernels (M <= 16, k_size == 4)
// =========================================================================
__device__ __forceinline__ float get_lag_val(int8_t lag, const float* xv, float st1, float st2, float st3) {
    if (lag >= 0) return xv[lag];
    if (lag == -1) return st3;
    if (lag == -2) return st2;
    return st1;
}

__global__ void k_tree_conv1d_static_bf16(
    __nv_bfloat16* __restrict__ states,       // [max_slots, H, 4]
    const int32_t* __restrict__ slot_ids,     // [1]
    const __nv_bfloat16* __restrict__ weight, // [H, 4]
    const __nv_bfloat16* __restrict__ x,      // [M, H]
    __nv_bfloat16* __restrict__ out,          // [M, H] (may alias x)
    __nv_bfloat16* __restrict__ save_x,       // [M, H] or nullptr
    const SparkTreeMeta16* __restrict__ meta,
    int M, int H
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    int slot = slot_ids[0];
    if (slot < 0) return;

    __nv_bfloat16* st = states + ((size_t)slot * H + i) * 4;
    const __nv_bfloat16* w = weight + (size_t)i * 4;
    float st1 = __bfloat162float(st[1]);
    float st2 = __bfloat162float(st[2]);
    float st3 = __bfloat162float(st[3]);
    float w0 = __bfloat162float(w[0]), w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]), w3 = __bfloat162float(w[3]);
    constexpr float kInvSqrt5 = 0.44721359549995793928f;

    float xv[16];
    for (int m = 0; m < M; ++m) {
        __nv_bfloat16 raw = x[(size_t)m * H + i];
        if (save_x != nullptr) save_x[(size_t)m * H + i] = raw;
        xv[m] = __bfloat162float(raw);
    }

    const int is_tree = meta->is_tree;
    for (int m = 0; m < M; ++m) {
        float s2, s1, s0;
        if (is_tree) {
            s2 = get_lag_val(meta->conv_lags[m][0], xv, st1, st2, st3);
            s1 = get_lag_val(meta->conv_lags[m][1], xv, st1, st2, st3);
            s0 = get_lag_val(meta->conv_lags[m][2], xv, st1, st2, st3);
        } else {
            s2 = (m >= 1) ? xv[m - 1] : st3;
            s1 = (m >= 2) ? xv[m - 2] : ((m == 1) ? st3 : st2);
            s0 = (m >= 3) ? xv[m - 3] : ((m == 2) ? st3 : ((m == 1) ? st2 : st1));
        }
        float cur = xv[m];
        out[(size_t)m * H + i] = __float2bfloat16((s0 * w0 + s1 * w1 + s2 * w2 + cur * w3 + cur) * kInvSqrt5);
    }

    if (!meta->skip_state_write) {
        float n0 = (M >= 4) ? xv[M - 4] : ((M == 3) ? st3 : ((M == 2) ? st2 : st1));
        float n1 = (M >= 3) ? xv[M - 3] : ((M == 2) ? st3 : st2);
        float n2 = (M >= 2) ? xv[M - 2] : st3;
        float n3 = xv[M - 1];
        st[0] = __float2bfloat16(n0);
        st[1] = __float2bfloat16(n1);
        st[2] = __float2bfloat16(n2);
        st[3] = __float2bfloat16(n3);
    }
}

__global__ void k_tree_conv1d_dyn_bf16(
    __nv_bfloat16* __restrict__ states,       // [max_slots, H, 4]
    const int32_t* __restrict__ slot_ids,     // [1]
    const __nv_bfloat16* __restrict__ weight, // [H, 4]
    const __nv_bfloat16* __restrict__ dyn_w,  // [M, n_kv_heads * 4]
    const __nv_bfloat16* __restrict__ x,      // [M, H]
    __nv_bfloat16* __restrict__ out,          // [M, H] (may alias x)
    __nv_bfloat16* __restrict__ save_x,       // [M, H] or nullptr
    const SparkTreeMeta16* __restrict__ meta,
    int M, int H, int head_dim
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    int slot = slot_ids[0];
    if (slot < 0) return;

    __nv_bfloat16* st = states + ((size_t)slot * H + i) * 4;
    const __nv_bfloat16* w = weight + (size_t)i * 4;
    int kv_h = i / head_dim;
    int n_dyn = (H / head_dim) * 4;
    float st1 = __bfloat162float(st[1]);
    float st2 = __bfloat162float(st[2]);
    float st3 = __bfloat162float(st[3]);
    float ws0 = __bfloat162float(w[3]), ws1 = __bfloat162float(w[2]);
    float ws2 = __bfloat162float(w[1]), ws3 = __bfloat162float(w[0]);
    constexpr float kInv3 = 1.0f / 3.0f;

    float xv[16];
    for (int m = 0; m < M; ++m) {
        __nv_bfloat16 raw = x[(size_t)m * H + i];
        if (save_x != nullptr) save_x[(size_t)m * H + i] = raw;
        xv[m] = __bfloat162float(raw);
    }

    const int is_tree = meta->is_tree;
    for (int m = 0; m < M; ++m) {
        float s2, s1, s0;
        if (is_tree) {
            s2 = get_lag_val(meta->conv_lags[m][0], xv, st1, st2, st3);
            s1 = get_lag_val(meta->conv_lags[m][1], xv, st1, st2, st3);
            s0 = get_lag_val(meta->conv_lags[m][2], xv, st1, st2, st3);
        } else {
            s2 = (m >= 1) ? xv[m - 1] : st3;
            s1 = (m >= 2) ? xv[m - 2] : ((m == 1) ? st3 : st2);
            s0 = (m >= 3) ? xv[m - 3] : ((m == 2) ? st3 : ((m == 1) ? st2 : st1));
        }
        float cur = xv[m];
        const __nv_bfloat16* dw = dyn_w + (size_t)m * n_dyn + (size_t)kv_h * 4;
        float w0 = ws0 + __bfloat162float(dw[0]);
        float w1 = ws1 + __bfloat162float(dw[1]);
        float w2 = ws2 + __bfloat162float(dw[2]);
        float w3 = ws3 + __bfloat162float(dw[3]);
        float acc = w0 * cur + w1 * s2 + w2 * s1 + w3 * s0;
        out[(size_t)m * H + i] = __float2bfloat16((acc + cur) * kInv3);
    }

    if (!meta->skip_state_write) {
        float n0 = (M >= 4) ? xv[M - 4] : ((M == 3) ? st3 : ((M == 2) ? st2 : st1));
        float n1 = (M >= 3) ? xv[M - 3] : ((M == 2) ? st3 : st2);
        float n2 = (M >= 2) ? xv[M - 2] : st3;
        float n3 = xv[M - 1];
        st[0] = __float2bfloat16(n0);
        st[1] = __float2bfloat16(n1);
        st[2] = __float2bfloat16(n2);
        st[3] = __float2bfloat16(n3);
    }
}

__global__ void k_tree_conv1d_residual_add_bf16(
    __nv_bfloat16* __restrict__ states,       // [max_slots, H, 4]
    const int32_t* __restrict__ slot_ids,     // [1]
    const __nv_bfloat16* __restrict__ weight, // [H, 4]
    const __nv_bfloat16* __restrict__ x,      // [M, H]
    const __nv_bfloat16* __restrict__ addend, // [M, H]
    const __nv_bfloat16* __restrict__ partial,// [M, H] or nullptr
    __nv_bfloat16* __restrict__ dst,          // [M, H]
    __nv_bfloat16* __restrict__ save_x,       // [M, H] or nullptr
    const SparkTreeMeta16* __restrict__ meta,
    int M, int H
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    int slot = slot_ids[0];
    if (slot < 0) return;

    __nv_bfloat16* st = states + ((size_t)slot * H + i) * 4;
    const __nv_bfloat16* w = weight + (size_t)i * 4;
    float st1 = __bfloat162float(st[1]);
    float st2 = __bfloat162float(st[2]);
    float st3 = __bfloat162float(st[3]);
    float w0 = __bfloat162float(w[0]), w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]), w3 = __bfloat162float(w[3]);
    constexpr float kInvSqrt5 = 0.44721359549995793928f;

    float xv[16];
    for (int m = 0; m < M; ++m) {
        __nv_bfloat16 raw = x[(size_t)m * H + i];
        if (save_x != nullptr) save_x[(size_t)m * H + i] = raw;
        xv[m] = __bfloat162float(raw);
    }

    const int is_tree = meta->is_tree;
    for (int m = 0; m < M; ++m) {
        float s2, s1, s0;
        if (is_tree) {
            s2 = get_lag_val(meta->conv_lags[m][0], xv, st1, st2, st3);
            s1 = get_lag_val(meta->conv_lags[m][1], xv, st1, st2, st3);
            s0 = get_lag_val(meta->conv_lags[m][2], xv, st1, st2, st3);
        } else {
            s2 = (m >= 1) ? xv[m - 1] : st3;
            s1 = (m >= 2) ? xv[m - 2] : ((m == 1) ? st3 : st2);
            s0 = (m >= 3) ? xv[m - 3] : ((m == 2) ? st3 : ((m == 1) ? st2 : st1));
        }
        float cur = xv[m];
        size_t off = (size_t)m * H + i;
        float conv_y = (s0 * w0 + s1 * w1 + s2 * w2 + cur * w3 + cur) * kInvSqrt5;
        float sum = conv_y + __bfloat162float(addend[off]) + ((partial != nullptr) ? __bfloat162float(partial[off]) : 0.0f);
        dst[off] = __float2bfloat16(sum);
    }

    if (!meta->skip_state_write) {
        float n0 = (M >= 4) ? xv[M - 4] : ((M == 3) ? st3 : ((M == 2) ? st2 : st1));
        float n1 = (M >= 3) ? xv[M - 3] : ((M == 2) ? st3 : st2);
        float n2 = (M >= 2) ? xv[M - 2] : st3;
        float n3 = xv[M - 1];
        st[0] = __float2bfloat16(n0);
        st[1] = __float2bfloat16(n1);
        st[2] = __float2bfloat16(n2);
        st[3] = __float2bfloat16(n3);
    }
}

__global__ void k_batch_tree_conv1d_static_bf16(
    __nv_bfloat16* __restrict__ states,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save_x,
    const SparkTreeMeta16* __restrict__ batch_meta,
    int num_seqs, int H
) {
    int seq_i = blockIdx.y;
    if (seq_i >= num_seqs) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    int slot = slot_ids[seq_i];
    if (slot < 0) return;
    int q_beg = seq_starts[seq_i];
    int M = seq_starts[seq_i + 1] - q_beg;
    if (M <= 0 || M > 16) return;

    __nv_bfloat16* st = states + ((size_t)slot * H + i) * 4;
    const __nv_bfloat16* w = weight + (size_t)i * 4;
    float st1 = __bfloat162float(st[1]);
    float st2 = __bfloat162float(st[2]);
    float st3 = __bfloat162float(st[3]);
    float w0 = __bfloat162float(w[0]), w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]), w3 = __bfloat162float(w[3]);
    constexpr float kInvSqrt5 = 0.44721359549995793928f;

    float xv[16];
    for (int m = 0; m < M; ++m) {
        size_t off = (size_t)(q_beg + m) * H + i;
        __nv_bfloat16 raw = x[off];
        if (save_x != nullptr) save_x[off] = raw;
        xv[m] = __bfloat162float(raw);
    }

    const SparkTreeMeta16* meta = (batch_meta != nullptr && seq_i < 16) ? &batch_meta[seq_i] : nullptr;
    const int is_tree = (meta != nullptr) ? meta->is_tree : 0;
    for (int m = 0; m < M; ++m) {
        float s2, s1, s0;
        if (is_tree) {
            s2 = get_lag_val(meta->conv_lags[m][0], xv, st1, st2, st3);
            s1 = get_lag_val(meta->conv_lags[m][1], xv, st1, st2, st3);
            s0 = get_lag_val(meta->conv_lags[m][2], xv, st1, st2, st3);
        } else {
            s2 = (m >= 1) ? xv[m - 1] : st3;
            s1 = (m >= 2) ? xv[m - 2] : ((m == 1) ? st3 : st2);
            s0 = (m >= 3) ? xv[m - 3] : ((m == 2) ? st3 : ((m == 1) ? st2 : st1));
        }
        float cur = xv[m];
        out[(size_t)(q_beg + m) * H + i] = __float2bfloat16((s0 * w0 + s1 * w1 + s2 * w2 + cur * w3 + cur) * kInvSqrt5);
    }

    if (meta == nullptr || !meta->skip_state_write) {
        float n0 = (M >= 4) ? xv[M - 4] : ((M == 3) ? st3 : ((M == 2) ? st2 : st1));
        float n1 = (M >= 3) ? xv[M - 3] : ((M == 2) ? st3 : st2);
        float n2 = (M >= 2) ? xv[M - 2] : st3;
        float n3 = xv[M - 1];
        st[0] = __float2bfloat16(n0);
        st[1] = __float2bfloat16(n1);
        st[2] = __float2bfloat16(n2);
        st[3] = __float2bfloat16(n3);
    }
}

__global__ void k_batch_tree_conv1d_dyn_bf16(
    __nv_bfloat16* __restrict__ states,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ save_x,
    const SparkTreeMeta16* __restrict__ batch_meta,
    int num_seqs, int H, int head_dim
) {
    int seq_i = blockIdx.y;
    if (seq_i >= num_seqs) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    int slot = slot_ids[seq_i];
    if (slot < 0) return;
    int q_beg = seq_starts[seq_i];
    int M = seq_starts[seq_i + 1] - q_beg;
    if (M <= 0 || M > 16) return;

    __nv_bfloat16* st = states + ((size_t)slot * H + i) * 4;
    const __nv_bfloat16* w = weight + (size_t)i * 4;
    int kv_h = i / head_dim;
    int n_dyn = (H / head_dim) * 4;
    float st1 = __bfloat162float(st[1]);
    float st2 = __bfloat162float(st[2]);
    float st3 = __bfloat162float(st[3]);
    float ws0 = __bfloat162float(w[3]), ws1 = __bfloat162float(w[2]);
    float ws2 = __bfloat162float(w[1]), ws3 = __bfloat162float(w[0]);
    constexpr float kInv3 = 1.0f / 3.0f;

    float xv[16];
    for (int m = 0; m < M; ++m) {
        size_t off = (size_t)(q_beg + m) * H + i;
        __nv_bfloat16 raw = x[off];
        if (save_x != nullptr) save_x[off] = raw;
        xv[m] = __bfloat162float(raw);
    }

    const SparkTreeMeta16* meta = (batch_meta != nullptr && seq_i < 16) ? &batch_meta[seq_i] : nullptr;
    const int is_tree = (meta != nullptr) ? meta->is_tree : 0;
    for (int m = 0; m < M; ++m) {
        float s2, s1, s0;
        if (is_tree) {
            s2 = get_lag_val(meta->conv_lags[m][0], xv, st1, st2, st3);
            s1 = get_lag_val(meta->conv_lags[m][1], xv, st1, st2, st3);
            s0 = get_lag_val(meta->conv_lags[m][2], xv, st1, st2, st3);
        } else {
            s2 = (m >= 1) ? xv[m - 1] : st3;
            s1 = (m >= 2) ? xv[m - 2] : ((m == 1) ? st3 : st2);
            s0 = (m >= 3) ? xv[m - 3] : ((m == 2) ? st3 : ((m == 1) ? st2 : st1));
        }
        float cur = xv[m];
        const __nv_bfloat16* dw = dyn_w + (size_t)(q_beg + m) * n_dyn + (size_t)kv_h * 4;
        float w0 = ws0 + __bfloat162float(dw[0]);
        float w1 = ws1 + __bfloat162float(dw[1]);
        float w2 = ws2 + __bfloat162float(dw[2]);
        float w3 = ws3 + __bfloat162float(dw[3]);
        float acc = w0 * cur + w1 * s2 + w2 * s1 + w3 * s0;
        out[(size_t)(q_beg + m) * H + i] = __float2bfloat16((acc + cur) * kInv3);
    }

    if (meta == nullptr || !meta->skip_state_write) {
        float n0 = (M >= 4) ? xv[M - 4] : ((M == 3) ? st3 : ((M == 2) ? st2 : st1));
        float n1 = (M >= 3) ? xv[M - 3] : ((M == 2) ? st3 : st2);
        float n2 = (M >= 2) ? xv[M - 2] : st3;
        float n3 = xv[M - 1];
        st[0] = __float2bfloat16(n0);
        st[1] = __float2bfloat16(n1);
        st[2] = __float2bfloat16(n2);
        st[3] = __float2bfloat16(n3);
    }
}

__global__ void k_batch_tree_conv1d_residual_add_bf16(
    __nv_bfloat16* __restrict__ states,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ addend,
    const __nv_bfloat16* __restrict__ partial,
    __nv_bfloat16* __restrict__ dst,
    __nv_bfloat16* __restrict__ save_x,
    const SparkTreeMeta16* __restrict__ batch_meta,
    int num_seqs, int H
) {
    int seq_i = blockIdx.y;
    if (seq_i >= num_seqs) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    int slot = slot_ids[seq_i];
    if (slot < 0) return;
    int q_beg = seq_starts[seq_i];
    int M = seq_starts[seq_i + 1] - q_beg;
    if (M <= 0 || M > 16) return;

    __nv_bfloat16* st = states + ((size_t)slot * H + i) * 4;
    const __nv_bfloat16* w = weight + (size_t)i * 4;
    float st1 = __bfloat162float(st[1]);
    float st2 = __bfloat162float(st[2]);
    float st3 = __bfloat162float(st[3]);
    float w0 = __bfloat162float(w[0]), w1 = __bfloat162float(w[1]);
    float w2 = __bfloat162float(w[2]), w3 = __bfloat162float(w[3]);
    constexpr float kInvSqrt5 = 0.44721359549995793928f;

    float xv[16];
    for (int m = 0; m < M; ++m) {
        size_t off = (size_t)(q_beg + m) * H + i;
        __nv_bfloat16 raw = x[off];
        if (save_x != nullptr) save_x[off] = raw;
        xv[m] = __bfloat162float(raw);
    }

    const SparkTreeMeta16* meta = (batch_meta != nullptr && seq_i < 16) ? &batch_meta[seq_i] : nullptr;
    const int is_tree = (meta != nullptr) ? meta->is_tree : 0;
    for (int m = 0; m < M; ++m) {
        float s2, s1, s0;
        if (is_tree) {
            s2 = get_lag_val(meta->conv_lags[m][0], xv, st1, st2, st3);
            s1 = get_lag_val(meta->conv_lags[m][1], xv, st1, st2, st3);
            s0 = get_lag_val(meta->conv_lags[m][2], xv, st1, st2, st3);
        } else {
            s2 = (m >= 1) ? xv[m - 1] : st3;
            s1 = (m >= 2) ? xv[m - 2] : ((m == 1) ? st3 : st2);
            s0 = (m >= 3) ? xv[m - 3] : ((m == 2) ? st3 : ((m == 1) ? st2 : st1));
        }
        float cur = xv[m];
        size_t off = (size_t)(q_beg + m) * H + i;
        float conv_y = (s0 * w0 + s1 * w1 + s2 * w2 + cur * w3 + cur) * kInvSqrt5;
        float sum = conv_y + __bfloat162float(addend[off]) + ((partial != nullptr) ? __bfloat162float(partial[off]) : 0.0f);
        dst[off] = __float2bfloat16(sum);
    }

    if (meta == nullptr || !meta->skip_state_write) {
        float n0 = (M >= 4) ? xv[M - 4] : ((M == 3) ? st3 : ((M == 2) ? st2 : st1));
        float n1 = (M >= 3) ? xv[M - 3] : ((M == 2) ? st3 : st2);
        float n2 = (M >= 2) ? xv[M - 2] : st3;
        float n3 = xv[M - 1];
        st[0] = __float2bfloat16(n0);
        st[1] = __float2bfloat16(n1);
        st[2] = __float2bfloat16(n2);
        st[3] = __float2bfloat16(n3);
    }
}

// =========================================================================
// 1-Launch Fused Post-Verify Path Compaction (KV Cache + Aux + Conv Replay)
// =========================================================================
__global__ void k_kv_compact_path_all(
    void* const* __restrict__ k_caches,
    void* const* __restrict__ v_caches,
    const int32_t* const* __restrict__ bts,
    int max_bps, int slot_id, int start_pos,
    SparkPath16 p
) {
    int eff = blockIdx.x;
    int is_v = blockIdx.y;
    int tid = threadIdx.x; // 0..127 (each copies 1 uint4 = 8 BF16 -> 128 * 8 = 1024 = HKV * D!)
    __nv_bfloat16* cache = (__nv_bfloat16*)(is_v ? v_caches[eff] : k_caches[eff]);
    const int32_t* bt = bts[eff] + (size_t)slot_id * max_bps;

    // path[0] == 0, strictly increasing path[i] >= i -> ascending copy never clobbers unread source!
    for (int i = 1; i < p.len; ++i) {
        int src_node = p.path[i];
        if (src_node == i) continue;
        int src_pos = start_pos + src_node;
        int dst_pos = start_pos + i;
        int src_bi = bt[src_pos >> 4];
        int dst_bi = bt[dst_pos >> 4];
        size_t src_off = ((size_t)src_bi * BLK + (src_pos & 15)) * (HKV * D);
        size_t dst_off = ((size_t)dst_bi * BLK + (dst_pos & 15)) * (HKV * D);
        ((uint4*)(cache + dst_off))[tid] = ((const uint4*)(cache + src_off))[tid];
    }
}

__global__ void k_aux_compact_path(
    __nv_bfloat16* aux0, __nv_bfloat16* aux1, __nv_bfloat16* aux2, __nv_bfloat16* aux3,
    int H, SparkPath16 p
) {
    int a = blockIdx.x;
    __nv_bfloat16* buf = (a == 0) ? aux0 : ((a == 1) ? aux1 : ((a == 2) ? aux2 : aux3));
    if (!buf) return;
    int h8 = H >> 3;
    for (int i = 1; i < p.len; ++i) {
        int src_node = p.path[i];
        if (src_node == i) continue;
        uint4* dst = (uint4*)(buf + (size_t)i * H);
        const uint4* src = (const uint4*)(buf + (size_t)src_node * H);
        for (int c = threadIdx.x; c < h8; c += blockDim.x) {
            dst[c] = src[c];
        }
    }
}

__global__ void k_conv_replay_path_all(
    void* const* __restrict__ d_multi,
    void* const* __restrict__ d_verify,
    int eff_layers, int kv_dim, int h_dim, int slot_id,
    SparkPath16 p
) {
    int idx = blockIdx.x;
    int eff = idx >> 2;
    int kind = idx & 3;
    if (eff >= eff_layers) return;
    int dim = (kind < 2) ? kv_dim : h_dim;
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= dim) return;

    __nv_bfloat16* st = ((__nv_bfloat16*)d_multi[idx]) + ((size_t)slot_id * dim + i) * 4;
    const __nv_bfloat16* vx = (const __nv_bfloat16*)d_verify[idx];

    __nv_bfloat16 s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    for (int t = 0; t < p.len; ++t) {
        int node = p.path[t];
        s0 = s1; s1 = s2; s2 = s3;
        s3 = vx[(size_t)node * dim + i];
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
}

struct SparkAttnState {
    std::vector<__nv_bfloat16*> rel_proj_T;
    float* d_so = nullptr;
    float* d_sm = nullptr;
    float* d_sl = nullptr;
    SparkTreeMeta16* d_tree_meta = nullptr;
    SparkTreeMeta16* d_batch_tree_meta = nullptr;
    // KV table for 1-launch path compaction
    void** d_k_caches = nullptr;
    void** d_v_caches = nullptr;
    const int32_t** d_bts = nullptr;
    int kv_eff_layers = 0;
    int kv_max_bps = 0;
    // Conv table for 1-launch path replay
    void** d_conv_multi = nullptr;
    void** d_conv_verify = nullptr;
    int conv_eff_layers = 0;
    int conv_kv_dim = 0;
    int conv_h_dim = 0;
    int32_t* d_multi_seq_starts = nullptr;
    int32_t* d_multi_kv_lens = nullptr;
    bool initialized = false;
    ~SparkAttnState() {
        for (auto* p : rel_proj_T) if (p) cudaFree(p);
        if (d_so) cudaFree(d_so);
        if (d_sm) cudaFree(d_sm);
        if (d_sl) cudaFree(d_sl);
        if (d_tree_meta) cudaFree(d_tree_meta);
        if (d_k_caches) cudaFree(d_k_caches);
        if (d_v_caches) cudaFree(d_v_caches);
        if (d_bts) cudaFree(d_bts);
        if (d_conv_multi) cudaFree(d_conv_multi);
        if (d_conv_verify) cudaFree(d_conv_verify);
        if (d_multi_seq_starts) cudaFree(d_multi_seq_starts);
        if (d_multi_kv_lens) cudaFree(d_multi_kv_lens);
    }
};

static SparkAttnState g_attn;
static constexpr size_t kSmem8  = 2 * 2 * 32 * D * 2 + 24 * D * 2 + 24 * 32 * 2 + 2 * 40 * DREL * 2 + 24 * DREL * 4 + 2 * 24 * 8 + 24 * 8;
static constexpr size_t kSmem16 = 2 * 2 * 32 * D * 2 + 48 * D * 2 + 48 * 32 * 2 + 2 * 48 * DREL * 2 + 48 * DREL * 4 + 2 * 48 * 8 + 48 * 8;

} // namespace

extern "C" int spark_plug_attn_init(int num_layers) {
    if (!g_attn.initialized) {
        cudaMalloc(&g_attn.d_so, (size_t)256 * HQ * MAX_SPLITS * D * sizeof(float));
        cudaMalloc(&g_attn.d_sm, (size_t)256 * HQ * MAX_SPLITS * sizeof(float));
        cudaMalloc(&g_attn.d_sl, (size_t)256 * HQ * MAX_SPLITS * sizeof(float));
        cudaMalloc(&g_attn.d_tree_meta, sizeof(SparkTreeMeta16));
        // Initialize default linear meta
        SparkTreeMeta16 lin{};
        lin.is_tree = 0; lin.skip_state_write = 0; lin.M = 1;
        for (int i = 0; i < 16; ++i) {
            lin.depth[i] = (int8_t)i;
            lin.anc_mask[i] = (uint16_t)((1u << (i + 1)) - 1u);
            lin.conv_lags[i][0] = (int8_t)(i - 1);
            lin.conv_lags[i][1] = (int8_t)(i - 2);
            lin.conv_lags[i][2] = (int8_t)(i - 3);
        }
        cudaMemcpy(g_attn.d_tree_meta, &lin, sizeof(lin), cudaMemcpyHostToDevice);
        cudaMalloc(&g_attn.d_batch_tree_meta, 16 * sizeof(SparkTreeMeta16));
        SparkTreeMeta16 h_lin16[16];
        for (int b = 0; b < 16; ++b) h_lin16[b] = lin;
        cudaMemcpy(g_attn.d_batch_tree_meta, h_lin16, 16 * sizeof(SparkTreeMeta16), cudaMemcpyHostToDevice);
        cudaFuncSetAttribute(spark_paged_gqa3_attn_d128_kernel<8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem8);
        cudaFuncSetAttribute(spark_paged_gqa3_attn_d128_kernel<16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem16);
        cudaFuncSetAttribute(spark_paged_gqa3_attn_d128_kernel<8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem8);
        cudaFuncSetAttribute(spark_paged_gqa3_attn_d128_kernel<16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem16);
        cudaMalloc(&g_attn.d_multi_seq_starts, 257 * sizeof(int32_t));
        cudaMalloc(&g_attn.d_multi_kv_lens, 256 * sizeof(int32_t));
        {
            int32_t h_ss[257];
            for (int i = 0; i <= 256; ++i) h_ss[i] = i;
            cudaMemcpy(g_attn.d_multi_seq_starts, h_ss, sizeof(h_ss), cudaMemcpyHostToDevice);
        }
        g_attn.initialized = true;
    }
    for (auto* p : g_attn.rel_proj_T) if (p) cudaFree(p);
    g_attn.rel_proj_T.assign(num_layers, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_attn_pack_rel_proj(int layer_idx, const void* rel_proj_bf16, cudaStream_t stream) {
    if (!g_attn.initialized || layer_idx < 0 || layer_idx >= (int)g_attn.rel_proj_T.size()) return -1;
    if (!rel_proj_bf16) return 0;
    __nv_bfloat16* dst = nullptr;
    if (cudaMalloc(&dst, (size_t)EXT * DREL * sizeof(__nv_bfloat16)) != cudaSuccess) return -1;
    k_transpose_rel_proj_16x1024<<<(DREL * EXT + 255) / 256, 256, 0, stream>>>(
        (const __nv_bfloat16*)rel_proj_bf16, dst);
    cudaStreamSynchronize(stream);
    if (g_attn.rel_proj_T[layer_idx]) cudaFree(g_attn.rel_proj_T[layer_idx]);
    g_attn.rel_proj_T[layer_idx] = dst;
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_tree_tables_init(
    int eff_layers, int max_bps, int kv_dim, int h_dim,
    void* const* h_k_caches, void* const* h_v_caches, const int32_t* const* h_bts,
    void* const* h_conv_multi, void* const* h_conv_verify)
{
    if (eff_layers <= 0) return -1;
    if (g_attn.d_k_caches) cudaFree(g_attn.d_k_caches);
    if (g_attn.d_v_caches) cudaFree(g_attn.d_v_caches);
    if (g_attn.d_bts) cudaFree(g_attn.d_bts);
    if (g_attn.d_conv_multi) cudaFree(g_attn.d_conv_multi);
    if (g_attn.d_conv_verify) cudaFree(g_attn.d_conv_verify);

    size_t kv_sz = (size_t)eff_layers * sizeof(void*);
    size_t cv_sz = (size_t)eff_layers * 4 * sizeof(void*);
    cudaMalloc(&g_attn.d_k_caches, kv_sz);
    cudaMalloc(&g_attn.d_v_caches, kv_sz);
    cudaMalloc(&g_attn.d_bts, kv_sz);
    cudaMalloc(&g_attn.d_conv_multi, cv_sz);
    cudaMalloc(&g_attn.d_conv_verify, cv_sz);

    cudaMemcpy(g_attn.d_k_caches, h_k_caches, kv_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(g_attn.d_v_caches, h_v_caches, kv_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(g_attn.d_bts, h_bts, kv_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(g_attn.d_conv_multi, h_conv_multi, cv_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(g_attn.d_conv_verify, h_conv_verify, cv_sz, cudaMemcpyHostToDevice);

    g_attn.kv_eff_layers = eff_layers;
    g_attn.kv_max_bps = max_bps;
    g_attn.conv_eff_layers = eff_layers;
    g_attn.conv_kv_dim = kv_dim;
    g_attn.conv_h_dim = h_dim;
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_set_tree_meta(
    int is_tree, int skip_state_write, int M,
    const int8_t* depth, const uint16_t* anc_mask, const int8_t* conv_lags,
    cudaStream_t stream)
{
    if (!g_attn.initialized || !g_attn.d_tree_meta || M < 1 || M > 16) return -1;
    SparkTreeMeta16 meta{};
    meta.is_tree = is_tree;
    meta.skip_state_write = skip_state_write;
    meta.M = M;
    if (is_tree && depth && anc_mask && conv_lags) {
        std::memcpy(meta.depth, depth, M);
        std::memcpy(meta.anc_mask, anc_mask, M * sizeof(uint16_t));
        std::memcpy(meta.conv_lags, conv_lags, M * 3);
    } else {
        for (int i = 0; i < M; ++i) {
            meta.depth[i] = (int8_t)i;
            meta.anc_mask[i] = (uint16_t)((1u << (i + 1)) - 1u);
            meta.conv_lags[i][0] = (int8_t)(i - 1);
            meta.conv_lags[i][1] = (int8_t)(i - 2);
            meta.conv_lags[i][2] = (int8_t)(i - 3);
        }
    }
    k_set_tree_meta16<<<1, 1, 0, stream>>>(g_attn.d_tree_meta, meta);
    return (int)cudaGetLastError();
}

static float spark_exact_vskip_tau() {
    static const float tau = [] {
        const char* e = std::getenv("SPARK_PLUG_EXACT_VSKIP_TAU");
        if (e && *e) return std::max(0.0f, (float)std::atof(e));
        const char* en = std::getenv("SPARK_PLUG_EXACT_VSKIP");
        if (en && *en && std::atoi(en) == 0) return 0.0f;
        return 1e-5f; // Provably <= 1e-5 total omitted softmax mass (<< BF16 half-ULP 3.91e-3)
    }();
    return tau;
}

extern "C" int spark_plug_paged_gqa3_attn_d128(
    int layer_idx,
    const void* q, const void* k_cache, const void* v_cache,
    const int32_t* block_tables, const int32_t* kv_lens, const int32_t* slot_ids,
    const void* r, const float* sink_logits, const void* gate, void* out,
    int M, int max_blocks_per_seq, int swa_window,
    int log_n_floor, float log_alpha, float base_scale,
    cudaStream_t stream)
{
    if (!g_attn.initialized || M < 1 || M > 256 || layer_idx < 0 || layer_idx >= (int)g_attn.rel_proj_T.size()) return -1;
    const __nv_bfloat16* rpT = g_attn.rel_proj_T[layer_idx];
    static const bool use_kv12s = [] {
        const char* e = std::getenv("SPARK_PLUG_GLOBAL_KV12S");
        return !(e && *e && std::atoi(e) == 0);
    }();
    const bool kv12s = (swa_window == 0 && use_kv12s);
    if (M > 16) {
        const int num_q_tiles = (M + 15) / 16;
        if (kv12s) {
            spark_paged_gqa3_attn_d128_kernel<16, true><<<dim3(HKV, 1, num_q_tiles), 256, kSmem16, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, (const __nv_bfloat16*)gate,
                nullptr,
                (__nv_bfloat16*)out, nullptr, nullptr, nullptr,
                M, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, 1, nullptr, spark_exact_vskip_tau());
        } else {
            spark_paged_gqa3_attn_d128_kernel<16, false><<<dim3(HKV, 1, num_q_tiles), 256, kSmem16, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, (const __nv_bfloat16*)gate,
                nullptr,
                (__nv_bfloat16*)out, nullptr, nullptr, nullptr,
                M, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, 1, nullptr, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        }
        return (int)cudaGetLastError();
    }
    const int num_splits = (swa_window > 0) ? 6 : 12;
    if (M <= 8) {
        if (kv12s) {
            spark_paged_gqa3_attn_d128_kernel<8, true><<<dim3(HKV, num_splits), 256, kSmem8, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, (const __nv_bfloat16*)gate,
                g_attn.d_tree_meta,
                (__nv_bfloat16*)out, g_attn.d_so, g_attn.d_sm, g_attn.d_sl,
                M, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, num_splits, nullptr, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        } else {
            spark_paged_gqa3_attn_d128_kernel<8, false><<<dim3(HKV, num_splits), 256, kSmem8, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, (const __nv_bfloat16*)gate,
                g_attn.d_tree_meta,
                (__nv_bfloat16*)out, g_attn.d_so, g_attn.d_sm, g_attn.d_sl,
                M, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, num_splits, nullptr, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        }
    } else {
        if (kv12s) {
            spark_paged_gqa3_attn_d128_kernel<16, true><<<dim3(HKV, num_splits), 256, kSmem16, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, (const __nv_bfloat16*)gate,
                g_attn.d_tree_meta,
                (__nv_bfloat16*)out, g_attn.d_so, g_attn.d_sm, g_attn.d_sl,
                M, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, num_splits, nullptr, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        } else {
            spark_paged_gqa3_attn_d128_kernel<16, false><<<dim3(HKV, num_splits), 256, kSmem16, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, (const __nv_bfloat16*)gate,
                g_attn.d_tree_meta,
                (__nv_bfloat16*)out, g_attn.d_so, g_attn.d_sm, g_attn.d_sl,
                M, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, num_splits, nullptr, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        }
    }
    spark_splitk_combine_sink_gate_kernel<<<M * HQ, D, 0, stream>>>(
        g_attn.d_so, g_attn.d_sm, g_attn.d_sl, sink_logits, (const __nv_bfloat16*)gate,
        (__nv_bfloat16*)out, M, num_splits);
    return (int)cudaGetLastError();
}


__global__ void spark_varlen_splitk_combine_sink_kernel(
    const float* __restrict__ splitk_o,
    const float* __restrict__ splitk_m,
    const float* __restrict__ splitk_l,
    const int32_t* __restrict__ seq_starts,
    const float* __restrict__ sink_logits,
    __nv_bfloat16* __restrict__ out,
    int num_splits
) {
    const int seq_i = blockIdx.y;
    const int q_beg = seq_starts[seq_i];
    const int q_len = seq_starts[seq_i + 1] - q_beg;
    const int mh = blockIdx.x;
    const int m = mh / HQ;
    if (m >= q_len) return;
    const int qh = mh % HQ;
    const int idx = (q_beg + m) * HQ + qh;
    const int d = threadIdx.x;
    const size_t base = (size_t)idx * num_splits;

    float mx = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        if (splitk_l[base + s] > 0.0f) {
            float ms = splitk_m[base + s];
            if (ms > mx) mx = ms;
        }
    }
    float sl = (sink_logits != nullptr) ? sink_logits[idx] : -1e30f;
    if (sink_logits != nullptr && sl > mx) mx = sl;

    float lsum = (sink_logits != nullptr) ? expf(sl - mx) : 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = splitk_l[base + s];
        if (ls > 0.0f) {
            float w = expf(splitk_m[base + s] - mx);
            lsum += ls * w;
            acc += splitk_o[(base + s) * D + d] * w;
        }
    }
    float val = acc / fmaxf(lsum, 1e-12f);
    out[(size_t)idx * D + d] = __float2bfloat16(val);
}

extern "C" int spark_plug_paged_gqa3_varlen_d128(
    int layer_idx,
    const void* q, const void* k_cache, const void* v_cache,
    const int32_t* block_tables, const int32_t* seq_starts,
    const int32_t* kv_lens, const int32_t* slot_ids,
    const void* r, const float* sink_logits, void* out,
    int num_seqs, int max_q_len, int max_blocks_per_seq, int swa_window,
    int log_n_floor, float log_alpha, float base_scale,
    cudaStream_t stream)
{
    if (!g_attn.initialized || num_seqs < 1 || max_q_len < 1 || max_q_len > 16 ||
        layer_idx < 0 || layer_idx >= (int)g_attn.rel_proj_T.size()) return -1;
    const __nv_bfloat16* rpT = g_attn.rel_proj_T[layer_idx];
    static const bool use_kv12s = [] {
        const char* e = std::getenv("SPARK_PLUG_GLOBAL_KV12S");
        return !(e && *e && std::atoi(e) == 0);
    }();
    static const int env_c4_splits = [] {
        const char* e = std::getenv("SPARK_PLUG_VARLEN_C4_SPLITS");
        return (e && *e) ? std::max(1, std::min(12, std::atoi(e))) : 3;
    }();
    const bool kv12s = (swa_window == 0 && use_kv12s);
    int num_splits = 1;
    static const int env_swa_splits = [] {
        const char* e = std::getenv("SPARK_PLUG_VARLEN_SWA_SPLITS");
        return (e && *e) ? std::max(1, std::min(6, std::atoi(e))) : 1;
    }();
    if (swa_window == 0 && num_seqs <= 8 && (num_seqs * max_q_len) <= 256) {
        num_splits = (num_seqs == 1) ? 12 : ((num_seqs == 2) ? 6 : ((num_seqs <= 4) ? env_c4_splits : 2));
    } else if (swa_window > 0 && num_seqs <= 8 && (num_seqs * max_q_len) <= 128) {
        static const int env_swa_c8 = [] {
            const char* e = std::getenv("SPARK_PLUG_VARLEN_SWA_SPLITS_C8");
            return (e && *e) ? std::max(1, std::min(6, std::atoi(e))) : 1;
        }();
        num_splits = (num_seqs == 1) ? 6 : ((num_seqs == 2) ? 3 : ((num_seqs <= 4) ? env_swa_splits : env_swa_c8));
    }
    float* so = (num_splits > 1) ? g_attn.d_so : nullptr;
    float* sm = (num_splits > 1) ? g_attn.d_sm : nullptr;
    float* sl = (num_splits > 1) ? g_attn.d_sl : nullptr;
    const SparkTreeMeta16* btm = (num_seqs <= 16 && max_q_len > 1) ? g_attn.d_batch_tree_meta : nullptr;
    if (max_q_len <= 8) {
        if (kv12s) {
            spark_paged_gqa3_attn_d128_kernel<8, true><<<dim3(HKV, num_splits, num_seqs), 256, kSmem8, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, nullptr,
                btm,
                (__nv_bfloat16*)out, so, sm, sl,
                max_q_len, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, num_splits, seq_starts, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        } else {
            spark_paged_gqa3_attn_d128_kernel<8, false><<<dim3(HKV, num_splits, num_seqs), 256, kSmem8, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, nullptr,
                btm,
                (__nv_bfloat16*)out, so, sm, sl,
                max_q_len, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, num_splits, seq_starts, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        }
    } else {
        if (kv12s) {
            spark_paged_gqa3_attn_d128_kernel<16, true><<<dim3(HKV, num_splits, num_seqs), 256, kSmem16, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, nullptr,
                btm,
                (__nv_bfloat16*)out, so, sm, sl,
                max_q_len, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, num_splits, seq_starts, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        } else {
            spark_paged_gqa3_attn_d128_kernel<16, false><<<dim3(HKV, num_splits, num_seqs), 256, kSmem16, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
                block_tables, kv_lens, slot_ids,
                (const __nv_bfloat16*)r, rpT, sink_logits, nullptr,
                btm,
                (__nv_bfloat16*)out, so, sm, sl,
                max_q_len, max_blocks_per_seq, swa_window, log_n_floor, log_alpha, base_scale, num_splits, seq_starts, (swa_window == 0) ? spark_exact_vskip_tau() : 0.0f);
        }
    }
    if (num_splits > 1) {
        spark_varlen_splitk_combine_sink_kernel<<<dim3(max_q_len * HQ, num_seqs), D, 0, stream>>>(
            so, sm, sl, seq_starts, sink_logits, (__nv_bfloat16*)out, num_splits);
    }
    return (int)cudaGetLastError();
}

__global__ void k_add1_i32(const int32_t* __restrict__ pos, int32_t* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = pos[i] + 1;
}

extern "C" int spark_plug_paged_gqa3_multi_d128(
    int layer_idx,
    const void* q, const void* k_cache, const void* v_cache,
    const int32_t* block_tables, const int32_t* multi_pos, const int32_t* slot_ids,
    const void* r, const float* sink_logits, void* out,
    int num_seqs, int max_blocks_per_seq, int swa_window,
    int log_n_floor, float log_alpha, float base_scale,
    cudaStream_t stream)
{
    if (!g_attn.initialized || num_seqs < 1 || num_seqs > 256) return -1;
    k_add1_i32<<<(num_seqs + 31) / 32, 32, 0, stream>>>(multi_pos, g_attn.d_multi_kv_lens, num_seqs);
    return spark_plug_paged_gqa3_varlen_d128(
        layer_idx, q, k_cache, v_cache, block_tables,
        g_attn.d_multi_seq_starts, g_attn.d_multi_kv_lens, slot_ids,
        r, sink_logits, out, num_seqs, 1, max_blocks_per_seq, swa_window,
        log_n_floor, log_alpha, base_scale, stream);
}

extern "C" int spark_plug_tree_conv1d_static_bf16(
    void* states, const int32_t* slot_ids, const void* weight,
    const void* x, void* out, void* save_x, int M, int H, cudaStream_t stream)
{
    if (!g_attn.initialized || M < 1 || M > 16 || H <= 0) return -1;
    k_tree_conv1d_static_bf16<<<(H + 255) / 256, 256, 0, stream>>>(
        (__nv_bfloat16*)states, slot_ids, (const __nv_bfloat16*)weight,
        (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (__nv_bfloat16*)save_x,
        g_attn.d_tree_meta, M, H);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_tree_conv1d_dyn_bf16(
    void* states, const int32_t* slot_ids, const void* weight, const void* dyn_w,
    const void* x, void* out, void* save_x, int M, int H, int head_dim, cudaStream_t stream)
{
    if (!g_attn.initialized || M < 1 || M > 16 || H <= 0) return -1;
    k_tree_conv1d_dyn_bf16<<<(H + 255) / 256, 256, 0, stream>>>(
        (__nv_bfloat16*)states, slot_ids, (const __nv_bfloat16*)weight, (const __nv_bfloat16*)dyn_w,
        (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (__nv_bfloat16*)save_x,
        g_attn.d_tree_meta, M, H, head_dim);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_tree_conv1d_residual_add_bf16(
    void* states, const int32_t* slot_ids, const void* weight,
    const void* x, const void* addend, const void* partial, void* dst, void* save_x,
    int M, int H, cudaStream_t stream)
{
    if (!g_attn.initialized || M < 1 || M > 16 || H <= 0) return -1;
    k_tree_conv1d_residual_add_bf16<<<(H + 255) / 256, 256, 0, stream>>>(
        (__nv_bfloat16*)states, slot_ids, (const __nv_bfloat16*)weight,
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)addend, (const __nv_bfloat16*)partial,
        (__nv_bfloat16*)dst, (__nv_bfloat16*)save_x,
        g_attn.d_tree_meta, M, H);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_kv_compact_path(
    int slot_id, int start_pos, const int32_t* h_path, int path_len, cudaStream_t stream)
{
    if (!g_attn.d_k_caches || path_len <= 1 || path_len > 16) return 0;
    bool need_copy = false;
    SparkPath16 p{};
    p.len = path_len;
    for (int i = 0; i < path_len; ++i) {
        p.path[i] = h_path[i];
        if (h_path[i] != i) need_copy = true;
    }
    if (!need_copy) return 0;
    k_kv_compact_path_all<<<dim3(g_attn.kv_eff_layers, 2), 128, 0, stream>>>(
        g_attn.d_k_caches, g_attn.d_v_caches, g_attn.d_bts,
        g_attn.kv_max_bps, slot_id, start_pos, p);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_aux_compact_path(
    void* aux0, void* aux1, void* aux2, void* aux3, int H,
    const int32_t* h_path, int path_len, cudaStream_t stream)
{
    if (path_len <= 1 || path_len > 16) return 0;
    bool need_copy = false;
    SparkPath16 p{};
    p.len = path_len;
    for (int i = 0; i < path_len; ++i) {
        p.path[i] = h_path[i];
        if (h_path[i] != i) need_copy = true;
    }
    if (!need_copy) return 0;
    k_aux_compact_path<<<4, 256, 0, stream>>>(
        (__nv_bfloat16*)aux0, (__nv_bfloat16*)aux1, (__nv_bfloat16*)aux2, (__nv_bfloat16*)aux3,
        H, p);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_conv_replay_path(
    int slot_id, const int32_t* h_path, int path_len, cudaStream_t stream)
{
    if (!g_attn.d_conv_multi || path_len <= 0 || path_len > 16) return -1;
    SparkPath16 p{};
    p.len = path_len;
    for (int i = 0; i < path_len; ++i) p.path[i] = h_path[i];
    int max_dim = (g_attn.conv_h_dim > g_attn.conv_kv_dim) ? g_attn.conv_h_dim : g_attn.conv_kv_dim;
    int blks_y = (max_dim + 255) / 256;
    k_conv_replay_path_all<<<dim3(g_attn.conv_eff_layers * 4, blks_y), 256, 0, stream>>>(
        g_attn.d_conv_multi, g_attn.d_conv_verify,
        g_attn.conv_eff_layers, g_attn.conv_kv_dim, g_attn.conv_h_dim, slot_id, p);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_set_batch_tree_meta(
    int num_seqs, int skip_state_write,
    const int32_t* is_tree, const int32_t* ms,
    const int8_t* depths_16x16, const uint16_t* anc_16x16, const int8_t* lags_16x16x3,
    cudaStream_t stream)
{
    if (!g_attn.initialized || !g_attn.d_batch_tree_meta || num_seqs < 1 || num_seqs > 16) return -1;
    SparkBatchTreeMeta16 bm{};
    bm.n = num_seqs;
    for (int s = 0; s < num_seqs; ++s) {
        SparkTreeMeta16& meta = bm.m[s];
        int M = (ms && ms[s] >= 1 && ms[s] <= 16) ? ms[s] : 16;
        int it = (is_tree && is_tree[s] != 0) ? 1 : 0;
        meta.is_tree = it;
        meta.skip_state_write = skip_state_write;
        meta.M = M;
        if (it && depths_16x16 && anc_16x16 && lags_16x16x3) {
            std::memcpy(meta.depth, depths_16x16 + s * 16, M);
            std::memcpy(meta.anc_mask, anc_16x16 + s * 16, M * sizeof(uint16_t));
            std::memcpy(meta.conv_lags, lags_16x16x3 + s * 48, M * 3);
        } else {
            for (int i = 0; i < M; ++i) {
                meta.depth[i] = (int8_t)i;
                meta.anc_mask[i] = (uint16_t)((1u << (i + 1)) - 1u);
                meta.conv_lags[i][0] = (int8_t)(i - 1);
                meta.conv_lags[i][1] = (int8_t)(i - 2);
                meta.conv_lags[i][2] = (int8_t)(i - 3);
            }
        }
    }
    k_set_batch_tree_meta16<<<1, 16, 0, stream>>>(g_attn.d_batch_tree_meta, bm);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_batch_tree_conv1d_static_bf16(
    void* states, const int32_t* seq_starts, const int32_t* slot_ids, const void* weight,
    const void* x, void* out, void* save_x, int num_seqs, int H, cudaStream_t stream)
{
    if (!g_attn.initialized || num_seqs < 1 || num_seqs > 16 || H <= 0) return -1;
    k_batch_tree_conv1d_static_bf16<<<dim3((H + 255) / 256, num_seqs), 256, 0, stream>>>(
        (__nv_bfloat16*)states, seq_starts, slot_ids, (const __nv_bfloat16*)weight,
        (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (__nv_bfloat16*)save_x,
        g_attn.d_batch_tree_meta, num_seqs, H);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_batch_tree_conv1d_dyn_bf16(
    void* states, const int32_t* seq_starts, const int32_t* slot_ids, const void* weight, const void* dyn_w,
    const void* x, void* out, void* save_x, int num_seqs, int H, int head_dim, cudaStream_t stream)
{
    if (!g_attn.initialized || num_seqs < 1 || num_seqs > 16 || H <= 0) return -1;
    k_batch_tree_conv1d_dyn_bf16<<<dim3((H + 255) / 256, num_seqs), 256, 0, stream>>>(
        (__nv_bfloat16*)states, seq_starts, slot_ids, (const __nv_bfloat16*)weight, (const __nv_bfloat16*)dyn_w,
        (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (__nv_bfloat16*)save_x,
        g_attn.d_batch_tree_meta, num_seqs, H, head_dim);
    return (int)cudaGetLastError();
}

extern "C" int spark_plug_batch_tree_conv1d_residual_add_bf16(
    void* states, const int32_t* seq_starts, const int32_t* slot_ids, const void* weight,
    const void* x, const void* addend, const void* partial, void* dst, void* save_x,
    int num_seqs, int H, cudaStream_t stream)
{
    if (!g_attn.initialized || num_seqs < 1 || num_seqs > 16 || H <= 0) return -1;
    k_batch_tree_conv1d_residual_add_bf16<<<dim3((H + 255) / 256, num_seqs), 256, 0, stream>>>(
        (__nv_bfloat16*)states, seq_starts, slot_ids, (const __nv_bfloat16*)weight,
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)addend, (const __nv_bfloat16*)partial,
        (__nv_bfloat16*)dst, (__nv_bfloat16*)save_x,
        g_attn.d_batch_tree_meta, num_seqs, H);
    return (int)cudaGetLastError();
}
