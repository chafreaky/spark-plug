// Modified for spark-plug from Frankengine @ 21e4cc48 (Apache-2.0). See THIRD_PARTY_NOTICES.md.
#include "model/dflash2.h"
#ifdef INGINE_HAS_MEGAKERNEL
#include "kernels/megakernel/megakernel.h"
namespace ingine::kernels::mega {
void draft_with_workspace(const Draft&, float* scratch, cudaStream_t);
}
#endif
#include "model/dflash2_env.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/batch/dense.h"
#include "kernels/dense/dense.h"
#include "kernels/draft/dflash2_selector.h"
#include "kernels/draft/gemm.h"
#include "kernels/draft/draft.h"
#include "kernels/draft/shortlist.h"
#include "kernels/head/nvfp4_head.h"

#include <math_constants.h>
#include <mma.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ingine::model {
namespace {
using Bf = __nv_bfloat16;
namespace head = kernels::head;
namespace batch = kernels::batch;
namespace draft = kernels::draft;
constexpr int H = 2304, I = 6912, Q = 4096, KV = 1024, W = 2048;
constexpr int D = 128, QHeads = Q / D, KVHeads = KV / D;
// Existing FP8 and NVFP4 projection kernels both support this input width.
constexpr int PaddedProjectionK = 2048;
static_assert(Q / 4 <= PaddedProjectionK && I / 4 <= PaddedProjectionK && I / 8 % 32 == 0);
constexpr int Group = 16, Groups = H / Group, Coefficients = 4 * Groups;
constexpr int CommitBatch = 128, Threads = 128, LayerCount = 5;
constexpr int DefaultBlock = DFlash2::block, WideBlock = 16;
static_assert(DefaultBlock == 8 && Coefficients == 576 && Coefficients % 16 == 0 && (KV / 8) % 16 == 0);
constexpr int Rank = 256, Vocabulary = 201024, AttentionTile = 128;

__host__ __device__ constexpr bool short_attention(int position, int width = DefaultBlock) {
  return position + width <= AttentionTile;
}

int checkpoint_block_size(const std::filesystem::path& path, const SafetensorsModel& model) {
  const auto config = (std::filesystem::is_directory(path) ? path : path.parent_path()) / "config.json";
  int width = 0;
  auto set_width = [&](int value) {
    if (value != DefaultBlock && value != WideBlock)
      throw std::invalid_argument("DFlash2 block_size must be 8 or 16");
    if (width && width != value)
      throw std::invalid_argument("DFlash2 checkpoint has conflicting block_size values");
    width = value;
  };
  if (std::ifstream in(config); in) {
    const auto json = nlohmann::json::parse(in);
    auto check_block = [&](const nlohmann::json& obj) {
      if (auto value = obj.find("block_size"); value != obj.end()) {
        if (!value->is_number_integer() || (*value != DefaultBlock && *value != WideBlock))
          throw std::invalid_argument("DFlash2 block_size must be the integer 8 or 16");
        set_width(value->get<int>());
      }
    };
    check_block(json);
    if (auto dc = json.find("dflash_config"); dc != json.end() && dc->is_object())
      check_block(*dc);
  }
  for (const auto& file : model.files()) {
    const auto value = file->metadata().find("block_size");
    if (value == file->metadata().end()) continue;
    int parsed = 0;
    const auto* end = value->second.data() + value->second.size();
    const auto result = std::from_chars(value->second.data(), end, parsed);
    if (result.ec != std::errc{} || result.ptr != end)
      throw std::invalid_argument("DFlash2 block_size metadata must be an integer");
    set_width(parsed);
  }
  return width ? width : DefaultBlock;
}

std::array<float, LayerCount> checkpoint_layer_rope_thetas(const std::filesystem::path& path) {
  std::array<float, LayerCount> thetas{};
  thetas.fill(10000.f);
  const auto config = (std::filesystem::is_directory(path) ? path : path.parent_path()) / "config.json";
  std::ifstream in(config);
  if (!in) return thetas;
  const auto json = nlohmann::json::parse(in);
  float base_theta = 10000.f;
  if (auto rp = json.find("rope_parameters"); rp != json.end() && rp->is_object()) {
    if (auto rt = rp->find("rope_theta"); rt != rp->end() && rt->is_number())
      base_theta = rt->get<float>();
  } else if (auto rt = json.find("rope_theta"); rt != json.end() && rt->is_number()) {
    base_theta = rt->get<float>();
  }
  thetas.fill(base_theta);
  if (auto gc = json.find("dflash_global_config"); gc != json.end() && gc->is_object()) {
    float g_theta = base_theta;
    if (auto gt = gc->find("global_rope_theta"); gt != gc->end() && gt->is_number())
      g_theta = gt->get<float>();
    if (auto gl = gc->find("global_layers"); gl != gc->end() && gl->is_array()) {
      for (const auto& idx : *gl) {
        if (idx.is_number_integer()) {
          const int i = idx.get<int>();
          if (i >= 0 && i < LayerCount) thetas[i] = g_theta;
        }
      }
    }
  }
  return thetas;
}

float checkpoint_loop_hblend(const std::filesystem::path& path) {
  const auto config = (std::filesystem::is_directory(path) ? path : path.parent_path()) / "config.json";
  std::ifstream in(config);
  if (!in) return 1.f;
  const auto json = nlohmann::json::parse(in);
  if (auto lc = json.find("loop_controller"); lc != json.end() && lc->is_object()) {
    if (auto hb = lc->find("h_blend"); hb != lc->end() && hb->is_number())
      return std::clamp(hb->get<float>(), 0.f, 1.f);
  }
  return 1.f;
}

bool enabled_by_default(const char* name) {
  const char* value = std::getenv(name);
  return !value || std::string_view(value) != "0";
}

bool batch_head_requested() {
  const char* value = std::getenv("INGINE_DFLASH2_FUSED_HEAD");
  return value && std::string_view(value) == "1";
}

bool small_head_enabled() {
  const char* value = std::getenv("INGINE_DFLASH2_GEMV_TOPK");
  // Opt-in (=1): uses 62 regs vs 44 on Split=6 GEMV (+61 us on 48-SM GB10); keep for high-SM GPU A/B.
  return !std::getenv("INKLING_DFLASH2_DUMP") && !batch_head_requested() &&
         value && std::string_view(value) == "1";
}

__device__ __forceinline__ void normalize_row(const Bf* x, const Bf* weight, int width, int position,
                                               Bf* out, float* sums, float rope_theta = 10000.f) {
  const int lane = threadIdx.x;
  float sum = 0;
  for (int i = lane; i < width; i += Threads) {
    const float value = __bfloat162float(x[i]);
    sum += value * value;
  }
  sums[lane] = sum;
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (lane < stride) sums[lane] += sums[lane + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sums[0] / width + 1e-6f);
  if (position < 0) {
    for (int i = lane; i < width; i += Threads)
      out[i] = __float2bfloat16(__bfloat162float(x[i]) * scale * __bfloat162float(weight[i]));
  } else {
    const int other = (lane + D / 2) % D;
    const float value = __bfloat162float(__float2bfloat16(__bfloat162float(x[lane]) * scale *
                                                        __bfloat162float(weight[lane])));
    const float pair = __bfloat162float(__float2bfloat16(__bfloat162float(x[other]) * scale *
                                                       __bfloat162float(weight[other])));
    float sine, cosine;
    sincosf(position * powf(rope_theta, -2.f * (lane % (D / 2)) / D), &sine, &cosine);
    out[lane] = __float2bfloat16(value * cosine + (lane < D / 2 ? -pair : pair) * sine);
  }
}

__global__ void normalize(const Bf* x, const Bf* weight, int width, int heads,
                          int position, Bf* out, int ring, const int* device_position = nullptr,
                          float rope_theta = 10000.f) {
  __shared__ float sums[Threads];
  if (device_position) position = *device_position;
  const int row = blockIdx.x / heads;
  const int head_idx = blockIdx.x % heads;
  const int slot = ring ? (position + row) % ring : row;
  normalize_row(x + blockIdx.x * width, weight, width, position < 0 ? position : position + row,
                out + (slot * heads + head_idx) * width, sums, rope_theta);
}

using Bf2 = __nv_bfloat162;
constexpr int Warp = 32, Warps = Threads / Warp, VectorWidth = 8;
static_assert(Warps == 4 && H % VectorWidth == 0 && (I / 8) % VectorWidth == 0 &&
              (Q / 8) % VectorWidth == 0 && PaddedProjectionK % VectorWidth == 0);

__device__ __forceinline__ Bf2 bf16_pair(unsigned bits) {
  return __nv_bfloat162_raw{static_cast<unsigned short>(bits),
                          static_cast<unsigned short>(bits >> 16)};
}

__device__ __forceinline__ unsigned pair_bits(Bf2 pair) {
  const __nv_bfloat162_raw raw = pair;
  return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

__device__ __forceinline__ float warp_sum(float sum) {
#pragma unroll
  for (int offset = Warp / 2; offset; offset /= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, offset);
  return sum;
}

__device__ __forceinline__ float hidden_rms_scale(float sum, float* warp_sums) {
  const int lane = threadIdx.x % Warp;
  sum = warp_sum(sum);
  if (!lane) warp_sums[threadIdx.x / Warp] = sum;
  __syncthreads();
  sum = (warp_sums[0] + warp_sums[2]) + (warp_sums[1] + warp_sums[3]);
  return rsqrtf(sum / H + 1e-6f);
}

__device__ __forceinline__ float add_squares(float sum, unsigned bits) {
  const float2 x = __bfloat1622float2(bf16_pair(bits));
  return (sum + x.x * x.x) + x.y * x.y;
}

__device__ __forceinline__ Bf2 normalize_pair(float2 x, Bf2 weight, float scale) {
  const float2 w = __bfloat1622float2(weight);
  return __floats2bfloat162_rn(x.x * scale * w.x, x.y * scale * w.y);
}

__device__ __forceinline__ unsigned normalize_pair_bits(unsigned x, unsigned weight, float scale) {
  return pair_bits(normalize_pair(__bfloat1622float2(bf16_pair(x)), bf16_pair(weight), scale));
}

// 10000^(-2i/D), rounded to FP32. Each lane reads the frequencies for a pair.
__device__ constexpr float RopeInvFreq[D / 2] = {
  1.00000000f, 0.865964353f, 0.749894202f, 0.649381638f, 0.562341332f, 0.486967534f, 0.421696514f, 0.365174115f,
  0.316227764f, 0.273841977f, 0.237137377f, 0.205352500f, 0.177827939f, 0.153992653f, 0.133352146f, 0.115478195f,
  0.100000001f, 0.0865964293f, 0.0749894232f, 0.0649381652f, 0.0562341325f, 0.0486967526f, 0.0421696492f, 0.0365174115f,
  0.0316227749f, 0.0273841955f, 0.0237137377f, 0.0205352511f, 0.0177827943f, 0.0153992651f, 0.0133352140f, 0.0115478197f,
  0.00999999978f, 0.00865964312f, 0.00749894232f, 0.00649381615f, 0.00562341325f, 0.00486967526f, 0.00421696482f, 0.00365174119f,
  0.00316227763f, 0.00273841969f, 0.00237137382f, 0.00205352507f, 0.00177827943f, 0.00153992651f, 0.00133352145f, 0.00115478202f,
  0.00100000005f, 0.000865964335f, 0.000749894185f, 0.000649381604f, 0.000562341302f, 0.000486967532f, 0.000421696517f, 0.000365174114f,
  0.000316227757f, 0.000273841957f, 0.000237137370f, 0.000205352510f, 0.000177827940f, 0.000153992660f, 0.000133352150f, 0.000115478200f,
};

// 1000000^(-2i/D), rounded to FP32 (for t5a global attention layers).
__device__ constexpr float RopeInvFreq1M[D / 2] = {
  1.0f, 0.805842188f, 0.649381632f, 0.523299115f, 0.421696503f, 0.339820833f, 0.273841963f, 0.220673407f, 0.177827941f, 0.143301257f, 0.115478198f, 0.0930572041f, 0.0749894209f, 0.060429639f, 0.0486967525f, 0.0392418976f, 0.0316227766f, 0.0254829675f, 0.0205352503f, 0.016548171f, 0.0133352143f, 0.0107460783f, 0.00865964323f, 0.00697830585f, 0.00562341325f, 0.00453158364f, 0.00365174127f, 0.00294272718f, 0.00237137371f, 0.00191095297f, 0.00153992653f, 0.00124093776f, 0.001f, 0.000805842188f, 0.000649381632f, 0.000523299115f, 0.000421696503f, 0.000339820833f, 0.000273841963f, 0.000220673407f, 0.000177827941f, 0.000143301257f, 0.000115478198f, 9.30572041e-05f, 7.49894209e-05f, 6.0429639e-05f, 4.86967525e-05f, 3.92418976e-05f, 3.16227766e-05f, 2.54829675e-05f, 2.05352503e-05f, 1.6548171e-05f, 1.33352143e-05f, 1.07460783e-05f, 8.65964323e-06f, 6.97830585e-06f, 5.62341325e-06f, 4.53158364e-06f, 3.65174127e-06f, 2.94272718e-06f, 2.37137371e-06f, 1.91095297e-06f, 1.53992653e-06f, 1.24093776e-06f
};

__device__ __forceinline__ void normalize_head_row(const Bf* x, const Bf* weight, int position, Bf* out,
                                                   float rope_theta = 10000.f) {
  constexpr int Half = D / 4;  // number of BF16 pairs in each rotary half
  const int lane = threadIdx.x;
  const auto* src = reinterpret_cast<const Bf2*>(x);
  const auto* w = reinterpret_cast<const Bf2*>(weight);
  auto* dst = reinterpret_cast<Bf2*>(out);
  const float2 a = __bfloat1622float2(src[lane]);
  const float2 b = __bfloat1622float2(src[lane + Half]);
  // Target the same reduction tree as normalize_row: stride 64 first,
  // then reduce even and odd channels independently before adding them.
  const float even = __fadd_rn(__fmul_rn(a.x, a.x), __fmul_rn(b.x, b.x));
  const float odd = __fadd_rn(__fmul_rn(a.y, a.y), __fmul_rn(b.y, b.y));
  const float scale = rsqrtf((warp_sum(even) + warp_sum(odd)) / D + 1e-6f);
  const Bf2 norm_a = normalize_pair(a, w[lane], scale);
  const Bf2 norm_b = normalize_pair(b, w[lane + Half], scale);
  if (position < 0) {
    dst[lane] = norm_a;
    dst[lane + Half] = norm_b;
    return;
  }
  // Round both normalized halves to BF16 before rotating, as in normalize_row.
  const float2 u = __bfloat1622float2(norm_a), v = __bfloat1622float2(norm_b);
  float s0, c0, s1, c1;
  float f0, f1;
  if (rope_theta == 10000.f) {
    f0 = RopeInvFreq[2 * lane];
    f1 = RopeInvFreq[2 * lane + 1];
  } else if (rope_theta == 1000000.f) {
    f0 = RopeInvFreq1M[2 * lane];
    f1 = RopeInvFreq1M[2 * lane + 1];
  } else {
    f0 = powf(rope_theta, -2.f * (2 * lane) / D);
    f1 = powf(rope_theta, -2.f * (2 * lane + 1) / D);
  }
  sincosf(position * f0, &s0, &c0);
  sincosf(position * f1, &s1, &c1);
  dst[lane] = __floats2bfloat162_rn(u.x * c0 + (-v.x) * s0, u.y * c1 + (-v.y) * s1);
  dst[lane + Half] = __floats2bfloat162_rn(v.x * c0 + u.x * s0, v.y * c1 + u.y * s1);
}

__global__ void normalize_head(const Bf* x, const Bf* weight, int heads, int position,
                               Bf* out, int ring, const int* device_position, float rope_theta = 10000.f) {
  if (device_position) position = *device_position;
  const int row = blockIdx.x / heads;
  const int head = blockIdx.x % heads;
  const int slot = ring ? (position + row) % ring : row;
  normalize_head_row(x + blockIdx.x * D, weight, position < 0 ? position : position + row,
                     out + (slot * heads + head) * D, rope_theta);
}

// Copy the selected verify taps to a fixed input and zero the uncommitted
// rows for the block-wide FP8 projection.
__global__ void stage_commit(draft::RoundInputs round, Bf* taps, int start, int* position) {
  const int count = *round.accepted + 1;
  const int m = *round.m;
  const int row = blockIdx.x;
  int index = 0;
  while (index < round.nwidths && round.widths[index] != m) ++index;
  if (index == round.nwidths) return;
  const auto* src = reinterpret_cast<const uint4*>(round.taps[index]);
  auto* dst = reinterpret_cast<uint4*>(taps);
  constexpr int Vectors = 4 * H / 8;
  for (int i = threadIdx.x; i < Vectors; i += blockDim.x)
    dst[row * Vectors + i] = row < count ? src[row * Vectors + i] : make_uint4(0, 0, 0, 0);
  if (row == 0 && threadIdx.x == 0) *position = start;
}

__global__ void select_commit_count(const int* accepted, cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, *accepted);
}

struct CommitRing {
  Bf* keys;
  Bf* values;
  const Bf* knorm;
  float rope_theta;
};

struct CommitRings {
  CommitRing layer[LayerCount];
};

template<bool Fast>
__device__ __forceinline__ void store_commit_head(const Bf* key, const Bf* value, CommitRing ring,
                                                  int destination, int pos, Bf* undo_keys,
                                                  Bf* undo_values, int undo_offset) {
  Bf* key_slot = ring.keys + destination;
  Bf* value_slot = ring.values + destination;
  const int lane = threadIdx.x;
  if constexpr (Fast) {
    if (lane < D / VectorWidth) {
      if (pos >= W && undo_keys) {
        reinterpret_cast<uint4*>(undo_keys + undo_offset)[lane] = reinterpret_cast<const uint4*>(key_slot)[lane];
        reinterpret_cast<uint4*>(undo_values + undo_offset)[lane] = reinterpret_cast<const uint4*>(value_slot)[lane];
      }
      reinterpret_cast<uint4*>(value_slot)[lane] = reinterpret_cast<const uint4*>(value)[lane];
    }
    __syncwarp();  // All lanes must finish saving the old key before normalization overwrites it.
    normalize_head_row(key, ring.knorm, pos, key_slot, ring.rope_theta);
  } else {
    if (pos >= W && undo_keys) {
      undo_keys[undo_offset + lane] = key_slot[lane];
      undo_values[undo_offset + lane] = value_slot[lane];
    }
    value_slot[lane] = value[lane];
    __shared__ float sums[Threads];
    normalize_row(key, ring.knorm, D, pos, key_slot, sums, ring.rope_theta);
  }
}

template<bool Fast>
__global__ void store_commit(const Bf* keys, const Bf* values, CommitRing ring, int kv_heads,
                             const int* position, const int* accepted, Bf* undo_keys, Bf* undo_values) {
  const int row = blockIdx.x / kv_heads, head = blockIdx.x % kv_heads;
  if (row > *accepted) return;
  const int pos = *position + row;
  const int source = (row * kv_heads + head) * D;
  store_commit_head<Fast>(keys + source, values + source, ring, (pos % W * kv_heads + head) * D,
                          pos, undo_keys, undo_values, source);
}

template<bool Fast>
__global__ void store_commit_all_fast(const Bf* kv, const __grid_constant__ CommitRings rings,
                                      int heads, int start,
                                      const int* device_start, const int* accepted, Bf* undo, int block) {
  const int row = blockIdx.x / heads, head = blockIdx.x % heads, layer = blockIdx.y;
  if (accepted && row > *accepted) return;
  const int pos = (device_start ? *device_start : start) + row;
  const int width = heads * D;
  const Bf* key = kv + (row * LayerCount + layer) * 2 * width + head * D;
  Bf* old_keys = undo ? undo + layer * 2 * block * width : nullptr;
  store_commit_head<Fast>(key, key + width, rings.layer[layer], (pos % W * heads + head) * D, pos,
                          old_keys, old_keys ? old_keys + block * width : nullptr, row * width + head * D);
}

__global__ void undo_commit(Bf* keys, Bf* values, const Bf* undo_keys, const Bf* undo_values,
                            int start, int kv_dim) {
  const int row = blockIdx.x;
  const int pos = start + row;
  if (pos < W) return;
  const int stride = kv_dim / 8, slot = pos % W;
  for (int i = threadIdx.x; i < stride; i += blockDim.x) {
    reinterpret_cast<uint4*>(keys)[slot * stride + i] = reinterpret_cast<const uint4*>(undo_keys)[row * stride + i];
    reinterpret_cast<uint4*>(values)[slot * stride + i] = reinterpret_cast<const uint4*>(undo_values)[row * stride + i];
  }
}

__global__ void normalize_qkv(const Bf* qkv, const Bf* qnorm, const Bf* knorm, int q_heads,
                              int kv_heads, int position, const int* device_position,
                              Bf* q, Bf* k, Bf* v, float rope_theta = 10000.f) {
  __shared__ float sums[Threads];
  if (device_position) position = *device_position;
  const int heads = q_heads + 2 * kv_heads;
  const int row = blockIdx.x / heads;
  const int head = blockIdx.x % heads;
  const Bf* src = qkv + blockIdx.x * D;
  if (head < q_heads) {
    normalize_row(src, qnorm, D, position + row, q + (row * q_heads + head) * D, sums, rope_theta);
  } else if (head < q_heads + kv_heads) {
    normalize_row(src, knorm, D, position + row, k + (row * kv_heads + head - q_heads) * D, sums, rope_theta);
  } else {
    v[(row * kv_heads + head - q_heads - kv_heads) * D + threadIdx.x] = src[threadIdx.x];
  }
}

__global__ void normalize_qkv_fast(const Bf* qkv, const Bf* qnorm, const Bf* knorm, int q_heads,
                                   int kv_heads, int position, const int* device_position,
                                   Bf* q, Bf* k, Bf* v, float rope_theta = 10000.f) {
  if (device_position) position = *device_position;
  const int heads = q_heads + 2 * kv_heads;
  const int row = blockIdx.x / heads, head = blockIdx.x % heads;
  const Bf* src = qkv + blockIdx.x * D;
  if (head < q_heads) {
    normalize_head_row(src, qnorm, position + row, q + (row * q_heads + head) * D, rope_theta);
  } else if (head < q_heads + kv_heads) {
    normalize_head_row(src, knorm, position + row, k + (row * kv_heads + head - q_heads) * D, rope_theta);
  } else if (threadIdx.x < D / VectorWidth) {
    auto* dst = reinterpret_cast<uint4*>(v + (row * kv_heads + head - q_heads - kv_heads) * D);
    dst[threadIdx.x] = reinterpret_cast<const uint4*>(src)[threadIdx.x];
  }
}

__global__ void convolution(const Bf* x, const Bf* coeff, const Bf* base, int part,
                            Bf* out, bool residual) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= H) return;
  coeff += row * Coefficients + part * 2 * Groups + col / Group;
  base += part * 2 * H + col;
  const int index = row * H + col;
  const Bf a = __hadd(base[0], coeff[0]);
  const Bf b = __hadd(base[H], coeff[Groups]);
  const Bf shifted = row ? x[index - H] : __float2bfloat16(0.f);
  const Bf value = __hadd_rn(__hmul_rn(a, x[index]), __hmul_rn(b, shifted));
  out[index] = residual ? __hadd(out[index], value) : value;
}

__device__ __forceinline__ unsigned residual_pair(unsigned x, unsigned current, unsigned shifted,
                                                   unsigned a, unsigned b, Bf2 ca, Bf2 cb) {
  const Bf2 ac = __hadd2(bf16_pair(a), ca), bc = __hadd2(bf16_pair(b), cb);
  const Bf2 update = __hadd2_rn(__hmul2_rn(ac, bf16_pair(current)),
                                 __hmul2_rn(bc, bf16_pair(shifted)));
  return pair_bits(__hadd2(bf16_pair(x), update));
}

template <bool Residual>
__device__ __forceinline__ void normalize_hidden_row(const Bf* x, const Bf* weight, Bf* out,
                                                    float* warp_sums, const Bf* projection = nullptr,
                                                    const Bf* coeff = nullptr, const Bf* base = nullptr,
                                                    Bf* residual_out = nullptr) {
  constexpr int Vectors = H / VectorWidth;
  constexpr int Loads = (Vectors + Threads - 1) / Threads;
  const int tid = threadIdx.x;
  const auto* input = reinterpret_cast<const uint4*>(x);
  const auto* weights = reinterpret_cast<const uint4*>(weight);
  auto* output = reinterpret_cast<uint4*>(out);
  uint4 values[Loads];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < Loads; ++i) {
    const int col = tid + i * Threads;
    if (col >= Vectors) break;
    uint4 value = input[col];
    if constexpr (Residual) {
      const auto* projected = reinterpret_cast<const uint4*>(projection);
      const uint4 current = projected[col];
      const uint4 shifted = blockIdx.x ? projected[col - Vectors] : make_uint4(0, 0, 0, 0);
      const uint4 a = reinterpret_cast<const uint4*>(base)[col];
      const uint4 b = reinterpret_cast<const uint4*>(base + H)[col];
      const int group = col * VectorWidth / Group;
      const Bf2 ca = __bfloat162bfloat162(coeff[group]);
      const Bf2 cb = __bfloat162bfloat162(coeff[Groups + group]);
      value = make_uint4(residual_pair(value.x, current.x, shifted.x, a.x, b.x, ca, cb),
                          residual_pair(value.y, current.y, shifted.y, a.y, b.y, ca, cb),
                          residual_pair(value.z, current.z, shifted.z, a.z, b.z, ca, cb),
                          residual_pair(value.w, current.w, shifted.w, a.w, b.w, ca, cb));
      reinterpret_cast<uint4*>(residual_out)[col] = value;
    }
    values[i] = value;
    sum = add_squares(sum, value.x);
    sum = add_squares(sum, value.y);
    sum = add_squares(sum, value.z);
    sum = add_squares(sum, value.w);
  }
  const float scale = hidden_rms_scale(sum, warp_sums);
#pragma unroll
  for (int i = 0; i < Loads; ++i) {
    const int col = tid + i * Threads;
    if (col >= Vectors) break;
    const uint4 value = values[i], w = weights[col];
    output[col] = make_uint4(normalize_pair_bits(value.x, w.x, scale),
                             normalize_pair_bits(value.y, w.y, scale),
                             normalize_pair_bits(value.z, w.z, scale),
                             normalize_pair_bits(value.w, w.w, scale));
  }
}

__global__ void normalize_hidden(const Bf* x, const Bf* weight, Bf* out) {
  __shared__ float warp_sums[Warps];
  const int offset = blockIdx.x * H;
  normalize_hidden_row<false>(x + offset, weight, out + offset, warp_sums);
}

// For M=8 dense::embed uses 64 threads, four FP32 partials per thread, and
// a BF16 rounding boundary before the draft's own 128-thread RMSNorm.
__global__ void embed_and_pre_norm(const int64_t* ids, const Bf* table, const float* embed_weight,
                                   const Bf* pre_weight, Bf* x, Bf* normed) {
  constexpr int EmbedThreads = 64, Loads = H / (4 * EmbedThreads);
  static_assert(H % (4 * EmbedThreads) == 0 && Threads >= EmbedThreads);
  __shared__ uint4 embedded[H / VectorWidth];
  __shared__ float upper[Warp], inverse, warp_sums[Warps];
  const int tid = threadIdx.x, row = blockIdx.x;
  const auto* input = reinterpret_cast<const uint2*>(table + std::size_t(ids[row]) * H);
  uint2 raw[Loads];
  float sum = 0.f;
  if (tid < EmbedThreads) {
    float4 acc{};
#pragma unroll
    for (int i = 0; i < Loads; ++i) {
      raw[i] = input[tid + i * EmbedThreads];
      const float2 a = __bfloat1622float2(bf16_pair(raw[i].x)), b = __bfloat1622float2(bf16_pair(raw[i].y));
      acc.x = __fadd_rn(acc.x, __fmul_rn(a.x, a.x));
      acc.y = __fadd_rn(acc.y, __fmul_rn(a.y, a.y));
      acc.z = __fadd_rn(acc.z, __fmul_rn(b.x, b.x));
      acc.w = __fadd_rn(acc.w, __fmul_rn(b.y, b.y));
    }
    sum = __fadd_rn(__fadd_rn(__fadd_rn(acc.x, acc.y), acc.z), acc.w);
    if (tid >= Warp) upper[tid - Warp] = sum;
  }
  __syncthreads();
  if (tid < Warp) {
    sum = __fadd_rn(sum, upper[tid]);
#pragma unroll
    for (int d = Warp / 2; d; d /= 2) sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, d));
    if (!tid) inverse = rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / H), 1e-6f));
  }
  __syncthreads();
  if (tid < EmbedThreads) {
#pragma unroll
    for (int i = 0; i < Loads; ++i) {
      const int col = tid + i * EmbedThreads;
      const float4 w = reinterpret_cast<const float4*>(embed_weight)[col];
      const float2 a = __bfloat1622float2(bf16_pair(raw[i].x)), b = __bfloat1622float2(bf16_pair(raw[i].y));
      const uint2 value = make_uint2(
          pair_bits(__floats2bfloat162_rn(__fmul_rn(__fmul_rn(a.x, inverse), w.x),
                                          __fmul_rn(__fmul_rn(a.y, inverse), w.y))),
          pair_bits(__floats2bfloat162_rn(__fmul_rn(__fmul_rn(b.x, inverse), w.z),
                                          __fmul_rn(__fmul_rn(b.y, inverse), w.w))));
      reinterpret_cast<uint2*>(x + row * H)[col] = value;
      reinterpret_cast<uint2*>(embedded)[col] = value;
    }
  }
  __syncthreads();
  normalize_hidden_row<false>(reinterpret_cast<const Bf*>(embedded), pre_weight, normed + row * H, warp_sums);
}

__global__ void residual_conv_and_norm(const Bf* projection, const Bf* coeff, const Bf* base,
                                       const Bf* weight, Bf* x, Bf* out) {
  __shared__ float warp_sums[Warps];
  const int row = blockIdx.x;
  const int offset = row * H;
  normalize_hidden_row<true>(x + offset, weight, out + offset, warp_sums, projection + offset,
                            coeff + row * Coefficients + 2 * Groups, base + 2 * H, x + offset);
}

template <bool Fused>
__global__ void swiglu(const Bf* gate, const Bf* up, int width, Bf* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = Fused ? i + i / width * width : i;
  const float x = __bfloat162float(gate[j]);
  out[i] = __hmul(__float2bfloat16(x / (1.f + expf(-x))), up[j]);
}

__device__ __forceinline__ unsigned swiglu_pair(unsigned gate, unsigned up) {
  const float2 x = __bfloat1622float2(bf16_pair(gate));
  const Bf2 silu = __floats2bfloat162_rn(x.x / (1.f + expf(-x.x)), x.y / (1.f + expf(-x.y)));
  return pair_bits(__hmul2(silu, bf16_pair(up)));
}

constexpr int SwigluThreads = 64;

template <bool Fused>
__global__ void swiglu_fast(const Bf* gate, const Bf* up, int width, Bf* out, int block) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= block * width) return;
  const int j = Fused ? i + i / width * width : i;
  const uint4 g = reinterpret_cast<const uint4*>(gate)[j];
  const uint4 u = reinterpret_cast<const uint4*>(up)[j];
  reinterpret_cast<uint4*>(out)[i] = make_uint4(swiglu_pair(g.x, u.x), swiglu_pair(g.y, u.y),
                                               swiglu_pair(g.z, u.z), swiglu_pair(g.w, u.w));
}

__global__ void convert(const float* x, Bf* out, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) out[i] = __float2bfloat16(x[i]);
}

__global__ void widen(const Bf* x, float* out, int size) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) out[i] = __bfloat162float(x[i]);
}

// One CTA per query. Warp-cooperative dot products followed by a stable
// softmax and a channel-parallel value reduction.
template <int LocalQHeads, int LocalKVHeads, int Block = DefaultBlock>
__global__ void attend(const Bf* query, const Bf* ring_k, const Bf* ring_v,
                       const Bf* block_k, const Bf* block_v, int position, Bf* out,
                       const int* device_position = nullptr, bool only_short = false) {
  constexpr int LocalKV = LocalKVHeads * D;
  if (device_position) position = *device_position;
  if (only_short && !short_attention(position, Block)) return;
  __shared__ float scores[W + Block];
  __shared__ float reductions[Threads];
  const int tid = threadIdx.x;
  const int qrow = blockIdx.x / LocalQHeads;
  const int kvhead = (blockIdx.x % LocalQHeads) / (LocalQHeads / LocalKVHeads);
  const int begin = max(0, position + qrow - W + 1);
  const int count = position + Block - begin;
  query += blockIdx.x * D;
  for (int i = tid / 32; i < count; i += Threads / 32) {
    const int pos = begin + i;
    const Bf* key = (pos < position ? ring_k + (pos % W) * LocalKV : block_k + (pos - position) * LocalKV)
                   + kvhead * D;
    float dot = 0;
    for (int j = tid % 32; j < D; j += 32)
      dot += __bfloat162float(query[j]) * __bfloat162float(key[j]);
    for (int offset = 16; offset; offset /= 2)
      dot += __shfl_down_sync(0xffffffff, dot, offset);
    if (tid % 32 == 0) scores[i] = dot * rsqrtf(float(D));
  }
  __syncthreads();
  float local_max = -CUDART_INF_F;
  for (int i = tid; i < count; i += Threads) local_max = fmaxf(local_max, scores[i]);
  reductions[tid] = local_max;
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (tid < stride) reductions[tid] = fmaxf(reductions[tid], reductions[tid + stride]);
    __syncthreads();
  }
  const float peak = reductions[0];
  __syncthreads();
  float sum = 0;
  for (int i = tid; i < count; i += Threads) {
    scores[i] = expf(scores[i] - peak);
    sum += scores[i];
  }
  reductions[tid] = sum;
  __syncthreads();
  for (int stride = Threads / 2; stride; stride /= 2) {
    if (tid < stride) reductions[tid] += reductions[tid + stride];
    __syncthreads();
  }
  float value = 0;
  for (int i = 0; i < count; ++i) {
    const int pos = begin + i;
    const Bf* row = pos < position ? ring_v + (pos % W) * LocalKV : block_v + (pos - position) * LocalKV;
    value += scores[i] * __bfloat162float(row[kvhead * D + tid]);
  }
  out[blockIdx.x * D + tid] = __float2bfloat16(value / reductions[0]);
}

// Split long windows across CTAs. Each warp streams one subset of rows
// and accumulates a local online softmax in registers.
constexpr int MaxSplits = (W + WideBlock + AttentionTile - 1) / AttentionTile;

template <int LocalQHeads, int LocalKVHeads, int Block = DefaultBlock>
__global__ void attend_split(const Bf* query, const Bf* ring_k, const Bf* ring_v,
                             const Bf* block_k, const Bf* block_v, int position,
                             float* partial, const int* device_position = nullptr) {
  constexpr int LocalKV = LocalKVHeads * D;
  if (device_position) position = *device_position;
  if (short_attention(position, Block) || int(blockIdx.y) * AttentionTile >= min(position, W - 1) + Block)
    return;
  constexpr int Warps = Threads / 32;
  __shared__ float numerators[Warps][D];
  __shared__ float peaks[Warps], sums[Warps];
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int query_idx = blockIdx.x;
  const int kvhead = (query_idx % LocalQHeads) / (LocalQHeads / LocalKVHeads);
  const int begin = max(0, position + query_idx / LocalQHeads - W + 1);
  const int first = begin + blockIdx.y * AttentionTile;
  const int end = min(first + AttentionTile, position + Block);
  float peak = -CUDART_INF_F, sum = 0.f;
  float acc[4] = {};
  const auto* q = reinterpret_cast<const __nv_bfloat162*>(query + query_idx * D);
  const float2 q0 = __bfloat1622float2(q[2 * lane]);
  const float2 q1 = __bfloat1622float2(q[2 * lane + 1]);
  for (int pos = first + warp; pos < end; pos += Warps) {
    const int offset = (pos < position ? pos % W : pos - position) * LocalKV + kvhead * D;
    const auto* k = reinterpret_cast<const __nv_bfloat162*>(
        (pos < position ? ring_k : block_k) + offset);
    const auto* v = reinterpret_cast<const __nv_bfloat162*>(
        (pos < position ? ring_v : block_v) + offset);
    const float2 k0 = __bfloat1622float2(k[2 * lane]);
    const float2 k1 = __bfloat1622float2(k[2 * lane + 1]);
    float dot = q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y;
    for (int delta = 16; delta; delta /= 2) dot += __shfl_down_sync(0xffffffff, dot, delta);
    const float score = __shfl_sync(0xffffffff, dot, 0) * rsqrtf(float(D));
    const float next = fmaxf(peak, score);
    const float carry = __expf(peak - next);
    const float weight = __expf(score - next);
    sum = sum * carry + weight;
    peak = next;
    const float2 v0 = __bfloat1622float2(v[2 * lane]);
    const float2 v1 = __bfloat1622float2(v[2 * lane + 1]);
    acc[0] = acc[0] * carry + weight * v0.x;
    acc[1] = acc[1] * carry + weight * v0.y;
    acc[2] = acc[2] * carry + weight * v1.x;
    acc[3] = acc[3] * carry + weight * v1.y;
  }
  if (lane == 0) {
    peaks[warp] = peak;
    sums[warp] = sum;
  }
  for (int i = 0; i < 4; ++i) numerators[warp][lane * 4 + i] = acc[i];
  __syncthreads();
  peak = -CUDART_INF_F;
  for (int i = 0; i < Warps; ++i) peak = fmaxf(peak, peaks[i]);
  sum = 0.f;
  float numerator = 0.f;
  for (int i = 0; i < Warps; ++i) {
    const float factor = sums[i] > 0.f ? __expf(peaks[i] - peak) : 0.f;
    sum += factor * sums[i];
    numerator += factor * numerators[i][threadIdx.x];
  }
  partial += (query_idx * MaxSplits + blockIdx.y) * (D + 2);
  partial[threadIdx.x] = numerator;
  if (threadIdx.x == 0) {
    partial[D] = peak;
    partial[D + 1] = sum;
  }
}

// Reuse each 128-bit K/V load across all 32 queries in one KV group.
constexpr int GqaTile = 32, QPerKV = QHeads / KVHeads, GqaRows = DefaultBlock * QPerKV;
constexpr int GqaSplits = (W + WideBlock + GqaTile - 1) / GqaTile;
constexpr int GqaShortRows = 16;

template <int LocalKVHeads>
__device__ __forceinline__ void stage_gqa_short(const Bf* ring, const Bf* block, int position,
                                                int head, int begin, int count, int padded, Bf* tile) {
  constexpr int Vectors = D / VectorWidth;
  auto* dst = reinterpret_cast<uint4*>(tile);
  for (int i = threadIdx.x; i < padded * Vectors; i += Threads) {
    const int row = i / Vectors;
    const int pos = begin + row;
    uint4 value = make_uint4(0, 0, 0, 0);
    if (row < count) {
      const int slot = pos < position ? pos % W : pos - position;
      const Bf* src = (pos < position ? ring : block) + (slot * LocalKVHeads + head) * D;
      value = reinterpret_cast<const uint4*>(src)[i % Vectors];
    }
    dst[i] = value;
  }
}

// Each CTA produces 16 queries from one KV group. The entire short window
// fits in one CTA, so softmax needs neither global partials nor a merge.
template <int LocalQHeads, int LocalKVHeads, int Block = DefaultBlock>
__global__ void gqa_attention_short(const Bf* query, const Bf* ring_k, const Bf* ring_v,
                                     const Bf* block_k, const Bf* block_v, int position, Bf* out,
                                     const int* device_position, bool only_short) {
  using namespace nvcuda::wmma;
  constexpr int Tile = 16, Rows = GqaShortRows, ProbStride = 2 * AttentionTile;
  static_assert(LocalQHeads / LocalKVHeads == QPerKV && Block * QPerKV % Rows == 0);
  static_assert(AttentionTile == Warps * GqaTile && D == Warps * GqaTile);
  if (device_position) position = *device_position;
  if (only_short && !short_attention(position, Block)) return;

  __shared__ __align__(32) Bf kv[AttentionTile * D];  // K during QK, V during PV
  __shared__ __align__(32) Bf q_or_probs[Rows][ProbStride];
  __shared__ __align__(32) float scores[Rows * AttentionTile];  // reused for PV output tiles
  const int tid = threadIdx.x, warp = tid / Warp, lane = tid % Warp;
  const int head = blockIdx.x, first_query = blockIdx.y * Rows;
  const int begin = max(0, position + first_query / QPerKV - W + 1);
  const int count = position + Block - begin;
  const int padded = (count + Tile - 1) / Tile * Tile;

  for (int i = tid; i < Rows * D / VectorWidth; i += Threads) {
    const int row = i / (D / VectorWidth);
    const int qr = first_query + row;
    const int qidx = qr / QPerKV * LocalQHeads + head * QPerKV + qr % QPerKV;
    const int col = i % (D / VectorWidth);
    reinterpret_cast<uint4*>(q_or_probs[row])[col] =
        reinterpret_cast<const uint4*>(query + qidx * D)[col];
  }
  stage_gqa_short<LocalKVHeads>(ring_k, block_k, position, head, begin, count, padded, kv);
  __syncthreads();

  fragment<matrix_a, Tile, Tile, Tile, Bf, row_major> a;
  fragment<matrix_b, Tile, Tile, Tile, Bf, col_major> k;
  fragment<accumulator, Tile, Tile, Tile, float> c;
  for (int t = warp * GqaTile; t < min((warp + 1) * GqaTile, padded); t += Tile) {
    fill_fragment(c, 0.f);
#pragma unroll
    for (int d = 0; d < D; d += Tile) {
      load_matrix_sync(a, &q_or_probs[0][d], ProbStride);
      load_matrix_sync(k, kv + t * D + d, D);
      mma_sync(c, a, k, c);
    }
    store_matrix_sync(scores + t, c, AttentionTile, mem_row_major);
  }
  __syncthreads();

  stage_gqa_short<LocalKVHeads>(ring_v, block_v, position, head, begin, count, padded, kv);
  for (int row = warp; row < Rows; row += Warps) {
    const int qrow = (first_query + row) / QPerKV;
    const int left = max(0, position + qrow - W + 1) - begin;
    constexpr int PerLane = AttentionTile / Warp;
    float logits[PerLane];
    float peak = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < PerLane; ++j) {
      const int i = lane + j * Warp;
      logits[j] = i >= left && i < count ? scores[row * AttentionTile + i] * rsqrtf(float(D))
                                         : -CUDART_INF_F;
      peak = fmaxf(peak, logits[j]);
    }
#pragma unroll
    for (int offset = Warp / 2; offset; offset /= 2)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, offset));
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < PerLane; ++j) {
      const int i = lane + j * Warp;
      logits[j] = i >= left && i < count ? expf(logits[j] - peak) : 0.f;
      sum += logits[j];
    }
    const float inverse_sum = 1.f / warp_sum(sum);
#pragma unroll
    for (int j = 0; j < PerLane; ++j) {
      const int i = lane + j * Warp;
      if (i >= padded) continue;
      const float prob = logits[j] * inverse_sum;
      const Bf hi = __float2bfloat16(prob);
      // Compensate for the conversion to the BF16 tensor core input.
      q_or_probs[row][i] = hi;
      q_or_probs[row][AttentionTile + i] = __float2bfloat16(prob - __bfloat162float(hi));
    }
  }
  __syncthreads();

  fragment<matrix_b, Tile, Tile, Tile, Bf, row_major> v;
  float* scratch = scores + warp * Tile * Tile;
  for (int d = warp * GqaTile; d < (warp + 1) * GqaTile; d += Tile) {
    fill_fragment(c, 0.f);
    for (int t = 0; t < padded; t += Tile) {
      load_matrix_sync(v, kv + t * D + d, D);
      load_matrix_sync(a, &q_or_probs[0][t], ProbStride);
      mma_sync(c, a, v, c);
      load_matrix_sync(a, &q_or_probs[0][AttentionTile + t], ProbStride);
      mma_sync(c, a, v, c);
    }
    store_matrix_sync(scratch, c, Tile, mem_row_major);
    __syncwarp();
    for (int i = lane; i < Rows * Tile; i += Warp) {
      const int qr = first_query + i / Tile;
      const int qidx = qr / QPerKV * LocalQHeads + head * QPerKV + qr % QPerKV;
      out[qidx * D + d + i % Tile] = __float2bfloat16(scratch[i]);
    }
    __syncwarp();
  }
}

template <int LocalQHeads, int LocalKVHeads>
__global__ void gqa_attention(const Bf* query, const Bf* ring_k, const Bf* ring_v,
                              const Bf* block_k, const Bf* block_v, int position,
                              float* partial, const int* device_position) {
  constexpr int LocalKV = LocalKVHeads * D;
  static_assert(LocalQHeads / LocalKVHeads == QPerKV);
  if (device_position) position = *device_position;
  if (short_attention(position)) return;
  using namespace nvcuda::wmma;
  __shared__ __align__(32) Bf qs[GqaRows][D], ks[GqaTile][D], vs[GqaTile][D];
  __shared__ __align__(32) float scores[GqaRows][GqaTile];
  __shared__ __align__(32) Bf probs[GqaRows][GqaTile];
  __shared__ __align__(32) float scratch[4][16][16];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int head = blockIdx.x;
  const int begin = max(0, position - W + 1);
  const int first = begin + blockIdx.y * GqaTile;
  const int end = min(first + GqaTile, position + DefaultBlock);
  if (first >= end) return;
  for (int i = tid; i < GqaTile * D / 8; i += Threads) {
    const int row = i / (D / 8), col = i % (D / 8);
    const int pos = first + row;
    const int qidx = (row / QPerKV) * LocalQHeads + head * QPerKV + row % QPerKV;
    reinterpret_cast<uint4*>(qs[row])[col] = reinterpret_cast<const uint4*>(query + qidx * D)[col];
    uint4 k = make_uint4(0, 0, 0, 0), v = k;
    if (pos < end) {
      const int off = (pos < position ? pos % W : pos - position) * LocalKV + head * D;
      k = reinterpret_cast<const uint4*>((pos < position ? ring_k : block_k) + off)[col];
      v = reinterpret_cast<const uint4*>((pos < position ? ring_v : block_v) + off)[col];
    }
    reinterpret_cast<uint4*>(ks[row])[col] = k;
    reinterpret_cast<uint4*>(vs[row])[col] = v;
  }
  __syncthreads();
  fragment<matrix_a, 16, 16, 16, Bf, row_major> a;
  fragment<matrix_b, 16, 16, 16, Bf, col_major> b;
  fragment<accumulator, 16, 16, 16, float> c;
  fill_fragment(c, 0.f);
  for (int d = 0; d < D; d += 16) {
    load_matrix_sync(a, &qs[16 * (warp / 2)][d], D);
    load_matrix_sync(b, &ks[16 * (warp % 2)][d], D);
    mma_sync(c, a, b, c);
  }
  store_matrix_sync(&scores[16 * (warp / 2)][16 * (warp % 2)], c, GqaTile, mem_row_major);
  __syncthreads();
  // Each warp reduces one query row at a time. The left edge advances
  // for each proposal token, while all proposal K/V remain visible.
  for (int qr = warp; qr < GqaRows; qr += 4) {
    const int qrow = qr / QPerKV, qidx = qrow * LocalQHeads + head * QPerKV + qr % QPerKV;
    const int pos = first + lane;
    const bool valid = pos < end && pos >= max(0, position + qrow - W + 1);
    const float score = valid ? scores[qr][lane] * rsqrtf(float(D)) : -CUDART_INF_F;
    float peak = score;
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    const float value = valid ? __expf(score - peak) : 0.f;
    probs[qr][lane] = __float2bfloat16(value);
    float sum = value;
    for (int i = 16; i; i /= 2) sum += __shfl_xor_sync(0xffffffff, sum, i);
    if (lane == 0) {
      float* dest = partial + (qidx * GqaSplits + blockIdx.y) * (D + 2);
      dest[D] = peak;
      dest[D + 1] = sum;
    }
  }
  __syncthreads();
  // Multiply the BF16 exponentials relative to the tile maximum by the shared
  // values. The cross-tile merge uses the FP32 peaks and denominators.
  fragment<matrix_b, 16, 16, 16, Bf, row_major> v;
  for (int d = (warp % 2) * 64; d < (warp % 2 + 1) * 64; d += 16) {
    fill_fragment(c, 0.f);
    for (int t = 0; t < GqaTile; t += 16) {
      load_matrix_sync(a, &probs[(warp / 2) * 16][t], GqaTile);
      load_matrix_sync(v, &vs[t][d], D);
      mma_sync(c, a, v, c);
    }
    store_matrix_sync(&scratch[warp][0][0], c, 16, mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
      const int qr = (warp / 2) * 16 + i / 16;
      const int qidx = (qr / QPerKV) * LocalQHeads + head * QPerKV + qr % QPerKV;
      partial[(qidx * GqaSplits + blockIdx.y) * (D + 2) + d + i % 16] = scratch[warp][i / 16][i % 16];
    }
    __syncwarp();
  }
}

template <int Slots, int TileSize, int Block = DefaultBlock>
__global__ void merge_attention(const float* partial, int splits, Bf* out,
                                const int* device_position) {
  if (device_position) {
    const int position = *device_position;
    if (short_attention(position, Block)) return;
    splits = (min(position, W - 1) + Block + TileSize - 1) / TileSize;
  }
  partial += blockIdx.x * Slots * (D + 2);
  __shared__ float factors[Slots], denominator;
  if (threadIdx.x == 0) {
    float peak = -CUDART_INF_F;
    for (int i = 0; i < splits; ++i) peak = fmaxf(peak, partial[i * (D + 2) + D]);
    float sum = 0.f;
    for (int i = 0; i < splits; ++i) {
      const float* tile = partial + i * (D + 2);
      factors[i] = __expf(tile[D] - peak);
      sum += factors[i] * tile[D + 1];
    }
    denominator = sum;
  }
  __syncthreads();
  float numerator = 0.f;
  for (int i = 0; i < splits; ++i)
    numerator += factors[i] * partial[i * (D + 2) + threadIdx.x];
  out[blockIdx.x * D + threadIdx.x] = __float2bfloat16(numerator / denominator);
}

struct DLoopPrefix16 { int toks[16]; int len; };
__global__ void input_ids_dloop(int64_t* ids, int* anchor_out, int anchor, DLoopPrefix16 pfx,
                                int* position_out, int position, float* temperature_out, float temperature,
                                std::uint64_t* seed_out, std::uint64_t seed,
                                int* loop_r_out = nullptr, int loop_r = 1,
                                int* pfx_len_out = nullptr) {
  int i = threadIdx.x;
  if (i == 0) {
    ids[0] = anchor;
    *anchor_out = anchor;
    if (position_out) *position_out = position;
    if (temperature_out) { *temperature_out = temperature; *seed_out = seed; }
    if (loop_r_out) *loop_r_out = loop_r;
    if (pfx_len_out) *pfx_len_out = pfx.len;
  } else if (i <= pfx.len) {
    ids[i] = pfx.toks[i - 1];
  } else {
    ids[i] = DFlash2::mask_token;
  }
}

__global__ void k_patch_loop_boundary_pred(
    int* __restrict__ top_ids,
    const int64_t* __restrict__ ids,
    const int* __restrict__ pfx_len_dev,
    int proposals) {
  const int plen = pfx_len_dev ? *pfx_len_dev : 0;
  if (plen > 0 && plen < proposals) {
    // ids[0] = anchor, ids[1..plen] = locked prefix toks[0..plen-1].
    // Overwrite top_ids[(plen - 1) * 16 + 0] BEFORE select() so score_edges at
    // edge = plen, previous = 0 computes the exact Markov transition from locked_toks[plen - 1].
    top_ids[(plen - 1) * 16 + 0] = static_cast<int>(ids[plen]);
  }
}

// LoopDFlash2 sm_121a Fused Embed + Gated Hidden-State Recurrence + Layer-0 Pre-Norm (~12 us)
// Exact FP32 gate math matching train_loop_dflash2.py LoopController (rank=64, max_loops=3).
__global__ void k_extract_col_slice_bf16(
    const __nv_bfloat16* __restrict__ src,  // [H, 4*H]
    __nv_bfloat16* __restrict__ dst,        // [H, H]
    int col_offset, int src_stride, int H)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * H) return;
    const int r = idx / H;
    const int c = idx % H;
    dst[idx] = src[(size_t)r * src_stride + col_offset + c];
}

__global__ void k_dflare_mix_norm(
    const __nv_bfloat16* __restrict__ u_taps,  // [8, count, H]
    const float* __restrict__ gate_row,        // [8]
    const __nv_bfloat16* __restrict__ hnorm,   // [H]
    __nv_bfloat16* __restrict__ out,           // [count, H]
    int count, int H)
{
    const int row = blockIdx.x;
    if (row >= count) return;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int stride_t = count * H;
    float g[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) g[t] = gate_row[t];

    float ss = 0.0f;
    for (int c = tid; c < H; c += nthreads) {
        float acc = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc += g[t] * __bfloat162float(u_taps[(size_t)t * stride_t + (size_t)row * H + c]);
        }
        ss += acc * acc;
    }
    for (int mask = 16; mask > 0; mask >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, mask);
    __shared__ float warp_ss[8];
    const int wid = tid >> 5;
    if ((tid & 31) == 0) warp_ss[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (nthreads >> 5); ++w) tot += warp_ss[w];
        warp_ss[0] = rsqrtf(tot / (float)H + 1e-6f);
    }
    __syncthreads();
    const float inv_rms = warp_ss[0];
    for (int c = tid; c < H; c += nthreads) {
        float acc = 0.0f;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            acc += g[t] * __bfloat162float(u_taps[(size_t)t * stride_t + (size_t)row * H + c]);
        }
        out[(size_t)row * H + c] = __float2bfloat16_rn(acc * inv_rms * __bfloat162float(hnorm[c]));
    }
}

__global__ void k_transpose_bf16_2d(const Bf* __restrict__ src, Bf* __restrict__ dst, int rows, int cols) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * cols;
  if (idx < total) {
    const int r = idx / cols;
    const int c = idx % cols;
    dst[std::size_t(c) * rows + r] = src[idx];
  }
}

__global__ void k_loop_embed_gate_pre_norm(
    const int64_t* __restrict__ ids,
    const Bf* __restrict__ embed_table,
    const float* __restrict__ embed_norm,
    const Bf* __restrict__ msg_norm,
    const Bf* __restrict__ down_w,     // [64, 2*H]
    const Bf* __restrict__ forget_w_T, // [64, H] transposed for coalesced warp reads
    const Bf* __restrict__ gain_w_T,   // [64, H] transposed for coalesced warp reads
    const Bf* __restrict__ step_emb,   // [3, H]
    const int* __restrict__ loop_r_dev,
    const Bf* __restrict__ pre_weight, // optional layer0.pre (if fused_embed)
    Bf* __restrict__ x,                // in: h_prev [Block, H], out: x_new [Block, H]
    Bf* __restrict__ normed)           // out: pre-normed [Block, H] if pre_weight != nullptr
{
  constexpr int NT = 256;
  constexpr int R = 64;
  constexpr int CH = H / NT; // 2304 / 256 = 9
  static_assert(H % NT == 0, "H must be divisible by 256");

  __shared__ float s_e[H];
  __shared__ float s_m[H];
  __shared__ float s_z[R];
  __shared__ float s_warp[NT / 32];
  __shared__ float s_inv;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 1. Load token embedding and compute RMSNorm -> BF16 rounded -> s_e
  const Bf* emb_row = embed_table + std::size_t(ids[row]) * H;
  float e_raw[CH];
  float sq_e = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int c = tid + k * NT;
    float v = __bfloat162float(emb_row[c]);
    e_raw[k] = v;
    sq_e = fmaf(v, v, sq_e);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sq_e += __shfl_down_sync(0xffffffffu, sq_e, d);
  if (lane == 0) s_warp[warp] = sq_e;
  __syncthreads();
  if (tid < 8) {
    float v = s_warp[tid];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffu, v, d);
    if (tid == 0) s_inv = rsqrtf(v * (1.f / float(H)) + 1e-6f);
  }
  __syncthreads();
  const float inv_e = s_inv;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int c = tid + k * NT;
    Bf eb = __float2bfloat16_rn(e_raw[k] * inv_e * embed_norm[c]);
    s_e[c] = __bfloat162float(eb);
  }

  // 2. Load h_prev from x[row] and compute msg = rms_norm(h_prev, msg_norm) -> s_m
  Bf* x_row = x + std::size_t(row) * H;
  float h_raw[CH];
  float sq_h = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int c = tid + k * NT;
    float v = __bfloat162float(x_row[c]);
    h_raw[k] = v;
    sq_h = fmaf(v, v, sq_h);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sq_h += __shfl_down_sync(0xffffffffu, sq_h, d);
  if (lane == 0) s_warp[warp] = sq_h;
  __syncthreads();
  if (tid < 8) {
    float v = s_warp[tid];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffu, v, d);
    if (tid == 0) s_inv = rsqrtf(v * (1.f / float(H)) + 1e-6f);
  }
  __syncthreads();
  const float inv_h = s_inv;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int c = tid + k * NT;
    s_m[c] = h_raw[k] * inv_h * __bfloat162float(msg_norm[c]);
  }
  __syncthreads();

  // 3. Rank-64 down projection: z = silu(cat([s_e, s_m]) @ down_w.T)
  // 8 warps x 8 rows each = 64 rows
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int r = warp * 8 + k;
    const Bf* row_e = down_w + std::size_t(r) * (2 * H);
    const Bf* row_m = row_e + H;
    float acc = 0.f;
    for (int i = lane; i < H; i += 32) {
      acc = fmaf(s_e[i], __bfloat162float(row_e[i]), acc);
      acc = fmaf(s_m[i], __bfloat162float(row_m[i]), acc);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, d);
    if (lane == 0) {
      s_z[r] = acc / (1.f + expf(-acc));
    }
  }
  __syncthreads();

  // 4. Gated residual mixing + step_emb -> write x[row] + optional pre-norm -> normed[row]
  int lr = loop_r_dev ? *loop_r_dev : 1;
  if (lr < 0) lr = 0;
  if (lr > 2) lr = 2;
  const Bf* step_row = step_emb + std::size_t(lr) * H;
  float df[CH]{};
  float dg[CH]{};
#pragma unroll 4
  for (int r = 0; r < R; ++r) {
    const float zv = s_z[r];
    const Bf* wf_r = forget_w_T + std::size_t(r) * H;
    const Bf* wg_r = gain_w_T + std::size_t(r) * H;
#pragma unroll
    for (int k = 0; k < CH; ++k) {
      const int c = tid + k * NT;
      df[k] = fmaf(zv, __bfloat162float(wf_r[c]), df[k]);
      dg[k] = fmaf(zv, __bfloat162float(wg_r[c]), dg[k]);
    }
  }
  float x_new[CH];
  float sq_x = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int c = tid + k * NT;
    float g_keep = 1.f - tanhf(df[k]);
    float g_msg  = tanhf(dg[k]);
    float val = g_keep * s_e[c] + g_msg * s_m[c] + __bfloat162float(step_row[c]);
    Bf vb = __float2bfloat16_rn(val);
    x_row[c] = vb;
    float vf = __bfloat162float(vb);
    x_new[k] = vf;
    sq_x = fmaf(vf, vf, sq_x);
  }

  if (pre_weight != nullptr) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq_x += __shfl_down_sync(0xffffffffu, sq_x, d);
    if (lane == 0) s_warp[warp] = sq_x;
    __syncthreads();
    if (tid < 8) {
      float v = s_warp[tid];
#pragma unroll
      for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffu, v, d);
      if (tid == 0) s_inv = rsqrtf(v * (1.f / float(H)) + 1e-6f);
    }
    __syncthreads();
    const float inv_x = s_inv;
    Bf* norm_row = normed + std::size_t(row) * H;
#pragma unroll
    for (int k = 0; k < CH; ++k) {
      const int c = tid + k * NT;
      norm_row[c] = __float2bfloat16_rn(x_new[k] * inv_x * __bfloat162float(pre_weight[c]));
    }
  }
}

__global__ void k_blend_bf16(const Bf* __restrict__ a, Bf* __restrict__ b, float beta, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float va = __bfloat162float(a[i]);
    float vb = __bfloat162float(b[i]);
    b[i] = __float2bfloat16_rn((1.f - beta) * va + beta * vb);
  }
}

// LoopDFlash2-v2: h_new = h_prev + tanh(out_gate[loop_r - 1]) * delta_r -> x_out & rms_norm -> normed
__global__ void k_loop_residual_gate_and_norm(
    const Bf* __restrict__ h_prev,
    const Bf* __restrict__ delta,
    const Bf* __restrict__ out_gate,   // [2, H]
    const int* __restrict__ loop_r_dev,
    const Bf* __restrict__ norm_w,     // [H]
    Bf* __restrict__ x_out,            // [Block, H] (may alias delta)
    Bf* __restrict__ normed_out)       // [Block, H]
{
  constexpr int NT = 256;
  constexpr int CH = H / NT; // 9
  __shared__ float s_warp[NT / 32];
  __shared__ float s_inv;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int lr = loop_r_dev ? (*loop_r_dev - 1) : 0;
  if (lr < 0) lr = 0;
  if (lr > 1) lr = 1;
  const Bf* gate_row = out_gate + std::size_t(lr) * H;
  const Bf* hp_row = h_prev + std::size_t(row) * H;
  const Bf* dl_row = delta + std::size_t(row) * H;
  Bf* xo_row = x_out + std::size_t(row) * H;
  Bf* no_row = normed_out + std::size_t(row) * H;

  float vals[CH];
  float sq = 0.f;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int c = tid + k * NT;
    float g = tanhf(__bfloat162float(gate_row[c]));
    float v = __bfloat162float(hp_row[c]) + g * __bfloat162float(dl_row[c]);
    Bf vb = __float2bfloat16_rn(v);
    xo_row[c] = vb;
    float vf = __bfloat162float(vb);
    vals[k] = vf;
    sq = fmaf(vf, vf, sq);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, d);
  if (lane == 0) s_warp[warp] = sq;
  __syncthreads();
  if (tid < 8) {
    float v = s_warp[tid];
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xffu, v, d);
    if (tid == 0) s_inv = rsqrtf(v * (1.f / float(H)) + 1e-6f);
  }
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int k = 0; k < CH; ++k) {
    const int c = tid + k * NT;
    no_row[c] = __float2bfloat16_rn(vals[k] * inv * __bfloat162float(norm_w[c]));
  }
}

__global__ void input_ids(int64_t* ids, int* anchor_out, int anchor,
                          int* position_out, int position, float* temperature_out, float temperature,
                          std::uint64_t* seed_out, std::uint64_t seed,
                          const int* next = nullptr, const int* accepted = nullptr) {
  if (next) anchor = *next;
  if (accepted) position += *accepted + 1;
  ids[threadIdx.x] = threadIdx.x ? DFlash2::mask_token : anchor;
  if (threadIdx.x == 0) {
    *anchor_out = anchor;
    if (position_out) *position_out = position;
    if (temperature_out) {
      *temperature_out = temperature;
      *seed_out = seed;
    }
  }
}

__global__ void best16(const float* values, const int* ids, float* out_values, int* out_ids) {
  constexpr int Pool = kernels::draft::CANDIDATES;
  __shared__ float scores[Pool];
  __shared__ head::Candidate best[Threads];
  const int tid = threadIdx.x;
  values += blockIdx.x * Pool;
  ids += blockIdx.x * Pool;
  for (int i = tid; i < Pool; i += Threads) scores[i] = values[i];
  __syncthreads();
  for (int rank = 0; rank < 16; ++rank) {
    head::Candidate local{-CUDART_INF_F, INT_MAX};
    for (int i = tid; i < Pool; i += Threads)
      if (scores[i] > local.val || (scores[i] == local.val && ids[i] < local.global_id))
        local = {scores[i], ids[i]};
    best[tid] = local;
    __syncthreads();
    for (int stride = Threads / 2; stride; stride /= 2) {
      if (tid < stride) {
        const auto other = best[tid + stride];
        if (other.val > best[tid].val ||
            (other.val == best[tid].val && other.global_id < best[tid].global_id))
          best[tid] = other;
      }
      __syncthreads();
    }
    const auto winner = best[0];
    __syncthreads();
    if (tid == 0) {
      out_values[blockIdx.x * 16 + rank] = winner.val;
      out_ids[blockIdx.x * 16 + rank] = winner.global_id;
    }
    for (int i = tid; i < Pool; i += Threads)
      if (ids[i] == winner.global_id) scores[i] = -CUDART_INF_F;
    __syncthreads();
  }
}

struct Linear {
  const Bf* bf16 = nullptr;
  head::Nvfp4Matrix packed;
  kernels::dense::Matrix fp8;
  int rows = 0, cols = 0;
  bool padded = false;
};

struct Conv {
  const Bf* base;
  Linear projection;
};

struct DraftLayer {
  const Bf *pre, *post, *qnorm, *knorm;
  Conv attention, mlp;
  Linear q, k, v, o, gate, up, down;
  Linear qkv, gate_up;
  Bf *keys, *values;
  float rope_theta = 10000.f;
};
}  // namespace

namespace {
struct DraftProfile {
  enum Stage { Commit, Embedding, Linear, Attention, Conv, Comm, Head, Selector, Count };
  struct Span {
    cudaEvent_t begin = nullptr, end = nullptr;
    Stage stage;
    ~Span() {
      if (begin) cudaEventDestroy(begin);
      if (end) cudaEventDestroy(end);
    }
  };
  cudaStream_t stream;
  bool enabled;
  bool capturing = false;
  bool pending_commit = false;
  std::array<Span, 64> spans;
  int used = 0, rounds = 0, commits = 0;
  int position = 0;
  std::array<double, Count> totals{};

  void begin(Stage stage) {
    if (!enabled) return;
    auto& span = spans.at(used);
    if (!span.begin) CUDA_CHECK(cudaEventCreate(&span.begin));
    if (!span.end) CUDA_CHECK(cudaEventCreate(&span.end));
    span.stage = stage;
    CUDA_CHECK(cudaEventRecordWithFlags(span.begin, stream, capturing ? cudaEventRecordExternal : 0));
  }

  void end() {
    if (enabled)
      CUDA_CHECK(cudaEventRecordWithFlags(spans.at(used++).end, stream, capturing ? cudaEventRecordExternal : 0));
  }

  void finish(int current_position) {
    if (!enabled || used == 0) return;
    if (pending_commit) ++commits;
    pending_commit = false;
    // Profiling is opt-in. This wait is excluded from the GPU stage totals.
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < used; ++i) {
      float ms;
      CUDA_CHECK(cudaEventElapsedTime(&ms, spans[i].begin, spans[i].end));
      totals[spans[i].stage] += ms;
    }
    used = 0;
    position = current_position;
    ++rounds;
  }

  ~DraftProfile() { print(); }

  void print() const {
    if (!rounds) return;
    const char* names[Count] = {"commit", "embed/final_norm", "5L linear", "5L attn",
                                "5L conv/norm", "5L allreduce", "head/topk", "selector"};
    std::fprintf(stderr, "DFlash2 profile (%d rounds, final position %d)", rounds, position);
    double total = 0;
    for (int i = 0; i < Count; ++i) {
      const double mean = totals[i] / rounds;
      total += mean;
      std::fprintf(stderr, " | %s %.4f ms", names[i], mean);
    }
    std::fprintf(stderr, " | stages %.4f ms", total);
    if (commits)
      std::fprintf(stderr, " | commit actual %.4f ms (%d commits)", totals[Commit] / commits, commits);
    std::fprintf(stderr, "\n");
  }

  void reset() {
    print();
    used = rounds = commits = 0;
    pending_commit = false;
    totals.fill(0);
  }
};
}  // namespace

struct DFlash2::Impl {
  cudaStream_t s;
  int Block = DefaultBlock, Proposals = DefaultBlock - 1;
  int q_heads = QHeads, kv_heads = KVHeads;
  int q_dim = Q, kv_dim = KV, i_dim = I;
  DraftProfile profile;
  int length = 0;
  int* device_position = nullptr;
  bool warmed = false;
  bool gqa = false;
  std::array<cudaGraphExec_t, MaxSplits + 2> graphs{};
  std::array<cudaGraphExec_t, MaxSplits + 2> loop_graphs{};
  std::array<int, MaxSplits + 2> graph_profile_spans{};
  cudaGraphExec_t commit_graph = nullptr;
  draft::RoundInputs round;
  Bf* commit_taps = nullptr;
  Bf* undo = nullptr;
  bool has_loop_ctrl = false;
  int loop_start_layer = 0;
  bool has_dflare8 = false;
  Linear dflare_fc_extra{};
  Bf* dflare_w[8]{};
  float* dflare_gate = nullptr;  // [5, 8] FP32
  Bf* dflare_u = nullptr;        // [8, CommitBatch, H] BF16
  int* loop_r_dev = nullptr;
  int* loop_pfx_len_dev = nullptr;
  Bf* loop_prev_normed = nullptr;
  float loop_hblend = 1.f;
  const Bf *loop_msg_norm = nullptr, *loop_down = nullptr, *loop_forget = nullptr,
           *loop_gain = nullptr, *loop_forget_T = nullptr, *loop_gain_T = nullptr,
           *loop_step_emb = nullptr;
  bool has_loop_refiner = false;
  std::array<DraftLayer, 2> refiner_layers;
  const Bf *loop_out_gate = nullptr, *loop_refiner_norm = nullptr;
  Bf* loop_prev_x = nullptr;
  ~Impl() {
    if (commit_graph) cudaGraphExecDestroy(commit_graph);
    for (auto graph : graphs)
      if (graph) cudaGraphExecDestroy(graph);
    for (auto graph : loop_graphs)
      if (graph) cudaGraphExecDestroy(graph);
  }

  std::size_t ring_bytes() const { return std::size_t(W) * kv_dim * sizeof(Bf); }

  int attention_splits(int position) const {
    if (short_attention(position, Block)) return 0;
    return (std::min(position, W - 1) + Block + AttentionTile - 1) / AttentionTile;
  }
  std::vector<DeviceBuffer> buffers;
  kernels::draft::Bf16Gemm gemm;
  std::array<DraftLayer, LayerCount> layers;
  kernels::dense::Matrix all_commit_kv;
  Bf* all_commit_kv_out = nullptr;
  CommitRings commit_rings{};
  Linear fc, selector;
  Bf* padded_taps = nullptr;
  const Bf *hidden_norm = nullptr, *final_norm = nullptr, *pred = nullptr, *succ = nullptr;
  Bf *ctx = nullptr, *commit_k = nullptr, *commit_v = nullptr, *x = nullptr, *normed = nullptr;
  Bf *convolved = nullptr, *coeff = nullptr;
  Bf *q = nullptr, *key = nullptr, *value = nullptr, *block_key = nullptr, *attention = nullptr;
  Bf *projection = nullptr, *gate = nullptr, *up = nullptr, *projected = nullptr;
  Bf *qkv = nullptr, *gate_up = nullptr;
  float* attention_partial = nullptr;
  float *fp4_scratch = nullptr, *lattice = nullptr, *confidence = nullptr;
  int* tokens = nullptr;
  float* temperature = nullptr;
  std::uint64_t* seed = nullptr;
  draft::DFlash2Support support{};
  head::Nvfp4Matrix target_head;
  kernels::draft::DFlash2DraftHead draft_head;
  const Bf* embed = nullptr;
  const float* embed_norm = nullptr;
  Bf* embeddings = nullptr;
  int64_t* ids = nullptr;
  float* embed_output = nullptr;
  std::filesystem::path dump_dir;
  const float selector_temp = dflash2_env::read_float("INGINE_DFLASH2_SELECTOR_TEMP", 1.f);
  const float edge_scale = dflash2_env::read_float("INGINE_DFLASH2_EDGE_SCALE", 1.f, true);
  const bool cumulative = std::getenv("INKLING_DFLASH2_CUMULATIVE_CONFIDENCE") != nullptr;
  const bool fused_selector = enabled_by_default("INGINE_DFLASH2_FUSED_SELECTOR");
  const bool fast_kernels = enabled_by_default("INGINE_DFLASH2_FAST_KERNELS");
  bool direct_nvfp4 = false;
  bool fused_embed = false;
  bool fused_head = false, small_head = false;
#ifdef INGINE_HAS_MEGAKERNEL
  bool persistent = false;
  kernels::mega::DomainView domain;
  head::Nvfp4Matrix local_head;
  const int* local_head_ids = nullptr;
  bool local_raw_head = false;
  void persistent_forward(const int* position, bool include_head) {
    namespace mega = kernels::mega;
    auto matrix = [](const Linear& w) -> mega::Matrix {
      return {w.fp8.w ? w.fp8.w : w.bf16, w.fp8.scale, w.rows, w.cols, w.packed,
              w.padded ? PaddedProjectionK : w.cols};
    };
    mega::Draft a{};
    a.rows = Block;
    a.comm = domain;
    a.fp32_wire = false;
    a.partial = nullptr;
    a.start = length;
    a.position = position;
    for (int i = 0; i < LayerCount; ++i) {
      const auto& l = layers[i];
      a.layers[i] = {l.pre, l.post, l.qnorm, l.knorm, l.keys, l.values,
                     {matrix(l.attention.projection), l.attention.base},
                     {matrix(l.mlp.projection), l.mlp.base},
                     matrix(l.q), matrix(l.k), matrix(l.v), matrix(l.o),
                     matrix(l.gate), matrix(l.up), matrix(l.down)};
    }
    a.final_norm = final_norm;
    a.x = x;
    a.norm = normed;
    a.conv = convolved;
    a.coeff = coeff;
    a.q = q;
    a.k = block_key;
    a.v = value;
    a.attention = attention;
    a.projection = projection;
    a.gate = gate;
    if (include_head && local_head.codes) {
      a.head = local_head;
      a.token_ids = local_head_ids;
      a.raw_head = local_raw_head;
      a.sharded_head = true;
      a.logits = nullptr;
      a.values = top_values;
      a.ids = top_ids;
    } else if (include_head && target_head.codes) {
      a.head = draft_head.matrix();
      a.token_ids = draft_head.token_ids();
      a.logits = nullptr;
      a.values = top_values;
      a.ids = top_ids;
      a.raw_head = fused_head && !small_head;
    }
    mega::draft_with_workspace(a, attention_partial, s);
  }
#endif
  bool dump_written = false;
  int dump_round = 0, proposal_round = 0;
  float *unary = nullptr, *pool_values = nullptr, *top_values = nullptr;
  int *anchor_dev = nullptr, *pool_ids = nullptr, *top_ids = nullptr;
  void* top_workspace = nullptr;

  template <typename T = Bf>
  T* allocate(std::size_t n) {
    buffers.emplace_back(n * sizeof(T));
    return static_cast<T*>(buffers.back().p);
  }

  Linear concatenate_rows(std::initializer_list<Linear*> parts) {
    const Linear& first = **parts.begin();
    const bool fp8 = first.fp8.w != nullptr;
    const bool fp4 = first.packed.codes != nullptr;
    // The GEMV kernels tile 16 output rows independently of N. BF16 uses
    // cuBLASLt, whose accumulation algorithm can depend on N.
    if (first.cols != H || (!fp8 && !fp4)) return {};
    int rows = 0;
    for (const auto* part : parts) {
      if (part->rows % 16 || part->cols != first.cols) return {};
      // NVFP4 uses one matrix-wide decode scale. Repacking with a common
      // scale would change weights, so keep separate GEMMs if scales differ.
      if (fp8 ? !part->fp8.w : (!part->packed.codes || part->packed.outer_scale != first.packed.outer_scale))
        return {};
      rows += part->rows;
    }

    const int code_stride = fp8 ? H : H / 2;
    const int scale_stride = fp8 ? sizeof(float) : H / 16;
    auto* codes = allocate<std::uint8_t>(std::size_t(rows) * code_stride);
    auto* scales = allocate<std::uint8_t>(std::size_t(rows) * scale_stride);
    const float outer = first.packed.outer_scale;
    std::array<const void*, 6> old_storage{};
    int old_count = 0;
    int offset = 0;
    for (auto* part : parts) {
      auto* dst_codes = codes + std::size_t(offset) * code_stride;
      auto* dst_scales = scales + std::size_t(offset) * scale_stride;
      const void* src_codes = fp8 ? part->fp8.w : part->packed.codes;
      const void* src_scales = fp8 ? static_cast<const void*>(part->fp8.scale) : part->packed.scales;
      CUDA_CHECK(cudaMemcpyAsync(dst_codes, src_codes, std::size_t(part->rows) * code_stride,
                                 cudaMemcpyDeviceToDevice, s));
      CUDA_CHECK(cudaMemcpyAsync(dst_scales, src_scales, std::size_t(part->rows) * scale_stride,
                                 cudaMemcpyDeviceToDevice, s));
      old_storage[old_count++] = src_codes;
      old_storage[old_count++] = src_scales;
      // K/V commit still uses the individual row views and the FP8 BF16 mirrors.
      if (fp8) part->fp8 = {dst_codes, reinterpret_cast<const float*>(dst_scales), part->rows, H};
      else part->packed = {dst_codes, dst_scales, outer, part->rows, 0};
      offset += part->rows;
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    for (auto& buffer : buffers)
      if (buffer.p && std::find(old_storage.begin(), old_storage.end(), buffer.p) != old_storage.end())
        buffer = DeviceBuffer{};

    Linear fused;
    fused.rows = rows;
    fused.cols = H;
    if (fp8) fused.fp8 = {codes, reinterpret_cast<const float*>(scales), rows, H};
    else fused.packed = {codes, scales, outer, rows, 0};
    return fused;
  }

  void pack_commit_weights() {
    const int rows = LayerCount * 2 * kv_dim;
    auto* codes = allocate<uint8_t>(std::size_t(rows) * H);
    auto* scales = allocate<float>(rows);
    int offset = 0;
    // QKV may already own the individual K/V views. Keep its proposal layout intact.
    for (int i = 0; i < LayerCount; ++i) {
      const auto& layer = layers[i];
      commit_rings.layer[i] = {layer.keys, layer.values, layer.knorm, layer.rope_theta};
      for (const auto* part : {&layer.k, &layer.v}) {
        CUDA_CHECK(cudaMemcpyAsync(codes + std::size_t(offset) * H, part->fp8.w, std::size_t(kv_dim) * H,
                                   cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(scales + offset, part->fp8.scale, kv_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
        offset += kv_dim;
      }
    }
    all_commit_kv = {codes, scales, rows, H};
    all_commit_kv_out = allocate(Block * rows);
  }

  Impl(const std::filesystem::path& path, cudaStream_t stream, bool nvfp4)
      : s(stream),
        profile{stream, std::getenv("INKLING_DFLASH2_PROFILE") != nullptr} {
    if (const auto* dir = std::getenv("INKLING_DFLASH2_DUMP")) {
      dump_dir = dir;
      if (const auto* round = std::getenv("INKLING_DFLASH2_DUMP_ROUND")) {
        std::size_t parsed = 0;
        dump_round = std::stoi(round, &parsed);
        if (dump_round < 0 || round[parsed] != '\0')
          throw std::invalid_argument("INKLING_DFLASH2_DUMP_ROUND must be a nonnegative integer");
      }
      std::filesystem::create_directories(dump_dir);
    }
    const auto* precision_env = std::getenv("INKLING_DFLASH2_PRECISION");
    const std::string_view precision = precision_env ? precision_env : nvfp4 ? "" : "fp8";
    if (!precision.empty() && precision != "fp8" && precision != "hybrid")
      throw std::invalid_argument("INKLING_DFLASH2_PRECISION must be fp8 or hybrid");
    if (!precision.empty() && nvfp4)
      throw std::invalid_argument("Choose either INKLING_DFLASH2_PRECISION or --draft-nvfp4");
    const bool hybrid = precision == "hybrid";
    const bool fused_proj = enabled_by_default("INGINE_DFLASH2_FUSED_PROJ");
    const bool fp8_conv = !precision.empty() && dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_FP8_CONV_PROJ");
    const bool shared_nvfp4 = dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_NVFP4_SHARED_SCALE");
    direct_nvfp4 = dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_NVFP4_DIRECT_BF16");
    fused_embed = fast_kernels && dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_FUSED_EMBED");
    if (dump_dir.empty())
      device_position = allocate<int>(1);
    SafetensorsModel model(path);
    Block = checkpoint_block_size(path, model);
    Proposals = Block - 1;
    gqa = Block == DefaultBlock && dflash2_gqa();
    auto upload = [&](const std::string& name, std::vector<std::int64_t> shape, DeviceBuffer& buffer) {
      const auto tensor = model.at(name);
      if (tensor->dtype != "BF16" || tensor->shape != shape)
        throw std::runtime_error("Unexpected DFlash2 tensor shape or dtype: " + name);
      buffer = DeviceBuffer(tensor->bytes);
      const auto bytes = model.read(name);
      buffer.copy_from_host(bytes.data(), bytes.size());
      return static_cast<Bf*>(buffer.p);
    };
    auto load = [&](const std::string& name, std::vector<std::int64_t> shape) {
      buffers.emplace_back();
      return upload(name, std::move(shape), buffers.back());
    };
    auto linear = [&](const std::string& name, int rows, int cols, bool pack = false) {
      Linear layer;
      layer.rows = rows;
      layer.cols = cols;
      const bool mlp = name.find(".mlp.") != std::string::npos;
      const bool use_fp8 = pack && !precision.empty() && !(hybrid && mlp);
      const bool use_nvfp4 = pack && !use_fp8 && (nvfp4 || hybrid);
      if (use_fp8) {
        DeviceBuffer source;
        const auto* weights = upload(name, {rows, cols}, source);
        auto* codes = allocate<uint8_t>(std::size_t(rows) * cols);
        auto* scale = allocate<float>(rows);
        kernels::dense::fp8_rows(weights, rows, cols, codes, scale, s);
        layer.fp8 = {codes, scale, rows, cols};
        if (name.ends_with(".k_proj.weight") || name.ends_with(".v_proj.weight")) {
          auto* mirror = allocate(std::size_t(rows) * cols);
          kernels::dense::dequant_rows(codes, scale, rows, cols, mirror, s);
          layer.bf16 = mirror;
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
      } else if (use_nvfp4) {
        DeviceBuffer source;
        const auto* weights = upload(name, {rows, cols}, source);
        const auto elements = std::size_t(rows) * cols;
        auto* codes = allocate<uint8_t>(elements / 2);
        auto* scales = allocate<uint8_t>(elements / 16);
        const float scale = head::nvfp4_outer_scale(weights, elements, s);
        head::nvfp4_pack_rows(weights, rows, cols, scale, codes, scales, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        layer.packed = {codes, scales, scale, rows, 0};
      } else {
        layer.bf16 = load(name, {rows, cols});
      }
      return layer;
    };
    struct ProjectionPart {
      const char* name;
      int rows;
      Linear& out;
    };
    auto projection_group = [&](const std::string& prefix, std::initializer_list<ProjectionPart> parts,
                                bool common_scale) -> Linear {
      if (!common_scale) {
        for (const auto& part : parts)
          part.out = linear(prefix + part.name, part.rows, H, true);
        return {};
      }
      std::vector<DeviceBuffer> sources(parts.size());
      float outer = 0.f;
      int index = 0, rows = 0;
      for (const auto& part : parts) {
        const auto* weights = upload(prefix + part.name, {part.rows, H}, sources[index++]);
        outer = std::max(outer, head::nvfp4_outer_scale(weights, std::size_t(part.rows) * H, s));
        rows += part.rows;
      }
      auto* codes = allocate<uint8_t>(std::size_t(rows) * (H / 2));
      auto* scales = allocate<uint8_t>(std::size_t(rows) * (H / 16));
      index = 0;
      int offset = 0;
      for (const auto& part : parts) {
        const int local_rows = part.rows;
        const auto* weights = static_cast<const Bf*>(sources[index++].p);
        auto* local_codes = codes + std::size_t(offset) * (H / 2);
        auto* local_scales = scales + std::size_t(offset) * (H / 16);
        head::nvfp4_pack_rows(weights, local_rows, H, outer, local_codes, local_scales, s);
        part.out.rows = local_rows;
        part.out.cols = H;
        part.out.packed = {local_codes, local_scales, outer, local_rows, 0};
        static const bool nvfp4_fp8_commit = [] {
          const char* e = std::getenv("SPARK_PLUG_DFLASH2_NVFP4_FP8_COMMIT");
          return e && *e && std::atoi(e) != 0;
        }();
        if (nvfp4_fp8_commit && (std::strstr(part.name, "k_proj") || std::strstr(part.name, "v_proj"))) {
          auto* fc8 = allocate<uint8_t>(std::size_t(local_rows) * H);
          auto* fs8 = allocate<float>(local_rows);
          kernels::dense::fp8_rows(weights, local_rows, H, fc8, fs8, s);
          part.out.fp8 = {fc8, fs8, local_rows, H};
        }
        offset += local_rows;
      }
      CUDA_CHECK(cudaStreamSynchronize(s));
      Linear group;
      if (fused_proj) {
        group.rows = rows;
        group.cols = H;
        group.packed = {codes, scales, outer, rows, 0};
      }
      return group;
    };
    fc = linear("fc.weight", H, 4 * H);
    const bool want_fp8_fc = !precision.empty() || (nvfp4 && [] {
      const char* e = std::getenv("SPARK_PLUG_DFLASH2_NVFP4_FP8_COMMIT");
      return e && *e && std::atoi(e) != 0;
    }());
    if (want_fp8_fc && fc.bf16) {
      auto* codes = allocate<uint8_t>(std::size_t(H) * 4 * H);
      auto* scale = allocate<float>(H);
      kernels::dense::fp8_rows(fc.bf16, H, 4 * H, codes, scale, s);
      fc.fp8 = {codes, scale, H, 4 * H};
      padded_taps = allocate(Block * 4 * H);
    }
    hidden_norm = load("hidden_norm.weight", {H});
    if (model.contains("dflare_fc_extra.weight") && model.contains("dflare_gate")) {
      dflare_fc_extra = linear("dflare_fc_extra.weight", H, 4 * H);
      const Bf* g_bf16 = load("dflare_gate", {LayerCount, 8});
      dflare_gate = allocate<float>(LayerCount * 8);
      std::vector<Bf> h_gb(LayerCount * 8);
      std::vector<float> h_gf(LayerCount * 8);
      CUDA_CHECK(cudaMemcpyAsync(h_gb.data(), g_bf16, h_gb.size() * sizeof(Bf), cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      for (int i = 0; i < LayerCount * 8; ++i) h_gf[i] = __bfloat162float(h_gb[i]);
      CUDA_CHECK(cudaMemcpyAsync(dflare_gate, h_gf.data(), h_gf.size() * sizeof(float), cudaMemcpyHostToDevice, s));
      // Tap mapping: [L5, L11, L17, L23, L29, L35, L41, L48]
      // Orig fc.weight holds [L5, L23, L41, L48] -> indices 0, 3, 6, 7
      // dflare_fc_extra holds [L11, L17, L29, L35] -> indices 1, 2, 4, 5
      const int orig_map[4] = {0, 3, 6, 7};
      const int extra_map[4] = {1, 2, 4, 5};
      const int blocks = (H * H + 255) / 256;
      for (int k = 0; k < 4; ++k) {
        dflare_w[orig_map[k]] = allocate(std::size_t(H) * H);
        k_extract_col_slice_bf16<<<blocks, 256, 0, s>>>(fc.bf16, dflare_w[orig_map[k]], k * H, 4 * H, H);
        dflare_w[extra_map[k]] = allocate(std::size_t(H) * H);
        k_extract_col_slice_bf16<<<blocks, 256, 0, s>>>(dflare_fc_extra.bf16, dflare_w[extra_map[k]], k * H, 4 * H, H);
      }
      dflare_u = allocate(std::size_t(8) * CommitBatch * H);
      has_dflare8 = true;
      std::fprintf(stderr, "[dflash2] DFlare 8-tap per-layer fusion loaded (8x[H,H] + gate[%d,8])\n", LayerCount);
    }
    final_norm = load("norm.weight", {H});
    selector = linear("candidate_selector.hidden_projection.weight", Rank, H);
    pred = load("candidate_selector.predecessor_codebook", {Vocabulary, Rank});
    succ = load("candidate_selector.successor_codebook", {Vocabulary, Rank});
    int fp4_width = std::max(i_dim, H);
    bool separate_gate_up = false;
    for (std::size_t i = 0; i < layers.size(); ++i) {
      auto& l = layers[i];
      const std::string prefix = "layers." + std::to_string(i) + ".";
      auto conv = [&](const std::string& name) {
        return Conv{load(prefix + name + ".base_kernel", {2, 2, H}),
                    linear(prefix + name + ".kernel_projection.weight", Coefficients, H, fp8_conv)};
      };
      l.pre = load(prefix + "input_layernorm.weight", {H});
      l.post = load(prefix + "post_attention_layernorm.weight", {H});
      l.qnorm = load(prefix + "self_attn.q_norm.weight", {D});
      l.knorm = load(prefix + "self_attn.k_norm.weight", {D});
      l.attention = conv("attention_conv");
      l.mlp = conv("mlp_conv");
      l.qkv = projection_group(prefix, {{"self_attn.q_proj.weight", Q, l.q}, {"self_attn.k_proj.weight", KV, l.k},
                                        {"self_attn.v_proj.weight", KV, l.v}}, shared_nvfp4 && nvfp4);
      l.gate_up = projection_group(prefix, {{"mlp.gate_proj.weight", I, l.gate}, {"mlp.up_proj.weight", I, l.up}},
                                   shared_nvfp4 && (nvfp4 || hybrid));
      l.o = linear(prefix + "self_attn.o_proj.weight", H, Q, true);
      l.down = linear(prefix + "mlp.down_proj.weight", H, I, true);
      if (fused_proj) {
        if (!l.qkv.rows) l.qkv = concatenate_rows({&l.q, &l.k, &l.v});
        if (!l.gate_up.rows) l.gate_up = concatenate_rows({&l.gate, &l.up});
        if (l.qkv.rows && !qkv) qkv = allocate(Block * l.qkv.rows);
        if (l.gate_up.rows && !gate_up) gate_up = allocate(Block * l.gate_up.rows);
        if (l.qkv.packed.codes) fp4_width = std::max(fp4_width, l.qkv.rows);
        if (l.gate_up.packed.codes) fp4_width = std::max(fp4_width, l.gate_up.rows);
      }
      separate_gate_up |= !l.gate_up.rows;
      l.keys = allocate(W * kv_dim);
      l.values = allocate(W * kv_dim);
    }
    {
      const auto thetas = checkpoint_layer_rope_thetas(path);
      bool has_custom_rope = false;
      for (int i = 0; i < LayerCount; ++i) {
        layers[i].rope_theta = thetas[i];
        if (thetas[i] != 10000.f) has_custom_rope = true;
      }
      std::fprintf(stderr, "[dflash2] block_size=%d rope_thetas=[%.0f,%.0f,%.0f,%.0f,%.0f]\n",
                   Block, thetas[0], thetas[1], thetas[2], thetas[3], thetas[4]);
      (void)has_custom_rope;
    }
    if (model.contains("loop_controller.msg_norm.weight")) {
      loop_msg_norm = load("loop_controller.msg_norm.weight", {H});
      loop_down = load("loop_controller.down.weight", {64, 2 * H});
      loop_forget = load("loop_controller.forget.weight", {H, 64});
      loop_gain = load("loop_controller.gain.weight", {H, 64});
      auto* forget_t = allocate(std::size_t(64) * H);
      auto* gain_t = allocate(std::size_t(64) * H);
      const int t_blocks = (H * 64 + 255) / 256;
      k_transpose_bf16_2d<<<t_blocks, 256, 0, s>>>(loop_forget, forget_t, H, 64);
      k_transpose_bf16_2d<<<t_blocks, 256, 0, s>>>(loop_gain, gain_t, H, 64);
      loop_forget_T = forget_t;
      loop_gain_T = gain_t;
      loop_step_emb = load("loop_controller.step_emb", {3, H});
      loop_r_dev = allocate<int>(1);
      loop_pfx_len_dev = allocate<int>(1);
      CUDA_CHECK(cudaMemsetAsync(loop_pfx_len_dev, 0, sizeof(int), s));
      loop_prev_normed = allocate(Block * H);
      loop_hblend = checkpoint_loop_hblend(path);
      if (const char* e = std::getenv("SPARK_PLUG_LOOP_HBLEND"); e && *e) {
        loop_hblend = std::clamp(dflash2_env::read_float("SPARK_PLUG_LOOP_HBLEND", loop_hblend, true), 0.f, 1.f);
      }
      has_loop_ctrl = true;
      if (model.contains("loop_controller.start_layer")) {
        const Bf* sl_dev = load("loop_controller.start_layer", {1});
        Bf h_sl{};
        CUDA_CHECK(cudaMemcpyAsync(&h_sl, sl_dev, sizeof(Bf), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        loop_start_layer = std::clamp((int)std::lround(__bfloat162float(h_sl)), 0, LayerCount - 1);
      }
      if (const char* e = std::getenv("SPARK_PLUG_LOOP_START_LAYER"); e && *e) {
        loop_start_layer = std::clamp(std::atoi(e), 0, LayerCount - 1);
      }
      if (model.contains("loop_refiner.0.self_attn.q_proj.weight")) {
        loop_out_gate = load("loop_controller.out_gate", {2, H});
        loop_refiner_norm = load("loop_controller.refiner_norm.weight", {H});
        loop_prev_x = allocate(Block * H);
        for (int ri = 0; ri < 2; ++ri) {
          auto& l = refiner_layers[ri];
          const std::string rprefix = "loop_refiner." + std::to_string(ri) + ".";
          auto rconv = [&](const std::string& name) {
            return Conv{load(rprefix + name + ".base_kernel", {2, 2, H}),
                        linear(rprefix + name + ".kernel_projection.weight", Coefficients, H, fp8_conv)};
          };
          l.pre = load(rprefix + "input_layernorm.weight", {H});
          l.post = load(rprefix + "post_attention_layernorm.weight", {H});
          l.qnorm = load(rprefix + "self_attn.q_norm.weight", {D});
          l.knorm = load(rprefix + "self_attn.k_norm.weight", {D});
          l.attention = rconv("attention_conv");
          l.mlp = rconv("mlp_conv");
          l.qkv = projection_group(rprefix, {{"self_attn.q_proj.weight", Q, l.q}, {"self_attn.k_proj.weight", KV, l.k},
                                             {"self_attn.v_proj.weight", KV, l.v}}, shared_nvfp4 && nvfp4);
          l.gate_up = projection_group(rprefix, {{"mlp.gate_proj.weight", I, l.gate}, {"mlp.up_proj.weight", I, l.up}},
                                       shared_nvfp4 && (nvfp4 || hybrid));
          l.o = linear(rprefix + "self_attn.o_proj.weight", H, Q, true);
          l.down = linear(rprefix + "mlp.down_proj.weight", H, I, true);
          if (fused_proj) {
            if (!l.qkv.rows) l.qkv = concatenate_rows({&l.q, &l.k, &l.v});
            if (!l.gate_up.rows) l.gate_up = concatenate_rows({&l.gate, &l.up});
          }
          // Share exact ctx KV rings with base layers[3] and layers[4] -> ZERO extra commit cost!
          l.keys = layers[3 + ri].keys;
          l.values = layers[3 + ri].values;
          l.rope_theta = layers[3 + ri].rope_theta;
        }
        has_loop_refiner = true;
      }
      std::fprintf(stderr, "[dflash2] LoopDFlash2 LoopController loaded (rank=64, max_loops=3, refiner_2l=%d, h_blend=%.3f, start_layer=%d, forget_gain_T=1)\n",
                   (int)has_loop_refiner, loop_hblend, loop_start_layer);
    }
    if (fc.fp8.w && dump_dir.empty() && enabled_by_default("INGINE_DFLASH2_FUSED_COMMIT"))
      pack_commit_weights();
    {
      const char* prec_str = (precision == "fp8") ? "fp8"
                           : (precision == "hybrid") ? "hybrid"
                           : nvfp4 ? "nvfp4" : "bf16";
      std::fprintf(stderr, "[dflash2] precision=%s (nvfp4=%d, fp8_fc=%d, fused_commit=%d)\n",
                   prec_str, (int)nvfp4, fc.fp8.w ? 1 : 0, all_commit_kv.w ? 1 : 0);
    }
    ctx = allocate(CommitBatch * H);
    commit_k = allocate(CommitBatch * kv_dim);
    commit_v = allocate(CommitBatch * kv_dim);
    x = allocate(Block * H);
    normed = allocate(Block * H);
    convolved = allocate(Block * H);
    coeff = allocate(Block * Coefficients);
    q = allocate(Block * q_dim);
    key = allocate(Block * kv_dim);
    value = allocate(Block * kv_dim);
    block_key = allocate(Block * kv_dim);
    attention = allocate(Block * q_dim);
    int attention_workspace = q_heads * (gqa ? GqaSplits : MaxSplits) * (D + 2);
    // projection holds q_proj ([Block, q_dim]) as well as o_proj/down_proj ([Block, H]).
    projection = allocate(Block * std::max(q_dim, H));
    gate = allocate(Block * i_dim);
#ifdef INGINE_HAS_MEGAKERNEL
    persistent = !std::getenv("INKLING_DFLASH2_PROFILE") && dump_dir.empty() &&
                 kernels::mega::enabled("INGINE_SM100_DRAFT_MEGAKERNEL");
    // The persistent kernel uses this idle workspace for eight FP32 K stripes per matrix.
    if (persistent) attention_workspace = std::max(attention_workspace, 8 * std::max(H, 2 * i_dim));
#endif
    attention_partial = allocate<float>(Block * attention_workspace);
    if (separate_gate_up) up = allocate(Block * i_dim);
    fp4_scratch = (nvfp4 || hybrid) && !direct_nvfp4 ? allocate<float>(Block * fp4_width) : nullptr;
    projected = allocate(Proposals * Rank);
    if (!fused_selector || !dump_dir.empty())
      lattice = allocate<float>(Proposals * draft::DFLASH2_SUPPORT * draft::DFLASH2_SUPPORT);
    tokens = allocate<int>(Proposals);
    confidence = allocate<float>(Proposals);
    temperature = allocate<float>(1);
    seed = allocate<std::uint64_t>(1);
    support.ids = allocate<int>(Proposals * draft::DFLASH2_SUPPORT);
    support.probs = allocate<float>(Proposals * draft::DFLASH2_SUPPORT);
    support.picked = allocate<int>(Proposals);
  }

  template <typename T>
  void dump(const char* name, const T* values, std::size_t count, bool append = false) {
    std::vector<T> data(count);
    CUDA_CHECK(cudaMemcpyAsync(data.data(), values, count * sizeof(T), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    std::ofstream file(dump_dir / name, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    if (!file.write(reinterpret_cast<const char*>(data.data()), count * sizeof(T)))
      throw std::runtime_error("Could not write DFlash2 fixture");
  }

  void fp8_block(const Bf* input, const kernels::dense::Matrix& w, Bf* out) {
    for (int row = 0; row < Block; row += DefaultBlock)
      kernels::dense::dflash2_fp8(input + row * w.cols, w, out + row * w.rows, s);
  }

  void linear(const Bf* input, int n, const Linear& w, Bf* out) {
    const int cols = w.cols;
    if (w.fp8.w && n == Block) {
      fp8_block(input, w.fp8, out);
    } else if (w.bf16) {
      gemm.run(input, n, w.bf16, w.rows, w.cols, out, s);
    } else {
      for (int first = 0; first < n; first += Block) {
        const int rows = std::min(Block, n - first);
        if (direct_nvfp4) {
          head::project_nvfp4_bf16(input + first * cols, rows, cols, w.packed, out + first * w.rows, s);
          continue;
        }
        head::project_nvfp4(input + first * cols, rows, cols, w.packed, fp4_scratch, s);
        const int elements = rows * w.rows;
        convert<<<(elements + Threads - 1) / Threads, Threads, 0, s>>>(
            fp4_scratch, out + first * w.rows, elements);
      }
    }
  }

  void hidden_norm_rows(const Bf* input, const Bf* weight, int rows, Bf* out) {
    if (fast_kernels)
      normalize_hidden<<<rows, Threads, 0, s>>>(input, weight, out);
    else
      normalize<<<rows, Threads, 0, s>>>(input, weight, H, 1, -1, out, 0);
  }

  void head_norm_rows(const Bf* input, const Bf* weight, int rows, int heads, int pos,
                      Bf* out, int ring = 0, const int* position = nullptr, float rope_theta = 10000.f) {
    if (fast_kernels)
      normalize_head<<<rows * heads, Warp, 0, s>>>(input, weight, heads, pos, out, ring, position, rope_theta);
    else
      normalize<<<rows * heads, Threads, 0, s>>>(input, weight, D, heads, pos, out, ring, position, rope_theta);
  }

  void project_and_store_commit(int rows, int start, const int* device_start, const int* accepted, Bf* old) {
    fp8_block(ctx, all_commit_kv, all_commit_kv_out);
    const dim3 grid(rows * kv_heads, LayerCount);
    if (fast_kernels)
      store_commit_all_fast<true><<<grid, Warp, 0, s>>>(all_commit_kv_out, commit_rings, kv_heads,
                                                       start, device_start, accepted, old, Block);
    else
      store_commit_all_fast<false><<<grid, Threads, 0, s>>>(all_commit_kv_out, commit_rings, kv_heads,
                                                          start, device_start, accepted, old, Block);
  }

  void commit(const Bf* taps, int n, int start, bool decode) {
    if (start != length || n < 0)
      throw std::invalid_argument("DFlash2 commit must append to the committed context");
    if (n == 0) return;
    if (!dump_dir.empty() && !dump_written) dump("taps.bf16", taps, std::size_t(n) * 4 * H, start != 0);
    profile.used = 0;
    profile.pending_commit = decode && profile.enabled;
    if (profile.pending_commit) profile.begin(DraftProfile::Commit);
    const bool decode_fp8 = padded_taps && decode && n <= Block;
    if (decode_fp8 && n < Block) {
      CUDA_CHECK(cudaMemcpyAsync(padded_taps, taps, n * 4 * H * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
      CUDA_CHECK(cudaMemsetAsync(padded_taps + n * 4 * H, 0, (Block - n) * 4 * H * sizeof(Bf), s));
    }
    // Any earlier rows in an oversized commit are outside the resulting ring.
    for (int first = std::max(0, n - W); first < n; first += CommitBatch) {
      const int count = std::min(CommitBatch, n - first);
      const int pos = start + first;
      const int projected_rows = decode_fp8 ? Block : count;
      if (decode_fp8) {
        fp8_block(n == Block ? taps : padded_taps, fc.fp8, ctx);
      } else {
        gemm.run(taps + std::size_t(first) * 4 * H, count, fc.bf16, H, 4 * H, ctx, s);
      }
      hidden_norm_rows(ctx, hidden_norm, projected_rows, ctx);
      if (decode_fp8 && all_commit_kv.w) {
        project_and_store_commit(count, pos, nullptr, nullptr, nullptr);
        continue;
      }
      for (const auto& l : layers) {
        linear(ctx, projected_rows, l.k, commit_k);
        linear(ctx, projected_rows, l.v, commit_v);
        head_norm_rows(commit_k, l.knorm, count, kv_heads, pos, l.keys, W, nullptr, l.rope_theta);
        const int slot = pos % W;
        const int contiguous = std::min(count, W - slot);
        CUDA_CHECK(cudaMemcpyAsync(l.values + slot * kv_dim, commit_v, contiguous * kv_dim * sizeof(Bf),
                                   cudaMemcpyDeviceToDevice, s));
        if (contiguous < count)
          CUDA_CHECK(cudaMemcpyAsync(l.values, commit_v + contiguous * kv_dim,
                                     (count - contiguous) * kv_dim * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
      }
    }
    CUDA_CHECK(cudaGetLastError());
    length += n;
    if (decode) profile.end();
  }

  void commit8(const Bf* const aux[8], int n, int start, bool decode) {
    if (start != length || n < 0)
      throw std::invalid_argument("DFlash2 commit8 must append to the committed context");
    if (n == 0) return;
    profile.used = 0;
    profile.pending_commit = decode && profile.enabled;
    if (profile.pending_commit) profile.begin(DraftProfile::Commit);
    for (int first = std::max(0, n - W); first < n; first += CommitBatch) {
      const int count = std::min(CommitBatch, n - first);
      const int pos = start + first;
      for (int t = 0; t < 8; ++t) {
        gemm.run(aux[t] + std::size_t(first) * H, count, dflare_w[t], H, H,
                 dflare_u + std::size_t(t) * count * H, s);
      }
      for (int li = 0; li < int(layers.size()); ++li) {
        k_dflare_mix_norm<<<count, 256, 0, s>>>(dflare_u, dflare_gate + li * 8, hidden_norm, ctx, count, H);
        const auto& l = layers[li];
        linear(ctx, count, l.k, commit_k);
        linear(ctx, count, l.v, commit_v);
        head_norm_rows(commit_k, l.knorm, count, kv_heads, pos, l.keys, W, nullptr, l.rope_theta);
        const int slot = pos % W;
        const int contiguous = std::min(count, W - slot);
        CUDA_CHECK(cudaMemcpyAsync(l.values + slot * kv_dim, commit_v, contiguous * kv_dim * sizeof(Bf),
                                   cudaMemcpyDeviceToDevice, s));
        if (contiguous < count)
          CUDA_CHECK(cudaMemcpyAsync(l.values, commit_v + contiguous * kv_dim,
                                     (count - contiguous) * kv_dim * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
      }
    }
    CUDA_CHECK(cudaGetLastError());
    length += n;
    if (decode) profile.end();
  }

  Bf* undo_keys(int layer) const { return undo + layer * 2 * Block * kv_dim; }
  Bf* undo_values(int layer) const { return undo_keys(layer) + Block * kv_dim; }

  void record_commit(int rows) {
    if (fc.fp8.w)
      fp8_block(commit_taps, fc.fp8, ctx);
    else
      gemm.run(commit_taps, rows, fc.bf16, H, 4 * H, ctx, s);
    hidden_norm_rows(ctx, hidden_norm, rows, ctx);
    if (all_commit_kv.w) {
      project_and_store_commit(rows, 0, device_position, round.accepted, undo);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
    for (int i = 0; i < int(layers.size()); ++i) {
      const auto& l = layers[i];
      linear(ctx, rows, l.k, commit_k);
      linear(ctx, rows, l.v, commit_v);
      if (fast_kernels) {
        store_commit<true><<<rows * kv_heads, Warp, 0, s>>>(commit_k, commit_v, {l.keys, l.values, l.knorm, l.rope_theta}, kv_heads,
            device_position, round.accepted, undo_keys(i), undo_values(i));
      } else {
        store_commit<false><<<rows * kv_heads, Threads, 0, s>>>(commit_k, commit_v, {l.keys, l.values, l.knorm, l.rope_theta}, kv_heads,
            device_position, round.accepted, undo_keys(i), undo_values(i));
      }
    }
    CUDA_CHECK(cudaGetLastError());
  }

  void bind_round(const draft::RoundInputs& inputs) {
    if (commit_graph) {
      cudaGraphExecDestroy(commit_graph);
      commit_graph = nullptr;
    }
    round = inputs;
    if (!commit_taps) commit_taps = padded_taps ? padded_taps : allocate(Block * 4 * H);
    if (!undo) undo = allocate(layers.size() * 2 * Block * kv_dim);

    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaGraphCreate(&graph, 0));
    struct GraphOwner {
      cudaGraph_t graph;
      ~GraphOwner() { cudaGraphDestroy(graph); }
    } owner{graph};
    auto capture = [&](cudaGraph_t body, int rows) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(s, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
      try {
        record_commit(rows);
      } catch (...) {
        cudaGraph_t failed = nullptr;
        cudaStreamEndCapture(s, &failed);
        throw;
      }
      cudaGraph_t captured = nullptr;
      CUDA_CHECK(cudaStreamEndCapture(s, &captured));
    };
    if (fc.fp8.w) {
      capture(graph, Block);
    } else {
      // BF16 cuBLASLt plans are specific to M. Select the same plan the host
      // commit uses for the actual accepted count.
      cudaGraphConditionalHandle handle;
      CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0));
      cudaKernelNodeParams select{};
      auto* accepted = round.accepted;
      void* args[] = {&accepted, &handle};
      select.func = reinterpret_cast<void*>(select_commit_count);
      select.gridDim = dim3(1);
      select.blockDim = dim3(1);
      select.kernelParams = args;
      cudaGraphNode_t select_node = nullptr;
      CUDA_CHECK(cudaGraphAddKernelNode(&select_node, graph, nullptr, 0, &select));
      cudaGraphNodeParams branch{};
      branch.type = cudaGraphNodeTypeConditional;
      branch.conditional.handle = handle;
      branch.conditional.type = cudaGraphCondTypeSwitch;
      branch.conditional.size = Block;
      cudaGraphNode_t switch_node = nullptr;
      CUDA_CHECK(cudaGraphAddNode(&switch_node, graph, &select_node, nullptr, 1, &branch));
      for (int i = 0; i < Block; ++i) capture(branch.conditional.phGraph_out[i], i + 1);
    }
    CUDA_CHECK(cudaGraphInstantiate(&commit_graph, graph, 0));
    CUDA_CHECK(cudaGraphUpload(commit_graph, s));
  }

  void bind_embeddings(const Bf* weight, const float* norm) {
    if (embed || !weight || !norm)
      throw std::invalid_argument("DFlash2 requires target embeddings");
    embed = weight;
    embed_norm = norm;
    if (!fused_embed) {
      embeddings = allocate(Block * H);
      embed_output = allocate<float>(Block * H);
    }
    ids = allocate<int64_t>(Block);
    anchor_dev = allocate<int>(1);
  }

  void prepare(const Conv& conv) {
    linear(normed, Block, conv.projection, coeff);
    convolution<<<dim3((H + Threads - 1) / Threads, Block), Threads, 0, s>>>(
        normed, coeff, conv.base, 0, convolved, false);
  }

  void residual(const Conv& conv) {
    convolution<<<dim3((H + Threads - 1) / Threads, Block), Threads, 0, s>>>(
        projection, coeff, conv.base, 1, x, true);
  }

  bool fuse_residual_norm() const { return fast_kernels; }

  void residual_and_norm(const Conv& conv, const Bf* weight) {
    residual_conv_and_norm<<<Block, Threads, 0, s>>>(projection, coeff, conv.base, weight, x, normed);
  }

  template <bool Fused>
  void run_swiglu(const Bf* gate_src, const Bf* up_src) {
    if (fast_kernels) {
      const int width = i_dim / VectorWidth;
      const int blocks = (Block * width + SwigluThreads - 1) / SwigluThreads;
      swiglu_fast<Fused><<<blocks, SwigluThreads, 0, s>>>(gate_src, up_src, width, gate, Block);
    } else {
      swiglu<Fused><<<Block * i_dim / Threads, Threads, 0, s>>>(gate_src, up_src, i_dim, gate);
    }
  }

  template <int LocalQHeads, int LocalKVHeads>
  void run_attention(const DraftLayer& l, int splits, const int* position, bool may_be_short) {
    if (Block == WideBlock) {
      if (!splits || may_be_short) {
        if (fast_kernels) {
          gqa_attention_short<LocalQHeads, LocalKVHeads, WideBlock>
              <<<dim3(LocalKVHeads, WideBlock * QPerKV / GqaShortRows), Threads, 0, s>>>(
              q, l.keys, l.values, block_key, value, length, attention, position, may_be_short);
        } else {
          attend<LocalQHeads, LocalKVHeads, WideBlock><<<WideBlock * LocalQHeads, Threads, 0, s>>>(
              q, l.keys, l.values, block_key, value, length, attention, position, may_be_short);
        }
      }
      if (splits) {
        attend_split<LocalQHeads, LocalKVHeads, WideBlock>
            <<<dim3(WideBlock * LocalQHeads, splits), Threads, 0, s>>>(
            q, l.keys, l.values, block_key, value, length, attention_partial, position);
        merge_attention<MaxSplits, AttentionTile, WideBlock><<<WideBlock * LocalQHeads, Threads, 0, s>>>(
            attention_partial, splits, attention, position);
      }
      return;
    }
    if (!splits || may_be_short) {
      if (fast_kernels) {
        gqa_attention_short<LocalQHeads, LocalKVHeads>
            <<<dim3(LocalKVHeads, GqaRows / GqaShortRows), Threads, 0, s>>>(
            q, l.keys, l.values, block_key, value, length, attention, position, may_be_short);
      } else {
        attend<LocalQHeads, LocalKVHeads><<<Block * LocalQHeads, Threads, 0, s>>>(
            q, l.keys, l.values, block_key, value, length, attention, position, may_be_short);
      }
    }
    if (!splits) return;
    if (gqa) {
      const int tiles = (std::min(length, W - 1) + Block + GqaTile - 1) / GqaTile;
      const int grid_tiles = position ? GqaSplits : tiles;
      gqa_attention<LocalQHeads, LocalKVHeads><<<dim3(LocalKVHeads, grid_tiles), Threads, 0, s>>>(
          q, l.keys, l.values, block_key, value, length, attention_partial, position);
      merge_attention<GqaSplits, GqaTile><<<Block * LocalQHeads, Threads, 0, s>>>(
          attention_partial, tiles, attention, position);
    } else {
      attend_split<LocalQHeads, LocalKVHeads><<<dim3(Block * LocalQHeads, splits), Threads, 0, s>>>(
          q, l.keys, l.values, block_key, value, length, attention_partial, position);
      merge_attention<MaxSplits, AttentionTile><<<Block * LocalQHeads, Threads, 0, s>>>(
          attention_partial, splits, attention, position);
    }
  }

  void layer_attn_partial_layer(const DraftLayer& l, int splits, const int* position,
                                bool may_be_short = false, bool pre_normalized = false) {
    profile.begin(DraftProfile::Conv);
    if (!pre_normalized) hidden_norm_rows(x, l.pre, Block, normed);
    prepare(l.attention);
    profile.end();
    profile.begin(DraftProfile::Linear);
    if (l.qkv.rows) {
      linear(convolved, Block, l.qkv, qkv);
      const int heads = Block * (q_heads + 2 * kv_heads);
      if (fast_kernels) {
        normalize_qkv_fast<<<heads, Warp, 0, s>>>(
            qkv, l.qnorm, l.knorm, q_heads, kv_heads, length, position, q, block_key, value, l.rope_theta);
      } else {
        normalize_qkv<<<heads, Threads, 0, s>>>(
            qkv, l.qnorm, l.knorm, q_heads, kv_heads, length, position, q, block_key, value, l.rope_theta);
      }
    } else {
      linear(convolved, Block, l.q, projection);
      head_norm_rows(projection, l.qnorm, Block, q_heads, length, q, 0, position, l.rope_theta);
      linear(convolved, Block, l.k, key);
      head_norm_rows(key, l.knorm, Block, kv_heads, length, block_key, 0, position, l.rope_theta);
      linear(convolved, Block, l.v, value);
    }
    profile.end();
    profile.begin(DraftProfile::Attention);
    run_attention<QHeads, KVHeads>(l, splits, position, may_be_short);
    profile.end();
    profile.begin(DraftProfile::Linear);
    linear(attention, Block, l.o, projection);
    profile.end();
  }

  void layer_mlp_partial_layer(const DraftLayer& l) {
    profile.begin(DraftProfile::Conv);
    if (fuse_residual_norm()) {
      residual_and_norm(l.attention, l.post);
    } else {
      residual(l.attention);
      hidden_norm_rows(x, l.post, Block, normed);
    }
    prepare(l.mlp);
    profile.end();
    profile.begin(DraftProfile::Linear);
    if (l.gate_up.rows) {
      linear(convolved, Block, l.gate_up, gate_up);
      run_swiglu<true>(gate_up, gate_up + i_dim);
    } else {
      linear(convolved, Block, l.gate, gate);
      linear(convolved, Block, l.up, up);
      run_swiglu<false>(gate, up);
    }
    linear(gate, Block, l.down, projection);
    profile.end();
  }

  void layer_mlp_epilogue_layer(const DraftLayer& l, const Bf* next_norm = nullptr) {
    profile.begin(DraftProfile::Conv);
    if (next_norm) residual_and_norm(l.mlp, next_norm);
    else residual(l.mlp);
    profile.end();
  }

  void forward_refiner(const int* position, int splits, bool may_be_short, bool first_pre_normalized) {
    const bool fuse_norm = fuse_residual_norm();
    for (int i = 0; i < 2; ++i) {
      const auto& l = refiner_layers[i];
      layer_attn_partial_layer(l, splits, position, may_be_short, i == 0 ? first_pre_normalized : fuse_norm);
      layer_mlp_partial_layer(l);
      const Bf* next_norm = (fuse_norm && i == 0) ? refiner_layers[1].pre : nullptr;
      layer_mlp_epilogue_layer(l, next_norm);
    }
    CUDA_CHECK(cudaGetLastError());
  }

  void layer_attn_partial(int idx, int splits, const int* position,
                          bool may_be_short = false, bool pre_normalized = false) {
    const auto& l = layers[idx];
    profile.begin(DraftProfile::Conv);
    if (!pre_normalized) hidden_norm_rows(x, l.pre, Block, normed);
    prepare(l.attention);
    profile.end();
    profile.begin(DraftProfile::Linear);
    if (l.qkv.rows) {
      linear(convolved, Block, l.qkv, qkv);
      const int heads = Block * (q_heads + 2 * kv_heads);
      if (fast_kernels) {
        normalize_qkv_fast<<<heads, Warp, 0, s>>>(
            qkv, l.qnorm, l.knorm, q_heads, kv_heads, length, position, q, block_key, value, l.rope_theta);
      } else {
        normalize_qkv<<<heads, Threads, 0, s>>>(
            qkv, l.qnorm, l.knorm, q_heads, kv_heads, length, position, q, block_key, value, l.rope_theta);
      }
    } else {
      linear(convolved, Block, l.q, projection);
      head_norm_rows(projection, l.qnorm, Block, q_heads, length, q, 0, position, l.rope_theta);
      linear(convolved, Block, l.k, key);
      head_norm_rows(key, l.knorm, Block, kv_heads, length, block_key, 0, position, l.rope_theta);
      linear(convolved, Block, l.v, value);
    }
    profile.end();
    profile.begin(DraftProfile::Attention);
    run_attention<QHeads, KVHeads>(l, splits, position, may_be_short);
    profile.end();
    profile.begin(DraftProfile::Linear);
    linear(attention, Block, l.o, projection);
    profile.end();
  }

  void layer_mlp_partial(int idx) {
    const auto& l = layers[idx];
    profile.begin(DraftProfile::Conv);
    if (fuse_residual_norm()) {
      residual_and_norm(l.attention, l.post);
    } else {
      residual(l.attention);
      hidden_norm_rows(x, l.post, Block, normed);
    }
    prepare(l.mlp);
    profile.end();
    profile.begin(DraftProfile::Linear);
    if (l.gate_up.rows) {
      linear(convolved, Block, l.gate_up, gate_up);
      run_swiglu<true>(gate_up, gate_up + i_dim);
    } else {
      linear(convolved, Block, l.gate, gate);
      linear(convolved, Block, l.up, up);
      run_swiglu<false>(gate, up);
    }
    linear(gate, Block, l.down, projection);
    profile.end();
  }

  void layer_mlp_epilogue(int idx, const Bf* next_norm = nullptr) {
    profile.begin(DraftProfile::Conv);
    if (next_norm) residual_and_norm(layers[idx].mlp, next_norm);
    else residual(layers[idx].mlp);
    profile.end();
  }

  void project_head(const Bf* hidden) {
    const auto matrix = draft_head.matrix();
    if (small_head) {
      head::project_nvfp4_topk16_small(hidden, Proposals, H, matrix, draft_head.token_ids(),
                                     top_values, top_ids, top_workspace, s, draft_head.live_rows_device());
      return;
    }
    if (fused_head) {
      // The batch head ranks raw FP32 dots. The legacy path keeps its BF16-rounded logits.
      batch::head_topk16_nvfp4(hidden, H, matrix, Proposals, top_workspace, top_values, top_ids, s,
                               draft_head.live_rows_device());
      return;
    }
    head::project_nvfp4(hidden, Proposals, H, matrix, unary, s);
    kernels::draft::topk_candidates(unary, Proposals, matrix.rows, draft_head.token_ids(),
                                    pool_values, pool_ids, top_workspace, s);
    best16<<<Proposals, Threads, 0, s>>>(pool_values, pool_ids, top_values, top_ids);
  }

  float draft_temperature(float target_temp) const {
    if (!(target_temp > 0.f)) return 0.f;
    if (selector_temp == 1.f) return target_temp;
    return std::clamp(target_temp * selector_temp, std::numeric_limits<float>::min(),
                      std::numeric_limits<float>::max());
  }

  const int* select(const int* candidates, const float* logits, const int* anchor, bool proposal) {
    linear(normed + H, Proposals, selector, projected);
    const auto* temp = proposal ? temperature : nullptr;
    if (fused_selector && dump_dir.empty()) {
      draft::dflash2_fused_selector(candidates, logits, projected, pred, succ, anchor, tokens,
                                    confidence, cumulative, temp, seed, support, s, edge_scale, Proposals);
    } else {
      draft::dflash2_lattice_selector(candidates, logits, projected, pred, succ, anchor, lattice, tokens,
                                      confidence, cumulative, temp, seed, support, s, edge_scale, Proposals);
    }
    return tokens;
  }

  const Bf* forward(const Bf* embeds, const int* position = nullptr, int splits = -1,
                    bool may_be_short = false, bool first_pre_normalized = false, bool proposal = false,
                    int start_layer = 0) {
    if (splits < 0) splits = attention_splits(length);
    const bool fuse_norm = fuse_residual_norm();
    if (embeds != x)
      CUDA_CHECK(cudaMemcpyAsync(x, embeds, Block * H * sizeof(Bf), cudaMemcpyDeviceToDevice, s));
#ifdef INGINE_HAS_MEGAKERNEL
    if (persistent) {
      persistent_forward(position, proposal);
      return normed + H;
    }
#endif
    for (int i = start_layer; i < int(layers.size()); ++i) {
      layer_attn_partial(i, splits, position, may_be_short, i == start_layer ? first_pre_normalized : fuse_norm);
      layer_mlp_partial(i);
      const Bf* next_norm = nullptr;
      if (fuse_norm) next_norm = i + 1 < int(layers.size()) ? layers[i + 1].pre : final_norm;
      layer_mlp_epilogue(i, next_norm);
    }
    if (!fuse_norm) {
      profile.begin(DraftProfile::Embedding);
      hidden_norm_rows(x, final_norm, Block, normed);
      profile.end();
    }
    CUDA_CHECK(cudaGetLastError());
    return normed + H;
  }
};


DFlash2::DFlash2(const std::filesystem::path& path, cudaStream_t stream, bool nvfp4)
    : impl_(std::make_unique<Impl>(path, stream, nvfp4)) {}
DFlash2::~DFlash2() = default;

bool DFlash2::persistent_draft_enabled() const {
#ifdef INGINE_HAS_MEGAKERNEL
  return impl_->persistent;
#else
  return false;
#endif
}

int DFlash2::block_size() const { return impl_->Block; }

void DFlash2::bind_head(head::Nvfp4Matrix matrix, const Bf* embed, const float* embed_norm) {
  auto& d = *impl_;
  if (matrix.v_begin || matrix.rows < kernels::draft::CANDIDATES ||
      matrix.rows > Vocabulary || !matrix.codes || !matrix.scales)
    throw std::invalid_argument("DFlash2 requires the complete NVFP4 target head");
  d.bind_embeddings(embed, embed_norm);
  d.target_head = matrix;
  // Oracle dumps use full-vocabulary tensors with token IDs as row indices.
  int dyn_cap = 0;
  if (const char* dyn_env = std::getenv("INGINE_DFLASH2_SHORTLIST_DYN"); dyn_env && *dyn_env) {
    dyn_cap = std::max(0, std::atoi(dyn_env));
  }
  d.draft_head = kernels::draft::DFlash2DraftHead(matrix, d.s, d.dump_dir.empty(), nullptr, dyn_cap, 1);
  const int rows = d.draft_head.matrix().rows;
  // Opt-in only: batch head_topk16_nvfp4 uses TM=32 MMA tiles (+0.88 ms slower at M=7 solo than GEMV).
  d.fused_head = batch_head_requested() && !d.draft_head.token_ids() && d.dump_dir.empty();
  d.small_head = small_head_enabled();
  d.top_values = d.allocate<float>(d.Proposals * 16);
  d.top_ids = d.allocate<int>(d.Proposals * 16);
#ifdef INGINE_HAS_MEGAKERNEL
  if (d.persistent) return;
#endif
  if (d.fused_head) {
    d.top_workspace = d.allocate<std::byte>(batch::head_topk16_nvfp4_workspace_bytes(d.Proposals, rows));
  } else if (d.small_head) {
    d.top_workspace = d.allocate<std::byte>(head::nvfp4_topk16_small_workspace(d.Proposals, rows));
  } else {
    d.unary = d.allocate<float>(d.Proposals * rows);
    d.pool_values = d.allocate<float>(d.Proposals * draft::CANDIDATES);
    d.pool_ids = d.allocate<int>(d.Proposals * draft::CANDIDATES);
    const auto bytes = draft::topk_workspace_bytes(d.Proposals, rows);
    d.top_workspace = d.allocate<std::byte>(bytes);
    CUDA_CHECK(cudaMemsetAsync(d.top_workspace, 0, bytes, d.s));
  }
}

void DFlash2::bind_backbone_only(const Bf* embed, const float* embed_norm) {
  impl_->bind_embeddings(embed, embed_norm);
}

void DFlash2::warmup() {
  auto& d = *impl_;
  if (!d.device_position) return;  // Proposal dumps use the uncaptured path.

  DeviceBuffer taps(std::size_t(CommitBatch) * 4 * H * sizeof(Bf));
  CUDA_CHECK(cudaMemsetAsync(taps.p, 0, taps.bytes, d.s));
  d.commit(static_cast<const Bf*>(taps.p), 1, 0, false);
  propose(0, 0.f, 0, true);  // Initialize the kernels before capturing.
  d.profile.used = 0;
  propose(0, 0.f, 0, true);

  // The persistent kernel reads the position on device for every attention shape.
  const int warmup_limit = persistent_draft_enabled() ? 0 : W;
  for (int length = AttentionTile - d.Block + 1; length < warmup_limit; length += AttentionTile) {
    d.commit(static_cast<const Bf*>(taps.p), length - d.length, d.length, false);
    propose(0, 0.f, 0, true);
    if (length == AttentionTile - d.Block + 1 && supports_device_loop() &&
        enabled_by_default("INGINE_DFLASH2_DEVICE_LOOP")) {
      launch_proposal(AttentionTile, true);
    }
    if (d.gqa) break;
  }
  CUDA_CHECK(cudaStreamSynchronize(d.s));
  reset();
}

const int* DFlash2::propose(int anchor) {
  return propose(anchor, 0.f, 0);
}

const int* DFlash2::propose(int anchor, float temperature, std::uint64_t seed) {
  return propose(anchor, temperature, seed, false);
}

bool DFlash2::has_loop_controller() const {
  return impl_->has_loop_ctrl;
}

const int* DFlash2::propose_dloop(int anchor, const int* h_prefix, int prefix_len, float temperature, std::uint64_t seed, int loop_r) {
  auto& d = *impl_;
  DLoopPrefix16 pfx{};
  pfx.len = std::clamp(prefix_len, 0, d.Block - 1);
  for (int i = 0; i < pfx.len; ++i) pfx.toks[i] = h_prefix[i];
  const float draft_temp = d.draft_temperature(temperature);
  input_ids_dloop<<<1, d.Block, 0, d.s>>>(d.ids, d.anchor_dev, anchor, pfx, d.device_position, d.length,
                                          d.temperature, draft_temp, d.seed, seed,
                                          d.loop_r_dev, loop_r, d.loop_pfx_len_dev);
  if (d.has_loop_ctrl && loop_r >= 1) {
    if (loop_r == 1 && d.loop_hblend < 0.999f && d.loop_prev_normed) {
      CUDA_CHECK(cudaMemcpyAsync(d.loop_prev_normed, d.normed, d.Block * H * sizeof(Bf), cudaMemcpyDeviceToDevice, d.s));
    }
    launch_loop_proposal(d.length);
  } else {
    launch_proposal(d.length);
  }
  return d.tokens;
}

const int* DFlash2::propose(int anchor, float temperature, std::uint64_t seed, bool warming_up) {
  auto& d = *impl_;
  const int vocab_limit = d.target_head.codes ? d.target_head.rows : Vocabulary;
  if (!d.embed || anchor < 0 || anchor >= vocab_limit)
    throw std::invalid_argument("Invalid DFlash2 anchor or missing target head");
  // Reserve a consistent commit span for every graph, including the initial proposal.
  if (d.profile.enabled && d.profile.used == 0) {
    d.profile.begin(DraftProfile::Commit);
    d.profile.end();
  }
  const float draft_temp = d.draft_temperature(temperature);
  input_ids<<<1, d.Block, 0, d.s>>>(d.ids, d.anchor_dev, anchor, d.device_position, d.length,
                                 d.temperature, draft_temp, d.seed, seed);
  launch_proposal(d.length);
  const auto* hidden = d.normed + H;
  if (!warming_up) d.profile.finish(d.length);
  const auto* tokens = d.tokens;
  if (!d.dump_dir.empty() && !d.dump_written && d.proposal_round++ == d.dump_round) {
    const auto elements = std::size_t(d.target_head.rows) * H;
    d.dump("head_codes.u8", d.target_head.codes, elements / 2);
    d.dump("head_scales.u8", d.target_head.scales, elements / 16);
    const float scale = d.target_head.outer_scale;
    std::ofstream scale_file(d.dump_dir / "head_scale.f32", std::ios::binary);
    if (!scale_file.write(reinterpret_cast<const char*>(&scale), sizeof(scale)))
      throw std::runtime_error("Could not write DFlash2 head scale");
    d.dump("embeddings.bf16", d.embeddings, d.Block * H);
    d.dump("hidden.bf16", hidden, d.Proposals * H);
    d.dump("unary.f32", d.unary, d.Proposals * d.target_head.rows);
    d.dump("top.i32", d.top_ids, d.Proposals * 16);
    d.dump("anchor.i32", d.anchor_dev, 1);
    d.dump("tokens.i32", tokens, d.Proposals);
    const int rows = std::min(d.length, W);
    const int first_slot = (d.length - rows) % W;
    const int contiguous = std::min(rows, W - first_slot);
    if (rows) {
      for (std::size_t i = 0; i < d.layers.size(); ++i) {
        const auto& layer = d.layers[i];
        for (const auto& [name, data] : {std::pair{"keys", layer.keys}, {"values", layer.values}}) {
          const auto file = std::string(name) + "-" + std::to_string(i) + ".bf16";
          d.dump(file.c_str(), data + first_slot * d.kv_dim, contiguous * d.kv_dim);
          if (contiguous < rows)
            d.dump(file.c_str(), data, (rows - contiguous) * d.kv_dim, true);
        }
      }
    }
    d.dump_written = true;
  }
  return tokens;
}

void DFlash2::launch_proposal(int max_position, bool may_be_short) {
  auto& d = *impl_;
  d.draft_head.flush(d.s);
  const int splits = d.attention_splits(max_position);
  auto launch = [&](const int* position) {
    d.profile.begin(DraftProfile::Embedding);
    if (d.fused_embed) {
      embed_and_pre_norm<<<d.Block, Threads, 0, d.s>>>(d.ids, d.embed, d.embed_norm, d.layers.front().pre, d.x, d.normed);
    } else {
      kernels::dense::embed(d.ids, d.Block, d.embed, d.embed_norm, d.embed_output, false, d.s);
      convert<<<d.Block * H / Threads, Threads, 0, d.s>>>(d.embed_output, d.embeddings, d.Block * H);
    }
    d.profile.end();
    const auto* hidden = d.forward(d.fused_embed ? d.x : d.embeddings, position, splits, may_be_short, d.fused_embed, true);
    if (!d.target_head.codes) return;
    d.profile.begin(DraftProfile::Head);
    if (!persistent_draft_enabled()) d.project_head(hidden);
    d.profile.end();
    d.profile.begin(DraftProfile::Selector);
    d.select(d.top_ids, d.top_values, d.anchor_dev, true);
    d.profile.end();
  };
  if (d.device_position && d.warmed) {
    const int graph_index = persistent_draft_enabled() ? 0 :
        (may_be_short ? MaxSplits + 1 : (d.gqa && splits ? 1 : splits));
    auto& graph = d.graphs[graph_index];
    if (!graph) {
      d.profile.capturing = true;
      CUDA_CHECK(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal));
      try {
        launch(d.device_position);
      } catch (...) {
        cudaGraph_t failed = nullptr;
        cudaStreamEndCapture(d.s, &failed);
        if (failed) cudaGraphDestroy(failed);
        throw;
      }
      d.profile.capturing = false;
      d.graph_profile_spans[graph_index] = d.profile.used;
      cudaGraph_t captured = nullptr;
      CUDA_CHECK(cudaStreamEndCapture(d.s, &captured));
      const auto status = cudaGraphInstantiate(&graph, captured, 0);
      cudaGraphDestroy(captured);
      CUDA_CHECK(status);
    }
    d.profile.used = d.graph_profile_spans[graph_index];
    CUDA_CHECK(cudaGraphLaunch(graph, d.s));
  } else {
    launch(d.device_position);
    d.warmed = true;
  }
}

void DFlash2::launch_loop_proposal(int max_position, bool may_be_short) {
  auto& d = *impl_;
  d.draft_head.flush(d.s);
  const int splits = d.attention_splits(max_position);
  auto launch = [&](const int* position) {
    const Bf* hidden = nullptr;
    if (d.has_loop_refiner) {
      CUDA_CHECK(cudaMemcpyAsync(d.loop_prev_x, d.x, d.Block * H * sizeof(Bf), cudaMemcpyDeviceToDevice, d.s));
      const Bf* pre_w = d.fused_embed ? d.refiner_layers[0].pre : nullptr;
      k_loop_embed_gate_pre_norm<<<d.Block, 256, 0, d.s>>>(
          d.ids, d.embed, d.embed_norm,
          d.loop_msg_norm, d.loop_down, d.loop_forget_T, d.loop_gain_T, d.loop_step_emb,
          d.loop_r_dev, pre_w, d.x, d.normed);
      d.forward_refiner(position, splits, may_be_short, d.fused_embed);
      k_loop_residual_gate_and_norm<<<d.Block, 256, 0, d.s>>>(
          d.loop_prev_x, d.x, d.loop_out_gate, d.loop_r_dev, d.loop_refiner_norm, d.x, d.normed);
      hidden = d.normed + H;
    } else {
      const int sl = d.loop_start_layer;
      const Bf* pre_w = d.fused_embed ? d.layers[sl].pre : nullptr;
      k_loop_embed_gate_pre_norm<<<d.Block, 256, 0, d.s>>>(
          d.ids, d.embed, d.embed_norm,
          d.loop_msg_norm, d.loop_down, d.loop_forget_T, d.loop_gain_T, d.loop_step_emb,
          d.loop_r_dev, pre_w, d.x, d.normed);
      hidden = d.forward(d.x, position, splits, may_be_short, d.fused_embed, true, sl);
      if (d.loop_hblend < 0.999f && d.loop_prev_normed) {
        const int total = d.Proposals * H;
        k_blend_bf16<<<(total + 255) / 256, 256, 0, d.s>>>(d.loop_prev_normed + H, d.normed + H, d.loop_hblend, total);
      }
    }
    if (!d.target_head.codes) return;
    if (!persistent_draft_enabled()) d.project_head(hidden);
    if (d.loop_pfx_len_dev) {
      k_patch_loop_boundary_pred<<<1, 1, 0, d.s>>>(d.top_ids, d.ids, d.loop_pfx_len_dev, d.Proposals);
    }
    d.select(d.top_ids, d.top_values, d.anchor_dev, true);
  };
  if (d.device_position && d.warmed) {
    const int graph_index = persistent_draft_enabled() ? 0 :
        (may_be_short ? MaxSplits + 1 : (d.gqa && splits ? 1 : splits));
    auto& graph = d.loop_graphs[graph_index];
    if (!graph) {
      CUDA_CHECK(cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal));
      try {
        launch(d.device_position);
      } catch (...) {
        cudaGraph_t failed = nullptr;
        cudaStreamEndCapture(d.s, &failed);
        if (failed) cudaGraphDestroy(failed);
        throw;
      }
      cudaGraph_t captured = nullptr;
      CUDA_CHECK(cudaStreamEndCapture(d.s, &captured));
      const auto status = cudaGraphInstantiate(&graph, captured, 0);
      cudaGraphDestroy(captured);
      CUDA_CHECK(status);
    }
    CUDA_CHECK(cudaGraphLaunch(graph, d.s));
  } else {
    launch(d.device_position);
  }
}

bool DFlash2::supports_device_loop() const {
  const auto& d = *impl_;
  return d.target_head.codes && d.device_position && !d.profile.enabled;
}

const int* DFlash2::tokens_device() const { return impl_->tokens; }

void DFlash2::bind_round(const draft::RoundInputs& round) {
  if (!supports_device_loop() || round.nwidths < 1 || round.nwidths > block_size() ||
      !round.m || !round.accepted || !round.next_greedy)
    throw std::invalid_argument("DFlash2 requires solo verify inputs to bind a device round");
  for (int i = 0; i < round.nwidths; ++i)
    if (!round.taps[i] || round.widths[i] < 1 || round.widths[i] > block_size())
      throw std::invalid_argument("DFlash2 device round has invalid verify inputs");
  impl_->bind_round(round);
}

bool DFlash2::advance(int position, bool propose_next, float temperature, std::uint64_t seed) {
  auto& d = *impl_;
  if (!d.commit_graph || d.length != position)
    throw std::logic_error("DFlash2 device round is unbound or out of sequence");
  stage_commit<<<d.Block, Threads, 0, d.s>>>(d.round, d.commit_taps, position, d.device_position);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaGraphLaunch(d.commit_graph, d.s));
  if (!propose_next) return false;

  const int earliest = position + 1, latest = position + d.Block;
  // A proposal crossing the short attention cutoff captures both paths.
  // Their device guards select the attention path at the actual position.
  const bool may_be_short = !d.attention_splits(earliest) && d.attention_splits(latest);
  const float draft_temp = d.draft_temperature(temperature);
  input_ids<<<1, d.Block, 0, d.s>>>(d.ids, d.anchor_dev, 0, d.device_position, position,
                                 d.temperature, draft_temp, d.seed, seed, d.round.next_greedy, d.round.accepted);
  launch_proposal(latest, may_be_short);
  return true;
}

void DFlash2::advanced(int count) { impl_->length += count; }

void DFlash2::trim_advance(const Bf* taps, int position, int kept, int committed) {
  auto& d = *impl_;
  // Restore the wrapped slots before replaying the shorter commit. Replaying
  // also preserves the width-specific BF16 projection used by host verify.
  if (position + committed > W) {
    for (int i = 0; i < int(d.layers.size()); ++i) {
      const auto& l = d.layers[i];
      undo_commit<<<committed, Threads, 0, d.s>>>(l.keys, l.values, d.undo_keys(i), d.undo_values(i), position, d.kv_dim);
    }
    CUDA_CHECK(cudaGetLastError());
  }
  d.length = position;
  d.commit(taps, kept, position, true);
}

const float* DFlash2::confidence() const { return impl_->confidence; }
const float* DFlash2::lattice() const { return impl_->lattice; }
const std::int32_t* DFlash2::candidate_ids() const { return impl_->top_ids; }
bool DFlash2::cumulative_confidence() const { return impl_->cumulative; }
const std::int32_t* DFlash2::support_ids() const { return impl_->support.ids; }
const float* DFlash2::support_probs() const { return impl_->support.probs; }
const std::int32_t* DFlash2::support_picked() const { return impl_->support.picked; }

bool dflash2_full_head() {
  const char* value = std::getenv("INKLING_DFLASH2_FULL_HEAD");
  return value && std::string_view(value) == "1";
}

bool dflash2_gqa() {
  const char* value = std::getenv("INKLING_DFLASH2_GQA");
  if (value) return std::string_view(value) != "0";
  int device = 0, sms = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return sms >= 96;
}

void DFlash2::reset() {
  impl_->length = 0;
  impl_->proposal_round = 0;
  impl_->profile.reset();
  impl_->draft_head.reset_slot(0);
}

void DFlash2::ingest_tokens(const std::int32_t* ids, int n) {
  impl_->draft_head.ingest_tokens(0, ids, n);
}

void DFlash2::reset_vocab() {
  impl_->draft_head.reset_slot(0);
}

int DFlash2::length() const { return impl_->length; }

std::size_t DFlash2::checkpoint_bytes() const {
  return 2 * impl_->layers.size() * impl_->ring_bytes();
}

void DFlash2::save_checkpoint(void* dst) {
  auto& d = *impl_;
  auto* buffer = static_cast<std::byte*>(dst);
  const std::size_t bytes = d.ring_bytes();
  for (const auto& layer : d.layers) {
    CUDA_CHECK(cudaMemcpyAsync(buffer, layer.keys, bytes, cudaMemcpyDeviceToDevice, d.s));
    CUDA_CHECK(cudaMemcpyAsync(buffer + bytes, layer.values, bytes, cudaMemcpyDeviceToDevice, d.s));
    buffer += 2 * bytes;
  }
  checkpoint_length_ = d.length;
}

void DFlash2::adopt_checkpoint(int len) {
  if (len < 0) throw std::invalid_argument("DFlash2 checkpoint length must be nonnegative");
  checkpoint_length_ = len;
}

void DFlash2::restore_checkpoint(const void* src, int len) {
  if (len < 0 || len != checkpoint_length_)
    throw std::invalid_argument("DFlash2 checkpoint length does not match the last save");
  auto& d = *impl_;
  auto* buffer = static_cast<const std::byte*>(src);
  const std::size_t bytes = d.ring_bytes();
  for (const auto& layer : d.layers) {
    CUDA_CHECK(cudaMemcpyAsync(layer.keys, buffer, bytes, cudaMemcpyDeviceToDevice, d.s));
    CUDA_CHECK(cudaMemcpyAsync(layer.values, buffer + bytes, bytes, cudaMemcpyDeviceToDevice, d.s));
    buffer += 2 * bytes;
  }
  d.length = len;
  d.proposal_round = 0;
  d.profile.used = 0;
  d.profile.pending_commit = false;
}

bool DFlash2::has_dflare8() const { return impl_->has_dflare8; }

void DFlash2::commit8(const Bf* const aux[8], int n, int start, bool decode) {
  impl_->commit8(aux, n, start, decode);
}

void DFlash2::commit(const Bf* taps, int n, int start, bool decode) {
  if (decode && n > block_size()) {
    // Keep lookup-only wide commits on the same projection path as neural rounds.
    for (int row = 0; row < n; row += block_size())
      impl_->commit(taps + std::size_t(row) * 4 * H, std::min(block_size(), n - row), start + row, true);
    return;
  }
  impl_->commit(taps, n, start, decode);
}

const Bf* DFlash2::forward(const Bf* embeddings) { return impl_->forward(embeddings); }

const int* DFlash2::select(const int* candidates, const float* unary, const int* anchor) {
  return impl_->select(candidates, unary, anchor, false);
}

}  // namespace ingine::model
