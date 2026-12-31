// Modified for spark-plug from Frankengine @ 21e4cc48 (Apache-2.0). See THIRD_PARTY_NOTICES.md.
#include "kernels/draft/shortlist.h"

#include "core/device.h"
#include "kernels/draft/draft.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

namespace ingine::kernels::draft {
namespace {

constexpr int Vocab = 201024;
constexpr int Width = 2304;
constexpr int CodeBytes = Width / 2, ScaleBytes = Width / 16;
constexpr int CodeVectors = CodeBytes / sizeof(uint4), ScaleVectors = ScaleBytes / sizeof(std::uint16_t);
constexpr int Threads = 128;
constexpr std::size_t HotRows = 32768;
static_assert(CodeBytes % sizeof(uint4) == 0 && ScaleBytes % sizeof(std::uint16_t) == 0);
static_assert(CodeVectors == ScaleVectors && CodeVectors <= Threads);

__global__ void gather_nvfp4_rows(head::Nvfp4Matrix source, const std::int32_t* ids,
                                  uint4* codes, std::uint16_t* scales) {
  const int lane = threadIdx.x;
  if (lane >= CodeVectors) return;
  const int row = blockIdx.x;
  const int source_row = ids[row] - source.v_begin;
  const auto* src_codes = reinterpret_cast<const uint4*>(source.codes);
  const auto* src_scales = reinterpret_cast<const std::uint16_t*>(source.scales);
  codes[std::size_t(row) * CodeVectors + lane] = src_codes[std::size_t(source_row) * CodeVectors + lane];
  scales[std::size_t(row) * ScaleVectors + lane] = src_scales[std::size_t(source_row) * ScaleVectors + lane];
}

__global__ void gather_nvfp4_rows_patch(head::Nvfp4Matrix source, const int2* patches, int num_patches,
                                        int* d_live_rows, int live_rows,
                                        uint4* dst_codes, std::uint16_t* dst_scales,
                                        std::int32_t* dst_token_ids) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *d_live_rows = live_rows;
  }
  const int idx = blockIdx.x;
  if (idx >= num_patches) return;
  const int lane = threadIdx.x;
  const int2 patch = patches[idx];
  const int dst_row = patch.x;
  const int tok_id = patch.y;
  const int src_row = tok_id - source.v_begin;
  if (lane == 0) {
    dst_token_ids[dst_row] = tok_id;
  }
  if (lane < CodeVectors) {
    const auto* src_codes = reinterpret_cast<const uint4*>(source.codes);
    const auto* src_scales = reinterpret_cast<const std::uint16_t*>(source.scales);
    dst_codes[std::size_t(dst_row) * CodeVectors + lane] =
        src_codes[std::size_t(src_row) * CodeVectors + lane];
    dst_scales[std::size_t(dst_row) * ScaleVectors + lane] =
        src_scales[std::size_t(src_row) * ScaleVectors + lane];
  }
}

__global__ void remap_shortlist_ids(std::int32_t* ids, int count, const std::int32_t* token_ids, int rows) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const int row = ids[i];
    ids[i] = unsigned(row) < unsigned(rows) ? token_ids[row] : -1;
  }
}

}  // namespace

void DFlash2DraftHead::release_host_resources() noexcept {
  if (patch_copied_event_) {
    if (patch_copy_pending_) {
      cudaEventSynchronize(patch_copied_event_);
    }
    cudaEventDestroy(patch_copied_event_);
    patch_copied_event_ = nullptr;
    patch_copy_pending_ = false;
  }
  if (h_patch_pin_) {
    cudaFreeHost(h_patch_pin_);
    h_patch_pin_ = nullptr;
  }
}

DFlash2DraftHead::~DFlash2DraftHead() {
  release_host_resources();
}

DFlash2DraftHead::DFlash2DraftHead(DFlash2DraftHead&& other) noexcept
    : matrix_(other.matrix_),
      source_(other.source_),
      storage_(std::move(other.storage_)),
      token_ids_(std::exchange(other.token_ids_, nullptr)),
      d_live_rows_(std::exchange(other.d_live_rows_, nullptr)),
      d_patch_(std::exchange(other.d_patch_, nullptr)),
      h_patch_pin_(std::exchange(other.h_patch_pin_, nullptr)),
      patch_copied_event_(std::exchange(other.patch_copied_event_, nullptr)),
      patch_copy_pending_(std::exchange(other.patch_copy_pending_, false)),
      static_rows_(std::exchange(other.static_rows_, 0)),
      dyn_cap_(std::exchange(other.dyn_cap_, 0)),
      max_slots_(std::exchange(other.max_slots_, 1)),
      dyn_len_(std::exchange(other.dyn_len_, 0)),
      dirty_live_rows_(std::exchange(other.dirty_live_rows_, false)),
      static_mask_(std::move(other.static_mask_)),
      slot_bits_(std::move(other.slot_bits_)),
      tok_to_dyn_row_(std::move(other.tok_to_dyn_row_)),
      dyn_row_tok_(std::move(other.dyn_row_tok_)),
      slot_cold_toks_(std::move(other.slot_cold_toks_)),
      pending_patches_(std::move(other.pending_patches_)),
      patch_mark_(std::move(other.patch_mark_)),
      flush_epoch_(std::exchange(other.flush_epoch_, 0)) {
  other.matrix_ = {};
  other.source_ = {};
}

DFlash2DraftHead& DFlash2DraftHead::operator=(DFlash2DraftHead&& other) noexcept {
  if (this == &other) return *this;
  release_host_resources();
  matrix_ = other.matrix_;
  source_ = other.source_;
  storage_ = std::move(other.storage_);
  token_ids_ = std::exchange(other.token_ids_, nullptr);
  d_live_rows_ = std::exchange(other.d_live_rows_, nullptr);
  d_patch_ = std::exchange(other.d_patch_, nullptr);
  h_patch_pin_ = std::exchange(other.h_patch_pin_, nullptr);
  patch_copied_event_ = std::exchange(other.patch_copied_event_, nullptr);
  patch_copy_pending_ = std::exchange(other.patch_copy_pending_, false);
  static_rows_ = std::exchange(other.static_rows_, 0);
  dyn_cap_ = std::exchange(other.dyn_cap_, 0);
  max_slots_ = std::exchange(other.max_slots_, 1);
  dyn_len_ = std::exchange(other.dyn_len_, 0);
  dirty_live_rows_ = std::exchange(other.dirty_live_rows_, false);
  static_mask_ = std::move(other.static_mask_);
  slot_bits_ = std::move(other.slot_bits_);
  tok_to_dyn_row_ = std::move(other.tok_to_dyn_row_);
  dyn_row_tok_ = std::move(other.dyn_row_tok_);
  slot_cold_toks_ = std::move(other.slot_cold_toks_);
  pending_patches_ = std::move(other.pending_patches_);
  patch_mark_ = std::move(other.patch_mark_);
  flush_epoch_ = std::exchange(other.flush_epoch_, 0);
  other.matrix_ = {};
  other.source_ = {};
  return *this;
}

DFlash2DraftHead::DFlash2DraftHead(head::Nvfp4Matrix source, cudaStream_t stream, bool use_shortlist,
                                   const char* shortlist_setting, int dyn_cap, int max_slots)
    : matrix_(source), source_(source) {
  if (!use_shortlist || !source.codes || !source.scales || source.rows < CANDIDATES ||
      source.v_begin < 0 || source.v_begin > Vocab - source.rows)
    return;
  // Opt-in only: static 32K shortlist drops all-73 multilingual/rare-token acceptance (2.93 -> 2.58 tok/step).
  std::size_t hot_rows = HotRows;
  const char* env = shortlist_setting ? shortlist_setting : std::getenv("INGINE_DFLASH2_SHORTLIST");
  if (!env || !*env || std::string_view(env) == "0") return;
  if (std::string_view(env) != "1") {
    const long parsed = std::strtol(env, nullptr, 10);
    if (parsed <= 0) return;
    hot_rows = std::size_t(parsed);
  }

  constexpr std::uint32_t SpecialsBegin = 199990;  // always keep <|endoftext|>, <|end_message|>, <|message_model|>, etc.
  const auto ranks = draft_shortlist_ranks();
  if (hot_rows > ranks.size()) hot_rows = ranks.size();
  if (hot_rows < CANDIDATES) return;

  const int v_lo = source.v_begin;
  const int v_hi = source.v_begin + source.rows;

  std::vector<std::int32_t> ids;
  if (dyn_cap > 0) {
    // Dynamic shortlist alignment: insert specials first, then fill from frequency ranks up to exact hot_rows.
    std::vector<std::uint8_t> seen(Vocab, 0);
    ids.reserve(hot_rows + 128);
    const std::uint32_t sp_lo = std::max<std::uint32_t>(SpecialsBegin, std::uint32_t(v_lo));
    const std::uint32_t sp_hi = std::min<std::uint32_t>(std::uint32_t(v_hi), std::uint32_t(Vocab));
    for (std::uint32_t id = sp_lo; id < sp_hi; ++id) {
      seen[id] = 1;
      ids.push_back(std::int32_t(id));
    }
    for (const std::uint32_t id : ranks) {
      if (ids.size() >= hot_rows) break;
      if (id < std::uint32_t(v_lo) || id >= std::uint32_t(v_hi) || id >= std::uint32_t(Vocab)) continue;
      if (!seen[id]) {
        seen[id] = 1;
        ids.push_back(std::int32_t(id));
      }
    }
    // Compact row order preserves smallest-token-ID tie break in top-k.
    std::sort(ids.begin(), ids.end());
  } else {
    std::vector<std::uint32_t> ranked_ids(ranks.begin(), ranks.begin() + hot_rows);
    for (std::uint32_t id = SpecialsBegin; id < std::uint32_t(v_hi); ++id)
      ranked_ids.push_back(id);
    // Compact row order must preserve the smallest-token-ID tie break in top-k.
    std::sort(ranked_ids.begin(), ranked_ids.end());
    ranked_ids.erase(std::unique(ranked_ids.begin(), ranked_ids.end()), ranked_ids.end());
    if (ranked_ids.back() >= Vocab) return;
    const auto first = std::lower_bound(ranked_ids.begin(), ranked_ids.end(), std::uint32_t(v_lo));
    const auto last = std::lower_bound(first, ranked_ids.end(), std::uint32_t(v_hi));
    ids.assign(first, last);
  }

  const auto static_rows = ids.size();
  if (static_rows < CANDIDATES || static_rows >= std::size_t(source.rows)) return;

  const int eff_dyn_cap = dyn_cap > 0 ? std::min(dyn_cap, source.rows - int(static_rows)) : 0;
  const std::size_t cap_rows = static_rows + std::size_t(eff_dyn_cap);

  if (eff_dyn_cap > 0) {
    const std::size_t codes_bytes = cap_rows * CodeBytes;
    const std::size_t scales_bytes = cap_rows * ScaleBytes;
    const std::size_t map_bytes = cap_rows * sizeof(std::int32_t);
    const std::size_t off_live = (codes_bytes + scales_bytes + map_bytes + 15) & ~std::size_t(15);
    const std::size_t off_patch = (off_live + sizeof(int) + 15) & ~std::size_t(15);
    const std::size_t total_bytes = off_patch + std::size_t(eff_dyn_cap) * sizeof(int2);

    storage_ = DeviceBuffer(total_bytes);
    auto* base = static_cast<std::uint8_t*>(storage_.p);
    auto* codes = base;
    auto* scales = codes + codes_bytes;
    auto* map = reinterpret_cast<std::int32_t*>(scales + scales_bytes);
    d_live_rows_ = reinterpret_cast<int*>(base + off_live);
    d_patch_ = reinterpret_cast<int2*>(base + off_patch);

    static_rows_ = int(static_rows);
    dyn_cap_ = eff_dyn_cap;
    max_slots_ = std::clamp(max_slots, 1, 16);
    dyn_len_ = 0;
    dirty_live_rows_ = false;

    CUDA_CHECK(cudaMemcpyAsync(map, ids.data(), static_rows * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_live_rows_, &static_rows_, sizeof(int), cudaMemcpyHostToDevice, stream));
    gather_nvfp4_rows<<<static_rows_, Threads, 0, stream>>>(
        source, map, reinterpret_cast<uint4*>(codes), reinterpret_cast<std::uint16_t*>(scales));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_patch_pin_), std::size_t(dyn_cap_) * sizeof(int2)));
    CUDA_CHECK(cudaEventCreateWithFlags(&patch_copied_event_, cudaEventDisableTiming));

    static_mask_.assign(Vocab, 0);
    for (const int id : ids) static_mask_[std::size_t(id)] = 1;
    slot_bits_.assign(Vocab, 0);
    tok_to_dyn_row_.assign(Vocab, -1);
    dyn_row_tok_.assign(std::size_t(dyn_cap_), -1);
    slot_cold_toks_.assign(std::size_t(max_slots_), {});
    patch_mark_.assign(std::size_t(dyn_cap_), 0);
    pending_patches_.clear();
    flush_epoch_ = 0;

    matrix_ = {codes, scales, source.outer_scale, int(cap_rows), 0};
    token_ids_ = map;
    std::fprintf(stderr,
                 "[spark-plug/shortlist] SpecVocab enabled: static_rows=%d dyn_cap=%d cap_rows=%d max_slots=%d\n",
                 static_rows_, dyn_cap_, int(cap_rows), max_slots_);
  } else {
    const auto map_bytes = static_rows * sizeof(std::int32_t);
    storage_ = DeviceBuffer(static_rows * (CodeBytes + ScaleBytes) + map_bytes);
    auto* codes = static_cast<std::uint8_t*>(storage_.p);
    auto* scales = codes + static_rows * CodeBytes;
    auto* map = reinterpret_cast<std::int32_t*>(scales + static_rows * ScaleBytes);
    CUDA_CHECK(cudaMemcpyAsync(map, ids.data(), map_bytes, cudaMemcpyHostToDevice, stream));
    gather_nvfp4_rows<<<int(static_rows), Threads, 0, stream>>>(
        source, map, reinterpret_cast<uint4*>(codes), reinterpret_cast<std::uint16_t*>(scales));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));  // The host ID array is used only during initialization.

    static_rows_ = int(static_rows);
    matrix_ = {codes, scales, source.outer_scale, int(static_rows), 0};
    token_ids_ = map;
  }
}

void DFlash2DraftHead::remap_ids(std::int32_t* ids, int count, cudaStream_t stream) const {
  if (!token_ids_ || count <= 0) return;
  remap_shortlist_ids<<<(count + Threads - 1) / Threads, Threads, 0, stream>>>(ids, count, token_ids_, matrix_.rows);
  CUDA_CHECK(cudaGetLastError());
}

void DFlash2DraftHead::reset_slot(int slot) {
  if (dyn_cap_ <= 0 || slot < 0 || slot >= max_slots_) return;
  auto& slot_vec = slot_cold_toks_[std::size_t(slot)];
  if (slot_vec.empty()) return;
  const std::uint16_t bit = std::uint16_t(1u << slot);
  for (const int id : slot_vec) {
    slot_bits_[std::size_t(id)] &= std::uint16_t(~bit);
    if (slot_bits_[std::size_t(id)] == 0) {
      const int r = tok_to_dyn_row_[std::size_t(id)];
      tok_to_dyn_row_[std::size_t(id)] = -1;
      if (r >= 0) {
        const int last = --dyn_len_;
        if (r != last) {
          const int last_id = dyn_row_tok_[std::size_t(last)];
          dyn_row_tok_[std::size_t(r)] = last_id;
          tok_to_dyn_row_[std::size_t(last_id)] = r;
          pending_patches_.push_back(make_int2(static_rows_ + r, last_id));
        }
        dyn_row_tok_[std::size_t(last)] = -1;
        dirty_live_rows_ = true;
      }
    }
  }
  slot_vec.clear();
}

void DFlash2DraftHead::ingest_tokens(int slot, const std::int32_t* ids, int count) {
  if (dyn_cap_ <= 0 || !ids || count <= 0 || slot < 0 || slot >= max_slots_) return;
  const std::uint16_t bit = std::uint16_t(1u << slot);
  const int v_lo = source_.v_begin;
  const int v_hi = std::min(source_.v_begin + source_.rows, Vocab);
  auto& slot_vec = slot_cold_toks_[std::size_t(slot)];
  for (int i = 0; i < count; ++i) {
    const int id = ids[i];
    if (id < v_lo || id >= v_hi) continue;
    if (static_mask_[std::size_t(id)] || (slot_bits_[std::size_t(id)] & bit)) continue;
    if (slot_bits_[std::size_t(id)] == 0) {
      if (dyn_len_ >= dyn_cap_) continue;
      const int r = dyn_len_++;
      tok_to_dyn_row_[std::size_t(id)] = r;
      dyn_row_tok_[std::size_t(r)] = id;
      pending_patches_.push_back(make_int2(static_rows_ + r, id));
      dirty_live_rows_ = true;
    }
    slot_bits_[std::size_t(id)] |= bit;
    slot_vec.push_back(id);
  }
}

void DFlash2DraftHead::flush(cudaStream_t stream) {
  if (dyn_cap_ <= 0) return;
  if (!dirty_live_rows_ && pending_patches_.empty()) return;

  const int live_rows = static_rows_ + dyn_len_;
  int k = 0;
  if (!pending_patches_.empty()) {
    if (patch_copy_pending_) {
      CUDA_CHECK(cudaEventSynchronize(patch_copied_event_));
      patch_copy_pending_ = false;
    }
    if (++flush_epoch_ == 0) {
      std::fill(patch_mark_.begin(), patch_mark_.end(), 0);
      flush_epoch_ = 1;
    }
    for (int i = int(pending_patches_.size()) - 1; i >= 0; --i) {
      const int2 p = pending_patches_[std::size_t(i)];
      if (p.x < static_rows_ || p.x >= live_rows) continue;
      const int r = p.x - static_rows_;
      if (patch_mark_[std::size_t(r)] == flush_epoch_) continue;
      patch_mark_[std::size_t(r)] = flush_epoch_;
      h_patch_pin_[k++] = make_int2(p.x, dyn_row_tok_[std::size_t(r)]);
    }
    if (k > 0) {
      CUDA_CHECK(cudaMemcpyAsync(d_patch_, h_patch_pin_, std::size_t(k) * sizeof(int2),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaEventRecord(patch_copied_event_, stream));
      patch_copy_pending_ = true;
    }
  }

  auto* dst_codes = reinterpret_cast<uint4*>(const_cast<std::uint8_t*>(matrix_.codes));
  auto* dst_scales = reinterpret_cast<std::uint16_t*>(const_cast<std::uint8_t*>(matrix_.scales));
  gather_nvfp4_rows_patch<<<std::max(1, k), Threads, 0, stream>>>(
      source_, d_patch_, k, d_live_rows_, live_rows, dst_codes, dst_scales, token_ids_);
  CUDA_CHECK(cudaGetLastError());

  pending_patches_.clear();
  dirty_live_rows_ = false;
}

}  // namespace ingine::kernels::draft
