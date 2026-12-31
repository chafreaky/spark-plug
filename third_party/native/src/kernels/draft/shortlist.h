// Modified for spark-plug from Frankengine @ 21e4cc48 (Apache-2.0). See THIRD_PARTY_NOTICES.md.
// The drafter's shortlist ranking (draft_shortlist.bin, built by native/tools/build_draft_shortlist.py and
// embedded at build time): token ids by descending corpus frequency, 65,536 entries.
#pragma once

#include "core/arena.h"
#include "kernels/head/nvfp4_head.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ingine::kernels::draft {

std::span<const std::uint32_t> draft_shortlist_ranks();

// Owns a compact draft-only copy of a full or sharded NVFP4 vocabulary head.
// If disabled or the ranking cannot be used, matrix() returns the source head.
// When dyn_cap > 0, allocates a dynamic request-local cold-token extension region
// [static_rows_, static_rows_ + dyn_cap_) with device-side live row count d_live_rows_
// so CUDA graphs stay fixed-size with zero extra graph captures.
class DFlash2DraftHead {
 public:
  DFlash2DraftHead() = default;
  DFlash2DraftHead(head::Nvfp4Matrix source, cudaStream_t stream, bool use_shortlist = true,
                   const char* shortlist_setting = nullptr, int dyn_cap = 0, int max_slots = 1);
  ~DFlash2DraftHead();

  DFlash2DraftHead(const DFlash2DraftHead&) = delete;
  DFlash2DraftHead& operator=(const DFlash2DraftHead&) = delete;
  DFlash2DraftHead(DFlash2DraftHead&& other) noexcept;
  DFlash2DraftHead& operator=(DFlash2DraftHead&& other) noexcept;

  head::Nvfp4Matrix matrix() const { return matrix_; }
  const std::int32_t* token_ids() const { return token_ids_; }
  const int* live_rows_device() const { return d_live_rows_; }
  int static_rows() const { return static_rows_; }
  int dyn_cap() const { return dyn_cap_; }
  int dyn_len() const { return dyn_len_; }
  std::size_t device_bytes() const { return storage_.bytes; }

  // Convert compact row indices to global IDs after a top-k that does not take a map.
  void remap_ids(std::int32_t* ids, int count, cudaStream_t stream) const;

  // Dynamic request-local cold-vocab management (no-ops when dyn_cap == 0).
  void reset_slot(int slot);
  void ingest_tokens(int slot, const std::int32_t* ids, int count);
  void flush(cudaStream_t stream);

 private:
  void release_host_resources() noexcept;

  head::Nvfp4Matrix matrix_{};
  head::Nvfp4Matrix source_{};
  DeviceBuffer storage_;
  std::int32_t* token_ids_ = nullptr;
  int* d_live_rows_ = nullptr;
  int2* d_patch_ = nullptr;
  int2* h_patch_pin_ = nullptr;
  cudaEvent_t patch_copied_event_ = nullptr;
  bool patch_copy_pending_ = false;

  int static_rows_ = 0;
  int dyn_cap_ = 0;
  int max_slots_ = 1;
  int dyn_len_ = 0;
  bool dirty_live_rows_ = false;

  std::vector<std::uint8_t> static_mask_;
  std::vector<std::uint16_t> slot_bits_;
  std::vector<std::int32_t> tok_to_dyn_row_;
  std::vector<std::int32_t> dyn_row_tok_;
  std::vector<std::vector<std::int32_t>> slot_cold_toks_;
  std::vector<int2> pending_patches_;
  std::vector<std::uint32_t> patch_mark_;
  std::uint32_t flush_epoch_ = 0;
};

}  // namespace ingine::kernels::draft
