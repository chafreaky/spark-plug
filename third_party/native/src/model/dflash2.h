// Modified for spark-plug from Frankengine @ 21e4cc48 (Apache-2.0). See THIRD_PARTY_NOTICES.md.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/head/nvfp4_head.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace ingine::kernels::draft { struct RoundInputs; }

namespace ingine::model {

// In-order committed context. Proposal KV is held separately from the ring.
bool dflash2_full_head();
bool dflash2_gqa();

class DFlash2 {
 public:
  static constexpr int block = 8;
  static constexpr int mask_token = 200056;
  DFlash2(const std::filesystem::path& checkpoint, cudaStream_t stream, bool nvfp4);
  ~DFlash2();

  void bind_head(kernels::head::Nvfp4Matrix head, const __nv_bfloat16* embed,
                 const float* embed_norm);
  void bind_backbone_only(const __nv_bfloat16* embed, const float* embed_norm);
  bool persistent_draft_enabled() const;
  int block_size() const;
  void warmup();
  const int* propose(int anchor);
  const int* propose(int anchor, float temperature, std::uint64_t seed);
  bool has_loop_controller() const;
  bool has_dflare8() const;
  void commit8(const __nv_bfloat16* const aux[8], int n, int start, bool decode = false);
  const int* propose_dloop(int anchor, const int* h_prefix, int prefix_len, float temperature, std::uint64_t seed, int loop_r = 1);
  const float* confidence() const;
  const float* lattice() const;
  const std::int32_t* candidate_ids() const;  // top-16 input to the selector, also valid for greedy
  bool cumulative_confidence() const;
  // Device support of the last sampled proposal, owned by rank 0.
  const std::int32_t* support_ids() const;
  const float* support_probs() const;
  const std::int32_t* support_picked() const;
  void reset();
  void ingest_tokens(const std::int32_t* ids, int n);
  void reset_vocab();
  int length() const;
  // The caller supplies a device buffer of checkpoint_bytes() on this rank.
  std::size_t checkpoint_bytes() const;
  void save_checkpoint(void* dst);
  void adopt_checkpoint(int len);
  void restore_checkpoint(const void* src, int len);
  void commit(const __nv_bfloat16* taps, int n, int start, bool decode = false);
  const __nv_bfloat16* forward(const __nv_bfloat16* embeddings);
  const int* select(const int* candidates, const float* unary, const int* anchor);

  // Device-driven solo speculation. advance commits the latest verify result
  // and returns whether the next proposal was enqueued. advanced updates the
  // host length after the round result is available.
  bool supports_device_loop() const;
  const int* tokens_device() const;
  void bind_round(const kernels::draft::RoundInputs& round);
  bool advance(int position, bool propose_next, float temperature, std::uint64_t seed);
  void advanced(int count);
  void trim_advance(const __nv_bfloat16* taps, int position, int kept, int committed);

 private:
  const int* propose(int anchor, float temperature, std::uint64_t seed, bool warming_up);
  void launch_proposal(int max_position, bool may_be_short = false);
  void launch_loop_proposal(int max_position, bool may_be_short = false);
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int checkpoint_length_ = -1;
};

}  // namespace ingine::model
