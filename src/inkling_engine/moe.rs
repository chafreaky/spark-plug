use super::autotuner::{
    AutotuneBackend, AutotuneDtype, AutotuneKey, AutotunerCache, KernelSchedule, OpKind,
};
use super::distributed::{CollectiveComm, EpDispatchPlan, EtpPlan, ReduceOp};
#[cfg(feature = "native")]
use super::distributed::{NcclComm, P2pNvlinkComm};
use super::quantization::{
    swizzle_mxfp8_scales, swizzle_nvfp4_scales, ActivationScheme, LayerQuantScheme, QuantMethod,
    ScaleGranularity,
};
#[cfg(feature = "native")]
use super::sampler::{bf16_to_f32, f32_to_bf16};

#[cfg(feature = "native")]
use super::ffi::{KernelLibrary, MoeGroupedParamsGpu};
#[cfg(feature = "native")]
use super::runner::DeviceBuf;

/// C ABI quant kind constants matching `SparkPlugMoeGroupedParams.quant_kind` in `spark_plug_inkling_kernels.cu`.
pub const MOE_QUANT_KIND_BF16: i32 = 0;
pub const MOE_QUANT_KIND_NVFP4: i32 = 1;
pub const MOE_QUANT_KIND_MXFP8: i32 = 2;
pub const MOE_QUANT_KIND_FP8_SCALED_MM: i32 = 3;
pub const MOE_QUANT_KIND_FP8_BLOCK128: i32 = 4;

/// C ABI LM head / linear quant kind constants matching `SparkPlugLmHeadQuantKind`.
pub const LM_HEAD_QUANT_BF16: i32 = 0;
pub const LM_HEAD_QUANT_FP8_SCALED_MM: i32 = 1;
pub const LM_HEAD_QUANT_FP8_BLOCK128: i32 = 2;
pub const LM_HEAD_QUANT_NVFP4: i32 = 3;
pub const LM_HEAD_QUANT_MXFP8: i32 = 4;

/// C ABI epilogue constants matching `SparkPlugGemmEpilogue`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmEpilogue {
    None = 0,
    Bias = 1,
    SiluBias = 2,
    GeluBias = 3,
    Residual = 4,
}

/// Linear weight quantization format (#117-#120, #153).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinearQuantKind {
    Bf16,
    Fp8ScaledMm { per_channel: bool },
    Fp8Blockwise128,
    Nvfp4 { swizzled: bool },
    Mxfp8 { swizzled: bool },
}

impl LinearQuantKind {
    pub fn from_scheme(scheme: &LayerQuantScheme, swizzled: bool) -> Self {
        match scheme.method {
            QuantMethod::None => Self::Bf16,
            QuantMethod::ModelOptNvfp4 => Self::Nvfp4 { swizzled },
            QuantMethod::ModelOptMxfp8 => Self::Mxfp8 { swizzled },
            QuantMethod::Fp8Blockwise128 => Self::Fp8Blockwise128,
            QuantMethod::Fp8ScaledMm | QuantMethod::CompressedTensors | QuantMethod::Quark => {
                match scheme.scale_granularity {
                    ScaleGranularity::Block2D(_) => Self::Fp8Blockwise128,
                    ScaleGranularity::PerChannel => Self::Fp8ScaledMm { per_channel: true },
                    _ => Self::Fp8ScaledMm { per_channel: false },
                }
            }
        }
    }

    pub fn c_lm_head_kind(self) -> i32 {
        match self {
            Self::Bf16 => LM_HEAD_QUANT_BF16,
            Self::Fp8ScaledMm { .. } => LM_HEAD_QUANT_FP8_SCALED_MM,
            Self::Fp8Blockwise128 => LM_HEAD_QUANT_FP8_BLOCK128,
            Self::Nvfp4 { .. } => LM_HEAD_QUANT_NVFP4,
            Self::Mxfp8 { .. } => LM_HEAD_QUANT_MXFP8,
        }
    }

    pub fn c_w_sc_mode(self) -> i32 {
        match self {
            Self::Bf16 | Self::Fp8Blockwise128 => 0,
            Self::Fp8ScaledMm { per_channel } => i32::from(per_channel),
            Self::Nvfp4 { swizzled } | Self::Mxfp8 { swizzled } => i32::from(swizzled),
        }
    }

    pub fn autotune_dtype(self) -> AutotuneDtype {
        match self {
            Self::Bf16 => AutotuneDtype::Bf16,
            Self::Fp8ScaledMm { .. } | Self::Fp8Blockwise128 => AutotuneDtype::Fp8E4m3,
            Self::Nvfp4 { .. } => AutotuneDtype::Nvfp4,
            Self::Mxfp8 { .. } => AutotuneDtype::Mxfp8,
        }
    }

    pub fn is_bf16(self) -> bool {
        matches!(self, Self::Bf16)
    }
}

/// MoE algorithmic dispatch policy (#138).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeAlgo {
    /// Legacy 3D-grid SIMT per-token MoE kernels (`spark_plug_nvfp4_topk_moe_*` / `spark_plug_fp8_topk_moe_*`).
    LegacyPerToken,
    /// Low-latency decode GEMV specialization (`T <= threshold`, zero align/permute overhead).
    LowLatencyGemv,
    /// Aligned + permuted + grouped Tensor Core GEMM MoE (`moe_align_block_size` -> `w13_act` -> `w2` -> `unpermute`).
    GroupedGemmTensorCore,
}

/// Router gating normalization kind (#135).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterNormKind {
    Softmax = 0,
    Sigmoid = 1,
}

/// MoE router & activation configuration (#132, #135).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouterConfig {
    pub num_experts: usize,
    pub top_k: usize,
    pub norm_kind: RouterNormKind,
    pub renormalize: bool,
    pub route_scale: f32,
    pub act_mode: i32,
    pub w13_layout: i32,
    pub gate_cap: f32,
    pub up_cap: f32,
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            num_experts: 320,
            top_k: 4,
            norm_kind: RouterNormKind::Sigmoid,
            renormalize: true,
            route_scale: 1.0,
            act_mode: 1,   // Inkling-2-Mini softcapped SiTU
            w13_layout: 2, // Interleaved [gate, up]
            gate_cap: 4.0,
            up_cap: 25.0,
        }
    }
}

/// Hardware & loaded-kernel capability summary for MoE + quantized GEMM dispatch (#130, #138).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeKernelCaps {
    pub sm_arch: u32,
    pub has_cublaslt: bool,
    pub has_moe_align: bool,
    pub has_moe_grouped: bool,
    pub has_moe_low_latency_gemv: bool,
    pub has_nvfp4_gemm: bool,
    pub has_mxfp8_gemm: bool,
    pub has_fp8_blockwise_gemm: bool,
    pub has_fp8_scaled_mm: bool,
    pub has_parallel_router: bool,
    pub has_parallel_lm_head: bool,
}

impl MoeKernelCaps {
    pub fn all_builtin(sm_arch: u32, has_cublaslt: bool) -> Self {
        Self {
            sm_arch,
            has_cublaslt,
            has_moe_align: true,
            has_moe_grouped: true,
            has_moe_low_latency_gemv: true,
            has_nvfp4_gemm: true,
            has_mxfp8_gemm: true,
            has_fp8_blockwise_gemm: true,
            has_fp8_scaled_mm: true,
            has_parallel_router: true,
            has_parallel_lm_head: true,
        }
    }

    pub fn legacy_only(sm_arch: u32) -> Self {
        Self {
            sm_arch,
            has_cublaslt: false,
            has_moe_align: false,
            has_moe_grouped: false,
            has_moe_low_latency_gemv: false,
            has_nvfp4_gemm: false,
            has_mxfp8_gemm: false,
            has_fp8_blockwise_gemm: false,
            has_fp8_scaled_mm: false,
            has_parallel_router: false,
            has_parallel_lm_head: false,
        }
    }

    #[cfg(feature = "native")]
    pub fn from_kernel_library(lib: &KernelLibrary) -> Self {
        let sm_arch = lib.device_info_or_default().sm_arch;
        Self {
            sm_arch,
            has_cublaslt: lib.has_cublaslt_runtime(),
            has_moe_align: lib.moe_align_block_size.is_some()
                && lib.moe_permute_bf16.is_some()
                && lib.moe_unpermute_bf16.is_some(),
            has_moe_grouped: lib.moe_grouped_w13_act.is_some() && lib.moe_grouped_w2.is_some(),
            has_moe_low_latency_gemv: lib.moe_low_latency_gemv.is_some(),
            has_nvfp4_gemm: lib.nvfp4_gemm_bf16.is_some(),
            has_mxfp8_gemm: lib.mxfp8_gemm_bf16.is_some(),
            has_fp8_blockwise_gemm: lib.fp8_blockwise_gemm_bf16.is_some(),
            has_fp8_scaled_mm: lib.fp8_scaled_mm_bf16.is_some(),
            has_parallel_router: lib.topk_router_parallel_bf16.is_some()
                && lib.topk_softmax_batch_bf16.is_some()
                && lib.topk_sigmoid_batch_bf16.is_some(),
            has_parallel_lm_head: lib.parallel_lm_head_gemm.is_some(),
        }
    }

    pub fn supports_grouped_moe(&self) -> bool {
        self.has_moe_align && self.has_moe_grouped
    }
}

/// Pre-capture MoE dispatch plan resolved via `AutotunerCache` + `MoeKernelCaps` (#138).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeDispatchPlan {
    pub algo: MoeAlgo,
    pub block_m: usize,
    pub use_swizzled_scales: bool,
    pub use_dynamic_act_quant: bool,
    pub schedule: KernelSchedule,
}

impl MoeDispatchPlan {
    pub fn parse_env_m1_threshold() -> usize {
        std::env::var("SPARK_PLUG_MOE_M1_THRESHOLD")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= 1)
            .unwrap_or(32)
    }

    pub fn parse_env_force_algo() -> Option<MoeAlgo> {
        let raw = std::env::var("SPARK_PLUG_MOE_ALGO").ok()?;
        match raw.trim().to_ascii_lowercase().as_str() {
            "legacy" | "per_token" => Some(MoeAlgo::LegacyPerToken),
            "gemv" | "low_latency" => Some(MoeAlgo::LowLatencyGemv),
            "grouped" | "tensor_core" | "tc" => Some(MoeAlgo::GroupedGemmTensorCore),
            _ => None,
        }
    }

    /// Resolve the MoE dispatch algorithm strictly before CUDA graph capture (`O(1)` lookup).
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        caps: &MoeKernelCaps,
        autotuner: &AutotunerCache,
        num_tokens: usize,
        num_experts: usize,
        top_k: usize,
        hidden_size: usize,
        inter_size: usize,
        quant_kind: i32,
        has_swizzled_scales: bool,
        m1_threshold: usize,
    ) -> Self {
        let op_kind = match quant_kind {
            MOE_QUANT_KIND_NVFP4 => OpKind::MoeGroupedNvfp4,
            MOE_QUANT_KIND_MXFP8 => OpKind::MoeGroupedMxfp8,
            _ => OpKind::MoeGroupedFp8,
        };
        let dtype = match quant_kind {
            MOE_QUANT_KIND_NVFP4 => AutotuneDtype::Nvfp4,
            MOE_QUANT_KIND_MXFP8 => AutotuneDtype::Mxfp8,
            MOE_QUANT_KIND_BF16 => AutotuneDtype::Bf16,
            _ => AutotuneDtype::Fp8E4m3,
        };
        let key = AutotuneKey::new(
            op_kind,
            num_tokens.max(1) * top_k.max(1),
            inter_size * 2,
            hidden_size,
            dtype,
            caps.sm_arch,
        );
        let schedule = autotuner.lookup_or_default(&key);

        let block_m = match schedule.block_m {
            16 | 32 | 64 => schedule.block_m as usize,
            b if b >= 64 => 64,
            _ => 16,
        };

        let is_legacy_compatible = matches!(quant_kind, MOE_QUANT_KIND_NVFP4 | MOE_QUANT_KIND_MXFP8)
            && !has_swizzled_scales;

        let forced = Self::parse_env_force_algo();
        let algo = match forced {
            Some(MoeAlgo::LowLatencyGemv) if caps.has_moe_low_latency_gemv => {
                MoeAlgo::LowLatencyGemv
            }
            Some(MoeAlgo::GroupedGemmTensorCore) if caps.supports_grouped_moe() => {
                MoeAlgo::GroupedGemmTensorCore
            }
            Some(MoeAlgo::LegacyPerToken) if is_legacy_compatible => MoeAlgo::LegacyPerToken,
            _ => {
                if m1_threshold > 0 && num_tokens <= m1_threshold {
                    if caps.has_moe_low_latency_gemv {
                        MoeAlgo::LowLatencyGemv
                    } else if is_legacy_compatible {
                        MoeAlgo::LegacyPerToken
                    } else {
                        MoeAlgo::GroupedGemmTensorCore
                    }
                } else if caps.supports_grouped_moe()
                    && (caps.sm_arch >= 80
                        || !is_legacy_compatible
                        || matches!(
                            schedule.backend,
                            AutotuneBackend::Cutlass | AutotuneBackend::CublasLt
                        )
                        || num_experts > 256
                        || hidden_size > 2304)
                {
                    MoeAlgo::GroupedGemmTensorCore
                } else if is_legacy_compatible {
                    MoeAlgo::LegacyPerToken
                } else if caps.has_moe_low_latency_gemv {
                    MoeAlgo::LowLatencyGemv
                } else {
                    MoeAlgo::GroupedGemmTensorCore
                }
            }
        };

        let use_swizzled_scales = has_swizzled_scales
            && matches!(quant_kind, MOE_QUANT_KIND_NVFP4 | MOE_QUANT_KIND_MXFP8)
            && !matches!(algo, MoeAlgo::LegacyPerToken | MoeAlgo::LowLatencyGemv);
        let use_dynamic_act_quant = algo == MoeAlgo::GroupedGemmTensorCore
            && match quant_kind {
                MOE_QUANT_KIND_FP8_SCALED_MM | MOE_QUANT_KIND_FP8_BLOCK128 => true,
                // Native hardware NVFP4xNVFP4 MMA (m16n8k64) is sm_120a-only; on Hopper sm_90a
                // and DC Blackwell sm_100a/103a, keep BF16 activations to unlock uint4 fast_bf16_a!
                MOE_QUANT_KIND_NVFP4 => caps.sm_arch >= 120,
                _ => false,
            };

        Self {
            algo,
            block_m,
            use_swizzled_scales,
            use_dynamic_act_quant,
            schedule,
        }
    }
}

/// Vocab-parallel sharding descriptor (#153).
/// Single-GPU runs use `VocabParallelSpec::single_gpu(vocab_size)`; Wave 6 tensor-parallel
/// ranks can split `[vocab_offset, vocab_offset + local_vocab)` cleanly without changing ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VocabParallelSpec {
    pub full_vocab_size: usize,
    pub tp_size: usize,
    pub tp_rank: usize,
    pub vocab_offset: usize,
    pub local_vocab_size: usize,
}

impl VocabParallelSpec {
    pub fn single_gpu(vocab_size: usize) -> Self {
        Self {
            full_vocab_size: vocab_size,
            tp_size: 1,
            tp_rank: 0,
            vocab_offset: 0,
            local_vocab_size: vocab_size,
        }
    }

    pub fn sharded(full_vocab_size: usize, tp_size: usize, tp_rank: usize) -> Result<Self, String> {
        if tp_size == 0 || tp_rank >= tp_size {
            return Err(format!(
                "invalid VocabParallelSpec: tp_rank={} >= tp_size={}",
                tp_rank, tp_size
            ));
        }
        let base = full_vocab_size / tp_size;
        let rem = full_vocab_size % tp_size;
        let vocab_offset = tp_rank * base + tp_rank.min(rem);
        let local_vocab_size = base + usize::from(tp_rank < rem);
        Ok(Self {
            full_vocab_size,
            tp_size,
            tp_rank,
            vocab_offset,
            local_vocab_size,
        })
    }

    pub fn is_single_gpu(&self) -> bool {
        self.tp_size <= 1 && self.vocab_offset == 0 && self.local_vocab_size == self.full_vocab_size
    }
}

// ============================================================================
// #209, #212, #213 EP / ETP MoE Sharding, All-to-All & Vocab Gather Helpers
// ============================================================================

/// 2D Expert + Expert-Tensor Parallelism (`ep_size x etp_size`) shard descriptor (#212, #213).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeShardSpec {
    pub total_experts: usize,
    pub local_expert_start: usize,
    pub local_num_experts: usize,
    pub full_inter_size: usize,
    pub local_inter_size: usize,
    pub inter_offset: usize,
    pub ep_size: usize,
    pub ep_rank: usize,
    pub etp_size: usize,
    pub etp_rank: usize,
}

impl MoeShardSpec {
    pub fn from_plans(ep: &EpDispatchPlan, etp: &EtpPlan) -> Result<Self, String> {
        if ep.num_experts != etp.ep.num_experts
            || ep.ep_size != etp.ep.ep_size
            || ep.ep_rank != etp.ep.ep_rank
        {
            return Err("EpDispatchPlan and EtpPlan mismatch in MoeShardSpec::from_plans".into());
        }
        Ok(Self {
            total_experts: ep.num_experts,
            local_expert_start: ep.local_expert_start,
            local_num_experts: ep.local_num_experts,
            full_inter_size: etp.full_inter_size,
            local_inter_size: etp.local_inter_size,
            inter_offset: etp.inter_offset,
            ep_size: ep.ep_size,
            ep_rank: ep.ep_rank,
            etp_size: etp.etp_size,
            etp_rank: etp.etp_rank,
        })
    }

    pub fn from_etp(etp: &EtpPlan) -> Self {
        Self {
            total_experts: etp.ep.num_experts,
            local_expert_start: etp.ep.local_expert_start,
            local_num_experts: etp.ep.local_num_experts,
            full_inter_size: etp.full_inter_size,
            local_inter_size: etp.local_inter_size,
            inter_offset: etp.inter_offset,
            ep_size: etp.ep.ep_size,
            ep_rank: etp.ep.ep_rank,
            etp_size: etp.etp_size,
            etp_rank: etp.etp_rank,
        }
    }

    /// Verify M5 quant K-alignment invariants on `w2`'s reduction dimension (`K = local_inter_size`):
    /// `% 16 == 0` for NVFP4 and `% 32 == 0` for MXFP8.
    pub fn validate_quant_alignment(&self, kind: LinearQuantKind) -> Result<(), String> {
        match kind {
            LinearQuantKind::Nvfp4 { .. } if self.local_inter_size % 16 != 0 => Err(format!(
                "MoeShardSpec NVFP4 w2 K=local_inter_size ({}) must be divisible by 16",
                self.local_inter_size
            )),
            LinearQuantKind::Mxfp8 { .. } if self.local_inter_size % 32 != 0 => Err(format!(
                "MoeShardSpec MXFP8 w2 K=local_inter_size ({}) must be divisible by 32",
                self.local_inter_size
            )),
            _ => Ok(()),
        }
    }

    #[cfg(feature = "native")]
    pub fn to_local_grouped_params(&self, mut params: MoeGroupedParamsGpu) -> MoeGroupedParamsGpu {
        params.e = self.local_num_experts as i32;
        params.inter_size = self.local_inter_size as i32;
        params
    }
}

/// Metadata tracking token-slot routing across EP ranks for All-to-All dispatch & combine (#212).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EpTokenDispatchMeta {
    pub ep_size: usize,
    pub send_counts: Vec<usize>,
    pub send_offsets: Vec<usize>,
    pub recv_counts: Vec<usize>,
    pub recv_offsets: Vec<usize>,
    pub local_expert_ids: Vec<i32>,
    pub orig_slot_indices: Vec<usize>,
}

/// Build local EP routing plan from `topk_ids` before exchanging `recv_counts` (#212).
pub fn build_ep_dispatch_meta(
    topk_ids: &[i32],
    ep: &EpDispatchPlan,
) -> Result<EpTokenDispatchMeta, String> {
    let ep_size = ep.ep_size;
    let mut send_counts = vec![0usize; ep_size];
    let mut target_peers = Vec::with_capacity(topk_ids.len());
    let mut local_ids = Vec::with_capacity(topk_ids.len());

    for &e_id in topk_ids {
        if e_id < 0 {
            return Err(format!("invalid negative expert_id={} in build_ep_dispatch_meta", e_id));
        }
        let eid = e_id as usize;
        let owner = ep.expert_owner(eid)?;
        let local_eid = (eid - owner * ep.local_num_experts) as i32;
        send_counts[owner] += 1;
        target_peers.push(owner);
        local_ids.push(local_eid);
    }

    let mut send_offsets = vec![0usize; ep_size];
    let mut running = 0usize;
    for r in 0..ep_size {
        send_offsets[r] = running;
        running += send_counts[r];
    }

    let mut cursors = send_offsets.clone();
    let mut orig_slot_indices = vec![0usize; topk_ids.len()];
    let mut packed_local_ids = vec![0i32; topk_ids.len()];
    for (orig_idx, (&peer, &local_eid)) in target_peers.iter().zip(local_ids.iter()).enumerate() {
        let dst = cursors[peer];
        cursors[peer] += 1;
        orig_slot_indices[orig_idx] = dst;
        packed_local_ids[dst] = local_eid;
    }

    Ok(EpTokenDispatchMeta {
        ep_size,
        send_counts: send_counts.clone(),
        send_offsets: send_offsets.clone(),
        recv_counts: send_counts,
        recv_offsets: send_offsets,
        local_expert_ids: packed_local_ids,
        orig_slot_indices,
    })
}

/// Dispatch hidden states across EP ranks via `comm.all_to_all_f32` (#212).
pub fn ep_all_to_all_dispatch_f32(
    hidden_states: &[f32],
    hidden_size: usize,
    topk_ids: &[i32],
    top_k: usize,
    ep: &EpDispatchPlan,
    comm: &dyn CollectiveComm,
) -> Result<(Vec<f32>, EpTokenDispatchMeta), String> {
    if top_k == 0 || hidden_size == 0 {
        return Err("ep_all_to_all_dispatch_f32 requires top_k > 0 and hidden_size > 0".into());
    }
    if comm.world_size() != ep.ep_size {
        return Err(format!(
            "EP comm world_size ({}) != ep.ep_size ({})",
            comm.world_size(),
            ep.ep_size
        ));
    }
    if topk_ids.len() % top_k != 0 {
        return Err("topk_ids length must be a multiple of top_k".into());
    }
    let num_tokens = topk_ids.len() / top_k;
    if hidden_states.len() != num_tokens * hidden_size {
        return Err(format!(
            "hidden_states len {} != num_tokens ({}) * hidden_size ({})",
            hidden_states.len(),
            num_tokens,
            hidden_size
        ));
    }

    let mut meta = build_ep_dispatch_meta(topk_ids, ep)?;
    let ep_size = ep.ep_size;

    // 1. Exchange token slot counts across EP ranks
    let send_counts_f32: Vec<f32> = meta.send_counts.iter().map(|&c| c as f32).collect();
    let mut recv_counts_f32 = vec![0.0f32; ep_size];
    let ones = vec![1usize; ep_size];
    comm.all_to_all_f32(&send_counts_f32, &ones, &mut recv_counts_f32, &ones)?;
    let recv_counts: Vec<usize> = recv_counts_f32.iter().map(|&v| v.round() as usize).collect();
    let mut recv_offsets = vec![0usize; ep_size];
    let mut total_recv = 0usize;
    for r in 0..ep_size {
        recv_offsets[r] = total_recv;
        total_recv += recv_counts[r];
    }

    // 2. Pack hidden rows and local expert IDs by destination EP rank
    let total_send = topk_ids.len();
    let mut send_hidden = vec![0.0f32; total_send * hidden_size];
    for (orig_idx, &dst_slot) in meta.orig_slot_indices.iter().enumerate() {
        let tok = orig_idx / top_k;
        send_hidden[dst_slot * hidden_size..(dst_slot + 1) * hidden_size]
            .copy_from_slice(&hidden_states[tok * hidden_size..(tok + 1) * hidden_size]);
    }
    let send_experts_f32: Vec<f32> = meta.local_expert_ids.iter().map(|&id| id as f32).collect();
    let mut recv_experts_f32 = vec![0.0f32; total_recv];
    comm.all_to_all_f32(
        &send_experts_f32,
        &meta.send_counts,
        &mut recv_experts_f32,
        &recv_counts,
    )?;

    let send_elem_counts: Vec<usize> = meta.send_counts.iter().map(|&c| c * hidden_size).collect();
    let recv_elem_counts: Vec<usize> = recv_counts.iter().map(|&c| c * hidden_size).collect();
    let mut recv_hidden = vec![0.0f32; total_recv * hidden_size];
    comm.all_to_all_f32(
        &send_hidden,
        &send_elem_counts,
        &mut recv_hidden,
        &recv_elem_counts,
    )?;

    meta.recv_counts = recv_counts;
    meta.recv_offsets = recv_offsets;
    meta.local_expert_ids = recv_experts_f32
        .into_iter()
        .map(|v| v.round() as i32)
        .collect();
    Ok((recv_hidden, meta))
}

/// Reverse All-to-All combine and router-weighted token reduction across EP ranks (#212).
pub fn ep_all_to_all_combine_f32(
    local_outputs: &[f32],
    hidden_size: usize,
    topk_weights: &[f32],
    num_tokens: usize,
    top_k: usize,
    meta: &EpTokenDispatchMeta,
    comm: &dyn CollectiveComm,
) -> Result<Vec<f32>, String> {
    let total_recv: usize = meta.recv_counts.iter().sum();
    if local_outputs.len() != total_recv * hidden_size {
        return Err(format!(
            "local_outputs len {} != total_recv ({}) * hidden_size ({})",
            local_outputs.len(),
            total_recv,
            hidden_size
        ));
    }
    if topk_weights.len() != num_tokens * top_k || meta.orig_slot_indices.len() != num_tokens * top_k
    {
        return Err("ep_all_to_all_combine_f32 topk_weights / meta length mismatch".into());
    }

    let send_elem_counts: Vec<usize> = meta.recv_counts.iter().map(|&c| c * hidden_size).collect();
    let recv_elem_counts: Vec<usize> = meta.send_counts.iter().map(|&c| c * hidden_size).collect();
    let total_orig: usize = meta.send_counts.iter().sum();
    let mut gathered = vec![0.0f32; total_orig * hidden_size];
    comm.all_to_all_f32(
        local_outputs,
        &send_elem_counts,
        &mut gathered,
        &recv_elem_counts,
    )?;

    let mut out = vec![0.0f32; num_tokens * hidden_size];
    for tok in 0..num_tokens {
        for k in 0..top_k {
            let flat = tok * top_k + k;
            let w = topk_weights[flat];
            let slot = meta.orig_slot_indices[flat];
            let src = &gathered[slot * hidden_size..(slot + 1) * hidden_size];
            let dst = &mut out[tok * hidden_size..(tok + 1) * hidden_size];
            for c in 0..hidden_size {
                dst[c] += w * src[c];
            }
        }
    }
    Ok(out)
}

/// Intra-ETP `AllReduce(Sum)` over `w2` partial expert outputs (#213).
pub fn etp_reduce_expert_outputs_f32(
    buf: &mut [f32],
    etp_comm: &dyn CollectiveComm,
) -> Result<(), String> {
    if buf.is_empty() || etp_comm.world_size() <= 1 {
        return Ok(());
    }
    etp_comm.all_reduce_f32(buf, ReduceOp::Sum)
}

/// Gather TP-sharded `[T, local_vocab]` logits across TP ranks into row-major `[T, full_vocab_size]`
/// supporting uneven shard sizes (`full_vocab_size % tp_size != 0`, e.g. `131075 / 4`) (#209, #153).
pub fn vocab_parallel_all_gather_f32(
    local_logits: &[f32],
    t: usize,
    spec: &VocabParallelSpec,
    comm: &dyn CollectiveComm,
) -> Result<Vec<f32>, String> {
    if t == 0 || spec.full_vocab_size == 0 {
        return Ok(Vec::new());
    }
    if local_logits.len() != t * spec.local_vocab_size {
        return Err(format!(
            "local_logits len {} != t ({}) * local_vocab_size ({})",
            local_logits.len(),
            t,
            spec.local_vocab_size
        ));
    }
    if comm.world_size() != spec.tp_size {
        return Err(format!(
            "comm world_size ({}) != spec.tp_size ({})",
            comm.world_size(),
            spec.tp_size
        ));
    }
    if spec.tp_size <= 1 {
        return Ok(local_logits.to_vec());
    }

    let max_local_vocab = spec.full_vocab_size.div_ceil(spec.tp_size);
    let per_rank_elems = t * max_local_vocab;
    let mut padded_send = vec![0.0f32; per_rank_elems];
    if spec.local_vocab_size > 0 {
        padded_send[..local_logits.len()].copy_from_slice(local_logits);
    }
    let mut gathered = vec![0.0f32; per_rank_elems * spec.tp_size];
    comm.all_gather_f32(&padded_send, &mut gathered)?;

    let mut row_major = vec![0.0f32; t * spec.full_vocab_size];
    for r in 0..spec.tp_size {
        let r_spec = VocabParallelSpec::sharded(spec.full_vocab_size, spec.tp_size, r)?;
        let lv = r_spec.local_vocab_size;
        let rank_block_off = r * per_rank_elems;
        for row in 0..t {
            let src_start = rank_block_off + row * lv;
            let dst_start = row * spec.full_vocab_size + r_spec.vocab_offset;
            row_major[dst_start..dst_start + lv]
                .copy_from_slice(&gathered[src_start..src_start + lv]);
        }
    }
    Ok(row_major)
}

// ============================================================================
// GPU Quantized Dense Linear & ParallelLMHead Wrappers (#117-#121, #130, #153)
// ============================================================================

#[cfg(feature = "native")]
pub struct QuantizedLinearWeight {
    pub kind: LinearQuantKind,
    pub out_features: usize,
    pub in_features: usize,
    pub weight: DeviceBuf,
    pub scale: Option<DeviceBuf>,
    pub scale_swizzled: Option<DeviceBuf>,
    pub weight_amax: Option<DeviceBuf>,
    pub outer_denom: f32,
    pub bias: Option<DeviceBuf>,
}

#[cfg(feature = "native")]
impl QuantizedLinearWeight {
    pub fn from_bf16(out_features: usize, in_features: usize, weight: DeviceBuf) -> Self {
        Self {
            kind: LinearQuantKind::Bf16,
            out_features,
            in_features,
            weight,
            scale: None,
            scale_swizzled: None,
            weight_amax: None,
            outer_denom: 1.0,
            bias: None,
        }
    }

    pub fn bf16_weight(&self) -> Option<&DeviceBuf> {
        if self.kind.is_bf16() {
            Some(&self.weight)
        } else {
            None
        }
    }

    pub fn active_scale_ptr(&self) -> *const std::ffi::c_void {
        if let Some(ref sw) = self.scale_swizzled {
            sw.as_ptr()
        } else if let Some(ref s) = self.scale {
            s.as_ptr()
        } else {
            std::ptr::null()
        }
    }

    /// Forward `out = x @ weight^T (+ epilogue)` dispatching BF16, FP8 ScaledMm,
    /// FP8 Blockwise-128, NVFP4, or MXFP8 on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward(
        &self,
        lib: &KernelLibrary,
        x_bf16: *const std::ffi::c_void,
        out_bf16: *mut std::ffi::c_void,
        residual_opt: *const std::ffi::c_void,
        act_q_scratch: *mut std::ffi::c_void,
        act_sc_scratch: *mut std::ffi::c_void,
        act_amax_scratch: *mut f32,
        t: usize,
        epilogue: GemmEpilogue,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if t == 0 || self.out_features == 0 || self.in_features == 0 {
            return Ok(());
        }
        let bias_or_res = match epilogue {
            GemmEpilogue::Residual => residual_opt,
            GemmEpilogue::Bias | GemmEpilogue::SiluBias | GemmEpilogue::GeluBias => {
                self.bias.as_ref().map(|b| b.as_ptr()).unwrap_or(std::ptr::null())
            }
            GemmEpilogue::None => std::ptr::null(),
        };
        let eff_epilogue = if bias_or_res.is_null()
            && matches!(
                epilogue,
                GemmEpilogue::Bias | GemmEpilogue::Residual
            ) {
            GemmEpilogue::None as i32
        } else {
            epilogue as i32
        };

        match self.kind {
            LinearQuantKind::Bf16 => {
                lib.bf16_gemm_epilogue(
                    x_bf16,
                    self.weight.as_ptr(),
                    bias_or_res,
                    out_bf16,
                    t,
                    self.out_features,
                    self.in_features,
                    eff_epilogue,
                    stream,
                )
            }
            LinearQuantKind::Fp8ScaledMm { per_channel } => {
                if act_q_scratch.is_null() || act_sc_scratch.is_null() {
                    return Err(
                        "Fp8ScaledMm QuantizedLinearWeight::forward requires non-null act_q_scratch and act_sc_scratch"
                            .into(),
                    );
                }
                let b_sc = self
                    .scale
                    .as_ref()
                    .ok_or_else(|| "Fp8ScaledMm missing weight scale".to_string())?;
                lib.scaled_fp8_quant(
                    x_bf16,
                    act_q_scratch,
                    act_sc_scratch as *mut f32,
                    std::ptr::null(),
                    t,
                    self.in_features,
                    1, // per-token
                    stream,
                )?;
                lib.fp8_scaled_mm_bf16(
                    act_q_scratch,
                    act_sc_scratch as *const f32,
                    self.weight.as_ptr(),
                    b_sc.as_ptr() as *const f32,
                    bias_or_res,
                    out_bf16,
                    t,
                    self.out_features,
                    self.in_features,
                    1,
                    i32::from(per_channel),
                    eff_epilogue,
                    stream,
                )
            }
            LinearQuantKind::Fp8Blockwise128 => {
                if act_q_scratch.is_null() || act_sc_scratch.is_null() {
                    return Err(
                        "Fp8Blockwise128 QuantizedLinearWeight::forward requires non-null act_q_scratch and act_sc_scratch"
                            .into(),
                    );
                }
                let b_sc = self
                    .scale
                    .as_ref()
                    .ok_or_else(|| "Fp8Blockwise128 missing weight scale".to_string())?;
                lib.scaled_fp8_quant(
                    x_bf16,
                    act_q_scratch,
                    act_sc_scratch as *mut f32,
                    std::ptr::null(),
                    t,
                    self.in_features,
                    2, // 128-element per-token block quant
                    stream,
                )?;
                lib.fp8_blockwise_gemm_bf16(
                    act_q_scratch,
                    act_sc_scratch as *const f32,
                    self.weight.as_ptr(),
                    b_sc.as_ptr() as *const f32,
                    bias_or_res,
                    out_bf16,
                    t,
                    self.out_features,
                    self.in_features,
                    eff_epilogue,
                    stream,
                )
            }
            LinearQuantKind::Nvfp4 { swizzled } => {
                let b_sc = self.active_scale_ptr();
                if b_sc.is_null() {
                    return Err("Nvfp4 QuantizedLinearWeight missing block scale".into());
                }
                let b_amax = self
                    .weight_amax
                    .as_ref()
                    .map(|a| a.as_ptr() as *const f32)
                    .unwrap_or(std::ptr::null());
                let effective_swizzled = swizzled || self.scale_swizzled.is_some();
                if !act_q_scratch.is_null()
                    && !act_sc_scratch.is_null()
                    && !act_amax_scratch.is_null()
                    && self.in_features % 16 == 0
                {
                    lib.scaled_fp4_quant(
                        x_bf16,
                        act_q_scratch as *mut u8,
                        act_sc_scratch,
                        act_amax_scratch,
                        0.0,
                        t,
                        self.in_features,
                        0,
                        stream,
                    )?;
                    lib.nvfp4_gemm_bf16(
                        act_q_scratch as *const u8,
                        act_sc_scratch,
                        act_amax_scratch,
                        x_bf16,
                        self.weight.as_ptr() as *const u8,
                        b_sc,
                        b_amax,
                        self.outer_denom,
                        bias_or_res,
                        out_bf16,
                        t,
                        self.out_features,
                        self.in_features,
                        i32::from(effective_swizzled),
                        2, // per-token A_global_sc[m] from scaled_fp4_quant(..., 0.0, ...)
                        eff_epilogue,
                        stream,
                    )
                } else {
                    lib.nvfp4_gemm_bf16(
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        x_bf16,
                        self.weight.as_ptr() as *const u8,
                        b_sc,
                        b_amax,
                        self.outer_denom,
                        bias_or_res,
                        out_bf16,
                        t,
                        self.out_features,
                        self.in_features,
                        i32::from(effective_swizzled),
                        0,
                        eff_epilogue,
                        stream,
                    )
                }
            }
            LinearQuantKind::Mxfp8 { swizzled } => {
                let b_sc = self.active_scale_ptr();
                if b_sc.is_null() {
                    return Err("Mxfp8 QuantizedLinearWeight missing UE8M0 block scale".into());
                }
                let effective_swizzled = swizzled || self.scale_swizzled.is_some();
                if !act_q_scratch.is_null()
                    && !act_sc_scratch.is_null()
                    && self.in_features % 32 == 0
                {
                    lib.scaled_mxfp8_quant(
                        x_bf16,
                        act_q_scratch,
                        act_sc_scratch as *mut u8,
                        t,
                        self.in_features,
                        0,
                        stream,
                    )?;
                    lib.mxfp8_gemm_bf16(
                        act_q_scratch,
                        act_sc_scratch as *const u8,
                        x_bf16,
                        self.weight.as_ptr(),
                        b_sc as *const u8,
                        bias_or_res,
                        out_bf16,
                        t,
                        self.out_features,
                        self.in_features,
                        i32::from(effective_swizzled),
                        0,
                        eff_epilogue,
                        stream,
                    )
                } else {
                    lib.mxfp8_gemm_bf16(
                        std::ptr::null(),
                        std::ptr::null(),
                        x_bf16,
                        self.weight.as_ptr(),
                        b_sc as *const u8,
                        bias_or_res,
                        out_bf16,
                        t,
                        self.out_features,
                        self.in_features,
                        i32::from(effective_swizzled),
                        0,
                        eff_epilogue,
                        stream,
                    )
                }
            }
        }
    }

    /// Execute row-parallel GEMM followed by TP `AllReduce(Sum)` (#209).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_tp_row_parallel(
        &self,
        lib: &KernelLibrary,
        x_bf16: *const std::ffi::c_void,
        out_bf16: *mut std::ffi::c_void,
        residual_opt: *const std::ffi::c_void,
        act_q_scratch: *mut std::ffi::c_void,
        act_sc_scratch: *mut std::ffi::c_void,
        act_amax_scratch: *mut f32,
        t: usize,
        epilogue: GemmEpilogue,
        tp_comm: Option<&dyn CollectiveComm>,
        nccl_comm: Option<&NcclComm>,
        p2p_comm: Option<&P2pNvlinkComm>,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        self.forward(
            lib,
            x_bf16,
            out_bf16,
            residual_opt,
            act_q_scratch,
            act_sc_scratch,
            act_amax_scratch,
            t,
            epilogue,
            stream,
        )?;
        if t == 0 {
            return Ok(());
        }
        let num_elems = t * self.out_features;
        if let Some(p2p) = p2p_comm {
            if p2p.world_size() > 1 && p2p.is_p2p_configured() {
                let _ = p2p.all_reduce_device_bf16(out_bf16, num_elems, stream)?;
                return Ok(());
            }
        }
        if let Some(nccl) = nccl_comm {
            if nccl.world_size() > 1 {
                nccl.all_reduce_device_bf16(out_bf16, out_bf16, num_elems, ReduceOp::Sum, stream)?;
                return Ok(());
            }
        }
        if let Some(comm) = tp_comm {
            if comm.world_size() > 1 {
                let bytes = num_elems * std::mem::size_of::<u16>();
                let mut host_u16 = vec![0u16; num_elems];
                lib.cuda_d2h_raw(
                    host_u16.as_mut_ptr() as *mut std::ffi::c_void,
                    out_bf16,
                    bytes,
                    stream,
                )?;
                lib.stream_sync(stream)?;
                let mut host_f32: Vec<f32> = host_u16.iter().copied().map(bf16_to_f32).collect();
                comm.all_reduce_f32(&mut host_f32, ReduceOp::Sum)?;
                for (dst, val) in host_u16.iter_mut().zip(host_f32.into_iter()) {
                    *dst = f32_to_bf16(val);
                }
                lib.cuda_h2d_raw(
                    out_bf16,
                    host_u16.as_ptr() as *const std::ffi::c_void,
                    bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

/// Vocab-parallel / quantized LM head projection (#153).
#[cfg(feature = "native")]
pub struct ParallelLMHead {
    pub linear: QuantizedLinearWeight,
    pub vocab_spec: VocabParallelSpec,
    pub logit_softcap: f32,
}

#[cfg(feature = "native")]
impl ParallelLMHead {
    pub fn from_bf16(vocab_size: usize, hidden_size: usize, weight: DeviceBuf) -> Self {
        Self {
            linear: QuantizedLinearWeight::from_bf16(vocab_size, hidden_size, weight),
            vocab_spec: VocabParallelSpec::single_gpu(vocab_size),
            logit_softcap: 0.0,
        }
    }

    pub fn from_quantized(
        linear: QuantizedLinearWeight,
        vocab_spec: VocabParallelSpec,
        logit_softcap: f32,
    ) -> Self {
        Self {
            linear,
            vocab_spec,
            logit_softcap,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_spec.full_vocab_size
    }

    pub fn local_vocab_size(&self) -> usize {
        self.vocab_spec.local_vocab_size
    }

    pub fn hidden_size(&self) -> usize {
        self.linear.in_features
    }

    pub fn is_bf16(&self) -> bool {
        self.linear.kind.is_bf16()
    }

    pub fn bf16_weight(&self) -> Option<&DeviceBuf> {
        self.linear.bf16_weight()
    }

    /// Execute LM head GEMM `[T, H] @ [local_vocab, H]^T -> [T, out_vocab_stride]`.
    /// When `vocab_offset != 0 || out_vocab_stride != local_vocab_size` and `t > 1`,
    /// `logits_staging` MUST be a non-aliasing `[T, local_vocab_size]` BF16 buffer.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward(
        &self,
        lib: &KernelLibrary,
        x_bf16: *const std::ffi::c_void,
        logits_out: *mut std::ffi::c_void,
        act_q_scratch: *mut std::ffi::c_void,
        act_sc_scratch: *mut std::ffi::c_void,
        logits_staging: *mut std::ffi::c_void,
        t: usize,
        out_vocab_stride: usize,
        schedule: Option<&KernelSchedule>,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if t == 0 || self.vocab_spec.local_vocab_size == 0 {
            return Ok(());
        }
        let direct_out =
            self.vocab_spec.vocab_offset == 0 && out_vocab_stride == self.vocab_spec.local_vocab_size;
        if !direct_out && t > 1 && (logits_staging.is_null() || logits_staging == logits_out) {
            return Err(
                "ParallelLMHead::forward requires non-null, non-aliasing logits_staging [T, local_vocab] BF16 buffer when !direct_out && t > 1"
                    .into(),
            );
        }
        let bias_opt = self
            .linear
            .bias
            .as_ref()
            .map(|b| b.as_ptr())
            .unwrap_or(std::ptr::null());
        let eff_swizzle_kind = match self.linear.kind {
            LinearQuantKind::Nvfp4 { swizzled } => {
                LinearQuantKind::Nvfp4 {
                    swizzled: swizzled || self.linear.scale_swizzled.is_some(),
                }
            }
            LinearQuantKind::Mxfp8 { swizzled } => {
                LinearQuantKind::Mxfp8 {
                    swizzled: swizzled || self.linear.scale_swizzled.is_some(),
                }
            }
            other => other,
        };

        let _ = schedule;
        // Fast-path BF16 M=1 GEMV only when parallel_lm_head_gemm is unavailable (legacy .so)
        let prefer_gemv = t == 1
            && eff_swizzle_kind.is_bf16()
            && self.vocab_spec.is_single_gpu()
            && out_vocab_stride == self.vocab_spec.local_vocab_size
            && bias_opt.is_null()
            && self.logit_softcap <= 0.0
            && lib.parallel_lm_head_gemm.is_none();

        if prefer_gemv {
            let rc = (lib.bf16_gemv)(
                self.linear.weight.as_ptr(),
                x_bf16,
                logits_out,
                self.vocab_spec.local_vocab_size as i32,
                self.linear.in_features as i32,
                stream,
            );
            if rc != 0 {
                return Err(format!("ParallelLMHead bf16_gemv failed rc={}", rc));
            }
            return Ok(());
        }

        let w_sc = self.linear.active_scale_ptr();
        let w_amax = self
            .linear
            .weight_amax
            .as_ref()
            .map(|a| a.as_ptr() as *const f32)
            .unwrap_or(std::ptr::null());

        lib.parallel_lm_head_gemm(
            self.linear.weight.as_ptr(),
            w_sc,
            w_amax,
            self.linear.outer_denom,
            x_bf16,
            bias_opt,
            logits_out,
            act_q_scratch,
            act_sc_scratch,
            logits_staging,
            t,
            self.vocab_spec.local_vocab_size,
            out_vocab_stride,
            self.vocab_spec.vocab_offset,
            self.linear.in_features,
            eff_swizzle_kind.c_lm_head_kind(),
            eff_swizzle_kind.c_w_sc_mode(),
            self.logit_softcap,
            stream,
        )
    }

    /// Dequantize `[row_start, row_start + num_rows)` rows into `dst_bf16` for DSpark folding (#153).
    pub unsafe fn dequant_rows_to_bf16(
        &self,
        lib: &KernelLibrary,
        dst_bf16: *mut std::ffi::c_void,
        row_start: usize,
        num_rows: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if num_rows == 0 {
            return Ok(());
        }
        let eff_swizzle_kind = match self.linear.kind {
            LinearQuantKind::Nvfp4 { swizzled } => LinearQuantKind::Nvfp4 {
                swizzled: swizzled || self.linear.scale_swizzled.is_some(),
            },
            LinearQuantKind::Mxfp8 { swizzled } => LinearQuantKind::Mxfp8 {
                swizzled: swizzled || self.linear.scale_swizzled.is_some(),
            },
            other => other,
        };
        let w_sc = self.linear.active_scale_ptr();
        let w_amax = self
            .linear
            .weight_amax
            .as_ref()
            .map(|a| a.as_ptr() as *const f32)
            .unwrap_or(std::ptr::null());
        lib.dequant_rows_to_bf16(
            self.linear.weight.as_ptr(),
            w_sc,
            w_amax,
            self.linear.outer_denom,
            dst_bf16,
            row_start,
            num_rows,
            self.linear.in_features,
            eff_swizzle_kind.c_lm_head_kind(),
            eff_swizzle_kind.c_w_sc_mode(),
            stream,
        )
    }

    /// Gather TP-sharded local `[T, local_vocab_size]` BF16 logits into `[T, full_vocab_size]`
    /// host `Vec<f32>` using `vocab_parallel_all_gather_f32` (#209, #153).
    pub unsafe fn gather_tp_logits(
        &self,
        lib: &KernelLibrary,
        local_logits_bf16: *const std::ffi::c_void,
        t: usize,
        comm: &dyn CollectiveComm,
        stream: *mut std::ffi::c_void,
    ) -> Result<Vec<f32>, String> {
        if t == 0 || self.vocab_spec.local_vocab_size == 0 && self.vocab_spec.full_vocab_size == 0 {
            return Ok(Vec::new());
        }
        let local_elems = t * self.vocab_spec.local_vocab_size;
        let mut host_u16 = vec![0u16; local_elems];
        if local_elems > 0 {
            lib.cuda_d2h_raw(
                host_u16.as_mut_ptr() as *mut std::ffi::c_void,
                local_logits_bf16,
                local_elems * std::mem::size_of::<u16>(),
                stream,
            )?;
            lib.stream_sync(stream)?;
        }
        let local_f32: Vec<f32> = host_u16.into_iter().map(bf16_to_f32).collect();
        vocab_parallel_all_gather_f32(&local_f32, t, &self.vocab_spec, comm)
    }
}

/// Helper to build a `MoeGroupedParamsGpu` for `moe_grouped_*` / `moe_low_latency_gemv`.
#[cfg(feature = "native")]
#[allow(clippy::too_many_arguments)]
pub fn build_moe_grouped_params(
    t: usize,
    e: usize,
    top_k: usize,
    hidden_size: usize,
    inter_size: usize,
    max_padded: usize,
    block_m: usize,
    quant_kind: i32,
    w_sc_swizzled: bool,
    router: &RouterConfig,
    w13_denom: f32,
    w2_denom: f32,
) -> MoeGroupedParamsGpu {
    MoeGroupedParamsGpu {
        t: t as i32,
        e: e as i32,
        top_k: top_k as i32,
        hidden_size: hidden_size as i32,
        inter_size: inter_size as i32,
        max_padded: max_padded as i32,
        block_m: block_m as i32,
        quant_kind,
        w_sc_swizzled: i32::from(w_sc_swizzled),
        act_mode: router.act_mode,
        w13_layout: router.w13_layout,
        w13_denom,
        w2_denom,
        gate_cap: router.gate_cap,
        up_cap: router.up_cap,
        _reserved: 0,
    }
}

/// Validate `ActivationScheme` compatibility when resolving scheme for linear/MoE layers.
pub fn scheme_requires_dynamic_act_quant(scheme: &LayerQuantScheme) -> bool {
    matches!(scheme.activation_scheme, ActivationScheme::Dynamic)
        && !matches!(scheme.method, QuantMethod::None)
}

// ============================================================================
// Pure-Rust CPU Reference Helpers (for unit & Wave 5 equivalence testing)
// ============================================================================

/// Worst-case upper bound for `num_tokens_post_pad` (#134), rounded up to a multiple
/// of `block_m` to match `spark_plug_moe_align_block_size` sentinel fill capacity.
pub fn max_padded_tokens(num_tokens: usize, top_k: usize, num_experts: usize, block_m: usize) -> usize {
    let total = num_tokens.saturating_mul(top_k);
    if total == 0 || block_m <= 1 {
        return total;
    }
    let raw = total + num_experts.min(total) * (block_m - 1);
    raw.div_ceil(block_m) * block_m
}

/// Minimum `int32_t` element capacity required for `spark_plug_moe_align_block_size`'s
/// `scratch_counts_offsets_cursor` workspace:
/// `counts[E]` (`E`) + `offsets[E + 1]` (`E + 1`) + `cursors[E]` (`E`) = `3 * E + 1` `int32_t`s
/// (plus 16-element alignment slack).
pub fn moe_align_workspace_i32s(num_experts: usize) -> usize {
    num_experts.saturating_mul(3).saturating_add(16)
}

/// CPU reference output of `moe_align_block_size` (#134).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeAlignResult {
    pub sorted_token_ids: Vec<i32>,
    pub inv_perm: Vec<i32>,
    pub expert_ids: Vec<i32>,
    pub num_tokens_post_pad: usize,
}

/// CPU reference implementation matching CUDA `spark_plug_moe_align_block_size` (#134).
pub fn moe_align_block_size_cpu(
    topk_ids: &[i32],
    num_experts: usize,
    block_m: usize,
) -> Result<MoeAlignResult, String> {
    if block_m == 0 {
        return Err("block_m must be >= 1".into());
    }
    let m = topk_ids.len();
    let max_pad = max_padded_tokens(m, 1, num_experts, block_m);

    let mut counts = vec![0usize; num_experts];
    for &e_id in topk_ids {
        if e_id >= 0 && (e_id as usize) < num_experts {
            counts[e_id as usize] += 1;
        }
    }

    let mut offsets = vec![0usize; num_experts];
    let mut running = 0usize;
    for e in 0..num_experts {
        offsets[e] = running;
        let padded = counts[e].div_ceil(block_m) * block_m;
        running += padded;
    }
    let num_tokens_post_pad = running;
    debug_assert!(num_tokens_post_pad <= max_pad);

    let total_blocks = num_tokens_post_pad / block_m;
    let mut expert_ids = vec![-1i32; total_blocks];
    for e in 0..num_experts {
        let start_blk = offsets[e] / block_m;
        let end_blk = (offsets[e] + counts[e].div_ceil(block_m) * block_m) / block_m;
        for blk in start_blk..end_blk {
            expert_ids[blk] = e as i32;
        }
    }

    let mut sorted_token_ids = vec![-1i32; max_pad.max(num_tokens_post_pad)];
    let mut inv_perm = vec![-1i32; m];
    let mut cursors = offsets;

    for (orig_idx, &e_id) in topk_ids.iter().enumerate() {
        if e_id >= 0 && (e_id as usize) < num_experts {
            let slot = cursors[e_id as usize];
            cursors[e_id as usize] += 1;
            sorted_token_ids[slot] = orig_idx as i32;
            inv_perm[orig_idx] = slot as i32;
        }
    }

    Ok(MoeAlignResult {
        sorted_token_ids,
        inv_perm,
        expert_ids,
        num_tokens_post_pad,
    })
}

/// CPU reference `moe_permute` for arbitrary row stride `width` (#134).
pub fn moe_permute_cpu(
    x: &[f32],
    sorted_token_ids: &[i32],
    num_tokens_post_pad: usize,
    top_k: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; num_tokens_post_pad * width];
    let num_tokens = if top_k > 0 { x.len() / width } else { 0 };
    for p in 0..num_tokens_post_pad {
        let orig = sorted_token_ids[p];
        if orig >= 0 {
            let tok = (orig as usize) / top_k;
            if tok < num_tokens {
                out[p * width..(p + 1) * width].copy_from_slice(&x[tok * width..(tok + 1) * width]);
            }
        }
    }
    out
}

/// Deterministic atomic-free CPU reference `moe_unpermute` (#134).
pub fn moe_unpermute_reduce_cpu(
    permuted_y: &[f32],
    inv_perm: &[i32],
    topk_weights: &[f32],
    t: usize,
    top_k: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; t * width];
    for tok in 0..t {
        for c in 0..width {
            let mut acc = 0.0f32;
            for k in 0..top_k {
                let flat_idx = tok * top_k + k;
                let slot = inv_perm[flat_idx];
                if slot >= 0 {
                    acc += topk_weights[flat_idx] * permuted_y[(slot as usize) * width + c];
                }
            }
            out[tok * width + c] = acc;
        }
    }
    out
}

/// CPU reference fused top-k softmax / sigmoid router for arbitrary `E` (#135).
pub fn topk_router_cpu(
    logits: &[f32],
    bias_opt: Option<&[f32]>,
    t: usize,
    e: usize,
    top_k: usize,
    norm_kind: RouterNormKind,
    renormalize: bool,
    route_scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let mut ids = vec![0i32; t * top_k];
    let mut weights = vec![0.0f32; t * top_k];

    for tok in 0..t {
        let row = &logits[tok * e..(tok + 1) * e];
        let mut base = vec![0.0f32; e];
        let mut score = vec![0.0f32; e];
        match norm_kind {
            RouterNormKind::Softmax => {
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_exp = 0.0f32;
                for i in 0..e {
                    let ev = (row[i] - max_v).exp();
                    base[i] = ev;
                    sum_exp += ev;
                }
                let inv = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                for i in 0..e {
                    base[i] *= inv;
                    score[i] = base[i] + bias_opt.map(|b| b[i]).unwrap_or(0.0);
                }
            }
            RouterNormKind::Sigmoid => {
                for i in 0..e {
                    let s = 1.0 / (1.0 + (-row[i]).exp());
                    base[i] = s;
                    score[i] = s + bias_opt.map(|b| b[i]).unwrap_or(0.0);
                }
            }
        }

        let mut picked = vec![false; e];
        let mut sum_w = 0.0f32;
        for k in 0..top_k {
            let mut best_i = 0usize;
            let mut best_sc = f32::NEG_INFINITY;
            for i in 0..e {
                if !picked[i] && score[i] > best_sc {
                    best_sc = score[i];
                    best_i = i;
                }
            }
            picked[best_i] = true;
            ids[tok * top_k + k] = best_i as i32;
            let w = base[best_i];
            weights[tok * top_k + k] = w;
            sum_w += w;
        }
        let scale = if renormalize && sum_w > 0.0 {
            route_scale / sum_w
        } else {
            route_scale
        };
        for k in 0..top_k {
            weights[tok * top_k + k] *= scale;
        }
    }
    (ids, weights)
}

pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0f) as i32;
    let mant = (bits & 0x07) as f32;
    if exp == 15 && (bits & 0x07) == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

pub fn quantize_fp8_e4m3(val: f32) -> u8 {
    if !val.is_finite() {
        return 0x7f;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = val.abs().min(448.0);
    if a == 0.0 {
        return sign;
    }
    let min_sub = 2.0f32.powi(-9);
    if a < min_sub * 0.5 {
        return sign;
    }
    if a < 2.0f32.powi(-6) {
        let mant = (a / min_sub).round().clamp(0.0, 7.0) as u8;
        return sign | mant;
    }
    let log2 = a.log2().floor() as i32;
    let mut exp = (log2 + 7).clamp(1, 15);
    let pow2 = 2.0f32.powi(exp - 7);
    let mut mant = ((a / pow2 - 1.0) * 8.0).round() as i32;
    if mant >= 8 {
        mant = 0;
        exp += 1;
    }
    if exp >= 15 && mant >= 7 {
        exp = 15;
        mant = 6; // max finite E4M3fn = 448.0
    }
    sign | ((exp as u8) << 3) | (mant as u8)
}

pub fn f32_to_ue8m0_round_up(abs_max: f32) -> u8 {
    let ratio = abs_max / 448.0f32;
    if !(ratio > 0.0) || !ratio.is_finite() {
        return 0;
    }
    let bits = ratio.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    let rounded = if mant != 0 { exp + 1 } else { exp };
    rounded.clamp(1, 254) as u8
}

pub fn ue8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

pub fn encode_fp4_e2m1(val: f32) -> u8 {
    let sign = if val < 0.0 { 0x8u8 } else { 0x0u8 };
    let a = val.abs();
    let code = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | code
}

pub fn decode_fp4_e2m1(nib: u8) -> f32 {
    const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = MAGS[(nib & 0x07) as usize];
    if (nib & 0x08) != 0 {
        -mag
    } else {
        mag
    }
}

/// CPU reference dynamic FP8 quantization (`mode=0` per-tensor, `mode=1` per-token, `mode=2` block-128) (#121).
pub fn scaled_fp8_quant_cpu(x: &[f32], t: usize, k: usize, mode: i32) -> (Vec<u8>, Vec<f32>) {
    let mut out = vec![0u8; t * k];
    match mode {
        0 => {
            let amax = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let sc = (amax / 448.0).max(1e-12);
            for (i, &v) in x.iter().enumerate() {
                out[i] = quantize_fp8_e4m3(v / sc);
            }
            (out, vec![sc])
        }
        1 => {
            let mut scales = vec![0.0f32; t];
            for row in 0..t {
                let r = &x[row * k..(row + 1) * k];
                let amax = r.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = (amax / 448.0).max(1e-12);
                scales[row] = sc;
                for c in 0..k {
                    out[row * k + c] = quantize_fp8_e4m3(r[c] / sc);
                }
            }
            (out, scales)
        }
        _ => {
            let n_k_blks = k.div_ceil(128);
            let mut scales = vec![0.0f32; t * n_k_blks];
            for row in 0..t {
                for kb in 0..n_k_blks {
                    let c0 = kb * 128;
                    let c1 = (c0 + 128).min(k);
                    let amax = x[row * k + c0..row * k + c1]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0f32, f32::max);
                    let sc = (amax / 448.0).max(1e-12);
                    scales[row * n_k_blks + kb] = sc;
                    for c in c0..c1 {
                        out[row * k + c] = quantize_fp8_e4m3(x[row * k + c] / sc);
                    }
                }
            }
            (out, scales)
        }
    }
}

/// CPU reference dynamic NVFP4 E2M1 + E4M3 block-16 quantization (optional `CutlassSfAtomNvfp4` swizzle) (#121).
pub fn scaled_fp4_quant_cpu(
    x: &[f32],
    t: usize,
    k: usize,
    swizzle_sf_atom: bool,
) -> (Vec<u8>, Vec<u8>, f32) {
    assert_eq!(k % 16, 0, "NVFP4 K must be divisible by 16");
    let row_amax = x.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let global_sc = if row_amax > 0.0 {
        row_amax / (6.0 * 448.0)
    } else {
        1.0
    };
    let k_blocks = k / 16;
    let mut packed = vec![0u8; t * (k / 2)];
    let mut linear_sc = vec![0u8; t * k_blocks];
    for row in 0..t {
        for kb in 0..k_blocks {
            let c0 = kb * 16;
            let blk = &x[row * k + c0..row * k + c0 + 16];
            let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let target_sc = amax / (6.0 * global_sc);
            let sc_u8 = quantize_fp8_e4m3(target_sc);
            let eff_sc = fp8_e4m3_to_f32(sc_u8) * global_sc;
            linear_sc[row * k_blocks + kb] = sc_u8;
            for pair in 0..8 {
                let q0 = if eff_sc > 0.0 {
                    encode_fp4_e2m1(blk[pair * 2] / eff_sc)
                } else {
                    0
                };
                let q1 = if eff_sc > 0.0 {
                    encode_fp4_e2m1(blk[pair * 2 + 1] / eff_sc)
                } else {
                    0
                };
                packed[row * (k / 2) + kb * 8 + pair] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
            }
        }
    }
    let out_sc = if swizzle_sf_atom {
        swizzle_nvfp4_scales(&linear_sc, 1, t, k_blocks).expect("valid nvfp4 swizzle dims")
    } else {
        linear_sc
    };
    (packed, out_sc, global_sc)
}

/// CPU reference dynamic MXFP8 E4M3 + UE8M0 block-32 quantization (#121).
pub fn scaled_mxfp8_quant_cpu(
    x: &[f32],
    t: usize,
    k: usize,
    swizzle_sf_atom: bool,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 32, 0, "MXFP8 K must be divisible by 32");
    let k_blocks = k / 32;
    let mut out_q = vec![0u8; t * k];
    let mut linear_sc = vec![0u8; t * k_blocks];
    for row in 0..t {
        for kb in 0..k_blocks {
            let c0 = kb * 32;
            let blk = &x[row * k + c0..row * k + c0 + 32];
            let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let e = f32_to_ue8m0_round_up(amax);
            let sc = ue8m0_to_f32(e);
            linear_sc[row * k_blocks + kb] = e;
            for j in 0..32 {
                out_q[row * k + c0 + j] = if sc > 0.0 {
                    quantize_fp8_e4m3(blk[j] / sc)
                } else {
                    0
                };
            }
        }
    }
    let out_sc = if swizzle_sf_atom {
        swizzle_mxfp8_scales(&linear_sc, 1, t, k_blocks).expect("valid mxfp8 swizzle dims")
    } else {
        linear_sc
    };
    (out_q, out_sc)
}

/// CPU reference FP8 128x128 blockwise quantize (`[N, K]` -> `[N, K] fp8`, `[ceil(N/128), ceil(K/128)] f32`) (#119).
pub fn fp8_blockwise_quant_128x128_cpu(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let n_blks = n.div_ceil(128);
    let k_blks = k.div_ceil(128);
    let mut q = vec![0u8; n * k];
    let mut sc = vec![0.0f32; n_blks * k_blks];
    for nb in 0..n_blks {
        for kb in 0..k_blks {
            let r0 = nb * 128;
            let r1 = (r0 + 128).min(n);
            let c0 = kb * 128;
            let c1 = (c0 + 128).min(k);
            let mut amax = 0.0f32;
            for r in r0..r1 {
                for c in c0..c1 {
                    amax = amax.max(w[r * k + c].abs());
                }
            }
            let s = (amax / 448.0).max(1e-12);
            sc[nb * k_blks + kb] = s;
            for r in r0..r1 {
                for c in c0..c1 {
                    q[r * k + c] = quantize_fp8_e4m3(w[r * k + c] / s);
                }
            }
        }
    }
    (q, sc)
}

/// CPU reference FP8 128x128 blockwise GEMM `D[M, N] = A[M, K] @ B[N, K]^T` (#119).
pub fn fp8_blockwise_128_gemm_cpu(
    a_fp8: &[u8],
    a_sc: &[f32], // [M, ceil(K/128)]
    b_fp8: &[u8],
    b_sc: &[f32], // [ceil(N/128), ceil(K/128)]
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let k_blks = k.div_ceil(128);
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kb in 0..k_blks {
                let c0 = kb * 128;
                let c1 = (c0 + 128).min(k);
                let mut dot = 0.0f32;
                for c in c0..c1 {
                    dot += fp8_e4m3_to_f32(a_fp8[row * k + c])
                        * fp8_e4m3_to_f32(b_fp8[col * k + c]);
                }
                acc += dot * a_sc[row * k_blks + kb] * b_sc[(col / 128) * k_blks + kb];
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// CPU reference FP8 W8A8 `scaled_mm` GEMM (#120).
pub fn fp8_scaled_mm_cpu(
    a_fp8: &[u8],
    a_sc: &[f32],
    a_per_token: bool,
    b_fp8: &[u8],
    b_sc: &[f32],
    b_per_channel: bool,
    bias_opt: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        let sa = if a_per_token { a_sc[row] } else { a_sc[0] };
        for col in 0..n {
            let sb = if b_per_channel { b_sc[col] } else { b_sc[0] };
            let mut dot = 0.0f32;
            for c in 0..k {
                dot += fp8_e4m3_to_f32(a_fp8[row * k + c])
                    * fp8_e4m3_to_f32(b_fp8[col * k + c]);
            }
            out[row * n + col] = dot * sa * sb + bias_opt.map(|b| b[col]).unwrap_or(0.0);
        }
    }
    out
}

/// CPU reference MXFP8 GEMM `D[M, N] = A[M, K] @ B[N, K]^T` (linear UE8M0 block-32 scales) (#118).
pub fn mxfp8_gemm_cpu(
    a_fp8: &[u8],
    a_ue8m0: &[u8],
    b_fp8: &[u8],
    b_ue8m0: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let k_blks = k / 32;
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kb in 0..k_blks {
                let sa = ue8m0_to_f32(a_ue8m0[row * k_blks + kb]);
                let sb = ue8m0_to_f32(b_ue8m0[col * k_blks + kb]);
                let c0 = kb * 32;
                let mut dot = 0.0f32;
                for j in 0..32 {
                    dot += fp8_e4m3_to_f32(a_fp8[row * k + c0 + j])
                        * fp8_e4m3_to_f32(b_fp8[col * k + c0 + j]);
                }
                acc += dot * sa * sb;
            }
            out[row * n + col] = acc;
        }
    }
    out
}

/// CPU reference NVFP4 GEMM `D[M, N] = A[M, K] @ B[N, K]^T` (linear E4M3 block-16 scales) (#117).
pub fn nvfp4_gemm_cpu(
    a_packed: &[u8],
    a_sc: &[u8],
    a_global_sc: f32,
    b_packed: &[u8],
    b_sc: &[u8],
    b_global_sc: f32,
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let k_blks = k / 16;
    let row_bytes = k / 2;
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for kb in 0..k_blks {
                let sa = fp8_e4m3_to_f32(a_sc[row * k_blks + kb]) * a_global_sc;
                let sb = fp8_e4m3_to_f32(b_sc[col * k_blks + kb]) * b_global_sc;
                let mut dot = 0.0f32;
                for pair in 0..8 {
                    let pa = a_packed[row * row_bytes + kb * 8 + pair];
                    let pb = b_packed[col * row_bytes + kb * 8 + pair];
                    dot += decode_fp4_e2m1(pa & 0x0f) * decode_fp4_e2m1(pb & 0x0f);
                    dot += decode_fp4_e2m1(pa >> 4) * decode_fp4_e2m1(pb >> 4);
                }
                acc += dot * sa * sb;
            }
            out[row * n + col] = acc;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_moe_align_permute_unpermute_equivalence() {
        let t = 5;
        let top_k = 4;
        let e = 320; // > 256
        let h = 64;
        let block_m = 16;
        let topk_ids: Vec<i32> = (0..(t * top_k))
            .map(|i| ((i * 73 + 19) % e) as i32)
            .collect();
        let topk_weights: Vec<f32> = (0..(t * top_k)).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect();
        let x: Vec<f32> = (0..(t * h)).map(|i| ((i as f32) * 0.03125).sin()).collect();

        let aligned = moe_align_block_size_cpu(&topk_ids, e, block_m).unwrap();
        assert!(aligned.num_tokens_post_pad <= max_padded_tokens(t, top_k, e, block_m));
        assert_eq!(aligned.num_tokens_post_pad % block_m, 0);

        let perm_x = moe_permute_cpu(&x, &aligned.sorted_token_ids, aligned.num_tokens_post_pad, top_k, h);
        // Identity expert transform on permuted tokens must unpermute to exact sum(w_k) * x[t]
        let out = moe_unpermute_reduce_cpu(&perm_x, &aligned.inv_perm, &topk_weights, t, top_k, h);
        for tok in 0..t {
            let w_sum: f32 = topk_weights[tok * top_k..(tok + 1) * top_k].iter().sum();
            for c in 0..h {
                let expected = w_sum * x[tok * h + c];
                let got = out[tok * h + c];
                assert!((got - expected).abs() < 1e-5, "tok={} c={} got={} exp={}", tok, c, got, expected);
            }
        }
    }

    #[test]
    fn test_moe_dispatch_plan_m1_vs_batched() {
        let cache = AutotunerCache::load_from_path(None);
        let caps = MoeKernelCaps::all_builtin(100, true);
        let plan_m1 = MoeDispatchPlan::resolve(&caps, &cache, 1, 320, 4, 2304, 1536, MOE_QUANT_KIND_NVFP4, true, 4);
        assert_eq!(plan_m1.algo, MoeAlgo::LowLatencyGemv);
        assert!(!plan_m1.use_swizzled_scales);

        let plan_batch = MoeDispatchPlan::resolve(&caps, &cache, 16, 320, 4, 2304, 1536, MOE_QUANT_KIND_NVFP4, true, 4);
        assert_eq!(plan_batch.algo, MoeAlgo::GroupedGemmTensorCore);
        assert!(plan_batch.use_swizzled_scales);
    }

    #[test]
    fn test_moe_dispatch_plan_sm120_low_latency_gemv_uses_linear_scales() {
        let cache = AutotunerCache::load_from_path(None);
        let caps = MoeKernelCaps::all_builtin(120, true);

        for quant_kind in [MOE_QUANT_KIND_NVFP4, MOE_QUANT_KIND_MXFP8] {
            // Decode T=1..4 selects LowLatencyGemv and must keep linear scales
            // so the fast vectorized top-k GEMV kernels are not bypassed.
            for num_tokens in [1, 4] {
                let plan_gemv = MoeDispatchPlan::resolve(
                    &caps,
                    &cache,
                    num_tokens,
                    320,
                    4,
                    2304,
                    1536,
                    quant_kind,
                    true,
                    4,
                );
                assert_eq!(plan_gemv.algo, MoeAlgo::LowLatencyGemv);
                assert!(!plan_gemv.use_swizzled_scales);
            }

            // Batched T > 4 selects GroupedGemmTensorCore and keeps swizzled scales.
            let plan_grouped = MoeDispatchPlan::resolve(
                &caps,
                &cache,
                8,
                320,
                4,
                2304,
                1536,
                quant_kind,
                true,
                4,
            );
            assert_eq!(plan_grouped.algo, MoeAlgo::GroupedGemmTensorCore);
            assert!(plan_grouped.use_swizzled_scales);
        }
    }

    #[test]
    fn test_vocab_parallel_spec_sharding() {
        let s0 = VocabParallelSpec::sharded(131075, 4, 0).unwrap();
        let s1 = VocabParallelSpec::sharded(131075, 4, 1).unwrap();
        let s2 = VocabParallelSpec::sharded(131075, 4, 2).unwrap();
        let s3 = VocabParallelSpec::sharded(131075, 4, 3).unwrap();
        assert_eq!(s0.local_vocab_size + s1.local_vocab_size + s2.local_vocab_size + s3.local_vocab_size, 131075);
        assert_eq!(s0.vocab_offset, 0);
        assert_eq!(s1.vocab_offset, s0.local_vocab_size);
        assert_eq!(s2.vocab_offset, s1.vocab_offset + s1.local_vocab_size);
        assert_eq!(s3.vocab_offset, s2.vocab_offset + s2.local_vocab_size);
    }

    #[test]
    fn test_moe_shard_spec_quant_alignment() {
        let ep = EpDispatchPlan::new(320, 4, 1).unwrap();
        let etp_ok = EtpPlan::new(320, 1536, 4, 2, 1, 0).unwrap();
        let spec_ok = MoeShardSpec::from_plans(&ep, &etp_ok).unwrap();
        assert_eq!(spec_ok.local_inter_size, 768);
        spec_ok
            .validate_quant_alignment(LinearQuantKind::Nvfp4 { swizzled: true })
            .unwrap();
        spec_ok
            .validate_quant_alignment(LinearQuantKind::Mxfp8 { swizzled: true })
            .unwrap();

        let etp_bad_mxfp8 = EtpPlan::new(320, 96, 4, 2, 1, 0).unwrap(); // local_inter = 48 (%16==0, %32!=0)
        let spec_bad = MoeShardSpec::from_plans(&ep, &etp_bad_mxfp8).unwrap();
        assert!(spec_bad
            .validate_quant_alignment(LinearQuantKind::Nvfp4 { swizzled: false })
            .is_ok());
        assert!(spec_bad
            .validate_quant_alignment(LinearQuantKind::Mxfp8 { swizzled: false })
            .is_err());

        let etp_bad_nvfp4 = EtpPlan::new(320, 24, 4, 2, 1, 0).unwrap(); // local_inter = 12 (%16!=0)
        let spec_bad2 = MoeShardSpec::from_plans(&ep, &etp_bad_nvfp4).unwrap();
        assert!(spec_bad2
            .validate_quant_alignment(LinearQuantKind::Nvfp4 { swizzled: false })
            .is_err());
    }

    #[test]
    fn test_ep_all_to_all_and_etp_equivalence_against_single_gpu() {
        use super::super::distributed::SimulatedChannelComm;
        use std::sync::Arc;

        // 4 global experts, hidden=4, inter=64; ep_size=2 x etp_size=2 (4 ranks total)
        let e = 4usize;
        let h = 4usize;
        let inter = 64usize;
        let top_k = 2usize;

        // Deterministic expert weights w1[E, inter, H] and w2[E, H, inter]
        let w1: Vec<f32> = (0..(e * inter * h))
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.05)
            .collect();
        let w2: Vec<f32> = (0..(e * h * inter))
            .map(|i| (((i * 13 + 7) % 19) as f32 - 9.0) * 0.04)
            .collect();

        // Single-GPU tokens across 2 DP/EP replicas (rank group 0 has 2 tokens, group 1 has 2 tokens)
        let x_all: Vec<f32> = (0..(4 * h)).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let ids_all = vec![0i32, 3, 2, 1, 3, 0, 1, 2];
        let wts_all = vec![0.7f32, 0.3, 0.4, 0.6, 0.5, 0.5, 0.2, 0.8];

        let run_expert = |eid: usize, tok_x: &[f32], inter_off: usize, inter_len: usize| -> Vec<f32> {
            let mut hid = vec![0.0f32; inter_len];
            for j in 0..inter_len {
                let mut acc = 0.0f32;
                let row = &w1[(eid * inter + inter_off + j) * h..];
                for c in 0..h {
                    acc += tok_x[c] * row[c];
                }
                hid[j] = acc.max(0.0); // ReLU activation for clean test
            }
            let mut out = vec![0.0f32; h];
            for c in 0..h {
                let mut acc = 0.0f32;
                let row = &w2[(eid * h + c) * inter + inter_off..];
                for j in 0..inter_len {
                    acc += hid[j] * row[j];
                }
                out[c] = acc;
            }
            out
        };

        // Single-GPU reference
        let mut ref_out = vec![0.0f32; 4 * h];
        for tok in 0..4 {
            let tx = &x_all[tok * h..(tok + 1) * h];
            for k in 0..top_k {
                let eid = ids_all[tok * top_k + k] as usize;
                let wt = wts_all[tok * top_k + k];
                let y = run_expert(eid, tx, 0, inter);
                for c in 0..h {
                    ref_out[tok * h + c] += wt * y[c];
                }
            }
        }

        // Distributed 2x2 (ep=2, etp=2):
        // Ranks (ep=0,etp=0)=0, (ep=0,etp=1)=1, (ep=1,etp=0)=2, (ep=1,etp=1)=3
        let ep_comms_etp0 = SimulatedChannelComm::new_group(2).unwrap();
        let ep_comms_etp1 = SimulatedChannelComm::new_group(2).unwrap();
        let etp_comms_ep0 = SimulatedChannelComm::new_group(2).unwrap();
        let etp_comms_ep1 = SimulatedChannelComm::new_group(2).unwrap();

        let w1_arc = Arc::new(w1);
        let w2_arc = Arc::new(w2);
        let x_arc = Arc::new(x_all);
        let ids_arc = Arc::new(ids_all);
        let wts_arc = Arc::new(wts_all);

        let mut handles = Vec::new();
        for ep_rank in 0..2 {
            for etp_rank in 0..2 {
                let ep_comm: Arc<dyn CollectiveComm> = if etp_rank == 0 {
                    ep_comms_etp0[ep_rank].clone()
                } else {
                    ep_comms_etp1[ep_rank].clone()
                };
                let etp_comm: Arc<dyn CollectiveComm> = if ep_rank == 0 {
                    etp_comms_ep0[etp_rank].clone()
                } else {
                    etp_comms_ep1[etp_rank].clone()
                };
                let w1_c = w1_arc.clone();
                let w2_c = w2_arc.clone();
                let x_c = x_arc.clone();
                let ids_c = ids_arc.clone();
                let wts_c = wts_arc.clone();
                handles.push(std::thread::spawn(move || {
                    let etp = EtpPlan::new(e, inter, 2, 2, ep_rank, etp_rank).unwrap();
                    let shard = MoeShardSpec::from_etp(&etp);
                    shard
                        .validate_quant_alignment(LinearQuantKind::Mxfp8 { swizzled: true })
                        .unwrap();

                    // Both ETP ranks in an EP group process the same EP-rank batch (tokens 2*ep_rank..2*ep_rank+2)
                    let tok_beg = ep_rank * 2;
                    let local_x = &x_c[tok_beg * h..(tok_beg + 2) * h];
                    let local_ids = &ids_c[tok_beg * top_k..(tok_beg + 2) * top_k];
                    let local_wts = &wts_c[tok_beg * top_k..(tok_beg + 2) * top_k];

                    let (recv_x, meta) = ep_all_to_all_dispatch_f32(
                        local_x,
                        h,
                        local_ids,
                        top_k,
                        &etp.ep,
                        ep_comm.as_ref(),
                    )
                    .unwrap();

                    let n_recv = meta.local_expert_ids.len();
                    let mut local_y = vec![0.0f32; n_recv * h];
                    for (idx, &local_eid) in meta.local_expert_ids.iter().enumerate() {
                        let global_eid = shard.local_expert_start + (local_eid as usize);
                        let tx = &recv_x[idx * h..(idx + 1) * h];
                        let mut acc = vec![0.0f32; shard.local_inter_size];
                        for j in 0..shard.local_inter_size {
                            let row = &w1_c[(global_eid * inter + shard.inter_offset + j) * h..];
                            let mut d = 0.0f32;
                            for c in 0..h {
                                d += tx[c] * row[c];
                            }
                            acc[j] = d.max(0.0);
                        }
                        for c in 0..h {
                            let row = &w2_c[(global_eid * h + c) * inter + shard.inter_offset..];
                            let mut d = 0.0f32;
                            for j in 0..shard.local_inter_size {
                                d += acc[j] * row[j];
                            }
                            local_y[idx * h + c] = d;
                        }
                    }

                    etp_reduce_expert_outputs_f32(&mut local_y, etp_comm.as_ref()).unwrap();
                    let out = ep_all_to_all_combine_f32(
                        &local_y,
                        h,
                        local_wts,
                        2,
                        top_k,
                        &meta,
                        ep_comm.as_ref(),
                    )
                    .unwrap();
                    (ep_rank, out)
                }));
            }
        }

        for hnd in handles {
            let (ep_rank, out) = hnd.join().unwrap();
            let expected = &ref_out[ep_rank * 2 * h..(ep_rank + 1) * 2 * h];
            for (got, exp) in out.iter().zip(expected.iter()) {
                assert!((got - exp).abs() < 1e-4, "got={} exp={}", got, exp);
            }
        }
    }

    #[test]
    fn test_vocab_parallel_all_gather_uneven_shards_multi_token() {
        use super::super::distributed::SimulatedChannelComm;

        let full_vocab = 29usize; // uneven across tp=4: [8, 7, 7, 7]
        let t = 3usize;
        let full_logits: Vec<f32> = (0..(t * full_vocab)).map(|i| i as f32 * 0.25 - 2.0).collect();

        let comms = SimulatedChannelComm::new_group(4).unwrap();
        let handles: Vec<_> = comms
            .into_iter()
            .map(|c| {
                let full_c = full_logits.clone();
                std::thread::spawn(move || {
                    let spec = VocabParallelSpec::sharded(full_vocab, 4, c.rank()).unwrap();
                    let mut local = Vec::with_capacity(t * spec.local_vocab_size);
                    for row in 0..t {
                        let start = row * full_vocab + spec.vocab_offset;
                        local.extend_from_slice(&full_c[start..start + spec.local_vocab_size]);
                    }
                    let gathered =
                        vocab_parallel_all_gather_f32(&local, t, &spec, c.as_ref()).unwrap();
                    assert_eq!(gathered, full_c);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_vocab_parallel_all_gather_enforces_uniform_nccl_shard_len_inkling_200058() {
        use super::super::distributed::{CollectiveComm, ReduceOp, SimulatedChannelComm};

        struct UniformAllGatherAssertComm {
            inner: std::sync::Arc<SimulatedChannelComm>,
            expected_per_rank: usize,
        }

        impl CollectiveComm for UniformAllGatherAssertComm {
            fn world_size(&self) -> usize {
                self.inner.world_size()
            }
            fn rank(&self) -> usize {
                self.inner.rank()
            }
            fn backend_name(&self) -> &'static str {
                "uniform_assert_nccl_sim"
            }
            fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<(), String> {
                self.inner.all_reduce_f32(data, op)
            }
            fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<(), String> {
                assert_eq!(send.len(), self.expected_per_rank);
                assert_eq!(recv.len(), send.len() * self.world_size());
                self.inner.all_gather_f32(send, recv)
            }
            fn reduce_scatter_f32(
                &self,
                send: &[f32],
                recv: &mut [f32],
                op: ReduceOp,
            ) -> Result<(), String> {
                self.inner.reduce_scatter_f32(send, recv, op)
            }
            fn broadcast_bytes(&self, data: &mut [u8], root: usize) -> Result<(), String> {
                self.inner.broadcast_bytes(data, root)
            }
            fn all_to_all_f32(
                &self,
                send: &[f32],
                send_counts: &[usize],
                recv: &mut [f32],
                recv_counts: &[usize],
            ) -> Result<(), String> {
                self.inner
                    .all_to_all_f32(send, send_counts, recv, recv_counts)
            }
            fn send_f32(&self, data: &[f32], dst_rank: usize, tag: u64) -> Result<(), String> {
                self.inner.send_f32(data, dst_rank, tag)
            }
            fn recv_f32(&self, data: &mut [f32], src_rank: usize, tag: u64) -> Result<(), String> {
                self.inner.recv_f32(data, src_rank, tag)
            }
            fn barrier(&self) -> Result<(), String> {
                self.inner.barrier()
            }
        }

        // Inkling-2-Mini unpadded_vocab = 200058 across tp=4 (200058 % 4 == 2) and tp=8 (200058 % 8 == 2)
        for (full_vocab, tp, t) in [(29usize, 4usize, 3usize), (200_058usize, 4usize, 3usize), (200_058usize, 8usize, 2usize)] {
            let expected_per_rank = t * full_vocab.div_ceil(tp);
            let full_logits: Vec<f32> = (0..(t * full_vocab))
                .map(|i| ((i % 97) as f32) * 0.125 - 5.0)
                .collect();
            let comms = SimulatedChannelComm::new_group(tp).unwrap();
            let handles: Vec<_> = comms
                .into_iter()
                .map(|c| {
                    let full_c = full_logits.clone();
                    std::thread::spawn(move || {
                        let spec = VocabParallelSpec::sharded(full_vocab, tp, c.rank()).unwrap();
                        let mut local = Vec::with_capacity(t * spec.local_vocab_size);
                        for row in 0..t {
                            let start = row * full_vocab + spec.vocab_offset;
                            local.extend_from_slice(&full_c[start..start + spec.local_vocab_size]);
                        }
                        let wrapped = UniformAllGatherAssertComm {
                            inner: c,
                            expected_per_rank,
                        };
                        let gathered =
                            vocab_parallel_all_gather_f32(&local, t, &spec, &wrapped).unwrap();
                        assert_eq!(gathered, full_c);
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
        }
    }
}
