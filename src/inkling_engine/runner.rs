//! Pure-Rust GPU DeviceBuffer + Exact Native `Inkling-2-Mini` Zero-vLLM Execution Runner.
//!
//! Owns CUDA device allocations via `libspark_plug_kernels.so` C ABI, loads `Inkling-2-Mini`
//! safetensors directly H2D, and executes the FULL exact `Inkling2LoopModel` architecture:
//!   - Embed + `embed_norm`
//!   - Block Attention Residuals (`attn_res`, `block_size`, `normalize_values=true`)
//!   - 100% Lossless 3-Pass Loop Core (`core_start..core_end` x `num_passes`) with
//!     `prelude_blocks` restart, `bank[2, H]` cross-pass reads, and 4-stream
//!     `Inkling2MessageController` (`attn`, `k`, `v`, `mlp`: `(1 - tanh(f))*dest + tanh(g)*msg`)
//!   - NoPE Relative Attention (`wr_du`, `rel_logits_proj`, `q_l2_clip`, `v_rmsnorm_no_gamma`,
//!     `k_sconv`/`v_sconv`, `gate_attn`, `attn_sink_proj`, configurable SWA on local layers)
//!   - Sigmoid+Bias Top-K MoE (NVFP4 + MXFP8/FP8)
//!   - Continuous batching via `EngineCore` + `InklingBatchExecutor` + CUDA Graphs (`#49-#104`)
//!
//! Runs with ZERO Python, ZERO PyTorch, and ZERO vLLM.

use crate::inkling_engine::attention::AttentionBackend;
#[cfg(feature = "native")]
use crate::inkling_engine::attention::{
    kv_dtype_to_gpu_kind, AttentionDispatchPlan, AttentionKernelCaps, AttnParamsGpu,
    DynamicFlashInfer, RopeConfig, RopeScheme,
};
use crate::inkling_engine::config::{
    DefaultSamplingParams, GenerationConfig, InklingConfig, KvCacheDtype, PrefixHashAlgo,
    SpeculativeCliConfig, TokenizerConfigMeta, VisionConfig,
};
use crate::inkling_engine::quantization::QuantCliMode;
use crate::inkling_engine::safetensors_loader::LoadFormat;
use crate::inkling_engine::vision::{
    new_shared_mm_encoder_cache, MmItemSpec, MmProcessorKwargs, SharedMmEncoderCache,
};
#[cfg(feature = "native")]
use crate::inkling_engine::vision::{
    MmCacheKey, MmEncodedArtifact, VisionScratch, VisionTower, VisionTowerWeights,
};
#[cfg(feature = "native")]
use crate::inkling_engine::config::MtpConfig;
use crate::inkling_engine::detokenizer::{
    DetokenizerConfig, FastIncrementalDetokenizer, StopReason, StopStringMatcher, TokenDecoder,
};
use crate::inkling_engine::guided::GuidedDecodingConfig;
use crate::inkling_engine::sampler::ExtendedSamplingParams;
use crate::kv_locality::KvLocalityIndex;
#[cfg(feature = "native")]
use crate::inkling_engine::engine_core::ChoiceSink;
use crate::inkling_engine::engine_core::EngineCoreSubmission;
use crate::queue::{Priority, PriorityQueue, SchedulerPolicy};
use crate::inkling_engine::paged_kv::{
    compute_unified_pages_from_vram, KVCacheConfig, KvGroupKind, PhysicalPageId, NULL_BLOCK_ID,
};
use crate::inkling_engine::{EngineError, ProfileSessionStatus};
use crate::tool_parser::{
    ParsedToolCall, ReasoningParserRegistry, ReasoningStreamEvent, StreamingReasoningExtractor,
    StreamingToolCallExtractor, ToolLoopGuardConfig, ToolParseOptions, ToolParserRegistry,
    ToolStreamEvent,
};
use crate::inkling_engine::config::LoRAConfig;
use crate::inkling_engine::distributed::{
    CollectiveRpcDispatcher, DistributedBackend, ElasticEpCoordinator, ParallelismTopology,
    SleepLevel, SleepReport, WakeReport,
};
#[cfg(feature = "native")]
use crate::inkling_engine::distributed::{
    query_cuda_device_count, validate_native_device, CollectiveComm, CollectiveRpcResult,
    CpRingPlan, CuMemAllocator, EpDispatchPlan, EtpPlan, MultiStreamCoordinator, NcclComm,
    PpStagePlan, SimulatedChannelComm, SingleRankComm, TpShardingPlan, WorkerExecutionPool,
};
#[cfg(feature = "native")]
use crate::inkling_engine::ffi::PunicaBatchDescGpu;
use crate::inkling_engine::lora::{LoRAMetricsSnapshot, SharedLoRAManager};
#[cfg(feature = "native")]
use crate::inkling_engine::lora::{
    weight_dtype_to_gpu_code, LoRAAdapterData, LoRAManager, LoRAModuleKey, LoRAProjection,
    PunicaBatchPlan,
};
use serde::{Deserialize, Serialize};
#[cfg(feature = "native")]
use std::collections::BTreeMap;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::atomic::AtomicBool;
#[cfg(feature = "native")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[cfg(feature = "native")]
use crate::inkling_engine::autotuner::{AutotuneKey, AutotunerCache, KernelSchedule, OpKind};
#[cfg(feature = "native")]
use crate::inkling_engine::dspark::{DSpark7Drafter, SpecMethod};
#[cfg(feature = "native")]
use crate::inkling_engine::engine_core::{
    BatchExecError, BatchExecutor, EngineCore, EngineCoreConfig, EngineCoreHandle,
};
#[cfg(feature = "native")]
use crate::inkling_engine::ffi::{
    DFlash2Bridge,
    SparkFastExt,
    BlockTableDeltaGpu, GpuArchInfo, KernelLibrary, PinnedHostBuf, SampleParamsGpu,
    SpecVerifySeqGpu,
};
#[cfg(feature = "native")]
use crate::inkling_engine::kv_connector::{build_kv_connector, L2RamOffloadStore, SwapBlockRecord};
#[cfg(feature = "native")]
use crate::inkling_engine::moe::{
    build_moe_grouped_params, max_padded_tokens, moe_align_workspace_i32s, GemmEpilogue,
    LinearQuantKind, MoeAlgo,
    MoeDispatchPlan, MoeKernelCaps, ParallelLMHead, QuantizedLinearWeight, RouterConfig,
    RouterNormKind, VocabParallelSpec, MOE_QUANT_KIND_BF16, MOE_QUANT_KIND_FP8_BLOCK128,
    MOE_QUANT_KIND_FP8_SCALED_MM, MOE_QUANT_KIND_MXFP8, MOE_QUANT_KIND_NVFP4,
};
#[cfg(feature = "native")]
use crate::inkling_engine::paged_kv::{CowCopyOp, KvScaleGranularity, KvScaleManager, KvScaleMode};
#[cfg(feature = "native")]
use crate::inkling_engine::quantization::{
    swizzle_mxfp8_scales, swizzle_nvfp4_scales, swizzled_scale_len, QuantMethod,
    QuantizationConfig, ScaleGranularity, SwizzleFormat,
};
#[cfg(feature = "native")]
use crate::inkling_engine::safetensors_loader::{
    preflight_inkling_model_dir, resolve_model_dir, AsyncUploadTask, AsyncWeightUploader,
    UnifiedWeightReader, WeightDtype,
};
#[cfg(feature = "native")]
use crate::inkling_engine::sampler::{
    LogitsBatchEntry, StepLogitMod, TokenLogprobResult, TopLogprobEntry,
};
#[cfg(feature = "native")]
use crate::inkling_engine::scheduler::{
    BatchStepOutput, BlockTableDelta, ConvStateOp, ScheduledBatch, SeqStepOutput, SwapTransferOp,
};
#[cfg(feature = "native")]
use std::sync::Mutex;
#[cfg(feature = "native")]
use std::time::Instant;

/// Sampling parameters for native GPU token selection (temperature=0.0 => greedy argmax).
/// Frozen for backward compatibility with `server.rs`.
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: 42,
        }
    }
}

/// Streaming event emitted token-by-token by `InklingNativeEngine::generate_streaming`.
/// Frozen for backward compatibility with `server.rs`.
#[derive(Debug, Clone)]
pub enum NativeStreamEvent {
    Reasoning(String),
    Token(String),
    ToolCall {
        name: String,
        arguments: String,
    },
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tps: f64,
    },
    Error(String),
}

/// OpenAI/vLLM finish reason for Wave 1+ callers (#199, #24).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    #[serde(rename = "stop")]
    Stop,
    #[serde(rename = "length")]
    Length,
    #[serde(rename = "tool_calls")]
    ToolCalls,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }
}

/// Prompt input variant supporting text, raw token IDs, or multimodal inputs (#42, #208, #244).
#[derive(Debug, Clone)]
pub enum EngineInput {
    Prompt(String),
    TokenIds(Vec<u32>),
    Multimodal {
        prompt: Option<String>,
        token_ids: Vec<u32>,
        mm_inputs: Vec<Arc<MmItemSpec>>,
    },
}

/// Engine load configuration options (#29, #205, #238, #249, #250).
#[derive(Debug, Clone)]
pub struct InklingEngineOptions {
    pub max_kv_blocks: usize,
    pub num_passes_override: Option<usize>,
    pub prefill_passes_override: Option<usize>,
    pub enable_dspark: bool,
    pub loopcd_omega_max: f32,
    pub revision: Option<String>,
    pub hf_token: Option<String>,
    pub generation_config: String,
    pub override_generation_config: Option<String>,
    pub tool_call_parser: Option<String>,
    pub reasoning_parser: Option<String>,
    pub enable_auto_tool_choice: bool,
    pub tool_loop_guard: ToolLoopGuardConfig,
    pub spaces_between_special_tokens: bool,
    pub clean_up_tokenization_spaces: Option<bool>,
    pub quantization: QuantCliMode,
    pub load_format: LoadFormat,
    pub mm_processor_kwargs: Option<MmProcessorKwargs>,
}

impl Default for InklingEngineOptions {
    fn default() -> Self {
        Self {
            max_kv_blocks: 1024,
            num_passes_override: None,
            prefill_passes_override: None,
            enable_dspark: false,
            loopcd_omega_max: 0.0,
            revision: None,
            hf_token: None,
            generation_config: "auto".to_string(),
            override_generation_config: None,
            tool_call_parser: None,
            reasoning_parser: None,
            enable_auto_tool_choice: true,
            tool_loop_guard: ToolLoopGuardConfig::inkling_default(),
            spaces_between_special_tokens: true,
            clean_up_tokenization_spaces: None,
            quantization: QuantCliMode::Auto,
            load_format: LoadFormat::Auto,
            mm_processor_kwargs: None,
        }
    }
}

/// Static model metadata exposed for `/v1/models` and validation (#4, #252).
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelMetadata {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub max_position_embeddings: usize,
    pub effective_max_model_len: usize,
    pub kv_block_tokens: usize,
    pub max_kv_blocks: usize,
    pub eos_token_ids: Vec<i32>,
    pub num_hidden_layers: usize,
    pub effective_layers: usize,
    pub num_passes: usize,
    pub dspark_enabled: bool,
}

/// Live engine queue & KV/APC load metrics for `/load` and Prometheus (#14, #258, #259, #261, #262, #264).
#[derive(Debug, Clone, Serialize, Default, PartialEq)]
pub struct EngineLoadMetrics {
    pub active_requests: usize,
    pub queued_requests: usize,
    pub max_concurrent_slots: usize,
    pub kv_blocks_used: usize,
    pub kv_blocks_total: usize,
    pub kv_cache_usage_ratio: f64,
    pub apc_cache_queries: u64,
    pub apc_cache_hits: u64,
    pub apc_cache_misses: u64,
    pub apc_evictions: u64,
    pub apc_slots_active: usize,
    pub preemptions_total: u64,
    pub spec_draft_tokens_total: u64,
    pub spec_accepted_tokens_total: u64,
    pub spec_accepted_per_pos: Vec<u64>,
    pub iteration_tokens_last: usize,
}

/// Per-request timing & speculative decoding summary emitted upon completion (#257, #262, #264).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct EngineTimingSummary {
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub inference_ms: f64,
    pub spec_draft_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub spec_accepted_per_pos: Vec<u64>,
    pub iteration_tokens: usize,
}

/// Decoded single top-logprob candidate (`#188`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedTopLogprob {
    pub token_id: u32,
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

/// Decoded chosen token logprob + optional top-k alternatives (`#188`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedTokenLogprob {
    pub token_id: u32,
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<DecodedTopLogprob>,
}

/// Decoded prompt token logprob entry (`#188`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecodedPromptLogprobEntry {
    pub token_id: u32,
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<DecodedTopLogprob>,
}

/// Per-request Wave 1–4 sampling, stop, detokenizer, guided, speculative, and parser controls.
#[derive(Debug, Clone)]
pub struct EngineSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub typical_p: f32,
    pub top_a: f32,
    pub epsilon_cutoff: f32,
    pub eta_cutoff: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub max_tokens: usize,
    pub min_tokens: usize,
    pub max_thinking_tokens: Option<usize>,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub include_stop_str_in_output: bool,
    pub skip_special_tokens: bool,
    pub spaces_between_special_tokens: Option<bool>,
    pub clean_up_tokenization_spaces: Option<bool>,
    pub add_special_tokens: bool,
    pub truncate_prompt_tokens: Option<isize>,
    pub return_token_ids: bool,
    pub parallel_tool_calls: bool,
    pub has_tools: bool,
    pub enable_tool_parsing: bool,
    pub tool_call_parser: Option<String>,
    pub reasoning_parser: Option<String>,
    pub tool_loop_guard: Option<ToolLoopGuardConfig>,
    pub logit_bias: HashMap<u32, f32>,
    pub bad_words: Vec<String>,
    pub bad_words_ids: Vec<Vec<u32>>,
    pub allowed_token_ids: Option<Vec<u32>>,
    pub logprobs: Option<u32>,
    pub top_logprobs: Option<u32>,
    pub prompt_logprobs: Option<u32>,
    pub guided: Option<GuidedDecodingConfig>,
    pub num_speculative_tokens: Option<usize>,
    pub prompt_lookup_min: Option<usize>,
    pub prompt_lookup_max: Option<usize>,
}

impl Default for EngineSamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.0,
            typical_p: 1.0,
            top_a: 0.0,
            epsilon_cutoff: 0.0,
            eta_cutoff: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: 42,
            max_tokens: 8192,
            min_tokens: 0,
            max_thinking_tokens: None,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            ignore_eos: false,
            include_stop_str_in_output: false,
            skip_special_tokens: true,
            spaces_between_special_tokens: None,
            clean_up_tokenization_spaces: None,
            add_special_tokens: true,
            truncate_prompt_tokens: None,
            return_token_ids: false,
            parallel_tool_calls: true,
            has_tools: false,
            enable_tool_parsing: true,
            tool_call_parser: None,
            reasoning_parser: None,
            tool_loop_guard: None,
            logit_bias: HashMap::new(),
            bad_words: Vec::new(),
            bad_words_ids: Vec::new(),
            allowed_token_ids: None,
            logprobs: None,
            top_logprobs: None,
            prompt_logprobs: None,
            guided: None,
            num_speculative_tokens: None,
            prompt_lookup_min: None,
            prompt_lookup_max: None,
        }
    }
}

impl EngineSamplingParams {
    pub fn to_extended_params(
        &self,
        unpadded_vocab_size: usize,
        vocab_stride: usize,
    ) -> ExtendedSamplingParams {
        ExtendedSamplingParams {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            typical_p: self.typical_p,
            top_a: self.top_a,
            epsilon_cutoff: self.epsilon_cutoff,
            eta_cutoff: self.eta_cutoff,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
            min_tokens: self.min_tokens,
            max_thinking_tokens: self.max_thinking_tokens,
            logit_bias: self.logit_bias.clone(),
            bad_words_ids: self.bad_words_ids.clone(),
            allowed_token_ids: self.allowed_token_ids.clone(),
            logprobs: self.logprobs,
            top_logprobs: self.top_logprobs,
            prompt_logprobs: self.prompt_logprobs,
            unpadded_vocab_size,
            vocab_stride,
        }
    }
}

/// Full engine request envelope for M1.3 HTTP/API handlers.
#[derive(Debug, Clone)]
pub struct EngineRequest {
    pub input: EngineInput,
    pub sampling: EngineSamplingParams,
    pub start_in_text: Option<bool>,
    pub start_in_thinking: Option<bool>,
    pub cancel: Option<Arc<AtomicBool>>,
}

/// Rich streaming event emitted by `generate_request_streaming` (#24, #26, #42, #46, #188, #199).
#[derive(Debug, Clone)]
pub enum EngineStreamEvent {
    Reasoning(String),
    Token(String),
    TokenLogprob(DecodedTokenLogprob),
    PromptLogprobs(Vec<Option<DecodedPromptLogprobEntry>>),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        arguments_delta: String,
    },
    ToolCallEnd {
        index: usize,
    },
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        cumulative_logprob: f64,
        ttft_ms: f64,
        decode_tps: f64,
        finish_reason: FinishReason,
        stop_reason: Option<StopReason>,
        prompt_token_ids: Option<Vec<u32>>,
        output_token_ids: Option<Vec<u32>>,
    },
    Error(EngineError),
}

/// Non-streaming aggregated result from `generate_request`.
#[derive(Debug, Clone)]
pub struct EngineGenerateResult {
    pub text: String,
    pub reasoning: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub cumulative_logprob: f64,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub finish_reason: FinishReason,
    pub stop_reason: Option<StopReason>,
    pub prompt_token_ids: Option<Vec<u32>>,
    pub output_token_ids: Option<Vec<u32>>,
    pub logprobs: Vec<DecodedTokenLogprob>,
    pub prompt_logprobs: Option<Vec<Option<DecodedPromptLogprobEntry>>>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub inference_ms: f64,
    pub spec_draft_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub spec_accepted_per_pos: Vec<u64>,
    pub iteration_tokens: usize,
}

// ============================================================================
// Pure-Rust Reference Helpers (Token Controls, BF16 Logits Masking)
// ============================================================================

/// Encode prompt text while honoring `tokenizer_config.json` `add_bos_token` (`FA04 L360`).
/// Only prepends `bos_token` when `add_special_tokens && add_bos_token == Some(true)`.
#[cfg(feature = "native")]
pub(crate) fn encode_with_optional_bos(
    tokenizer: &tokenizers::Tokenizer,
    tokenizer_meta: Option<&TokenizerConfigMeta>,
    text: &str,
    add_special_tokens: bool,
) -> Result<Vec<u32>, EngineError> {
    let mut ids = tokenizer
        .encode(text, add_special_tokens)
        .map(|enc| enc.get_ids().to_vec())
        .map_err(|e| EngineError::invalid_request(format!("invalid prompt encoding: {}", e)))?;
    if add_special_tokens {
        if let Some(meta) = tokenizer_meta {
            if meta.add_bos_token == Some(true) {
                if let Some(bos_str) = meta.bos_token_str() {
                    if let Some(bos_id) = tokenizer.token_to_id(bos_str) {
                        if ids.first().copied() != Some(bos_id) {
                            ids.insert(0, bos_id);
                        }
                    }
                }
            }
        }
    }
    Ok(ids)
}

pub(crate) fn apply_truncate_prompt_tokens(
    mut ids: Vec<u32>,
    truncate: Option<isize>,
    max_prompt_len: usize,
) -> Result<Vec<u32>, EngineError> {
    if let Some(limit) = truncate {
        if limit == 0 || limit < -1 {
            return Err(EngineError::invalid_request(format!(
                "invalid truncate_prompt_tokens={}: must be >= 1 or -1",
                limit
            ))
            .with_param("truncate_prompt_tokens"));
        }
        let keep = if limit == -1 {
            max_prompt_len
        } else {
            (limit as usize).min(max_prompt_len)
        };
        if ids.len() > keep {
            let drop_n = ids.len() - keep;
            ids.drain(..drop_n);
        }
    } else if ids.len() > max_prompt_len {
        return Err(EngineError::prompt_too_long(
            ids.len(),
            max_prompt_len,
            format!(
                "prompt length {} exceeds max_model_len {}",
                ids.len(),
                max_prompt_len
            ),
        ));
    }
    Ok(ids)
}

pub(crate) fn validate_prompt_ids(
    ids: &[u32],
    vocab_size: usize,
    max_prompt_len: usize,
) -> Result<(), EngineError> {
    if ids.is_empty() {
        return Err(EngineError::invalid_request("empty prompt"));
    }
    for &id in ids {
        if (id as usize) >= vocab_size {
            return Err(EngineError::invalid_request(format!(
                "invalid token_id {} >= vocab_size {}",
                id, vocab_size
            ))
            .with_param("prompt_token_ids"));
        }
    }
    if ids.len() > max_prompt_len {
        return Err(EngineError::prompt_too_long(
            ids.len(),
            max_prompt_len,
            format!(
                "prompt length {} exceeds max_model_len {}",
                ids.len(),
                max_prompt_len
            ),
        ));
    }
    Ok(())
}

/// BF16 encoding of `-1.077e35` (strictly `< -1e30f` sentinel in CUDA argmax/top_p kernels).
#[cfg(test)]
pub(crate) const BF16_MASK_NEG_INF: u16 = 0xF9A6;

#[cfg(test)]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[cfg(test)]
pub(crate) fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(test)]
pub(crate) fn apply_min_tokens_mask_f32(logits: &mut [f32], banned_ids: &[i32]) {
    for &id in banned_ids {
        if id >= 0 {
            if let Some(slot) = logits.get_mut(id as usize) {
                *slot = -1e35f32;
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn apply_min_tokens_mask_bf16(logits_bf16: &mut [u16], banned_ids: &[i32]) {
    for &id in banned_ids {
        if id >= 0 {
            if let Some(slot) = logits_bf16.get_mut(id as usize) {
                *slot = BF16_MASK_NEG_INF;
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn apply_forced_token_bias_f32(logits: &mut [f32], forced_tok: i32) {
    if forced_tok >= 0 && (forced_tok as usize) < logits.len() {
        for slot in logits.iter_mut() {
            *slot = f32::NEG_INFINITY;
        }
        logits[forced_tok as usize] = 1e4f32;
    }
}

// ============================================================================
// Inkling Token Emitter (Mode A Inkling + Mode B Pluggable + Raw) (#24-#29, #196-#206)
// ============================================================================

#[cfg_attr(not(feature = "native"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InklingSection {
    Header,
    Thinking,
    Text,
    ToolCallJson,
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct InklingSpecialTokens {
    pub message_model: u32,
    pub content_text: u32,
    pub content_thinking: u32,
    pub end_message: u32,
    pub content_model_end_sampling: u32,
    pub content_xml: u32,
    pub content_invoke_tool_json: u32,
    pub content_invoke_tool_text: u32,
    pub control_range_start: u32,
    pub control_range_end: u32,
}

/// Detect whether an unterminated Inkling prompt tail is open in `<|content_text|>` or `<|content_thinking|>`.
/// Takes the slice after the last `<|end_message|>`, strips ONLY leading `<|content_model_end_sampling|>` tokens,
/// and requires the unterminated message to START with `<|message_model|>` (scanning after it for the earliest section
/// marker) or directly with `<|content_text|>` / `<|content_thinking|>`.
/// Immune to literal `<|message_model|>` inside user prompts and literal `<|content_model_end_sampling|>`/`<|content_text|>`
/// inside assistant reasoning/text continuations.
pub(crate) fn detect_inkling_start_sections_text(text: &str) -> (bool, bool) {
    let mut tail = text
        .rsplit_once("<|end_message|>")
        .map(|(_, t)| t)
        .unwrap_or(text);
    loop {
        let trimmed = tail.trim_start();
        if let Some(rest) = trimmed.strip_prefix("<|content_model_end_sampling|>") {
            tail = rest;
        } else {
            tail = trimmed;
            break;
        }
    }
    if tail.starts_with("<|content_text|>") {
        return (true, false);
    }
    if tail.starts_with("<|content_thinking|>") {
        return (false, true);
    }
    let Some(after_model) = tail.strip_prefix("<|message_model|>") else {
        return (false, false);
    };
    let candidates: [(Option<usize>, u8); 4] = [
        (after_model.find("<|content_text|>"), 1),
        (after_model.find("<|content_thinking|>"), 2),
        (after_model.find("<|content_invoke_tool_json|>"), 3),
        (after_model.find("<|content_invoke_tool_text|>"), 3),
    ];
    match candidates
        .into_iter()
        .filter_map(|(pos, kind)| pos.map(|p| (p, kind)))
        .min_by_key(|(p, _)| *p)
    {
        Some((_, 1)) => (true, false),
        Some((_, 2)) => (false, true),
        _ => (false, false),
    }
}

pub(crate) fn detect_inkling_start_sections_ids(ids: &[u32], st: &InklingSpecialTokens) -> (bool, bool) {
    let mut tail = match ids.iter().rposition(|&t| t == st.end_message) {
        Some(pos) => &ids[pos + 1..],
        None => ids,
    };
    while tail.first().copied() == Some(st.content_model_end_sampling) {
        tail = &tail[1..];
    }
    match tail.first().copied() {
        Some(t) if t == st.content_text => (true, false),
        Some(t) if t == st.content_thinking => (false, true),
        Some(t) if t == st.message_model => {
            for &tok in &tail[1..] {
                if tok == st.content_text {
                    return (true, false);
                }
                if tok == st.content_thinking {
                    return (false, true);
                }
                if tok == st.content_invoke_tool_json || tok == st.content_invoke_tool_text {
                    return (false, false);
                }
            }
            (false, false)
        }
        _ => (false, false),
    }
}

impl Default for InklingSpecialTokens {
    fn default() -> Self {
        Self {
            message_model: 200001,
            content_text: 200004,
            content_thinking: 200008,
            end_message: 200010,
            content_model_end_sampling: 200006,
            content_xml: 200024,
            content_invoke_tool_json: 200049,
            content_invoke_tool_text: 200057,
            control_range_start: 199998,
            control_range_end: 200057,
        }
    }
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
#[derive(Debug, Clone)]
pub(crate) struct EmitterConfig {
    pub start_in_text: bool,
    pub start_in_thinking: bool,
    pub skip_special_tokens: bool,
    pub spaces_between_special_tokens: bool,
    pub clean_up_tokenization_spaces: bool,
    pub stop_strings: Vec<String>,
    pub include_stop_str_in_output: bool,
    pub parallel_tool_calls: bool,
    pub enable_tool_parsing: bool,
    pub tool_call_parser: String,
    pub reasoning_parser: String,
    pub tool_loop_guard: ToolLoopGuardConfig,
    pub special_tokens: InklingSpecialTokens,
}

impl Default for EmitterConfig {
    fn default() -> Self {
        Self {
            start_in_text: false,
            start_in_thinking: false,
            skip_special_tokens: true,
            spaces_between_special_tokens: true,
            clean_up_tokenization_spaces: false,
            stop_strings: Vec::new(),
            include_stop_str_in_output: false,
            parallel_tool_calls: true,
            enable_tool_parsing: true,
            tool_call_parser: "inkling".to_string(),
            reasoning_parser: "inkling".to_string(),
            tool_loop_guard: ToolLoopGuardConfig::default(),
            special_tokens: InklingSpecialTokens::default(),
        }
    }
}

/// Synchronous stream sink supporting both M1.3 `EngineStreamEvent` and legacy `NativeStreamEvent`.
#[cfg_attr(not(feature = "native"), allow(dead_code))]
pub(crate) struct LegacyBridgeSink {
    pub tx: tokio::sync::mpsc::UnboundedSender<NativeStreamEvent>,
    pub active_tools: HashMap<usize, (String, String)>,
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
impl LegacyBridgeSink {
    fn new(tx: tokio::sync::mpsc::UnboundedSender<NativeStreamEvent>) -> Self {
        Self {
            tx,
            active_tools: HashMap::new(),
        }
    }
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
pub(crate) enum StreamSink {
    Engine(tokio::sync::mpsc::UnboundedSender<EngineStreamEvent>),
    Legacy(LegacyBridgeSink),
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
impl StreamSink {
    pub(crate) fn is_closed(&self) -> bool {
        match self {
            Self::Engine(tx) => tx.is_closed(),
            Self::Legacy(b) => b.tx.is_closed(),
        }
    }

    pub(crate) fn send_event(&mut self, ev: EngineStreamEvent) -> bool {
        match self {
            Self::Engine(tx) => tx.send(ev).is_ok(),
            Self::Legacy(b) => match ev {
                EngineStreamEvent::Reasoning(s) => b.tx.send(NativeStreamEvent::Reasoning(s)).is_ok(),
                EngineStreamEvent::Token(s) => b.tx.send(NativeStreamEvent::Token(s)).is_ok(),
                EngineStreamEvent::TokenLogprob(_) | EngineStreamEvent::PromptLogprobs(_) => true,
                EngineStreamEvent::ToolCallStart { index, name, .. } => {
                    b.active_tools.insert(index, (name, String::new()));
                    true
                }
                EngineStreamEvent::ToolCallArgsDelta {
                    index,
                    arguments_delta,
                } => {
                    if let Some(entry) = b.active_tools.get_mut(&index) {
                        entry.1.push_str(&arguments_delta);
                    }
                    true
                }
                EngineStreamEvent::ToolCallEnd { index } => {
                    if let Some((name, arguments)) = b.active_tools.remove(&index) {
                        b.tx.send(NativeStreamEvent::ToolCall { name, arguments })
                            .is_ok()
                    } else {
                        true
                    }
                }
                EngineStreamEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    ttft_ms,
                    decode_tps,
                    ..
                } => {
                    let mut indices: Vec<usize> = b.active_tools.keys().copied().collect();
                    indices.sort_unstable();
                    for idx in indices {
                        if let Some((name, arguments)) = b.active_tools.remove(&idx) {
                            let _ = b.tx.send(NativeStreamEvent::ToolCall { name, arguments });
                        }
                    }
                    b.tx.send(NativeStreamEvent::Done {
                        prompt_tokens,
                        completion_tokens,
                        ttft_ms,
                        decode_tps,
                    })
                    .is_ok()
                }
                EngineStreamEvent::Error(e) => {
                    b.tx.send(NativeStreamEvent::Error(e.to_string())).is_ok()
                }
            },
        }
    }

    pub(crate) fn send_done(
        &mut self,
        prompt_tokens: usize,
        engine_completion_tokens: usize,
        legacy_completion_tokens: usize,
        cached_tokens: usize,
        cumulative_logprob: f64,
        ttft_ms: f64,
        decode_tps: f64,
        finish_reason: FinishReason,
        stop_reason: Option<StopReason>,
        prompt_token_ids: Option<Vec<u32>>,
        output_token_ids: Option<Vec<u32>>,
    ) {
        let count = match self {
            Self::Engine(_) => engine_completion_tokens,
            Self::Legacy(_) => legacy_completion_tokens,
        };
        let _ = self.send_event(EngineStreamEvent::Done {
            prompt_tokens,
            completion_tokens: count,
            cached_tokens,
            cumulative_logprob,
            ttft_ms,
            decode_tps,
            finish_reason,
            stop_reason,
            prompt_token_ids,
            output_token_ids,
        });
    }
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
fn is_parser_control_token(tok_str: &str) -> bool {
    matches!(
        tok_str,
        "<tool_call>"
            | "</tool_call>"
            | "<tool_calls>"
            | "</tool_calls>"
            | "<seed:tool_call>"
            | "</seed:tool_call>"
            | "<minimax:tool_call>"
            | "</minimax:tool_call>"
            | "<function>"
            | "</function>"
            | "<parameter>"
            | "</parameter>"
            | "<function_call>"
            | "</function_call>"
            | "<arg_key>"
            | "</arg_key>"
            | "<arg_value>"
            | "</arg_value>"
            | "<invoke>"
            | "</invoke>"
            | "<think>"
            | "</think>"
            | "<seed:think>"
            | "</seed:think>"
            | "<thought>"
            | "</thought>"
            | "[THINK]"
            | "[/THINK]"
            | "[TOOL_CALLS]"
            | "[ARGS]"
            | "[/ARGS]"
            | "<|python_tag|>"
            | "<|eom_id|>"
            | "<|eot_id|>"
            | "<|channel|>"
            | "<|message|>"
            | "<|end|>"
            | "<|tool_call|>"
            | "<|tool_call_end|>"
            | "<|tool_call_begin|>"
            | "<|tool_calls_begin|>"
            | "<|tool_calls_end|>"
            | "<|tool_calls_section_begin|>"
            | "<|tool_calls_section_end|>"
            | "<|tool_call_argument_begin|>"
            | "<|tool_args_begin|>"
            | "<|tool_args_end|>"
            | "<|tool▁calls▁begin|>"
            | "<|tool▁calls▁end|>"
            | "<|tool▁call▁begin|>"
            | "<|tool▁call▁end|>"
            | "<|tool▁sep|>"
            | "<|tool▁args▁begin|>"
            | "<|tool▁args▁end|>"
            | "<｜tool▁calls▁begin｜>"
            | "<｜tool▁calls▁end｜>"
            | "<｜tool▁call▁begin｜>"
            | "<｜tool▁call▁end｜>"
            | "<｜tool▁sep｜>"
            | "<｜tool▁args▁begin｜>"
            | "<｜tool▁args▁end｜>"
            | "<｜tool_calls_begin｜>"
            | "<｜tool_calls_end｜>"
            | "<｜tool_call_begin｜>"
            | "<｜tool_call_end｜>"
            | "<｜tool_sep｜>"
            | "<｜tool_args_begin｜>"
            | "<｜tool_args_end｜>"
            | "<|action_start|>"
            | "<|action_end|>"
            | "<|plugin|>"
            | "<|interpreter|>"
            | "<|call|>"
            | "<|/call|>"
            | "<|tool_sep|>"
            | "<|message_model|>"
            | "<|end_message|>"
            | "<|content_text|>"
            | "<|content_thinking|>"
            | "<|content_invoke_tool_json|>"
            | "<|content_xml|>"
            | "<|content_invoke_tool_text|>"
            | "<|content_model_end_sampling|>"
    ) || tok_str.starts_with("<tool_")
        || tok_str.starts_with("</tool_")
        || tok_str.starts_with("<|tool_")
        || tok_str.starts_with("<|tool▁")
        || tok_str.starts_with("<｜tool")
        || tok_str.starts_with("<|channel|>")
        || tok_str.starts_with("<function=")
        || tok_str.starts_with("<parameter=")
        || tok_str.starts_with("<parameter ")
        || tok_str.starts_with("<invoke ")
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
fn mode_b_reasoning_tags(parser_name: &str) -> (&'static str, &'static str, bool) {
    match parser_name.trim().to_ascii_lowercase().as_str() {
        "deepseek_r1" | "deepseek" | "r1" | "glm4" | "glm45" | "chatglm" => {
            ("<think>", "</think>", true)
        }
        "qwen3" | "qwen3_thinking" | "hermes" | "step" | "step3" | "hunyuan" => {
            ("<think>", "</think>", false)
        }
        "mistral" => ("[THINK]", "[/THINK]", false),
        "granite" => ("<thought>", "</thought>", false),
        "seed_oss" => ("<seed:think>", "</seed:think>", false),
        "gpt_oss" | "harmony" => ("<|channel|>analysis<|message|>", "<|end|>", false),
        "inkling" | "inkling2" => ("<|content_thinking|>", "<|end_message|>", false),
        _ => ("", "", false),
    }
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
enum EmitterMode<D: TokenDecoder + Clone> {
    Raw {
        detok: FastIncrementalDetokenizer<D>,
    },
    InklingNative {
        section: InklingSection,
        detok: FastIncrementalDetokenizer<D>,
        header_ids: Vec<u32>,
        tool_extractor: Option<Box<dyn StreamingToolCallExtractor>>,
    },
    Plugin {
        detok: FastIncrementalDetokenizer<D>,
        reasoning_extractor: Box<dyn StreamingReasoningExtractor>,
        tool_extractor: Option<Box<dyn StreamingToolCallExtractor>>,
        stop_matcher: StopStringMatcher,
        in_thinking: bool,
        open_tag: &'static str,
        close_tag: &'static str,
        tag_tail: String,
        implicit_reasoning_open: bool,
        implicit_buf: String,
        implicit_emitted: bool,
        reasoning_done: bool,
    },
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
pub(crate) struct InklingTokenEmitter<D: TokenDecoder + Clone> {
    decoder: D,
    cfg: EmitterConfig,
    mode: EmitterMode<D>,
    tool_calls_emitted: usize,
    stopped_by_string: Option<String>,
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
impl<D: TokenDecoder + Clone> InklingTokenEmitter<D> {
    pub(crate) fn new(decoder: D, cfg: EmitterConfig) -> Result<Self, EngineError> {
        let is_raw =
            !cfg.enable_tool_parsing && cfg.reasoning_parser.eq_ignore_ascii_case("none");
        let is_inkling_native = !is_raw
            && cfg.tool_call_parser.eq_ignore_ascii_case("inkling")
            && cfg.reasoning_parser.eq_ignore_ascii_case("inkling");

        let make_tool_ext = || -> Result<Option<Box<dyn StreamingToolCallExtractor>>, EngineError> {
            if !cfg.enable_tool_parsing {
                return Ok(None);
            }
            let parser = ToolParserRegistry::get(&cfg.tool_call_parser).map_err(|e| {
                EngineError::invalid_request(format!("invalid tool_call_parser: {}", e))
                    .with_param("tool_call_parser")
            })?;
            Ok(Some(parser.new_streaming(ToolParseOptions {
                parallel_tool_calls: cfg.parallel_tool_calls,
                loop_guard: cfg.tool_loop_guard,
            })))
        };

        let mode = if is_raw {
            let detok = FastIncrementalDetokenizer::new(
                decoder.clone(),
                DetokenizerConfig {
                    skip_special_tokens: cfg.skip_special_tokens,
                    spaces_between_special_tokens: cfg.spaces_between_special_tokens,
                    clean_up_tokenization_spaces: cfg.clean_up_tokenization_spaces,
                    stop_strings: cfg.stop_strings.clone(),
                    include_stop_str_in_output: cfg.include_stop_str_in_output,
                },
            );
            EmitterMode::Raw { detok }
        } else if is_inkling_native {
            let detok = FastIncrementalDetokenizer::new(
                decoder.clone(),
                DetokenizerConfig {
                    skip_special_tokens: cfg.skip_special_tokens,
                    spaces_between_special_tokens: cfg.spaces_between_special_tokens,
                    clean_up_tokenization_spaces: cfg.clean_up_tokenization_spaces,
                    stop_strings: cfg.stop_strings.clone(),
                    include_stop_str_in_output: cfg.include_stop_str_in_output,
                },
            );
            EmitterMode::InklingNative {
                section: if cfg.start_in_text {
                    InklingSection::Text
                } else if cfg.start_in_thinking {
                    InklingSection::Thinking
                } else {
                    InklingSection::Header
                },
                detok,
                header_ids: Vec::with_capacity(16),
                tool_extractor: make_tool_ext()?,
            }
        } else {
            let r_parser = ReasoningParserRegistry::get(&cfg.reasoning_parser).map_err(|e| {
                EngineError::invalid_request(format!("invalid reasoning_parser: {}", e))
                    .with_param("reasoning_parser")
            })?;
            let tool_extractor = make_tool_ext()?;
            let (open_tag, close_tag, implicit_open) =
                mode_b_reasoning_tags(&cfg.reasoning_parser);
            let detok = FastIncrementalDetokenizer::new(
                decoder.clone(),
                DetokenizerConfig {
                    // Keep parser control tags intact; non-parser specials filtered per token.
                    skip_special_tokens: false,
                    spaces_between_special_tokens: false,
                    clean_up_tokenization_spaces: cfg.clean_up_tokenization_spaces,
                    stop_strings: Vec::new(),
                    include_stop_str_in_output: false,
                },
            );
            EmitterMode::Plugin {
                detok,
                reasoning_extractor: r_parser.new_streaming(),
                tool_extractor,
                stop_matcher: StopStringMatcher::new(
                    cfg.stop_strings.clone(),
                    cfg.include_stop_str_in_output,
                ),
                in_thinking: implicit_open,
                open_tag,
                close_tag,
                tag_tail: String::new(),
                implicit_reasoning_open: implicit_open,
                implicit_buf: String::new(),
                implicit_emitted: false,
                reasoning_done: false,
            }
        };

        Ok(Self {
            decoder,
            cfg,
            mode,
            tool_calls_emitted: 0,
            stopped_by_string: None,
        })
    }

    fn text_detok_cfg(&self) -> DetokenizerConfig {
        DetokenizerConfig {
            skip_special_tokens: self.cfg.skip_special_tokens,
            spaces_between_special_tokens: self.cfg.spaces_between_special_tokens,
            clean_up_tokenization_spaces: self.cfg.clean_up_tokenization_spaces,
            stop_strings: self.cfg.stop_strings.clone(),
            include_stop_str_in_output: self.cfg.include_stop_str_in_output,
        }
    }

    fn tool_json_detok_cfg(&self) -> DetokenizerConfig {
        DetokenizerConfig {
            skip_special_tokens: true,
            spaces_between_special_tokens: false,
            clean_up_tokenization_spaces: false,
            stop_strings: Vec::new(),
            include_stop_str_in_output: false,
        }
    }

    pub(crate) fn hit_tool_loop_guard(&self) -> bool {
        match &self.mode {
            EmitterMode::Raw { .. } => false,
            EmitterMode::InklingNative { tool_extractor, .. }
            | EmitterMode::Plugin { tool_extractor, .. } => {
                tool_extractor.as_ref().is_some_and(|e| e.hit_loop_guard())
            }
        }
    }

    pub(crate) fn should_stop(&self) -> bool {
        if self.stopped_by_string.is_some() {
            return true;
        }
        match &self.mode {
            EmitterMode::Raw { .. } => false,
            EmitterMode::InklingNative { tool_extractor, .. }
            | EmitterMode::Plugin { tool_extractor, .. } => {
                tool_extractor.as_ref().is_some_and(|e| e.should_stop())
            }
        }
    }

    pub(crate) fn is_stopped_by_string(&self) -> bool {
        self.stopped_by_string.is_some()
    }

    pub(crate) fn stop_reason(&self) -> Option<StopReason> {
        self.stopped_by_string
            .as_ref()
            .map(|s| StopReason::StopString(s.clone()))
    }

    pub(crate) fn tool_calls_emitted(&self) -> usize {
        self.tool_calls_emitted
    }

    pub(crate) fn is_thinking(&self) -> bool {
        match &self.mode {
            EmitterMode::Raw { .. } => false,
            EmitterMode::InklingNative { section, .. } => *section == InklingSection::Thinking,
            EmitterMode::Plugin { in_thinking, .. } => *in_thinking,
        }
    }

    pub(crate) fn is_header(&self) -> bool {
        matches!(
            &self.mode,
            EmitterMode::InklingNative {
                section: InklingSection::Header,
                ..
            }
        )
    }

    /// True when the emitter is inside non-thinking content (matches LoopCD gating rules).
    pub(crate) fn is_non_thinking_content(&self) -> bool {
        match &self.mode {
            EmitterMode::Raw { .. } => true,
            EmitterMode::InklingNative { section, .. } => {
                matches!(section, InklingSection::Text | InklingSection::ToolCallJson)
            }
            EmitterMode::Plugin { in_thinking, .. } => !*in_thinking,
        }
    }

    fn forward_tool_events(
        tool_calls_emitted: &mut usize,
        events: Vec<ToolStreamEvent>,
        sink: &mut StreamSink,
    ) -> bool {
        for ev in events {
            let ok = match ev {
                ToolStreamEvent::ContentDelta(s) => {
                    if s.is_empty() {
                        true
                    } else {
                        sink.send_event(EngineStreamEvent::Token(s))
                    }
                }
                ToolStreamEvent::ToolCallStart { index, id, name } => {
                    sink.send_event(EngineStreamEvent::ToolCallStart { index, id, name })
                }
                ToolStreamEvent::ToolCallArgsDelta {
                    index,
                    arguments_delta,
                } => {
                    if arguments_delta.is_empty() {
                        true
                    } else {
                        sink.send_event(EngineStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta,
                        })
                    }
                }
                ToolStreamEvent::ToolCallEnd { index } => {
                    *tool_calls_emitted += 1;
                    sink.send_event(EngineStreamEvent::ToolCallEnd { index })
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }

    fn flush_unterminated_header(&mut self, _sink: &mut StreamSink) -> bool {
        // Match official Inkling-2-Mini tokenizer_config.json response_template & Frankengine:
        // text outside an explicit <|content_*|> section (unterminated header before <|end_message|>
        // or EOS) is discarded rather than emitted into assistant content.
        if let EmitterMode::InklingNative {
            section,
            header_ids,
            ..
        } = &mut self.mode
        {
            if *section == InklingSection::Header && !header_ids.is_empty() {
                header_ids.clear();
            }
        }
        true
    }

    fn flush_inkling_section(&mut self, sink: &mut StreamSink) -> bool {
        let next_cfg = self.text_detok_cfg();
        let EmitterMode::InklingNative {
            section,
            detok,
            tool_extractor,
            ..
        } = &mut self.mode
        else {
            return true;
        };

        let mut prev_detok = std::mem::replace(
            detok,
            FastIncrementalDetokenizer::new(self.decoder.clone(), next_cfg),
        );
        if let Ok(step) = prev_detok.finish() {
            if step.stop_match.is_some() && self.stopped_by_string.is_none() {
                self.stopped_by_string = step.stop_match;
            }
            match *section {
                InklingSection::Header => {}
                InklingSection::Thinking => {
                    if !step.text.is_empty()
                        && !sink.send_event(EngineStreamEvent::Reasoning(step.text))
                    {
                        return false;
                    }
                }
                InklingSection::Text => {
                    if let Some(ext) = tool_extractor {
                        if !step.text.is_empty() {
                            let evs = ext.push_text(&step.text);
                            if !Self::forward_tool_events(&mut self.tool_calls_emitted, evs, sink) {
                                return false;
                            }
                        }
                    } else if !step.text.is_empty()
                        && !sink.send_event(EngineStreamEvent::Token(step.text))
                    {
                        return false;
                    }
                }
                InklingSection::ToolCallJson => {
                    if let Some(ext) = tool_extractor {
                        if !step.text.is_empty() {
                            let evs = ext.push_text(&step.text);
                            if !Self::forward_tool_events(&mut self.tool_calls_emitted, evs, sink) {
                                return false;
                            }
                        }
                        let close_evs = ext.push_text("<|end_message|>");
                        if !Self::forward_tool_events(&mut self.tool_calls_emitted, close_evs, sink)
                        {
                            return false;
                        }
                    } else if !step.text.is_empty()
                        && !sink.send_event(EngineStreamEvent::Token(step.text))
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_plugin_text(
        tool_calls_emitted: &mut usize,
        stopped_by_string: &mut Option<String>,
        reasoning_extractor: &mut dyn StreamingReasoningExtractor,
        tool_extractor: &mut Option<Box<dyn StreamingToolCallExtractor>>,
        stop_matcher: &mut StopStringMatcher,
        in_thinking: &mut bool,
        open_tag: &str,
        close_tag: &str,
        tag_tail: &mut String,
        implicit_reasoning_open: &mut bool,
        implicit_buf: &mut String,
        implicit_emitted: &mut bool,
        reasoning_done: &mut bool,
        chunk: &str,
        sink: &mut StreamSink,
    ) -> bool {
        if chunk.is_empty() || stopped_by_string.is_some() {
            return true;
        }
        if *reasoning_done {
            *in_thinking = false;
            return Self::dispatch_reasoning_events(
                tool_calls_emitted,
                stopped_by_string,
                tool_extractor,
                stop_matcher,
                in_thinking,
                vec![ReasoningStreamEvent::ContentDelta(chunk.to_string())],
                sink,
            );
        }
        if *implicit_reasoning_open && !close_tag.is_empty() {
            implicit_buf.push_str(chunk);
            if !*implicit_emitted && !open_tag.is_empty() {
                if let Some(open_pos) = implicit_buf.find(open_tag) {
                    let close_before_open = implicit_buf[..open_pos].contains(close_tag);
                    if !close_before_open {
                        let before = implicit_buf[..open_pos].to_string();
                        implicit_buf.drain(..open_pos + open_tag.len());
                        *implicit_emitted = true;
                        if !before.trim().is_empty() {
                            if !Self::dispatch_reasoning_events(
                                tool_calls_emitted,
                                stopped_by_string,
                                tool_extractor,
                                stop_matcher,
                                in_thinking,
                                vec![ReasoningStreamEvent::ContentDelta(before)],
                                sink,
                            ) {
                                return false;
                            }
                            if stopped_by_string.is_some() {
                                return true;
                            }
                        }
                        *in_thinking = true;
                    }
                }
            }
            if let Some(idx) = implicit_buf.find(close_tag) {
                let prefix = implicit_buf[..idx].to_string();
                let rest = implicit_buf[idx + close_tag.len()..].to_string();
                implicit_buf.clear();
                *implicit_reasoning_open = false;
                *reasoning_done = true;
                if !prefix.is_empty() {
                    *implicit_emitted = true;
                    if !Self::dispatch_reasoning_events(
                        tool_calls_emitted,
                        stopped_by_string,
                        tool_extractor,
                        stop_matcher,
                        in_thinking,
                        vec![ReasoningStreamEvent::ReasoningDelta(prefix)],
                        sink,
                    ) {
                        return false;
                    }
                }
                *in_thinking = false;
                if stopped_by_string.is_none() && !rest.is_empty() {
                    if !Self::dispatch_reasoning_events(
                        tool_calls_emitted,
                        stopped_by_string,
                        tool_extractor,
                        stop_matcher,
                        in_thinking,
                        vec![ReasoningStreamEvent::ContentDelta(rest)],
                        sink,
                    ) {
                        return false;
                    }
                }
                return true;
            } else {
                let keep = close_tag.len().saturating_sub(1);
                let hold_limit = if !*implicit_emitted && !open_tag.is_empty() {
                    keep.max(open_tag.len().saturating_add(16))
                } else {
                    keep
                };
                if implicit_buf.len() > hold_limit {
                    let mut emit_end = implicit_buf.len() - keep;
                    while emit_end > 0 && !implicit_buf.is_char_boundary(emit_end) {
                        emit_end -= 1;
                    }
                    if emit_end > 0 {
                        let prefix = implicit_buf[..emit_end].to_string();
                        implicit_buf.drain(..emit_end);
                        *implicit_emitted = true;
                        if !Self::dispatch_reasoning_events(
                            tool_calls_emitted,
                            stopped_by_string,
                            tool_extractor,
                            stop_matcher,
                            in_thinking,
                            vec![ReasoningStreamEvent::ReasoningDelta(prefix)],
                            sink,
                        ) {
                            return false;
                        }
                    }
                }
                *in_thinking = true;
                return true;
            }
        }
        if !open_tag.is_empty() && !close_tag.is_empty() {
            tag_tail.push_str(chunk);
            if let Some(open_pos) = tag_tail.rfind(open_tag) {
                let close_after = tag_tail[open_pos + open_tag.len()..].rfind(close_tag);
                *in_thinking = close_after.is_none();
            } else if tag_tail.contains(close_tag) {
                *in_thinking = false;
            }
            let keep_bytes = open_tag.len().max(close_tag.len()).saturating_add(16);
            if tag_tail.len() > keep_bytes {
                let mut drop_n = tag_tail.len() - keep_bytes;
                while drop_n < tag_tail.len() && !tag_tail.is_char_boundary(drop_n) {
                    drop_n += 1;
                }
                tag_tail.drain(..drop_n);
            }
        }
        let revents = reasoning_extractor.push_text(chunk);
        Self::dispatch_reasoning_events(
            tool_calls_emitted,
            stopped_by_string,
            tool_extractor,
            stop_matcher,
            in_thinking,
            revents,
            sink,
        )
    }

    fn dispatch_reasoning_events(
        tool_calls_emitted: &mut usize,
        stopped_by_string: &mut Option<String>,
        tool_extractor: &mut Option<Box<dyn StreamingToolCallExtractor>>,
        stop_matcher: &mut StopStringMatcher,
        in_thinking: &mut bool,
        revents: Vec<ReasoningStreamEvent>,
        sink: &mut StreamSink,
    ) -> bool {
        for rev in revents {
            match rev {
                ReasoningStreamEvent::ReasoningDelta(r) => {
                    *in_thinking = true;
                    let m = stop_matcher.push_str(&r);
                    if !m.text.is_empty()
                        && !sink.send_event(EngineStreamEvent::Reasoning(m.text))
                    {
                        return false;
                    }
                    if let Some(s) = m.stop_match {
                        *stopped_by_string = Some(s);
                        return true;
                    }
                }
                ReasoningStreamEvent::ContentDelta(c) => {
                    *in_thinking = false;
                    if let Some(ext) = tool_extractor {
                        let tevs = ext.push_text(&c);
                        if !Self::forward_tool_events_with_stop(
                            tool_calls_emitted,
                            stopped_by_string,
                            stop_matcher,
                            tevs,
                            sink,
                        ) {
                            return false;
                        }
                    } else {
                        let m = stop_matcher.push_str(&c);
                        if !m.text.is_empty() && !sink.send_event(EngineStreamEvent::Token(m.text)) {
                            return false;
                        }
                        if let Some(s) = m.stop_match {
                            *stopped_by_string = Some(s);
                            return true;
                        }
                    }
                    if stopped_by_string.is_some() {
                        return true;
                    }
                }
            }
        }
        true
    }

    fn forward_tool_events_with_stop(
        tool_calls_emitted: &mut usize,
        stopped_by_string: &mut Option<String>,
        stop_matcher: &mut StopStringMatcher,
        events: Vec<ToolStreamEvent>,
        sink: &mut StreamSink,
    ) -> bool {
        for ev in events {
            match ev {
                ToolStreamEvent::ContentDelta(s) => {
                    let m = stop_matcher.push_str(&s);
                    if !m.text.is_empty() && !sink.send_event(EngineStreamEvent::Token(m.text)) {
                        return false;
                    }
                    if let Some(hit) = m.stop_match {
                        *stopped_by_string = Some(hit);
                        return true;
                    }
                }
                ToolStreamEvent::ToolCallStart { index, id, name } => {
                    if !sink.send_event(EngineStreamEvent::ToolCallStart { index, id, name }) {
                        return false;
                    }
                }
                ToolStreamEvent::ToolCallArgsDelta {
                    index,
                    arguments_delta,
                } => {
                    if !arguments_delta.is_empty()
                        && !sink.send_event(EngineStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta,
                        })
                    {
                        return false;
                    }
                }
                ToolStreamEvent::ToolCallEnd { index } => {
                    *tool_calls_emitted += 1;
                    if !sink.send_event(EngineStreamEvent::ToolCallEnd { index }) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Push one generated token ID; returns `false` if receiver closed.
    pub(crate) fn push(&mut self, tok: u32, sink: &mut StreamSink) -> bool {
        if sink.is_closed() {
            return false;
        }
        if self.stopped_by_string.is_some() {
            return true;
        }

        let sp = self.cfg.special_tokens;
        match &mut self.mode {
            EmitterMode::Raw { detok } => {
                if let Ok(step) = detok.push_token(tok) {
                    if !step.text.is_empty() && !sink.send_event(EngineStreamEvent::Token(step.text))
                    {
                        return false;
                    }
                    if step.stop_match.is_some() {
                        self.stopped_by_string = step.stop_match;
                    }
                }
                true
            }
            EmitterMode::InklingNative { .. } => {
                if tok == sp.message_model || tok == sp.end_message {
                    if !self.flush_unterminated_header(sink) {
                        return false;
                    }
                    if !self.flush_inkling_section(sink) {
                        return false;
                    }
                    if let EmitterMode::InklingNative {
                        section,
                        header_ids,
                        ..
                    } = &mut self.mode
                    {
                        header_ids.clear();
                        *section = InklingSection::Header;
                    }
                    return true;
                }
                if tok == sp.content_thinking {
                    if !self.flush_inkling_section(sink) {
                        return false;
                    }
                    if let EmitterMode::InklingNative {
                        section,
                        header_ids,
                        ..
                    } = &mut self.mode
                    {
                        header_ids.clear();
                        *section = InklingSection::Thinking;
                    }
                    return true;
                }
                if tok == sp.content_text
                    || tok == sp.content_invoke_tool_text
                {
                    if !self.flush_inkling_section(sink) {
                        return false;
                    }
                    if let EmitterMode::InklingNative {
                        section,
                        header_ids,
                        ..
                    } = &mut self.mode
                    {
                        header_ids.clear();
                        *section = InklingSection::Text;
                    }
                    return true;
                }
                if tok == sp.content_invoke_tool_json {
                    if !self.flush_inkling_section(sink) {
                        return false;
                    }
                    let tool_cfg = self.tool_json_detok_cfg();
                    if let EmitterMode::InklingNative {
                        section,
                        detok,
                        header_ids,
                        tool_extractor,
                    } = &mut self.mode
                    {
                        let hdr_name = self
                            .decoder
                            .decode_ids(header_ids, true)
                            .unwrap_or_default()
                            .trim()
                            .to_string();
                        header_ids.clear();
                        if let Some(ext) = tool_extractor {
                            let hdr_tag =
                                format!("<|message_model|>{}<|content_invoke_tool_json|>", hdr_name);
                            let evs = ext.push_text(&hdr_tag);
                            if !Self::forward_tool_events(&mut self.tool_calls_emitted, evs, sink) {
                                return false;
                            }
                        }
                        *detok = FastIncrementalDetokenizer::new(self.decoder.clone(), tool_cfg);
                        *section = InklingSection::ToolCallJson;
                    }
                    return true;
                }
                if tok >= sp.control_range_start && tok <= sp.control_range_end {
                    let in_header = matches!(
                        &self.mode,
                        EmitterMode::InklingNative {
                            section: InklingSection::Header,
                            ..
                        }
                    );
                    if in_header || self.cfg.skip_special_tokens {
                        return true;
                    }
                }

                let EmitterMode::InklingNative {
                    section,
                    detok,
                    header_ids,
                    tool_extractor,
                } = &mut self.mode
                else {
                    return true;
                };
                match *section {
                    InklingSection::Header => {
                        header_ids.push(tok);
                        true
                    }
                    InklingSection::Thinking => {
                        if let Ok(step) = detok.push_token(tok) {
                            if !step.text.is_empty()
                                && !sink.send_event(EngineStreamEvent::Reasoning(step.text))
                            {
                                return false;
                            }
                            if step.stop_match.is_some() {
                                self.stopped_by_string = step.stop_match;
                            }
                        }
                        true
                    }
                    InklingSection::Text => {
                        if let Ok(step) = detok.push_token(tok) {
                            if let Some(ext) = tool_extractor {
                                if !step.text.is_empty() {
                                    let evs = ext.push_text(&step.text);
                                    if !Self::forward_tool_events(
                                        &mut self.tool_calls_emitted,
                                        evs,
                                        sink,
                                    ) {
                                        return false;
                                    }
                                }
                            } else if !step.text.is_empty()
                                && !sink.send_event(EngineStreamEvent::Token(step.text))
                            {
                                return false;
                            }
                            if step.stop_match.is_some() {
                                self.stopped_by_string = step.stop_match;
                            }
                        }
                        true
                    }
                    InklingSection::ToolCallJson => {
                        if let Ok(step) = detok.push_token(tok) {
                            if let Some(ext) = tool_extractor {
                                if !step.text.is_empty() {
                                    let evs = ext.push_text(&step.text);
                                    if !Self::forward_tool_events(
                                        &mut self.tool_calls_emitted,
                                        evs,
                                        sink,
                                    ) {
                                        return false;
                                    }
                                }
                            } else if !step.text.is_empty()
                                && !sink.send_event(EngineStreamEvent::Token(step.text))
                            {
                                return false;
                            }
                        }
                        true
                    }
                }
            }
            EmitterMode::Plugin {
                detok,
                reasoning_extractor,
                tool_extractor,
                stop_matcher,
                in_thinking,
                open_tag,
                close_tag,
                tag_tail,
                implicit_reasoning_open,
                implicit_buf,
                implicit_emitted,
                reasoning_done,
            } => {
                if self.cfg.skip_special_tokens && self.decoder.is_special_token_id(tok) {
                    let is_ctrl = self
                        .decoder
                        .id_to_token_str(tok)
                        .is_some_and(|s| is_parser_control_token(&s));
                    if !is_ctrl {
                        return true;
                    }
                }
                if let Ok(step) = detok.push_token(tok) {
                    if !Self::emit_plugin_text(
                        &mut self.tool_calls_emitted,
                        &mut self.stopped_by_string,
                        reasoning_extractor.as_mut(),
                        tool_extractor,
                        stop_matcher,
                        in_thinking,
                        open_tag,
                        close_tag,
                        tag_tail,
                        implicit_reasoning_open,
                        implicit_buf,
                        implicit_emitted,
                        reasoning_done,
                        &step.text,
                        sink,
                    ) {
                        return false;
                    }
                }
                true
            }
        }
    }

    pub(crate) fn finish(&mut self, sink: &mut StreamSink) -> bool {
        if sink.is_closed() {
            return false;
        }
        match &mut self.mode {
            EmitterMode::Raw { detok } => {
                if let Ok(step) = detok.finish() {
                    if !step.text.is_empty() && !sink.send_event(EngineStreamEvent::Token(step.text))
                    {
                        return false;
                    }
                    if step.stop_match.is_some() && self.stopped_by_string.is_none() {
                        self.stopped_by_string = step.stop_match;
                    }
                }
                true
            }
            EmitterMode::InklingNative { .. } => {
                if !self.flush_unterminated_header(sink) {
                    return false;
                }
                if !self.flush_inkling_section(sink) {
                    return false;
                }
                if let EmitterMode::InklingNative { tool_extractor, .. } = &mut self.mode {
                    if let Some(ext) = tool_extractor {
                        let evs = ext.finish();
                        if !Self::forward_tool_events(&mut self.tool_calls_emitted, evs, sink) {
                            return false;
                        }
                    }
                }
                true
            }
            EmitterMode::Plugin {
                detok,
                reasoning_extractor,
                tool_extractor,
                stop_matcher,
                in_thinking,
                open_tag,
                close_tag,
                tag_tail,
                implicit_reasoning_open,
                implicit_buf,
                implicit_emitted,
                reasoning_done,
            } => {
                if let Ok(step) = detok.finish() {
                    if !Self::emit_plugin_text(
                        &mut self.tool_calls_emitted,
                        &mut self.stopped_by_string,
                        reasoning_extractor.as_mut(),
                        tool_extractor,
                        stop_matcher,
                        in_thinking,
                        open_tag,
                        close_tag,
                        tag_tail,
                        implicit_reasoning_open,
                        implicit_buf,
                        implicit_emitted,
                        reasoning_done,
                        &step.text,
                        sink,
                    ) {
                        return false;
                    }
                }
                if *implicit_reasoning_open {
                    *implicit_reasoning_open = false;
                    *reasoning_done = true;
                    let rem = std::mem::take(implicit_buf);
                    if !rem.is_empty() && self.stopped_by_string.is_none() {
                        *implicit_emitted = true;
                        if !Self::dispatch_reasoning_events(
                            &mut self.tool_calls_emitted,
                            &mut self.stopped_by_string,
                            tool_extractor,
                            stop_matcher,
                            in_thinking,
                            vec![ReasoningStreamEvent::ReasoningDelta(rem)],
                            sink,
                        ) {
                            return false;
                        }
                    }
                }
                if !*reasoning_done && self.stopped_by_string.is_none() {
                    let revents = reasoning_extractor.finish();
                    if !Self::dispatch_reasoning_events(
                        &mut self.tool_calls_emitted,
                        &mut self.stopped_by_string,
                        tool_extractor,
                        stop_matcher,
                        in_thinking,
                        revents,
                        sink,
                    ) {
                        return false;
                    }
                }
                if *in_thinking && self.stopped_by_string.is_none() {
                    let fin = stop_matcher.finish();
                    if !fin.text.is_empty()
                        && !sink.send_event(EngineStreamEvent::Reasoning(fin.text))
                    {
                        return false;
                    }
                    if fin.stop_match.is_some() {
                        self.stopped_by_string = fin.stop_match;
                    }
                }
                if self.stopped_by_string.is_none() {
                    if let Some(ext) = tool_extractor {
                        let tevs = ext.finish();
                        if tevs
                            .iter()
                            .any(|e| matches!(e, ToolStreamEvent::ContentDelta(_)))
                        {
                            *in_thinking = false;
                        }
                        if !Self::forward_tool_events_with_stop(
                            &mut self.tool_calls_emitted,
                            &mut self.stopped_by_string,
                            stop_matcher,
                            tevs,
                            sink,
                        ) {
                            return false;
                        }
                    }
                }
                if self.stopped_by_string.is_none() {
                    let fin = stop_matcher.finish();
                    if !fin.text.is_empty() {
                        let ev = if *in_thinking {
                            EngineStreamEvent::Reasoning(fin.text)
                        } else {
                            EngineStreamEvent::Token(fin.text)
                        };
                        if !sink.send_event(ev) {
                            return false;
                        }
                    }
                    if fin.stop_match.is_some() {
                        self.stopped_by_string = fin.stop_match;
                    }
                }
                *in_thinking = false;
                true
            }
        }
    }
}


// ============================================================================
// Wave 3 Options, CUDA Graph Ladders, Slab Mappers & VRAM Profiling (#49-#104)
// ============================================================================

/// Additive Wave 3 / Wave 4 engine configuration (`#49-#104`, `#31-#34`, `#162`, `#165`, `#170`).
/// Preserves `InklingEngineOptions` field compatibility for `main.rs` and Wave 1/2 callers.
#[derive(Debug, Clone)]
pub struct InklingWave3Options {
    pub block_size: usize,
    pub kv_cache_dtype: KvCacheDtype,
    pub gpu_memory_utilization: Option<f64>,
    pub max_model_len: Option<usize>,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub num_scheduler_steps: usize,
    pub enable_chunked_prefill: bool,
    pub scheduling_policy: SchedulerPolicy,
    pub enable_prefix_caching: bool,
    pub prefix_hash_algo: PrefixHashAlgo,
    pub swap_space_bytes: usize,
    pub kv_offloading_size_mib: usize,
    pub kv_offloading_dir: Option<String>,
    pub kv_offloading_nvme_size_mib: usize,
    pub kv_transfer_config: Option<String>,
    pub cuda_graph_sizes: Vec<usize>,
    pub enforce_eager: bool,
    pub kv_scales_path: Option<String>,
    pub num_speculative_tokens: Option<i64>,
    pub speculative_config: Option<String>,
    pub guided_decoding_backend: String,
    pub prompt_lookup_min: Option<i64>,
    pub prompt_lookup_max: Option<i64>,
    pub attention_backend: AttentionBackend,
}

impl Default for InklingWave3Options {
    fn default() -> Self {
        Self {
            block_size: 16,
            kv_cache_dtype: KvCacheDtype::Auto,
            gpu_memory_utilization: None,
            max_model_len: None,
            max_num_seqs: 16,
            max_num_batched_tokens: 2048,
            num_scheduler_steps: 1,
            enable_chunked_prefill: true,
            scheduling_policy: SchedulerPolicy::Priority,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            swap_space_bytes: 4 * 1024 * 1024 * 1024,
            kv_offloading_size_mib: 0,
            kv_offloading_dir: None,
            kv_offloading_nvme_size_mib: 0,
            kv_transfer_config: None,
            cuda_graph_sizes: Vec::new(),
            enforce_eager: false,
            kv_scales_path: None,
            num_speculative_tokens: None,
            speculative_config: None,
            guided_decoding_backend: "llguidance".to_string(),
            prompt_lookup_min: None,
            prompt_lookup_max: None,
            attention_backend: AttentionBackend::Auto,
        }
    }
}

impl InklingWave3Options {
    /// Construct Wave 3/4 engine options from CLI/YAML `Config`.
    pub fn from_config(cfg: &crate::config::Config) -> Self {
        let kv_cache_dtype = cfg.kv_cache_dtype.parse().unwrap_or(KvCacheDtype::Auto);
        let scheduling_policy = cfg
            .scheduling_policy
            .parse()
            .unwrap_or(SchedulerPolicy::Priority);
        let prefix_hash_algo = cfg
            .prefix_caching_hash_algo
            .parse()
            .unwrap_or(PrefixHashAlgo::Sha256);
        let swap_space_bytes = if cfg.swap_space.is_finite() && cfg.swap_space > 0.0 {
            (cfg.swap_space * 1024.0 * 1024.0 * 1024.0) as usize
        } else {
            0
        };
        let kv_scales_path = std::env::var("SPARK_PLUG_KV_SCALES_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty());
        Self {
            block_size: cfg.block_size,
            kv_cache_dtype,
            gpu_memory_utilization: Some(cfg.gpu_memory_utilization),
            max_model_len: cfg.max_model_len,
            max_num_seqs: cfg.max_num_seqs.max(1),
            max_num_batched_tokens: cfg.max_num_batched_tokens.max(1),
            num_scheduler_steps: cfg.num_scheduler_steps.max(1),
            enable_chunked_prefill: cfg.enable_chunked_prefill,
            scheduling_policy,
            enable_prefix_caching: cfg.enable_prefix_caching,
            prefix_hash_algo,
            swap_space_bytes,
            kv_offloading_size_mib: cfg.kv_offloading_size,
            kv_offloading_dir: cfg.kv_offloading_dir.clone(),
            kv_offloading_nvme_size_mib: cfg.kv_offloading_nvme_size,
            kv_transfer_config: cfg.kv_transfer_config.clone(),
            cuda_graph_sizes: cfg.cuda_graph_sizes.clone(),
            enforce_eager: cfg.enforce_eager,
            kv_scales_path,
            num_speculative_tokens: cfg.num_speculative_tokens,
            speculative_config: cfg.speculative_config.clone(),
            guided_decoding_backend: cfg.guided_decoding_backend.clone(),
            prompt_lookup_min: cfg.prompt_lookup_min,
            prompt_lookup_max: cfg.prompt_lookup_max,
            attention_backend: cfg.attention_backend.parse().unwrap_or(AttentionBackend::Auto),
        }
    }

    pub fn resolved_speculative_cli_config(&self) -> Result<Option<SpeculativeCliConfig>, EngineError> {
        let Some(ref raw) = self.speculative_config else {
            return Ok(None);
        };
        let parsed = SpeculativeCliConfig::parse_and_validate(raw).map_err(|msg| {
            EngineError::invalid_request(msg)
                .with_param("speculative_config")
                .with_code("invalid_value")
        })?;
        Ok(Some(parsed))
    }

    pub fn to_config(
        &self,
        opts: &InklingEngineOptions,
        model_max_len: usize,
    ) -> crate::config::Config {
        let mut cfg = crate::config::Config::default();
        cfg.inkling_kv_blocks = opts.max_kv_blocks;
        cfg.inkling_passes = opts.num_passes_override;
        cfg.inkling_prefill_passes = opts.prefill_passes_override;
        cfg.inkling_dspark = opts.enable_dspark;
        cfg.inkling_loopcd = opts.loopcd_omega_max > 0.0;
        cfg.inkling_loopcd_omega_max = opts.loopcd_omega_max;
        cfg.tool_call_parser = opts.tool_call_parser.clone();
        cfg.reasoning_parser = opts.reasoning_parser.clone();
        cfg.enable_auto_tool_choice = opts.enable_auto_tool_choice;
        cfg.block_size = self.block_size;
        cfg.kv_cache_dtype = self.kv_cache_dtype.as_str().to_string();
        cfg.gpu_memory_utilization = self.gpu_memory_utilization.unwrap_or(0.90);
        cfg.max_model_len = Some(
            self.max_model_len
                .map(|m| m.min(model_max_len.max(1)))
                .unwrap_or_else(|| model_max_len.max(1)),
        );
        cfg.max_num_seqs = self.max_num_seqs.max(1);
        cfg.max_num_batched_tokens = self.max_num_batched_tokens.max(1);
        cfg.num_scheduler_steps = self.num_scheduler_steps.max(1);
        cfg.enable_chunked_prefill = self.enable_chunked_prefill;
        cfg.scheduling_policy = match self.scheduling_policy {
            SchedulerPolicy::Fcfs => "fcfs".to_string(),
            SchedulerPolicy::Priority => "priority".to_string(),
            SchedulerPolicy::Sjf => "sjf".to_string(),
            SchedulerPolicy::FairShare => "fair_share".to_string(),
        };
        cfg.enable_prefix_caching = self.enable_prefix_caching;
        cfg.prefix_caching_hash_algo = self.prefix_hash_algo.as_str().to_string();
        cfg.swap_space = (self.swap_space_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        cfg.kv_offloading_size = self.kv_offloading_size_mib;
        cfg.kv_offloading_dir = self.kv_offloading_dir.clone();
        cfg.kv_offloading_nvme_size = self.kv_offloading_nvme_size_mib;
        cfg.kv_transfer_config = self.kv_transfer_config.clone();
        cfg.cuda_graph_sizes = self.cuda_graph_sizes.clone();
        cfg.enforce_eager = self.enforce_eager;
        cfg.num_speculative_tokens = self.num_speculative_tokens;
        cfg.speculative_config = self.speculative_config.clone();
        cfg.guided_decoding_backend = self.guided_decoding_backend.clone();
        cfg.prompt_lookup_min = self.prompt_lookup_min;
        cfg.prompt_lookup_max = self.prompt_lookup_max;
        cfg.attention_backend = self.attention_backend.as_str().to_string();
        cfg
    }
}

/// Wave 6 Distributed, LoRA, Sleep/Wake, Collective RPC & Elastic EP engine options (#209-#233).
#[derive(Debug, Clone)]
pub struct InklingWave6Options {
    pub lora_config: LoRAConfig,
    pub enable_sleep_mode: bool,
    pub topology: ParallelismTopology,
    pub distributed_backend: DistributedBackend,
    pub nnodes: usize,
    pub node_rank: usize,
    pub master_addr: String,
    pub master_port: u16,
    pub native_device: String,
    pub base_model_name: String,
}

impl Default for InklingWave6Options {
    fn default() -> Self {
        Self {
            lora_config: LoRAConfig::default(),
            enable_sleep_mode: false,
            topology: ParallelismTopology::default(),
            distributed_backend: DistributedBackend::Mp,
            nnodes: 1,
            node_rank: 0,
            master_addr: "127.0.0.1".to_string(),
            master_port: 29500,
            native_device: "auto".to_string(),
            base_model_name: "inkling-2-mini".to_string(),
        }
    }
}

impl InklingWave6Options {
    /// Construct Wave 6 engine options from CLI/YAML `Config`.
    pub fn from_config(cfg: &crate::config::Config, base_model_name: impl Into<String>) -> Self {
        let distributed_backend = cfg
            .distributed_executor_backend
            .parse::<DistributedBackend>()
            .unwrap_or(DistributedBackend::Mp);
        Self {
            lora_config: cfg.to_lora_config().unwrap_or_default(),
            enable_sleep_mode: cfg.enable_sleep_mode,
            topology: cfg.to_parallelism_topology().unwrap_or_default(),
            distributed_backend,
            nnodes: cfg.nnodes.max(1),
            node_rank: cfg.node_rank,
            master_addr: cfg.master_addr.clone(),
            master_port: cfg.master_port,
            native_device: cfg.native_device.clone(),
            base_model_name: base_model_name.into(),
        }
    }
}

/// Build sorted, deduplicated CUDA graph batch-size ladder capped at `max_num_seqs` (#99).
#[allow(dead_code)]
pub(crate) fn build_cuda_graph_ladder(explicit: &[usize], max_num_seqs: usize) -> Vec<usize> {
    let cap = max_num_seqs.max(1);
    let mut out: Vec<usize> = if explicit.is_empty() {
        let defaults = [1usize, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256];
        let mut v: Vec<usize> = defaults.into_iter().filter(|&b| b <= cap).collect();
        if !v.contains(&cap) {
            v.push(cap);
        }
        v
    } else {
        explicit
            .iter()
            .copied()
            .filter(|&b| b >= 1 && b <= cap)
            .collect()
    };
    out.sort_unstable();
    out.dedup();
    out
}

/// Select smallest padded batch size `b_pad >= actual_b` from `ladder` (`None` if eager or out-of-range) (#99).
#[allow(dead_code)]
pub(crate) fn select_cuda_graph_batch_size(
    ladder: &[usize],
    actual_b: usize,
    enforce_eager: bool,
) -> Option<usize> {
    if enforce_eager || actual_b == 0 {
        return None;
    }
    ladder.iter().copied().find(|&b| b >= actual_b)
}

/// Build sorted token-count ladder for piecewise CUDA graphs (#100).
#[allow(dead_code)]
pub(crate) fn build_piecewise_token_ladder(max_num_batched_tokens: usize) -> Vec<usize> {
    let cap = max_num_batched_tokens.max(1);
    let defaults = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64, 80, 96, 112, 128, 256, 512, 1024, 2048, 4096];
    let mut out: Vec<usize> = defaults.into_iter().filter(|&t| t <= cap).collect();
    if !out.contains(&cap) {
        out.push(cap);
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Select smallest padded token count `t_pad >= actual_t` for piecewise CUDA graphs (#100).
#[allow(dead_code)]
pub(crate) fn select_piecewise_token_size(
    ladder: &[usize],
    actual_t: usize,
    enforce_eager: bool,
) -> Option<usize> {
    if enforce_eager || actual_t == 0 {
        return None;
    }
    ladder.iter().copied().find(|&t| t >= actual_t)
}

/// Exact prefill chunk CUDA graph size (`T in {16, 32, 64, 128}`) (#101).
#[allow(dead_code)]
pub(crate) fn select_prefill_graph_size(
    actual_t: usize,
    max_num_batched_tokens: usize,
    enforce_eager: bool,
) -> Option<usize> {
    if enforce_eager || actual_t > max_num_batched_tokens {
        return None;
    }
    match actual_t {
        16 | 32 | 64 | 128 => Some(actual_t),
        _ => None,
    }
}

/// Piecewise CUDA graph segment kind across attention & ShortConv1D boundaries (#100).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum PiecewiseSeg {
    Embed,
    PreAttn,
    PostAttnO,
    PostAttnMlp,
    OutputHeadNorm,
}

/// Cache key for piecewise CUDA graphs (#100, #173).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PiecewiseGraphKey {
    pub passes: usize,
    pub t_pad: usize,
    pub visit_idx: usize,
    pub seg: PiecewiseSeg,
    pub run_loopcd: bool,
    pub gate_fused: bool,
    pub batched_fp8: bool,
}

#[allow(dead_code)]
#[inline]
pub(crate) fn should_mirror_prefill_pass(
    passes: usize,
    num_passes: usize,
    pass_idx: usize,
    is_p1_coda: bool,
    core_start: usize,
    core_end: usize,
    layer_idx: usize,
) -> bool {
    passes < num_passes
        && pass_idx + 1 == passes
        && !is_p1_coda
        && core_end > core_start
        && layer_idx >= core_start
        && layer_idx < core_end
}

#[doc(hidden)]
#[inline]
pub fn is_dspark_replay_monolithic_eligible(
    is_verify: bool,
    capture_dspark: bool,
    compute_logits: bool,
    passes: usize,
    num_passes: usize,
    t_len: usize,
) -> bool {
    is_verify
        || (capture_dspark
            && !compute_logits
            && passes == num_passes
            && (1..=8).contains(&t_len))
}

#[doc(hidden)]
#[inline]
pub fn can_use_monolithic_chunk_graph(
    enforce_eager: bool,
    kv_dtype: KvCacheDtype,
    conv_bounds_empty: bool,
    mm_spans_empty: bool,
    mrope_2d_active: bool,
    is_verify: bool,
    passes: usize,
    num_passes: usize,
    prefill_graph_sizes: &[usize],
    t_len: usize,
) -> bool {
    !enforce_eager
        && matches!(
            kv_dtype,
            KvCacheDtype::Bf16
                | KvCacheDtype::Fp8
                | KvCacheDtype::Fp8E4m3
                | KvCacheDtype::Fp8E5m2
                | KvCacheDtype::Int8
        )
        && conv_bounds_empty
        && mm_spans_empty
        && !mrope_2d_active
        && (is_verify || (passes == num_passes && prefill_graph_sizes.contains(&t_len)))
}

/// Build `(dst_idx, src_idx)` scatter index pairs for a chunk-local `MmEmbedSpan` (#244).
/// Accurately maps chunk-straddling image spans via
/// `(seq_start + span.chunk_token_offset + k, span.mm_feature_offset + k)`.
#[doc(hidden)]
pub fn build_mm_scatter_index_pairs(
    seq_start: usize,
    span: &crate::inkling_engine::scheduler::MmEmbedSpan,
) -> Result<Vec<(i32, i32)>, String> {
    let mut pairs = Vec::with_capacity(span.len);
    for k in 0..span.len {
        let dst = seq_start
            .checked_add(span.chunk_token_offset)
            .and_then(|v| v.checked_add(k))
            .ok_or_else(|| "mm scatter dst index overflow".to_string())?;
        let src = span
            .mm_feature_offset
            .checked_add(k)
            .ok_or_else(|| "mm scatter src index overflow".to_string())?;
        let dst_i32 = i32::try_from(dst).map_err(|_| "mm scatter dst index > i32::MAX".to_string())?;
        let src_i32 = i32::try_from(src).map_err(|_| "mm scatter src index > i32::MAX".to_string())?;
        pairs.push((dst_i32, src_i32));
    }
    Ok(pairs)
}

#[cfg(feature = "native")]
struct MmScatterGroup {
    artifact: Arc<MmEncodedArtifact>,
    dst_indices: Vec<i32>,
    src_indices: Vec<i32>,
}

/// Per-KV-group LRU-evicting GPU slab mapper translating `KVCacheManager` `LogicalBlockId`s
/// into compact per-group GPU slab indices `[0, capacity)` while retaining APC cached blocks
/// across requests until evicted or reset (`#54, #72, #73, #76, #81, #85`).
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) struct GroupSlabMapper {
    capacity: usize,
    free_slabs: Vec<usize>,
    logical_to_slab: HashMap<u32, usize>,
    slab_to_logical: Vec<Option<u32>>,
    pin_counts: HashMap<u32, usize>,
    cow_pending_dsts: HashSet<u32>,
    swap_pending_dsts: HashSet<u32>,
    cow_protected_srcs: HashSet<u32>,
    lru_seq: HashMap<u32, u64>,
    lru_queue: VecDeque<(u32, u64)>,
    clock: u64,
    slot_tables: Vec<Vec<u32>>,
}

#[allow(dead_code)]
impl GroupSlabMapper {
    pub(crate) fn new(capacity: usize, max_slots: usize) -> Self {
        let cap = capacity.max(1);
        let free_slabs = (0..cap).rev().collect();
        Self {
            capacity: cap,
            free_slabs,
            logical_to_slab: HashMap::new(),
            slab_to_logical: vec![None; cap],
            pin_counts: HashMap::new(),
            cow_pending_dsts: HashSet::new(),
            swap_pending_dsts: HashSet::new(),
            cow_protected_srcs: HashSet::new(),
            lru_seq: HashMap::new(),
            lru_queue: VecDeque::new(),
            clock: 0,
            slot_tables: vec![Vec::new(); max_slots.max(1)],
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    #[allow(dead_code)]
    pub(crate) fn cached_count(&self) -> usize {
        self.logical_to_slab.len()
    }

    pub(crate) fn lookup_slab(&self, logical_bid: u32) -> Option<usize> {
        if logical_bid == NULL_BLOCK_ID {
            return None;
        }
        self.logical_to_slab.get(&logical_bid).copied()
    }

    pub(crate) fn slot_logical_table(&self, slot_id: usize) -> &[u32] {
        self.slot_tables
            .get(slot_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub(crate) fn set_cow_protected_src(&mut self, logical_bid: u32) {
        if logical_bid != NULL_BLOCK_ID {
            self.cow_protected_srcs.insert(logical_bid);
        }
    }

    pub(crate) fn clear_cow_protected_srcs(&mut self) {
        self.cow_protected_srcs.clear();
    }

    pub(crate) fn is_cow_pending(&self, logical_bid: u32) -> bool {
        self.cow_pending_dsts.contains(&logical_bid)
    }

    pub(crate) fn cow_pending_count(&self) -> usize {
        self.cow_pending_dsts.len()
    }

    pub(crate) fn is_swap_pending(&self, logical_bid: u32) -> bool {
        self.swap_pending_dsts.contains(&logical_bid)
    }

    pub(crate) fn swap_pending_count(&self) -> usize {
        self.swap_pending_dsts.len()
    }

    pub(crate) fn alloc_swap_in_unpinned(&mut self, logical_bid: u32) -> Result<usize, String> {
        let slab = self.alloc_or_touch_unpinned(logical_bid, None)?;
        if logical_bid != NULL_BLOCK_ID
            && self.pin_counts.get(&logical_bid).copied().unwrap_or(0) == 0
        {
            self.swap_pending_dsts.insert(logical_bid);
        }
        Ok(slab)
    }

    pub(crate) fn lru_resident_count(&self) -> usize {
        self.lru_seq.len()
    }

    pub(crate) fn queue_unpinned_to_lru(&mut self, logical_bid: u32) {
        if logical_bid == NULL_BLOCK_ID {
            return;
        }
        self.cow_pending_dsts.remove(&logical_bid);
        self.swap_pending_dsts.remove(&logical_bid);
        if self.pin_counts.get(&logical_bid).copied().unwrap_or(0) == 0
            && self.logical_to_slab.contains_key(&logical_bid)
            && !self.lru_seq.contains_key(&logical_bid)
        {
            self.clock += 1;
            let seq = self.clock;
            self.lru_seq.insert(logical_bid, seq);
            self.lru_queue.push_back((logical_bid, seq));
        }
    }

    fn evict_one_lru(
        &mut self,
        protected_bid: Option<u32>,
        extra_protected: Option<&HashSet<u32>>,
    ) -> Option<usize> {
        let mut skipped_protected: Vec<(u32, u64)> = Vec::new();
        let mut evicted_slab = None;
        while let Some((cand_bid, cand_gen)) = self.lru_queue.pop_front() {
            if self.lru_seq.get(&cand_bid).copied() != Some(cand_gen) {
                continue;
            }
            if self.pin_counts.get(&cand_bid).copied().unwrap_or(0) > 0 {
                self.lru_seq.remove(&cand_bid);
                continue;
            }
            if self.cow_pending_dsts.contains(&cand_bid)
                || self.swap_pending_dsts.contains(&cand_bid)
            {
                self.lru_seq.remove(&cand_bid);
                continue;
            }
            if Some(cand_bid) == protected_bid
                || extra_protected.is_some_and(|set| set.contains(&cand_bid))
                || self.cow_protected_srcs.contains(&cand_bid)
            {
                skipped_protected.push((cand_bid, cand_gen));
                continue;
            }
            self.lru_seq.remove(&cand_bid);
            if let Some(slab) = self.logical_to_slab.remove(&cand_bid) {
                self.slab_to_logical[slab] = None;
                evicted_slab = Some(slab);
                break;
            }
        }
        for item in skipped_protected.into_iter().rev() {
            self.lru_queue.push_front(item);
        }
        evicted_slab
    }

    fn alloc_or_touch_unpinned_with_protected(
        &mut self,
        logical_bid: u32,
        protected_bid: Option<u32>,
        extra_protected: Option<&HashSet<u32>>,
    ) -> Result<usize, String> {
        if let Some(&slab) = self.logical_to_slab.get(&logical_bid) {
            self.lru_seq.remove(&logical_bid);
            return Ok(slab);
        }
        let slab = if let Some(s) = self.free_slabs.pop() {
            s
        } else if let Some(s) = self.evict_one_lru(protected_bid, extra_protected) {
            s
        } else {
            return Err(format!(
                "Out of memory: GPU slab pool exhausted (capacity={}, active_pinned={}, cow_pending={}, swap_pending={})",
                self.capacity,
                self.pin_counts.len(),
                self.cow_pending_dsts.len(),
                self.swap_pending_dsts.len()
            ));
        };
        self.logical_to_slab.insert(logical_bid, slab);
        self.slab_to_logical[slab] = Some(logical_bid);
        Ok(slab)
    }

    fn alloc_or_touch_unpinned(
        &mut self,
        logical_bid: u32,
        protected_bid: Option<u32>,
    ) -> Result<usize, String> {
        self.alloc_or_touch_unpinned_with_protected(logical_bid, protected_bid, None)
    }

    fn pin_bid(&mut self, logical_bid: u32, protected_bid: Option<u32>) -> Result<usize, String> {
        let slab = self.alloc_or_touch_unpinned(logical_bid, protected_bid)?;
        self.cow_pending_dsts.remove(&logical_bid);
        self.swap_pending_dsts.remove(&logical_bid);
        let cnt = self.pin_counts.entry(logical_bid).or_insert(0);
        *cnt += 1;
        self.lru_seq.remove(&logical_bid);
        Ok(slab)
    }

    fn unpin_bid(&mut self, logical_bid: u32) {
        if logical_bid == NULL_BLOCK_ID {
            return;
        }
        let Some(cnt) = self.pin_counts.get_mut(&logical_bid) else {
            return;
        };
        if *cnt > 1 {
            *cnt -= 1;
        } else {
            self.pin_counts.remove(&logical_bid);
            self.cow_pending_dsts.remove(&logical_bid);
            self.swap_pending_dsts.remove(&logical_bid);
            if self.logical_to_slab.contains_key(&logical_bid) {
                self.clock += 1;
                let seq = self.clock;
                self.lru_seq.insert(logical_bid, seq);
                self.lru_queue.push_back((logical_bid, seq));
            }
        }
    }

    /// Resolve `(src_slab, dst_slab)` for a `CowCopyOp`, protecting `src_block`, `extra_protected`,
    /// and all pending CoW destinations (`cow_pending_dsts`) from eviction until `apply_slot_delta`
    /// attaches `dst_block` (#73). Runs BEFORE `block_table_deltas` in `launch_batch`.
    pub(crate) fn resolve_cow_pair_with_protected(
        &mut self,
        src_block: u32,
        dst_block: u32,
        extra_protected: Option<&HashSet<u32>>,
    ) -> Result<Option<(usize, usize)>, String> {
        let Some(src_slab) = self.lookup_slab(src_block) else {
            return Ok(None);
        };
        let dst_slab = self.alloc_or_touch_unpinned_with_protected(
            dst_block,
            Some(src_block),
            extra_protected,
        )?;
        if self.pin_counts.get(&dst_block).copied().unwrap_or(0) == 0 {
            self.cow_pending_dsts.insert(dst_block);
        }
        Ok(Some((src_slab, dst_slab)))
    }

    pub(crate) fn resolve_cow_pair(
        &mut self,
        src_block: u32,
        dst_block: u32,
    ) -> Result<Option<(usize, usize)>, String> {
        self.resolve_cow_pair_with_protected(src_block, dst_block, None)
    }

    /// Apply a `BlockTableDelta` for `slot_id` and return `(block_idx, phys_slab_or_neg1)` pairs (#54).
    pub(crate) fn apply_slot_delta(
        &mut self,
        slot_id: usize,
        full_reset: bool,
        new_len: usize,
        updates: &[(usize, u32)],
    ) -> Result<Vec<(usize, i32)>, String> {
        if slot_id >= self.slot_tables.len() {
            return Err(format!(
                "slot_id {} exceeds max_slots {}",
                slot_id,
                self.slot_tables.len()
            ));
        }
        let mut gpu_updates = Vec::with_capacity(updates.len() + if full_reset { 8 } else { 0 });

        if full_reset {
            let old = std::mem::take(&mut self.slot_tables[slot_id]);
            for (idx, bid) in old.into_iter().enumerate() {
                self.unpin_bid(bid);
                if idx >= new_len && bid != NULL_BLOCK_ID {
                    gpu_updates.push((idx, -1i32));
                }
            }
            self.slot_tables[slot_id].resize(new_len, NULL_BLOCK_ID);
            if new_len > 0 {
                let mut covered = vec![false; new_len];
                let mut n_covered = 0usize;
                for &(ui, _) in updates {
                    if ui < new_len && !covered[ui] {
                        covered[ui] = true;
                        n_covered += 1;
                    }
                }
                if n_covered < new_len {
                    for (idx, &is_cov) in covered.iter().enumerate() {
                        if !is_cov {
                            gpu_updates.push((idx, -1i32));
                        }
                    }
                }
            }
        } else if new_len < self.slot_tables[slot_id].len() {
            let old_len = self.slot_tables[slot_id].len();
            for idx in new_len..old_len {
                let bid = self.slot_tables[slot_id][idx];
                self.unpin_bid(bid);
                gpu_updates.push((idx, -1i32));
            }
            self.slot_tables[slot_id].truncate(new_len);
        }

        if self.slot_tables[slot_id].len() < new_len {
            self.slot_tables[slot_id].resize(new_len, NULL_BLOCK_ID);
        }

        for &(blk_idx, new_bid) in updates {
            if blk_idx >= self.slot_tables[slot_id].len() {
                self.slot_tables[slot_id].resize(blk_idx + 1, NULL_BLOCK_ID);
            }
            let old_bid = self.slot_tables[slot_id][blk_idx];
            if old_bid == new_bid {
                let phys = if new_bid == NULL_BLOCK_ID {
                    -1i32
                } else {
                    self.pin_bid(new_bid, None)? as i32
                };
                if old_bid != NULL_BLOCK_ID {
                    self.unpin_bid(old_bid);
                }
                gpu_updates.push((blk_idx, phys));
            } else {
                self.unpin_bid(old_bid);
                let phys = if new_bid == NULL_BLOCK_ID {
                    -1i32
                } else {
                    self.pin_bid(new_bid, None)? as i32
                };
                self.slot_tables[slot_id][blk_idx] = new_bid;
                gpu_updates.push((blk_idx, phys));
            }
        }

        Ok(gpu_updates)
    }

    /// Release active slot pins while retaining cached slabs in LRU for APC reuse (#85).
    pub(crate) fn release_slot(&mut self, slot_id: usize) {
        if slot_id >= self.slot_tables.len() {
            return;
        }
        let old = std::mem::take(&mut self.slot_tables[slot_id]);
        for bid in old {
            self.unpin_bid(bid);
        }
    }

    /// Evict all unpinned non-CoW-pending, non-CoW-source-protected cached slabs on `reset_prefix_cache` (#91).
    /// Live `Waiting` CoW children retain `ref_count > 0` or `cow_src_pins > 0` in `KVCacheManager`
    /// across reset, protect pending `src_block`s via `cow_protected_srcs`, and track pre-copied
    /// slabs in `cow_pending_dsts`, while abandoned CoW slabs are reclaimed via
    /// `release_pending_blocks` -> `queue_unpinned_to_lru`.
    pub(crate) fn reset_prefix_cache(&mut self) -> usize {
        let mut removed = 0usize;
        let keys: Vec<u32> = self.logical_to_slab.keys().copied().collect();
        for bid in keys {
            if self.pin_counts.get(&bid).copied().unwrap_or(0) == 0
                && !self.cow_pending_dsts.contains(&bid)
                && !self.swap_pending_dsts.contains(&bid)
                && !self.cow_protected_srcs.contains(&bid)
            {
                if let Some(slab) = self.logical_to_slab.remove(&bid) {
                    self.slab_to_logical[slab] = None;
                    self.lru_seq.remove(&bid);
                    self.free_slabs.push(slab);
                    removed += 1;
                }
            }
        }
        self.lru_queue
            .retain(|(bid, gen)| self.lru_seq.get(bid).copied() == Some(*gen));
        removed
    }
}

/// LRU slab mapper for `ShortConv1DState` snapshots keyed by `PhysicalPageId.0` (#87).
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) struct ConvSlabMapper {
    inner: GroupSlabMapper,
}

#[allow(dead_code)]
impl ConvSlabMapper {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            inner: GroupSlabMapper::new(capacity, 1),
        }
    }

    pub(crate) fn get_or_alloc_for_capture(&mut self, pages: &[PhysicalPageId]) -> Result<usize, String> {
        let key = pages.first().map(|p| p.0).unwrap_or(0);
        let slab = self.inner.alloc_or_touch_unpinned(key, None)?;
        self.inner.clock += 1;
        let seq = self.inner.clock;
        self.inner.lru_seq.insert(key, seq);
        self.inner.lru_queue.push_back((key, seq));
        Ok(slab)
    }

    pub(crate) fn lookup_for_restore(&mut self, pages: &[PhysicalPageId]) -> Option<usize> {
        let key = pages.first().map(|p| p.0)?;
        let slab = self.inner.lookup_slab(key)?;
        self.inner.clock += 1;
        let seq = self.inner.clock;
        self.inner.lru_seq.insert(key, seq);
        self.inner.lru_queue.push_back((key, seq));
        Some(slab)
    }

    pub(crate) fn reset_prefix_cache(&mut self) {
        let _ = self.inner.reset_prefix_cache();
    }
}

/// Result of VRAM profiling (`#97`).
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramProfileResult {
    pub total_pages: usize,
    pub per_group_blocks: usize,
    pub full_blocks: usize,
    pub swa_blocks: usize,
    pub conv_blocks: usize,
    pub dspark_blocks: usize,
    pub page_size_bytes: usize,
    pub available_kv_bytes: usize,
}

/// Return any unpinned slabs allocated during a failed `swap_in_blocks` to `lru_queue`.
#[allow(dead_code)]
pub(crate) fn unwind_swap_in_slabs(mappers: &mut [GroupSlabMapper], allocated_bids: &[(usize, u32)]) {
    for &(gid, bid) in allocated_bids {
        if let Some(m) = mappers.get_mut(gid) {
            m.queue_unpinned_to_lru(bid);
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConvBoundaryCapture {
    pub seq_start: i32,
    pub rel_end: i32,
    pub slot_id: i32,
    pub slab: i32,
}

#[allow(dead_code)]
pub(crate) type ConvBoundarySpec<'a> = (
    usize,
    usize,
    usize,
    usize,
    &'a [(usize, crate::inkling_engine::paged_kv::BlockHash, Vec<PhysicalPageId>)],
);

#[allow(dead_code)]
pub(crate) fn build_conv_boundary_captures<F>(
    chunks: &[ConvBoundarySpec<'_>],
    alloc_slab: &mut F,
    captured_pages: &mut HashSet<u32>,
) -> Vec<ConvBoundaryCapture>
where
    F: FnMut(&[PhysicalPageId]) -> Option<usize>,
{
    let mut out = Vec::new();
    let mut seen_slabs = HashSet::new();
    for &(seq_start, chunk_start_pos, chunk_len, slot_id, boundaries) in chunks {
        for (boundary_toks, _hash, pages) in boundaries {
            let rel_end = boundary_toks.saturating_sub(chunk_start_pos);
            if rel_end == 0 || rel_end > chunk_len {
                continue;
            }
            if pages.first().is_some_and(|p| captured_pages.contains(&p.0)) {
                continue;
            }
            if let Some(slab) = alloc_slab(pages) {
                if !seen_slabs.insert(slab) {
                    continue;
                }
                if let Some(first_page) = pages.first() {
                    captured_pages.insert(first_page.0);
                }
                out.push(ConvBoundaryCapture {
                    seq_start: seq_start as i32,
                    rel_end: rel_end as i32,
                    slot_id: slot_id as i32,
                    slab: slab as i32,
                });
            }
        }
    }
    out
}

#[cfg_attr(not(feature = "native"), allow(dead_code))]
pub(crate) fn can_dspark_b1_step(
    b_len: usize,
    num_steps: usize,
    run_loopcd: bool,
    has_dspark: bool,
    _draft_k: usize,
    kv_block_tokens: usize,
    return_chosen_logprob: bool,
    forced_token: Option<i32>,
    banned_ids_empty: bool,
    _temperature: f32,
    slot_id: usize,
    pos: usize,
    dspark_ctx_pos_by_slot: &[usize],
    dspark_aux_ready_slot: Option<usize>,
) -> bool {
    if b_len != 1
        || num_steps != 1
        || run_loopcd
        || !has_dspark
        || kv_block_tokens == 0
        || return_chosen_logprob
        || forced_token.is_some()
        || !banned_ids_empty
    {
        return false;
    }
    dspark_ctx_pos_by_slot.get(slot_id).copied() == Some(pos)
        && dspark_aux_ready_slot == Some(slot_id)
}

/// Unified batch-invariant decode RNG `step_pos` (`#187`): `d.pos + 1` (`= seq.tokens.len()`),
/// matching `Path C` and `EngineCore` while avoiding collision with prefill `step_pos = prompt_len`.
pub fn unified_decode_rng_step_pos(pos: usize) -> usize {
    pos.saturating_add(1)
}

/// Unified batch-invariant speculative decode RNG `step_pos` (`#187`) at draft/verify offset `offset`.
pub fn unified_spec_decode_rng_step_pos(pos: usize, offset: usize) -> usize {
    unified_decode_rng_step_pos(pos).saturating_add(offset)
}

/// Compute unified `total_pages` and per-group GPU slab counts from VRAM telemetry (#97),
/// accounting for DSpark BF16 KV caches even when target KV uses 1-byte FP8/INT8 storage,
/// and decoupling FullAttention / SWA / ShortConv1D slab pools when VRAM permits 1M+ context.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn compute_vram_kv_budget(
    free_vram: usize,
    total_vram: usize,
    gpu_mem_util: f64,
    activation_overhead: usize,
    cfg: &InklingConfig,
    block_size: usize,
    kv_dtype: KvCacheDtype,
    enable_dspark: bool,
) -> Result<VramProfileResult, String> {
    compute_vram_kv_budget_with_max_seqs(
        free_vram,
        total_vram,
        gpu_mem_util,
        activation_overhead,
        cfg,
        block_size,
        kv_dtype,
        enable_dspark,
        8,
    )
}

/// Variant of `compute_vram_kv_budget` parameterized by `max_num_seqs` for decoupled SWA sizing.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn compute_vram_kv_budget_with_max_seqs(
    free_vram: usize,
    total_vram: usize,
    gpu_mem_util: f64,
    activation_overhead: usize,
    cfg: &InklingConfig,
    block_size: usize,
    kv_dtype: KvCacheDtype,
    enable_dspark: bool,
    max_num_seqs: usize,
) -> Result<VramProfileResult, String> {
    let probe = KVCacheConfig::from_inkling_config(
        cfg,
        block_size,
        kv_dtype,
        enable_dspark,
        true,
        PrefixHashAlgo::Sha256,
        1,
    )?;
    let sum_ppb: usize = probe
        .groups
        .iter()
        .map(|g| g.pages_per_block)
        .sum::<usize>()
        .max(1);
    let min_bytes = sum_ppb.saturating_mul(probe.page_size_bytes);
    // DSpark7Drafter always allocates BF16 (2 bytes/elem) KV caches even when target KV is FP8/INT8.
    let extra_dspark_bytes: usize = if enable_dspark {
        probe
            .groups
            .iter()
            .filter_map(|g| match &g.kind {
                KvGroupKind::DSparkDraft {
                    num_layers,
                    num_kv_heads,
                    head_dim,
                    ..
                } => {
                    let bf16_raw = num_layers
                        .saturating_mul(2)
                        .saturating_mul(block_size)
                        .saturating_mul((*num_kv_heads).max(1))
                        .saturating_mul((*head_dim).max(1))
                        .saturating_mul(2);
                    Some(bf16_raw.saturating_sub(g.aligned_block_bytes))
                }
                _ => None,
            })
            .sum()
    } else {
        0
    };
    let effective_block_bytes = min_bytes.saturating_add(extra_dspark_bytes).max(1);
    let budget = compute_unified_pages_from_vram(
        free_vram,
        total_vram,
        gpu_mem_util,
        activation_overhead,
        probe.page_size_bytes,
    )?;
    if budget.total_pages < sum_ppb || budget.available_bytes < effective_block_bytes {
        return Err(format!(
            "VRAM budget {} B ({} pages) too small for 1 block across all KV groups ({} B)",
            budget.available_bytes, budget.total_pages, effective_block_bytes
        ));
    }
    let per_group_blocks = (budget.available_bytes / effective_block_bytes).max(1);

    let full_group = probe
        .groups
        .iter()
        .find(|g| matches!(g.kind, KvGroupKind::FullAttention));
    let swa_group = probe
        .groups
        .iter()
        .find(|g| matches!(g.kind, KvGroupKind::SlidingWindowAttention { .. }));
    let conv_group = probe
        .groups
        .iter()
        .find(|g| matches!(g.kind, KvGroupKind::ShortConv1DState { .. }));
    let dspark_group = probe
        .groups
        .iter()
        .find(|g| matches!(g.kind, KvGroupKind::DSparkDraft { .. }));

    let mut full_blocks = per_group_blocks;
    let mut swa_blocks = per_group_blocks;
    let mut conv_blocks = if conv_group.is_some() {
        per_group_blocks
    } else {
        0
    };
    let mut dspark_blocks = if dspark_group.is_some() {
        per_group_blocks
    } else {
        0
    };
    let mut total_pages = if extra_dspark_bytes > 0 {
        per_group_blocks.saturating_mul(sum_ppb)
    } else {
        budget.total_pages
    };

    if let (Some(fg), Some(sg)) = (full_group, swa_group) {
        let swa_window = match sg.kind {
            KvGroupKind::SlidingWindowAttention { window_size } => window_size,
            _ => 1,
        };
        let target_swa = max_num_seqs
            .max(1)
            .saturating_mul(swa_window / block_size.max(1) + 4)
            .saturating_add(2048)
            .clamp(2560, 4096)
            .min(per_group_blocks.max(1));
        let target_conv = if conv_group.is_some() {
            1024usize.min(per_group_blocks.max(1))
        } else {
            0
        };
        let swa_vram = target_swa.saturating_mul(sg.aligned_block_bytes);
        let conv_vram = conv_group.map_or(0, |cg| target_conv.saturating_mul(cg.aligned_block_bytes));
        let fixed_vram = swa_vram.saturating_add(conv_vram);
        let full_block_bytes = fg.aligned_block_bytes;
        let dspark_block_bytes = if enable_dspark {
            dspark_group.map_or(0, |dg| dg.aligned_block_bytes.saturating_add(extra_dspark_bytes))
        } else {
            0
        };
        let full_plus_dspark_bytes = full_block_bytes.saturating_add(dspark_block_bytes);

        if full_plus_dspark_bytes > 0 && budget.available_bytes > fixed_vram.saturating_mul(2) {
            let rem_bytes = budget.available_bytes.saturating_sub(fixed_vram);
            let decoupled_full = (rem_bytes / full_plus_dspark_bytes).max(per_group_blocks);
            full_blocks = decoupled_full;
            swa_blocks = target_swa;
            conv_blocks = target_conv;
            dspark_blocks = if dspark_group.is_some() {
                decoupled_full
            } else {
                0
            };
            let decoupled_pages = full_blocks
                .saturating_mul(fg.pages_per_block)
                .saturating_add(swa_blocks.saturating_mul(sg.pages_per_block))
                .saturating_add(
                    conv_group.map_or(0, |cg| conv_blocks.saturating_mul(cg.pages_per_block)),
                )
                .saturating_add(
                    dspark_group.map_or(0, |dg| dspark_blocks.saturating_mul(dg.pages_per_block)),
                );
            total_pages = decoupled_pages.min(budget.total_pages).max(sum_ppb);
        }
    }

    Ok(VramProfileResult {
        total_pages,
        per_group_blocks,
        full_blocks,
        swa_blocks,
        conv_blocks,
        dspark_blocks,
        page_size_bytes: probe.page_size_bytes,
        available_kv_bytes: budget.available_bytes,
    })
}

/// Pure-Rust exact FP32 `log_softmax` + top-K reference helper matching `spark_plug_beam_log_softmax_topk_bf16` (#58).
#[allow(dead_code)]
pub(crate) fn beam_log_softmax_topk_ref(
    logits_f32: &[f32],
    chosen_tok: Option<u32>,
    top_k: usize,
) -> (f64, Vec<(u32, f64)>) {
    if logits_f32.is_empty() {
        return (0.0, Vec::new());
    }
    let row_max = logits_f32
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f64 = logits_f32
        .iter()
        .map(|&v| ((v - row_max) as f64).exp())
        .sum();
    let log_z = (row_max as f64) + sum_exp.max(1e-30).ln();
    let chosen_lp = chosen_tok
        .and_then(|t| logits_f32.get(t as usize))
        .map(|&v| (v as f64) - log_z)
        .unwrap_or(0.0);

    let mut ranked: Vec<(u32, f64)> = logits_f32
        .iter()
        .enumerate()
        .map(|(id, &v)| (id as u32, (v as f64) - log_z))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(top_k.min(ranked.len()));
    (chosen_lp, ranked)
}

#[cfg(feature = "native")]
const MAX_BATCH_TOKENS: usize = 128;

// ============================================================================
// GPU DeviceBuf & Engine Implementation (#[cfg(feature = "native")])
// ============================================================================

#[cfg(feature = "native")]
pub struct DeviceBuf {
    lib: Arc<KernelLibrary>,
    ptr: *mut std::ffi::c_void,
    pub bytes: usize,
    vmm: Option<(Arc<CuMemAllocator>, String)>,
}

#[cfg(feature = "native")]
unsafe impl Send for DeviceBuf {}
#[cfg(feature = "native")]
unsafe impl Sync for DeviceBuf {}

#[cfg(feature = "native")]
impl DeviceBuf {
    pub fn alloc(lib: Arc<KernelLibrary>, bytes: usize) -> Result<Self, String> {
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { (lib.cuda_malloc)(&mut ptr, bytes.max(16)) };
        if rc != 0 || ptr.is_null() {
            return Err(format!("spark_plug_cuda_malloc({}) failed with rc={}", bytes, rc));
        }
        Ok(Self {
            lib,
            ptr,
            bytes,
            vmm: None,
        })
    }

    pub fn alloc_vmm(
        lib: Arc<KernelLibrary>,
        allocator: Arc<CuMemAllocator>,
        name: impl Into<String>,
        bytes: usize,
        offload_on_sleep: bool,
    ) -> Result<Self, String> {
        let name = name.into();
        let alloc_bytes = bytes.max(16);
        let va = allocator.alloc(&name, alloc_bytes, offload_on_sleep)?;
        if va == 0 {
            return Err(format!("CuMemAllocator::alloc({}) returned 0", name));
        }
        Ok(Self {
            lib,
            ptr: va as usize as *mut std::ffi::c_void,
            bytes: alloc_bytes,
            vmm: Some((allocator, name)),
        })
    }

    pub fn from_host(lib: Arc<KernelLibrary>, data: &[u8]) -> Result<Self, String> {
        let buf = Self::alloc(lib.clone(), data.len())?;
        if !data.is_empty() {
            let rc = unsafe {
                (lib.cuda_h2d)(
                    buf.ptr,
                    data.as_ptr() as *const std::ffi::c_void,
                    data.len(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("spark_plug_cuda_h2d({}) failed with rc={}", data.len(), rc));
            }
        }
        Ok(buf)
    }

    pub fn from_host_vmm(
        lib: Arc<KernelLibrary>,
        allocator: Arc<CuMemAllocator>,
        name: impl Into<String>,
        data: &[u8],
        offload_on_sleep: bool,
    ) -> Result<Self, String> {
        let buf = Self::alloc_vmm(lib.clone(), allocator, name, data.len(), offload_on_sleep)?;
        if !data.is_empty() {
            let rc = unsafe {
                (lib.cuda_h2d)(
                    buf.ptr,
                    data.as_ptr() as *const std::ffi::c_void,
                    data.len(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("spark_plug_cuda_h2d({}) failed with rc={}", data.len(), rc));
            }
        }
        Ok(buf)
    }

    /// Refresh virtual address pointer after `CuMemAllocator::wake_up()` (#220).
    /// Returns `Ok(true)` if the backing virtual address changed.
    pub fn refresh_vmm_ptr(&mut self) -> Result<bool, String> {
        let Some((ref alloc, ref name)) = self.vmm else {
            return Ok(false);
        };
        let va = alloc
            .vaddr_of(name)
            .ok_or_else(|| format!("VMM buffer '{}' missing after wake_up", name))?;
        let new_ptr = va as usize as *mut std::ffi::c_void;
        let changed = new_ptr != self.ptr;
        self.ptr = new_ptr;
        Ok(changed)
    }

    pub fn zero(&mut self) -> Result<(), String> {
        let rc = unsafe { (self.lib.cuda_memset_zero)(self.ptr, self.bytes, std::ptr::null_mut()) };
        if rc != 0 {
            return Err(format!(
                "spark_plug_cuda_memset_zero({}) failed with rc={}",
                self.bytes, rc
            ));
        }
        Ok(())
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() > self.bytes {
            return Err(format!(
                "copy_to_host overflow: {} > {}",
                dst.len(),
                self.bytes
            ));
        }
        let rc = unsafe {
            (self.lib.cuda_d2h)(
                dst.as_mut_ptr() as *mut std::ffi::c_void,
                self.ptr,
                dst.len(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(format!("spark_plug_cuda_d2h({}) failed with rc={}", dst.len(), rc));
        }
        let s = unsafe { (self.lib.cuda_sync)() };
        if s != 0 {
            return Err(format!("spark_plug_cuda_sync failed with rc={}", s));
        }
        Ok(())
    }

    pub fn as_ptr(&self) -> *const std::ffi::c_void {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut std::ffi::c_void {
        self.ptr
    }
}

#[cfg(feature = "native")]
impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if let Some((alloc, name)) = self.vmm.take() {
            let _ = alloc.free(&name);
            self.ptr = std::ptr::null_mut();
            return;
        }
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.lib.cuda_free)(self.ptr);
            }
        }
    }
}

#[cfg(feature = "native")]
struct ControllerWeights {
    down: DeviceBuf,
    gain: DeviceBuf,
    forget: DeviceBuf,
}

#[cfg(feature = "native")]
struct LoopControllers {
    attn: ControllerWeights,
    k: ControllerWeights,
    v: ControllerWeights,
    mlp: ControllerWeights,
}

#[cfg(feature = "native")]
enum MoeWeights {
    Nvfp4 {
        w13: DeviceBuf,
        w13_scale: DeviceBuf,
        w13_scale_swizzled: Option<DeviceBuf>,
        w13_amax: DeviceBuf,
        w13_denom: f32,
        w2: DeviceBuf,
        w2_scale: DeviceBuf,
        w2_scale_swizzled: Option<DeviceBuf>,
        w2_amax: DeviceBuf,
        w2_denom: f32,
    },
    Mxfp8 {
        w13: DeviceBuf,
        w13_scale: DeviceBuf,
        w13_scale_swizzled: Option<DeviceBuf>,
        w2: DeviceBuf,
        w2_scale: DeviceBuf,
        w2_scale_swizzled: Option<DeviceBuf>,
    },
    Fp8 {
        w13: DeviceBuf,
        w13_scale: DeviceBuf,
        w2: DeviceBuf,
        w2_scale: DeviceBuf,
        granularity: ScaleGranularity,
    },
    Bf16 {
        w13: DeviceBuf,
        w2: DeviceBuf,
    },
}

#[cfg(feature = "native")]
impl MoeWeights {
    fn has_swizzled_scales(&self) -> bool {
        match self {
            Self::Nvfp4 {
                w13_scale_swizzled,
                w2_scale_swizzled,
                ..
            } => w13_scale_swizzled.is_some() && w2_scale_swizzled.is_some(),
            Self::Mxfp8 {
                w13_scale_swizzled,
                w2_scale_swizzled,
                ..
            } => w13_scale_swizzled.is_some() && w2_scale_swizzled.is_some(),
            Self::Fp8 { .. } | Self::Bf16 { .. } => false,
        }
    }

    fn quant_kind_i32(&self) -> i32 {
        match self {
            Self::Nvfp4 { .. } => MOE_QUANT_KIND_NVFP4,
            Self::Mxfp8 { .. } => MOE_QUANT_KIND_MXFP8,
            Self::Fp8 { granularity, .. } => match granularity {
                ScaleGranularity::Block2D(_) => MOE_QUANT_KIND_FP8_BLOCK128,
                _ => MOE_QUANT_KIND_FP8_SCALED_MM,
            },
            Self::Bf16 { .. } => MOE_QUANT_KIND_BF16,
        }
    }
}

#[cfg(feature = "native")]
struct LayerWeights {
    is_local: bool,
    q_norm: DeviceBuf,
    k_norm: Option<DeviceBuf>,
    v_norm: Option<DeviceBuf>,
    mlp_norm: DeviceBuf,
    wq: QuantizedLinearWeight,
    wk: QuantizedLinearWeight,
    wv: QuantizedLinearWeight,
    wr: QuantizedLinearWeight,
    gate_attn: QuantizedLinearWeight,
    attn_sink_proj: QuantizedLinearWeight,
    wo: QuantizedLinearWeight,
    q_l2_scale: DeviceBuf,
    rel_l2_scale: DeviceBuf,
    rel_logits_proj: DeviceBuf,
    k_sconv: DeviceBuf,
    v_sconv: DeviceBuf,
    k_sconv_dyn: Option<DeviceBuf>,
    v_sconv_dyn: Option<DeviceBuf>,
    attn_sconv: DeviceBuf,
    mlp_sconv: DeviceBuf,
    router_w: DeviceBuf,
    router_bias: DeviceBuf,
    controllers: Option<LoopControllers>,
    moe: MoeWeights,
}

#[cfg(feature = "native")]
use crate::config::effective_hf_token;

#[cfg(feature = "native")]
fn load_tensor_async(
    reader: &UnifiedWeightReader,
    lib: &Arc<KernelLibrary>,
    uploader: &mut AsyncWeightUploader,
    name: &str,
) -> Result<DeviceBuf, String> {
    let data = reader
        .tensor_bytes(name)
        .map_err(|e| format!("read {}: {}", name, e))?;
    let mut buf = DeviceBuf::alloc(lib.clone(), data.len())?;
    uploader.upload_slice(buf.as_mut_ptr(), data.as_slice())?;
    Ok(buf)
}

#[cfg(feature = "native")]
fn load_opt_tensor_async(
    reader: &UnifiedWeightReader,
    lib: &Arc<KernelLibrary>,
    uploader: &mut AsyncWeightUploader,
    name: &str,
) -> Result<Option<DeviceBuf>, String> {
    if reader.contains_tensor(name) {
        Ok(Some(load_tensor_async(reader, lib, uploader, name)?))
    } else {
        Ok(None)
    }
}

#[cfg(feature = "native")]
fn assert_f32_spine_dtype(reader: &UnifiedWeightReader, name: &str) -> Result<(), String> {
    let meta = reader
        .tensor_meta(name)
        .ok_or_else(|| format!("FP32 spine tensor not found: {}", name))?;
    if meta.dtype != WeightDtype::F32 {
        return Err(format!(
            "FP32 spine tensor '{}' has dtype {:?} (expected WeightDtype::F32); refusing unchecked *const f32 cast (re-export checkpoint preserving FP32 spine)",
            name, meta.dtype
        ));
    }
    Ok(())
}

#[cfg(feature = "native")]
fn load_f32_spine_tensor_async(
    reader: &UnifiedWeightReader,
    lib: &Arc<KernelLibrary>,
    uploader: &mut AsyncWeightUploader,
    name: &str,
) -> Result<DeviceBuf, String> {
    assert_f32_spine_dtype(reader, name)?;
    load_tensor_async(reader, lib, uploader, name)
}

#[cfg(feature = "native")]
fn load_opt_f32_spine_tensor_async(
    reader: &UnifiedWeightReader,
    lib: &Arc<KernelLibrary>,
    uploader: &mut AsyncWeightUploader,
    name: &str,
) -> Result<Option<DeviceBuf>, String> {
    if reader.contains_tensor(name) {
        Ok(Some(load_f32_spine_tensor_async(reader, lib, uploader, name)?))
    } else {
        Ok(None)
    }
}

#[cfg(feature = "native")]
fn load_controller_async(
    reader: &UnifiedWeightReader,
    lib: &Arc<KernelLibrary>,
    uploader: &mut AsyncWeightUploader,
    prefix: &str,
) -> Result<ControllerWeights, String> {
    Ok(ControllerWeights {
        down: load_tensor_async(reader, lib, uploader, &format!("{}.down_weight", prefix))?,
        gain: load_tensor_async(reader, lib, uploader, &format!("{}.gain_weight", prefix))?,
        forget: load_tensor_async(reader, lib, uploader, &format!("{}.forget_weight", prefix))?,
    })
}

#[cfg(feature = "native")]
fn load_sconv_weight_async(
    reader: &UnifiedWeightReader,
    lib: &Arc<KernelLibrary>,
    uploader: &mut AsyncWeightUploader,
    prefix: &str,
    k_conv: usize,
) -> Result<DeviceBuf, String> {
    let w_key = format!("{}.weight", prefix);
    if reader.contains_tensor(&w_key) {
        return load_tensor_async(reader, lib, uploader, &w_key);
    }
    let sw_key = format!("{}.static_w", prefix);
    let data = reader
        .tensor_bytes(&sw_key)
        .map_err(|e| format!("read {}: {}", sw_key, e))?;
    let raw = data.as_slice();
    let kc = k_conv.max(1);
    let d = raw.len() / (kc * 2);
    let mut trans = vec![0u8; raw.len()];
    for k in 0..kc {
        for c in 0..d {
            let src = (k * d + c) * 2;
            let dst = (c * kc + (kc - 1 - k)) * 2;
            trans[dst] = raw[src];
            trans[dst + 1] = raw[src + 1];
        }
    }
    let mut buf = DeviceBuf::alloc(lib.clone(), trans.len())?;
    uploader.upload_slice(buf.as_mut_ptr(), &trans)?;
    Ok(buf)
}

#[cfg(feature = "native")]
fn read_scalar_f32(reader: &UnifiedWeightReader, name: &str, default_val: f32) -> f32 {
    if let Ok(data) = reader.tensor_bytes(name) {
        let bytes = data.as_slice();
        if bytes.len() >= 4 {
            return f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        }
    }
    default_val
}

/// Guard helper checking whether a scale tensor's element size supports `CutlassSfAtom` swizzle (`#117`, `#118`).
#[cfg(feature = "native")]
pub fn should_swizzle_scale_elem_bytes(elem_bytes: usize, swizzle_fmt: SwizzleFormat) -> bool {
    elem_bytes == 1
        && matches!(
            swizzle_fmt,
            SwizzleFormat::CutlassSfAtomNvfp4 | SwizzleFormat::CutlassSfAtomMxfp8
        )
}

#[cfg(feature = "native")]
fn build_swizzled_moe_scale(
    reader: &UnifiedWeightReader,
    lib: &Arc<KernelLibrary>,
    uploader: &mut AsyncWeightUploader,
    scale_key: &str,
    linear_scale: &DeviceBuf,
    swizzle_fmt: SwizzleFormat,
) -> Result<Option<DeviceBuf>, String> {
    if swizzle_fmt == SwizzleFormat::Identity {
        return Ok(None);
    }
    let Some(meta) = reader.tensor_meta(scale_key) else {
        return Ok(None);
    };
    if !should_swizzle_scale_elem_bytes(meta.dtype.elem_bytes(), swizzle_fmt) {
        return Ok(None);
    }
    let (num_experts, rows, k_blocks) = match meta.shape.as_slice() {
        [e, r, kb] => (*e, *r, *kb),
        [r, kb] => (1usize, *r, *kb),
        _ => return Ok(None),
    };
    if num_experts == 0 || rows == 0 || k_blocks == 0 {
        return Ok(None);
    }
    uploader.sync_pending()?;
    let swizzled_bytes = swizzled_scale_len(num_experts, rows, k_blocks)?;
    let mut dst = DeviceBuf::alloc(lib.clone(), swizzled_bytes)?;
    let gpu_ok = match swizzle_fmt {
        SwizzleFormat::CutlassSfAtomNvfp4 if lib.swizzle_scales_nvfp4.is_some() => {
            unsafe {
                lib.swizzle_scales_nvfp4(
                    linear_scale.as_ptr(),
                    dst.as_mut_ptr(),
                    num_experts,
                    rows,
                    k_blocks,
                    std::ptr::null_mut(),
                )?;
                let _ = (lib.cuda_sync)();
            }
            true
        }
        SwizzleFormat::CutlassSfAtomMxfp8 if lib.swizzle_scales_mxfp8.is_some() => {
            unsafe {
                lib.swizzle_scales_mxfp8(
                    linear_scale.as_ptr(),
                    dst.as_mut_ptr(),
                    num_experts,
                    rows,
                    k_blocks,
                    std::ptr::null_mut(),
                )?;
                let _ = (lib.cuda_sync)();
            }
            true
        }
        _ => false,
    };
    if !gpu_ok {
        let raw = reader
            .tensor_bytes(scale_key)
            .map_err(|e| format!("read {} for CPU swizzle: {}", scale_key, e))?;
        let swizzled_host = match swizzle_fmt {
            SwizzleFormat::CutlassSfAtomNvfp4 => {
                swizzle_nvfp4_scales(raw.as_slice(), num_experts, rows, k_blocks)?
            }
            SwizzleFormat::CutlassSfAtomMxfp8 => {
                swizzle_mxfp8_scales(raw.as_slice(), num_experts, rows, k_blocks)?
            }
            SwizzleFormat::Identity => unreachable!(),
        };
        uploader.upload_slice(dst.as_mut_ptr(), &swizzled_host)?;
    }
    Ok(Some(dst))
}

#[cfg(feature = "native")]
#[allow(clippy::too_many_arguments)]
fn load_quantized_linear_async(
    reader: &UnifiedWeightReader,
    lib: &Arc<KernelLibrary>,
    uploader: &mut AsyncWeightUploader,
    gpu_arch: &GpuArchInfo,
    quant_cfg: &QuantizationConfig,
    prefix: &str,
    default_out: usize,
    default_in: usize,
) -> Result<QuantizedLinearWeight, String> {
    let weight_key = [
        format!("{}.weight", prefix),
        format!("{}_packed_u8", prefix),
        format!("{}_weight", prefix),
    ]
    .into_iter()
    .find(|k| reader.contains_tensor(k))
    .unwrap_or_else(|| format!("{}.weight", prefix));

    let meta = reader
        .tensor_meta(&weight_key)
        .ok_or_else(|| format!("tensor not found: {}", weight_key))?;
    let weight = load_tensor_async(reader, lib, uploader, &weight_key)?;
    let bias = load_opt_tensor_async(reader, lib, uploader, &format!("{}.bias", prefix))?;

    let scheme = quant_cfg.scheme_for_module(&weight_key);
    let is_float = matches!(
        meta.dtype,
        WeightDtype::BF16 | WeightDtype::F16 | WeightDtype::F32
    );
    if is_float
        || (scheme.method == QuantMethod::None
            && !matches!(
                meta.dtype,
                WeightDtype::U8 | WeightDtype::F8E4M3 | WeightDtype::F8E5M2
            ))
    {
        let out_f = meta.shape.first().copied().unwrap_or(default_out);
        let in_f = meta.shape.get(1).copied().unwrap_or(default_in);
        let mut qlw = QuantizedLinearWeight::from_bf16(out_f, in_f, weight);
        qlw.bias = bias;
        return Ok(qlw);
    }

    let scale_key = [
        format!("{}.weight_scale", prefix),
        format!("{}_scale_fp8", weight_key),
        format!("{}_scale", weight_key),
        format!("{}.weight_scale_inv", prefix),
        format!("{}.scale", prefix),
    ]
    .into_iter()
    .find(|k| reader.contains_tensor(k));

    let scale = match scale_key.as_deref() {
        Some(sk) => Some(load_tensor_async(reader, lib, uploader, sk)?),
        None => None,
    };

    if meta.dtype == WeightDtype::U8
        || (scheme.method == QuantMethod::ModelOptNvfp4
            && !matches!(meta.dtype, WeightDtype::F8E4M3 | WeightDtype::F8E5M2))
    {
        let out_f = meta.shape.first().copied().unwrap_or(default_out);
        let in_f = meta
            .shape
            .get(1)
            .copied()
            .map(|p| if meta.dtype == WeightDtype::U8 { p * 2 } else { p })
            .unwrap_or(default_in);
        let swizzle_fmt = SwizzleFormat::for_arch(QuantMethod::ModelOptNvfp4, gpu_arch);
        let scale_swizzled = match (scale_key.as_deref(), scale.as_ref()) {
            (Some(sk), Some(sb)) => {
                build_swizzled_moe_scale(reader, lib, uploader, sk, sb, swizzle_fmt)?
            }
            _ => None,
        };
        let amax_key = [
            format!("{}_amax_f32", weight_key),
            format!("{}_amax", weight_key),
            format!("{}.weight_amax", prefix),
        ]
        .into_iter()
        .find(|k| reader.contains_tensor(k));
        let weight_amax = match amax_key.as_deref() {
            Some(ak) => Some(load_tensor_async(reader, lib, uploader, ak)?),
            None => None,
        };
        let outer_denom = if reader.contains_tensor(&format!("{}_denom_f32", weight_key)) {
            read_scalar_f32(reader, &format!("{}_denom_f32", weight_key), 2688.0)
        } else {
            read_scalar_f32(
                reader,
                &format!("{}_outer_scale_denominator", weight_key),
                2688.0,
            )
        };
        let swizzled = scale_swizzled.is_some();
        return Ok(QuantizedLinearWeight {
            kind: LinearQuantKind::Nvfp4 { swizzled },
            out_features: out_f,
            in_features: in_f,
            weight,
            scale,
            scale_swizzled,
            weight_amax,
            outer_denom,
            bias,
        });
    }

    let out_f = meta.shape.first().copied().unwrap_or(default_out);
    let in_f = meta.shape.get(1).copied().unwrap_or(default_in);
    let scale_meta = scale_key.as_deref().and_then(|sk| reader.tensor_meta(sk));
    let is_mxfp8 = scheme.method == QuantMethod::ModelOptMxfp8
        || scale_meta.is_some_and(|sm| sm.dtype == WeightDtype::U8);

    if is_mxfp8 {
        let swizzle_fmt = SwizzleFormat::for_arch(QuantMethod::ModelOptMxfp8, gpu_arch);
        let scale_swizzled = match (scale_key.as_deref(), scale.as_ref()) {
            (Some(sk), Some(sb)) => {
                build_swizzled_moe_scale(reader, lib, uploader, sk, sb, swizzle_fmt)?
            }
            _ => None,
        };
        let swizzled = scale_swizzled.is_some();
        return Ok(QuantizedLinearWeight {
            kind: LinearQuantKind::Mxfp8 { swizzled },
            out_features: out_f,
            in_features: in_f,
            weight,
            scale,
            scale_swizzled,
            weight_amax: None,
            outer_denom: 1.0,
            bias,
        });
    }

    let is_block128 = matches!(scheme.scale_granularity, ScaleGranularity::Block2D(_))
        || scheme.method == QuantMethod::Fp8Blockwise128
        || scale_meta.is_some_and(|sm| {
            sm.shape.len() == 2
                && sm.shape[0] == out_f.div_ceil(128)
                && sm.shape[1] == in_f.div_ceil(128)
        });
    if is_block128 {
        return Ok(QuantizedLinearWeight {
            kind: LinearQuantKind::Fp8Blockwise128,
            out_features: out_f,
            in_features: in_f,
            weight,
            scale,
            scale_swizzled: None,
            weight_amax: None,
            outer_denom: 1.0,
            bias,
        });
    }

    let per_channel = scale_meta.is_some_and(|sm| {
        sm.shape.iter().copied().product::<usize>() > 1
    });
    Ok(QuantizedLinearWeight {
        kind: LinearQuantKind::Fp8ScaledMm { per_channel },
        out_features: out_f,
        in_features: in_f,
        weight,
        scale,
        scale_swizzled: None,
        weight_amax: None,
        outer_denom: 1.0,
        bias,
    })
}

#[cfg(feature = "native")]
struct CudaGraphExec {
    lib: Arc<KernelLibrary>,
    exec: *mut std::ffi::c_void,
}

#[cfg(feature = "native")]
unsafe impl Send for CudaGraphExec {}

#[cfg(feature = "native")]
impl CudaGraphExec {
    fn launch(&self, stream: *mut std::ffi::c_void) -> Result<(), String> {
        let rc = unsafe { (self.lib.cuda_graph_launch)(self.exec, stream) };
        if rc != 0 {
            return Err(format!("cuda_graph_launch failed rc={}", rc));
        }
        Ok(())
    }
}

#[cfg(feature = "native")]
impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = (self.lib.cuda_graph_destroy)(self.exec);
            }
            self.exec = std::ptr::null_mut();
        }
    }
}

#[cfg(feature = "native")]
struct InklingModelWeights {
    config: InklingConfig,
    generation_config: GenerationConfig,
    tokenizer_meta: Option<TokenizerConfigMeta>,
    mtp_config: MtpConfig,
    vocab_size: usize,
    unpadded_vocab_size: usize,
    max_position_embeddings: usize,
    eos_token_ids: Vec<i32>,
    protect_special_from_id: i32,
    num_passes: usize,
    prefill_passes: usize,
    loopcd_omega_max: f32,
    gate_rank: usize,
    default_tool_call_parser: String,
    default_reasoning_parser: String,
    default_enable_auto_tool_choice: bool,
    default_tool_loop_guard: ToolLoopGuardConfig,
    default_spaces_between_special_tokens: bool,
    default_clean_up_tokenization_spaces: bool,
    gpu_arch: GpuArchInfo,
    quantization_config: QuantizationConfig,
    lib: Arc<KernelLibrary>,
    tokenizer: Arc<tokenizers::Tokenizer>,
    embed_tokens: DeviceBuf,
    embed_norm: DeviceBuf,
    final_norm: DeviceBuf,
    lm_head: ParallelLMHead,
    attn_res_attn_queries: Vec<DeviceBuf>,
    attn_res_mlp_queries: Vec<DeviceBuf>,
    attn_res_output_query: DeviceBuf,
    cross_pass_queries: Option<DeviceBuf>,
    cross_pass_kv_queries: Option<DeviceBuf>,
    layers: Vec<LayerWeights>,
    vision_tower: Option<VisionTowerWeights>,
    rope_config: Option<RopeConfig>,
}

#[cfg(feature = "native")]
fn sm100_cublas_moe_eager_min_tokens(weights: &InklingModelWeights) -> Option<usize> {
    if !(weights.gpu_arch.sm_arch >= 90 && weights.gpu_arch.sm_arch < 120) {
        return None;
    }
    if std::env::var("SPARK_PLUG_SM100_CUBLAS_MOE")
        .ok()
        .is_some_and(|v| v.starts_with('0'))
    {
        return None;
    }
    let tc = &weights.config.text_config;
    if (tc.hidden_size & 15) != 0 || (tc.intermediate_size & 15) != 0 {
        return None;
    }
    let has_eligible_moe = weights
        .layers
        .iter()
        .any(|l| matches!(l.moe, MoeWeights::Nvfp4 { .. } | MoeWeights::Mxfp8 { .. }));
    if !has_eligible_moe {
        return None;
    }
    let min_t = std::env::var("SPARK_PLUG_SM100_CUBLAS_MOE_MIN_T")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(128);
    Some(min_t)
}

#[cfg(feature = "native")]
struct BatchScratch {
    max_tokens: usize,
    token_ids: DeviceBuf,
    stack: DeviceBuf,
    prelude_partial: DeviceBuf,
    bank: DeviceBuf,
    dest_q_f32: DeviceBuf,
    dest_k_f32: DeviceBuf,
    dest_v_f32: DeviceBuf,
    dest_mlp_f32: DeviceBuf,
    msg_f32: DeviceBuf,
    ctrl_pair_bf16: DeviceBuf,
    ctrl_hidden_bf16: DeviceBuf,
    x_q: DeviceBuf,
    x_k: DeviceBuf,
    x_v: DeviceBuf,
    mlp_in: DeviceBuf,
    q: DeviceBuf,
    k: DeviceBuf,
    v: DeviceBuf,
    k_dyn: DeviceBuf,
    v_dyn: DeviceBuf,
    r: DeviceBuf,
    gate: DeviceBuf,
    sink_bf16: DeviceBuf,
    sink_f32: DeviceBuf,
    rel_bias_f32: DeviceBuf,
    attn_out: DeviceBuf,
    proj_out: DeviceBuf,
    attn_conv_out: DeviceBuf,
    conv_tmp: DeviceBuf,
    topk_ids: DeviceBuf,
    topk_weights: DeviceBuf,
    moe_inter: DeviceBuf,
    moe_out: DeviceBuf,
    final_h: DeviceBuf,
    output_h: DeviceBuf,
    logits: DeviceBuf,
    argmax_out: DeviceBuf,
    aux: [DeviceBuf; 4],
    aux_extra: [DeviceBuf; 4],
    d_slot_ids: DeviceBuf,
    d_multi_pos: DeviceBuf,
    multi_k_conv: Vec<DeviceBuf>,
    multi_v_conv: Vec<DeviceBuf>,
    multi_attn_conv: Vec<DeviceBuf>,
    multi_mlp_conv: Vec<DeviceBuf>,
    loopcd_logits_p1: DeviceBuf,
    loopcd_multi_k_conv: Vec<DeviceBuf>,
    loopcd_multi_v_conv: Vec<DeviceBuf>,
    loopcd_multi_attn_conv: Vec<DeviceBuf>,
    loopcd_multi_mlp_conv: Vec<DeviceBuf>,
    // Pre-verify checkpoint of 1 slot's ShortConv1D state for DSpark B=1 rollback
    single_k_conv: Vec<DeviceBuf>,
    single_v_conv: Vec<DeviceBuf>,
    single_attn_conv: Vec<DeviceBuf>,
    single_mlp_conv: Vec<DeviceBuf>,
    // Spark-only zero-replay exact ShortConv1D verify input buffers (max_t=16)
    verify_k_x: Vec<DeviceBuf>,
    verify_v_x: Vec<DeviceBuf>,
    verify_attn_x: Vec<DeviceBuf>,
    verify_mlp_x: Vec<DeviceBuf>,
    // Pre-verify checkpoint of B slots' ShortConv1D state for batched speculative rollback (#168)
    snap_multi_k_conv: Vec<DeviceBuf>,
    snap_multi_v_conv: Vec<DeviceBuf>,
    snap_multi_attn_conv: Vec<DeviceBuf>,
    snap_multi_mlp_conv: Vec<DeviceBuf>,
    // Varlen descriptors (#59, #60, #62)
    d_varlen_seq_starts: DeviceBuf,
    d_varlen_kv_lens: DeviceBuf,
    d_varlen_seq_slots: DeviceBuf,
    d_varlen_tok_slots: DeviceBuf,
    d_varlen_tok_pos: DeviceBuf,
    // Exact ShortConv1D prefill boundary capture descriptors (#87)
    d_cap_seq_starts: DeviceBuf,
    d_cap_rel_ends: DeviceBuf,
    d_cap_slot_ids: DeviceBuf,
    d_cap_slabs: DeviceBuf,
    // Wave 4 batched GPU logit-mod, sampling, logprobs, prompt_logprobs & spec verify scratch
    d_sample_params: DeviceBuf,
    d_pen_row_offsets: DeviceBuf,
    d_pen_ids: DeviceBuf,
    d_pen_counts: DeviceBuf,
    d_pen_rep_p: DeviceBuf,
    d_pen_freq_p: DeviceBuf,
    d_pen_pres_p: DeviceBuf,
    d_bias_row_offsets: DeviceBuf,
    d_bias_ids: DeviceBuf,
    d_bias_vals: DeviceBuf,
    d_ban_row_offsets: DeviceBuf,
    d_ban_ids: DeviceBuf,
    d_bitmasks: DeviceBuf,
    d_mask_row_indices: DeviceBuf,
    d_loopcd_apply_flags: DeviceBuf,
    d_loopcd_omega_rows: DeviceBuf,
    d_lp_row_indices: DeviceBuf,
    d_lp_chosen_toks: DeviceBuf,
    d_lp_chosen_lp: DeviceBuf,
    d_lp_top_ids: DeviceBuf,
    d_lp_top_lps: DeviceBuf,
    d_prompt_logits_tile: DeviceBuf,
    d_prompt_row_indices: DeviceBuf,
    d_prompt_chosen_toks: DeviceBuf,
    d_prompt_chosen_lp: DeviceBuf,
    d_prompt_top_ids: DeviceBuf,
    d_prompt_top_lps: DeviceBuf,
    d_spec_verify_seqs: DeviceBuf,
    d_spec_draft_tokens: DeviceBuf,
    d_spec_accepted_counts: DeviceBuf,
    d_spec_committed_tokens: DeviceBuf,
    d_spec_z_max: DeviceBuf,
    d_spec_log_z: DeviceBuf,
    d_spec_best_idx: DeviceBuf,
    d_spec_slot_ids: DeviceBuf,
    // Wave 5 M5.3 capture-safe MoE router / grouped GEMM / quantized linear & LM head scratch (#117-#121, #132-#135, #138, #153)
    moe_max_padded: usize,
    router_logits_buf: DeviceBuf,
    moe_sorted_token_ids: DeviceBuf,
    moe_inv_perm: DeviceBuf,
    moe_expert_ids: DeviceBuf,
    moe_num_tokens_post_pad: DeviceBuf,
    moe_align_workspace: DeviceBuf,
    gemm_act_q: DeviceBuf,
    gemm_act_scale: DeviceBuf,
    gemm_act_amax: DeviceBuf,
    moe_perm_act_bf16: DeviceBuf,
    moe_perm_act_q: DeviceBuf,
    moe_perm_act_scale: DeviceBuf,
    moe_inter_q: DeviceBuf,
    moe_inter_scale: DeviceBuf,
    moe_inter_amax: DeviceBuf,
    moe_perm_y_bf16: DeviceBuf,
    // Wave 5 M5.5 Multimodal scatter & 2D M-RoPE scratch (#241, #244)
    d_mm_dst_indices: DeviceBuf,
    d_mm_src_indices: DeviceBuf,
    d_mrope_positions: DeviceBuf,
    d_mrope_deltas: DeviceBuf,
    // Wave 6 M6.2/M6.3 Multi-LoRA Punica & unfused controller/MoE scratch (#224-#232)
    d_token_lora_slots: DeviceBuf,
    d_out_token_lora_slots: DeviceBuf,
    d_seg_indptr: DeviceBuf,
    d_seg_lora_slots: DeviceBuf,
    d_lora_tmp_f32: DeviceBuf,
    d_moe_inter_raw_bf16: DeviceBuf,
    d_moe_w2_unreduced_bf16: DeviceBuf,
    d_ctrl_gain_bf16: DeviceBuf,
    d_ctrl_forget_bf16: DeviceBuf,
}

#[cfg(feature = "native")]
impl BatchScratch {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        weights: &InklingModelWeights,
        max_tokens: usize,
        max_slots: usize,
        eff_layers: usize,
        lora_enabled: bool,
        max_lora_rank: usize,
    ) -> Result<Self, String> {
        let lib = &weights.lib;
        let tc = &weights.config.text_config;
        let h_dim = tc.hidden_size;
        let n_layers = tc.num_hidden_layers;
        let n_heads = tc.num_attention_heads;
        let n_kv_heads = tc.num_key_value_heads;
        let head_dim = tc.head_dim;
        let top_k = tc.num_experts_per_tok;
        let inter_size = tc.intermediate_size;
        let d_rel = tc.d_rel;
        let rel_extent = tc.rel_extent;
        let k_conv = tc.sconv_kernel_size.max(1);
        let gate_rank = weights.gate_rank;
        let vocab = weights.vocab_size;
        let unpadded_vocab = weights.unpadded_vocab_size.max(1);
        let mask_words = unpadded_vocab.div_ceil(32);

        let ms = max_slots.max(1);
        let logits_rows = (ms * 8).max(MAX_BATCH_TOKENS).max(256);
        let mt = max_tokens.max(logits_rows);
        let n_experts_eff = tc.num_routed_experts.max(1);
        let top_k_eff = top_k.max(1);
        let moe_max_padded = max_padded_tokens(mt, top_k_eff, n_experts_eff, 64).max(1);
        let linear_max_k = h_dim.max(n_heads * head_dim).max(inter_size).max(16);
        let ar_stack_depth =
            (n_layers.div_ceil(tc.n_layers_per_attn_res_block.max(1)) + 2).max(16);

        let mut multi_k_conv = Vec::with_capacity(eff_layers);
        let mut multi_v_conv = Vec::with_capacity(eff_layers);
        let mut multi_attn_conv = Vec::with_capacity(eff_layers);
        let mut multi_mlp_conv = Vec::with_capacity(eff_layers);
        let mut single_k_conv = Vec::with_capacity(eff_layers);
        let mut single_v_conv = Vec::with_capacity(eff_layers);
        let mut single_attn_conv = Vec::with_capacity(eff_layers);
        let mut single_mlp_conv = Vec::with_capacity(eff_layers);
        let mut verify_k_x = Vec::with_capacity(eff_layers);
        let mut verify_v_x = Vec::with_capacity(eff_layers);
        let mut verify_attn_x = Vec::with_capacity(eff_layers);
        let mut verify_mlp_x = Vec::with_capacity(eff_layers);
        let mut snap_multi_k_conv = Vec::with_capacity(eff_layers);
        let mut snap_multi_v_conv = Vec::with_capacity(eff_layers);
        let mut snap_multi_attn_conv = Vec::with_capacity(eff_layers);
        let mut snap_multi_mlp_conv = Vec::with_capacity(eff_layers);
        for _ in 0..eff_layers {
            multi_k_conv.push(DeviceBuf::alloc(
                lib.clone(),
                ms * n_kv_heads * head_dim * k_conv * 2,
            )?);
            multi_v_conv.push(DeviceBuf::alloc(
                lib.clone(),
                ms * n_kv_heads * head_dim * k_conv * 2,
            )?);
            multi_attn_conv.push(DeviceBuf::alloc(lib.clone(), ms * h_dim * k_conv * 2)?);
            multi_mlp_conv.push(DeviceBuf::alloc(lib.clone(), ms * h_dim * k_conv * 2)?);

            single_k_conv.push(DeviceBuf::alloc(
                lib.clone(),
                n_kv_heads * head_dim * k_conv * 2,
            )?);
            single_v_conv.push(DeviceBuf::alloc(
                lib.clone(),
                n_kv_heads * head_dim * k_conv * 2,
            )?);
            single_attn_conv.push(DeviceBuf::alloc(lib.clone(), h_dim * k_conv * 2)?);
            single_mlp_conv.push(DeviceBuf::alloc(lib.clone(), h_dim * k_conv * 2)?);
            verify_k_x.push(DeviceBuf::alloc(lib.clone(), 256 * n_kv_heads * head_dim * 2)?);
            verify_v_x.push(DeviceBuf::alloc(lib.clone(), 256 * n_kv_heads * head_dim * 2)?);
            verify_attn_x.push(DeviceBuf::alloc(lib.clone(), 256 * h_dim * 2)?);
            verify_mlp_x.push(DeviceBuf::alloc(lib.clone(), 256 * h_dim * 2)?);

            snap_multi_k_conv.push(DeviceBuf::alloc(
                lib.clone(),
                ms * n_kv_heads * head_dim * k_conv * 2,
            )?);
            snap_multi_v_conv.push(DeviceBuf::alloc(
                lib.clone(),
                ms * n_kv_heads * head_dim * k_conv * 2,
            )?);
            snap_multi_attn_conv.push(DeviceBuf::alloc(lib.clone(), ms * h_dim * k_conv * 2)?);
            snap_multi_mlp_conv.push(DeviceBuf::alloc(lib.clone(), ms * h_dim * k_conv * 2)?);
        }

        let coda_layers = tc
            .loop_config
            .as_ref()
            .map(|l| n_layers.saturating_sub(l.core_end))
            .unwrap_or(0);
        let mut loopcd_multi_k_conv = Vec::with_capacity(coda_layers);
        let mut loopcd_multi_v_conv = Vec::with_capacity(coda_layers);
        let mut loopcd_multi_attn_conv = Vec::with_capacity(coda_layers);
        let mut loopcd_multi_mlp_conv = Vec::with_capacity(coda_layers);
        for _ in 0..coda_layers {
            loopcd_multi_k_conv.push(DeviceBuf::alloc(
                lib.clone(),
                ms * n_kv_heads * head_dim * k_conv * 2,
            )?);
            loopcd_multi_v_conv.push(DeviceBuf::alloc(
                lib.clone(),
                ms * n_kv_heads * head_dim * k_conv * 2,
            )?);
            loopcd_multi_attn_conv.push(DeviceBuf::alloc(lib.clone(), ms * h_dim * k_conv * 2)?);
            loopcd_multi_mlp_conv.push(DeviceBuf::alloc(lib.clone(), ms * h_dim * k_conv * 2)?);
        }

        Ok(Self {
            max_tokens: mt,
            token_ids: DeviceBuf::alloc(lib.clone(), mt * 4)?,
            stack: DeviceBuf::alloc(lib.clone(), ar_stack_depth * mt * h_dim * 2)?,
            prelude_partial: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            bank: DeviceBuf::alloc(lib.clone(), 2 * mt * h_dim * 2)?,
            dest_q_f32: DeviceBuf::alloc(lib.clone(), mt * h_dim * 4)?,
            dest_k_f32: DeviceBuf::alloc(lib.clone(), mt * h_dim * 4)?,
            dest_v_f32: DeviceBuf::alloc(lib.clone(), mt * h_dim * 4)?,
            dest_mlp_f32: DeviceBuf::alloc(lib.clone(), mt * h_dim * 4)?,
            msg_f32: DeviceBuf::alloc(lib.clone(), mt * h_dim * 4)?,
            ctrl_pair_bf16: DeviceBuf::alloc(lib.clone(), mt * 2 * h_dim * 2)?,
            ctrl_hidden_bf16: DeviceBuf::alloc(lib.clone(), mt * gate_rank * 2)?,
            x_q: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            x_k: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            x_v: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            mlp_in: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            q: DeviceBuf::alloc(lib.clone(), mt * n_heads * head_dim * 2)?,
            k: DeviceBuf::alloc(lib.clone(), mt * n_kv_heads * head_dim * 2)?,
            v: DeviceBuf::alloc(lib.clone(), mt * n_kv_heads * head_dim * 2)?,
            k_dyn: DeviceBuf::alloc(lib.clone(), mt * n_kv_heads * k_conv * 2)?,
            v_dyn: DeviceBuf::alloc(lib.clone(), mt * n_kv_heads * k_conv * 2)?,
            r: DeviceBuf::alloc(lib.clone(), mt * n_heads * d_rel * 2)?,
            gate: DeviceBuf::alloc(lib.clone(), mt * n_heads * head_dim * 2)?,
            sink_bf16: DeviceBuf::alloc(lib.clone(), mt * n_heads * 2)?,
            sink_f32: DeviceBuf::alloc(lib.clone(), mt * n_heads * 4)?,
            rel_bias_f32: DeviceBuf::alloc(lib.clone(), mt * n_heads * rel_extent * 4)?,
            attn_out: DeviceBuf::alloc(lib.clone(), mt * n_heads * head_dim * 2)?,
            proj_out: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            attn_conv_out: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            conv_tmp: DeviceBuf::alloc(lib.clone(), mt * (n_kv_heads * head_dim).max(h_dim) * 2)?,
            topk_ids: DeviceBuf::alloc(lib.clone(), mt * top_k * 4)?,
            topk_weights: DeviceBuf::alloc(lib.clone(), mt * top_k * 4)?,
            moe_inter: DeviceBuf::alloc(lib.clone(), moe_max_padded * inter_size.max(1) * 2)?,
            moe_out: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            final_h: DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            output_h: DeviceBuf::alloc(lib.clone(), logits_rows * h_dim * 2)?,
            logits: DeviceBuf::alloc(lib.clone(), logits_rows * vocab * 2)?,
            argmax_out: DeviceBuf::alloc(lib.clone(), mt * 4)?,
            aux: [
                DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            ],
            aux_extra: [
                DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), mt * h_dim * 2)?,
            ],
            d_slot_ids: DeviceBuf::alloc(lib.clone(), ms * 4)?,
            d_multi_pos: DeviceBuf::alloc(lib.clone(), ms * 4)?,
            multi_k_conv,
            multi_v_conv,
            multi_attn_conv,
            multi_mlp_conv,
            loopcd_logits_p1: DeviceBuf::alloc(lib.clone(), logits_rows * vocab * 2)?,
            loopcd_multi_k_conv,
            loopcd_multi_v_conv,
            loopcd_multi_attn_conv,
            loopcd_multi_mlp_conv,
            single_k_conv,
            single_v_conv,
            single_attn_conv,
            single_mlp_conv,
            verify_k_x,
            verify_v_x,
            verify_attn_x,
            verify_mlp_x,
            snap_multi_k_conv,
            snap_multi_v_conv,
            snap_multi_attn_conv,
            snap_multi_mlp_conv,
            d_varlen_seq_starts: DeviceBuf::alloc(lib.clone(), (ms + 1) * 4)?,
            d_varlen_kv_lens: DeviceBuf::alloc(lib.clone(), ms * 4)?,
            d_varlen_seq_slots: DeviceBuf::alloc(lib.clone(), ms * 4)?,
            d_varlen_tok_slots: DeviceBuf::alloc(lib.clone(), mt * 4)?,
            d_varlen_tok_pos: DeviceBuf::alloc(lib.clone(), mt * 4)?,
            d_cap_seq_starts: DeviceBuf::alloc(lib.clone(), mt.max(256) * 4)?,
            d_cap_rel_ends: DeviceBuf::alloc(lib.clone(), mt.max(256) * 4)?,
            d_cap_slot_ids: DeviceBuf::alloc(lib.clone(), mt.max(256) * 4)?,
            d_cap_slabs: DeviceBuf::alloc(lib.clone(), mt.max(256) * 4)?,
            d_sample_params: DeviceBuf::alloc(
                lib.clone(),
                logits_rows * std::mem::size_of::<crate::inkling_engine::ffi::SampleParamsGpu>(),
            )?,
            d_pen_row_offsets: DeviceBuf::alloc(lib.clone(), (logits_rows + 1) * 4)?,
            d_pen_ids: DeviceBuf::alloc(lib.clone(), logits_rows * 256 * 4)?,
            d_pen_counts: DeviceBuf::alloc(lib.clone(), logits_rows * 256 * 4)?,
            d_pen_rep_p: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_pen_freq_p: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_pen_pres_p: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_bias_row_offsets: DeviceBuf::alloc(lib.clone(), (logits_rows + 1) * 4)?,
            d_bias_ids: DeviceBuf::alloc(lib.clone(), logits_rows * 64 * 4)?,
            d_bias_vals: DeviceBuf::alloc(lib.clone(), logits_rows * 64 * 4)?,
            d_ban_row_offsets: DeviceBuf::alloc(lib.clone(), (logits_rows + 1) * 4)?,
            d_ban_ids: DeviceBuf::alloc(lib.clone(), logits_rows * 256 * 4)?,
            d_bitmasks: DeviceBuf::alloc(lib.clone(), logits_rows * mask_words * 4)?,
            d_mask_row_indices: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_loopcd_apply_flags: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_loopcd_omega_rows: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_lp_row_indices: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_lp_chosen_toks: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_lp_chosen_lp: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_lp_top_ids: DeviceBuf::alloc(lib.clone(), logits_rows * 64 * 4)?,
            d_lp_top_lps: DeviceBuf::alloc(lib.clone(), logits_rows * 64 * 4)?,
            d_prompt_logits_tile: DeviceBuf::alloc(lib.clone(), 64 * vocab * 2)?,
            d_prompt_row_indices: DeviceBuf::alloc(lib.clone(), 64 * 4)?,
            d_prompt_chosen_toks: DeviceBuf::alloc(lib.clone(), 64 * 4)?,
            d_prompt_chosen_lp: DeviceBuf::alloc(lib.clone(), 64 * 4)?,
            d_prompt_top_ids: DeviceBuf::alloc(lib.clone(), 64 * 64 * 4)?,
            d_prompt_top_lps: DeviceBuf::alloc(lib.clone(), 64 * 64 * 4)?,
            d_spec_verify_seqs: DeviceBuf::alloc(
                lib.clone(),
                ms * std::mem::size_of::<crate::inkling_engine::ffi::SpecVerifySeqGpu>(),
            )?,
            d_spec_draft_tokens: DeviceBuf::alloc(lib.clone(), ms * 8 * 4)?,
            d_spec_accepted_counts: DeviceBuf::alloc(lib.clone(), ms * 4)?,
            d_spec_committed_tokens: DeviceBuf::alloc(lib.clone(), ms * 8 * 4)?,
            d_spec_z_max: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_spec_log_z: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_spec_best_idx: DeviceBuf::alloc(lib.clone(), logits_rows * 4)?,
            d_spec_slot_ids: DeviceBuf::alloc(lib.clone(), ms * 4)?,
            moe_max_padded,
            router_logits_buf: DeviceBuf::alloc(lib.clone(), mt * n_experts_eff * 4)?,
            moe_sorted_token_ids: DeviceBuf::alloc(lib.clone(), moe_max_padded * 4)?,
            moe_inv_perm: DeviceBuf::alloc(lib.clone(), (mt * top_k_eff).max(1) * 4)?,
            // Size expert_ids for the smallest supported block_m (16): max_padded(block_m)/block_m <= moe_max_padded / 16.
            moe_expert_ids: DeviceBuf::alloc(lib.clone(), moe_max_padded.div_ceil(16).max(1) * 4)?,
            moe_num_tokens_post_pad: DeviceBuf::alloc(lib.clone(), 16)?,
            moe_align_workspace: DeviceBuf::alloc(
                lib.clone(),
                moe_align_workspace_i32s(n_experts_eff) * 4,
            )?,
            gemm_act_q: DeviceBuf::alloc(lib.clone(), logits_rows.max(mt) * linear_max_k * 2)?,
            gemm_act_scale: DeviceBuf::alloc(
                lib.clone(),
                logits_rows.max(mt) * linear_max_k.div_ceil(16).max(1) * 4,
            )?,
            gemm_act_amax: DeviceBuf::alloc(lib.clone(), logits_rows.max(mt).max(1) * 4)?,
            moe_perm_act_bf16: DeviceBuf::alloc(lib.clone(), moe_max_padded * h_dim.max(1) * 2)?,
            moe_perm_act_q: DeviceBuf::alloc(lib.clone(), moe_max_padded * h_dim.max(1))?,
            moe_perm_act_scale: DeviceBuf::alloc(
                lib.clone(),
                moe_max_padded * h_dim.div_ceil(16).max(1) * 4,
            )?,
            moe_inter_q: DeviceBuf::alloc(lib.clone(), moe_max_padded * inter_size.max(1))?,
            moe_inter_scale: DeviceBuf::alloc(
                lib.clone(),
                moe_max_padded * inter_size.div_ceil(16).max(1) * 4,
            )?,
            moe_inter_amax: DeviceBuf::alloc(lib.clone(), moe_max_padded * 4)?,
            moe_perm_y_bf16: DeviceBuf::alloc(lib.clone(), moe_max_padded * h_dim.max(1) * 2)?,
            d_mm_dst_indices: DeviceBuf::alloc(lib.clone(), mt.max(1) * 4)?,
            d_mm_src_indices: DeviceBuf::alloc(lib.clone(), mt.max(1) * 4)?,
            d_mrope_positions: DeviceBuf::alloc(lib.clone(), mt.max(1) * 3 * 4)?,
            d_mrope_deltas: DeviceBuf::alloc(lib.clone(), ms.max(mt).max(1) * 4)?,
            d_token_lora_slots: DeviceBuf::alloc(lib.clone(), mt.max(1) * 4)?,
            d_out_token_lora_slots: DeviceBuf::alloc(lib.clone(), logits_rows.max(mt).max(1) * 4)?,
            d_seg_indptr: DeviceBuf::alloc(lib.clone(), (mt.max(1) + 1) * 4)?,
            d_seg_lora_slots: DeviceBuf::alloc(lib.clone(), mt.max(1) * 4)?,
            d_lora_tmp_f32: DeviceBuf::alloc(
                lib.clone(),
                if lora_enabled {
                    mt.max(1) * top_k_eff * max_lora_rank.max(1) * 4
                } else {
                    16
                },
            )?,
            d_moe_inter_raw_bf16: DeviceBuf::alloc(
                lib.clone(),
                if lora_enabled {
                    mt.max(1) * top_k_eff * (inter_size.max(1) * 2) * 2
                } else {
                    16
                },
            )?,
            d_moe_w2_unreduced_bf16: DeviceBuf::alloc(
                lib.clone(),
                if lora_enabled {
                    mt.max(1) * top_k_eff * h_dim.max(1) * 2
                } else {
                    16
                },
            )?,
            d_ctrl_gain_bf16: DeviceBuf::alloc(
                lib.clone(),
                if lora_enabled {
                    mt.max(1) * h_dim.max(1) * 2
                } else {
                    16
                },
            )?,
            d_ctrl_forget_bf16: DeviceBuf::alloc(
                lib.clone(),
                if lora_enabled {
                    mt.max(1) * h_dim.max(1) * 2
                } else {
                    16
                },
            )?,
        })
    }
}

/// Pending asynchronous GPU step returned by `InklingBatchExecutor::launch_batch` (#52).
#[cfg(feature = "native")]
pub struct PendingBatchStep {
    step_id: u64,
    iteration_tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
    spec_draft_tokens: u64,
    spec_accepted_tokens: u64,
    spec_accepted_per_pos: Vec<u64>,
    seq_outputs: Vec<SeqStepOutput>,
    pending_d2h_rows: Vec<(usize, usize, Option<i32>, bool, Option<u32>)>, // (seq_out_idx, row_idx, forced_tok, need_beam, logprobs_k)
    beam_top_k: usize,
    needs_stream_sync: bool,
}

/// Production `BatchExecutor` for `Inkling-2-Mini` (`#49-#104`).
#[cfg(feature = "native")]
struct LoRAModuleGpuBufs {
    lora_a: DeviceBuf,
    lora_b: DeviceBuf,
    dora_scales: Option<DeviceBuf>,
    rank: i32,
    scaling: f32,
    dtype_code: i32,
    has_nonzero_delta: bool,
}

#[cfg(feature = "native")]
struct ResidentGpuAdapter {
    lora_int_id: u32,
    data: Arc<LoRAAdapterData>,
    modules: BTreeMap<LoRAModuleKey, LoRAModuleGpuBufs>,
}

#[cfg(feature = "native")]
struct LoRAModuleDispatchTables {
    d_a_ptrs: DeviceBuf,
    d_b_ptrs: DeviceBuf,
    d_dora_ptrs: DeviceBuf,
    d_ranks: DeviceBuf,
    d_scales: DeviceBuf,
    has_dora: bool,
    dtype_code: i32,
    max_rank: i32,
    slot_has_nonzero: Vec<bool>,
}

#[cfg(feature = "native")]
fn dequant_bf16_buf_to_f32(buf: &DeviceBuf, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let n = rows.saturating_mul(cols);
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut raw = vec![0u8; n * 2];
    buf.copy_to_host(&mut raw)?;
    Ok(raw
        .chunks_exact(2)
        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect())
}

#[cfg(feature = "native")]
fn dequant_linear_to_f32(qlw: &QuantizedLinearWeight) -> Result<Vec<f32>, String> {
    let rows = qlw.out_features;
    let cols = qlw.in_features;
    if rows == 0 || cols == 0 {
        return Ok(Vec::new());
    }
    let mut w_raw = vec![0u8; qlw.weight.bytes];
    qlw.weight.copy_to_host(&mut w_raw)?;
    match qlw.kind {
        LinearQuantKind::Bf16 => {
            let n = rows * cols;
            if w_raw.len() < n * 2 {
                return Err(format!(
                    "BF16 weight buffer {} < expected {}",
                    w_raw.len(),
                    n * 2
                ));
            }
            Ok(w_raw[..n * 2]
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect())
        }
        LinearQuantKind::Nvfp4 { .. } => {
            let sc_buf = qlw
                .scale
                .as_ref()
                .ok_or_else(|| "NVFP4 QuantizedLinearWeight missing linear scale".to_string())?;
            let mut sc_raw = vec![0u8; sc_buf.bytes];
            sc_buf.copy_to_host(&mut sc_raw)?;
            let amax = if let Some(ref ab) = qlw.weight_amax {
                let mut ab_raw = vec![0u8; ab.bytes.max(4)];
                ab.copy_to_host(&mut ab_raw)?;
                f32::from_le_bytes([ab_raw[0], ab_raw[1], ab_raw[2], ab_raw[3]])
            } else {
                1.0
            };
            let outer = amax / if qlw.outer_denom != 0.0 { qlw.outer_denom } else { 1.0 };
            let half_k = cols / 2;
            let k_blocks = cols / 16;
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for k in 0..cols {
                    let p = w_raw[r * half_k + (k / 2)];
                    let nib = if (k & 1) != 0 { p >> 4 } else { p & 0x0F };
                    let qv = crate::inkling_engine::moe::decode_fp4_e2m1(nib);
                    let sc = crate::inkling_engine::moe::fp8_e4m3_to_f32(
                        sc_raw[r * k_blocks + (k / 16)],
                    );
                    out[r * cols + k] = qv * sc * outer;
                }
            }
            Ok(out)
        }
        LinearQuantKind::Mxfp8 { .. } => {
            let sc_buf = qlw
                .scale
                .as_ref()
                .ok_or_else(|| "MXFP8 QuantizedLinearWeight missing linear scale".to_string())?;
            let mut sc_raw = vec![0u8; sc_buf.bytes];
            sc_buf.copy_to_host(&mut sc_raw)?;
            let k_blocks = cols / 32;
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for k in 0..cols {
                    let fv = crate::inkling_engine::moe::fp8_e4m3_to_f32(w_raw[r * cols + k]);
                    let sc = crate::inkling_engine::moe::ue8m0_to_f32(
                        sc_raw[r * k_blocks + (k / 32)],
                    );
                    out[r * cols + k] = fv * sc;
                }
            }
            Ok(out)
        }
        LinearQuantKind::Fp8ScaledMm { per_channel } => {
            let sc_buf = qlw
                .scale
                .as_ref()
                .ok_or_else(|| "FP8 ScaledMm QuantizedLinearWeight missing scale".to_string())?;
            let mut sc_raw = vec![0u8; sc_buf.bytes];
            sc_buf.copy_to_host(&mut sc_raw)?;
            let sc_f32: Vec<f32> = sc_raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let sc = if per_channel {
                    sc_f32.get(r).copied().unwrap_or(1.0)
                } else {
                    sc_f32.first().copied().unwrap_or(1.0)
                };
                for k in 0..cols {
                    out[r * cols + k] =
                        crate::inkling_engine::moe::fp8_e4m3_to_f32(w_raw[r * cols + k]) * sc;
                }
            }
            Ok(out)
        }
        LinearQuantKind::Fp8Blockwise128 => {
            let sc_buf = qlw.scale.as_ref().ok_or_else(|| {
                "FP8 Blockwise128 QuantizedLinearWeight missing scale".to_string()
            })?;
            let mut sc_raw = vec![0u8; sc_buf.bytes];
            sc_buf.copy_to_host(&mut sc_raw)?;
            let sc_f32: Vec<f32> = sc_raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let n_k_blks = cols.div_ceil(128);
            let mut out = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for k in 0..cols {
                    let sc = sc_f32
                        .get((r / 128) * n_k_blks + (k / 128))
                        .copied()
                        .unwrap_or(1.0);
                    out[r * cols + k] =
                        crate::inkling_engine::moe::fp8_e4m3_to_f32(w_raw[r * cols + k]) * sc;
                }
            }
            Ok(out)
        }
    }
}

#[cfg(feature = "native")]
fn compute_moe_dora_scales_f32(
    moe: &MoeWeights,
    is_w13: bool,
    a_f32: &[f32],
    b_f32: &[f32],
    m_f32: &[f32],
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    scaling: f32,
) -> Result<Vec<f32>, String> {
    let mut all_scales = Vec::with_capacity(num_experts * out_dim);
    let mut w_expert = vec![0.0f32; out_dim * in_dim];
    match moe {
        MoeWeights::Bf16 { w13, w2 } => {
            let w_buf = if is_w13 { w13 } else { w2 };
            let need_bytes = num_experts * out_dim * in_dim * 2;
            if w_buf.bytes < need_bytes {
                return Err(format!(
                    "MoE BF16 buffer {} < expected {}",
                    w_buf.bytes, need_bytes
                ));
            }
            let mut w_raw = vec![0u8; w_buf.bytes];
            w_buf.copy_to_host(&mut w_raw)?;
            for eid in 0..num_experts {
                let base_off = eid * out_dim * in_dim * 2;
                for idx in 0..(out_dim * in_dim) {
                    let o = base_off + idx * 2;
                    w_expert[idx] = half::bf16::from_le_bytes([w_raw[o], w_raw[o + 1]]).to_f32();
                }
                let a_e = &a_f32[eid * rank * in_dim..(eid + 1) * rank * in_dim];
                let b_e = &b_f32[eid * out_dim * rank..(eid + 1) * out_dim * rank];
                let m_e = &m_f32[eid * out_dim..(eid + 1) * out_dim];
                all_scales.extend(crate::inkling_engine::lora::compute_dora_row_scales_f32(
                    &w_expert, a_e, b_e, m_e, out_dim, in_dim, rank, scaling,
                ));
            }
        }
        MoeWeights::Nvfp4 {
            w13,
            w13_scale,
            w13_amax,
            w13_denom,
            w2,
            w2_scale,
            w2_amax,
            w2_denom,
            ..
        } => {
            let (w_buf, sc_buf, amax_buf, denom) = if is_w13 {
                (w13, w13_scale, w13_amax, *w13_denom)
            } else {
                (w2, w2_scale, w2_amax, *w2_denom)
            };
            let mut w_raw = vec![0u8; w_buf.bytes];
            w_buf.copy_to_host(&mut w_raw)?;
            let mut sc_raw = vec![0u8; sc_buf.bytes];
            sc_buf.copy_to_host(&mut sc_raw)?;
            let mut amax_raw = vec![0u8; amax_buf.bytes];
            amax_buf.copy_to_host(&mut amax_raw)?;
            let amax_vec: Vec<f32> = amax_raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let half_k = in_dim / 2;
            let k_blocks = in_dim / 16;
            let eff_denom = if denom != 0.0 { denom } else { 1.0 };
            for eid in 0..num_experts {
                let outer = amax_vec.get(eid).copied().unwrap_or(1.0) / eff_denom;
                let w_e_off = eid * out_dim * half_k;
                let sc_e_off = eid * out_dim * k_blocks;
                for r in 0..out_dim {
                    for k in 0..in_dim {
                        let p = w_raw[w_e_off + r * half_k + (k / 2)];
                        let nib = if (k & 1) != 0 { p >> 4 } else { p & 0x0F };
                        let qv = crate::inkling_engine::moe::decode_fp4_e2m1(nib);
                        let sc = crate::inkling_engine::moe::fp8_e4m3_to_f32(
                            sc_raw[sc_e_off + r * k_blocks + (k / 16)],
                        );
                        w_expert[r * in_dim + k] = qv * sc * outer;
                    }
                }
                let a_e = &a_f32[eid * rank * in_dim..(eid + 1) * rank * in_dim];
                let b_e = &b_f32[eid * out_dim * rank..(eid + 1) * out_dim * rank];
                let m_e = &m_f32[eid * out_dim..(eid + 1) * out_dim];
                all_scales.extend(crate::inkling_engine::lora::compute_dora_row_scales_f32(
                    &w_expert, a_e, b_e, m_e, out_dim, in_dim, rank, scaling,
                ));
            }
        }
        MoeWeights::Mxfp8 {
            w13,
            w13_scale,
            w2,
            w2_scale,
            ..
        } => {
            let (w_buf, sc_buf) = if is_w13 {
                (w13, w13_scale)
            } else {
                (w2, w2_scale)
            };
            let mut w_raw = vec![0u8; w_buf.bytes];
            w_buf.copy_to_host(&mut w_raw)?;
            let mut sc_raw = vec![0u8; sc_buf.bytes];
            sc_buf.copy_to_host(&mut sc_raw)?;
            let k_blocks = in_dim / 32;
            for eid in 0..num_experts {
                let w_e_off = eid * out_dim * in_dim;
                let sc_e_off = eid * out_dim * k_blocks;
                for r in 0..out_dim {
                    for k in 0..in_dim {
                        let fv = crate::inkling_engine::moe::fp8_e4m3_to_f32(
                            w_raw[w_e_off + r * in_dim + k],
                        );
                        let sc = crate::inkling_engine::moe::ue8m0_to_f32(
                            sc_raw[sc_e_off + r * k_blocks + (k / 32)],
                        );
                        w_expert[r * in_dim + k] = fv * sc;
                    }
                }
                let a_e = &a_f32[eid * rank * in_dim..(eid + 1) * rank * in_dim];
                let b_e = &b_f32[eid * out_dim * rank..(eid + 1) * out_dim * rank];
                let m_e = &m_f32[eid * out_dim..(eid + 1) * out_dim];
                all_scales.extend(crate::inkling_engine::lora::compute_dora_row_scales_f32(
                    &w_expert, a_e, b_e, m_e, out_dim, in_dim, rank, scaling,
                ));
            }
        }
        MoeWeights::Fp8 {
            w13,
            w13_scale,
            w2,
            w2_scale,
            granularity,
        } => {
            let (w_buf, sc_buf) = if is_w13 {
                (w13, w13_scale)
            } else {
                (w2, w2_scale)
            };
            let mut w_raw = vec![0u8; w_buf.bytes];
            w_buf.copy_to_host(&mut w_raw)?;
            let mut sc_raw = vec![0u8; sc_buf.bytes];
            sc_buf.copy_to_host(&mut sc_raw)?;
            let sc_f32: Vec<f32> = sc_raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            let is_block128 = matches!(granularity, ScaleGranularity::Block2D(_));
            let n_k_blks = in_dim.div_ceil(128);
            let n_n_blks = out_dim.div_ceil(128);
            for eid in 0..num_experts {
                let w_e_off = eid * out_dim * in_dim;
                for r in 0..out_dim {
                    for k in 0..in_dim {
                        let sc = if is_block128 {
                            sc_f32
                                .get((eid * n_n_blks + (r / 128)) * n_k_blks + (k / 128))
                                .copied()
                                .unwrap_or(1.0)
                        } else {
                            sc_f32.get(eid).copied().unwrap_or(1.0)
                        };
                        w_expert[r * in_dim + k] =
                            crate::inkling_engine::moe::fp8_e4m3_to_f32(w_raw[w_e_off + r * in_dim + k])
                                * sc;
                    }
                }
                let a_e = &a_f32[eid * rank * in_dim..(eid + 1) * rank * in_dim];
                let b_e = &b_f32[eid * out_dim * rank..(eid + 1) * out_dim * rank];
                let m_e = &m_f32[eid * out_dim..(eid + 1) * out_dim];
                all_scales.extend(crate::inkling_engine::lora::compute_dora_row_scales_f32(
                    &w_expert, a_e, b_e, m_e, out_dim, in_dim, rank, scaling,
                ));
            }
        }
    }
    Ok(all_scales)
}

#[cfg(feature = "native")]
fn compute_normalized_dora_scales_for_module(
    weights: Option<&InklingModelWeights>,
    key: LoRAModuleKey,
    pair: &crate::inkling_engine::lora::LoRATensorPair,
    magnitude: &[f32],
) -> Result<Vec<f32>, String> {
    let Some(w) = weights else {
        return Ok(magnitude.to_vec());
    };
    let a_f32 = crate::inkling_engine::lora::bytes_to_f32_vec(&pair.lora_a, pair.dtype)
        .map_err(|e| format!("DoRA lora_a decode failed for {}: {}", key, e))?;
    let b_f32 = crate::inkling_engine::lora::bytes_to_f32_vec(&pair.lora_b, pair.dtype)
        .map_err(|e| format!("DoRA lora_b decode failed for {}: {}", key, e))?;

    if let Some(e_cnt) = pair.num_experts {
        let Some(layer_idx) = key.layer else {
            return Ok(magnitude.to_vec());
        };
        let Some(lw) = w.layers.get(layer_idx) else {
            return Ok(magnitude.to_vec());
        };
        if magnitude.len() < e_cnt * pair.out_dim
            || a_f32.len() < e_cnt * pair.rank * pair.in_dim
            || b_f32.len() < e_cnt * pair.out_dim * pair.rank
        {
            return Err(format!(
                "DoRA MoE tensor shape mismatch for {} (E={}, out={}, in={}, r={})",
                key, e_cnt, pair.out_dim, pair.in_dim, pair.rank
            ));
        }
        return match key.projection {
            LoRAProjection::MoeExpertsW13 => compute_moe_dora_scales_f32(
                &lw.moe,
                true,
                &a_f32,
                &b_f32,
                magnitude,
                e_cnt,
                pair.out_dim,
                pair.in_dim,
                pair.rank,
                pair.scaling,
            ),
            LoRAProjection::MoeExpertsW2 => compute_moe_dora_scales_f32(
                &lw.moe,
                false,
                &a_f32,
                &b_f32,
                magnitude,
                e_cnt,
                pair.out_dim,
                pair.in_dim,
                pair.rank,
                pair.scaling,
            ),
            _ => Ok(magnitude.to_vec()),
        };
    }

    let w_base_opt: Option<Vec<f32>> = match (key.layer, key.projection) {
        (None, LoRAProjection::Unembed) => {
            if w.lm_head.linear.out_features >= pair.out_dim
                && w.lm_head.linear.in_features == pair.in_dim
            {
                Some(dequant_linear_to_f32(&w.lm_head.linear)?)
            } else {
                None
            }
        }
        (Some(l), proj) => {
            if let Some(lw) = w.layers.get(l) {
                let linear_opt = match proj {
                    LoRAProjection::AttnQ => Some(&lw.wq),
                    LoRAProjection::AttnK => Some(&lw.wk),
                    LoRAProjection::AttnV => Some(&lw.wv),
                    LoRAProjection::AttnR => Some(&lw.wr),
                    LoRAProjection::AttnGate => Some(&lw.gate_attn),
                    LoRAProjection::AttnSink => Some(&lw.attn_sink_proj),
                    LoRAProjection::AttnO => Some(&lw.wo),
                    _ => None,
                };
                if let Some(qlw) = linear_opt {
                    if qlw.out_features >= pair.out_dim && qlw.in_features == pair.in_dim {
                        Some(dequant_linear_to_f32(qlw)?)
                    } else {
                        None
                    }
                } else if proj == LoRAProjection::MoeGate {
                    if lw.router_w.bytes >= pair.out_dim * pair.in_dim * 2 {
                        Some(dequant_bf16_buf_to_f32(
                            &lw.router_w,
                            pair.out_dim,
                            pair.in_dim,
                        )?)
                    } else {
                        None
                    }
                } else if let Some(ref ctrls) = lw.controllers {
                    let c_buf = match proj {
                        LoRAProjection::CtrlAttnDown => Some(&ctrls.attn.down),
                        LoRAProjection::CtrlAttnGain => Some(&ctrls.attn.gain),
                        LoRAProjection::CtrlAttnForget => Some(&ctrls.attn.forget),
                        LoRAProjection::CtrlKDown => Some(&ctrls.k.down),
                        LoRAProjection::CtrlKGain => Some(&ctrls.k.gain),
                        LoRAProjection::CtrlKForget => Some(&ctrls.k.forget),
                        LoRAProjection::CtrlVDown => Some(&ctrls.v.down),
                        LoRAProjection::CtrlVGain => Some(&ctrls.v.gain),
                        LoRAProjection::CtrlVForget => Some(&ctrls.v.forget),
                        LoRAProjection::CtrlMlpDown => Some(&ctrls.mlp.down),
                        LoRAProjection::CtrlMlpGain => Some(&ctrls.mlp.gain),
                        LoRAProjection::CtrlMlpForget => Some(&ctrls.mlp.forget),
                        _ => None,
                    };
                    if let Some(buf) = c_buf {
                        if buf.bytes >= pair.out_dim * pair.in_dim * 2 {
                            Some(dequant_bf16_buf_to_f32(buf, pair.out_dim, pair.in_dim)?)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };

    let Some(w_base) = w_base_opt else {
        return Ok(magnitude.to_vec());
    };
    if magnitude.len() < pair.out_dim
        || a_f32.len() < pair.rank * pair.in_dim
        || b_f32.len() < pair.out_dim * pair.rank
    {
        return Err(format!(
            "DoRA tensor shape mismatch for {} (out={}, in={}, r={})",
            key, pair.out_dim, pair.in_dim, pair.rank
        ));
    }
    Ok(crate::inkling_engine::lora::compute_dora_row_scales_f32(
        &w_base,
        &a_f32,
        &b_f32,
        magnitude,
        pair.out_dim,
        pair.in_dim,
        pair.rank,
        pair.scaling,
    ))
}

#[cfg(feature = "native")]
struct LoRAGpuPool {
    lib: Arc<KernelLibrary>,
    max_gpu_loras: usize,
    slots: Vec<Option<ResidentGpuAdapter>>,
    tables: HashMap<LoRAModuleKey, LoRAModuleDispatchTables>,
    dora_scale_cache: HashMap<(u32, usize, LoRAModuleKey), Arc<Vec<f32>>>,
}

#[cfg(feature = "native")]
impl LoRAGpuPool {
    fn new(lib: Arc<KernelLibrary>, max_gpu_loras: usize) -> Self {
        let cap = max_gpu_loras.max(1);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(None);
        }
        Self {
            lib,
            max_gpu_loras: cap,
            slots,
            tables: HashMap::new(),
            dora_scale_cache: HashMap::new(),
        }
    }

    fn sync_slot(
        &mut self,
        slot: usize,
        lora_int_id: u32,
        data: &Arc<LoRAAdapterData>,
        weights: Option<&InklingModelWeights>,
    ) -> Result<(), String> {
        if slot >= self.max_gpu_loras {
            return Err(format!(
                "LoRA GPU slot {} out of bounds (max_gpu_loras={})",
                slot, self.max_gpu_loras
            ));
        }
        if let Some(ref cur) = self.slots[slot] {
            if cur.lora_int_id == lora_int_id && Arc::ptr_eq(&cur.data, data) {
                return Ok(());
            }
        }
        let data_ptr_id = Arc::as_ptr(data) as usize;
        let mut modules = BTreeMap::new();
        for (key, pair) in &data.modules {
            let lora_a = DeviceBuf::from_host(self.lib.clone(), &pair.lora_a)?;
            let lora_b = DeviceBuf::from_host(self.lib.clone(), &pair.lora_b)?;
            let dora_scales = if let Some(ref m) = pair.magnitude_f32 {
                let cache_key = (lora_int_id, data_ptr_id, *key);
                let norm_scales = if let Some(cached) = self.dora_scale_cache.get(&cache_key) {
                    cached.clone()
                } else {
                    let computed = Arc::new(compute_normalized_dora_scales_for_module(
                        weights, *key, pair, m,
                    )?);
                    self.dora_scale_cache.insert(cache_key, computed.clone());
                    computed
                };
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        norm_scales.as_ptr() as *const u8,
                        norm_scales.len() * 4,
                    )
                };
                Some(DeviceBuf::from_host(self.lib.clone(), bytes)?)
            } else {
                None
            };
            let has_nonzero_delta = pair.magnitude_f32.is_some()
                || pair.bias_f32.is_some()
                || pair.lora_b.iter().any(|&b| b != 0);
            modules.insert(
                *key,
                LoRAModuleGpuBufs {
                    lora_a,
                    lora_b,
                    dora_scales,
                    rank: pair.rank as i32,
                    scaling: pair.scaling,
                    dtype_code: weight_dtype_to_gpu_code(pair.dtype),
                    has_nonzero_delta,
                },
            );
        }
        self.slots[slot] = Some(ResidentGpuAdapter {
            lora_int_id,
            data: data.clone(),
            modules,
        });
        self.rebuild_tables()
    }

    fn retire_adapter(&mut self, lora_int_id: u32) -> Result<(), String> {
        self.dora_scale_cache
            .retain(|&(id, _, _), _| id != lora_int_id);
        let mut changed = false;
        for s in &mut self.slots {
            if s.as_ref().is_some_and(|r| r.lora_int_id == lora_int_id) {
                *s = None;
                changed = true;
            }
        }
        if changed {
            self.rebuild_tables()?;
        }
        Ok(())
    }

    fn rebuild_tables(&mut self) -> Result<(), String> {
        self.tables.clear();
        let mut keys: BTreeMap<LoRAModuleKey, ()> = BTreeMap::new();
        for s in self.slots.iter().flatten() {
            for k in s.modules.keys() {
                keys.insert(*k, ());
            }
        }
        let cap = self.max_gpu_loras;
        for key in keys.keys().copied() {
            let mut a_ptrs = vec![0usize; cap];
            let mut b_ptrs = vec![0usize; cap];
            let mut dora_ptrs = vec![0usize; cap];
            let mut ranks = vec![0i32; cap];
            let mut scales = vec![1.0f32; cap];
            let mut has_dora = false;
            let mut dtype_code = crate::inkling_engine::ffi::SPARK_PLUG_LORA_DTYPE_BF16;
            let mut max_rank = 0i32;
            let mut slot_has_nonzero = vec![false; cap];

            for (slot_idx, slot_opt) in self.slots.iter().enumerate() {
                if let Some(res) = slot_opt {
                    if let Some(m) = res.modules.get(&key) {
                        a_ptrs[slot_idx] = m.lora_a.as_ptr() as usize;
                        b_ptrs[slot_idx] = m.lora_b.as_ptr() as usize;
                        if let Some(ref ds) = m.dora_scales {
                            dora_ptrs[slot_idx] = ds.as_ptr() as usize;
                            has_dora = true;
                        }
                        ranks[slot_idx] = m.rank;
                        scales[slot_idx] = m.scaling;
                        dtype_code = m.dtype_code;
                        max_rank = max_rank.max(m.rank);
                        slot_has_nonzero[slot_idx] = m.has_nonzero_delta;
                    }
                }
            }

            let to_bytes = |v: &[usize]| -> &[u8] {
                unsafe {
                    std::slice::from_raw_parts(
                        v.as_ptr() as *const u8,
                        v.len() * std::mem::size_of::<usize>(),
                    )
                }
            };
            let i32_bytes = |v: &[i32]| -> &[u8] {
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
            };
            let f32_bytes = |v: &[f32]| -> &[u8] {
                unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
            };

            self.tables.insert(
                key,
                LoRAModuleDispatchTables {
                    d_a_ptrs: DeviceBuf::from_host(self.lib.clone(), to_bytes(&a_ptrs))?,
                    d_b_ptrs: DeviceBuf::from_host(self.lib.clone(), to_bytes(&b_ptrs))?,
                    d_dora_ptrs: DeviceBuf::from_host(self.lib.clone(), to_bytes(&dora_ptrs))?,
                    d_ranks: DeviceBuf::from_host(self.lib.clone(), i32_bytes(&ranks))?,
                    d_scales: DeviceBuf::from_host(self.lib.clone(), f32_bytes(&scales))?,
                    has_dora,
                    dtype_code,
                    max_rank,
                    slot_has_nonzero,
                },
            );
        }
        Ok(())
    }

    #[inline]
    fn table_for(&self, key: &LoRAModuleKey) -> Option<&LoRAModuleDispatchTables> {
        self.tables.get(key)
    }

    #[inline]
    fn slot_has_nonzero_delta(&self, slot: usize) -> bool {
        self.slots
            .get(slot)
            .and_then(|s| s.as_ref())
            .is_some_and(|r| r.modules.values().any(|m| m.has_nonzero_delta))
    }
}

#[cfg(feature = "native")]
#[derive(Debug, Clone, Default)]
struct ActiveStepLoraPlan {
    has_active_lora: bool,
    num_segs: usize,
    has_d_out_slots: bool,
    active_slots: Vec<bool>,
    seg_indptr: Vec<i32>,
    seg_lora_slots: Vec<i32>,
}

#[cfg(feature = "native")]
struct ForkConvSnapshot {
    k_conv: Vec<DeviceBuf>,
    v_conv: Vec<DeviceBuf>,
    attn_conv: Vec<DeviceBuf>,
    mlp_conv: Vec<DeviceBuf>,
    dspark_aux_last: Vec<DeviceBuf>,
    dspark_ctx_pos: usize,
    dspark_aux_ready: bool,
}

#[cfg(feature = "native")]
pub struct InklingBatchExecutor {
    weights: Arc<InklingModelWeights>,
    kv_config: KVCacheConfig,
    kv_block_tokens: usize,
    kv_dtype: KvCacheDtype,
    max_num_seqs: usize,
    max_num_batched_tokens: usize,
    max_blocks_per_seq: usize,
    enforce_eager: bool,
    decode_graph_ladder: Vec<usize>,
    piecewise_token_ladder: Vec<usize>,
    prefill_graph_sizes: Vec<usize>,

    stream: *mut std::ffi::c_void,
    copy_stream: *mut std::ffi::c_void,
    swap_staging: PinnedHostBuf,
    h_verified_pinned: PinnedHostBuf,

    eff_layers: usize,
    is_local_eff: Vec<bool>,
    full_gid: Option<usize>,
    swa_gid: Option<usize>,
    dspark_gid: Option<usize>,

    group_mappers: Vec<GroupSlabMapper>,
    pending_swap_in_slabs: Vec<(u64, usize, u32)>,
    conv_restored_slots: HashSet<usize>,
    conv_mapper: Option<ConvSlabMapper>,
    fork_conv_snapshots: HashMap<u64, ForkConvSnapshot>,

    k_caches: Vec<DeviceBuf>,
    v_caches: Vec<DeviceBuf>,
    d_full_k_ptrs: Option<DeviceBuf>,
    d_full_v_ptrs: Option<DeviceBuf>,
    d_swa_k_ptrs: Option<DeviceBuf>,
    d_swa_v_ptrs: Option<DeviceBuf>,

    conv_snap_k: Vec<DeviceBuf>,
    conv_snap_v: Vec<DeviceBuf>,
    conv_snap_attn: Vec<DeviceBuf>,
    conv_snap_mlp: Vec<DeviceBuf>,

    d_slot_block_tables: Vec<DeviceBuf>,
    d_delta_staging: DeviceBuf,
    d_dspark_seq_bt: DeviceBuf,
    dspark: Option<DSpark7Drafter>,
    dflash2: Option<DFlash2Bridge>,
    spark_fast: Option<SparkFastExt>,
    dspark_ctx_pos_by_slot: Vec<usize>,
    dspark_aux_ready_by_slot: Vec<bool>,
    sam_history_by_slot: Vec<Vec<i32>>,
    wide_drafter: super::wide_drafter::WideStructuredDrafter,
    wide_cooldown_by_slot: Vec<u8>,
    use_spark_tree: bool,
    pending_tree_meta_ready: bool,
    save_batch_verify_conv: bool,
    use_varlen_affq4_greedy: bool,
    allow_varlen_direct_argmax: bool,
    used_direct_affq4_argmax: bool,
    batched_fp8_active: std::sync::atomic::AtomicBool,

    scale_mgr: KvScaleManager,
    d_k_scales: DeviceBuf,
    d_v_scales: DeviceBuf,
    d_k_inv_scales: DeviceBuf,
    d_v_inv_scales: DeviceBuf,
    d_k_amax: DeviceBuf,
    d_v_amax: DeviceBuf,

    scratch: BatchScratch,
    vision_scratch: Option<VisionScratch>,
    mm_encoder_cache: SharedMmEncoderCache,

    decode_graphs: HashMap<(usize, bool), CudaGraphExec>,
    piecewise_graphs: HashMap<PiecewiseGraphKey, CudaGraphExec>,
    full_varlen_graphs: HashMap<(usize, usize, usize, usize, bool, bool), CudaGraphExec>,
    full_varlen_warmed: HashMap<(usize, usize, usize, usize, bool, bool), u32>,
    prefill_graphs: HashMap<(usize, bool, bool), CudaGraphExec>,
    verify_graphs: HashMap<(usize, usize, bool, bool, bool, bool, bool), (CudaGraphExec, bool)>,

    healthy: Arc<AtomicBool>,
    dead_reason: Arc<Mutex<Option<String>>>,
    autotuner: Arc<AutotunerCache>,
    moe_caps: MoeKernelCaps,
    moe_m1_threshold: usize,
    lm_head_schedule: KernelSchedule,
    moe_plan_cache: HashMap<(i32, usize), MoeDispatchPlan>,
    prefill_plan_global: AttentionDispatchPlan,
    prefill_plan_swa: AttentionDispatchPlan,
    decode_plan_global: AttentionDispatchPlan,
    decode_plan_swa: AttentionDispatchPlan,
    #[allow(dead_code)]
    dynamic_flashinfer: DynamicFlashInfer,

    // Wave 6 M6.1-M6.3: Distributed, Sleep/Wake, RPC, Elastic EP & Multi-LoRA (#209-#233)
    wave6: InklingWave6Options,
    lora_manager: Option<SharedLoRAManager>,
    lora_gpu_pool: LoRAGpuPool,
    active_lora_plan: ActiveStepLoraPlan,
    pinned_id_to_slot: HashMap<u32, usize>,
    allocator: Arc<CuMemAllocator>,
    vmm_weight_scratch: DeviceBuf,
    collective_rpc: Arc<CollectiveRpcDispatcher>,
    elastic_coordinator: Arc<ElasticEpCoordinator>,
    #[allow(dead_code)]
    worker_pool: Arc<WorkerExecutionPool>,
    #[allow(dead_code)]
    multi_stream: Arc<MultiStreamCoordinator>,
    #[allow(dead_code)]
    comm: Arc<dyn CollectiveComm>,
    #[allow(dead_code)]
    tp_plan: TpShardingPlan,
    #[allow(dead_code)]
    pp_plan: PpStagePlan,
    #[allow(dead_code)]
    ep_plan: EpDispatchPlan,
    #[allow(dead_code)]
    etp_plan: EtpPlan,
    #[allow(dead_code)]
    cp_plan: CpRingPlan,
    sleeping: bool,
    sleep_level: Option<SleepLevel>,
    weights_valid: bool,
}

#[cfg(feature = "native")]
unsafe impl Send for InklingBatchExecutor {}

#[cfg(feature = "native")]
impl Drop for InklingBatchExecutor {
    fn drop(&mut self) {
        self.decode_graphs.clear();
        self.piecewise_graphs.clear();
        self.prefill_graphs.clear();
        self.verify_graphs.clear();
        unsafe {
            if !self.copy_stream.is_null() {
                let _ = (self.weights.lib.cuda_stream_destroy)(self.copy_stream);
                self.copy_stream = std::ptr::null_mut();
            }
            if !self.stream.is_null() {
                let _ = (self.weights.lib.cuda_stream_destroy)(self.stream);
                self.stream = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(feature = "native")]
impl InklingModelWeights {
    fn has_swizzled_moe_scales(&self) -> bool {
        self.layers.iter().any(|l| l.moe.has_swizzled_scales())
    }

    fn load_from_dir(
        resolved_dir: &Path,
        lib: Arc<KernelLibrary>,
        config: InklingConfig,
        generation_config: GenerationConfig,
        tokenizer_meta: Option<TokenizerConfigMeta>,
        opts: &InklingEngineOptions,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let mtp_config = config.parsed_mtp_config();
        let eos_token_ids = config.eos_token_ids(Some(&generation_config));
        let protect_special_from_id = config.protect_special_tokens_from_id(Some(resolved_dir));
        let max_position_embeddings = config.max_model_len();

        let gpu_arch = lib.device_info_or_default();
        let quantization_config = config
            .parsed_quantization_config(Some(resolved_dir), opts.quantization)
            .map_err(|e| format!("quantization config error: {}", e))?;
        let reader = UnifiedWeightReader::open_dir(resolved_dir, opts.load_format)?;
        let mut uploader = AsyncWeightUploader::new(lib.clone());
        let tokenizer = Arc::new(
            tokenizers::Tokenizer::from_file(resolved_dir.join("tokenizer.json"))
                .map_err(|e| format!("failed to load tokenizer.json: {}", e))?,
        );

        let tc = &config.text_config;
        let n_layers = tc.num_hidden_layers;
        let k_conv = tc.sconv_kernel_size.max(1);

        let default_passes = tc.loop_config.as_ref().map(|l| l.num_passes).unwrap_or(1);
        let gate_rank = tc.loop_config.as_ref().map(|l| l.gate_rank).unwrap_or(64);
        let num_passes = opts
            .num_passes_override
            .unwrap_or(default_passes)
            .clamp(1, default_passes);
        let prefill_passes = opts
            .prefill_passes_override
            .unwrap_or(num_passes)
            .clamp(1, num_passes);
        let loopcd_omega_max = if opts.loopcd_omega_max > 0.0 && num_passes < 2 {
            tracing::warn!(
                num_passes = num_passes,
                "LoopCD requires num_passes >= 2; disabling LoopCD"
            );
            0.0
        } else {
            opts.loopcd_omega_max.max(0.0)
        };

        let vocab = reader
            .tensor_meta("model.llm.embed.weight")
            .and_then(|d| d.shape.first().copied())
            .unwrap_or(tc.vocab_size);
        let unpadded_vocab_size = tc.unpadded_vocab_size.min(vocab);

        let alloc_for = |name: &str| -> Result<DeviceBuf, String> {
            let meta = reader
                .tensor_meta(name)
                .ok_or_else(|| format!("tensor not found: {}", name))?;
            DeviceBuf::alloc(lib.clone(), meta.nbytes)
        };
        let alloc_f32_spine_for = |name: &str| -> Result<DeviceBuf, String> {
            assert_f32_spine_dtype(&reader, name)?;
            alloc_for(name)
        };

        let mut embed_tokens = alloc_for("model.llm.embed.weight")?;
        let mut embed_norm = alloc_for("model.llm.embed_norm.weight")?;
        let mut final_norm = alloc_for("model.llm.norm.weight")?;
        let lm_head_lin = load_quantized_linear_async(
            &reader,
            &lib,
            &mut uploader,
            &gpu_arch,
            &quantization_config,
            "model.llm.unembed",
            vocab,
            tc.hidden_size,
        )?;
        let lm_head = ParallelLMHead::from_quantized(
            lm_head_lin,
            VocabParallelSpec::single_gpu(unpadded_vocab_size),
            tc.final_logit_softcapping.unwrap_or(0.0),
        );
        let mut attn_res_output_query = alloc_f32_spine_for("model.llm.attn_res.output_query")?;

        let mut attn_res_attn_names = Vec::with_capacity(n_layers.saturating_sub(1));
        let mut attn_res_attn_queries = Vec::with_capacity(n_layers.saturating_sub(1));
        for i in 0..n_layers.saturating_sub(1) {
            let name = format!("model.llm.attn_res.attn_queries.{}", i);
            attn_res_attn_queries.push(alloc_f32_spine_for(&name)?);
            attn_res_attn_names.push(name);
        }
        let mut attn_res_mlp_names = Vec::with_capacity(n_layers);
        let mut attn_res_mlp_queries = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let name = format!("model.llm.attn_res.mlp_queries.{}", i);
            attn_res_mlp_queries.push(alloc_f32_spine_for(&name)?);
            attn_res_mlp_names.push(name);
        }

        {
            let mut batch_tasks = Vec::with_capacity(4 + attn_res_attn_queries.len() + attn_res_mlp_queries.len());
            batch_tasks.push(AsyncUploadTask {
                name: "model.llm.embed.weight",
                dst: embed_tokens.as_mut_ptr(),
                transform: None,
            });
            batch_tasks.push(AsyncUploadTask {
                name: "model.llm.embed_norm.weight",
                dst: embed_norm.as_mut_ptr(),
                transform: None,
            });
            batch_tasks.push(AsyncUploadTask {
                name: "model.llm.norm.weight",
                dst: final_norm.as_mut_ptr(),
                transform: None,
            });
            batch_tasks.push(AsyncUploadTask {
                name: "model.llm.attn_res.output_query",
                dst: attn_res_output_query.as_mut_ptr(),
                transform: None,
            });
            for (name, buf) in attn_res_attn_names.iter().zip(attn_res_attn_queries.iter_mut()) {
                batch_tasks.push(AsyncUploadTask {
                    name: name.as_str(),
                    dst: buf.as_mut_ptr(),
                    transform: None,
                });
            }
            for (name, buf) in attn_res_mlp_names.iter().zip(attn_res_mlp_queries.iter_mut()) {
                batch_tasks.push(AsyncUploadTask {
                    name: name.as_str(),
                    dst: buf.as_mut_ptr(),
                    transform: None,
                });
            }
            uploader.upload_batch_parallel(&reader, &batch_tasks)?;
        }

        let cross_pass_queries = load_opt_f32_spine_tensor_async(
            &reader,
            &lib,
            &mut uploader,
            "model.llm.middle_cycle_cross_pass_queries",
        )?;
        let cross_pass_kv_queries = load_opt_f32_spine_tensor_async(
            &reader,
            &lib,
            &mut uploader,
            "model.llm.middle_cycle_cross_pass_kv_queries",
        )?;

        tracing::info!(n_layers = n_layers, "InklingModelWeights: base tensors queued, loading layers");
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("model.llm.layers.{}", i);
            let is_local = tc.local_layer_ids.contains(&i);
            let (q_norm, k_norm, v_norm) =
                if reader.contains_tensor(&format!("{}.attn_norm.weight", p)) {
                    (
                        load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.attn_norm.weight", p))?,
                        None,
                        None,
                    )
                } else {
                    (
                        load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.q_input_norm.weight", p))?,
                        load_opt_tensor_async(&reader, &lib, &mut uploader, &format!("{}.k_input_norm.weight", p))?,
                        load_opt_tensor_async(&reader, &lib, &mut uploader, &format!("{}.v_input_norm.weight", p))?,
                    )
                };
            let mlp_norm = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.mlp_norm.weight", p))?;
            let q_proj_dim = tc.num_attention_heads * tc.head_dim;
            let kv_proj_dim = tc.num_key_value_heads * tc.head_dim;
            let r_proj_dim = tc.num_attention_heads * tc.d_rel;
            let wq = load_quantized_linear_async(
                &reader, &lib, &mut uploader, &gpu_arch, &quantization_config,
                &format!("{}.attn.wq_du", p), q_proj_dim, tc.hidden_size,
            )?;
            let wk = load_quantized_linear_async(
                &reader, &lib, &mut uploader, &gpu_arch, &quantization_config,
                &format!("{}.attn.wk_dv", p), kv_proj_dim, tc.hidden_size,
            )?;
            let wv = load_quantized_linear_async(
                &reader, &lib, &mut uploader, &gpu_arch, &quantization_config,
                &format!("{}.attn.wv_dv", p), kv_proj_dim, tc.hidden_size,
            )?;
            let wr = load_quantized_linear_async(
                &reader, &lib, &mut uploader, &gpu_arch, &quantization_config,
                &format!("{}.attn.wr_du", p), r_proj_dim, tc.hidden_size,
            )?;
            let gate_attn = load_quantized_linear_async(
                &reader, &lib, &mut uploader, &gpu_arch, &quantization_config,
                &format!("{}.attn.gate_attn", p), q_proj_dim, tc.hidden_size,
            )?;
            let attn_sink_proj = load_quantized_linear_async(
                &reader, &lib, &mut uploader, &gpu_arch, &quantization_config,
                &format!("{}.attn.attn_sink_proj", p), tc.num_attention_heads, tc.hidden_size,
            )?;
            let wo = load_quantized_linear_async(
                &reader, &lib, &mut uploader, &gpu_arch, &quantization_config,
                &format!("{}.attn.wo_ud", p), tc.hidden_size, q_proj_dim,
            )?;
            let q_l2_scale = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.attn.q_l2_clip.scale", p))?;
            let rel_l2_scale =
                load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.attn.rel_l2_clip.scale", p))?;
            let rel_logits_proj =
                load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.attn.rel_logits_proj.proj", p))?;
            let k_sconv = load_sconv_weight_async(&reader, &lib, &mut uploader, &format!("{}.attn.k_sconv", p), k_conv)?;
            let v_sconv = load_sconv_weight_async(&reader, &lib, &mut uploader, &format!("{}.attn.v_sconv", p), k_conv)?;
            let k_dyn_key = format!("{}.attn.k_sconv.weight_proj", p);
            let v_dyn_key = format!("{}.attn.v_sconv.weight_proj", p);
            let k_sconv_dyn = if reader.contains_tensor(&k_dyn_key) {
                Some(load_tensor_async(&reader, &lib, &mut uploader, &k_dyn_key)?)
            } else {
                None
            };
            let v_sconv_dyn = if reader.contains_tensor(&v_dyn_key) {
                Some(load_tensor_async(&reader, &lib, &mut uploader, &v_dyn_key)?)
            } else {
                None
            };
            let attn_sconv = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.attn_sconv.weight", p))?;
            let mlp_sconv = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.mlp_sconv.weight", p))?;
            let router_w = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}.mlp.gate.weight", p))?;
            let router_bias = load_f32_spine_tensor_async(&reader, &lib, &mut uploader, &format!("{}.mlp.gate.bias", p))?;

            let controllers =
                if reader.contains_tensor(&format!("{}.controllers.attn.down_weight", p)) {
                    let c_pfx = format!("{}.controllers", p);
                    Some(LoopControllers {
                        attn: load_controller_async(&reader, &lib, &mut uploader, &format!("{}.attn", c_pfx))?,
                        k: load_controller_async(&reader, &lib, &mut uploader, &format!("{}.k", c_pfx))?,
                        v: load_controller_async(&reader, &lib, &mut uploader, &format!("{}.v", c_pfx))?,
                        mlp: load_controller_async(&reader, &lib, &mut uploader, &format!("{}.mlp", c_pfx))?,
                    })
                } else {
                    None
                };

            let layer_scheme = quantization_config.resolve_moe_layer_scheme(i, &|name| {
                reader
                    .tensor_meta(name)
                    .map(|m| (m.dtype.as_safetensors_str().to_string(), m.shape.clone()))
            });
            let swizzle_fmt = SwizzleFormat::for_arch(layer_scheme.method, &gpu_arch);

            let w13_nv_key = format!("{}.mlp.experts.w13_packed_u8", p);
            let w13_key = format!("{}.mlp.experts.w13_weight", p);
            let moe = if reader.contains_tensor(&w13_nv_key) {
                let w13 = load_tensor_async(&reader, &lib, &mut uploader, &w13_nv_key)?;
                let w13_scale_key = format!("{}_scale_fp8", w13_nv_key);
                let w13_scale = load_tensor_async(&reader, &lib, &mut uploader, &w13_scale_key)?;
                let w13_scale_swizzled = build_swizzled_moe_scale(
                    &reader,
                    &lib,
                    &mut uploader,
                    &w13_scale_key,
                    &w13_scale,
                    swizzle_fmt,
                )?;
                let w13_amax = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}_amax_f32", w13_nv_key))?;
                let w13_denom = read_scalar_f32(&reader, &format!("{}_denom_f32", w13_nv_key), 2688.0);
                let w2_nv_key = format!("{}.mlp.experts.w2_packed_u8", p);
                let w2 = load_tensor_async(&reader, &lib, &mut uploader, &w2_nv_key)?;
                let w2_scale_key = format!("{}_scale_fp8", w2_nv_key);
                let w2_scale = load_tensor_async(&reader, &lib, &mut uploader, &w2_scale_key)?;
                let w2_scale_swizzled = build_swizzled_moe_scale(
                    &reader,
                    &lib,
                    &mut uploader,
                    &w2_scale_key,
                    &w2_scale,
                    swizzle_fmt,
                )?;
                let w2_amax = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}_amax_f32", w2_nv_key))?;
                let w2_denom = read_scalar_f32(&reader, &format!("{}_denom_f32", w2_nv_key), 2688.0);
                MoeWeights::Nvfp4 {
                    w13,
                    w13_scale,
                    w13_scale_swizzled,
                    w13_amax,
                    w13_denom,
                    w2,
                    w2_scale,
                    w2_scale_swizzled,
                    w2_amax,
                    w2_denom,
                }
            } else if reader
                .tensor_meta(&w13_key)
                .is_some_and(|d| d.dtype == crate::inkling_engine::safetensors_loader::WeightDtype::U8)
            {
                let w13 = load_tensor_async(&reader, &lib, &mut uploader, &w13_key)?;
                let w13_scale_key = format!("{}_scale", w13_key);
                let w13_scale = load_tensor_async(&reader, &lib, &mut uploader, &w13_scale_key)?;
                let w13_scale_swizzled = build_swizzled_moe_scale(
                    &reader,
                    &lib,
                    &mut uploader,
                    &w13_scale_key,
                    &w13_scale,
                    swizzle_fmt,
                )?;
                let w13_amax = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}_amax", w13_key))?;
                let w13_denom =
                    read_scalar_f32(&reader, &format!("{}_outer_scale_denominator", w13_key), 2688.0);
                let w2_key = format!("{}.mlp.experts.w2_weight", p);
                let w2 = load_tensor_async(&reader, &lib, &mut uploader, &w2_key)?;
                let w2_scale_key = format!("{}_scale", w2_key);
                let w2_scale = load_tensor_async(&reader, &lib, &mut uploader, &w2_scale_key)?;
                let w2_scale_swizzled = build_swizzled_moe_scale(
                    &reader,
                    &lib,
                    &mut uploader,
                    &w2_scale_key,
                    &w2_scale,
                    swizzle_fmt,
                )?;
                let w2_amax = load_tensor_async(&reader, &lib, &mut uploader, &format!("{}_amax", w2_key))?;
                let w2_denom =
                    read_scalar_f32(&reader, &format!("{}_outer_scale_denominator", w2_key), 2688.0);
                MoeWeights::Nvfp4 {
                    w13,
                    w13_scale,
                    w13_scale_swizzled,
                    w13_amax,
                    w13_denom,
                    w2,
                    w2_scale,
                    w2_scale_swizzled,
                    w2_amax,
                    w2_denom,
                }
            } else if matches!(
                reader.tensor_meta(&w13_key).map(|m| m.dtype),
                Some(WeightDtype::BF16 | WeightDtype::F16 | WeightDtype::F32)
            ) {
                let w13 = load_tensor_async(&reader, &lib, &mut uploader, &w13_key)?;
                let w2_key = format!("{}.mlp.experts.w2_weight", p);
                let w2 = load_tensor_async(&reader, &lib, &mut uploader, &w2_key)?;
                MoeWeights::Bf16 { w13, w2 }
            } else {
                let w13 = load_tensor_async(&reader, &lib, &mut uploader, &w13_key)?;
                let w13_scale_key = format!("{}_scale", w13_key);
                let w13_scale = load_tensor_async(&reader, &lib, &mut uploader, &w13_scale_key)?;
                let w2_key = format!("{}.mlp.experts.w2_weight", p);
                let w2 = load_tensor_async(&reader, &lib, &mut uploader, &w2_key)?;
                let w2_scale_key = format!("{}_scale", w2_key);
                let w2_scale = load_tensor_async(&reader, &lib, &mut uploader, &w2_scale_key)?;
                let w13_scale_meta = reader.tensor_meta(&w13_scale_key);
                let is_mxfp8 = layer_scheme.method == QuantMethod::ModelOptMxfp8
                    || w13_scale_meta.is_some_and(|sm| sm.dtype == WeightDtype::U8);
                if is_mxfp8 {
                    let mxfp8_swizzle = SwizzleFormat::for_arch(QuantMethod::ModelOptMxfp8, &gpu_arch);
                    let w13_scale_swizzled = build_swizzled_moe_scale(
                        &reader,
                        &lib,
                        &mut uploader,
                        &w13_scale_key,
                        &w13_scale,
                        mxfp8_swizzle,
                    )?;
                    let w2_scale_swizzled = build_swizzled_moe_scale(
                        &reader,
                        &lib,
                        &mut uploader,
                        &w2_scale_key,
                        &w2_scale,
                        mxfp8_swizzle,
                    )?;
                    MoeWeights::Mxfp8 {
                        w13,
                        w13_scale,
                        w13_scale_swizzled,
                        w2,
                        w2_scale,
                        w2_scale_swizzled,
                    }
                } else {
                    let granularity = if layer_scheme.method == QuantMethod::Fp8Blockwise128
                        || matches!(layer_scheme.scale_granularity, ScaleGranularity::Block2D(_))
                        || w13_scale_meta.is_some_and(|sm| {
                            sm.shape.len() == 3
                                && sm.shape[1] == (tc.intermediate_size * 2).div_ceil(128)
                                && sm.shape[2] == tc.hidden_size.div_ceil(128)
                        }) {
                        ScaleGranularity::Block2D([128, 128])
                    } else {
                        layer_scheme.scale_granularity
                    };
                    MoeWeights::Fp8 {
                        w13,
                        w13_scale,
                        w2,
                        w2_scale,
                        granularity,
                    }
                }
            };

            layers.push(LayerWeights {
                is_local,
                q_norm,
                k_norm,
                v_norm,
                mlp_norm,
                wq,
                wk,
                wv,
                wr,
                gate_attn,
                attn_sink_proj,
                wo,
                q_l2_scale,
                rel_l2_scale,
                rel_logits_proj,
                k_sconv,
                v_sconv,
                k_sconv_dyn,
                v_sconv_dyn,
                attn_sconv,
                mlp_sconv,
                router_w,
                router_bias,
                controllers,
                moe,
            });
        }

        let mut vis_cfg = config
            .effective_vision_config(Some(resolved_dir))
            .map_err(|e| format!("vision config error: {}", e))?;
        if let Some(ref kw) = opts.mm_processor_kwargs {
            vis_cfg
                .apply_processor_kwargs(kw)
                .map_err(|e| format!("mm_processor_kwargs error: {}", e))?;
        }
        tracing::info!("InklingModelWeights: LLM layers loaded, loading optional vision tower");
        let vision_tower = VisionTowerWeights::load_opt(
            &reader,
            &lib,
            &mut uploader,
            &vis_cfg,
            tc.hidden_size,
        )?;
        let rope_config = if tc.uses_rope() {
            Some(RopeConfig::from_text_config(tc))
        } else {
            None
        };

        // Synchronize and drop all PinnedHostBufs & upload streams strictly BEFORE
        // InklingBatchExecutor::new invokes mem_get_info() (#159).
        tracing::info!(has_vision = vision_tower.is_some(), "InklingModelWeights: syncing AsyncWeightUploader");
        uploader.finish()?;
        tracing::info!("InklingModelWeights: weights upload complete");

        let default_clean = opts
            .clean_up_tokenization_spaces
            .or_else(|| tokenizer_meta.as_ref().and_then(|m| m.clean_up_tokenization_spaces))
            .unwrap_or(false);

        Ok(Self {
            config,
            generation_config,
            tokenizer_meta,
            mtp_config,
            vocab_size: vocab,
            unpadded_vocab_size,
            max_position_embeddings,
            eos_token_ids,
            protect_special_from_id,
            num_passes,
            prefill_passes,
            loopcd_omega_max,
            gate_rank,
            default_tool_call_parser: opts
                .tool_call_parser
                .clone()
                .unwrap_or_else(|| "inkling".to_string()),
            default_reasoning_parser: opts
                .reasoning_parser
                .clone()
                .unwrap_or_else(|| "inkling".to_string()),
            default_enable_auto_tool_choice: opts.enable_auto_tool_choice,
            default_tool_loop_guard: opts.tool_loop_guard,
            default_spaces_between_special_tokens: opts.spaces_between_special_tokens,
            default_clean_up_tokenization_spaces: default_clean,
            gpu_arch,
            quantization_config,
            lib,
            tokenizer,
            embed_tokens,
            embed_norm,
            final_norm,
            lm_head,
            attn_res_attn_queries,
            attn_res_mlp_queries,
            attn_res_output_query,
            cross_pass_queries,
            cross_pass_kv_queries,
            layers,
            vision_tower,
            rope_config,
        })
    }

    fn effective_layers(&self) -> usize {
        let n_layers = self.config.text_config.num_hidden_layers;
        match &self.config.text_config.loop_config {
            Some(lc) => {
                let core_len = lc.core_end.saturating_sub(lc.core_start);
                (n_layers - core_len) + core_len * self.num_passes
            }
            None => n_layers,
        }
    }

    fn build_visits(&self, passes: usize, run_loopcd: bool) -> Vec<(usize, usize, usize, bool)> {
        let tc = &self.config.text_config;
        let (core_start, core_end) = match &tc.loop_config {
            Some(lc) => (lc.core_start, lc.core_end),
            None => (0, 0),
        };
        let core_len = core_end.saturating_sub(core_start);
        let coda_eff_start = core_start + self.num_passes * core_len;
        let coda_len = self.layers.len().saturating_sub(core_end);
        let mut visits = Vec::with_capacity(self.effective_layers() + coda_len);
        if core_end > core_start {
            for l in 0..core_start {
                visits.push((l, 0, l, false));
            }
            for p in 0..passes {
                for l in core_start..core_end {
                    let eff = core_start + p * core_len + (l - core_start);
                    visits.push((l, p, eff, false));
                }
                if p == 0 && run_loopcd {
                    for l in core_end..self.layers.len() {
                        let eff = coda_eff_start + (l - core_end);
                        visits.push((l, 0, eff, true));
                    }
                }
            }
            for l in core_end..self.layers.len() {
                let eff = coda_eff_start + (l - core_end);
                visits.push((l, passes - 1, eff, false));
            }
        } else {
            for l in 0..self.layers.len() {
                visits.push((l, 0, l, false));
            }
        }
        visits
    }
}

#[cfg(feature = "native")]
impl InklingBatchExecutor {
    fn classify_err(msg: &str, seq_ids: &[u64]) -> BatchExecError {
        if EngineError::is_oom_error_message(msg) {
            BatchExecError::OutOfMemory {
                message: msg.to_string(),
            }
        } else {
            let lower = msg.to_ascii_lowercase();
            if lower.contains("rc=700")
                || lower.contains("rc=719")
                || lower.contains("rc=710")
                || lower.contains("rc=3")
                || lower.contains("cuda_graph_launch")
                || lower.contains("cuda_stream_sync")
                || lower.contains("cuda_d2h")
                || lower.contains("cuda_h2d")
                || lower.contains("cuda_d2d")
                || seq_ids.is_empty()
            {
                BatchExecError::FatalDeviceError {
                    message: msg.to_string(),
                }
            } else {
                BatchExecError::SequenceFailed {
                    seq_ids: seq_ids.to_vec(),
                    error: EngineError::internal_cuda(msg.to_string()),
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        weights: Arc<InklingModelWeights>,
        resolved_dir: &Path,
        opts: &InklingEngineOptions,
        wave3: &InklingWave3Options,
        wave6: &InklingWave6Options,
        lora_manager: Option<SharedLoRAManager>,
        allocator: Arc<CuMemAllocator>,
        collective_rpc: Arc<CollectiveRpcDispatcher>,
        elastic_coordinator: Arc<ElasticEpCoordinator>,
        worker_pool: Arc<WorkerExecutionPool>,
        multi_stream: Arc<MultiStreamCoordinator>,
        comm: Arc<dyn CollectiveComm>,
        tp_plan: TpShardingPlan,
        pp_plan: PpStagePlan,
        ep_plan: EpDispatchPlan,
        etp_plan: EtpPlan,
        cp_plan: CpRingPlan,
        mm_encoder_cache: SharedMmEncoderCache,
        healthy: Arc<AtomicBool>,
        dead_reason: Arc<Mutex<Option<String>>>,
    ) -> Result<(Self, KVCacheConfig, usize), Box<dyn std::error::Error + Send + Sync>> {
        let lib = weights.lib.clone();
        let tc = &weights.config.text_config;
        let h_dim = tc.hidden_size;
        let n_heads = tc.num_attention_heads;
        let n_kv_heads = tc.num_key_value_heads;
        let head_dim = tc.head_dim;
        let n_experts = tc.num_routed_experts;
        let k_conv = tc.sconv_kernel_size.max(1);
        let eff_layers = weights.effective_layers();

        let block_size = crate::inkling_engine::paged_kv::validate_block_size(wave3.block_size)?;
        let resolved_kv_dtype = crate::inkling_engine::paged_kv::resolve_kv_dtype(
            wave3.kv_cache_dtype,
            KvCacheDtype::Bf16,
        );
        if resolved_kv_dtype == KvCacheDtype::Int4 {
            return Err("kv_cache_dtype=int4 is not yet supported on GPU execution path".into());
        }

        let max_num_seqs = wave3.max_num_seqs.max(1);
        let max_num_batched_tokens = wave3.max_num_batched_tokens.max(1);
        let default_passes = tc.loop_config.as_ref().map(|l| l.num_passes).unwrap_or(1);
        let cli_spec = wave3
            .resolved_speculative_cli_config()
            .map_err(|e| e.to_string())?;
        let cli_wants_dspark = cli_spec.as_ref().is_some_and(|c| {
            c.method.as_deref().is_some_and(|m| {
                matches!(
                    m.trim().to_ascii_lowercase().as_str(),
                    "dspark" | "dspark7" | "mtp"
                )
            })
        });
        let has_dflash2_dir = std::env::var("SPARK_PLUG_DFLASH2_DIR")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
        let want_dspark = (opts.enable_dspark || cli_wants_dspark)
            && !has_dflash2_dir
            && weights.num_passes == default_passes
            && resolved_dir.join("mtp.safetensors").exists();

        let mut stream: *mut std::ffi::c_void = std::ptr::null_mut();
        let s_rc = unsafe { (lib.cuda_stream_create)(&mut stream) };
        if s_rc != 0 || stream.is_null() {
            return Err(Box::new(EngineError::from_kernel_rc(
                "spark_plug_cuda_stream_create",
                s_rc,
            )));
        }
        let mut copy_stream: *mut std::ffi::c_void = std::ptr::null_mut();
        let cs_rc = unsafe { (lib.cuda_stream_create)(&mut copy_stream) };
        if cs_rc != 0 || copy_stream.is_null() {
            unsafe {
                let _ = (lib.cuda_stream_destroy)(stream);
            }
            return Err(Box::new(EngineError::from_kernel_rc(
                "spark_plug_cuda_stream_create(copy)",
                cs_rc,
            )));
        }

        lib.ensure_paged_gqa_varlen_scratch(
            max_num_seqs.max(16),
            max_num_batched_tokens,
            n_heads,
            head_dim,
            16,
        )?;
        lib.ensure_router_scratch(max_num_batched_tokens.max(max_num_seqs), n_experts)?;
        let _ = lib.ensure_cublaslt_workspace(32 * 1024 * 1024);
        unsafe {
            let _ = (lib.cublas_init)(stream);
        }

        let eff_max_model_len = wave3
            .max_model_len
            .unwrap_or(weights.max_position_embeddings)
            .min(weights.max_position_embeddings.max(1))
            .max(1);

        // Compute VRAM budget (#97) or preserve opts.max_kv_blocks when gpu_memory_utilization is None.
        let mut max_blocks_per_seq = eff_max_model_len.div_ceil(block_size).max(1);
        let prelim_max_bps = max_blocks_per_seq.max(opts.max_kv_blocks.max(1));
        let _ = prelim_max_bps;

        let mut scratch = BatchScratch::alloc(
            &weights,
            max_num_batched_tokens,
            max_num_seqs,
            eff_layers,
            wave6.lora_config.enable_lora,
            wave6.lora_config.max_lora_rank,
        )?;

        // Load DSpark weights + scratch BEFORE mem_get_info() so VRAM profiling accurately reflects mtp.safetensors (#97).
        tracing::info!(want_dspark = want_dspark, "InklingBatchExecutor: scratch allocated, loading optional DSpark");
        let mut dspark = if want_dspark {
            DSpark7Drafter::try_load_weights_and_scratch_with_block_size(
                resolved_dir,
                lib.clone(),
                &weights.lm_head,
                &weights.config,
                max_num_batched_tokens.max(MAX_BATCH_TOKENS),
                Some(block_size),
                stream,
            )?
        } else {
            None
        };
        let dspark_enabled = dspark.is_some();

        // Allocate VisionScratch BEFORE mem_get_info() / compute_vram_kv_budget (#97, #239).
        tracing::info!(dspark_enabled = dspark_enabled, "InklingBatchExecutor: allocating optional VisionScratch");
        let vision_scratch = if let Some(ref vt) = weights.vision_tower {
            Some(VisionScratch::alloc(lib.clone(), vt)?)
        } else {
            None
        };
        let mm_cache_budget = if weights.vision_tower.is_some() {
            mm_encoder_cache
                .lock()
                .map(|c| c.max_bytes())
                .unwrap_or(0)
        } else {
            0
        };

        // Dummy forward warmup for activation & cuBLAS workspace profiling (#97).
        if wave3.gpu_memory_utilization.is_some() {
            let dummy_t = max_num_batched_tokens.min(32).max(1) as i32;
            unsafe {
                let _ = (lib.cuda_memset_zero)(
                    scratch.token_ids.as_mut_ptr(),
                    (dummy_t as usize) * 4,
                    stream,
                );
                let _ = (lib.embedding_lookup_bf16_batch)(
                    weights.embed_tokens.as_ptr(),
                    scratch.x_q.as_mut_ptr(),
                    scratch.token_ids.as_ptr() as *const i32,
                    dummy_t,
                    h_dim as i32,
                    stream,
                );
                let _ = (lib.rmsnorm_bf16)(
                    scratch.x_q.as_ptr(),
                    weights.final_norm.as_ptr(),
                    scratch.final_h.as_mut_ptr(),
                    dummy_t,
                    h_dim as i32,
                    tc.rms_norm_eps,
                    stream,
                );
                let _ = weights.lm_head.forward(
                    &lib,
                    scratch.final_h.as_ptr(),
                    scratch.logits.as_mut_ptr(),
                    scratch.gemm_act_q.as_mut_ptr(),
                    scratch.gemm_act_scale.as_mut_ptr(),
                    std::ptr::null_mut(),
                    (dummy_t.min(max_num_seqs as i32)).max(1) as usize,
                    weights.unpadded_vocab_size,
                    None,
                    stream,
                );
                let _ = (lib.cuda_stream_sync)(stream);
            }
        }

        let (total_pages, per_group_blocks, full_blocks, swa_blocks, conv_blocks, dspark_blocks) =
            if let Some(util) = wave3.gpu_memory_utilization {
                let graph_reserve: usize = if wave3.enforce_eager {
                    0
                } else {
                    64 * 1024 * 1024
                };
                let activation_overhead = graph_reserve.saturating_add(mm_cache_budget);
                match lib.mem_get_info() {
                    Ok((free_vram, total_vram)) => {
                        let prof = compute_vram_kv_budget_with_max_seqs(
                            free_vram,
                            total_vram,
                            util,
                            activation_overhead,
                            &weights.config,
                            block_size,
                            resolved_kv_dtype,
                            dspark_enabled,
                            max_num_seqs,
                        )?;
                        tracing::info!(
                            free_vram = free_vram,
                            total_vram = total_vram,
                            util = util,
                            total_pages = prof.total_pages,
                            per_group_blocks = prof.per_group_blocks,
                            full_blocks = prof.full_blocks,
                            swa_blocks = prof.swa_blocks,
                            conv_blocks = prof.conv_blocks,
                            dspark_blocks = prof.dspark_blocks,
                            page_size_bytes = prof.page_size_bytes,
                            "VRAM profiling computed decoupled unified KV page budget (#97)"
                        );
                        (
                            prof.total_pages,
                            prof.per_group_blocks,
                            prof.full_blocks,
                            prof.swa_blocks,
                            prof.conv_blocks,
                            prof.dspark_blocks,
                        )
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            fallback_kv_blocks = opts.max_kv_blocks,
                            "mem_get_info unavailable in kernel .so; falling back to max_kv_blocks"
                        );
                        let probe = KVCacheConfig::from_inkling_config(
                            &weights.config,
                            block_size,
                            resolved_kv_dtype,
                            dspark_enabled,
                            wave3.enable_prefix_caching,
                            wave3.prefix_hash_algo,
                            1,
                        )?;
                        let sum_ppb: usize = probe
                            .groups
                            .iter()
                            .map(|g| g.pages_per_block)
                            .sum::<usize>()
                            .max(1);
                        let b = opts.max_kv_blocks.max(1);
                        (b * sum_ppb, b, b, b, b, b)
                    }
                }
            } else {
                let probe = KVCacheConfig::from_inkling_config(
                    &weights.config,
                    block_size,
                    resolved_kv_dtype,
                    dspark_enabled,
                    wave3.enable_prefix_caching,
                    wave3.prefix_hash_algo,
                    1,
                )?;
                let sum_ppb: usize = probe
                    .groups
                    .iter()
                    .map(|g| g.pages_per_block)
                    .sum::<usize>()
                    .max(1);
                let b = opts.max_kv_blocks.max(1);
                (b * sum_ppb, b, b, b, b, b)
            };

        let mut kv_config = KVCacheConfig::from_inkling_config(
            &weights.config,
            block_size,
            resolved_kv_dtype,
            dspark_enabled,
            wave3.enable_prefix_caching,
            wave3.prefix_hash_algo,
            total_pages,
        )?;
        let effective_max_kv_blocks = full_blocks.max(per_group_blocks);
        kv_config.max_blocks_per_group = Some(effective_max_kv_blocks);
        max_blocks_per_seq = max_blocks_per_seq.max(per_group_blocks);
        if full_blocks > conv_blocks && conv_blocks > 0 {
            let model_blocks = eff_max_model_len.div_ceil(block_size).max(1);
            if model_blocks > conv_blocks {
                let stride = model_blocks.div_ceil((conv_blocks / 2).max(1)).max(1);
                for g in &mut kv_config.groups {
                    if let KvGroupKind::ShortConv1DState {
                        ref mut snapshot_stride_blocks,
                        ..
                    } = g.kind
                    {
                        *snapshot_stride_blocks = stride;
                    }
                }
            }
        }
        let group_blocks: Vec<usize> = kv_config
            .groups
            .iter()
            .map(|g| match g.kind {
                KvGroupKind::FullAttention => full_blocks.max(1),
                KvGroupKind::SlidingWindowAttention { .. } => swa_blocks.max(1),
                KvGroupKind::ShortConv1DState { .. } => conv_blocks.max(1),
                KvGroupKind::DSparkDraft { .. } => dspark_blocks.max(1),
            })
            .collect();

        let full_gid = kv_config
            .groups
            .iter()
            .find(|g| matches!(g.kind, KvGroupKind::FullAttention))
            .map(|g| g.group_id);
        let swa_gid = kv_config
            .groups
            .iter()
            .find(|g| matches!(g.kind, KvGroupKind::SlidingWindowAttention { .. }))
            .map(|g| g.group_id);
        let conv_gid = kv_config
            .groups
            .iter()
            .find(|g| matches!(g.kind, KvGroupKind::ShortConv1DState { .. }))
            .map(|g| g.group_id);
        let dspark_gid = kv_config
            .groups
            .iter()
            .find(|g| matches!(g.kind, KvGroupKind::DSparkDraft { .. }))
            .map(|g| g.group_id);

        let mut is_local_eff = vec![false; eff_layers];
        for (l, _p, eff, _) in weights.build_visits(weights.num_passes, false) {
            if eff < eff_layers {
                is_local_eff[eff] = weights.layers[l].is_local;
            }
        }

        let elem_bytes = match resolved_kv_dtype {
            KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 | KvCacheDtype::Int8 => 1usize,
            _ => 2usize,
        };
        let layer_block_bytes = block_size * n_kv_heads * head_dim * elem_bytes;

        let mut k_caches = Vec::with_capacity(eff_layers);
        let mut v_caches = Vec::with_capacity(eff_layers);
        let mut full_k_ptrs: Vec<*mut std::ffi::c_void> = Vec::new();
        let mut full_v_ptrs: Vec<*mut std::ffi::c_void> = Vec::new();
        let mut swa_k_ptrs: Vec<*mut std::ffi::c_void> = Vec::new();
        let mut swa_v_ptrs: Vec<*mut std::ffi::c_void> = Vec::new();

        for (l_eff, &is_loc) in is_local_eff.iter().enumerate() {
            let layer_blocks = if is_loc {
                swa_blocks.max(1)
            } else {
                full_blocks.max(1)
            };
            let kv_bytes_per_layer = layer_blocks * layer_block_bytes;
            let mut kc = DeviceBuf::alloc_vmm(
                lib.clone(),
                allocator.clone(),
                format!("kv_k_layer_{}", l_eff),
                kv_bytes_per_layer,
                false,
            )?;
            let mut vc = DeviceBuf::alloc_vmm(
                lib.clone(),
                allocator.clone(),
                format!("kv_v_layer_{}", l_eff),
                kv_bytes_per_layer,
                false,
            )?;
            if is_loc {
                swa_k_ptrs.push(kc.as_mut_ptr());
                swa_v_ptrs.push(vc.as_mut_ptr());
            } else {
                full_k_ptrs.push(kc.as_mut_ptr());
                full_v_ptrs.push(vc.as_mut_ptr());
            }
            k_caches.push(kc);
            v_caches.push(vc);
        }

        let upload_ptr_array = |ptrs: &[*mut std::ffi::c_void]| -> Result<Option<DeviceBuf>, String> {
            if ptrs.is_empty() {
                return Ok(None);
            }
            let bytes = unsafe {
                std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * std::mem::size_of::<*mut std::ffi::c_void>())
            };
            Ok(Some(DeviceBuf::from_host(lib.clone(), bytes)?))
        };
        let d_full_k_ptrs = upload_ptr_array(&full_k_ptrs)?;
        let d_full_v_ptrs = upload_ptr_array(&full_v_ptrs)?;
        let d_swa_k_ptrs = upload_ptr_array(&swa_k_ptrs)?;
        let d_swa_v_ptrs = upload_ptr_array(&swa_v_ptrs)?;

        let mut conv_snap_k = Vec::new();
        let mut conv_snap_v = Vec::new();
        let mut conv_snap_attn = Vec::new();
        let mut conv_snap_mlp = Vec::new();
        let conv_mapper = if conv_gid.is_some() {
            let conv_cap = conv_blocks.max(1);
            for e in 0..eff_layers {
                conv_snap_k.push(DeviceBuf::alloc_vmm(
                    lib.clone(),
                    allocator.clone(),
                    format!("conv_snap_k_{}", e),
                    conv_cap * n_kv_heads * head_dim * k_conv * 2,
                    false,
                )?);
                conv_snap_v.push(DeviceBuf::alloc_vmm(
                    lib.clone(),
                    allocator.clone(),
                    format!("conv_snap_v_{}", e),
                    conv_cap * n_kv_heads * head_dim * k_conv * 2,
                    false,
                )?);
                conv_snap_attn.push(DeviceBuf::alloc_vmm(
                    lib.clone(),
                    allocator.clone(),
                    format!("conv_snap_attn_{}", e),
                    conv_cap * h_dim * k_conv * 2,
                    false,
                )?);
                conv_snap_mlp.push(DeviceBuf::alloc_vmm(
                    lib.clone(),
                    allocator.clone(),
                    format!("conv_snap_mlp_{}", e),
                    conv_cap * h_dim * k_conv * 2,
                    false,
                )?);
            }
            Some(ConvSlabMapper::new(conv_cap))
        } else {
            None
        };

        if let Some(ref mut ds) = dspark {
            ds.allocate_kv_caches(dspark_blocks.max(1))?;
            ds.configure_batched_scratch(max_num_seqs, max_num_seqs, max_blocks_per_seq, stream)?;
        }

        let mut group_mappers = Vec::with_capacity(kv_config.groups.len());
        let mut d_slot_block_tables = Vec::with_capacity(kv_config.groups.len());
        let neg1_init = vec![-1i32; max_num_seqs * max_blocks_per_seq];
        let neg1_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(neg1_init.as_ptr() as *const u8, neg1_init.len() * 4)
        };
        for (gid_idx, _) in kv_config.groups.iter().enumerate() {
            let cap = group_blocks
                .get(gid_idx)
                .copied()
                .unwrap_or(per_group_blocks)
                .max(1);
            group_mappers.push(GroupSlabMapper::new(cap, max_num_seqs));
            d_slot_block_tables.push(DeviceBuf::from_host_vmm(
                lib.clone(),
                allocator.clone(),
                format!("slot_bt_{}", gid_idx),
                neg1_bytes,
                false,
            )?);
        }
        let vmm_weight_scratch = DeviceBuf::alloc_vmm(
            lib.clone(),
            allocator.clone(),
            "weight_vmm_region",
            64 * 1024,
            true,
        )?;
        let lora_gpu_pool = LoRAGpuPool::new(lib.clone(), wave6.lora_config.max_loras.max(1));

        let delta_staging_cap = (max_num_seqs * max_blocks_per_seq).max(256);
        let d_delta_staging = DeviceBuf::alloc(
            lib.clone(),
            delta_staging_cap * std::mem::size_of::<BlockTableDeltaGpu>(),
        )?;
        let d_dspark_seq_bt = DeviceBuf::alloc(lib.clone(), max_blocks_per_seq * 4)?;

        let mut scale_mgr = KvScaleManager::new(
            eff_layers,
            n_kv_heads,
            resolved_kv_dtype,
            KvScaleMode::Static,
            KvScaleGranularity::PerLayerHead,
        );
        if let Some(ref spath) = wave3.kv_scales_path {
            let raw = std::fs::read_to_string(spath)
                .map_err(|e| format!("failed to read kv_scales_path '{}': {}", spath, e))?;
            scale_mgr.load_scales_json(&raw)?;
        }
        let f32_bytes = |v: &[f32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
        };
        let d_k_scales = DeviceBuf::from_host(lib.clone(), f32_bytes(&scale_mgr.k_scales))?;
        let d_v_scales = DeviceBuf::from_host(lib.clone(), f32_bytes(&scale_mgr.v_scales))?;
        let d_k_inv_scales = DeviceBuf::from_host(lib.clone(), f32_bytes(&scale_mgr.k_inv_scales))?;
        let d_v_inv_scales = DeviceBuf::from_host(lib.clone(), f32_bytes(&scale_mgr.v_inv_scales))?;
        let d_k_amax = DeviceBuf::alloc(lib.clone(), eff_layers * n_kv_heads * 4)?;
        let d_v_amax = DeviceBuf::alloc(lib.clone(), eff_layers * n_kv_heads * 4)?;

        let swap_staging = PinnedHostBuf::alloc(lib.clone(), (eff_layers * 2 * layer_block_bytes).max(4096));
        let h_verified_pinned = PinnedHostBuf::alloc(lib.clone(), 4096);
        let decode_graph_ladder = build_cuda_graph_ladder(&wave3.cuda_graph_sizes, max_num_seqs);
        let max_decode_graph_b = decode_graph_ladder.iter().copied().max().unwrap_or(1);
        let need_delta_bytes = max_decode_graph_b
            .max(max_num_seqs)
            .max(max_num_batched_tokens)
            .max(1)
            * 4;
        if need_delta_bytes > scratch.d_mrope_deltas.bytes {
            scratch.d_mrope_deltas = DeviceBuf::alloc(lib.clone(), need_delta_bytes)?;
        }
        let piecewise_token_ladder = build_piecewise_token_ladder(max_num_batched_tokens);
        let sm100_eager_moe_min_t = sm100_cublas_moe_eager_min_tokens(&weights);
        let prefill_graph_sizes = vec![16usize, 32, 64, 128]
            .into_iter()
            .filter(|&t| {
                t <= max_num_batched_tokens
                    && sm100_eager_moe_min_t.map_or(true, |min_t| t < min_t)
            })
            .collect();

        unsafe {
            let _ = (lib.cuda_stream_sync)(stream);
        }

        let autotuner = Arc::new(AutotunerCache::load_default());
        let dynamic_flashinfer = DynamicFlashInfer::try_load();
        let attn_caps = AttentionKernelCaps::from_kernel_library(&weights.lib, &dynamic_flashinfer);
        let prefill_plan_global = AttentionDispatchPlan::resolve(
            wave3.attention_backend,
            &weights.gpu_arch,
            Some(&autotuner),
            &attn_caps,
            head_dim,
            tc.d_rel > 0,
            true,
            resolved_kv_dtype,
        );
        let prefill_plan_swa = AttentionDispatchPlan::resolve(
            wave3.attention_backend,
            &weights.gpu_arch,
            Some(&autotuner),
            &attn_caps,
            head_dim,
            tc.d_rel > 0,
            true,
            resolved_kv_dtype,
        );
        let decode_plan_global = prefill_plan_global;
        let decode_plan_swa = prefill_plan_swa;
        let moe_caps = MoeKernelCaps::from_kernel_library(&lib);
        let moe_m1_threshold = MoeDispatchPlan::parse_env_m1_threshold();
        let lm_head_key = AutotuneKey::new(
            OpKind::LmHeadGemm,
            max_num_seqs,
            weights.unpadded_vocab_size,
            h_dim,
            weights.lm_head.linear.kind.autotune_dtype(),
            weights.gpu_arch.sm_arch,
        );
        let lm_cand_lt = KernelSchedule {
            block_m: 64,
            block_n: 128,
            block_k: 64,
            stages: 3,
            split_k: 1,
            backend: crate::inkling_engine::autotuner::AutotuneBackend::CublasLt,
        };
        let lm_cand_cu = KernelSchedule {
            block_m: 32,
            block_n: 64,
            block_k: 64,
            stages: 2,
            split_k: 1,
            backend: crate::inkling_engine::autotuner::AutotuneBackend::CustomCuda,
        };
        let tune_m = max_num_seqs.min(max_num_batched_tokens).max(1);
        let lm_head_schedule = if weights.gpu_arch.sm_arch >= 80 && !weights.layers.is_empty() {
            autotuner.get_or_tune(lm_head_key, &[lm_cand_lt, lm_cand_cu], |cand| {
                let t0 = std::time::Instant::now();
                unsafe {
                    if cand.backend == crate::inkling_engine::autotuner::AutotuneBackend::CustomCuda
                        && weights.lm_head.is_bf16()
                    {
                        if let Some(bw) = weights.lm_head.bf16_weight() {
                            let rc = (lib.bf16_gemm_batch)(
                                bw.as_ptr(),
                                scratch.final_h.as_ptr(),
                                scratch.logits.as_mut_ptr(),
                                tune_m as i32,
                                weights.unpadded_vocab_size as i32,
                                h_dim as i32,
                                stream,
                            );
                            if rc != 0 {
                                return Err(format!("bf16_gemm_batch rc={}", rc));
                            }
                        }
                    } else {
                        weights.lm_head.forward(
                            &lib,
                            scratch.final_h.as_ptr(),
                            scratch.logits.as_mut_ptr(),
                            scratch.gemm_act_q.as_mut_ptr(),
                            scratch.gemm_act_scale.as_mut_ptr(),
                            std::ptr::null_mut(),
                            tune_m,
                            weights.unpadded_vocab_size,
                            None,
                            stream,
                        )?;
                    }
                    let rc_s = (lib.cuda_stream_sync)(stream);
                    if rc_s != 0 {
                        return Err(format!("cuda_stream_sync rc={}", rc_s));
                    }
                }
                Ok(t0.elapsed().as_secs_f64() * 1e6)
            })
        } else {
            autotuner.lookup_or_default(&lm_head_key)
        };
        let mut moe_plan_cache = HashMap::new();
        let mut m_bucket = 1usize;
        while m_bucket <= 16384 {
            for &qk in &[
                MOE_QUANT_KIND_BF16,
                MOE_QUANT_KIND_NVFP4,
                MOE_QUANT_KIND_MXFP8,
                MOE_QUANT_KIND_FP8_SCALED_MM,
                MOE_QUANT_KIND_FP8_BLOCK128,
            ] {
                for swizzled in [false, true] {
                    let key_sw = if swizzled { qk + 16 } else { qk };
                    let plan = MoeDispatchPlan::resolve(
                        &moe_caps,
                        &autotuner,
                        m_bucket,
                        n_experts,
                        tc.num_experts_per_tok,
                        h_dim,
                        tc.intermediate_size,
                        qk,
                        swizzled,
                        moe_m1_threshold,
                    );
                    moe_plan_cache.insert((key_sw, m_bucket), plan);
                }
            }
            m_bucket *= 2;
        }
        if let (Some(f_init), Some(bw)) = (lib.affq4_init_bf16, weights.lm_head.bf16_weight()) {
            let rc_q4 = unsafe {
                f_init(
                    bw.as_ptr(),
                    weights.lm_head.linear.out_features as i32,
                    h_dim as i32,
                    stream,
                )
            };
            tracing::info!(affq4_init_rc = rc_q4, "Spark AffQ4-b64 certified LM head pre-packed");
        }
        let dflash2 = if let Some(bw) = weights.lm_head.bf16_weight() {
            DFlash2Bridge::try_load_from_env(
                bw.as_ptr(),
                weights.lm_head.linear.out_features as i32,
                h_dim as i32,
                weights.embed_tokens.as_ptr(),
                weights.embed_norm.as_ptr(),
                stream,
            )
        } else {
            None
        };
        let spark_fast = if let Some(mut sf) = SparkFastExt::try_load() {
            let n_layers = weights.layers.len();
            let n_exp = tc.num_routed_experts as i32;
            sf.w13_factors = vec![std::ptr::null(); n_layers];
            sf.w2_factors = vec![std::ptr::null(); n_layers];
            for (li, lw) in weights.layers.iter().enumerate() {
                if let MoeWeights::Nvfp4 { w13_amax, w13_denom, w2_amax, w2_denom, .. } = &lw.moe {
                    sf.w13_factors[li] = sf.make_nvfp4_factor(w13_amax.as_ptr() as *const f32, *w13_denom, n_exp, stream);
                    sf.w2_factors[li] = sf.make_nvfp4_factor(w2_amax.as_ptr() as *const f32, *w2_denom, n_exp, stream);
                }
            }
            if sf.has_pico12 && tc.hidden_size == 2304 && tc.num_attention_heads == 24 && tc.num_key_value_heads == 8 && tc.head_dim == 128 {
                let rc0 = sf.init_pico12_state(
                    n_layers as i32,
                    (tc.num_attention_heads * tc.head_dim) as i32,
                    (tc.num_attention_heads * tc.d_rel) as i32,
                    (tc.num_attention_heads * tc.head_dim) as i32,
                    tc.num_attention_heads as i32,
                    (tc.num_key_value_heads * tc.head_dim) as i32,
                    tc.hidden_size as i32,
                    stream,
                );
                let mut ok = rc0 == 0;
                if ok {
                    for (li, lw) in weights.layers.iter().enumerate() {
                        if lw.wq.kind.is_bf16() && lw.wr.kind.is_bf16() && lw.gate_attn.kind.is_bf16()
                            && lw.attn_sink_proj.kind.is_bf16() && lw.wk.kind.is_bf16() && lw.wv.kind.is_bf16()
                            && lw.wo.kind.is_bf16()
                        {
                            let wk_dyn_ptr = lw.k_sconv_dyn.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                            let wv_dyn_ptr = lw.v_sconv_dyn.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
                            if sf.pack_pico12_layer(
                                li as i32,
                                lw.wq.weight.as_ptr(), lw.wr.weight.as_ptr(), lw.gate_attn.weight.as_ptr(),
                                lw.attn_sink_proj.weight.as_ptr(), lw.wk.weight.as_ptr(), lw.wv.weight.as_ptr(),
                                wk_dyn_ptr, wv_dyn_ptr,
                                lw.wo.weight.as_ptr(), stream,
                            ) != 0 {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                sf.has_pico12 = ok;
            } else {
                sf.has_pico12 = false;
            }
            if tc.hidden_size == 2304 && tc.loop_config.as_ref().map(|lc| lc.gate_rank).unwrap_or(0) == 64 {
                for (li, lw) in weights.layers.iter().enumerate() {
                    if let Some(ref ctrls) = lw.controllers {
                        let kn = lw.k_norm.as_ref().unwrap_or(&lw.q_norm).as_ptr();
                        let vn = lw.v_norm.as_ref().unwrap_or(&lw.q_norm).as_ptr();
                        let _ = sf.gates_pack_layer(
                            li as i32,
                            ctrls.attn.down.as_ptr(), ctrls.attn.forget.as_ptr(), ctrls.attn.gain.as_ptr(), lw.q_norm.as_ptr(),
                            ctrls.k.down.as_ptr(), ctrls.k.forget.as_ptr(), ctrls.k.gain.as_ptr(), kn,
                            ctrls.v.down.as_ptr(), ctrls.v.forget.as_ptr(), ctrls.v.gain.as_ptr(), vn,
                            ctrls.mlp.down.as_ptr(), ctrls.mlp.forget.as_ptr(), ctrls.mlp.gain.as_ptr(), lw.mlp_norm.as_ptr(),
                            stream,
                        );
                    }
                }
            }
            if tc.num_attention_heads == 24 && tc.num_key_value_heads == 8 && tc.head_dim == 128 && tc.d_rel == 16 && tc.rel_extent == 1024 {
                let _ = sf.attn_init(weights.layers.len() as i32);
                for (li, lw) in weights.layers.iter().enumerate() {
                    let _ = sf.attn_pack_rel_proj(li as i32, lw.rel_logits_proj.as_ptr(), stream);
                }
            }
            let eff_n = scratch.multi_k_conv.len();
            let mut m_ptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(eff_n * 4);
            let mut s_ptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(eff_n * 4);
            let mut v_ptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(eff_n * 4);
            for e in 0..eff_n {
                m_ptrs.push(scratch.multi_k_conv[e].as_ptr() as *mut std::ffi::c_void);
                m_ptrs.push(scratch.multi_v_conv[e].as_ptr() as *mut std::ffi::c_void);
                m_ptrs.push(scratch.multi_attn_conv[e].as_ptr() as *mut std::ffi::c_void);
                m_ptrs.push(scratch.multi_mlp_conv[e].as_ptr() as *mut std::ffi::c_void);
                s_ptrs.push(scratch.single_k_conv[e].as_ptr() as *mut std::ffi::c_void);
                s_ptrs.push(scratch.single_v_conv[e].as_ptr() as *mut std::ffi::c_void);
                s_ptrs.push(scratch.single_attn_conv[e].as_ptr() as *mut std::ffi::c_void);
                s_ptrs.push(scratch.single_mlp_conv[e].as_ptr() as *mut std::ffi::c_void);
                v_ptrs.push(scratch.verify_k_x[e].as_ptr() as *mut std::ffi::c_void);
                v_ptrs.push(scratch.verify_v_x[e].as_ptr() as *mut std::ffi::c_void);
                v_ptrs.push(scratch.verify_attn_x[e].as_ptr() as *mut std::ffi::c_void);
                v_ptrs.push(scratch.verify_mlp_x[e].as_ptr() as *mut std::ffi::c_void);
            }
            let _ = sf.conv_init_tables(
                eff_n as i32,
                (tc.num_key_value_heads * tc.head_dim) as i32,
                tc.hidden_size as i32,
                tc.sconv_kernel_size.max(1) as i32,
                &m_ptrs, &s_ptrs, &v_ptrs, stream,
            );
            let _ = sf.batch_conv_init(
                eff_n as i32,
                max_num_seqs.max(16) as i32,
                256,
                (tc.num_key_value_heads * tc.head_dim) as i32,
                tc.hidden_size as i32,
                &m_ptrs,
            );
            if k_caches.len() == eff_n && v_caches.len() == eff_n {
                let mut kc_ptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(eff_n);
                let mut vc_ptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(eff_n);
                let mut bt_ptrs: Vec<*const i32> = Vec::with_capacity(eff_n);
                for e in 0..eff_n {
                    kc_ptrs.push(k_caches[e].as_ptr() as *mut std::ffi::c_void);
                    vc_ptrs.push(v_caches[e].as_ptr() as *mut std::ffi::c_void);
                    let gi = if is_local_eff[e] {
                        swa_gid.or(full_gid).unwrap_or(0)
                    } else {
                        full_gid.or(swa_gid).unwrap_or(0)
                    };
                    bt_ptrs.push(d_slot_block_tables[gi].as_ptr() as *const i32);
                }
                let _ = sf.tree_tables_init(
                    eff_n as i32,
                    max_blocks_per_seq as i32,
                    (tc.num_key_value_heads * tc.head_dim) as i32,
                    tc.hidden_size as i32,
                    &kc_ptrs, &vc_ptrs, &bt_ptrs, &m_ptrs, &v_ptrs,
                );
            }
            unsafe { let _ = (lib.cuda_stream_sync)(stream); }
            tracing::info!(
                has_pico12 = sf.has_pico12,
                has_fast_moe = sf.has_fast_moe,
                layers = n_layers,
                "Spark sm_121a fast extension initialized (bit-exact PICO12 dense + TC MoE)"
            );
            Some(sf)
        } else {
            None
        };
        tracing::info!(
            sm_arch = %weights.gpu_arch.sm_arch_name(),
            quant_method = weights.quantization_config.method.as_str(),
            swizzled_moe_scales = weights.has_swizzled_moe_scales(),
            autotuner_entries = autotuner.len(),
            lm_head_backend = ?lm_head_schedule.backend,
            lm_head_quant = ?weights.lm_head.linear.kind,
            has_cublaslt = moe_caps.has_cublaslt,
            has_moe_grouped = moe_caps.supports_grouped_moe(),
            attn_prefill = ?prefill_plan_global.prefill_backend,
            attn_decode = ?decode_plan_global.decode_backend,
            external_flashinfer = dynamic_flashinfer.is_external_loaded(),
            "Initialized multi-arch / quantization / attention / MoE / autotuner foundation (M5.1+M5.2+M5.3)"
        );

        let wide_drafter = super::wide_drafter::WideStructuredDrafter::new(
            weights.tokenizer.clone(),
            weights.unpadded_vocab_size,
        );
        let exec = Self {
            weights,
            kv_config: kv_config.clone(),
            kv_block_tokens: block_size,
            kv_dtype: resolved_kv_dtype,
            max_num_seqs,
            max_num_batched_tokens,
            max_blocks_per_seq,
            enforce_eager: wave3.enforce_eager,
            decode_graph_ladder,
            piecewise_token_ladder,
            prefill_graph_sizes,
            stream,
            copy_stream,
            swap_staging,
            h_verified_pinned,
            eff_layers,
            is_local_eff,
            full_gid,
            swa_gid,
            dspark_gid,
            group_mappers,
            pending_swap_in_slabs: Vec::new(),
            conv_restored_slots: HashSet::new(),
            conv_mapper,
            fork_conv_snapshots: HashMap::new(),
            k_caches,
            v_caches,
            d_full_k_ptrs,
            d_full_v_ptrs,
            d_swa_k_ptrs,
            d_swa_v_ptrs,
            conv_snap_k,
            conv_snap_v,
            conv_snap_attn,
            conv_snap_mlp,
            d_slot_block_tables,
            d_delta_staging,
            d_dspark_seq_bt,
            dspark,
            dflash2,
            spark_fast,
            dspark_ctx_pos_by_slot: vec![0; max_num_seqs],
            dspark_aux_ready_by_slot: vec![false; max_num_seqs],
            sam_history_by_slot: vec![Vec::new(); max_num_seqs],
            wide_drafter,
            wide_cooldown_by_slot: vec![0u8; max_num_seqs],
            use_spark_tree: std::env::var("SPARK_PLUG_TREE").ok().as_deref() != Some("0"),
            pending_tree_meta_ready: false,
            save_batch_verify_conv: false,
            use_varlen_affq4_greedy: false,
            allow_varlen_direct_argmax: false,
            used_direct_affq4_argmax: false,
            batched_fp8_active: std::sync::atomic::AtomicBool::new(false),
            scale_mgr,
            d_k_scales,
            d_v_scales,
            d_k_inv_scales,
            d_v_inv_scales,
            d_k_amax,
            d_v_amax,
            scratch,
            vision_scratch,
            mm_encoder_cache,
            decode_graphs: HashMap::new(),
            piecewise_graphs: HashMap::new(),
            full_varlen_graphs: HashMap::new(),
            full_varlen_warmed: HashMap::new(),
            prefill_graphs: HashMap::new(),
            verify_graphs: HashMap::new(),
            healthy,
            dead_reason,
            autotuner,
            moe_caps,
            moe_m1_threshold,
            lm_head_schedule,
            moe_plan_cache,
            prefill_plan_global,
            prefill_plan_swa,
            decode_plan_global,
            decode_plan_swa,
            dynamic_flashinfer,
            wave6: wave6.clone(),
            lora_manager,
            lora_gpu_pool,
            active_lora_plan: ActiveStepLoraPlan::default(),
            pinned_id_to_slot: HashMap::new(),
            allocator,
            vmm_weight_scratch,
            collective_rpc,
            elastic_coordinator,
            worker_pool,
            multi_stream,
            comm,
            tp_plan,
            pp_plan,
            ep_plan,
            etp_plan,
            cp_plan,
            sleeping: false,
            sleep_level: None,
            weights_valid: true,
        };

        let mut exec = exec;
        if !exec.enforce_eager
            && exec.kv_dtype == KvCacheDtype::Bf16
            && std::env::var("SPARK_PLUG_FULL_VARLEN_GRAPH").ok().as_deref() != Some("0")
            && std::env::var("SPARK_PLUG_PRECAP_VARLEN").ok().as_deref() != Some("0")
        {
            let precap_shapes: Vec<(usize, usize, usize)> = vec![
                (4, 2, 8), (8, 2, 8), (12, 2, 8), (16, 2, 8), (8, 4, 8), (16, 4, 8), (24, 4, 8), (32, 4, 8),
                (16, 8, 8), (24, 8, 8), (32, 8, 8), (40, 8, 8), (48, 8, 8), (56, 8, 8), (64, 8, 8),
                (8, 2, 16), (12, 2, 16), (16, 2, 16), (24, 2, 16), (32, 2, 16),
                (16, 4, 16), (24, 4, 16), (32, 4, 16), (40, 4, 16), (48, 4, 16), (56, 4, 16), (64, 4, 16),
                (24, 8, 16), (32, 8, 16), (40, 8, 16), (48, 8, 16), (56, 8, 16), (64, 8, 16),
            ];
            let prev_save = exec.save_batch_verify_conv;
            exec.save_batch_verify_conv = true;
            let p_passes = exec.weights.num_passes;
            let cap_df = exec.dspark.is_some() || exec.dflash2.is_some();
            let mut n_cap = 0usize;
            for &(tp, ns, mq) in &precap_shapes {
                if tp > exec.scratch.max_tokens || ns > exec.max_num_seqs { continue; }
                let seq_starts = vec![0i32; ns + 1];
                let kv_lens = vec![1i32; ns];
                let seq_slots: Vec<i32> = (0..ns as i32).collect();
                let tok_slots = vec![-1i32; tp];
                let tok_pos = vec![-1i32; tp];
                let tok_ids = vec![0i32; tp];
                // Pass 1 warms lazy caches (scodes/bmoe/cublasLt); Pass 2 captures into full_varlen_graphs!
                let r1 = exec.execute_varlen_piecewise(
                    p_passes, tp, ns, mq, &seq_starts, &kv_lens, &seq_slots, &tok_slots, &tok_pos, &tok_ids,
                    &[], &[], &[], None, cap_df, false, false,
                );
                let fk = (tp, ns, mq, p_passes, cap_df, true);
                exec.full_varlen_warmed.insert(fk, 7);
                let r2 = if r1.is_ok() {
                    exec.execute_varlen_piecewise(
                        p_passes, tp, ns, mq, &seq_starts, &kv_lens, &seq_slots, &tok_slots, &tok_pos, &tok_ids,
                        &[], &[], &[], None, cap_df, false, false,
                    )
                } else { r1 };
                if r2.is_ok() { n_cap += 1; }
            }
            exec.save_batch_verify_conv = prev_save;
            let _ = unsafe { exec.weights.lib.stream_sync(exec.stream) };
            tracing::info!(precap_count = n_cap, "Pre-captured Full-Step Varlen CUDA Graphs at boot");
        }
        if !exec.enforce_eager
            && !exec.uses_mrope_2d()
            && (exec.dspark.is_some() || exec.dflash2.is_some())
            && matches!(
                exec.kv_dtype,
                KvCacheDtype::Bf16
                    | KvCacheDtype::Fp8
                    | KvCacheDtype::Fp8E4m3
                    | KvCacheDtype::Fp8E5m2
                    | KvCacheDtype::Int8
            )
            && std::env::var("SPARK_PLUG_PRECAP_VERIFY").ok().as_deref() != Some("0")
        {
            let p_passes = exec.weights.num_passes;
            let stream = exec.stream;
            let mut n_vcap = 0usize;
            for t_len in 2usize..=16 {
                if t_len > exec.scratch.max_tokens {
                    break;
                }
                // Exact key used by greedy solo C=1 specdec verify (run_loopcd=false,
                // compute_logits=true, capture_dspark=true, use_affq4_greedy=true, direct_argmax=true).
                // Capture-only (no launch) leaves KV cache, block tables, conv states, and scratch untouched.
                let vkey = (1usize, t_len, false, true, true, true, true);
                if exec.verify_graphs.contains_key(&vkey) {
                    continue;
                }
                let out_indices: Vec<usize> = (0..t_len).collect();
                let rc_b = unsafe { (exec.weights.lib.cuda_graph_begin_capture)(stream) };
                if rc_b != 0 {
                    tracing::warn!(t_len, rc = rc_b, "verify_graphs boot pre-capture begin failed");
                    break;
                }
                let body_res = exec.enqueue_single_seq_graph_body(
                    t_len,
                    p_passes,
                    &out_indices,
                    true,
                    true,
                    true,
                    true,
                    stream,
                );
                let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                let rc_e = unsafe { (exec.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
                match body_res {
                    Ok(wrote_direct) if rc_e == 0 && !gexec.is_null() => {
                        exec.verify_graphs.insert(
                            vkey,
                            (CudaGraphExec { lib: exec.weights.lib.clone(), exec: gexec }, wrote_direct),
                        );
                        n_vcap += 1;
                    }
                    Ok(_) => {
                        if !gexec.is_null() {
                            unsafe { let _ = (exec.weights.lib.cuda_graph_destroy)(gexec); }
                        }
                        tracing::warn!(t_len, rc = rc_e, "verify_graphs boot pre-capture end failed");
                        break;
                    }
                    Err(e) => {
                        if !gexec.is_null() {
                            unsafe { let _ = (exec.weights.lib.cuda_graph_destroy)(gexec); }
                        }
                        tracing::warn!(t_len, err = %e, "verify_graphs boot pre-capture body failed");
                        break;
                    }
                }
            }
            let _ = unsafe { exec.weights.lib.stream_sync(stream) };
            tracing::info!(precap_verify_count = n_vcap, "Pre-captured Solo C=1 Verify CUDA Graphs at boot");
        }
        Ok((exec, kv_config, effective_max_kv_blocks))
    }

    fn zero_slot_conv(&mut self, slot_id: usize) -> Result<(), String> {
        self.conv_restored_slots.remove(&slot_id);
        if slot_id >= self.max_num_seqs {
            return Ok(());
        }
        let tc = &self.weights.config.text_config;
        let k_conv = tc.sconv_kernel_size.max(1);
        let kv_bytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
        let h_bytes = tc.hidden_size * k_conv * 2;
        let stream = self.stream;
        unsafe {
            for e in 0..self.eff_layers {
                let kp = (self.scratch.multi_k_conv[e].as_mut_ptr() as *mut u8).add(slot_id * kv_bytes)
                    as *mut std::ffi::c_void;
                let vp = (self.scratch.multi_v_conv[e].as_mut_ptr() as *mut u8).add(slot_id * kv_bytes)
                    as *mut std::ffi::c_void;
                let ap = (self.scratch.multi_attn_conv[e].as_mut_ptr() as *mut u8)
                    .add(slot_id * h_bytes) as *mut std::ffi::c_void;
                let mp = (self.scratch.multi_mlp_conv[e].as_mut_ptr() as *mut u8)
                    .add(slot_id * h_bytes) as *mut std::ffi::c_void;
                (self.weights.lib.cuda_memset_zero)(kp, kv_bytes, stream);
                (self.weights.lib.cuda_memset_zero)(vp, kv_bytes, stream);
                (self.weights.lib.cuda_memset_zero)(ap, h_bytes, stream);
                (self.weights.lib.cuda_memset_zero)(mp, h_bytes, stream);
            }
        }
        Ok(())
    }

    fn capture_fork_conv_snapshot(&mut self, seq_id: u64, slot_id: usize) -> Result<(), String> {
        if slot_id >= self.max_num_seqs {
            return Err(format!(
                "capture_fork_conv_snapshot slot OOB: slot={} max={}",
                slot_id, self.max_num_seqs
            ));
        }
        let tc = &self.weights.config.text_config;
        let k_conv_sz = tc.sconv_kernel_size.max(1);
        let kv_bytes = tc.num_key_value_heads * tc.head_dim * k_conv_sz * 2;
        let h_bytes = tc.hidden_size * k_conv_sz * 2;
        let lib = &self.weights.lib;
        let stream = self.stream;

        let mut k_conv = Vec::with_capacity(self.eff_layers);
        let mut v_conv = Vec::with_capacity(self.eff_layers);
        let mut attn_conv = Vec::with_capacity(self.eff_layers);
        let mut mlp_conv = Vec::with_capacity(self.eff_layers);

        unsafe {
            for e in 0..self.eff_layers {
                let mut kb = DeviceBuf::alloc(lib.clone(), kv_bytes)?;
                let mut vb = DeviceBuf::alloc(lib.clone(), kv_bytes)?;
                let mut ab = DeviceBuf::alloc(lib.clone(), h_bytes)?;
                let mut mb = DeviceBuf::alloc(lib.clone(), h_bytes)?;

                let k_src = (self.scratch.multi_k_conv[e].as_ptr() as *const u8).add(slot_id * kv_bytes)
                    as *const std::ffi::c_void;
                let v_src = (self.scratch.multi_v_conv[e].as_ptr() as *const u8).add(slot_id * kv_bytes)
                    as *const std::ffi::c_void;
                let a_src = (self.scratch.multi_attn_conv[e].as_ptr() as *const u8).add(slot_id * h_bytes)
                    as *const std::ffi::c_void;
                let m_src = (self.scratch.multi_mlp_conv[e].as_ptr() as *const u8).add(slot_id * h_bytes)
                    as *const std::ffi::c_void;

                let r1 = (lib.cuda_d2d)(kb.as_mut_ptr(), k_src, kv_bytes, stream);
                let r2 = (lib.cuda_d2d)(vb.as_mut_ptr(), v_src, kv_bytes, stream);
                let r3 = (lib.cuda_d2d)(ab.as_mut_ptr(), a_src, h_bytes, stream);
                let r4 = (lib.cuda_d2d)(mb.as_mut_ptr(), m_src, h_bytes, stream);
                if r1 != 0 || r2 != 0 || r3 != 0 || r4 != 0 {
                    return Err(format!(
                        "capture_fork_conv_snapshot cuda_d2d failed rc=({},{},{},{})",
                        r1, r2, r3, r4
                    ));
                }
                k_conv.push(kb);
                v_conv.push(vb);
                attn_conv.push(ab);
                mlp_conv.push(mb);
            }
        }

        let dspark_ctx_pos = self.dspark_ctx_pos_by_slot.get(slot_id).copied().unwrap_or(0);
        let dspark_aux_ready = self
            .dspark_aux_ready_by_slot
            .get(slot_id)
            .copied()
            .unwrap_or(false);
        let mut dspark_aux_last = Vec::new();
        if let Some(ref ds) = self.dspark {
            if dspark_aux_ready {
                let ds_h_bytes = ds.dims().hidden_size * 2;
                for _ in 0..4 {
                    dspark_aux_last.push(DeviceBuf::alloc(lib.clone(), ds_h_bytes)?);
                }
                let dst_ptrs = [
                    dspark_aux_last[0].as_mut_ptr(),
                    dspark_aux_last[1].as_mut_ptr(),
                    dspark_aux_last[2].as_mut_ptr(),
                    dspark_aux_last[3].as_mut_ptr(),
                ];
                ds.capture_slot_aux_snapshot(slot_id, dst_ptrs, stream)?;
            }
        }

        self.fork_conv_snapshots.insert(
            seq_id,
            ForkConvSnapshot {
                k_conv,
                v_conv,
                attn_conv,
                mlp_conv,
                dspark_aux_last,
                dspark_ctx_pos,
                dspark_aux_ready,
            },
        );
        Ok(())
    }

    fn restore_fork_conv_snapshot(&mut self, snapshot_seq_id: u64, dst_slot: usize) -> Result<(), String> {
        if dst_slot >= self.max_num_seqs {
            return Err(format!(
                "restore_fork_conv_snapshot slot OOB: dst={} max={}",
                dst_slot, self.max_num_seqs
            ));
        }
        let Some(snap) = self.fork_conv_snapshots.get(&snapshot_seq_id) else {
            return Err(format!(
                "restore_fork_conv_snapshot missing snapshot for seq_id={}",
                snapshot_seq_id
            ));
        };
        let tc = &self.weights.config.text_config;
        let k_conv_sz = tc.sconv_kernel_size.max(1);
        let kv_bytes = tc.num_key_value_heads * tc.head_dim * k_conv_sz * 2;
        let h_bytes = tc.hidden_size * k_conv_sz * 2;
        let stream = self.stream;
        unsafe {
            for e in 0..self.eff_layers {
                let k_dst = (self.scratch.multi_k_conv[e].as_mut_ptr() as *mut u8).add(dst_slot * kv_bytes)
                    as *mut std::ffi::c_void;
                let v_dst = (self.scratch.multi_v_conv[e].as_mut_ptr() as *mut u8).add(dst_slot * kv_bytes)
                    as *mut std::ffi::c_void;
                let a_dst = (self.scratch.multi_attn_conv[e].as_mut_ptr() as *mut u8).add(dst_slot * h_bytes)
                    as *mut std::ffi::c_void;
                let m_dst = (self.scratch.multi_mlp_conv[e].as_mut_ptr() as *mut u8).add(dst_slot * h_bytes)
                    as *mut std::ffi::c_void;

                let r1 = (self.weights.lib.cuda_d2d)(k_dst, snap.k_conv[e].as_ptr(), kv_bytes, stream);
                let r2 = (self.weights.lib.cuda_d2d)(v_dst, snap.v_conv[e].as_ptr(), kv_bytes, stream);
                let r3 = (self.weights.lib.cuda_d2d)(a_dst, snap.attn_conv[e].as_ptr(), h_bytes, stream);
                let r4 = (self.weights.lib.cuda_d2d)(m_dst, snap.mlp_conv[e].as_ptr(), h_bytes, stream);
                if r1 != 0 || r2 != 0 || r3 != 0 || r4 != 0 {
                    return Err(format!(
                        "restore_fork_conv_snapshot cuda_d2d failed rc=({},{},{},{})",
                        r1, r2, r3, r4
                    ));
                }
            }
        }
        if let Some(ref mut ds) = self.dspark {
            let src_ptrs = if snap.dspark_aux_ready && snap.dspark_aux_last.len() == 4 {
                [
                    snap.dspark_aux_last[0].as_ptr(),
                    snap.dspark_aux_last[1].as_ptr(),
                    snap.dspark_aux_last[2].as_ptr(),
                    snap.dspark_aux_last[3].as_ptr(),
                ]
            } else {
                [std::ptr::null(); 4]
            };
            ds.restore_slot_aux_snapshot(
                dst_slot,
                src_ptrs,
                snap.dspark_ctx_pos,
                snap.dspark_aux_ready,
                stream,
            )?;
        }
        if dst_slot < self.dspark_ctx_pos_by_slot.len() {
            self.dspark_ctx_pos_by_slot[dst_slot] = snap.dspark_ctx_pos;
        }
        if dst_slot < self.dspark_aux_ready_by_slot.len() {
            self.dspark_aux_ready_by_slot[dst_slot] = snap.dspark_aux_ready;
        }
        Ok(())
    }

    fn execute_fork_prefix_chunk_no_sample(
        &mut self,
        p: &crate::inkling_engine::scheduler::ScheduledPrefillChunk,
        exact_captured_pages: &mut HashSet<u32>,
    ) -> Result<Option<Vec<Option<super::TokenLogprobResult>>>, BatchExecError> {
        let mut conv_bounds = Vec::new();
        if let Some(ref mut cm) = self.conv_mapper {
            let mut err_alloc = None;
            let mut slab_lookup = |pages: &[PhysicalPageId]| -> Option<usize> {
                match cm.get_or_alloc_for_capture(pages) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        err_alloc = Some(e);
                        None
                    }
                }
            };
            conv_bounds = build_conv_boundary_captures(
                &[(0usize, p.start_pos, p.tokens.len(), p.slot_id, p.capture_conv_boundaries.as_slice())],
                &mut slab_lookup,
                exact_captured_pages,
            );
            if let Some(e) = err_alloc {
                return Err(Self::classify_err(&e, &[p.seq_id]));
            }
        }

        let t_total = p.tokens.len();
        let seq_starts = vec![0i32, t_total as i32];
        let kv_lens = vec![(p.start_pos + t_total) as i32];
        let seq_slots = vec![p.slot_id as i32];
        let tok_slots = vec![p.slot_id as i32; t_total];
        let tok_pos: Vec<i32> = (0..t_total).map(|k| (p.start_pos + k) as i32).collect();
        let token_ids_in: Vec<i32> = p.tokens.iter().map(|&t| t as i32).collect();
        let tok_lora_ids = vec![p.lora_int_id; t_total];
        self.prepare_step_lora_descriptors(&tok_lora_ids, Some(&[]))
            .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;

        let mut mm_scatters: Vec<MmScatterGroup> = Vec::new();
        if !p.mm_spans.is_empty() {
            if self.weights.vision_tower.is_none() || self.vision_scratch.is_none() {
                return Err(BatchExecError::SequenceFailed {
                    seq_ids: vec![p.seq_id],
                    error: EngineError::invalid_request(
                        "This model checkpoint does not contain vision_tower weights and cannot process image inputs",
                    )
                    .with_param("messages"),
                });
            }
            let mut step_artifacts: HashMap<[u8; 32], Arc<MmEncodedArtifact>> = HashMap::new();
            let mut group_order: Vec<[u8; 32]> = Vec::new();
            let mut group_map: HashMap<[u8; 32], (Arc<MmEncodedArtifact>, Vec<i32>, Vec<i32>)> =
                HashMap::new();
            for span in &p.mm_spans {
                let artifact = if let Some(art) = step_artifacts.get(&span.content_hash) {
                    art.clone()
                } else {
                    let cache_key = MmCacheKey::from_preprocessed(&span.item.preprocessed);
                    let cached_art = self
                        .mm_encoder_cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&cache_key)
                        .and_then(|e| e.encoded.clone());
                    let art = if let Some(a) = cached_art {
                        a
                    } else {
                        let vt = self.weights.vision_tower.as_ref().unwrap();
                        let vs = self.vision_scratch.as_mut().unwrap();
                        let encoded = VisionTower::forward(
                            vt,
                            vs,
                            &self.weights.lib,
                            &span.item.preprocessed,
                            self.stream,
                        )
                        .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
                        let arc_art = Arc::new(encoded);
                        self.mm_encoder_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .attach_encoded(
                                &cache_key,
                                span.item.preprocessed.clone(),
                                arc_art.clone(),
                            );
                        arc_art
                    };
                    step_artifacts.insert(span.content_hash, art.clone());
                    art
                };
                let pairs = build_mm_scatter_index_pairs(0, span)
                    .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
                let entry = group_map.entry(span.content_hash).or_insert_with(|| {
                    group_order.push(span.content_hash);
                    (artifact.clone(), Vec::new(), Vec::new())
                });
                for (dst_idx, src_idx) in pairs {
                    if (dst_idx as usize) >= t_total || (src_idx as usize) >= artifact.num_tokens {
                        return Err(Self::classify_err(
                            &format!(
                                "mm scatter index out of bounds: dst={} (t_total={}), src={} (num_tokens={})",
                                dst_idx, t_total, src_idx, artifact.num_tokens
                            ),
                            &[p.seq_id],
                        ));
                    }
                    entry.1.push(dst_idx);
                    entry.2.push(src_idx);
                }
            }
            mm_scatters.reserve(group_order.len());
            for h in group_order {
                if let Some((artifact, dst_indices, src_indices)) = group_map.remove(&h) {
                    mm_scatters.push(MmScatterGroup {
                        artifact,
                        dst_indices,
                        src_indices,
                    });
                }
            }
        }

        let mrope_pos_3d: Option<Vec<[i32; 3]>> = if self.uses_mrope_2d() {
            if let Some(ref mpos) = p.mrope_positions {
                if mpos.len() == t_total {
                    Some(mpos.clone())
                } else {
                    Some((0..t_total).map(|k| {
                        let pos = (p.start_pos + k) as i32;
                        [pos, pos, pos]
                    }).collect())
                }
            } else {
                Some((0..t_total).map(|k| {
                    let pos = (p.start_pos + k) as i32;
                    [pos, pos, pos]
                }).collect())
            }
        } else {
            None
        };

        let df_default_tail = self.dflash2.as_ref().map_or(2048, |df| df.keep_tail_default);
        let df_keep_tail: usize = std::env::var("SPARK_PLUG_BATCH_DFLASH2_GLOBAL_W")
            .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(df_default_tail).clamp(2048, 65536);
        let df_skip_non_tail = self.dflash2.is_some() && p.prompt_remaining_after_chunk >= df_keep_tail;
        if df_skip_non_tail && p.is_first_chunk {
            if let Some(ref df) = self.dflash2 {
                df.batch_reset_slot(p.slot_id);
            }
        }
        let capture_dspark = (self.dspark.is_some() || self.dflash2.is_some()) && !df_skip_non_tail;
        let need_logits = p.prompt_logprobs_k.is_some();
        self.execute_varlen_piecewise(
            self.weights.prefill_passes,
            t_total,
            1,
            t_total.max(1),
            &seq_starts,
            &kv_lens,
            &seq_slots,
            &tok_slots,
            &tok_pos,
            &token_ids_in,
            &[],
            &conv_bounds,
            &mm_scatters,
            mrope_pos_3d.as_deref(),
            capture_dspark,
            need_logits,
            false,
        )
        .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;

        let saved_lps = if p.prompt_logprobs_k.is_some() {
            let mut tmp_out = vec![SeqStepOutput {
                seq_id: p.seq_id,
                ..Default::default()
            }];
            self.compute_prompt_logprobs_tiled(&[(p, 0, 0)], &mut tmp_out)
                .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
            Some(std::mem::take(&mut tmp_out[0].prompt_logprobs))
        } else {
            None
        };

        if capture_dspark {
            let max_keep = df_keep_tail.saturating_sub(p.prompt_remaining_after_chunk);
            if self.dflash2.is_some() && max_keep < t_total {
                let drop = t_total - max_keep;
                if p.is_first_chunk {
                    if let Some(ref df) = self.dflash2 { df.batch_reset_slot(p.slot_id); }
                }
                if max_keep > 0 {
                    self.commit_varlen_dspark_aux(&[(p.slot_id, p.start_pos + drop, drop, max_keep)])
                        .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
                }
            } else {
                self.commit_dspark_ctx_and_last_aux(p.slot_id, p.start_pos as i32, t_total, false)
                    .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
            }
        }

        Ok(saved_lps)
    }

    fn capture_conv_to_pages(&mut self, slot_id: usize, pages: &[PhysicalPageId]) -> Result<(), String> {
        let Some(ref mut cm) = self.conv_mapper else {
            return Ok(());
        };
        let slab = cm.get_or_alloc_for_capture(pages)?;
        let tc = &self.weights.config.text_config;
        let k_conv = tc.sconv_kernel_size.max(1);
        let kv_bytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
        let h_bytes = tc.hidden_size * k_conv * 2;
        let stream = self.stream;
        unsafe {
            for e in 0..self.eff_layers {
                let k_src = (self.scratch.multi_k_conv[e].as_ptr() as *const u8).add(slot_id * kv_bytes)
                    as *const std::ffi::c_void;
                let k_dst = (self.conv_snap_k[e].as_mut_ptr() as *mut u8).add(slab * kv_bytes)
                    as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(k_dst, k_src, kv_bytes, stream);

                let v_src = (self.scratch.multi_v_conv[e].as_ptr() as *const u8).add(slot_id * kv_bytes)
                    as *const std::ffi::c_void;
                let v_dst = (self.conv_snap_v[e].as_mut_ptr() as *mut u8).add(slab * kv_bytes)
                    as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(v_dst, v_src, kv_bytes, stream);

                let a_src = (self.scratch.multi_attn_conv[e].as_ptr() as *const u8)
                    .add(slot_id * h_bytes) as *const std::ffi::c_void;
                let a_dst = (self.conv_snap_attn[e].as_mut_ptr() as *mut u8).add(slab * h_bytes)
                    as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(a_dst, a_src, h_bytes, stream);

                let m_src = (self.scratch.multi_mlp_conv[e].as_ptr() as *const u8)
                    .add(slot_id * h_bytes) as *const std::ffi::c_void;
                let m_dst = (self.conv_snap_mlp[e].as_mut_ptr() as *mut u8).add(slab * h_bytes)
                    as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(m_dst, m_src, h_bytes, stream);
            }
        }
        Ok(())
    }

    fn restore_conv_from_pages(&mut self, slot_id: usize, pages: &[PhysicalPageId]) -> Result<(), String> {
        let Some(ref mut cm) = self.conv_mapper else {
            return self.zero_slot_conv(slot_id);
        };
        let Some(slab) = cm.lookup_for_restore(pages) else {
            tracing::warn!(slot_id, ?pages, "restore_conv_from_pages: uncaptured conv page miss -> zeroing slot conv!");
            return self.zero_slot_conv(slot_id);
        };
        let tc = &self.weights.config.text_config;
        let k_conv = tc.sconv_kernel_size.max(1);
        let kv_bytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
        let h_bytes = tc.hidden_size * k_conv * 2;
        let stream = self.stream;
        unsafe {
            for e in 0..self.eff_layers {
                let k_src = (self.conv_snap_k[e].as_ptr() as *const u8).add(slab * kv_bytes)
                    as *const std::ffi::c_void;
                let k_dst = (self.scratch.multi_k_conv[e].as_mut_ptr() as *mut u8)
                    .add(slot_id * kv_bytes) as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(k_dst, k_src, kv_bytes, stream);

                let v_src = (self.conv_snap_v[e].as_ptr() as *const u8).add(slab * kv_bytes)
                    as *const std::ffi::c_void;
                let v_dst = (self.scratch.multi_v_conv[e].as_mut_ptr() as *mut u8)
                    .add(slot_id * kv_bytes) as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(v_dst, v_src, kv_bytes, stream);

                let a_src = (self.conv_snap_attn[e].as_ptr() as *const u8).add(slab * h_bytes)
                    as *const std::ffi::c_void;
                let a_dst = (self.scratch.multi_attn_conv[e].as_mut_ptr() as *mut u8)
                    .add(slot_id * h_bytes) as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(a_dst, a_src, h_bytes, stream);

                let m_src = (self.conv_snap_mlp[e].as_ptr() as *const u8).add(slab * h_bytes)
                    as *const std::ffi::c_void;
                let m_dst = (self.scratch.multi_mlp_conv[e].as_mut_ptr() as *mut u8)
                    .add(slot_id * h_bytes) as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(m_dst, m_src, h_bytes, stream);
            }
        }
        Ok(())
    }

    fn apply_cow_copies(&mut self, cow_copies: &[CowCopyOp]) -> Result<(), String> {
        if cow_copies.is_empty() {
            return Ok(());
        }
        let tc = &self.weights.config.text_config;
        let elem_bytes = match self.kv_dtype {
            KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 | KvCacheDtype::Int8 => 1usize,
            _ => 2usize,
        };
        let tok_bytes = tc.num_key_value_heads * tc.head_dim * elem_bytes;
        let blk_stride = self.kv_block_tokens * tok_bytes;

        let mut per_group_protected: HashMap<usize, HashSet<u32>> = HashMap::new();
        for cow in cow_copies {
            if cow.group_id < self.group_mappers.len() {
                let set = per_group_protected.entry(cow.group_id).or_default();
                if cow.src_block.0 != NULL_BLOCK_ID {
                    set.insert(cow.src_block.0);
                }
                if cow.dst_block.0 != NULL_BLOCK_ID {
                    set.insert(cow.dst_block.0);
                }
            }
        }

        let mut newly_pending: Vec<(usize, u32)> = Vec::new();
        for cow in cow_copies {
            let gid = cow.group_id;
            if gid >= self.group_mappers.len() {
                continue;
            }
            let was_pending = self.group_mappers[gid].is_cow_pending(cow.dst_block.0);
            let pair = match self.group_mappers[gid].resolve_cow_pair_with_protected(
                cow.src_block.0,
                cow.dst_block.0,
                per_group_protected.get(&gid),
            ) {
                Ok(p) => p,
                Err(e) => {
                    unwind_swap_in_slabs(&mut self.group_mappers, &newly_pending);
                    return Err(e);
                }
            };
            let Some((src_slab, dst_slab)) = pair else {
                continue;
            };
            if !was_pending && self.group_mappers[gid].is_cow_pending(cow.dst_block.0) {
                newly_pending.push((gid, cow.dst_block.0));
            }
            if src_slab == dst_slab || cow.valid_tokens == 0 {
                continue;
            }
            if Some(gid) == self.dspark_gid {
                if let Some(ref mut ds) = self.dspark {
                    if let Err(e) = ds.copy_kv_block(src_slab, dst_slab, cow.valid_tokens, self.stream) {
                        unwind_swap_in_slabs(&mut self.group_mappers, &newly_pending);
                        return Err(e);
                    }
                }
                continue;
            }
            let copy_bytes = (cow.valid_tokens.min(self.kv_block_tokens) * tok_bytes).min(blk_stride);
            let is_swa_grp = Some(gid) == self.swa_gid;
            let is_full_grp = Some(gid) == self.full_gid;
            if !is_swa_grp && !is_full_grp {
                continue;
            }

            let ptrs = if is_swa_grp {
                (&self.d_swa_k_ptrs, &self.d_swa_v_ptrs)
            } else {
                (&self.d_full_k_ptrs, &self.d_full_v_ptrs)
            };
            let n_grp_layers = self.kv_config.groups[gid].layer_ids.len();
            if let (Some(copy_fn), (Some(dk), Some(dv))) = (self.weights.lib.copy_kv_block_layers, ptrs) {
                let rc = unsafe {
                    copy_fn(
                        dk.as_ptr() as *const *mut std::ffi::c_void,
                        dv.as_ptr() as *const *mut std::ffi::c_void,
                        n_grp_layers as i32,
                        src_slab as i32,
                        dst_slab as i32,
                        blk_stride,
                        copy_bytes,
                        self.stream,
                    )
                };
                if rc != 0 {
                    unwind_swap_in_slabs(&mut self.group_mappers, &newly_pending);
                    return Err(format!("spark_plug_copy_kv_block_layers failed rc={}", rc));
                }
            } else {
                let src_off = src_slab * blk_stride;
                let dst_off = dst_slab * blk_stride;
                for &eff_idx in &self.kv_config.groups[gid].layer_ids {
                    unsafe {
                        let kd = (self.k_caches[eff_idx].as_mut_ptr() as *mut u8).add(dst_off)
                            as *mut std::ffi::c_void;
                        let ks = (self.k_caches[eff_idx].as_ptr() as *const u8).add(src_off)
                            as *const std::ffi::c_void;
                        let vd = (self.v_caches[eff_idx].as_mut_ptr() as *mut u8).add(dst_off)
                            as *mut std::ffi::c_void;
                        let vs = (self.v_caches[eff_idx].as_ptr() as *const u8).add(src_off)
                            as *const std::ffi::c_void;
                        let rc1 = (self.weights.lib.cuda_d2d)(kd, ks, copy_bytes, self.stream);
                        let rc2 = (self.weights.lib.cuda_d2d)(vd, vs, copy_bytes, self.stream);
                        if rc1 != 0 || rc2 != 0 {
                            unwind_swap_in_slabs(&mut self.group_mappers, &newly_pending);
                            return Err(format!("cow cuda_d2d failed rc=({}, {})", rc1, rc2));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn apply_block_table_deltas(&mut self, deltas: &[BlockTableDelta]) -> Result<(), String> {
        if deltas.is_empty() {
            return Ok(());
        }
        let n_groups = self.group_mappers.len();
        let mut per_group_gpu: Vec<Vec<BlockTableDeltaGpu>> = vec![Vec::new(); n_groups];
        let mut dspark_updated_slots: HashSet<usize> = HashSet::new();
        for d in deltas {
            if d.group_id >= n_groups {
                continue;
            }
            if Some(d.group_id) == self.dspark_gid {
                dspark_updated_slots.insert(d.slot_id);
            }
            let pairs = self.group_mappers[d.group_id].apply_slot_delta(
                d.slot_id,
                d.full_reset,
                d.new_len,
                &d.updates,
            )?;
            for (blk_idx, phys_slab) in pairs {
                if blk_idx < self.max_blocks_per_seq {
                    per_group_gpu[d.group_id].push(BlockTableDeltaGpu {
                        slot_id: d.slot_id as i32,
                        block_idx: blk_idx as i32,
                        phys_block_id: phys_slab,
                    });
                }
            }
        }

        for (gid, entries) in per_group_gpu.into_iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            let byte_len = entries.len() * std::mem::size_of::<BlockTableDeltaGpu>();
            if byte_len > self.d_delta_staging.bytes {
                self.d_delta_staging = DeviceBuf::alloc(self.weights.lib.clone(), byte_len)?;
            }
            unsafe {
                self.weights.lib.h2d_async(
                    self.d_delta_staging.as_mut_ptr(),
                    entries.as_ptr() as *const std::ffi::c_void,
                    byte_len,
                    self.stream,
                )?;
                if self.weights.lib.update_block_table_delta.is_some() {
                    self.weights.lib.update_block_table_delta(
                        self.d_slot_block_tables[gid].as_mut_ptr() as *mut i32,
                        self.d_delta_staging.as_ptr() as *const BlockTableDeltaGpu,
                        entries.len(),
                        self.max_blocks_per_seq,
                        self.max_num_seqs,
                        self.stream,
                    )?;
                } else {
                    for e in &entries {
                        let off = ((e.slot_id as usize) * self.max_blocks_per_seq + (e.block_idx as usize)) * 4;
                        let dst = (self.d_slot_block_tables[gid].as_mut_ptr() as *mut u8).add(off)
                            as *mut std::ffi::c_void;
                        let val_bytes = e.phys_block_id.to_le_bytes();
                        let rc = (self.weights.lib.cuda_h2d)(
                            dst,
                            val_bytes.as_ptr() as *const std::ffi::c_void,
                            4,
                            self.stream,
                        );
                        if rc != 0 {
                            return Err(format!("fallback delta h2d failed rc={}", rc));
                        }
                    }
                }
            }
        }
        if let (Some(ds_gid), Some(ref mut ds)) = (self.dspark_gid, self.dspark.as_mut()) {
            let src_bt_ptr = self.d_slot_block_tables[ds_gid].as_ptr() as *const std::ffi::c_void;
            for slot in dspark_updated_slots {
                if slot < self.max_num_seqs {
                    ds.sync_slot_block_table_from_dev(
                        slot,
                        src_bt_ptr,
                        self.max_blocks_per_seq,
                        self.stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn group_bt_ptr(&self, eff_idx: usize) -> *const i32 {
        let gid = if self.is_local_eff[eff_idx] {
            self.swa_gid.or(self.full_gid).unwrap_or(0)
        } else {
            self.full_gid.or(self.swa_gid).unwrap_or(0)
        };
        self.d_slot_block_tables[gid].as_ptr() as *const i32
    }

    fn write_kv_multi_layer(
        &self,
        eff_idx: usize,
        is_local: bool,
        b_i32: i32,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let tc = &self.weights.config.text_config;
        let n_kv_heads = tc.num_key_value_heads as i32;
        let head_dim = tc.head_dim as i32;
        let block_size = self.kv_block_tokens as i32;
        let max_bps = self.max_blocks_per_seq as i32;
        let bt_ptr = self.group_bt_ptr(eff_idx);
        let k_inv = unsafe { (self.d_k_inv_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads) };
        let v_inv = unsafe { (self.d_v_inv_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads) };
        if self.scale_mgr.mode == KvScaleMode::Dynamic && self.kv_dtype != KvCacheDtype::Bf16 {
            if let Some(f_amax) = self.weights.lib.update_kv_amax_bf16 {
                let k_amax = unsafe { (self.d_k_amax.as_ptr() as *mut f32).add(eff_idx * tc.num_key_value_heads) };
                let v_amax = unsafe { (self.d_v_amax.as_ptr() as *mut f32).add(eff_idx * tc.num_key_value_heads) };
                unsafe {
                    let _ = f_amax(
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        k_amax,
                        v_amax,
                        b_i32,
                        n_kv_heads,
                        head_dim,
                        stream,
                    );
                }
            }
        }

        unsafe {
            let rc = match self.kv_dtype {
                KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 => {
                    let fmt = if self.kv_dtype == KvCacheDtype::Fp8E5m2 { 1 } else { 0 };
                    let Some(f) = self.weights.lib.write_kv_multi_fp8 else {
                        return Err("spark_plug_write_kv_multi_fp8 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        bt_ptr,
                        self.scratch.d_multi_pos.as_ptr() as *const i32,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        k_inv,
                        v_inv,
                        fmt,
                        b_i32,
                        max_bps,
                        block_size,
                        n_kv_heads,
                        head_dim,
                        stream,
                    )
                }
                KvCacheDtype::Int8 => {
                    let Some(f) = self.weights.lib.write_kv_multi_int8 else {
                        return Err("spark_plug_write_kv_multi_int8 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        bt_ptr,
                        self.scratch.d_multi_pos.as_ptr() as *const i32,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        k_inv,
                        v_inv,
                        b_i32,
                        max_bps,
                        block_size,
                        n_kv_heads,
                        head_dim,
                        stream,
                    )
                }
                _ => {
                    if !is_local && block_size == 16 && n_kv_heads == 8 && head_dim == 128 {
                        if let Some(ref sf) = self.spark_fast {
                            if sf.global_kv12s {
                                let rc12 = sf.write_kv12s_multi(
                                    self.scratch.k.as_ptr(),
                                    self.scratch.v.as_ptr(),
                                    self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                    self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                    bt_ptr,
                                    self.scratch.d_multi_pos.as_ptr() as *const i32,
                                    self.scratch.d_slot_ids.as_ptr() as *const i32,
                                    b_i32,
                                    max_bps,
                                    stream,
                                );
                                if rc12 == 0 {
                                    return Ok(());
                                }
                                return Err(format!("write_kv12s_multi failed rc={}", rc12));
                            }
                        }
                    }
                    let Some(f) = self.weights.lib.write_kv_multi_slotted_bf16 else {
                        return Err("spark_plug_write_kv_multi_slotted_bf16 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        bt_ptr,
                        self.scratch.d_multi_pos.as_ptr() as *const i32,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        b_i32,
                        max_bps,
                        block_size,
                        n_kv_heads,
                        head_dim,
                        stream,
                    )
                }
            };
            if rc != 0 {
                return Err(format!("write_kv_multi_layer failed rc={}", rc));
            }
        }
        Ok(())
    }

    fn paged_gqa_multi_layer(
        &self,
        layer_idx: usize,
        eff_idx: usize,
        is_local: bool,
        b_i32: i32,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let tc = &self.weights.config.text_config;
        let n_heads = tc.num_attention_heads as i32;
        let n_kv_heads = tc.num_key_value_heads as i32;
        let head_dim = tc.head_dim as i32;
        let block_size = self.kv_block_tokens as i32;
        let max_bps = self.max_blocks_per_seq as i32;
        let swa = if is_local { tc.sliding_window_size as i32 } else { 0 };
        let rel_extent = tc.rel_extent as i32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let bt_ptr = self.group_bt_ptr(eff_idx);
        let k_sc = unsafe { (self.d_k_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads) };
        let v_sc = unsafe { (self.d_v_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads) };
        let plan = if is_local {
            &self.decode_plan_swa
        } else {
            &self.decode_plan_global
        };

        if !is_local
            && self.kv_dtype == KvCacheDtype::Bf16
            && n_heads == 24
            && n_kv_heads == 8
            && head_dim == 128
            && self.kv_block_tokens == 16
            && tc.d_rel == 16
            && rel_extent == 1024
        {
            if let Some(ref sf) = self.spark_fast {
                if sf.global_kv12s {
                    let rc12 = unsafe {
                        sf.paged_gqa3_multi_d128(
                            layer_idx as i32,
                            self.scratch.q.as_ptr(),
                            self.k_caches[eff_idx].as_ptr(),
                            self.v_caches[eff_idx].as_ptr(),
                            bt_ptr,
                            self.scratch.d_multi_pos.as_ptr() as *const i32,
                            self.scratch.d_slot_ids.as_ptr() as *const i32,
                            self.scratch.r.as_ptr(),
                            self.scratch.sink_f32.as_ptr() as *const f32,
                            self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                            b_i32,
                            max_bps,
                            swa,
                            tc.log_scaling_n_floor as i32,
                            tc.log_scaling_alpha,
                            scale,
                            stream,
                        )
                    };
                    if rc12 == 0 {
                        return Ok(());
                    }
                    return Err(format!("paged_gqa3_multi_d128 failed rc={}", rc12));
                }
            }
        }

        if matches!(
            plan.decode_backend,
            AttentionBackend::FlashInfer | AttentionBackend::SimtSplitK
        ) && self.weights.lib.flashinfer_paged_decode_slotted_bf16.is_some()
        {
            let params = AttnParamsGpu {
                num_seqs: b_i32,
                max_q_len: 1,
                max_blocks_per_seq: max_bps,
                num_q_heads: n_heads,
                num_kv_heads: n_kv_heads,
                head_dim,
                block_size,
                swa_window: swa,
                d_rel: tc.d_rel as i32,
                rel_extent,
                log_scaling_n_floor: tc.log_scaling_n_floor as i32,
                kv_quant_kind: kv_dtype_to_gpu_kind(self.kv_dtype),
                backend_kind: plan.decode_backend.to_gpu_kind(),
                num_splits: 0,
                scale,
                log_scaling_alpha: tc.log_scaling_alpha,
            };
            return unsafe {
                self.weights.lib.flashinfer_paged_decode_slotted_bf16(
                    self.scratch.q.as_ptr(),
                    self.k_caches[eff_idx].as_ptr(),
                    self.v_caches[eff_idx].as_ptr(),
                    bt_ptr,
                    self.scratch.d_multi_pos.as_ptr() as *const i32,
                    self.scratch.d_slot_ids.as_ptr() as *const i32,
                    self.scratch.rel_bias_f32.as_ptr() as *const f32,
                    self.scratch.sink_f32.as_ptr() as *const f32,
                    self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                    k_sc,
                    v_sc,
                    &params,
                    stream,
                )
            };
        }

        unsafe {
            let rc = match self.kv_dtype {
                KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 => {
                    let fmt = if self.kv_dtype == KvCacheDtype::Fp8E5m2 { 1 } else { 0 };
                    let Some(f) = self.weights.lib.paged_gqa_rel_multi_fp8 else {
                        return Err("spark_plug_paged_gqa_rel_multi_fp8 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.q.as_ptr(),
                        self.k_caches[eff_idx].as_ptr(),
                        self.v_caches[eff_idx].as_ptr(),
                        bt_ptr,
                        self.scratch.d_multi_pos.as_ptr() as *const i32,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        self.scratch.rel_bias_f32.as_ptr() as *const f32,
                        self.scratch.sink_f32.as_ptr() as *const f32,
                        self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                        k_sc,
                        v_sc,
                        fmt,
                        b_i32,
                        max_bps,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        swa,
                        rel_extent,
                        scale,
                        stream,
                    )
                }
                KvCacheDtype::Int8 => {
                    let Some(f) = self.weights.lib.paged_gqa_rel_multi_int8 else {
                        return Err("spark_plug_paged_gqa_rel_multi_int8 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.q.as_ptr(),
                        self.k_caches[eff_idx].as_ptr(),
                        self.v_caches[eff_idx].as_ptr(),
                        bt_ptr,
                        self.scratch.d_multi_pos.as_ptr() as *const i32,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        self.scratch.rel_bias_f32.as_ptr() as *const f32,
                        self.scratch.sink_f32.as_ptr() as *const f32,
                        self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                        k_sc,
                        v_sc,
                        b_i32,
                        max_bps,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        swa,
                        rel_extent,
                        scale,
                        stream,
                    )
                }
                _ => {
                    let Some(f) = self.weights.lib.paged_gqa_rel_multi_slotted_bf16 else {
                        return Err("spark_plug_paged_gqa_rel_multi_slotted_bf16 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.q.as_ptr(),
                        self.k_caches[eff_idx].as_ptr(),
                        self.v_caches[eff_idx].as_ptr(),
                        bt_ptr,
                        self.scratch.d_multi_pos.as_ptr() as *const i32,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        self.scratch.rel_bias_f32.as_ptr() as *const f32,
                        self.scratch.sink_f32.as_ptr() as *const f32,
                        self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                        b_i32,
                        max_bps,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        swa,
                        rel_extent,
                        scale,
                        stream,
                    )
                }
            };
            if rc != 0 {
                return Err(format!("paged_gqa_multi_layer failed rc={}", rc));
            }
        }
        Ok(())
    }

    fn write_kv_varlen_layer(
        &self,
        eff_idx: usize,
        is_local: bool,
        t_total: i32,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let tc = &self.weights.config.text_config;
        let n_kv_heads = tc.num_key_value_heads as i32;
        let head_dim = tc.head_dim as i32;
        let block_size = self.kv_block_tokens as i32;
        let max_bps = self.max_blocks_per_seq as i32;
        let bt_ptr = self.group_bt_ptr(eff_idx);
        let k_inv = unsafe { (self.d_k_inv_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads) };
        let v_inv = unsafe { (self.d_v_inv_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads) };
        if self.scale_mgr.mode == KvScaleMode::Dynamic && self.kv_dtype != KvCacheDtype::Bf16 {
            if let Some(f_amax) = self.weights.lib.update_kv_amax_bf16 {
                let k_amax = unsafe { (self.d_k_amax.as_ptr() as *mut f32).add(eff_idx * tc.num_key_value_heads) };
                let v_amax = unsafe { (self.d_v_amax.as_ptr() as *mut f32).add(eff_idx * tc.num_key_value_heads) };
                unsafe {
                    let _ = f_amax(
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        k_amax,
                        v_amax,
                        t_total,
                        n_kv_heads,
                        head_dim,
                        stream,
                    );
                }
            }
        }

        unsafe {
            let rc = match self.kv_dtype {
                KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 => {
                    let fmt = if self.kv_dtype == KvCacheDtype::Fp8E5m2 { 1 } else { 0 };
                    let Some(f) = self.weights.lib.write_kv_varlen_fp8 else {
                        return Err("spark_plug_write_kv_varlen_fp8 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        bt_ptr,
                        self.scratch.d_varlen_tok_slots.as_ptr() as *const i32,
                        self.scratch.d_varlen_tok_pos.as_ptr() as *const i32,
                        k_inv,
                        v_inv,
                        fmt,
                        t_total,
                        max_bps,
                        block_size,
                        n_kv_heads,
                        head_dim,
                        stream,
                    )
                }
                KvCacheDtype::Int8 => {
                    let Some(f) = self.weights.lib.write_kv_varlen_int8 else {
                        return Err("spark_plug_write_kv_varlen_int8 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        bt_ptr,
                        self.scratch.d_varlen_tok_slots.as_ptr() as *const i32,
                        self.scratch.d_varlen_tok_pos.as_ptr() as *const i32,
                        k_inv,
                        v_inv,
                        t_total,
                        max_bps,
                        block_size,
                        n_kv_heads,
                        head_dim,
                        stream,
                    )
                }
                _ => {
                    if !is_local && block_size == 16 && n_kv_heads == 8 && head_dim == 128 {
                        if let Some(ref sf) = self.spark_fast {
                            if sf.global_kv12s {
                                let rc12 = sf.write_kv12s_varlen(
                                    self.scratch.k.as_ptr(),
                                    self.scratch.v.as_ptr(),
                                    self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                    self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                    bt_ptr,
                                    self.scratch.d_varlen_tok_slots.as_ptr() as *const i32,
                                    self.scratch.d_varlen_tok_pos.as_ptr() as *const i32,
                                    t_total,
                                    max_bps,
                                    stream,
                                );
                                if rc12 == 0 {
                                    return Ok(());
                                }
                                return Err(format!("write_kv12s_varlen failed rc={}", rc12));
                            }
                        }
                    }
                    let Some(f) = self.weights.lib.write_kv_varlen_bf16 else {
                        return Err("spark_plug_write_kv_varlen_bf16 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        bt_ptr,
                        self.scratch.d_varlen_tok_slots.as_ptr() as *const i32,
                        self.scratch.d_varlen_tok_pos.as_ptr() as *const i32,
                        t_total,
                        max_bps,
                        block_size,
                        n_kv_heads,
                        head_dim,
                        stream,
                    )
                }
            };
            if rc != 0 {
                return Err(format!("write_kv_varlen_layer failed rc={}", rc));
            }
        }
        Ok(())
    }

    fn paged_gqa_varlen_layer(
        &self,
        layer_idx: usize,
        eff_idx: usize,
        is_local: bool,
        num_seqs: i32,
        max_q_len: i32,
        host_seqs: Option<(&[i32], &[i32], &[i32])>,
        stream: *mut std::ffi::c_void,
    ) -> Result<bool, String> {
        let tc = &self.weights.config.text_config;
        let n_heads = tc.num_attention_heads as i32;
        let n_kv_heads = tc.num_key_value_heads as i32;
        let head_dim = tc.head_dim as i32;
        let block_size = self.kv_block_tokens as i32;
        let max_bps = self.max_blocks_per_seq as i32;
        let swa = if is_local { tc.sliding_window_size as i32 } else { 0 };
        let rel_extent = tc.rel_extent as i32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let bt_ptr = self.group_bt_ptr(eff_idx);
        let k_sc = unsafe { (self.d_k_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads) };
        let v_sc = unsafe { (self.d_v_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads) };
        let plan = if is_local {
            &self.prefill_plan_swa
        } else {
            &self.prefill_plan_global
        };
        let lw = &self.weights.layers[layer_idx];
        let params = AttnParamsGpu {
            num_seqs,
            max_q_len,
            max_blocks_per_seq: max_bps,
            num_q_heads: n_heads,
            num_kv_heads: n_kv_heads,
            head_dim,
            block_size,
            swa_window: swa,
            d_rel: tc.d_rel as i32,
            rel_extent,
            log_scaling_n_floor: tc.log_scaling_n_floor as i32,
            kv_quant_kind: kv_dtype_to_gpu_kind(self.kv_dtype),
            backend_kind: plan.prefill_backend.to_gpu_kind(),
            num_splits: 0,
            scale,
            log_scaling_alpha: tc.log_scaling_alpha,
        };

        let fast_pf_attn = {
            static FAST_PF_ATTN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FAST_PF_ATTN.get_or_init(|| std::env::var("SPARK_PLUG_PREFILL_FAST_ATTN").ok().as_deref() != Some("0"))
        };
        if fast_pf_attn
            && max_q_len >= 17
            && max_q_len <= 16384
            && self.kv_dtype == KvCacheDtype::Bf16
            && n_heads == 24
            && n_kv_heads == 8
            && head_dim == 128
            && tc.d_rel == 16
            && rel_extent == 1024
            && (swa == 1024 || swa == 0)
        {
            if let (Some(ref sf), Some((h_starts, h_kv_lens, h_slots))) = (&self.spark_fast, host_seqs) {
                if h_starts.len() > num_seqs as usize
                    && h_kv_lens.len() >= num_seqs as usize
                    && h_slots.len() >= num_seqs as usize
                {
                    let can_fuse_gate = num_seqs == 1
                        && !self.has_any_lora_in_layer(layer_idx, &[LoRAProjection::AttnO]);
                    let mut all_ok = true;
                    let mut gate_fused = false;
                    for s_idx in 0..(num_seqs as usize) {
                        let t_beg = h_starts[s_idx] as usize;
                        let q_len = h_starts[s_idx + 1] - h_starts[s_idx];
                        if q_len <= 0 {
                            continue;
                        }
                        let kv_len = h_kv_lens[s_idx];
                        let start_pos = kv_len - q_len;
                        let slot_id = h_slots[s_idx];
                        if start_pos < 0 || slot_id < 0 {
                            all_ok = false;
                            break;
                        }
                        let rc = unsafe {
                            let q_s = (self.scratch.q.as_ptr() as *const u8).add(t_beg * 3072 * 2) as *const std::ffi::c_void;
                            let r_s = (self.scratch.r.as_ptr() as *const u8).add(t_beg * 384 * 2) as *const std::ffi::c_void;
                            let sink_s = (self.scratch.sink_f32.as_ptr() as *const f32).add(t_beg * 24);
                            let out_s = (self.scratch.attn_out.as_ptr() as *mut u8).add(t_beg * 3072 * 2) as *mut std::ffi::c_void;
                            let gate_s = if can_fuse_gate {
                                (self.scratch.gate.as_ptr() as *const u8).add(t_beg * 3072 * 2) as *const std::ffi::c_void
                            } else {
                                std::ptr::null()
                            };
                            sf.prefill_attn_seq_bf16(
                                q_s,
                                self.k_caches[eff_idx].as_ptr(),
                                self.v_caches[eff_idx].as_ptr(),
                                bt_ptr,
                                slot_id,
                                start_pos,
                                q_len,
                                r_s,
                                lw.rel_logits_proj.as_ptr(),
                                sink_s,
                                out_s,
                                max_bps,
                                swa,
                                tc.log_scaling_n_floor as i32,
                                tc.log_scaling_alpha,
                                gate_s,
                                stream,
                            )
                        };
                        if rc == 1 {
                            gate_fused = true;
                        } else if rc != 0 {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok {
                        return Ok(gate_fused);
                    }
                }
            }
        }

        if num_seqs >= 1
            && max_q_len >= 1
            && max_q_len <= 16
            && self.kv_dtype == KvCacheDtype::Bf16
            && n_heads == 24
            && n_kv_heads == 8
            && head_dim == 128
            && tc.d_rel == 16
            && rel_extent == 1024
        {
            if let Some(ref sf) = self.spark_fast {
                let rc_sv = unsafe {
                    sf.paged_gqa3_varlen_d128(
                        layer_idx as i32,
                        self.scratch.q.as_ptr(),
                        self.k_caches[eff_idx].as_ptr(),
                        self.v_caches[eff_idx].as_ptr(),
                        bt_ptr,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_kv_lens.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        self.scratch.r.as_ptr(),
                        self.scratch.sink_f32.as_ptr() as *const f32,
                        self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                        num_seqs,
                        max_q_len,
                        max_bps,
                        swa,
                        tc.log_scaling_n_floor as i32,
                        tc.log_scaling_alpha,
                        scale,
                        stream,
                    )
                };
                if rc_sv == 0 {
                    return Ok(false);
                }
            }
        }

        if plan.prefill_backend == AttentionBackend::Fa4Rel && self.weights.lib.fa4_rel_varlen.is_some()
        {
            return unsafe {
                self.weights.lib.fa4_rel_varlen(
                    self.scratch.q.as_ptr(),
                    self.k_caches[eff_idx].as_ptr(),
                    self.v_caches[eff_idx].as_ptr(),
                    bt_ptr,
                    self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                    self.scratch.d_varlen_kv_lens.as_ptr() as *const i32,
                    self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                    self.scratch.r.as_ptr(),
                    lw.rel_logits_proj.as_ptr(),
                    std::ptr::null(),
                    self.scratch.sink_f32.as_ptr() as *const f32,
                    self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                    k_sc,
                    v_sc,
                    &params,
                    stream,
                ).map(|()| false)
            };
        }

        if matches!(
            plan.prefill_backend,
            AttentionBackend::Fa3
                | AttentionBackend::Fa2
                | AttentionBackend::FlashInfer
                | AttentionBackend::SimtSplitK
        ) && self.weights.lib.paged_gqa_rel_prefill_tc_bf16.is_some()
        {
            let rb_ptr = if plan.supports_inline_rel_bias {
                std::ptr::null()
            } else {
                self.scratch.rel_bias_f32.as_ptr() as *const f32
            };
            return unsafe {
                self.weights.lib.paged_gqa_rel_prefill_tc_bf16(
                    self.scratch.q.as_ptr(),
                    self.k_caches[eff_idx].as_ptr(),
                    self.v_caches[eff_idx].as_ptr(),
                    bt_ptr,
                    self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                    self.scratch.d_varlen_kv_lens.as_ptr() as *const i32,
                    self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                    self.scratch.r.as_ptr(),
                    lw.rel_logits_proj.as_ptr(),
                    rb_ptr,
                    self.scratch.sink_f32.as_ptr() as *const f32,
                    self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                    k_sc,
                    v_sc,
                    &params,
                    stream,
                ).map(|()| false)
            };
        }

        unsafe {
            let rc = match self.kv_dtype {
                KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 => {
                    let fmt = if self.kv_dtype == KvCacheDtype::Fp8E5m2 { 1 } else { 0 };
                    let Some(f) = self.weights.lib.paged_gqa_rel_varlen_fp8 else {
                        return Err("spark_plug_paged_gqa_rel_varlen_fp8 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.q.as_ptr(),
                        self.k_caches[eff_idx].as_ptr(),
                        self.v_caches[eff_idx].as_ptr(),
                        bt_ptr,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_kv_lens.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        self.scratch.rel_bias_f32.as_ptr() as *const f32,
                        self.scratch.sink_f32.as_ptr() as *const f32,
                        self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                        k_sc,
                        v_sc,
                        fmt,
                        num_seqs,
                        max_q_len,
                        max_bps,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        swa,
                        rel_extent,
                        scale,
                        stream,
                    )
                }
                KvCacheDtype::Int8 => {
                    let Some(f) = self.weights.lib.paged_gqa_rel_varlen_int8 else {
                        return Err("spark_plug_paged_gqa_rel_varlen_int8 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.q.as_ptr(),
                        self.k_caches[eff_idx].as_ptr(),
                        self.v_caches[eff_idx].as_ptr(),
                        bt_ptr,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_kv_lens.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        self.scratch.rel_bias_f32.as_ptr() as *const f32,
                        self.scratch.sink_f32.as_ptr() as *const f32,
                        self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                        k_sc,
                        v_sc,
                        num_seqs,
                        max_q_len,
                        max_bps,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        swa,
                        rel_extent,
                        scale,
                        stream,
                    )
                }
                _ => {
                    let Some(f) = self.weights.lib.paged_gqa_rel_varlen_bf16 else {
                        return Err("spark_plug_paged_gqa_rel_varlen_bf16 missing in kernel .so".into());
                    };
                    f(
                        self.scratch.q.as_ptr(),
                        self.k_caches[eff_idx].as_ptr(),
                        self.v_caches[eff_idx].as_ptr(),
                        bt_ptr,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_kv_lens.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        self.scratch.rel_bias_f32.as_ptr() as *const f32,
                        self.scratch.sink_f32.as_ptr() as *const f32,
                        self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                        num_seqs,
                        max_q_len,
                        max_bps,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        swa,
                        rel_extent,
                        scale,
                        stream,
                    )
                }
            };
            if rc != 0 {
                return Err(format!("paged_gqa_varlen_layer failed rc={}", rc));
            }
        }
        Ok(false)
    }

    fn prepare_step_lora_descriptors(
        &mut self,
        token_lora_ids: &[u32],
        output_tok_indices: Option<&[usize]>,
    ) -> Result<(), String> {
        let eff_lora_ids: Vec<u32> = token_lora_ids
            .iter()
            .map(|&id| if self.lora_id_has_nonzero_delta(id) { id } else { 0 })
            .collect();
        if self.pinned_id_to_slot.is_empty() || !eff_lora_ids.iter().any(|&id| id != 0) {
            self.active_lora_plan = ActiveStepLoraPlan::default();
            return Ok(());
        }
        let plan = PunicaBatchPlan::from_token_lora_ids(&eff_lora_ids, &self.pinned_id_to_slot);
        if !plan.has_active_lora {
            self.active_lora_plan = ActiveStepLoraPlan::default();
            return Ok(());
        }
        let stream = self.stream;
        let i32_bytes = |v: &[i32]| -> &[u8] {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
        };
        if plan.token_lora_slots.len() * 4 > self.scratch.d_token_lora_slots.bytes {
            self.scratch.d_token_lora_slots =
                DeviceBuf::alloc(self.weights.lib.clone(), plan.token_lora_slots.len() * 4)?;
        }
        if plan.seg_indptr.len() * 4 > self.scratch.d_seg_indptr.bytes {
            self.scratch.d_seg_indptr =
                DeviceBuf::alloc(self.weights.lib.clone(), plan.seg_indptr.len() * 4)?;
        }
        if plan.seg_lora_slots.len() * 4 > self.scratch.d_seg_lora_slots.bytes {
            self.scratch.d_seg_lora_slots =
                DeviceBuf::alloc(self.weights.lib.clone(), plan.seg_lora_slots.len().max(1) * 4)?;
        }
        unsafe {
            let b_tok = i32_bytes(&plan.token_lora_slots);
            self.weights.lib.h2d_async(
                self.scratch.d_token_lora_slots.as_mut_ptr(),
                b_tok.as_ptr() as *const std::ffi::c_void,
                b_tok.len(),
                stream,
            )?;
            let b_ind = i32_bytes(&plan.seg_indptr);
            self.weights.lib.h2d_async(
                self.scratch.d_seg_indptr.as_mut_ptr(),
                b_ind.as_ptr() as *const std::ffi::c_void,
                b_ind.len(),
                stream,
            )?;
            let b_seg = i32_bytes(&plan.seg_lora_slots);
            if !b_seg.is_empty() {
                self.weights.lib.h2d_async(
                    self.scratch.d_seg_lora_slots.as_mut_ptr(),
                    b_seg.as_ptr() as *const std::ffi::c_void,
                    b_seg.len(),
                    stream,
                )?;
            }
        }
        let mut out_n = 0usize;
        if let Some(out_idx) = output_tok_indices {
            if !out_idx.is_empty() {
                let out_slots: Vec<i32> = out_idx
                    .iter()
                    .map(|&idx| plan.token_lora_slots.get(idx).copied().unwrap_or(-1))
                    .collect();
                out_n = out_slots.len();
                if out_n * 4 > self.scratch.d_out_token_lora_slots.bytes {
                    self.scratch.d_out_token_lora_slots =
                        DeviceBuf::alloc(self.weights.lib.clone(), out_n * 4)?;
                }
                let b_out = i32_bytes(&out_slots);
                unsafe {
                    self.weights.lib.h2d_async(
                        self.scratch.d_out_token_lora_slots.as_mut_ptr(),
                        b_out.as_ptr() as *const std::ffi::c_void,
                        b_out.len(),
                        stream,
                    )?;
                }
            }
        }
        let mut active_slots = vec![false; self.lora_gpu_pool.max_gpu_loras];
        for &slot in &plan.seg_lora_slots {
            if slot >= 0 && (slot as usize) < active_slots.len() {
                active_slots[slot as usize] = true;
            }
        }
        self.active_lora_plan = ActiveStepLoraPlan {
            has_active_lora: true,
            num_segs: plan.seg_lora_slots.len(),
            has_d_out_slots: out_n > 0,
            active_slots,
            seg_indptr: plan.seg_indptr,
            seg_lora_slots: plan.seg_lora_slots,
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_linear_lora(
        &self,
        key: LoRAModuleKey,
        x_bf16: *const std::ffi::c_void,
        y_inout_bf16: *mut std::ffi::c_void,
        num_tokens: usize,
        in_dim: usize,
        out_dim: usize,
        use_out_slots: bool,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if !self.active_lora_plan.has_active_lora || num_tokens == 0 {
            return Ok(());
        }
        let Some(tbl) = self.lora_gpu_pool.table_for(&key) else {
            return Ok(());
        };
        if !self.tbl_has_active_nonzero(tbl) {
            return Ok(());
        }
        let lib = &self.weights.lib;
        let tok_slots_ptr = if use_out_slots && self.active_lora_plan.has_d_out_slots {
            self.scratch.d_out_token_lora_slots.as_ptr() as *const i32
        } else {
            self.scratch.d_token_lora_slots.as_ptr() as *const i32
        };
        if tbl.max_rank <= 0 {
            if tbl.has_dora {
                unsafe {
                    lib.dora_scale_out_bf16(
                        y_inout_bf16,
                        tbl.d_dora_ptrs.as_ptr() as *const *const f32,
                        tok_slots_ptr,
                        num_tokens as i32,
                        out_dim as i32,
                        stream,
                    )?;
                }
            }
            return Ok(());
        }
        let desc = PunicaBatchDescGpu {
            num_tokens: num_tokens as i32,
            num_segs: if use_out_slots {
                1
            } else {
                self.active_lora_plan.num_segs as i32
            },
            in_dim: in_dim as i32,
            out_dim: out_dim as i32,
            max_rank: tbl.max_rank,
            num_experts: 0,
            top_k: 0,
            lora_dtype: tbl.dtype_code,
            add_to_output: 1,
            x_is_per_topk_slot: 0,
            vocab_size: 0,
            _pad: 0,
            lora_ranks: tbl.d_ranks.as_ptr() as *const i32,
            lora_scales: tbl.d_scales.as_ptr() as *const f32,
            token_lora_slots: tok_slots_ptr,
            seg_indptr: self.scratch.d_seg_indptr.as_ptr() as *const i32,
            seg_lora_slots: self.scratch.d_seg_lora_slots.as_ptr() as *const i32,
            topk_ids: std::ptr::null(),
            topk_weights: std::ptr::null(),
            dora_scale_ptrs: if tbl.has_dora {
                tbl.d_dora_ptrs.as_ptr() as *const *const f32
            } else {
                std::ptr::null()
            },
        };
        let a_ptrs = tbl.d_a_ptrs.as_ptr() as *const *const std::ffi::c_void;
        let b_ptrs = tbl.d_b_ptrs.as_ptr() as *const *const std::ffi::c_void;
        let tmp = self.scratch.d_lora_tmp_f32.as_ptr() as *mut f32;
        unsafe {
            if !use_out_slots
                && self.active_lora_plan.num_segs > 1
                && lib.punica_sgmv_shrink_bf16.is_some()
                && lib.punica_sgmv_expand_bf16.is_some()
            {
                lib.punica_sgmv_shrink_bf16(x_bf16, a_ptrs, &desc, tmp, stream)?;
                lib.punica_sgmv_expand_bf16(tmp, b_ptrs, &desc, y_inout_bf16, stream)?;
            } else {
                lib.punica_bgmv_shrink_bf16(x_bf16, a_ptrs, &desc, tmp, stream)?;
                lib.punica_bgmv_expand_bf16(tmp, b_ptrs, &desc, y_inout_bf16, stream)?;
            }
        }
        Ok(())
    }

    fn apply_embed_lora(&self, t_count: usize, stream: *mut std::ffi::c_void) -> Result<(), String> {
        if !self.active_lora_plan.has_active_lora || t_count == 0 {
            return Ok(());
        }
        let key = LoRAModuleKey {
            layer: None,
            projection: LoRAProjection::Embed,
        };
        let Some(tbl) = self.lora_gpu_pool.table_for(&key) else {
            return Ok(());
        };
        if tbl.max_rank <= 0
            || self.weights.lib.lora_embed_add_bf16.is_none()
            || !self.tbl_has_active_nonzero(tbl)
        {
            return Ok(());
        }
        let h_dim = self.weights.config.text_config.hidden_size as i32;
        let desc = PunicaBatchDescGpu {
            num_tokens: t_count as i32,
            num_segs: 1,
            in_dim: h_dim,
            out_dim: h_dim,
            max_rank: tbl.max_rank,
            num_experts: 0,
            top_k: 0,
            lora_dtype: tbl.dtype_code,
            add_to_output: 1,
            x_is_per_topk_slot: 0,
            vocab_size: self.weights.vocab_size as i32,
            _pad: 0,
            lora_ranks: tbl.d_ranks.as_ptr() as *const i32,
            lora_scales: tbl.d_scales.as_ptr() as *const f32,
            token_lora_slots: self.scratch.d_token_lora_slots.as_ptr() as *const i32,
            seg_indptr: std::ptr::null(),
            seg_lora_slots: std::ptr::null(),
            topk_ids: std::ptr::null(),
            topk_weights: std::ptr::null(),
            dora_scale_ptrs: std::ptr::null(),
        };
        unsafe {
            self.weights.lib.lora_embed_add_bf16(
                self.scratch.token_ids.as_ptr() as *const i32,
                tbl.d_a_ptrs.as_ptr() as *const *const std::ffi::c_void,
                tbl.d_b_ptrs.as_ptr() as *const *const std::ffi::c_void,
                &desc,
                self.scratch.x_q.as_ptr() as *mut std::ffi::c_void,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_controller_unfused_with_lora(
        &self,
        dest_ptr: *const f32,
        msg_ptr: *const f32,
        down_w: *const std::ffi::c_void,
        gain_w: *const std::ffi::c_void,
        forget_w: *const std::ffi::c_void,
        norm_w: *const std::ffi::c_void,
        out_ptr: *mut std::ffi::c_void,
        layer_idx: usize,
        down_proj: LoRAProjection,
        gain_proj: LoRAProjection,
        forget_proj: LoRAProjection,
        t_count: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let tc = &self.weights.config.text_config;
        let h_usize = tc.hidden_size;
        let h_dim = h_usize as i32;
        let rank_usize = self.weights.gate_rank;
        let rank_i32 = rank_usize as i32;
        let t_i32 = t_count as i32;
        let eps = tc.rms_norm_eps;
        let b = &self.scratch;
        let lib = &self.weights.lib;
        unsafe {
            lib.controller_pair_norm_bf16_batch(
                dest_ptr,
                msg_ptr,
                b.ctrl_pair_bf16.as_ptr() as *mut std::ffi::c_void,
                t_i32,
                h_dim,
                eps,
                stream,
            )?;
            (lib.bf16_gemm_batch)(
                down_w,
                b.ctrl_pair_bf16.as_ptr(),
                b.ctrl_hidden_bf16.as_ptr() as *mut std::ffi::c_void,
                t_i32,
                rank_i32,
                2 * h_dim,
                stream,
            );
            self.apply_linear_lora(
                LoRAModuleKey {
                    layer: Some(layer_idx),
                    projection: down_proj,
                },
                b.ctrl_pair_bf16.as_ptr(),
                b.ctrl_hidden_bf16.as_ptr() as *mut std::ffi::c_void,
                t_count,
                2 * h_usize,
                rank_usize,
                false,
                stream,
            )?;
            (lib.bf16_gemm_batch)(
                gain_w,
                b.ctrl_hidden_bf16.as_ptr(),
                b.d_ctrl_gain_bf16.as_ptr() as *mut std::ffi::c_void,
                t_i32,
                h_dim,
                rank_i32,
                stream,
            );
            self.apply_linear_lora(
                LoRAModuleKey {
                    layer: Some(layer_idx),
                    projection: gain_proj,
                },
                b.ctrl_hidden_bf16.as_ptr(),
                b.d_ctrl_gain_bf16.as_ptr() as *mut std::ffi::c_void,
                t_count,
                rank_usize,
                h_usize,
                false,
                stream,
            )?;
            (lib.bf16_gemm_batch)(
                forget_w,
                b.ctrl_hidden_bf16.as_ptr(),
                b.d_ctrl_forget_bf16.as_ptr() as *mut std::ffi::c_void,
                t_i32,
                h_dim,
                rank_i32,
                stream,
            );
            self.apply_linear_lora(
                LoRAModuleKey {
                    layer: Some(layer_idx),
                    projection: forget_proj,
                },
                b.ctrl_hidden_bf16.as_ptr(),
                b.d_ctrl_forget_bf16.as_ptr() as *mut std::ffi::c_void,
                t_count,
                rank_usize,
                h_usize,
                false,
                stream,
            )?;
            lib.controller_apply_gates_norm_bf16_batch(
                dest_ptr,
                msg_ptr,
                b.d_ctrl_gain_bf16.as_ptr(),
                b.d_ctrl_forget_bf16.as_ptr(),
                norm_w,
                b.ctrl_pair_bf16.as_ptr() as *mut std::ffi::c_void,
                out_ptr,
                t_i32,
                h_dim,
                eps,
                stream,
            )?;
        }
        Ok(())
    }

    #[inline]
    fn lora_id_has_nonzero_delta(&self, lora_int_id: u32) -> bool {
        if lora_int_id == 0 {
            return false;
        }
        let Some(&slot) = self.pinned_id_to_slot.get(&lora_int_id) else {
            return false;
        };
        self.lora_gpu_pool.slot_has_nonzero_delta(slot)
    }

    #[inline]
    fn tbl_has_active_nonzero(&self, tbl: &LoRAModuleDispatchTables) -> bool {
        tbl.slot_has_nonzero.iter().enumerate().any(|(s, &nz)| {
            nz && self
                .active_lora_plan
                .active_slots
                .get(s)
                .copied()
                .unwrap_or(false)
        })
    }

    #[inline]
    fn has_any_lora_in_layer(&self, layer_idx: usize, projs: &[LoRAProjection]) -> bool {
        self.active_lora_plan.has_active_lora
            && projs.iter().any(|&p| {
                self.lora_gpu_pool
                    .table_for(&LoRAModuleKey {
                        layer: Some(layer_idx),
                        projection: p,
                    })
                    .is_some_and(|tbl| self.tbl_has_active_nonzero(tbl))
            })
    }

    fn apply_moe_lora_w13(
        &self,
        layer_idx: usize,
        t_count: usize,
        top_k: usize,
        h_usize: usize,
        inter_usize: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let key = LoRAModuleKey {
            layer: Some(layer_idx),
            projection: LoRAProjection::MoeExpertsW13,
        };
        let Some(tbl) = self.lora_gpu_pool.table_for(&key) else {
            return Ok(());
        };
        if tbl.max_rank <= 0 && !tbl.has_dora {
            return Ok(());
        }
        let desc = PunicaBatchDescGpu {
            num_tokens: t_count as i32,
            num_segs: 1,
            in_dim: h_usize as i32,
            out_dim: (2 * inter_usize) as i32,
            max_rank: tbl.max_rank,
            num_experts: self.weights.config.text_config.num_routed_experts as i32,
            top_k: top_k as i32,
            lora_dtype: tbl.dtype_code,
            add_to_output: 1,
            x_is_per_topk_slot: 0,
            vocab_size: 0,
            _pad: 0,
            lora_ranks: tbl.d_ranks.as_ptr() as *const i32,
            lora_scales: tbl.d_scales.as_ptr() as *const f32,
            token_lora_slots: self.scratch.d_token_lora_slots.as_ptr() as *const i32,
            seg_indptr: std::ptr::null(),
            seg_lora_slots: std::ptr::null(),
            topk_ids: self.scratch.topk_ids.as_ptr() as *const i32,
            topk_weights: std::ptr::null(),
            dora_scale_ptrs: if tbl.has_dora {
                tbl.d_dora_ptrs.as_ptr() as *const *const f32
            } else {
                std::ptr::null()
            },
        };
        let a_ptrs = tbl.d_a_ptrs.as_ptr() as *const *const std::ffi::c_void;
        let b_ptrs = tbl.d_b_ptrs.as_ptr() as *const *const std::ffi::c_void;
        let tmp = self.scratch.d_lora_tmp_f32.as_ptr() as *mut f32;
        unsafe {
            if tbl.max_rank > 0 {
                self.weights.lib.moe_lora_shrink_bf16(
                    self.scratch.mlp_in.as_ptr(),
                    a_ptrs,
                    &desc,
                    tmp,
                    stream,
                )?;
            }
            self.weights.lib.moe_lora_expand_bf16(
                tmp,
                b_ptrs,
                &desc,
                self.scratch.d_moe_inter_raw_bf16.as_ptr() as *mut std::ffi::c_void,
                stream,
            )?;
        }
        Ok(())
    }

    fn has_moe_w2_dora(&self, layer_idx: usize) -> bool {
        self.active_lora_plan.has_active_lora
            && self
                .lora_gpu_pool
                .table_for(&LoRAModuleKey {
                    layer: Some(layer_idx),
                    projection: LoRAProjection::MoeExpertsW2,
                })
                .is_some_and(|tbl| tbl.has_dora && self.tbl_has_active_nonzero(tbl))
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_moe_lora_w2(
        &self,
        layer_idx: usize,
        t_count: usize,
        top_k: usize,
        inter_usize: usize,
        h_usize: usize,
        unreduced_dora_out: bool,
        out_ptr_override: Option<*mut std::ffi::c_void>,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let key = LoRAModuleKey {
            layer: Some(layer_idx),
            projection: LoRAProjection::MoeExpertsW2,
        };
        let Some(tbl) = self.lora_gpu_pool.table_for(&key) else {
            return Ok(());
        };
        if (tbl.max_rank <= 0 && !tbl.has_dora) || !self.tbl_has_active_nonzero(tbl) {
            return Ok(());
        }
        let desc = PunicaBatchDescGpu {
            num_tokens: t_count as i32,
            num_segs: 1,
            in_dim: inter_usize as i32,
            out_dim: h_usize as i32,
            max_rank: tbl.max_rank,
            num_experts: self.weights.config.text_config.num_routed_experts as i32,
            top_k: top_k as i32,
            lora_dtype: tbl.dtype_code,
            add_to_output: 1,
            x_is_per_topk_slot: 1,
            vocab_size: 0,
            _pad: 0,
            lora_ranks: tbl.d_ranks.as_ptr() as *const i32,
            lora_scales: tbl.d_scales.as_ptr() as *const f32,
            token_lora_slots: self.scratch.d_token_lora_slots.as_ptr() as *const i32,
            seg_indptr: std::ptr::null(),
            seg_lora_slots: std::ptr::null(),
            topk_ids: self.scratch.topk_ids.as_ptr() as *const i32,
            topk_weights: if unreduced_dora_out {
                std::ptr::null()
            } else {
                self.scratch.topk_weights.as_ptr() as *const f32
            },
            dora_scale_ptrs: if tbl.has_dora {
                tbl.d_dora_ptrs.as_ptr() as *const *const f32
            } else {
                std::ptr::null()
            },
        };
        let a_ptrs = tbl.d_a_ptrs.as_ptr() as *const *const std::ffi::c_void;
        let b_ptrs = tbl.d_b_ptrs.as_ptr() as *const *const std::ffi::c_void;
        let tmp = self.scratch.d_lora_tmp_f32.as_ptr() as *mut f32;
        let y_inout = if unreduced_dora_out {
            self.scratch.d_moe_w2_unreduced_bf16.as_ptr() as *mut std::ffi::c_void
        } else if let Some(out_ptr) = out_ptr_override {
            out_ptr
        } else {
            self.scratch.moe_out.as_ptr() as *mut std::ffi::c_void
        };
        unsafe {
            if tbl.max_rank > 0 {
                self.weights.lib.moe_lora_shrink_bf16(
                    self.scratch.moe_inter.as_ptr(),
                    a_ptrs,
                    &desc,
                    tmp,
                    stream,
                )?;
            }
            self.weights.lib.moe_lora_expand_bf16(
                tmp,
                b_ptrs,
                &desc,
                y_inout,
                stream,
            )?;
        }
        Ok(())
    }

    fn enqueue_token_embed_lookup_only(&self, t_count: usize, stream: *mut std::ffi::c_void) -> Result<(), String> {
        let tc = &self.weights.config.text_config;
        let t_i32 = t_count as i32;
        let h_dim = tc.hidden_size as i32;
        unsafe {
            (self.weights.lib.embedding_lookup_bf16_batch)(
                self.weights.embed_tokens.as_ptr(),
                self.scratch.x_q.as_ptr() as *mut std::ffi::c_void,
                self.scratch.token_ids.as_ptr() as *const i32,
                t_i32,
                h_dim,
                stream,
            );
        }
        self.apply_embed_lora(t_count, stream)
    }

    fn enqueue_embed_norm_only(&self, t_count: usize, stream: *mut std::ffi::c_void) {
        let tc = &self.weights.config.text_config;
        let t_i32 = t_count as i32;
        let h_dim = tc.hidden_size as i32;
        unsafe {
            (self.weights.lib.rmsnorm_bf16)(
                self.scratch.x_q.as_ptr(),
                self.weights.embed_norm.as_ptr(),
                self.scratch.stack.as_ptr() as *mut std::ffi::c_void,
                t_i32,
                h_dim,
                tc.rms_norm_eps,
                stream,
            );
        }
    }

    fn enqueue_token_embed(&self, t_count: usize, stream: *mut std::ffi::c_void) -> Result<(), String> {
        self.enqueue_token_embed_lookup_only(t_count, stream)?;
        self.enqueue_embed_norm_only(t_count, stream);
        Ok(())
    }

    #[inline]
    fn uses_mrope_2d(&self) -> bool {
        self.weights
            .rope_config
            .as_ref()
            .is_some_and(|r| r.scheme == RopeScheme::MRope2D)
    }

    fn apply_mrope_2d_varlen_if_active(
        &self,
        t_total: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let Some(ref rcfg) = self.weights.rope_config else {
            return Ok(());
        };
        if rcfg.scheme != RopeScheme::MRope2D || t_total == 0 {
            return Ok(());
        }
        let tc = &self.weights.config.text_config;
        let cfg_gpu = rcfg.to_gpu_abi(std::ptr::null());
        unsafe {
            self.weights.lib.rope_mrope_2d_bf16(
                self.scratch.q.as_ptr() as *mut std::ffi::c_void,
                self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                self.scratch.d_mrope_positions.as_ptr() as *const i32,
                std::ptr::null(),
                t_total,
                tc.num_attention_heads,
                tc.num_key_value_heads,
                tc.head_dim,
                0, // [T, 3]
                if rcfg.mrope_interleaved { 1 } else { 0 },
                &cfg_gpu,
                stream,
            )
        }
    }

    fn apply_mrope_2d_decode_if_active(
        &self,
        b_pad: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let Some(ref rcfg) = self.weights.rope_config else {
            return Ok(());
        };
        if rcfg.scheme != RopeScheme::MRope2D || b_pad == 0 {
            return Ok(());
        }
        let tc = &self.weights.config.text_config;
        let cfg_gpu = rcfg.to_gpu_abi(std::ptr::null());
        unsafe {
            self.weights.lib.rope_mrope_2d_bf16(
                self.scratch.q.as_ptr() as *mut std::ffi::c_void,
                self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                self.scratch.d_multi_pos.as_ptr() as *const i32,
                self.scratch.d_mrope_deltas.as_ptr() as *const i32,
                b_pad,
                tc.num_attention_heads,
                tc.num_key_value_heads,
                tc.head_dim,
                2, // 1D pos + delta
                if rcfg.mrope_interleaved { 1 } else { 0 },
                &cfg_gpu,
                stream,
            )
        }
    }

    fn enqueue_mm_scatter_into(
        &mut self,
        dst_x: *mut std::ffi::c_void,
        mm_scatters: &[MmScatterGroup],
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if mm_scatters.is_empty() {
            return Ok(());
        }
        let h_dim = self.weights.config.text_config.hidden_size;
        let total_count: usize = mm_scatters.iter().map(|g| g.dst_indices.len()).sum();
        if total_count == 0 {
            return Ok(());
        }
        let need_bytes = total_count * 4;
        if need_bytes > self.scratch.d_mm_dst_indices.bytes {
            self.scratch.d_mm_dst_indices =
                DeviceBuf::alloc(self.weights.lib.clone(), need_bytes)?;
            self.scratch.d_mm_src_indices =
                DeviceBuf::alloc(self.weights.lib.clone(), need_bytes)?;
        }
        let mut all_dst = Vec::with_capacity(total_count);
        let mut all_src = Vec::with_capacity(total_count);
        for g in mm_scatters {
            if g.dst_indices.len() != g.src_indices.len() {
                return Err("mm scatter dst/src index length mismatch".into());
            }
            all_dst.extend_from_slice(&g.dst_indices);
            all_src.extend_from_slice(&g.src_indices);
        }
        unsafe {
            self.weights.lib.h2d_async(
                self.scratch.d_mm_dst_indices.as_mut_ptr(),
                all_dst.as_ptr() as *const std::ffi::c_void,
                need_bytes,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_mm_src_indices.as_mut_ptr(),
                all_src.as_ptr() as *const std::ffi::c_void,
                need_bytes,
                stream,
            )?;
            let mut off = 0usize;
            for g in mm_scatters {
                let cnt = g.dst_indices.len();
                if cnt == 0 {
                    continue;
                }
                let src_buf = g
                    .artifact
                    .device_payload
                    .downcast_ref::<DeviceBuf>()
                    .ok_or_else(|| "MmEncodedArtifact payload is not a DeviceBuf".to_string())?;
                if g.artifact.hidden_size != h_dim {
                    return Err(format!(
                        "MmEncodedArtifact hidden_size {} != text hidden_size {}",
                        g.artifact.hidden_size, h_dim
                    ));
                }
                let dst_idx_ptr = (self.scratch.d_mm_dst_indices.as_ptr() as *const i32).add(off);
                let src_idx_ptr = (self.scratch.d_mm_src_indices.as_ptr() as *const i32).add(off);
                self.weights.lib.scatter_inputs_embeds_bf16(
                    dst_x,
                    src_buf.as_ptr(),
                    dst_idx_ptr,
                    src_idx_ptr,
                    cnt,
                    h_dim,
                    stream,
                )?;
                off += cnt;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_visit_pre_attn(
        &self,
        t_count: usize,
        layer_idx: usize,
        pass_idx: usize,
        eff_idx: usize,
        is_p1_coda: bool,
        num_blocks: usize,
        _prelude_blocks: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let tc = &self.weights.config.text_config;
        let h_usize = tc.hidden_size;
        let h_dim = h_usize as i32;
        let th_bytes = t_count * h_usize * 2;
        let t_i32 = t_count as i32;
        let n_heads = tc.num_attention_heads as i32;
        let n_kv_heads = tc.num_key_value_heads as i32;
        let head_dim = tc.head_dim as i32;
        let d_rel = tc.d_rel as i32;
        let eps = tc.rms_norm_eps;
        let rank_i32 = self.weights.gate_rank as i32;
        let (core_start, core_end) = match &tc.loop_config {
            Some(lc) => (lc.core_start, lc.core_end),
            None => (0, 0),
        };

        let b = &self.scratch;
        let lib = &self.weights.lib;
        let lw = &self.weights.layers[layer_idx];
        let partial_ptr = (b.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
        let use_ctrl = pass_idx > 0 && !is_p1_coda && core_end > core_start && layer_idx >= core_start && layer_idx < core_end;

        unsafe {
            let mut xq_ptr = b.x_q.as_ptr();
            let mut xk_ptr = b.x_q.as_ptr();
            let mut xv_ptr = b.x_q.as_ptr();
            let mut used_ctrl_kv = false;
            if use_ctrl {
                if let (Some(ctrls), Some(cp_q), Some(cp_kv)) = (
                    &lw.controllers,
                    &self.weights.cross_pass_queries,
                    &self.weights.cross_pass_kv_queries,
                ) {
                    let core_off = layer_idx - core_start;
                    let q0_ptr = self.weights.attn_res_attn_queries[layer_idx - 1].as_ptr() as *const f32;
                    let bank0_pf = b.bank.as_ptr();
                    let bank1_pf = (b.bank.as_ptr() as usize + th_bytes) as *const std::ffi::c_void;
                    let mq_attn_pf = (cp_q.as_ptr() as *const f32).add((2 * core_off) * h_usize);
                    let mq_k_pf = (cp_kv.as_ptr() as *const f32).add((2 * core_off) * h_usize);
                    let mq_v_pf = (cp_kv.as_ptr() as *const f32).add((2 * core_off + 1) * h_usize);
                    let pf_mix_qkv_min_m = if self.batched_fp8_active.load(std::sync::atomic::Ordering::Relaxed) {
                        static BATCH_FP8_MIN_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                        *BATCH_FP8_MIN_M.get_or_init(|| {
                            std::env::var("SPARK_PLUG_BATCH_FP8_DENSE_MIN_M")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .map(|v| v.clamp(9, 17))
                                .unwrap_or(17)
                        })
                    } else {
                        17
                    };
                    let fast_pf_mix_qkv = t_count >= pf_mix_qkv_min_m
                        && t_count <= 16384
                        && !self.active_lora_plan.has_active_lora
                        && h_usize == 2304
                        && rank_i32 == 64
                        && self.spark_fast.as_ref().is_some_and(|sf| {
                            let has_kvn = if lw.k_norm.is_some() && lw.v_norm.is_some() { 1 } else { 0 };
                            sf.pf_gates_qkv_bf16(
                                layer_idx as i32,
                                b.stack.as_ptr(),
                                partial_ptr,
                                q0_ptr,
                                has_kvn,
                                num_blocks as i32,
                                bank0_pf,
                                bank1_pf,
                                mq_attn_pf,
                                mq_k_pf,
                                mq_v_pf,
                                t_i32,
                                eps,
                                stream,
                            ) == 0
                        });
                    if fast_pf_mix_qkv {
                        let sf = self.spark_fast.as_ref().unwrap();
                        xq_ptr = sf.gates_xin3_ptr(0, t_i32);
                        xk_ptr = sf.gates_xin3_ptr(1, t_i32);
                        xv_ptr = sf.gates_xin3_ptr(2, t_i32);
                        used_ctrl_kv = true;
                    } else {
                    let (dest_k_ptr, dest_v_ptr, k_norm_ptr, v_norm_ptr) =
                        if let (Some(kn), Some(vn)) = (&lw.k_norm, &lw.v_norm) {
                            if let Some(f_qkv) = lib.attn_res_mix_raw_f32_qkv_batch {
                                f_qkv(
                                    b.stack.as_ptr(),
                                    partial_ptr,
                                    q0_ptr,
                                    b.dest_q_f32.as_ptr() as *mut f32,
                                    b.dest_k_f32.as_ptr() as *mut f32,
                                    b.dest_v_f32.as_ptr() as *mut f32,
                                    num_blocks as i32,
                                    t_i32,
                                    h_dim,
                                    eps,
                                    stream,
                                );
                            } else {
                                (lib.attn_res_mix_raw_f32_batch)(
                                    b.stack.as_ptr(),
                                    partial_ptr,
                                    std::ptr::null(),
                                    q0_ptr,
                                    b.dest_q_f32.as_ptr() as *mut f32,
                                    num_blocks as i32,
                                    t_i32,
                                    h_dim,
                                    eps,
                                    stream,
                                );
                                (lib.attn_res_mix_raw_f32_batch)(
                                    b.stack.as_ptr(),
                                    partial_ptr,
                                    std::ptr::null(),
                                    q0_ptr.add(h_usize),
                                    b.dest_k_f32.as_ptr() as *mut f32,
                                    num_blocks as i32,
                                    t_i32,
                                    h_dim,
                                    eps,
                                    stream,
                                );
                                (lib.attn_res_mix_raw_f32_batch)(
                                    b.stack.as_ptr(),
                                    partial_ptr,
                                    std::ptr::null(),
                                    q0_ptr.add(h_usize * 2),
                                    b.dest_v_f32.as_ptr() as *mut f32,
                                    num_blocks as i32,
                                    t_i32,
                                    h_dim,
                                    eps,
                                    stream,
                                );
                            }
                            (
                                b.dest_k_f32.as_ptr() as *const f32,
                                b.dest_v_f32.as_ptr() as *const f32,
                                kn.as_ptr(),
                                vn.as_ptr(),
                            )
                        } else {
                            (lib.attn_res_mix_raw_f32_batch)(
                                b.stack.as_ptr(),
                                partial_ptr,
                                std::ptr::null(),
                                q0_ptr,
                                b.dest_q_f32.as_ptr() as *mut f32,
                                num_blocks as i32,
                                t_i32,
                                h_dim,
                                eps,
                                stream,
                            );
                            (
                                b.dest_q_f32.as_ptr() as *const f32,
                                b.dest_q_f32.as_ptr() as *const f32,
                                lw.q_norm.as_ptr(),
                                lw.q_norm.as_ptr(),
                            )
                        };

                    let bank0 = b.bank.as_ptr();
                    let bank1 = (b.bank.as_ptr() as usize + th_bytes) as *const std::ffi::c_void;
                    let mq_attn = (cp_q.as_ptr() as *const f32).add((2 * core_off) * h_usize);
                    let mq_k = (cp_kv.as_ptr() as *const f32).add((2 * core_off) * h_usize);
                    let mq_v = (cp_kv.as_ptr() as *const f32).add((2 * core_off + 1) * h_usize);

                    let max_gate_t = {
                        static FAST_PF_GATES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                        *FAST_PF_GATES.get_or_init(|| {
                            if std::env::var("SPARK_PLUG_PREFILL_FAST_GATES").ok().as_deref() == Some("0") { 16 } else { 16384 }
                        })
                    };
                    let used_spark_gates_qkv = if ((t_count >= 1 && t_count <= 16) || (max_gate_t > 16 && t_count >= 128 && t_count <= max_gate_t))
                        && !self.active_lora_plan.has_active_lora
                        && h_usize == 2304
                        && rank_i32 == 64
                    {
                        if let Some(ref sf) = self.spark_fast {
                            let m0 = sf.gates_msg_qkv_ptr(0, t_i32);
                            let m1 = sf.gates_msg_qkv_ptr(1, t_i32);
                            let m2 = sf.gates_msg_qkv_ptr(2, t_i32);
                            if !m0.is_null() {
                                (lib.attn_res_mix_raw_f32_batch)(bank0, bank1, std::ptr::null(), mq_attn, m0, 1, t_i32, h_dim, eps, stream);
                                (lib.attn_res_mix_raw_f32_batch)(bank0, bank1, std::ptr::null(), mq_k, m1, 1, t_i32, h_dim, eps, stream);
                                (lib.attn_res_mix_raw_f32_batch)(bank0, bank1, std::ptr::null(), mq_v, m2, 1, t_i32, h_dim, eps, stream);
                                if sf.gates_qkv_bf16(
                                    layer_idx as i32,
                                    b.dest_q_f32.as_ptr() as *const f32,
                                    dest_k_ptr,
                                    dest_v_ptr,
                                    t_i32,
                                    stream,
                                ) == 0 {
                                    xq_ptr = sf.gates_xin3_ptr(0, t_i32);
                                    xk_ptr = sf.gates_xin3_ptr(1, t_i32);
                                    xv_ptr = sf.gates_xin3_ptr(2, t_i32);
                                    used_ctrl_kv = true;
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !used_spark_gates_qkv {
                    (lib.attn_res_mix_raw_f32_batch)(bank0, bank1, std::ptr::null(), mq_attn, b.msg_f32.as_ptr() as *mut f32, 1, t_i32, h_dim, eps, stream);
                    if self.has_any_lora_in_layer(
                        layer_idx,
                        &[
                            LoRAProjection::CtrlAttnDown,
                            LoRAProjection::CtrlAttnGain,
                            LoRAProjection::CtrlAttnForget,
                        ],
                    ) {
                        self.apply_controller_unfused_with_lora(
                            b.dest_q_f32.as_ptr() as *const f32,
                            b.msg_f32.as_ptr() as *const f32,
                            ctrls.attn.down.as_ptr(),
                            ctrls.attn.gain.as_ptr(),
                            ctrls.attn.forget.as_ptr(),
                            lw.q_norm.as_ptr(),
                            b.x_q.as_ptr() as *mut std::ffi::c_void,
                            layer_idx,
                            LoRAProjection::CtrlAttnDown,
                            LoRAProjection::CtrlAttnGain,
                            LoRAProjection::CtrlAttnForget,
                            t_count,
                            stream,
                        )?;
                    } else {
                        (lib.controller_blend_norm_bf16_batch)(
                            b.dest_q_f32.as_ptr() as *const f32, b.msg_f32.as_ptr() as *const f32,
                            ctrls.attn.down.as_ptr(), ctrls.attn.gain.as_ptr(), ctrls.attn.forget.as_ptr(), lw.q_norm.as_ptr(),
                            b.ctrl_pair_bf16.as_ptr() as *mut std::ffi::c_void, b.ctrl_hidden_bf16.as_ptr() as *mut std::ffi::c_void, b.x_q.as_ptr() as *mut std::ffi::c_void,
                            t_i32, h_dim, rank_i32, eps, stream,
                        );
                    }
                    (lib.attn_res_mix_raw_f32_batch)(bank0, bank1, std::ptr::null(), mq_k, b.msg_f32.as_ptr() as *mut f32, 1, t_i32, h_dim, eps, stream);
                    if self.has_any_lora_in_layer(
                        layer_idx,
                        &[
                            LoRAProjection::CtrlKDown,
                            LoRAProjection::CtrlKGain,
                            LoRAProjection::CtrlKForget,
                        ],
                    ) {
                        self.apply_controller_unfused_with_lora(
                            dest_k_ptr,
                            b.msg_f32.as_ptr() as *const f32,
                            ctrls.k.down.as_ptr(),
                            ctrls.k.gain.as_ptr(),
                            ctrls.k.forget.as_ptr(),
                            k_norm_ptr,
                            b.x_k.as_ptr() as *mut std::ffi::c_void,
                            layer_idx,
                            LoRAProjection::CtrlKDown,
                            LoRAProjection::CtrlKGain,
                            LoRAProjection::CtrlKForget,
                            t_count,
                            stream,
                        )?;
                    } else {
                        (lib.controller_blend_norm_bf16_batch)(
                            dest_k_ptr, b.msg_f32.as_ptr() as *const f32,
                            ctrls.k.down.as_ptr(), ctrls.k.gain.as_ptr(), ctrls.k.forget.as_ptr(), k_norm_ptr,
                            b.ctrl_pair_bf16.as_ptr() as *mut std::ffi::c_void, b.ctrl_hidden_bf16.as_ptr() as *mut std::ffi::c_void, b.x_k.as_ptr() as *mut std::ffi::c_void,
                            t_i32, h_dim, rank_i32, eps, stream,
                        );
                    }
                    (lib.attn_res_mix_raw_f32_batch)(bank0, bank1, std::ptr::null(), mq_v, b.msg_f32.as_ptr() as *mut f32, 1, t_i32, h_dim, eps, stream);
                    if self.has_any_lora_in_layer(
                        layer_idx,
                        &[
                            LoRAProjection::CtrlVDown,
                            LoRAProjection::CtrlVGain,
                            LoRAProjection::CtrlVForget,
                        ],
                    ) {
                        self.apply_controller_unfused_with_lora(
                            dest_v_ptr,
                            b.msg_f32.as_ptr() as *const f32,
                            ctrls.v.down.as_ptr(),
                            ctrls.v.gain.as_ptr(),
                            ctrls.v.forget.as_ptr(),
                            v_norm_ptr,
                            b.x_v.as_ptr() as *mut std::ffi::c_void,
                            layer_idx,
                            LoRAProjection::CtrlVDown,
                            LoRAProjection::CtrlVGain,
                            LoRAProjection::CtrlVForget,
                            t_count,
                            stream,
                        )?;
                    } else {
                        (lib.controller_blend_norm_bf16_batch)(
                            dest_v_ptr, b.msg_f32.as_ptr() as *const f32,
                            ctrls.v.down.as_ptr(), ctrls.v.gain.as_ptr(), ctrls.v.forget.as_ptr(), v_norm_ptr,
                            b.ctrl_pair_bf16.as_ptr() as *mut std::ffi::c_void, b.ctrl_hidden_bf16.as_ptr() as *mut std::ffi::c_void, b.x_v.as_ptr() as *mut std::ffi::c_void,
                            t_i32, h_dim, rank_i32, eps, stream,
                        );
                    }
                    xk_ptr = b.x_k.as_ptr();
                    xv_ptr = b.x_v.as_ptr();
                    used_ctrl_kv = true;
                    } // end if !used_spark_gates_qkv
                    }
                }
            }
            if !used_ctrl_kv {
                if num_blocks == 0 {
                    (lib.rmsnorm_bf16)(partial_ptr, lw.q_norm.as_ptr(), b.x_q.as_ptr() as *mut std::ffi::c_void, t_i32, h_dim, eps, stream);
                    if let (Some(kn), Some(vn)) = (&lw.k_norm, &lw.v_norm) {
                        (lib.rmsnorm_bf16)(partial_ptr, kn.as_ptr(), b.x_k.as_ptr() as *mut std::ffi::c_void, t_i32, h_dim, eps, stream);
                        (lib.rmsnorm_bf16)(partial_ptr, vn.as_ptr(), b.x_v.as_ptr() as *mut std::ffi::c_void, t_i32, h_dim, eps, stream);
                        xk_ptr = b.x_k.as_ptr();
                        xv_ptr = b.x_v.as_ptr();
                    }
                } else {
                    let q0_ptr = self.weights.attn_res_attn_queries[layer_idx - 1].as_ptr() as *const f32;
                    if let (Some(kn), Some(vn)) = (&lw.k_norm, &lw.v_norm) {
                        if let Some(f_qkv) = lib.attn_res_mix_norm_bf16_qkv_batch {
                            f_qkv(
                                b.stack.as_ptr(),
                                partial_ptr,
                                q0_ptr,
                                lw.q_norm.as_ptr(),
                                kn.as_ptr(),
                                vn.as_ptr(),
                                b.x_q.as_ptr() as *mut std::ffi::c_void,
                                b.x_k.as_ptr() as *mut std::ffi::c_void,
                                b.x_v.as_ptr() as *mut std::ffi::c_void,
                                num_blocks as i32,
                                t_i32,
                                h_dim,
                                eps,
                                stream,
                            );
                        } else {
                            (lib.attn_res_mix_norm_bf16_batch)(b.stack.as_ptr(), partial_ptr, std::ptr::null(), q0_ptr, lw.q_norm.as_ptr(), b.x_q.as_ptr() as *mut std::ffi::c_void, num_blocks as i32, t_i32, h_dim, eps, stream);
                            (lib.attn_res_mix_norm_bf16_batch)(b.stack.as_ptr(), partial_ptr, std::ptr::null(), q0_ptr.add(h_usize), kn.as_ptr(), b.x_k.as_ptr() as *mut std::ffi::c_void, num_blocks as i32, t_i32, h_dim, eps, stream);
                            (lib.attn_res_mix_norm_bf16_batch)(b.stack.as_ptr(), partial_ptr, std::ptr::null(), q0_ptr.add(h_usize * 2), vn.as_ptr(), b.x_v.as_ptr() as *mut std::ffi::c_void, num_blocks as i32, t_i32, h_dim, eps, stream);
                        }
                        xk_ptr = b.x_k.as_ptr();
                        xv_ptr = b.x_v.as_ptr();
                    } else {
                        (lib.attn_res_mix_norm_bf16_batch)(b.stack.as_ptr(), partial_ptr, std::ptr::null(), q0_ptr, lw.q_norm.as_ptr(), b.x_q.as_ptr() as *mut std::ffi::c_void, num_blocks as i32, t_i32, h_dim, eps, stream);
                    }
                }
            }

            let has_sink_lora = self.has_any_lora_in_layer(layer_idx, &[LoRAProjection::AttnSink]);
            let q_proj_bf16 = lw.wq.kind.is_bf16()
                && lw.wr.kind.is_bf16()
                && lw.gate_attn.kind.is_bf16()
                && lw.attn_sink_proj.kind.is_bf16()
                && !has_sink_lora;
            let kv_proj_bf16 = lw.wk.kind.is_bf16() && lw.wv.kind.is_bf16();
            let used_pico12_qkv = if q_proj_bf16
                && kv_proj_bf16
                && t_count >= 1
                && t_count <= 16384
                && !self.active_lora_plan.has_active_lora
            {
                if let Some(ref sf) = self.spark_fast.as_ref().filter(|s| s.has_pico12) {
                    sf.pico12_qkv_bf16(
                        layer_idx as i32,
                        xq_ptr,
                        xk_ptr,
                        xv_ptr,
                        t_i32,
                        b.q.as_ptr() as *mut std::ffi::c_void,
                        b.r.as_ptr() as *mut std::ffi::c_void,
                        b.gate.as_ptr() as *mut std::ffi::c_void,
                        b.sink_f32.as_ptr() as *mut f32,
                        b.k.as_ptr() as *mut std::ffi::c_void,
                        b.v.as_ptr() as *mut std::ffi::c_void,
                        b.k_dyn.as_ptr() as *mut std::ffi::c_void,
                        b.v_dyn.as_ptr() as *mut std::ffi::c_void,
                        stream,
                    ) == 0
                } else {
                    false
                }
            } else {
                false
            };
            if used_pico12_qkv {
                // Bit-exact sm_121a PICO12 Tensor-Core Q|R|Gate|Sink|K|V complete!
            } else if q_proj_bf16 {
                if let Some(f_qrgs) = lib.bf16_gemm_q_r_gate_sink_kv_batch {
                    let kv_shared = xk_ptr == xq_ptr && xv_ptr == xq_ptr;
                    if kv_shared && kv_proj_bf16 {
                        f_qrgs(
                            lw.wq.weight.as_ptr(),
                            lw.wr.weight.as_ptr(),
                            lw.gate_attn.weight.as_ptr(),
                            lw.attn_sink_proj.weight.as_ptr(),
                            lw.wk.weight.as_ptr(),
                            lw.wv.weight.as_ptr(),
                            xq_ptr,
                            b.q.as_ptr() as *mut std::ffi::c_void,
                            b.r.as_ptr() as *mut std::ffi::c_void,
                            b.gate.as_ptr() as *mut std::ffi::c_void,
                            b.sink_f32.as_ptr() as *mut f32,
                            b.k.as_ptr() as *mut std::ffi::c_void,
                            b.v.as_ptr() as *mut std::ffi::c_void,
                            t_i32,
                            n_heads * head_dim,
                            n_heads * d_rel,
                            n_heads * head_dim,
                            n_heads,
                            n_kv_heads * head_dim,
                            h_dim,
                            stream,
                        );
                    } else {
                        f_qrgs(
                            lw.wq.weight.as_ptr(),
                            lw.wr.weight.as_ptr(),
                            lw.gate_attn.weight.as_ptr(),
                            lw.attn_sink_proj.weight.as_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            xq_ptr,
                            b.q.as_ptr() as *mut std::ffi::c_void,
                            b.r.as_ptr() as *mut std::ffi::c_void,
                            b.gate.as_ptr() as *mut std::ffi::c_void,
                            b.sink_f32.as_ptr() as *mut f32,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            t_i32,
                            n_heads * head_dim,
                            n_heads * d_rel,
                            n_heads * head_dim,
                            n_heads,
                            0,
                            h_dim,
                            stream,
                        );
                        if kv_proj_bf16 {
                            if let Some(f_qkv) = lib.bf16_gemm_qkv_batch {
                                f_qkv(
                                    std::ptr::null(),
                                    lw.wk.weight.as_ptr(),
                                    lw.wv.weight.as_ptr(),
                                    std::ptr::null(),
                                    xk_ptr,
                                    xv_ptr,
                                    std::ptr::null_mut(),
                                    b.k.as_ptr() as *mut std::ffi::c_void,
                                    b.v.as_ptr() as *mut std::ffi::c_void,
                                    t_i32,
                                    0,
                                    n_kv_heads * head_dim,
                                    h_dim,
                                    stream,
                                );
                            } else {
                                (lib.bf16_gemm_batch)(lw.wk.weight.as_ptr(), xk_ptr, b.k.as_ptr() as *mut std::ffi::c_void, t_i32, n_kv_heads * head_dim, h_dim, stream);
                                (lib.bf16_gemm_batch)(lw.wv.weight.as_ptr(), xv_ptr, b.v.as_ptr() as *mut std::ffi::c_void, t_i32, n_kv_heads * head_dim, h_dim, stream);
                            }
                        } else {
                            lw.wk.forward(
                                lib, xk_ptr, b.k.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                                b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                                b.gemm_act_amax.as_ptr() as *mut f32,
                                t_count, GemmEpilogue::None, stream,
                            )?;
                            lw.wv.forward(
                                lib, xv_ptr, b.v.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                                b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                                b.gemm_act_amax.as_ptr() as *mut f32,
                                t_count, GemmEpilogue::None, stream,
                            )?;
                        }
                    }
                } else {
                    (lib.bf16_gemm_batch)(lw.wq.weight.as_ptr(), b.x_q.as_ptr(), b.q.as_ptr() as *mut std::ffi::c_void, t_i32, n_heads * head_dim, h_dim, stream);
                    (lib.bf16_gemm_batch)(lw.wr.weight.as_ptr(), b.x_q.as_ptr(), b.r.as_ptr() as *mut std::ffi::c_void, t_i32, n_heads * d_rel, h_dim, stream);
                    (lib.bf16_gemm_batch)(lw.gate_attn.weight.as_ptr(), b.x_q.as_ptr(), b.gate.as_ptr() as *mut std::ffi::c_void, t_i32, n_heads * head_dim, h_dim, stream);
                    (lib.bf16_gemm_batch)(lw.attn_sink_proj.weight.as_ptr(), b.x_q.as_ptr(), b.sink_bf16.as_ptr() as *mut std::ffi::c_void, t_i32, n_heads, h_dim, stream);
                    (lib.bf16_to_f32)(b.sink_bf16.as_ptr(), b.sink_f32.as_ptr() as *mut f32, t_i32 * n_heads, stream);
                    lw.wk.forward(
                        lib, xk_ptr, b.k.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                        b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                        b.gemm_act_amax.as_ptr() as *mut f32,
                        t_count, GemmEpilogue::None, stream,
                    )?;
                    lw.wv.forward(
                        lib, xv_ptr, b.v.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                        b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                        b.gemm_act_amax.as_ptr() as *mut f32,
                        t_count, GemmEpilogue::None, stream,
                    )?;
                }
            } else {
                lw.wq.forward(
                    lib, b.x_q.as_ptr(), b.q.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                    b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                    b.gemm_act_amax.as_ptr() as *mut f32,
                    t_count, GemmEpilogue::None, stream,
                )?;
                lw.wr.forward(
                    lib, b.x_q.as_ptr(), b.r.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                    b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                    b.gemm_act_amax.as_ptr() as *mut f32,
                    t_count, GemmEpilogue::None, stream,
                )?;
                lw.gate_attn.forward(
                    lib, b.x_q.as_ptr(), b.gate.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                    b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                    b.gemm_act_amax.as_ptr() as *mut f32,
                    t_count, GemmEpilogue::None, stream,
                )?;
                lw.attn_sink_proj.forward(
                    lib, b.x_q.as_ptr(), b.sink_bf16.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                    b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                    b.gemm_act_amax.as_ptr() as *mut f32,
                    t_count, GemmEpilogue::None, stream,
                )?;
                (lib.bf16_to_f32)(b.sink_bf16.as_ptr(), b.sink_f32.as_ptr() as *mut f32, t_i32 * n_heads, stream);
                lw.wk.forward(
                    lib, xk_ptr, b.k.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                    b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                    b.gemm_act_amax.as_ptr() as *mut f32,
                    t_count, GemmEpilogue::None, stream,
                )?;
                lw.wv.forward(
                    lib, xv_ptr, b.v.as_ptr() as *mut std::ffi::c_void, std::ptr::null(),
                    b.gemm_act_q.as_ptr() as *mut std::ffi::c_void, b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                    b.gemm_act_amax.as_ptr() as *mut f32,
                    t_count, GemmEpilogue::None, stream,
                )?;
            }
            if self.active_lora_plan.has_active_lora {
                let q_dim_u = (n_heads * head_dim) as usize;
                let kv_dim_u = (n_kv_heads * head_dim) as usize;
                let r_dim_u = (n_heads * d_rel) as usize;
                self.apply_linear_lora(
                    LoRAModuleKey { layer: Some(layer_idx), projection: LoRAProjection::AttnQ },
                    b.x_q.as_ptr(), b.q.as_ptr() as *mut std::ffi::c_void,
                    t_count, h_usize, q_dim_u, false, stream,
                )?;
                self.apply_linear_lora(
                    LoRAModuleKey { layer: Some(layer_idx), projection: LoRAProjection::AttnK },
                    xk_ptr, b.k.as_ptr() as *mut std::ffi::c_void,
                    t_count, h_usize, kv_dim_u, false, stream,
                )?;
                self.apply_linear_lora(
                    LoRAModuleKey { layer: Some(layer_idx), projection: LoRAProjection::AttnV },
                    xv_ptr, b.v.as_ptr() as *mut std::ffi::c_void,
                    t_count, h_usize, kv_dim_u, false, stream,
                )?;
                self.apply_linear_lora(
                    LoRAModuleKey { layer: Some(layer_idx), projection: LoRAProjection::AttnR },
                    b.x_q.as_ptr(), b.r.as_ptr() as *mut std::ffi::c_void,
                    t_count, h_usize, r_dim_u, false, stream,
                )?;
                self.apply_linear_lora(
                    LoRAModuleKey { layer: Some(layer_idx), projection: LoRAProjection::AttnGate },
                    b.x_q.as_ptr(), b.gate.as_ptr() as *mut std::ffi::c_void,
                    t_count, h_usize, q_dim_u, false, stream,
                )?;
                if has_sink_lora {
                    self.apply_linear_lora(
                        LoRAModuleKey { layer: Some(layer_idx), projection: LoRAProjection::AttnSink },
                        b.x_q.as_ptr(), b.sink_bf16.as_ptr() as *mut std::ffi::c_void,
                        t_count, h_usize, n_heads as usize, false, stream,
                    )?;
                    (lib.bf16_to_f32)(b.sink_bf16.as_ptr(), b.sink_f32.as_ptr() as *mut f32, t_i32 * n_heads, stream);
                }
            }
            if !used_pico12_qkv {
                let n_dyn = n_kv_heads * (tc.sconv_kernel_size.max(1) as i32);
                if let (Some(ref kd_w), Some(ref vd_w)) = (&lw.k_sconv_dyn, &lw.v_sconv_dyn) {
                    (lib.bf16_gemm_batch)(kd_w.as_ptr(), xk_ptr, b.k_dyn.as_ptr() as *mut std::ffi::c_void, t_i32, n_dyn, h_dim, stream);
                    (lib.bf16_gemm_batch)(vd_w.as_ptr(), xv_ptr, b.v_dyn.as_ptr() as *mut std::ffi::c_void, t_i32, n_dyn, h_dim, stream);
                }
            }
            let _ = eff_idx;
        }
        Ok(())
    }

    fn enqueue_visit_post_attn_o(
        &self,
        t_count: usize,
        layer_idx: usize,
        gate_fused: bool,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let tc = &self.weights.config.text_config;
        let t_i32 = t_count as i32;
        let h_dim = tc.hidden_size as i32;
        let n_heads = tc.num_attention_heads as i32;
        let head_dim = tc.head_dim as i32;
        let b = &self.scratch;
        let lib = &self.weights.lib;
        let lw = &self.weights.layers[layer_idx];
        let has_o_lora = self.has_any_lora_in_layer(layer_idx, &[LoRAProjection::AttnO]);
        unsafe {
            if lw.wo.kind.is_bf16() {
                let used_pico12_wo = if t_count >= 1 && t_count <= 16384 && !has_o_lora {
                    if let Some(ref sf) = self.spark_fast.as_ref().filter(|s| s.has_pico12) {
                        sf.pico12_wo_bf16(
                            layer_idx as i32,
                            b.attn_out.as_ptr(),
                            if gate_fused { std::ptr::null() } else { b.gate.as_ptr() },
                            b.proj_out.as_ptr() as *mut std::ffi::c_void,
                            t_i32,
                            stream,
                        ) == 0
                    } else {
                        false
                    }
                } else {
                    false
                };
                if used_pico12_wo {
                    // Bit-exact sm_121a PICO12 Tensor-Core gated WO complete!
                    return Ok(());
                } else if !gate_fused && lib.bf16_gemm_gated_o_batch.is_some() {
                    let f_go = lib.bf16_gemm_gated_o_batch.unwrap();
                    f_go(
                        lw.wo.weight.as_ptr(),
                        b.attn_out.as_ptr(),
                        b.gate.as_ptr(),
                        b.proj_out.as_ptr() as *mut std::ffi::c_void,
                        t_i32,
                        h_dim,
                        n_heads * head_dim,
                        stream,
                    );
                    if has_o_lora {
                        (lib.mul_sigmoid_gate_bf16)(
                            b.attn_out.as_ptr() as *mut std::ffi::c_void,
                            b.gate.as_ptr(),
                            t_i32 * n_heads * head_dim,
                            stream,
                        );
                        self.apply_linear_lora(
                            LoRAModuleKey {
                                layer: Some(layer_idx),
                                projection: LoRAProjection::AttnO,
                            },
                            b.attn_out.as_ptr(),
                            b.proj_out.as_ptr() as *mut std::ffi::c_void,
                            t_count,
                            (n_heads * head_dim) as usize,
                            tc.hidden_size,
                            false,
                            stream,
                        )?;
                    }
                    return Ok(());
                }
            }
            if !gate_fused {
                (lib.mul_sigmoid_gate_bf16)(
                    b.attn_out.as_ptr() as *mut std::ffi::c_void,
                    b.gate.as_ptr(),
                    t_i32 * n_heads * head_dim,
                    stream,
                );
            }
            lw.wo.forward(
                lib,
                b.attn_out.as_ptr(),
                b.proj_out.as_ptr() as *mut std::ffi::c_void,
                std::ptr::null(),
                b.gemm_act_q.as_ptr() as *mut std::ffi::c_void,
                b.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                b.gemm_act_amax.as_ptr() as *mut f32,
                t_count,
                GemmEpilogue::None,
                stream,
            )?;
            if has_o_lora {
                self.apply_linear_lora(
                    LoRAModuleKey {
                        layer: Some(layer_idx),
                        projection: LoRAProjection::AttnO,
                    },
                    b.attn_out.as_ptr(),
                    b.proj_out.as_ptr() as *mut std::ffi::c_void,
                    t_count,
                    (n_heads * head_dim) as usize,
                    tc.hidden_size,
                    false,
                    stream,
                )?;
            }
            Ok(())
        }
    }

    fn resolve_moe_plan(&self, t_count: usize, moe: &MoeWeights) -> MoeDispatchPlan {
        let qk = moe.quant_kind_i32();
        let sw = moe.has_swizzled_scales();
        let key_sw = if sw { qk + 16 } else { qk };
        let bucket = AutotunerCache::bucket_m(t_count);
        if let Some(plan) = self.moe_plan_cache.get(&(key_sw, bucket)) {
            return plan.clone();
        }
        let tc = &self.weights.config.text_config;
        MoeDispatchPlan::resolve(
            &self.moe_caps,
            &self.autotuner,
            t_count,
            tc.num_routed_experts,
            tc.num_experts_per_tok,
            tc.hidden_size,
            tc.intermediate_size,
            qk,
            sw,
            self.moe_m1_threshold,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_visit_post_attn_mlp(
        &self,
        t_count: usize,
        layer_idx: usize,
        pass_idx: usize,
        num_blocks: usize,
        skip_bf16_out: bool,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let tc = &self.weights.config.text_config;
        let h_usize = tc.hidden_size;
        let h_dim = h_usize as i32;
        let th_bytes = t_count * h_usize * 2;
        let t_i32 = t_count as i32;
        let n_experts_usize = tc.num_routed_experts;
        let n_experts = n_experts_usize as i32;
        let top_k_usize = tc.num_experts_per_tok;
        let top_k = top_k_usize as i32;
        let inter_usize = tc.intermediate_size;
        let inter_size = inter_usize as i32;
        let eps = tc.rms_norm_eps;
        let route_scale = tc.route_scale;
        let rank_i32 = self.weights.gate_rank as i32;
        let ar_block_size = tc.n_layers_per_attn_res_block.max(1);
        let (core_start, core_end) = match &tc.loop_config {
            Some(lc) => (lc.core_start, lc.core_end),
            None => (0, 0),
        };
        let first = layer_idx % ar_block_size == 0;
        let b = &self.scratch;
        let lib = &self.weights.lib;
        let lw = &self.weights.layers[layer_idx];
        let partial_ptr = (b.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
        let mlp_q = self.weights.attn_res_mlp_queries[layer_idx].as_ptr() as *const f32;
        let use_ctrl = pass_idx > 0 && layer_idx >= core_start && layer_idx < core_end;

        unsafe {
            if use_ctrl {
                if let (Some(ctrls), Some(cp_q)) = (&lw.controllers, &self.weights.cross_pass_queries) {
                    let core_off = layer_idx - core_start;
                    let bank0 = b.bank.as_ptr();
                    let bank1 = (b.bank.as_ptr() as usize + th_bytes) as *const std::ffi::c_void;
                    let mq_mlp = (cp_q.as_ptr() as *const f32).add((2 * core_off + 1) * h_usize);
                    let fast_pf_mix_mlp = t_count >= 17
                        && t_count <= 16384
                        && !self.active_lora_plan.has_active_lora
                        && h_usize == 2304
                        && rank_i32 == 64
                        && self.spark_fast.as_ref().is_some_and(|sf| {
                            let (last_p, add_p, n_st) = if first {
                                (b.attn_conv_out.as_ptr(), std::ptr::null(), (num_blocks + 1) as i32)
                            } else {
                                (partial_ptr, b.attn_conv_out.as_ptr(), num_blocks as i32)
                            };
                            sf.pf_gates_mlp_bf16(
                                layer_idx as i32,
                                b.stack.as_ptr(),
                                last_p,
                                add_p,
                                mlp_q,
                                n_st,
                                bank0,
                                bank1,
                                mq_mlp,
                                t_i32,
                                eps,
                                b.mlp_in.as_ptr() as *mut std::ffi::c_void,
                                stream,
                            ) == 0
                        });
                    if !fast_pf_mix_mlp {
                    if first {
                        (lib.attn_res_mix_raw_f32_batch)(b.stack.as_ptr(), b.attn_conv_out.as_ptr(), std::ptr::null(), mlp_q, b.dest_mlp_f32.as_ptr() as *mut f32, (num_blocks + 1) as i32, t_i32, h_dim, eps, stream);
                    } else {
                        (lib.attn_res_mix_raw_f32_batch)(b.stack.as_ptr(), partial_ptr, b.attn_conv_out.as_ptr(), mlp_q, b.dest_mlp_f32.as_ptr() as *mut f32, num_blocks as i32, t_i32, h_dim, eps, stream);
                    }
                    (lib.attn_res_mix_raw_f32_batch)(bank0, bank1, std::ptr::null(), mq_mlp, b.msg_f32.as_ptr() as *mut f32, 1, t_i32, h_dim, eps, stream);
                    if self.has_any_lora_in_layer(
                        layer_idx,
                        &[
                            LoRAProjection::CtrlMlpDown,
                            LoRAProjection::CtrlMlpGain,
                            LoRAProjection::CtrlMlpForget,
                        ],
                    ) {
                        self.apply_controller_unfused_with_lora(
                            b.dest_mlp_f32.as_ptr() as *const f32,
                            b.msg_f32.as_ptr() as *const f32,
                            ctrls.mlp.down.as_ptr(),
                            ctrls.mlp.gain.as_ptr(),
                            ctrls.mlp.forget.as_ptr(),
                            lw.mlp_norm.as_ptr(),
                            b.mlp_in.as_ptr() as *mut std::ffi::c_void,
                            layer_idx,
                            LoRAProjection::CtrlMlpDown,
                            LoRAProjection::CtrlMlpGain,
                            LoRAProjection::CtrlMlpForget,
                            t_count,
                            stream,
                        )?;
                    } else {
                        let max_gate_t = {
                            static FAST_PF_GATES_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                            *FAST_PF_GATES_M.get_or_init(|| {
                                if std::env::var("SPARK_PLUG_PREFILL_FAST_GATES").ok().as_deref() == Some("0") { 16 } else { 16384 }
                            })
                        };
                        let used_spark_gate_mlp = if ((t_count >= 1 && t_count <= 16) || (max_gate_t > 16 && t_count >= 128 && t_count <= max_gate_t))
                            && !self.active_lora_plan.has_active_lora
                            && h_usize == 2304
                            && rank_i32 == 64
                        {
                            self.spark_fast.as_ref().is_some_and(|sf| {
                                sf.gates_mlp_bf16(
                                    layer_idx as i32,
                                    b.dest_mlp_f32.as_ptr() as *const f32,
                                    b.msg_f32.as_ptr() as *const f32,
                                    t_i32,
                                    b.mlp_in.as_ptr() as *mut std::ffi::c_void,
                                    stream,
                                ) == 0
                            })
                        } else {
                            false
                        };
                        if !used_spark_gate_mlp {
                            (lib.controller_blend_norm_bf16_batch)(
                                b.dest_mlp_f32.as_ptr() as *const f32, b.msg_f32.as_ptr() as *const f32,
                                ctrls.mlp.down.as_ptr(), ctrls.mlp.gain.as_ptr(), ctrls.mlp.forget.as_ptr(), lw.mlp_norm.as_ptr(),
                                b.ctrl_pair_bf16.as_ptr() as *mut std::ffi::c_void, b.ctrl_hidden_bf16.as_ptr() as *mut std::ffi::c_void, b.mlp_in.as_ptr() as *mut std::ffi::c_void,
                                t_i32, h_dim, rank_i32, eps, stream,
                            );
                        }
                    }
                    }
                }
            } else if first {
                (lib.attn_res_mix_norm_bf16_batch)(b.stack.as_ptr(), b.attn_conv_out.as_ptr(), std::ptr::null(), mlp_q, lw.mlp_norm.as_ptr(), b.mlp_in.as_ptr() as *mut std::ffi::c_void, (num_blocks + 1) as i32, t_i32, h_dim, eps, stream);
            } else {
                (lib.attn_res_mix_norm_bf16_batch)(b.stack.as_ptr(), partial_ptr, b.attn_conv_out.as_ptr(), mlp_q, lw.mlp_norm.as_ptr(), b.mlp_in.as_ptr() as *mut std::ffi::c_void, num_blocks as i32, t_i32, h_dim, eps, stream);
            }

            let used_spark_router = if t_count >= 1
                && t_count <= 16
                && !self.active_lora_plan.has_active_lora
                && h_usize == 2304
                && n_experts_usize == 128
                && top_k_usize == 8
                && (route_scale - 8.0).abs() < 1e-4
            {
                if let Some(ref sf) = self.spark_fast.as_ref().filter(|s| s.has_fast_moe) {
                    sf.router_bf16(
                        b.mlp_in.as_ptr(),
                        t_i32,
                        lw.router_w.as_ptr(),
                        lw.router_bias.as_ptr() as *const f32,
                        b.topk_ids.as_ptr() as *mut i32,
                        b.topk_weights.as_ptr() as *mut f32,
                        stream,
                    ) == 0
                } else {
                    false
                }
            } else {
                false
            };
            if used_spark_router {
                // Fused sm_121a router GEMV + sigmoid + bias + top-8 + renorm complete!
            } else if self.has_any_lora_in_layer(layer_idx, &[LoRAProjection::MoeGate]) {
                let need_router_bytes = t_count * n_experts_usize * 2;
                if b.router_logits_buf.bytes < need_router_bytes {
                    return Err(format!(
                        "router_logits_buf ({} B) smaller than needed ({} B)",
                        b.router_logits_buf.bytes, need_router_bytes
                    ));
                }
                (lib.bf16_gemm_batch)(
                    lw.router_w.as_ptr(),
                    b.mlp_in.as_ptr(),
                    b.router_logits_buf.as_ptr() as *mut std::ffi::c_void,
                    t_i32,
                    n_experts,
                    h_dim,
                    stream,
                );
                self.apply_linear_lora(
                    LoRAModuleKey {
                        layer: Some(layer_idx),
                        projection: LoRAProjection::MoeGate,
                    },
                    b.mlp_in.as_ptr(),
                    b.router_logits_buf.as_ptr() as *mut std::ffi::c_void,
                    t_count,
                    h_usize,
                    n_experts_usize,
                    false,
                    stream,
                )?;
                lib.topk_sigmoid_batch_bf16(
                    b.router_logits_buf.as_ptr(),
                    lw.router_bias.as_ptr() as *const f32,
                    b.topk_ids.as_ptr() as *mut i32,
                    b.topk_weights.as_ptr() as *mut f32,
                    t_count,
                    n_experts_usize,
                    top_k_usize,
                    route_scale,
                    false,
                    stream,
                )?;
            } else if self.moe_caps.has_parallel_router {
                lib.topk_router_parallel_bf16(
                    lw.router_w.as_ptr(),
                    lw.router_bias.as_ptr() as *const f32,
                    b.mlp_in.as_ptr(),
                    b.router_logits_buf.as_ptr() as *mut f32,
                    b.topk_ids.as_ptr() as *mut i32,
                    b.topk_weights.as_ptr() as *mut f32,
                    t_count,
                    n_experts_usize,
                    h_usize,
                    top_k_usize,
                    RouterNormKind::Sigmoid as i32,
                    true,
                    route_scale,
                    stream,
                )?;
            } else {
                (lib.topk_router_bias_batch_bf16)(
                    lw.router_w.as_ptr(),
                    lw.router_bias.as_ptr() as *const f32,
                    b.mlp_in.as_ptr(),
                    b.topk_ids.as_ptr() as *mut i32,
                    b.topk_weights.as_ptr() as *mut f32,
                    t_i32,
                    n_experts,
                    h_dim,
                    top_k,
                    route_scale,
                    stream,
                );
            }

            let plan = self.resolve_moe_plan(t_count, &lw.moe);
            let router_cfg = RouterConfig {
                num_experts: n_experts_usize,
                top_k: top_k_usize,
                norm_kind: RouterNormKind::Sigmoid,
                renormalize: true,
                route_scale,
                act_mode: 1,
                w13_layout: 2,
                gate_cap: 4.0,
                up_cap: 25.0,
            };

            let (
                w13_ptr,
                w13_sc_ptr,
                w13_amax_ptr,
                w13_denom,
                w2_ptr,
                w2_sc_ptr,
                w2_amax_ptr,
                w2_denom,
                quant_kind,
            ) = match &lw.moe {
                MoeWeights::Nvfp4 {
                    w13,
                    w13_scale,
                    w13_scale_swizzled,
                    w13_amax,
                    w13_denom,
                    w2,
                    w2_scale,
                    w2_scale_swizzled,
                    w2_amax,
                    w2_denom,
                } => {
                    let s13 = if plan.use_swizzled_scales {
                        w13_scale_swizzled.as_ref().unwrap_or(w13_scale)
                    } else {
                        w13_scale
                    };
                    let s2 = if plan.use_swizzled_scales {
                        w2_scale_swizzled.as_ref().unwrap_or(w2_scale)
                    } else {
                        w2_scale
                    };
                    (
                        w13.as_ptr(),
                        s13.as_ptr(),
                        w13_amax.as_ptr() as *const f32,
                        *w13_denom,
                        w2.as_ptr(),
                        s2.as_ptr(),
                        w2_amax.as_ptr() as *const f32,
                        *w2_denom,
                        MOE_QUANT_KIND_NVFP4,
                    )
                }
                MoeWeights::Mxfp8 {
                    w13,
                    w13_scale,
                    w13_scale_swizzled,
                    w2,
                    w2_scale,
                    w2_scale_swizzled,
                } => {
                    let s13 = if plan.use_swizzled_scales {
                        w13_scale_swizzled.as_ref().unwrap_or(w13_scale)
                    } else {
                        w13_scale
                    };
                    let s2 = if plan.use_swizzled_scales {
                        w2_scale_swizzled.as_ref().unwrap_or(w2_scale)
                    } else {
                        w2_scale
                    };
                    (
                        w13.as_ptr(),
                        s13.as_ptr(),
                        std::ptr::null(),
                        1.0,
                        w2.as_ptr(),
                        s2.as_ptr(),
                        std::ptr::null(),
                        1.0,
                        MOE_QUANT_KIND_MXFP8,
                    )
                }
                MoeWeights::Fp8 {
                    w13,
                    w13_scale,
                    w2,
                    w2_scale,
                    granularity,
                } => {
                    let qk = match granularity {
                        ScaleGranularity::Block2D(_) => MOE_QUANT_KIND_FP8_BLOCK128,
                        _ => MOE_QUANT_KIND_FP8_SCALED_MM,
                    };
                    (
                        w13.as_ptr(),
                        w13_scale.as_ptr(),
                        std::ptr::null(),
                        1.0,
                        w2.as_ptr(),
                        w2_scale.as_ptr(),
                        std::ptr::null(),
                        1.0,
                        qk,
                    )
                }
                MoeWeights::Bf16 { w13, w2 } => (
                    w13.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    1.0,
                    w2.as_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    1.0,
                    MOE_QUANT_KIND_BF16,
                ),
            };

            let has_w13_lora =
                self.has_any_lora_in_layer(layer_idx, &[LoRAProjection::MoeExpertsW13]);
            let has_w2_lora =
                self.has_any_lora_in_layer(layer_idx, &[LoRAProjection::MoeExpertsW2]);
            if t_count >= 1
                && t_count <= 16
                && !has_w13_lora
                && !has_w2_lora
                && inter_usize == 1152
                && h_usize == 2304
                && top_k_usize == 8
            {
                if let Some(ref sf) = self.spark_fast.as_ref().filter(|s| s.has_fast_moe) {
                    let rc_fast = match &lw.moe {
                        MoeWeights::Nvfp4 { w13, w13_scale, w2, w2_scale, .. } => sf.moe_nvfp4_bf16(
                            b.mlp_in.as_ptr(),
                            t_i32,
                            b.topk_ids.as_ptr() as *const i32,
                            b.topk_weights.as_ptr() as *const f32,
                            w13.as_ptr(),
                            w13_scale.as_ptr(),
                            sf.w13_factors[layer_idx],
                            w2.as_ptr(),
                            w2_scale.as_ptr(),
                            sf.w2_factors[layer_idx],
                            b.moe_inter.as_ptr() as *mut std::ffi::c_void,
                            b.moe_out.as_ptr() as *mut std::ffi::c_void,
                            inter_size,
                            stream,
                        ),
                        MoeWeights::Mxfp8 { w13, w13_scale, w2, w2_scale, .. } => sf.moe_mxfp8_bf16(
                            b.mlp_in.as_ptr(),
                            t_i32,
                            b.topk_ids.as_ptr() as *const i32,
                            b.topk_weights.as_ptr() as *const f32,
                            w13.as_ptr(),
                            w13_scale.as_ptr(),
                            w2.as_ptr(),
                            w2_scale.as_ptr(),
                            b.moe_inter.as_ptr() as *mut std::ffi::c_void,
                            b.moe_out.as_ptr() as *mut std::ffi::c_void,
                            inter_size,
                            stream,
                        ),
                        _ => -1,
                    };
                    if rc_fast == 0 {
                        return Ok(());
                    }
                }
            }
            if t_count >= 17
                && t_count <= 16384
                && !has_w13_lora
                && !has_w2_lora
                && inter_usize == 1152
                && h_usize == 2304
                && top_k_usize == 8
            {
                if let Some(ref sf) = self.spark_fast.as_ref().filter(|s| s.has_fast_moe) {
                    let rc_bmoe = match &lw.moe {
                        MoeWeights::Nvfp4 { w13, w13_scale, w2, w2_scale, .. } => sf.moe_batch_bf16(
                            b.mlp_in.as_ptr(),
                            t_i32,
                            b.topk_ids.as_ptr() as *const i32,
                            b.topk_weights.as_ptr() as *const f32,
                            0,
                            w13.as_ptr(),
                            w13_scale.as_ptr(),
                            sf.w13_factors[layer_idx],
                            w2.as_ptr(),
                            w2_scale.as_ptr(),
                            sf.w2_factors[layer_idx],
                            if skip_bf16_out && t_count > 512 { std::ptr::null_mut() } else { b.moe_out.as_ptr() as *mut std::ffi::c_void },
                            inter_size,
                            stream,
                        ),
                        MoeWeights::Mxfp8 { w13, w13_scale, w2, w2_scale, .. } => sf.moe_batch_bf16(
                            b.mlp_in.as_ptr(),
                            t_i32,
                            b.topk_ids.as_ptr() as *const i32,
                            b.topk_weights.as_ptr() as *const f32,
                            1,
                            w13.as_ptr(),
                            w13_scale.as_ptr(),
                            std::ptr::null(),
                            w2.as_ptr(),
                            w2_scale.as_ptr(),
                            std::ptr::null(),
                            if skip_bf16_out && t_count > 512 { std::ptr::null_mut() } else { b.moe_out.as_ptr() as *mut std::ffi::c_void },
                            inter_size,
                            stream,
                        ),
                        _ => -1,
                    };
                    if rc_bmoe == 0 {
                        return Ok(());
                    }
                }
            }

            let mut moe_fallback_plan = None;

            match plan.algo {
                MoeAlgo::LowLatencyGemv if lib.moe_low_latency_gemv.is_some() => {
                    let params = build_moe_grouped_params(
                        t_count,
                        n_experts_usize,
                        top_k_usize,
                        h_usize,
                        inter_usize,
                        t_count * top_k_usize,
                        plan.block_m,
                        quant_kind,
                        plan.use_swizzled_scales,
                        &router_cfg,
                        w13_denom,
                        w2_denom,
                    );
                    lib.moe_low_latency_gemv(
                        w13_ptr,
                        w13_sc_ptr,
                        w13_amax_ptr,
                        w2_ptr,
                        w2_sc_ptr,
                        w2_amax_ptr,
                        b.mlp_in.as_ptr(),
                        b.topk_ids.as_ptr() as *const i32,
                        b.topk_weights.as_ptr() as *const f32,
                        b.moe_inter.as_ptr() as *mut std::ffi::c_void,
                        b.moe_out.as_ptr() as *mut std::ffi::c_void,
                        &params,
                        stream,
                    )?;
                    moe_fallback_plan = Some(params);
                }
                MoeAlgo::GroupedGemmTensorCore
                    if lib.moe_align_block_size.is_some()
                        && lib.moe_permute_bf16.is_some()
                        && lib.moe_grouped_w13_act.is_some()
                        && lib.moe_grouped_w2.is_some()
                        && lib.moe_unpermute_bf16.is_some() =>
                {
                    let max_padded = max_padded_tokens(t_count, top_k_usize, n_experts_usize, plan.block_m)
                        .min(b.moe_max_padded);
                    let params = build_moe_grouped_params(
                        t_count,
                        n_experts_usize,
                        top_k_usize,
                        h_usize,
                        inter_usize,
                        max_padded,
                        plan.block_m,
                        quant_kind,
                        plan.use_swizzled_scales,
                        &router_cfg,
                        w13_denom,
                        w2_denom,
                    );
                    lib.moe_align_block_size(
                        b.topk_ids.as_ptr() as *const i32,
                        t_count,
                        top_k_usize,
                        n_experts_usize,
                        plan.block_m,
                        b.moe_sorted_token_ids.as_ptr() as *mut i32,
                        b.moe_inv_perm.as_ptr() as *mut i32,
                        b.moe_expert_ids.as_ptr() as *mut i32,
                        b.moe_num_tokens_post_pad.as_ptr() as *mut i32,
                        b.moe_align_workspace.as_ptr() as *mut i32,
                        stream,
                    )?;
                    let use_pre_quant_nvfp4 = plan.use_dynamic_act_quant
                        && quant_kind == MOE_QUANT_KIND_NVFP4
                        && lib.scaled_fp4_quant.is_some()
                        && lib.moe_permute_quant.is_some()
                        && h_usize % 16 == 0
                        && max_padded >= t_count;

                    let (a_perm_q, a_perm_sc, a_perm_gsc) = if use_pre_quant_nvfp4 {
                        // Quantize T unpermuted rows FIRST (8.5x fewer rows than max_padded!) into b.moe_perm_act_bf16 scratch,
                        // then permute compact 4-bit FP4 + scales (4x less DRAM traffic than BF16 moe_permute!)
                        let base = b.moe_perm_act_bf16.as_ptr() as usize;
                        let q_bytes = t_count * (h_usize / 2);
                        let sc_off = (q_bytes + 255) & !255;
                        let sc_bytes = t_count * (h_usize / 16);
                        let gsc_off = (sc_off + sc_bytes + 255) & !255;
                        let x_q_ptr = base as *mut u8;
                        let x_sc_ptr = (base + sc_off) as *mut std::ffi::c_void;
                        let x_gsc_ptr = (base + gsc_off) as *mut f32;
                        lib.scaled_fp4_quant(
                            b.mlp_in.as_ptr(),
                            x_q_ptr,
                            x_sc_ptr,
                            x_gsc_ptr,
                            0.0,
                            t_count,
                            h_usize,
                            0,
                            stream,
                        )?;
                        lib.moe_permute_quant(
                            x_q_ptr as *const std::ffi::c_void,
                            x_sc_ptr as *const std::ffi::c_void,
                            x_gsc_ptr as *const f32,
                            b.moe_sorted_token_ids.as_ptr() as *const i32,
                            b.moe_num_tokens_post_pad.as_ptr() as *const i32,
                            b.moe_perm_act_q.as_ptr() as *mut std::ffi::c_void,
                            b.moe_perm_act_scale.as_ptr() as *mut std::ffi::c_void,
                            b.moe_inter_amax.as_ptr() as *mut f32,
                            max_padded,
                            top_k_usize,
                            h_usize / 2,
                            h_usize / 16,
                            1,
                            stream,
                        )?;
                        (
                            b.moe_perm_act_q.as_ptr(),
                            b.moe_perm_act_scale.as_ptr(),
                            b.moe_inter_amax.as_ptr() as *const f32,
                        )
                    } else {
                        lib.moe_permute_bf16(
                            b.mlp_in.as_ptr(),
                            b.moe_sorted_token_ids.as_ptr() as *const i32,
                            b.moe_num_tokens_post_pad.as_ptr() as *const i32,
                            b.moe_perm_act_bf16.as_ptr() as *mut std::ffi::c_void,
                            max_padded,
                            top_k_usize,
                            h_usize,
                            stream,
                        )?;
                        if plan.use_dynamic_act_quant {
                            match quant_kind {
                                MOE_QUANT_KIND_FP8_SCALED_MM if lib.scaled_fp8_quant.is_some() => {
                                    lib.scaled_fp8_quant(
                                        b.moe_perm_act_bf16.as_ptr(),
                                        b.moe_perm_act_q.as_ptr() as *mut std::ffi::c_void,
                                        b.moe_perm_act_scale.as_ptr() as *mut f32,
                                        std::ptr::null(),
                                        max_padded,
                                        h_usize,
                                        1,
                                        stream,
                                    )?;
                                    (b.moe_perm_act_q.as_ptr(), b.moe_perm_act_scale.as_ptr(), std::ptr::null())
                                }
                                MOE_QUANT_KIND_FP8_BLOCK128 if lib.scaled_fp8_quant.is_some() => {
                                    lib.scaled_fp8_quant(
                                        b.moe_perm_act_bf16.as_ptr(),
                                        b.moe_perm_act_q.as_ptr() as *mut std::ffi::c_void,
                                        b.moe_perm_act_scale.as_ptr() as *mut f32,
                                        std::ptr::null(),
                                        max_padded,
                                        h_usize,
                                        2,
                                        stream,
                                    )?;
                                    (b.moe_perm_act_q.as_ptr(), b.moe_perm_act_scale.as_ptr(), std::ptr::null())
                                }
                                MOE_QUANT_KIND_NVFP4 if lib.scaled_fp4_quant.is_some() && h_usize % 16 == 0 => {
                                    lib.scaled_fp4_quant(
                                        b.moe_perm_act_bf16.as_ptr(),
                                        b.moe_perm_act_q.as_ptr() as *mut u8,
                                        b.moe_perm_act_scale.as_ptr() as *mut std::ffi::c_void,
                                        b.moe_inter_amax.as_ptr() as *mut f32,
                                        0.0,
                                        max_padded,
                                        h_usize,
                                        0,
                                        stream,
                                    )?;
                                    (
                                        b.moe_perm_act_q.as_ptr(),
                                        b.moe_perm_act_scale.as_ptr(),
                                        b.moe_inter_amax.as_ptr() as *const f32,
                                    )
                                }
                                _ => (std::ptr::null(), std::ptr::null(), std::ptr::null()),
                            }
                        } else {
                            (std::ptr::null(), std::ptr::null(), std::ptr::null())
                        }
                    };

                    lib.moe_grouped_w13_act(
                        w13_ptr,
                        w13_sc_ptr,
                        w13_amax_ptr,
                        a_perm_q,
                        a_perm_sc,
                        a_perm_gsc,
                        b.moe_perm_act_bf16.as_ptr(),
                        b.moe_sorted_token_ids.as_ptr() as *const i32,
                        b.moe_expert_ids.as_ptr() as *const i32,
                        b.moe_num_tokens_post_pad.as_ptr() as *const i32,
                        b.moe_inter.as_ptr() as *mut std::ffi::c_void,
                        &params,
                        stream,
                    )?;

                    let (i_perm_q, i_perm_sc, i_perm_gsc) = if plan.use_dynamic_act_quant {
                        match quant_kind {
                            MOE_QUANT_KIND_FP8_SCALED_MM if lib.scaled_fp8_quant.is_some() => {
                                lib.scaled_fp8_quant(
                                    b.moe_inter.as_ptr(),
                                    b.moe_inter_q.as_ptr() as *mut std::ffi::c_void,
                                    b.moe_inter_scale.as_ptr() as *mut f32,
                                    std::ptr::null(),
                                    max_padded,
                                    inter_usize,
                                    1,
                                    stream,
                                )?;
                                (b.moe_inter_q.as_ptr(), b.moe_inter_scale.as_ptr(), std::ptr::null())
                            }
                            MOE_QUANT_KIND_FP8_BLOCK128 if lib.scaled_fp8_quant.is_some() => {
                                lib.scaled_fp8_quant(
                                    b.moe_inter.as_ptr(),
                                    b.moe_inter_q.as_ptr() as *mut std::ffi::c_void,
                                    b.moe_inter_scale.as_ptr() as *mut f32,
                                    std::ptr::null(),
                                    max_padded,
                                    inter_usize,
                                    2,
                                    stream,
                                )?;
                                (b.moe_inter_q.as_ptr(), b.moe_inter_scale.as_ptr(), std::ptr::null())
                            }
                            MOE_QUANT_KIND_NVFP4 if lib.scaled_fp4_quant.is_some() && inter_usize % 16 == 0 => {
                                lib.scaled_fp4_quant(
                                    b.moe_inter.as_ptr(),
                                    b.moe_inter_q.as_ptr() as *mut u8,
                                    b.moe_inter_scale.as_ptr() as *mut std::ffi::c_void,
                                    b.moe_inter_amax.as_ptr() as *mut f32,
                                    0.0,
                                    max_padded,
                                    inter_usize,
                                    0,
                                    stream,
                                )?;
                                (
                                    b.moe_inter_q.as_ptr(),
                                    b.moe_inter_scale.as_ptr(),
                                    b.moe_inter_amax.as_ptr() as *const f32,
                                )
                            }
                            _ => (std::ptr::null(), std::ptr::null(), std::ptr::null()),
                        }
                    } else {
                        (std::ptr::null(), std::ptr::null(), std::ptr::null())
                    };

                    lib.moe_grouped_w2(
                        w2_ptr,
                        w2_sc_ptr,
                        w2_amax_ptr,
                        i_perm_q,
                        i_perm_sc,
                        i_perm_gsc,
                        b.moe_inter.as_ptr(),
                        b.moe_sorted_token_ids.as_ptr() as *const i32,
                        b.moe_expert_ids.as_ptr() as *const i32,
                        b.moe_num_tokens_post_pad.as_ptr() as *const i32,
                        b.moe_perm_y_bf16.as_ptr() as *mut std::ffi::c_void,
                        &params,
                        stream,
                    )?;
                    lib.moe_unpermute_bf16(
                        b.moe_perm_y_bf16.as_ptr(),
                        b.moe_inv_perm.as_ptr() as *const i32,
                        b.topk_weights.as_ptr() as *const f32,
                        b.moe_out.as_ptr() as *mut std::ffi::c_void,
                        t_count,
                        top_k_usize,
                        h_usize,
                        stream,
                    )?;
                }
                _ => match &lw.moe {
                    MoeWeights::Nvfp4 {
                        w13,
                        w13_scale,
                        w13_amax,
                        w13_denom,
                        w2,
                        w2_scale,
                        w2_amax,
                        w2_denom,
                        ..
                    } => {
                        (lib.nvfp4_topk_moe_w13_swiglu_batch_bf16)(
                            w13.as_ptr() as *const u8,
                            w13_scale.as_ptr(),
                            w13_amax.as_ptr() as *const f32,
                            *w13_denom,
                            b.mlp_in.as_ptr(),
                            b.topk_ids.as_ptr() as *const i32,
                            b.moe_inter.as_ptr() as *mut std::ffi::c_void,
                            t_i32,
                            inter_size,
                            h_dim,
                            top_k,
                            stream,
                        );
                        (lib.nvfp4_topk_moe_w2_accum_batch_bf16)(
                            w2.as_ptr() as *const u8,
                            w2_scale.as_ptr(),
                            w2_amax.as_ptr() as *const f32,
                            *w2_denom,
                            b.moe_inter.as_ptr(),
                            b.topk_ids.as_ptr() as *const i32,
                            b.topk_weights.as_ptr() as *const f32,
                            b.moe_out.as_ptr() as *mut std::ffi::c_void,
                            t_i32,
                            h_dim,
                            inter_size,
                            top_k,
                            stream,
                        );
                    }
                    MoeWeights::Mxfp8 {
                        w13,
                        w13_scale,
                        w2,
                        w2_scale,
                        ..
                    } => {
                        (lib.fp8_topk_moe_w13_swiglu_batch_bf16)(
                            w13.as_ptr(),
                            w13_scale.as_ptr() as *const u8,
                            b.mlp_in.as_ptr(),
                            b.topk_ids.as_ptr() as *const i32,
                            b.moe_inter.as_ptr() as *mut std::ffi::c_void,
                            t_i32,
                            inter_size,
                            h_dim,
                            top_k,
                            stream,
                        );
                        (lib.fp8_topk_moe_w2_accum_batch_bf16)(
                            w2.as_ptr(),
                            w2_scale.as_ptr() as *const u8,
                            b.moe_inter.as_ptr(),
                            b.topk_ids.as_ptr() as *const i32,
                            b.topk_weights.as_ptr() as *const f32,
                            b.moe_out.as_ptr() as *mut std::ffi::c_void,
                            t_i32,
                            h_dim,
                            inter_size,
                            top_k,
                            stream,
                        );
                    }
                    MoeWeights::Fp8 { .. } => {
                        return Err(
                            "FP8 scaled_mm/blockwise MoE requires grouped or low-latency MoE kernel (cannot use UE8M0 legacy per-token kernel)"
                                .into(),
                        );
                    }
                    MoeWeights::Bf16 { .. } => {
                        return Err("BF16 MoE requires grouped or low-latency MoE kernel".into());
                    }
                },
            }

            if has_w13_lora || has_w2_lora {
                let need_out_bytes = t_count * h_usize * 2;
                if b.d_ctrl_gain_bf16.bytes < need_out_bytes {
                    return Err(format!(
                        "d_ctrl_gain_bf16 ({} B) smaller than MoE LoRA scratch ({} B)",
                        b.d_ctrl_gain_bf16.bytes, need_out_bytes
                    ));
                }
                let lora_out_ptr = b.d_ctrl_gain_bf16.as_ptr() as *mut std::ffi::c_void;
                let params = moe_fallback_plan.unwrap_or_else(|| {
                    build_moe_grouped_params(
                        t_count,
                        n_experts_usize,
                        top_k_usize,
                        h_usize,
                        inter_usize,
                        t_count * top_k_usize,
                        plan.block_m,
                        quant_kind,
                        plan.use_swizzled_scales,
                        &router_cfg,
                        w13_denom,
                        w2_denom,
                    )
                });
                lib.moe_w13_raw_bf16(
                    w13_ptr,
                    w13_sc_ptr,
                    w13_amax_ptr,
                    b.mlp_in.as_ptr(),
                    b.topk_ids.as_ptr() as *const i32,
                    b.d_moe_inter_raw_bf16.as_ptr() as *mut std::ffi::c_void,
                    &params,
                    stream,
                )?;
                if has_w13_lora {
                    self.apply_moe_lora_w13(
                        layer_idx,
                        t_count,
                        top_k_usize,
                        h_usize,
                        inter_usize,
                        stream,
                    )?;
                }
                lib.moe_act_bf16(
                    b.d_moe_inter_raw_bf16.as_ptr(),
                    b.moe_inter.as_ptr() as *mut std::ffi::c_void,
                    &params,
                    stream,
                )?;
                let has_w2_dora = has_w2_lora && self.has_moe_w2_dora(layer_idx);
                if has_w2_dora {
                    lib.moe_w2_accum_bf16(
                        w2_ptr,
                        w2_sc_ptr,
                        w2_amax_ptr,
                        b.moe_inter.as_ptr(),
                        b.topk_ids.as_ptr() as *const i32,
                        std::ptr::null(),
                        b.d_moe_w2_unreduced_bf16.as_ptr() as *mut std::ffi::c_void,
                        &params,
                        stream,
                    )?;
                    self.apply_moe_lora_w2(
                        layer_idx,
                        t_count,
                        top_k_usize,
                        inter_usize,
                        h_usize,
                        true,
                        None,
                        stream,
                    )?;
                    lib.moe_weighted_reduce_bf16(
                        b.d_moe_w2_unreduced_bf16.as_ptr(),
                        b.topk_weights.as_ptr() as *const f32,
                        lora_out_ptr,
                        t_count as i32,
                        top_k_usize as i32,
                        h_usize as i32,
                        stream,
                    )?;
                } else {
                    lib.moe_w2_accum_bf16(
                        w2_ptr,
                        w2_sc_ptr,
                        w2_amax_ptr,
                        b.moe_inter.as_ptr(),
                        b.topk_ids.as_ptr() as *const i32,
                        b.topk_weights.as_ptr() as *const f32,
                        lora_out_ptr,
                        &params,
                        stream,
                    )?;
                    if has_w2_lora {
                        self.apply_moe_lora_w2(
                            layer_idx,
                            t_count,
                            top_k_usize,
                            inter_usize,
                            h_usize,
                            false,
                            Some(lora_out_ptr),
                            stream,
                        )?;
                    }
                }
                let w13_tbl = self.lora_gpu_pool.table_for(&LoRAModuleKey {
                    layer: Some(layer_idx),
                    projection: LoRAProjection::MoeExpertsW13,
                });
                let w2_tbl = self.lora_gpu_pool.table_for(&LoRAModuleKey {
                    layer: Some(layer_idx),
                    projection: LoRAProjection::MoeExpertsW2,
                });
                for (seg_idx, &slot) in self.active_lora_plan.seg_lora_slots.iter().enumerate() {
                    if slot < 0 || seg_idx + 1 >= self.active_lora_plan.seg_indptr.len() {
                        continue;
                    }
                    let slot_u = slot as usize;
                    let slot_nz = w13_tbl
                        .and_then(|t| t.slot_has_nonzero.get(slot_u).copied())
                        .unwrap_or(false)
                        || w2_tbl
                            .and_then(|t| t.slot_has_nonzero.get(slot_u).copied())
                            .unwrap_or(false);
                    if !slot_nz {
                        continue;
                    }
                    let s0 = self.active_lora_plan.seg_indptr[seg_idx].max(0) as usize;
                    let s1 = self.active_lora_plan.seg_indptr[seg_idx + 1].max(0) as usize;
                    if s1 > s0 && s1 <= t_count {
                        let byte_off = s0 * h_usize * 2;
                        let copy_bytes = (s1 - s0) * h_usize * 2;
                        (lib.cuda_d2d)(
                            (b.moe_out.as_ptr() as usize + byte_off) as *mut std::ffi::c_void,
                            (lora_out_ptr as usize + byte_off) as *const std::ffi::c_void,
                            copy_bytes,
                            stream,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn set_batched_fp8_mode(&self, batched: bool) {
        self.batched_fp8_active
            .store(batched, std::sync::atomic::Ordering::Relaxed);
        if let Some(ref sf) = self.spark_fast {
            unsafe { sf.set_batched_fp8_mode(batched); }
        }
    }

    fn enqueue_multi_decode_logits_body(
        &self,
        b_pad: usize,
        run_loopcd: bool,
    ) -> Result<(), String> {
        struct BatchedFp8Scope {
            flag: *const std::sync::atomic::AtomicBool,
            f: Option<unsafe extern "C" fn(i32)>,
        }
        impl Drop for BatchedFp8Scope {
            fn drop(&mut self) {
                unsafe {
                    (*self.flag).store(false, std::sync::atomic::Ordering::Relaxed);
                    if let Some(f) = self.f {
                        f(0);
                    }
                }
            }
        }
        self.set_batched_fp8_mode(b_pad >= 2);
        let _bfp8_guard = BatchedFp8Scope {
            flag: &self.batched_fp8_active as *const _,
            f: self.spark_fast.as_ref().and_then(|sf| sf.set_batched_fp8_mode_fn()),
        };
        let tc = &self.weights.config.text_config;
        let h_usize = tc.hidden_size;
        let h_dim = h_usize as i32;
        let th_bytes = b_pad * h_usize * 2;
        let b_i32 = b_pad as i32;
        let unpadded_vocab = self.weights.unpadded_vocab_size as i32;
        let n_heads = tc.num_attention_heads as i32;
        let n_kv_heads = tc.num_key_value_heads as i32;
        let head_dim = tc.head_dim as i32;
        let d_rel = tc.d_rel as i32;
        let rel_extent = tc.rel_extent as i32;
        let k_conv = tc.sconv_kernel_size.max(1) as i32;
        let eps = tc.rms_norm_eps;
        let qk_clip = tc.qk_l2_clip_threshold;
        let rel_clip = tc.rel_l2_clip_threshold;
        let ar_block_size = tc.n_layers_per_attn_res_block.max(1);
        let core_start = tc.loop_config.as_ref().map(|lc| lc.core_start).unwrap_or(0);
        let core_end = tc.loop_config.as_ref().map(|lc| lc.core_end).unwrap_or(0);
        let core_len = core_end.saturating_sub(core_start);
        let coda_eff_start = core_start + self.weights.num_passes * core_len;
        let coda_len = self.weights.layers.len().saturating_sub(core_end);
        let stream = self.stream;

        self.enqueue_token_embed(b_pad, stream)?;
        let visits = self.weights.build_visits(self.weights.num_passes, run_loopcd);
        let mut num_blocks = 0usize;
        let mut prelude_blocks = 0usize;

        for &(layer_idx, pass_idx, eff_idx, is_p1_coda) in &visits {
            let first = layer_idx % ar_block_size == 0;
            let looped = pass_idx > 0 && core_end > core_start && !is_p1_coda;
            if is_p1_coda && layer_idx == core_end {
                unsafe {
                    let b0_src = (self.scratch.stack.as_ptr() as usize + (prelude_blocks + 1) * th_bytes) as *const std::ffi::c_void;
                    let b1_src = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
                    let b0_dst = self.scratch.bank.as_ptr() as *mut std::ffi::c_void;
                    let b1_dst = (self.scratch.bank.as_ptr() as usize + th_bytes) as *mut std::ffi::c_void;
                    (self.weights.lib.cuda_d2d)(b0_dst, b0_src, th_bytes, stream);
                    (self.weights.lib.cuda_d2d)(b1_dst, b1_src, th_bytes, stream);
                    for c in 0..coda_len {
                        let ce = coda_eff_start + c;
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.loopcd_multi_k_conv[c].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.multi_k_conv[ce].as_ptr(),
                            self.scratch.multi_k_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.loopcd_multi_v_conv[c].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.multi_v_conv[ce].as_ptr(),
                            self.scratch.multi_v_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.loopcd_multi_attn_conv[c].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.multi_attn_conv[ce].as_ptr(),
                            self.scratch.multi_attn_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.loopcd_multi_mlp_conv[c].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.multi_mlp_conv[ce].as_ptr(),
                            self.scratch.multi_mlp_conv[ce].bytes,
                            stream,
                        );
                    }
                }
            }

            if core_end > core_start && layer_idx == core_start && !is_p1_coda {
                unsafe {
                    if !looped {
                        prelude_blocks = num_blocks;
                        let src = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(self.scratch.prelude_partial.as_ptr() as *mut std::ffi::c_void, src, th_bytes, stream);
                    } else if !(run_loopcd && pass_idx == 1) {
                        let b0_src = (self.scratch.stack.as_ptr() as usize + (prelude_blocks + 1) * th_bytes) as *const std::ffi::c_void;
                        let b1_src = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
                        let b0_dst = self.scratch.bank.as_ptr() as *mut std::ffi::c_void;
                        let b1_dst = (self.scratch.bank.as_ptr() as usize + th_bytes) as *mut std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(b0_dst, b0_src, th_bytes, stream);
                        (self.weights.lib.cuda_d2d)(b1_dst, b1_src, th_bytes, stream);
                        num_blocks = prelude_blocks;
                        let dst = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *mut std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(dst, self.scratch.prelude_partial.as_ptr(), th_bytes, stream);
                    }
                }
            }

            self.enqueue_visit_pre_attn(b_pad, layer_idx, pass_idx, eff_idx, is_p1_coda, num_blocks, prelude_blocks, stream)?;

            let lw = &self.weights.layers[layer_idx];
            unsafe {
                if lw.k_sconv_dyn.is_some() && self.spark_fast.is_some() {
                    let sf = self.spark_fast.as_ref().unwrap();
                    sf.short_conv1d_dyn_multi_bf16(
                        self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        lw.k_sconv.as_ptr(),
                        self.scratch.k_dyn.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        b_i32, n_kv_heads * head_dim, head_dim, k_conv, stream,
                    );
                    sf.short_conv1d_dyn_multi_bf16(
                        self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        lw.v_sconv.as_ptr(),
                        self.scratch.v_dyn.as_ptr(),
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        b_i32, n_kv_heads * head_dim, head_dim, k_conv, stream,
                    );
                } else if let Some(f_kv) = self.weights.lib.short_conv1d_multi_k_kv_pair_bf16 {
                    f_kv(
                        self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        lw.k_sconv.as_ptr(),
                        lw.v_sconv.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        b_i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                } else if let Some(f) = self.weights.lib.short_conv1d_multi_k_bf16 {
                    f(self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.d_slot_ids.as_ptr() as *const i32, lw.k_sconv.as_ptr(), self.scratch.k.as_ptr(), self.scratch.k.as_ptr() as *mut std::ffi::c_void, b_i32, n_kv_heads * head_dim, k_conv, stream);
                    f(self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.d_slot_ids.as_ptr() as *const i32, lw.v_sconv.as_ptr(), self.scratch.v.as_ptr(), self.scratch.v.as_ptr() as *mut std::ffi::c_void, b_i32, n_kv_heads * head_dim, k_conv, stream);
                } else {
                    (self.weights.lib.short_conv1d_multi_bf16)(self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.d_slot_ids.as_ptr() as *const i32, lw.k_sconv.as_ptr(), self.scratch.k.as_ptr(), self.scratch.k.as_ptr() as *mut std::ffi::c_void, b_i32, n_kv_heads * head_dim, stream);
                    (self.weights.lib.short_conv1d_multi_bf16)(self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.d_slot_ids.as_ptr() as *const i32, lw.v_sconv.as_ptr(), self.scratch.v.as_ptr(), self.scratch.v.as_ptr() as *mut std::ffi::c_void, b_i32, n_kv_heads * head_dim, stream);
                }
                let can_fuse_qkv_rel_write = self.weights.lib.qkv_clip_norm_rel_write_kv_fp8_multi_bf16.is_some()
                    && !self.uses_mrope_2d()
                    && matches!(self.kv_dtype, KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3)
                    && self.scale_mgr.mode != KvScaleMode::Dynamic
                    && head_dim == 128
                    && d_rel > 0
                    && d_rel <= 32
                    && rel_extent > 0;
                if can_fuse_qkv_rel_write {
                    let f_fused = self.weights.lib.qkv_clip_norm_rel_write_kv_fp8_multi_bf16.unwrap();
                    let bt_ptr = self.group_bt_ptr(eff_idx);
                    let k_inv = (self.d_k_inv_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads);
                    let v_inv = (self.d_v_inv_scales.as_ptr() as *const f32).add(eff_idx * tc.num_key_value_heads);
                    let rc = f_fused(
                        self.scratch.q.as_ptr() as *mut std::ffi::c_void,
                        lw.q_l2_scale.as_ptr(),
                        self.scratch.k.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.scratch.r.as_ptr(),
                        lw.rel_l2_scale.as_ptr(),
                        lw.rel_logits_proj.as_ptr(),
                        self.scratch.rel_bias_f32.as_ptr() as *mut f32,
                        self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        bt_ptr,
                        self.scratch.d_multi_pos.as_ptr() as *const i32,
                        self.scratch.d_slot_ids.as_ptr() as *const i32,
                        k_inv,
                        v_inv,
                        b_i32,
                        self.max_blocks_per_seq as i32,
                        self.kv_block_tokens as i32,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        d_rel,
                        rel_extent,
                        qk_clip,
                        rel_clip,
                        tc.rms_norm_eps,
                        stream,
                    );
                    if rc != 0 {
                        return Err(format!("qkv_clip_norm_rel_write_kv_fp8_multi_bf16 failed rc={}", rc));
                    }
                } else {
                    if let Some(f_qcn) = self.weights.lib.qkv_clip_norm_fused_batch_bf16 {
                        f_qcn(self.scratch.q.as_ptr() as *mut std::ffi::c_void, lw.q_l2_scale.as_ptr(), self.scratch.k.as_ptr() as *mut std::ffi::c_void, self.scratch.v.as_ptr() as *mut std::ffi::c_void, self.scratch.r.as_ptr() as *mut std::ffi::c_void, lw.rel_l2_scale.as_ptr(), b_i32, n_heads, n_kv_heads, head_dim, d_rel, qk_clip, rel_clip, tc.rms_norm_eps, stream);
                    } else {
                        (self.weights.lib.qkv_clip_norm_batch_bf16)(self.scratch.q.as_ptr() as *mut std::ffi::c_void, lw.q_l2_scale.as_ptr(), self.scratch.k.as_ptr() as *mut std::ffi::c_void, self.scratch.v.as_ptr() as *mut std::ffi::c_void, self.scratch.r.as_ptr() as *mut std::ffi::c_void, lw.rel_l2_scale.as_ptr(), b_i32, n_heads, n_kv_heads, head_dim, d_rel, qk_clip, rel_clip, stream);
                    }
                    (self.weights.lib.rel_bias_batch_bf16)(self.scratch.r.as_ptr(), lw.rel_logits_proj.as_ptr(), self.scratch.rel_bias_f32.as_ptr() as *mut f32, b_i32, n_heads, d_rel, rel_extent, stream);
                }
            }
            if !(self.weights.lib.qkv_clip_norm_rel_write_kv_fp8_multi_bf16.is_some()
                && !self.uses_mrope_2d()
                && matches!(self.kv_dtype, KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3)
                && self.scale_mgr.mode != KvScaleMode::Dynamic
                && head_dim == 128
                && d_rel > 0
                && d_rel <= 32
                && rel_extent > 0)
            {
                self.apply_mrope_2d_decode_if_active(b_pad, stream)?;
                self.write_kv_multi_layer(eff_idx, lw.is_local, b_i32, stream)?;
            }
            self.paged_gqa_multi_layer(layer_idx, eff_idx, lw.is_local, b_i32, stream)?;
            self.enqueue_visit_post_attn_o(b_pad, layer_idx, false, stream)?;

            let partial_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
            unsafe {
                if let Some(f) = self.weights.lib.short_conv1d_multi_k_bf16 {
                    f(self.scratch.multi_attn_conv[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.d_slot_ids.as_ptr() as *const i32, lw.attn_sconv.as_ptr(), self.scratch.proj_out.as_ptr(), self.scratch.attn_conv_out.as_ptr() as *mut std::ffi::c_void, b_i32, h_dim, k_conv, stream);
                } else {
                    (self.weights.lib.short_conv1d_multi_bf16)(self.scratch.multi_attn_conv[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.d_slot_ids.as_ptr() as *const i32, lw.attn_sconv.as_ptr(), self.scratch.proj_out.as_ptr(), self.scratch.attn_conv_out.as_ptr() as *mut std::ffi::c_void, b_i32, h_dim, stream);
                }
            }
            self.enqueue_visit_post_attn_mlp(b_pad, layer_idx, pass_idx, num_blocks, false, stream)?;

            if first {
                num_blocks += 1;
            }
            let dst_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *mut std::ffi::c_void;
            let p_mlp = if first { std::ptr::null() } else { partial_ptr };
            unsafe {
                if let Some(f) = self.weights.lib.short_conv1d_residual_add_multi_k_bf16 {
                    f(self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.d_slot_ids.as_ptr() as *const i32, lw.mlp_sconv.as_ptr(), self.scratch.moe_out.as_ptr(), self.scratch.attn_conv_out.as_ptr(), p_mlp, dst_ptr, b_i32, h_dim, k_conv, stream);
                } else {
                    (self.weights.lib.short_conv1d_residual_add_multi_bf16)(self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.d_slot_ids.as_ptr() as *const i32, lw.mlp_sconv.as_ptr(), self.scratch.moe_out.as_ptr(), self.scratch.attn_conv_out.as_ptr(), p_mlp, dst_ptr, b_i32, h_dim, stream);
                }
            }

            if is_p1_coda && layer_idx + 1 == self.weights.layers.len() {
                unsafe {
                    let last_p1 = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
                    (self.weights.lib.attn_res_mix_norm_bf16_batch)(self.scratch.stack.as_ptr(), last_p1, std::ptr::null(), self.weights.attn_res_output_query.as_ptr() as *const f32, self.weights.final_norm.as_ptr(), self.scratch.final_h.as_ptr() as *mut std::ffi::c_void, num_blocks as i32, b_i32, h_dim, eps, stream);
                    self.weights.lm_head.forward(
                        &self.weights.lib,
                        self.scratch.final_h.as_ptr(),
                        self.scratch.loopcd_logits_p1.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.gemm_act_q.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                        std::ptr::null_mut(),
                        b_pad,
                        unpadded_vocab as usize,
                        Some(&self.lm_head_schedule),
                        stream,
                    )?;
                    self.apply_linear_lora(
                        LoRAModuleKey { layer: None, projection: LoRAProjection::Unembed },
                        self.scratch.final_h.as_ptr(),
                        self.scratch.loopcd_logits_p1.as_ptr() as *mut std::ffi::c_void,
                        b_pad,
                        h_usize,
                        unpadded_vocab as usize,
                        false,
                        stream,
                    )?;
                    for c in 0..coda_len {
                        let ce = coda_eff_start + c;
                        (self.weights.lib.cuda_d2d)(self.scratch.multi_k_conv[ce].as_ptr() as *mut std::ffi::c_void, self.scratch.loopcd_multi_k_conv[c].as_ptr(), self.scratch.multi_k_conv[ce].bytes, stream);
                        (self.weights.lib.cuda_d2d)(self.scratch.multi_v_conv[ce].as_ptr() as *mut std::ffi::c_void, self.scratch.loopcd_multi_v_conv[c].as_ptr(), self.scratch.multi_v_conv[ce].bytes, stream);
                        (self.weights.lib.cuda_d2d)(self.scratch.multi_attn_conv[ce].as_ptr() as *mut std::ffi::c_void, self.scratch.loopcd_multi_attn_conv[c].as_ptr(), self.scratch.multi_attn_conv[ce].bytes, stream);
                        (self.weights.lib.cuda_d2d)(self.scratch.multi_mlp_conv[ce].as_ptr() as *mut std::ffi::c_void, self.scratch.loopcd_multi_mlp_conv[c].as_ptr(), self.scratch.multi_mlp_conv[ce].bytes, stream);
                    }
                    num_blocks = prelude_blocks;
                    let dst = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *mut std::ffi::c_void;
                    (self.weights.lib.cuda_d2d)(dst, self.scratch.prelude_partial.as_ptr(), th_bytes, stream);
                }
            }
        }

        unsafe {
            let last_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
            (self.weights.lib.attn_res_mix_norm_bf16_batch)(
                self.scratch.stack.as_ptr(), last_ptr, std::ptr::null(),
                self.weights.attn_res_output_query.as_ptr() as *const f32,
                self.weights.final_norm.as_ptr(),
                self.scratch.final_h.as_ptr() as *mut std::ffi::c_void,
                num_blocks as i32, b_i32, h_dim, eps, stream,
            );
            self.weights.lm_head.forward(
                &self.weights.lib,
                self.scratch.final_h.as_ptr(),
                self.scratch.logits.as_ptr() as *mut std::ffi::c_void,
                self.scratch.gemm_act_q.as_ptr() as *mut std::ffi::c_void,
                self.scratch.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                std::ptr::null_mut(),
                b_pad,
                unpadded_vocab as usize,
                Some(&self.lm_head_schedule),
                stream,
            )?;
            self.apply_linear_lora(
                LoRAModuleKey { layer: None, projection: LoRAProjection::Unembed },
                self.scratch.final_h.as_ptr(),
                self.scratch.logits.as_ptr() as *mut std::ffi::c_void,
                b_pad,
                h_usize,
                unpadded_vocab as usize,
                false,
                stream,
            )?;
        }
        Ok(())
    }

    fn upload_conv_boundaries(&mut self, conv_bounds: &[ConvBoundaryCapture]) -> Result<(), String> {
        if conv_bounds.is_empty() {
            return Ok(());
        }
        let n = conv_bounds.len();
        let bytes = n * 4;
        if bytes > self.scratch.d_cap_seq_starts.bytes {
            let lib = self.weights.lib.clone();
            self.scratch.d_cap_seq_starts = DeviceBuf::alloc(lib.clone(), bytes)?;
            self.scratch.d_cap_rel_ends = DeviceBuf::alloc(lib.clone(), bytes)?;
            self.scratch.d_cap_slot_ids = DeviceBuf::alloc(lib.clone(), bytes)?;
            self.scratch.d_cap_slabs = DeviceBuf::alloc(lib, bytes)?;
        }
        let seq_starts: Vec<i32> = conv_bounds.iter().map(|b| b.seq_start).collect();
        let rel_ends: Vec<i32> = conv_bounds.iter().map(|b| b.rel_end).collect();
        let slot_ids: Vec<i32> = conv_bounds.iter().map(|b| b.slot_id).collect();
        let slabs: Vec<i32> = conv_bounds.iter().map(|b| b.slab).collect();
        let stream = self.stream;
        unsafe {
            self.weights.lib.h2d_async(
                self.scratch.d_cap_seq_starts.as_mut_ptr(),
                seq_starts.as_ptr() as *const std::ffi::c_void,
                bytes,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_cap_rel_ends.as_mut_ptr(),
                rel_ends.as_ptr() as *const std::ffi::c_void,
                bytes,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_cap_slot_ids.as_mut_ptr(),
                slot_ids.as_ptr() as *const std::ffi::c_void,
                bytes,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_cap_slabs.as_mut_ptr(),
                slabs.as_ptr() as *const std::ffi::c_void,
                bytes,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_varlen_piecewise(
        &mut self,
        passes: usize,
        t_total: usize,
        num_seqs: usize,
        max_q_len: usize,
        seq_starts: &[i32],
        kv_lens: &[i32],
        seq_slot_ids: &[i32],
        tok_slot_ids: &[i32],
        tok_positions: &[i32],
        token_ids_in: &[i32],
        output_tok_indices: &[usize],
        conv_bounds: &[ConvBoundaryCapture],
        mm_scatters: &[MmScatterGroup],
        mrope_positions: Option<&[[i32; 3]]>,
        capture_dspark: bool,
        compute_logits: bool,
        run_loopcd: bool,
    ) -> Result<(), String> {
        let num_conv_bounds = if self.conv_snap_k.is_empty() { 0 } else { conv_bounds.len() };
        if num_conv_bounds > 0 {
            self.upload_conv_boundaries(&conv_bounds[..num_conv_bounds])?;
        }
        let pf_piecewise_max_t: usize = {
            static MAX_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *MAX_T.get_or_init(|| {
                std::env::var("SPARK_PLUG_PF_PIECEWISE_MAX_T")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(8192)
            })
        };
        let sm100_eager_moe = sm100_cublas_moe_eager_min_tokens(&self.weights)
            .is_some_and(|min_t| t_total >= min_t);
        let pf_mixed_eager: bool = {
            static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *EN.get_or_init(|| std::env::var("SPARK_PLUG_PF_MIXED_EAGER").ok().as_deref() == Some("1"))
        };
        let can_piecewise = !self.enforce_eager
            && !self.active_lora_plan.has_active_lora
            && !sm100_eager_moe
            && t_total <= pf_piecewise_max_t
            && !(pf_mixed_eager && num_seqs > 1 && t_total > 512);
        let full_varlen_bucket = {
            static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *EN.get_or_init(|| std::env::var("SPARK_PLUG_FULL_VARLEN_BUCKET").ok().as_deref() == Some("1"))
        };
        let raw_t_pad = if can_piecewise
            && full_varlen_bucket
            && t_total >= 1
            && t_total <= 64
            && num_seqs >= 2
            && num_seqs <= 16
            && max_q_len <= 16
            && num_conv_bounds == 0
            && mm_scatters.is_empty()
            && mrope_positions.is_none()
            && self.kv_dtype == KvCacheDtype::Bf16
        {
            if num_seqs == 2 && t_total <= 16 {
                ((t_total + 3) / 4) * 4
            } else {
                ((t_total + 7) / 8) * 8
            }
        } else if can_piecewise {
            select_piecewise_token_size(&self.piecewise_token_ladder, t_total, self.enforce_eager)
                .unwrap_or(t_total)
        } else {
            t_total
        };
        let use_graph = can_piecewise
            && raw_t_pad <= self.scratch.max_tokens
            && raw_t_pad <= pf_piecewise_max_t;
        let t_pad = if use_graph { raw_t_pad } else { t_total };
        let stream = self.stream;

        if let Some(mpos) = mrope_positions {
            let mbytes = mpos.len() * 12;
            if mbytes > 0 {
                if mbytes > self.scratch.d_mrope_positions.bytes {
                    self.scratch.d_mrope_positions =
                        DeviceBuf::alloc(self.weights.lib.clone(), mbytes)?;
                }
                unsafe {
                    self.weights.lib.h2d_async(
                        self.scratch.d_mrope_positions.as_mut_ptr(),
                        mpos.as_ptr() as *const std::ffi::c_void,
                        mbytes,
                        stream,
                    )?;
                }
            }
        }

        let mut padded_tokens = vec![0i32; t_pad];
        padded_tokens[..t_total].copy_from_slice(&token_ids_in[..t_total]);
        let mut padded_tok_slots = vec![-1i32; t_pad];
        padded_tok_slots[..t_total].copy_from_slice(&tok_slot_ids[..t_total]);
        let mut padded_tok_pos = vec![-1i32; t_pad];
        padded_tok_pos[..t_total].copy_from_slice(&tok_positions[..t_total]);

        unsafe {
            self.weights.lib.h2d_async(
                self.scratch.token_ids.as_mut_ptr(),
                padded_tokens.as_ptr() as *const std::ffi::c_void,
                t_pad * 4,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_varlen_seq_starts.as_mut_ptr(),
                seq_starts.as_ptr() as *const std::ffi::c_void,
                seq_starts.len() * 4,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_varlen_kv_lens.as_mut_ptr(),
                kv_lens.as_ptr() as *const std::ffi::c_void,
                kv_lens.len() * 4,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_varlen_seq_slots.as_mut_ptr(),
                seq_slot_ids.as_ptr() as *const std::ffi::c_void,
                seq_slot_ids.len() * 4,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_varlen_tok_slots.as_mut_ptr(),
                padded_tok_slots.as_ptr() as *const std::ffi::c_void,
                t_pad * 4,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_varlen_tok_pos.as_mut_ptr(),
                padded_tok_pos.as_ptr() as *const std::ffi::c_void,
                t_pad * 4,
                stream,
            )?;
            if t_total < t_pad {
                let rem = t_pad - t_total;
                let tc = &self.weights.config.text_config;
                let attn_row_bytes = tc.num_attention_heads * tc.head_dim * 2;
                let conv_row_bytes = tc.hidden_size * 2;
                (self.weights.lib.cuda_memset_zero)(
                    (self.scratch.attn_out.as_mut_ptr() as *mut u8).add(t_total * attn_row_bytes)
                        as *mut std::ffi::c_void,
                    rem * attn_row_bytes,
                    stream,
                );
                (self.weights.lib.cuda_memset_zero)(
                    (self.scratch.attn_conv_out.as_mut_ptr() as *mut u8)
                        .add(t_total * conv_row_bytes) as *mut std::ffi::c_void,
                    rem * conv_row_bytes,
                    stream,
                );
            }
        }

        let eff_loopcd = run_loopcd && passes == self.weights.num_passes && self.weights.num_passes >= 2;
        let full_varlen_en = {
            static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *EN.get_or_init(|| std::env::var("SPARK_PLUG_FULL_VARLEN_GRAPH").ok().as_deref() != Some("0"))
        };
        let max_q_bucket = if max_q_len <= 8 { 8 } else { 16 };
        let can_full_varlen = full_varlen_en
            && use_graph
            && t_pad <= 64
            && num_seqs >= 1
            && num_seqs <= 16
            && max_q_len >= 1
            && max_q_len <= 16
            && num_conv_bounds == 0
            && mm_scatters.is_empty()
            && mrope_positions.is_none()
            && !eff_loopcd
            && (compute_logits || capture_dspark)
            && self.kv_dtype == KvCacheDtype::Bf16;
        let full_key = (t_pad, num_seqs, max_q_bucket, passes, capture_dspark, self.save_batch_verify_conv);

        let use_moe_padx = (t_total < t_pad || can_full_varlen) && t_pad <= 512;
        if use_moe_padx {
            if let Some(ref sf) = self.spark_fast {
                unsafe { sf.moe_set_active_t(t_total as i32, stream); }
            }
        }

        let mut replayed_full_varlen = false;
        let mut capturing_full = false;
        if can_full_varlen {
            if let Some(g) = self.full_varlen_graphs.get(&full_key) {
                g.launch(stream)?;
                replayed_full_varlen = true;
            } else {
                let cnt = self.full_varlen_warmed.entry(full_key).or_insert(0);
                *cnt += 1;
                let warm_min: u32 = {
                    static WM: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
                    *WM.get_or_init(|| {
                        std::env::var("SPARK_PLUG_FULL_VARLEN_WARM_MIN")
                            .ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(2)
                    })
                };
                if *cnt >= warm_min {
                    let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(stream) };
                    if rc_b == 0 {
                        capturing_full = true;
                    } else {
                        tracing::warn!(rc = rc_b, ?full_key, "full_varlen begin_capture failed; falling back to piecewise");
                    }
                }
            }
        }

        struct BatchedFp8VarlenScope {
            flag: *const std::sync::atomic::AtomicBool,
            f: Option<unsafe extern "C" fn(i32)>,
        }
        impl Drop for BatchedFp8VarlenScope {
            fn drop(&mut self) {
                unsafe {
                    (*self.flag).store(false, std::sync::atomic::Ordering::Relaxed);
                    if let Some(f) = self.f {
                        f(0);
                    }
                }
            }
        }
        let batched_fp8 = num_seqs >= 2;
        self.set_batched_fp8_mode(batched_fp8);
        let _bfp8_guard = BatchedFp8VarlenScope {
            flag: &self.batched_fp8_active as *const _,
            f: self.spark_fast.as_ref().and_then(|sf| sf.set_batched_fp8_mode_fn()),
        };

        let tc = &self.weights.config.text_config;
        let h_usize = tc.hidden_size;
        let h_dim = h_usize as i32;
        if !replayed_full_varlen {
        let use_graph = use_graph && !capturing_full;
        let t_body = if capturing_full { t_pad } else { t_total };
        let max_q_body = if capturing_full { max_q_bucket } else { max_q_len };
        // Segment 0: Embed (piecewise graph #100 when !enforce_eager && mm_scatters.is_empty();
        // eager scatter before PreAttn(0) when !mm_scatters.is_empty() #244)
        let apply_norm_to_vision = self
            .weights
            .vision_tower
            .as_ref()
            .is_some_and(|vt| vt.cfg.apply_embed_norm_to_vision);
        if mm_scatters.is_empty() {
            if use_graph {
                let key = PiecewiseGraphKey {
                    passes,
                    t_pad,
                    visit_idx: 0,
                    seg: PiecewiseSeg::Embed,
                    run_loopcd: eff_loopcd,
                    gate_fused: false,
                    batched_fp8,
                };
                if !self.piecewise_graphs.contains_key(&key) {
                    let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(stream) };
                    if rc_b != 0 {
                        return Err(format!("piecewise begin_capture Embed failed rc={}", rc_b));
                    }
                    self.enqueue_token_embed(t_pad, stream)?;
                    let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                    let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
                    if rc_e != 0 || gexec.is_null() {
                        return Err(format!("piecewise end_capture Embed failed rc={}", rc_e));
                    }
                    self.piecewise_graphs.insert(key, CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec });
                }
                self.piecewise_graphs[&key].launch(stream)?;
            } else {
                self.enqueue_token_embed(t_pad, stream)?;
            }
        } else if apply_norm_to_vision {
            self.enqueue_token_embed_lookup_only(t_pad, stream)?;
            let x_q_ptr = self.scratch.x_q.as_mut_ptr();
            self.enqueue_mm_scatter_into(x_q_ptr, mm_scatters, stream)?;
            self.enqueue_embed_norm_only(t_pad, stream);
        } else {
            self.enqueue_token_embed(t_pad, stream)?;
            let stack_ptr = self.scratch.stack.as_mut_ptr();
            self.enqueue_mm_scatter_into(stack_ptr, mm_scatters, stream)?;
        }

        let tc = &self.weights.config.text_config;
        let h_usize = tc.hidden_size;
        let h_dim = h_usize as i32;
        let th_bytes = t_pad * h_usize * 2;
        let t_i32 = t_body as i32;
        let n_heads = tc.num_attention_heads as i32;
        let n_kv_heads = tc.num_key_value_heads as i32;
        let head_dim = tc.head_dim as i32;
        let d_rel = tc.d_rel as i32;
        let rel_extent = tc.rel_extent as i32;
        let k_conv = tc.sconv_kernel_size.max(1) as i32;
        let qk_clip = tc.qk_l2_clip_threshold;
        let rel_clip = tc.rel_l2_clip_threshold;
        let eps = tc.rms_norm_eps;
        let ar_block_size = tc.n_layers_per_attn_res_block.max(1);
        let core_start = tc.loop_config.as_ref().map(|lc| lc.core_start).unwrap_or(0);
        let core_end = tc.loop_config.as_ref().map(|lc| lc.core_end).unwrap_or(0);
        let core_len = core_end.saturating_sub(core_start);
        let coda_eff_start = core_start + self.weights.num_passes * core_len;
        let coda_len = self.weights.layers.len().saturating_sub(core_end);
        let unpadded_vocab_i32 = self.weights.unpadded_vocab_size as i32;

        let visits = self.weights.build_visits(passes, eff_loopcd);
        let mut num_blocks = 0usize;
        let mut prelude_blocks = 0usize;

        for (v_idx, &(layer_idx, pass_idx, eff_idx, is_p1_coda)) in visits.iter().enumerate() {
            let first = layer_idx % ar_block_size == 0;
            if is_p1_coda && layer_idx == core_end {
                unsafe {
                    let b0_src = (self.scratch.stack.as_ptr() as usize + (prelude_blocks + 1) * th_bytes)
                        as *const std::ffi::c_void;
                    let b1_src = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes)
                        as *const std::ffi::c_void;
                    let b0_dst = self.scratch.bank.as_ptr() as *mut std::ffi::c_void;
                    let b1_dst = (self.scratch.bank.as_ptr() as usize + th_bytes) as *mut std::ffi::c_void;
                    (self.weights.lib.cuda_d2d)(b0_dst, b0_src, th_bytes, stream);
                    (self.weights.lib.cuda_d2d)(b1_dst, b1_src, th_bytes, stream);
                    for c in 0..coda_len {
                        let ce = coda_eff_start + c;
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.loopcd_multi_k_conv[c].as_mut_ptr(),
                            self.scratch.multi_k_conv[ce].as_ptr(),
                            self.scratch.multi_k_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.loopcd_multi_v_conv[c].as_mut_ptr(),
                            self.scratch.multi_v_conv[ce].as_ptr(),
                            self.scratch.multi_v_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.loopcd_multi_attn_conv[c].as_mut_ptr(),
                            self.scratch.multi_attn_conv[ce].as_ptr(),
                            self.scratch.multi_attn_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.loopcd_multi_mlp_conv[c].as_mut_ptr(),
                            self.scratch.multi_mlp_conv[ce].as_ptr(),
                            self.scratch.multi_mlp_conv[ce].bytes,
                            stream,
                        );
                    }
                }
            }
            if core_end > core_start && layer_idx == core_start && !is_p1_coda {
                unsafe {
                    if pass_idx == 0 {
                        prelude_blocks = num_blocks;
                        let src = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(self.scratch.prelude_partial.as_ptr() as *mut std::ffi::c_void, src, th_bytes, stream);
                    } else if !(eff_loopcd && pass_idx == 1) {
                        let b0_src = (self.scratch.stack.as_ptr() as usize + (prelude_blocks + 1) * th_bytes) as *const std::ffi::c_void;
                        let b1_src = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
                        let b0_dst = self.scratch.bank.as_ptr() as *mut std::ffi::c_void;
                        let b1_dst = (self.scratch.bank.as_ptr() as usize + th_bytes) as *mut std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(b0_dst, b0_src, th_bytes, stream);
                        (self.weights.lib.cuda_d2d)(b1_dst, b1_src, th_bytes, stream);
                        num_blocks = prelude_blocks;
                        let dst = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *mut std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(dst, self.scratch.prelude_partial.as_ptr(), th_bytes, stream);
                    }
                }
            }

            let core_len = core_end.saturating_sub(core_start);
            let mirror_last_prefill_pass = should_mirror_prefill_pass(
                passes,
                self.weights.num_passes,
                pass_idx,
                is_p1_coda,
                core_start,
                core_end,
                layer_idx,
            );
            let partial_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
            if capture_dspark {
                let aux_bytes = t_body * h_usize * 2;
                if let Some(aux_slot) = self
                    .weights
                    .mtp_config
                    .target_layer_ids
                    .iter()
                    .take(3)
                    .position(|&id| id == eff_idx)
                {
                    unsafe {
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.aux[aux_slot].as_mut_ptr(),
                            partial_ptr,
                            aux_bytes,
                            stream,
                        );
                    }
                }
                if self.dflash2.as_ref().is_some_and(|df| df.is_8tap()) {
                    const EXTRA_TAPS: [usize; 4] = [11, 17, 29, 35];
                    if let Some(ex_slot) = EXTRA_TAPS.iter().position(|&id| id == eff_idx) {
                        unsafe {
                            (self.weights.lib.cuda_d2d)(
                                self.scratch.aux_extra[ex_slot].as_mut_ptr(),
                                partial_ptr,
                                aux_bytes,
                                stream,
                            );
                        }
                    }
                }
                if mirror_last_prefill_pass {
                    for extra_p in passes..self.weights.num_passes {
                        let extra_eff = core_start + extra_p * core_len + (layer_idx - core_start);
                        if let Some(aux_slot) = self
                            .weights
                            .mtp_config
                            .target_layer_ids
                            .iter()
                            .take(3)
                            .position(|&id| id == extra_eff)
                        {
                            unsafe {
                                (self.weights.lib.cuda_d2d)(
                                    self.scratch.aux[aux_slot].as_mut_ptr(),
                                    partial_ptr,
                                    aux_bytes,
                                    stream,
                                );
                            }
                        }
                    }
                }
            }

            // Piecewise PreAttn(v_idx)
            if use_graph {
                let key = PiecewiseGraphKey {
                    passes,
                    t_pad,
                    visit_idx: v_idx,
                    seg: PiecewiseSeg::PreAttn,
                    run_loopcd: eff_loopcd,
                    gate_fused: false,
                    batched_fp8,
                };
                if !self.piecewise_graphs.contains_key(&key) {
                    let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(stream) };
                    if rc_b != 0 {
                        return Err(format!("piecewise begin_capture PreAttn failed rc={}", rc_b));
                    }
                    self.enqueue_visit_pre_attn(t_pad, layer_idx, pass_idx, eff_idx, is_p1_coda, num_blocks, prelude_blocks, stream)?;
                    let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                    let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
                    if rc_e != 0 || gexec.is_null() {
                        return Err(format!("piecewise end_capture PreAttn failed rc={}", rc_e));
                    }
                    self.piecewise_graphs.insert(key, CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec });
                }
                self.piecewise_graphs[&key].launch(stream)?;
            } else {
                self.enqueue_visit_pre_attn(t_pad, layer_idx, pass_idx, eff_idx, is_p1_coda, num_blocks, prelude_blocks, stream)?;
            }

            // Eager ShortConv1D(K/V) + QKV clip/norm + RelBias + WriteKV + Varlen PagedGQA
            let lw = &self.weights.layers[layer_idx];
            let used_pf_v_done = unsafe {
                if num_conv_bounds > 0 && eff_idx < self.conv_snap_k.len() {
                    let Some(f_cap) = self.weights.lib.capture_conv_boundaries_bf16 else {
                        return Err("spark_plug_capture_conv_boundaries_bf16 missing in kernel .so".into());
                    };
                    let rc_ck = f_cap(
                        self.scratch.multi_k_conv[eff_idx].as_ptr(),
                        self.scratch.k.as_ptr(),
                        self.conv_snap_k[eff_idx].as_mut_ptr(),
                        self.scratch.d_cap_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_cap_rel_ends.as_ptr() as *const i32,
                        self.scratch.d_cap_slot_ids.as_ptr() as *const i32,
                        self.scratch.d_cap_slabs.as_ptr() as *const i32,
                        num_conv_bounds as i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                    let rc_cv = f_cap(
                        self.scratch.multi_v_conv[eff_idx].as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.conv_snap_v[eff_idx].as_mut_ptr(),
                        self.scratch.d_cap_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_cap_rel_ends.as_ptr() as *const i32,
                        self.scratch.d_cap_slot_ids.as_ptr() as *const i32,
                        self.scratch.d_cap_slabs.as_ptr() as *const i32,
                        num_conv_bounds as i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                    if rc_ck != 0 || rc_cv != 0 {
                        return Err(format!("capture_conv_boundaries_bf16 (k/v) failed rc=({}, {})", rc_ck, rc_cv));
                    }
                }
                let use_batch_tree_conv = self.save_batch_verify_conv
                    && max_q_body <= 16
                    && num_seqs <= 16
                    && t_total <= 256
                    && k_conv == 4
                    && self.spark_fast.as_ref().is_some_and(|sf| sf.has_batch_tree_conv());
                if self.save_batch_verify_conv && t_total <= 256 && !use_batch_tree_conv {
                    if let Some(ref sf) = self.spark_fast {
                        let kv_bytes = t_body * (n_kv_heads * head_dim) as usize * 2;
                        let dst_k = sf.batch_conv_verify_ptr(eff_idx as i32, 0);
                        let dst_v = sf.batch_conv_verify_ptr(eff_idx as i32, 1);
                        if !dst_k.is_null() && !dst_v.is_null() {
                            (self.weights.lib.cuda_d2d)(dst_k, self.scratch.k.as_ptr(), kv_bytes, stream);
                            (self.weights.lib.cuda_d2d)(dst_v, self.scratch.v.as_ptr(), kv_bytes, stream);
                        }
                    }
                }
                let used_pf_attn_prep_v = if num_seqs >= 1
                    && t_total >= 65
                    && t_total <= 16384
                    && !self.save_batch_verify_conv
                    && !mirror_last_prefill_pass
                    && !self.uses_mrope_2d()
                    && self.kv_dtype == KvCacheDtype::Bf16
                    && n_heads == 24
                    && n_kv_heads == 8
                    && head_dim == 128
                    && d_rel == 16
                    && self.kv_block_tokens == 16
                    && k_conv == 4
                    && seq_starts.len() > num_seqs
                    && seq_slot_ids.len() >= num_seqs
                    && kv_lens.len() >= num_seqs
                    && (0..num_seqs).all(|si| {
                        let ql = seq_starts[si + 1] - seq_starts[si];
                        seq_slot_ids[si] >= 0 && ql >= 0 && kv_lens[si] >= ql
                    })
                {
                    if let Some(ref sf) = self.spark_fast {
                        let bt_ptr = self.group_bt_ptr(eff_idx);
                        let swa = if lw.is_local { tc.sliding_window_size as i32 } else { 0 };
                        let has_dyn = lw.k_sconv_dyn.is_some();
                        let mut all_ok = true;
                        for si in 0..num_seqs {
                            let t_beg = seq_starts[si] as usize;
                            let ql = seq_starts[si + 1] - seq_starts[si];
                            if ql <= 0 { continue; }
                            let slot_s = seq_slot_ids[si];
                            let sp_s = kv_lens[si] - ql;
                            let q_s = (self.scratch.q.as_ptr() as *mut u8).add(t_beg * 3072 * 2) as *mut std::ffi::c_void;
                            let r_s = (self.scratch.r.as_ptr() as *mut u8).add(t_beg * 384 * 2) as *mut std::ffi::c_void;
                            let k_s = (self.scratch.k.as_ptr() as *const u8).add(t_beg * 1024 * 2) as *const std::ffi::c_void;
                            let v_s = (self.scratch.v.as_ptr() as *const u8).add(t_beg * 1024 * 2) as *const std::ffi::c_void;
                            let (kd_p, vd_p) = if has_dyn {
                                (
                                    (self.scratch.k_dyn.as_ptr() as *const u8).add(t_beg * 32 * 2) as *const std::ffi::c_void,
                                    (self.scratch.v_dyn.as_ptr() as *const u8).add(t_beg * 32 * 2) as *const std::ffi::c_void,
                                )
                            } else {
                                (std::ptr::null(), std::ptr::null())
                            };
                            let rc = sf.pf_attn_prep_bf16(
                                q_s,
                                lw.q_l2_scale.as_ptr(),
                                r_s,
                                lw.rel_l2_scale.as_ptr(),
                                k_s,
                                v_s,
                                lw.k_sconv.as_ptr(),
                                lw.v_sconv.as_ptr(),
                                kd_p,
                                vd_p,
                                self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                self.k_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                self.v_caches[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                bt_ptr,
                                slot_s,
                                sp_s,
                                ql,
                                self.max_blocks_per_seq as i32,
                                swa,
                                qk_clip,
                                rel_clip,
                                tc.rms_norm_eps,
                                tc.log_scaling_n_floor as i32,
                                tc.log_scaling_alpha,
                                stream,
                            );
                            if rc != 0 { all_ok = false; break; }
                        }
                        all_ok
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !used_pf_attn_prep_v {
                if use_batch_tree_conv {
                    let sf = self.spark_fast.as_ref().unwrap();
                    let dst_k = sf.batch_conv_verify_ptr(eff_idx as i32, 0);
                    let dst_v = sf.batch_conv_verify_ptr(eff_idx as i32, 1);
                    let (rc_k, rc_v) = if lw.k_sconv_dyn.is_some() {
                        (
                            sf.batch_tree_conv1d_dyn_bf16(
                                self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                                self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                                lw.k_sconv.as_ptr(),
                                self.scratch.k_dyn.as_ptr(),
                                self.scratch.k.as_ptr(),
                                self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                                dst_k,
                                num_seqs as i32, n_kv_heads * head_dim, head_dim, stream,
                            ),
                            sf.batch_tree_conv1d_dyn_bf16(
                                self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                                self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                                lw.v_sconv.as_ptr(),
                                self.scratch.v_dyn.as_ptr(),
                                self.scratch.v.as_ptr(),
                                self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                                dst_v,
                                num_seqs as i32, n_kv_heads * head_dim, head_dim, stream,
                            ),
                        )
                    } else {
                        (
                            sf.batch_tree_conv1d_static_bf16(
                                self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                                self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                                lw.k_sconv.as_ptr(),
                                self.scratch.k.as_ptr(),
                                self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                                dst_k,
                                num_seqs as i32, n_kv_heads * head_dim, stream,
                            ),
                            sf.batch_tree_conv1d_static_bf16(
                                self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                                self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                                self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                                lw.v_sconv.as_ptr(),
                                self.scratch.v.as_ptr(),
                                self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                                dst_v,
                                num_seqs as i32, n_kv_heads * head_dim, stream,
                            ),
                        )
                    };
                    if rc_k != 0 || rc_v != 0 {
                        return Err(format!("batch_tree_conv1d (k/v) failed rc=({}, {})", rc_k, rc_v));
                    }
                } else if lw.k_sconv_dyn.is_some() && self.spark_fast.is_some() {
                    let sf = self.spark_fast.as_ref().unwrap();
                    let rc_k = sf.short_conv1d_dyn_varlen_bf16(
                        self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.k_sconv.as_ptr(),
                        self.scratch.k_dyn.as_ptr(),
                        self.scratch.k.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        num_seqs as i32, n_kv_heads * head_dim, head_dim, k_conv, stream,
                    );
                    let rc_v = sf.short_conv1d_dyn_varlen_bf16(
                        self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.v_sconv.as_ptr(),
                        self.scratch.v_dyn.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        num_seqs as i32, n_kv_heads * head_dim, head_dim, k_conv, stream,
                    );
                    if rc_k != 0 || rc_v != 0 {
                        return Err(format!("short_conv1d_dyn_varlen_bf16 failed rc=({}, {})", rc_k, rc_v));
                    }
                } else if let Some(f_sc_2d) = self.weights.lib.short_conv1d_tiled_varlen_bf16 {
                    let rc_k = f_sc_2d(
                        self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.k_sconv.as_ptr(),
                        self.scratch.k.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.conv_tmp.as_ptr() as *mut std::ffi::c_void,
                        num_seqs as i32,
                        max_q_body as i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                    let rc_v = f_sc_2d(
                        self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.v_sconv.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.conv_tmp.as_ptr() as *mut std::ffi::c_void,
                        num_seqs as i32,
                        max_q_body as i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                    if rc_k != 0 || rc_v != 0 {
                        return Err(format!("short_conv1d_tiled_varlen_bf16 failed rc=({}, {})", rc_k, rc_v));
                    }
                } else {
                    let Some(f_sc_var) = self.weights.lib.short_conv1d_varlen_bf16 else {
                        return Err("spark_plug_short_conv1d_varlen_bf16 missing in kernel .so".into());
                    };
                    let rc_k = f_sc_var(
                        self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.k_sconv.as_ptr(),
                        self.scratch.k.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        num_seqs as i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                    let rc_v = f_sc_var(
                        self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.v_sconv.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        num_seqs as i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                    if rc_k != 0 || rc_v != 0 {
                        return Err(format!("short_conv1d_varlen_bf16 failed rc=({}, {})", rc_k, rc_v));
                    }
                }
                if let Some(f_qcn) = self.weights.lib.qkv_clip_norm_fused_batch_bf16 {
                    f_qcn(
                        self.scratch.q.as_ptr() as *mut std::ffi::c_void,
                        lw.q_l2_scale.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.r.as_ptr() as *mut std::ffi::c_void,
                        lw.rel_l2_scale.as_ptr(),
                        t_i32, n_heads, n_kv_heads, head_dim, d_rel, qk_clip, rel_clip, tc.rms_norm_eps, stream,
                    );
                } else {
                    (self.weights.lib.qkv_clip_norm_batch_bf16)(
                        self.scratch.q.as_ptr() as *mut std::ffi::c_void,
                        lw.q_l2_scale.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.r.as_ptr() as *mut std::ffi::c_void,
                        lw.rel_l2_scale.as_ptr(),
                        t_i32, n_heads, n_kv_heads, head_dim, d_rel, qk_clip, rel_clip, stream,
                    );
                }
                let varlen_plan = if lw.is_local { &self.prefill_plan_swa } else { &self.prefill_plan_global };
                if !varlen_plan.supports_inline_rel_bias {
                    (self.weights.lib.rel_bias_batch_bf16)(
                        self.scratch.r.as_ptr(),
                        lw.rel_logits_proj.as_ptr(),
                        self.scratch.rel_bias_f32.as_ptr() as *mut f32,
                        t_i32, n_heads, d_rel, rel_extent, stream,
                    );
                }
                }
                used_pf_attn_prep_v
            };
            if !used_pf_v_done {
                self.apply_mrope_2d_varlen_if_active(t_total, stream)?;
                self.write_kv_varlen_layer(eff_idx, lw.is_local, t_i32, stream)?;
            }
            if mirror_last_prefill_pass {
                for extra_p in passes..self.weights.num_passes {
                    let extra_eff = core_start + extra_p * core_len + (layer_idx - core_start);
                    self.write_kv_varlen_layer(extra_eff, lw.is_local, t_i32, stream)?;
                    unsafe {
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.multi_k_conv[extra_eff].as_mut_ptr(),
                            self.scratch.multi_k_conv[eff_idx].as_ptr(),
                            self.scratch.multi_k_conv[eff_idx].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.multi_v_conv[extra_eff].as_mut_ptr(),
                            self.scratch.multi_v_conv[eff_idx].as_ptr(),
                            self.scratch.multi_v_conv[eff_idx].bytes,
                            stream,
                        );
                        if num_conv_bounds > 0 && extra_eff < self.conv_snap_k.len() {
                            (self.weights.lib.cuda_d2d)(
                                self.conv_snap_k[extra_eff].as_mut_ptr(),
                                self.conv_snap_k[eff_idx].as_ptr(),
                                self.conv_snap_k[eff_idx].bytes,
                                stream,
                            );
                            (self.weights.lib.cuda_d2d)(
                                self.conv_snap_v[extra_eff].as_mut_ptr(),
                                self.conv_snap_v[eff_idx].as_ptr(),
                                self.conv_snap_v[eff_idx].bytes,
                                stream,
                            );
                        }
                    }
                }
            }
            let gate_fused = self.paged_gqa_varlen_layer(layer_idx, eff_idx, lw.is_local, num_seqs as i32, max_q_body as i32, if capturing_full { None } else { Some((seq_starts, kv_lens, seq_slot_ids)) }, stream)?;

            // Piecewise PostAttnO(v_idx)
            if use_graph {
                let key = PiecewiseGraphKey {
                    passes,
                    t_pad,
                    visit_idx: v_idx,
                    seg: PiecewiseSeg::PostAttnO,
                    run_loopcd: eff_loopcd,
                    gate_fused,
                    batched_fp8,
                };
                if !self.piecewise_graphs.contains_key(&key) {
                    let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(stream) };
                    if rc_b != 0 {
                        return Err(format!("piecewise begin_capture PostAttnO failed rc={}", rc_b));
                    }
                    self.enqueue_visit_post_attn_o(t_pad, layer_idx, gate_fused, stream)?;
                    let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                    let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
                    if rc_e != 0 || gexec.is_null() {
                        return Err(format!("piecewise end_capture PostAttnO failed rc={}", rc_e));
                    }
                    self.piecewise_graphs.insert(key, CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec });
                }
                self.piecewise_graphs[&key].launch(stream)?;
            } else {
                self.enqueue_visit_post_attn_o(t_pad, layer_idx, gate_fused, stream)?;
            }

            // Eager attn_sconv varlen
            let partial_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
            unsafe {
                if num_conv_bounds > 0 && eff_idx < self.conv_snap_attn.len() {
                    let Some(f_cap) = self.weights.lib.capture_conv_boundaries_bf16 else {
                        return Err("spark_plug_capture_conv_boundaries_bf16 missing in kernel .so".into());
                    };
                    let rc_ca = f_cap(
                        self.scratch.multi_attn_conv[eff_idx].as_ptr(),
                        self.scratch.proj_out.as_ptr(),
                        self.conv_snap_attn[eff_idx].as_mut_ptr(),
                        self.scratch.d_cap_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_cap_rel_ends.as_ptr() as *const i32,
                        self.scratch.d_cap_slot_ids.as_ptr() as *const i32,
                        self.scratch.d_cap_slabs.as_ptr() as *const i32,
                        num_conv_bounds as i32,
                        h_dim,
                        k_conv,
                        stream,
                    );
                    if rc_ca != 0 {
                        return Err(format!("capture_conv_boundaries_bf16 (attn) failed rc={}", rc_ca));
                    }
                }
                let use_batch_tree_conv_a = self.save_batch_verify_conv
                    && max_q_body <= 16
                    && num_seqs <= 16
                    && t_total <= 256
                    && k_conv == 4
                    && self.spark_fast.as_ref().is_some_and(|sf| sf.has_batch_tree_conv());
                if self.save_batch_verify_conv && t_total <= 256 && !use_batch_tree_conv_a {
                    if let Some(ref sf) = self.spark_fast {
                        let dst_a = sf.batch_conv_verify_ptr(eff_idx as i32, 2);
                        if !dst_a.is_null() {
                            (self.weights.lib.cuda_d2d)(dst_a, self.scratch.proj_out.as_ptr(), t_body * h_usize * 2, stream);
                        }
                    }
                }
                let rc_a = if use_batch_tree_conv_a {
                    let sf = self.spark_fast.as_ref().unwrap();
                    let dst_a = sf.batch_conv_verify_ptr(eff_idx as i32, 2);
                    sf.batch_tree_conv1d_static_bf16(
                        self.scratch.multi_attn_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.attn_sconv.as_ptr(),
                        self.scratch.proj_out.as_ptr(),
                        self.scratch.attn_conv_out.as_ptr() as *mut std::ffi::c_void,
                        dst_a,
                        num_seqs as i32,
                        h_dim,
                        stream,
                    )
                } else if let Some(f_sc_2d) = self.weights.lib.short_conv1d_tiled_varlen_bf16 {
                    f_sc_2d(
                        self.scratch.multi_attn_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.attn_sconv.as_ptr(),
                        self.scratch.proj_out.as_ptr(),
                        self.scratch.attn_conv_out.as_ptr() as *mut std::ffi::c_void,
                        std::ptr::null_mut(),
                        num_seqs as i32,
                        max_q_body as i32,
                        h_dim,
                        k_conv,
                        stream,
                    )
                } else {
                    let Some(f_sc_var) = self.weights.lib.short_conv1d_varlen_bf16 else {
                        return Err("spark_plug_short_conv1d_varlen_bf16 missing in kernel .so".into());
                    };
                    f_sc_var(
                        self.scratch.multi_attn_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.attn_sconv.as_ptr(),
                        self.scratch.proj_out.as_ptr(),
                        self.scratch.attn_conv_out.as_ptr() as *mut std::ffi::c_void,
                        num_seqs as i32,
                        h_dim,
                        k_conv,
                        stream,
                    )
                };
                if rc_a != 0 {
                    return Err(format!("short_conv1d_varlen_bf16 (attn) failed rc={}", rc_a));
                }
                if mirror_last_prefill_pass {
                    for extra_p in passes..self.weights.num_passes {
                        let extra_eff = core_start + extra_p * core_len + (layer_idx - core_start);
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.multi_attn_conv[extra_eff].as_mut_ptr(),
                            self.scratch.multi_attn_conv[eff_idx].as_ptr(),
                            self.scratch.multi_attn_conv[eff_idx].bytes,
                            stream,
                        );
                        if num_conv_bounds > 0 && extra_eff < self.conv_snap_attn.len() {
                            (self.weights.lib.cuda_d2d)(
                                self.conv_snap_attn[extra_eff].as_mut_ptr(),
                                self.conv_snap_attn[eff_idx].as_ptr(),
                                self.conv_snap_attn[eff_idx].bytes,
                                stream,
                            );
                        }
                    }
                }
            }

            let use_f32in_mlp = !use_graph
                && t_pad > 512
                && t_pad <= 16384
                && max_q_body > 16
                && (num_conv_bounds == 0 || self.weights.lib.capture_conv_boundaries_f32in_bf16.is_some())
                && !self.save_batch_verify_conv
                && !self.active_lora_plan.has_active_lora
                && k_conv == 4
                && h_usize == 2304
                && self.weights.lib.short_conv1d_residual_add_tiled_varlen_f32in_bf16.is_some()
                && self.spark_fast.as_ref().is_some_and(|sf| sf.has_fast_moe && !sf.bmoe_acc_ptr().is_null())
                && std::env::var("SPARK_PLUG_PF_SKIP_F32_TO_BF16").ok().as_deref() != Some("0")
                && std::env::var("SPARK_PLUG_PREFILL_MOE_DET").ok().as_deref() != Some("1");
            // Piecewise PostAttnMlp(v_idx)
            if use_graph {
                let key = PiecewiseGraphKey {
                    passes,
                    t_pad,
                    visit_idx: v_idx,
                    seg: PiecewiseSeg::PostAttnMlp,
                    run_loopcd: eff_loopcd,
                    gate_fused: false,
                    batched_fp8,
                };
                if !self.piecewise_graphs.contains_key(&key) {
                    let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(stream) };
                    if rc_b != 0 {
                        return Err(format!("piecewise begin_capture PostAttnMlp failed rc={}", rc_b));
                    }
                    self.enqueue_visit_post_attn_mlp(t_pad, layer_idx, pass_idx, num_blocks, false, stream)?;
                    let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                    let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
                    if rc_e != 0 || gexec.is_null() {
                        return Err(format!("piecewise end_capture PostAttnMlp failed rc={}", rc_e));
                    }
                    self.piecewise_graphs.insert(key, CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec });
                }
                self.piecewise_graphs[&key].launch(stream)?;
            } else {
                self.enqueue_visit_post_attn_mlp(t_pad, layer_idx, pass_idx, num_blocks, use_f32in_mlp, stream)?;
            }

            // Eager mlp_sconv varlen + stack update
            if first {
                num_blocks += 1;
            }
            let dst_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *mut std::ffi::c_void;
            let p_mlp = if first { std::ptr::null() } else { partial_ptr };
            unsafe {
                if num_conv_bounds > 0 && eff_idx < self.conv_snap_mlp.len() {
                    let (f_cap, cap_in_ptr) = if use_f32in_mlp {
                        (
                            self.weights.lib.capture_conv_boundaries_f32in_bf16.unwrap(),
                            self.spark_fast.as_ref().unwrap().bmoe_acc_ptr() as *const std::ffi::c_void,
                        )
                    } else {
                        let Some(f_cap) = self.weights.lib.capture_conv_boundaries_bf16 else {
                            return Err("spark_plug_capture_conv_boundaries_bf16 missing in kernel .so".into());
                        };
                        (f_cap, self.scratch.moe_out.as_ptr())
                    };
                    let rc_cm = f_cap(
                        self.scratch.multi_mlp_conv[eff_idx].as_ptr(),
                        cap_in_ptr,
                        self.conv_snap_mlp[eff_idx].as_mut_ptr(),
                        self.scratch.d_cap_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_cap_rel_ends.as_ptr() as *const i32,
                        self.scratch.d_cap_slot_ids.as_ptr() as *const i32,
                        self.scratch.d_cap_slabs.as_ptr() as *const i32,
                        num_conv_bounds as i32,
                        h_dim,
                        k_conv,
                        stream,
                    );
                    if rc_cm != 0 {
                        return Err(format!("capture_conv_boundaries (mlp) failed rc={}", rc_cm));
                    }
                }
                let use_batch_tree_conv_m = self.save_batch_verify_conv
                    && max_q_body <= 16
                    && num_seqs <= 16
                    && t_total <= 256
                    && k_conv == 4
                    && !use_f32in_mlp
                    && self.spark_fast.as_ref().is_some_and(|sf| sf.has_batch_tree_conv());
                if self.save_batch_verify_conv && t_total <= 256 && !use_batch_tree_conv_m {
                    if let Some(ref sf) = self.spark_fast {
                        let dst_m = sf.batch_conv_verify_ptr(eff_idx as i32, 3);
                        if !dst_m.is_null() {
                            (self.weights.lib.cuda_d2d)(dst_m, self.scratch.moe_out.as_ptr(), t_body * h_usize * 2, stream);
                        }
                    }
                }
                let rc_m = if use_batch_tree_conv_m {
                    let sf = self.spark_fast.as_ref().unwrap();
                    let dst_m = sf.batch_conv_verify_ptr(eff_idx as i32, 3);
                    sf.batch_tree_conv1d_residual_add_bf16(
                        self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.mlp_sconv.as_ptr(),
                        self.scratch.moe_out.as_ptr(),
                        self.scratch.attn_conv_out.as_ptr(),
                        p_mlp,
                        dst_ptr,
                        dst_m,
                        num_seqs as i32,
                        h_dim,
                        stream,
                    )
                } else if use_f32in_mlp {
                    let f_f32 = self.weights.lib.short_conv1d_residual_add_tiled_varlen_f32in_bf16.unwrap();
                    let acc_ptr = self.spark_fast.as_ref().unwrap().bmoe_acc_ptr() as *const std::ffi::c_void;
                    f_f32(
                        self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.mlp_sconv.as_ptr(),
                        acc_ptr,
                        self.scratch.attn_conv_out.as_ptr(),
                        p_mlp,
                        dst_ptr,
                        num_seqs as i32,
                        max_q_body as i32,
                        h_dim,
                        k_conv,
                        stream,
                    )
                } else if let Some(f_ra_2d) = self.weights.lib.short_conv1d_residual_add_tiled_varlen_bf16 {
                    f_ra_2d(
                        self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.mlp_sconv.as_ptr(),
                        self.scratch.moe_out.as_ptr(),
                        self.scratch.attn_conv_out.as_ptr(),
                        p_mlp,
                        dst_ptr,
                        num_seqs as i32,
                        max_q_body as i32,
                        h_dim,
                        k_conv,
                        stream,
                    )
                } else {
                    let Some(f_ra_var) = self.weights.lib.short_conv1d_residual_add_varlen_bf16 else {
                        return Err("spark_plug_short_conv1d_residual_add_varlen_bf16 missing in kernel .so".into());
                    };
                    f_ra_var(
                        self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.mlp_sconv.as_ptr(),
                        self.scratch.moe_out.as_ptr(),
                        self.scratch.attn_conv_out.as_ptr(),
                        p_mlp,
                        dst_ptr,
                        num_seqs as i32,
                        h_dim,
                        k_conv,
                        stream,
                    )
                };
                if rc_m != 0 {
                    return Err(format!("short_conv1d_residual_add_varlen_bf16 (mlp) failed rc={}", rc_m));
                }
                if mirror_last_prefill_pass {
                    for extra_p in passes..self.weights.num_passes {
                        let extra_eff = core_start + extra_p * core_len + (layer_idx - core_start);
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.multi_mlp_conv[extra_eff].as_mut_ptr(),
                            self.scratch.multi_mlp_conv[eff_idx].as_ptr(),
                            self.scratch.multi_mlp_conv[eff_idx].bytes,
                            stream,
                        );
                        if num_conv_bounds > 0 && extra_eff < self.conv_snap_mlp.len() {
                            (self.weights.lib.cuda_d2d)(
                                self.conv_snap_mlp[extra_eff].as_mut_ptr(),
                                self.conv_snap_mlp[eff_idx].as_ptr(),
                                self.conv_snap_mlp[eff_idx].bytes,
                                stream,
                            );
                        }
                    }
                }
            }
            if is_p1_coda && layer_idx + 1 == self.weights.layers.len() {
                unsafe {
                    if compute_logits && !output_tok_indices.is_empty() {
                        let last_p1 = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes)
                            as *const std::ffi::c_void;
                        (self.weights.lib.attn_res_mix_norm_bf16_batch)(
                            self.scratch.stack.as_ptr(),
                            last_p1,
                            std::ptr::null(),
                            self.weights.attn_res_output_query.as_ptr() as *const f32,
                            self.weights.final_norm.as_ptr(),
                            self.scratch.final_h.as_mut_ptr(),
                            num_blocks as i32,
                            t_pad as i32,
                            h_dim,
                            eps,
                            stream,
                        );
                        let row_bytes = h_usize * 2;
                        let out_n = output_tok_indices.len();
                        for (dst_r, &src_t) in output_tok_indices.iter().enumerate() {
                            let dst_ptr = (self.scratch.output_h.as_mut_ptr() as *mut u8)
                                .add(dst_r * row_bytes)
                                as *mut std::ffi::c_void;
                            let src_ptr = (self.scratch.final_h.as_ptr() as *const u8)
                                .add(src_t * row_bytes)
                                as *const std::ffi::c_void;
                            (self.weights.lib.cuda_d2d)(dst_ptr, src_ptr, row_bytes, stream);
                        }
                        self.weights.lm_head.forward(
                            &self.weights.lib,
                            self.scratch.output_h.as_ptr(),
                            self.scratch.loopcd_logits_p1.as_mut_ptr(),
                            self.scratch.gemm_act_q.as_ptr() as *mut std::ffi::c_void,
                            self.scratch.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                            std::ptr::null_mut(),
                            out_n,
                            unpadded_vocab_i32 as usize,
                            Some(&self.lm_head_schedule),
                            stream,
                        )?;
                        self.apply_linear_lora(
                            LoRAModuleKey { layer: None, projection: LoRAProjection::Unembed },
                            self.scratch.output_h.as_ptr(),
                            self.scratch.loopcd_logits_p1.as_ptr() as *mut std::ffi::c_void,
                            out_n,
                            h_usize,
                            unpadded_vocab_i32 as usize,
                            true,
                            stream,
                        )?;
                    }
                    for c in 0..coda_len {
                        let ce = coda_eff_start + c;
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.multi_k_conv[ce].as_mut_ptr(),
                            self.scratch.loopcd_multi_k_conv[c].as_ptr(),
                            self.scratch.multi_k_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.multi_v_conv[ce].as_mut_ptr(),
                            self.scratch.loopcd_multi_v_conv[c].as_ptr(),
                            self.scratch.multi_v_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.multi_attn_conv[ce].as_mut_ptr(),
                            self.scratch.loopcd_multi_attn_conv[c].as_ptr(),
                            self.scratch.multi_attn_conv[ce].bytes,
                            stream,
                        );
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.multi_mlp_conv[ce].as_mut_ptr(),
                            self.scratch.loopcd_multi_mlp_conv[c].as_ptr(),
                            self.scratch.multi_mlp_conv[ce].bytes,
                            stream,
                        );
                    }
                    num_blocks = prelude_blocks;
                    let dst = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes)
                        as *mut std::ffi::c_void;
                    (self.weights.lib.cuda_d2d)(
                        dst,
                        self.scratch.prelude_partial.as_ptr(),
                        th_bytes,
                        stream,
                    );
                }
            }
        }


        if !compute_logits && !capture_dspark {
            return Ok(());
        }

        // Segment OutputHeadNorm (piecewise graph #100)
        let last_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
        if use_graph {
            let key = PiecewiseGraphKey {
                passes,
                t_pad,
                visit_idx: num_blocks,
                seg: PiecewiseSeg::OutputHeadNorm,
                run_loopcd: eff_loopcd,
                gate_fused: false,
                batched_fp8,
            };
            if !self.piecewise_graphs.contains_key(&key) {
                let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(stream) };
                if rc_b != 0 {
                    return Err(format!("piecewise begin_capture OutputHeadNorm failed rc={}", rc_b));
                }
                unsafe {
                    (self.weights.lib.attn_res_mix_norm_bf16_batch)(
                        self.scratch.stack.as_ptr(),
                        last_ptr,
                        std::ptr::null(),
                        self.weights.attn_res_output_query.as_ptr() as *const f32,
                        self.weights.final_norm.as_ptr(),
                        self.scratch.final_h.as_ptr() as *mut std::ffi::c_void,
                        num_blocks as i32,
                        t_pad as i32,
                        h_dim,
                        eps,
                        stream,
                    );
                }
                let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
                if rc_e != 0 || gexec.is_null() {
                    return Err(format!("piecewise end_capture OutputHeadNorm failed rc={}", rc_e));
                }
                self.piecewise_graphs.insert(key, CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec });
            }
            self.piecewise_graphs[&key].launch(stream)?;
        } else {
            unsafe {
                (self.weights.lib.attn_res_mix_norm_bf16_batch)(
                    self.scratch.stack.as_ptr(),
                    last_ptr,
                    std::ptr::null(),
                    self.weights.attn_res_output_query.as_ptr() as *const f32,
                    self.weights.final_norm.as_ptr(),
                    self.scratch.final_h.as_ptr() as *mut std::ffi::c_void,
                    num_blocks as i32,
                    t_pad as i32,
                    h_dim,
                    eps,
                    stream,
                );
            }
        }

        if capture_dspark {
            let aux_bytes = t_body * h_usize * 2;
            unsafe {
                (self.weights.lib.cuda_d2d)(
                    self.scratch.aux[3].as_mut_ptr(),
                    self.scratch.final_h.as_ptr(),
                    aux_bytes,
                    stream,
                );
            }
        }
                } // end if !replayed_full_varlen
        if capturing_full {
            let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
            let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
            if rc_e != 0 || gexec.is_null() {
                return Err(format!("full_varlen end_capture failed rc={}", rc_e));
            }
            let cg = CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec };
            cg.launch(stream)?;
            self.full_varlen_graphs.insert(full_key, cg);
        }
        if use_moe_padx {
            if let Some(ref sf) = self.spark_fast {
                unsafe { sf.moe_set_active_t(0, stream); }
            }
        }
        if !compute_logits || output_tok_indices.is_empty() {
            return Ok(());
        }

        // Gather only rows needing logits (`output_tok_indices`) into `output_h` (zero-copy if contiguous 0..out_n!)
        let row_bytes = h_usize * 2;
        let out_n = output_tok_indices.len();
        let contiguous_prefix = output_tok_indices.iter().enumerate().all(|(i, &src_t)| i == src_t);
        unsafe {
            let lm_in_ptr = if contiguous_prefix {
                self.scratch.final_h.as_ptr()
            } else {
                for (dst_r, &src_t) in output_tok_indices.iter().enumerate() {
                    let dst_ptr = (self.scratch.output_h.as_mut_ptr() as *mut u8).add(dst_r * row_bytes)
                        as *mut std::ffi::c_void;
                    let src_ptr = (self.scratch.final_h.as_ptr() as *const u8).add(src_t * row_bytes)
                        as *const std::ffi::c_void;
                    (self.weights.lib.cuda_d2d)(dst_ptr, src_ptr, row_bytes, stream);
                }
                self.scratch.output_h.as_ptr()
            };
            let mut used_affq4 = false;
            if !used_affq4 && self.use_varlen_affq4_greedy && self.allow_varlen_direct_argmax && out_n <= 64 && !self.active_lora_plan.has_active_lora {
                if let (Some(f_am), Some(bw)) = (self.weights.lib.affq4_greedy_argmax_bf16, self.weights.lm_head.bf16_weight()) {
                    let rc_am = f_am(
                        bw.as_ptr(),
                        lm_in_ptr,
                        self.scratch.d_spec_best_idx.as_mut_ptr() as *mut i32,
                        out_n as i32,
                        self.weights.unpadded_vocab_size as i32,
                        h_dim,
                        self.weights.lm_head.logit_softcap,
                        stream,
                    );
                    if rc_am == 0 {
                        used_affq4 = true;
                        self.used_direct_affq4_argmax = true;
                    }
                }
            }
            if !used_affq4 && self.use_varlen_affq4_greedy && out_n <= 64 && !self.active_lora_plan.has_active_lora {
                if let (Some(f_q4), Some(bw)) = (self.weights.lib.affq4_greedy_logits_bf16, self.weights.lm_head.bf16_weight()) {
                    let rc_q4 = f_q4(
                        bw.as_ptr(),
                        lm_in_ptr,
                        self.scratch.logits.as_mut_ptr(),
                        out_n as i32,
                        self.weights.unpadded_vocab_size as i32,
                        self.weights.unpadded_vocab_size as i32,
                        h_dim,
                        self.weights.lm_head.logit_softcap,
                        stream,
                    );
                    if rc_q4 == 0 {
                        used_affq4 = true;
                    }
                }
            }
            if !used_affq4 {
                self.weights.lm_head.forward(
                    &self.weights.lib,
                    lm_in_ptr,
                    self.scratch.logits.as_mut_ptr(),
                    self.scratch.gemm_act_q.as_ptr() as *mut std::ffi::c_void,
                    self.scratch.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                    std::ptr::null_mut(),
                    out_n,
                    self.weights.unpadded_vocab_size,
                    Some(&self.lm_head_schedule),
                    stream,
                )?;
            }
            self.apply_linear_lora(
                LoRAModuleKey { layer: None, projection: LoRAProjection::Unembed },
                lm_in_ptr,
                self.scratch.logits.as_ptr() as *mut std::ffi::c_void,
                out_n,
                h_usize,
                self.weights.unpadded_vocab_size,
                true,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_single_seq_graph_body(
        &self,
        t_len: usize,
        passes: usize,
        output_tok_indices: &[usize],
        capture_dspark: bool,
        compute_logits: bool,
        use_affq4_greedy: bool,
        direct_argmax: bool,
        stream: *mut std::ffi::c_void,
    ) -> Result<bool, String> {
        self.set_batched_fp8_mode(false);
        self.enqueue_token_embed(t_len, stream)?;
        let tc = &self.weights.config.text_config;
        let h_usize = tc.hidden_size;
        let h_dim = h_usize as i32;
        let th_bytes = t_len * h_usize * 2;
        let t_i32 = t_len as i32;
        let n_heads = tc.num_attention_heads as i32;
        let n_kv_heads = tc.num_key_value_heads as i32;
        let head_dim = tc.head_dim as i32;
        let d_rel = tc.d_rel as i32;
        let rel_extent = tc.rel_extent as i32;
        let k_conv = tc.sconv_kernel_size.max(1) as i32;
        let qk_clip = tc.qk_l2_clip_threshold;
        let rel_clip = tc.rel_l2_clip_threshold;
        let eps = tc.rms_norm_eps;
        let ar_block_size = tc.n_layers_per_attn_res_block.max(1);
        let core_start = tc.loop_config.as_ref().map(|lc| lc.core_start).unwrap_or(0);
        let core_end = tc.loop_config.as_ref().map(|lc| lc.core_end).unwrap_or(0);

        let visits = self.weights.build_visits(passes, false);
        let mut num_blocks = 0usize;
        let mut prelude_blocks = 0usize;

        for &(layer_idx, pass_idx, eff_idx, is_p1_coda) in &visits {
            let first = layer_idx % ar_block_size == 0;
            if core_end > core_start && layer_idx == core_start && !is_p1_coda {
                unsafe {
                    if pass_idx == 0 {
                        prelude_blocks = num_blocks;
                        let src = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(self.scratch.prelude_partial.as_ptr() as *mut std::ffi::c_void, src, th_bytes, stream);
                    } else {
                        let b0_src = (self.scratch.stack.as_ptr() as usize + (prelude_blocks + 1) * th_bytes) as *const std::ffi::c_void;
                        let b1_src = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
                        let b0_dst = self.scratch.bank.as_ptr() as *mut std::ffi::c_void;
                        let b1_dst = (self.scratch.bank.as_ptr() as usize + th_bytes) as *mut std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(b0_dst, b0_src, th_bytes, stream);
                        (self.weights.lib.cuda_d2d)(b1_dst, b1_src, th_bytes, stream);
                        num_blocks = prelude_blocks;
                        let dst = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *mut std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(dst, self.scratch.prelude_partial.as_ptr(), th_bytes, stream);
                    }
                }
            }
            let partial_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
            if capture_dspark {
                if let Some(aux_slot) = self
                    .weights
                    .mtp_config
                    .target_layer_ids
                    .iter()
                    .take(3)
                    .position(|&id| id == eff_idx)
                {
                    unsafe {
                        (self.weights.lib.cuda_d2d)(
                            self.scratch.aux[aux_slot].as_ptr() as *mut std::ffi::c_void,
                            partial_ptr,
                            th_bytes,
                            stream,
                        );
                    }
                }
                if self.dflash2.as_ref().is_some_and(|df| df.is_8tap()) {
                    const EXTRA_TAPS: [usize; 4] = [11, 17, 29, 35];
                    if let Some(ex_slot) = EXTRA_TAPS.iter().position(|&id| id == eff_idx) {
                        unsafe {
                            (self.weights.lib.cuda_d2d)(
                                self.scratch.aux_extra[ex_slot].as_ptr() as *mut std::ffi::c_void,
                                partial_ptr,
                                th_bytes,
                                stream,
                            );
                        }
                    }
                }
            }

            self.enqueue_visit_pre_attn(t_len, layer_idx, pass_idx, eff_idx, is_p1_coda, num_blocks, prelude_blocks, stream)?;

            let lw = &self.weights.layers[layer_idx];
            let save_verify_conv = capture_dspark && compute_logits && t_len <= 256;
            let use_spark_tree_conv = t_len <= 16 && k_conv == 4 && self.spark_fast.is_some();
            unsafe {
                if use_spark_tree_conv {
                    let sf = self.spark_fast.as_ref().unwrap();
                    let save_k = if save_verify_conv { self.scratch.verify_k_x[eff_idx].as_ptr() as *mut std::ffi::c_void } else { std::ptr::null_mut() };
                    let save_v = if save_verify_conv { self.scratch.verify_v_x[eff_idx].as_ptr() as *mut std::ffi::c_void } else { std::ptr::null_mut() };
                    if lw.k_sconv_dyn.is_some() {
                        sf.tree_conv1d_dyn_bf16(
                            self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            lw.k_sconv.as_ptr(),
                            self.scratch.k_dyn.as_ptr(),
                            self.scratch.k.as_ptr(),
                            self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                            save_k, t_i32, n_kv_heads * head_dim, head_dim, stream,
                        );
                        sf.tree_conv1d_dyn_bf16(
                            self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            lw.v_sconv.as_ptr(),
                            self.scratch.v_dyn.as_ptr(),
                            self.scratch.v.as_ptr(),
                            self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                            save_v, t_i32, n_kv_heads * head_dim, head_dim, stream,
                        );
                    } else {
                        sf.tree_conv1d_static_bf16(
                            self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            lw.k_sconv.as_ptr(),
                            self.scratch.k.as_ptr(),
                            self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                            save_k, t_i32, n_kv_heads * head_dim, stream,
                        );
                        sf.tree_conv1d_static_bf16(
                            self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            lw.v_sconv.as_ptr(),
                            self.scratch.v.as_ptr(),
                            self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                            save_v, t_i32, n_kv_heads * head_dim, stream,
                        );
                    }
                } else {
                    if save_verify_conv {
                        let kv_bytes = t_len * (n_kv_heads * head_dim) as usize * 2;
                        (self.weights.lib.cuda_d2d)(self.scratch.verify_k_x[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.k.as_ptr(), kv_bytes, stream);
                        (self.weights.lib.cuda_d2d)(self.scratch.verify_v_x[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.v.as_ptr(), kv_bytes, stream);
                    }
                    if lw.k_sconv_dyn.is_some() && self.spark_fast.is_some() {
                    let sf = self.spark_fast.as_ref().unwrap();
                    sf.short_conv1d_dyn_varlen_bf16(
                        self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.k_sconv.as_ptr(),
                        self.scratch.k_dyn.as_ptr(),
                        self.scratch.k.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        1, n_kv_heads * head_dim, head_dim, k_conv, stream,
                    );
                    sf.short_conv1d_dyn_varlen_bf16(
                        self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.v_sconv.as_ptr(),
                        self.scratch.v_dyn.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        1, n_kv_heads * head_dim, head_dim, k_conv, stream,
                    );
                } else if let Some(f_sc_2d) = self.weights.lib.short_conv1d_tiled_varlen_bf16 {
                    f_sc_2d(
                        self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.k_sconv.as_ptr(),
                        self.scratch.k.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.conv_tmp.as_ptr() as *mut std::ffi::c_void,
                        1,
                        t_i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                    f_sc_2d(
                        self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.v_sconv.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.conv_tmp.as_ptr() as *mut std::ffi::c_void,
                        1,
                        t_i32,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                } else {
                    let Some(f_sc_var) = self.weights.lib.short_conv1d_varlen_bf16 else {
                        return Err("spark_plug_short_conv1d_varlen_bf16 missing in kernel .so".into());
                    };
                    f_sc_var(
                        self.scratch.multi_k_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.k_sconv.as_ptr(),
                        self.scratch.k.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        1,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                    f_sc_var(
                        self.scratch.multi_v_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.v_sconv.as_ptr(),
                        self.scratch.v.as_ptr(),
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        1,
                        n_kv_heads * head_dim,
                        k_conv,
                        stream,
                    );
                }
                }
                if let Some(f_qcn) = self.weights.lib.qkv_clip_norm_fused_batch_bf16 {
                    f_qcn(
                        self.scratch.q.as_ptr() as *mut std::ffi::c_void,
                        lw.q_l2_scale.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.r.as_ptr() as *mut std::ffi::c_void,
                        lw.rel_l2_scale.as_ptr(),
                        t_i32, n_heads, n_kv_heads, head_dim, d_rel, qk_clip, rel_clip, tc.rms_norm_eps, stream,
                    );
                } else {
                    (self.weights.lib.qkv_clip_norm_batch_bf16)(
                        self.scratch.q.as_ptr() as *mut std::ffi::c_void,
                        lw.q_l2_scale.as_ptr(),
                        self.scratch.k.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.v.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.r.as_ptr() as *mut std::ffi::c_void,
                        lw.rel_l2_scale.as_ptr(),
                        t_i32, n_heads, n_kv_heads, head_dim, d_rel, qk_clip, rel_clip, stream,
                    );
                }
                let single_plan = if lw.is_local { &self.prefill_plan_swa } else { &self.prefill_plan_global };
                if !single_plan.supports_inline_rel_bias {
                    (self.weights.lib.rel_bias_batch_bf16)(
                        self.scratch.r.as_ptr(),
                        lw.rel_logits_proj.as_ptr(),
                        self.scratch.rel_bias_f32.as_ptr() as *mut f32,
                        t_i32, n_heads, d_rel, rel_extent, stream,
                    );
                }
            }
            self.write_kv_varlen_layer(eff_idx, lw.is_local, t_i32, stream)?;
            let used_spark_attn_fused = if t_len >= 1
                && t_len <= 256
                && self.kv_dtype == KvCacheDtype::Bf16
                && n_heads == 24
                && n_kv_heads == 8
                && head_dim == 128
                && d_rel == 16
                && rel_extent == 1024
                && self.kv_block_tokens == 16
                && lw.wo.kind.is_bf16()
                && !self.has_any_lora_in_layer(layer_idx, &[LoRAProjection::AttnO])
            {
                if let Some(ref sf) = self.spark_fast.as_ref().filter(|s| s.has_pico12) {
                    let bt_ptr = self.group_bt_ptr(eff_idx);
                    let swa = if lw.is_local { tc.sliding_window_size as i32 } else { 0 };
                    let scale = 1.0f32 / (head_dim as f32).sqrt();
                    let rc_a = unsafe {
                        sf.paged_gqa3_attn_d128(
                            layer_idx as i32,
                            self.scratch.q.as_ptr(),
                            self.k_caches[eff_idx].as_ptr(),
                            self.v_caches[eff_idx].as_ptr(),
                            bt_ptr,
                            self.scratch.d_varlen_kv_lens.as_ptr() as *const i32,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            self.scratch.r.as_ptr(),
                            self.scratch.sink_f32.as_ptr() as *const f32,
                            self.scratch.gate.as_ptr(),
                            self.scratch.attn_out.as_ptr() as *mut std::ffi::c_void,
                            t_i32,
                            self.max_blocks_per_seq as i32,
                            swa,
                            tc.log_scaling_n_floor as i32,
                            tc.log_scaling_alpha,
                            scale,
                            stream,
                        )
                    };
                    if rc_a == 0 {
                        let rc_wo = if t_len <= 32 {
                            unsafe {
                                sf.pico12_wo_bf16(
                                    layer_idx as i32,
                                    self.scratch.attn_out.as_ptr(),
                                    std::ptr::null(),
                                    self.scratch.proj_out.as_ptr() as *mut std::ffi::c_void,
                                    t_i32,
                                    stream,
                                )
                            }
                        } else {
                            -1
                        };
                        if rc_wo != 0 {
                            self.enqueue_visit_post_attn_o(t_len, layer_idx, true, stream)?;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !used_spark_attn_fused {
                let gf_t = self.paged_gqa_varlen_layer(layer_idx, eff_idx, lw.is_local, 1, t_i32, None, stream)?;
                self.enqueue_visit_post_attn_o(t_len, layer_idx, gf_t, stream)?;
            }

            unsafe {
                if use_spark_tree_conv {
                    let sf = self.spark_fast.as_ref().unwrap();
                    let save_a = if save_verify_conv { self.scratch.verify_attn_x[eff_idx].as_ptr() as *mut std::ffi::c_void } else { std::ptr::null_mut() };
                    sf.tree_conv1d_static_bf16(
                        self.scratch.multi_attn_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.attn_sconv.as_ptr(),
                        self.scratch.proj_out.as_ptr(),
                        self.scratch.attn_conv_out.as_ptr() as *mut std::ffi::c_void,
                        save_a, t_i32, h_dim, stream,
                    );
                } else {
                    if save_verify_conv {
                        (self.weights.lib.cuda_d2d)(self.scratch.verify_attn_x[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.proj_out.as_ptr(), th_bytes, stream);
                    }
                    if let Some(f_sc_2d) = self.weights.lib.short_conv1d_tiled_varlen_bf16 {
                        f_sc_2d(
                            self.scratch.multi_attn_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            lw.attn_sconv.as_ptr(),
                            self.scratch.proj_out.as_ptr(),
                            self.scratch.attn_conv_out.as_ptr() as *mut std::ffi::c_void,
                            std::ptr::null_mut(),
                            1,
                            t_i32,
                            h_dim,
                            k_conv,
                            stream,
                        );
                    } else {
                        let Some(f_sc_var) = self.weights.lib.short_conv1d_varlen_bf16 else {
                            return Err("spark_plug_short_conv1d_varlen_bf16 missing in kernel .so".into());
                        };
                        f_sc_var(
                            self.scratch.multi_attn_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            lw.attn_sconv.as_ptr(),
                            self.scratch.proj_out.as_ptr(),
                            self.scratch.attn_conv_out.as_ptr() as *mut std::ffi::c_void,
                            1,
                            h_dim,
                            k_conv,
                            stream,
                        );
                    }
                }
            }
            self.enqueue_visit_post_attn_mlp(t_len, layer_idx, pass_idx, num_blocks, false, stream)?;
            if first {
                num_blocks += 1;
            }
            let dst_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *mut std::ffi::c_void;
            let p_mlp = if first { std::ptr::null() } else { partial_ptr };
            unsafe {
                if use_spark_tree_conv {
                    let sf = self.spark_fast.as_ref().unwrap();
                    let save_m = if save_verify_conv { self.scratch.verify_mlp_x[eff_idx].as_ptr() as *mut std::ffi::c_void } else { std::ptr::null_mut() };
                    sf.tree_conv1d_residual_add_bf16(
                        self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                        lw.mlp_sconv.as_ptr(),
                        self.scratch.moe_out.as_ptr(),
                        self.scratch.attn_conv_out.as_ptr(),
                        p_mlp,
                        dst_ptr,
                        save_m,
                        t_i32, h_dim, stream,
                    );
                } else {
                    if save_verify_conv {
                        (self.weights.lib.cuda_d2d)(self.scratch.verify_mlp_x[eff_idx].as_ptr() as *mut std::ffi::c_void, self.scratch.moe_out.as_ptr(), th_bytes, stream);
                    }
                    if let Some(f_ra_2d) = self.weights.lib.short_conv1d_residual_add_tiled_varlen_bf16 {
                        f_ra_2d(
                            self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            lw.mlp_sconv.as_ptr(),
                            self.scratch.moe_out.as_ptr(),
                            self.scratch.attn_conv_out.as_ptr(),
                            p_mlp,
                            dst_ptr,
                            1,
                            t_i32,
                            h_dim,
                            k_conv,
                            stream,
                        );
                    } else {
                        let Some(f_ra_var) = self.weights.lib.short_conv1d_residual_add_varlen_bf16 else {
                            return Err("spark_plug_short_conv1d_residual_add_varlen_bf16 missing in kernel .so".into());
                        };
                        f_ra_var(
                            self.scratch.multi_mlp_conv[eff_idx].as_ptr() as *mut std::ffi::c_void,
                            self.scratch.d_varlen_seq_starts.as_ptr() as *const i32,
                            self.scratch.d_varlen_seq_slots.as_ptr() as *const i32,
                            lw.mlp_sconv.as_ptr(),
                            self.scratch.moe_out.as_ptr(),
                            self.scratch.attn_conv_out.as_ptr(),
                            p_mlp,
                            dst_ptr,
                            1,
                            h_dim,
                            k_conv,
                            stream,
                        );
                    }
                }
            }
        }

        if !compute_logits && !capture_dspark {
            return Ok(false);
        }
        let last_ptr = (self.scratch.stack.as_ptr() as usize + num_blocks * th_bytes) as *const std::ffi::c_void;
        unsafe {
            (self.weights.lib.attn_res_mix_norm_bf16_batch)(
                self.scratch.stack.as_ptr(),
                last_ptr,
                std::ptr::null(),
                self.weights.attn_res_output_query.as_ptr() as *const f32,
                self.weights.final_norm.as_ptr(),
                self.scratch.final_h.as_ptr() as *mut std::ffi::c_void,
                num_blocks as i32,
                t_i32,
                h_dim,
                eps,
                stream,
            );
            if capture_dspark {
                (self.weights.lib.cuda_d2d)(
                    self.scratch.aux[3].as_ptr() as *mut std::ffi::c_void,
                    self.scratch.final_h.as_ptr(),
                    th_bytes,
                    stream,
                );
            }
            if compute_logits && !output_tok_indices.is_empty() {
                let row_bytes = h_usize * 2;
                let out_n = output_tok_indices.len();
                let is_contig_head = out_n > 0
                    && output_tok_indices.iter().enumerate().all(|(i, &src_t)| src_t == i);
                let lm_in_ptr = if is_contig_head {
                    self.scratch.final_h.as_ptr()
                } else {
                    for (dst_r, &src_t) in output_tok_indices.iter().enumerate() {
                        let dst_ptr = (self.scratch.output_h.as_ptr() as *mut u8).add(dst_r * row_bytes)
                            as *mut std::ffi::c_void;
                        let src_ptr = (self.scratch.final_h.as_ptr() as *const u8).add(src_t * row_bytes)
                            as *const std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(dst_ptr, src_ptr, row_bytes, stream);
                    }
                    self.scratch.output_h.as_ptr()
                };
                let mut used_affq4 = false;
                let mut wrote_direct_argmax = false;
                let can_direct_out = direct_argmax
                    && use_affq4_greedy
                    && !self.active_lora_plan.has_active_lora
                    && out_n * 4 <= self.scratch.d_spec_best_idx.bytes;
                if !used_affq4 && can_direct_out && out_n <= 256 {
                    if let (Some(f_am), Some(bw)) = (self.weights.lib.affq4_greedy_argmax_bf16, self.weights.lm_head.bf16_weight()) {
                        let unpadded_v = self.weights.unpadded_vocab_size;
                        let mut off = 0usize;
                        let mut all_ok = true;
                        while off < out_n {
                            let chunk = (out_n - off).min(64);
                            let x_off = (lm_in_ptr as *const u8).add(off * row_bytes) as *const std::ffi::c_void;
                            let idx_off = (self.scratch.d_spec_best_idx.as_ptr() as *mut i32).add(off);
                            let rc_am = f_am(
                                bw.as_ptr(),
                                x_off,
                                idx_off,
                                chunk as i32,
                                unpadded_v as i32,
                                h_dim,
                                self.weights.lm_head.logit_softcap,
                                stream,
                            );
                            if rc_am != 0 {
                                all_ok = false;
                                break;
                            }
                            off += chunk;
                        }
                        if all_ok {
                            used_affq4 = true;
                            wrote_direct_argmax = true;
                        }
                    }
                }
                if !used_affq4 && use_affq4_greedy && out_n <= 256 && !self.active_lora_plan.has_active_lora {
                    if let (Some(f_q4), Some(bw)) = (self.weights.lib.affq4_greedy_logits_bf16, self.weights.lm_head.bf16_weight()) {
                        let unpadded_v = self.weights.unpadded_vocab_size;
                        let mut off = 0usize;
                        let mut all_ok = true;
                        while off < out_n {
                            let chunk = (out_n - off).min(64);
                            let x_off = (lm_in_ptr as *const u8).add(off * row_bytes) as *const std::ffi::c_void;
                            let l_off = (self.scratch.logits.as_ptr() as *mut u8).add(off * unpadded_v * 2) as *mut std::ffi::c_void;
                            let rc_q4 = f_q4(
                                bw.as_ptr(),
                                x_off,
                                l_off,
                                chunk as i32,
                                unpadded_v as i32,
                                unpadded_v as i32,
                                h_dim,
                                self.weights.lm_head.logit_softcap,
                                stream,
                            );
                            if rc_q4 != 0 {
                                all_ok = false;
                                break;
                            }
                            off += chunk;
                        }
                        if all_ok {
                            used_affq4 = true;
                        }
                    }
                }
                if !used_affq4 {
                    self.weights.lm_head.forward(
                        &self.weights.lib,
                        lm_in_ptr,
                        self.scratch.logits.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.gemm_act_q.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                        std::ptr::null_mut(),
                        out_n,
                        self.weights.unpadded_vocab_size,
                        Some(&self.lm_head_schedule),
                        stream,
                    )?;
                }
                if !wrote_direct_argmax {
                    self.apply_linear_lora(
                        LoRAModuleKey { layer: None, projection: LoRAProjection::Unembed },
                        self.scratch.output_h.as_ptr(),
                        self.scratch.logits.as_ptr() as *mut std::ffi::c_void,
                        out_n,
                        h_usize,
                        self.weights.unpadded_vocab_size,
                        true,
                        stream,
                    )?;
                }
                return Ok(wrote_direct_argmax);
            }
        }
        Ok(false)
    }

    #[inline]
    fn is_simple_greedy_row(
        ext: &ExtendedSamplingParams,
        lmod: Option<&StepLogitMod>,
        apply_loopcd: bool,
        banned_ids: &[i32],
        return_chosen_logprob: bool,
        logprobs_k: Option<u32>,
    ) -> bool {
        let has_ext = ext.repetition_penalty != 1.0
            || ext.frequency_penalty != 0.0
            || ext.presence_penalty != 0.0
            || !ext.logit_bias.is_empty()
            || !ext.bad_words_ids.is_empty();
        let mod_identity = lmod.map_or(true, |m| {
            m.mask.allowed_bitmask.is_none()
                && m.mask.banned_tokens.is_empty()
                && m.mask.logit_biases.is_empty()
                && m.penalty_entries.is_empty()
                && m.forced_token.is_none()
                && !(apply_loopcd && m.loopcd_active)
        });
        ext.temperature <= 0.0
            && !apply_loopcd
            && banned_ids.is_empty()
            && !has_ext
            && mod_identity
            && !return_chosen_logprob
            && logprobs_k.is_none()
    }

    /// Single-sequence exact prefill chunk (`T in {16, 32, 64, 128}`) or verify (`T = dspark_bsz`) graph (#101).
    #[allow(clippy::too_many_arguments)]
    fn execute_single_seq_chunk_graph(
        &mut self,
        passes: usize,
        slot_id: usize,
        tokens: &[i32],
        start_pos: i32,
        mrope_delta: i32,
        compute_logits: bool,
        is_verify: bool,
        capture_dspark: bool,
        run_loopcd: bool,
        conv_bounds: &[ConvBoundaryCapture],
    ) -> Result<Option<usize>, String> {
        self.execute_single_seq_chunk_graph_ex(
            passes, slot_id, tokens, start_pos, mrope_delta,
            compute_logits, is_verify, capture_dspark, run_loopcd, false, false, conv_bounds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_single_seq_chunk_graph_ex(
        &mut self,
        passes: usize,
        slot_id: usize,
        tokens: &[i32],
        start_pos: i32,
        mrope_delta: i32,
        compute_logits: bool,
        is_verify: bool,
        capture_dspark: bool,
        run_loopcd: bool,
        use_affq4_greedy: bool,
        direct_argmax: bool,
        conv_bounds: &[ConvBoundaryCapture],
    ) -> Result<Option<usize>, String> {
        self.used_direct_affq4_argmax = false;
        let t_len = tokens.len();
        let stream = self.stream;

        let tok_slots = vec![slot_id as i32; t_len];
        let tok_pos: Vec<i32> = (0..t_len).map(|i| start_pos + i as i32).collect();
        let seq_starts = [0i32, t_len as i32];
        let kv_lens = [start_pos + t_len as i32];
        let seq_slots = [slot_id as i32];
        let out_indices: Vec<usize> = if !compute_logits {
            Vec::new()
        } else if is_verify {
            (0..t_len).collect()
        } else {
            vec![t_len - 1]
        };

        let use_verify_graph_path = is_dspark_replay_monolithic_eligible(
            is_verify,
            capture_dspark,
            compute_logits,
            passes,
            self.weights.num_passes,
            t_len,
        );
        let can_monolithic = !run_loopcd
            && !self.active_lora_plan.has_active_lora
            && can_use_monolithic_chunk_graph(
                self.enforce_eager,
                self.kv_dtype,
                conv_bounds.is_empty(),
                true,
                self.uses_mrope_2d(),
                use_verify_graph_path,
                passes,
                self.weights.num_passes,
                &self.prefill_graph_sizes,
                t_len,
            );

        let caller_set_tree = self.pending_tree_meta_ready;
        self.pending_tree_meta_ready = false;
        if can_monolithic {
            if t_len <= 16 && !caller_set_tree {
                if let Some(ref sf) = self.spark_fast {
                    unsafe {
                        let _ = sf.set_tree_meta(false, false, t_len as i32, std::ptr::null(), std::ptr::null(), std::ptr::null(), stream);
                    }
                }
            }
            let used_fast_meta = if t_len <= 16 {
                if let Some(ref sf) = self.spark_fast {
                    unsafe {
                        sf.write_verify_meta_16(
                            tokens.as_ptr(), t_len as i32, slot_id as i32, start_pos,
                            self.scratch.token_ids.as_mut_ptr() as *mut i32,
                            self.scratch.d_varlen_tok_slots.as_mut_ptr() as *mut i32,
                            self.scratch.d_varlen_tok_pos.as_mut_ptr() as *mut i32,
                            self.scratch.d_varlen_seq_starts.as_mut_ptr() as *mut i32,
                            self.scratch.d_varlen_kv_lens.as_mut_ptr() as *mut i32,
                            self.scratch.d_varlen_seq_slots.as_mut_ptr() as *mut i32,
                            stream,
                        ) == 0
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !used_fast_meta {
                unsafe {
                    self.weights.lib.h2d_async(self.scratch.token_ids.as_mut_ptr(), tokens.as_ptr() as *const std::ffi::c_void, t_len * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_varlen_seq_starts.as_mut_ptr(), seq_starts.as_ptr() as *const std::ffi::c_void, 8, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_varlen_kv_lens.as_mut_ptr(), kv_lens.as_ptr() as *const std::ffi::c_void, 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_varlen_seq_slots.as_mut_ptr(), seq_slots.as_ptr() as *const std::ffi::c_void, 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_varlen_tok_slots.as_mut_ptr(), tok_slots.as_ptr() as *const std::ffi::c_void, t_len * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_varlen_tok_pos.as_mut_ptr(), tok_pos.as_ptr() as *const std::ffi::c_void, t_len * 4, stream)?;
                }
            }

            if use_verify_graph_path {
                let vkey = (1usize, t_len, run_loopcd, compute_logits, capture_dspark, use_affq4_greedy, direct_argmax);
                if !self.verify_graphs.contains_key(&vkey) {
                    let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(stream) };
                    if rc_b != 0 {
                        return Err(format!("verify begin_capture failed rc={}", rc_b));
                    }
                    let body_res = self.enqueue_single_seq_graph_body(
                        t_len, passes, &out_indices, capture_dspark, compute_logits, use_affq4_greedy, direct_argmax, stream,
                    );
                    let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                    let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
                    let wrote_direct = match body_res {
                        Ok(w) => w,
                        Err(e) => {
                            if !gexec.is_null() {
                                unsafe { let _ = (self.weights.lib.cuda_graph_destroy)(gexec); }
                            }
                            return Err(e);
                        }
                    };
                    if rc_e != 0 || gexec.is_null() {
                        return Err(format!("verify end_capture failed rc={}", rc_e));
                    }
                    self.verify_graphs.insert(
                        vkey,
                        (CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec }, wrote_direct),
                    );
                }
                let (ref g, wrote_direct) = self.verify_graphs[&vkey];
                g.launch(stream)?;
                self.used_direct_affq4_argmax = wrote_direct;
            } else {
                let pkey = (t_len, compute_logits && !capture_dspark, use_affq4_greedy);
                if !capture_dspark {
                    if !self.prefill_graphs.contains_key(&pkey) {
                        let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(stream) };
                        if rc_b != 0 {
                            return Err(format!("prefill begin_capture failed rc={}", rc_b));
                        }
                        let body_res = self.enqueue_single_seq_graph_body(
                            t_len, passes, &out_indices, false, compute_logits, use_affq4_greedy, false, stream,
                        );
                        let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                        let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(stream, &mut gexec) };
                        if let Err(e) = body_res {
                            if !gexec.is_null() {
                                unsafe { let _ = (self.weights.lib.cuda_graph_destroy)(gexec); }
                            }
                            return Err(e);
                        }
                        if rc_e != 0 || gexec.is_null() {
                            return Err(format!("prefill end_capture failed rc={}", rc_e));
                        }
                        self.prefill_graphs.insert(pkey, CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec });
                    }
                    self.prefill_graphs[&pkey].launch(stream)?;
                } else {
                    let wrote_direct = self.enqueue_single_seq_graph_body(
                        t_len, passes, &out_indices, true, compute_logits, use_affq4_greedy, direct_argmax, stream,
                    )?;
                    self.used_direct_affq4_argmax = wrote_direct;
                }
            }
            return Ok(if compute_logits { Some(0) } else { None });
        }

        let mrope_pos_fallback: Option<Vec<[i32; 3]>> = if self.uses_mrope_2d() {
            Some(
                (0..t_len)
                    .map(|i| {
                        let p = start_pos + i as i32 + mrope_delta;
                        [p, p, p]
                    })
                    .collect(),
            )
        } else {
            None
        };
        self.use_varlen_affq4_greedy = use_affq4_greedy
            && compute_logits
            && !out_indices.is_empty()
            && out_indices.len() <= 64
            && !run_loopcd
            && !self.active_lora_plan.has_active_lora;
        self.allow_varlen_direct_argmax = direct_argmax
            && self.use_varlen_affq4_greedy
            && out_indices.len() * 4 <= self.scratch.d_spec_best_idx.bytes;
        self.used_direct_affq4_argmax = false;
        let exec_res = self.execute_varlen_piecewise(
            passes,
            t_len,
            1,
            t_len,
            &seq_starts,
            &kv_lens,
            &seq_slots,
            &tok_slots,
            &tok_pos,
            tokens,
            &out_indices,
            conv_bounds,
            &[],
            mrope_pos_fallback.as_deref(),
            capture_dspark,
            compute_logits,
            run_loopcd,
        );
        self.use_varlen_affq4_greedy = false;
        self.allow_varlen_direct_argmax = false;
        if exec_res.is_err() || !direct_argmax {
            self.used_direct_affq4_argmax = false;
        }
        exec_res?;
        Ok(if compute_logits { Some(0) } else { None })
    }

    fn snapshot_slot_conv(&self, slot_id: usize) {
        if let Some(ref sf) = self.spark_fast {
            if unsafe { sf.conv_snapshot_all(slot_id as i32, self.stream) } == 0 {
                return;
            }
        }
        let tc = &self.weights.config.text_config;
        let k_conv = tc.sconv_kernel_size.max(1);
        let kv_cbytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
        let h_cbytes = tc.hidden_size * k_conv * 2;
        let stream = self.stream;
        unsafe {
            for e in 0..self.eff_layers {
                let k_src = (self.scratch.multi_k_conv[e].as_ptr() as *const u8).add(slot_id * kv_cbytes) as *const std::ffi::c_void;
                let v_src = (self.scratch.multi_v_conv[e].as_ptr() as *const u8).add(slot_id * kv_cbytes) as *const std::ffi::c_void;
                let a_src = (self.scratch.multi_attn_conv[e].as_ptr() as *const u8).add(slot_id * h_cbytes) as *const std::ffi::c_void;
                let m_src = (self.scratch.multi_mlp_conv[e].as_ptr() as *const u8).add(slot_id * h_cbytes) as *const std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(self.scratch.single_k_conv[e].as_ptr() as *mut std::ffi::c_void, k_src, kv_cbytes, stream);
                (self.weights.lib.cuda_d2d)(self.scratch.single_v_conv[e].as_ptr() as *mut std::ffi::c_void, v_src, kv_cbytes, stream);
                (self.weights.lib.cuda_d2d)(self.scratch.single_attn_conv[e].as_ptr() as *mut std::ffi::c_void, a_src, h_cbytes, stream);
                (self.weights.lib.cuda_d2d)(self.scratch.single_mlp_conv[e].as_ptr() as *mut std::ffi::c_void, m_src, h_cbytes, stream);
            }
        }
    }

    fn restore_slot_conv_from_snapshot(&self, slot_id: usize) {
        let tc = &self.weights.config.text_config;
        let k_conv = tc.sconv_kernel_size.max(1);
        let kv_cbytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
        let h_cbytes = tc.hidden_size * k_conv * 2;
        let stream = self.stream;
        unsafe {
            for e in 0..self.eff_layers {
                let k_dst = (self.scratch.multi_k_conv[e].as_ptr() as *mut u8).add(slot_id * kv_cbytes) as *mut std::ffi::c_void;
                let v_dst = (self.scratch.multi_v_conv[e].as_ptr() as *mut u8).add(slot_id * kv_cbytes) as *mut std::ffi::c_void;
                let a_dst = (self.scratch.multi_attn_conv[e].as_ptr() as *mut u8).add(slot_id * h_cbytes) as *mut std::ffi::c_void;
                let m_dst = (self.scratch.multi_mlp_conv[e].as_ptr() as *mut u8).add(slot_id * h_cbytes) as *mut std::ffi::c_void;
                (self.weights.lib.cuda_d2d)(k_dst, self.scratch.single_k_conv[e].as_ptr(), kv_cbytes, stream);
                (self.weights.lib.cuda_d2d)(v_dst, self.scratch.single_v_conv[e].as_ptr(), kv_cbytes, stream);
                (self.weights.lib.cuda_d2d)(a_dst, self.scratch.single_attn_conv[e].as_ptr(), h_cbytes, stream);
                (self.weights.lib.cuda_d2d)(m_dst, self.scratch.single_mlp_conv[e].as_ptr(), h_cbytes, stream);
            }
        }
    }

    fn replay_slot_conv_from_verify_bufs(&self, slot_id: usize, q_len: usize) -> Result<(), String> {
        let Some(f_upd) = self.weights.lib.short_conv1d_update_states_only_bf16 else {
            return Err("spark_plug_short_conv1d_update_states_only_bf16 missing".into());
        };
        let tc = &self.weights.config.text_config;
        let k_conv = tc.sconv_kernel_size.max(1) as i32;
        let kv_dim = (tc.num_key_value_heads * tc.head_dim) as i32;
        let h_dim = tc.hidden_size as i32;
        let stream = self.stream;
        unsafe {
            for e in 0..self.eff_layers {
                let rc1 = f_upd(self.scratch.multi_k_conv[e].as_ptr() as *mut std::ffi::c_void, self.scratch.verify_k_x[e].as_ptr(), slot_id as i32, q_len as i32, kv_dim, k_conv, stream);
                let rc2 = f_upd(self.scratch.multi_v_conv[e].as_ptr() as *mut std::ffi::c_void, self.scratch.verify_v_x[e].as_ptr(), slot_id as i32, q_len as i32, kv_dim, k_conv, stream);
                let rc3 = f_upd(self.scratch.multi_attn_conv[e].as_ptr() as *mut std::ffi::c_void, self.scratch.verify_attn_x[e].as_ptr(), slot_id as i32, q_len as i32, h_dim, k_conv, stream);
                let rc4 = f_upd(self.scratch.multi_mlp_conv[e].as_ptr() as *mut std::ffi::c_void, self.scratch.verify_mlp_x[e].as_ptr(), slot_id as i32, q_len as i32, h_dim, k_conv, stream);
                if (rc1 | rc2 | rc3 | rc4) != 0 {
                    return Err(format!("replay_slot_conv_from_verify_bufs failed rc={}/{}/{}/{}", rc1, rc2, rc3, rc4));
                }
            }
        }
        Ok(())
    }

    fn commit_dspark_ctx_and_last_aux(
        &mut self,
        slot_id: usize,
        start_pos: i32,
        t_len: usize,
        is_decode: bool,
    ) -> Result<(), String> {
        if t_len == 0 || (self.dspark.is_none() && self.dflash2.is_none()) {
            return Ok(());
        }
        let aux_ptrs = [
            self.scratch.aux[0].as_ptr(),
            self.scratch.aux[1].as_ptr(),
            self.scratch.aux[2].as_ptr(),
            self.scratch.aux[3].as_ptr(),
        ];
        let stream = self.stream;
        let start_u = start_pos.max(0) as usize;
        let mut df_ok = false;
        if let Some(ref df) = self.dflash2 {
            let rc = if df.is_8tap() {
                let aux8_ptrs = [
                    self.scratch.aux[0].as_ptr(),       // L5
                    self.scratch.aux_extra[0].as_ptr(), // L11
                    self.scratch.aux_extra[1].as_ptr(), // L17
                    self.scratch.aux[1].as_ptr(),       // L23
                    self.scratch.aux_extra[2].as_ptr(), // L29
                    self.scratch.aux_extra[3].as_ptr(), // L35
                    self.scratch.aux[2].as_ptr(),       // L41
                    self.scratch.aux[3].as_ptr(),       // L48
                ];
                df.commit_aux8(slot_id, aux8_ptrs, t_len, start_u, is_decode, stream)
            } else {
                df.commit_aux(slot_id, aux_ptrs, t_len, start_u, is_decode, stream)
            };
            if rc == 0 {
                df_ok = true;
            } else if df.has_batch() && slot_id < 16 {
                let sl = [slot_id as i32];
                let sp = [start_u as i32];
                let ar = [0i32];
                let cn = [t_len as i32];
                if df.batch_commit_varlen(&sl, &sp, &ar, &cn, aux_ptrs, stream) == 0 {
                    df_ok = true;
                }
            }
        }
        if !df_ok {
            self.sync_dspark_seq_bt(slot_id)?;
            if let Some(ref mut ds) = self.dspark {
                ds.commit_slot_aux_and_ctx(
                    slot_id,
                    aux_ptrs,
                    Some(&self.d_dspark_seq_bt),
                    start_u,
                    t_len,
                    stream,
                )?;
            }
        }
        if slot_id < self.dspark_ctx_pos_by_slot.len() {
            self.dspark_ctx_pos_by_slot[slot_id] = start_u + t_len;
        }
        if slot_id < self.dspark_aux_ready_by_slot.len() {
            self.dspark_aux_ready_by_slot[slot_id] = true;
        }
        Ok(())
    }

    fn sync_dspark_seq_bt(&mut self, slot_id: usize) -> Result<(), String> {
        let Some(ds_gid) = self.dspark_gid else {
            return Ok(());
        };
        let bytes = self.max_blocks_per_seq * 4;
        let src = unsafe {
            (self.d_slot_block_tables[ds_gid].as_ptr() as *const u8).add(slot_id * bytes)
                as *const std::ffi::c_void
        };
        let rc = unsafe {
            (self.weights.lib.cuda_d2d)(self.d_dspark_seq_bt.as_mut_ptr(), src, bytes, self.stream)
        };
        if rc != 0 {
            return Err(format!("sync_dspark_seq_bt d2d failed rc={}", rc));
        }
        Ok(())
    }

    fn snapshot_slots_conv_batched(&mut self, slot_ids: &[i32]) -> Result<(), String> {
        if slot_ids.is_empty() {
            return Ok(());
        }
        let b = slot_ids.len();
        let stream = self.stream;
        unsafe {
            self.weights.lib.h2d_async(
                self.scratch.d_spec_slot_ids.as_mut_ptr(),
                slot_ids.as_ptr() as *const std::ffi::c_void,
                b * 4,
                stream,
            )?;
            let tc = &self.weights.config.text_config;
            let k_conv = tc.sconv_kernel_size.max(1);
            let kv_cbytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
            let h_cbytes = tc.hidden_size * k_conv * 2;
            let slots_ptr = self.scratch.d_spec_slot_ids.as_ptr() as *const i32;
            for e in 0..self.eff_layers {
                self.weights.lib.snapshot_slots_conv_bf16(
                    self.scratch.multi_k_conv[e].as_ptr(),
                    self.scratch.snap_multi_k_conv[e].as_mut_ptr(),
                    slots_ptr,
                    b,
                    kv_cbytes,
                    stream,
                )?;
                self.weights.lib.snapshot_slots_conv_bf16(
                    self.scratch.multi_v_conv[e].as_ptr(),
                    self.scratch.snap_multi_v_conv[e].as_mut_ptr(),
                    slots_ptr,
                    b,
                    kv_cbytes,
                    stream,
                )?;
                self.weights.lib.snapshot_slots_conv_bf16(
                    self.scratch.multi_attn_conv[e].as_ptr(),
                    self.scratch.snap_multi_attn_conv[e].as_mut_ptr(),
                    slots_ptr,
                    b,
                    h_cbytes,
                    stream,
                )?;
                self.weights.lib.snapshot_slots_conv_bf16(
                    self.scratch.multi_mlp_conv[e].as_ptr(),
                    self.scratch.snap_multi_mlp_conv[e].as_mut_ptr(),
                    slots_ptr,
                    b,
                    h_cbytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    fn restore_slots_conv_batched(&mut self, slot_ids: &[i32]) -> Result<(), String> {
        if slot_ids.is_empty() {
            return Ok(());
        }
        let b = slot_ids.len();
        let stream = self.stream;
        unsafe {
            self.weights.lib.h2d_async(
                self.scratch.d_spec_slot_ids.as_mut_ptr(),
                slot_ids.as_ptr() as *const std::ffi::c_void,
                b * 4,
                stream,
            )?;
            let tc = &self.weights.config.text_config;
            let k_conv = tc.sconv_kernel_size.max(1);
            let kv_cbytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
            let h_cbytes = tc.hidden_size * k_conv * 2;
            let slots_ptr = self.scratch.d_spec_slot_ids.as_ptr() as *const i32;
            for e in 0..self.eff_layers {
                self.weights.lib.restore_slots_conv_bf16(
                    self.scratch.multi_k_conv[e].as_mut_ptr(),
                    self.scratch.snap_multi_k_conv[e].as_ptr(),
                    slots_ptr,
                    b,
                    kv_cbytes,
                    stream,
                )?;
                self.weights.lib.restore_slots_conv_bf16(
                    self.scratch.multi_v_conv[e].as_mut_ptr(),
                    self.scratch.snap_multi_v_conv[e].as_ptr(),
                    slots_ptr,
                    b,
                    kv_cbytes,
                    stream,
                )?;
                self.weights.lib.restore_slots_conv_bf16(
                    self.scratch.multi_attn_conv[e].as_mut_ptr(),
                    self.scratch.snap_multi_attn_conv[e].as_ptr(),
                    slots_ptr,
                    b,
                    h_cbytes,
                    stream,
                )?;
                self.weights.lib.restore_slots_conv_bf16(
                    self.scratch.multi_mlp_conv[e].as_mut_ptr(),
                    self.scratch.snap_multi_mlp_conv[e].as_ptr(),
                    slots_ptr,
                    b,
                    h_cbytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    fn compute_prompt_logprobs_tiled(
        &mut self,
        chunks: &[(&crate::inkling_engine::scheduler::ScheduledPrefillChunk, usize, usize)], // (chunk, seq_out_idx, seq_start_in_final_h)
        seq_outputs: &mut [SeqStepOutput],
    ) -> Result<(), String> {
        let mut requested = Vec::new();
        for &(p, seq_out_idx, seq_start) in chunks {
            if let Some(k) = p.prompt_logprobs_k {
                requested.push((p, seq_out_idx, seq_start, k));
            }
        }
        if requested.is_empty() {
            return Ok(());
        }

        let tc = &self.weights.config.text_config;
        let h_usize = tc.hidden_size;
        let row_bytes = h_usize * 2;
        let unpadded_vocab = self.weights.unpadded_vocab_size;
        let stream = self.stream;

        for (p, seq_out_idx, seq_start, top_k_req) in requested {
            let mut entries: Vec<Option<TokenLogprobResult>> = Vec::with_capacity(p.tokens.len());
            if p.is_first_chunk || p.start_pos == 0 {
                entries.push(None);
            }
            let mut pairs: Vec<(usize, u32)> = Vec::new();
            if p.tokens.len() > 1 {
                for j in 0..(p.tokens.len() - 1) {
                    pairs.push((seq_start + j, p.tokens[j + 1]));
                }
            }
            if !p.is_last_chunk {
                if let Some(next_tok) = p.next_prompt_token_for_boundary {
                    pairs.push((seq_start + p.tokens.len() - 1, next_tok));
                }
            }

            let ret_k = (top_k_req as usize).min(64);
            let kern_k = ret_k.max(1);
            for tile in pairs.chunks(64) {
                let tn = tile.len();
                let mut h_row_indices = Vec::with_capacity(tn);
                let mut h_chosen_toks = Vec::with_capacity(tn);
                unsafe {
                    for (dst_r, &(h_row, target_tok)) in tile.iter().enumerate() {
                        let dst_ptr = (self.scratch.output_h.as_mut_ptr() as *mut u8)
                            .add(dst_r * row_bytes)
                            as *mut std::ffi::c_void;
                        let src_ptr = (self.scratch.final_h.as_ptr() as *const u8)
                            .add(h_row * row_bytes)
                            as *const std::ffi::c_void;
                        (self.weights.lib.cuda_d2d)(dst_ptr, src_ptr, row_bytes, stream);
                        h_row_indices.push(dst_r as i32);
                        h_chosen_toks.push(target_tok as i32);
                    }
                    self.weights.lm_head.forward(
                        &self.weights.lib,
                        self.scratch.output_h.as_ptr(),
                        self.scratch.d_prompt_logits_tile.as_mut_ptr(),
                        self.scratch.gemm_act_q.as_ptr() as *mut std::ffi::c_void,
                        self.scratch.gemm_act_scale.as_ptr() as *mut std::ffi::c_void,
                        std::ptr::null_mut(),
                        tn,
                        unpadded_vocab,
                        Some(&self.lm_head_schedule),
                        stream,
                    )?;
                    self.weights.lib.h2d_async(
                        self.scratch.d_prompt_row_indices.as_mut_ptr(),
                        h_row_indices.as_ptr() as *const std::ffi::c_void,
                        tn * 4,
                        stream,
                    )?;
                    self.weights.lib.h2d_async(
                        self.scratch.d_prompt_chosen_toks.as_mut_ptr(),
                        h_chosen_toks.as_ptr() as *const std::ffi::c_void,
                        tn * 4,
                        stream,
                    )?;
                    self.weights.lib.log_softmax_topk_bf16(
                        self.scratch.d_prompt_logits_tile.as_ptr(),
                        self.scratch.d_prompt_row_indices.as_ptr() as *const i32,
                        self.scratch.d_prompt_chosen_toks.as_ptr() as *const i32,
                        self.scratch.d_prompt_chosen_lp.as_mut_ptr() as *mut f32,
                        self.scratch.d_prompt_top_ids.as_mut_ptr() as *mut i32,
                        self.scratch.d_prompt_top_lps.as_mut_ptr() as *mut f32,
                        tn,
                        unpadded_vocab,
                        unpadded_vocab,
                        kern_k,
                        stream,
                    )?;
                    let mut chosen_lps = vec![0.0f32; tn];
                    let mut top_ids = vec![0i32; tn * kern_k];
                    let mut top_lps = vec![0.0f32; tn * kern_k];
                    self.weights.lib.d2h_async(
                        chosen_lps.as_mut_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_prompt_chosen_lp.as_ptr(),
                        tn * 4,
                        stream,
                    )?;
                    self.weights.lib.d2h_async(
                        top_ids.as_mut_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_prompt_top_ids.as_ptr(),
                        tn * kern_k * 4,
                        stream,
                    )?;
                    self.weights.lib.d2h_async(
                        top_lps.as_mut_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_prompt_top_lps.as_ptr(),
                        tn * kern_k * 4,
                        stream,
                    )?;
                    let s = (self.weights.lib.cuda_stream_sync)(stream);
                    if s != 0 {
                        return Err(format!("prompt_logprobs sync failed rc={}", s));
                    }
                    for (r, &(_, target_tok)) in tile.iter().enumerate() {
                        let mut tops = Vec::with_capacity(ret_k);
                        for k in 0..ret_k {
                            let tid = top_ids[r * kern_k + k];
                            let lp = top_lps[r * kern_k + k];
                            if tid >= 0 && lp.is_finite() {
                                tops.push(TopLogprobEntry {
                                    token_id: tid as u32,
                                    logprob: lp,
                                });
                            }
                        }
                        entries.push(Some(TokenLogprobResult {
                            token_id: target_tok,
                            logprob: chosen_lps[r],
                            top_logprobs: tops,
                        }));
                    }
                }
            }
            seq_outputs[seq_out_idx].prompt_logprobs = entries;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_logit_mods_batch(
        &mut self,
        rows: &[(
            &ExtendedSamplingParams,
            Option<&StepLogitMod>,
            bool,
            &[i32],
        )],
        run_loopcd_any: bool,
    ) -> Result<(), String> {
        let b = rows.len();
        if b == 0 {
            return Ok(());
        }
        let unpadded_vocab = self.weights.unpadded_vocab_size;
        let vocab_stride = unpadded_vocab;
        let mask_words = unpadded_vocab.div_ceil(32);
        let stream = self.stream;

        // 1. Batched LoopCD-Logits contrast
        if run_loopcd_any && self.weights.loopcd_omega_max > 0.0 && self.weights.num_passes >= 2 {
            let mut apply_flags = Vec::with_capacity(b);
            let mut omega_rows = Vec::with_capacity(b);
            for &(_, step_mod_opt, apply_loopcd_flag, _) in rows {
                let active = step_mod_opt.map_or(apply_loopcd_flag, |m| m.loopcd_active && apply_loopcd_flag);
                apply_flags.push(if active { 1i32 } else { 0i32 });
                omega_rows.push(self.weights.loopcd_omega_max);
            }
            if apply_flags.iter().any(|&f| f != 0) {
                unsafe {
                    if b * 4 > self.scratch.d_loopcd_apply_flags.bytes {
                        self.scratch.d_loopcd_apply_flags = DeviceBuf::alloc(self.weights.lib.clone(), b * 4)?;
                        self.scratch.d_loopcd_omega_rows = DeviceBuf::alloc(self.weights.lib.clone(), b * 4)?;
                    }
                    self.weights.lib.h2d_async(
                        self.scratch.d_loopcd_apply_flags.as_mut_ptr(),
                        apply_flags.as_ptr() as *const std::ffi::c_void,
                        b * 4,
                        stream,
                    )?;
                    self.weights.lib.h2d_async(
                        self.scratch.d_loopcd_omega_rows.as_mut_ptr(),
                        omega_rows.as_ptr() as *const std::ffi::c_void,
                        b * 4,
                        stream,
                    )?;
                    self.weights.lib.loopcd_contrast_batch_bf16(
                        self.scratch.logits.as_mut_ptr(),
                        self.scratch.loopcd_logits_p1.as_ptr(),
                        self.scratch.d_loopcd_apply_flags.as_ptr() as *const i32,
                        self.scratch.d_loopcd_omega_rows.as_ptr() as *const f32,
                        b,
                        unpadded_vocab,
                        vocab_stride,
                        self.weights.protect_special_from_id.max(0) as usize,
                        self.weights.loopcd_omega_max,
                        stream,
                    )?;
                }
            }
        }

        // 2. Penalties (presence / frequency / repetition)
        let need_penalties = rows.iter().any(|&(sp, mod_opt, _, _)| {
            mod_opt.is_some_and(|m| !m.penalty_entries.is_empty())
                && ((sp.repetition_penalty - 1.0).abs() > 1e-6
                    || sp.presence_penalty.abs() > 1e-6
                    || sp.frequency_penalty.abs() > 1e-6)
        });
        if need_penalties {
            let mut offsets = Vec::with_capacity(b + 1);
            let mut ids = Vec::new();
            let mut counts = Vec::new();
            let mut rep_p = Vec::with_capacity(b);
            let mut freq_p = Vec::with_capacity(b);
            let mut pres_p = Vec::with_capacity(b);
            let mut max_entries = 0usize;
            offsets.push(0i32);
            for &(sp, mod_opt, _, _) in rows {
                rep_p.push(sp.repetition_penalty);
                freq_p.push(sp.frequency_penalty);
                pres_p.push(sp.presence_penalty);
                if let Some(m) = mod_opt {
                    max_entries = max_entries.max(m.penalty_entries.len());
                    for &(tok, cnt) in &m.penalty_entries {
                        ids.push(tok as i32);
                        counts.push(cnt as i32);
                    }
                }
                offsets.push(ids.len() as i32);
            }
            if max_entries > 0 {
                unsafe {
                    if (b + 1) * 4 > self.scratch.d_pen_row_offsets.bytes {
                        self.scratch.d_pen_row_offsets = DeviceBuf::alloc(self.weights.lib.clone(), (b + 1) * 4)?;
                    }
                    if ids.len() * 4 > self.scratch.d_pen_ids.bytes {
                        let cap = (ids.len() * 4).max(4096);
                        self.scratch.d_pen_ids = DeviceBuf::alloc(self.weights.lib.clone(), cap)?;
                        self.scratch.d_pen_counts = DeviceBuf::alloc(self.weights.lib.clone(), cap)?;
                    }
                    if b * 4 > self.scratch.d_pen_rep_p.bytes {
                        self.scratch.d_pen_rep_p = DeviceBuf::alloc(self.weights.lib.clone(), b * 4)?;
                        self.scratch.d_pen_freq_p = DeviceBuf::alloc(self.weights.lib.clone(), b * 4)?;
                        self.scratch.d_pen_pres_p = DeviceBuf::alloc(self.weights.lib.clone(), b * 4)?;
                    }
                    self.weights.lib.h2d_async(self.scratch.d_pen_row_offsets.as_mut_ptr(), offsets.as_ptr() as *const std::ffi::c_void, offsets.len() * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_pen_ids.as_mut_ptr(), ids.as_ptr() as *const std::ffi::c_void, ids.len() * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_pen_counts.as_mut_ptr(), counts.as_ptr() as *const std::ffi::c_void, counts.len() * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_pen_rep_p.as_mut_ptr(), rep_p.as_ptr() as *const std::ffi::c_void, rep_p.len() * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_pen_freq_p.as_mut_ptr(), freq_p.as_ptr() as *const std::ffi::c_void, freq_p.len() * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_pen_pres_p.as_mut_ptr(), pres_p.as_ptr() as *const std::ffi::c_void, pres_p.len() * 4, stream)?;
                    self.weights.lib.apply_penalties_batch_bf16(
                        self.scratch.logits.as_mut_ptr(),
                        self.scratch.d_pen_row_offsets.as_ptr() as *const i32,
                        self.scratch.d_pen_ids.as_ptr() as *const i32,
                        self.scratch.d_pen_counts.as_ptr() as *const i32,
                        self.scratch.d_pen_pres_p.as_ptr() as *const f32,
                        self.scratch.d_pen_freq_p.as_ptr() as *const f32,
                        self.scratch.d_pen_rep_p.as_ptr() as *const f32,
                        b,
                        unpadded_vocab,
                        vocab_stride,
                        max_entries,
                        stream,
                    )?;
                }
            }
        }

        // 3. Logit bias
        let need_bias = rows.iter().any(|&(sp, mod_opt, _, _)| {
            !sp.logit_bias.is_empty() || mod_opt.is_some_and(|m| !m.mask.logit_biases.is_empty())
        });
        if need_bias {
            let mut offsets = Vec::with_capacity(b + 1);
            let mut ids = Vec::new();
            let mut vals = Vec::new();
            let mut max_entries = 0usize;
            offsets.push(0i32);
            for &(sp, mod_opt, _, _) in rows {
                let row_start = ids.len();
                if let Some(m) = mod_opt {
                    if !m.mask.logit_biases.is_empty() {
                        for &(tok, val) in &m.mask.logit_biases {
                            if (tok as usize) < unpadded_vocab && val.is_finite() {
                                ids.push(tok as i32);
                                vals.push(val);
                            }
                        }
                    } else {
                        for (&tok, &val) in &sp.logit_bias {
                            if (tok as usize) < unpadded_vocab && val.is_finite() {
                                ids.push(tok as i32);
                                vals.push(val);
                            }
                        }
                    }
                } else {
                    for (&tok, &val) in &sp.logit_bias {
                        if (tok as usize) < unpadded_vocab && val.is_finite() {
                            ids.push(tok as i32);
                            vals.push(val);
                        }
                    }
                }
                max_entries = max_entries.max(ids.len() - row_start);
                offsets.push(ids.len() as i32);
            }
            if max_entries > 0 {
                unsafe {
                    if (b + 1) * 4 > self.scratch.d_bias_row_offsets.bytes {
                        self.scratch.d_bias_row_offsets = DeviceBuf::alloc(self.weights.lib.clone(), (b + 1) * 4)?;
                    }
                    if ids.len() * 4 > self.scratch.d_bias_ids.bytes {
                        let cap = (ids.len() * 4).max(4096);
                        self.scratch.d_bias_ids = DeviceBuf::alloc(self.weights.lib.clone(), cap)?;
                        self.scratch.d_bias_vals = DeviceBuf::alloc(self.weights.lib.clone(), cap)?;
                    }
                    self.weights.lib.h2d_async(self.scratch.d_bias_row_offsets.as_mut_ptr(), offsets.as_ptr() as *const std::ffi::c_void, offsets.len() * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_bias_ids.as_mut_ptr(), ids.as_ptr() as *const std::ffi::c_void, ids.len() * 4, stream)?;
                    self.weights.lib.h2d_async(self.scratch.d_bias_vals.as_mut_ptr(), vals.as_ptr() as *const std::ffi::c_void, vals.len() * 4, stream)?;
                    self.weights.lib.apply_logit_bias_batch_bf16(
                        self.scratch.logits.as_mut_ptr(),
                        self.scratch.d_bias_row_offsets.as_ptr() as *const i32,
                        self.scratch.d_bias_ids.as_ptr() as *const i32,
                        self.scratch.d_bias_vals.as_ptr() as *const f32,
                        b,
                        unpadded_vocab,
                        vocab_stride,
                        max_entries,
                        stream,
                    )?;
                }
            }
        }

        // 4. Guided bitmask / allowed_token_ids + padding clamp
        let mut mask_row_indices = Vec::with_capacity(b);
        let mut packed_bitmasks = Vec::new();
        for (_r, &(_, mod_opt, _, _)) in rows.iter().enumerate() {
            if let Some(bm) = mod_opt.and_then(|m| m.mask.allowed_bitmask.as_deref()) {
                let m_idx = (packed_bitmasks.len() / mask_words) as i32;
                mask_row_indices.push(m_idx);
                let prev = packed_bitmasks.len();
                packed_bitmasks.resize(prev + mask_words, 0u32);
                let copy_n = bm.len().min(mask_words);
                packed_bitmasks[prev..prev + copy_n].copy_from_slice(&bm[..copy_n]);
            } else {
                mask_row_indices.push(-1i32);
            }
        }
        let has_any_mask = mask_row_indices.iter().any(|&idx| idx >= 0);
        if has_any_mask || unpadded_vocab < vocab_stride {
            unsafe {
                if !packed_bitmasks.is_empty() && packed_bitmasks.len() * 4 > self.scratch.d_bitmasks.bytes {
                    self.scratch.d_bitmasks = DeviceBuf::alloc(self.weights.lib.clone(), packed_bitmasks.len() * 4)?;
                }
                if b * 4 > self.scratch.d_mask_row_indices.bytes {
                    self.scratch.d_mask_row_indices = DeviceBuf::alloc(self.weights.lib.clone(), b * 4)?;
                }
                if !packed_bitmasks.is_empty() {
                    self.weights.lib.h2d_async(
                        self.scratch.d_bitmasks.as_mut_ptr(),
                        packed_bitmasks.as_ptr() as *const std::ffi::c_void,
                        packed_bitmasks.len() * 4,
                        stream,
                    )?;
                }
                self.weights.lib.h2d_async(
                    self.scratch.d_mask_row_indices.as_mut_ptr(),
                    mask_row_indices.as_ptr() as *const std::ffi::c_void,
                    mask_row_indices.len() * 4,
                    stream,
                )?;
                self.weights.lib.apply_bitmask_clamp_batch_bf16(
                    self.scratch.logits.as_mut_ptr(),
                    if packed_bitmasks.is_empty() {
                        std::ptr::null()
                    } else {
                        self.scratch.d_bitmasks.as_ptr() as *const u32
                    },
                    self.scratch.d_mask_row_indices.as_ptr() as *const i32,
                    b,
                    unpadded_vocab,
                    vocab_stride,
                    mask_words,
                    stream,
                )?;
            }
        }

        // 5. Banned tokens (bad_words + min_tokens + ban_thinking_token)
        let mut ban_offsets = Vec::with_capacity(b + 1);
        let mut ban_ids = Vec::new();
        let mut max_ban = 0usize;
        ban_offsets.push(0i32);
        for &(_, mod_opt, _, sched_banned) in rows {
            let row_start = ban_ids.len();
            if let Some(m) = mod_opt {
                for &tok in &m.mask.banned_tokens {
                    if (tok as usize) < unpadded_vocab {
                        ban_ids.push(tok as i32);
                    }
                }
            }
            for &tok in sched_banned {
                if tok >= 0 && (tok as usize) < unpadded_vocab {
                    ban_ids.push(tok);
                }
            }
            max_ban = max_ban.max(ban_ids.len() - row_start);
            ban_offsets.push(ban_ids.len() as i32);
        }
        if max_ban > 0 {
            unsafe {
                if (b + 1) * 4 > self.scratch.d_ban_row_offsets.bytes {
                    self.scratch.d_ban_row_offsets = DeviceBuf::alloc(self.weights.lib.clone(), (b + 1) * 4)?;
                }
                if ban_ids.len() * 4 > self.scratch.d_ban_ids.bytes {
                    self.scratch.d_ban_ids = DeviceBuf::alloc(self.weights.lib.clone(), (ban_ids.len() * 4).max(4096))?;
                }
                self.weights.lib.h2d_async(self.scratch.d_ban_row_offsets.as_mut_ptr(), ban_offsets.as_ptr() as *const std::ffi::c_void, ban_offsets.len() * 4, stream)?;
                self.weights.lib.h2d_async(self.scratch.d_ban_ids.as_mut_ptr(), ban_ids.as_ptr() as *const std::ffi::c_void, ban_ids.len() * 4, stream)?;
                self.weights.lib.apply_banned_tokens_batch_bf16(
                    self.scratch.logits.as_mut_ptr(),
                    self.scratch.d_ban_row_offsets.as_ptr() as *const i32,
                    self.scratch.d_ban_ids.as_ptr() as *const i32,
                    b,
                    unpadded_vocab,
                    vocab_stride,
                    max_ban,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    fn sample_rows_batch(
        &mut self,
        params_and_pos: &[(&ExtendedSamplingParams, usize)],
    ) -> Result<(), String> {
        let b = params_and_pos.len();
        if b == 0 {
            return Ok(());
        }
        let gpu_params: Vec<SampleParamsGpu> = params_and_pos
            .iter()
            .map(|&(sp, step_pos)| sp.to_sample_params_gpu(step_pos))
            .collect();
        let unpadded_vocab = self.weights.unpadded_vocab_size;
        let stream = self.stream;
        unsafe {
            let need_bytes = std::mem::size_of_val(gpu_params.as_slice());
            if need_bytes > self.scratch.d_sample_params.bytes {
                self.scratch.d_sample_params = DeviceBuf::alloc(self.weights.lib.clone(), need_bytes)?;
            }
            self.weights.lib.h2d_async(
                self.scratch.d_sample_params.as_mut_ptr(),
                gpu_params.as_ptr() as *const std::ffi::c_void,
                need_bytes,
                stream,
            )?;
            self.weights.lib.sample_batch_bf16(
                self.scratch.logits.as_ptr(),
                self.scratch.d_sample_params.as_ptr() as *const SampleParamsGpu,
                self.scratch.argmax_out.as_mut_ptr() as *mut i32,
                b,
                unpadded_vocab,
                unpadded_vocab,
                stream,
            )?;
        }
        Ok(())
    }

    fn compute_decode_logprobs_batch(
        &mut self,
        rows: &[(usize, usize, i32, bool, Option<u32>)], // (seq_out_idx, logits_row_idx, chosen_tok, need_beam, logprobs_k)
        seq_outputs: &mut [SeqStepOutput],
        beam_top_k: usize,
    ) -> Result<(), String> {
        let logits_ptr = self.scratch.logits.as_ptr();
        self.compute_decode_logprobs_batch_with_ptr(logits_ptr, rows, seq_outputs, beam_top_k)
    }

    fn compute_decode_logprobs_batch_with_ptr(
        &mut self,
        logits_ptr: *const std::ffi::c_void,
        rows: &[(usize, usize, i32, bool, Option<u32>)], // (seq_out_idx, logits_row_idx, chosen_tok, need_beam, logprobs_k)
        seq_outputs: &mut [SeqStepOutput],
        beam_top_k: usize,
    ) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let nb = rows.len();
        let max_top_k = rows
            .iter()
            .map(|&(_, _, _, need_beam, lpk)| {
                let k = lpk.unwrap_or(0) as usize;
                if need_beam { k.max(beam_top_k) } else { k }
            })
            .max()
            .unwrap_or(1)
            .clamp(1, 64);

        let row_indices: Vec<i32> = rows.iter().map(|&(_, r, _, _, _)| r as i32).collect();
        let chosen_toks: Vec<i32> = rows.iter().map(|&(_, _, t, _, _)| t).collect();
        let mut chosen_lps = vec![0.0f32; nb];
        let mut top_ids = vec![0i32; nb * max_top_k];
        let mut top_lps = vec![0.0f32; nb * max_top_k];
        let unpadded_vocab = self.weights.unpadded_vocab_size;
        let stream = self.stream;

        unsafe {
            if nb * 4 > self.scratch.d_lp_row_indices.bytes {
                self.scratch.d_lp_row_indices = DeviceBuf::alloc(self.weights.lib.clone(), nb * 4)?;
                self.scratch.d_lp_chosen_toks = DeviceBuf::alloc(self.weights.lib.clone(), nb * 4)?;
                self.scratch.d_lp_chosen_lp = DeviceBuf::alloc(self.weights.lib.clone(), nb * 4)?;
            }
            if nb * max_top_k * 4 > self.scratch.d_lp_top_ids.bytes {
                self.scratch.d_lp_top_ids = DeviceBuf::alloc(self.weights.lib.clone(), nb * max_top_k * 4)?;
                self.scratch.d_lp_top_lps = DeviceBuf::alloc(self.weights.lib.clone(), nb * max_top_k * 4)?;
            }
            self.weights.lib.h2d_async(
                self.scratch.d_lp_row_indices.as_mut_ptr(),
                row_indices.as_ptr() as *const std::ffi::c_void,
                nb * 4,
                stream,
            )?;
            self.weights.lib.h2d_async(
                self.scratch.d_lp_chosen_toks.as_mut_ptr(),
                chosen_toks.as_ptr() as *const std::ffi::c_void,
                nb * 4,
                stream,
            )?;
            self.weights.lib.log_softmax_topk_bf16(
                logits_ptr,
                self.scratch.d_lp_row_indices.as_ptr() as *const i32,
                self.scratch.d_lp_chosen_toks.as_ptr() as *const i32,
                self.scratch.d_lp_chosen_lp.as_mut_ptr() as *mut f32,
                self.scratch.d_lp_top_ids.as_mut_ptr() as *mut i32,
                self.scratch.d_lp_top_lps.as_mut_ptr() as *mut f32,
                nb,
                unpadded_vocab,
                unpadded_vocab,
                max_top_k,
                stream,
            )?;
            self.weights.lib.d2h_async(
                chosen_lps.as_mut_ptr() as *mut std::ffi::c_void,
                self.scratch.d_lp_chosen_lp.as_ptr(),
                nb * 4,
                stream,
            )?;
            self.weights.lib.d2h_async(
                top_ids.as_mut_ptr() as *mut std::ffi::c_void,
                self.scratch.d_lp_top_ids.as_ptr(),
                nb * max_top_k * 4,
                stream,
            )?;
            self.weights.lib.d2h_async(
                top_lps.as_mut_ptr() as *mut std::ffi::c_void,
                self.scratch.d_lp_top_lps.as_ptr(),
                nb * max_top_k * 4,
                stream,
            )?;
            let rc = (self.weights.lib.cuda_stream_sync)(stream);
            if rc != 0 {
                return Err(format!("decode logprobs sync failed rc={}", rc));
            }
        }

        for (bi, &(seq_out_idx, _, _, need_beam, lpk_opt)) in rows.iter().enumerate() {
            seq_outputs[seq_out_idx]
                .token_logprobs
                .push(chosen_lps[bi] as f64);
            if let Some(lpk) = lpk_opt {
                let k_ret = (lpk as usize).min(max_top_k);
                let mut tops = Vec::with_capacity(k_ret);
                for k in 0..k_ret {
                    let tid = top_ids[bi * max_top_k + k];
                    let lp = top_lps[bi * max_top_k + k];
                    if tid >= 0 && lp.is_finite() {
                        tops.push((tid as u32, lp));
                    }
                }
                seq_outputs[seq_out_idx].token_top_logprobs.push(tops);
            }
            if need_beam {
                let k_beam = beam_top_k.min(max_top_k);
                for k in 0..k_beam {
                    let tid = top_ids[bi * max_top_k + k];
                    let lp = top_lps[bi * max_top_k + k] as f64;
                    if tid >= 0 {
                        seq_outputs[seq_out_idx]
                            .beam_candidates
                            .push((tid as u32, lp));
                    }
                }
            }
        }
        Ok(())
    }

    fn commit_varlen_dspark_aux(
        &mut self,
        slots_and_spans: &[(usize, usize, usize, usize)], // (slot_id, start_pos, aux_row_start, t_len)
    ) -> Result<(), String> {
        if (self.dspark.is_none() && self.dflash2.is_none()) || slots_and_spans.is_empty() {
            return Ok(());
        }
        let h_bytes = self.weights.config.text_config.hidden_size * 2;
        let stream = self.stream;
        let single_span = slots_and_spans.len() == 1;
        let mut bdf_multi_committed = false;
        if !single_span {
            if let Some(ref df) = self.dflash2 {
                if df.has_batch() {
                    let mut b_slots = Vec::with_capacity(slots_and_spans.len());
                    let mut b_starts = Vec::with_capacity(slots_and_spans.len());
                    let mut b_rows = Vec::with_capacity(slots_and_spans.len());
                    let mut b_counts = Vec::with_capacity(slots_and_spans.len());
                    for &(slot_id, start_pos, aux_row_start, t_len) in slots_and_spans {
                        if t_len > 0 && slot_id < 16 {
                            b_slots.push(slot_id as i32);
                            b_starts.push(start_pos as i32);
                            b_rows.push(aux_row_start as i32);
                            b_counts.push(t_len as i32);
                        }
                    }
                    if !b_slots.is_empty() {
                        let raw_aux = [
                            self.scratch.aux[0].as_ptr(),
                            self.scratch.aux[1].as_ptr(),
                            self.scratch.aux[2].as_ptr(),
                            self.scratch.aux[3].as_ptr(),
                        ];
                        if df.batch_commit_varlen(&b_slots, &b_starts, &b_rows, &b_counts, raw_aux, stream) == 0 {
                            bdf_multi_committed = true;
                        }
                    }
                }
            }
        }
        for &(slot_id, start_pos, aux_row_start, t_len) in slots_and_spans {
            if t_len == 0 {
                continue;
            }
            let off = aux_row_start * h_bytes;
            let seq_aux = unsafe {
                [
                    (self.scratch.aux[0].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                    (self.scratch.aux[1].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                    (self.scratch.aux[2].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                    (self.scratch.aux[3].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                ]
            };
            let mut df_ok = false;
            if single_span {
                if let Some(ref df) = self.dflash2 {
                    let rc8 = if df.is_8tap() {
                        let seq_aux8 = unsafe {
                            [
                                (self.scratch.aux[0].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                                (self.scratch.aux_extra[0].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                                (self.scratch.aux_extra[1].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                                (self.scratch.aux[1].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                                (self.scratch.aux_extra[2].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                                (self.scratch.aux_extra[3].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                                (self.scratch.aux[2].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                                (self.scratch.aux[3].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                            ]
                        };
                        df.commit_aux8(slot_id, seq_aux8, t_len, start_pos, false, stream)
                    } else {
                        df.commit_aux(slot_id, seq_aux, t_len, start_pos, false, stream)
                    };
                    if rc8 == 0 {
                        df_ok = true;
                    } else if df.has_batch() {
                        let sl = [slot_id as i32];
                        let sp = [start_pos as i32];
                        let ar = [aux_row_start as i32];
                        let cn = [t_len as i32];
                        let raw_aux = [
                            self.scratch.aux[0].as_ptr(),
                            self.scratch.aux[1].as_ptr(),
                            self.scratch.aux[2].as_ptr(),
                            self.scratch.aux[3].as_ptr(),
                        ];
                        if df.batch_commit_varlen(&sl, &sp, &ar, &cn, raw_aux, stream) == 0 {
                            df_ok = true;
                        }
                    }
                }
            }
            if !df_ok && !(bdf_multi_committed && slot_id < 16) {
                self.sync_dspark_seq_bt(slot_id)?;
                if let Some(ref mut ds) = self.dspark {
                    ds.commit_slot_aux_and_ctx(
                        slot_id,
                        seq_aux,
                        Some(&self.d_dspark_seq_bt),
                        start_pos,
                        t_len,
                        stream,
                    )?;
                }
            }
            if slot_id < self.dspark_ctx_pos_by_slot.len() {
                self.dspark_ctx_pos_by_slot[slot_id] = start_pos + t_len;
            }
            if slot_id < self.dspark_aux_ready_by_slot.len() {
                self.dspark_aux_ready_by_slot[slot_id] = true;
            }
        }
        Ok(())
    }

    fn run_batched_speculative_decode(
        &mut self,
        batch: &ScheduledBatch,
        pending: &mut PendingBatchStep,
        post_captures: &[(usize, Vec<PhysicalPageId>)],
        batch_seq_ids: &[u64],
        t0: Instant,
    ) -> Result<(), BatchExecError> {
        let b_len = batch.decode_seqs.len();
        let stream = self.stream;
        let unpadded_vocab = self.weights.unpadded_vocab_size;
        let protect_from = self.weights.protect_special_from_id.max(0) as u32;
        let model_draft_k = self.dspark.as_ref().map(|ds| ds.dims().draft_k).or_else(|| self.dflash2.as_ref().map(|df| df.block_size.saturating_sub(1))).unwrap_or(0);

        // 1. Determine active BatchDFlash2 vs DSpark-7 vs N-gram vs non-spec sequences
        let mut bdf_seq_indices = Vec::new();
        let mut ds_seq_indices = Vec::new();
        let mut per_seq_drafts: Vec<Vec<u32>> = Vec::with_capacity(b_len);
        let mut per_seq_mods: Vec<Vec<StepLogitMod>> = Vec::with_capacity(b_len);
        let has_bdf = self.dflash2.as_ref().is_some_and(|df| df.has_batch());

        for (i, d) in batch.decode_seqs.iter().enumerate() {
            if d.forced_token.is_some() || d.spec_draft_k == 0 {
                per_seq_drafts.push(Vec::new());
                per_seq_mods.push(vec![d.logit_mod.clone().unwrap_or_default()]);
            } else if has_bdf
                && d.spec_method == SpecMethod::DSpark7
                && d.extended_sampling.temperature <= 0.0
                && d.slot_id < 16
                && self.dflash2.as_ref().unwrap().batch_slot_len(d.slot_id) == d.pos as i32
            {
                bdf_seq_indices.push(i);
                per_seq_drafts.push(Vec::new());
                per_seq_mods.push(Vec::new());
            } else if d.spec_method == SpecMethod::DSpark7
                && self.dspark.is_some()
                && self.dspark_aux_ready_by_slot.get(d.slot_id).copied().unwrap_or(false)
                && self.dspark_ctx_pos_by_slot.get(d.slot_id).copied() == Some(d.pos)
            {
                ds_seq_indices.push(i);
                per_seq_drafts.push(Vec::new());
                per_seq_mods.push(Vec::new());
            } else if d.spec_method == SpecMethod::Ngram && !d.spec_draft_tokens.is_empty() {
                let drafts = d.spec_draft_tokens.clone();
                let mut mods = if d.spec_step_mods.len() == drafts.len() + 1 {
                    d.spec_step_mods.clone()
                } else {
                    vec![d.logit_mod.clone().unwrap_or_default(); drafts.len() + 1]
                };
                if mods.is_empty() {
                    mods.push(StepLogitMod::default());
                }
                per_seq_drafts.push(drafts);
                per_seq_mods.push(mods);
            } else {
                per_seq_drafts.push(Vec::new());
                per_seq_mods.push(vec![d.logit_mod.clone().unwrap_or_default()]);
            }
        }

        if !ds_seq_indices.is_empty() {
            let max_ds_k = ds_seq_indices
                .iter()
                .map(|&idx| batch.decode_seqs[idx].spec_draft_k)
                .max()
                .unwrap_or(0)
                .min(model_draft_k);
            if max_ds_k > 0 {
                let ds_slots: Vec<i32> = ds_seq_indices
                    .iter()
                    .map(|&idx| batch.decode_seqs[idx].slot_id as i32)
                    .collect();
                let ds_last_toks: Vec<i32> = ds_seq_indices
                    .iter()
                    .map(|&idx| batch.decode_seqs[idx].input_token as i32)
                    .collect();
                let ds_ctx_pos: Vec<i32> = ds_seq_indices
                    .iter()
                    .map(|&idx| batch.decode_seqs[idx].pos as i32)
                    .collect();
                // Always pass B * max_ds_k pre-mixed params so draft_k == 1 never skips mix_step_seed!
                let mut ds_params = Vec::with_capacity(ds_seq_indices.len() * max_ds_k);
                for &idx in &ds_seq_indices {
                    let d = &batch.decode_seqs[idx];
                    for step in 0..max_ds_k {
                        ds_params.push(
                            d.extended_sampling
                                .to_sample_params_gpu(unified_spec_decode_rng_step_pos(d.pos, step)),
                        );
                    }
                }
                let emit_full_logits = ds_seq_indices
                    .iter()
                    .any(|&idx| batch.decode_seqs[idx].extended_sampling.temperature > 1e-5);
                let drafted = if let Some(ref mut ds) = self.dspark {
                    ds.draft_block_batched_graphed(
                        &ds_slots,
                        &ds_last_toks,
                        &ds_ctx_pos,
                        max_ds_k,
                        Some(&ds_params),
                        emit_full_logits,
                        &self.weights.embed_tokens,
                        &self.weights.embed_norm,
                        &self.weights.lm_head,
                        stream,
                    )
                    .map_err(|e| Self::classify_err(&e, batch_seq_ids))?
                } else {
                    Vec::new()
                };

                for (ds_pos, &seq_idx) in ds_seq_indices.iter().enumerate() {
                    let d = &batch.decode_seqs[seq_idx];
                    let cap_k = d.spec_draft_k.min(drafted.get(ds_pos).map_or(0, Vec::len));
                    let raw_drafts: Vec<u32> = drafted[ds_pos][..cap_k]
                        .iter()
                        .map(|&t| t.max(0) as u32)
                        .collect();
                    let mod0 = d.logit_mod.clone().unwrap_or_default();
                    let mut step_mods = Vec::with_capacity(cap_k + 1);
                    step_mods.push(mod0);
                    let mut valid_k = 0usize;
                    if let Some(mut pipe) = d.spec_pipeline.clone() {
                        for (j, &dtok) in raw_drafts.iter().enumerate() {
                            if !step_mods[j].mask.is_allowed(dtok) {
                                break;
                            }
                            pipe.on_tokens_committed(d.seq_id, &[dtok]);
                            let entry_j = LogitsBatchEntry {
                                seq_id: d.seq_id,
                                step_pos: d.pos + 1 + j + 1,
                                generated_len: d.generated_len + j + 1,
                                thinking_len: 0,
                                in_thinking: false,
                                apply_loopcd: d.apply_loopcd,
                                params: &d.extended_sampling,
                            };
                            let Ok(mj) = pipe.compute_step_mod(&entry_j, unpadded_vocab, protect_from) else {
                                break;
                            };
                            step_mods.push(mj);
                            valid_k += 1;
                        }
                    } else {
                        for j in 0..cap_k {
                            step_mods.push(step_mods[0].clone());
                            valid_k = j + 1;
                        }
                    }
                    per_seq_drafts[seq_idx] = raw_drafts[..valid_k].to_vec();
                    per_seq_mods[seq_idx] = step_mods;
                }
            }
        }

        let mut per_seq_parents: Vec<Vec<i32>> = vec![Vec::new(); b_len];
        let mut per_seq_depths: Vec<Vec<i32>> = vec![Vec::new(); b_len];
        let mut per_seq_is_tree: Vec<bool> = vec![false; b_len];
        let batch_tree_allowed = std::env::var("SPARK_PLUG_BATCH_TREE").ok().as_deref() == Some("1")
            && b_len <= 16
            && !bdf_seq_indices.is_empty()
            && self.dflash2.as_ref().is_some_and(|df| df.has_batch_tree())
            && self.spark_fast.as_ref().is_some_and(|sf| sf.has_batch_tree_conv())
            && !self.active_lora_plan.has_active_lora
            && !(self.weights.loopcd_omega_max > 0.0
                && self.weights.num_passes >= 2
                && batch.decode_seqs.iter().any(|d| d.apply_loopcd))
            && batch.decode_seqs.iter().all(|d| {
                let ext = &d.extended_sampling;
                ext.temperature <= 0.0
                    && d.logprobs_k.is_none()
                    && !d.return_chosen_logprob
                    && d.banned_ids.is_empty()
                    && d.forced_token.is_none()
                    && ext.repetition_penalty == 1.0
                    && ext.frequency_penalty == 0.0
                    && ext.presence_penalty == 0.0
                    && ext.logit_bias.is_empty()
                    && ext.bad_words_ids.is_empty()
            });
        if !bdf_seq_indices.is_empty() {
            let b_slots: Vec<i32> = bdf_seq_indices.iter().map(|&idx| batch.decode_seqs[idx].slot_id as i32).collect();
            let b_anchors: Vec<i32> = bdf_seq_indices.iter().map(|&idx| batch.decode_seqs[idx].input_token as i32).collect();
            let b_pos: Vec<i32> = bdf_seq_indices.iter().map(|&idx| batch.decode_seqs[idx].pos as i32).collect();
            let b_maxk: Vec<i32> = bdf_seq_indices.iter().map(|&idx| batch.decode_seqs[idx].spec_draft_k.clamp(1, 15) as i32).collect();
            let mut drafted: Vec<Vec<u32>> = if batch_tree_allowed {
                let trees = self.dflash2.as_ref().unwrap()
                    .batch_propose_tree(&b_slots, &b_anchors, &b_pos, &b_maxk, stream)
                    .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                let mut out_d = Vec::with_capacity(trees.len());
                for (bi, (toks, pars, deps, is_t)) in trees.into_iter().enumerate() {
                    let seq_idx = bdf_seq_indices[bi];
                    out_d.push(if toks.len() > 1 { toks[1..].to_vec() } else { Vec::new() });
                    per_seq_parents[seq_idx] = pars;
                    per_seq_depths[seq_idx] = deps;
                    per_seq_is_tree[seq_idx] = is_t;
                }
                out_d
            } else {
                self.dflash2.as_ref().unwrap()
                    .batch_propose(&b_slots, &b_anchors, &b_pos, &b_maxk, stream)
                    .map_err(|e| Self::classify_err(&e, batch_seq_ids))?
            };
            let batch_sam_on = std::env::var("SPARK_PLUG_BATCH_SAM").ok().as_deref() == Some("1");
            if batch_sam_on && b_len <= 8 {
                let min_match: usize = std::env::var("SPARK_PLUG_BATCH_SAM_MIN_MATCH")
                    .ok().and_then(|v| v.parse().ok()).unwrap_or(5).max(3);
                let sam_max_k: usize = std::env::var("SPARK_PLUG_BATCH_SAM_MAX_K")
                    .ok().and_then(|v| v.parse().ok()).unwrap_or(7).clamp(1, 15);
                let sam_max_pos: usize = std::env::var("SPARK_PLUG_BATCH_SAM_MAX_POS")
                    .ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
                let max_total: usize = if b_len <= 4 {
                    std::env::var("SPARK_PLUG_BATCH_DFLASH2_C4_MAX_TOTAL")
                        .ok().and_then(|v| v.parse().ok()).unwrap_or(32)
                } else {
                    64
                };
                let mut cur_total: usize = drafted.iter().map(|v| 1 + v.len()).sum::<usize>()
                    + (b_len.saturating_sub(drafted.len()));
                for (bi, &seq_idx) in bdf_seq_indices.iter().enumerate() {
                    let d = &batch.decode_seqs[seq_idx];
                    if d.slot_id >= self.sam_history_by_slot.len() { continue; }
                    let h = &self.sam_history_by_slot[d.slot_id];
                    if h.len() < d.pos || d.pos < min_match || (sam_max_pos > 0 && d.pos > sam_max_pos) { continue; }
                    let cur_len = d.pos;
                    let anchor = d.input_token as i32;
                    let prev1 = h[cur_len - 1];
                    let prev2 = h[cur_len - 2];
                    let scan_lo = cur_len.saturating_sub(24576).max(min_match - 1);
                    let mut best_mlen = 0usize;
                    let mut best_end = 0usize;
                    // Fast reverse scan matching last 3 tokens (anchor, prev1, prev2)
                    let mut pos = cur_len.saturating_sub(1);
                    while pos > scan_lo {
                        pos -= 1;
                        if h[pos] == anchor && h[pos - 1] == prev1 && h[pos - 2] == prev2 {
                            let mut ml = 3usize;
                            while ml < 32 && pos >= ml && cur_len >= ml && h[pos - ml] == h[cur_len - ml] {
                                ml += 1;
                            }
                            if ml >= min_match && ml > best_mlen && pos + 1 < cur_len {
                                best_mlen = ml;
                                best_end = pos + 1;
                                if ml >= 12 { break; }
                            }
                        }
                    }
                    if best_mlen >= min_match {
                        let avail = (cur_len - best_end).min(sam_max_k);
                        let cap_k = d.spec_draft_k.min(sam_max_k).min(avail);
                        let first_cand = h[best_end].max(0) as u32;
                        let agrees = drafted[bi].is_empty() || drafted[bi][0] == first_cand;
                        let upgrade_tree = per_seq_is_tree[seq_idx]
                            && d.pos >= 4096
                            && cap_k >= 5
                            && (best_mlen >= min_match + 1)
                            && (agrees || best_mlen >= min_match + 3);
                        if cap_k > drafted[bi].len() || upgrade_tree {
                            if agrees || best_mlen >= min_match + 2 {
                                let room = max_total.saturating_sub(cur_total);
                                let new_k = if cap_k > drafted[bi].len() {
                                    (drafted[bi].len() + room).min(cap_k)
                                } else {
                                    cap_k
                                };
                                if new_k > drafted[bi].len() || (upgrade_tree && new_k >= 5) {
                                    let old_len = drafted[bi].len();
                                    let mut merged = Vec::with_capacity(new_k);
                                    for j in 0..new_k {
                                        merged.push(h[best_end + j].max(0) as u32);
                                    }
                                    drafted[bi] = merged;
                                    if new_k >= old_len {
                                        cur_total += new_k - old_len;
                                    } else {
                                        cur_total = cur_total.saturating_sub(old_len - new_k);
                                    }
                                    per_seq_is_tree[seq_idx] = false;
                                    per_seq_parents[seq_idx].clear();
                                    per_seq_depths[seq_idx].clear();
                                }
                            }
                        }
                    }
                }
            }
            for (bi, &seq_idx) in bdf_seq_indices.iter().enumerate() {
                let d = &batch.decode_seqs[seq_idx];
                let raw_drafts = &drafted[bi];
                let mod0 = d.logit_mod.clone().unwrap_or_default();
                let mut step_mods = Vec::with_capacity(raw_drafts.len() + 1);
                step_mods.push(mod0);
                let mut valid_k = 0usize;
                if let Some(mut pipe) = d.spec_pipeline.clone() {
                    for (j, &dtok) in raw_drafts.iter().enumerate() {
                        if !step_mods[j].mask.is_allowed(dtok) {
                            break;
                        }
                        pipe.on_tokens_committed(d.seq_id, &[dtok]);
                        let entry_j = LogitsBatchEntry {
                            seq_id: d.seq_id,
                            step_pos: d.pos + 1 + j + 1,
                            generated_len: d.generated_len + j + 1,
                            thinking_len: 0,
                            in_thinking: false,
                            apply_loopcd: d.apply_loopcd,
                            params: &d.extended_sampling,
                        };
                        let Ok(mj) = pipe.compute_step_mod(&entry_j, unpadded_vocab, protect_from) else {
                            break;
                        };
                        step_mods.push(mj);
                        valid_k += 1;
                    }
                } else {
                    for j in 0..raw_drafts.len() {
                        step_mods.push(step_mods[0].clone());
                        valid_k = j + 1;
                    }
                }
                per_seq_drafts[seq_idx] = raw_drafts[..valid_k].to_vec();
                per_seq_mods[seq_idx] = step_mods;
            }
        }

        // 2. Snapshot pre-verify ShortConv1D state for ALL B slots (1-launch Spark fast path when drafting!)
        let any_drafts = per_seq_drafts.iter().any(|v| !v.is_empty());
        let t_total_est: usize = per_seq_drafts.iter().map(|v| 1 + v.len()).sum();
        let all_slots: Vec<i32> = batch.decode_seqs.iter().map(|d| d.slot_id as i32).collect();
        let used_fast_batch_conv = any_drafts && self.spark_fast.is_some() && b_len <= 16 && t_total_est <= 256;
        if used_fast_batch_conv {
            let rc_s = unsafe { self.spark_fast.as_ref().unwrap().batch_conv_snapshot(&all_slots, stream) };
            if rc_s != 0 {
                return Err(Self::classify_err(&format!("batch_conv_snapshot failed rc={}", rc_s), batch_seq_ids));
            }
        } else if any_drafts {
            self.snapshot_slots_conv_batched(&all_slots)
                .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
        }

        // 3. Build ragged verify descriptors across all B sequences and run target model
        let mut seq_starts = Vec::with_capacity(b_len + 1);
        let mut kv_lens = Vec::with_capacity(b_len);
        let mut seq_slots = Vec::with_capacity(b_len);
        let mut tok_slots = Vec::new();
        let mut tok_pos = Vec::new();
        let mut verify_toks = Vec::new();
        let mut tok_lora_ids = Vec::new();
        let mut max_v_len = 1usize;
        seq_starts.push(0i32);

        for (i, d) in batch.decode_seqs.iter().enumerate() {
            let eff_k = per_seq_drafts[i].len();
            let v_len = 1 + eff_k;
            max_v_len = max_v_len.max(v_len);
            verify_toks.push(d.input_token as i32);
            tok_slots.push(d.slot_id as i32);
            tok_pos.push(d.pos as i32);
            tok_lora_ids.push(d.lora_int_id);
            for (j, &dtok) in per_seq_drafts[i].iter().enumerate() {
                verify_toks.push(dtok as i32);
                tok_slots.push(d.slot_id as i32);
                tok_pos.push((d.pos + 1 + j) as i32);
                tok_lora_ids.push(d.lora_int_id);
            }
            seq_starts.push(verify_toks.len() as i32);
            kv_lens.push((d.pos + v_len) as i32);
            seq_slots.push(d.slot_id as i32);
        }

        let t_total = verify_toks.len();
        let out_indices: Vec<usize> = (0..t_total).collect();
        self.prepare_step_lora_descriptors(&tok_lora_ids, Some(&out_indices))
            .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
        let run_loopcd = self.weights.loopcd_omega_max > 0.0
            && self.weights.num_passes >= 2
            && batch.decode_seqs.iter().any(|d| d.apply_loopcd);

        let mrope_verify: Option<Vec<[i32; 3]>> = if self.uses_mrope_2d() {
            let mut mp = Vec::with_capacity(t_total);
            for (i, d) in batch.decode_seqs.iter().enumerate() {
                let v_len = 1 + per_seq_drafts[i].len();
                for j in 0..v_len {
                    let p = (d.pos + j) as i32 + d.mrope_position_delta;
                    mp.push([p, p, p]);
                }
            }
            Some(mp)
        } else {
            None
        };
        let all_forced_no_lp = batch.decode_seqs.iter().all(|d| {
            d.forced_token.is_some() && d.logprobs_k.is_none() && !d.return_chosen_logprob
        });
        let compute_logits_batch = !all_forced_no_lp;
        let all_mods_identity = per_seq_mods.iter().all(|ms| {
            ms.iter().all(|m| {
                m.mask.allowed_bitmask.is_none()
                    && m.mask.banned_tokens.is_empty()
                    && m.mask.logit_biases.is_empty()
                    && m.penalty_entries.is_empty()
                    && m.forced_token.is_none()
            })
        });
        let all_greedy_simple = compute_logits_batch
            && t_total <= 64
            && !run_loopcd
            && !self.active_lora_plan.has_active_lora
            && all_mods_identity
            && batch.decode_seqs.iter().all(|d| {
                let ext = &d.extended_sampling;
                let has_ext = ext.repetition_penalty != 1.0
                    || ext.frequency_penalty != 0.0
                    || ext.presence_penalty != 0.0
                    || !ext.logit_bias.is_empty()
                    || !ext.bad_words_ids.is_empty();
                ext.temperature <= 0.0
                    && d.logprobs_k.is_none()
                    && !d.return_chosen_logprob
                    && d.banned_ids.is_empty()
                    && !has_ext
            });
        let any_batch_tree = all_greedy_simple
            && used_fast_batch_conv
            && b_len <= 16
            && max_v_len <= 16
            && per_seq_is_tree.iter().any(|&t| t)
            && self.spark_fast.as_ref().is_some_and(|sf| sf.has_batch_tree_conv());
        if any_batch_tree {
            let mut h_is_tree = vec![0i32; b_len];
            let mut h_ms = vec![1i32; b_len];
            let mut h_deps = vec![0i8; b_len * 16];
            let mut h_anc = vec![0u16; b_len * 16];
            let mut h_lags = vec![0i8; b_len * 48];
            for i in 0..b_len {
                let m = (1 + per_seq_drafts[i].len()).min(16);
                h_ms[i] = m as i32;
                if per_seq_is_tree[i] && per_seq_parents[i].len() >= m && per_seq_depths[i].len() >= m {
                    h_is_tree[i] = 1;
                    let pars = &per_seq_parents[i];
                    let deps = &per_seq_depths[i];
                    let mut masks = [0u16; 16];
                    for u in 0..m {
                        h_deps[i * 16 + u] = deps[u] as i8;
                        let par = pars[u];
                        masks[u] = if par >= 0 && (par as usize) < m {
                            masks[par as usize] | (1u16 << u)
                        } else {
                            1u16 << u
                        };
                        h_anc[i * 16 + u] = masks[u];
                        let p1 = par;
                        let l1: i8 = if p1 >= 0 { p1 as i8 } else { -1 };
                        let l2: i8 = if p1 >= 0 {
                            let p2 = pars[p1 as usize];
                            if p2 >= 0 { p2 as i8 } else { -1 }
                        } else { -2 };
                        let l3: i8 = if p1 >= 0 {
                            let p2 = pars[p1 as usize];
                            if p2 >= 0 {
                                let p3 = pars[p2 as usize];
                                if p3 >= 0 { p3 as i8 } else { -1 }
                            } else { -2 }
                        } else { -3 };
                        h_lags[i * 48 + u * 3 + 0] = l1;
                        h_lags[i * 48 + u * 3 + 1] = l2;
                        h_lags[i * 48 + u * 3 + 2] = l3;
                    }
                }
            }
            let rc_tm = unsafe {
                self.spark_fast.as_ref().unwrap().set_batch_tree_meta(
                    b_len as i32, 1, &h_is_tree, &h_ms, &h_deps, &h_anc, &h_lags, stream,
                )
            };
            if rc_tm != 0 {
                return Err(Self::classify_err(&format!("set_batch_tree_meta failed rc={}", rc_tm), batch_seq_ids));
            }
        }
        self.save_batch_verify_conv = used_fast_batch_conv;
        self.use_varlen_affq4_greedy = all_greedy_simple;
        self.allow_varlen_direct_argmax = all_greedy_simple;
        self.used_direct_affq4_argmax = false;
        let exec_res = self.execute_varlen_piecewise(
            self.weights.num_passes,
            t_total,
            b_len,
            max_v_len,
            &seq_starts,
            &kv_lens,
            &seq_slots,
            &tok_slots,
            &tok_pos,
            &verify_toks,
            &out_indices,
            &[],
            &[],
            mrope_verify.as_deref(),
            self.dspark.is_some() || self.dflash2.is_some(),
            compute_logits_batch,
            run_loopcd,
        );
        self.save_batch_verify_conv = false;
        self.use_varlen_affq4_greedy = false;
        self.allow_varlen_direct_argmax = false;
        exec_res.map_err(|e| Self::classify_err(&e, batch_seq_ids))?;

        let direct_argmax = self.used_direct_affq4_argmax;
        self.used_direct_affq4_argmax = false;
        let mut need_prewarp_logprobs = false;
        let mut accepted_counts_all = vec![0usize; b_len];
        let mut accepted_paths_all: Vec<Vec<i32>> = (0..b_len).map(|_| vec![0i32]).collect();
        let mut committed_tokens_all: Vec<Vec<u32>> = vec![Vec::new(); b_len];
        if direct_argmax && compute_logits_batch {
            let mut h_best = vec![0i32; t_total];
            unsafe {
                self.weights.lib.d2h_async(
                    h_best.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.d_spec_best_idx.as_ptr(),
                    t_total * 4,
                    stream,
                ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                let rc = (self.weights.lib.cuda_stream_sync)(stream);
                if rc != 0 {
                    return Err(Self::classify_err(&format!("direct argmax sync rc={}", rc), batch_seq_ids));
                }
            }
            for seq_idx in 0..b_len {
                let drafts = &per_seq_drafts[seq_idx];
                let row0 = seq_starts[seq_idx] as usize;
                let mut acc = 0usize;
                let mut comm = Vec::with_capacity(drafts.len() + 1);
                let mut path = Vec::with_capacity(drafts.len() + 1);
                if any_batch_tree && per_seq_is_tree[seq_idx] && per_seq_parents[seq_idx].len() >= 1 + drafts.len() {
                    let pars = &per_seq_parents[seq_idx];
                    let v_len = 1 + drafts.len();
                    let mut u = 0usize;
                    path.push(0i32);
                    loop {
                        let t_tok = h_best[row0 + u].max(0) as u32;
                        comm.push(t_tok);
                        let mut next_u = None;
                        for v in 1..v_len {
                            if pars[v] == u as i32 && drafts[v - 1] == t_tok {
                                next_u = Some(v);
                                break;
                            }
                        }
                        if let Some(v) = next_u {
                            path.push(v as i32);
                            acc += 1;
                            u = v;
                        } else {
                            break;
                        }
                    }
                } else {
                    path.push(0i32);
                    for (j, &dtok) in drafts.iter().enumerate() {
                        let t_tok = h_best[row0 + j].max(0) as u32;
                        comm.push(t_tok);
                        if t_tok == dtok {
                            acc += 1;
                            path.push((j + 1) as i32);
                        } else {
                            break;
                        }
                    }
                    if acc == drafts.len() {
                        comm.push(h_best[row0 + drafts.len()].max(0) as u32);
                    }
                }
                accepted_counts_all[seq_idx] = acc;
                committed_tokens_all[seq_idx] = comm;
                accepted_paths_all[seq_idx] = path;
            }
        } else if compute_logits_batch {
        // 4. Apply target LogitsProcessorPipeline + LoopCD to all t_total verify rows
        let mut logit_rows: Vec<(&ExtendedSamplingParams, Option<&StepLogitMod>, bool, &[i32])> =
            Vec::with_capacity(t_total);
        let mut target_params_gpu: Vec<SampleParamsGpu> = Vec::with_capacity(t_total);
        for (i, d) in batch.decode_seqs.iter().enumerate() {
            let v_len = 1 + per_seq_drafts[i].len();
            for j in 0..v_len {
                let banned: &[i32] = if j == 0 { &d.banned_ids } else { &[] };
                logit_rows.push((
                    &d.extended_sampling,
                    per_seq_mods[i].get(j),
                    d.apply_loopcd,
                    banned,
                ));
                target_params_gpu.push(
                    d.extended_sampling
                        .to_sample_params_gpu(unified_spec_decode_rng_step_pos(d.pos, j)),
                );
            }
        }
        self.apply_logit_mods_batch(&logit_rows, run_loopcd)
            .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;

        // Preserve post-mod, pre-warp logits in `loopcd_logits_p1` (unused after step 4)
        // when any sequence requests decode logprobs or beam candidates (#188).
        need_prewarp_logprobs = batch
            .decode_seqs
            .iter()
            .any(|d| d.logprobs_k.is_some() || d.return_chosen_logprob);
        if need_prewarp_logprobs && t_total > 0 {
            let copy_bytes = t_total * unpadded_vocab * 2;
            if copy_bytes > self.scratch.loopcd_logits_p1.bytes {
                self.scratch.loopcd_logits_p1 = DeviceBuf::alloc(self.weights.lib.clone(), copy_bytes)
                    .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
            }
            let rc = unsafe {
                (self.weights.lib.cuda_d2d)(
                    self.scratch.loopcd_logits_p1.as_mut_ptr(),
                    self.scratch.logits.as_ptr(),
                    copy_bytes,
                    stream,
                )
            };
            if rc != 0 {
                return Err(Self::classify_err(
                    &format!("pre-warp logits copy failed rc={}", rc),
                    batch_seq_ids,
                ));
            }
        }

        // 5. Warp target logits once over 0..t_total, then verify DSpark & N-gram/non-spec cleanly
        unsafe {
            let p_bytes = std::mem::size_of_val(target_params_gpu.as_slice());
            if p_bytes > self.scratch.d_sample_params.bytes {
                self.scratch.d_sample_params = DeviceBuf::alloc(self.weights.lib.clone(), p_bytes)
                    .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
            }
            self.weights.lib.h2d_async(
                self.scratch.d_sample_params.as_mut_ptr(),
                target_params_gpu.as_ptr() as *const std::ffi::c_void,
                p_bytes,
                stream,
            ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
            self.weights.lib.sample_warp_batch_bf16(
                self.scratch.logits.as_mut_ptr(),
                self.scratch.d_sample_params.as_ptr() as *const SampleParamsGpu,
                std::ptr::null_mut(),
                self.scratch.d_spec_z_max.as_mut_ptr() as *mut f32,
                self.scratch.d_spec_log_z.as_mut_ptr() as *mut f32,
                self.scratch.d_spec_best_idx.as_mut_ptr() as *mut i32,
                t_total,
                unpadded_vocab,
                unpadded_vocab,
                1,
                0,
                stream,
            ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
        }

        let ds_set: HashSet<usize> = ds_seq_indices.iter().copied().collect();

        if !ds_seq_indices.is_empty() {
            let ds_len = ds_seq_indices.len();
            let stride = model_draft_k.max(1);
            let mut ds_verify_seqs = Vec::with_capacity(ds_len);
            let mut ds_draft_flat = vec![0i32; ds_len * stride];
            for (ds_b, &seq_idx) in ds_seq_indices.iter().enumerate() {
                let d = &batch.decode_seqs[seq_idx];
                let drafts = &per_seq_drafts[seq_idx];
                for (j, &tok) in drafts.iter().enumerate() {
                    ds_draft_flat[ds_b * stride + j] = tok as i32;
                }
                ds_verify_seqs.push(SpecVerifySeqGpu {
                    req_seed: d.extended_sampling.seed,
                    ctx_pos: unified_decode_rng_step_pos(d.pos) as i32,
                    verify_row_start: seq_starts[seq_idx],
                    draft_len: drafts.len() as i32,
                    is_ngram: 0,
                });
            }
            let commit_stride = stride + 1;
            let mut h_acc = vec![0i32; ds_len];
            let mut h_comm = vec![0i32; ds_len * commit_stride];
            if let Some(ref ds) = self.dspark {
                unsafe {
                    if ds_len * std::mem::size_of::<SpecVerifySeqGpu>() > self.scratch.d_spec_verify_seqs.bytes {
                        self.scratch.d_spec_verify_seqs = DeviceBuf::alloc(self.weights.lib.clone(), ds_len * std::mem::size_of::<SpecVerifySeqGpu>())
                            .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                    }
                    if ds_draft_flat.len() * 4 > self.scratch.d_spec_draft_tokens.bytes {
                        self.scratch.d_spec_draft_tokens = DeviceBuf::alloc(self.weights.lib.clone(), ds_draft_flat.len() * 4)
                            .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                    }
                    if ds_len * commit_stride * 4 > self.scratch.d_spec_committed_tokens.bytes {
                        self.scratch.d_spec_committed_tokens = DeviceBuf::alloc(self.weights.lib.clone(), ds_len * commit_stride * 4)
                            .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                    }
                    self.weights.lib.h2d_async(
                        self.scratch.d_spec_verify_seqs.as_mut_ptr(),
                        ds_verify_seqs.as_ptr() as *const std::ffi::c_void,
                        std::mem::size_of_val(ds_verify_seqs.as_slice()),
                        stream,
                    ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                    self.weights.lib.h2d_async(
                        self.scratch.d_spec_draft_tokens.as_mut_ptr(),
                        ds_draft_flat.as_ptr() as *const std::ffi::c_void,
                        ds_draft_flat.len() * 4,
                        stream,
                    ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                    let d_logits_ptr = ds.draft_logits_dev().as_ptr();
                    let d_params_ptr = ds.draft_verify_params_dev().as_ptr() as *const SampleParamsGpu;
                    let d_zmax_ptr = ds.draft_z_max_dev().as_ptr() as *const f32;
                    let d_logz_ptr = ds.draft_log_z_dev().as_ptr() as *const f32;
                    self.weights.lib.spec_reject_verify_batch_bf16(
                        self.scratch.logits.as_ptr(),
                        self.scratch.d_sample_params.as_ptr() as *const SampleParamsGpu,
                        self.scratch.d_spec_z_max.as_ptr() as *const f32,
                        self.scratch.d_spec_log_z.as_ptr() as *const f32,
                        self.scratch.d_spec_best_idx.as_ptr() as *const i32,
                        d_logits_ptr,
                        d_params_ptr,
                        d_zmax_ptr,
                        d_logz_ptr,
                        self.scratch.d_spec_draft_tokens.as_ptr() as *const i32,
                        self.scratch.d_spec_verify_seqs.as_ptr() as *const SpecVerifySeqGpu,
                        self.scratch.d_spec_accepted_counts.as_mut_ptr() as *mut i32,
                        self.scratch.d_spec_committed_tokens.as_mut_ptr() as *mut i32,
                        ds_len,
                        stride,
                        unpadded_vocab,
                        unpadded_vocab,
                        unpadded_vocab,
                        stream,
                    ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                    self.weights.lib.d2h_async(
                        h_acc.as_mut_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_spec_accepted_counts.as_ptr(),
                        ds_len * 4,
                        stream,
                    ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                    self.weights.lib.d2h_async(
                        h_comm.as_mut_ptr() as *mut std::ffi::c_void,
                        self.scratch.d_spec_committed_tokens.as_ptr(),
                        h_comm.len() * 4,
                        stream,
                    ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                    let rc = (self.weights.lib.cuda_stream_sync)(stream);
                    if rc != 0 {
                        return Err(Self::classify_err(&format!("dspark verify sync rc={}", rc), batch_seq_ids));
                    }
                }
            }
            for (ds_b, &seq_idx) in ds_seq_indices.iter().enumerate() {
                let eff_k = per_seq_drafts[seq_idx].len();
                let acc = (h_acc[ds_b].max(0) as usize).min(eff_k);
                accepted_counts_all[seq_idx] = acc;
                let base = ds_b * commit_stride;
                committed_tokens_all[seq_idx] = h_comm[base..base + acc + 1]
                    .iter()
                    .map(|&t| t.max(0) as u32)
                    .collect();
            }
        }

        let ng_indices: Vec<usize> = (0..b_len).filter(|i| !ds_set.contains(i)).collect();
        if !ng_indices.is_empty() {
            let ng_len = ng_indices.len();
            let max_ng_k = ng_indices
                .iter()
                .map(|&idx| per_seq_drafts[idx].len())
                .max()
                .unwrap_or(0)
                .max(1);
            let mut ng_verify_seqs = Vec::with_capacity(ng_len);
            let mut ng_draft_flat = vec![0i32; ng_len * max_ng_k];
            for (ng_b, &seq_idx) in ng_indices.iter().enumerate() {
                let d = &batch.decode_seqs[seq_idx];
                let drafts = &per_seq_drafts[seq_idx];
                for (j, &tok) in drafts.iter().enumerate() {
                    ng_draft_flat[ng_b * max_ng_k + j] = tok as i32;
                }
                ng_verify_seqs.push(SpecVerifySeqGpu {
                    req_seed: d.extended_sampling.seed,
                    ctx_pos: unified_decode_rng_step_pos(d.pos) as i32,
                    verify_row_start: seq_starts[seq_idx],
                    draft_len: drafts.len() as i32,
                    is_ngram: 1,
                });
            }
            let commit_stride = max_ng_k + 1;
            let mut h_acc = vec![0i32; ng_len];
            let mut h_comm = vec![0i32; ng_len * commit_stride];
            unsafe {
                if ng_len * std::mem::size_of::<SpecVerifySeqGpu>() > self.scratch.d_spec_verify_seqs.bytes {
                    self.scratch.d_spec_verify_seqs = DeviceBuf::alloc(self.weights.lib.clone(), ng_len * std::mem::size_of::<SpecVerifySeqGpu>())
                        .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                }
                if ng_draft_flat.len() * 4 > self.scratch.d_spec_draft_tokens.bytes {
                    self.scratch.d_spec_draft_tokens = DeviceBuf::alloc(self.weights.lib.clone(), ng_draft_flat.len() * 4)
                        .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                }
                if ng_len * commit_stride * 4 > self.scratch.d_spec_committed_tokens.bytes {
                    self.scratch.d_spec_committed_tokens = DeviceBuf::alloc(self.weights.lib.clone(), ng_len * commit_stride * 4)
                        .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                }
                self.weights.lib.h2d_async(
                    self.scratch.d_spec_verify_seqs.as_mut_ptr(),
                    ng_verify_seqs.as_ptr() as *const std::ffi::c_void,
                    std::mem::size_of_val(ng_verify_seqs.as_slice()),
                    stream,
                ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                self.weights.lib.h2d_async(
                    self.scratch.d_spec_draft_tokens.as_mut_ptr(),
                    ng_draft_flat.as_ptr() as *const std::ffi::c_void,
                    ng_draft_flat.len() * 4,
                    stream,
                ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                self.weights.lib.spec_reject_verify_batch_bf16(
                    self.scratch.logits.as_ptr(),
                    self.scratch.d_sample_params.as_ptr() as *const SampleParamsGpu,
                    self.scratch.d_spec_z_max.as_ptr() as *const f32,
                    self.scratch.d_spec_log_z.as_ptr() as *const f32,
                    self.scratch.d_spec_best_idx.as_ptr() as *const i32,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.scratch.d_spec_draft_tokens.as_ptr() as *const i32,
                    self.scratch.d_spec_verify_seqs.as_ptr() as *const SpecVerifySeqGpu,
                    self.scratch.d_spec_accepted_counts.as_mut_ptr() as *mut i32,
                    self.scratch.d_spec_committed_tokens.as_mut_ptr() as *mut i32,
                    ng_len,
                    max_ng_k,
                    unpadded_vocab,
                    unpadded_vocab,
                    unpadded_vocab,
                    stream,
                ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                self.weights.lib.d2h_async(
                    h_acc.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.d_spec_accepted_counts.as_ptr(),
                    ng_len * 4,
                    stream,
                ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                self.weights.lib.d2h_async(
                    h_comm.as_mut_ptr() as *mut std::ffi::c_void,
                    self.scratch.d_spec_committed_tokens.as_ptr(),
                    h_comm.len() * 4,
                    stream,
                ).map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
                let rc = (self.weights.lib.cuda_stream_sync)(stream);
                if rc != 0 {
                    return Err(Self::classify_err(&format!("ngram verify sync rc={}", rc), batch_seq_ids));
                }
            }
            for (ng_b, &seq_idx) in ng_indices.iter().enumerate() {
                let eff_k = per_seq_drafts[seq_idx].len();
                let acc = (h_acc[ng_b].max(0) as usize).min(eff_k);
                accepted_counts_all[seq_idx] = acc;
                let base = ng_b * commit_stride;
                committed_tokens_all[seq_idx] = h_comm[base..base + acc + 1]
                    .iter()
                    .map(|&t| t.max(0) as u32)
                    .collect();
            }
        }

        } // end if compute_logits_batch

        // 6. Initialize SeqStepOutput + compute per-token logprobs BEFORE replay/aux overwrite
        let mut lp_rows = Vec::new();
        for (i, d) in batch.decode_seqs.iter().enumerate() {
            if let Some(ft) = d.forced_token {
                accepted_counts_all[i] = 0;
                committed_tokens_all[i] = vec![ft.max(0) as u32];
            }
            let eff_k = per_seq_drafts[i].len();
            let acc = accepted_counts_all[i];
            let emitted = committed_tokens_all[i].clone();
            if eff_k > 0 {
                pending.spec_draft_tokens += eff_k as u64;
                pending.spec_accepted_tokens += acc as u64;
                if pending.spec_accepted_per_pos.len() < eff_k {
                    pending.spec_accepted_per_pos.resize(eff_k, 0);
                }
                for item in pending.spec_accepted_per_pos.iter_mut().take(acc) {
                    *item += 1;
                }
            }
            let seq_out_idx = pending.seq_outputs.len();
            pending.seq_outputs.push(SeqStepOutput {
                seq_id: d.seq_id,
                new_tokens: emitted.clone(),
                spec_drafted: eff_k,
                spec_accepted: acc,
                ..Default::default()
            });
            if d.logprobs_k.is_some() || d.return_chosen_logprob {
                for (j, &tok) in emitted.iter().enumerate() {
                    lp_rows.push((
                        seq_out_idx,
                        seq_starts[i] as usize + j,
                        tok as i32,
                        d.return_chosen_logprob && j == 0,
                        d.logprobs_k,
                    ));
                }
            } else {
                pending.seq_outputs[seq_out_idx].token_logprobs = vec![0.0; emitted.len()];
            }
        }

        if !lp_rows.is_empty() {
            let lp_logits_ptr = if need_prewarp_logprobs {
                self.scratch.loopcd_logits_p1.as_ptr()
            } else {
                self.scratch.logits.as_ptr()
            };
            self.compute_decode_logprobs_batch_with_ptr(
                lp_logits_ptr,
                &lp_rows,
                &mut pending.seq_outputs,
                pending.beam_top_k,
            )
            .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
        }

        // 7. Zero-Replay Batch Conv + Tree Path KV/Aux Compaction + Single-Shot Aux Commit!
        if any_batch_tree {
            let zeros = vec![0i32; b_len];
            let ms16 = vec![16i32; b_len];
            let z_deps = vec![0i8; b_len * 16];
            let z_anc = vec![0u16; b_len * 16];
            let z_lags = vec![0i8; b_len * 48];
            let _ = unsafe {
                self.spark_fast.as_ref().unwrap().set_batch_tree_meta(
                    b_len as i32, 0, &zeros, &ms16, &z_deps, &z_anc, &z_lags, stream,
                )
            };
        }
        let mut full_accept_aux = Vec::new();
        let mut all_accept_aux = Vec::with_capacity(b_len);
        let mut replay_indices = Vec::new();
        let h_usize_c = self.weights.config.text_config.hidden_size;
        for i in 0..b_len {
            let eff_k = per_seq_drafts[i].len();
            let acc = accepted_counts_all[i];
            let d = &batch.decode_seqs[i];
            let row0 = seq_starts[i] as usize;
            let has_tree_path = any_batch_tree && accepted_paths_all[i].len() == 1 + acc;
            if has_tree_path {
                let path = &accepted_paths_all[i];
                let non_contig = path.iter().enumerate().any(|(j, &node)| node as usize != j);
                if non_contig {
                    let sf = self.spark_fast.as_ref().unwrap();
                    let rc_kv = unsafe { sf.kv_compact_path(d.slot_id as i32, d.pos as i32, path, stream) };
                    if rc_kv != 0 {
                        return Err(Self::classify_err(&format!("batch kv_compact_path failed rc={}", rc_kv), batch_seq_ids));
                    }
                    if self.dspark.is_some() || self.dflash2.is_some() {
                        let off_b = row0 * h_usize_c * 2;
                        let aux_ptrs = [
                            (self.scratch.aux[0].as_mut_ptr() as usize + off_b) as *mut std::ffi::c_void,
                            (self.scratch.aux[1].as_mut_ptr() as usize + off_b) as *mut std::ffi::c_void,
                            (self.scratch.aux[2].as_mut_ptr() as usize + off_b) as *mut std::ffi::c_void,
                            (self.scratch.aux[3].as_mut_ptr() as usize + off_b) as *mut std::ffi::c_void,
                        ];
                        let rc_ax = unsafe { sf.aux_compact_path(aux_ptrs, h_usize_c as i32, path, stream) };
                        if rc_ax != 0 {
                            return Err(Self::classify_err(&format!("batch aux_compact_path failed rc={}", rc_ax), batch_seq_ids));
                        }
                    }
                }
            }
            if d.slot_id < self.sam_history_by_slot.len() {
                let h = &mut self.sam_history_by_slot[d.slot_id];
                if d.pos <= h.len() {
                    h.truncate(d.pos);
                }
                if d.pos == h.len() {
                    if has_tree_path {
                        for &node in &accepted_paths_all[i] {
                            h.push(verify_toks[row0 + node as usize]);
                        }
                    } else {
                        h.extend_from_slice(&verify_toks[row0..row0 + 1 + acc]);
                    }
                }
            }
            if let Some(ref df) = self.dflash2 {
                let mut accepted_toks = Vec::with_capacity(2 + acc);
                if has_tree_path {
                    for &node in &accepted_paths_all[i] {
                        accepted_toks.push(verify_toks[row0 + node as usize]);
                    }
                } else {
                    accepted_toks.extend_from_slice(&verify_toks[row0..row0 + 1 + acc]);
                }
                if let Some(&last_tok) = committed_tokens_all[i].last() {
                    accepted_toks.push(last_tok as i32);
                }
                df.ingest_tokens(d.slot_id, &accepted_toks, false);
            }
            all_accept_aux.push((d.slot_id, d.pos, row0, 1 + acc));
            if any_batch_tree || acc < eff_k {
                replay_indices.push(i);
            } else {
                full_accept_aux.push((d.slot_id, d.pos, row0, 1 + acc));
            }
        }
        if used_fast_batch_conv {
            if (self.dspark.is_some() || self.dflash2.is_some()) && !all_accept_aux.is_empty() {
                self.commit_varlen_dspark_aux(&all_accept_aux)
                    .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
            }
            if !replay_indices.is_empty() {
                let mut r_slots = Vec::with_capacity(replay_indices.len());
                let mut r_starts = Vec::with_capacity(replay_indices.len());
                let mut r_keeps = Vec::with_capacity(replay_indices.len());
                if any_batch_tree {
                    let mut r_paths = vec![0i32; replay_indices.len() * 16];
                    for (ri, &i) in replay_indices.iter().enumerate() {
                        r_slots.push(batch.decode_seqs[i].slot_id as i32);
                        r_starts.push(seq_starts[i]);
                        let acc = accepted_counts_all[i];
                        r_keeps.push((1 + acc) as i32);
                        if accepted_paths_all[i].len() == 1 + acc {
                            for (j, &nd) in accepted_paths_all[i].iter().enumerate().take(16) {
                                r_paths[ri * 16 + j] = nd;
                            }
                        } else {
                            for j in 0..(1 + acc).min(16) {
                                r_paths[ri * 16 + j] = j as i32;
                            }
                        }
                    }
                    let rc_rr = unsafe {
                        self.spark_fast.as_ref().unwrap().batch_conv_restore_replay_paths(
                            &r_slots, &r_starts, &r_keeps, &r_paths, stream,
                        )
                    };
                    if rc_rr != 0 {
                        return Err(Self::classify_err(&format!("batch_conv_restore_replay_paths failed rc={}", rc_rr), batch_seq_ids));
                    }
                } else {
                    for &i in &replay_indices {
                        r_slots.push(batch.decode_seqs[i].slot_id as i32);
                        r_starts.push(seq_starts[i]);
                        r_keeps.push((1 + accepted_counts_all[i]) as i32);
                    }
                    let rc_rr = unsafe {
                        self.spark_fast.as_ref().unwrap().batch_conv_restore_replay(
                            &r_slots, &r_starts, &r_keeps, stream,
                        )
                    };
                    if rc_rr != 0 {
                        return Err(Self::classify_err(&format!("batch_conv_restore_replay failed rc={}", rc_rr), batch_seq_ids));
                    }
                }
            }
            replay_indices.clear();
        } else if (self.dspark.is_some() || self.dflash2.is_some()) && !full_accept_aux.is_empty() {
            self.commit_varlen_dspark_aux(&full_accept_aux)
                .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
        }

        if !replay_indices.is_empty() {
            let replay_slots: Vec<i32> = replay_indices
                .iter()
                .map(|&i| batch.decode_seqs[i].slot_id as i32)
                .collect();
            self.restore_slots_conv_batched(&replay_slots)
                .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;

            let mut r_seq_starts = Vec::with_capacity(replay_indices.len() + 1);
            let mut r_kv_lens = Vec::with_capacity(replay_indices.len());
            let mut r_seq_slots = Vec::with_capacity(replay_indices.len());
            let mut r_tok_slots = Vec::new();
            let mut r_tok_pos = Vec::new();
            let mut r_toks = Vec::new();
            let mut r_tok_lora_ids = Vec::new();
            let mut r_max_q = 1usize;
            let mut r_aux_spans = Vec::with_capacity(replay_indices.len());
            r_seq_starts.push(0i32);

            for &i in &replay_indices {
                let d = &batch.decode_seqs[i];
                let acc = accepted_counts_all[i];
                let keep_len = 1 + acc;
                r_max_q = r_max_q.max(keep_len);
                let orig_start = seq_starts[i] as usize;
                let r_start = r_toks.len();
                for j in 0..keep_len {
                    r_toks.push(verify_toks[orig_start + j]);
                    r_tok_slots.push(d.slot_id as i32);
                    r_tok_pos.push((d.pos + j) as i32);
                    r_tok_lora_ids.push(d.lora_int_id);
                }
                r_seq_starts.push(r_toks.len() as i32);
                r_kv_lens.push((d.pos + keep_len) as i32);
                r_seq_slots.push(d.slot_id as i32);
                r_aux_spans.push((d.slot_id, d.pos, r_start, keep_len));
            }
            self.prepare_step_lora_descriptors(&r_tok_lora_ids, None)
                .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
            let mrope_replay: Option<Vec<[i32; 3]>> = if self.uses_mrope_2d() {
                let mut mp = Vec::with_capacity(r_toks.len());
                for &i in &replay_indices {
                    let d = &batch.decode_seqs[i];
                    let keep_len = 1 + accepted_counts_all[i];
                    for j in 0..keep_len {
                        let p = (d.pos + j) as i32 + d.mrope_position_delta;
                        mp.push([p, p, p]);
                    }
                }
                Some(mp)
            } else {
                None
            };
            self.execute_varlen_piecewise(
                self.weights.num_passes,
                r_toks.len(),
                replay_indices.len(),
                r_max_q,
                &r_seq_starts,
                &r_kv_lens,
                &r_seq_slots,
                &r_tok_slots,
                &r_tok_pos,
                &r_toks,
                &[],
                &[],
                &[],
                mrope_replay.as_deref(),
                self.dspark.is_some(),
                false,
                false,
            )
            .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
            if self.dspark.is_some() {
                self.commit_varlen_dspark_aux(&r_aux_spans)
                    .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
            }
        }

        pending.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        for &(slot_id_c, ref pages) in post_captures {
            self.capture_conv_to_pages(slot_id_c, pages)
                .map_err(|e| Self::classify_err(&e, batch_seq_ids))?;
        }
        Ok(())
    }
}

#[cfg(feature = "native")]
impl BatchExecutor for InklingBatchExecutor {
    type Decoder = Arc<tokenizers::Tokenizer>;
    type PendingStep = PendingBatchStep;

    fn decoder(&self) -> Self::Decoder {
        self.weights.tokenizer.clone()
    }

    fn vocab_size(&self) -> usize {
        self.weights.vocab_size
    }

    fn unpadded_vocab_size(&self) -> usize {
        self.weights.unpadded_vocab_size
    }

    fn protect_special_from_id(&self) -> u32 {
        self.weights.protect_special_from_id.max(0) as u32
    }

    fn max_model_len(&self) -> usize {
        self.kv_block_tokens
            .saturating_mul(self.max_blocks_per_seq)
            .min(self.weights.max_position_embeddings.max(1))
    }

    fn kv_block_tokens(&self) -> usize {
        self.kv_block_tokens
    }

    fn eos_token_ids(&self) -> &[i32] {
        &self.weights.eos_token_ids
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.weights.tokenizer.token_to_id(token)
    }

    fn build_tok_env(&self) -> Result<Option<toktrie::TokEnv>, EngineError> {
        let eos_u32: Vec<u32> = self
            .weights
            .eos_token_ids
            .iter()
            .filter_map(|&id| if id >= 0 { Some(id as u32) } else { None })
            .collect();
        let env = crate::inkling_engine::guided::build_hf_tok_env(
            &self.weights.tokenizer,
            self.weights.unpadded_vocab_size,
            &eos_u32,
        )?;
        Ok(Some(env))
    }

    fn tokenize_bad_words(&self, words: &[String]) -> Result<Vec<Vec<u32>>, EngineError> {
        Ok(crate::inkling_engine::sampler::tokenize_bad_words(
            &self.weights.tokenizer,
            words,
        ))
    }

    fn default_tool_call_parser(&self) -> &str {
        &self.weights.default_tool_call_parser
    }

    fn default_reasoning_parser(&self) -> &str {
        &self.weights.default_reasoning_parser
    }

    fn default_tool_loop_guard(&self) -> ToolLoopGuardConfig {
        self.weights.default_tool_loop_guard
    }

    fn default_spaces_between_special_tokens(&self) -> bool {
        self.weights.default_spaces_between_special_tokens
    }

    fn default_clean_up_tokenization_spaces(&self) -> bool {
        self.weights.default_clean_up_tokenization_spaces
    }

    fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, EngineError> {
        encode_with_optional_bos(
            &self.weights.tokenizer,
            self.weights.tokenizer_meta.as_ref(),
            text,
            add_special_tokens,
        )
    }

    fn detokenize(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
        spaces_between_special_tokens: Option<bool>,
        clean_up_tokenization_spaces: Option<bool>,
    ) -> Result<String, EngineError> {
        let detok = FastIncrementalDetokenizer::new(
            self.weights.tokenizer.clone(),
            DetokenizerConfig {
                skip_special_tokens,
                spaces_between_special_tokens: spaces_between_special_tokens
                    .unwrap_or(self.weights.default_spaces_between_special_tokens),
                clean_up_tokenization_spaces: clean_up_tokenization_spaces
                    .unwrap_or(self.weights.default_clean_up_tokenization_spaces),
                stop_strings: Vec::new(),
                include_stop_str_in_output: false,
            },
        );
        detok
            .decode_full(ids)
            .map_err(|e| EngineError::invalid_request(format!("invalid token_ids: {}", e)))
    }

    fn supports_vision(&self) -> bool {
        self.weights.vision_tower.is_some()
    }

    fn check_device_health(&self) -> bool {
        if !self.healthy.load(Ordering::Acquire) {
            return false;
        }
        let rc = unsafe { (self.weights.lib.cuda_stream_sync)(self.stream) };
        if rc != 0 {
            self.healthy.store(false, Ordering::Release);
            if let Ok(mut g) = self.dead_reason.lock() {
                if g.is_none() {
                    *g = Some(format!("idle cuda_stream_sync failed rc={}", rc));
                }
            }
            return false;
        }
        true
    }

    fn release_slot(&mut self, slot_id: usize) {
        self.conv_restored_slots.remove(&slot_id);
        for m in &mut self.group_mappers {
            m.release_slot(slot_id);
        }
        if let Some(pos_ref) = self.dspark_ctx_pos_by_slot.get_mut(slot_id) {
            *pos_ref = 0;
        }
        if slot_id < self.dspark_aux_ready_by_slot.len() {
            self.dspark_aux_ready_by_slot[slot_id] = false;
        }
        if let Some(ref df) = self.dflash2 {
            df.ingest_tokens(slot_id, &[], true);
            df.batch_reset_slot(slot_id);
        }
    }

    fn release_pending_blocks(&mut self, blocks: &[(usize, u32)]) {
        unwind_swap_in_slabs(&mut self.group_mappers, blocks);
    }

    fn release_pending_swap_slabs(&mut self) {
        self.clear_cow_sources();
        self.conv_restored_slots.clear();
        let pending: Vec<(usize, u32)> = self
            .pending_swap_in_slabs
            .drain(..)
            .map(|(_, gid, bid)| (gid, bid))
            .collect();
        unwind_swap_in_slabs(&mut self.group_mappers, &pending);
    }

    fn retain_pending_swap_slabs(&mut self, live_seq_ids: &HashSet<u64>) {
        let mut to_release: Vec<(usize, u32)> = Vec::new();
        self.pending_swap_in_slabs.retain(|&(sid, gid, bid)| {
            if live_seq_ids.contains(&sid) {
                true
            } else {
                to_release.push((gid, bid));
                false
            }
        });
        if !to_release.is_empty() {
            unwind_swap_in_slabs(&mut self.group_mappers, &to_release);
        }
    }

    fn prepare_cow_sources(&mut self, cow_copies: &[CowCopyOp]) {
        for cow in cow_copies {
            if let Some(gm) = self.group_mappers.get_mut(cow.group_id) {
                gm.set_cow_protected_src(cow.src_block.0);
            }
        }
    }

    fn clear_cow_sources(&mut self) {
        for gm in &mut self.group_mappers {
            gm.clear_cow_protected_srcs();
        }
    }

    fn reset_prefix_cache(&mut self) {
        for m in &mut self.group_mappers {
            let _ = m.reset_prefix_cache();
        }
        if let Some(ref mut cm) = self.conv_mapper {
            cm.reset_prefix_cache();
        }
    }

    fn copy_slot_conv(&mut self, src_slot: usize, dst_slot: usize) -> Result<(), BatchExecError> {
        if src_slot == dst_slot {
            return Ok(());
        }
        if src_slot >= self.max_num_seqs || dst_slot >= self.max_num_seqs {
            return Err(BatchExecError::FatalDeviceError {
                message: format!(
                    "copy_slot_conv slot OOB: src={} dst={} max={}",
                    src_slot, dst_slot, self.max_num_seqs
                ),
            });
        }
        self.conv_restored_slots.remove(&dst_slot);
        let tc = &self.weights.config.text_config;
        let k_conv = tc.sconv_kernel_size.max(1);
        let kv_bytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
        let h_bytes = tc.hidden_size * k_conv * 2;
        let stream = self.stream;
        unsafe {
            for e in 0..self.eff_layers {
                let k_src = (self.scratch.multi_k_conv[e].as_ptr() as *const u8).add(src_slot * kv_bytes)
                    as *const std::ffi::c_void;
                let k_dst = (self.scratch.multi_k_conv[e].as_mut_ptr() as *mut u8).add(dst_slot * kv_bytes)
                    as *mut std::ffi::c_void;
                let v_src = (self.scratch.multi_v_conv[e].as_ptr() as *const u8).add(src_slot * kv_bytes)
                    as *const std::ffi::c_void;
                let v_dst = (self.scratch.multi_v_conv[e].as_mut_ptr() as *mut u8).add(dst_slot * kv_bytes)
                    as *mut std::ffi::c_void;
                let a_src = (self.scratch.multi_attn_conv[e].as_ptr() as *const u8)
                    .add(src_slot * h_bytes) as *const std::ffi::c_void;
                let a_dst = (self.scratch.multi_attn_conv[e].as_mut_ptr() as *mut u8)
                    .add(dst_slot * h_bytes) as *mut std::ffi::c_void;
                let m_src = (self.scratch.multi_mlp_conv[e].as_ptr() as *const u8)
                    .add(src_slot * h_bytes) as *const std::ffi::c_void;
                let m_dst = (self.scratch.multi_mlp_conv[e].as_mut_ptr() as *mut u8)
                    .add(dst_slot * h_bytes) as *mut std::ffi::c_void;
                let r1 = (self.weights.lib.cuda_d2d)(k_dst, k_src, kv_bytes, stream);
                let r2 = (self.weights.lib.cuda_d2d)(v_dst, v_src, kv_bytes, stream);
                let r3 = (self.weights.lib.cuda_d2d)(a_dst, a_src, h_bytes, stream);
                let r4 = (self.weights.lib.cuda_d2d)(m_dst, m_src, h_bytes, stream);
                if r1 != 0 || r2 != 0 || r3 != 0 || r4 != 0 {
                    return Err(Self::classify_err(
                        &format!("copy_slot_conv cuda_d2d failed rc=({},{},{},{})", r1, r2, r3, r4),
                        &[],
                    ));
                }
            }
        }
        if let Some(ref mut ds) = self.dspark {
            ds.copy_slot_state(src_slot, dst_slot, stream)
                .map_err(|e| Self::classify_err(&e, &[]))?;
        }
        if src_slot < self.dspark_ctx_pos_by_slot.len()
            && dst_slot < self.dspark_ctx_pos_by_slot.len()
        {
            self.dspark_ctx_pos_by_slot[dst_slot] = self.dspark_ctx_pos_by_slot[src_slot];
        }
        if src_slot < self.dspark_aux_ready_by_slot.len()
            && dst_slot < self.dspark_aux_ready_by_slot.len()
        {
            self.dspark_aux_ready_by_slot[dst_slot] = self.dspark_aux_ready_by_slot[src_slot];
        }
        Ok(())
    }

    fn release_fork_snapshots(&mut self, snapshot_seq_ids: &[u64]) {
        for sid in snapshot_seq_ids {
            self.fork_conv_snapshots.remove(sid);
        }
    }

    fn swap_out_blocks(&mut self, op: &SwapTransferOp) -> Result<Vec<SwapBlockRecord>, BatchExecError> {
        self.conv_restored_slots.remove(&op.slot_id);
        if op.slot_id < self.dspark_aux_ready_by_slot.len() {
            self.dspark_aux_ready_by_slot[op.slot_id] = false;
        }
        let sync_rc = unsafe { (self.weights.lib.cuda_stream_sync)(self.stream) };
        if sync_rc != 0 {
            return Err(Self::classify_err(&format!("swap_out stream_sync rc={}", sync_rc), &[op.seq_id]));
        }
        let tc = &self.weights.config.text_config;
        let elem_bytes = match self.kv_dtype {
            KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 | KvCacheDtype::Int8 => 1usize,
            _ => 2usize,
        };
        let layer_blk_bytes = self.kv_block_tokens * tc.num_key_value_heads * tc.head_dim * elem_bytes;
        let k_conv = tc.sconv_kernel_size.max(1);
        let conv_kv_bytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
        let conv_h_bytes = tc.hidden_size * k_conv * 2;
        let total_conv_bytes = self.eff_layers * (2 * conv_kv_bytes + 2 * conv_h_bytes);

        let mut records = Vec::with_capacity(op.blocks.len());
        for (idx, &(gid, logical_blk_idx, logical_bid, _)) in op.blocks.iter().enumerate() {
            let conv_state = if idx == 0 && op.slot_id < self.max_num_seqs {
                self.swap_staging.ensure_capacity(total_conv_bytes);
                let mut off = 0usize;
                for e in 0..self.eff_layers {
                    unsafe {
                        let base = self.swap_staging.as_mut_ptr() as *mut u8;
                        let ks = (self.scratch.multi_k_conv[e].as_ptr() as *const u8).add(op.slot_id * conv_kv_bytes) as *const std::ffi::c_void;
                        let vs = (self.scratch.multi_v_conv[e].as_ptr() as *const u8).add(op.slot_id * conv_kv_bytes) as *const std::ffi::c_void;
                        let as_ = (self.scratch.multi_attn_conv[e].as_ptr() as *const u8).add(op.slot_id * conv_h_bytes) as *const std::ffi::c_void;
                        let ms = (self.scratch.multi_mlp_conv[e].as_ptr() as *const u8).add(op.slot_id * conv_h_bytes) as *const std::ffi::c_void;
                        self.weights.lib.d2h_async(base.add(off) as *mut std::ffi::c_void, ks, conv_kv_bytes, self.copy_stream)
                            .map_err(|e| Self::classify_err(&e, &[op.seq_id]))?;
                        off += conv_kv_bytes;
                        self.weights.lib.d2h_async(base.add(off) as *mut std::ffi::c_void, vs, conv_kv_bytes, self.copy_stream)
                            .map_err(|e| Self::classify_err(&e, &[op.seq_id]))?;
                        off += conv_kv_bytes;
                        self.weights.lib.d2h_async(base.add(off) as *mut std::ffi::c_void, as_, conv_h_bytes, self.copy_stream)
                            .map_err(|e| Self::classify_err(&e, &[op.seq_id]))?;
                        off += conv_h_bytes;
                        self.weights.lib.d2h_async(base.add(off) as *mut std::ffi::c_void, ms, conv_h_bytes, self.copy_stream)
                            .map_err(|e| Self::classify_err(&e, &[op.seq_id]))?;
                        off += conv_h_bytes;
                    }
                }
                let rc = unsafe { (self.weights.lib.cuda_stream_sync)(self.copy_stream) };
                if rc != 0 {
                    return Err(Self::classify_err(&format!("swap_out conv sync rc={}", rc), &[op.seq_id]));
                }
                Some(bytes::Bytes::copy_from_slice(unsafe { self.swap_staging.as_slice(total_conv_bytes) }))
            } else {
                None
            };

            let slab_id = self
                .group_mappers
                .get(gid)
                .and_then(|m| m.lookup_slab(logical_bid));

            if Some(gid) == self.dspark_gid {
                let ds_bytes = if let (Some(slab), Some(ref ds)) = (slab_id, &self.dspark) {
                    let raw = ds
                        .swap_out_kv_block(slab, self.copy_stream)
                        .map_err(|e| Self::classify_err(&e, &[op.seq_id]))?;
                    Some(bytes::Bytes::from(raw))
                } else {
                    None
                };
                records.push(SwapBlockRecord {
                    logical_block_idx: logical_blk_idx,
                    prev_hbm_block_id: logical_bid,
                    kv_bytes: bytes::Bytes::new(),
                    conv_state,
                    dspark_kv_bytes: ds_bytes,
                });
                continue;
            }

            let layer_ids = self
                .kv_config
                .groups
                .get(gid)
                .map(|g| g.layer_ids.as_slice())
                .unwrap_or(&[]);
            let total_kv = layer_ids.len() * 2 * layer_blk_bytes;
            let kv_bytes = if let (Some(slab), true) = (slab_id, total_kv > 0) {
                self.swap_staging.ensure_capacity(total_kv);
                let blk_off = slab * layer_blk_bytes;
                let mut off = 0usize;
                for &eff_idx in layer_ids {
                    unsafe {
                        let base = self.swap_staging.as_mut_ptr() as *mut u8;
                        let ks = (self.k_caches[eff_idx].as_ptr() as *const u8).add(blk_off) as *const std::ffi::c_void;
                        let vs = (self.v_caches[eff_idx].as_ptr() as *const u8).add(blk_off) as *const std::ffi::c_void;
                        self.weights.lib.d2h_async(base.add(off) as *mut std::ffi::c_void, ks, layer_blk_bytes, self.copy_stream)
                            .map_err(|e| Self::classify_err(&e, &[op.seq_id]))?;
                        off += layer_blk_bytes;
                        self.weights.lib.d2h_async(base.add(off) as *mut std::ffi::c_void, vs, layer_blk_bytes, self.copy_stream)
                            .map_err(|e| Self::classify_err(&e, &[op.seq_id]))?;
                        off += layer_blk_bytes;
                    }
                }
                let rc = unsafe { (self.weights.lib.cuda_stream_sync)(self.copy_stream) };
                if rc != 0 {
                    return Err(Self::classify_err(&format!("swap_out kv sync rc={}", rc), &[op.seq_id]));
                }
                bytes::Bytes::copy_from_slice(unsafe { self.swap_staging.as_slice(total_kv) })
            } else {
                bytes::Bytes::new()
            };
            records.push(SwapBlockRecord {
                logical_block_idx: logical_blk_idx,
                prev_hbm_block_id: logical_bid,
                kv_bytes,
                conv_state,
                dspark_kv_bytes: None,
            });
        }
        Ok(records)
    }

    fn swap_in_blocks(
        &mut self,
        op: &SwapTransferOp,
        records: &[SwapBlockRecord],
    ) -> Result<(), BatchExecError> {
        let tc = &self.weights.config.text_config;
        let elem_bytes = match self.kv_dtype {
            KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 | KvCacheDtype::Int8 => 1usize,
            _ => 2usize,
        };
        let layer_blk_bytes = self.kv_block_tokens * tc.num_key_value_heads * tc.head_dim * elem_bytes;
        let k_conv = tc.sconv_kernel_size.max(1);
        let conv_kv_bytes = tc.num_key_value_heads * tc.head_dim * k_conv * 2;
        let conv_h_bytes = tc.hidden_size * k_conv * 2;
        let total_conv_bytes = self.eff_layers * (2 * conv_kv_bytes + 2 * conv_h_bytes);

        self.conv_restored_slots.remove(&op.slot_id);
        let mut restored_conv = false;
        let mut allocated_bids: Vec<(usize, u32)> = Vec::with_capacity(op.blocks.len());
        let unwind_seq = |exec: &mut Self, allocs: &[(usize, u32)]| {
            exec.pending_swap_in_slabs
                .retain(|&(sid, _, _)| sid != op.seq_id);
            exec.conv_restored_slots.remove(&op.slot_id);
            unwind_swap_in_slabs(&mut exec.group_mappers, allocs);
        };
        for (idx, &(gid, _logical_blk_idx, dst_logical_bid, _)) in op.blocks.iter().enumerate() {
            let Some(rec) = records.get(idx) else {
                break;
            };
            if !restored_conv && op.slot_id < self.max_num_seqs {
                if let Some(ref cbytes) = rec.conv_state {
                    if cbytes.len() == total_conv_bytes {
                        self.swap_staging.ensure_capacity(total_conv_bytes);
                        unsafe {
                            self.swap_staging.as_mut_slice(total_conv_bytes).copy_from_slice(cbytes);
                            let base = self.swap_staging.as_ptr() as *const u8;
                            let mut off = 0usize;
                            for e in 0..self.eff_layers {
                                let kd = (self.scratch.multi_k_conv[e].as_mut_ptr() as *mut u8).add(op.slot_id * conv_kv_bytes) as *mut std::ffi::c_void;
                                let vd = (self.scratch.multi_v_conv[e].as_mut_ptr() as *mut u8).add(op.slot_id * conv_kv_bytes) as *mut std::ffi::c_void;
                                let ad = (self.scratch.multi_attn_conv[e].as_mut_ptr() as *mut u8).add(op.slot_id * conv_h_bytes) as *mut std::ffi::c_void;
                                let md = (self.scratch.multi_mlp_conv[e].as_mut_ptr() as *mut u8).add(op.slot_id * conv_h_bytes) as *mut std::ffi::c_void;
                                if let Err(err) = self.weights.lib.h2d_async(kd, base.add(off) as *const std::ffi::c_void, conv_kv_bytes, self.copy_stream) {
                                    unwind_seq(self, &allocated_bids);
                                    return Err(Self::classify_err(&err, &[op.seq_id]));
                                }
                                off += conv_kv_bytes;
                                if let Err(err) = self.weights.lib.h2d_async(vd, base.add(off) as *const std::ffi::c_void, conv_kv_bytes, self.copy_stream) {
                                    unwind_seq(self, &allocated_bids);
                                    return Err(Self::classify_err(&err, &[op.seq_id]));
                                }
                                off += conv_kv_bytes;
                                if let Err(err) = self.weights.lib.h2d_async(ad, base.add(off) as *const std::ffi::c_void, conv_h_bytes, self.copy_stream) {
                                    unwind_seq(self, &allocated_bids);
                                    return Err(Self::classify_err(&err, &[op.seq_id]));
                                }
                                off += conv_h_bytes;
                                if let Err(err) = self.weights.lib.h2d_async(md, base.add(off) as *const std::ffi::c_void, conv_h_bytes, self.copy_stream) {
                                    unwind_seq(self, &allocated_bids);
                                    return Err(Self::classify_err(&err, &[op.seq_id]));
                                }
                                off += conv_h_bytes;
                            }
                        }
                        let rc = unsafe { (self.weights.lib.cuda_stream_sync)(self.copy_stream) };
                        if rc != 0 {
                            unwind_seq(self, &allocated_bids);
                            return Err(Self::classify_err(&format!("swap_in conv sync rc={}", rc), &[op.seq_id]));
                        }
                        restored_conv = true;
                    }
                }
            }

            let dst_slab = if gid < self.group_mappers.len() && dst_logical_bid != NULL_BLOCK_ID {
                match self.group_mappers[gid].alloc_swap_in_unpinned(dst_logical_bid) {
                    Ok(s) => {
                        allocated_bids.push((gid, dst_logical_bid));
                        self.pending_swap_in_slabs
                            .push((op.seq_id, gid, dst_logical_bid));
                        s
                    }
                    Err(e) => {
                        unwind_seq(self, &allocated_bids);
                        return Err(BatchExecError::OutOfMemory { message: e });
                    }
                }
            } else {
                continue;
            };

            if Some(gid) == self.dspark_gid {
                if let (Some(ref ds_bytes), Some(ref mut ds)) = (&rec.dspark_kv_bytes, &mut self.dspark) {
                    if let Err(err) = ds.swap_in_kv_block(dst_slab, ds_bytes, self.copy_stream) {
                        unwind_seq(self, &allocated_bids);
                        return Err(Self::classify_err(&err, &[op.seq_id]));
                    }
                }
                continue;
            }

            let layer_ids = self
                .kv_config
                .groups
                .get(gid)
                .map(|g| g.layer_ids.as_slice())
                .unwrap_or(&[]);
            let total_kv = layer_ids.len() * 2 * layer_blk_bytes;
            if !rec.kv_bytes.is_empty() && rec.kv_bytes.len() == total_kv {
                self.swap_staging.ensure_capacity(total_kv);
                unsafe {
                    self.swap_staging.as_mut_slice(total_kv).copy_from_slice(&rec.kv_bytes);
                    let base = self.swap_staging.as_ptr() as *const u8;
                    let blk_off = dst_slab * layer_blk_bytes;
                    let mut off = 0usize;
                    for &eff_idx in layer_ids {
                        let kd = (self.k_caches[eff_idx].as_mut_ptr() as *mut u8).add(blk_off) as *mut std::ffi::c_void;
                        let vd = (self.v_caches[eff_idx].as_mut_ptr() as *mut u8).add(blk_off) as *mut std::ffi::c_void;
                        if let Err(err) = self.weights.lib.h2d_async(kd, base.add(off) as *const std::ffi::c_void, layer_blk_bytes, self.copy_stream) {
                            unwind_seq(self, &allocated_bids);
                            return Err(Self::classify_err(&err, &[op.seq_id]));
                        }
                        off += layer_blk_bytes;
                        if let Err(err) = self.weights.lib.h2d_async(vd, base.add(off) as *const std::ffi::c_void, layer_blk_bytes, self.copy_stream) {
                            unwind_seq(self, &allocated_bids);
                            return Err(Self::classify_err(&err, &[op.seq_id]));
                        }
                        off += layer_blk_bytes;
                    }
                }
                let rc = unsafe { (self.weights.lib.cuda_stream_sync)(self.copy_stream) };
                if rc != 0 {
                    unwind_seq(self, &allocated_bids);
                    return Err(Self::classify_err(&format!("swap_in kv sync rc={}", rc), &[op.seq_id]));
                }
            }
        }
        if restored_conv {
            self.conv_restored_slots.insert(op.slot_id);
        }
        Ok(())
    }

    fn launch_batch(&mut self, batch: &ScheduledBatch) -> Result<Self::PendingStep, BatchExecError> {
        let batch_seq_ids: Vec<u64> = batch
            .prefill_chunks
            .iter()
            .map(|p| p.seq_id)
            .chain(batch.decode_seqs.iter().map(|d| d.seq_id))
            .collect();
        if !self.weights_valid {
            return Err(BatchExecError::SequenceFailed {
                seq_ids: batch_seq_ids,
                error: EngineError::invalid_request(
                    "model weights were invalidated by Level2 sleep; call reload_weights or update_weights before inference",
                )
                .with_code("weights_invalidated"),
            });
        }

        // 1. CoW copies FIRST (before block_table_deltas unpins anything, preventing Reviewer 3's hazard!)
        let cow_res = self.apply_cow_copies(&batch.cow_copies);
        self.clear_cow_sources();
        if let Err(e) = cow_res {
            return Err(Self::classify_err(&e, &batch_seq_ids));
        }

        // 2. Apply incremental GPU block-table deltas (#54)
        let bt_res = self.apply_block_table_deltas(&batch.block_table_deltas);
        self.pending_swap_in_slabs.retain(|&(_sid, gid, bid)| {
            self.group_mappers
                .get(gid)
                .is_some_and(|m| m.is_swap_pending(bid))
        });
        if let Err(e) = bt_res {
            return Err(Self::classify_err(&e, &batch_seq_ids));
        }

        // 3. Pre-forward ShortConv1D ops (ResetSlot / RestorePages / CopySlot); defer CapturePages until post-forward.
        let mut post_captures: Vec<(usize, Vec<PhysicalPageId>)> = Vec::new();
        let mut exact_captured_pages: HashSet<u32> = HashSet::new();
        for op in &batch.conv_ops {
            match op {
                ConvStateOp::ResetSlot { slot_id } => {
                    if !self.conv_restored_slots.contains(slot_id) {
                        self.zero_slot_conv(*slot_id)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    }
                }
                ConvStateOp::RestorePages { slot_id, pages } => {
                    self.conv_restored_slots.remove(slot_id);
                    self.restore_conv_from_pages(*slot_id, pages)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                }
                ConvStateOp::CapturePages { slot_id, pages } => {
                    post_captures.push((*slot_id, pages.clone()));
                }
                ConvStateOp::CopySlot { src_slot, dst_slot } => {
                    self.copy_slot_conv(*src_slot, *dst_slot)?;
                }
                ConvStateOp::RestoreForkSnapshot {
                    snapshot_seq_id,
                    slot_id,
                } => {
                    self.conv_restored_slots.remove(slot_id);
                    self.restore_fork_conv_snapshot(*snapshot_seq_id, *slot_id)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                }
            }
        }

        let mut owned_batch: Option<ScheduledBatch> = None;
        let mut saved_prefix_prompt_lps: HashMap<
            u64,
            Vec<Option<super::TokenLogprobResult>>,
        > = HashMap::new();
        if batch
            .prefill_chunks
            .iter()
            .any(|p| p.capture_pre_final_conv_for_fork)
        {
            let mut b_mut = batch.clone();
            for p in &mut b_mut.prefill_chunks {
                if !p.capture_pre_final_conv_for_fork {
                    continue;
                }
                let q = p.tokens.len();
                if q > 1 {
                    let prefix_end_pos = p.start_pos + q - 1;
                    let mut prefix_mm = Vec::new();
                    let mut tail_mm = Vec::new();
                    for sp in &p.mm_spans {
                        if sp.chunk_token_offset < q - 1 {
                            let prefix_len = sp.len.min((q - 1) - sp.chunk_token_offset);
                            let mut sp_pre = sp.clone();
                            sp_pre.len = prefix_len;
                            prefix_mm.push(sp_pre);
                            if sp.chunk_token_offset + sp.len > q - 1 {
                                let mut sp_tail = sp.clone();
                                sp_tail.chunk_token_offset = 0;
                                sp_tail.mm_feature_offset += prefix_len;
                                sp_tail.len = sp.len - prefix_len;
                                tail_mm.push(sp_tail);
                            }
                        } else if sp.chunk_token_offset == q - 1 && sp.len > 0 {
                            let mut sp_tail = sp.clone();
                            sp_tail.chunk_token_offset = 0;
                            sp_tail.len = 1;
                            tail_mm.push(sp_tail);
                        }
                    }
                    let (prefix_mrope, tail_mrope) = match p.mrope_positions.as_ref() {
                        Some(mpos) if mpos.len() == q => (
                            Some(mpos[..q - 1].to_vec()),
                            Some(mpos[q - 1..q].to_vec()),
                        ),
                        _ => (None, None),
                    };
                    let mut prefix_chunk = p.clone();
                    prefix_chunk.tokens = p.tokens[..q - 1].to_vec();
                    prefix_chunk.is_last_chunk = false;
                    prefix_chunk.next_prompt_token_for_boundary =
                        p.prompt_logprobs_k.map(|_| p.tokens[q - 1]);
                    prefix_chunk.forced_token = None;
                    prefix_chunk.capture_pre_final_conv_for_fork = false;
                    prefix_chunk.capture_conv_boundaries = p
                        .capture_conv_boundaries
                        .iter()
                        .filter(|(pos, _, _)| *pos <= prefix_end_pos)
                        .cloned()
                        .collect();
                    prefix_chunk.mm_spans = prefix_mm;
                    prefix_chunk.mrope_positions = prefix_mrope;

                    if let Some(lps) =
                        self.execute_fork_prefix_chunk_no_sample(&prefix_chunk, &mut exact_captured_pages)?
                    {
                        saved_prefix_prompt_lps.insert(p.seq_id, lps);
                    }

                    p.tokens = vec![p.tokens[q - 1]];
                    p.start_pos = prefix_end_pos;
                    p.is_first_chunk = false;
                    p.prompt_logprobs_k = None;
                    p.capture_conv_boundaries
                        .retain(|(pos, _, _)| *pos > prefix_end_pos);
                    p.mm_spans = tail_mm;
                    p.mrope_positions = tail_mrope;
                }
                self.capture_fork_conv_snapshot(p.seq_id, p.slot_id)
                    .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
                p.capture_pre_final_conv_for_fork = false;
            }
            b_mut.varlen_prefill = Default::default();
            crate::inkling_engine::scheduler::Scheduler::populate_varlen_descriptors(&mut b_mut);
            owned_batch = Some(b_mut);
        }
        let batch: &ScheduledBatch = owned_batch.as_ref().unwrap_or(batch);

        let t0 = Instant::now();
        for p in &batch.prefill_chunks {
            if p.slot_id < self.wide_cooldown_by_slot.len() {
                self.wide_cooldown_by_slot[p.slot_id] = 0;
            }
            if p.slot_id < self.sam_history_by_slot.len() {
                let h = &mut self.sam_history_by_slot[p.slot_id];
                if p.start_pos <= h.len() {
                    h.truncate(p.start_pos);
                } else {
                    h.clear();
                }
                h.extend(p.tokens.iter().map(|&t| t as i32));
            }
        }
        let mut pending = PendingBatchStep {
            step_id: batch.step_id,
            iteration_tokens: batch.total_scheduled_tokens,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            spec_draft_tokens: 0,
            spec_accepted_tokens: 0,
            spec_accepted_per_pos: Vec::new(),
            seq_outputs: Vec::with_capacity(batch.prefill_chunks.len() + batch.decode_seqs.len()),
            pending_d2h_rows: Vec::new(),
            beam_top_k: 4,
            needs_stream_sync: false,
        };

        // Path A: Pure decode batch (#51, #53, #58, #76, #99, #101)
        if batch.prefill_chunks.is_empty() && !batch.decode_seqs.is_empty() {
            let b_len = batch.decode_seqs.len();
            let num_steps = batch.num_scheduler_steps.max(1);
            let run_loopcd = self.weights.loopcd_omega_max > 0.0
                && self.weights.num_passes >= 2
                && batch.decode_seqs.iter().any(|d| d.apply_loopcd);

            let draft_k = self
                .dspark
                .as_ref()
                .map(|ds| ds.dims().draft_k)
                .or_else(|| self.dflash2.as_ref().map(|df| df.block_size.saturating_sub(1)))
                .unwrap_or(0);
            let can_dspark_b1 = if b_len == 1 {
                let d0 = &batch.decode_seqs[0];
                let ext = &d0.extended_sampling;
                let has_ext_mods = ext.top_k > 0
                    || ext.min_p > 0.0
                    || ext.typical_p < 1.0
                    || ext.top_a > 0.0
                    || ext.epsilon_cutoff > 0.0
                    || ext.eta_cutoff > 0.0
                    || ext.presence_penalty.abs() > 1e-6
                    || ext.frequency_penalty.abs() > 1e-6
                    || (ext.repetition_penalty - 1.0).abs() > 1e-6
                    || !ext.logit_bias.is_empty()
                    || ext.allowed_token_ids.is_some()
                    || !ext.bad_words_ids.is_empty();
                let has_step_mod = d0.logit_mod.as_ref().is_some_and(|m| {
                    m.mask.allowed_bitmask.is_some()
                        || !m.mask.banned_tokens.is_empty()
                        || !m.mask.logit_biases.is_empty()
                        || !m.penalty_entries.is_empty()
                        || m.forced_token.is_some()
                });
                let aux_ready_slot = if self
                    .dspark_aux_ready_by_slot
                    .get(d0.slot_id)
                    .copied()
                    .unwrap_or(false)
                {
                    Some(d0.slot_id)
                } else {
                    None
                };
                d0.spec_method == SpecMethod::DSpark7
                    && !self.lora_id_has_nonzero_delta(d0.lora_int_id)
                    && d0.spec_draft_k >= 1
                    && d0.logprobs_k.is_none()
                    && !has_ext_mods
                    && !has_step_mod
                    && (can_dspark_b1_step(
                        b_len,
                        num_steps,
                        run_loopcd,
                        self.dspark.is_some(),
                        draft_k,
                        self.kv_block_tokens,
                        d0.return_chosen_logprob,
                        d0.forced_token,
                        d0.banned_ids.is_empty(),
                        d0.sampling.temperature,
                        d0.slot_id,
                        d0.pos,
                        &self.dspark_ctx_pos_by_slot,
                        aux_ready_slot,
                    ) || (b_len == 1
                        && num_steps == 1
                        && !run_loopcd
                        && self.kv_block_tokens > 0
                        && !d0.return_chosen_logprob
                        && d0.forced_token.is_none()
                        && d0.banned_ids.is_empty()
                        && self.dflash2.as_ref().is_some_and(|df| {
                            d0.extended_sampling.temperature <= 0.0
                                && (df.is_synced(d0.slot_id, d0.pos)
                                    || (df.has_batch()
                                        && d0.slot_id < 16
                                        && df.batch_slot_len(d0.slot_id) == d0.pos as i32))
                        })))
            } else {
                false
            };

            if can_dspark_b1 {
                self.active_lora_plan = ActiveStepLoraPlan::default();
                let d = &batch.decode_seqs[0];
                let slot_id = d.slot_id;
                let cur_pos = d.pos;
                let use_dflash2 = self.dflash2.as_ref().is_some_and(|df| {
                    df.is_synced(slot_id, cur_pos) && d.extended_sampling.temperature <= 0.0
                });
                let use_bdf_solo = !use_dflash2
                    && self.dflash2.as_ref().is_some_and(|df| {
                        df.has_batch()
                            && slot_id < 16
                            && df.batch_slot_len(slot_id) == cur_pos as i32
                            && d.extended_sampling.temperature <= 0.0
                    });
                if !use_dflash2 && !use_bdf_solo {
                    self.sync_dspark_seq_bt(slot_id)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                }
                let stream = self.stream;
                let can_affq4_greedy = d.extended_sampling.temperature <= 0.0
                    && d.extended_sampling.logprobs.is_none()
                    && d.extended_sampling.top_logprobs.is_none()
                    && !self.active_lora_plan.has_active_lora;
                let can_direct_argmax = can_affq4_greedy
                    && Self::is_simple_greedy_row(
                        &d.extended_sampling,
                        d.logit_mod.as_ref(),
                        run_loopcd,
                        d.banned_ids.as_slice(),
                        d.return_chosen_logprob,
                        d.logprobs_k,
                    );

                let can_tree_verify = self.use_spark_tree
                    && (use_dflash2
                        || (use_bdf_solo
                            && self.dflash2.as_ref().is_some_and(|df| df.has_batch_tree())))
                    && self.dflash2.is_some()
                    && self.spark_fast.is_some()
                    && self.kv_dtype == KvCacheDtype::Bf16
                    && !self.active_lora_plan.has_active_lora
                    && d.extended_sampling.temperature <= 0.0
                    && d.spec_draft_k >= 1;

                let (draft_k, accepted_cnt, emitted) = if can_tree_verify {
                    let max_m = (d.spec_draft_k + 1).min(16);
                    let hist_slice: &[i32] = if slot_id < self.sam_history_by_slot.len() {
                        let h = &mut self.sam_history_by_slot[slot_id];
                        if cur_pos <= h.len() { h.truncate(cur_pos); }
                        h.as_slice()
                    } else {
                        &[]
                    };
                    let mut used_wide_draft = false;
                    let wide_opt = if d.spec_draft_k >= 23
                        && slot_id < self.wide_cooldown_by_slot.len()
                    {
                        if self.wide_cooldown_by_slot[slot_id] > 0 {
                            self.wide_cooldown_by_slot[slot_id] -= 1;
                            None
                        } else {
                            self.wide_drafter.try_wide_draft(
                                hist_slice,
                                d.input_token as i32,
                                (d.spec_draft_k + 1).min(256),
                            )
                        }
                    } else {
                        None
                    };
                    let (mut verify_toks, mut parents, mut depths, mut anc_masks, mut conv_lags) = if let Some(wt) = wide_opt {
                        used_wide_draft = true;
                        let vl = wt.len();
                        let mut ps = Vec::with_capacity(vl);
                        let mut ds = Vec::with_capacity(vl);
                        for i in 0..vl {
                            ps.push(if i == 0 { -1i32 } else { (i as i32) - 1 });
                            ds.push(i as i8);
                        }
                        (wt, ps, ds, Vec::new(), Vec::new())
                    } else if use_bdf_solo {
                        let max_k = d.spec_draft_k.clamp(1, 15) as i32;
                        let mut trees = self.dflash2
                            .as_ref()
                            .unwrap()
                            .batch_propose_tree(
                                &[slot_id as i32],
                                &[d.input_token as i32],
                                &[cur_pos as i32],
                                &[max_k],
                                stream,
                            )
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        let (toks, pars, deps, _is_t) = trees.pop().unwrap_or_else(|| {
                            (vec![d.input_token], vec![-1], vec![0], false)
                        });
                        let m = toks.len();
                        let v_toks: Vec<i32> = toks.into_iter().map(|t| t as i32).collect();
                        let v_deps: Vec<i8> = deps.into_iter().map(|dp| dp as i8).collect();
                        let mut masks = vec![0u16; m];
                        let mut lags = Vec::with_capacity(m * 3);
                        for u in 0..m {
                            let par = pars[u];
                            masks[u] = if u == 0 {
                                1u16
                            } else if par >= 0 && (par as usize) < m {
                                masks[par as usize] | (1u16 << u)
                            } else {
                                1u16 << u
                            };
                            let p1: i8 = if u == 0 { -1 } else { par as i8 };
                            let p2: i8 = if p1 >= 0 { pars[p1 as usize] as i8 } else { p1 - 1 };
                            let p3: i8 = if p2 >= 0 { pars[p2 as usize] as i8 } else { p2 - 1 };
                            lags.push(p1);
                            lags.push(p2);
                            lags.push(p3);
                        }
                        (v_toks, pars, v_deps, masks, lags)
                    } else {
                        self.dflash2
                            .as_ref()
                            .unwrap()
                            .propose_tree(d.input_token as i32, 0.0, 0, max_m, hist_slice, stream)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?
                    };
                    // LoopFill (arXiv:2611.19649): Neural-verified wide suffix extension for C=1 code/prose!
                    // When DFlash2's top-1 neural continuation agrees with a prompt/history suffix match,
                    // extend verification past 16 tokens up to 24/32/48/64 tokens in one single pass (0% false positives).
                    let loopfill_en = {
                        static LF_EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        *LF_EN.get_or_init(|| std::env::var("SPARK_PLUG_LOOPFILL_WIDE").ok().as_deref() != Some("0"))
                    };
                    if loopfill_en
                        && !used_wide_draft
                        && d.spec_draft_k >= 23
                        && verify_toks.len() >= 2
                        && slot_id < self.wide_cooldown_by_slot.len()
                        && self.wide_cooldown_by_slot[slot_id] == 0
                        && hist_slice.len() >= 16
                    {
                        let lf_min_match: usize = {
                            static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                            *V.get_or_init(|| std::env::var("SPARK_PLUG_LOOPFILL_MIN_MATCH").ok().and_then(|s| s.parse().ok()).unwrap_or(5).clamp(4, 16))
                        };
                        let lf_max_m: usize = {
                            static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                            *V.get_or_init(|| std::env::var("SPARK_PLUG_LOOPFILL_MAX_M").ok().and_then(|s| s.parse().ok()).unwrap_or(64).clamp(24, 128))
                        };
                        let lf_scan: usize = {
                            static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                            *V.get_or_init(|| std::env::var("SPARK_PLUG_LOOPFILL_SCAN").ok().and_then(|s| s.parse().ok()).unwrap_or(8192).clamp(512, 32768))
                        };
                        let anchor_i = d.input_token as i32;
                        let pred1 = verify_toks[1];
                        let pred2 = if verify_toks.len() >= 3 && parents.get(2).copied() == Some(1) {
                            Some(verify_toks[2])
                        } else {
                            None
                        };
                        let hl = hist_slice.len();
                        let scan_lo = hl.saturating_sub(lf_scan).max(lf_min_match);
                        let prev1 = hist_slice[hl - 1];
                        let prev2 = hist_slice[hl - 2];
                        let mut best_ml = 0usize;
                        let mut best_end = 0usize;
                        // hist_slice[pos] == anchor_i, hist_slice[pos-1] == prev1, hist_slice[pos-2] == prev2
                        let mut pos = hl.saturating_sub(18);
                        while pos > scan_lo {
                            pos -= 1;
                            if hist_slice[pos] == anchor_i && hist_slice[pos - 1] == prev1 && hist_slice[pos - 2] == prev2 {
                                let nxt1 = hist_slice[pos + 1];
                                if nxt1 != pred1 { continue; }
                                let mut ml = 3usize;
                                while ml < 32 && pos >= ml && hl >= ml && hist_slice[pos - ml] == hist_slice[hl - ml] {
                                    ml += 1;
                                }
                                if ml >= lf_min_match {
                                    let agree2 = pred2.is_none_or(|p2| pos + 2 < hl && hist_slice[pos + 2] == p2);
                                    if agree2 || ml >= lf_min_match + 3 {
                                        let avail = hl - (pos + 1);
                                        if avail >= 23 && ml > best_ml {
                                            best_ml = ml;
                                            best_end = pos + 1;
                                            if ml >= 16 { break; }
                                        }
                                    }
                                }
                            }
                        }
                        if best_ml >= lf_min_match {
                            let cap_m = (d.spec_draft_k + 1).min(lf_max_m).min(self.wide_drafter.max_m);
                            let avail_total = (1 + (hl - best_end)).min(cap_m);
                            let mut bucket = 0usize;
                            for &b in &[128usize, 96, 64, 48, 32, 24] {
                                if b <= avail_total { bucket = b; break; }
                            }
                            if bucket >= 24 {
                                let mut wt = Vec::with_capacity(bucket);
                                wt.push(anchor_i);
                                wt.extend_from_slice(&hist_slice[best_end..best_end + (bucket - 1)]);
                                let mut ps = Vec::with_capacity(bucket);
                                let mut ds = Vec::with_capacity(bucket);
                                for i in 0..bucket {
                                    ps.push(if i == 0 { -1i32 } else { (i as i32) - 1 });
                                    ds.push(i as i8);
                                }
                                verify_toks = wt;
                                parents = ps;
                                depths = ds;
                                anc_masks.clear();
                                conv_lags.clear();
                                used_wide_draft = true;
                            }
                        }
                    }
                    let v_len = verify_toks.len();
                    let is_chain = (1..v_len).all(|i| parents[i] == (i as i32) - 1);
                    if is_chain {
                        self.snapshot_slot_conv(slot_id);
                        self.pending_tree_meta_ready = false;
                    } else {
                        if let Some(ref sf) = self.spark_fast {
                            unsafe {
                                let _ = sf.set_tree_meta(
                                    true,
                                    true,
                                    v_len as i32,
                                    depths.as_ptr(),
                                    anc_masks.as_ptr(),
                                    conv_lags.as_ptr(),
                                    stream,
                                );
                            }
                        }
                        self.pending_tree_meta_ready = true;
                    }
                    self.execute_single_seq_chunk_graph_ex(
                        self.weights.num_passes,
                        slot_id,
                        &verify_toks,
                        cur_pos as i32,
                        d.mrope_position_delta,
                        true,
                        true,
                        true,
                        false,
                        can_affq4_greedy,
                        can_direct_argmax,
                        &[],
                    )
                    .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    let used_direct_argmax = self.used_direct_affq4_argmax;
                    self.used_direct_affq4_argmax = false;

                    if !used_direct_argmax {
                        let params_and_pos: Vec<(&ExtendedSamplingParams, usize)> = (0..v_len)
                            .map(|row| (&d.extended_sampling, unified_spec_decode_rng_step_pos(cur_pos, depths[row] as usize)))
                            .collect();
                        self.sample_rows_batch(&params_and_pos)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    }

                    let src_verified_ptr = if used_direct_argmax {
                        self.scratch.d_spec_best_idx.as_ptr()
                    } else {
                        self.scratch.argmax_out.as_ptr()
                    };
                    self.h_verified_pinned.ensure_capacity(v_len * 4);
                    let mut host_verified_stack = [0i32; 256];
                    let mut host_verified_heap: Vec<i32> = Vec::new();
                    let host_verified: &[i32] = unsafe {
                        self.weights
                            .lib
                            .d2h_async(
                                self.h_verified_pinned.as_mut_ptr(),
                                src_verified_ptr,
                                v_len * 4,
                                stream,
                            )
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        let rc = (self.weights.lib.cuda_stream_sync)(stream);
                        if rc != 0 {
                            return Err(Self::classify_err(
                                &format!("tree verify stream_sync failed rc={}", rc),
                                &batch_seq_ids,
                            ));
                        }
                        let p = self.h_verified_pinned.as_ptr() as *const i32;
                        if v_len <= host_verified_stack.len() {
                            for i in 0..v_len {
                                host_verified_stack[i] = std::ptr::read_unaligned(p.add(i));
                            }
                            &host_verified_stack[..v_len]
                        } else {
                            host_verified_heap.resize(v_len, 0);
                            for i in 0..v_len {
                                host_verified_heap[i] = std::ptr::read_unaligned(p.add(i));
                            }
                            &host_verified_heap[..v_len]
                        }
                    };

                    let mut path: Vec<i32> = Vec::with_capacity(v_len);
                    let mut emitted = Vec::with_capacity(v_len);
                    let mut cur_node: usize = 0;
                    path.push(0);
                    loop {
                        let pred = host_verified[cur_node];
                        emitted.push(pred.max(0) as u32);
                        let mut next_child: Option<usize> = None;
                        for cand in (cur_node + 1)..v_len {
                            if parents[cand] == cur_node as i32 && verify_toks[cand] == pred {
                                next_child = Some(cand);
                                break;
                            }
                        }
                        if let Some(ch) = next_child {
                            path.push(ch as i32);
                            cur_node = ch;
                        } else {
                            break;
                        }
                    }
                    let path_len = path.len();
                    let acc_cnt = path_len - 1;

                    if let Some(ref sf) = self.spark_fast {
                        if is_chain {
                            if acc_cnt < v_len - 1 {
                                unsafe {
                                    let _ = sf.conv_restore_replay_all(slot_id as i32, path_len as i32, stream);
                                }
                            }
                        } else {
                            let is_contiguous = path.iter().enumerate().all(|(i, &node)| node == i as i32);
                            unsafe {
                                if !is_contiguous {
                                    let aux_mut = [
                                        self.scratch.aux[0].as_ptr() as *mut std::ffi::c_void,
                                        self.scratch.aux[1].as_ptr() as *mut std::ffi::c_void,
                                        self.scratch.aux[2].as_ptr() as *mut std::ffi::c_void,
                                        self.scratch.aux[3].as_ptr() as *mut std::ffi::c_void,
                                    ];
                                    let _ = sf.kv_compact_path(slot_id as i32, cur_pos as i32, &path, stream);
                                    let _ = sf.aux_compact_path(aux_mut, self.weights.config.text_config.hidden_size as i32, &path, stream);
                                    if self.dflash2.as_ref().is_some_and(|df| df.is_8tap()) {
                                        let aux_ex_mut = [
                                            self.scratch.aux_extra[0].as_ptr() as *mut std::ffi::c_void,
                                            self.scratch.aux_extra[1].as_ptr() as *mut std::ffi::c_void,
                                            self.scratch.aux_extra[2].as_ptr() as *mut std::ffi::c_void,
                                            self.scratch.aux_extra[3].as_ptr() as *mut std::ffi::c_void,
                                        ];
                                        let _ = sf.aux_compact_path(aux_ex_mut, self.weights.config.text_config.hidden_size as i32, &path, stream);
                                    }
                                }
                                let _ = sf.conv_replay_path(slot_id as i32, &path, stream);
                            }
                        }
                    }
                    if used_wide_draft && acc_cnt < 10 && slot_id < self.wide_cooldown_by_slot.len() {
                        self.wide_cooldown_by_slot[slot_id] = 2;
                    }
                    self.commit_dspark_ctx_and_last_aux(slot_id, cur_pos as i32, path_len, use_bdf_solo || path_len <= 16)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;

                    if slot_id < self.sam_history_by_slot.len() {
                        let h = &mut self.sam_history_by_slot[slot_id];
                        for &node in &path {
                            h.push(verify_toks[node as usize]);
                        }
                    }
                    if let Some(ref df) = self.dflash2 {
                        let mut accepted_toks = Vec::with_capacity(path.len() + 1);
                        for &node in &path {
                            accepted_toks.push(verify_toks[node as usize]);
                        }
                        if let Some(&last_tok) = emitted.last() {
                            accepted_toks.push(last_tok as i32);
                        }
                        df.ingest_tokens(slot_id, &accepted_toks, false);
                    }
                    (v_len - 1, acc_cnt, emitted)
                } else {
                    self.snapshot_slot_conv(slot_id);
                    let draft_tokens = if let Some(ref df) = self.dflash2.as_ref().filter(|_| use_dflash2) {
                        let max_k = d.spec_draft_k.min(df.block_size.saturating_sub(1));
                        df.propose_dp(d.input_token as i32, 0.0, 0, max_k, stream)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?
                    } else if let Some(ref df) = self.dflash2.as_ref().filter(|_| use_bdf_solo) {
                        let max_k = d.spec_draft_k.clamp(1, 15) as i32;
                        let drafted = df.batch_propose(
                            &[slot_id as i32],
                            &[d.input_token as i32],
                            &[cur_pos as i32],
                            &[max_k],
                            stream,
                        )
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        drafted.into_iter().next().unwrap_or_default().into_iter().map(|t| t as i32).collect()
                    } else if let Some(ref mut ds) = self.dspark {
                        let aux_last = ds
                            .slot_aux_last_ptrs_for_slot(slot_id)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        ds.draft_block(
                            d.input_token as i32,
                            cur_pos as i32,
                            aux_last,
                            &self.weights.embed_tokens,
                            &self.weights.embed_norm,
                            &self.weights.lm_head,
                            &self.d_dspark_seq_bt,
                            stream,
                        )
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?
                    } else {
                        Vec::new()
                    };

                    let mut draft_tokens = draft_tokens;
                    draft_tokens.truncate(d.spec_draft_k);
                    let mut verify_toks = Vec::with_capacity(1 + draft_tokens.len());
                    verify_toks.push(d.input_token as i32);
                    verify_toks.extend(draft_tokens.iter().copied());
                    let v_len = verify_toks.len();

                    self.execute_single_seq_chunk_graph_ex(
                        self.weights.num_passes,
                        slot_id,
                        &verify_toks,
                        cur_pos as i32,
                        d.mrope_position_delta,
                        true,
                        true,
                        true,
                        false,
                        can_affq4_greedy,
                        can_direct_argmax,
                        &[],
                    )
                    .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    let used_direct_argmax = self.used_direct_affq4_argmax;
                    self.used_direct_affq4_argmax = false;

                    if !used_direct_argmax {
                        let params_and_pos: Vec<(&ExtendedSamplingParams, usize)> = (0..v_len)
                            .map(|row| (&d.extended_sampling, unified_spec_decode_rng_step_pos(cur_pos, row)))
                            .collect();
                        self.sample_rows_batch(&params_and_pos)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    }

                    let src_verified_ptr = if used_direct_argmax {
                        self.scratch.d_spec_best_idx.as_ptr()
                    } else {
                        self.scratch.argmax_out.as_ptr()
                    };
                    self.h_verified_pinned.ensure_capacity(v_len * 4);
                    let mut host_verified_stack = [0i32; 256];
                    let mut host_verified_heap: Vec<i32> = Vec::new();
                    let host_verified: &[i32] = unsafe {
                        self.weights
                            .lib
                            .d2h_async(
                                self.h_verified_pinned.as_mut_ptr(),
                                src_verified_ptr,
                                v_len * 4,
                                stream,
                            )
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        let rc = (self.weights.lib.cuda_stream_sync)(stream);
                        if rc != 0 {
                            return Err(Self::classify_err(
                                &format!("dspark verify stream_sync failed rc={}", rc),
                                &batch_seq_ids,
                            ));
                        }
                        let p = self.h_verified_pinned.as_ptr() as *const i32;
                        if v_len <= host_verified_stack.len() {
                            for i in 0..v_len {
                                host_verified_stack[i] = std::ptr::read_unaligned(p.add(i));
                            }
                            &host_verified_stack[..v_len]
                        } else {
                            host_verified_heap.resize(v_len, 0);
                            for i in 0..v_len {
                                host_verified_heap[i] = std::ptr::read_unaligned(p.add(i));
                            }
                            &host_verified_heap[..v_len]
                        }
                    };

                    let draft_k = draft_tokens.len();
                    let mut accepted_cnt = 0usize;
                    let mut emitted = Vec::with_capacity(draft_k + 1);
                    emitted.push(host_verified[0].max(0) as u32);
                    for k in 0..draft_k {
                        if host_verified[k] == draft_tokens[k] {
                            accepted_cnt += 1;
                            emitted.push(host_verified[k + 1].max(0) as u32);
                        } else {
                            break;
                        }
                    }
                    if accepted_cnt < draft_k {
                        let fused_ok = if v_len <= 16 {
                            self.spark_fast.as_ref().is_some_and(|sf| {
                                unsafe { sf.conv_restore_replay_all(slot_id as i32, (accepted_cnt + 1) as i32, self.stream) == 0 }
                            })
                        } else {
                            false
                        };
                        if fused_ok {
                        } else if self.weights.lib.short_conv1d_update_states_only_bf16.is_some() && v_len <= 16 {
                            self.restore_slot_conv_from_snapshot(slot_id);
                            self.replay_slot_conv_from_verify_bufs(slot_id, accepted_cnt + 1)
                                .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        } else {
                            self.restore_slot_conv_from_snapshot(slot_id);
                            self.execute_single_seq_chunk_graph(
                                self.weights.num_passes,
                                slot_id,
                                &verify_toks[..=accepted_cnt],
                                cur_pos as i32,
                                d.mrope_position_delta,
                                false,
                                false,
                                true,
                                false,
                                &[],
                            )
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        }
                    }
                    self.commit_dspark_ctx_and_last_aux(slot_id, cur_pos as i32, accepted_cnt + 1, true)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    if let Some(ref df) = self.dflash2 {
                        let mut accepted_toks = Vec::with_capacity(accepted_cnt + 2);
                        accepted_toks.extend_from_slice(&verify_toks[..=accepted_cnt]);
                        if let Some(&last_tok) = emitted.last() {
                            accepted_toks.push(last_tok as i32);
                        }
                        df.ingest_tokens(slot_id, &accepted_toks, false);
                    }
                    (draft_k, accepted_cnt, emitted)
                };

                pending.spec_draft_tokens = draft_k as u64;
                pending.spec_accepted_tokens = accepted_cnt as u64;
                let mut per_pos = vec![0u64; draft_k];
                for item in per_pos.iter_mut().take(accepted_cnt) {
                    *item = 1;
                }
                pending.spec_accepted_per_pos = per_pos;
                pending.seq_outputs.push(SeqStepOutput {
                    seq_id: d.seq_id,
                    token_logprobs: vec![0.0; emitted.len()],
                    new_tokens: emitted,
                    spec_drafted: draft_k,
                    spec_accepted: accepted_cnt,
                    ..Default::default()
                });
                pending.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;

                for (slot_id_c, pages) in post_captures {
                    self.capture_conv_to_pages(slot_id_c, &pages)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                }
                return Ok(pending);
            }

            let bdf_batch_sync = b_len > 1
                && num_steps == 1
                && !run_loopcd
                && self.dflash2.as_ref().is_some_and(|df| df.has_batch())
                && batch.decode_seqs.iter().any(|d| {
                    d.spec_method == SpecMethod::DSpark7
                        && d.slot_id < 16
                        && self.dflash2.as_ref().unwrap().batch_slot_len(d.slot_id) == d.pos as i32
                });
            if num_steps == 1 && (batch.decode_seqs.iter().any(|d| d.spec_draft_k > 0) || bdf_batch_sync) {
                self.run_batched_speculative_decode(
                    batch,
                    &mut pending,
                    &post_captures,
                    &batch_seq_ids,
                    t0,
                )?;
                return Ok(pending);
            }

            // Spark-only DFlash2 aux-sync fast path for single-seq M=1 steps (e.g. forced empty-think tokens):
            // keeps DFlash2 context 100% locked in sync and skips lm_head entirely on forced tokens.
            if b_len == 1
                && num_steps == 1
                && !run_loopcd
                && !self.lora_id_has_nonzero_delta(batch.decode_seqs[0].lora_int_id)
                && self.dflash2.as_ref().is_some_and(|df| {
                    let d0 = &batch.decode_seqs[0];
                    df.is_synced(d0.slot_id, d0.pos)
                        || (df.has_batch() && d0.slot_id < 16 && df.batch_slot_len(d0.slot_id) == d0.pos as i32)
                })
            {
                self.active_lora_plan = ActiveStepLoraPlan::default();
                let d = &batch.decode_seqs[0];
                let need_logits = d.forced_token.is_none() || d.return_chosen_logprob || d.logprobs_k.is_some();
                let can_affq4_greedy = need_logits
                    && Self::is_simple_greedy_row(
                        &d.extended_sampling,
                        d.logit_mod.as_ref(),
                        false,
                        d.banned_ids.as_slice(),
                        d.return_chosen_logprob,
                        d.logprobs_k,
                    );
                let tok_in = [d.input_token as i32];
                let row_opt = self
                    .execute_single_seq_chunk_graph_ex(
                        self.weights.num_passes,
                        d.slot_id,
                        &tok_in,
                        d.pos as i32,
                        d.mrope_position_delta,
                        need_logits,
                        false,
                        true,
                        false,
                        can_affq4_greedy,
                        false,
                        &[],
                    )
                    .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                if d.slot_id < self.sam_history_by_slot.len() {
                    let h = &mut self.sam_history_by_slot[d.slot_id];
                    if d.pos <= h.len() { h.truncate(d.pos); }
                    h.push(d.input_token as i32);
                }
                if let Some(ref df) = self.dflash2 {
                    let tok = d.input_token as i32;
                    df.ingest_tokens(d.slot_id, &[tok], false);
                }
                self.commit_dspark_ctx_and_last_aux(d.slot_id, d.pos as i32, 1, true)
                    .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                if !need_logits {
                    let ft = d.forced_token.unwrap_or(0).max(0) as u32;
                    pending.seq_outputs.push(SeqStepOutput {
                        seq_id: d.seq_id,
                        new_tokens: vec![ft],
                        token_logprobs: vec![0.0],
                        ..Default::default()
                    });
                } else {
                    pending.seq_outputs.push(SeqStepOutput {
                        seq_id: d.seq_id,
                        new_tokens: Vec::with_capacity(1),
                        token_logprobs: Vec::with_capacity(1),
                        ..Default::default()
                    });
                    if let Some(row_idx) = row_opt {
                        if d.forced_token.is_none() {
                            let rows_mod = [(
                                &d.extended_sampling,
                                d.logit_mod.as_ref(),
                                false,
                                d.banned_ids.as_slice(),
                            )];
                            self.apply_logit_mods_batch(&rows_mod, false)
                                .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                            self.sample_rows_batch(&[(
                                &d.extended_sampling,
                                unified_decode_rng_step_pos(d.pos),
                            )])
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        }
                        pending.pending_d2h_rows.push((
                            0,
                            row_idx,
                            d.forced_token,
                            d.return_chosen_logprob,
                            d.logprobs_k,
                        ));
                        pending.needs_stream_sync = true;
                    }
                }
                pending.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return Ok(pending);
            }

            let tok_lora_ids: Vec<u32> = batch.decode_seqs.iter().map(|d| d.lora_int_id).collect();
            self.prepare_step_lora_descriptors(&tok_lora_ids, None)
                .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;

            let mut cur_tokens: Vec<i32> = batch.decode_seqs.iter().map(|d| d.input_token as i32).collect();
            let mut cur_positions: Vec<i32> = batch.decode_seqs.iter().map(|d| d.pos as i32).collect();
            let cur_slots: Vec<i32> = batch.decode_seqs.iter().map(|d| d.slot_id as i32).collect();
            for d in &batch.decode_seqs {
                pending.seq_outputs.push(SeqStepOutput {
                    seq_id: d.seq_id,
                    new_tokens: Vec::with_capacity(num_steps),
                    token_logprobs: Vec::with_capacity(num_steps),
                    ..Default::default()
                });
            }

            let b_pad = if self.active_lora_plan.has_active_lora {
                None
            } else {
                select_cuda_graph_batch_size(&self.decode_graph_ladder, b_len, self.enforce_eager)
            };
            let mut tok_pad = vec![0i32; b_pad.unwrap_or(b_len)];
            let mut pos_pad = vec![-1i32; b_pad.unwrap_or(b_len)];
            let mut slot_pad = vec![-1i32; b_pad.unwrap_or(b_len)];
            slot_pad[..b_len].copy_from_slice(&cur_slots);
            let use_mrope = self.uses_mrope_2d();
            let delta_pad = if use_mrope {
                let mut v = vec![0i32; b_pad.unwrap_or(b_len)];
                for (idx, d) in batch.decode_seqs.iter().enumerate() {
                    v[idx] = d.mrope_position_delta;
                }
                v
            } else {
                Vec::new()
            };

            for step_k in 0..num_steps {
                let eff_b = b_pad.unwrap_or(b_len);
                tok_pad[..b_len].copy_from_slice(&cur_tokens);
                pos_pad[..b_len].copy_from_slice(&cur_positions);

                unsafe {
                    self.weights.lib.h2d_async(self.scratch.token_ids.as_mut_ptr(), tok_pad.as_ptr() as *const std::ffi::c_void, eff_b * 4, self.stream)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    self.weights.lib.h2d_async(self.scratch.d_multi_pos.as_mut_ptr(), pos_pad.as_ptr() as *const std::ffi::c_void, eff_b * 4, self.stream)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    self.weights.lib.h2d_async(self.scratch.d_slot_ids.as_mut_ptr(), slot_pad.as_ptr() as *const std::ffi::c_void, eff_b * 4, self.stream)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    if use_mrope {
                        if eff_b * 4 > self.scratch.d_mrope_deltas.bytes {
                            // Clear captured decode graphs before reallocating so no graph keeps a stale pointer.
                            self.decode_graphs.clear();
                            self.scratch.d_mrope_deltas = DeviceBuf::alloc(self.weights.lib.clone(), eff_b * 4)
                                .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        }
                        self.weights.lib.h2d_async(self.scratch.d_mrope_deltas.as_mut_ptr(), delta_pad.as_ptr() as *const std::ffi::c_void, eff_b * 4, self.stream)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    }
                }

                if let Some(bp) = b_pad {
                    let gkey = (bp, run_loopcd);
                    if !self.decode_graphs.contains_key(&gkey) {
                        if let Some(first_layer) = self.weights.layers.first() {
                            let _pre_capture_moe_plan = self.resolve_moe_plan(bp, &first_layer.moe);
                        }
                        let rc_b = unsafe { (self.weights.lib.cuda_graph_begin_capture)(self.stream) };
                        if rc_b != 0 {
                            return Err(Self::classify_err(&format!("decode begin_capture rc={}", rc_b), &batch_seq_ids));
                        }
                        self.enqueue_multi_decode_logits_body(bp, run_loopcd)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        let mut gexec: *mut std::ffi::c_void = std::ptr::null_mut();
                        let rc_e = unsafe { (self.weights.lib.cuda_graph_end_capture)(self.stream, &mut gexec) };
                        if rc_e != 0 || gexec.is_null() {
                            return Err(Self::classify_err(&format!("decode end_capture rc={}", rc_e), &batch_seq_ids));
                        }
                        self.decode_graphs.insert(gkey, CudaGraphExec { lib: self.weights.lib.clone(), exec: gexec });
                    }
                    self.decode_graphs[&gkey]
                        .launch(self.stream)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                } else {
                    self.enqueue_multi_decode_logits_body(b_len, run_loopcd)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                }

                let rows_mod: Vec<_> = batch
                    .decode_seqs
                    .iter()
                    .map(|d| {
                        (
                            &d.extended_sampling,
                            if step_k == 0 { d.logit_mod.as_ref() } else { None },
                            run_loopcd && d.apply_loopcd,
                            d.banned_ids.as_slice(),
                        )
                    })
                    .collect();
                self.apply_logit_mods_batch(&rows_mod, run_loopcd)
                    .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                let sample_params: Vec<_> = batch
                    .decode_seqs
                    .iter()
                    .enumerate()
                    .map(|(idx, d)| {
                        (
                            &d.extended_sampling,
                            unified_decode_rng_step_pos(cur_positions[idx].max(0) as usize),
                        )
                    })
                    .collect();
                self.sample_rows_batch(&sample_params)
                    .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;

                // If more multi-step iterations remain, sync step_k tokens to feed step_k+1 (#53)
                if step_k + 1 < num_steps {
                    let mut step_toks = vec![0i32; b_len];
                    unsafe {
                        self.weights.lib.d2h_async(step_toks.as_mut_ptr() as *mut std::ffi::c_void, self.scratch.argmax_out.as_ptr(), b_len * 4, self.stream)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        let rc = (self.weights.lib.cuda_stream_sync)(self.stream);
                        if rc != 0 {
                            return Err(Self::classify_err(&format!("multistep sync rc={}", rc), &batch_seq_ids));
                        }
                    }
                    for (idx, d) in batch.decode_seqs.iter().enumerate() {
                        let tok = if step_k == 0 {
                            d.forced_token.unwrap_or(step_toks[idx])
                        } else {
                            step_toks[idx]
                        };
                        pending.seq_outputs[idx].new_tokens.push(tok.max(0) as u32);
                        pending.seq_outputs[idx].token_logprobs.push(0.0);
                        cur_tokens[idx] = tok;
                        cur_positions[idx] += 1;
                    }
                } else {
                    for (idx, d) in batch.decode_seqs.iter().enumerate() {
                        let forced = if step_k == 0 { d.forced_token } else { None };
                        pending.pending_d2h_rows.push((
                            idx,
                            idx,
                            forced,
                            d.return_chosen_logprob,
                            d.logprobs_k,
                        ));
                    }
                    pending.needs_stream_sync = true;
                }
            }
            pending.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        } else if batch.prefill_chunks.len() == 1
            && batch.decode_seqs.is_empty()
            && !self.lora_id_has_nonzero_delta(batch.prefill_chunks[0].lora_int_id)
            && batch.prefill_chunks[0].mm_spans.is_empty()
            && !self.uses_mrope_2d()
            && (self.spark_fast.as_ref().is_none_or(|sf| !sf.global_kv12s)
                || batch.prefill_chunks[0].tokens.len() <= 16)
            && select_prefill_graph_size(
                batch.prefill_chunks[0].tokens.len(),
                self.max_num_batched_tokens,
                self.enforce_eager,
            )
            .is_some()
        {
            self.active_lora_plan = ActiveStepLoraPlan::default();
            // Path B: Single-seq exact prefill chunk graph (#101)
            let p = &batch.prefill_chunks[0];
            let mut conv_bounds = Vec::new();
            if let Some(ref mut cm) = self.conv_mapper {
                let mut err_alloc = None;
                let mut slab_lookup = |pages: &[PhysicalPageId]| -> Option<usize> {
                    match cm.get_or_alloc_for_capture(pages) {
                        Ok(s) => Some(s),
                        Err(e) => {
                            err_alloc = Some(e);
                            None
                        }
                    }
                };
                conv_bounds = build_conv_boundary_captures(
                    &[(0usize, p.start_pos, p.tokens.len(), p.slot_id, p.capture_conv_boundaries.as_slice())],
                    &mut slab_lookup,
                    &mut exact_captured_pages,
                );
                if let Some(e) = err_alloc {
                    return Err(Self::classify_err(&e, &[p.seq_id]));
                }
            }
            let toks: Vec<i32> = p.tokens.iter().map(|&t| t as i32).collect();
            let can_affq4_greedy = p.is_last_chunk
                && p.prompt_logprobs_k.is_none()
                && Self::is_simple_greedy_row(
                    &p.extended_sampling,
                    p.logit_mod.as_ref(),
                    false,
                    p.banned_ids.as_slice(),
                    p.return_chosen_logprob,
                    p.logprobs_k,
                );
            let row_opt = self
                .execute_single_seq_chunk_graph_ex(
                    self.weights.prefill_passes,
                    p.slot_id,
                    &toks,
                    p.start_pos as i32,
                    0,
                    p.is_last_chunk || p.prompt_logprobs_k.is_some(),
                    false,
                    self.dspark.is_some() || self.dflash2.is_some(),
                    false,
                    can_affq4_greedy,
                    false,
                    &conv_bounds,
                )
                .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;

            pending.seq_outputs.push(SeqStepOutput {
                seq_id: p.seq_id,
                ..Default::default()
            });
            if p.prompt_logprobs_k.is_some() {
                self.compute_prompt_logprobs_tiled(&[(p, 0, 0)], &mut pending.seq_outputs)
                    .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
            }
            if p.is_last_chunk {
                if let Some(row_idx) = row_opt {
                    if p.forced_token.is_none() {
                        let rows_mod = [(
                            &p.extended_sampling,
                            p.logit_mod.as_ref(),
                            false,
                            p.banned_ids.as_slice(),
                        )];
                        self.apply_logit_mods_batch(&rows_mod, false)
                            .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
                        self.sample_rows_batch(&[(
                            &p.extended_sampling,
                            p.start_pos + p.tokens.len(),
                        )])
                        .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
                    }
                    pending.pending_d2h_rows.push((
                        0,
                        row_idx,
                        p.forced_token,
                        p.return_chosen_logprob,
                        p.logprobs_k,
                    ));
                    pending.needs_stream_sync = true;
                }
            }
            if self.dspark.is_some() || self.dflash2.is_some() {
                self.commit_dspark_ctx_and_last_aux(p.slot_id, p.start_pos as i32, p.tokens.len(), false)
                    .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
            }
            pending.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        } else {
            // Path C: Piecewise CUDA graphs (#100) + Varlen ragged prefill & mixed prefill+decode (#59, #60, #62)
            let mut seq_starts = batch.varlen_prefill.seq_starts.clone();
            let mut kv_lens = batch.varlen_prefill.kv_lens.clone();
            let mut seq_slots: Vec<i32> = batch.varlen_prefill.slot_ids.iter().map(|&s| s as i32).collect();
            let mut tok_pos = batch.varlen_prefill.positions.clone();
            let mut token_ids_in = batch.varlen_prefill.token_ids.clone();
            let mut tok_slots = Vec::with_capacity(
                batch.varlen_prefill.token_ids.len() + batch.decode_seqs.len(),
            );
            let mut max_q_len = batch
                .varlen_prefill
                .query_lens
                .iter()
                .copied()
                .max()
                .unwrap_or(0) as usize;
            if seq_starts.is_empty() {
                seq_starts.push(0);
            }
            for chunk in &batch.prefill_chunks {
                for _ in 0..chunk.tokens.len() {
                    tok_slots.push(chunk.slot_id as i32);
                }
            }
            for d in &batch.decode_seqs {
                let cur_off = *seq_starts.last().unwrap_or(&0);
                seq_starts.push(cur_off + 1);
                kv_lens.push((d.pos + 1) as i32);
                seq_slots.push(d.slot_id as i32);
                tok_slots.push(d.slot_id as i32);
                tok_pos.push(d.pos as i32);
                token_ids_in.push(d.input_token as i32);
                max_q_len = max_q_len.max(1);
            }

            let t_total = token_ids_in.len();
            let num_seqs = seq_slots.len();
            let mut output_tok_indices = Vec::new();
            let mut prompt_lp_chunks = Vec::new();
            let mut logit_mod_rows: Vec<(
                &ExtendedSamplingParams,
                Option<&StepLogitMod>,
                bool,
                &[i32],
                usize,
            )> = Vec::new();

            for (i, p) in batch.prefill_chunks.iter().enumerate() {
                let seq_out_idx = pending.seq_outputs.len();
                pending.seq_outputs.push(SeqStepOutput {
                    seq_id: p.seq_id,
                    ..Default::default()
                });
                if p.prompt_logprobs_k.is_some() {
                    prompt_lp_chunks.push((p, seq_out_idx, seq_starts[i] as usize));
                }
                if p.is_last_chunk {
                    let end_tok = (seq_starts[i + 1] as usize).saturating_sub(1);
                    let row_idx = output_tok_indices.len();
                    output_tok_indices.push(end_tok);
                    logit_mod_rows.push((
                        &p.extended_sampling,
                        p.logit_mod.as_ref(),
                        false,
                        p.banned_ids.as_slice(),
                        p.start_pos + p.tokens.len(),
                    ));
                    pending.pending_d2h_rows.push((
                        seq_out_idx,
                        row_idx,
                        p.forced_token,
                        p.return_chosen_logprob,
                        p.logprobs_k,
                    ));
                }
            }
            let p_count = batch.prefill_chunks.len();
            for (di, d) in batch.decode_seqs.iter().enumerate() {
                let seq_out_idx = pending.seq_outputs.len();
                pending.seq_outputs.push(SeqStepOutput {
                    seq_id: d.seq_id,
                    ..Default::default()
                });
                let end_tok = (seq_starts[p_count + di + 1] as usize).saturating_sub(1);
                let row_idx = output_tok_indices.len();
                output_tok_indices.push(end_tok);
                logit_mod_rows.push((
                    &d.extended_sampling,
                    d.logit_mod.as_ref(),
                    d.apply_loopcd,
                    d.banned_ids.as_slice(),
                    unified_decode_rng_step_pos(d.pos),
                ));
                pending.pending_d2h_rows.push((
                    seq_out_idx,
                    row_idx,
                    d.forced_token,
                    d.return_chosen_logprob,
                    d.logprobs_k,
                ));
            }

            if t_total > 0 {
                let mut conv_bounds = Vec::new();
                if let Some(ref mut cm) = self.conv_mapper {
                    let chunk_specs: Vec<_> = batch
                        .prefill_chunks
                        .iter()
                        .enumerate()
                        .map(|(i, p)| {
                            (
                                seq_starts[i] as usize,
                                p.start_pos,
                                p.tokens.len(),
                                p.slot_id,
                                p.capture_conv_boundaries.as_slice(),
                            )
                        })
                        .collect();
                    let mut err_alloc = None;
                    let mut slab_lookup = |pages: &[PhysicalPageId]| -> Option<usize> {
                        match cm.get_or_alloc_for_capture(pages) {
                            Ok(s) => Some(s),
                            Err(e) => {
                                err_alloc = Some(e);
                                None
                            }
                        }
                    };
                    conv_bounds = build_conv_boundary_captures(
                        &chunk_specs,
                        &mut slab_lookup,
                        &mut exact_captured_pages,
                    );
                    if let Some(e) = err_alloc {
                        return Err(Self::classify_err(&e, &batch_seq_ids));
                    }
                }
                let run_passes = if batch.prefill_chunks.is_empty() {
                    self.weights.num_passes
                } else {
                    self.weights.prefill_passes
                };
                let run_loopcd = self.weights.loopcd_omega_max > 0.0
                    && run_passes >= 2
                    && batch.prefill_chunks.is_empty()
                    && batch.decode_seqs.iter().any(|d| d.apply_loopcd);
                let capture_dspark = self.dspark.is_some() || self.dflash2.is_some();
                let need_logits = !output_tok_indices.is_empty() || !prompt_lp_chunks.is_empty();

                // Multimodal VisionTower forward + MmEncoderCache hit/miss + step deduplication (#239, #244, #245)
                let mut mm_scatters: Vec<MmScatterGroup> = Vec::new();
                let has_mm_spans = batch.prefill_chunks.iter().any(|p| !p.mm_spans.is_empty());
                if has_mm_spans {
                    if self.weights.vision_tower.is_none() || self.vision_scratch.is_none() {
                        let bad_seqs: Vec<u64> = batch
                            .prefill_chunks
                            .iter()
                            .filter(|p| !p.mm_spans.is_empty())
                            .map(|p| p.seq_id)
                            .collect();
                        return Err(BatchExecError::SequenceFailed {
                            seq_ids: bad_seqs,
                            error: EngineError::invalid_request(
                                "This model checkpoint does not contain vision_tower weights and cannot process image inputs",
                            )
                            .with_param("messages"),
                        });
                    }

                    let mut step_artifacts: HashMap<[u8; 32], Arc<MmEncodedArtifact>> = HashMap::new();
                    let mut group_order: Vec<[u8; 32]> = Vec::new();
                    let mut group_map: HashMap<[u8; 32], (Arc<MmEncodedArtifact>, Vec<i32>, Vec<i32>)> =
                        HashMap::new();

                    for (chunk_idx, p) in batch.prefill_chunks.iter().enumerate() {
                        if p.mm_spans.is_empty() {
                            continue;
                        }
                        let seq_start = seq_starts[chunk_idx] as usize;
                        for span in &p.mm_spans {
                            let artifact = if let Some(art) = step_artifacts.get(&span.content_hash) {
                                art.clone()
                            } else {
                                let cache_key = MmCacheKey::from_preprocessed(&span.item.preprocessed);
                                let cached_art = self
                                    .mm_encoder_cache
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .get(&cache_key)
                                    .and_then(|e| e.encoded.clone());
                                let art = if let Some(a) = cached_art {
                                    a
                                } else {
                                    let vt = self.weights.vision_tower.as_ref().unwrap();
                                    let vs = self.vision_scratch.as_mut().unwrap();
                                    let encoded = VisionTower::forward(
                                        vt,
                                        vs,
                                        &self.weights.lib,
                                        &span.item.preprocessed,
                                        self.stream,
                                    )
                                    .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
                                    let arc_art = Arc::new(encoded);
                                    self.mm_encoder_cache
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .attach_encoded(
                                            &cache_key,
                                            span.item.preprocessed.clone(),
                                            arc_art.clone(),
                                        );
                                    arc_art
                                };
                                step_artifacts.insert(span.content_hash, art.clone());
                                art
                            };

                            let pairs = build_mm_scatter_index_pairs(seq_start, span)
                                .map_err(|e| Self::classify_err(&e, &[p.seq_id]))?;
                            let entry = group_map.entry(span.content_hash).or_insert_with(|| {
                                group_order.push(span.content_hash);
                                (artifact.clone(), Vec::new(), Vec::new())
                            });
                            for (dst_idx, src_idx) in pairs {
                                if (dst_idx as usize) >= t_total || (src_idx as usize) >= artifact.num_tokens {
                                    return Err(Self::classify_err(
                                        &format!(
                                            "mm scatter index out of bounds: dst={} (t_total={}), src={} (num_tokens={})",
                                            dst_idx, t_total, src_idx, artifact.num_tokens
                                        ),
                                        &[p.seq_id],
                                    ));
                                }
                                entry.1.push(dst_idx);
                                entry.2.push(src_idx);
                            }
                        }
                    }

                    mm_scatters.reserve(group_order.len());
                    for h in group_order {
                        if let Some((artifact, dst_indices, src_indices)) = group_map.remove(&h) {
                            mm_scatters.push(MmScatterGroup {
                                artifact,
                                dst_indices,
                                src_indices,
                            });
                        }
                    }
                }

                // 2D M-RoPE positions for prefill chunks + decode deltas (#241)
                let mrope_pos_3d: Option<Vec<[i32; 3]>> = if self.uses_mrope_2d() {
                    let mut mp = Vec::with_capacity(t_total);
                    for p in &batch.prefill_chunks {
                        if let Some(ref mpos) = p.mrope_positions {
                            if mpos.len() == p.tokens.len() {
                                mp.extend_from_slice(mpos);
                                continue;
                            }
                        }
                        for k in 0..p.tokens.len() {
                            let pos = (p.start_pos + k) as i32;
                            mp.push([pos, pos, pos]);
                        }
                    }
                    for d in &batch.decode_seqs {
                        let eff = d.pos as i32 + d.mrope_position_delta;
                        mp.push([eff, eff, eff]);
                    }
                    Some(mp)
                } else {
                    None
                };

                let mut tok_lora_ids = Vec::with_capacity(t_total);
                for p in &batch.prefill_chunks {
                    for _ in 0..p.tokens.len() {
                        tok_lora_ids.push(p.lora_int_id);
                    }
                }
                for d in &batch.decode_seqs {
                    tok_lora_ids.push(d.lora_int_id);
                }
                self.prepare_step_lora_descriptors(&tok_lora_ids, Some(&output_tok_indices))
                    .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;

                let all_greedy_simple_varlen = need_logits
                    && !output_tok_indices.is_empty()
                    && output_tok_indices.len() <= 64
                    && output_tok_indices.len() * 4 <= self.scratch.d_spec_best_idx.bytes
                    && prompt_lp_chunks.is_empty()
                    && !run_loopcd
                    && !self.active_lora_plan.has_active_lora
                    && logit_mod_rows.len() == output_tok_indices.len()
                    && pending.pending_d2h_rows.len() == output_tok_indices.len()
                    && logit_mod_rows.iter().zip(pending.pending_d2h_rows.iter()).all(
                        |(&(ext, lmod, apply_lcd, banned, _), &(_, _, _, need_beam, lpk))| {
                            Self::is_simple_greedy_row(ext, lmod, apply_lcd, banned, need_beam, lpk)
                        },
                    );
                self.use_varlen_affq4_greedy = all_greedy_simple_varlen;
                self.allow_varlen_direct_argmax = all_greedy_simple_varlen;
                self.used_direct_affq4_argmax = false;
                let exec_res = self.execute_varlen_piecewise(
                    run_passes,
                    t_total,
                    num_seqs,
                    max_q_len.max(1),
                    &seq_starts,
                    &kv_lens,
                    &seq_slots,
                    &tok_slots,
                    &tok_pos,
                    &token_ids_in,
                    &output_tok_indices,
                    &conv_bounds,
                    &mm_scatters,
                    mrope_pos_3d.as_deref(),
                    capture_dspark,
                    need_logits,
                    run_loopcd,
                );
                self.use_varlen_affq4_greedy = false;
                self.allow_varlen_direct_argmax = false;
                let direct_argmax = self.used_direct_affq4_argmax;
                self.used_direct_affq4_argmax = false;
                exec_res.map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;

                if !prompt_lp_chunks.is_empty() {
                    self.compute_prompt_logprobs_tiled(&prompt_lp_chunks, &mut pending.seq_outputs)
                        .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                }

                if capture_dspark {
                    let mut aux_spans = Vec::with_capacity(num_seqs);
                    let df_default_tail_b = self.dflash2.as_ref().map_or(2048, |df| df.keep_tail_default);
                    let df_keep_tail_b: usize = std::env::var("SPARK_PLUG_BATCH_DFLASH2_GLOBAL_W")
                        .ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(df_default_tail_b).clamp(2048, 65536);
                    for (i, p) in batch.prefill_chunks.iter().enumerate() {
                        let t_len = p.tokens.len();
                        if self.dflash2.is_some() && p.prompt_remaining_after_chunk >= df_keep_tail_b {
                            if p.is_first_chunk {
                                if let Some(ref df) = self.dflash2 { df.batch_reset_slot(p.slot_id); }
                            }
                            continue;
                        }
                        if self.dflash2.is_some() {
                            let max_keep = df_keep_tail_b.saturating_sub(p.prompt_remaining_after_chunk);
                            let keep = t_len.min(max_keep);
                            let drop = t_len - keep;
                            if p.is_first_chunk && drop > 0 {
                                if let Some(ref df) = self.dflash2 { df.batch_reset_slot(p.slot_id); }
                            }
                            if keep > 0 {
                                aux_spans.push((p.slot_id, p.start_pos + drop, seq_starts[i] as usize + drop, keep));
                            }
                        } else {
                            aux_spans.push((p.slot_id, p.start_pos, seq_starts[i] as usize, t_len));
                        }
                    }
                    for (di, d) in batch.decode_seqs.iter().enumerate() {
                        aux_spans.push((d.slot_id, d.pos, seq_starts[p_count + di] as usize, 1));
                    }
                    if !aux_spans.is_empty() {
                        self.commit_varlen_dspark_aux(&aux_spans)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    }
                }

                if !logit_mod_rows.is_empty() {
                    if direct_argmax {
                        unsafe {
                            (self.weights.lib.cuda_d2d)(
                                self.scratch.argmax_out.as_mut_ptr(),
                                self.scratch.d_spec_best_idx.as_ptr(),
                                output_tok_indices.len() * 4,
                                self.stream,
                            );
                        }
                    } else {
                        let mod_args: Vec<_> = logit_mod_rows
                            .iter()
                            .map(|&(sp, m, lc, ban, _)| (sp, m, lc, ban))
                            .collect();
                        self.apply_logit_mods_batch(&mod_args, run_loopcd)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                        let sample_args: Vec<_> = logit_mod_rows
                            .iter()
                            .map(|&(sp, _, _, _, pos)| (sp, pos))
                            .collect();
                        self.sample_rows_batch(&sample_args)
                            .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
                    }
                }
                if !pending.pending_d2h_rows.is_empty() {
                    pending.needs_stream_sync = true;
                }
            }
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            if !batch.prefill_chunks.is_empty() {
                pending.prefill_ms = elapsed;
            } else {
                pending.decode_ms = elapsed;
            }
        }

        // Ingest prompt tokens into SpecVocab AFTER prefill aux commits (which may reset slots at start==0)
        if !batch.prefill_chunks.is_empty() {
            if let Some(ref df) = self.dflash2 {
                for p in &batch.prefill_chunks {
                    if p.slot_id < self.sam_history_by_slot.len() {
                        df.ingest_tokens(
                            p.slot_id,
                            &self.sam_history_by_slot[p.slot_id],
                            p.is_first_chunk,
                        );
                    }
                }
            }
        }

        // 4. Post-forward ShortConv1D snapshot captures (#87) & prepend split prompt_logprobs
        if !saved_prefix_prompt_lps.is_empty() {
            for out in &mut pending.seq_outputs {
                if let Some(prev_lps) = saved_prefix_prompt_lps.remove(&out.seq_id) {
                    out.prompt_logprobs = prev_lps;
                }
            }
        }
        for (slot_id, pages) in post_captures {
            if let Some(p) = pages.first() {
                if !exact_captured_pages.insert(p.0) {
                    continue;
                }
            }
            self.capture_conv_to_pages(slot_id, &pages)
                .map_err(|e| Self::classify_err(&e, &batch_seq_ids))?;
        }

        Ok(pending)
    }

    fn collect_batch(&mut self, mut pending: Self::PendingStep) -> Result<BatchStepOutput, BatchExecError> {
        let stream = self.stream;
        if pending.needs_stream_sync && !pending.pending_d2h_rows.is_empty() {
            let max_row = pending
                .pending_d2h_rows
                .iter()
                .map(|&(_, r, _, _, _)| r)
                .max()
                .unwrap_or(0)
                + 1;
            let mut host_toks = vec![0i32; max_row];
            unsafe {
                self.weights
                    .lib
                    .d2h_async(
                        host_toks.as_mut_ptr() as *mut std::ffi::c_void,
                        self.scratch.argmax_out.as_ptr(),
                        max_row * 4,
                        stream,
                    )
                    .map_err(|e| Self::classify_err(&e, &[]))?;
                let rc = (self.weights.lib.cuda_stream_sync)(stream);
                if rc != 0 {
                    return Err(Self::classify_err(&format!("collect cuda_stream_sync failed rc={}", rc), &[]));
                }
            }

            let lp_rows: Vec<(usize, usize, i32, bool, Option<u32>)> = pending
                .pending_d2h_rows
                .iter()
                .filter_map(|&(seq_out_idx, row_idx, forced, need_beam, lpk)| {
                    if need_beam || lpk.is_some() {
                        let tok = forced.unwrap_or(host_toks[row_idx]);
                        Some((seq_out_idx, row_idx, tok, need_beam, lpk))
                    } else {
                        None
                    }
                })
                .collect();

            if !lp_rows.is_empty() {
                self.compute_decode_logprobs_batch(&lp_rows, &mut pending.seq_outputs, pending.beam_top_k)
                    .map_err(|e| Self::classify_err(&e, &[]))?;
            }

            for &(seq_out_idx, row_idx, forced, need_beam, lpk) in &pending.pending_d2h_rows {
                let tok = forced.unwrap_or(host_toks[row_idx]).max(0) as u32;
                pending.seq_outputs[seq_out_idx].new_tokens.push(tok);
                if !need_beam && lpk.is_none() {
                    pending.seq_outputs[seq_out_idx].token_logprobs.push(0.0);
                }
            }
        }

        Ok(BatchStepOutput {
            step_id: pending.step_id,
            seq_outputs: pending.seq_outputs,
            iteration_tokens: pending.iteration_tokens,
            prefill_ms: pending.prefill_ms,
            decode_ms: pending.decode_ms,
            spec_draft_tokens: pending.spec_draft_tokens,
            spec_accepted_tokens: pending.spec_accepted_tokens,
            spec_accepted_per_pos: pending.spec_accepted_per_pos,
        })
    }

    fn sleep(&mut self, level: SleepLevel) -> Result<SleepReport, BatchExecError> {
        if !self.wave6.enable_sleep_mode {
            return Err(BatchExecError::SequenceFailed {
                seq_ids: Vec::new(),
                error: EngineError::invalid_request(
                    "sleep mode is disabled; start the engine with --enable-sleep-mode",
                )
                .with_code("sleep_mode_disabled"),
            });
        }
        unsafe {
            let _ = (self.weights.lib.cuda_stream_sync)(self.stream);
            let _ = (self.weights.lib.cuda_stream_sync)(self.copy_stream);
        }
        let report = self.allocator.sleep(level).map_err(|msg| {
            let lower = msg.to_ascii_lowercase();
            if lower.contains("cannot transition") || lower.contains("invalid") {
                BatchExecError::SequenceFailed {
                    seq_ids: Vec::new(),
                    error: EngineError::invalid_request(msg).with_param("level"),
                }
            } else {
                BatchExecError::FatalDeviceError { message: msg }
            }
        })?;
        self.sleeping = true;
        self.sleep_level = Some(level);
        if level == SleepLevel::Level2 {
            self.weights_valid = false;
        }
        Ok(report)
    }

    fn wake_up(&mut self, _tags: &[String]) -> Result<WakeReport, BatchExecError> {
        let report = self
            .allocator
            .wake_up()
            .map_err(|e| BatchExecError::FatalDeviceError { message: e })?;

        let mut ptr_changed = self
            .vmm_weight_scratch
            .refresh_vmm_ptr()
            .map_err(|e| BatchExecError::FatalDeviceError { message: e })?;
        for kc in &mut self.k_caches {
            if kc
                .refresh_vmm_ptr()
                .map_err(|e| BatchExecError::FatalDeviceError { message: e })?
            {
                ptr_changed = true;
            }
        }
        for vc in &mut self.v_caches {
            if vc
                .refresh_vmm_ptr()
                .map_err(|e| BatchExecError::FatalDeviceError { message: e })?
            {
                ptr_changed = true;
            }
        }
        for buf in self
            .conv_snap_k
            .iter_mut()
            .chain(self.conv_snap_v.iter_mut())
            .chain(self.conv_snap_attn.iter_mut())
            .chain(self.conv_snap_mlp.iter_mut())
            .chain(self.d_slot_block_tables.iter_mut())
        {
            if buf
                .refresh_vmm_ptr()
                .map_err(|e| BatchExecError::FatalDeviceError { message: e })?
            {
                ptr_changed = true;
            }
        }

        if ptr_changed {
            self.decode_graphs.clear();
            self.piecewise_graphs.clear();
            self.prefill_graphs.clear();
            self.verify_graphs.clear();

            let mut full_k_ptrs: Vec<*mut std::ffi::c_void> = Vec::new();
            let mut full_v_ptrs: Vec<*mut std::ffi::c_void> = Vec::new();
            let mut swa_k_ptrs: Vec<*mut std::ffi::c_void> = Vec::new();
            let mut swa_v_ptrs: Vec<*mut std::ffi::c_void> = Vec::new();
            for (idx, &is_loc) in self.is_local_eff.iter().enumerate() {
                if let (Some(kc), Some(vc)) = (self.k_caches.get(idx), self.v_caches.get(idx)) {
                    if is_loc {
                        swa_k_ptrs.push(kc.as_ptr() as *mut std::ffi::c_void);
                        swa_v_ptrs.push(vc.as_ptr() as *mut std::ffi::c_void);
                    } else {
                        full_k_ptrs.push(kc.as_ptr() as *mut std::ffi::c_void);
                        full_v_ptrs.push(vc.as_ptr() as *mut std::ffi::c_void);
                    }
                }
            }
            let lib = self.weights.lib.clone();
            let upload_ptr_array =
                |ptrs: &[*mut std::ffi::c_void]| -> Result<Option<DeviceBuf>, BatchExecError> {
                    if ptrs.is_empty() {
                        return Ok(None);
                    }
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            ptrs.as_ptr() as *const u8,
                            ptrs.len() * std::mem::size_of::<*mut std::ffi::c_void>(),
                        )
                    };
                    DeviceBuf::from_host(lib.clone(), bytes)
                        .map(Some)
                        .map_err(|e| BatchExecError::FatalDeviceError { message: e })
                };
            self.d_full_k_ptrs = upload_ptr_array(&full_k_ptrs)?;
            self.d_full_v_ptrs = upload_ptr_array(&full_v_ptrs)?;
            self.d_swa_k_ptrs = upload_ptr_array(&swa_k_ptrs)?;
            self.d_swa_v_ptrs = upload_ptr_array(&swa_v_ptrs)?;

            let neg1_init = vec![-1i32; self.max_num_seqs * self.max_blocks_per_seq];
            let neg1_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(neg1_init.as_ptr() as *const u8, neg1_init.len() * 4)
            };
            for bt in &mut self.d_slot_block_tables {
                let rc = unsafe {
                    (self.weights.lib.cuda_h2d)(
                        bt.as_mut_ptr(),
                        neg1_bytes.as_ptr() as *const std::ffi::c_void,
                        neg1_bytes.len().min(bt.bytes),
                        std::ptr::null_mut(),
                    )
                };
                if rc != 0 {
                    return Err(BatchExecError::FatalDeviceError {
                        message: format!("wake_up d_slot_block_tables cuda_h2d failed rc={}", rc),
                    });
                }
            }
            self.reset_prefix_cache();
        }

        self.sleeping = false;
        self.sleep_level = None;
        Ok(report)
    }

    fn collective_rpc(
        &mut self,
        method: &str,
        args: Vec<serde_json::Value>,
        kwargs: serde_json::Map<String, serde_json::Value>,
    ) -> Result<CollectiveRpcResult, EngineError> {
        if method == "sleep" && !self.wave6.enable_sleep_mode {
            return Err(EngineError::invalid_request(
                "sleep mode is disabled; start the engine with --enable-sleep-mode",
            )
            .with_code("sleep_mode_disabled"));
        }
        let res = self.collective_rpc.dispatch(method, args, kwargs)?;
        if matches!(
            method,
            "reload_weights"
                | "update_weights"
                | "update_weights_from_tensor"
                | "update_weights_from_distributed"
        ) {
            self.weights_valid = true;
        }
        Ok(res)
    }

    fn scale_elastic_ep(&mut self, new_dp_size: usize) -> Result<usize, EngineError> {
        let plan = self
            .elastic_coordinator
            .scale_dp(new_dp_size)
            .map_err(|e| EngineError::invalid_request(e).with_param("new_data_parallel_size"))?;
        Ok(plan.new_dp_size)
    }

    fn pin_batch_loras(&mut self, lora_int_ids: &[u32]) -> Result<(), BatchExecError> {
        self.pinned_id_to_slot.clear();
        if lora_int_ids.is_empty() {
            self.active_lora_plan = ActiveStepLoraPlan::default();
            return Ok(());
        }
        let Some(ref lm) = self.lora_manager else {
            return Err(BatchExecError::SequenceFailed {
                seq_ids: Vec::new(),
                error: EngineError::invalid_request("LoRA requested but LoRA manager is unavailable"),
            });
        };
        let mut guard = lm
            .write()
            .map_err(|_| BatchExecError::FatalDeviceError {
                message: "LoRAManager RwLock poisoned".to_string(),
            })?;
        let id_to_slot = guard
            .pin_batch(lora_int_ids)
            .map_err(|e| BatchExecError::SequenceFailed {
                seq_ids: Vec::new(),
                error: e.to_engine_error(),
            })?;
        for (&lid, &slot) in &id_to_slot {
            if let Some(data) = guard.get_adapter_data(lid) {
                if let Err(e) = self.lora_gpu_pool.sync_slot(slot, lid, &data, Some(&self.weights)) {
                    guard.unpin_batch(lora_int_ids);
                    return Err(BatchExecError::FatalDeviceError { message: e });
                }
            }
        }
        self.pinned_id_to_slot = id_to_slot;
        Ok(())
    }

    fn unpin_batch_loras(&mut self, lora_int_ids: &[u32]) {
        self.pinned_id_to_slot.clear();
        self.active_lora_plan = ActiveStepLoraPlan::default();
        if lora_int_ids.is_empty() {
            return;
        }
        if let Some(ref lm) = self.lora_manager {
            if let Ok(mut guard) = lm.write() {
                guard.unpin_batch(lora_int_ids);
            }
        }
    }

    fn on_lora_retired(&mut self, lora_int_id: u32) {
        self.pinned_id_to_slot.remove(&lora_int_id);
        let _ = self.lora_gpu_pool.retire_adapter(lora_int_id);
    }
}

/// Complete Pure-Rust + CUDA Zero-vLLM Inference Engine for `Inkling-2-Mini`.
#[cfg(feature = "native")]
pub struct InklingNativeEngine {
    pub config: InklingConfig,
    pub vision_config: VisionConfig,
    pub generation_config: GenerationConfig,
    pub tokenizer_meta: Option<TokenizerConfigMeta>,
    pub mtp_config: MtpConfig,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub max_position_embeddings: usize,
    pub kv_block_tokens: usize,
    pub eos_token_ids: Vec<i32>,
    pub protect_special_from_id: i32,
    pub num_passes: usize,
    pub prefill_passes: usize,
    pub loopcd_omega_max: f32,
    pub gate_rank: usize,
    pub max_kv_blocks: usize,
    pub dspark_enabled: bool,
    effective_max_model_len: usize,
    weights: Arc<InklingModelWeights>,
    mm_encoder_cache: SharedMmEncoderCache,
    engine_core: EngineCoreHandle,
    healthy: Arc<AtomicBool>,
    dead_reason: Arc<Mutex<Option<String>>>,
    profiler_active: Arc<AtomicBool>,
    profiler_dir: Mutex<Option<String>>,
    profiler_ranges: Arc<AtomicU64>,
    lora_manager: SharedLoRAManager,
    collective_rpc: Arc<CollectiveRpcDispatcher>,
    elastic_coordinator: Arc<ElasticEpCoordinator>,
    topology: ParallelismTopology,
    enable_sleep_mode: bool,
}

#[cfg(feature = "native")]
impl Drop for InklingNativeEngine {
    fn drop(&mut self) {
        self.engine_core.shutdown();
    }
}

#[cfg(feature = "native")]
impl InklingNativeEngine {
    /// Backward-compatible 7-arg constructor used by `main.rs`.
    pub fn load(
        model_dir: &Path,
        kernels_so: &Path,
        max_kv_blocks: usize,
        num_passes_override: Option<usize>,
        prefill_passes_override: Option<usize>,
        enable_dspark: bool,
        loopcd_omega_max: f32,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let opts = InklingEngineOptions {
            max_kv_blocks,
            num_passes_override,
            prefill_passes_override,
            enable_dspark,
            loopcd_omega_max,
            revision: std::env::var("SPARK_PLUG_REVISION")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            hf_token: effective_hf_token(None),
            ..Default::default()
        };
        Self::load_with_options(&model_dir.to_string_lossy(), kernels_so, &opts)
    }

    /// Wave 1/2 constructor delegating to `load_with_wave3_options` with default Wave 3 options.
    pub fn load_with_options(
        model_id_or_path: &str,
        kernels_so: &Path,
        opts: &InklingEngineOptions,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::load_with_wave3_options(
            model_id_or_path,
            kernels_so,
            opts,
            &InklingWave3Options::default(),
        )
    }

    /// Full Wave 3/6 constructor deriving `InklingWave3Options` and `InklingWave6Options` from `crate::config::Config`.
    pub fn load_from_config(
        model_id_or_path: &str,
        kernels_so: &Path,
        opts: &InklingEngineOptions,
        cfg: &crate::config::Config,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let w3 = InklingWave3Options::from_config(cfg);
        let mut w6 = InklingWave6Options::from_config(cfg, cfg.effective_model_name());
        w6.topology = cfg
            .to_parallelism_topology()
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        w6.lora_config = cfg
            .to_lora_config()
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        let mut eff_opts = opts.clone();
        if eff_opts.mm_processor_kwargs.is_none() {
            if let Some(ref raw) = cfg.mm_processor_kwargs {
                eff_opts.mm_processor_kwargs = Some(
                    crate::inkling_engine::vision::parse_and_validate_mm_processor_kwargs(raw)
                        .map_err(|e| Box::new(EngineError::invalid_request(e)))?,
                );
            }
        }
        Self::load_with_wave6_options(model_id_or_path, kernels_so, &eff_opts, &w3, &w6)
    }

    /// Full Wave 3 / M3.4 constructor delegating to `load_with_wave6_options` with default Wave 6 options.
    pub fn load_with_wave3_options(
        model_id_or_path: &str,
        kernels_so: &Path,
        opts: &InklingEngineOptions,
        wave3: &InklingWave3Options,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let w6 = InklingWave6Options {
            base_model_name: model_id_or_path.to_string(),
            ..Default::default()
        };
        Self::load_with_wave6_options(model_id_or_path, kernels_so, opts, wave3, &w6)
    }

    /// Full Wave 6 constructor wiring distributed topology, CuMemAllocator, CollectiveRpc, Elastic EP, and Multi-LoRA (#209-#233).
    pub fn load_with_wave6_options(
        model_id_or_path: &str,
        kernels_so: &Path,
        opts: &InklingEngineOptions,
        wave3: &InklingWave3Options,
        wave6: &InklingWave6Options,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let t0 = Instant::now();
        wave6
            .topology
            .validate()
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        wave6
            .lora_config
            .validate()
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        let dev_count = query_cuda_device_count();
        let dev_spec = validate_native_device(&wave6.native_device, dev_count)
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        let dev_ordinal = dev_spec.cuda_ordinal().unwrap_or(0);

        let hf_tok = effective_hf_token(opts.hf_token.as_deref());
        let resolved_dir =
            resolve_model_dir(model_id_or_path, opts.revision.as_deref(), hf_tok.as_deref())?;
        preflight_inkling_model_dir(&resolved_dir, opts.load_format, opts.quantization)?;

        let config = InklingConfig::from_dir(&resolved_dir)?;
        let mut vision_config = config
            .effective_vision_config(Some(&resolved_dir))
            .map_err(|e| EngineError::invalid_request(e))?;
        if let Some(ref kw) = opts.mm_processor_kwargs {
            vision_config
                .apply_processor_kwargs(kw)
                .map_err(EngineError::invalid_request)?;
        }
        let mm_encoder_cache = new_shared_mm_encoder_cache();
        let generation_config = GenerationConfig::load(
            &resolved_dir,
            &opts.generation_config,
            opts.override_generation_config.as_deref(),
        )?;
        let tokenizer_meta = TokenizerConfigMeta::from_dir(&resolved_dir).ok().flatten();
        let lib = Arc::new(unsafe { KernelLibrary::load(kernels_so)? });
        if let Err(e) = lib.set_device(dev_ordinal as i32) {
            if dev_count.is_some_and(|n| n > 0) {
                return Err(Box::new(EngineError::internal_cuda(format!(
                    "spark_plug_cuda_set_device({}) failed: {}",
                    dev_ordinal, e
                ))));
            }
            tracing::debug!(device = dev_ordinal, error = %e, "set_device skipped without active CUDA device");
        }

        let lora_manager = LoRAManager::new_shared(
            wave6.lora_config.clone(),
            config.text_config.clone(),
            if wave6.base_model_name.is_empty() {
                model_id_or_path
            } else {
                &wave6.base_model_name
            },
        )
        .map_err(|e| Box::new(e.to_engine_error()))?;
        if wave6.lora_config.enable_lora {
            let loaded = lora_manager
                .write()
                .map_err(|_| Box::new(EngineError::internal_cuda("LoRAManager lock poisoned")))?
                .load_startup_modules()
                .map_err(|e| Box::new(e.to_engine_error()))?;
            if !loaded.is_empty() {
                tracing::info!(count = loaded.len(), "Loaded startup --lora-modules adapters");
            }
        }

        let allocator = Arc::new(CuMemAllocator::new(
            dev_ordinal as i32,
            None,
            Some(lib.clone()),
        ));
        let world_size = wave6.topology.world_size();
        let local_workers = world_size.min(8).max(1);
        let worker_pool = Arc::new(
            WorkerExecutionPool::spawn(local_workers)
                .map_err(|e| Box::new(EngineError::internal_cuda(e)))?,
        );
        let multi_stream = Arc::new(
            MultiStreamCoordinator::new(2, 2, Some(lib.clone()))
                .or_else(|_| MultiStreamCoordinator::new(2, 2, None))
                .map_err(|e| Box::new(EngineError::internal_cuda(e)))?,
        );
        let elastic_coordinator = Arc::new(
            ElasticEpCoordinator::new(wave6.topology.dp_size.max(1), 1, 1024)
                .map_err(|e| Box::new(EngineError::invalid_request(e)))?,
        );
        let collective_rpc = Arc::new(
            CollectiveRpcDispatcher::new(
                wave6.topology.clone(),
                worker_pool.clone(),
                Some(allocator.clone()),
            )
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?,
        );

        let coords = wave6
            .topology
            .coords(0)
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        let tp_plan = TpShardingPlan::new(wave6.topology.tp_size, coords.tp_rank)
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        let pp_plan = PpStagePlan::for_stage(
            config.text_config.num_hidden_layers.max(1),
            wave6.topology.pp_size,
            coords.pp_rank,
            1,
        )
        .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        let ep_size = wave6.topology.ep_size();
        let ep_plan = EpDispatchPlan::new(
            config.text_config.num_routed_experts.max(1),
            ep_size,
            coords.ep_rank,
        )
        .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        let etp_plan = EtpPlan::new(
            config.text_config.num_routed_experts.max(1),
            config.text_config.intermediate_size.max(1),
            ep_size,
            wave6.topology.etp_size.max(1),
            coords.ep_rank,
            0,
        )
        .map_err(|e| Box::new(EngineError::invalid_request(e)))?;
        let cp_plan = CpRingPlan::new(wave6.topology.cp_size, coords.cp_rank)
            .map_err(|e| Box::new(EngineError::invalid_request(e)))?;

        let comm: Arc<dyn CollectiveComm> = if world_size <= 1 {
            Arc::new(SingleRankComm)
        } else {
            let _ = NcclComm::init_rank;
            let mut comms = SimulatedChannelComm::new_group(world_size)
                .map_err(|e| Box::new(EngineError::internal_cuda(e)))?;
            comms.remove(0)
        };

        let weights = Arc::new(InklingModelWeights::load_from_dir(
            &resolved_dir,
            lib,
            config.clone(),
            generation_config.clone(),
            tokenizer_meta.clone(),
            opts,
        )?);

        let healthy = Arc::new(AtomicBool::new(true));
        let dead_reason = Arc::new(Mutex::new(None));
        let profiler_active = Arc::new(AtomicBool::new(false));
        let profiler_ranges = Arc::new(AtomicU64::new(0));

        let (executor, kv_config, per_group_blocks) = InklingBatchExecutor::new(
            weights.clone(),
            &resolved_dir,
            opts,
            wave3,
            wave6,
            Some(lora_manager.clone()),
            allocator.clone(),
            collective_rpc.clone(),
            elastic_coordinator.clone(),
            worker_pool,
            multi_stream,
            comm,
            tp_plan,
            pp_plan,
            ep_plan,
            etp_plan,
            cp_plan,
            mm_encoder_cache.clone(),
            healthy.clone(),
            dead_reason.clone(),
        )?;

        let mut tmp_cfg = wave3.to_config(opts, weights.max_position_embeddings);
        tmp_cfg.enable_sleep_mode = wave6.enable_sleep_mode;
        let core_cfg = EngineCoreConfig::from_configs(&tmp_cfg, Some(&weights.config))?;
        let swap_store = if wave3.swap_space_bytes > 0 || wave3.kv_offloading_size_mib > 0 {
            Some(Arc::new(L2RamOffloadStore::from_config(&tmp_cfg)))
        } else {
            None
        };
        let kv_connector = {
            let cfg_clone = tmp_cfg.clone();
            if tokio::runtime::Handle::try_current().is_ok() {
                std::thread::spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| format!("kv_connector runtime: {}", e))?;
                    rt.block_on(build_kv_connector(&cfg_clone))
                        .map_err(|e| format!("build_kv_connector: {}", e))
                })
                .join()
                .map_err(|_| "kv_connector builder thread panicked".to_string())??
            } else {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                rt.block_on(build_kv_connector(&cfg_clone))
                    .map_err(|e| format!("build_kv_connector: {}", e))?
            }
        };

        let effective_max_model_len = core_cfg
            .scheduler
            .max_model_len
            .min(executor.max_model_len())
            .max(1);
        let dspark_enabled = executor.dspark.is_some() || executor.dflash2.is_some();
        let kv_block_tokens = executor.kv_block_tokens;

        let _kv_caps_guard = crate::inkling_engine::paged_kv::set_next_kv_manager_group_caps(
            executor.group_mappers.iter().map(|m| m.capacity).collect(),
        );
        let engine_core = EngineCore::spawn_with_lora(
            executor,
            core_cfg,
            kv_config,
            swap_store,
            kv_connector,
            Some(lora_manager.clone()),
        )?;
        drop(_kv_caps_guard);

        tracing::info!(
            eff_layers = weights.effective_layers(),
            num_passes = weights.num_passes,
            prefill_passes = weights.prefill_passes,
            vocab = weights.vocab_size,
            unpadded_vocab = weights.unpadded_vocab_size,
            kv_blocks = per_group_blocks,
            kv_block_tokens = kv_block_tokens,
            effective_max_model_len = effective_max_model_len,
            world_size = world_size,
            enable_lora = wave6.lora_config.enable_lora,
            enable_sleep_mode = wave6.enable_sleep_mode,
            load_secs = format!("{:.2}", t0.elapsed().as_secs_f64()),
            "InklingNativeEngine loaded"
        );

        Ok(Self {
            config: weights.config.clone(),
            vision_config,
            generation_config: weights.generation_config.clone(),
            tokenizer_meta: weights.tokenizer_meta.clone(),
            mtp_config: weights.mtp_config.clone(),
            vocab_size: weights.vocab_size,
            unpadded_vocab_size: weights.unpadded_vocab_size,
            max_position_embeddings: weights.max_position_embeddings,
            kv_block_tokens,
            eos_token_ids: weights.eos_token_ids.clone(),
            protect_special_from_id: weights.protect_special_from_id,
            num_passes: weights.num_passes,
            prefill_passes: weights.prefill_passes,
            loopcd_omega_max: weights.loopcd_omega_max,
            gate_rank: weights.gate_rank,
            max_kv_blocks: per_group_blocks,
            dspark_enabled,
            effective_max_model_len,
            weights,
            mm_encoder_cache,
            engine_core,
            healthy,
            dead_reason,
            profiler_active,
            profiler_dir: Mutex::new(None),
            profiler_ranges,
            lora_manager,
            collective_rpc,
            elastic_coordinator,
            topology: wave6.topology.clone(),
            enable_sleep_mode: wave6.enable_sleep_mode,
        })
    }

    // --- Public Introspection, EngineCore & Lifecycle Hooks ---

    pub fn engine_core(&self) -> &EngineCoreHandle {
        &self.engine_core
    }

    pub fn config(&self) -> &InklingConfig {
        &self.config
    }

    pub fn effective_vision_config(&self) -> &VisionConfig {
        &self.vision_config
    }

    pub fn mm_encoder_cache(&self) -> &SharedMmEncoderCache {
        &self.mm_encoder_cache
    }

    pub fn has_vision_tower(&self) -> bool {
        self.weights.vision_tower.is_some()
    }

    pub fn generation_config(&self) -> &GenerationConfig {
        &self.generation_config
    }

    pub fn tokenizer_meta(&self) -> Option<&TokenizerConfigMeta> {
        self.tokenizer_meta.as_ref()
    }

    pub fn default_sampling_params(&self) -> DefaultSamplingParams {
        self.generation_config.resolve_sampling_defaults()
    }

    pub fn eos_token_ids(&self) -> &[i32] {
        &self.eos_token_ids
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn unpadded_vocab_size(&self) -> usize {
        self.unpadded_vocab_size
    }

    pub fn effective_max_ctx(&self) -> usize {
        self.effective_max_model_len
    }

    pub fn max_model_len(&self) -> usize {
        self.effective_max_ctx()
    }

    pub fn model_metadata(&self) -> ModelMetadata {
        ModelMetadata {
            model_type: self.config.model_type.clone(),
            architectures: self.config.architectures.clone(),
            vocab_size: self.vocab_size,
            unpadded_vocab_size: self.unpadded_vocab_size,
            max_position_embeddings: self.max_position_embeddings,
            effective_max_model_len: self.effective_max_ctx(),
            kv_block_tokens: self.kv_block_tokens,
            max_kv_blocks: self.max_kv_blocks,
            eos_token_ids: self.eos_token_ids.clone(),
            num_hidden_layers: self.config.text_config.num_hidden_layers,
            effective_layers: self.config.effective_layers(),
            num_passes: self.num_passes,
            dspark_enabled: self.dspark_enabled,
        }
    }

    pub fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, EngineError> {
        encode_with_optional_bos(
            &self.weights.tokenizer,
            self.tokenizer_meta.as_ref(),
            text,
            add_special_tokens,
        )
    }

    pub fn detokenize(
        &self,
        token_ids: &[u32],
        skip_special_tokens: bool,
        spaces_between_special_tokens: Option<bool>,
        clean_up_tokenization_spaces: Option<bool>,
    ) -> Result<String, EngineError> {
        let detok = FastIncrementalDetokenizer::new(
            self.weights.tokenizer.clone(),
            DetokenizerConfig {
                skip_special_tokens,
                spaces_between_special_tokens: spaces_between_special_tokens
                    .unwrap_or(self.weights.default_spaces_between_special_tokens),
                clean_up_tokenization_spaces: clean_up_tokenization_spaces
                    .unwrap_or(self.weights.default_clean_up_tokenization_spaces),
                stop_strings: Vec::new(),
                include_stop_str_in_output: false,
            },
        );
        detok
            .decode_full(token_ids)
            .map_err(|e| EngineError::invalid_request(format!("invalid token_ids: {}", e)))
    }

    pub fn load_metrics(&self) -> EngineLoadMetrics {
        self.engine_core.load_metrics()
    }

    pub fn lora_manager(&self) -> Option<&SharedLoRAManager> {
        Some(&self.lora_manager)
    }

    pub fn collective_rpc_dispatcher(&self) -> Option<&Arc<CollectiveRpcDispatcher>> {
        Some(&self.collective_rpc)
    }

    pub fn elastic_coordinator(&self) -> Option<&Arc<ElasticEpCoordinator>> {
        Some(&self.elastic_coordinator)
    }

    pub fn topology(&self) -> &ParallelismTopology {
        &self.topology
    }

    pub fn sleep_mode_enabled(&self) -> bool {
        self.enable_sleep_mode
    }

    pub fn is_sleeping(&self) -> bool {
        self.engine_core.is_sleeping()
    }

    pub fn sleep_level(&self) -> Option<SleepLevel> {
        self.engine_core.sleep_level()
    }

    pub fn lora_metrics(&self) -> LoRAMetricsSnapshot {
        self.engine_core.lora_metrics()
    }

    pub async fn sleep(&self, level: SleepLevel) -> Result<SleepReport, EngineError> {
        if !self.enable_sleep_mode {
            return Err(EngineError::invalid_request(
                "sleep mode is disabled; start the engine with --enable-sleep-mode",
            )
            .with_code("sleep_mode_disabled"));
        }
        self.engine_core.sleep(level).await
    }

    pub async fn wake_up(&self, tags: Vec<String>) -> Result<WakeReport, EngineError> {
        self.engine_core.wake_up(tags).await
    }

    pub async fn collective_rpc(
        &self,
        method: impl Into<String>,
        args: Vec<serde_json::Value>,
        kwargs: serde_json::Map<String, serde_json::Value>,
    ) -> Result<CollectiveRpcResult, EngineError> {
        self.engine_core.collective_rpc(method, args, kwargs).await
    }

    pub async fn scale_elastic_ep(&self, new_dp_size: usize) -> Result<usize, EngineError> {
        self.engine_core.scale_elastic_ep(new_dp_size).await
    }

    pub async fn load_lora(
        &self,
        lora_name: impl Into<String>,
        lora_path: impl Into<std::path::PathBuf>,
        load_inplace: bool,
    ) -> Result<crate::inkling_engine::lora::LoRALoadResult, crate::inkling_engine::lora::LoRAError> {
        self.engine_core
            .load_lora(lora_name, lora_path, load_inplace)
            .await
    }

    pub async fn unload_lora(
        &self,
        lora_name: impl Into<String>,
    ) -> Result<u32, crate::inkling_engine::lora::LoRAError> {
        self.engine_core.unload_lora(lora_name).await
    }

    pub fn check_health(&self) -> bool {
        self.healthy.load(Ordering::Acquire) && self.engine_core.check_health()
    }

    pub fn mark_dead(&self, reason: impl Into<String>) {
        let r = reason.into();
        self.healthy.store(false, Ordering::Release);
        if let Ok(mut g) = self.dead_reason.lock() {
            if g.is_none() {
                *g = Some(r.clone());
            }
        }
        self.engine_core.mark_dead(r);
    }

    pub fn is_dead(&self) -> bool {
        !self.check_health()
    }

    pub fn dead_reason(&self) -> Option<String> {
        self.dead_reason
            .try_lock()
            .ok()
            .and_then(|g| g.clone())
            .or_else(|| self.engine_core.dead_reason())
    }

    pub fn reset_prefix_cache_blocking(&self) -> Result<usize, EngineError> {
        self.engine_core.reset_prefix_cache_blocking()
    }

    pub async fn reset_prefix_cache(&self) -> Result<usize, EngineError> {
        self.engine_core.reset_prefix_cache().await
    }

    pub fn attach_locality_index(&self, idx: Arc<KvLocalityIndex>) {
        self.engine_core.attach_locality_index(idx);
    }

    pub fn attach_priority_queue(&self, q: Arc<PriorityQueue>) {
        self.engine_core.attach_priority_queue(q);
    }

    pub fn start_profile(&self) -> Result<ProfileSessionStatus, EngineError> {
        self.start_profile_to_dir(None)
    }

    pub fn start_profile_to_dir(&self, dir: Option<&Path>) -> Result<ProfileSessionStatus, EngineError> {
        if let Some(d) = dir {
            std::fs::create_dir_all(d).map_err(|e| {
                EngineError::invalid_request(format!(
                    "invalid profiler_dir '{}': {}",
                    d.display(),
                    e
                ))
            })?;
            if let Ok(mut guard) = self.profiler_dir.lock() {
                *guard = Some(d.to_string_lossy().to_string());
            }
        }
        if !self.profiler_active.swap(true, Ordering::AcqRel) {
            let _ = self.weights.lib.nvtx.cuda_profiler_start();
            self.weights.lib.nvtx.nvtx_mark("spark_plug_profile_start");
        }
        Ok(self.profile_status())
    }

    pub fn stop_profile(&self) -> Result<ProfileSessionStatus, EngineError> {
        if self.profiler_active.swap(false, Ordering::AcqRel) {
            let _ = self.weights.lib.nvtx.cuda_profiler_stop();
            self.weights.lib.nvtx.nvtx_mark("spark_plug_profile_stop");
        }
        Ok(self.profile_status())
    }

    pub fn is_profiling(&self) -> bool {
        self.profiler_active.load(Ordering::Acquire)
    }

    pub fn profile_status(&self) -> ProfileSessionStatus {
        ProfileSessionStatus {
            active: self.is_profiling(),
            profiler_dir: self.profiler_dir.try_lock().ok().and_then(|g| g.clone()),
            nvtx_available: self.weights.lib.nvtx.has_nvtx(),
            cuda_profiler_available: self.weights.lib.nvtx.has_cuda_profiler(),
            ranges_recorded: self.profiler_ranges.load(Ordering::Relaxed),
        }
    }

    // --- Generation APIs ---

    pub fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, usize, f64, f64), String> {
        self.generate_with_sampling(prompt, max_tokens, SamplingParams::default())
    }

    pub fn generate_with_sampling(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<(String, usize, usize, f64, f64), String> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<NativeStreamEvent>();
        self.generate_streaming_with_sampling(prompt, max_tokens, sampling, tx);
        let mut text = String::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                NativeStreamEvent::Token(d) => text.push_str(&d),
                NativeStreamEvent::Reasoning(_) | NativeStreamEvent::ToolCall { .. } => {}
                NativeStreamEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    ttft_ms,
                    decode_tps,
                } => {
                    return Ok((text, prompt_tokens, completion_tokens, ttft_ms, decode_tps));
                }
                NativeStreamEvent::Error(e) => return Err(e),
            }
        }
        Err("engine closed without Done event".into())
    }

    pub fn generate_streaming(
        &self,
        prompt: &str,
        max_tokens: usize,
        tx: tokio::sync::mpsc::UnboundedSender<NativeStreamEvent>,
    ) {
        self.generate_streaming_with_sampling(prompt, max_tokens, SamplingParams::default(), tx);
    }

    pub fn generate_streaming_with_sampling(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampling: SamplingParams,
        tx: tokio::sync::mpsc::UnboundedSender<NativeStreamEvent>,
    ) {
        let req = EngineRequest {
            input: EngineInput::Prompt(prompt.to_string()),
            sampling: EngineSamplingParams {
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                seed: sampling.seed,
                max_tokens: max_tokens.max(1),
                tool_loop_guard: Some(self.weights.default_tool_loop_guard),
                enable_tool_parsing: self.weights.default_enable_auto_tool_choice,
                ..Default::default()
            },
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        let (eng_tx, mut eng_rx) = tokio::sync::mpsc::unbounded_channel::<EngineStreamEvent>();
        let _ = self.generate_request_streaming_with_meta(req, eng_tx);
        let mut bridge = StreamSink::Legacy(LegacyBridgeSink::new(tx));
        while let Ok(ev) = eng_rx.try_recv() {
            let _ = bridge.send_event(ev);
        }
    }

    pub fn generate_request(&self, req: EngineRequest) -> Result<EngineGenerateResult, EngineError> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<EngineStreamEvent>();
        let mut meta_rx = self.generate_request_streaming_with_meta(req, tx);

        let mut text = String::new();
        let mut reasoning = String::new();
        let mut logprobs = Vec::new();
        let mut prompt_logprobs = None;
        let mut tool_bufs: HashMap<usize, (String, String, String)> = HashMap::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                EngineStreamEvent::Reasoning(r) => reasoning.push_str(&r),
                EngineStreamEvent::Token(t) => text.push_str(&t),
                EngineStreamEvent::TokenLogprob(lp) => logprobs.push(lp),
                EngineStreamEvent::PromptLogprobs(plp) => prompt_logprobs = Some(plp),
                EngineStreamEvent::ToolCallStart { index, id, name } => {
                    tool_bufs.insert(index, (id, name, String::new()));
                }
                EngineStreamEvent::ToolCallArgsDelta {
                    index,
                    arguments_delta,
                } => {
                    if let Some(entry) = tool_bufs.get_mut(&index) {
                        entry.2.push_str(&arguments_delta);
                    }
                }
                EngineStreamEvent::ToolCallEnd { .. } => {}
                EngineStreamEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    cumulative_logprob,
                    ttft_ms,
                    decode_tps,
                    finish_reason,
                    stop_reason,
                    prompt_token_ids,
                    output_token_ids,
                } => {
                    let meta = meta_rx.try_recv().unwrap_or_default();
                    let mut keys: Vec<usize> = tool_bufs.keys().copied().collect();
                    keys.sort_unstable();
                    let tool_calls = keys
                        .into_iter()
                        .filter_map(|k| tool_bufs.remove(&k))
                        .map(|(id, name, arguments)| ParsedToolCall {
                            id,
                            name,
                            arguments,
                        })
                        .collect();
                    return Ok(EngineGenerateResult {
                        text,
                        reasoning,
                        tool_calls,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        cumulative_logprob,
                        ttft_ms,
                        decode_tps,
                        finish_reason,
                        stop_reason,
                        prompt_token_ids,
                        output_token_ids,
                        logprobs,
                        prompt_logprobs,
                        prefill_ms: meta.prefill_ms,
                        decode_ms: meta.decode_ms,
                        inference_ms: meta.inference_ms,
                        spec_draft_tokens: meta.spec_draft_tokens,
                        spec_accepted_tokens: meta.spec_accepted_tokens,
                        spec_accepted_per_pos: meta.spec_accepted_per_pos,
                        iteration_tokens: meta.iteration_tokens,
                    });
                }
                EngineStreamEvent::Error(e) => return Err(e),
            }
        }
        Err(EngineError::internal_cuda(
            "engine closed without Done event",
        ))
    }

    pub fn generate_request_streaming(
        &self,
        req: EngineRequest,
        tx: tokio::sync::mpsc::UnboundedSender<EngineStreamEvent>,
    ) {
        let _ = self.generate_request_streaming_with_meta(req, tx);
    }

    pub async fn submit_choices_streaming(
        &self,
        sub: EngineCoreSubmission,
    ) -> Result<u64, EngineError> {
        if !self.check_health() {
            let reason = self
                .dead_reason()
                .unwrap_or_else(|| "engine marked dead".into());
            return Err(EngineError::engine_dead(reason));
        }
        self.engine_core.submit(sub).await
    }

    pub fn abort_request(&self, req_id: u64) {
        self.engine_core.abort(req_id);
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn generate_choices(
        &self,
        base_req: EngineRequest,
        n: usize,
        best_of: Option<usize>,
        use_beam_search: bool,
        beam_width: usize,
        length_penalty: f32,
        early_stopping: bool,
        priority: Priority,
        tenant: Option<String>,
        cache_salt: Option<String>,
    ) -> Result<Vec<EngineGenerateResult>, EngineError> {
        self.generate_choices_with_lora(
            base_req,
            n,
            best_of,
            use_beam_search,
            beam_width,
            length_penalty,
            early_stopping,
            priority,
            tenant,
            cache_salt,
            0,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn generate_choices_with_lora(
        &self,
        base_req: EngineRequest,
        n: usize,
        best_of: Option<usize>,
        use_beam_search: bool,
        beam_width: usize,
        length_penalty: f32,
        early_stopping: bool,
        priority: Priority,
        tenant: Option<String>,
        cache_salt: Option<String>,
        lora_int_id: u32,
        lora_name: Option<String>,
    ) -> Result<Vec<EngineGenerateResult>, EngineError> {
        if !self.check_health() {
            let reason = self
                .dead_reason()
                .unwrap_or_else(|| "engine marked dead".into());
            return Err(EngineError::engine_dead(reason));
        }
        let n = n.max(1);
        let eff_best_of = if use_beam_search {
            n
        } else {
            best_of.unwrap_or(n).max(n)
        };
        let sink_count = eff_best_of;
        let return_token_ids = base_req.sampling.return_token_ids;
        let mut choice_sinks = Vec::with_capacity(sink_count);
        let mut receivers = Vec::with_capacity(sink_count);
        for _ in 0..sink_count {
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            let (mtx, mrx) = tokio::sync::oneshot::channel();
            choice_sinks.push(ChoiceSink::engine(tx, Some(mtx)));
            receivers.push((rx, mrx));
        }
        let sub = EngineCoreSubmission {
            req: base_req,
            n,
            best_of: Some(eff_best_of),
            use_beam_search,
            beam_width: beam_width.max(1),
            length_penalty,
            early_stopping,
            priority,
            tenant,
            cache_salt,
            lora_int_id,
            lora_name,
            choice_sinks,
        };
        let req_id = self.engine_core.submit(sub).await?;
        let dead_msg = self.dead_reason();
        let futs = receivers.into_iter().map(|(rx, mrx)| {
            let dm = dead_msg.clone();
            async move { collect_stream_to_result(rx, mrx, return_token_ids, dm).await }
        });
        let joined = futures_util::future::join_all(futs).await;
        let mut out = Vec::with_capacity(joined.len());
        for res in joined {
            match res {
                Ok(r) => out.push(r),
                Err(e) => {
                    self.engine_core.abort(req_id);
                    return Err(e);
                }
            }
        }
        if !use_beam_search && eff_best_of > n {
            out.sort_by(|a, b| b.cumulative_logprob.total_cmp(&a.cumulative_logprob));
            out.truncate(n);
        }
        Ok(out)
    }

    pub fn generate_request_streaming_with_meta(
        &self,
        req: EngineRequest,
        tx: tokio::sync::mpsc::UnboundedSender<EngineStreamEvent>,
    ) -> tokio::sync::oneshot::Receiver<EngineTimingSummary> {
        let (out_tx, out_rx) = tokio::sync::oneshot::channel();
        if !self.check_health() {
            let reason = self
                .dead_reason()
                .unwrap_or_else(|| "engine marked dead".into());
            let _ = tx.send(EngineStreamEvent::Error(EngineError::engine_dead(reason)));
            return out_rx;
        }
        let err_tx = tx.clone();
        let (inner_tx, inner_rx) = tokio::sync::oneshot::channel();
        let sub = EngineCoreSubmission::single(req, ChoiceSink::engine(tx, Some(inner_tx)));
        match self.engine_core.submit_blocking(sub) {
            Ok(_) => {
                if let Ok(timing) = inner_rx.blocking_recv() {
                    let _ = out_tx.send(timing);
                }
            }
            Err(e) => {
                let _ = err_tx.send(EngineStreamEvent::Error(e));
            }
        }
        out_rx
    }

    pub fn dump_dspark_dataset(
        &self,
        prompts: &[String],
        max_tokens: usize,
        out_path: &Path,
    ) -> Result<(usize, usize), String> {
        use std::io::{Seek, SeekFrom, Write};
        let mut file = std::fs::File::create(out_path)
            .map_err(|e| format!("create {:?}: {}", out_path, e))?;
        let h_usize = self.config.text_config.hidden_size;
        let max_ctx = self.effective_max_ctx();

        file.write_all(&0u32.to_le_bytes())
            .map_err(|e| e.to_string())?;
        let mut n_seqs = 0u32;
        let mut total_toks = 0usize;

        for (p_idx, prompt) in prompts.iter().enumerate() {
            let prompt_ids_u32 = self
                .tokenize(prompt.as_str(), true)
                .map_err(|e| format!("tokenize: {}", e))?;
            if prompt_ids_u32.is_empty() || prompt_ids_u32.len() + max_tokens + 4 >= max_ctx {
                continue;
            }
            let res = self
                .generate_request(EngineRequest {
                    input: EngineInput::TokenIds(prompt_ids_u32.clone()),
                    sampling: EngineSamplingParams {
                        max_tokens,
                        return_token_ids: true,
                        enable_tool_parsing: false,
                        ..Default::default()
                    },
                    start_in_text: None,
            start_in_thinking: None,
                    cancel: None,
                })
                .map_err(|e| format!("generate_request: {}", e))?;

            let mut full_ids: Vec<i32> = prompt_ids_u32.iter().map(|&u| u as i32).collect();
            if let Some(out_ids) = res.output_token_ids {
                for id in out_ids {
                    full_ids.push(id as i32);
                }
            }
            let seq_len = full_ids.len();
            let aux_host: [Vec<u8>; 4] = [
                vec![0u8; seq_len * h_usize * 2],
                vec![0u8; seq_len * h_usize * 2],
                vec![0u8; seq_len * h_usize * 2],
                vec![0u8; seq_len * h_usize * 2],
            ];

            file.write_all(&(seq_len as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            file.write_all(&(prompt_ids_u32.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            let id_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(full_ids.as_ptr() as *const u8, seq_len * 4)
            };
            file.write_all(id_bytes).map_err(|e| e.to_string())?;
            for a in 0..4 {
                file.write_all(&aux_host[a]).map_err(|e| e.to_string())?;
            }
            n_seqs += 1;
            total_toks += seq_len;
            if (p_idx + 1) % 10 == 0 {
                tracing::info!(
                    done = p_idx + 1,
                    total = prompts.len(),
                    total_toks = total_toks,
                    "Dumped DSpark trajectories"
                );
            }
        }
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        file.write_all(&n_seqs.to_le_bytes())
            .map_err(|e| e.to_string())?;
        Ok((n_seqs as usize, total_toks))
    }
}

pub async fn collect_stream_to_result(
    mut rx: tokio::sync::mpsc::UnboundedReceiver<EngineStreamEvent>,
    mrx: tokio::sync::oneshot::Receiver<EngineTimingSummary>,
    return_token_ids: bool,
    dead_reason: Option<String>,
) -> Result<EngineGenerateResult, EngineError> {
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut logprobs: Vec<DecodedTokenLogprob> = Vec::new();
    let mut prompt_logprobs: Option<Vec<Option<DecodedPromptLogprobEntry>>> = None;
    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    let mut active_tools: HashMap<usize, (String, String, String)> = HashMap::new();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut cached_tokens = 0usize;
    let mut cumulative_logprob = 0.0f64;
    let mut ttft_ms = 0.0f64;
    let mut decode_tps = 0.0f64;
    let mut finish_reason = FinishReason::Stop;
    let mut stop_reason = None;
    let mut prompt_token_ids = None;
    let mut output_token_ids = None;
    let mut saw_done = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineStreamEvent::Reasoning(r) => reasoning.push_str(&r),
            EngineStreamEvent::Token(t) => text.push_str(&t),
            EngineStreamEvent::TokenLogprob(lp) => logprobs.push(lp),
            EngineStreamEvent::PromptLogprobs(plp) => prompt_logprobs = Some(plp),
            EngineStreamEvent::ToolCallStart { index, id, name } => {
                active_tools.insert(index, (id, name, String::new()));
            }
            EngineStreamEvent::ToolCallArgsDelta {
                index,
                arguments_delta,
            } => {
                if let Some(entry) = active_tools.get_mut(&index) {
                    entry.2.push_str(&arguments_delta);
                }
            }
            EngineStreamEvent::ToolCallEnd { index } => {
                if let Some((id, name, arguments)) = active_tools.remove(&index) {
                    tool_calls.push(ParsedToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }
            EngineStreamEvent::Done {
                prompt_tokens: pt,
                completion_tokens: ct,
                cached_tokens: ctok,
                cumulative_logprob: clp,
                ttft_ms: ttft,
                decode_tps: tps,
                finish_reason: fr,
                stop_reason: sr,
                prompt_token_ids: pids,
                output_token_ids: oids,
            } => {
                prompt_tokens = pt;
                completion_tokens = ct;
                cached_tokens = ctok;
                cumulative_logprob = clp;
                ttft_ms = ttft;
                decode_tps = tps;
                finish_reason = fr;
                stop_reason = sr;
                prompt_token_ids = pids;
                output_token_ids = oids;
                saw_done = true;
                break;
            }
            EngineStreamEvent::Error(e) => return Err(e),
        }
    }
    if !saw_done {
        let reason = dead_reason.unwrap_or_else(|| "EngineCore stream closed before Done".to_string());
        return Err(EngineError::engine_dead(reason));
    }
    let timing = mrx.await.unwrap_or_default();
    Ok(EngineGenerateResult {
        text,
        reasoning,
        tool_calls,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        cumulative_logprob,
        ttft_ms,
        decode_tps,
        finish_reason,
        stop_reason,
        prompt_token_ids: if return_token_ids {
            prompt_token_ids
        } else {
            None
        },
        output_token_ids: if return_token_ids {
            output_token_ids
        } else {
            None
        },
        logprobs,
        prompt_logprobs,
        prefill_ms: timing.prefill_ms,
        decode_ms: timing.decode_ms,
        inference_ms: timing.inference_ms,
        spec_draft_tokens: timing.spec_draft_tokens,
        spec_accepted_tokens: timing.spec_accepted_tokens,
        spec_accepted_per_pos: timing.spec_accepted_per_pos,
        iteration_tokens: timing.iteration_tokens,
    })
}

// ============================================================================
// Non-Native Stubs (#[cfg(not(feature = "native"))])
// ============================================================================

#[cfg(not(feature = "native"))]
pub struct InklingNativeEngine;

#[cfg(not(feature = "native"))]
impl InklingNativeEngine {
    pub fn load(
        _model_dir: &Path,
        _kernels_so: &Path,
        _max_kv_blocks: usize,
        _num_passes_override: Option<usize>,
        _prefill_passes_override: Option<usize>,
        _enable_dspark: bool,
        _loopcd_omega_max: f32,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Err("InklingNativeEngine requires building with `--features native`".into())
    }

    pub fn load_with_options(
        _model_id_or_path: &str,
        _kernels_so: &Path,
        _opts: &InklingEngineOptions,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Err(Box::new(EngineError::unavailable(
            "InklingNativeEngine requires building with `--features native`",
        )))
    }

    pub fn load_with_wave3_options(
        _model_id_or_path: &str,
        _kernels_so: &Path,
        _opts: &InklingEngineOptions,
        _wave3: &InklingWave3Options,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Err(Box::new(EngineError::unavailable(
            "InklingNativeEngine requires building with `--features native`",
        )))
    }

    pub fn load_with_wave6_options(
        _model_id_or_path: &str,
        _kernels_so: &Path,
        _opts: &InklingEngineOptions,
        _wave3: &InklingWave3Options,
        _wave6: &InklingWave6Options,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Err(Box::new(EngineError::unavailable(
            "InklingNativeEngine requires building with `--features native`",
        )))
    }

    pub fn load_from_config(
        _model_id_or_path: &str,
        _kernels_so: &Path,
        _opts: &InklingEngineOptions,
        _cfg: &crate::config::Config,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Err(Box::new(EngineError::unavailable(
            "InklingNativeEngine requires building with `--features native`",
        )))
    }

    pub fn config(&self) -> &InklingConfig {
        static DEFAULT_CFG: std::sync::OnceLock<InklingConfig> = std::sync::OnceLock::new();
        DEFAULT_CFG.get_or_init(|| InklingConfig {
            model_type: String::new(),
            architectures: Vec::new(),
            text_config: Default::default(),
            mtp_config: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_config: None,
            vision_config: None,
        })
    }

    pub fn effective_vision_config(&self) -> &VisionConfig {
        static DEFAULT_VC: std::sync::OnceLock<VisionConfig> = std::sync::OnceLock::new();
        DEFAULT_VC.get_or_init(VisionConfig::default)
    }

    pub fn mm_encoder_cache(&self) -> &SharedMmEncoderCache {
        static DEFAULT_CACHE: std::sync::OnceLock<SharedMmEncoderCache> =
            std::sync::OnceLock::new();
        DEFAULT_CACHE.get_or_init(new_shared_mm_encoder_cache)
    }

    pub fn has_vision_tower(&self) -> bool {
        false
    }

    pub fn generation_config(&self) -> &GenerationConfig {
        static DEFAULT_GEN: std::sync::OnceLock<GenerationConfig> = std::sync::OnceLock::new();
        DEFAULT_GEN.get_or_init(GenerationConfig::vllm_default)
    }

    pub fn tokenizer_meta(&self) -> Option<&TokenizerConfigMeta> {
        None
    }

    pub fn default_sampling_params(&self) -> DefaultSamplingParams {
        DefaultSamplingParams::default()
    }

    pub fn eos_token_ids(&self) -> &[i32] {
        &[]
    }

    pub fn vocab_size(&self) -> usize {
        0
    }

    pub fn unpadded_vocab_size(&self) -> usize {
        0
    }

    pub fn max_model_len(&self) -> usize {
        0
    }

    pub fn model_metadata(&self) -> ModelMetadata {
        ModelMetadata {
            model_type: String::new(),
            architectures: Vec::new(),
            vocab_size: 0,
            unpadded_vocab_size: 0,
            max_position_embeddings: 0,
            effective_max_model_len: 0,
            kv_block_tokens: 16,
            max_kv_blocks: 0,
            eos_token_ids: Vec::new(),
            num_hidden_layers: 0,
            effective_layers: 0,
            num_passes: 0,
            dspark_enabled: false,
        }
    }

    pub fn tokenize(
        &self,
        _text: &str,
        _add_special_tokens: bool,
    ) -> Result<Vec<u32>, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub fn detokenize(
        &self,
        _token_ids: &[u32],
        _skip_special_tokens: bool,
        _spaces_between_special_tokens: Option<bool>,
        _clean_up_tokenization_spaces: Option<bool>,
    ) -> Result<String, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub fn load_metrics(&self) -> EngineLoadMetrics {
        EngineLoadMetrics::default()
    }

    pub fn lora_manager(&self) -> Option<&SharedLoRAManager> {
        None
    }

    pub fn collective_rpc_dispatcher(&self) -> Option<&Arc<CollectiveRpcDispatcher>> {
        None
    }

    pub fn elastic_coordinator(&self) -> Option<&Arc<ElasticEpCoordinator>> {
        None
    }

    pub fn sleep_mode_enabled(&self) -> bool {
        false
    }

    pub fn is_sleeping(&self) -> bool {
        false
    }

    pub fn sleep_level(&self) -> Option<SleepLevel> {
        None
    }

    pub fn lora_metrics(&self) -> LoRAMetricsSnapshot {
        LoRAMetricsSnapshot::default()
    }

    pub async fn sleep(&self, _level: SleepLevel) -> Result<SleepReport, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub async fn wake_up(&self, _tags: Vec<String>) -> Result<WakeReport, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub async fn collective_rpc(
        &self,
        _method: impl Into<String>,
        _args: Vec<serde_json::Value>,
        _kwargs: serde_json::Map<String, serde_json::Value>,
    ) -> Result<crate::inkling_engine::distributed::CollectiveRpcResult, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub async fn scale_elastic_ep(&self, _new_dp_size: usize) -> Result<usize, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub async fn load_lora(
        &self,
        _lora_name: impl Into<String>,
        _lora_path: impl Into<std::path::PathBuf>,
        _load_inplace: bool,
    ) -> Result<crate::inkling_engine::lora::LoRALoadResult, crate::inkling_engine::lora::LoRAError> {
        Err(crate::inkling_engine::lora::LoRAError::InvalidConfig(
            "InklingNativeEngine requires `--features native`".into(),
        ))
    }

    pub async fn unload_lora(
        &self,
        _lora_name: impl Into<String>,
    ) -> Result<u32, crate::inkling_engine::lora::LoRAError> {
        Err(crate::inkling_engine::lora::LoRAError::InvalidConfig(
            "InklingNativeEngine requires `--features native`".into(),
        ))
    }

    pub fn check_health(&self) -> bool {
        false
    }

    pub fn mark_dead(&self, _reason: impl Into<String>) {}

    pub fn is_dead(&self) -> bool {
        true
    }

    pub fn dead_reason(&self) -> Option<String> {
        Some("InklingNativeEngine requires `--features native`".into())
    }

    pub fn reset_prefix_cache_blocking(&self) -> Result<usize, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub async fn reset_prefix_cache(&self) -> Result<usize, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub fn attach_locality_index(&self, _idx: Arc<KvLocalityIndex>) {}

    pub fn attach_priority_queue(&self, _q: Arc<PriorityQueue>) {}

    pub fn start_profile(&self) -> Result<ProfileSessionStatus, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub fn start_profile_to_dir(
        &self,
        _dir: Option<&Path>,
    ) -> Result<ProfileSessionStatus, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub fn stop_profile(&self) -> Result<ProfileSessionStatus, EngineError> {
        Ok(ProfileSessionStatus::default())
    }

    pub fn is_profiling(&self) -> bool {
        false
    }

    pub fn profile_status(&self) -> ProfileSessionStatus {
        ProfileSessionStatus::default()
    }

    pub fn generate(
        &self,
        _prompt: &str,
        _max_tokens: usize,
    ) -> Result<(String, usize, usize, f64, f64), String> {
        Err("InklingNativeEngine requires `--features native`".into())
    }

    pub fn generate_with_sampling(
        &self,
        _prompt: &str,
        _max_tokens: usize,
        _sampling: SamplingParams,
    ) -> Result<(String, usize, usize, f64, f64), String> {
        Err("InklingNativeEngine requires `--features native`".into())
    }

    pub fn generate_streaming(
        &self,
        _prompt: &str,
        _max_tokens: usize,
        tx: tokio::sync::mpsc::UnboundedSender<NativeStreamEvent>,
    ) {
        let _ = tx.send(NativeStreamEvent::Error(
            "InklingNativeEngine requires `--features native`".into(),
        ));
    }

    pub fn generate_streaming_with_sampling(
        &self,
        _prompt: &str,
        _max_tokens: usize,
        _sampling: SamplingParams,
        tx: tokio::sync::mpsc::UnboundedSender<NativeStreamEvent>,
    ) {
        let _ = tx.send(NativeStreamEvent::Error(
            "InklingNativeEngine requires `--features native`".into(),
        ));
    }

    pub fn generate_request(
        &self,
        _req: EngineRequest,
    ) -> Result<EngineGenerateResult, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub fn generate_request_streaming(
        &self,
        _req: EngineRequest,
        tx: tokio::sync::mpsc::UnboundedSender<EngineStreamEvent>,
    ) {
        let _ = tx.send(EngineStreamEvent::Error(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        )));
    }

    pub async fn submit_choices_streaming(
        &self,
        _sub: EngineCoreSubmission,
    ) -> Result<u64, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub fn abort_request(&self, _req_id: u64) {}

    #[allow(clippy::too_many_arguments)]
    pub async fn generate_choices(
        &self,
        _base_req: EngineRequest,
        _n: usize,
        _best_of: Option<usize>,
        _use_beam_search: bool,
        _beam_width: usize,
        _length_penalty: f32,
        _early_stopping: bool,
        _priority: Priority,
        _tenant: Option<String>,
        _cache_salt: Option<String>,
    ) -> Result<Vec<EngineGenerateResult>, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn generate_choices_with_lora(
        &self,
        _base_req: EngineRequest,
        _n: usize,
        _best_of: Option<usize>,
        _use_beam_search: bool,
        _beam_width: usize,
        _length_penalty: f32,
        _early_stopping: bool,
        _priority: Priority,
        _tenant: Option<String>,
        _cache_salt: Option<String>,
        _lora_int_id: u32,
        _lora_name: Option<String>,
    ) -> Result<Vec<EngineGenerateResult>, EngineError> {
        Err(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        ))
    }

    pub fn generate_request_streaming_with_meta(
        &self,
        _req: EngineRequest,
        tx: tokio::sync::mpsc::UnboundedSender<EngineStreamEvent>,
    ) -> tokio::sync::oneshot::Receiver<EngineTimingSummary> {
        let (_mtx, mrx) = tokio::sync::oneshot::channel();
        let _ = tx.send(EngineStreamEvent::Error(EngineError::unavailable(
            "InklingNativeEngine requires `--features native`",
        )));
        mrx
    }

    pub fn dump_dspark_dataset(
        &self,
        _prompts: &[String],
        _max_tokens: usize,
        _out_path: &Path,
    ) -> Result<(usize, usize), String> {
        Err("InklingNativeEngine requires `--features native`".into())
    }
}

