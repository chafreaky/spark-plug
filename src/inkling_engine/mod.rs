pub mod attention;
pub mod autotuner;
pub mod config;
pub mod detokenizer;
pub mod distributed;
pub mod dspark;
pub mod engine_core;
pub mod ffi;
pub mod guided;
pub mod kv_connector;
pub mod lora;
pub mod moe;
pub mod paged_kv;
pub mod quantization;
pub mod runner;
pub mod wide_drafter;
pub mod safetensors_loader;
pub mod sampler;
pub mod scheduler;
pub mod vision;

pub use attention::{
    attention_token_cpu_reference_f32, cascade_merge_states_cpu_f32, kv_dtype_to_gpu_kind,
    AttentionBackend, AttentionDispatchPlan, AttentionKernelCaps, AttnParamsGpu, DynamicFlashInfer,
    RopeConfig, RopeConfigGpu, RopeScheme,
};
pub use moe::{
    fp8_blockwise_128_gemm_cpu, fp8_blockwise_quant_128x128_cpu, fp8_scaled_mm_cpu,
    max_padded_tokens, moe_align_block_size_cpu, moe_align_workspace_i32s, moe_permute_cpu,
    moe_unpermute_reduce_cpu, mxfp8_gemm_cpu, nvfp4_gemm_cpu, scaled_fp4_quant_cpu,
    scaled_fp8_quant_cpu, scaled_mxfp8_quant_cpu, topk_router_cpu, GemmEpilogue, LinearQuantKind,
    MoeAlgo, MoeDispatchPlan, MoeKernelCaps, RouterConfig, RouterNormKind, VocabParallelSpec,
};
#[cfg(feature = "native")]
pub use moe::{ParallelLMHead, QuantizedLinearWeight};
pub use autotuner::{
    AutotuneBackend, AutotuneDtype, AutotuneEntry, AutotuneKey, AutotunerCache, KernelSchedule,
    OpKind,
};
pub use config::{
    KvCacheDtype, KvTransferConfig, LoRAConfig, LoRADtype, LoRAModuleSpec, PrefixHashAlgo,
    SpeculativeCliConfig, VisionConfig,
};
pub use lora::{
    compute_dora_row_scales_f32, lora_embed_add_cpu_f32, moe_lora_cpu_f32,
    parse_peft_tensor_name, parse_safetensors_slice, punica_bgmv_cpu_f32, punica_sgmv_cpu_f32,
    weight_dtype_to_gpu_code, InMemoryLoRAPayload, InMemoryLoRATensor, LoRAAdapterData,
    LoRACacheManager, LoRACacheStats, LoRAError, LoRALoadResult, LoRAManager, LoRAMetricsSnapshot,
    LoRAModelEntry, LoRAModuleKey, LoRAProjection, LoRARequest, LoRATensorPair, LoRATensorRole,
    PeftAdapterConfig, PunicaBatchPlan, SharedLoRAManager,
};
pub use vision::{
    build_interleaved_mrope_positions, decode_and_validate_image, decode_data_image_uri,
    fetch_image_bytes_ssrf_safe, fetch_image_bytes_ssrf_safe_with_hop_validator,
    new_shared_mm_encoder_cache, parse_and_validate_mm_processor_kwargs, preprocess_image,
    resize_and_normalize_chw, select_best_resolution, MmCacheKey, MmCacheStats, MmCachedEntry,
    MmEncodedArtifact, MmEncoderCache, MmEncoderTpMode, MmItemSpec, MmLimitConfig,
    MmProcessorKwargs, MmPromptLayout, PreprocessedImage, SharedMmEncoderCache, VisionFetchConfig,
};
pub use quantization::{
    ActivationScheme, LayerQuantScheme, QuantCliMode, QuantConfigSource, QuantMethod,
    QuantizationConfig, ScaleGranularity, SwizzleFormat,
};
pub use safetensors_loader::{
    preflight_inkling_model_dir, LoadFormat, UnifiedTensorData, UnifiedTensorMeta,
    UnifiedWeightReader, WeightDtype,
};
#[cfg(feature = "native")]
pub use guided::build_hf_tok_env;
pub use guided::{
    build_mock_tok_env, create_parser_factory, parse_guided_config, validate_guided_request,
    validate_guided_request_with_id, GuidedDecodingConfig, GuidedMatcher, GuidedSession,
    GuidedSpecialTokens, StructuralTagItem, StructuralTagSpec, ToolChoiceMode, ToolSchemaDef,
};
pub use engine_core::{
    BatchExecError, BatchExecutor, ChoiceSink, EngineCore, EngineCoreCmd, EngineCoreConfig,
    EngineCoreHandle, EngineCoreSubmission, OutputProcessor,
};
pub use kv_connector::{
    build_kv_connector, CompositeKVConnector, InProcessPdHub, KVConnector, KvBlockPayload,
    KvConnectorError, KvConnectorStats, KvFuture, KvLoadRequest, KvLoadResult, KvRole,
    KvSaveRequest, KvSaveResult, KvTierSource, KvTransferHandle, KvTransferStatus,
    L2RamOffloadStore, L3NvmeOffloadStore, OffloadingConnector, PDDisaggConnector,
    SwapBlockRecord, NVME_SECTOR_ALIGN,
};
pub use paged_kv::{
    compute_kv_blocks_from_vram, compute_prompt_block_hashes_with_mm,
    compute_unified_pages_from_vram, effective_block_extra, BlockHash, BlockHashExtra, BlockHashKey,
    CowCopyOp, ForkDivergenceMeta, FreeKVCacheBlockQueue, KVCacheConfig, KVCacheManager,
    KvAllocationOutcome, KvCacheError, KvCacheGroupSpec, KvCacheManagerStats, KvGroupKind,
    KvScaleGranularity, KvScaleManager, KvScaleMode, LogicalBlockId, MmBlockHashSpan,
    PhysicalPageId, PrefixMatchResult, UnifiedPagePool, VramKvBudget,
    KV_BLOCK_TOKENS, NULL_BLOCK_ID,
};
pub use scheduler::{
    BeamHypothesis, BeamSearchParams, BlockTableDelta, CompletedSequenceOutput, ConvStateOp,
    MmEmbedSpan, ModelStepOutput, PostStepSlotOp, PreemptionMode, PreemptionOp, RequestId,
    ScheduledBatch, ScheduledDecodeSeq, ScheduledPrefillChunk, ScheduledSeqEntry, Scheduler,
    SchedulerConfig, SchedulerRequest, SchedulerStats, SchedulerStepReport, SeqStepOutput,
    SequenceGroup, SequenceState, SequenceStatus, SwapTransferOp, VarlenPrefillDescriptors,
    BatchStepOutput,
};
pub use ffi::{
    BlockTableDeltaGpu, CuMemAccessDescGpu, CuMemAllocationPropGpu, DynamicCudaDriver,
    DynamicNccl, GpuArchInfo, NcclUniqueIdRaw, P2pAllReduceDescGpu, PunicaBatchDescGpu,
    SampleParamsGpu, SpecVerifySeqGpu,
};
pub use distributed::{
    query_cuda_device_count, validate_native_device, CollectiveComm, CollectiveRpcDispatcher,
    CollectiveRpcHandler, CollectiveRpcResult, CpRingPlan, CuMemAllocator, CuMemAllocatorStats,
    DistributedBackend, ElasticEpCoordinator, ElasticScalePlan, ElasticWorkerMember,
    EpDispatchPlan, EtpPlan, MultiNodeCoordinator, MultiStreamCoordinator, NativeDeviceSpec,
    NcclComm, P2pNvlinkComm, ParallelismTopology, PpStagePlan, RankCoords, ReduceOp,
    SimulatedChannelComm, SingleRankComm, SleepLevel, SleepReport, TpShardingPlan, WakeReport,
    WorkerExecutionPool, WorkerLaunchSpec,
};
#[cfg(feature = "native")]
pub use dspark::{DSpark7Drafter, DSparkGraphExec};
pub use dspark::{
    apply_loopcd_contrast_f32, execute_kv_rollback, DSparkDimensions, DraftDistribution,
    DynamicDraftPolicy, LoopCdContrastSpec, NgramProposer, RejectionOutcome, RejectionSampler,
    RejectionVerifyInput, SpecMethod, SpeculativeConfig, SpeculativeRollbackPlan,
    SPEC_RESIDUAL_SEED_SALT,
};
#[cfg(feature = "native")]
pub use sampler::tokenize_bad_words;
pub use sampler::{
    bf16_to_f32, compute_logprobs_f32, compute_prompt_logprobs_f32, f32_to_bf16, mix_step_seed,
    rng_uniform_f32, rng_uniform_f64, sample_batch_f32_cpu, sample_f32_cpu, splitmix64,
    splitmix64_avalanche, AllowedTokenIdsProcessor, BadWordsMatcher, BadWordsProcessor,
    BadWordsState, BatchLogitMods, ExtendedSamplingParams, GuidedBitmaskProcessor,
    LogitBiasProcessor, LogitMaskBuffer, LogitsBatchContext, LogitsBatchEntry, LogitsProcessor,
    LogitsProcessorPipeline, LogprobsResult, LoopCdProcessor, MaxThinkingTokensProcessor,
    MinTokensProcessor, PenaltyTracker, SpecialTokenGuard, StepLogitMod, TokenLogprobResult,
    TopLogprobEntry, BF16_MASK_NEG_INF, BF16_NEG_INF,
};
#[cfg(feature = "native")]
pub use runner::InklingBatchExecutor;
pub use runner::{
    DecodedPromptLogprobEntry, DecodedTokenLogprob, DecodedTopLogprob, InklingWave3Options,
};

use std::fmt;

/// Structured engine error (#46) for deterministic HTTP status classification
/// (`PromptTooLong` -> 400, `InvalidRequest` -> 400, `NotFound` -> 404,
/// `RateLimited` -> 429, `Timeout` -> 504, `Unavailable` -> 503,
/// `InternalCudaError` -> 500).
///
/// Display formatting intentionally matches `crate::error::ApiError::classify_engine_error`
/// patterns while preserving structured fields for M1.3 `downcast_ref::<EngineError>()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    PromptTooLong {
        prompt_tokens: usize,
        max_tokens: usize,
        message: String,
    },
    InvalidRequest {
        param: Option<String>,
        code: Option<String>,
        message: String,
    },
    NotFound {
        message: String,
    },
    RateLimited {
        message: String,
    },
    Timeout {
        message: String,
    },
    Unavailable {
        message: String,
    },
    InternalCudaError {
        message: String,
    },
}

impl EngineError {
    pub fn prompt_too_long(
        prompt_tokens: usize,
        max_tokens: usize,
        message: impl Into<String>,
    ) -> Self {
        Self::PromptTooLong {
            prompt_tokens,
            max_tokens,
            message: message.into(),
        }
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::InvalidRequest {
            param: None,
            code: None,
            message: message.into(),
        }
    }

    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        if let Self::InvalidRequest { param: p, .. } = &mut self {
            *p = Some(param.into());
        }
        self
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        if let Self::InvalidRequest { code: c, .. } = &mut self {
            *c = Some(code.into());
        }
        self
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::NotFound {
            message: message.into(),
        }
    }

    pub fn rate_limited(message: impl Into<String>) -> Self {
        Self::RateLimited {
            message: message.into(),
        }
    }

    pub fn timeout(message: impl Into<String>) -> Self {
        Self::Timeout {
            message: message.into(),
        }
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::Unavailable {
            message: message.into(),
        }
    }

    pub fn internal_cuda(message: impl Into<String>) -> Self {
        Self::InternalCudaError {
            message: message.into(),
        }
    }

    pub fn from_kernel_rc(op: &str, rc: i32) -> Self {
        Self::InternalCudaError {
            message: format!("CUDA kernel '{}' failed with rc={}", op, rc),
        }
    }

    pub fn engine_dead(message: impl Into<String>) -> Self {
        Self::InternalCudaError {
            message: format!("internal error: EngineDeadError: {}", message.into()),
        }
    }

    pub fn is_engine_dead(&self) -> bool {
        matches!(self, Self::InternalCudaError { message } if message.contains("EngineDeadError"))
    }

    fn contains_rc2_token(lower: &str) -> bool {
        const NEEDLE: &str = "failed with rc=2";
        let bytes = lower.as_bytes();
        let mut start = 0;
        while let Some(rel) = lower[start..].find(NEEDLE) {
            let after = start + rel + NEEDLE.len();
            if after >= bytes.len() || !bytes[after].is_ascii_digit() {
                return true;
            }
            start = after;
        }
        false
    }

    pub fn is_oom_error_message(msg: &str) -> bool {
        let lower = msg.to_ascii_lowercase();
        lower.contains("out of memory")
            || lower.contains("cudaerrormemoryallocation")
            || Self::contains_rc2_token(&lower)
            || lower
                .split(|c: char| !c.is_ascii_alphanumeric())
                .any(|w| w == "oom")
    }

    pub fn is_fatal_cuda_rc(rc: i32) -> bool {
        rc != 0 && rc != 2
    }
}

/// Typed error indicating the engine instance is dead / wedged and must not serve traffic (#289).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineDeadError {
    pub message: String,
}

impl EngineDeadError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for EngineDeadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "internal error: EngineDeadError: {}", self.message)
    }
}

impl std::error::Error for EngineDeadError {}

impl From<EngineDeadError> for EngineError {
    fn from(err: EngineDeadError) -> Self {
        EngineError::engine_dead(err.message)
    }
}

/// Profiler session status exposed by `/start_profile` & `/stop_profile` (#305).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct ProfileSessionStatus {
    pub active: bool,
    pub profiler_dir: Option<String>,
    pub nvtx_available: bool,
    pub cuda_profiler_available: bool,
    pub ranges_recorded: u64,
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PromptTooLong {
                prompt_tokens,
                max_tokens,
                message,
            } => {
                let lower = message.to_ascii_lowercase();
                if lower.contains("exceeds max_model_len")
                    || lower.contains("exceeds max_kv_blocks")
                    || lower.contains("context length")
                {
                    write!(f, "{}", message)
                } else {
                    write!(
                        f,
                        "prompt length {} exceeds max_model_len {}: {}",
                        prompt_tokens, max_tokens, message
                    )
                }
            }
            Self::InvalidRequest { message, .. } => {
                let lower = message.to_ascii_lowercase();
                if lower.contains("empty prompt")
                    || lower.contains("invalid ")
                    || lower.contains("must be")
                    || lower.contains("cannot both be true")
                {
                    write!(f, "{}", message)
                } else {
                    write!(f, "invalid request: {}", message)
                }
            }
            Self::NotFound { message } => {
                if message.to_ascii_lowercase().contains("not found") {
                    write!(f, "{}", message)
                } else {
                    write!(f, "not found: {}", message)
                }
            }
            Self::RateLimited { message } => {
                let lower = message.to_ascii_lowercase();
                if lower.contains("rate limit") || lower.contains("queue full") {
                    write!(f, "{}", message)
                } else {
                    write!(f, "rate limit: {}", message)
                }
            }
            Self::Timeout { message } => {
                let lower = message.to_ascii_lowercase();
                if lower.contains("timeout") || lower.contains("timed out") {
                    write!(f, "{}", message)
                } else {
                    write!(f, "timeout: {}", message)
                }
            }
            Self::Unavailable { message } => {
                let lower = message.to_ascii_lowercase();
                if lower.contains("not ready") || lower.contains("draining") {
                    write!(f, "{}", message)
                } else {
                    write!(f, "not ready: {}", message)
                }
            }
            Self::InternalCudaError { message } => {
                let lower = message.to_ascii_lowercase();
                if lower.contains("cuda") || lower.contains("internal error") {
                    write!(f, "{}", message)
                } else {
                    write!(f, "cuda internal error: {}", message)
                }
            }
        }
    }
}

impl std::error::Error for EngineError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ApiError;
    use axum::http::StatusCode;

    #[test]
    fn test_engine_error_display_and_classification_all_variants() {
        let cases = vec![
            (
                EngineError::prompt_too_long(4096, 2048, "too many tokens"),
                StatusCode::BAD_REQUEST,
                Some("context_length_exceeded"),
            ),
            (
                EngineError::invalid_request("bad temperature")
                    .with_param("temperature")
                    .with_code("invalid_value"),
                StatusCode::BAD_REQUEST,
                None,
            ),
            (
                EngineError::not_found("adapter foo"),
                StatusCode::NOT_FOUND,
                Some("not_found"),
            ),
            (
                EngineError::rate_limited("too many requests"),
                StatusCode::TOO_MANY_REQUESTS,
                Some("rate_limit_exceeded"),
            ),
            (
                EngineError::timeout("step stalled"),
                StatusCode::GATEWAY_TIMEOUT,
                Some("gateway_timeout"),
            ),
            (
                EngineError::unavailable("engine reloading"),
                StatusCode::SERVICE_UNAVAILABLE,
                Some("service_unavailable"),
            ),
            (
                EngineError::from_kernel_rc("argmax_bf16", 700),
                StatusCode::INTERNAL_SERVER_ERROR,
                Some("internal_error"),
            ),
        ];

        for (err, expected_status, expected_code) in cases {
            let boxed: Box<dyn std::error::Error + Send + Sync> = Box::new(err.clone());
            assert_eq!(boxed.downcast_ref::<EngineError>(), Some(&err));
            let api = ApiError::classify_engine_error(&boxed.to_string());
            assert_eq!(api.status, expected_status, "mismatch for {}", boxed);
            if let Some(code) = expected_code {
                assert_eq!(api.body.error.code.as_deref(), Some(code));
            }
        }
    }

    #[test]
    fn test_engine_dead_error_and_oom_helpers() {
        let dead = EngineDeadError::new("watchdog timeout");
        assert!(dead.to_string().contains("EngineDeadError"));
        let api = ApiError::classify_engine_error(&dead.to_string());
        assert_eq!(api.status, StatusCode::INTERNAL_SERVER_ERROR);

        let eng_err: EngineError = dead.into();
        assert!(eng_err.is_engine_dead());
        assert!(!EngineError::internal_cuda("CUDA out of memory").is_engine_dead());

        assert!(EngineError::is_oom_error_message(
            "spark_plug_cuda_malloc(1024) failed with rc=2"
        ));
        assert!(EngineError::is_oom_error_message(
            "spark_plug_cuda_malloc(1024) failed with rc=2 (alloc error)"
        ));
        assert!(!EngineError::is_oom_error_message(
            "CUDA kernel 'foo' failed with rc=200"
        ));
        assert!(!EngineError::is_oom_error_message(
            "CUDA kernel 'foo' failed with rc=201"
        ));
        assert!(!EngineError::is_oom_error_message(
            "CUDA kernel 'foo' failed with rc=209"
        ));
        assert!(!EngineError::is_oom_error_message(
            "CUDA kernel 'foo' failed with rc=20"
        ));
        assert!(EngineError::is_oom_error_message("CUDA out of memory"));
        assert!(EngineError::is_oom_error_message("cudaErrorMemoryAllocation"));
        assert!(EngineError::is_oom_error_message("fatal OOM during prefill"));
        assert!(!EngineError::is_oom_error_message("boom"));

        assert!(!EngineError::is_fatal_cuda_rc(0));
        assert!(!EngineError::is_fatal_cuda_rc(2));
        assert!(EngineError::is_fatal_cuda_rc(700));
        assert!(EngineError::is_fatal_cuda_rc(719));
    }
}
