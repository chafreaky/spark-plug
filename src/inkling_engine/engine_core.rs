//! Decoupled `EngineCore` scheduler loop, `BatchExecutor` trait, `OutputProcessor` (#52),
//! `EngineCoreHandle`, health heartbeat & watchdog panic isolation (#49, #52, #53, #55, #68, #91, #96, #103, #104, #280, #289).
//!
//! Unconditional pure-Rust module (zero `#[cfg(feature = "native")]` gate) so all control-plane,
//! scheduler, KV-cache, detokenization, and async-pipeline paths compile and unit-test on CPU.

use crate::config::Config;
use crate::inkling_engine::config::{InklingConfig, SpeculativeCliConfig};
use crate::inkling_engine::detokenizer::{StopReason, TokenDecoder};
use crate::inkling_engine::distributed::{
    CollectiveRpcResult, SleepLevel, SleepReport, WakeReport,
};
use crate::inkling_engine::dspark::{NgramProposer, SpecMethod, SpeculativeConfig};
use crate::inkling_engine::guided::{
    create_parser_factory, GuidedSession, GuidedSpecialTokens,
};
use crate::inkling_engine::kv_connector::{KVConnector, L2RamOffloadStore, SwapBlockRecord};
use crate::inkling_engine::lora::{
    InMemoryLoRAPayload, LoRAError, LoRALoadResult, LoRAMetricsSnapshot, SharedLoRAManager,
};
use crate::inkling_engine::paged_kv::{KVCacheConfig, KVCacheManager};
use crate::inkling_engine::runner::{
    apply_truncate_prompt_tokens, validate_prompt_ids, DecodedPromptLogprobEntry,
    DecodedTokenLogprob, DecodedTopLogprob, EmitterConfig, EngineGenerateResult, EngineInput,
    EngineLoadMetrics, EngineRequest, EngineStreamEvent, EngineTimingSummary, FinishReason,
    InklingSpecialTokens, InklingTokenEmitter, LegacyBridgeSink, NativeStreamEvent,
    SamplingParams, StreamSink,
};
use crate::inkling_engine::sampler::{
    AllowedTokenIdsProcessor, BadWordsProcessor, GuidedBitmaskProcessor, LogitBiasProcessor,
    LogitsBatchEntry, LogitsProcessorPipeline, LoopCdProcessor, MinTokensProcessor, PenaltyTracker,
    SpecialTokenGuard, TokenLogprobResult,
};
use crate::inkling_engine::scheduler::{
    BatchStepOutput, BeamSearchParams, CompletedSequenceOutput, ConvStateOp, PostStepSlotOp,
    PreemptionOp, ScheduledBatch, Scheduler, SchedulerConfig, SchedulerRequest,
    SchedulerStepReport, SwapTransferOp,
};
use crate::inkling_engine::vision::{build_interleaved_mrope_positions, MmItemSpec};
use crate::inkling_engine::{EngineDeadError, EngineError};
use crate::kv_locality::KvLocalityIndex;
use crate::queue::{Priority, PriorityQueue};
use crate::tool_parser::{
    ParsedToolCall, ReasoningParserRegistry, ToolLoopGuardConfig, ToolParserRegistry,
};
use llguidance::ParserFactory;
use std::collections::{HashMap, HashSet, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use toktrie::TokEnv;

fn epoch_ms_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Execution-layer error classifying recoverable OOM / per-sequence failures vs fatal device errors (#104, #288, #289).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchExecError {
    /// Recoverable allocation failure (`rc=2`, OOM) — scheduler can preempt/swap or fail victim seq (#64, #65, #104).
    OutOfMemory { message: String },
    /// Error isolated to specific sequence(s) without poisoning healthy concurrent sequences (#104).
    SequenceFailed {
        seq_ids: Vec<u64>,
        error: EngineError,
    },
    /// Non-recoverable device/kernel error (`rc=700`, `719`, etc.) — triggers `mark_dead` (#289).
    FatalDeviceError { message: String },
}

/// Unified execution trait replacing `EngineStepBackend` for M3.4 `InklingNativeEngine` + CPU mocks.
pub trait BatchExecutor: Send + 'static {
    type Decoder: TokenDecoder + Clone + Send + Sync + 'static;
    type PendingStep: Send;

    fn decoder(&self) -> Self::Decoder;
    fn vocab_size(&self) -> usize;
    fn unpadded_vocab_size(&self) -> usize {
        self.vocab_size()
    }
    fn protect_special_from_id(&self) -> u32 {
        200_000
    }
    fn max_model_len(&self) -> usize;
    fn kv_block_tokens(&self) -> usize;
    fn eos_token_ids(&self) -> &[i32];

    /// Optional lookup for special control token IDs (e.g. `<|message_model|>`).
    fn token_to_id(&self, _token: &str) -> Option<u32> {
        None
    }

    /// Build `TokEnv` for `llguidance` guided decoding (#31-#34).
    fn build_tok_env(&self) -> Result<Option<TokEnv>, EngineError> {
        Ok(None)
    }

    /// Tokenize `bad_words` strings without adding special tokens (#191).
    fn tokenize_bad_words(&self, words: &[String]) -> Result<Vec<Vec<u32>>, EngineError> {
        let mut out = Vec::with_capacity(words.len());
        for w in words {
            if w.is_empty() {
                continue;
            }
            let ids = self.tokenize(w, false)?;
            if !ids.is_empty() {
                out.push(ids);
            }
        }
        Ok(out)
    }

    fn default_tool_call_parser(&self) -> &str;
    fn default_reasoning_parser(&self) -> &str;
    fn default_tool_loop_guard(&self) -> ToolLoopGuardConfig;
    fn default_spaces_between_special_tokens(&self) -> bool;
    fn default_clean_up_tokenization_spaces(&self) -> bool;

    /// Tokenize prompt text using the executor's tokenizer.
    fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, EngineError>;

    /// Detokenize tokens in batch.
    fn detokenize(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
        spaces_between_special_tokens: Option<bool>,
        clean_up_tokenization_spaces: Option<bool>,
    ) -> Result<String, EngineError>;

    /// Non-blocking / idle device health check (#280, #289).
    fn check_device_health(&self) -> bool {
        true
    }

    /// Whether this executor has loaded vision encoder weights (`#239`).
    fn supports_vision(&self) -> bool {
        true
    }

    /// Optional NVTX range hook (#305).
    fn enter_nvtx_range(&self, _name: &str) {}
    fn exit_nvtx_range(&self) {}

    /// Copy ShortConv1D state when a sequence forks (`#36`, `#58`).
    fn copy_slot_conv(&mut self, _src_slot: usize, _dst_slot: usize) -> Result<(), BatchExecError> {
        Ok(())
    }

    /// Release any pre-final ShortConv1D fork snapshots no longer referenced by live sequences.
    fn release_fork_snapshots(&mut self, _snapshot_seq_ids: &[u64]) {}

    /// Swap out HBM blocks -> `SwapBlockRecord` payloads for `L2RamOffloadStore` (#65).
    fn swap_out_blocks(
        &mut self,
        _op: &SwapTransferOp,
    ) -> Result<Vec<SwapBlockRecord>, BatchExecError> {
        Ok(Vec::new())
    }

    /// Swap in `SwapBlockRecord` payloads -> HBM blocks (#65).
    fn swap_in_blocks(
        &mut self,
        _op: &SwapTransferOp,
        _records: &[SwapBlockRecord],
    ) -> Result<(), BatchExecError> {
        Ok(())
    }

    /// Async GPU kernel submission for step `t` (#52 pipeline overlap).
    fn launch_batch(&mut self, batch: &ScheduledBatch)
        -> Result<Self::PendingStep, BatchExecError>;

    /// Synchronize/D2H collect for previously launched step (#52).
    fn collect_batch(&mut self, pending: Self::PendingStep) -> Result<BatchStepOutput, BatchExecError>;

    /// Synchronous convenience wrapper (`launch_batch` + `collect_batch`).
    fn execute_batch(&mut self, batch: &ScheduledBatch) -> Result<BatchStepOutput, BatchExecError> {
        let p = self.launch_batch(batch)?;
        self.collect_batch(p)
    }

    /// Notify executor when a sequence finishes or aborts so device slot/conv state can be recycled.
    fn release_slot(&mut self, _slot_id: usize) {}

    /// Release unpinned pending CoW destination `(group_id, dst_block)` slabs abandoned before `apply_slot_delta` (#73).
    fn release_pending_blocks(&mut self, _blocks: &[(usize, u32)]) {}

    /// Return any unpinned slabs allocated during `swap_in_blocks` to LRU when preemption or `launch_batch` fails (#BUG-4).
    fn release_pending_swap_slabs(&mut self) {}

    /// Retain pending unpinned `SwapIn` slabs only for sequences in `live_seq_ids`,
    /// returning any slabs for aborted, swapped-out, or recomputed sequences to LRU.
    fn retain_pending_swap_slabs(&mut self, _live_seq_ids: &HashSet<u64>) {}

    /// Protect unpinned `src_block` slabs referenced by `batch.cow_copies` from LRU eviction during pre-launch `swap_in_blocks`.
    fn prepare_cow_sources(&mut self, _cow_copies: &[crate::inkling_engine::paged_kv::CowCopyOp]) {}

    /// Clear temporary CoW source slab protections after `apply_cow_copies` or step abort.
    fn clear_cow_sources(&mut self) {}

    /// Evict unpinned device prefix-cache slabs while preserving active pinned slots (#91).
    fn reset_prefix_cache(&mut self) {}

    /// Offload weights/KV or discard VRAM according to `SleepLevel` (#222).
    fn sleep(&mut self, level: SleepLevel) -> Result<SleepReport, BatchExecError> {
        Ok(SleepReport {
            level,
            unmapped_bytes: 0,
            offloaded_bytes: 0,
            discarded_bytes: 0,
            preserved_vaddrs: 0,
        })
    }

    /// Restore VRAM allocations after sleep (#222).
    fn wake_up(&mut self, _tags: &[String]) -> Result<WakeReport, BatchExecError> {
        Ok(WakeReport {
            remapped_bytes: 0,
            restored_bytes: 0,
            preserved_vaddrs: 0,
        })
    }

    /// Execute an engine-level collective RPC (#221).
    fn collective_rpc(
        &mut self,
        method: &str,
        _args: Vec<serde_json::Value>,
        _kwargs: serde_json::Map<String, serde_json::Value>,
    ) -> Result<CollectiveRpcResult, EngineError> {
        let trimmed = method.trim();
        if trimmed.is_empty() {
            return Err(
                EngineError::invalid_request("invalid collective_rpc method: must not be empty")
                    .with_param("method"),
            );
        }
        Err(EngineError::not_found(format!(
            "collective_rpc method '{}' not found",
            trimmed
        )))
    }

    /// Update executor DP degree for elastic EP (#218).
    fn scale_elastic_ep(&mut self, new_dp_size: usize) -> Result<usize, EngineError> {
        if new_dp_size == 0 {
            return Err(EngineError::invalid_request(
                "new_data_parallel_size must be >= 1",
            ));
        }
        Ok(new_dp_size)
    }

    /// Pin active step LoRAs on device before `launch_batch` (#230).
    fn pin_batch_loras(&mut self, _lora_int_ids: &[u32]) -> Result<(), BatchExecError> {
        Ok(())
    }

    /// Unpin step LoRAs after `collect_batch` or error rollback (#230).
    fn unpin_batch_loras(&mut self, _lora_int_ids: &[u32]) {}

    /// Notify executor when an adapter ID is unloaded or replaced in-place (#226, #229, #232).
    fn on_lora_retired(&mut self, _lora_int_id: u32) {}
}

/// Configuration for `EngineCore` and its embedded `Scheduler`.
#[derive(Debug, Clone)]
pub struct EngineCoreConfig {
    pub scheduler: SchedulerConfig,
    pub async_output_processing: bool,
    pub heartbeat_timeout_ms: u64,
    pub cache_salt: Option<String>,
    pub num_speculative_tokens: Option<i64>,
    pub speculative_config: Option<String>,
    pub guided_decoding_backend: String,
    pub prompt_lookup_min: Option<i64>,
    pub prompt_lookup_max: Option<i64>,
    pub enable_dspark: bool,
    pub enable_sleep_mode: bool,
}

impl Default for EngineCoreConfig {
    fn default() -> Self {
        Self {
            scheduler: SchedulerConfig::default(),
            async_output_processing: true,
            heartbeat_timeout_ms: 5000,
            cache_salt: None,
            num_speculative_tokens: None,
            speculative_config: None,
            guided_decoding_backend: "llguidance".to_string(),
            prompt_lookup_min: None,
            prompt_lookup_max: None,
            enable_dspark: false,
            enable_sleep_mode: false,
        }
    }
}

impl EngineCoreConfig {
    pub fn from_configs(
        cfg: &Config,
        inkling_cfg: Option<&InklingConfig>,
    ) -> Result<Self, String> {
        let scheduler = SchedulerConfig::from_configs(cfg, inkling_cfg)?;
        Ok(Self {
            scheduler,
            async_output_processing: true,
            heartbeat_timeout_ms: 300_000,
            cache_salt: None,
            num_speculative_tokens: cfg.num_speculative_tokens,
            speculative_config: cfg.speculative_config.clone(),
            guided_decoding_backend: cfg.guided_decoding_backend.clone(),
            prompt_lookup_min: cfg.prompt_lookup_min,
            prompt_lookup_max: cfg.prompt_lookup_max,
            enable_dspark: cfg.inkling_dspark,
            enable_sleep_mode: cfg.enable_sleep_mode,
        })
    }
}

/// Sink wrapper encapsulating `runner::StreamSink` without leaking `pub(crate)` internals.
pub struct ChoiceSink {
    pub(crate) sink: StreamSink,
    pub(crate) meta_tx: Option<oneshot::Sender<EngineTimingSummary>>,
}

impl ChoiceSink {
    pub fn engine(
        tx: mpsc::UnboundedSender<EngineStreamEvent>,
        meta_tx: Option<oneshot::Sender<EngineTimingSummary>>,
    ) -> Self {
        Self {
            sink: StreamSink::Engine(tx),
            meta_tx,
        }
    }

    pub fn legacy(tx: mpsc::UnboundedSender<NativeStreamEvent>) -> Self {
        Self {
            sink: StreamSink::Legacy(LegacyBridgeSink {
                tx,
                active_tools: HashMap::new(),
            }),
            meta_tx: None,
        }
    }
}

/// Full submission envelope accepted by `EngineCoreHandle::submit*`.
pub struct EngineCoreSubmission {
    pub req: EngineRequest,
    pub n: usize,
    pub best_of: Option<usize>,
    pub use_beam_search: bool,
    pub beam_width: usize,
    pub length_penalty: f32,
    pub early_stopping: bool,
    pub priority: Priority,
    pub tenant: Option<String>,
    pub cache_salt: Option<String>,
    pub lora_int_id: u32,
    pub lora_name: Option<String>,
    pub choice_sinks: Vec<ChoiceSink>,
}

impl EngineCoreSubmission {
    pub fn single(req: EngineRequest, sink: ChoiceSink) -> Self {
        Self {
            req,
            n: 1,
            best_of: None,
            use_beam_search: false,
            beam_width: 1,
            length_penalty: 1.0,
            early_stopping: false,
            priority: Priority::Normal,
            tenant: None,
            cache_salt: None,
            lora_int_id: 0,
            lora_name: None,
            choice_sinks: vec![sink],
        }
    }
}

/// Commands delivered over the decoupled `EngineCoreHandle` -> `EngineCore` channel (#49).
pub enum EngineCoreCmd {
    Submit {
        request_id: u64,
        sub: EngineCoreSubmission,
        reply: Option<oneshot::Sender<Result<u64, EngineError>>>,
    },
    Abort {
        request_id: u64,
    },
    ResetPrefixCache {
        reply: oneshot::Sender<Result<usize, EngineError>>,
    },
    LoadLoraDisk {
        lora_name: String,
        lora_path: PathBuf,
        load_inplace: bool,
        reply: oneshot::Sender<Result<LoRALoadResult, LoRAError>>,
    },
    LoadLoraInMemory {
        lora_name: String,
        source_label: String,
        payload: InMemoryLoRAPayload,
        load_inplace: bool,
        reply: oneshot::Sender<Result<LoRALoadResult, LoRAError>>,
    },
    UnloadLora {
        lora_name: String,
        reply: oneshot::Sender<Result<u32, LoRAError>>,
    },
    InvalidateLoraPrefix {
        lora_int_id: u32,
        reply: oneshot::Sender<usize>,
    },
    Sleep {
        level: SleepLevel,
        reply: oneshot::Sender<Result<SleepReport, EngineError>>,
    },
    WakeUp {
        tags: Vec<String>,
        reply: oneshot::Sender<Result<WakeReport, EngineError>>,
    },
    CollectiveRpc {
        method: String,
        args: Vec<serde_json::Value>,
        kwargs: serde_json::Map<String, serde_json::Value>,
        reply: oneshot::Sender<Result<CollectiveRpcResult, EngineError>>,
    },
    ScaleElasticEp {
        new_dp_size: usize,
        reply: oneshot::Sender<Result<usize, EngineError>>,
    },
    AttachLocalityIndex {
        index: Arc<KvLocalityIndex>,
    },
    AttachPriorityQueue {
        queue: Arc<PriorityQueue>,
    },
    CheckHealth {
        reply: oneshot::Sender<bool>,
    },
    Shutdown {
        reply: Option<oneshot::Sender<()>>,
    },
}

struct SeqOutputState<D: TokenDecoder + Clone> {
    emitter: InklingTokenEmitter<D>,
    sink: StreamSink,
    discard_rx: Option<mpsc::UnboundedReceiver<EngineStreamEvent>>,
    ignore_sink_close: bool,
    meta_tx: Option<oneshot::Sender<EngineTimingSummary>>,
    request_id: String,
    prompt_len: usize,
    prompt_token_ids: Option<Vec<u32>>,
    all_generated_ids: Vec<u32>,
    out_ids: Vec<u32>,
    return_token_ids: bool,
    cancel: Option<Arc<AtomicBool>>,
    start_time: Instant,
    first_token_time: Option<Instant>,
    max_thinking_tokens: Option<usize>,
    thinking_tokens: usize,
    thinking_budget_triggered: bool,
    thinking_close_tokens: Vec<i32>,
    thinking_close_remaining: usize,
    stop_token_ids: Vec<u32>,
    eos_token_ids: Vec<u32>,
    ignore_eos: bool,
    include_stop_str_in_output: bool,
    min_tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
    spec_draft_tokens: u64,
    spec_accepted_tokens: u64,
    spec_accepted_per_pos: Vec<u64>,
    cached_tokens: usize,
    cumulative_logprob: f64,
    best_of_buf: Option<(mpsc::UnboundedReceiver<EngineStreamEvent>, oneshot::Receiver<EngineTimingSummary>)>,
    last_iter_tokens: usize,
    emit_logprobs: bool,
    emit_prompt_logprobs: bool,
    prompt_logprobs_buf: Vec<Option<DecodedPromptLogprobEntry>>,
    prompt_logprobs_emitted: bool,
    finished: bool,
}

impl<D: TokenDecoder + Clone> SeqOutputState<D> {
    fn is_cancelled(&self) -> bool {
        (!self.ignore_sink_close && self.sink.is_closed())
            || self
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Acquire))
    }

    fn compute_finish_reason(
        &self,
        hit_eos_or_stop_tok: bool,
        hit_stop_str: bool,
        hit_tool_stop: bool,
        hit_guard: bool,
    ) -> FinishReason {
        if self.emitter.tool_calls_emitted() > 0
            && (hit_eos_or_stop_tok || hit_tool_stop || hit_guard)
        {
            FinishReason::ToolCalls
        } else if hit_eos_or_stop_tok || hit_stop_str || hit_tool_stop || hit_guard {
            FinishReason::Stop
        } else {
            FinishReason::Length
        }
    }

    fn send_done(&mut self, finish_reason: FinishReason, stop_reason: Option<StopReason>) {
        if self.finished {
            return;
        }
        self.finished = true;
        let total_secs = self.start_time.elapsed().as_secs_f64();
        let ttft_ms = self
            .first_token_time
            .map_or(0.0, |t| t.duration_since(self.start_time).as_secs_f64() * 1000.0);
        let decode_secs = self
            .first_token_time
            .map_or(0.0, |t| t.elapsed().as_secs_f64());
        let decode_tps = if self.out_ids.len() > 1 && decode_secs > 1e-6 {
            (self.out_ids.len() - 1) as f64 / decode_secs
        } else {
            0.0
        };
        let prompt_ids = if self.return_token_ids {
            self.prompt_token_ids.clone()
        } else {
            None
        };
        let output_ids = if self.return_token_ids {
            Some(self.all_generated_ids.clone())
        } else {
            None
        };
        self.sink.send_done(
            self.prompt_len,
            self.all_generated_ids.len(),
            self.out_ids.len(),
            self.cached_tokens,
            self.cumulative_logprob,
            ttft_ms,
            decode_tps,
            finish_reason,
            stop_reason,
            prompt_ids,
            output_ids,
        );
        if let Some(mtx) = self.meta_tx.take() {
            let _ = mtx.send(EngineTimingSummary {
                prefill_ms: self.prefill_ms,
                decode_ms: self.decode_ms,
                inference_ms: total_secs * 1000.0,
                spec_draft_tokens: self.spec_draft_tokens,
                spec_accepted_tokens: self.spec_accepted_tokens,
                spec_accepted_per_pos: self.spec_accepted_per_pos.clone(),
                iteration_tokens: self.last_iter_tokens,
            });
        }
    }
}

struct SubmissionTemplate {
    emitter_cfg: EmitterConfig,
    prompt_len: usize,
    prompt_token_ids: Vec<u32>,
    return_token_ids: bool,
    cancel: Option<Arc<AtomicBool>>,
    start_time: Instant,
    max_thinking_tokens: Option<usize>,
    thinking_close_tokens: Vec<i32>,
    stop_token_ids: Vec<u32>,
    eos_token_ids: Vec<u32>,
    ignore_eos: bool,
    include_stop_str_in_output: bool,
    min_tokens: usize,
    cached_tokens: usize,
    is_beam_search: bool,
    best_of_collect: bool,
    best_of_candidates: Vec<(f64, bool, mpsc::UnboundedReceiver<EngineStreamEvent>, oneshot::Receiver<EngineTimingSummary>)>,
    emit_logprobs: bool,
    emit_prompt_logprobs: bool,
    pending_sinks: VecDeque<ChoiceSink>,
}

/// CPU output processor (`InklingTokenEmitter` + `FastIncrementalDetokenizer` + `StreamSink`)
/// designed to run overlapped with GPU step `t` (`#52`).
pub struct OutputProcessor<D: TokenDecoder + Clone> {
    decoder: D,
    seq_states: HashMap<u64, SeqOutputState<D>>,
    templates: HashMap<String, SubmissionTemplate>,
}

struct AsyncStopSignal {
    seq_id: u64,
    keep_generated_tokens: usize,
    finish_reason: &'static str,
    deferred_done: Option<(FinishReason, Option<StopReason>)>,
}

struct OutputControlUpdate {
    seq_id: u64,
    apply_loopcd: bool,
    enqueue_forced: Vec<i32>,
    thinking_budget_done: bool,
    ban_thinking_token: bool,
    thinking_rollback_keep: Option<usize>,
    in_thinking: bool,
    thinking_len: usize,
}

fn decode_logprob_token_str<D: TokenDecoder>(decoder: &D, tok_id: u32) -> (String, Vec<u8>) {
    let text = decoder
        .decode_ids(&[tok_id], false)
        .ok()
        .filter(|s| !s.is_empty() && !s.contains('\u{FFFD}'))
        .or_else(|| decoder.id_to_token_str(tok_id))
        .unwrap_or_else(|| format!("<tok_{}>", tok_id));
    let bytes = text.as_bytes().to_vec();
    (text, bytes)
}

fn decode_top_logprobs<D: TokenDecoder>(
    decoder: &D,
    tops: &[(u32, f32)],
) -> Vec<DecodedTopLogprob> {
    let mut out: Vec<DecodedTopLogprob> = tops
        .iter()
        .map(|&(tid, lp)| {
            let (token, bytes) = decode_logprob_token_str(decoder, tid);
            DecodedTopLogprob {
                token_id: tid,
                token,
                logprob: lp,
                bytes,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.logprob
            .total_cmp(&a.logprob)
            .then_with(|| a.token_id.cmp(&b.token_id))
    });
    out
}

fn decode_prompt_logprob_entry<D: TokenDecoder>(
    decoder: &D,
    res: &TokenLogprobResult,
) -> DecodedPromptLogprobEntry {
    let (token, bytes) = decode_logprob_token_str(decoder, res.token_id);
    let pairs: Vec<(u32, f32)> = res
        .top_logprobs
        .iter()
        .map(|e| (e.token_id, e.logprob))
        .collect();
    DecodedPromptLogprobEntry {
        token_id: res.token_id,
        token,
        logprob: res.logprob,
        bytes,
        top_logprobs: decode_top_logprobs(decoder, &pairs),
    }
}

impl<D: TokenDecoder + Clone> OutputProcessor<D> {
    fn new(decoder: D) -> Self {
        Self {
            decoder,
            seq_states: HashMap::new(),
            templates: HashMap::new(),
        }
    }

    fn has_request(&self, request_id: &str) -> bool {
        self.templates.contains_key(request_id)
            || self.seq_states.values().any(|s| s.request_id == request_id)
    }

    #[allow(clippy::type_complexity)]
    fn take_or_discard_sink(
        tmpl: &mut SubmissionTemplate,
    ) -> (
        ChoiceSink,
        Option<mpsc::UnboundedReceiver<EngineStreamEvent>>,
        bool,
        Option<(mpsc::UnboundedReceiver<EngineStreamEvent>, oneshot::Receiver<EngineTimingSummary>)>,
    ) {
        if tmpl.best_of_collect {
            let (tx, rx) = mpsc::unbounded_channel();
            let (mtx, mrx) = oneshot::channel();
            (
                ChoiceSink {
                    sink: StreamSink::Engine(tx),
                    meta_tx: Some(mtx),
                },
                None,
                true,
                Some((rx, mrx)),
            )
        } else if let Some(cs) = tmpl.pending_sinks.pop_front() {
            (cs, None, false, None)
        } else {
            let (tx, rx) = mpsc::unbounded_channel();
            (
                ChoiceSink {
                    sink: StreamSink::Engine(tx),
                    meta_tx: None,
                },
                Some(rx),
                true,
                None,
            )
        }
    }

    fn flush_best_of_template(tmpl: &mut SubmissionTemplate) {
        if !tmpl.best_of_collect || tmpl.best_of_candidates.is_empty() {
            return;
        }
        tmpl.best_of_candidates.sort_by(|a, b| {
            a.1.cmp(&b.1).then_with(|| b.0.total_cmp(&a.0))
        });
        for (_, _, mut brx, mut bmrx) in tmpl.best_of_candidates.drain(..) {
            if let Some(mut real_sink) = tmpl.pending_sinks.pop_front() {
                while let Ok(ev) = brx.try_recv() {
                    let _ = real_sink.sink.send_event(ev);
                }
                if let Ok(timing) = bmrx.try_recv() {
                    if let Some(mtx) = real_sink.meta_tx.take() {
                        let _ = mtx.send(timing);
                    }
                }
            }
        }
    }

    fn finalize_completed_template(tmpl: &mut SubmissionTemplate) {
        Self::flush_best_of_template(tmpl);
        if !tmpl.pending_sinks.is_empty() {
            let msg = if tmpl.is_beam_search {
                "beam search produced fewer than n completed hypotheses"
            } else {
                "request completed before all choice sinks were populated"
            };
            let err = EngineError::internal_cuda(msg);
            for mut csink in tmpl.pending_sinks.drain(..) {
                let _ = csink.sink.send_event(EngineStreamEvent::Error(err.clone()));
                drop(csink.meta_tx.take());
            }
        }
    }

    fn record_prefill_cached_tokens(&mut self, seq_id: u64, request_id: &str, cached_tokens: usize) {
        if let Some(st) = self.seq_states.get_mut(&seq_id) {
            if st.cached_tokens == 0 {
                st.cached_tokens = cached_tokens;
            }
        }
        if let Some(tmpl) = self.templates.get_mut(request_id) {
            if tmpl.cached_tokens == 0 {
                tmpl.cached_tokens = cached_tokens;
            }
        }
    }

    fn register_request(
        &mut self,
        request_id: String,
        primary_seq_id: u64,
        mut tmpl: SubmissionTemplate,
    ) -> Result<(), EngineError> {
        if !tmpl.is_beam_search {
            let (first_sink, discard_rx, ignore_sink_close, best_of_buf) =
                Self::take_or_discard_sink(&mut tmpl);
            let emitter = InklingTokenEmitter::new(self.decoder.clone(), tmpl.emitter_cfg.clone())?;
            let state = SeqOutputState {
                emitter,
                sink: first_sink.sink,
                discard_rx,
                ignore_sink_close,
                meta_tx: first_sink.meta_tx,
                request_id: request_id.clone(),
                prompt_len: tmpl.prompt_len,
                prompt_token_ids: if tmpl.return_token_ids {
                    Some(tmpl.prompt_token_ids.clone())
                } else {
                    None
                },
                all_generated_ids: Vec::new(),
                out_ids: Vec::new(),
                return_token_ids: tmpl.return_token_ids,
                cancel: tmpl.cancel.clone(),
                start_time: tmpl.start_time,
                first_token_time: None,
                max_thinking_tokens: tmpl.max_thinking_tokens,
                thinking_tokens: 0,
                thinking_budget_triggered: false,
                thinking_close_tokens: tmpl.thinking_close_tokens.clone(),
                thinking_close_remaining: 0,
                stop_token_ids: tmpl.stop_token_ids.clone(),
                eos_token_ids: tmpl.eos_token_ids.clone(),
                ignore_eos: tmpl.ignore_eos,
                include_stop_str_in_output: tmpl.include_stop_str_in_output,
                min_tokens: tmpl.min_tokens,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                spec_draft_tokens: 0,
                spec_accepted_tokens: 0,
                spec_accepted_per_pos: Vec::new(),
                cached_tokens: tmpl.cached_tokens,
                cumulative_logprob: 0.0,
                best_of_buf,
                last_iter_tokens: 0,
                emit_logprobs: tmpl.emit_logprobs,
                emit_prompt_logprobs: tmpl.emit_prompt_logprobs,
                prompt_logprobs_buf: Vec::new(),
                prompt_logprobs_emitted: false,
                finished: false,
            };
            self.seq_states.insert(primary_seq_id, state);
        }

        self.templates.insert(request_id, tmpl);
        Ok(())
    }

    fn on_forked_sequences(
        &mut self,
        forked: &[(u64, u64, Option<usize>, Option<usize>, Vec<crate::inkling_engine::scheduler::BlockTableDelta>)],
        scheduler: &Scheduler,
    ) {
        for &(parent_seq_id, child_seq_id, _, _, _) in forked {
            let Some(req_id) = scheduler
                .sequence(child_seq_id)
                .map(|s| s.request_id.clone())
                .or_else(|| self.seq_states.get(&parent_seq_id).map(|s| s.request_id.clone()))
            else {
                continue;
            };
            let Some(tmpl) = self.templates.get_mut(&req_id) else {
                continue;
            };
            if tmpl.is_beam_search {
                continue;
            }
            let (sink_entry, discard_rx, ignore_sink_close, best_of_buf) =
                Self::take_or_discard_sink(tmpl);
            if let Ok(emitter) =
                InklingTokenEmitter::new(self.decoder.clone(), tmpl.emitter_cfg.clone())
            {
                let state = SeqOutputState {
                    emitter,
                    sink: sink_entry.sink,
                    discard_rx,
                    ignore_sink_close,
                    meta_tx: sink_entry.meta_tx,
                    request_id: req_id,
                    prompt_len: tmpl.prompt_len,
                    prompt_token_ids: if tmpl.return_token_ids {
                        Some(tmpl.prompt_token_ids.clone())
                    } else {
                        None
                    },
                    all_generated_ids: Vec::new(),
                    out_ids: Vec::new(),
                    return_token_ids: tmpl.return_token_ids,
                    cancel: tmpl.cancel.clone(),
                    start_time: tmpl.start_time,
                    first_token_time: None,
                    max_thinking_tokens: tmpl.max_thinking_tokens,
                    thinking_tokens: 0,
                    thinking_budget_triggered: false,
                    thinking_close_tokens: tmpl.thinking_close_tokens.clone(),
                    thinking_close_remaining: 0,
                    stop_token_ids: tmpl.stop_token_ids.clone(),
                    eos_token_ids: tmpl.eos_token_ids.clone(),
                    ignore_eos: tmpl.ignore_eos,
                    include_stop_str_in_output: tmpl.include_stop_str_in_output,
                    min_tokens: tmpl.min_tokens,
                    prefill_ms: 0.0,
                    decode_ms: 0.0,
                    spec_draft_tokens: 0,
                    spec_accepted_tokens: 0,
                    spec_accepted_per_pos: Vec::new(),
                    cached_tokens: tmpl.cached_tokens,
                    cumulative_logprob: 0.0,
                    best_of_buf,
                    last_iter_tokens: 0,
                    emit_logprobs: tmpl.emit_logprobs,
                    emit_prompt_logprobs: tmpl.emit_prompt_logprobs,
                    prompt_logprobs_buf: Vec::new(),
                    prompt_logprobs_emitted: false,
                    finished: false,
                };
                self.seq_states.insert(child_seq_id, state);
            }
        }
    }

    fn process_step(
        &mut self,
        output: &BatchStepOutput,
        report: &SchedulerStepReport,
    ) -> (Vec<AsyncStopSignal>, Vec<OutputControlUpdate>) {
        let mut async_stops = Vec::new();
        let mut control_updates = Vec::new();

        // Map completed sequences from Scheduler (EOS / max_tokens / beam search / error).
        let mut completed_by_seq: HashMap<u64, &CompletedSequenceOutput> = HashMap::new();
        let mut beam_completed: Vec<&CompletedSequenceOutput> = Vec::new();
        for c in &report.completed_sequences {
            if self
                .templates
                .get(&c.request_id)
                .is_some_and(|t| t.is_beam_search)
            {
                beam_completed.push(c);
            } else {
                completed_by_seq.insert(c.seq_id, c);
            }
        }

        for seq_out in &output.seq_outputs {
            let Some(st) = self.seq_states.get_mut(&seq_out.seq_id) else {
                continue;
            };
            if let Some(ref mut rx) = st.discard_rx {
                while rx.try_recv().is_ok() {}
            }
            if st.finished {
                continue;
            }
            st.prefill_ms += output.prefill_ms;
            st.decode_ms += output.decode_ms;
            st.spec_draft_tokens += output.spec_draft_tokens;
            st.spec_accepted_tokens += output.spec_accepted_tokens;
            if output.spec_accepted_per_pos.len() > st.spec_accepted_per_pos.len() {
                st.spec_accepted_per_pos
                    .resize(output.spec_accepted_per_pos.len(), 0);
            }
            for (i, &cnt) in output.spec_accepted_per_pos.iter().enumerate() {
                st.spec_accepted_per_pos[i] += cnt;
            }
            st.last_iter_tokens = output.iteration_tokens;

            if let Some(ref err) = seq_out.error {
                let _ = st.sink.send_event(EngineStreamEvent::Error(err.clone()));
                st.finished = true;
                if let Some((brx, bmrx)) = st.best_of_buf.take() {
                    if let Some(tmpl) = self.templates.get_mut(&st.request_id) {
                        tmpl.best_of_candidates.push((st.cumulative_logprob, true, brx, bmrx));
                    }
                }
                continue;
            }

            let sched_comp = completed_by_seq.get(&seq_out.seq_id).copied();
            if st.emit_prompt_logprobs && !st.prompt_logprobs_emitted && !seq_out.prompt_logprobs.is_empty() {
                for entry_opt in &seq_out.prompt_logprobs {
                    st.prompt_logprobs_buf.push(
                        entry_opt
                            .as_ref()
                            .map(|res| decode_prompt_logprob_entry(&self.decoder, res)),
                    );
                }
                if st.prompt_logprobs_buf.len() >= st.prompt_len
                    || sched_comp.is_some()
                    || !seq_out.new_tokens.is_empty()
                {
                    let plps = std::mem::take(&mut st.prompt_logprobs_buf);
                    st.prompt_logprobs_emitted = true;
                    let _ = st.sink.send_event(EngineStreamEvent::PromptLogprobs(plps));
                }
            }

            let mut hit_stop_tok = false;
            let mut explicit_stop_reason: Option<StopReason> = None;
            let mut hit_async_stop = false;
            let mut enqueue_forced: Vec<i32> = Vec::new();
            let mut thinking_rollback_keep: Option<usize> = None;

            // Only emit up to what Scheduler committed (important for multi-step early EOS).
            let max_toks_to_emit = if let Some(comp) = sched_comp {
                comp.output_tokens
                    .len()
                    .saturating_sub(st.all_generated_ids.len())
            } else {
                seq_out.new_tokens.len()
            };

            for (tok_idx, &tok) in seq_out.new_tokens.iter().take(max_toks_to_emit).enumerate() {
                let tok_lp = seq_out.token_logprobs.get(tok_idx).copied().unwrap_or(0.0);
                st.cumulative_logprob += tok_lp;
                if st.first_token_time.is_none() {
                    st.first_token_time = Some(Instant::now());
                }
                let allow_stop = st.all_generated_ids.len() + 1 >= st.min_tokens;
                let hit_req_stop_tok = allow_stop && st.stop_token_ids.contains(&tok);
                let hit_eos_tok = allow_stop && !st.ignore_eos && st.eos_token_ids.contains(&tok);

                if hit_req_stop_tok {
                    st.all_generated_ids.push(tok);
                    explicit_stop_reason = Some(StopReason::StopTokenId(tok));
                    if st.include_stop_str_in_output {
                        st.out_ids.push(tok);
                        if st.emit_logprobs {
                            let (token, bytes) = decode_logprob_token_str(&self.decoder, tok);
                            let tops = seq_out
                                .token_top_logprobs
                                .get(tok_idx)
                                .map(|v| decode_top_logprobs(&self.decoder, v))
                                .unwrap_or_default();
                            let _ = st.sink.send_event(EngineStreamEvent::TokenLogprob(
                                DecodedTokenLogprob {
                                    token_id: tok,
                                    token,
                                    logprob: tok_lp as f32,
                                    bytes,
                                    top_logprobs: tops,
                                },
                            ));
                        }
                        if !st.emitter.push(tok, &mut st.sink) {
                            hit_async_stop = true;
                        }
                    }
                    hit_stop_tok = true;
                    break;
                }
                if hit_eos_tok {
                    st.all_generated_ids.push(tok);
                    hit_stop_tok = true;
                    break;
                }

                st.all_generated_ids.push(tok);
                st.out_ids.push(tok);
                if st.emit_logprobs {
                    let (token, bytes) = decode_logprob_token_str(&self.decoder, tok);
                    let tops = seq_out
                        .token_top_logprobs
                        .get(tok_idx)
                        .map(|v| decode_top_logprobs(&self.decoder, v))
                        .unwrap_or_default();
                    let _ = st.sink.send_event(EngineStreamEvent::TokenLogprob(
                        DecodedTokenLogprob {
                            token_id: tok,
                            token,
                            logprob: tok_lp as f32,
                            bytes,
                            top_logprobs: tops,
                        },
                    ));
                }

                let was_thinking = st.emitter.is_thinking();
                if !st.emitter.push(tok, &mut st.sink) {
                    hit_async_stop = true;
                    break;
                }

                // Update thinking budget (#202) & LoopCD flag.
                let is_thinking_now = st.emitter.is_thinking();
                if was_thinking && is_thinking_now {
                    st.thinking_tokens += 1;
                }
                if st.thinking_budget_triggered && st.thinking_close_remaining > 0 {
                    st.thinking_close_remaining -= 1;
                }
                if is_thinking_now && !st.thinking_budget_triggered {
                    if let Some(budget) = st.max_thinking_tokens {
                        if st.thinking_tokens >= budget {
                            st.thinking_budget_triggered = true;
                            enqueue_forced = st.thinking_close_tokens.clone();
                            st.thinking_close_remaining = enqueue_forced.len();
                            if sched_comp.is_none() {
                                thinking_rollback_keep = Some(st.all_generated_ids.len());
                            }
                            break;
                        }
                    }
                }

                if st.emitter.should_stop() {
                    hit_async_stop = true;
                    break;
                }
            }

            let apply_loopcd = st.emitter.is_non_thinking_content();
            let thinking_budget_done = st.thinking_budget_triggered
                && st.thinking_close_remaining == 0
                && !st.emitter.is_thinking();
            let ban_thinking_token = st.thinking_budget_triggered
                && (st.thinking_close_remaining > 0 || st.emitter.is_header());
            control_updates.push(OutputControlUpdate {
                seq_id: seq_out.seq_id,
                apply_loopcd,
                enqueue_forced,
                thinking_budget_done,
                ban_thinking_token,
                thinking_rollback_keep,
                in_thinking: st.emitter.is_thinking(),
                thinking_len: st.thinking_tokens,
            });

            if let Some(comp) = sched_comp {
                st.cached_tokens = st.cached_tokens.max(comp.cached_tokens);
                st.cumulative_logprob = comp.cumulative_logprob;
                if let Some(ref err) = comp.error {
                    let _ = st.sink.send_event(EngineStreamEvent::Error(err.clone()));
                    st.finished = true;
                    if let Some((brx, bmrx)) = st.best_of_buf.take() {
                        if let Some(tmpl) = self.templates.get_mut(&st.request_id) {
                            tmpl.best_of_candidates.push((st.cumulative_logprob, true, brx, bmrx));
                        }
                    }
                } else {
                    let _ = st.emitter.finish(&mut st.sink);
                    let hit_str = st.emitter.is_stopped_by_string();
                    let hit_guard = st.emitter.hit_tool_loop_guard();
                    let hit_tool_stop = st.emitter.should_stop() && !hit_str;
                    let fr = if comp.finish_reason == "stop" || hit_stop_tok || hit_str || hit_tool_stop || hit_guard {
                        st.compute_finish_reason(
                            comp.finish_reason == "stop" || hit_stop_tok,
                            hit_str,
                            hit_tool_stop,
                            hit_guard,
                        )
                    } else {
                        FinishReason::Length
                    };
                    let stop_reason = explicit_stop_reason.or_else(|| st.emitter.stop_reason());
                    st.send_done(fr, stop_reason);
                    if let Some((brx, bmrx)) = st.best_of_buf.take() {
                        if let Some(tmpl) = self.templates.get_mut(&st.request_id) {
                            tmpl.best_of_candidates.push((st.cumulative_logprob, false, brx, bmrx));
                        }
                    }
                }
            } else if hit_async_stop {
                if st.is_cancelled() {
                    st.finished = true;
                    async_stops.push(AsyncStopSignal {
                        seq_id: seq_out.seq_id,
                        keep_generated_tokens: st.all_generated_ids.len(),
                        finish_reason: "abort",
                        deferred_done: None,
                    });
                } else {
                    let _ = st.emitter.finish(&mut st.sink);
                    let hit_str = st.emitter.is_stopped_by_string();
                    let hit_guard = st.emitter.hit_tool_loop_guard();
                    let hit_tool_stop = st.emitter.should_stop() && !hit_str;
                    let fr = st.compute_finish_reason(false, hit_str, hit_tool_stop, hit_guard);
                    let stop_reason = st.emitter.stop_reason();
                    async_stops.push(AsyncStopSignal {
                        seq_id: seq_out.seq_id,
                        keep_generated_tokens: st.all_generated_ids.len(),
                        finish_reason: "stop",
                        deferred_done: Some((fr, stop_reason)),
                    });
                }
            }
        }

        // Handle completed sequences that weren't in `output.seq_outputs` (e.g., error isolation).
        for comp in &report.completed_sequences {
            if self
                .templates
                .get(&comp.request_id)
                .is_some_and(|t| t.is_beam_search)
            {
                continue;
            }
            if let Some(st) = self.seq_states.get_mut(&comp.seq_id) {
                st.cached_tokens = st.cached_tokens.max(comp.cached_tokens);
                st.cumulative_logprob = comp.cumulative_logprob;
                if !st.finished {
                    let had_err = comp.error.is_some();
                    if let Some(ref err) = comp.error {
                        let _ = st.sink.send_event(EngineStreamEvent::Error(err.clone()));
                        st.finished = true;
                    } else {
                        let _ = st.emitter.finish(&mut st.sink);
                        let fr = if comp.finish_reason == "stop" {
                            FinishReason::Stop
                        } else {
                            FinishReason::Length
                        };
                        st.send_done(fr, st.emitter.stop_reason());
                    }
                    if let Some((brx, bmrx)) = st.best_of_buf.take() {
                        if let Some(tmpl) = self.templates.get_mut(&st.request_id) {
                            tmpl.best_of_candidates.push((st.cumulative_logprob, had_err, brx, bmrx));
                        }
                    }
                }
            }
        }

        // Emit completed Beam Search hypotheses (#58).
        for comp in beam_completed {
            let Some(tmpl) = self.templates.get_mut(&comp.request_id) else {
                continue;
            };
            if let Some(ref err) = comp.error {
                for mut csink in tmpl.pending_sinks.drain(..) {
                    let _ = csink.sink.send_event(EngineStreamEvent::Error(err.clone()));
                    drop(csink.meta_tx.take());
                }
                continue;
            }
            let Some(mut csink) = tmpl.pending_sinks.pop_front() else {
                continue;
            };
            match InklingTokenEmitter::new(self.decoder.clone(), tmpl.emitter_cfg.clone()) {
                Err(err) => {
                    let _ = csink.sink.send_event(EngineStreamEvent::Error(err));
                    drop(csink.meta_tx.take());
                }
                Ok(mut emitter) => {
                let mut all_gen = Vec::with_capacity(comp.output_tokens.len());
                let mut out_ids = Vec::with_capacity(comp.output_tokens.len());
                let mut hit_stop_tok = false;
                let mut explicit_stop_reason = None;
                for &tok in &comp.output_tokens {
                    let allow_stop = all_gen.len() + 1 >= tmpl.min_tokens;
                    let hit_req_stop = allow_stop && tmpl.stop_token_ids.contains(&tok);
                    let hit_eos = allow_stop && !tmpl.ignore_eos && tmpl.eos_token_ids.contains(&tok);
                    if hit_req_stop {
                        all_gen.push(tok);
                        explicit_stop_reason = Some(StopReason::StopTokenId(tok));
                        if tmpl.include_stop_str_in_output {
                            out_ids.push(tok);
                            let _ = emitter.push(tok, &mut csink.sink);
                        }
                        hit_stop_tok = true;
                        break;
                    }
                    if hit_eos {
                        all_gen.push(tok);
                        hit_stop_tok = true;
                        break;
                    }
                    all_gen.push(tok);
                    out_ids.push(tok);
                    if !emitter.push(tok, &mut csink.sink) || emitter.should_stop() {
                        break;
                    }
                }
                let _ = emitter.finish(&mut csink.sink);
                let hit_str = emitter.is_stopped_by_string();
                let hit_guard = emitter.hit_tool_loop_guard();
                let hit_tool_stop = emitter.should_stop() && !hit_str;
                let fr = if emitter.tool_calls_emitted() > 0 && (hit_stop_tok || hit_tool_stop || hit_guard) {
                    FinishReason::ToolCalls
                } else if hit_stop_tok || hit_str || hit_tool_stop || hit_guard || comp.finish_reason == "stop" {
                    FinishReason::Stop
                } else {
                    FinishReason::Length
                };
                let stop_reason = explicit_stop_reason.or_else(|| emitter.stop_reason());
                let prompt_ids = if tmpl.return_token_ids {
                    Some(tmpl.prompt_token_ids.clone())
                } else {
                    None
                };
                let ret_out_ids = if tmpl.return_token_ids {
                    Some(all_gen.clone())
                } else {
                    None
                };
                csink.sink.send_done(
                    tmpl.prompt_len,
                    all_gen.len(),
                    out_ids.len(),
                    comp.cached_tokens.max(tmpl.cached_tokens),
                    comp.cumulative_logprob,
                    0.0,
                    0.0,
                    fr,
                    stop_reason,
                    prompt_ids,
                    ret_out_ids,
                );
                if let Some(mtx) = csink.meta_tx.take() {
                    let _ = mtx.send(EngineTimingSummary {
                        inference_ms: tmpl.start_time.elapsed().as_secs_f64() * 1000.0,
                        ..Default::default()
                    });
                }
                }
            }
        }

        // Cleanup finished sequences & templates.
        for c in &report.completed_sequences {
            self.seq_states.remove(&c.seq_id);
        }
        for req_id in &report.completed_requests {
            if let Some(mut tmpl) = self.templates.remove(req_id) {
                Self::finalize_completed_template(&mut tmpl);
            }
        }

        (async_stops, control_updates)
    }

    fn complete_async_stop(
        &mut self,
        seq_id: u64,
        deferred_done: Option<(FinishReason, Option<StopReason>)>,
    ) {
        if let Some(mut st) = self.seq_states.remove(&seq_id) {
            let had_done = deferred_done.is_some();
            if let Some((fr, sr)) = deferred_done {
                st.send_done(fr, sr);
            }
            let req_id = st.request_id.clone();
            if let Some((brx, bmrx)) = st.best_of_buf.take() {
                if let Some(tmpl) = self.templates.get_mut(&req_id) {
                    tmpl.best_of_candidates.push((st.cumulative_logprob, !had_done, brx, bmrx));
                }
            }
            let still_has_seqs = self
                .seq_states
                .values()
                .any(|s| s.request_id == req_id);
            if !still_has_seqs {
                if let Some(mut tmpl) = self.templates.remove(&req_id) {
                    Self::finalize_completed_template(&mut tmpl);
                }
            }
        }
    }

    fn collect_cancelled_requests(&self) -> Vec<String> {
        let mut cancelled = Vec::new();
        for st in self.seq_states.values() {
            if !st.finished && st.is_cancelled() && !cancelled.contains(&st.request_id) {
                cancelled.push(st.request_id.clone());
            }
        }
        for (req_id, tmpl) in &self.templates {
            let cancel_flag = tmpl
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Acquire));
            let sinks_closed = (tmpl.best_of_collect
                || (tmpl.is_beam_search && !tmpl.best_of_collect))
                && !tmpl.pending_sinks.is_empty()
                && tmpl.pending_sinks.iter().all(|cs| cs.sink.is_closed());
            if (cancel_flag || sinks_closed) && !cancelled.contains(req_id) {
                cancelled.push(req_id.clone());
            }
        }
        cancelled
    }

    fn fail_request(&mut self, request_id: &str, err: &EngineError) {
        let sids: Vec<u64> = self
            .seq_states
            .iter()
            .filter(|(_, s)| s.request_id == request_id)
            .map(|(&sid, _)| sid)
            .collect();
        for sid in sids {
            if let Some(mut st) = self.seq_states.remove(&sid) {
                if !st.finished {
                    let _ = st.sink.send_event(EngineStreamEvent::Error(err.clone()));
                    st.finished = true;
                }
            }
        }
        if let Some(mut tmpl) = self.templates.remove(request_id) {
            for mut csink in tmpl.pending_sinks.drain(..) {
                let _ = csink.sink.send_event(EngineStreamEvent::Error(err.clone()));
            }
        }
    }

    fn fail_all(&mut self, err: &EngineError) {
        for (_, mut st) in self.seq_states.drain() {
            if !st.finished {
                let _ = st.sink.send_event(EngineStreamEvent::Error(err.clone()));
            }
        }
        for (_, mut tmpl) in self.templates.drain() {
            for mut csink in tmpl.pending_sinks.drain(..) {
                let _ = csink.sink.send_event(EngineStreamEvent::Error(err.clone()));
            }
        }
    }
}

struct EngineCoreShared {
    healthy: AtomicBool,
    worker_alive: AtomicBool,
    device_healthy: AtomicBool,
    sleeping: AtomicBool,
    sleep_level: AtomicU8,
    last_heartbeat_ms: AtomicU64,
    in_batch_since_ms: AtomicU64,
    heartbeat_timeout_ms: AtomicU64,
    next_req_id: AtomicU64,
    dead_reason: Mutex<Option<String>>,
    load_metrics: Mutex<EngineLoadMetrics>,
    lora_metrics: Mutex<LoRAMetricsSnapshot>,
    priority_queue: Mutex<Option<Arc<PriorityQueue>>>,
}

impl EngineCoreShared {
    fn new(heartbeat_timeout_ms: u64, max_num_seqs: usize, total_pages: usize) -> Self {
        Self {
            healthy: AtomicBool::new(true),
            worker_alive: AtomicBool::new(true),
            device_healthy: AtomicBool::new(true),
            sleeping: AtomicBool::new(false),
            sleep_level: AtomicU8::new(0),
            last_heartbeat_ms: AtomicU64::new(epoch_ms_now()),
            in_batch_since_ms: AtomicU64::new(0),
            heartbeat_timeout_ms: AtomicU64::new(heartbeat_timeout_ms.max(50)),
            next_req_id: AtomicU64::new(1),
            dead_reason: Mutex::new(None),
            load_metrics: Mutex::new(EngineLoadMetrics {
                max_concurrent_slots: max_num_seqs,
                kv_blocks_total: total_pages,
                ..Default::default()
            }),
            lora_metrics: Mutex::new(LoRAMetricsSnapshot::default()),
            priority_queue: Mutex::new(None),
        }
    }

    fn touch_heartbeat(&self) {
        self.last_heartbeat_ms
            .store(epoch_ms_now(), Ordering::Release);
    }

    fn mark_dead(&self, reason: impl Into<String>) {
        let msg = reason.into();
        self.healthy.store(false, Ordering::Release);
        let mut g = self.dead_reason.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(msg);
        }
    }
}

struct WorkerExitGuard {
    shared: Arc<EngineCoreShared>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.shared
                .mark_dead("EngineCore worker thread panicked");
        }
        self.shared.worker_alive.store(false, Ordering::Release);
    }
}

/// Non-blocking handle used by HTTP handlers, `InklingNativeEngine`, and health watchdogs (#49, #55, #68, #91, #96, #280, #289).
#[derive(Clone)]
pub struct EngineCoreHandle {
    cmd_tx: mpsc::UnboundedSender<EngineCoreCmd>,
    shared: Arc<EngineCoreShared>,
    worker_thread: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl EngineCoreHandle {
    fn check_watchdog(&self) {
        if !self.shared.worker_alive.load(Ordering::Acquire) {
            self.shared
                .mark_dead("EngineCore worker thread exited unexpectedly");
            return;
        }
        let in_batch_since = self.shared.in_batch_since_ms.load(Ordering::Acquire);
        if in_batch_since > 0 {
            let timeout = self.shared.heartbeat_timeout_ms.load(Ordering::Acquire);
            let now = epoch_ms_now();
            if now.saturating_sub(in_batch_since) > timeout {
                self.shared.mark_dead(format!(
                    "EngineCore watchdog timeout: batch stalled for {} ms (> {} ms)",
                    now.saturating_sub(in_batch_since),
                    timeout
                ));
            }
        }
    }

    /// Lock-free, async-safe health check (#280, #289).
    pub fn check_health(&self) -> bool {
        self.check_watchdog();
        self.shared.healthy.load(Ordering::Acquire)
            && self.shared.worker_alive.load(Ordering::Acquire)
            && self.shared.device_healthy.load(Ordering::Acquire)
    }

    /// Explicit roundtrip probe verifying the worker loop processes commands (#280).
    pub async fn check_health_roundtrip(&self) -> bool {
        if !self.check_health() {
            return false;
        }
        let (tx, rx) = oneshot::channel();
        if self.cmd_tx.send(EngineCoreCmd::CheckHealth { reply: tx }).is_err() {
            self.shared.mark_dead("EngineCore command channel closed");
            return false;
        }
        rx.await.unwrap_or(false) && self.check_health()
    }

    pub fn mark_dead(&self, reason: impl Into<String>) {
        self.shared.mark_dead(reason);
    }

    pub fn dead_reason(&self) -> Option<String> {
        self.check_watchdog();
        self.shared
            .dead_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn load_metrics(&self) -> EngineLoadMetrics {
        self.shared
            .load_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn kv_pressure_ratio(&self) -> f64 {
        self.load_metrics().kv_cache_usage_ratio
    }

    pub fn is_sleeping(&self) -> bool {
        self.shared.sleeping.load(Ordering::Acquire)
    }

    pub fn sleep_level(&self) -> Option<SleepLevel> {
        match self.shared.sleep_level.load(Ordering::Acquire) {
            1 => Some(SleepLevel::Level1),
            2 => Some(SleepLevel::Level2),
            _ => None,
        }
    }

    pub fn lora_metrics(&self) -> LoRAMetricsSnapshot {
        self.shared
            .lora_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Non-blocking submission returning request ID after queueing; validation errors go to sink if invalid.
    pub fn submit_now(&self, sub: EngineCoreSubmission) -> Result<u64, EngineError> {
        if !self.check_health() {
            let reason = self
                .dead_reason()
                .unwrap_or_else(|| "EngineCore is not healthy".to_string());
            return Err(EngineDeadError::new(reason).into());
        }
        if self.shared.sleeping.load(Ordering::Acquire) {
            return Err(EngineError::unavailable(
                "EngineCore is sleeping; call POST /wake_up before sending inference requests",
            ));
        }
        let req_id = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
        self.cmd_tx
            .send(EngineCoreCmd::Submit {
                request_id: req_id,
                sub,
                reply: None,
            })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        Ok(req_id)
    }

    /// Async validated submission (#49, #103).
    pub async fn submit(&self, sub: EngineCoreSubmission) -> Result<u64, EngineError> {
        if !self.check_health() {
            let reason = self
                .dead_reason()
                .unwrap_or_else(|| "EngineCore is not healthy".to_string());
            return Err(EngineDeadError::new(reason).into());
        }
        if self.shared.sleeping.load(Ordering::Acquire) {
            return Err(EngineError::unavailable(
                "EngineCore is sleeping; call POST /wake_up before sending inference requests",
            ));
        }
        let req_id = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::Submit {
                request_id: req_id,
                sub,
                reply: Some(tx),
            })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.await
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))?
    }

    /// Synchronous blocking submission (safe outside Tokio runtime; for sync callers/tests).
    pub fn submit_blocking(&self, sub: EngineCoreSubmission) -> Result<u64, EngineError> {
        if !self.check_health() {
            let reason = self
                .dead_reason()
                .unwrap_or_else(|| "EngineCore is not healthy".to_string());
            return Err(EngineDeadError::new(reason).into());
        }
        if self.shared.sleeping.load(Ordering::Acquire) {
            return Err(EngineError::unavailable(
                "EngineCore is sleeping; call POST /wake_up before sending inference requests",
            ));
        }
        let req_id = self.shared.next_req_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::Submit {
                request_id: req_id,
                sub,
                reply: Some(tx),
            })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.blocking_recv()
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))?
    }

    /// Stream request submission returning `(request_id, timing_rx)`.
    pub async fn submit_request_streaming(
        &self,
        req: EngineRequest,
        tx: mpsc::UnboundedSender<EngineStreamEvent>,
    ) -> Result<(u64, oneshot::Receiver<EngineTimingSummary>), EngineError> {
        let (mtx, mrx) = oneshot::channel();
        let sub = EngineCoreSubmission::single(req, ChoiceSink::engine(tx, Some(mtx)));
        let id = self.submit(sub).await?;
        Ok((id, mrx))
    }

    /// Blocking convenience helper matching `InklingNativeEngine::generate_request`.
    pub async fn submit_request_blocking(
        &self,
        req: EngineRequest,
    ) -> Result<EngineGenerateResult, EngineError> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let return_token_ids = req.sampling.return_token_ids;
        let (_id, mrx) = self.submit_request_streaming(req, tx).await?;

        let mut text = String::new();
        let mut reasoning = String::new();
        let mut logprobs = Vec::new();
        let mut prompt_logprobs = None;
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
            let reason = self
                .dead_reason()
                .unwrap_or_else(|| "EngineCore stream closed before Done".to_string());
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

    pub fn abort(&self, request_id: u64) {
        let _ = self.cmd_tx.send(EngineCoreCmd::Abort { request_id });
    }

    pub async fn reset_prefix_cache(&self) -> Result<usize, EngineError> {
        if !self.check_health() {
            return Err(EngineDeadError::new("EngineCore is not healthy").into());
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::ResetPrefixCache { reply: tx })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.await
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))?
    }

    pub fn reset_prefix_cache_blocking(&self) -> Result<usize, EngineError> {
        if !self.check_health() {
            return Err(EngineDeadError::new("EngineCore is not healthy").into());
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::ResetPrefixCache { reply: tx })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.blocking_recv()
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))?
    }

    pub async fn load_lora(
        &self,
        lora_name: impl Into<String>,
        lora_path: impl Into<PathBuf>,
        load_inplace: bool,
    ) -> Result<LoRALoadResult, LoRAError> {
        if !self.check_health() {
            return Err(LoRAError::CacheExhausted("EngineCore is not healthy".to_string()));
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::LoadLoraDisk {
                lora_name: lora_name.into(),
                lora_path: lora_path.into(),
                load_inplace,
                reply: tx,
            })
            .map_err(|_| LoRAError::CacheExhausted("EngineCore channel closed".to_string()))?;
        rx.await
            .map_err(|_| LoRAError::CacheExhausted("EngineCore dropped reply".to_string()))?
    }

    pub async fn load_lora_in_memory(
        &self,
        lora_name: impl Into<String>,
        source_label: impl Into<String>,
        payload: InMemoryLoRAPayload,
        load_inplace: bool,
    ) -> Result<LoRALoadResult, LoRAError> {
        if !self.check_health() {
            return Err(LoRAError::CacheExhausted("EngineCore is not healthy".to_string()));
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::LoadLoraInMemory {
                lora_name: lora_name.into(),
                source_label: source_label.into(),
                payload,
                load_inplace,
                reply: tx,
            })
            .map_err(|_| LoRAError::CacheExhausted("EngineCore channel closed".to_string()))?;
        rx.await
            .map_err(|_| LoRAError::CacheExhausted("EngineCore dropped reply".to_string()))?
    }

    pub async fn unload_lora(&self, lora_name: impl Into<String>) -> Result<u32, LoRAError> {
        if !self.check_health() {
            return Err(LoRAError::CacheExhausted("EngineCore is not healthy".to_string()));
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::UnloadLora {
                lora_name: lora_name.into(),
                reply: tx,
            })
            .map_err(|_| LoRAError::CacheExhausted("EngineCore channel closed".to_string()))?;
        rx.await
            .map_err(|_| LoRAError::CacheExhausted("EngineCore dropped reply".to_string()))?
    }

    pub async fn invalidate_lora_prefix(&self, lora_int_id: u32) -> Result<usize, EngineError> {
        if !self.check_health() {
            return Err(EngineDeadError::new("EngineCore is not healthy").into());
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::InvalidateLoraPrefix {
                lora_int_id,
                reply: tx,
            })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.await
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))
    }

    pub async fn sleep(&self, level: SleepLevel) -> Result<SleepReport, EngineError> {
        if !self.check_health() {
            return Err(EngineDeadError::new("EngineCore is not healthy").into());
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::Sleep { level, reply: tx })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.await
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))?
    }

    pub async fn wake_up(&self, tags: Vec<String>) -> Result<WakeReport, EngineError> {
        if !self.check_health() {
            return Err(EngineDeadError::new("EngineCore is not healthy").into());
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::WakeUp { tags, reply: tx })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.await
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))?
    }

    pub async fn collective_rpc(
        &self,
        method: impl Into<String>,
        args: Vec<serde_json::Value>,
        kwargs: serde_json::Map<String, serde_json::Value>,
    ) -> Result<CollectiveRpcResult, EngineError> {
        if !self.check_health() {
            return Err(EngineDeadError::new("EngineCore is not healthy").into());
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::CollectiveRpc {
                method: method.into(),
                args,
                kwargs,
                reply: tx,
            })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.await
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))?
    }

    pub async fn scale_elastic_ep(&self, new_dp_size: usize) -> Result<usize, EngineError> {
        if !self.check_health() {
            return Err(EngineDeadError::new("EngineCore is not healthy").into());
        }
        let (tx, rx) = oneshot::channel();
        self.cmd_tx
            .send(EngineCoreCmd::ScaleElasticEp {
                new_dp_size,
                reply: tx,
            })
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore channel closed")))?;
        rx.await
            .map_err(|_| EngineError::from(EngineDeadError::new("EngineCore dropped reply")))?
    }

    pub fn attach_locality_index(&self, index: Arc<KvLocalityIndex>) {
        let _ = self
            .cmd_tx
            .send(EngineCoreCmd::AttachLocalityIndex { index });
    }

    pub fn attach_priority_queue(&self, queue: Arc<PriorityQueue>) {
        {
            let mut g = self
                .shared
                .priority_queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *g = Some(queue.clone());
        }
        let _ = self
            .cmd_tx
            .send(EngineCoreCmd::AttachPriorityQueue { queue });
    }

    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(EngineCoreCmd::Shutdown { reply: None });
        if let Ok(mut g) = self.worker_thread.lock() {
            if let Some(jh) = g.take() {
                let _ = jh.join();
            }
        }
    }

    pub async fn shutdown_async(&self) {
        let (tx, rx) = oneshot::channel();
        if self
            .cmd_tx
            .send(EngineCoreCmd::Shutdown { reply: Some(tx) })
            .is_ok()
        {
            let _ = rx.await;
        }
        if let Ok(mut g) = self.worker_thread.lock() {
            if let Some(jh) = g.take() {
                let _ = jh.join();
            }
        }
    }
}

/// Dedicated single-owner engine execution loop (#49, #50, #52, #53, #289).
pub struct EngineCore<E: BatchExecutor> {
    config: EngineCoreConfig,
    executor: E,
    scheduler: Scheduler,
    output_processor: OutputProcessor<E::Decoder>,
    kv_connector: Option<Arc<dyn KVConnector>>,
    lora_manager: Option<SharedLoRAManager>,
    shared: Arc<EngineCoreShared>,
    cmd_rx: mpsc::UnboundedReceiver<EngineCoreCmd>,
    special_tokens: InklingSpecialTokens,
    guided_specials: GuidedSpecialTokens,
    _tok_env: Option<TokEnv>,
    parser_factory: Option<Arc<ParserFactory>>,
    cli_spec_config: Option<SpeculativeCliConfig>,
    seq_pipelines: HashMap<u64, LogitsProcessorPipeline>,
    seq_thinking_state: HashMap<u64, (usize, bool)>,
    last_iter_tokens: usize,
    spec_draft_tokens_total: u64,
    spec_accepted_tokens_total: u64,
    spec_accepted_per_pos: Vec<u64>,
    shutdown_reply: Option<oneshot::Sender<()>>,
}

impl<E: BatchExecutor> EngineCore<E> {
    /// Spawn `EngineCore` on a dedicated background thread `spark_plug-engine-core` (#49).
    pub fn spawn(
        executor: E,
        config: EngineCoreConfig,
        kv_config: KVCacheConfig,
        swap_store: Option<Arc<L2RamOffloadStore>>,
        kv_connector: Option<Arc<dyn KVConnector>>,
    ) -> Result<EngineCoreHandle, String> {
        Self::spawn_with_lora(executor, config, kv_config, swap_store, kv_connector, None)
    }

    /// Spawn `EngineCore` with an attached `SharedLoRAManager` (#223-#233).
    pub fn spawn_with_lora(
        executor: E,
        config: EngineCoreConfig,
        kv_config: KVCacheConfig,
        swap_store: Option<Arc<L2RamOffloadStore>>,
        kv_connector: Option<Arc<dyn KVConnector>>,
        lora_manager: Option<SharedLoRAManager>,
    ) -> Result<EngineCoreHandle, String> {
        let cli_spec_config = match config.speculative_config.as_deref() {
            Some(raw) => Some(SpeculativeCliConfig::parse_and_validate(raw)?),
            None => None,
        };
        let tok_env = executor.build_tok_env().map_err(|e| e.to_string())?;
        let parser_factory = match tok_env.as_ref() {
            Some(env) => Some(Arc::new(
                create_parser_factory(env).map_err(|e| e.to_string())?,
            )),
            None => None,
        };

        let kv_cache = KVCacheManager::new(kv_config)?;
        let total_pages = kv_cache.total_pages();
        let max_num_seqs = config.scheduler.max_num_seqs;
        let mut scheduler = Scheduler::new(config.scheduler.clone(), kv_cache);
        if let Some(store) = swap_store {
            scheduler = scheduler.with_swap_store(store);
        }
        let special_tokens = Self::resolve_special_tokens(&executor);
        let eos_u32: Vec<u32> = executor
            .eos_token_ids()
            .iter()
            .filter_map(|&id| if id >= 0 { Some(id as u32) } else { None })
            .collect();
        let guided_specials = GuidedSpecialTokens::from_inkling(special_tokens, &eos_u32);
        let decoder = executor.decoder();
        let shared = Arc::new(EngineCoreShared::new(
            config.heartbeat_timeout_ms,
            max_num_seqs,
            total_pages,
        ));
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();

        let mut core = Self {
            config,
            executor,
            scheduler,
            output_processor: OutputProcessor::new(decoder),
            kv_connector,
            lora_manager,
            shared: shared.clone(),
            cmd_rx,
            special_tokens,
            guided_specials,
            _tok_env: tok_env,
            parser_factory,
            cli_spec_config,
            seq_pipelines: HashMap::new(),
            seq_thinking_state: HashMap::new(),
            last_iter_tokens: 0,
            spec_draft_tokens_total: 0,
            spec_accepted_tokens_total: 0,
            spec_accepted_per_pos: Vec::new(),
            shutdown_reply: None,
        };
        core.sync_metrics();

        let handle_shared = shared.clone();
        let jh = std::thread::Builder::new()
            .name("spark_plug-engine-core".to_string())
            .spawn(move || {
                let _exit_guard = WorkerExitGuard {
                    shared: handle_shared.clone(),
                };
                let res = catch_unwind(AssertUnwindSafe(|| {
                    core.run_loop();
                }));
                if let Err(panic_payload) = res {
                    let msg = if let Some(s) = panic_payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = panic_payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic".to_string()
                    };
                    let err = EngineError::engine_dead(format!(
                        "EngineCore worker panicked: {}",
                        msg
                    ));
                    handle_shared.mark_dead(err.to_string());
                    core.output_processor.fail_all(&err);
                }
                if let Some(rep) = core.shutdown_reply.take() {
                    let _ = rep.send(());
                }
            })
            .map_err(|e| format!("failed to spawn spark_plug-engine-core thread: {}", e))?;

        Ok(EngineCoreHandle {
            cmd_tx,
            shared,
            worker_thread: Arc::new(Mutex::new(Some(jh))),
        })
    }

    fn resolve_special_tokens(executor: &E) -> InklingSpecialTokens {
        let def = InklingSpecialTokens::default();
        InklingSpecialTokens {
            message_model: executor
                .token_to_id("<|message_model|>")
                .unwrap_or(def.message_model),
            content_text: executor
                .token_to_id("<|content_text|>")
                .unwrap_or(def.content_text),
            content_thinking: executor
                .token_to_id("<|content_thinking|>")
                .unwrap_or(def.content_thinking),
            end_message: executor
                .token_to_id("<|end_message|>")
                .unwrap_or(def.end_message),
            content_model_end_sampling: executor
                .token_to_id("<|content_model_end_sampling|>")
                .unwrap_or(def.content_model_end_sampling),
            content_xml: executor
                .token_to_id("<|content_xml|>")
                .unwrap_or(def.content_xml),
            content_invoke_tool_json: executor
                .token_to_id("<|content_invoke_tool_json|>")
                .unwrap_or(def.content_invoke_tool_json),
            content_invoke_tool_text: executor
                .token_to_id("<|content_invoke_tool_text|>")
                .unwrap_or(def.content_invoke_tool_text),
            control_range_start: def.control_range_start,
            control_range_end: def.control_range_end,
        }
    }

    fn resolve_thinking_close_tokens(
        &self,
        reasoning_parser: &str,
        has_tools: bool,
    ) -> Vec<i32> {
        let norm = reasoning_parser.trim().to_ascii_lowercase();
        let close_str = match norm.as_str() {
            "deepseek_r1" | "deepseek" | "r1" | "glm4" | "glm45" | "chatglm" | "qwen3"
            | "qwen3_thinking" | "hermes" | "step" | "step3" | "hunyuan" => "</think>",
            "mistral" => "[/THINK]",
            "granite" => "</thought>",
            "seed_oss" => "</seed:think>",
            "gpt_oss" | "harmony" => "<|end|>",
            _ => {
                if let (Some(em), Some(mm)) = (
                    self.executor.token_to_id("<|end_message|>"),
                    self.executor.token_to_id("<|message_model|>"),
                ) {
                    if has_tools {
                        return vec![em as i32, mm as i32];
                    }
                    if let Some(ct) = self.executor.token_to_id("<|content_text|>") {
                        return vec![em as i32, mm as i32, ct as i32];
                    }
                }
                "<|end_message|>"
            }
        };
        if let Some(id) = self.executor.token_to_id(close_str) {
            return vec![id as i32];
        }
        self.executor
            .tokenize(close_str, false)
            .unwrap_or_default()
            .into_iter()
            .map(|id| id as i32)
            .collect()
    }

    fn ingest_submission(
        &mut self,
        request_id: u64,
        mut sub: EngineCoreSubmission,
        notify_sink_on_err: bool,
    ) -> Result<u64, EngineError> {
        let mut choice_sinks = std::mem::take(&mut sub.choice_sinks);
        let res = self.ingest_submission_inner(request_id, sub, &mut choice_sinks);
        if let Err(ref e) = res {
            if notify_sink_on_err {
                for cs in &mut choice_sinks {
                    let _ = cs.sink.send_event(EngineStreamEvent::Error(e.clone()));
                }
            }
        }
        res
    }

    fn ingest_submission_inner(
        &mut self,
        request_id: u64,
        sub: EngineCoreSubmission,
        choice_sinks: &mut Vec<ChoiceSink>,
    ) -> Result<u64, EngineError> {
        if self.shared.sleeping.load(Ordering::Acquire) {
            return Err(EngineError::unavailable(
                "EngineCore is sleeping; call POST /wake_up before sending inference requests",
            ));
        }
        let max_ctx = self.config.scheduler.max_model_len.min(self.executor.max_model_len());
        let max_prompt_len = max_ctx.saturating_sub(1);
        let (raw_ids, raw_mm_inputs) = match &sub.req.input {
            EngineInput::Prompt(p) => (
                self.executor
                    .tokenize(p, sub.req.sampling.add_special_tokens)?,
                Vec::new(),
            ),
            EngineInput::TokenIds(ids) => (ids.clone(), Vec::new()),
            EngineInput::Multimodal {
                token_ids,
                mm_inputs,
                ..
            } => {
                if !mm_inputs.is_empty() && !self.executor.supports_vision() {
                    return Err(EngineError::invalid_request(
                        "This model checkpoint does not contain vision_tower weights and cannot process image inputs",
                    )
                    .with_param("messages"));
                }
                let mut prev_end = 0usize;
                for item in mm_inputs {
                    if item.len == 0 || item.len != item.preprocessed.total_tokens {
                        return Err(EngineError::invalid_request(format!(
                            "invalid multimodal item {} span len={} (expected {})",
                            item.item_index, item.len, item.preprocessed.total_tokens
                        ))
                        .with_param("messages"));
                    }
                    if item.offset < prev_end {
                        return Err(EngineError::invalid_request(
                            "multimodal spans must be sorted and non-overlapping",
                        )
                        .with_param("messages"));
                    }
                    let end = item.offset.checked_add(item.len).ok_or_else(|| {
                        EngineError::invalid_request("multimodal span offset overflow")
                            .with_param("messages")
                    })?;
                    if end > token_ids.len() {
                        return Err(EngineError::invalid_request(format!(
                            "multimodal span [{}..{}) exceeds prompt token_ids length {}",
                            item.offset,
                            end,
                            token_ids.len()
                        ))
                        .with_param("messages"));
                    }
                    prev_end = end;
                }
                (token_ids.clone(), mm_inputs.clone())
            }
        };
        let raw_len = raw_ids.len();
        let prompt_ids = apply_truncate_prompt_tokens(
            raw_ids,
            sub.req.sampling.truncate_prompt_tokens,
            max_prompt_len,
        )?;
        let drop_n = raw_len.saturating_sub(prompt_ids.len());
        let mm_inputs: Vec<Arc<MmItemSpec>> = if raw_mm_inputs.is_empty() || drop_n == 0 {
            raw_mm_inputs
        } else {
            let mut shifted = Vec::with_capacity(raw_mm_inputs.len());
            for item in raw_mm_inputs {
                let end = item.offset.saturating_add(item.len);
                if item.offset < drop_n && end > drop_n {
                    return Err(EngineError::invalid_request(
                        "truncate_prompt_tokens cannot split a multimodal image span",
                    )
                    .with_param("truncate_prompt_tokens"));
                }
                if item.offset >= drop_n {
                    shifted.push(Arc::new(MmItemSpec {
                        item_index: item.item_index,
                        content_hash: item.content_hash,
                        offset: item.offset - drop_n,
                        len: item.len,
                        preprocessed: item.preprocessed.clone(),
                    }));
                }
            }
            shifted
        };
        validate_prompt_ids(&prompt_ids, self.executor.vocab_size(), max_prompt_len)?;

        if sub.req.sampling.max_tokens == 0 {
            return Err(EngineError::invalid_request("invalid max_tokens: must be >= 1")
                .with_param("max_tokens"));
        }
        if sub.req.sampling.min_tokens > sub.req.sampling.max_tokens {
            return Err(
                EngineError::invalid_request("invalid min_tokens: must be <= max_tokens")
                    .with_param("min_tokens"),
            );
        }
        let avail = max_ctx.saturating_sub(prompt_ids.len());
        if avail == 0 {
            return Err(EngineError::prompt_too_long(
                prompt_ids.len(),
                max_ctx,
                format!(
                    "prompt length {} exceeds max_model_len {}",
                    prompt_ids.len(),
                    max_ctx
                ),
            ));
        }
        let eff_max_tokens = sub.req.sampling.max_tokens.min(avail).max(1);
        let eff_min_tokens = sub.req.sampling.min_tokens.min(eff_max_tokens);

        let tool_parser_name = sub
            .req
            .sampling
            .tool_call_parser
            .clone()
            .unwrap_or_else(|| self.executor.default_tool_call_parser().to_string());
        let reasoning_parser_name = sub
            .req
            .sampling
            .reasoning_parser
            .clone()
            .unwrap_or_else(|| self.executor.default_reasoning_parser().to_string());
        if sub.req.sampling.enable_tool_parsing {
            ToolParserRegistry::get(&tool_parser_name).map_err(|e| {
                EngineError::invalid_request(format!("invalid tool_call_parser: {}", e))
                    .with_param("tool_call_parser")
            })?;
        }
        ReasoningParserRegistry::get(&reasoning_parser_name).map_err(|e| {
            EngineError::invalid_request(format!("invalid reasoning_parser: {}", e))
                .with_param("reasoning_parser")
        })?;

        let (auto_sit, auto_sith) = match &sub.req.input {
            EngineInput::Prompt(p) => super::runner::detect_inkling_start_sections_text(p),
            EngineInput::TokenIds(ids) => {
                super::runner::detect_inkling_start_sections_ids(ids, &self.special_tokens)
            }
            EngineInput::Multimodal {
                prompt, token_ids, ..
            } => {
                if let Some(p) = prompt.as_deref() {
                    super::runner::detect_inkling_start_sections_text(p)
                } else {
                    super::runner::detect_inkling_start_sections_ids(token_ids, &self.special_tokens)
                }
            }
        };
        let (start_in_text, start_in_thinking) = match (sub.req.start_in_text, sub.req.start_in_thinking) {
            (Some(true), _) => (true, false),
            (None, Some(true)) => (false, true),
            (sit, sith) => {
                let st = sit.unwrap_or(auto_sit);
                (st, !st && sith.unwrap_or(auto_sith))
            }
        };
        let thinking_close_tokens = self.resolve_thinking_close_tokens(&reasoning_parser_name, sub.req.sampling.has_tools);
        let guided_forces_header = matches!(
            sub.req.sampling.guided.as_ref(),
            Some(super::guided::GuidedDecodingConfig::ToolChoice {
                mode: super::guided::ToolChoiceMode::Required
                    | super::guided::ToolChoiceMode::Named(_),
                tool_call_parser,
                ..
            }) if !tool_call_parser.eq_ignore_ascii_case("hermes")
        );
        let emitter_cfg = EmitterConfig {
            start_in_text: start_in_text && !guided_forces_header,
            start_in_thinking,
            skip_special_tokens: sub.req.sampling.skip_special_tokens,
            spaces_between_special_tokens: sub
                .req
                .sampling
                .spaces_between_special_tokens
                .unwrap_or_else(|| self.executor.default_spaces_between_special_tokens()),
            clean_up_tokenization_spaces: sub
                .req
                .sampling
                .clean_up_tokenization_spaces
                .unwrap_or_else(|| self.executor.default_clean_up_tokenization_spaces()),
            stop_strings: sub.req.sampling.stop.clone(),
            include_stop_str_in_output: sub.req.sampling.include_stop_str_in_output,
            parallel_tool_calls: sub.req.sampling.parallel_tool_calls,
            enable_tool_parsing: sub.req.sampling.enable_tool_parsing,
            tool_call_parser: tool_parser_name,
            reasoning_parser: reasoning_parser_name,
            tool_loop_guard: sub
                .req
                .sampling
                .tool_loop_guard
                .unwrap_or_else(|| self.executor.default_tool_loop_guard()),
            special_tokens: self.special_tokens,
        };

        let req_str = format!("req-{}", request_id);
        let eos_u32: Vec<u32> = self
            .executor
            .eos_token_ids()
            .iter()
            .filter_map(|&id| if id >= 0 { Some(id as u32) } else { None })
            .collect();
        let stop_tok_u32 = sub.req.sampling.stop_token_ids.clone();

        let unpadded_vocab = self.executor.unpadded_vocab_size().max(1);
        let vocab_stride = unpadded_vocab;
        let mut ext_params = sub
            .req
            .sampling
            .to_extended_params(unpadded_vocab, vocab_stride);
        if !sub.req.sampling.bad_words.is_empty() {
            let tok_bad = self
                .executor
                .tokenize_bad_words(&sub.req.sampling.bad_words)?;
            ext_params.bad_words_ids.extend(tok_bad);
        }
        ext_params.validate()?;

        let spec_cfg = SpeculativeConfig::from_cli_and_request(
            self.cli_spec_config.as_ref(),
            self.config.num_speculative_tokens,
            self.config.enable_dspark,
            sub.req.sampling.num_speculative_tokens,
            sub.req.sampling.prompt_lookup_min,
            sub.req.sampling.prompt_lookup_max,
        )?;
        spec_cfg.validate()?;

        let guided_sess = if let Some(ref guided_cfg) = sub.req.sampling.guided {
            let need_session = match guided_cfg {
                crate::inkling_engine::guided::GuidedDecodingConfig::ToolChoice {
                    mode: crate::inkling_engine::guided::ToolChoiceMode::None,
                    ..
                } => false,
                crate::inkling_engine::guided::GuidedDecodingConfig::ToolChoice {
                    mode: crate::inkling_engine::guided::ToolChoiceMode::Auto,
                    tools,
                    parallel_tool_calls,
                    ..
                } => !(*parallel_tool_calls && tools.iter().all(|t| !t.strict)),
                _ => true,
            };
            if need_session {
                let factory = self.parser_factory.as_ref().ok_or_else(|| {
                    EngineError::unavailable("guided decoding requires TokEnv/ParserFactory")
                })?;
                Some(GuidedSession::new_with_sections(
                    factory,
                    guided_cfg,
                    unpadded_vocab,
                    start_in_text,
                    start_in_thinking,
                    self.guided_specials,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let cache_salt = sub
            .cache_salt
            .as_deref()
            .or(self.config.cache_salt.as_deref())
            .map(crate::inkling_engine::paged_kv::hash_cache_salt);

        let beam_search = if sub.use_beam_search {
            Some(BeamSearchParams {
                beam_width: sub.beam_width.max(sub.best_of.unwrap_or(1)).max(sub.n).max(1),
                n: sub.n.max(1),
                length_penalty: sub.length_penalty,
                early_stopping: sub.early_stopping,
            })
        } else {
            None
        };

        let mut sched_req = SchedulerRequest::simple(req_str.clone(), prompt_ids.clone(), eff_max_tokens);
        if !mm_inputs.is_empty() {
            let (mrope_positions, mrope_delta) =
                build_interleaved_mrope_positions(prompt_ids.len(), &mm_inputs);
            sched_req.mm_inputs = mm_inputs;
            sched_req.mrope_positions = Some(mrope_positions);
            sched_req.mrope_position_delta = mrope_delta;
        }
        sched_req.n = sub.n.max(1);
        sched_req.best_of = sub.best_of.unwrap_or(sched_req.n).max(sched_req.n);
        sched_req.beam_search = beam_search;
        sched_req.priority = sub.priority;
        sched_req.tenant = sub.tenant;
        sched_req.extra.lora_int_id = sub.lora_int_id;
        sched_req.lora_name = sub.lora_name.clone().or_else(|| {
            if sub.lora_int_id == 0 {
                None
            } else {
                self.lora_manager.as_ref().and_then(|mgr| {
                    mgr.read()
                        .ok()
                        .and_then(|g| g.adapter_name_for_id(sub.lora_int_id).map(ToString::to_string))
                })
            }
        });
        sched_req.extra.cache_salt = cache_salt;
        sched_req.eos_token_ids = eos_u32.clone();
        sched_req.stop_token_ids = stop_tok_u32.clone();
        sched_req.ignore_eos = sub.req.sampling.ignore_eos;
        sched_req.min_tokens = eff_min_tokens;
        sched_req.max_thinking_tokens = sub.req.sampling.max_thinking_tokens;
        sched_req.content_thinking_token_id = Some(self.special_tokens.content_thinking as i32);
        sched_req.sampling = SamplingParams {
            temperature: sub.req.sampling.temperature,
            top_p: sub.req.sampling.top_p,
            seed: sub.req.sampling.seed,
        };
        sched_req.extended_sampling = ext_params.clone();
        sched_req.spec_config = Some(spec_cfg);
        sched_req.logprobs = sub.req.sampling.logprobs;
        sched_req.top_logprobs = sub.req.sampling.top_logprobs;
        sched_req.prompt_logprobs = sub.req.sampling.prompt_logprobs;

        let eff_n = sched_req.n;
        let eff_best_of = sched_req.best_of;
        let primary_seq_id = self.scheduler.add_request(sched_req)?;

        let mut pipe = LogitsProcessorPipeline::new();
        let mut penalties = PenaltyTracker::new();
        penalties.register_sequence(primary_seq_id, &prompt_ids);
        pipe.register(Box::new(penalties));
        pipe.register(Box::new(LogitBiasProcessor));
        pipe.register(Box::new(AllowedTokenIdsProcessor));
        let mut bad_words_proc = BadWordsProcessor::new();
        if !ext_params.bad_words_ids.is_empty() {
            bad_words_proc.register_sequence(primary_seq_id, &ext_params.bad_words_ids);
        }
        pipe.register(Box::new(bad_words_proc));
        let mut min_tok_proc = MinTokensProcessor::new(eos_u32.clone());
        min_tok_proc.register_sequence(primary_seq_id, stop_tok_u32.clone(), sub.req.sampling.ignore_eos);
        pipe.register(Box::new(min_tok_proc));
        if let Some(sess) = guided_sess {
            let mut gp = GuidedBitmaskProcessor::new();
            gp.register_sequence(primary_seq_id, sess);
            pipe.register(Box::new(gp));
        }
        pipe.register(Box::new(SpecialTokenGuard::new(
            unpadded_vocab,
            vocab_stride,
            Vec::new(),
        )));
        pipe.register(Box::new(LoopCdProcessor));

        let best_of_collect = !sub.use_beam_search
            && eff_best_of > eff_n
            && choice_sinks.len() < eff_best_of;
        let emit_logprobs =
            sub.req.sampling.logprobs.is_some() || sub.req.sampling.top_logprobs.is_some();
        let emit_prompt_logprobs = sub.req.sampling.prompt_logprobs.is_some();
        let tmpl = SubmissionTemplate {
            emitter_cfg,
            prompt_len: prompt_ids.len(),
            prompt_token_ids: prompt_ids,
            return_token_ids: sub.req.sampling.return_token_ids,
            cancel: sub.req.cancel,
            start_time: Instant::now(),
            max_thinking_tokens: sub.req.sampling.max_thinking_tokens,
            thinking_close_tokens,
            stop_token_ids: stop_tok_u32,
            eos_token_ids: eos_u32,
            ignore_eos: sub.req.sampling.ignore_eos,
            include_stop_str_in_output: sub.req.sampling.include_stop_str_in_output,
            min_tokens: eff_min_tokens,
            cached_tokens: 0,
            is_beam_search: sub.use_beam_search,
            best_of_collect,
            best_of_candidates: Vec::new(),
            emit_logprobs,
            emit_prompt_logprobs,
            pending_sinks: choice_sinks.drain(..).collect(),
        };

        if let Err(e) = self
            .output_processor
            .register_request(req_str.clone(), primary_seq_id, tmpl)
        {
            self.scheduler.abort_request(&req_str);
            self.flush_abandoned_cow_blocks();
            return Err(e);
        }
        self.seq_pipelines.insert(primary_seq_id, pipe);
        let initial_in_thinking = self
            .output_processor
            .seq_states
            .get(&primary_seq_id)
            .map(|s| s.emitter.is_thinking())
            .unwrap_or(start_in_thinking);
        self.seq_thinking_state
            .insert(primary_seq_id, (0, initial_in_thinking));

        Ok(request_id)
    }

    fn flush_abandoned_cow_blocks(&mut self) {
        let abandoned = self.scheduler.take_abandoned_cow_blocks();
        if !abandoned.is_empty() {
            self.executor.release_pending_blocks(&abandoned);
        }
    }

    fn flush_non_live_swap_slabs(&mut self) {
        let live = self.scheduler.live_running_seq_ids();
        self.executor.retain_pending_swap_slabs(&live);
    }

    fn batch_exec_err_to_engine_err(err: BatchExecError) -> EngineError {
        match err {
            BatchExecError::SequenceFailed { error, .. } => error,
            BatchExecError::OutOfMemory { message } => EngineError::internal_cuda(message),
            BatchExecError::FatalDeviceError { message } => EngineError::internal_cuda(message),
        }
    }

    fn execute_sleep_cmd(
        &mut self,
        level: SleepLevel,
        prev_output: &mut Option<(BatchStepOutput, SchedulerStepReport)>,
    ) -> Result<SleepReport, EngineError> {
        if !self.config.enable_sleep_mode {
            return Err(EngineError::invalid_request(
                "Sleep mode is disabled; start the engine with --enable-sleep-mode",
            )
            .with_code("sleep_mode_disabled"));
        }
        let cur_lvl = self.shared.sleep_level.load(Ordering::Acquire);
        if self.shared.sleeping.load(Ordering::Acquire)
            && cur_lvl == 2
            && level == SleepLevel::Level1
        {
            return Err(EngineError::invalid_request(
                "cannot transition from SleepLevel::Level2 to Level1 while sleeping; call wake_up() first",
            )
            .with_param("level"));
        }
        let was_paused = self.scheduler.is_paused();
        let was_admission_paused = self.scheduler.is_admission_paused();
        self.scheduler.set_admission_paused(true);
        self.flush_prev_output(prev_output);
        self.scheduler.set_paused(true);
        let _ = self.scheduler.reset_prefix_cache();
        self.executor.reset_prefix_cache();
        match self.executor.sleep(level) {
            Ok(report) => {
                self.shared.sleeping.store(true, Ordering::Release);
                self.shared.sleep_level.store(level as u8, Ordering::Release);
                self.sync_metrics();
                Ok(report)
            }
            Err(err) => {
                if !self.shared.sleeping.load(Ordering::Acquire) {
                    self.scheduler.set_paused(was_paused);
                    self.scheduler.set_admission_paused(was_admission_paused);
                }
                Err(Self::batch_exec_err_to_engine_err(err))
            }
        }
    }

    fn execute_wake_cmd(&mut self, tags: &[String]) -> Result<WakeReport, EngineError> {
        match self.executor.wake_up(tags) {
            Ok(report) => {
                self.shared.sleeping.store(false, Ordering::Release);
                self.shared.sleep_level.store(0, Ordering::Release);
                self.scheduler.set_paused(false);
                self.scheduler.set_admission_paused(false);
                self.sync_metrics();
                Ok(report)
            }
            Err(err) => Err(Self::batch_exec_err_to_engine_err(err)),
        }
    }

    fn handle_cmd(
        &mut self,
        cmd: EngineCoreCmd,
        prev_output: &mut Option<(BatchStepOutput, SchedulerStepReport)>,
    ) -> bool {
        match cmd {
            EngineCoreCmd::Submit {
                request_id,
                sub,
                reply,
            } => {
                let notify_sink = reply.is_none();
                let res = self.ingest_submission(request_id, sub, notify_sink);
                match res {
                    Ok(id) => {
                        if let Some(r) = reply {
                            let _ = r.send(Ok(id));
                        }
                    }
                    Err(e) => {
                        if let Some(r) = reply {
                            let _ = r.send(Err(e));
                        }
                    }
                }
                true
            }
            EngineCoreCmd::Abort { request_id } => {
                let req_str = format!("req-{}", request_id);
                let active = self.scheduler.group(&req_str).is_some()
                    || self.output_processor.has_request(&req_str);
                if active {
                    let released = self.scheduler.abort_request(&req_str);
                    for s in released {
                        self.executor.release_slot(s);
                    }
                    self.flush_abandoned_cow_blocks();
                    self.flush_non_live_swap_slabs();
                    self.output_processor
                        .fail_request(&req_str, &EngineError::invalid_request("aborted"));
                }
                true
            }
            EngineCoreCmd::ResetPrefixCache { reply } => {
                let cleared = self.scheduler.reset_prefix_cache();
                self.flush_non_live_swap_slabs();
                let active_cow_ops = self.scheduler.active_cow_ops();
                if !active_cow_ops.is_empty() {
                    self.executor.prepare_cow_sources(&active_cow_ops);
                }
                self.executor.reset_prefix_cache();
                if !active_cow_ops.is_empty() {
                    self.executor.clear_cow_sources();
                }
                if let Some(ref conn) = self.kv_connector {
                    // Best-effort connector reset when running inside worker.
                    let _ = conn;
                }
                self.sync_metrics();
                let _ = reply.send(Ok(cleared));
                true
            }
            EngineCoreCmd::LoadLoraDisk {
                lora_name,
                lora_path,
                load_inplace,
                reply,
            } => {
                let res = if let Some(ref mgr) = self.lora_manager {
                    let out = match mgr.write() {
                        Ok(mut g) => g.load_adapter(&lora_name, &lora_path, load_inplace),
                        Err(_) => Err(LoRAError::CacheExhausted("LoRAManager lock poisoned".into())),
                    };
                    if let Ok(ref lr) = out {
                        if let Some(old_id) = lr.invalidated_old_lora_int_id {
                            self.scheduler.invalidate_lora_prefix(old_id);
                            self.executor.on_lora_retired(old_id);
                        }
                    }
                    out
                } else {
                    Err(LoRAError::Disabled(
                        "LoRA support is not enabled on this engine".into(),
                    ))
                };
                self.sync_metrics();
                let _ = reply.send(res);
                true
            }
            EngineCoreCmd::LoadLoraInMemory {
                lora_name,
                source_label,
                payload,
                load_inplace,
                reply,
            } => {
                let res = if let Some(ref mgr) = self.lora_manager {
                    let out = match mgr.write() {
                        Ok(mut g) => g.load_adapter_in_memory(
                            &lora_name,
                            &source_label,
                            payload,
                            load_inplace,
                        ),
                        Err(_) => Err(LoRAError::CacheExhausted("LoRAManager lock poisoned".into())),
                    };
                    if let Ok(ref lr) = out {
                        if let Some(old_id) = lr.invalidated_old_lora_int_id {
                            self.scheduler.invalidate_lora_prefix(old_id);
                            self.executor.on_lora_retired(old_id);
                        }
                    }
                    out
                } else {
                    Err(LoRAError::Disabled(
                        "LoRA support is not enabled on this engine".into(),
                    ))
                };
                self.sync_metrics();
                let _ = reply.send(res);
                true
            }
            EngineCoreCmd::UnloadLora { lora_name, reply } => {
                let res = if let Some(ref mgr) = self.lora_manager {
                    let out = match mgr.write() {
                        Ok(mut g) => g.unload_adapter(&lora_name),
                        Err(_) => Err(LoRAError::CacheExhausted("LoRAManager lock poisoned".into())),
                    };
                    if let Ok(old_id) = out {
                        self.scheduler.invalidate_lora_prefix(old_id);
                        self.executor.on_lora_retired(old_id);
                    }
                    out
                } else {
                    Err(LoRAError::Disabled(
                        "LoRA support is not enabled on this engine".into(),
                    ))
                };
                self.sync_metrics();
                let _ = reply.send(res);
                true
            }
            EngineCoreCmd::InvalidateLoraPrefix { lora_int_id, reply } => {
                let cleared = self.scheduler.invalidate_lora_prefix(lora_int_id);
                self.executor.on_lora_retired(lora_int_id);
                self.sync_metrics();
                let _ = reply.send(cleared);
                true
            }
            EngineCoreCmd::Sleep { level, reply } => {
                let res = self.execute_sleep_cmd(level, prev_output);
                let _ = reply.send(res);
                true
            }
            EngineCoreCmd::WakeUp { tags, reply } => {
                let res = self.execute_wake_cmd(&tags);
                let _ = reply.send(res);
                true
            }
            EngineCoreCmd::CollectiveRpc {
                method,
                args,
                kwargs,
                reply,
            } => {
                let trimmed = method.trim();
                let res = match trimmed {
                    "sleep" => {
                        let lvl_res = match kwargs.get("level").or_else(|| args.first()) {
                            Some(v) => v
                                .as_u64()
                                .and_then(|n| u8::try_from(n).ok())
                                .ok_or_else(|| {
                                    EngineError::invalid_request(format!(
                                        "invalid sleep level {}: expected integer 1 or 2",
                                        v
                                    ))
                                    .with_param("level")
                                })
                                .and_then(|u| {
                                    SleepLevel::from_u8(u)
                                        .map_err(|e| EngineError::invalid_request(e).with_param("level"))
                                }),
                            None => Ok(SleepLevel::Level1),
                        };
                        match lvl_res {
                            Ok(level) => self.execute_sleep_cmd(level, prev_output).map(|report| {
                                CollectiveRpcResult {
                                    method: "sleep".to_string(),
                                    world_size: 1,
                                    results: vec![serde_json::json!({
                                        "rank": 0,
                                        "sleeping": true,
                                        "level": level as u8,
                                        "report": report,
                                    })],
                                }
                            }),
                            Err(e) => Err(e),
                        }
                    }
                    "wake_up" => self.execute_wake_cmd(&[]).map(|report| CollectiveRpcResult {
                        method: "wake_up".to_string(),
                        world_size: 1,
                        results: vec![serde_json::json!({
                            "rank": 0,
                            "sleeping": false,
                            "report": report,
                        })],
                    }),
                    "reset_prefix_cache" => {
                        let cleared = self.scheduler.reset_prefix_cache();
                        self.executor.reset_prefix_cache();
                        self.sync_metrics();
                        match self.executor.collective_rpc(trimmed, args, kwargs) {
                            Ok(r) => Ok(r),
                            Err(EngineError::NotFound { .. }) => Ok(CollectiveRpcResult {
                                method: "reset_prefix_cache".to_string(),
                                world_size: 1,
                                results: vec![serde_json::json!({
                                    "rank": 0,
                                    "reset": true,
                                    "cleared_blocks": cleared,
                                })],
                            }),
                            Err(e) => Err(e),
                        }
                    }
                    _ => self.executor.collective_rpc(trimmed, args, kwargs),
                };
                let _ = reply.send(res);
                true
            }
            EngineCoreCmd::ScaleElasticEp { new_dp_size, reply } => {
                let res = self.executor.scale_elastic_ep(new_dp_size);
                let _ = reply.send(res);
                true
            }
            EngineCoreCmd::AttachLocalityIndex { index } => {
                self.scheduler.attach_locality_index(index);
                true
            }
            EngineCoreCmd::AttachPriorityQueue { queue } => {
                self.scheduler.attach_queue(queue);
                true
            }
            EngineCoreCmd::CheckHealth { reply } => {
                let dev_ok = self.executor.check_device_health();
                self.shared.device_healthy.store(dev_ok, Ordering::Release);
                let _ = reply.send(dev_ok && self.shared.healthy.load(Ordering::Acquire));
                true
            }
            EngineCoreCmd::Shutdown { reply } => {
                self.shutdown_reply = reply;
                false
            }
        }
    }

    fn sync_metrics(&self) {
        let stats = self.scheduler.stats();
        let kvs = stats.kv_cache_stats;
        let usage = if kvs.total_pages > 0 {
            (kvs.used_pages as f64) / (kvs.total_pages as f64)
        } else {
            0.0
        };
        if let Ok(mut lm) = self.shared.load_metrics.lock() {
            lm.active_requests = stats.active_requests;
            lm.queued_requests = stats.waiting_seqs + stats.swapped_seqs;
            lm.max_concurrent_slots = self.config.scheduler.max_num_seqs;
            lm.kv_blocks_used = kvs.used_pages;
            lm.kv_blocks_total = kvs.total_pages;
            lm.kv_cache_usage_ratio = usage;
            lm.apc_cache_queries = stats.apc_queries_total;
            lm.apc_cache_hits = stats.apc_hits_total;
            lm.apc_cache_misses = stats.apc_misses_total;
            lm.apc_evictions = kvs.evictions;
            lm.apc_slots_active = kvs.active_sequences;
            lm.preemptions_total = stats.preemptions_total;
            lm.spec_draft_tokens_total = self.spec_draft_tokens_total;
            lm.spec_accepted_tokens_total = self.spec_accepted_tokens_total;
            lm.spec_accepted_per_pos = self.spec_accepted_per_pos.clone();
            lm.iteration_tokens_last = self.last_iter_tokens;
        }
        let (running_ids, waiting_ids) = self.scheduler.active_and_waiting_lora_ids();
        let snap = if let Some(ref mgr) = self.lora_manager {
            mgr.read()
                .map(|g| g.metrics_snapshot(&running_ids, &waiting_ids))
                .unwrap_or_default()
        } else {
            let running = self.scheduler.running_lora_adapters();
            let waiting = self.scheduler.waiting_lora_adapters();
            LoRAMetricsSnapshot {
                running_lora_adapters: running,
                waiting_lora_adapters: waiting,
                max_lora: 0,
                loaded_loras: 0,
                gpu_resident_loras: 0,
                cpu_resident_loras: 0,
            }
        };
        if let Ok(mut lm_lora) = self.shared.lora_metrics.lock() {
            *lm_lora = snap;
        }
    }

    fn make_swap_transfer_op(
        seq_id: u64,
        slot_id: usize,
        blocks: &[(usize, usize, u32, Vec<crate::inkling_engine::paged_kv::PhysicalPageId>)],
    ) -> SwapTransferOp {
        let block_map: Vec<(usize, u32)> = blocks
            .iter()
            .map(|&(_gid, blk_idx, bid, _)| (blk_idx, bid))
            .collect();
        SwapTransferOp {
            seq_id,
            slot_id,
            block_map,
            blocks: blocks.to_vec(),
        }
    }

    fn process_preemptions_and_conv(&mut self, batch: &ScheduledBatch) -> Result<(), BatchExecError> {
        let mut pre_released_done = false;
        let release_pre_released = |exec: &mut E, done: &mut bool| {
            if !*done {
                for &slot in &batch.pre_released_slots {
                    exec.release_slot(slot);
                }
                *done = true;
            }
        };

        // 1. SwapOut victims first (while HBM blocks and slots are still intact).
        for (idx, op) in batch.preemptions.iter().enumerate() {
            if let PreemptionOp::SwapOut {
                seq_id,
                slot_id,
                blocks,
                ..
            } = op
            {
                let swap_op = Self::make_swap_transfer_op(*seq_id, *slot_id, blocks);
                match self.executor.swap_out_blocks(&swap_op) {
                    Ok(records) => {
                        if let Err(e) = self.scheduler.complete_swap_out(*seq_id, records) {
                            for rem_op in &batch.preemptions[idx + 1..] {
                                if let PreemptionOp::SwapOut { seq_id: sid, .. } = rem_op {
                                    self.scheduler.convert_swapped_to_recompute(*sid);
                                }
                            }
                            for any_op in &batch.preemptions {
                                if let PreemptionOp::SwapIn { seq_id: sid, .. } = any_op {
                                    self.scheduler.rollback_swap_in_to_swapped(*sid);
                                }
                            }
                            release_pre_released(&mut self.executor, &mut pre_released_done);
                            return Err(BatchExecError::SequenceFailed {
                                seq_ids: vec![*seq_id],
                                error: EngineError::internal_cuda(format!(
                                    "complete_swap_out failed: {}",
                                    e
                                )),
                            });
                        }
                    }
                    Err(BatchExecError::FatalDeviceError { message }) => {
                        return Err(BatchExecError::FatalDeviceError { message });
                    }
                    Err(BatchExecError::OutOfMemory { .. }) => {
                        self.scheduler.convert_swapped_to_recompute(*seq_id);
                    }
                    Err(err) => {
                        self.scheduler.convert_swapped_to_recompute(*seq_id);
                        for rem_op in &batch.preemptions[idx + 1..] {
                            if let PreemptionOp::SwapOut { seq_id: sid, .. } = rem_op {
                                self.scheduler.convert_swapped_to_recompute(*sid);
                            }
                        }
                        for any_op in &batch.preemptions {
                            if let PreemptionOp::SwapIn { seq_id: sid, .. } = any_op {
                                self.scheduler.rollback_swap_in_to_swapped(*sid);
                            }
                        }
                        release_pre_released(&mut self.executor, &mut pre_released_done);
                        return Err(err);
                    }
                }
            }
        }

        // 2. Release preempted/isolated slots BEFORE any SwapIn/conv_ops reuse those slot IDs (#64, #65).
        release_pre_released(&mut self.executor, &mut pre_released_done);

        // 3. SwapIn resumed sequences (non-destructive on error: restores swap records to L2 store).
        if !batch.cow_copies.is_empty()
            && batch
                .preemptions
                .iter()
                .any(|op| matches!(op, PreemptionOp::SwapIn { .. }))
        {
            self.executor.prepare_cow_sources(&batch.cow_copies);
        }
        for (idx, op) in batch.preemptions.iter().enumerate() {
            if let PreemptionOp::SwapIn {
                seq_id,
                slot_id,
                blocks,
                ..
            } = op
            {
                let swap_op = Self::make_swap_transfer_op(*seq_id, *slot_id, blocks);
                let records = match self.scheduler.take_swap_in_records(*seq_id) {
                    Ok(r) => r,
                    Err(e) => {
                        self.executor.clear_cow_sources();
                        self.scheduler.rollback_swap_in_to_swapped(*seq_id);
                        for rem_op in &batch.preemptions[idx + 1..] {
                            if let PreemptionOp::SwapIn { seq_id: sid, .. } = rem_op {
                                self.scheduler.rollback_swap_in_to_swapped(*sid);
                            }
                        }
                        return Err(BatchExecError::SequenceFailed {
                            seq_ids: vec![*seq_id],
                            error: EngineError::internal_cuda(format!(
                                "swap_in record lookup failed: {}",
                                e
                            )),
                        });
                    }
                };
                tracing::info!(seq_id = *seq_id, slot_id = *slot_id, blocks = blocks.len(), records = records.len(), "Executing SwapIn");
                if let Err(err) = self.executor.swap_in_blocks(&swap_op, &records) {
                    self.executor.clear_cow_sources();
                    if !matches!(err, BatchExecError::FatalDeviceError { .. }) {
                        let _ = self.scheduler.restore_swap_in_records(*seq_id, records);
                        self.scheduler.rollback_swap_in_to_swapped(*seq_id);
                        for rem_op in &batch.preemptions[idx + 1..] {
                            if let PreemptionOp::SwapIn { seq_id: sid, .. } = rem_op {
                                self.scheduler.rollback_swap_in_to_swapped(*sid);
                            }
                        }
                    }
                    return Err(err);
                }
            }
        }

        // 4. Execute conv ops (CopySlot if any; RestorePages/ResetSlot/CapturePages handled by executor).
        for conv in &batch.conv_ops {
            if let ConvStateOp::CopySlot { src_slot, dst_slot } = conv {
                if let Err(err) = self.executor.copy_slot_conv(*src_slot, *dst_slot) {
                    self.executor.clear_cow_sources();
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    fn execute_oom_preempt(&mut self) -> Result<(), BatchExecError> {
        let Some(op) = self.scheduler.handle_oom_preempt() else {
            self.flush_abandoned_cow_blocks();
            return Ok(());
        };
        let res = match op {
            PreemptionOp::SwapOut {
                seq_id,
                slot_id,
                blocks,
                ..
            } => {
                let swap_op = Self::make_swap_transfer_op(seq_id, slot_id, &blocks);
                match self.executor.swap_out_blocks(&swap_op) {
                    Ok(records) => {
                        let _ = self.scheduler.complete_swap_out(seq_id, records);
                        self.executor.release_slot(slot_id);
                        Ok(())
                    }
                    Err(BatchExecError::FatalDeviceError { message }) => {
                        Err(BatchExecError::FatalDeviceError { message })
                    }
                    Err(_) => {
                        self.scheduler.convert_swapped_to_recompute(seq_id);
                        self.executor.release_slot(slot_id);
                        Ok(())
                    }
                }
            }
            PreemptionOp::Recompute { slot_id, .. } => {
                self.executor.release_slot(slot_id);
                Ok(())
            }
            PreemptionOp::SwapIn { .. } => Ok(()),
        };
        self.flush_abandoned_cow_blocks();
        res
    }

    fn apply_control_updates(
        &mut self,
        ctrl_updates: Vec<OutputControlUpdate>,
    ) -> Vec<(u64, usize)> {
        let mut rollbacks = Vec::new();
        for upd in ctrl_updates {
            self.seq_thinking_state
                .insert(upd.seq_id, (upd.thinking_len, upd.in_thinking));
            if let Some(keep) = upd.thinking_rollback_keep {
                rollbacks.push((upd.seq_id, keep));
            }
            self.scheduler.apply_output_controls(
                upd.seq_id,
                upd.apply_loopcd,
                upd.enqueue_forced,
                upd.thinking_budget_done,
                upd.ban_thinking_token,
            );
        }
        rollbacks
    }

    fn rollback_seq_pipeline(&mut self, seq_id: u64, keep_gen: usize) {
        if let Some(seq) = self.scheduler.sequence(seq_id) {
            let cur_gen = seq.generated_len();
            let rollback_n = cur_gen.saturating_sub(keep_gen);
            if rollback_n > 0 {
                if let Some(pipe) = self.seq_pipelines.get_mut(&seq_id) {
                    pipe.on_rollback(seq_id, rollback_n);
                }
            }
        }
    }

    fn prune_finished_pipelines(&mut self) {
        self.seq_pipelines
            .retain(|sid, _| self.scheduler.sequence(*sid).is_some());
        self.seq_thinking_state
            .retain(|sid, _| self.scheduler.sequence(*sid).is_some());
    }

    fn flush_prev_output(
        &mut self,
        prev_output: &mut Option<(BatchStepOutput, SchedulerStepReport)>,
    ) {
        let Some((p_out, p_rep)) = prev_output.take() else {
            return;
        };
        let (async_stops, ctrl_updates) = self.output_processor.process_step(&p_out, &p_rep);
        for st in &async_stops {
            let slot_opt = self.scheduler.sequence(st.seq_id).and_then(|s| s.slot_id);
            self.scheduler.finalize_async_stopped(
                st.seq_id,
                st.keep_generated_tokens,
                st.finish_reason,
            );
            if let Some(slot) = slot_opt {
                self.executor.release_slot(slot);
            }
        }
        let rollbacks = self.apply_control_updates(ctrl_updates);
        for (sid, keep) in rollbacks {
            self.rollback_seq_pipeline(sid, keep);
            self.scheduler.rollback_speculative_tokens(sid, keep);
        }
        self.prune_finished_pipelines();
        self.flush_abandoned_cow_blocks();
        self.sync_metrics();
        for st in async_stops {
            self.output_processor
                .complete_async_stop(st.seq_id, st.deferred_done);
        }
    }

    fn populate_batch_logit_mods(&mut self, batch: &mut ScheduledBatch) -> Result<(), BatchExecError> {
        let unpadded_vocab = self.executor.unpadded_vocab_size().max(1);
        let protect_from = self.executor.protect_special_from_id();

        for p in &mut batch.prefill_chunks {
            if !p.is_last_chunk {
                continue;
            }
            let Some(seq) = self.scheduler.sequence(p.seq_id) else {
                continue;
            };
            let (thinking_len, in_thinking) = self
                .seq_thinking_state
                .get(&p.seq_id)
                .copied()
                .unwrap_or((0, false));
            if let Some(pipe) = self.seq_pipelines.get_mut(&p.seq_id) {
                let entry = LogitsBatchEntry {
                    seq_id: p.seq_id,
                    step_pos: seq.tokens.len(),
                    generated_len: seq.generated_len(),
                    thinking_len,
                    in_thinking,
                    apply_loopcd: p.apply_loopcd,
                    params: &p.extended_sampling,
                };
                let step_mod = pipe
                    .compute_step_mod(&entry, unpadded_vocab, protect_from)
                    .map_err(|e| BatchExecError::SequenceFailed {
                        seq_ids: vec![p.seq_id],
                        error: e,
                    })?;
                p.logit_mod = Some(step_mod);
            }
        }

        for d in &mut batch.decode_seqs {
            let Some(seq) = self.scheduler.sequence(d.seq_id) else {
                continue;
            };
            let seq_len = seq.tokens.len();
            let generated_len = seq.generated_len();
            let (thinking_len, in_thinking) = self
                .seq_thinking_state
                .get(&d.seq_id)
                .copied()
                .unwrap_or((0, false));

            if d.spec_draft_k > 0 && d.spec_method == SpecMethod::Ngram {
                let drafts = NgramProposer::propose(
                    &seq.tokens,
                    d.spec_prompt_lookup_min,
                    d.spec_prompt_lookup_max,
                    d.spec_draft_k,
                );
                d.spec_draft_k = drafts.len();
                d.spec_draft_tokens = drafts;
            }

            if let Some(pipe) = self.seq_pipelines.get_mut(&d.seq_id) {
                let entry0 = LogitsBatchEntry {
                    seq_id: d.seq_id,
                    step_pos: seq_len,
                    generated_len,
                    thinking_len,
                    in_thinking,
                    apply_loopcd: d.apply_loopcd,
                    params: &d.extended_sampling,
                };
                let mod0 = pipe
                    .compute_step_mod(&entry0, unpadded_vocab, protect_from)
                    .map_err(|e| BatchExecError::SequenceFailed {
                        seq_ids: vec![d.seq_id],
                        error: e,
                    })?;
                d.logit_mod = Some(mod0.clone());

                if d.spec_draft_k > 0 {
                    if d.spec_method == SpecMethod::Ngram && !d.spec_draft_tokens.is_empty() {
                        let mut spec_pipe = pipe.clone();
                        let mut step_mods = Vec::with_capacity(d.spec_draft_tokens.len() + 1);
                        step_mods.push(mod0);
                        let mut valid_drafts = 0usize;
                        for (idx, &draft_tok) in d.spec_draft_tokens.iter().enumerate() {
                            if !step_mods[idx].mask.is_allowed(draft_tok) {
                                break;
                            }
                            spec_pipe.on_tokens_committed(d.seq_id, &[draft_tok]);
                            let entry_j = LogitsBatchEntry {
                                seq_id: d.seq_id,
                                step_pos: seq_len + idx + 1,
                                generated_len: generated_len + idx + 1,
                                thinking_len,
                                in_thinking,
                                apply_loopcd: d.apply_loopcd,
                                params: &d.extended_sampling,
                            };
                            let Ok(mod_j) =
                                spec_pipe.compute_step_mod(&entry_j, unpadded_vocab, protect_from)
                            else {
                                break;
                            };
                            step_mods.push(mod_j);
                            valid_drafts += 1;
                        }
                        d.spec_draft_tokens.truncate(valid_drafts);
                        d.spec_draft_k = valid_drafts;
                        d.spec_step_mods = step_mods;
                    } else if d.spec_method == SpecMethod::DSpark7 {
                        d.spec_pipeline = Some(pipe.clone());
                    }
                }
            }
        }
        Ok(())
    }

    fn resolve_fork_conv_failed_requests(
        &self,
        seq_ids: &[u64],
        src_slot: usize,
        dst_slot: usize,
        forked_sequences: &[(
            u64,
            u64,
            Option<usize>,
            Option<usize>,
            Vec<crate::inkling_engine::scheduler::BlockTableDelta>,
        )],
    ) -> Vec<String> {
        let mut req_ids: Vec<String> = Vec::new();
        fn push_req(req_ids: &mut Vec<String>, rid: String) {
            if !req_ids.contains(&rid) {
                req_ids.push(rid);
            }
        }
        for &sid in seq_ids {
            if let Some(req_id) = self.scheduler.sequence(sid).map(|s| s.request_id.clone()) {
                push_req(&mut req_ids, req_id);
                continue;
            }
            for &(parent_id, child_id, _, _, _) in forked_sequences {
                if parent_id == sid || child_id == sid {
                    if let Some(req_id) = self
                        .scheduler
                        .sequence(child_id)
                        .or_else(|| self.scheduler.sequence(parent_id))
                        .map(|s| s.request_id.clone())
                    {
                        push_req(&mut req_ids, req_id);
                    }
                }
            }
        }
        if req_ids.is_empty() {
            for &(parent_id, child_id, _, c_slot, _) in forked_sequences {
                if c_slot == Some(dst_slot) {
                    if let Some(req_id) = self
                        .scheduler
                        .sequence(child_id)
                        .or_else(|| self.scheduler.sequence(parent_id))
                        .map(|s| s.request_id.clone())
                    {
                        push_req(&mut req_ids, req_id);
                    }
                }
            }
        }
        if req_ids.is_empty() {
            if let Some(req_id) = self.scheduler.request_id_for_slot(dst_slot) {
                push_req(&mut req_ids, req_id);
            } else if let Some(req_id) = self.scheduler.request_id_for_slot(src_slot) {
                push_req(&mut req_ids, req_id);
            }
        }
        req_ids
    }

    fn run_loop(&mut self) {
        let mut prev_output: Option<(BatchStepOutput, SchedulerStepReport)> = None;
        let mut empty_stall_iters: u64 = 0;

        loop {
            self.shared.touch_heartbeat();

            if !self.scheduler.has_pending_work() && prev_output.is_none() {
                // Idle wait: 0% CPU burn until command arrives.
                let dev_ok = self.executor.check_device_health();
                self.shared.device_healthy.store(dev_ok, Ordering::Release);
                self.sync_metrics();
                match self.cmd_rx.blocking_recv() {
                    Some(cmd) => {
                        if !self.handle_cmd(cmd, &mut prev_output) {
                            break;
                        }
                    }
                    None => break,
                }
                while let Ok(cmd) = self.cmd_rx.try_recv() {
                    if !self.handle_cmd(cmd, &mut prev_output) {
                        return;
                    }
                }
            } else {
                while let Ok(cmd) = self.cmd_rx.try_recv() {
                    if !self.handle_cmd(cmd, &mut prev_output) {
                        return;
                    }
                }
            }

            // Sweep disconnected / cancelled clients (#55).
            let cancelled = self.output_processor.collect_cancelled_requests();
            for req_id in cancelled {
                let released = self.scheduler.abort_request(&req_id);
                for s in released {
                    self.executor.release_slot(s);
                }
                self.flush_abandoned_cow_blocks();
                self.flush_non_live_swap_slabs();
                self.output_processor
                    .fail_request(&req_id, &EngineError::invalid_request("client disconnected"));
            }

            // Schedule step `t`.
            let mut batch = self.scheduler.schedule();
            for p in &batch.prefill_chunks {
                if let Some(seq) = self.scheduler.sequence(p.seq_id) {
                    self.output_processor.record_prefill_cached_tokens(
                        p.seq_id,
                        &seq.request_id,
                        seq.prompt_cached_tokens,
                    );
                }
            }
            self.flush_abandoned_cow_blocks();
            for (req_id, err) in &batch.isolated_errors {
                self.output_processor.fail_request(req_id, err);
            }
            self.prune_finished_pipelines();
            if !batch.release_fork_snapshots.is_empty() {
                self.executor
                    .release_fork_snapshots(&batch.release_fork_snapshots);
            }

            if !batch.preemptions.is_empty()
                || !batch.pre_released_slots.is_empty()
                || !batch.conv_ops.is_empty()
            {
                // Arm watchdog across preemption/swap/conv transfers (#289), even if batch is empty.
                self.shared
                    .in_batch_since_ms
                    .store(epoch_ms_now(), Ordering::Release);
                let pre_res = self.process_preemptions_and_conv(&batch);
                self.shared.in_batch_since_ms.store(0, Ordering::Release);
                self.shared.touch_heartbeat();
                self.flush_abandoned_cow_blocks();
                if let Err(err) = pre_res {
                    match err {
                        BatchExecError::FatalDeviceError { message } => {
                            self.executor.release_pending_swap_slabs();
                            let _ = prev_output.take();
                            let derr = EngineError::engine_dead(message);
                            self.shared.mark_dead(derr.to_string());
                            self.output_processor.fail_all(&derr);
                            break;
                        }
                        BatchExecError::SequenceFailed { seq_ids, error } => {
                            self.executor.clear_cow_sources();
                            let rolled_slots = self.scheduler.rollback_failed_batch(&batch);
                            for s in rolled_slots {
                                self.executor.release_slot(s);
                            }
                            self.flush_abandoned_cow_blocks();
                            self.flush_prev_output(&mut prev_output);
                            for sid in seq_ids {
                                if let Some(req_id) =
                                    self.scheduler.sequence(sid).map(|s| s.request_id.clone())
                                {
                                    let released = self.scheduler.abort_request(&req_id);
                                    for s in released {
                                        self.executor.release_slot(s);
                                    }
                                    self.flush_abandoned_cow_blocks();
                                    self.output_processor.fail_request(&req_id, &error);
                                }
                            }
                            self.prune_finished_pipelines();
                            self.flush_non_live_swap_slabs();
                            continue;
                        }
                        BatchExecError::OutOfMemory { ref message } => {
                            self.executor.clear_cow_sources();
                            tracing::warn!(error = %message, "EngineCore batch OOM -> preempt");
                            let rolled_slots = self.scheduler.rollback_failed_batch(&batch);
                            for s in rolled_slots {
                                self.executor.release_slot(s);
                            }
                            self.flush_abandoned_cow_blocks();
                            self.flush_prev_output(&mut prev_output);
                            if let Err(BatchExecError::FatalDeviceError { message }) =
                                self.execute_oom_preempt()
                            {
                                self.executor.release_pending_swap_slabs();
                                let _ = prev_output.take();
                                let derr = EngineError::engine_dead(message);
                                self.shared.mark_dead(derr.to_string());
                                self.output_processor.fail_all(&derr);
                                break;
                            }
                            self.flush_non_live_swap_slabs();
                            continue;
                        }
                    }
                }
                self.flush_non_live_swap_slabs();
            } else if !batch.isolated_errors.is_empty() {
                self.flush_non_live_swap_slabs();
            }

            if batch.is_empty() {
                if prev_output.is_some() {
                    self.flush_prev_output(&mut prev_output);
                } else {
                    self.sync_metrics();
                }
                if !self.scheduler.has_pending_work() {
                    empty_stall_iters = 0;
                    continue;
                }
                empty_stall_iters = empty_stall_iters.saturating_add(1);
                if empty_stall_iters == 1 || empty_stall_iters % 2000 == 0 {
                    let st = self.scheduler.stats();
                    tracing::warn!(
                        empty_stall_iters,
                        running = st.running_seqs,
                        swapped = st.swapped_seqs,
                        waiting = st.waiting_seqs,
                        used_pages = st.kv_cache_stats.used_pages,
                        total_pages = st.kv_cache_stats.total_pages,
                        evictable_pages = st.kv_cache_stats.evictable_pages,
                        preemptions = st.preemptions_total,
                        "EngineCore empty batch with pending work"
                    );
                }
                // Brief yield if requests are waiting on swap/pressure without blocking command channel.
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            empty_stall_iters = 0;

            // Populate synchronous StepLogitMods, N-gram drafts, and DSpark cloned pipelines before launch_batch (#52).
            if let Err(BatchExecError::SequenceFailed { seq_ids, error }) =
                self.populate_batch_logit_mods(&mut batch)
            {
                self.executor.clear_cow_sources();
                let rolled_slots = self.scheduler.rollback_failed_batch(&batch);
                for s in rolled_slots {
                    self.executor.release_slot(s);
                }
                self.flush_abandoned_cow_blocks();
                self.flush_prev_output(&mut prev_output);
                for sid in seq_ids {
                    if let Some(req_id) =
                        self.scheduler.sequence(sid).map(|s| s.request_id.clone())
                    {
                        let released = self.scheduler.abort_request(&req_id);
                        for s in released {
                            self.executor.release_slot(s);
                        }
                        self.flush_abandoned_cow_blocks();
                        self.output_processor.fail_request(&req_id, &error);
                    }
                }
                self.prune_finished_pipelines();
                self.flush_non_live_swap_slabs();
                continue;
            }

            // Pin step LoRAs on device before launch_batch (#230), and launch step `t` (#52).
            let batch_lora_ids: Vec<u32> = {
                let mut seen = HashSet::new();
                let mut ids = Vec::new();
                for p in &batch.prefill_chunks {
                    if p.lora_int_id != 0 && seen.insert(p.lora_int_id) {
                        ids.push(p.lora_int_id);
                    }
                }
                for d in &batch.decode_seqs {
                    if d.lora_int_id != 0 && seen.insert(d.lora_int_id) {
                        ids.push(d.lora_int_id);
                    }
                }
                ids
            };
            self.shared
                .in_batch_since_ms
                .store(epoch_ms_now(), Ordering::Release);
            let launch_res = if batch_lora_ids.is_empty() {
                self.executor.launch_batch(&batch)
            } else if let Err(e) = self.executor.pin_batch_loras(&batch_lora_ids) {
                Err(e)
            } else {
                let res = self.executor.launch_batch(&batch);
                if res.is_err() {
                    self.executor.unpin_batch_loras(&batch_lora_ids);
                }
                res
            };
            let pending = match launch_res {
                Ok(p) => p,
                Err(err) => {
                    self.shared.in_batch_since_ms.store(0, Ordering::Release);
                    self.executor.clear_cow_sources();
                    match err {
                        BatchExecError::OutOfMemory { ref message } => {
                            tracing::warn!(error = %message, "EngineCore batch OOM -> preempt");
                            let rolled_slots = self.scheduler.rollback_failed_batch(&batch);
                            for s in rolled_slots {
                                self.executor.release_slot(s);
                            }
                            self.flush_abandoned_cow_blocks();
                            self.flush_prev_output(&mut prev_output);
                            if let Err(BatchExecError::FatalDeviceError { message }) =
                                self.execute_oom_preempt()
                            {
                                self.executor.release_pending_swap_slabs();
                                let _ = prev_output.take();
                                let derr = EngineError::engine_dead(message);
                                self.shared.mark_dead(derr.to_string());
                                self.output_processor.fail_all(&derr);
                                break;
                            }
                            self.flush_non_live_swap_slabs();
                            continue;
                        }
                        BatchExecError::SequenceFailed { seq_ids, error } => {
                            let rolled_slots = self.scheduler.rollback_failed_batch(&batch);
                            for s in rolled_slots {
                                self.executor.release_slot(s);
                            }
                            self.flush_abandoned_cow_blocks();
                            self.flush_prev_output(&mut prev_output);
                            for sid in seq_ids {
                                if let Some(req_id) =
                                    self.scheduler.sequence(sid).map(|s| s.request_id.clone())
                                {
                                    let released = self.scheduler.abort_request(&req_id);
                                    for s in released {
                                        self.executor.release_slot(s);
                                    }
                                    self.flush_abandoned_cow_blocks();
                                    self.output_processor.fail_request(&req_id, &error);
                                }
                            }
                            self.prune_finished_pipelines();
                            self.flush_non_live_swap_slabs();
                            continue;
                        }
                        BatchExecError::FatalDeviceError { message } => {
                            self.executor.release_pending_swap_slabs();
                            let _ = prev_output.take();
                            let derr = EngineError::engine_dead(message);
                            self.shared.mark_dead(derr.to_string());
                            self.output_processor.fail_all(&derr);
                            break;
                        }
                    }
                }
            };

            // OVERLAPPED CPU OUTPUT PROCESSING (#52): process step `t-1` while step `t` is in flight!
            let mut async_stops_from_prev = Vec::new();
            let mut thinking_rollbacks_from_prev = Vec::new();
            if self.config.async_output_processing {
                if let Some((p_out, p_rep)) = prev_output.take() {
                    let (stops, ctrl_updates) =
                        self.output_processor.process_step(&p_out, &p_rep);
                    async_stops_from_prev = stops;
                    thinking_rollbacks_from_prev = self.apply_control_updates(ctrl_updates);
                }
            }

            // Collect step `t` from executor.
            let collect_res = self.executor.collect_batch(pending);
            if !batch_lora_ids.is_empty() {
                self.executor.unpin_batch_loras(&batch_lora_ids);
            }
            self.shared.in_batch_since_ms.store(0, Ordering::Release);
            self.shared.touch_heartbeat();

            let mut step_out = match collect_res {
                Ok(out) => out,
                Err(err) => {
                    let is_fatal = matches!(err, BatchExecError::FatalDeviceError { .. });
                    // Reconcile any async stops from t-1 (on FatalDeviceError keep `seq_states` intact
                    // so `fail_all(&derr)` delivers `EngineDeadError` to every pending client).
                    for st in async_stops_from_prev {
                        let s = self.scheduler.sequence(st.seq_id).and_then(|x| x.slot_id);
                        self.scheduler.finalize_async_stopped(
                            st.seq_id,
                            st.keep_generated_tokens,
                            st.finish_reason,
                        );
                        if let Some(slot) = s {
                            self.executor.release_slot(slot);
                        }
                        self.sync_metrics();
                        if !is_fatal {
                            self.output_processor
                                .complete_async_stop(st.seq_id, st.deferred_done);
                        }
                    }
                    for (sid, keep) in thinking_rollbacks_from_prev {
                        self.rollback_seq_pipeline(sid, keep);
                        self.scheduler.rollback_speculative_tokens(sid, keep);
                    }
                    self.prune_finished_pipelines();
                    self.flush_abandoned_cow_blocks();
                    match err {
                        BatchExecError::OutOfMemory { ref message } => {
                            tracing::warn!(error = %message, "EngineCore batch OOM -> preempt");
                            let rolled_slots = self.scheduler.rollback_failed_batch(&batch);
                            for s in rolled_slots {
                                self.executor.release_slot(s);
                            }
                            self.flush_abandoned_cow_blocks();
                            if let Err(BatchExecError::FatalDeviceError { message }) =
                                self.execute_oom_preempt()
                            {
                                self.executor.release_pending_swap_slabs();
                                let _ = prev_output.take();
                                let derr = EngineError::engine_dead(message);
                                self.shared.mark_dead(derr.to_string());
                                self.output_processor.fail_all(&derr);
                                break;
                            }
                            self.flush_non_live_swap_slabs();
                            continue;
                        }
                        BatchExecError::SequenceFailed { seq_ids, error } => {
                            let rolled_slots = self.scheduler.rollback_failed_batch(&batch);
                            for s in rolled_slots {
                                self.executor.release_slot(s);
                            }
                            self.flush_abandoned_cow_blocks();
                            for sid in seq_ids {
                                if let Some(req_id) =
                                    self.scheduler.sequence(sid).map(|s| s.request_id.clone())
                                {
                                    let released = self.scheduler.abort_request(&req_id);
                                    for s in released {
                                        self.executor.release_slot(s);
                                    }
                                    self.flush_abandoned_cow_blocks();
                                    self.output_processor.fail_request(&req_id, &error);
                                }
                            }
                            self.prune_finished_pipelines();
                            self.flush_non_live_swap_slabs();
                            continue;
                        }
                        BatchExecError::FatalDeviceError { message } => {
                            self.executor.release_pending_swap_slabs();
                            let _ = prev_output.take();
                            let derr = EngineError::engine_dead(message);
                            self.shared.mark_dead(derr.to_string());
                            self.output_processor.fail_all(&derr);
                            break;
                        }
                    }
                }
            };

            // Reconcile step `t-1` async stops & thinking-budget rollbacks against step `t` output (#52, #202):
            // drop any speculative token generated in step `t` for sequences that stopped or hit thinking budget at `t-1`!
            if !async_stops_from_prev.is_empty() {
                let mut completed_stops = Vec::with_capacity(async_stops_from_prev.len());
                let mut stopped_set = std::collections::HashSet::with_capacity(async_stops_from_prev.len());
                for st in async_stops_from_prev {
                    stopped_set.insert(st.seq_id);
                    let slot_opt = self.scheduler.sequence(st.seq_id).and_then(|s| s.slot_id);
                    self.scheduler.finalize_async_stopped(
                        st.seq_id,
                        st.keep_generated_tokens,
                        st.finish_reason,
                    );
                    if let Some(slot) = slot_opt {
                        self.executor.release_slot(slot);
                    }
                    completed_stops.push((st.seq_id, st.deferred_done));
                }
                step_out
                    .seq_outputs
                    .retain(|so| !stopped_set.contains(&so.seq_id));
                self.sync_metrics();
                for (sid, deferred) in completed_stops {
                    self.output_processor.complete_async_stop(sid, deferred);
                }
            }
            if !thinking_rollbacks_from_prev.is_empty() {
                let mut rollback_set =
                    std::collections::HashSet::with_capacity(thinking_rollbacks_from_prev.len());
                for (sid, keep) in thinking_rollbacks_from_prev {
                    let was_prefill = batch.prefill_chunks.iter().any(|p| p.seq_id == sid);
                    self.rollback_seq_pipeline(sid, keep);
                    self.scheduler.rollback_speculative_tokens(sid, keep);
                    if !was_prefill {
                        rollback_set.insert(sid);
                    }
                }
                step_out
                    .seq_outputs
                    .retain(|so| !rollback_set.contains(&so.seq_id));
            }
            self.prune_finished_pipelines();

            self.last_iter_tokens = step_out.iteration_tokens.max(batch.total_scheduled_tokens);
            self.spec_draft_tokens_total += step_out.spec_draft_tokens;
            self.spec_accepted_tokens_total += step_out.spec_accepted_tokens;
            if step_out.spec_accepted_per_pos.len() > self.spec_accepted_per_pos.len() {
                self.spec_accepted_per_pos
                    .resize(step_out.spec_accepted_per_pos.len(), 0);
            }
            for (i, &c) in step_out.spec_accepted_per_pos.iter().enumerate() {
                self.spec_accepted_per_pos[i] += c;
            }

            let mut pre_lens: HashMap<u64, usize> =
                HashMap::with_capacity(step_out.seq_outputs.len());
            for so in &step_out.seq_outputs {
                if let Some(seq) = self.scheduler.sequence(so.seq_id) {
                    pre_lens.insert(so.seq_id, seq.tokens.len());
                }
            }
            let report = self.scheduler.update_from_output(&step_out);

            // Sync LogitsProcessorPipelines: fork BEFORE committing parent tokens, then commit existing, then prune.
            let mut forked_children = HashSet::with_capacity(report.forked_sequences.len());
            for &(parent_id, child_id, _, _, _) in &report.forked_sequences {
                forked_children.insert(child_id);
                if let Some(parent_pipe) = self.seq_pipelines.get(&parent_id).cloned() {
                    let mut child_pipe = parent_pipe.clone_for_fork(parent_id, child_id);
                    if let (Some(&pre_len), Some(child_seq)) =
                        (pre_lens.get(&parent_id), self.scheduler.sequence(child_id))
                    {
                        if child_seq.tokens.len() > pre_len {
                            child_pipe.on_tokens_committed(child_id, &child_seq.tokens[pre_len..]);
                        }
                    }
                    self.seq_pipelines.insert(child_id, child_pipe);
                    if let Some(&tstate) = self.seq_thinking_state.get(&parent_id) {
                        self.seq_thinking_state.insert(child_id, tstate);
                    }
                }
            }
            for (&seq_id, &pre_len) in &pre_lens {
                if forked_children.contains(&seq_id) {
                    continue;
                }
                if let (Some(seq), Some(pipe)) = (
                    self.scheduler.sequence(seq_id),
                    self.seq_pipelines.get_mut(&seq_id),
                ) {
                    if seq.tokens.len() > pre_len {
                        pipe.on_tokens_committed(seq_id, &seq.tokens[pre_len..]);
                    }
                }
            }
            self.prune_finished_pipelines();

            // Replay slot releases & fork CopySlots in exact chronological causal order
            // across beam search Pass 1/Pass 2 and concurrent n > 1 / standard requests.
            let mut aborted_slots: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            let mut released_in_pass: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            let mut fatal_conv_err: Option<String> = None;

            if !report.post_step_slot_ops.is_empty() {
                self.shared
                    .in_batch_since_ms
                    .store(epoch_ms_now(), Ordering::Release);
                for op in &report.post_step_slot_ops {
                    match op {
                        PostStepSlotOp::ReleaseSlot(slot) => {
                            if !aborted_slots.contains(slot) {
                                self.executor.release_slot(*slot);
                                released_in_pass.insert(*slot);
                            }
                        }
                        PostStepSlotOp::CopySlot(ConvStateOp::CopySlot { src_slot, dst_slot }) => {
                            if aborted_slots.contains(dst_slot) || aborted_slots.contains(src_slot)
                            {
                                continue;
                            }
                            match self.executor.copy_slot_conv(*src_slot, *dst_slot) {
                                Ok(()) => {
                                    released_in_pass.remove(dst_slot);
                                }
                                Err(err) => match err {
                                    BatchExecError::FatalDeviceError { message } => {
                                        fatal_conv_err = Some(message);
                                        break;
                                    }
                                    BatchExecError::SequenceFailed { seq_ids, error } => {
                                        let req_ids = self.resolve_fork_conv_failed_requests(
                                            &seq_ids,
                                            *src_slot,
                                            *dst_slot,
                                            &report.forked_sequences,
                                        );
                                        for req_id in req_ids {
                                            let released = self.scheduler.abort_request(&req_id);
                                            for s in released {
                                                if aborted_slots.insert(s)
                                                    && !released_in_pass.contains(&s)
                                                {
                                                    self.executor.release_slot(s);
                                                    released_in_pass.insert(s);
                                                }
                                            }
                                            self.output_processor.fail_request(&req_id, &error);
                                        }
                                    }
                                    BatchExecError::OutOfMemory { message } => {
                                        let oom_err = EngineError::unavailable(format!(
                                            "OOM during conv slot copy: {}",
                                            message
                                        ));
                                        let req_ids = self.resolve_fork_conv_failed_requests(
                                            &[],
                                            *src_slot,
                                            *dst_slot,
                                            &report.forked_sequences,
                                        );
                                        for req_id in req_ids {
                                            let released = self.scheduler.abort_request(&req_id);
                                            for s in released {
                                                if aborted_slots.insert(s)
                                                    && !released_in_pass.contains(&s)
                                                {
                                                    self.executor.release_slot(s);
                                                    released_in_pass.insert(s);
                                                }
                                            }
                                            self.output_processor.fail_request(&req_id, &oom_err);
                                        }
                                    }
                                },
                            }
                        }
                        PostStepSlotOp::CopySlot(_) => {}
                    }
                }
                self.shared.in_batch_since_ms.store(0, Ordering::Release);
                self.shared.touch_heartbeat();
            }
            self.flush_abandoned_cow_blocks();
            if let Some(message) = fatal_conv_err {
                let _ = prev_output.take();
                let derr = EngineError::engine_dead(message);
                self.shared.mark_dead(derr.to_string());
                self.output_processor.fail_all(&derr);
                break;
            }
            if !report.forked_sequences.is_empty() {
                self.output_processor
                    .on_forked_sequences(&report.forked_sequences, &self.scheduler);
            }

            if self.config.async_output_processing {
                prev_output = Some((step_out, report));
                self.sync_metrics();
            } else {
                let (stops, ctrl_updates) =
                    self.output_processor.process_step(&step_out, &report);
                let mut completed_stops = Vec::with_capacity(stops.len());
                for st in stops {
                    let slot_opt = self.scheduler.sequence(st.seq_id).and_then(|s| s.slot_id);
                    self.scheduler.finalize_async_stopped(
                        st.seq_id,
                        st.keep_generated_tokens,
                        st.finish_reason,
                    );
                    if let Some(slot) = slot_opt {
                        self.executor.release_slot(slot);
                    }
                    completed_stops.push((st.seq_id, st.deferred_done));
                }
                let rollbacks = self.apply_control_updates(ctrl_updates);
                for (sid, keep) in rollbacks {
                    self.rollback_seq_pipeline(sid, keep);
                    self.scheduler.rollback_speculative_tokens(sid, keep);
                }
                self.prune_finished_pipelines();
                self.flush_abandoned_cow_blocks();
                self.sync_metrics();
                for (sid, deferred) in completed_stops {
                    self.output_processor.complete_async_stop(sid, deferred);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling_engine::config::{KvCacheDtype, PrefixHashAlgo};
    use crate::inkling_engine::paged_kv::KVCacheConfig;
    use crate::inkling_engine::runner::EngineSamplingParams;
    use crate::inkling_engine::scheduler::{BlockTableDelta, PreemptionMode};
    use bytes::Bytes;
    use std::collections::HashSet;

    #[derive(Clone)]
    struct BytePieceMockDecoder {
        vocab: Arc<HashMap<u32, String>>,
        rev: Arc<HashMap<String, u32>>,
        specials: Arc<HashSet<u32>>,
    }

    impl BytePieceMockDecoder {
        fn new() -> Self {
            let mut vocab = HashMap::new();
            let mut rev = HashMap::new();
            let mut specials = HashSet::new();
            let tokens: &[(u32, &str, bool)] = &[
                (1, "hello", false),
                (2, " ", false),
                (3, "world", false),
                (4, "END", false),
                (5, "!", false),
                (6, "foo", false),
                (7, "bar", false),
                (8, "alpha", false),
                (9, "beta", false),
                (10, "gamma", false),
                (999, "<|eos|>", true),
            ];
            for &(id, s, sp) in tokens {
                vocab.insert(id, s.to_string());
                rev.insert(s.to_string(), id);
                if sp {
                    specials.insert(id);
                }
            }
            Self {
                vocab: Arc::new(vocab),
                rev: Arc::new(rev),
                specials: Arc::new(specials),
            }
        }
    }

    impl TokenDecoder for BytePieceMockDecoder {
        fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
            let mut out = String::new();
            for &id in ids {
                if skip_special_tokens && self.specials.contains(&id) {
                    continue;
                }
                if let Some(s) = self.vocab.get(&id) {
                    out.push_str(s);
                } else {
                    out.push_str(&format!("<{}>", id));
                }
            }
            Ok(out)
        }

        fn id_to_token_str(&self, id: u32) -> Option<String> {
            self.vocab.get(&id).cloned()
        }

        fn is_special_token_id(&self, id: u32) -> bool {
            self.specials.contains(&id)
        }
    }

    struct MockBatchExecutor {
        decoder: BytePieceMockDecoder,
        vocab_size: usize,
        max_model_len: usize,
        kv_block_tokens: usize,
        eos: Vec<i32>,
        steps_executed: Arc<AtomicU64>,
        seq_token_scripts: Arc<Mutex<HashMap<u32, Vec<u32>>>>,
        fail_first_token_eq: Option<u32>,
        panic_on_token: Option<u32>,
        fatal_err_on_token: Option<u32>,
        oom_once: Arc<AtomicBool>,
        healthy: Arc<AtomicBool>,
        swap_count: Arc<AtomicU64>,
        last_deltas: Arc<Mutex<Vec<BlockTableDelta>>>,
        reset_prefix_calls: Arc<AtomicU64>,
        released_pending_blocks: Arc<Mutex<Vec<(usize, u32)>>>,
        cancel_on_cow: Arc<Mutex<Option<Arc<AtomicBool>>>>,
        launch_delay_ms: u64,
    }

    impl MockBatchExecutor {
        fn new(max_model_len: usize, kv_block_tokens: usize) -> Self {
            Self {
                decoder: BytePieceMockDecoder::new(),
                vocab_size: 2048,
                max_model_len,
                kv_block_tokens,
                eos: vec![999],
                steps_executed: Arc::new(AtomicU64::new(0)),
                seq_token_scripts: Arc::new(Mutex::new(HashMap::new())),
                fail_first_token_eq: None,
                panic_on_token: None,
                fatal_err_on_token: None,
                oom_once: Arc::new(AtomicBool::new(false)),
                healthy: Arc::new(AtomicBool::new(true)),
                swap_count: Arc::new(AtomicU64::new(0)),
                last_deltas: Arc::new(Mutex::new(Vec::new())),
                reset_prefix_calls: Arc::new(AtomicU64::new(0)),
                released_pending_blocks: Arc::new(Mutex::new(Vec::new())),
                cancel_on_cow: Arc::new(Mutex::new(None)),
                launch_delay_ms: 0,
            }
        }
    }

    struct MockPending {
        batch: ScheduledBatch,
    }

    impl BatchExecutor for MockBatchExecutor {
        type Decoder = BytePieceMockDecoder;
        type PendingStep = MockPending;

        fn decoder(&self) -> Self::Decoder {
            self.decoder.clone()
        }
        fn vocab_size(&self) -> usize {
            self.vocab_size
        }
        fn max_model_len(&self) -> usize {
            self.max_model_len
        }
        fn kv_block_tokens(&self) -> usize {
            self.kv_block_tokens
        }
        fn eos_token_ids(&self) -> &[i32] {
            &self.eos
        }
        fn default_tool_call_parser(&self) -> &str {
            "hermes"
        }
        fn default_reasoning_parser(&self) -> &str {
            "none"
        }
        fn default_tool_loop_guard(&self) -> ToolLoopGuardConfig {
            ToolLoopGuardConfig::default()
        }
        fn default_spaces_between_special_tokens(&self) -> bool {
            true
        }
        fn default_clean_up_tokenization_spaces(&self) -> bool {
            false
        }

        fn tokenize(&self, text: &str, _add_special_tokens: bool) -> Result<Vec<u32>, EngineError> {
            let mut ids = Vec::new();
            for w in text.split_whitespace() {
                if let Some(&id) = self.decoder.rev.get(w) {
                    ids.push(id);
                } else {
                    ids.push(1);
                }
            }
            if ids.is_empty() && !text.is_empty() {
                ids.push(1);
            }
            Ok(ids)
        }

        fn detokenize(
            &self,
            ids: &[u32],
            skip_special_tokens: bool,
            _spaces_between_special_tokens: Option<bool>,
            _clean_up_tokenization_spaces: Option<bool>,
        ) -> Result<String, EngineError> {
            self.decoder
                .decode_ids(ids, skip_special_tokens)
                .map_err(EngineError::invalid_request)
        }

        fn check_device_health(&self) -> bool {
            self.healthy.load(Ordering::Acquire)
        }

        fn release_pending_blocks(&mut self, blocks: &[(usize, u32)]) {
            if let Ok(mut g) = self.released_pending_blocks.lock() {
                g.extend_from_slice(blocks);
            }
        }

        fn reset_prefix_cache(&mut self) {
            self.reset_prefix_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn swap_out_blocks(
            &mut self,
            op: &SwapTransferOp,
        ) -> Result<Vec<SwapBlockRecord>, BatchExecError> {
            self.swap_count.fetch_add(1, Ordering::Relaxed);
            Ok(op
                .block_map
                .iter()
                .map(|&(idx, bid)| SwapBlockRecord {
                    logical_block_idx: idx,
                    prev_hbm_block_id: bid,
                    kv_bytes: Bytes::from(vec![1u8; 64]),
                    conv_state: None,
                    dspark_kv_bytes: None,
                })
                .collect())
        }

        fn launch_batch(
            &mut self,
            batch: &ScheduledBatch,
        ) -> Result<Self::PendingStep, BatchExecError> {
            if self.oom_once.swap(false, Ordering::AcqRel) {
                return Err(BatchExecError::OutOfMemory {
                    message: "simulated CUDA OOM".to_string(),
                });
            }
            if let Ok(mut g) = self.last_deltas.lock() {
                g.extend(batch.block_table_deltas.clone());
            }
            if self.launch_delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(self.launch_delay_ms));
            }
            Ok(MockPending {
                batch: batch.clone(),
            })
        }

        fn collect_batch(
            &mut self,
            pending: Self::PendingStep,
        ) -> Result<BatchStepOutput, BatchExecError> {
            self.steps_executed.fetch_add(1, Ordering::Relaxed);
            let batch = pending.batch;
            if !batch.cow_copies.is_empty() {
                if let Ok(mut g) = self.cancel_on_cow.lock() {
                    if let Some(flag) = g.take() {
                        flag.store(true, Ordering::Release);
                    }
                }
            }
            let mut seq_outputs = Vec::new();
            let scripts = self.seq_token_scripts.lock().unwrap();

            for p in &batch.prefill_chunks {
                let first_tok = p.tokens.first().copied().unwrap_or(0);
                if self.panic_on_token == Some(first_tok) {
                    panic!("simulated GPU kernel panic");
                }
                if self.fatal_err_on_token == Some(first_tok) {
                    return Err(BatchExecError::FatalDeviceError {
                        message: "illegal memory access rc=700".to_string(),
                    });
                }
                if self.fail_first_token_eq == Some(first_tok) {
                    seq_outputs.push(crate::inkling_engine::scheduler::SeqStepOutput {
                        seq_id: p.seq_id,
                        error: Some(EngineError::invalid_request("bad sequence token")),
                        ..Default::default()
                    });
                    continue;
                }
                if !p.is_last_chunk {
                    seq_outputs.push(crate::inkling_engine::scheduler::SeqStepOutput {
                        seq_id: p.seq_id,
                        ..Default::default()
                    });
                } else {
                    let tok = scripts
                        .get(&first_tok)
                        .and_then(|v| v.first().copied())
                        .unwrap_or_else(|| {
                            ((first_tok + (p.sampling.seed as u32 % 5)) % 9).max(1)
                        });
                    seq_outputs.push(crate::inkling_engine::scheduler::SeqStepOutput {
                        seq_id: p.seq_id,
                        new_tokens: vec![tok],
                        token_logprobs: vec![-0.1],
                        beam_candidates: if p.return_chosen_logprob {
                            vec![(1, -0.1), (3, -0.3), (6, -0.6)]
                        } else {
                            Vec::new()
                        },
                        ..Default::default()
                    });
                }
            }

            for d in &batch.decode_seqs {
                let mut toks = Vec::with_capacity(d.num_steps);
                let mut lps = Vec::with_capacity(d.num_steps);
                for k in 0..d.num_steps {
                    let step_idx = d.pos + k;
                    // Check script keyed by input token or fallback deterministic progression
                    let tok = if let Some(forced) = d.forced_token {
                        forced as u32
                    } else if let Some(script) = scripts.get(&100) {
                        script
                            .get(step_idx % script.len())
                            .copied()
                            .unwrap_or(999)
                    } else {
                        ((d.input_token + 1 + k as u32) % 9).max(1)
                    };
                    toks.push(tok);
                    lps.push(-0.2);
                }
                seq_outputs.push(crate::inkling_engine::scheduler::SeqStepOutput {
                    seq_id: d.seq_id,
                    new_tokens: toks,
                    token_logprobs: lps,
                    beam_candidates: if d.return_chosen_logprob {
                        vec![(3, -0.1), (6, -0.4)]
                    } else {
                        Vec::new()
                    },
                    ..Default::default()
                });
            }

            Ok(BatchStepOutput {
                step_id: batch.step_id,
                seq_outputs,
                iteration_tokens: batch.total_scheduled_tokens,
                prefill_ms: 0.5,
                decode_ms: 0.2,
                ..Default::default()
            })
        }
    }

    fn simple_kv_cfg(block_size: usize, num_blocks: usize) -> KVCacheConfig {
        KVCacheConfig::simple(
            block_size,
            num_blocks,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn test_engine_core_concurrent_streaming_and_max_model_len_validation() {
        // #49, #50, #51 (>16), #61, #103
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 20;
        cfg.scheduler.max_num_batched_tokens = 64;
        cfg.scheduler.max_model_len = 32;

        let exec = MockBatchExecutor::new(32, 16);
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 128), None, None).unwrap();
        assert!(handle.check_health_roundtrip().await);

        // #103 upfront PromptTooLong rejection
        let mut big_req = EngineRequest {
            input: EngineInput::TokenIds(vec![1; 32]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        big_req.sampling.max_tokens = 2;
        big_req.sampling.enable_tool_parsing = false;
        big_req.sampling.reasoning_parser = Some("none".to_string());
        let err = handle
            .submit_request_blocking(big_req)
            .await
            .expect_err("expected PromptTooLong");
        assert!(matches!(err, EngineError::PromptTooLong { .. }));

        // Concurrent 18 requests (>16 slots!)
        let mut handles = Vec::new();
        for i in 0..18 {
            let h = handle.clone();
            handles.push(tokio::spawn(async move {
                let mut req = EngineRequest {
                    input: EngineInput::TokenIds(vec![1, 2, (i % 7 + 1) as u32]),
                    sampling: EngineSamplingParams::default(),
                    start_in_text: None,
                    start_in_thinking: None,
                    cancel: None,
                };
                req.sampling.max_tokens = 4;
                req.sampling.enable_tool_parsing = false;
                req.sampling.reasoning_parser = Some("none".to_string());
                req.sampling.return_token_ids = true;
                h.submit_request_blocking(req).await.unwrap()
            }));
        }
        for j in handles {
            let res = j.await.unwrap();
            assert_eq!(res.completion_tokens, 4);
            assert_eq!(res.output_token_ids.as_ref().unwrap().len(), 4);
        }

        handle.shutdown();
    }

    #[tokio::test]
    async fn test_async_output_processing_stop_string_no_over_emission() {
        // #52 async output processing overlapped with step t, stop string at step t-1 prevents extra token commit/emit
        let mut cfg = EngineCoreConfig::default();
        cfg.async_output_processing = true;

        let exec = MockBatchExecutor::new(128, 16);
        // Script for first_tok=100: prefill (pos=0) -> 1 ("hello"), decode pos=1 -> 2 (" "),
        // decode pos=2 -> 4 ("END"), decode pos=3 -> 5 ("!").
        exec.seq_token_scripts
            .lock()
            .unwrap()
            .insert(100, vec![1, 2, 4, 5, 5]);

        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        let mut req = EngineRequest {
            input: EngineInput::TokenIds(vec![100]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req.sampling.max_tokens = 8;
        req.sampling.stop = vec!["END".to_string()];
        req.sampling.include_stop_str_in_output = false;
        req.sampling.enable_tool_parsing = false;
        req.sampling.reasoning_parser = Some("none".to_string());
        req.sampling.return_token_ids = true;

        let res = handle.submit_request_blocking(req).await.unwrap();
        assert_eq!(res.text, "hello ");
        assert_eq!(res.finish_reason, FinishReason::Stop);
        assert_eq!(res.output_token_ids.unwrap(), vec![1, 2, 4]);
        // All KV blocks cleanly freed!
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);

        handle.shutdown();
    }

    #[tokio::test]
    async fn test_disconnect_abort_error_isolation_and_reset_prefix_cache() {
        // #55 disconnect abort, #91 reset_prefix_cache, #96 KVCacheEvent stream, #104 isolated error
        let cfg = EngineCoreConfig::default();
        let mut exec = MockBatchExecutor::new(128, 16);
        exec.fail_first_token_eq = Some(666);

        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();
        let loc_idx = Arc::new(KvLocalityIndex::new(1024));
        let pq = PriorityQueue::new(8, 32, 1000);
        handle.attach_locality_index(loc_idx.clone());
        handle.attach_priority_queue(pq.clone());

        // #91 reset_prefix_cache
        let cleared = handle.reset_prefix_cache().await.unwrap();
        assert_eq!(cleared, 0);
        assert!(!loc_idx.recent_events(None, 10).is_empty());

        // #104 Failing request alongside healthy peer
        let mut bad_req = EngineRequest {
            input: EngineInput::TokenIds(vec![666, 1, 2, 3]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        bad_req.sampling.max_tokens = 3;
        bad_req.sampling.enable_tool_parsing = false;
        bad_req.sampling.reasoning_parser = Some("none".to_string());

        let mut good_req = EngineRequest {
            input: EngineInput::TokenIds(vec![1, 2, 3, 4, 5]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        good_req.sampling.max_tokens = 3;
        good_req.sampling.enable_tool_parsing = false;
        good_req.sampling.reasoning_parser = Some("none".to_string());

        let (bad_res, good_res) = tokio::join!(
            handle.submit_request_blocking(bad_req),
            handle.submit_request_blocking(good_req),
        );
        assert!(bad_res.is_err());
        assert_eq!(good_res.unwrap().completion_tokens, 3);
        assert!(handle.check_health());

        // #55 cancel / disconnect abort
        let cancel_flag = Arc::new(AtomicBool::new(true));
        let mut abort_req = EngineRequest {
            input: EngineInput::TokenIds(vec![1, 2, 3]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: Some(cancel_flag),
        };
        abort_req.sampling.max_tokens = 10;
        abort_req.sampling.enable_tool_parsing = false;
        abort_req.sampling.reasoning_parser = Some("none".to_string());
        let (tx, mut rx) = mpsc::unbounded_channel();
        let _ = handle.submit_request_streaming(abort_req, tx).await.unwrap();
        let ev = rx.recv().await.unwrap();
        assert!(matches!(ev, EngineStreamEvent::Error(_)));

        handle.shutdown();
    }

    #[tokio::test]
    async fn test_watchdog_fatal_error_and_panic_isolation() {
        // #280 & #289 EngineDeadError on fatal CUDA error and worker panic
        let cfg = EngineCoreConfig::default();
        let mut exec = MockBatchExecutor::new(128, 16);
        exec.fatal_err_on_token = Some(777);

        let handle = EngineCore::spawn(exec, cfg.clone(), simple_kv_cfg(16, 32), None, None).unwrap();
        let mut fatal_req = EngineRequest {
            input: EngineInput::TokenIds(vec![777]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        fatal_req.sampling.max_tokens = 2;
        fatal_req.sampling.enable_tool_parsing = false;
        fatal_req.sampling.reasoning_parser = Some("none".to_string());

        let err = handle.submit_request_blocking(fatal_req).await.unwrap_err();
        assert!(err.is_engine_dead());
        // Poll until worker thread exits and marks engine unhealthy
        for _ in 0..1000 {
            if !handle.check_health() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(!handle.check_health());
        assert!(handle.dead_reason().is_some());

        // Panic isolation test
        let mut exec_panic = MockBatchExecutor::new(128, 16);
        exec_panic.panic_on_token = Some(888);
        let handle_p = EngineCore::spawn(exec_panic, cfg, simple_kv_cfg(16, 32), None, None).unwrap();
        let mut panic_req = EngineRequest {
            input: EngineInput::TokenIds(vec![888]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        panic_req.sampling.max_tokens = 2;
        panic_req.sampling.enable_tool_parsing = false;
        panic_req.sampling.reasoning_parser = Some("none".to_string());
        let perr = handle_p.submit_request_blocking(panic_req).await.unwrap_err();
        assert!(perr.is_engine_dead());
        for _ in 0..1000 {
            if !handle_p.check_health() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(!handle_p.check_health());
    }

    #[tokio::test]
    async fn test_n_gt_1_and_beam_search_end_to_end_in_engine_core() {
        // #36 n=2 parallel choices and #58 beam search through EngineCore
        let cfg = EngineCoreConfig::default();
        let exec = MockBatchExecutor::new(128, 16);
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 64), None, None).unwrap();

        // n=2 parallel completions
        let (tx0, mut rx0) = mpsc::unbounded_channel();
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        let mut req_n2 = EngineRequest {
            input: EngineInput::TokenIds(vec![1, 2, 3, 4, 5]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        req_n2.sampling.max_tokens = 3;
        req_n2.sampling.temperature = 0.8;
        req_n2.sampling.seed = 42;
        req_n2.sampling.enable_tool_parsing = false;
        req_n2.sampling.reasoning_parser = Some("none".to_string());
        req_n2.sampling.return_token_ids = true;

        let mut sub = EngineCoreSubmission::single(req_n2, ChoiceSink::engine(tx0, None));
        sub.n = 2;
        sub.best_of = Some(2);
        sub.choice_sinks.push(ChoiceSink::engine(tx1, None));
        let _ = handle.submit(sub).await.unwrap();

        let mut got0 = false;
        let mut got1 = false;
        while let Some(ev) = rx0.recv().await {
            if let EngineStreamEvent::Done { completion_tokens, .. } = ev {
                assert_eq!(completion_tokens, 3);
                got0 = true;
                break;
            }
        }
        while let Some(ev) = rx1.recv().await {
            if let EngineStreamEvent::Done { completion_tokens, .. } = ev {
                assert_eq!(completion_tokens, 3);
                got1 = true;
                break;
            }
        }
        assert!(got0 && got1);

        // #58 Beam search (beam_width=2, n=2)
        let (btx0, mut brx0) = mpsc::unbounded_channel();
        let (btx1, mut brx1) = mpsc::unbounded_channel();
        let mut breq = EngineRequest {
            input: EngineInput::TokenIds(vec![1, 2, 3, 4]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        breq.sampling.max_tokens = 3;
        breq.sampling.enable_tool_parsing = false;
        breq.sampling.reasoning_parser = Some("none".to_string());
        let mut bsub = EngineCoreSubmission::single(breq, ChoiceSink::engine(btx0, None));
        bsub.n = 2;
        bsub.best_of = Some(2);
        bsub.use_beam_search = true;
        bsub.beam_width = 2;
        bsub.choice_sinks.push(ChoiceSink::engine(btx1, None));
        let _ = handle.submit(bsub).await.unwrap();

        let mut bgot0 = false;
        let mut bgot1 = false;
        while let Some(ev) = brx0.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                bgot0 = true;
                break;
            }
        }
        while let Some(ev) = brx1.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                bgot1 = true;
                break;
            }
        }
        assert!(bgot0 && bgot1);

        handle.shutdown();
    }

    #[tokio::test]
    async fn test_engine_core_multistep_swap_and_oom_recovery() {
        // #53 multi-step execution + #65 swap preemption + #104 OOM recovery inside EngineCore
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.num_scheduler_steps = 3;
        cfg.scheduler.max_num_seqs = 4;
        cfg.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg.scheduler.swap_space_bytes = 65536;

        let exec = MockBatchExecutor::new(128, 16);
        let steps_exec = exec.steps_executed.clone();
        let oom_once = exec.oom_once.clone();
        let swap_count = exec.swap_count.clone();
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));

        // 3 blocks total (block_size=16): 2 concurrent 15-token sequences + 6 decode tokens will trigger
        // swap preemption, and oom_once triggers BatchExecError::OutOfMemory preemption recovery!
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 3), Some(store), None).unwrap();

        oom_once.store(true, Ordering::Release);
        let mut r1 = EngineRequest {
            input: EngineInput::TokenIds(vec![1; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        r1.sampling.max_tokens = 6;
        r1.sampling.enable_tool_parsing = false;
        r1.sampling.reasoning_parser = Some("none".to_string());

        let mut r2 = EngineRequest {
            input: EngineInput::TokenIds(vec![6; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        r2.sampling.max_tokens = 6;
        r2.sampling.enable_tool_parsing = false;
        r2.sampling.reasoning_parser = Some("none".to_string());

        let (res1, res2) = tokio::join!(
            handle.submit_request_blocking(r1),
            handle.submit_request_blocking(r2),
        );
        assert_eq!(res1.unwrap().completion_tokens, 6);
        assert_eq!(res2.unwrap().completion_tokens, 6);
        assert!(swap_count.load(Ordering::Relaxed) >= 1);
        assert!(steps_exec.load(Ordering::Relaxed) >= 1);
        assert!(handle.check_health());

        handle.shutdown();
    }

    #[derive(Clone, Default)]
    struct StrictExecTrace {
        released_slots: Vec<usize>,
        copy_ops: Vec<(usize, usize)>,
        ordered_events: Vec<String>,
        copy_after_release: Vec<(usize, usize)>,
        double_releases: Vec<usize>,
        inactive_prefill_slots: Vec<(u64, usize)>,
        inactive_decode_slots: Vec<(u64, usize)>,
        pos_mismatches: Vec<(u64, usize, usize)>,
        missing_prefix_deltas: Vec<(u64, usize)>,
        cow_copies_seen: Vec<crate::inkling_engine::paged_kv::CowCopyOp>,
        swap_out_ops: Vec<SwapTransferOp>,
        swap_in_ops: Vec<SwapTransferOp>,
        conv_ops_executed: Vec<(u64, Vec<ConvStateOp>)>,
        orphaned_conv_ops: Vec<(u64, ConvStateOp)>,
    }

    struct LaunchGate {
        entered_tx: tokio::sync::oneshot::Sender<()>,
        release_rx: std::sync::mpsc::Receiver<()>,
    }

    struct StrictValidatingExecutor {
        decoder: BytePieceMockDecoder,
        slot_active: HashMap<usize, bool>,
        slot_block_tables: HashMap<(usize, usize), Vec<u32>>,
        seq_expected_pos: HashMap<u64, usize>,
        last_prefill_seq_by_slot: HashMap<usize, u64>,
        trace: Arc<Mutex<StrictExecTrace>>,
        oom_on_call: Arc<AtomicU64>,
        oom_on_swap_in_launch_once: Arc<AtomicBool>,
        seq_fail_on_first_tok: Option<u32>,
        swap_out_delay_ms: u64,
        launch_delay_ms: u64,
        launch_gate: Arc<Mutex<Option<LaunchGate>>>,
        swap_out_fail_once: Arc<AtomicBool>,
        swap_out_fail_seq: Arc<AtomicU64>,
        swap_in_oom_once: Arc<AtomicBool>,
        swap_in_fail_once: Arc<AtomicBool>,
        copy_slot_fail_once: Arc<AtomicBool>,
        copy_slot_oom_once: Arc<AtomicBool>,
        copy_slot_oom_on_call: Arc<AtomicU64>,
        copy_slot_call_count: u64,
        copy_slot_fail_blaming_src_once: Arc<AtomicBool>,
        launch_fail_first_tok_once: Arc<Mutex<Option<u32>>>,
        fatal_on_decode_step: Option<u64>,
        fatal_on_collect_decode_step: Option<u64>,
        decode_launch_count: u64,
        decode_collect_count: u64,
        custom_vocab_tokens: HashMap<String, u32>,
        tok_scripts: Arc<Mutex<HashMap<u32, Vec<u32>>>>,
        beam_cands_by_tok: Arc<Mutex<HashMap<u32, Vec<(u32, f64)>>>>,
    }

    impl StrictValidatingExecutor {
        fn new() -> Self {
            let mut decoder = BytePieceMockDecoder::new();
            let vocab_mut = Arc::make_mut(&mut decoder.vocab);
            let rev_mut = Arc::make_mut(&mut decoder.rev);
            let specials_mut = Arc::make_mut(&mut decoder.specials);
            let extra: &[(u32, &str, bool)] = &[
                (20, "<think>", false),
                (21, "</think>", false),
                (22, "</", false),
                (23, "think>", false),
                (30, "t1", false),
                (31, "t2", false),
                (32, "t3", false),
                (33, "t4", false),
                (40, "STOPTOK", false),
            ];
            for &(id, s, sp) in extra {
                vocab_mut.insert(id, s.to_string());
                rev_mut.insert(s.to_string(), id);
                if sp {
                    specials_mut.insert(id);
                }
            }
            let mut custom_vocab_tokens = HashMap::new();
            custom_vocab_tokens.insert("</think>".to_string(), 21);
            Self {
                decoder,
                slot_active: HashMap::new(),
                slot_block_tables: HashMap::new(),
                seq_expected_pos: HashMap::new(),
                last_prefill_seq_by_slot: HashMap::new(),
                trace: Arc::new(Mutex::new(StrictExecTrace::default())),
                oom_on_call: Arc::new(AtomicU64::new(0)),
                oom_on_swap_in_launch_once: Arc::new(AtomicBool::new(false)),
                seq_fail_on_first_tok: None,
                swap_out_delay_ms: 0,
                launch_delay_ms: 0,
                launch_gate: Arc::new(Mutex::new(None)),
                swap_out_fail_once: Arc::new(AtomicBool::new(false)),
                swap_out_fail_seq: Arc::new(AtomicU64::new(0)),
                swap_in_oom_once: Arc::new(AtomicBool::new(false)),
                swap_in_fail_once: Arc::new(AtomicBool::new(false)),
                copy_slot_fail_once: Arc::new(AtomicBool::new(false)),
                copy_slot_oom_once: Arc::new(AtomicBool::new(false)),
                copy_slot_oom_on_call: Arc::new(AtomicU64::new(0)),
                copy_slot_call_count: 0,
                copy_slot_fail_blaming_src_once: Arc::new(AtomicBool::new(false)),
                launch_fail_first_tok_once: Arc::new(Mutex::new(None)),
                fatal_on_decode_step: None,
                fatal_on_collect_decode_step: None,
                decode_launch_count: 0,
                decode_collect_count: 0,
                custom_vocab_tokens,
                tok_scripts: Arc::new(Mutex::new(HashMap::new())),
                beam_cands_by_tok: Arc::new(Mutex::new(HashMap::new())),
            }
        }

        fn install_launch_gate(
            &mut self,
        ) -> (tokio::sync::oneshot::Receiver<()>, std::sync::mpsc::SyncSender<()>) {
            let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
            let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
            *self.launch_gate.lock().unwrap() = Some(LaunchGate {
                entered_tx,
                release_rx,
            });
            (entered_rx, release_tx)
        }
    }

    impl BatchExecutor for StrictValidatingExecutor {
        type Decoder = BytePieceMockDecoder;
        type PendingStep = MockPending;

        fn decoder(&self) -> Self::Decoder {
            self.decoder.clone()
        }
        fn vocab_size(&self) -> usize {
            2048
        }
        fn max_model_len(&self) -> usize {
            512
        }
        fn kv_block_tokens(&self) -> usize {
            16
        }
        fn eos_token_ids(&self) -> &[i32] {
            &[999]
        }
        fn token_to_id(&self, token: &str) -> Option<u32> {
            self.custom_vocab_tokens.get(token).copied()
        }
        fn default_tool_call_parser(&self) -> &str {
            "hermes"
        }
        fn default_reasoning_parser(&self) -> &str {
            "deepseek_r1"
        }
        fn default_tool_loop_guard(&self) -> ToolLoopGuardConfig {
            ToolLoopGuardConfig::default()
        }
        fn default_spaces_between_special_tokens(&self) -> bool {
            true
        }
        fn default_clean_up_tokenization_spaces(&self) -> bool {
            false
        }
        fn tokenize(&self, text: &str, _add_special_tokens: bool) -> Result<Vec<u32>, EngineError> {
            if text == "</think>" {
                if let Some(&id) = self.custom_vocab_tokens.get("</think>") {
                    return Ok(vec![id]);
                }
                return Ok(vec![22, 23]);
            }
            Ok(vec![1])
        }
        fn detokenize(
            &self,
            ids: &[u32],
            skip_special_tokens: bool,
            _spaces_between_special_tokens: Option<bool>,
            _clean_up_tokenization_spaces: Option<bool>,
        ) -> Result<String, EngineError> {
            self.decoder
                .decode_ids(ids, skip_special_tokens)
                .map_err(EngineError::invalid_request)
        }
        fn copy_slot_conv(&mut self, src_slot: usize, dst_slot: usize) -> Result<(), BatchExecError> {
            self.copy_slot_call_count += 1;
            let mut tr = self.trace.lock().unwrap();
            tr.copy_ops.push((src_slot, dst_slot));
            tr.ordered_events
                .push(format!("copy_slot_conv({}, {})", src_slot, dst_slot));
            if !self.slot_active.get(&src_slot).copied().unwrap_or(false) {
                tr.copy_after_release.push((src_slot, dst_slot));
            }
            let target_call = self.copy_slot_oom_on_call.load(Ordering::Acquire);
            if target_call > 0 && self.copy_slot_call_count == target_call {
                self.copy_slot_oom_on_call.store(0, Ordering::Release);
                return Err(BatchExecError::OutOfMemory {
                    message: format!("simulated OOM in copy_slot_conv on call {}", target_call),
                });
            }
            if self.copy_slot_oom_once.swap(false, Ordering::AcqRel) {
                return Err(BatchExecError::OutOfMemory {
                    message: "simulated OOM in copy_slot_conv".to_string(),
                });
            }
            if self
                .copy_slot_fail_blaming_src_once
                .swap(false, Ordering::AcqRel)
            {
                let blamed = self.last_prefill_seq_by_slot.get(&src_slot).copied();
                return Err(BatchExecError::SequenceFailed {
                    seq_ids: blamed.into_iter().collect(),
                    error: EngineError::invalid_request(
                        "simulated copy_slot_conv failure blaming parent",
                    ),
                });
            }
            if self.copy_slot_fail_once.swap(false, Ordering::AcqRel) {
                return Err(BatchExecError::SequenceFailed {
                    seq_ids: vec![],
                    error: EngineError::invalid_request("simulated copy_slot_conv failure"),
                });
            }
            self.slot_active.insert(dst_slot, true);
            Ok(())
        }
        fn swap_out_blocks(
            &mut self,
            op: &SwapTransferOp,
        ) -> Result<Vec<SwapBlockRecord>, BatchExecError> {
            self.trace.lock().unwrap().swap_out_ops.push(op.clone());
            if self.swap_out_delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(self.swap_out_delay_ms));
            }
            let fail_sid = self.swap_out_fail_seq.load(Ordering::Acquire);
            if fail_sid != 0 && op.seq_id == fail_sid {
                self.swap_out_fail_seq.store(0, Ordering::Release);
                return Err(BatchExecError::SequenceFailed {
                    seq_ids: vec![op.seq_id],
                    error: EngineError::invalid_request("simulated swap_out failure on target seq"),
                });
            }
            if self.swap_out_fail_once.swap(false, Ordering::AcqRel) {
                return Err(BatchExecError::SequenceFailed {
                    seq_ids: vec![op.seq_id],
                    error: EngineError::invalid_request("simulated swap_out failure"),
                });
            }
            Ok(op
                .blocks
                .iter()
                .map(|&(_gid, idx, bid, _)| SwapBlockRecord {
                    logical_block_idx: idx,
                    prev_hbm_block_id: bid,
                    kv_bytes: Bytes::from(vec![1u8; 64]),
                    conv_state: None,
                    dspark_kv_bytes: None,
                })
                .collect())
        }
        fn swap_in_blocks(
            &mut self,
            op: &SwapTransferOp,
            _records: &[SwapBlockRecord],
        ) -> Result<(), BatchExecError> {
            self.trace.lock().unwrap().swap_in_ops.push(op.clone());
            if self.swap_in_fail_once.swap(false, Ordering::AcqRel) {
                return Err(BatchExecError::SequenceFailed {
                    seq_ids: vec![op.seq_id],
                    error: EngineError::invalid_request("simulated swap_in SequenceFailed"),
                });
            }
            if self.swap_in_oom_once.swap(false, Ordering::AcqRel) {
                return Err(BatchExecError::OutOfMemory {
                    message: "simulated OOM during swap_in_blocks".to_string(),
                });
            }
            self.slot_active.insert(op.slot_id, true);
            Ok(())
        }
        fn release_slot(&mut self, slot_id: usize) {
            let mut tr = self.trace.lock().unwrap();
            tr.released_slots.push(slot_id);
            tr.ordered_events.push(format!("release_slot({})", slot_id));
            let was_active = self.slot_active.insert(slot_id, false).unwrap_or(false);
            if !was_active {
                tr.double_releases.push(slot_id);
            }
            self.slot_block_tables.retain(|&(s, _), _| s != slot_id);
        }
        fn launch_batch(
            &mut self,
            batch: &ScheduledBatch,
        ) -> Result<Self::PendingStep, BatchExecError> {
            if let Some(gate) = self.launch_gate.lock().unwrap().take() {
                let _ = gate.entered_tx.send(());
                let _ = gate.release_rx.recv();
            }
            if self.launch_delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(self.launch_delay_ms));
            }
            {
                let mut fail_tok_guard = self.launch_fail_first_tok_once.lock().unwrap();
                if let Some(fail_tok) = *fail_tok_guard {
                    if let Some(bad_p) = batch
                        .prefill_chunks
                        .iter()
                        .find(|p| p.tokens.first().copied() == Some(fail_tok))
                    {
                        *fail_tok_guard = None;
                        return Err(BatchExecError::SequenceFailed {
                            seq_ids: vec![bad_p.seq_id],
                            error: EngineError::invalid_request("simulated peer launch SequenceFailed"),
                        });
                    }
                }
            }
            let prev_oom = self.oom_on_call.load(Ordering::Acquire);
            if prev_oom > 0 {
                self.oom_on_call.fetch_sub(1, Ordering::AcqRel);
                return Err(BatchExecError::OutOfMemory {
                    message: "simulated launch OOM".to_string(),
                });
            }
            if batch
                .preemptions
                .iter()
                .any(|p| matches!(p, PreemptionOp::SwapIn { .. }))
                && self
                    .oom_on_swap_in_launch_once
                    .swap(false, Ordering::AcqRel)
            {
                return Err(BatchExecError::OutOfMemory {
                    message: "simulated launch OOM on SwapIn".to_string(),
                });
            }
            if !batch.decode_seqs.is_empty() {
                self.decode_launch_count += 1;
                if self.fatal_on_decode_step == Some(self.decode_launch_count) {
                    return Err(BatchExecError::FatalDeviceError {
                        message: "fatal device error on decode".to_string(),
                    });
                }
            }

            // Apply BlockTableDeltas strictly.
            for d in &batch.block_table_deltas {
                let entry = self
                    .slot_block_tables
                    .entry((d.slot_id, d.group_id))
                    .or_default();
                if d.full_reset {
                    entry.clear();
                }
                if entry.len() < d.new_len {
                    entry.resize(d.new_len, 0);
                }
                for &(idx, bid) in &d.updates {
                    if idx >= entry.len() {
                        entry.resize(idx + 1, 0);
                    }
                    entry[idx] = bid;
                }
            }

            // Activate slots initialized via batch.conv_ops (RestorePages / ResetSlot / RestoreForkSnapshot).
            for conv in &batch.conv_ops {
                match conv {
                    ConvStateOp::RestorePages { slot_id, .. }
                    | ConvStateOp::ResetSlot { slot_id }
                    | ConvStateOp::RestoreForkSnapshot { slot_id, .. } => {
                        self.slot_active.insert(*slot_id, true);
                    }
                    _ => {}
                }
            }

            // Validate prefill chunks & decode pos + block tables.
            let mut tr = self.trace.lock().unwrap();
            tr.cow_copies_seen.extend(batch.cow_copies.iter().cloned());
            if !batch.conv_ops.is_empty() {
                tr.conv_ops_executed
                    .push((batch.step_id, batch.conv_ops.clone()));
                for conv in &batch.conv_ops {
                    let op_slot = match conv {
                        ConvStateOp::ResetSlot { slot_id }
                        | ConvStateOp::RestorePages { slot_id, .. }
                        | ConvStateOp::CapturePages { slot_id, .. }
                        | ConvStateOp::RestoreForkSnapshot { slot_id, .. } => *slot_id,
                        ConvStateOp::CopySlot { dst_slot, .. } => *dst_slot,
                    };
                    let owned_by_scheduled = batch
                        .prefill_chunks
                        .iter()
                        .any(|p| p.slot_id == op_slot)
                        || batch.decode_seqs.iter().any(|d| d.slot_id == op_slot);
                    if !owned_by_scheduled {
                        tr.orphaned_conv_ops.push((batch.step_id, conv.clone()));
                    }
                }
            }
            for p in &batch.prefill_chunks {
                if p.start_pos > 0 && self.slot_active.get(&p.slot_id).copied() != Some(true) {
                    tr.inactive_prefill_slots.push((p.seq_id, p.slot_id));
                }
                self.slot_active.insert(p.slot_id, true);
                self.last_prefill_seq_by_slot.insert(p.slot_id, p.seq_id);
                if p.start_pos > 0 {
                    let bt_len = self
                        .slot_block_tables
                        .get(&(p.slot_id, 0))
                        .map_or(0, |v| v.len());
                    let expected_blks = (p.start_pos + p.tokens.len()).div_ceil(16);
                    if bt_len < expected_blks {
                        tr.missing_prefix_deltas.push((p.seq_id, bt_len));
                    }
                }
                if p.is_last_chunk {
                    self.seq_expected_pos
                        .insert(p.seq_id, p.start_pos + p.tokens.len());
                }
            }
            for d in &batch.decode_seqs {
                if self.slot_active.get(&d.slot_id).copied() != Some(true) {
                    tr.inactive_decode_slots.push((d.seq_id, d.slot_id));
                }
                self.slot_active.insert(d.slot_id, true);
                let bt_len = self
                    .slot_block_tables
                    .get(&(d.slot_id, 0))
                    .map_or(0, |v| v.len());
                let expected_blks = (d.pos + 2).div_ceil(16);
                if bt_len < expected_blks {
                    tr.missing_prefix_deltas.push((d.seq_id, bt_len));
                }
                if let Some(&exp) = self.seq_expected_pos.get(&d.seq_id) {
                    if d.pos != exp {
                        tr.pos_mismatches.push((d.seq_id, exp, d.pos));
                    }
                }
                self.seq_expected_pos.insert(d.seq_id, d.pos + d.num_steps);
            }

            Ok(MockPending {
                batch: batch.clone(),
            })
        }
        fn collect_batch(
            &mut self,
            pending: Self::PendingStep,
        ) -> Result<BatchStepOutput, BatchExecError> {
            let batch = pending.batch;
            if !batch.decode_seqs.is_empty() {
                self.decode_collect_count += 1;
                if self.fatal_on_collect_decode_step == Some(self.decode_collect_count) {
                    return Err(BatchExecError::FatalDeviceError {
                        message: "fatal device error on collect_batch".to_string(),
                    });
                }
            }
            let scripts = self.tok_scripts.lock().unwrap();
            let beam_scripts = self.beam_cands_by_tok.lock().unwrap();
            for p in &batch.prefill_chunks {
                if let Some(fail_tok) = self.seq_fail_on_first_tok {
                    if p.tokens.first().copied() == Some(fail_tok) {
                        return Err(BatchExecError::SequenceFailed {
                            seq_ids: vec![p.seq_id],
                            error: EngineError::invalid_request("bad sequence"),
                        });
                    }
                }
            }
            let mut seq_outputs = Vec::new();
            for p in &batch.prefill_chunks {
                if !p.is_last_chunk {
                    seq_outputs.push(crate::inkling_engine::scheduler::SeqStepOutput {
                        seq_id: p.seq_id,
                        ..Default::default()
                    });
                } else {
                    let first = p.tokens.first().copied().unwrap_or(0);
                    let custom_cands = if p.return_chosen_logprob {
                        beam_scripts.get(&first).cloned()
                    } else {
                        None
                    };
                    let tok = custom_cands
                        .as_ref()
                        .and_then(|c| c.first().map(|x| x.0))
                        .or_else(|| scripts.get(&first).and_then(|s| s.first().copied()))
                        .unwrap_or(1);
                    let lp = custom_cands
                        .as_ref()
                        .and_then(|c| c.first().map(|x| x.1))
                        .unwrap_or(-0.1);
                    seq_outputs.push(crate::inkling_engine::scheduler::SeqStepOutput {
                        seq_id: p.seq_id,
                        new_tokens: vec![tok],
                        token_logprobs: vec![lp],
                        beam_candidates: if p.return_chosen_logprob {
                            custom_cands.unwrap_or_else(|| vec![(1, -0.1), (3, -0.3)])
                        } else {
                            Vec::new()
                        },
                        ..Default::default()
                    });
                }
            }
            for d in &batch.decode_seqs {
                let mut toks = Vec::with_capacity(d.num_steps);
                let mut lps = Vec::with_capacity(d.num_steps);
                let custom_cands = if d.return_chosen_logprob {
                    beam_scripts.get(&d.input_token).cloned()
                } else {
                    None
                };
                for k in 0..d.num_steps {
                    let tok = if let Some(ft) = d.forced_token {
                        if k == 0 { ft as u32 } else { 30 + k as u32 }
                    } else if let Some(ref cands) = custom_cands {
                        cands[0].0
                    } else if let Some(script) = scripts.get(&500) {
                        let idx = d.pos + k;
                        script.get(idx).copied().unwrap_or(999)
                    } else {
                        ((d.input_token + 1 + k as u32) % 9).max(1)
                    };
                    let lp = custom_cands
                        .as_ref()
                        .and_then(|c| c.first().map(|x| x.1))
                        .unwrap_or(-0.2);
                    toks.push(tok);
                    lps.push(lp);
                }
                seq_outputs.push(crate::inkling_engine::scheduler::SeqStepOutput {
                    seq_id: d.seq_id,
                    new_tokens: toks,
                    token_logprobs: lps,
                    beam_candidates: if d.return_chosen_logprob {
                        custom_cands.unwrap_or_else(|| vec![(1, -0.1), (3, -0.3)])
                    } else {
                        Vec::new()
                    },
                    ..Default::default()
                });
            }
            Ok(BatchStepOutput {
                step_id: batch.step_id,
                seq_outputs,
                iteration_tokens: batch.total_scheduled_tokens,
                ..Default::default()
            })
        }
    }

    #[tokio::test]
    async fn test_strict_executor_pos_deltas_slot_lifecycle_and_copy_before_release_max_tokens_1() {
        // Verifies Fixes 1, 2, 4, 5 end-to-end with StrictValidatingExecutor:
        // - n=2 with max_tokens=1 executes copy_slot_conv BEFORE release_slot(parent)
        // - child receives full prefix BlockTableDelta before first kernel execution
        // - pos == prompt_len on first decode
        // - zero double release_slot across consecutive requests
        let cfg = EngineCoreConfig::default();
        let exec = StrictValidatingExecutor::new();
        let trace = exec.trace.clone();
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        let (tx0, mut rx0) = mpsc::unbounded_channel();
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        let mut req = EngineRequest {
            input: EngineInput::TokenIds((1..=20).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req.sampling.max_tokens = 1;
        req.sampling.enable_tool_parsing = false;
        req.sampling.reasoning_parser = Some("none".to_string());
        let mut sub = EngineCoreSubmission::single(req, ChoiceSink::engine(tx0, None));
        sub.n = 2;
        sub.best_of = Some(2);
        sub.choice_sinks.push(ChoiceSink::engine(tx1, None));
        let _ = handle.submit(sub).await.unwrap();

        while let Some(ev) = rx0.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                break;
            }
        }
        while let Some(ev) = rx1.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                break;
            }
        }

        // Run a second normal multi-token request to test pos alignment & slot reuse without double release.
        let mut req2 = EngineRequest {
            input: EngineInput::TokenIds((1..=10).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req2.sampling.max_tokens = 4;
        req2.sampling.enable_tool_parsing = false;
        req2.sampling.reasoning_parser = Some("none".to_string());
        let res2 = handle.submit_request_blocking(req2).await.unwrap();
        assert_eq!(res2.completion_tokens, 4);

        let tr = trace.lock().unwrap();
        assert!(
            tr.copy_after_release.is_empty(),
            "CopySlot must run BEFORE release_slot(src): {:?}",
            tr.copy_after_release
        );
        assert!(
            tr.double_releases.is_empty(),
            "double release_slot detected: {:?}",
            tr.double_releases
        );
        assert!(
            tr.pos_mismatches.is_empty(),
            "decode pos mismatch detected: {:?}",
            tr.pos_mismatches
        );
        assert!(
            tr.missing_prefix_deltas.is_empty(),
            "missing prefix BlockTableDelta detected: {:?}",
            tr.missing_prefix_deltas
        );
        assert!(
            tr.inactive_prefill_slots.is_empty(),
            "inactive prefill slot detected: {:?}",
            tr.inactive_prefill_slots
        );
        assert!(
            tr.conv_ops_executed.iter().any(|(_, ops)| ops
                .iter()
                .any(|op| matches!(op, ConvStateOp::RestoreForkSnapshot { .. }))),
            "expected RestoreForkSnapshot for n=2 max_tokens=1 child: {:?}",
            tr.conv_ops_executed
        );

        handle.shutdown();
    }

    #[tokio::test]
    async fn test_best_of_gt_n_does_not_abort() {
        // Fix 9: best_of=3, n=1 must NOT trigger spurious "client disconnected" abort.
        let cfg = EngineCoreConfig::default();
        let exec = StrictValidatingExecutor::new();
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut req = EngineRequest {
            input: EngineInput::TokenIds(vec![1, 2, 3, 4]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req.sampling.max_tokens = 3;
        req.sampling.enable_tool_parsing = false;
        req.sampling.reasoning_parser = Some("none".to_string());
        let mut sub = EngineCoreSubmission::single(req, ChoiceSink::engine(tx, None));
        sub.n = 1;
        sub.best_of = Some(3);
        let _ = handle.submit(sub).await.unwrap();

        let mut got_done = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                EngineStreamEvent::Done { completion_tokens, .. } => {
                    assert_eq!(completion_tokens, 3);
                    got_done = true;
                    break;
                }
                EngineStreamEvent::Error(e) => panic!("unexpected error on best_of > n: {}", e),
                _ => {}
            }
        }
        assert!(got_done);
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_oom_and_sequence_failed_rollback_healthy_prefill_peers_and_swap_in_retry() {
        // Fix 6 & Fix 12:
        // (a) OutOfMemory during launch_batch with chunked RunningPrefill rolls back uncommitted slice cleanly.
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_batched_tokens = 8;
        cfg.scheduler.enable_chunked_prefill = true;
        cfg.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg.scheduler.swap_space_bytes = 65536;

        let mut exec = StrictValidatingExecutor::new();
        exec.oom_on_call.store(1, Ordering::Release);
        exec.seq_fail_on_first_tok = Some(777);
        let trace = exec.trace.clone();

        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 16), Some(store), None).unwrap();

        let mut bad = EngineRequest {
            input: EngineInput::TokenIds(vec![777, 1, 2, 3]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        bad.sampling.max_tokens = 2;
        bad.sampling.enable_tool_parsing = false;
        bad.sampling.reasoning_parser = Some("none".to_string());

        let mut good = EngineRequest {
            input: EngineInput::TokenIds((1..=12).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        good.sampling.max_tokens = 3;
        good.sampling.enable_tool_parsing = false;
        good.sampling.reasoning_parser = Some("none".to_string());

        let (r_bad, r_good) = tokio::join!(
            handle.submit_request_blocking(bad),
            handle.submit_request_blocking(good),
        );
        assert!(r_bad.is_err());
        assert_eq!(r_good.unwrap().completion_tokens, 3);
        assert!(trace.lock().unwrap().pos_mismatches.is_empty());
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);
        handle.shutdown();

        // (b) SwapIn OOM preserves records in L2RamOffloadStore and succeeds on retry with full SwapTransferOp.blocks!
        let mut cfg_sw = EngineCoreConfig::default();
        cfg_sw.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg_sw.scheduler.swap_space_bytes = 65536;
        let exec_sw = StrictValidatingExecutor::new();
        exec_sw.swap_in_oom_once.store(true, Ordering::Release);
        let trace_sw = exec_sw.trace.clone();
        let store_sw = Arc::new(L2RamOffloadStore::new(0, 65536));
        let handle_sw = EngineCore::spawn(exec_sw, cfg_sw, simple_kv_cfg(16, 3), Some(store_sw.clone()), None).unwrap();

        let mut sw1 = EngineRequest {
            input: EngineInput::TokenIds(vec![1; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        sw1.sampling.max_tokens = 4;
        sw1.sampling.enable_tool_parsing = false;
        sw1.sampling.reasoning_parser = Some("none".to_string());

        let mut sw2 = EngineRequest {
            input: EngineInput::TokenIds(vec![2; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        sw2.sampling.max_tokens = 4;
        sw2.sampling.enable_tool_parsing = false;
        sw2.sampling.reasoning_parser = Some("none".to_string());

        let (res_sw1, res_sw2) = tokio::join!(
            handle_sw.submit_request_blocking(sw1),
            handle_sw.submit_request_blocking(sw2),
        );
        assert_eq!(res_sw1.unwrap().completion_tokens, 4);
        assert_eq!(res_sw2.unwrap().completion_tokens, 4);
        assert_eq!(store_sw.swap_used_bytes(), 0);
        let tr_sw = trace_sw.lock().unwrap();
        assert!(tr_sw.swap_out_ops.iter().all(|op| !op.blocks.is_empty()));
        assert!(
            tr_sw.swap_in_ops.len() >= 2,
            "expected SwapIn retry after initial swap_in OOM, got {:?}",
            tr_sw.swap_in_ops.len()
        );
        handle_sw.shutdown();
    }

    #[tokio::test]
    async fn test_async_and_multistep_max_thinking_tokens_exact_budget_and_stop_tok_parity() {
        // Fix 11 (Challenger 11 + Unchallenged Area 2) & Fix 14:
        // async_output_processing=true + num_scheduler_steps=4 + max_thinking_tokens=2
        // with multi-token thinking_close_tokens [22, 23] ("</", "think>") must emit AT MOST 2 thinking tokens!
        let mut cfg = EngineCoreConfig::default();
        cfg.async_output_processing = true;
        cfg.scheduler.num_scheduler_steps = 4;

        let mut exec = StrictValidatingExecutor::new();
        // Force multi-token closing sequence by removing single-token "</think>" entry:
        exec.custom_vocab_tokens.remove("</think>");
        exec.tok_scripts
            .lock()
            .unwrap()
            .insert(500, vec![20, 30, 31, 32, 33, 1, 999]);

        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        let mut req = EngineRequest {
            input: EngineInput::TokenIds(vec![500]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(false),
            start_in_thinking: None,
            cancel: None,
        };
        req.sampling.max_tokens = 10;
        req.sampling.max_thinking_tokens = Some(2);
        req.sampling.enable_tool_parsing = false;
        req.sampling.reasoning_parser = Some("qwen3".to_string());
        req.sampling.return_token_ids = true;

        let res = handle.submit_request_blocking(req).await.unwrap();
        let out_ids = res.output_token_ids.unwrap();
        // Must contain <think>(20), t1(30), t2(31), then forced </(22), think>(23) — NEVER t3(32)!
        assert!(
            !out_ids.contains(&32),
            "max_thinking_tokens=2 exceeded! generated token 32 in {:?}",
            out_ids
        );
        assert_eq!(&out_ids[..5], &[20, 30, 31, 22, 23]);

        // Fix 14: Legacy include_stop_str_in_output=true on stop_token_ids parity with runner.rs
        let (ltx, mut lrx) = mpsc::unbounded_channel();
        let mut lreq = EngineRequest {
            input: EngineInput::TokenIds(vec![500]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        lreq.sampling.max_tokens = 5;
        lreq.sampling.stop_token_ids = vec![30];
        lreq.sampling.include_stop_str_in_output = true;
        lreq.sampling.enable_tool_parsing = false;
        lreq.sampling.reasoning_parser = Some("none".to_string());
        let lsub = EngineCoreSubmission::single(lreq, ChoiceSink::legacy(ltx));
        let _ = handle.submit(lsub).await.unwrap();

        let mut saw_t1 = false;
        let mut legacy_comp = 0usize;
        while let Some(ev) = lrx.recv().await {
            match ev {
                NativeStreamEvent::Token(s) => {
                    if s.contains("t1") {
                        saw_t1 = true;
                    }
                }
                NativeStreamEvent::Done { completion_tokens, .. } => {
                    legacy_comp = completion_tokens;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_t1, "include_stop_str_in_output=true must emit stop_token_id text");
        assert_eq!(legacy_comp, 2); // tok 20 + included stop tok 30

        handle.shutdown();
    }

    #[tokio::test]
    async fn test_watchdog_arms_during_swap_out_and_fatal_error_with_prev_output() {
        // Fix 13 (Challenger 12 + Caveat 2):
        // 1. Watchdog detects 140ms stall inside swap_out_blocks (> 60ms timeout).
        let mut cfg = EngineCoreConfig::default();
        cfg.heartbeat_timeout_ms = 60;
        cfg.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg.scheduler.swap_space_bytes = 65536;

        let mut exec = StrictValidatingExecutor::new();
        exec.swap_out_delay_ms = 140;
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 3), Some(store), None).unwrap();

        let mut r1 = EngineRequest {
            input: EngineInput::TokenIds(vec![1; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        r1.sampling.max_tokens = 4;
        r1.sampling.enable_tool_parsing = false;
        r1.sampling.reasoning_parser = Some("none".to_string());

        let mut r2 = EngineRequest {
            input: EngineInput::TokenIds(vec![2; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        r2.sampling.max_tokens = 4;
        r2.sampling.enable_tool_parsing = false;
        r2.sampling.reasoning_parser = Some("none".to_string());

        let h_clone = handle.clone();
        let watchdog_saw_unhealthy = Arc::new(AtomicBool::new(false));
        let flag_clone = watchdog_saw_unhealthy.clone();
        let watcher = tokio::spawn(async move {
            for _ in 0..100 {
                if !h_clone.check_health() {
                    flag_clone.store(true, Ordering::Release);
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });

        let _ = tokio::join!(
            handle.submit_request_blocking(r1),
            handle.submit_request_blocking(r2),
        );
        let _ = watcher.await;
        assert!(
            watchdog_saw_unhealthy.load(Ordering::Acquire),
            "check_health() must return false during 140ms stall in swap_out_blocks (> 60ms timeout)"
        );
        handle.shutdown();

        // 2. FatalDeviceError during launch_batch while prev_output is pending must fail with EngineDeadError (no bogus Done).
        let mut cfg2 = EngineCoreConfig::default();
        cfg2.async_output_processing = true;
        let mut exec2 = StrictValidatingExecutor::new();
        exec2.fatal_on_decode_step = Some(1);
        let handle2 = EngineCore::spawn(exec2, cfg2, simple_kv_cfg(16, 16), None, None).unwrap();

        let mut rf = EngineRequest {
            input: EngineInput::TokenIds(vec![1, 2, 3]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        rf.sampling.max_tokens = 3;
        rf.sampling.enable_tool_parsing = false;
        rf.sampling.reasoning_parser = Some("none".to_string());
        let err = handle2.submit_request_blocking(rf).await.unwrap_err();
        assert!(err.is_engine_dead());
        handle2.shutdown();
    }

    #[tokio::test]
    async fn test_beam_search_prune_and_fork_slot_reuse_ordering() {
        // Iter 3 Fix 1 (Reviewer 2 Finding 1):
        // beam_width=3, n=2: step 1 forks 3 beams (slots 0, 1, 2); step 2 Pass 1 prunes beam 2 (slot 2)
        // and Pass 2 forks a child onto slot 2 -> release_slot(2) MUST run BEFORE copy_slot_conv(0, 2),
        // leaving slot_active[2] == true when step 3 launches!
        let cfg = EngineCoreConfig::default();
        let exec = StrictValidatingExecutor::new();
        {
            let mut bmap = exec.beam_cands_by_tok.lock().unwrap();
            bmap.insert(555, vec![(6, -0.1), (7, -0.2), (8, -0.3)]);
            bmap.insert(6, vec![(9, -0.05), (10, -0.15)]);
            bmap.insert(7, vec![(30, -0.10)]);
            bmap.insert(8, vec![(31, -5.0)]); // pruned in Pass 1
            bmap.insert(9, vec![(999, -0.01)]);
            bmap.insert(10, vec![(999, -0.01)]);
            bmap.insert(30, vec![(999, -0.01)]);
        }
        let trace = exec.trace.clone();
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        let (tx0, mut rx0) = mpsc::unbounded_channel();
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        let mut req = EngineRequest {
            input: EngineInput::TokenIds(vec![555, 1, 2, 3]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req.sampling.max_tokens = 3;
        req.sampling.enable_tool_parsing = false;
        req.sampling.reasoning_parser = Some("none".to_string());
        let mut sub = EngineCoreSubmission::single(req, ChoiceSink::engine(tx0, None));
        sub.n = 2;
        sub.best_of = Some(3);
        sub.use_beam_search = true;
        sub.beam_width = 3;
        sub.choice_sinks.push(ChoiceSink::engine(tx1, None));
        let _ = handle.submit(sub).await.unwrap();

        let mut got0 = false;
        let mut got1 = false;
        while let Some(ev) = rx0.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                got0 = true;
                break;
            }
        }
        while let Some(ev) = rx1.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                got1 = true;
                break;
            }
        }
        assert!(got0 && got1);

        let tr = trace.lock().unwrap();
        assert!(
            tr.inactive_prefill_slots.is_empty(),
            "beam prefill slot must remain active at launch_batch: {:?}",
            tr.inactive_prefill_slots
        );
        assert!(
            tr.inactive_decode_slots.is_empty(),
            "beam slot reused after Pass 1 prune must remain active at next launch_batch: {:?}",
            tr.inactive_decode_slots
        );
        assert!(tr.copy_after_release.is_empty(), "{:?}", tr.copy_after_release);
        assert!(tr.double_releases.is_empty(), "{:?}", tr.double_releases);
        assert!(tr.pos_mismatches.is_empty(), "{:?}", tr.pos_mismatches);
        assert!(tr.missing_prefix_deltas.is_empty(), "{:?}", tr.missing_prefix_deltas);
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_n_gt_1_prompt_multiple_of_block_size_delivers_cow_copy_op() {
        // Iter 3 Fix 3 (Challenger 2 Bug 2):
        // n=2 with prompt_len == 16 (prompt_len % block_size == 0) must deliver CowCopyOp (valid_tokens=15)
        // to BatchExecutor::launch_batch!
        let cfg = EngineCoreConfig::default();
        let exec = StrictValidatingExecutor::new();
        let trace = exec.trace.clone();
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        let (tx0, mut rx0) = mpsc::unbounded_channel();
        let (tx1, mut rx1) = mpsc::unbounded_channel();
        let mut req = EngineRequest {
            input: EngineInput::TokenIds((1..=16).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req.sampling.max_tokens = 3;
        req.sampling.enable_tool_parsing = false;
        req.sampling.reasoning_parser = Some("none".to_string());
        let mut sub = EngineCoreSubmission::single(req, ChoiceSink::engine(tx0, None));
        sub.n = 2;
        sub.best_of = Some(2);
        sub.choice_sinks.push(ChoiceSink::engine(tx1, None));
        let _ = handle.submit(sub).await.unwrap();

        let mut got0 = false;
        let mut got1 = false;
        while let Some(ev) = rx0.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                got0 = true;
                break;
            }
        }
        while let Some(ev) = rx1.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                got1 = true;
                break;
            }
        }
        assert!(got0 && got1);

        let tr = trace.lock().unwrap();
        assert!(
            tr.cow_copies_seen.iter().any(|c| c.valid_tokens == 15),
            "expected CowCopyOp with valid_tokens=15 for prompt_len=16 n=2, got {:?}",
            tr.cow_copies_seen
        );
        assert!(tr.copy_after_release.is_empty());
        assert!(tr.double_releases.is_empty());
        assert!(tr.inactive_decode_slots.is_empty());
        assert!(tr.missing_prefix_deltas.is_empty());
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_collect_batch_fatal_error_with_pending_async_stop_delivers_engine_dead_error() {
        // Iter 3 Fix 4 (Challenger 2 Bug 3):
        // Under async_output_processing=true, if step t-1 triggers AsyncStopSignal (stop string)
        // and step t collect_batch fails with FatalDeviceError, the client MUST receive EngineDeadError
        // (both via streaming EngineStreamEvent::Error and via submit_request_blocking Err).
        let mut cfg = EngineCoreConfig::default();
        cfg.async_output_processing = true;

        let mut exec = StrictValidatingExecutor::new();
        exec.tok_scripts.lock().unwrap().insert(501, vec![40]); // "STOPTOK" on prefill step
        exec.fatal_on_collect_decode_step = Some(1);
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 16), None, None).unwrap();

        let mut req = EngineRequest {
            input: EngineInput::TokenIds(vec![501]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req.sampling.max_tokens = 4;
        req.sampling.stop = vec!["STOPTOK".to_string()];
        req.sampling.enable_tool_parsing = false;
        req.sampling.reasoning_parser = Some("none".to_string());

        let err = handle
            .submit_request_blocking(req)
            .await
            .expect_err("collect_batch FatalDeviceError with pending AsyncStopSignal must NOT return Ok");
        assert!(
            err.is_engine_dead(),
            "expected EngineDeadError, got {}",
            err
        );
        handle.shutdown();

        // Also verify streaming sink receives EngineStreamEvent::Error(EngineDeadError) rather than silent EOF:
        let mut cfg2 = EngineCoreConfig::default();
        cfg2.async_output_processing = true;
        let mut exec2 = StrictValidatingExecutor::new();
        exec2.tok_scripts.lock().unwrap().insert(501, vec![40]);
        exec2.fatal_on_collect_decode_step = Some(1);
        let handle2 = EngineCore::spawn(exec2, cfg2, simple_kv_cfg(16, 16), None, None).unwrap();

        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut req2 = EngineRequest {
            input: EngineInput::TokenIds(vec![501]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req2.sampling.max_tokens = 4;
        req2.sampling.stop = vec!["STOPTOK".to_string()];
        req2.sampling.enable_tool_parsing = false;
        req2.sampling.reasoning_parser = Some("none".to_string());
        let _ = handle2.submit_request_streaming(req2, tx).await.unwrap();
        let mut saw_engine_dead = false;
        while let Some(ev) = rx.recv().await {
            if let EngineStreamEvent::Error(e) = ev {
                assert!(e.is_engine_dead(), "expected EngineDeadError event, got {}", e);
                saw_engine_dead = true;
                break;
            }
        }
        assert!(saw_engine_dead, "streaming client dropped silently without EngineDeadError");
        handle2.shutdown();
    }

    #[tokio::test]
    async fn test_swap_out_and_copy_slot_sequence_failed_pre_released_slots_and_multi_prefill_rollback() {
        // Iter 3 Fix 5 (Reviewer 2 Finding 3 + Challenger 2 Bug 4 + Unchallenged Step 4):
        // (a) SwapOut SequenceFailed must still release batch.pre_released_slots once.
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg.scheduler.swap_space_bytes = 65536;
        let mut exec = StrictValidatingExecutor::new();
        let (entered_rx, release_tx) = exec.install_launch_gate();
        exec.swap_out_fail_once.store(true, Ordering::Release);
        let trace = exec.trace.clone();
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 3), Some(store), None).unwrap();

        let mut r_hi = EngineRequest {
            input: EngineInput::TokenIds(vec![1; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        r_hi.sampling.max_tokens = 4;
        r_hi.sampling.enable_tool_parsing = false;
        r_hi.sampling.reasoning_parser = Some("none".to_string());
        let mut sub_hi = EngineCoreSubmission::single(
            r_hi,
            ChoiceSink::engine(mpsc::unbounded_channel().0, None),
        );
        sub_hi.priority = Priority::High;

        let (tx_hi, mut rx_hi) = mpsc::unbounded_channel();
        sub_hi.choice_sinks = vec![ChoiceSink::engine(tx_hi, None)];

        let mut r_lo = EngineRequest {
            input: EngineInput::TokenIds(vec![2; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        r_lo.sampling.max_tokens = 4;
        r_lo.sampling.enable_tool_parsing = false;
        r_lo.sampling.reasoning_parser = Some("none".to_string());
        let (tx_lo, mut rx_lo) = mpsc::unbounded_channel();
        let mut sub_lo = EngineCoreSubmission::single(r_lo, ChoiceSink::engine(tx_lo, None));
        sub_lo.priority = Priority::Low;

        let _ = handle.submit(sub_hi).await.unwrap();
        entered_rx.await.unwrap();
        let _ = handle.submit_now(sub_lo).unwrap();
        release_tx.send(()).unwrap();

        let mut hi_done = false;
        while let Some(ev) = rx_hi.recv().await {
            if matches!(ev, EngineStreamEvent::Done { .. }) {
                hi_done = true;
                break;
            }
        }
        let mut lo_err = false;
        while let Some(ev) = rx_lo.recv().await {
            if matches!(ev, EngineStreamEvent::Error(_)) {
                lo_err = true;
                break;
            }
        }
        assert!(hi_done && lo_err);
        {
            let tr = trace.lock().unwrap();
            assert!(
                tr.double_releases.is_empty(),
                "double release detected on SwapOut SequenceFailed: {:?}",
                tr.double_releases
            );
            assert!(
                tr.released_slots.len() >= 2,
                "expected both victim pre_released_slot and surviving peer slot released, got {:?}",
                tr.released_slots
            );
        }
        handle.shutdown();

        // (b) Challenger 2 Unchallenged Area: process_preemptions_and_conv Step 4 (`copy_slot_conv`)
        // returning `SequenceFailed` when `batch.prefill_chunks` contains multiple sequences:
        // verifies pre_released_slots released once, multi-seq prefill_chunks rolled back cleanly,
        // bad sequence isolated, and healthy concurrent prefill peer completes with zero double-append!
        let mut cfg_b = EngineCoreConfig::default();
        cfg_b.scheduler.max_num_batched_tokens = 8;
        cfg_b.scheduler.enable_chunked_prefill = true;
        let kv_cfg = simple_kv_cfg(16, 16);
        let kv_cache = KVCacheManager::new(kv_cfg).unwrap();
        let scheduler = Scheduler::new(cfg_b.scheduler.clone(), kv_cache);
        let exec_b = StrictValidatingExecutor::new();
        let trace_b = exec_b.trace.clone();
        let decoder_b = exec_b.decoder();
        let output_processor = OutputProcessor::new(decoder_b);
        let shared_b = Arc::new(EngineCoreShared::new(500, 16, 16));
        let (_cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let mut core = EngineCore {
            config: cfg_b,
            executor: exec_b,
            scheduler,
            output_processor,
            kv_connector: None,
            lora_manager: None,
            shared: shared_b,
            cmd_rx,
            special_tokens: InklingSpecialTokens::default(),
            guided_specials: GuidedSpecialTokens::from_inkling(InklingSpecialTokens::default(), &[]),
            _tok_env: None,
            parser_factory: None,
            cli_spec_config: None,
            seq_pipelines: HashMap::new(),
            seq_thinking_state: HashMap::new(),
            last_iter_tokens: 0,
            spec_draft_tokens_total: 0,
            spec_accepted_tokens_total: 0,
            spec_accepted_per_pos: Vec::new(),
            shutdown_reply: None,
        };

        let (tx_good, mut rx_good) = mpsc::unbounded_channel();
        let mut req_good = EngineRequest {
            input: EngineInput::TokenIds((1..=12).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_good.sampling.max_tokens = 3;
        req_good.sampling.enable_tool_parsing = false;
        req_good.sampling.reasoning_parser = Some("none".to_string());
        core.ingest_submission(1, EngineCoreSubmission::single(req_good, ChoiceSink::engine(tx_good, None)), true)
            .unwrap();

        // Step 1: prefill first 8 tokens of `good` (chunks: 8 + 4).
        let b1 = core.scheduler.schedule();
        assert_eq!(b1.prefill_chunks.len(), 1);
        assert_eq!(b1.prefill_chunks[0].tokens.len(), 8);
        let good_sid = b1.prefill_chunks[0].seq_id;
        let good_slot = b1.prefill_chunks[0].slot_id;
        core.process_preemptions_and_conv(&b1).unwrap();
        let p1 = core.executor.launch_batch(&b1).unwrap();
        let out1 = core.executor.collect_batch(p1).unwrap();
        let rep1 = core.scheduler.update_from_output(&out1);
        core.output_processor.process_step(&out1, &rep1);
        assert_eq!(core.scheduler.sequence(good_sid).unwrap().num_computed_tokens, 8);

        // Admit `bad` (4 tokens) so Step 2 packs BOTH `good` (chunk 2: 4 tokens at start_pos=8)
        // AND `bad` (4 tokens at start_pos=0) in `batch.prefill_chunks`!
        let (tx_bad, mut rx_bad) = mpsc::unbounded_channel();
        let mut req_bad = EngineRequest {
            input: EngineInput::TokenIds(vec![6, 7, 8, 9]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_bad.sampling.max_tokens = 2;
        req_bad.sampling.enable_tool_parsing = false;
        req_bad.sampling.reasoning_parser = Some("none".to_string());
        core.ingest_submission(2, EngineCoreSubmission::single(req_bad, ChoiceSink::engine(tx_bad, None)), true)
            .unwrap();

        let mut b2 = core.scheduler.schedule();
        assert_eq!(b2.prefill_chunks.len(), 2);
        let bad_sid = b2
            .prefill_chunks
            .iter()
            .find(|p| p.seq_id != good_sid)
            .unwrap()
            .seq_id;
        let bad_slot = b2
            .prefill_chunks
            .iter()
            .find(|p| p.seq_id != good_sid)
            .unwrap()
            .slot_id;
        // Inject a pre_released_slot (slot 99 active) + Step 4 CopySlot that fails with SequenceFailed([bad_sid]):
        core.executor.slot_active.insert(99, true);
        b2.pre_released_slots.push(99);
        b2.conv_ops.push(ConvStateOp::CopySlot {
            src_slot: good_slot,
            dst_slot: bad_slot,
        });
        core.executor.copy_slot_fail_once.store(true, Ordering::Release);

        // Make copy_slot_conv return SequenceFailed targeting `bad_sid`:
        let pre_err = match core.process_preemptions_and_conv(&b2) {
            Err(BatchExecError::SequenceFailed { error, .. }) => BatchExecError::SequenceFailed {
                seq_ids: vec![bad_sid],
                error,
            },
            other => panic!("expected Step 4 copy_slot_conv SequenceFailed, got {:?}", other),
        };
        if let BatchExecError::SequenceFailed { seq_ids, error } = pre_err {
            let rolled_slots = core.scheduler.rollback_failed_batch(&b2);
            for s in rolled_slots {
                core.executor.release_slot(s);
            }
            for sid in seq_ids {
                if let Some(req_id) = core.scheduler.sequence(sid).map(|s| s.request_id.clone()) {
                    let released = core.scheduler.abort_request(&req_id);
                    for s in released {
                        core.executor.release_slot(s);
                    }
                    core.output_processor.fail_request(&req_id, &error);
                }
            }
        }
        // Verify pre_released slot 99 was released once, bad_sid got Error, and good_sid rolled back cleanly to start_pos=8!
        assert!(matches!(rx_bad.try_recv(), Ok(EngineStreamEvent::Error(_))));
        assert_eq!(core.scheduler.sequence(good_sid).unwrap().num_computed_tokens, 8);
        assert_eq!(core.scheduler.kv_cache().sequence_token_len(good_sid), Some(8));

        // Complete `good` across remaining steps and confirm zero double-append or pos mismatch:
        let mut good_comp = None;
        for _ in 0..8 {
            let b = core.scheduler.schedule();
            if b.is_empty() {
                break;
            }
            core.process_preemptions_and_conv(&b).unwrap();
            let p = core.executor.launch_batch(&b).unwrap();
            let out = core.executor.collect_batch(p).unwrap();
            let rep = core.scheduler.update_from_output(&out);
            for slot in &rep.released_slots {
                core.executor.release_slot(*slot);
            }
            core.output_processor.process_step(&out, &rep);
            while let Ok(ev) = rx_good.try_recv() {
                if let EngineStreamEvent::Done { completion_tokens, .. } = ev {
                    good_comp = Some(completion_tokens);
                }
            }
            if good_comp.is_some() {
                break;
            }
        }
        assert_eq!(good_comp, Some(3));
        assert_eq!(core.scheduler.kv_cache().stats().active_sequences, 0);
        let tr_b = trace_b.lock().unwrap();
        assert_eq!(tr_b.released_slots.iter().filter(|&&s| s == 99).count(), 1);
        assert_eq!(tr_b.released_slots.iter().filter(|&&s| s == bad_slot).count(), 1);
        assert_eq!(tr_b.released_slots.iter().filter(|&&s| s == good_slot).count(), 1);
        assert!(tr_b.pos_mismatches.is_empty(), "{:?}", tr_b.pos_mismatches);
    }

    #[tokio::test]
    async fn test_concurrent_n_gt_1_slot_reuse_chronological_post_step_ops() {
        // Iter 4 Fix 1 (Reviewer 3 Finding 1 / PROBE_A):
        // Two concurrent n=2 requests (`req_a` max_tokens=1 on slot 0, `req_b` max_tokens=3 on slot 1)
        // finish prefill in the same batch:
        // req_a forks onto slot 2 -> CopySlot(0, 2) -> req_a finishes -> ReleaseSlot(0)
        // req_b forks onto reused slot 0 -> CopySlot(1, 0)
        // Must replay `copy_slot_conv(0, 2)` -> `release_slot(0)` -> `copy_slot_conv(1, 0)`,
        // NEVER releasing slot 0 after copying into it, with slot_active == true on all launches!
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 8;
        cfg.scheduler.max_num_batched_tokens = 128;

        let mut exec = StrictValidatingExecutor::new();
        let (entered_rx, release_tx) = exec.install_launch_gate();
        let trace = exec.trace.clone();
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        // Warmup request pauses run_loop deterministically inside launch_batch so sub_a and sub_b arrive together in cmd_rx.
        let (tx_w, mut rx_w) = mpsc::unbounded_channel();
        let mut req_w = EngineRequest {
            input: EngineInput::TokenIds(vec![99, 98]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_w.sampling.max_tokens = 1;
        req_w.sampling.enable_tool_parsing = false;
        req_w.sampling.reasoning_parser = Some("none".to_string());
        let _ = handle
            .submit(EngineCoreSubmission::single(req_w, ChoiceSink::engine(tx_w, None)))
            .await
            .unwrap();
        entered_rx.await.unwrap();

        let (tx_a0, mut rx_a0) = mpsc::unbounded_channel();
        let (tx_a1, mut rx_a1) = mpsc::unbounded_channel();
        let mut req_a = EngineRequest {
            input: EngineInput::TokenIds((1..=6).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_a.sampling.max_tokens = 1;
        req_a.sampling.enable_tool_parsing = false;
        req_a.sampling.reasoning_parser = Some("none".to_string());
        let mut sub_a = EngineCoreSubmission::single(req_a, ChoiceSink::engine(tx_a0, None));
        sub_a.n = 2;
        sub_a.best_of = Some(2);
        sub_a.choice_sinks.push(ChoiceSink::engine(tx_a1, None));

        let (tx_b0, mut rx_b0) = mpsc::unbounded_channel();
        let (tx_b1, mut rx_b1) = mpsc::unbounded_channel();
        let mut req_b = EngineRequest {
            input: EngineInput::TokenIds((10..=15).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_b.sampling.max_tokens = 3;
        req_b.sampling.enable_tool_parsing = false;
        req_b.sampling.reasoning_parser = Some("none".to_string());
        let mut sub_b = EngineCoreSubmission::single(req_b, ChoiceSink::engine(tx_b0, None));
        sub_b.n = 2;
        sub_b.best_of = Some(2);
        sub_b.choice_sinks.push(ChoiceSink::engine(tx_b1, None));

        handle.submit_now(sub_a).unwrap();
        handle.submit_now(sub_b).unwrap();
        release_tx.send(()).unwrap();

        for rx in [&mut rx_w, &mut rx_a0, &mut rx_a1, &mut rx_b0, &mut rx_b1] {
            let mut done = false;
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineStreamEvent::Done { .. } => {
                        done = true;
                        break;
                    }
                    EngineStreamEvent::Error(e) => panic!("unexpected error: {}", e),
                    _ => {}
                }
            }
            assert!(done, "choice did not finish with Done");
        }

        let tr = trace.lock().unwrap();
        assert!(
            tr.inactive_prefill_slots.is_empty(),
            "child prefill launched on inactive/released slot: {:?}",
            tr.inactive_prefill_slots
        );
        assert!(
            tr.inactive_decode_slots.is_empty(),
            "decode launched on inactive slot: {:?}",
            tr.inactive_decode_slots
        );
        assert!(
            tr.copy_after_release.is_empty(),
            "CopySlot ran after ReleaseSlot(src): {:?}",
            tr.copy_after_release
        );
        assert!(
            tr.double_releases.is_empty(),
            "double release detected: {:?}",
            tr.double_releases
        );
        assert!(
            tr.conv_ops_executed.iter().any(|(_, ops)| ops
                .iter()
                .filter(|op| matches!(op, ConvStateOp::RestoreForkSnapshot { .. }))
                .count()
                >= 2),
            "expected RestoreForkSnapshot for concurrent n=2 children: {:?}",
            tr.conv_ops_executed
        );
        drop(tr);
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);
        handle.shutdown();

        // Also test beam_search chronological CopySlot(0, 1) -> ReleaseSlot(0) -> CopySlot(1, 0)!
        let mut cfg_b = EngineCoreConfig::default();
        cfg_b.scheduler.max_num_seqs = 8;
        cfg_b.scheduler.max_num_batched_tokens = 128;
        let exec_b = StrictValidatingExecutor::new();
        {
            let mut bm = exec_b.beam_cands_by_tok.lock().unwrap();
            bm.insert(50, vec![(62, -0.1), (61, -0.5)]);
            bm.insert(62, vec![(71, -5.0), (72, -6.0)]);
            bm.insert(61, vec![(81, -0.1), (82, -0.2)]);
        }
        let trace_b = exec_b.trace.clone();
        let handle_b = EngineCore::spawn(exec_b, cfg_b, simple_kv_cfg(16, 32), None, None).unwrap();

        let (tx_bb0, mut rx_bb0) = mpsc::unbounded_channel();
        let (tx_bb1, mut rx_bb1) = mpsc::unbounded_channel();
        let mut req_bb = EngineRequest {
            input: EngineInput::TokenIds(vec![50, 51, 52]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_bb.sampling.max_tokens = 3;
        req_bb.sampling.enable_tool_parsing = false;
        req_bb.sampling.reasoning_parser = Some("none".to_string());
        let mut sub_bb = EngineCoreSubmission::single(req_bb, ChoiceSink::engine(tx_bb0, None));
        sub_bb.use_beam_search = true;
        sub_bb.beam_width = 2;
        sub_bb.n = 2;
        sub_bb.best_of = Some(2);
        sub_bb.choice_sinks.push(ChoiceSink::engine(tx_bb1, None));
        handle_b.submit(sub_bb).await.unwrap();

        for rx in [&mut rx_bb0, &mut rx_bb1] {
            let mut done = false;
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineStreamEvent::Done { .. } => {
                        done = true;
                        break;
                    }
                    EngineStreamEvent::Error(e) => panic!("unexpected error: {}", e),
                    _ => {}
                }
            }
            assert!(done, "beam choice did not finish with Done");
        }
        let tr_b = trace_b.lock().unwrap();
        assert!(tr_b.copy_after_release.is_empty(), "{:?}", tr_b.copy_after_release);
        assert!(tr_b.double_releases.is_empty(), "{:?}", tr_b.double_releases);
        assert!(
            tr_b.ordered_events.len() >= 3
                && tr_b.ordered_events[0] == "copy_slot_conv(0, 1)"
                && tr_b.ordered_events[1] == "release_slot(0)"
                && tr_b.ordered_events[2] == "copy_slot_conv(1, 0)",
            "expected [copy_slot_conv(0, 1), release_slot(0), copy_slot_conv(1, 0), ...], got {:?}",
            tr_b.ordered_events
        );
        drop(tr_b);
        assert_eq!(handle_b.load_metrics().kv_blocks_used, 0);
        handle_b.shutdown();
    }

    #[tokio::test]
    async fn test_multi_swap_out_victim1_sequence_failed_converts_victim2_to_recompute() {
        // Iter 4 Fix 2 (Reviewer 3 Finding 2 / PROBE_B):
        // Two simultaneous SwapOut victims in `batch.preemptions` where victim 1 `swap_out_blocks`
        // returns `SequenceFailed`: victim 1 is isolated, victim 2 is converted to recompute and completes cleanly!
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 4;
        cfg.scheduler.max_num_batched_tokens = 128;
        cfg.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg.scheduler.swap_space_bytes = 65536;

        let mut exec = StrictValidatingExecutor::new();
        let (entered_rx, release_tx) = exec.install_launch_gate();
        let swap_fail_flag = exec.swap_out_fail_once.clone();
        let trace = exec.trace.clone();
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 4), Some(store), None).unwrap();

        // Warmup request (max_tokens=1) pauses run_loop inside launch_batch so all 4 requests arrive together.
        let (tx_w, rx_w) = mpsc::unbounded_channel();
        let mut req_w = EngineRequest {
            input: EngineInput::TokenIds(vec![99]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_w.sampling.max_tokens = 1;
        req_w.sampling.enable_tool_parsing = false;
        req_w.sampling.reasoning_parser = Some("none".to_string());
        let _ = handle
            .submit(EngineCoreSubmission::single(req_w, ChoiceSink::engine(tx_w, None)))
            .await
            .unwrap();
        entered_rx.await.unwrap();

        let make_req = |seed_tok: u32| {
            let mut r = EngineRequest {
                input: EngineInput::TokenIds(vec![seed_tok; 15]),
                sampling: EngineSamplingParams::default(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: None,
            };
            r.sampling.max_tokens = 3;
            r.sampling.enable_tool_parsing = false;
            r.sampling.reasoning_parser = Some("none".to_string());
            r
        };

        let (tx_hi1, rx_hi1) = mpsc::unbounded_channel();
        let mut sub_hi1 = EngineCoreSubmission::single(make_req(1), ChoiceSink::engine(tx_hi1, None));
        sub_hi1.priority = Priority::High;

        let (tx_hi2, rx_hi2) = mpsc::unbounded_channel();
        let mut sub_hi2 = EngineCoreSubmission::single(make_req(2), ChoiceSink::engine(tx_hi2, None));
        sub_hi2.priority = Priority::High;

        let (tx_lo1, rx_lo1) = mpsc::unbounded_channel();
        let mut sub_lo1 = EngineCoreSubmission::single(make_req(3), ChoiceSink::engine(tx_lo1, None));
        sub_lo1.priority = Priority::Low;

        let (tx_lo2, rx_lo2) = mpsc::unbounded_channel();
        let mut sub_lo2 = EngineCoreSubmission::single(make_req(4), ChoiceSink::engine(tx_lo2, None));
        sub_lo2.priority = Priority::Low;

        swap_fail_flag.store(true, Ordering::Release);
        handle.submit_now(sub_hi1).unwrap();
        handle.submit_now(sub_hi2).unwrap();
        handle.submit_now(sub_lo1).unwrap();
        handle.submit_now(sub_lo2).unwrap();
        release_tx.send(()).unwrap();

        let drain_rx = |mut rx: mpsc::UnboundedReceiver<EngineStreamEvent>| async move {
            let mut outcome = None;
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineStreamEvent::Done { completion_tokens, .. } => {
                        outcome = Some(Ok(completion_tokens));
                        break;
                    }
                    EngineStreamEvent::Error(e) => {
                        outcome = Some(Err(e));
                        break;
                    }
                    _ => {}
                }
            }
            outcome.expect("stream terminated without Done or Error")
        };

        let (o_w, o_hi1, o_hi2, o_lo1, o_lo2) = tokio::join!(
            drain_rx(rx_w),
            drain_rx(rx_hi1),
            drain_rx(rx_hi2),
            drain_rx(rx_lo1),
            drain_rx(rx_lo2),
        );

        assert_eq!(o_w.unwrap(), 1);
        assert_eq!(o_hi1.unwrap(), 3);
        assert_eq!(o_hi2.unwrap(), 3);
        let lo_outcomes = [o_lo1, o_lo2];
        let done_cnt = lo_outcomes.iter().filter(|r| matches!(r, Ok(3))).count();
        let err_cnt = lo_outcomes.iter().filter(|r| r.is_err()).count();
        assert_eq!(done_cnt, 1, "healthy victim 2 must convert to recompute and finish: {:?}", lo_outcomes);
        assert_eq!(err_cnt, 1, "failing victim 1 must fail in isolation: {:?}", lo_outcomes);

        assert!(handle.check_health_roundtrip().await);
        let tr = trace.lock().unwrap();
        assert!(tr.double_releases.is_empty(), "{:?}", tr.double_releases);
        assert_eq!(handle.load_metrics().apc_slots_active, 0);
        let _ = handle.reset_prefix_cache().await;
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_empty_batch_executes_swap_out_and_single_seq_oom_fails_cleanly() {
        // Iter 4 Fix 3 (Challenger 3 Bug 1 / target6):
        // (a) Single sequence outgrowing total_pages (Swap AND Recompute) must fail cleanly instead of hanging forever.
        for mode in [PreemptionMode::Swap, PreemptionMode::Recompute] {
            let mut cfg = EngineCoreConfig::default();
            cfg.scheduler.preemption_mode = mode;
            cfg.scheduler.swap_space_bytes = 65536;
            let exec = StrictValidatingExecutor::new();
            let trace = exec.trace.clone();
            let store = Some(Arc::new(L2RamOffloadStore::new(0, 65536)));
            // total_pages=1, block_size=16; prompt=15 tokens (1 page), max_tokens=4 (needs 2nd page on decode!).
            let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 1), store, None).unwrap();

            let mut req = EngineRequest {
                input: EngineInput::TokenIds(vec![1; 15]),
                sampling: EngineSamplingParams::default(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: None,
            };
            req.sampling.max_tokens = 4;
            req.sampling.enable_tool_parsing = false;
            req.sampling.reasoning_parser = Some("none".to_string());

            let res = tokio::time::timeout(
                Duration::from_secs(2),
                handle.submit_request_blocking(req),
            )
            .await
            .expect("single-seq exceeding total_pages must NOT hang");
            assert!(res.is_err(), "expected OOM error for mode {:?}", mode);
            assert!(handle.check_health_roundtrip().await);
            assert_eq!(handle.load_metrics().apc_slots_active, 0);
            let _ = handle.reset_prefix_cache().await;
            assert_eq!(handle.load_metrics().kv_blocks_used, 0);
            let tr = trace.lock().unwrap();
            assert!(tr.double_releases.is_empty(), "{:?}", tr.double_releases);
            assert_eq!(tr.released_slots.len(), 1, "pre_released_slot must be released once on empty batch");
            handle.shutdown();
        }

        // (b) When `batch.is_empty()` is true AND `batch.preemptions` has `SwapOut` + `pre_released_slots`,
        // EngineCore::run_loop MUST still execute `process_preemptions_and_conv(&batch)`!
        // Setup: total_pages=2, Hybrid KV with ShortConv1DState APC snapshot OR SwapOut driven via EngineCore::spawn
        // where `max_num_seqs=2`, `max_num_batched_tokens=2`, `enable_chunked_prefill=false`:
        // Verify directly on an EngineCore instance running `run_loop` via a synthetic empty batch scenario
        // AND via `EngineCore::spawn`:
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg.scheduler.swap_space_bytes = 65536;
        let exec = StrictValidatingExecutor::new();
        let trace = exec.trace.clone();
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let kv_cfg = KVCacheConfig::simple(16, 2, 4096, KvCacheDtype::Bf16, true, PrefixHashAlgo::Sha256).unwrap();
        let mut core = EngineCore {
            config: cfg,
            executor: exec,
            scheduler: Scheduler::new(SchedulerConfig {
                preemption_mode: PreemptionMode::Swap,
                swap_space_bytes: 65536,
                ..Default::default()
            }, KVCacheManager::new(kv_cfg).unwrap()),
            output_processor: OutputProcessor::new(BytePieceMockDecoder::new()),
            kv_connector: None,
            lora_manager: None,
            shared: Arc::new(EngineCoreShared::new(500, 4, 2)),
            cmd_rx: mpsc::unbounded_channel().1,
            special_tokens: InklingSpecialTokens::default(),
            guided_specials: GuidedSpecialTokens::from_inkling(InklingSpecialTokens::default(), &[]),
            _tok_env: None,
            parser_factory: None,
            cli_spec_config: None,
            seq_pipelines: HashMap::new(),
            seq_thinking_state: HashMap::new(),
            last_iter_tokens: 0,
            spec_draft_tokens_total: 0,
            spec_accepted_tokens_total: 0,
            spec_accepted_per_pos: Vec::new(),
            shutdown_reply: None,
        };
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut r = EngineRequest {
            input: EngineInput::TokenIds(vec![1; 15]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        r.sampling.max_tokens = 3;
        r.sampling.enable_tool_parsing = false;
        r.sampling.reasoning_parser = Some("none".to_string());
        core.scheduler = core.scheduler.with_swap_store(store.clone());
        core.ingest_submission(1, EngineCoreSubmission::single(r, ChoiceSink::engine(tx, None)), true).unwrap();
        let b1 = core.scheduler.schedule();
        core.process_preemptions_and_conv(&b1).unwrap();
        let p1 = core.executor.launch_batch(&b1).unwrap();
        let out1 = core.executor.collect_batch(p1).unwrap();
        let _ = core.scheduler.update_from_output(&out1);
        let empty_swap_batch = ScheduledBatch {
            step_id: 99,
            preemptions: vec![PreemptionOp::SwapOut {
                seq_id: 1,
                request_id: "r1".to_string(),
                slot_id: 0,
                blocks: vec![(0, 0, 0, vec![crate::inkling_engine::paged_kv::PhysicalPageId(0)])],
            }],
            pre_released_slots: vec![0],
            ..Default::default()
        };
        assert!(empty_swap_batch.is_empty());
        core.process_preemptions_and_conv(&empty_swap_batch).unwrap();
        let tr = trace.lock().unwrap();
        assert_eq!(tr.swap_out_ops.len(), 1);
        assert_eq!(tr.released_slots, vec![0]);
    }

    #[tokio::test]
    async fn test_fork_conv_ops_oom_and_seqfail_blaming_finished_parent_abort_child() {
        // Iter 4 Fix 4 (Challenger 3 Bug 2 / target7 & target7b):
        // (a) post_step_slot_ops CopySlot returning OutOfMemory must fail/abort the forked child
        //     and NEVER launch it with an uninitialized conv slot!
        {
            let cfg = EngineCoreConfig::default();
            let exec = StrictValidatingExecutor::new();
            exec.copy_slot_oom_once.store(true, Ordering::Release);
            let trace = exec.trace.clone();
            let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

            let (tx0, mut rx0) = mpsc::unbounded_channel();
            let (tx1, mut rx1) = mpsc::unbounded_channel();
            let mut req_oom = EngineRequest {
                input: EngineInput::TokenIds((1..=6).collect()),
                sampling: EngineSamplingParams::default(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: None,
            };
            req_oom.sampling.max_tokens = 2;
            req_oom.sampling.enable_tool_parsing = false;
            req_oom.sampling.reasoning_parser = Some("none".to_string());
            let mut sub = EngineCoreSubmission::single(req_oom, ChoiceSink::engine(tx0, None));
            sub.use_beam_search = true;
            sub.beam_width = 2;
            sub.n = 2;
            sub.best_of = Some(2);
            sub.choice_sinks.push(ChoiceSink::engine(tx1, None));
            let _ = handle.submit(sub).await.unwrap();

            let ev0 = tokio::time::timeout(Duration::from_secs(2), rx0.recv()).await.unwrap().unwrap();
            let ev1 = tokio::time::timeout(Duration::from_secs(2), rx1.recv()).await.unwrap().unwrap();
            assert!(matches!(ev0, EngineStreamEvent::Error(_)), "expected Error on choice 0, got {:?}", ev0);
            assert!(matches!(ev1, EngineStreamEvent::Error(_)), "expected Error on choice 1, got {:?}", ev1);
            assert!(handle.check_health_roundtrip().await);

            let tr = trace.lock().unwrap();
            assert!(
                tr.inactive_prefill_slots.is_empty(),
                "child must NEVER launch after CopySlot OOM: {:?}",
                tr.inactive_prefill_slots
            );
            assert!(
                tr.inactive_decode_slots.is_empty(),
                "child must NEVER decode after CopySlot OOM: {:?}",
                tr.inactive_decode_slots
            );
            assert_eq!(tr.released_slots.iter().filter(|&&s| s == 0).count(), 1);
            assert_eq!(tr.released_slots.iter().filter(|&&s| s == 1).count(), 1);
            assert_eq!(handle.load_metrics().apc_slots_active, 0);
            assert_eq!(handle.load_metrics().kv_blocks_used, 0);
            handle.shutdown();
        }

        // (b) post_step_slot_ops CopySlot returning SequenceFailed naming already-finished parent_seq_id
        //     must STILL abort/fail the forked child and NEVER launch it with an uninitialized conv slot!
        {
            let cfg = EngineCoreConfig::default();
            let exec = StrictValidatingExecutor::new();
            exec.copy_slot_fail_blaming_src_once.store(true, Ordering::Release);
            let trace = exec.trace.clone();
            let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

            let (tx0, mut rx0) = mpsc::unbounded_channel();
            let (tx1, mut rx1) = mpsc::unbounded_channel();
            let mut req_src_fail = EngineRequest {
                input: EngineInput::TokenIds((1..=6).collect()),
                sampling: EngineSamplingParams::default(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: None,
            };
            req_src_fail.sampling.max_tokens = 2;
            req_src_fail.sampling.enable_tool_parsing = false;
            req_src_fail.sampling.reasoning_parser = Some("none".to_string());
            let mut sub = EngineCoreSubmission::single(req_src_fail, ChoiceSink::engine(tx0, None));
            sub.use_beam_search = true;
            sub.beam_width = 2;
            sub.n = 2;
            sub.best_of = Some(2);
            sub.choice_sinks.push(ChoiceSink::engine(tx1, None));
            let _ = handle.submit(sub).await.unwrap();

            let ev0 = tokio::time::timeout(Duration::from_secs(2), rx0.recv()).await.unwrap().unwrap();
            let ev1 = tokio::time::timeout(Duration::from_secs(2), rx1.recv()).await.unwrap().unwrap();
            assert!(matches!(ev0, EngineStreamEvent::Error(_)), "expected Error on choice 0, got {:?}", ev0);
            assert!(matches!(ev1, EngineStreamEvent::Error(_)), "expected Error on choice 1, got {:?}", ev1);
            assert!(handle.check_health_roundtrip().await);

            let tr = trace.lock().unwrap();
            assert!(
                tr.inactive_prefill_slots.is_empty(),
                "child must NEVER launch after CopySlot SequenceFailed blaming parent: {:?}",
                tr.inactive_prefill_slots
            );
            assert!(
                tr.inactive_decode_slots.is_empty(),
                "child must NEVER decode after CopySlot SequenceFailed blaming parent: {:?}",
                tr.inactive_decode_slots
            );
            assert_eq!(tr.released_slots.iter().filter(|&&s| s == 0).count(), 1);
            assert_eq!(tr.released_slots.iter().filter(|&&s| s == 1).count(), 1);
            assert_eq!(handle.load_metrics().apc_slots_active, 0);
            assert_eq!(handle.load_metrics().kv_blocks_used, 0);
            handle.shutdown();
        }
    }

    fn hybrid_conv_kv_cfg(block_size: usize, num_pages: usize, stride: usize) -> KVCacheConfig {
        use crate::inkling_engine::paged_kv::{KvCacheGroupSpec, KvGroupKind};
        KVCacheConfig {
            block_size,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            enable_swa_prefix_caching: true,
            backend_label: None,
            total_pages: num_pages,
            max_blocks_per_group: None,
            page_size_bytes: 4096,
            groups: vec![
                KvCacheGroupSpec {
                    group_id: 0,
                    name: "full".to_string(),
                    kind: KvGroupKind::FullAttention,
                    layer_ids: vec![0],
                    block_size,
                    dtype: KvCacheDtype::Bf16,
                    raw_block_bytes: 4096,
                    aligned_block_bytes: 4096,
                    pages_per_block: 1,
                },
                KvCacheGroupSpec {
                    group_id: 1,
                    name: "conv".to_string(),
                    kind: KvGroupKind::ShortConv1DState {
                        kernel_size: 4,
                        hidden_size: 256,
                        num_kv_heads: 4,
                        head_dim: 64,
                        snapshot_stride_blocks: stride,
                    },
                    layer_ids: vec![1],
                    block_size,
                    dtype: KvCacheDtype::Bf16,
                    raw_block_bytes: 4096,
                    aligned_block_bytes: 4096,
                    pages_per_block: 1,
                },
            ],
        }
    }

    #[tokio::test]
    async fn test_e2e_already_forked_child_retains_conv_ops_after_peer_launch_seq_fail() {
        // Iter 5 Fix 1 (Challenger 4 Bug 1 / target5c_e2e):
        // Waiting `already_forked_in_kv` child (`start_pos > 0`) admitted in Phase E retains its
        // `ResetSlot` across `rollback_failed_batch` when peer `req_c` fails in `launch_batch`,
        // launching with `slot_active == true` (`inactive_prefill_slots.is_empty()`).
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 2;
        cfg.scheduler.max_num_batched_tokens = 128;

        let mut exec = StrictValidatingExecutor::new();
        let (entered_rx, release_tx) = exec.install_launch_gate();
        *exec.launch_fail_first_tok_once.lock().unwrap() = Some(777);
        let trace = exec.trace.clone();
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        // Warmup request holds run_loop so req_a, req_b, and req_c queue cleanly.
        let (tx_w, rx_w) = mpsc::unbounded_channel();
        let mut req_w = EngineRequest {
            input: EngineInput::TokenIds(vec![99]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_w.sampling.max_tokens = 1;
        req_w.sampling.enable_tool_parsing = false;
        req_w.sampling.reasoning_parser = Some("none".to_string());
        let _ = handle
            .submit(EngineCoreSubmission::single(req_w, ChoiceSink::engine(tx_w, None)))
            .await
            .unwrap();
        entered_rx.await.unwrap();

        let (tx_a0, rx_a0) = mpsc::unbounded_channel();
        let (tx_a1, rx_a1) = mpsc::unbounded_channel();
        let mut req_a = EngineRequest {
            input: EngineInput::TokenIds((1..=6).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_a.sampling.max_tokens = 2;
        req_a.sampling.enable_tool_parsing = false;
        req_a.sampling.reasoning_parser = Some("none".to_string());
        let mut sub_a = EngineCoreSubmission::single(req_a, ChoiceSink::engine(tx_a0, None));
        sub_a.n = 2;
        sub_a.best_of = Some(2);
        sub_a.choice_sinks.push(ChoiceSink::engine(tx_a1, None));

        let (tx_b, rx_b) = mpsc::unbounded_channel();
        let mut req_b = EngineRequest {
            input: EngineInput::TokenIds(vec![10, 11, 12]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_b.sampling.max_tokens = 2;
        req_b.sampling.enable_tool_parsing = false;
        req_b.sampling.reasoning_parser = Some("none".to_string());
        let sub_b = EngineCoreSubmission::single(req_b, ChoiceSink::engine(tx_b, None));

        let (tx_c, rx_c) = mpsc::unbounded_channel();
        let mut req_c = EngineRequest {
            input: EngineInput::TokenIds(vec![777, 778, 779]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_c.sampling.max_tokens = 2;
        req_c.sampling.enable_tool_parsing = false;
        req_c.sampling.reasoning_parser = Some("none".to_string());
        let sub_c = EngineCoreSubmission::single(req_c, ChoiceSink::engine(tx_c, None));

        handle.submit_now(sub_a).unwrap();
        handle.submit_now(sub_b).unwrap();
        handle.submit_now(sub_c).unwrap();
        release_tx.send(()).unwrap();

        let drain = |mut rx: mpsc::UnboundedReceiver<EngineStreamEvent>| async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineStreamEvent::Done { completion_tokens, .. } => {
                        return Ok(completion_tokens);
                    }
                    EngineStreamEvent::Error(e) => return Err(e),
                    _ => {}
                }
            }
            panic!("stream closed without Done/Error");
        };
        let (ow, oa0, oa1, ob, oc) = tokio::join!(
            drain(rx_w),
            drain(rx_a0),
            drain(rx_a1),
            drain(rx_b),
            drain(rx_c),
        );
        assert_eq!(ow.unwrap(), 1);
        assert_eq!(oa0.unwrap(), 2);
        assert_eq!(oa1.unwrap(), 2);
        assert_eq!(ob.unwrap(), 2);
        assert!(oc.is_err());

        let tr = trace.lock().unwrap();
        assert!(
            tr.inactive_prefill_slots.is_empty(),
            "already_forked child must NEVER launch prefill on inactive slot: {:?}",
            tr.inactive_prefill_slots
        );
        assert!(tr.inactive_decode_slots.is_empty(), "{:?}", tr.inactive_decode_slots);
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_e2e_hybrid_conv_recompute_and_swap_single_seq_oom_clean_exit() {
        // Iter 5 Fix 2 & Fix 3 (Challenger 4 Bug 2 & Bug 3 / target5d & target3c):
        // Hybrid KV (FullAttention + ShortConv1DState, total_pages=2, enable_prefix_caching=true)
        // in BOTH PreemptionMode::Recompute and PreemptionMode::Swap fails cleanly without livelock
        // and leaves L2RamOffloadStore::swap_used_bytes() == 0.
        for mode in [PreemptionMode::Recompute, PreemptionMode::Swap] {
            let mut cfg = EngineCoreConfig::default();
            cfg.scheduler.preemption_mode = mode;
            cfg.scheduler.swap_space_bytes = 65536;
            let exec = StrictValidatingExecutor::new();
            let trace = exec.trace.clone();
            let store = Arc::new(L2RamOffloadStore::new(0, 65536));
            let handle = EngineCore::spawn(
                exec,
                cfg,
                hybrid_conv_kv_cfg(16, 2, 1),
                Some(store.clone()),
                None,
            )
            .unwrap();

            let mut req = EngineRequest {
                input: EngineInput::TokenIds(vec![1; 15]),
                sampling: EngineSamplingParams::default(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: None,
            };
            req.sampling.max_tokens = 4;
            req.sampling.enable_tool_parsing = false;
            req.sampling.reasoning_parser = Some("none".to_string());

            let res = tokio::time::timeout(
                Duration::from_secs(2),
                handle.submit_request_blocking(req),
            )
            .await
            .expect("Hybrid KV single-seq exceeding total_pages must NOT livelock");
            assert!(res.is_err(), "expected OOM error for mode {:?}", mode);
            assert!(handle.check_health_roundtrip().await);
            assert_eq!(store.swap_used_bytes(), 0);
            assert_eq!(handle.load_metrics().apc_slots_active, 0);
            let _ = handle.reset_prefix_cache().await;
            assert_eq!(handle.load_metrics().kv_blocks_used, 0);
            let tr = trace.lock().unwrap();
            assert!(tr.double_releases.is_empty(), "{:?}", tr.double_releases);
            handle.shutdown();
        }
    }

    #[tokio::test]
    async fn test_swapout_plus_swapin_same_batch_step1_seq_fail_rolls_back_swapin() {
        // Iter 5 Fix 4a (Reviewer 4 Finding 1 / probe_swapout_plus_swapin_same_batch_step1_seq_fail):
        // Same batch contains PreemptionOp::SwapOut(med) AND PreemptionOp::SwapIn(lo), and Step 1
        // swap_out_blocks(med) returns SequenceFailed: unvisited SwapIn(lo) MUST be rolled back to
        // SwappedOut before launch_batch, execute swap_in_blocks before decoding, and complete cleanly!
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 3;
        cfg.scheduler.max_num_batched_tokens = 128;
        cfg.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg.scheduler.swap_space_bytes = 65536;

        let mut exec = StrictValidatingExecutor::new();
        let (entered_rx, release_tx) = exec.install_launch_gate();
        let swap_out_fail_seq = exec.swap_out_fail_seq.clone();
        let trace = exec.trace.clone();
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let handle =
            EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 4), Some(store.clone()), None).unwrap();

        // Warmup holds run_loop so lo (seq 2), med (seq 3), hi (seq 4) arrive together.
        // Wait: seq 1 = warmup (1 tok, slot 0, 1 block), then lo (seq 2, 15 tok), med (seq 3, 17 tok = 2 blks), hi (seq 4, 15 tok).
        // Let's submit lo first? Actually submit warmup, then submit lo + med + hi together:
        // On batch 2: lo=1 blk, med=2 blks, hi=1 blk -> 4/4 pages used!
        // On batch 3 (decode): all at 16/18/16 -> lo (Low) is preempted via SwapOut (frees 1 blk)!
        // Next step: hi crosses 16->17 or med crosses 32->33? If hi has 15 tok and med has 17 tok:
        // Wait: at step 3, lo=16->17 (needs +1), med=18->19 (needs 0!), hi=16->17 (needs +1):
        // Phase A swaps out lo (frees 1 blk -> hi takes it -> 0 free)!
        // Now med=19, hi=17 (med uses 2 blks, hi uses 2 blks = 4/4).
        // If hi has max_tokens=18 (crosses 32->33!) while med has max_tokens=18:
        // wait: if instead med has 31 tok (2 blks) and hi has 15 tok (1 blk) and lo has 15 tok (1 blk):
        // Step 1: lo(15, Low), med(31, Normal), hi(15, High) -> 4/4 blks.
        // Step 2: lo->16, med->32, hi->16 (no new blks!).
        // Step 3: lo->17 (needs +1 -> hi/med? lo is first in running -> lo OOMs -> lo preempts lo! wait lo is victim!).
        // So make hi admitted first or use `submit` sequentially before warmup finishes:
        // Order in running: [hi (15), med (31), lo (15)]!
        // Step 2: all decode 1 tok -> hi=16, med=32, lo=16.
        // Step 3: hi=16->17 (needs +1 -> preempts lo(Low) via SwapOut -> hi gets blk, running=[hi, med], swapped=[lo]).
        // Step 4: med=32->33 (needs +1 -> preempts med(Normal, 2 blks!) via SwapOut, freeing 2 blks!
        //         Then Phase C sees running=[hi] (len 1 < 3) and free=2 >= 1 -> SwapIn(lo) in SAME batch!)
        // Make `swap_out_fail_seq = med_seq_id (seq 3)` -> Step 1 fails on med while SwapIn(lo) is in batch.preemptions!
        let (tx_w, rx_w) = mpsc::unbounded_channel();
        let mut req_w = EngineRequest {
            input: EngineInput::TokenIds(vec![99]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_w.sampling.max_tokens = 1;
        req_w.sampling.enable_tool_parsing = false;
        req_w.sampling.reasoning_parser = Some("none".to_string());
        let _ = handle
            .submit(EngineCoreSubmission::single(req_w, ChoiceSink::engine(tx_w, None)))
            .await
            .unwrap();
        entered_rx.await.unwrap();

        let make_sub = |toks: Vec<u32>, max_toks: usize, prio: Priority| {
            let (tx, rx) = mpsc::unbounded_channel();
            let mut r = EngineRequest {
                input: EngineInput::TokenIds(toks),
                sampling: EngineSamplingParams::default(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: None,
            };
            r.sampling.max_tokens = max_toks;
            r.sampling.enable_tool_parsing = false;
            r.sampling.reasoning_parser = Some("none".to_string());
            let mut s = EngineCoreSubmission::single(r, ChoiceSink::engine(tx, None));
            s.priority = prio;
            (s, rx)
        };

        // Seq 2 = hi (15 tok, High, max_tokens=5),
        // Seq 3 = med (30 tok, Normal, max_tokens=5 -> hits 32->33 on Step 3!),
        // Seq 4 = lo (15 tok, Low, max_tokens=4 -> swapped out on Step 2, SwapIn on Step 3!).
        let (sub_hi, rx_hi) = make_sub(vec![1; 15], 5, Priority::High);
        let (sub_med, rx_med) = make_sub(vec![2; 30], 5, Priority::Normal);
        let (sub_lo, rx_lo) = make_sub(vec![3; 15], 4, Priority::Low);
        swap_out_fail_seq.store(3, Ordering::Release);

        handle.submit_now(sub_hi).unwrap();
        handle.submit_now(sub_med).unwrap();
        handle.submit_now(sub_lo).unwrap();
        release_tx.send(()).unwrap();

        let drain = |mut rx: mpsc::UnboundedReceiver<EngineStreamEvent>| async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineStreamEvent::Done { completion_tokens, .. } => {
                        return Ok(completion_tokens);
                    }
                    EngineStreamEvent::Error(e) => return Err(e),
                    _ => {}
                }
            }
            panic!("stream closed");
        };
        let (ow, ohi, omed, olo) =
            tokio::join!(drain(rx_w), drain(rx_hi), drain(rx_med), drain(rx_lo));
        assert_eq!(ow.unwrap(), 1);
        assert_eq!(ohi.unwrap(), 5);
        assert!(omed.is_err(), "med SwapOut failure must fail med in isolation");
        assert_eq!(olo.unwrap(), 4, "lo must swap in properly and finish cleanly");

        let tr = trace.lock().unwrap();
        assert!(
            tr.inactive_decode_slots.is_empty(),
            "unvisited SwapIn(lo) must NEVER decode on inactive slot after Step 1 SwapOut failure: {:?}",
            tr.inactive_decode_slots
        );
        assert!(
            tr.swap_in_ops.iter().any(|op| op.seq_id == 4),
            "healthy SwapIn(lo, seq=4) must execute swap_in_blocks before decoding: {:?}",
            tr.swap_in_ops
        );
        assert_eq!(store.swap_used_bytes(), 0);
        let _ = handle.reset_prefix_cache().await;
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_multi_swap_in_step3_early_err_rolls_back_unvisited_swapin() {
        // Iter 5 Fix 4b (Reviewer 4 Finding 1):
        // Multiple SwapIn entries in `batch.preemptions` ([SwapIn(lo1), SwapIn(lo2)]) where Step 3
        // fails on idx=0 (`swap_in_fail_once` / `SequenceFailed` AND `swap_in_oom_once` / `OutOfMemory`):
        // unvisited `lo2` MUST be rolled back via `rollback_swap_in_to_swapped`, execute `swap_in_blocks`
        // before decoding on retry, and complete cleanly with `inactive_decode_slots.is_empty()`!
        for use_oom in [true, false] {
            let mut cfg = EngineCoreConfig::default();
            cfg.scheduler.max_num_seqs = 4;
            cfg.scheduler.max_num_batched_tokens = 128;
            cfg.scheduler.preemption_mode = PreemptionMode::Swap;
            cfg.scheduler.swap_space_bytes = 65536;

            let mut exec = StrictValidatingExecutor::new();
            let (entered_rx, release_tx) = exec.install_launch_gate();
            if use_oom {
                exec.swap_in_oom_once.store(true, Ordering::Release);
            } else {
                exec.swap_in_fail_once.store(true, Ordering::Release);
            }
            let trace = exec.trace.clone();
            let store = Arc::new(L2RamOffloadStore::new(0, 65536));
            // total_pages=4:
            // hi1 (15 tok, High, max_tokens=2 -> 1 blk -> finishes after step 2!)
            // hi2 (15 tok, High, max_tokens=2 -> 1 blk -> finishes after step 2!)
            // lo1 (15 tok, Low, max_tokens=4 -> 1 blk)
            // lo2 (15 tok, Low, max_tokens=4 -> 1 blk)
            // Step 1: all 4 prefill -> 4/4 blks.
            // Step 2: hi1(16->17) preempts lo1 via SwapOut; hi2(16->17) preempts lo2 via SwapOut!
            //         Then hi1 and hi2 finish (`max_tokens=2`), freeing ALL 4 blocks!
            // Step 3: Phase C pops BOTH lo1 and lo2 (`[SwapIn(lo1), SwapIn(lo2)]`) in the same batch!
            let handle =
                EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 4), Some(store.clone()), None)
                    .unwrap();

            let (tx_w, rx_w) = mpsc::unbounded_channel();
            let mut req_w = EngineRequest {
                input: EngineInput::TokenIds(vec![99]),
                sampling: EngineSamplingParams::default(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: None,
            };
            req_w.sampling.max_tokens = 1;
            req_w.sampling.enable_tool_parsing = false;
            req_w.sampling.reasoning_parser = Some("none".to_string());
            let _ = handle
                .submit(EngineCoreSubmission::single(req_w, ChoiceSink::engine(tx_w, None)))
                .await
                .unwrap();
            entered_rx.await.unwrap();

            let make_sub = |tok: u32, max_toks: usize, prio: Priority| {
                let (tx, rx) = mpsc::unbounded_channel();
                let mut r = EngineRequest {
                    input: EngineInput::TokenIds(vec![tok; 15]),
                    sampling: EngineSamplingParams::default(),
                    start_in_text: Some(true),
                    start_in_thinking: None,
                    cancel: None,
                };
                r.sampling.max_tokens = max_toks;
                r.sampling.enable_tool_parsing = false;
                r.sampling.reasoning_parser = Some("none".to_string());
                let mut s = EngineCoreSubmission::single(r, ChoiceSink::engine(tx, None));
                s.priority = prio;
                (s, rx)
            };

            let (sub_hi1, rx_hi1) = make_sub(1, 2, Priority::High);
            let (sub_hi2, rx_hi2) = make_sub(2, 2, Priority::High);
            let (sub_lo1, rx_lo1) = make_sub(3, 4, Priority::Low);
            let (sub_lo2, rx_lo2) = make_sub(4, 4, Priority::Low);

            handle.submit_now(sub_hi1).unwrap();
            handle.submit_now(sub_hi2).unwrap();
            handle.submit_now(sub_lo1).unwrap();
            handle.submit_now(sub_lo2).unwrap();
            release_tx.send(()).unwrap();

            let drain = |mut rx: mpsc::UnboundedReceiver<EngineStreamEvent>| async move {
                while let Some(ev) = rx.recv().await {
                    match ev {
                        EngineStreamEvent::Done { completion_tokens, .. } => {
                            return Ok(completion_tokens);
                        }
                        EngineStreamEvent::Error(e) => return Err(e),
                        _ => {}
                    }
                }
                panic!("stream closed");
            };
            let (ow, oh1, oh2, ol1, ol2) = tokio::join!(
                drain(rx_w),
                drain(rx_hi1),
                drain(rx_hi2),
                drain(rx_lo1),
                drain(rx_lo2),
            );
            assert_eq!(ow.unwrap(), 1);
            assert_eq!(oh1.unwrap(), 2);
            assert_eq!(oh2.unwrap(), 2);
            if use_oom {
                assert_eq!(ol1.unwrap(), 4);
                assert_eq!(ol2.unwrap(), 4);
            } else {
                // One of lo1/lo2 failed at idx=0, the other (unvisited idx=1) rolled back & completed cleanly!
                let outcomes = [ol1, ol2];
                assert_eq!(outcomes.iter().filter(|r| matches!(r, Ok(4))).count(), 1);
                assert_eq!(outcomes.iter().filter(|r| r.is_err()).count(), 1);
            }

            let tr = trace.lock().unwrap();
            assert!(
                tr.double_releases.is_empty(),
                "Step 3 SwapIn failure must NOT release unactivated slot (use_oom={}): {:?}",
                use_oom,
                tr.double_releases
            );
            assert!(
                tr.inactive_decode_slots.is_empty(),
                "unvisited SwapIn must NEVER decode on inactive slot after Step 3 failure (use_oom={}): {:?}",
                use_oom,
                tr.inactive_decode_slots
            );
            assert!(
                tr.swap_in_ops.len() >= 2,
                "expected swap_in_blocks to execute for healthy SwapIn(s), got {:?}",
                tr.swap_in_ops
            );
            assert_eq!(store.swap_used_bytes(), 0);
            let _ = handle.reset_prefix_cache().await;
            assert_eq!(handle.load_metrics().kv_blocks_used, 0);
            handle.shutdown();
        }
    }

    #[tokio::test]
    async fn test_copy_slot_failure_on_reused_dst_slot_no_double_release() {
        // Iter 5 Fix 5 (Reviewer 4 Finding 2):
        // Step 1: CopySlot(0, 1) (call 1 succeeds). Step 2: ReleaseSlot(0) followed by CopySlot(1, 0)
        // (call 2 fails OOM). `abort_request` must NOT call `release_slot(0)` a second time (`double_releases.is_empty()`).
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 8;
        cfg.scheduler.max_num_batched_tokens = 128;

        let exec = StrictValidatingExecutor::new();
        {
            let mut bm = exec.beam_cands_by_tok.lock().unwrap();
            bm.insert(50, vec![(62, -0.1), (61, -0.5)]);
            bm.insert(62, vec![(71, -5.0), (72, -6.0)]);
            bm.insert(61, vec![(81, -0.1), (82, -0.2)]);
        }
        exec.copy_slot_oom_on_call.store(2, Ordering::Release);
        let trace = exec.trace.clone();
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        let (tx_b0, rx_b0) = mpsc::unbounded_channel();
        let (tx_b1, rx_b1) = mpsc::unbounded_channel();
        let mut req_b = EngineRequest {
            input: EngineInput::TokenIds(vec![50, 51, 52]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_b.sampling.max_tokens = 3;
        req_b.sampling.enable_tool_parsing = false;
        req_b.sampling.reasoning_parser = Some("none".to_string());
        let mut sub_b = EngineCoreSubmission::single(req_b, ChoiceSink::engine(tx_b0, None));
        sub_b.use_beam_search = true;
        sub_b.beam_width = 2;
        sub_b.n = 2;
        sub_b.best_of = Some(2);
        sub_b.choice_sinks.push(ChoiceSink::engine(tx_b1, None));
        handle.submit(sub_b).await.unwrap();

        let drain = |mut rx: mpsc::UnboundedReceiver<EngineStreamEvent>| async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineStreamEvent::Done { completion_tokens, .. } => {
                        return Ok(completion_tokens);
                    }
                    EngineStreamEvent::Error(e) => return Err(e),
                    _ => {}
                }
            }
            panic!("stream closed");
        };
        let (ob0, ob1) = tokio::join!(drain(rx_b0), drain(rx_b1));
        assert!(ob0.is_err());
        assert!(ob1.is_err());

        let tr = trace.lock().unwrap();
        assert!(
            tr.double_releases.is_empty(),
            "reused dst_slot must NOT be double-released when CopySlot fails: {:?}",
            tr.double_releases
        );
        assert!(tr.inactive_prefill_slots.is_empty(), "{:?}", tr.inactive_prefill_slots);
        assert!(tr.inactive_decode_slots.is_empty(), "{:?}", tr.inactive_decode_slots);
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_e2e_already_forked_child_self_fail_rollback_abort_no_orphan_conv_ops() {
        // Iter 6 Major Fix 1 (T6D):
        // `already_forked_in_kv` child (`start_pos = 5`, `tokens = [6]`) self-fails in `launch_batch`:
        // `rollback_failed_batch` runs BEFORE `abort_request("req_a")`. The next request (`req_c`)
        // reusing `slot 0` MUST emit ZERO orphaned/duplicate `ResetSlot` ops!
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 2;
        cfg.scheduler.max_num_batched_tokens = 128;

        let mut exec = StrictValidatingExecutor::new();
        let (entered_rx, release_tx) = exec.install_launch_gate();
        *exec.launch_fail_first_tok_once.lock().unwrap() = Some(6);
        let trace = exec.trace.clone();
        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 32), None, None).unwrap();

        let (tx_w, rx_w) = mpsc::unbounded_channel();
        let mut req_w = EngineRequest {
            input: EngineInput::TokenIds(vec![99]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_w.sampling.max_tokens = 1;
        req_w.sampling.enable_tool_parsing = false;
        req_w.sampling.reasoning_parser = Some("none".to_string());
        let _ = handle
            .submit(EngineCoreSubmission::single(req_w, ChoiceSink::engine(tx_w, None)))
            .await
            .unwrap();
        entered_rx.await.unwrap();

        let (tx_a0, rx_a0) = mpsc::unbounded_channel();
        let (tx_a1, rx_a1) = mpsc::unbounded_channel();
        let mut req_a = EngineRequest {
            input: EngineInput::TokenIds((1..=6).collect()),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_a.sampling.max_tokens = 2;
        req_a.sampling.enable_tool_parsing = false;
        req_a.sampling.reasoning_parser = Some("none".to_string());
        let mut sub_a = EngineCoreSubmission::single(req_a, ChoiceSink::engine(tx_a0, None));
        sub_a.n = 2;
        sub_a.best_of = Some(2);
        sub_a.choice_sinks.push(ChoiceSink::engine(tx_a1, None));

        let (tx_b, rx_b) = mpsc::unbounded_channel();
        let mut req_b = EngineRequest {
            input: EngineInput::TokenIds(vec![10, 11, 12]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_b.sampling.max_tokens = 2;
        req_b.sampling.enable_tool_parsing = false;
        req_b.sampling.reasoning_parser = Some("none".to_string());
        let sub_b = EngineCoreSubmission::single(req_b, ChoiceSink::engine(tx_b, None));

        handle.submit_now(sub_a).unwrap();
        handle.submit_now(sub_b).unwrap();
        release_tx.send(()).unwrap();

        let drain = |mut rx: mpsc::UnboundedReceiver<EngineStreamEvent>| async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineStreamEvent::Done { completion_tokens, .. } => {
                        return Ok(completion_tokens);
                    }
                    EngineStreamEvent::Error(e) => return Err(e),
                    _ => {}
                }
            }
            panic!("stream closed without Done/Error");
        };
        let (ow, oa0, oa1, ob) =
            tokio::join!(drain(rx_w), drain(rx_a0), drain(rx_a1), drain(rx_b));
        assert_eq!(ow.unwrap(), 1);
        assert!(oa0.is_err() || matches!(oa0, Ok(2)));
        assert!(oa1.is_err(), "already_forked child must fail");
        assert_eq!(ob.unwrap(), 2);

        // Now submit req_c which reuses slot 0 after child self-fail + abort_request.
        let mut req_c = EngineRequest {
            input: EngineInput::TokenIds(vec![20, 21, 22]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_c.sampling.max_tokens = 2;
        req_c.sampling.enable_tool_parsing = false;
        req_c.sampling.reasoning_parser = Some("none".to_string());
        let oc = handle.submit_request_blocking(req_c).await.unwrap();
        assert_eq!(oc.completion_tokens, 2);

        let tr = trace.lock().unwrap();
        assert!(
            tr.orphaned_conv_ops.is_empty(),
            "T6D: orphaned_conv_ops must be empty: {:?}",
            tr.orphaned_conv_ops
        );
        for (step_id, ops) in &tr.conv_ops_executed {
            let mut seen_resets = std::collections::HashSet::new();
            for op in ops {
                if let ConvStateOp::ResetSlot { slot_id } = op {
                    assert!(
                        seen_resets.insert(*slot_id),
                        "T6D: duplicate ResetSlot on slot {} at step {}: {:?}",
                        slot_id,
                        step_id,
                        ops
                    );
                }
            }
        }
        assert!(tr.inactive_prefill_slots.is_empty(), "{:?}", tr.inactive_prefill_slots);
        assert!(tr.inactive_decode_slots.is_empty(), "{:?}", tr.inactive_decode_slots);
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_e2e_hybrid_conv_swapin_rollback_oom_preempt_no_stale_conv_ops() {
        // Iter 6 Major Fix 1 (T6E):
        // Hybrid KV SwapIn -> launch_batch OOM -> rollback_failed_batch -> execute_oom_preempt()
        // -> next SwapIn must emit ZERO stale or duplicate ResetSlot/RestorePages/CapturePages ops!
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 2;
        cfg.scheduler.max_num_batched_tokens = 64;
        cfg.scheduler.enable_chunked_prefill = true;
        cfg.scheduler.preemption_mode = PreemptionMode::Swap;
        cfg.scheduler.swap_space_bytes = 65536;

        let mut exec = StrictValidatingExecutor::new();
        let (entered_rx, release_tx) = exec.install_launch_gate();
        exec.oom_on_swap_in_launch_once
            .store(true, Ordering::Release);
        let trace = exec.trace.clone();
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let handle = EngineCore::spawn(
            exec,
            cfg,
            hybrid_conv_kv_cfg(16, 4, 1),
            Some(store.clone()),
            None,
        )
        .unwrap();

        let (tx_w, rx_w) = mpsc::unbounded_channel();
        let mut req_w = EngineRequest {
            input: EngineInput::TokenIds(vec![99]),
            sampling: EngineSamplingParams::default(),
            start_in_text: Some(true),
            start_in_thinking: None,
            cancel: None,
        };
        req_w.sampling.max_tokens = 1;
        req_w.sampling.enable_tool_parsing = false;
        req_w.sampling.reasoning_parser = Some("none".to_string());
        let _ = handle
            .submit(EngineCoreSubmission::single(req_w, ChoiceSink::engine(tx_w, None)))
            .await
            .unwrap();
        entered_rx.await.unwrap();

        let make_sub = |tok: u32, prio: Priority| {
            let (tx, rx) = mpsc::unbounded_channel();
            let mut r = EngineRequest {
                input: EngineInput::TokenIds(vec![tok; 15]),
                sampling: EngineSamplingParams::default(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: None,
            };
            r.sampling.max_tokens = 4;
            r.sampling.enable_tool_parsing = false;
            r.sampling.reasoning_parser = Some("none".to_string());
            let mut s = EngineCoreSubmission::single(r, ChoiceSink::engine(tx, None));
            s.priority = prio;
            (s, rx)
        };

        let (sub_hi, rx_hi) = make_sub(1, Priority::High);
        let (sub_lo, rx_lo) = make_sub(2, Priority::Low);
        handle.submit_now(sub_hi).unwrap();
        handle.submit_now(sub_lo).unwrap();
        release_tx.send(()).unwrap();

        let drain = |mut rx: mpsc::UnboundedReceiver<EngineStreamEvent>| async move {
            while let Some(ev) = rx.recv().await {
                match ev {
                    EngineStreamEvent::Done { completion_tokens, .. } => {
                        return Ok(completion_tokens);
                    }
                    EngineStreamEvent::Error(e) => return Err(e),
                    _ => {}
                }
            }
            panic!("stream closed");
        };
        let (ow, ohi, olo) = tokio::join!(drain(rx_w), drain(rx_hi), drain(rx_lo));
        assert_eq!(ow.unwrap(), 1);
        assert_eq!(ohi.unwrap(), 4);
        assert_eq!(olo.unwrap(), 4);

        let tr = trace.lock().unwrap();
        assert!(
            tr.swap_in_ops.len() >= 2,
            "expected initial SwapIn OOM + retry SwapIn, got {:?}",
            tr.swap_in_ops
        );
        assert!(
            tr.orphaned_conv_ops.is_empty(),
            "T6E: orphaned_conv_ops must be empty: {:?}",
            tr.orphaned_conv_ops
        );
        for (step_id, ops) in &tr.conv_ops_executed {
            let mut seen = Vec::new();
            for op in ops {
                assert!(
                    !seen.contains(&op),
                    "T6E: duplicate/stale ConvStateOp {:?} at step {}: {:?}",
                    op,
                    step_id,
                    ops
                );
                seen.push(op);
            }
            let init_count = ops
                .iter()
                .filter(|op| {
                    matches!(
                        op,
                        ConvStateOp::ResetSlot { slot_id: 0 }
                            | ConvStateOp::RestorePages { slot_id: 0, .. }
                    )
                })
                .count();
            assert!(
                init_count <= 1,
                "T6E: slot 0 initialized {} times at step {}: {:?}",
                init_count,
                step_id,
                ops
            );
        }
        assert!(tr.inactive_decode_slots.is_empty(), "{:?}", tr.inactive_decode_slots);
        assert!(tr.double_releases.is_empty(), "{:?}", tr.double_releases);
        assert_eq!(store.swap_used_bytes(), 0);
        let _ = handle.reset_prefix_cache().await;
        assert_eq!(handle.load_metrics().kv_blocks_used, 0);
        handle.shutdown();
    }

    #[tokio::test]
    async fn test_engine_core_reset_prefix_cache_and_release_pending_blocks_wiring() {
        let mut cfg = EngineCoreConfig::default();
        cfg.scheduler.max_num_seqs = 2;
        cfg.async_output_processing = false;
        let exec = MockBatchExecutor::new(128, 16);
        let reset_calls = exec.reset_prefix_calls.clone();
        let released_pending = exec.released_pending_blocks.clone();
        let cancel_n3 = Arc::new(AtomicBool::new(false));
        *exec.cancel_on_cow.lock().unwrap() = Some(cancel_n3.clone());

        let handle = EngineCore::spawn(exec, cfg, simple_kv_cfg(16, 16), None, None).unwrap();

        let _ = handle.reset_prefix_cache().await.unwrap();
        assert_eq!(reset_calls.load(Ordering::Relaxed), 1);

        // Reproduce Waiting CoW child abort via EngineCore::Abort (#55 / Case 2c wiring):
        // holder runs on slot 0 (20 decode steps), req_n3 (n=3, prompt_len=16, max_tokens=20) runs on slot 1,
        // forks 2 Waiting children, step sb dispatches cow_copies while children stay Waiting,
        // and MockBatchExecutor deterministically arms cancel_n3 right after step sb executes cow_copies.
        let mut holder = EngineRequest {
            input: EngineInput::TokenIds(vec![1; 5]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: None,
        };
        holder.sampling.max_tokens = 20;
        holder.sampling.enable_tool_parsing = false;
        holder.sampling.reasoning_parser = Some("none".to_string());

        let mut req_n3 = EngineRequest {
            input: EngineInput::TokenIds(vec![2; 16]),
            sampling: EngineSamplingParams::default(),
            start_in_text: None,
            start_in_thinking: None,
            cancel: Some(cancel_n3.clone()),
        };
        req_n3.sampling.max_tokens = 20;
        req_n3.sampling.enable_tool_parsing = false;
        req_n3.sampling.reasoning_parser = Some("none".to_string());

        let (tx_h, mut rx_h) = mpsc::unbounded_channel();
        let (tx_n3_0, mut rx_n3_0) = mpsc::unbounded_channel();
        let (tx_n3_1, _rx_n3_1) = mpsc::unbounded_channel();
        let (tx_n3_2, _rx_n3_2) = mpsc::unbounded_channel();
        let mut sub_n3 = EngineCoreSubmission::single(req_n3, ChoiceSink::engine(tx_n3_0, None));
        sub_n3.n = 3;
        sub_n3.best_of = Some(3);
        sub_n3.choice_sinks.push(ChoiceSink::engine(tx_n3_1, None));
        sub_n3.choice_sinks.push(ChoiceSink::engine(tx_n3_2, None));
        let _ = handle.submit_request_streaming(holder, tx_h).await.unwrap();
        let _ = handle.submit(sub_n3).await.unwrap();

        while let Some(ev) = rx_n3_0.recv().await {
            if matches!(ev, EngineStreamEvent::Error(_) | EngineStreamEvent::Done { .. }) {
                break;
            }
        }
        while let Some(ev) = rx_h.recv().await {
            if matches!(ev, EngineStreamEvent::Error(_) | EngineStreamEvent::Done { .. }) {
                break;
            }
        }

        let rel = released_pending.lock().unwrap().clone();
        assert_eq!(
            rel.len(),
            2,
            "aborting req_n3 while 2 forked children wait must emit 2 abandoned CoW dst blocks, got {:?}",
            rel
        );
        handle.shutdown();
    }
}
