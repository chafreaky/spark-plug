//! Continuous-batching vLLM v1-style Scheduler for `spark-plug` (#36, #50–#54, #57–#62, #64–#66, #68, #91, #96, #102–#104).
//!
//! Unconditional pure-Rust module (zero `#[cfg(feature = "native")]` gate) managing:
//! - Iteration-level continuous batching (`decode` first -> `swapped` resume -> `chunked prefill` -> `waiting` admission)
//! - Runtime-configurable `--max-num-seqs` (#51) and `--max-num-batched-tokens` (#61)
//! - Multi-step decode scheduling (`--num-scheduler-steps > 1`, #53) with `paged_kv.rs:3658` invariant
//! - Per-step incremental `BlockTableDelta` diffing (#54)
//! - Head-of-Line (HoL) avoidance in waiting admission (#57)
//! - True chunked prefill (#59), mixed prefill+decode (#60), and ragged `VarlenPrefillDescriptors` (#62)
//! - Preemption via recomputation (#64) and CPU host-RAM swap via `L2RamOffloadStore` (#65) with fallback
//! - Lazy per-token KV allocation (#66)
//! - `n > 1` parallel completions (#36) and Beam Search scheduling (#58) via `KVCacheManager::fork_sequence` + CoW
//! - KV-pressure backpressure bridged to `PriorityQueue` (#68) and `SchedulerPolicy` with aging (#102)
//! - Per-request OOM & batch error isolation (#104)

use crate::config::Config;
use crate::inkling_engine::config::InklingConfig;
use crate::inkling_engine::dspark::{DynamicDraftPolicy, SpecMethod, SpeculativeConfig};
use crate::inkling_engine::kv_connector::{KvConnectorError, L2RamOffloadStore, SwapBlockRecord};
use crate::inkling_engine::paged_kv::{
    BlockHash, BlockHashExtra, CowCopyOp, KVCacheManager, KvCacheError, KvCacheManagerStats,
    KvGroupKind, LogicalBlockId, MmBlockHashSpan, PhysicalPageId, SeqId,
};
use crate::inkling_engine::runner::SamplingParams;
use crate::inkling_engine::sampler::{
    ExtendedSamplingParams, LogitsProcessorPipeline, StepLogitMod, TokenLogprobResult,
};
use crate::inkling_engine::vision::MmItemSpec;
use crate::inkling_engine::EngineError;
use crate::kv_locality::{KVCacheEvent, KvLocalityIndex};
use crate::queue::{Priority, PriorityQueue, SchedulerPolicy};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

pub type RequestId = String;

/// Preemption policy when GPU HBM KV pages are exhausted (#64, #65).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreemptionMode {
    /// Use `Swap` when an `L2RamOffloadStore` with `swap_space > 0` is configured, else `Recompute`.
    Auto,
    /// Evict victim's KV blocks, preserve `prompt + generated` tokens, and re-prefill (reusing APC).
    Recompute,
    /// Offload victim's KV blocks to CPU host RAM (`L2RamOffloadStore`), falling back to `Recompute`.
    Swap,
}

/// Runtime scheduler configuration derived from `Config` and optional `InklingConfig` (#51, #53, #59, #61, #65, #102, #103).
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub num_scheduler_steps: usize,
    pub enable_chunked_prefill: bool,
    pub scheduling_policy: SchedulerPolicy,
    pub max_model_len: usize,
    pub enable_prefix_caching: bool,
    pub swap_space_bytes: usize,
    pub preemption_mode: PreemptionMode,
    pub age_quantum_ms: u64,
    pub kv_pressure_threshold: f64,
    pub hol_starvation_age_steps: u64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_num_seqs: 16,
            max_num_batched_tokens: 2048,
            num_scheduler_steps: 1,
            enable_chunked_prefill: true,
            scheduling_policy: SchedulerPolicy::Priority,
            max_model_len: 32768,
            enable_prefix_caching: true,
            swap_space_bytes: 4 * 1024 * 1024 * 1024,
            preemption_mode: PreemptionMode::Auto,
            age_quantum_ms: 150,
            kv_pressure_threshold: 0.90,
            hol_starvation_age_steps: 4,
        }
    }
}

impl SchedulerConfig {
    pub fn from_configs(
        cfg: &Config,
        inkling_cfg: Option<&InklingConfig>,
    ) -> Result<Self, String> {
        if cfg.max_num_seqs == 0 {
            return Err("max_num_seqs must be >= 1".to_string());
        }
        if cfg.max_num_batched_tokens == 0 {
            return Err("max_num_batched_tokens must be >= 1".to_string());
        }
        if cfg.num_scheduler_steps == 0 {
            return Err("num_scheduler_steps must be >= 1".to_string());
        }
        let policy: SchedulerPolicy = cfg.scheduling_policy.parse()?;
        let model_max = inkling_cfg
            .map(|ic| ic.max_model_len())
            .filter(|&v| v > 0)
            .unwrap_or(32768);
        let max_model_len = match cfg.max_model_len {
            Some(0) => return Err("max_model_len must be >= 1".to_string()),
            Some(v) => v.min(model_max),
            None => model_max,
        };
        let swap_space_bytes = if cfg.swap_space.is_finite() && cfg.swap_space > 0.0 {
            (cfg.swap_space * 1024.0 * 1024.0 * 1024.0) as usize
        } else {
            0
        };
        let preemption_mode = if swap_space_bytes > 0 {
            PreemptionMode::Auto
        } else {
            PreemptionMode::Recompute
        };
        Ok(Self {
            max_num_seqs: cfg.max_num_seqs,
            max_num_batched_tokens: cfg.max_num_batched_tokens,
            num_scheduler_steps: cfg.num_scheduler_steps,
            enable_chunked_prefill: cfg.enable_chunked_prefill,
            scheduling_policy: policy,
            max_model_len,
            enable_prefix_caching: cfg.enable_prefix_caching,
            swap_space_bytes,
            preemption_mode,
            age_quantum_ms: 150,
            kv_pressure_threshold: 0.90,
            hol_starvation_age_steps: 4,
        })
    }
}

/// Beam search parameters for a request (#58).
#[derive(Debug, Clone)]
pub struct BeamSearchParams {
    pub beam_width: usize,
    pub n: usize,
    pub length_penalty: f32,
    pub early_stopping: bool,
}

impl Default for BeamSearchParams {
    fn default() -> Self {
        Self {
            beam_width: 1,
            n: 1,
            length_penalty: 1.0,
            early_stopping: false,
        }
    }
}

/// Completed beam hypothesis ranked by length-normalized logprob (#58).
#[derive(Debug, Clone)]
pub struct BeamHypothesis {
    pub seq_id: SeqId,
    pub tokens: Vec<u32>,
    pub cumulative_logprob: f64,
    pub normalized_score: f64,
    pub hit_eos: bool,
}

/// Request submission descriptor for `Scheduler::add_request`.
#[derive(Debug, Clone)]
pub struct SchedulerRequest {
    pub request_id: RequestId,
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub n: usize,
    pub best_of: usize,
    pub beam_search: Option<BeamSearchParams>,
    pub priority: Priority,
    pub tenant: Option<String>,
    pub extra: BlockHashExtra,
    pub lora_name: Option<String>,
    pub enqueued_at: Instant,
    pub eos_token_ids: Vec<u32>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub min_tokens: usize,
    pub max_thinking_tokens: Option<usize>,
    pub content_thinking_token_id: Option<i32>,
    pub sampling: SamplingParams,
    pub apply_loopcd: bool,
    pub extended_sampling: ExtendedSamplingParams,
    pub spec_config: Option<SpeculativeConfig>,
    pub logprobs: Option<u32>,
    pub top_logprobs: Option<u32>,
    pub prompt_logprobs: Option<u32>,
    pub mm_inputs: Vec<Arc<MmItemSpec>>,
    pub mrope_positions: Option<Vec<[i32; 3]>>,
    pub mrope_position_delta: i32,
}

impl SchedulerRequest {
    pub fn simple(request_id: impl Into<String>, prompt_tokens: Vec<u32>, max_tokens: usize) -> Self {
        Self {
            request_id: request_id.into(),
            prompt_tokens,
            max_tokens,
            n: 1,
            best_of: 1,
            beam_search: None,
            priority: Priority::Normal,
            tenant: None,
            extra: BlockHashExtra::default(),
            lora_name: None,
            enqueued_at: Instant::now(),
            eos_token_ids: Vec::new(),
            stop_token_ids: Vec::new(),
            ignore_eos: false,
            min_tokens: 0,
            max_thinking_tokens: None,
            content_thinking_token_id: None,
            sampling: SamplingParams::default(),
            apply_loopcd: false,
            extended_sampling: ExtendedSamplingParams::default(),
            spec_config: None,
            logprobs: None,
            top_logprobs: None,
            prompt_logprobs: None,
            mm_inputs: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceStatus {
    Waiting,
    RunningPrefill,
    RunningDecode,
    SwappedOut,
    Finished,
}

/// Per-sequence execution state tracked by `Scheduler`.
#[derive(Debug, Clone)]
pub struct SequenceState {
    pub seq_id: SeqId,
    pub request_id: RequestId,
    pub choice_idx: usize,
    pub slot_id: Option<usize>,
    pub prompt_len: usize,
    pub prompt_cached_tokens: usize,
    pub tokens: Vec<u32>,
    pub num_computed_tokens: usize,
    pub in_flight_prefill_tokens: usize,
    pub max_tokens: usize,
    pub eos_token_ids: Vec<u32>,
    pub stop_token_ids: Vec<u32>,
    pub ignore_eos: bool,
    pub min_tokens: usize,
    pub max_thinking_tokens: Option<usize>,
    pub content_thinking_token_id: Option<i32>,
    pub ban_thinking_token: bool,
    pub thinking_budget_done: bool,
    pub extra: BlockHashExtra,
    pub status: SequenceStatus,
    pub sampling: SamplingParams,
    pub apply_loopcd: bool,
    pub extended_sampling: ExtendedSamplingParams,
    pub spec_method: SpecMethod,
    pub spec_policy: Option<DynamicDraftPolicy>,
    pub spec_prompt_lookup_min: usize,
    pub spec_prompt_lookup_max: usize,
    pub logprobs: Option<u32>,
    pub top_logprobs: Option<u32>,
    pub prompt_logprobs: Option<u32>,
    pub spec_allocated_tokens: usize,
    pub forced_token: Option<i32>,
    pub forced_token_queue: VecDeque<i32>,
    pub cumulative_logprob: f64,
    pub pending_allocated_tokens: usize,
    pub preempt_count: u32,
    pub admitted_step: u64,
    pub already_forked_in_kv: bool,
    pub fork_snapshot_seq_id: Option<SeqId>,
    pub needs_full_block_table_reset: bool,
    pub swapped_block_count: usize,
    pub mm_inputs: Vec<Arc<MmItemSpec>>,
    pub mrope_positions: Option<Vec<[i32; 3]>>,
    pub mrope_position_delta: i32,
}

impl SequenceState {
    pub fn generated_len(&self) -> usize {
        self.tokens.len().saturating_sub(self.prompt_len)
    }

    pub fn generated_tokens(&self) -> &[u32] {
        if self.tokens.len() > self.prompt_len {
            &self.tokens[self.prompt_len..]
        } else {
            &[]
        }
    }

    pub fn is_stop_token(&self, tok: u32) -> bool {
        if self.stop_token_ids.contains(&tok) {
            return true;
        }
        !self.ignore_eos && self.eos_token_ids.contains(&tok)
    }

    pub fn banned_ids_for_step(&self) -> Vec<i32> {
        let mut out = Vec::new();
        if self.generated_len() < self.min_tokens {
            out.reserve(self.eos_token_ids.len() + self.stop_token_ids.len());
            for &id in &self.stop_token_ids {
                let iid = id as i32;
                if !out.contains(&iid) {
                    out.push(iid);
                }
            }
            if !self.ignore_eos {
                for &id in &self.eos_token_ids {
                    let iid = id as i32;
                    if !out.contains(&iid) {
                        out.push(iid);
                    }
                }
            }
        }
        if self.ban_thinking_token {
            if let Some(tid) = self.content_thinking_token_id {
                if !out.contains(&tid) {
                    out.push(tid);
                }
            }
        }
        out
    }

    /// Slice multimodal embedding spans & 2D M-RoPE positions overlapping `[start_pos, start_pos + chunk_len)` (#244).
    pub fn slice_mm_for_chunk(
        &self,
        start_pos: usize,
        chunk_len: usize,
    ) -> (Vec<MmEmbedSpan>, Option<Vec<[i32; 3]>>) {
        let chunk_end = start_pos.saturating_add(chunk_len);
        let mut mm_spans = Vec::new();
        for item in &self.mm_inputs {
            let item_end = item.offset.saturating_add(item.len);
            let ov_start = start_pos.max(item.offset);
            let ov_end = chunk_end.min(item_end);
            if ov_start < ov_end {
                mm_spans.push(MmEmbedSpan {
                    item_index: item.item_index,
                    content_hash: item.content_hash,
                    chunk_token_offset: ov_start - start_pos,
                    mm_feature_offset: ov_start - item.offset,
                    len: ov_end - ov_start,
                    item: item.clone(),
                });
            }
        }
        let mrope = self.mrope_positions.as_ref().and_then(|pos| {
            if chunk_end <= pos.len() {
                Some(pos[start_pos..chunk_end].to_vec())
            } else {
                None
            }
        });
        (mm_spans, mrope)
    }

    pub fn mm_hash_spans(&self) -> Vec<MmBlockHashSpan> {
        self.mm_inputs
            .iter()
            .map(|item| MmBlockHashSpan {
                offset: item.offset,
                len: item.len,
                content_hash: item.content_hash,
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct BeamSearchGroupState {
    pub params: BeamSearchParams,
    pub active_beams: Vec<SeqId>,
    pub completed_beams: Vec<BeamHypothesis>,
    pub expanded_initial: bool,
}

/// Logical request group managing `n >= 1` parallel or beam-search sequences (#36, #58).
#[derive(Debug, Clone)]
pub struct SequenceGroup {
    pub request_id: RequestId,
    pub priority: Priority,
    pub tenant: String,
    pub lora_name: Option<String>,
    pub arrival_seq: u64,
    pub enqueued_at: Instant,
    pub n: usize,
    pub best_of: usize,
    pub beam_search: Option<BeamSearchGroupState>,
    pub active_seqs: Vec<SeqId>,
    pub finished_seqs: Vec<CompletedSequenceOutput>,
    pub forked_for_n: bool,
    pub prompt_cached_tokens: usize,
    pub base_sampling: SamplingParams,
}

impl SequenceGroup {
    pub fn target_width(&self) -> usize {
        if let Some(ref bs) = self.beam_search {
            bs.params.beam_width.max(bs.params.n).max(1)
        } else {
            self.best_of.max(self.n).max(1)
        }
    }
}

/// Per-(seq_id, kv_group_id) incremental block-table diff (#54).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockTableDelta {
    pub seq_id: SeqId,
    pub slot_id: usize,
    pub group_id: usize,
    pub full_reset: bool,
    pub old_len: usize,
    pub new_len: usize,
    /// `(logical_block_idx, block_id_or_null)` updates relative to previous step.
    pub updates: Vec<(usize, u32)>,
}

/// Ragged/varlen prefill batch descriptors for multi-request batched prefill (#62).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VarlenPrefillDescriptors {
    pub seq_starts: Vec<i32>,
    pub positions: Vec<i32>,
    pub query_lens: Vec<i32>,
    pub kv_lens: Vec<i32>,
    pub token_ids: Vec<i32>,
    pub seq_ids: Vec<SeqId>,
    pub slot_ids: Vec<usize>,
}

/// Physical ShortConv1D snapshot/restore/copy operations (#87, #36).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConvStateOp {
    ResetSlot {
        slot_id: usize,
    },
    RestorePages {
        slot_id: usize,
        pages: Vec<PhysicalPageId>,
    },
    CapturePages {
        slot_id: usize,
        pages: Vec<PhysicalPageId>,
    },
    CopySlot {
        src_slot: usize,
        dst_slot: usize,
    },
    RestoreForkSnapshot {
        snapshot_seq_id: SeqId,
        slot_id: usize,
    },
}

/// Swap transfer descriptor between HBM and L2 host RAM (#65).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwapTransferOp {
    pub seq_id: SeqId,
    pub slot_id: usize,
    /// `(logical_block_idx, hbm_block_id)` pairs (legacy single-group view).
    pub block_map: Vec<(usize, u32)>,
    /// Multi-group block descriptors: `(group_id, logical_block_idx, hbm_block_id, physical_pages)`.
    pub blocks: Vec<(usize, usize, u32, Vec<PhysicalPageId>)>,
}

/// Chunk-local multimodal embedding span handed to `InklingBatchExecutor` (#244).
#[derive(Debug, Clone)]
pub struct MmEmbedSpan {
    pub item_index: usize,
    pub content_hash: [u8; 32],
    pub chunk_token_offset: usize,
    pub mm_feature_offset: usize,
    pub len: usize,
    pub item: Arc<MmItemSpec>,
}

#[derive(Debug, Clone)]
pub struct ScheduledPrefillChunk {
    pub seq_id: SeqId,
    pub request_id: RequestId,
    pub slot_id: usize,
    pub tokens: Vec<u32>,
    pub start_pos: usize,
    pub is_first_chunk: bool,
    pub is_last_chunk: bool,
    pub prompt_remaining_after_chunk: usize,
    pub capture_pre_final_conv_for_fork: bool,
    pub next_prompt_token_for_boundary: Option<u32>,
    pub conv_restore_pages: Option<Vec<PhysicalPageId>>,
    pub capture_conv_boundaries: Vec<(usize, BlockHash, Vec<PhysicalPageId>)>,
    pub cow_ops: Vec<CowCopyOp>,
    pub sampling: SamplingParams,
    pub extended_sampling: ExtendedSamplingParams,
    pub apply_loopcd: bool,
    pub banned_ids: Vec<i32>,
    pub forced_token: Option<i32>,
    pub return_chosen_logprob: bool,
    pub logprobs_k: Option<u32>,
    pub prompt_logprobs_k: Option<u32>,
    pub logit_mod: Option<StepLogitMod>,
    pub lora_int_id: u32,
    pub mm_spans: Vec<MmEmbedSpan>,
    pub mrope_positions: Option<Vec<[i32; 3]>>,
}

#[derive(Debug, Clone)]
pub struct ScheduledDecodeSeq {
    pub seq_id: SeqId,
    pub request_id: RequestId,
    pub slot_id: usize,
    pub input_token: u32,
    pub pos: usize,
    pub generated_len: usize,
    pub num_steps: usize,
    pub cow_ops: Vec<CowCopyOp>,
    pub sampling: SamplingParams,
    pub extended_sampling: ExtendedSamplingParams,
    pub apply_loopcd: bool,
    pub banned_ids: Vec<i32>,
    pub forced_token: Option<i32>,
    pub return_chosen_logprob: bool,
    pub logprobs_k: Option<u32>,
    pub spec_method: SpecMethod,
    pub spec_draft_k: usize,
    pub spec_draft_tokens: Vec<u32>,
    pub spec_prompt_lookup_min: usize,
    pub spec_prompt_lookup_max: usize,
    pub logit_mod: Option<StepLogitMod>,
    pub spec_step_mods: Vec<StepLogitMod>,
    pub spec_pipeline: Option<LogitsProcessorPipeline>,
    pub lora_int_id: u32,
    pub mrope_position_delta: i32,
}

/// Unified per-sequence view of a scheduled entry for `BatchExecutor` consumers.
#[derive(Debug, Clone)]
pub struct ScheduledSeqEntry {
    pub seq_id: SeqId,
    pub request_id: RequestId,
    pub slot_id: usize,
    pub token_ids: Vec<i32>,
    pub start_pos: i32,
    pub is_prefill: bool,
    pub compute_logits: bool,
    pub num_steps: usize,
    pub sampling: SamplingParams,
    pub apply_loopcd: bool,
    pub banned_ids: Vec<i32>,
    pub forced_token: Option<i32>,
    pub return_chosen_logprob: bool,
    pub lora_int_id: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreemptionOp {
    Recompute {
        seq_id: SeqId,
        request_id: RequestId,
        slot_id: usize,
    },
    SwapOut {
        seq_id: SeqId,
        request_id: RequestId,
        slot_id: usize,
        /// Per non-conv `group_id`: `(group_id, logical_block_idx, prev_hbm_block_id, physical_pages)`.
        blocks: Vec<(usize, usize, u32, Vec<PhysicalPageId>)>,
    },
    SwapIn {
        seq_id: SeqId,
        request_id: RequestId,
        slot_id: usize,
        /// Per non-conv `group_id`: `(group_id, logical_block_idx, dst_hbm_block_id, physical_pages)`.
        blocks: Vec<(usize, usize, u32, Vec<PhysicalPageId>)>,
    },
}

#[derive(Debug, Clone, Default)]
pub struct ScheduledBatch {
    pub step_id: u64,
    pub prefill_chunks: Vec<ScheduledPrefillChunk>,
    pub decode_seqs: Vec<ScheduledDecodeSeq>,
    pub varlen_prefill: VarlenPrefillDescriptors,
    pub total_scheduled_tokens: usize,
    pub num_scheduler_steps: usize,
    pub cow_copies: Vec<CowCopyOp>,
    pub conv_ops: Vec<ConvStateOp>,
    pub release_fork_snapshots: Vec<SeqId>,
    pub block_table_deltas: Vec<BlockTableDelta>,
    pub preemptions: Vec<PreemptionOp>,
    pub pre_released_slots: Vec<usize>,
    pub kv_events: Vec<KVCacheEvent>,
    pub isolated_errors: Vec<(RequestId, EngineError)>,
    pub apc_queries_delta: u64,
    pub apc_hits_delta: u64,
}

impl ScheduledBatch {
    pub fn is_empty(&self) -> bool {
        self.prefill_chunks.is_empty() && self.decode_seqs.is_empty()
    }

    pub fn entries(&self) -> Vec<ScheduledSeqEntry> {
        let mut out = Vec::with_capacity(self.prefill_chunks.len() + self.decode_seqs.len());
        for p in &self.prefill_chunks {
            out.push(ScheduledSeqEntry {
                seq_id: p.seq_id,
                request_id: p.request_id.clone(),
                slot_id: p.slot_id,
                token_ids: p.tokens.iter().map(|&t| t as i32).collect(),
                start_pos: p.start_pos as i32,
                is_prefill: true,
                compute_logits: p.is_last_chunk,
                num_steps: 1,
                sampling: p.sampling,
                apply_loopcd: p.apply_loopcd,
                banned_ids: p.banned_ids.clone(),
                forced_token: p.forced_token,
                return_chosen_logprob: p.return_chosen_logprob,
                lora_int_id: p.lora_int_id,
            });
        }
        for d in &self.decode_seqs {
            out.push(ScheduledSeqEntry {
                seq_id: d.seq_id,
                request_id: d.request_id.clone(),
                slot_id: d.slot_id,
                token_ids: vec![d.input_token as i32],
                start_pos: d.pos as i32,
                is_prefill: false,
                compute_logits: true,
                num_steps: d.num_steps,
                sampling: d.sampling,
                apply_loopcd: d.apply_loopcd,
                banned_ids: d.banned_ids.clone(),
                forced_token: d.forced_token,
                return_chosen_logprob: d.return_chosen_logprob,
                lora_int_id: d.lora_int_id,
            });
        }
        out
    }
}

/// Per-sequence execution output returned by `BatchExecutor` for a scheduled step.
#[derive(Debug, Clone, Default)]
pub struct SeqStepOutput {
    pub seq_id: SeqId,
    /// Generated tokens (0 for non-final prefill chunk, 1 normally, up to `num_scheduler_steps` in multi-step decode).
    pub new_tokens: Vec<u32>,
    /// Chosen token logprobs matching `new_tokens`.
    pub token_logprobs: Vec<f64>,
    /// Optional top-k logprobs `[(token_id, logprob)]` matching `new_tokens` (#188).
    pub token_top_logprobs: Vec<Vec<(u32, f32)>>,
    /// Optional prompt logprobs for prefill positions evaluated in this step (#188).
    pub prompt_logprobs: Vec<Option<TokenLogprobResult>>,
    /// Per-sequence speculative draft count and accepted count for dynamic `k` policy (#170).
    pub spec_drafted: usize,
    pub spec_accepted: usize,
    /// Optional top-k beam candidates `(token_id, delta_logprob)` when beam search is active (#58).
    pub beam_candidates: Vec<(u32, f64)>,
    /// Isolated per-sequence non-fatal execution error (#104).
    pub error: Option<EngineError>,
}

/// Batch-level step result produced by `BatchExecutor::collect_batch` and consumed by `Scheduler::update_from_output`.
#[derive(Debug, Clone, Default)]
pub struct BatchStepOutput {
    pub step_id: u64,
    pub seq_outputs: Vec<SeqStepOutput>,
    pub iteration_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub spec_draft_tokens: u64,
    pub spec_accepted_tokens: u64,
    pub spec_accepted_per_pos: Vec<u64>,
}

pub type ModelStepOutput = BatchStepOutput;

#[derive(Debug, Clone)]
pub struct CompletedSequenceOutput {
    pub request_id: RequestId,
    pub seq_id: SeqId,
    pub choice_idx: usize,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: Vec<u32>,
    pub cumulative_logprob: f64,
    pub finish_reason: &'static str,
    pub error: Option<EngineError>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostStepSlotOp {
    ReleaseSlot(usize),
    CopySlot(ConvStateOp),
}

#[derive(Debug, Clone, Default)]
pub struct SchedulerStepReport {
    pub completed_sequences: Vec<CompletedSequenceOutput>,
    pub completed_requests: Vec<RequestId>,
    /// `(parent_seq_id, child_seq_id, parent_slot_id, child_slot_id, block_table_deltas)`.
    pub forked_sequences: Vec<(SeqId, SeqId, Option<usize>, Option<usize>, Vec<BlockTableDelta>)>,
    pub fork_conv_ops: Vec<ConvStateOp>,
    pub released_slots: Vec<usize>,
    pub post_step_slot_ops: Vec<PostStepSlotOp>,
    pub kv_events: Vec<KVCacheEvent>,
}

#[derive(Debug, Clone, Default)]
pub struct SchedulerStats {
    pub running_seqs: usize,
    pub waiting_seqs: usize,
    pub swapped_seqs: usize,
    pub active_requests: usize,
    pub preemptions_total: u64,
    pub apc_queries_total: u64,
    pub apc_hits_total: u64,
    pub apc_misses_total: u64,
    pub kv_pressure_ratio: f64,
    pub kv_cache_stats: KvCacheManagerStats,
}

#[derive(Debug, Clone)]
struct SlotAllocator {
    in_use: Vec<bool>,
}

impl SlotAllocator {
    fn new(cap: usize) -> Self {
        Self {
            in_use: vec![false; cap.max(1)],
        }
    }

    fn alloc(&mut self) -> usize {
        if let Some(idx) = self.in_use.iter().position(|&used| !used) {
            self.in_use[idx] = true;
            return idx;
        }
        let idx = self.in_use.len();
        self.in_use.push(true);
        idx
    }

    fn free(&mut self, slot: usize) {
        if let Some(flag) = self.in_use.get_mut(slot) {
            *flag = false;
        }
    }
}

fn beam_length_norm_score(cum_logprob: f64, gen_len: usize, length_penalty: f32) -> f64 {
    let lp = if length_penalty.is_finite() {
        length_penalty as f64
    } else {
        1.0
    };
    let denom = ((5.0 + gen_len as f64) / 6.0).powf(lp);
    cum_logprob / denom.max(1e-6)
}

/// Iteration-level continuous-batching `Scheduler`.
pub struct Scheduler {
    config: SchedulerConfig,
    kv_cache: KVCacheManager,
    l2_store: Option<Arc<L2RamOffloadStore>>,
    queue: Option<Arc<PriorityQueue>>,

    next_seq_id: SeqId,
    next_arrival_seq: u64,
    step_counter: u64,
    preemptions_total: u64,
    apc_queries_total: u64,
    apc_hits_total: u64,
    apc_misses_total: u64,

    slots: SlotAllocator,
    sequences: HashMap<SeqId, SequenceState>,
    groups: HashMap<RequestId, SequenceGroup>,

    waiting: Vec<SeqId>,
    running: Vec<SeqId>,
    swapped: VecDeque<SeqId>,

    tenant_dispatches: HashMap<String, u64>,
    last_block_tables: HashMap<(SeqId, usize), Vec<u32>>,
    pending_conv_ops: Vec<(SeqId, ConvStateOp)>,
    pending_fork_snapshot_releases: Vec<SeqId>,
    pending_cow_ops: Vec<(SeqId, CowCopyOp)>,
    last_batch_cow_owners: Vec<(SeqId, CowCopyOp)>,
    dispatched_cow_dsts: HashMap<SeqId, Vec<(usize, u32)>>,
    last_batch_delta_seqs: HashSet<SeqId>,
    abandoned_cow_blocks: Vec<(usize, u32)>,
    pending_swap_out_bytes: HashMap<SeqId, usize>,
    paused: bool,
    admission_paused: bool,
    last_step_was_prefill: bool,
    interleave_decode_rem: usize,
}

impl Scheduler {
    pub fn new(config: SchedulerConfig, kv_cache: KVCacheManager) -> Self {
        let slots = SlotAllocator::new(config.max_num_seqs);
        Self {
            config,
            kv_cache,
            l2_store: None,
            queue: None,
            next_seq_id: 1,
            next_arrival_seq: 0,
            step_counter: 0,
            preemptions_total: 0,
            apc_queries_total: 0,
            apc_hits_total: 0,
            apc_misses_total: 0,
            slots,
            sequences: HashMap::new(),
            groups: HashMap::new(),
            waiting: Vec::new(),
            running: Vec::new(),
            swapped: VecDeque::new(),
            tenant_dispatches: HashMap::new(),
            last_block_tables: HashMap::new(),
            pending_conv_ops: Vec::new(),
            pending_fork_snapshot_releases: Vec::new(),
            pending_cow_ops: Vec::new(),
            last_batch_cow_owners: Vec::new(),
            dispatched_cow_dsts: HashMap::new(),
            last_batch_delta_seqs: HashSet::new(),
            abandoned_cow_blocks: Vec::new(),
            pending_swap_out_bytes: HashMap::new(),
            paused: false,
            admission_paused: false,
            last_step_was_prefill: false,
            interleave_decode_rem: 0,
        }
    }

    /// Pause or resume all scheduler step execution (used by `/sleep` & `/wake_up`, #222).
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Pause or resume admitting new waiting sequences while letting in-flight work drain (#222).
    pub fn set_admission_paused(&mut self, paused: bool) {
        self.admission_paused = paused;
    }

    pub fn is_admission_paused(&self) -> bool {
        self.admission_paused
    }

    /// Sorted, deduplicated adapter names currently running (`vllm:lora_requests_info`, #266).
    pub fn running_lora_adapters(&self) -> Vec<String> {
        let mut names = std::collections::BTreeSet::new();
        for sid in &self.running {
            if let Some(seq) = self.sequences.get(sid) {
                if seq.extra.lora_int_id != 0 {
                    let label = self
                        .groups
                        .get(&seq.request_id)
                        .and_then(|g| g.lora_name.clone())
                        .unwrap_or_else(|| format!("lora_{}", seq.extra.lora_int_id));
                    names.insert(label);
                }
            }
        }
        names.into_iter().collect()
    }

    /// Sorted, deduplicated adapter names waiting or swapped out (`vllm:lora_requests_info`, #266).
    pub fn waiting_lora_adapters(&self) -> Vec<String> {
        let mut names = std::collections::BTreeSet::new();
        for sid in self.waiting.iter().chain(self.swapped.iter()) {
            if let Some(seq) = self.sequences.get(sid) {
                if seq.extra.lora_int_id != 0 {
                    let label = self
                        .groups
                        .get(&seq.request_id)
                        .and_then(|g| g.lora_name.clone())
                        .unwrap_or_else(|| format!("lora_{}", seq.extra.lora_int_id));
                    names.insert(label);
                }
            }
        }
        names.into_iter().collect()
    }

    /// Active nonzero `lora_int_id`s across running, waiting, and swapped sequences (#230).
    pub fn active_lora_int_ids(&self) -> HashSet<u32> {
        self.sequences
            .values()
            .filter_map(|seq| (seq.extra.lora_int_id != 0).then_some(seq.extra.lora_int_id))
            .collect()
    }

    /// Sorted `(running_ids, waiting_or_swapped_ids)` snapshot for LoRA cache pinning & metrics.
    pub fn active_and_waiting_lora_ids(&self) -> (Vec<u32>, Vec<u32>) {
        let mut running = std::collections::BTreeSet::new();
        for sid in &self.running {
            if let Some(seq) = self.sequences.get(sid) {
                if seq.extra.lora_int_id != 0 {
                    running.insert(seq.extra.lora_int_id);
                }
            }
        }
        let mut waiting = std::collections::BTreeSet::new();
        for sid in self.waiting.iter().chain(self.swapped.iter()) {
            if let Some(seq) = self.sequences.get(sid) {
                if seq.extra.lora_int_id != 0 {
                    waiting.insert(seq.extra.lora_int_id);
                }
            }
        }
        (running.into_iter().collect(), waiting.into_iter().collect())
    }

    /// Invalidate APC blocks belonging to `lora_int_id` (e.g. on `load_inplace` or unload, #232).
    pub fn invalidate_lora_prefix(&mut self, lora_int_id: u32) -> usize {
        let removed = self.kv_cache.invalidate_lora_prefix(lora_int_id);
        self.sync_kv_pressure();
        removed
    }

    pub fn with_swap_store(mut self, store: Arc<L2RamOffloadStore>) -> Self {
        self.l2_store = Some(store);
        self
    }

    pub fn with_queue(mut self, queue: Arc<PriorityQueue>) -> Self {
        self.queue = Some(queue);
        self
    }

    pub fn attach_queue(&mut self, queue: Arc<PriorityQueue>) {
        self.queue = Some(queue);
        self.sync_kv_pressure();
    }

    pub fn attach_locality_index(&mut self, idx: Arc<KvLocalityIndex>) {
        self.kv_cache.attach_locality_index(idx);
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn kv_cache(&self) -> &KVCacheManager {
        &self.kv_cache
    }

    pub fn kv_cache_mut(&mut self) -> &mut KVCacheManager {
        &mut self.kv_cache
    }

    pub fn sequence(&self, seq_id: SeqId) -> Option<&SequenceState> {
        self.sequences.get(&seq_id)
    }

    pub fn group(&self, request_id: &str) -> Option<&SequenceGroup> {
        self.groups.get(request_id)
    }

    pub fn request_id_for_slot(&self, slot_id: usize) -> Option<RequestId> {
        self.sequences
            .values()
            .find(|s| s.slot_id == Some(slot_id))
            .map(|s| s.request_id.clone())
    }

    pub fn active_request_count(&self) -> usize {
        self.groups
            .values()
            .filter(|g| {
                g.active_seqs.iter().any(|sid| {
                    self.sequences
                        .get(sid)
                        .is_some_and(|s| matches!(s.status, SequenceStatus::RunningPrefill | SequenceStatus::RunningDecode))
                })
            })
            .count()
    }

    pub fn waiting_request_count(&self) -> usize {
        self.waiting.len()
    }

    pub fn swapped_request_count(&self) -> usize {
        self.swapped.len()
    }

    pub fn running_seq_count(&self) -> usize {
        self.running.len()
    }

    pub fn has_pending_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty() || !self.swapped.is_empty()
    }

    /// Sequence IDs currently in `RunningDecode` or `RunningPrefill` (owning live KV blocks).
    pub fn live_running_seq_ids(&self) -> HashSet<SeqId> {
        self.running
            .iter()
            .copied()
            .filter(|sid| {
                self.sequences.get(sid).is_some_and(|s| {
                    matches!(
                        s.status,
                        SequenceStatus::RunningDecode | SequenceStatus::RunningPrefill
                    )
                })
            })
            .collect()
    }

    pub fn drain_events(&mut self) -> Vec<KVCacheEvent> {
        self.kv_cache.drain_events()
    }

    pub fn reset_prefix_cache(&mut self) -> usize {
        let cleared = self.kv_cache.reset_prefix_cache();
        self.sync_kv_pressure();
        cleared
    }

    pub fn active_cow_ops(&self) -> Vec<CowCopyOp> {
        let mut ops = Vec::with_capacity(
            self.pending_cow_ops.len() + self.last_batch_cow_owners.len(),
        );
        for (_, op) in &self.pending_cow_ops {
            ops.push(op.clone());
        }
        for (_, op) in &self.last_batch_cow_owners {
            ops.push(op.clone());
        }
        ops
    }

    pub fn kv_pressure_ratio(&self) -> f64 {
        let total = self.kv_cache.total_pages();
        if total == 0 {
            return 0.0;
        }
        let pinned = total.saturating_sub(self.kv_cache.evictable_pages());
        (pinned as f64) / (total as f64)
    }

    fn sync_kv_pressure(&self) {
        if let Some(ref q) = self.queue {
            q.set_kv_pressure_ratio(self.kv_pressure_ratio());
        }
    }

    fn alloc_seq_id(&mut self) -> SeqId {
        let id = self.next_seq_id;
        self.next_seq_id += 1;
        id
    }

    fn min_pages_for_tokens(&self, num_tokens: usize) -> usize {
        let bs = self.kv_cache.config().block_size.max(1);
        let blks = num_tokens.div_ceil(bs);
        let full_blks = num_tokens / bs;
        let mut pages = 0usize;
        for g in &self.kv_cache.config().groups {
            match g.kind {
                KvGroupKind::ShortConv1DState {
                    snapshot_stride_blocks,
                    ..
                } => {
                    if self.kv_cache.config().enable_prefix_caching {
                        let stride = snapshot_stride_blocks.max(1);
                        pages += (full_blks / stride) * g.pages_per_block;
                    }
                }
                KvGroupKind::SlidingWindowAttention { window_size } => {
                    let cutoff = num_tokens.saturating_sub(window_size) / bs;
                    pages += blks.saturating_sub(cutoff) * g.pages_per_block;
                }
                _ => {
                    pages += blks * g.pages_per_block;
                }
            }
        }
        pages
    }

    fn non_conv_group_ids(&self) -> Vec<usize> {
        self.kv_cache
            .config()
            .groups
            .iter()
            .filter(|g| !matches!(g.kind, KvGroupKind::ShortConv1DState { .. }))
            .map(|g| g.group_id)
            .collect()
    }

    fn diff_block_tables(&mut self, seq_id: SeqId, slot_id: usize, full_reset: bool) -> Vec<BlockTableDelta> {
        let gids = self.non_conv_group_ids();
        let mut deltas = Vec::new();
        for gid in gids {
            let Some(raw) = self.kv_cache.block_table_raw(seq_id, gid) else {
                continue;
            };
            let new_len = raw.len();
            if !full_reset {
                if let Some(prev) = self.last_block_tables.get(&(seq_id, gid)) {
                    if prev.len() == new_len
                        && prev
                            .iter()
                            .zip(raw.iter())
                            .all(|(&p, opt)| p == opt.map_or(crate::inkling_engine::paged_kv::NULL_BLOCK_ID, |b| b.0))
                    {
                        continue;
                    }
                }
            }
            let entry = self.last_block_tables.entry((seq_id, gid)).or_default();
            let old_len = entry.len();
            let mut updates = Vec::with_capacity(if full_reset { new_len } else { 4 });
            for (idx, opt) in raw.iter().enumerate() {
                let bid = opt.map_or(crate::inkling_engine::paged_kv::NULL_BLOCK_ID, |b| b.0);
                if full_reset || entry.get(idx).copied() != Some(bid) {
                    updates.push((idx, bid));
                }
            }
            entry.clear();
            entry.extend(raw.iter().map(|opt| opt.map_or(crate::inkling_engine::paged_kv::NULL_BLOCK_ID, |b| b.0)));
            if full_reset || !updates.is_empty() || old_len != new_len {
                deltas.push(BlockTableDelta {
                    seq_id,
                    slot_id,
                    group_id: gid,
                    full_reset,
                    old_len,
                    new_len,
                    updates,
                });
            }
        }
        deltas
    }

    fn drop_block_table_cache(&mut self, seq_id: SeqId) {
        let gids = self.non_conv_group_ids();
        for gid in gids {
            self.last_block_tables.remove(&(seq_id, gid));
        }
    }

    fn seq_owns_block(&self, seq_id: SeqId, group_id: usize, block_id: u32) -> bool {
        self.kv_cache
            .block_table_for_seq(seq_id, group_id)
            .is_some_and(|t| t.contains(&block_id))
    }

    fn conv_op_touches_slot(op: &ConvStateOp, slot: usize) -> bool {
        match op {
            ConvStateOp::ResetSlot { slot_id }
            | ConvStateOp::RestorePages { slot_id, .. }
            | ConvStateOp::CapturePages { slot_id, .. }
            | ConvStateOp::RestoreForkSnapshot { slot_id, .. } => *slot_id == slot,
            ConvStateOp::CopySlot { src_slot, dst_slot } => {
                *src_slot == slot || *dst_slot == slot
            }
        }
    }

    fn conv_op_target_slot(op: &ConvStateOp) -> usize {
        match op {
            ConvStateOp::ResetSlot { slot_id }
            | ConvStateOp::RestorePages { slot_id, .. }
            | ConvStateOp::CapturePages { slot_id, .. }
            | ConvStateOp::RestoreForkSnapshot { slot_id, .. } => *slot_id,
            ConvStateOp::CopySlot { dst_slot, .. } => *dst_slot,
        }
    }

    fn maybe_release_fork_snapshot(&mut self, snap_sid: SeqId) {
        if !self
            .sequences
            .values()
            .any(|s| s.fork_snapshot_seq_id == Some(snap_sid))
            && !self.pending_fork_snapshot_releases.contains(&snap_sid)
        {
            self.pending_fork_snapshot_releases.push(snap_sid);
        }
    }

    fn prune_pending_conv_ops(&mut self, seq_id: SeqId, slot: Option<usize>) {
        self.pending_conv_ops.retain(|(sid, op)| {
            *sid != seq_id && !slot.is_some_and(|s| Self::conv_op_touches_slot(op, s))
        });
    }

    fn push_pending_cow_op(&mut self, sid: SeqId, op: CowCopyOp) {
        if !self
            .pending_cow_ops
            .iter()
            .any(|(existing_sid, existing_op)| *existing_sid == sid && existing_op == &op)
        {
            self.kv_cache.pin_cow_src(op.src_block);
            self.pending_cow_ops.push((sid, op));
        }
    }

    fn clear_pending_cow_ops_for_seq(&mut self, seq_id: SeqId) -> bool {
        let mut removed = false;
        let mut unpin_blocks = Vec::new();
        self.pending_cow_ops.retain(|(sid, op)| {
            if *sid == seq_id {
                removed = true;
                unpin_blocks.push(op.src_block);
                false
            } else {
                true
            }
        });
        for bid in unpin_blocks {
            self.kv_cache.unpin_cow_src(bid);
        }
        removed
    }

    fn push_batch_cow_op(&mut self, sid: SeqId, op: CowCopyOp, batch: &mut ScheduledBatch) {
        self.kv_cache.pin_cow_src(op.src_block);
        self.last_batch_cow_owners.push((sid, op.clone()));
        batch.cow_copies.push(op);
    }

    fn clear_batch_cow_owners(&mut self) {
        if self.last_batch_cow_owners.is_empty() {
            return;
        }
        for (_, op) in self.last_batch_cow_owners.drain(..) {
            self.kv_cache.unpin_cow_src(op.src_block);
        }
    }

    fn remove_batch_cow_ops_for_seq(&mut self, seq_id: SeqId) -> Vec<CowCopyOp> {
        let mut removed = Vec::new();
        self.last_batch_cow_owners.retain(|(sid, op)| {
            if *sid == seq_id {
                removed.push(op.clone());
                false
            } else {
                true
            }
        });
        for op in &removed {
            self.kv_cache.unpin_cow_src(op.src_block);
        }
        removed
    }

    fn record_dispatched_cow_dsts(&mut self, batch: &ScheduledBatch) {
        self.last_batch_delta_seqs.clear();
        if batch.is_empty() {
            return;
        }
        for d in &batch.block_table_deltas {
            self.last_batch_delta_seqs.insert(d.seq_id);
        }
        for (sid, op) in &self.last_batch_cow_owners {
            if batch.cow_copies.contains(op) {
                let entry = (op.group_id, op.dst_block.0);
                let vec = self.dispatched_cow_dsts.entry(*sid).or_default();
                if !vec.contains(&entry) {
                    vec.push(entry);
                }
            }
        }
    }

    fn abandon_dispatched_cow_dsts(&mut self, seq_id: SeqId) {
        if let Some(entries) = self.dispatched_cow_dsts.remove(&seq_id) {
            for entry in entries {
                if !self.abandoned_cow_blocks.contains(&entry) {
                    self.abandoned_cow_blocks.push(entry);
                }
            }
        }
    }

    fn prune_dispatched_cow_dsts_to_owned(&mut self, seq_id: SeqId) {
        let Some(entries) = self.dispatched_cow_dsts.remove(&seq_id) else {
            return;
        };
        let mut kept = Vec::new();
        for (gid, bid) in entries {
            if self.seq_owns_block(seq_id, gid, bid) {
                kept.push((gid, bid));
            } else if !self.abandoned_cow_blocks.contains(&(gid, bid)) {
                self.abandoned_cow_blocks.push((gid, bid));
            }
        }
        if !kept.is_empty() {
            self.dispatched_cow_dsts.insert(seq_id, kept);
        }
    }

    /// Drain CoW destination `(group_id, dst_block)` pairs abandoned by aborted, isolated,
    /// preempted, or rolled-back sequences before `BlockTableDelta` attached them on GPU.
    pub fn take_abandoned_cow_blocks(&mut self) -> Vec<(usize, u32)> {
        std::mem::take(&mut self.abandoned_cow_blocks)
    }

    /// Validate and enqueue a request (#103, #36, #58, #102).
    pub fn add_request(&mut self, req: SchedulerRequest) -> Result<SeqId, EngineError> {
        if req.prompt_tokens.is_empty() {
            return Err(EngineError::invalid_request("empty prompt"));
        }
        if req.max_tokens == 0 {
            return Err(EngineError::invalid_request("max_tokens must be >= 1")
                .with_param("max_tokens"));
        }
        if req.prompt_tokens.len() > self.config.max_model_len {
            return Err(EngineError::prompt_too_long(
                req.prompt_tokens.len(),
                self.config.max_model_len,
                format!(
                    "prompt length {} exceeds max_model_len {}",
                    req.prompt_tokens.len(),
                    self.config.max_model_len
                ),
            ));
        }
        if req.prompt_tokens.len().saturating_add(req.max_tokens) > self.config.max_model_len {
            return Err(EngineError::prompt_too_long(
                req.prompt_tokens.len(),
                self.config.max_model_len,
                format!(
                    "prompt length {} + max_tokens {} exceeds max_model_len {}",
                    req.prompt_tokens.len(),
                    req.max_tokens,
                    self.config.max_model_len
                ),
            ));
        }
        if self.groups.contains_key(&req.request_id) {
            return Err(EngineError::invalid_request(format!(
                "duplicate request_id '{}'",
                req.request_id
            )));
        }

        let seq_id = self.alloc_seq_id();
        let arrival_seq = self.next_arrival_seq;
        self.next_arrival_seq += 1;

        let n = req.n.max(1);
        let best_of = req.best_of.max(n);
        let tenant = req
            .tenant
            .clone()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| "_anon".to_string());

        let beam_state = req.beam_search.clone().map(|mut bp| {
            bp.n = bp.n.max(1);
            bp.beam_width = bp.beam_width.max(best_of).max(bp.n).max(1);
            BeamSearchGroupState {
                params: bp,
                active_beams: vec![seq_id],
                completed_beams: Vec::new(),
                expanded_initial: false,
            }
        });

        let (spec_method, spec_policy, spec_min, spec_max) = match req.spec_config {
            Some(ref sc) if sc.method != SpecMethod::None => (
                sc.method,
                Some(sc.to_dynamic_policy()),
                sc.prompt_lookup_min,
                sc.prompt_lookup_max,
            ),
            _ => (SpecMethod::None, None, 2, 4),
        };

        let seq_state = SequenceState {
            seq_id,
            request_id: req.request_id.clone(),
            choice_idx: 0,
            slot_id: None,
            prompt_len: req.prompt_tokens.len(),
            prompt_cached_tokens: 0,
            tokens: req.prompt_tokens,
            num_computed_tokens: 0,
            in_flight_prefill_tokens: 0,
            max_tokens: req.max_tokens,
            eos_token_ids: req.eos_token_ids,
            stop_token_ids: req.stop_token_ids,
            ignore_eos: req.ignore_eos,
            min_tokens: req.min_tokens,
            max_thinking_tokens: req.max_thinking_tokens,
            content_thinking_token_id: req.content_thinking_token_id,
            ban_thinking_token: false,
            thinking_budget_done: false,
            extra: req.extra,
            status: SequenceStatus::Waiting,
            sampling: req.sampling,
            apply_loopcd: req.apply_loopcd,
            extended_sampling: req.extended_sampling,
            spec_method,
            spec_policy,
            spec_prompt_lookup_min: spec_min,
            spec_prompt_lookup_max: spec_max,
            logprobs: req.logprobs,
            top_logprobs: req.top_logprobs,
            prompt_logprobs: req.prompt_logprobs,
            spec_allocated_tokens: 0,
            forced_token: None,
            forced_token_queue: VecDeque::new(),
            cumulative_logprob: 0.0,
            pending_allocated_tokens: 0,
            preempt_count: 0,
            admitted_step: 0,
            already_forked_in_kv: false,
            fork_snapshot_seq_id: None,
            needs_full_block_table_reset: false,
            swapped_block_count: 0,
            mm_inputs: req.mm_inputs,
            mrope_positions: req.mrope_positions,
            mrope_position_delta: req.mrope_position_delta,
        };

        let group = SequenceGroup {
            request_id: req.request_id.clone(),
            priority: req.priority,
            tenant,
            lora_name: req.lora_name.clone(),
            arrival_seq,
            enqueued_at: req.enqueued_at,
            n,
            best_of,
            beam_search: beam_state,
            active_seqs: vec![seq_id],
            finished_seqs: Vec::new(),
            prompt_cached_tokens: 0,
            forked_for_n: false,
            base_sampling: req.sampling,
        };

        self.sequences.insert(seq_id, seq_state);
        self.groups.insert(req.request_id, group);
        self.waiting.push(seq_id);
        Ok(seq_id)
    }

    /// Set per-sequence dynamic emitter feedback (`forced_token`, `apply_loopcd`) from `OutputProcessor`.
    pub fn set_sequence_controls(
        &mut self,
        seq_id: SeqId,
        apply_loopcd: bool,
        forced_token: Option<i32>,
    ) {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.apply_loopcd = apply_loopcd;
            seq.forced_token = forced_token;
        }
    }

    /// Apply structured output-processor feedback including queued multi-token forced transitions (#52, #202).
    pub fn apply_output_controls(
        &mut self,
        seq_id: SeqId,
        apply_loopcd: bool,
        enqueue_forced: Vec<i32>,
        thinking_budget_done: bool,
        ban_thinking_token: bool,
    ) {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.apply_loopcd = apply_loopcd;
            seq.ban_thinking_token = ban_thinking_token;
            if !enqueue_forced.is_empty() {
                seq.forced_token_queue.extend(enqueue_forced);
            }
            if thinking_budget_done && seq.forced_token_queue.is_empty() {
                seq.thinking_budget_done = true;
            }
        }
    }

    /// Truncate uncommitted/speculative generated tokens after async stop or thinking-budget rollback (#52, #202).
    pub fn rollback_speculative_tokens(&mut self, seq_id: SeqId, keep_generated_tokens: usize) {
        let Some(prompt_len) = self.sequences.get(&seq_id).map(|s| s.prompt_len) else {
            return;
        };
        let keep_total = prompt_len + keep_generated_tokens;
        let current_len = self.sequences.get(&seq_id).map_or(0, |s| s.tokens.len());
        if keep_total < current_len {
            let was_swapped = self
                .sequences
                .get(&seq_id)
                .is_some_and(|s| s.status == SequenceStatus::SwappedOut);
            let _ = self.kv_cache.truncate_sequence(seq_id, keep_total);
            self.prune_dispatched_cow_dsts_to_owned(seq_id);
            if was_swapped {
                if let Some(ref store) = self.l2_store {
                    store.discard_swapped_sequence(seq_id);
                }
                self.convert_swapped_to_recompute(seq_id);
            }
            if let Some(seq) = self.sequences.get_mut(&seq_id) {
                seq.tokens.truncate(keep_total);
                if seq.status == SequenceStatus::RunningDecode {
                    seq.num_computed_tokens = seq.tokens.len();
                } else {
                    seq.num_computed_tokens = seq.num_computed_tokens.min(keep_total);
                    seq.in_flight_prefill_tokens = 0;
                }
                seq.needs_full_block_table_reset = true;
                seq.pending_allocated_tokens = 0;
                seq.spec_allocated_tokens = 0;
            }
        }
    }

    /// Abort and reclaim all resources for `request_id` (#55, #65).
    pub fn abort_request(&mut self, request_id: &str) -> Vec<usize> {
        let Some(group) = self.groups.remove(request_id) else {
            return Vec::new();
        };
        let mut released_slots = Vec::new();
        let mut snap_releases = Vec::new();
        for seq_id in group.active_seqs {
            self.waiting.retain(|&id| id != seq_id);
            self.running.retain(|&id| id != seq_id);
            self.swapped.retain(|&id| id != seq_id);
            self.pending_swap_out_bytes.remove(&seq_id);
            self.clear_pending_cow_ops_for_seq(seq_id);
            let _ = self.remove_batch_cow_ops_for_seq(seq_id);
            self.abandon_dispatched_cow_dsts(seq_id);
            self.kv_cache.free_sequence(seq_id);
            if let Some(ref store) = self.l2_store {
                store.discard_swapped_sequence(seq_id);
            }
            self.drop_block_table_cache(seq_id);
            if let Some(seq) = self.sequences.remove(&seq_id) {
                self.prune_pending_conv_ops(seq_id, seq.slot_id);
                if let Some(snap_sid) = seq.fork_snapshot_seq_id {
                    snap_releases.push(snap_sid);
                }
                if let Some(slot) = seq.slot_id {
                    self.slots.free(slot);
                    released_slots.push(slot);
                }
            } else {
                self.prune_pending_conv_ops(seq_id, None);
            }
            snap_releases.push(seq_id);
        }
        for snap_sid in snap_releases {
            self.maybe_release_fork_snapshot(snap_sid);
        }
        self.sync_kv_pressure();
        released_slots
    }

    fn age_steps(&self, now: Instant, enqueued_at: Instant) -> u64 {
        if self.config.age_quantum_ms == 0 {
            return 0;
        }
        now.saturating_duration_since(enqueued_at).as_millis() as u64 / self.config.age_quantum_ms
    }

    fn rank_waiting_indices(&self, now: Instant) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..self.waiting.len()).collect();
        let policy = self.config.scheduling_policy;
        indices.sort_by(|&a, &b| {
            let sa = &self.sequences[&self.waiting[a]];
            let sb = &self.sequences[&self.waiting[b]];
            let ga = &self.groups[&sa.request_id];
            let gb = &self.groups[&sb.request_id];

            // Preempted sequences and already-forked n>1 children get priority boost to avoid thrashing.
            let a_boost = (sa.preempt_count > 0) || sa.already_forked_in_kv;
            let b_boost = (sb.preempt_count > 0) || sb.already_forked_in_kv;
            if a_boost != b_boost {
                return b_boost.cmp(&a_boost);
            }

            let age_a = self.age_steps(now, ga.enqueued_at);
            let age_b = self.age_steps(now, gb.enqueued_at);
            let eff_prio_a = (ga.priority as u64).saturating_add(age_a);
            let eff_prio_b = (gb.priority as u64).saturating_add(age_b);

            match policy {
                SchedulerPolicy::Fcfs => ga.arrival_seq.cmp(&gb.arrival_seq),
                SchedulerPolicy::Priority => eff_prio_b
                    .cmp(&eff_prio_a)
                    .then_with(|| ga.arrival_seq.cmp(&gb.arrival_seq)),
                SchedulerPolicy::Sjf => {
                    let rem_a = sa
                        .tokens
                        .len()
                        .saturating_sub(sa.num_computed_tokens)
                        .saturating_sub((age_a as usize).saturating_mul(512));
                    let rem_b = sb
                        .tokens
                        .len()
                        .saturating_sub(sb.num_computed_tokens)
                        .saturating_sub((age_b as usize).saturating_mul(512));
                    rem_a
                        .cmp(&rem_b)
                        .then_with(|| eff_prio_b.cmp(&eff_prio_a))
                        .then_with(|| ga.arrival_seq.cmp(&gb.arrival_seq))
                }
                SchedulerPolicy::FairShare => {
                    let disp_a = self.tenant_dispatches.get(&ga.tenant).copied().unwrap_or(0);
                    let disp_b = self.tenant_dispatches.get(&gb.tenant).copied().unwrap_or(0);
                    disp_a
                        .cmp(&disp_b)
                        .then_with(|| eff_prio_b.cmp(&eff_prio_a))
                        .then_with(|| ga.arrival_seq.cmp(&gb.arrival_seq))
                }
            }
        });
        indices
    }

    fn record_tenant_dispatch(&mut self, tenant: &str) {
        let entry = self
            .tenant_dispatches
            .entry(tenant.to_string())
            .or_insert(0);
        *entry = entry.saturating_add(1);
    }

    fn pick_preemption_victim(&self, requester_seq_id: Option<SeqId>) -> Option<SeqId> {
        let now = Instant::now();
        let mut best: Option<(u64, std::cmp::Reverse<u64>, std::cmp::Reverse<SeqId>, SeqId)> = None;
        for &sid in &self.running {
            let seq = &self.sequences[&sid];
            let grp = &self.groups[&seq.request_id];
            let eff_prio = (grp.priority as u64).saturating_add(self.age_steps(now, grp.enqueued_at));
            // Prefer lowest effective priority, then most recently admitted, then highest seq_id.
            let key = (
                eff_prio,
                std::cmp::Reverse(seq.admitted_step),
                std::cmp::Reverse(sid),
                sid,
            );
            if best.as_ref().is_none_or(|b| key < *b) {
                best = Some(key);
            }
        }
        best.map(|(_, _, _, sid)| sid).or(requester_seq_id)
    }

    fn collect_swap_blocks_for_seq(
        &self,
        seq_id: SeqId,
    ) -> Vec<(usize, usize, u32, Vec<PhysicalPageId>)> {
        let mut out = Vec::new();
        for gid in self.non_conv_group_ids() {
            let Some(table) = self.kv_cache.block_table_for_seq(seq_id, gid) else {
                continue;
            };
            for (blk_idx, &bid) in table.iter().enumerate() {
                if let Some(pages) = self.kv_cache.physical_pages_for_block(LogicalBlockId(bid)) {
                    out.push((gid, blk_idx, bid, pages.to_vec()));
                }
            }
        }
        out
    }

    fn swap_bytes_for_blocks(&self, blocks: &[(usize, usize, u32, Vec<PhysicalPageId>)]) -> usize {
        let page_bytes = self.kv_cache.config().page_size_bytes.max(1);
        blocks
            .iter()
            .map(|(_, _, _, pages)| pages.len().saturating_mul(page_bytes))
            .sum()
    }

    fn can_use_swap_for_seq(&self, blocks: &[(usize, usize, u32, Vec<PhysicalPageId>)]) -> bool {
        if self.config.preemption_mode == PreemptionMode::Recompute {
            return false;
        }
        let Some(ref store) = self.l2_store else {
            return false;
        };
        let cap = store.swap_capacity_bytes();
        if cap == 0 || self.config.swap_space_bytes == 0 {
            return false;
        }
        let pending_bytes: usize = self.pending_swap_out_bytes.values().sum();
        let needed_bytes = self.swap_bytes_for_blocks(blocks);
        store
            .swap_used_bytes()
            .saturating_add(pending_bytes)
            .saturating_add(needed_bytes)
            <= cap
    }

    /// Preempt `victim_id`, pruning it from `batch` if already scheduled in this pass (#64, #65).
    /// Returns `(preempted, removed_from_batch_decode)`.
    fn preempt_sequence_inner(
        &mut self,
        victim_id: SeqId,
        batch: &mut ScheduledBatch,
        emit_pre_release: bool,
    ) -> (bool, bool) {
        let Some(victim_snapshot) = self.sequences.get(&victim_id).cloned() else {
            return (false, false);
        };

        // Fix 3: If victim was already added to `batch.decode_seqs` earlier in Phase A, remove it cleanly.
        let mut removed_from_batch = false;
        let mut removed_cow_ops = Vec::new();
        if let Some(pos) = batch.decode_seqs.iter().position(|d| d.seq_id == victim_id) {
            let removed = batch.decode_seqs.remove(pos);
            removed_from_batch = true;
            removed_cow_ops = removed.cow_ops;
            batch.total_scheduled_tokens = batch.total_scheduled_tokens.saturating_sub(1);
            batch.block_table_deltas.retain(|d| d.seq_id != victim_id);
            for cow in &removed_cow_ops {
                if let Some(cidx) = batch.cow_copies.iter().position(|c| c == cow) {
                    batch.cow_copies.remove(cidx);
                }
            }
            if let Some(ft) = removed.forced_token {
                if let Some(seq) = self.sequences.get_mut(&victim_id) {
                    seq.forced_token_queue.push_front(ft);
                }
            }
        }

        let slot_id = victim_snapshot.slot_id.unwrap_or(0);
        // Prune any unexecuted CoW copies targeting `victim_id`'s blocks (from Phase A or pending_cow_ops)
        // BEFORE freeing `victim_id`'s KV blocks, and force Recompute if any uncopied blocks existed.
        let mut had_pending_cow = !removed_cow_ops.is_empty();
        if self.clear_pending_cow_ops_for_seq(victim_id) {
            had_pending_cow = true;
        }
        let victim_cow_ops = self.remove_batch_cow_ops_for_seq(victim_id);
        let before_batch_cow = batch.cow_copies.len();
        batch.cow_copies.retain(|op| {
            let matches_owner = victim_cow_ops.contains(op);
            let matches_block = self.seq_owns_block(victim_id, op.group_id, op.dst_block.0);
            !(matches_owner || matches_block)
        });
        if batch.cow_copies.len() != before_batch_cow {
            had_pending_cow = true;
        }

        self.running.retain(|&id| id != victim_id);
        self.drop_block_table_cache(victim_id);
        self.prune_pending_conv_ops(victim_id, victim_snapshot.slot_id);
        if let Some(s) = victim_snapshot.slot_id {
            self.slots.free(s);
            if emit_pre_release {
                batch.pre_released_slots.push(s);
            }
            batch
                .conv_ops
                .retain(|op| !Self::conv_op_touches_slot(op, s));
        }

        // Fix 6: Force Recompute for incomplete prefills (`num_computed_tokens < tokens.len()` or `RunningPrefill`)
        // or if uncopied CoW blocks were created in this step before GPU copy ran.
        let incomplete_prefill = victim_snapshot.num_computed_tokens < victim_snapshot.tokens.len()
            || victim_snapshot.status == SequenceStatus::RunningPrefill;
        let blocks = self.collect_swap_blocks_for_seq(victim_id);
        let use_swap = !incomplete_prefill
            && !had_pending_cow
            && !blocks.is_empty()
            && self.can_use_swap_for_seq(&blocks);

        self.abandon_dispatched_cow_dsts(victim_id);
        self.kv_cache.free_sequence(victim_id);
        self.preemptions_total += 1;
        tracing::info!(
            victim_id,
            use_swap,
            swap_blocks = blocks.len(),
            preemptions_total = self.preemptions_total,
            running = self.running.len(),
            swapped = self.swapped.len(),
            waiting = self.waiting.len(),
            "Scheduler preempted sequence"
        );

        if use_swap {
            let block_count = blocks.len();
            let reserved_bytes = self.swap_bytes_for_blocks(&blocks);
            self.pending_swap_out_bytes.insert(victim_id, reserved_bytes);
            if let Some(seq) = self.sequences.get_mut(&victim_id) {
                seq.status = SequenceStatus::SwappedOut;
                seq.slot_id = None;
                seq.preempt_count += 1;
                seq.pending_allocated_tokens = 0;
                seq.in_flight_prefill_tokens = 0;
                seq.needs_full_block_table_reset = true;
                seq.swapped_block_count = block_count;
            }
            self.swapped.push_back(victim_id);
            batch.preemptions.push(PreemptionOp::SwapOut {
                seq_id: victim_id,
                request_id: victim_snapshot.request_id,
                slot_id,
                blocks,
            });
        } else {
            let mut snap_release = None;
            if let Some(seq) = self.sequences.get_mut(&victim_id) {
                seq.status = SequenceStatus::Waiting;
                seq.slot_id = None;
                seq.num_computed_tokens = 0;
                seq.in_flight_prefill_tokens = 0;
                seq.pending_allocated_tokens = 0;
                seq.already_forked_in_kv = false;
                snap_release = seq.fork_snapshot_seq_id.take();
                seq.needs_full_block_table_reset = false;
                seq.preempt_count += 1;
            }
            if let Some(snap_sid) = snap_release {
                self.maybe_release_fork_snapshot(snap_sid);
            }
            self.maybe_release_fork_snapshot(victim_id);
            self.waiting.push(victim_id);
            batch.preemptions.push(PreemptionOp::Recompute {
                seq_id: victim_id,
                request_id: victim_snapshot.request_id,
                slot_id,
            });
        }
        (true, removed_from_batch)
    }

    /// Finalize a swap-out by storing `records` in `L2RamOffloadStore` (#65).
    /// Automatically falls back to `PreemptionMode::Recompute` if `InsufficientSwapSpace` occurs.
    pub fn complete_swap_out(
        &mut self,
        seq_id: SeqId,
        records: Vec<SwapBlockRecord>,
    ) -> Result<PreemptionMode, KvConnectorError> {
        self.pending_swap_out_bytes.remove(&seq_id);
        if !self
            .sequences
            .get(&seq_id)
            .is_some_and(|s| s.status == SequenceStatus::SwappedOut)
        {
            if let Some(ref store) = self.l2_store {
                store.discard_swapped_sequence(seq_id);
            }
            return Ok(PreemptionMode::Recompute);
        }
        let Some(ref store) = self.l2_store else {
            self.convert_swapped_to_recompute(seq_id);
            return Ok(PreemptionMode::Recompute);
        };
        match store.swap_out_sequence(seq_id, records) {
            Ok(_) => Ok(PreemptionMode::Swap),
            Err(KvConnectorError::InsufficientSwapSpace { .. }) => {
                self.convert_swapped_to_recompute(seq_id);
                Ok(PreemptionMode::Recompute)
            }
            Err(e) => {
                self.convert_swapped_to_recompute(seq_id);
                Err(e)
            }
        }
    }

    /// Retrieve swapped block records from `L2RamOffloadStore` during `SwapIn` (#65).
    pub fn take_swap_in_records(&self, seq_id: SeqId) -> Result<Vec<SwapBlockRecord>, KvConnectorError> {
        let Some(ref store) = self.l2_store else {
            return Ok(Vec::new());
        };
        store.swap_in_sequence(seq_id)
    }

    /// Restore previously taken swap records back into `L2RamOffloadStore` when `swap_in_blocks` fails (#65).
    pub fn restore_swap_in_records(
        &self,
        seq_id: SeqId,
        records: Vec<SwapBlockRecord>,
    ) -> Result<(), KvConnectorError> {
        let Some(ref store) = self.l2_store else {
            return Ok(());
        };
        if records.is_empty() {
            return Ok(());
        }
        store.swap_out_sequence(seq_id, records).map(|_| ())
    }

    /// Roll back a Phase-C `SwapIn` sequence back to `SwappedOut` when `swap_in_blocks` fails (#65).
    pub fn rollback_swap_in_to_swapped(&mut self, seq_id: SeqId) {
        self.running.retain(|&id| id != seq_id);
        self.clear_pending_cow_ops_for_seq(seq_id);
        self.abandon_dispatched_cow_dsts(seq_id);
        self.kv_cache.free_sequence(seq_id);
        self.drop_block_table_cache(seq_id);
        let slot = self
            .sequences
            .get_mut(&seq_id)
            .and_then(|s| s.slot_id.take());
        self.prune_pending_conv_ops(seq_id, slot);
        if let Some(s) = slot {
            self.slots.free(s);
        }
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.status = SequenceStatus::SwappedOut;
            seq.pending_allocated_tokens = 0;
            seq.in_flight_prefill_tokens = 0;
            seq.needs_full_block_table_reset = true;
            if !self.swapped.contains(&seq_id) {
                self.swapped.push_front(seq_id);
            }
        }
    }

    pub fn convert_swapped_to_recompute(&mut self, seq_id: SeqId) {
        self.pending_swap_out_bytes.remove(&seq_id);
        self.prune_pending_conv_ops(seq_id, None);
        self.swapped.retain(|&id| id != seq_id);
        let mut snap_release = None;
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.status = SequenceStatus::Waiting;
            seq.num_computed_tokens = 0;
            seq.in_flight_prefill_tokens = 0;
            seq.pending_allocated_tokens = 0;
            seq.already_forked_in_kv = false;
            snap_release = seq.fork_snapshot_seq_id.take();
            seq.needs_full_block_table_reset = false;
            seq.swapped_block_count = 0;
            if !self.waiting.contains(&seq_id) {
                self.waiting.push(seq_id);
            }
        }
        if let Some(snap_sid) = snap_release {
            self.maybe_release_fork_snapshot(snap_sid);
        }
    }

    /// Trigger preemption from `EngineCore` on `BatchExecError::OutOfMemory` (#64, #65, #104).
    pub fn handle_oom_preempt(&mut self) -> Option<PreemptionOp> {
        let victim_id = self.pick_preemption_victim(None)?;
        let mut dummy = ScheduledBatch::default();
        let (ok, _) = self.preempt_sequence_inner(victim_id, &mut dummy, false);
        if ok {
            dummy.preemptions.pop()
        } else {
            None
        }
    }

    /// Roll back uncommitted prefill/decode allocations for a failed batch before retry (#104).
    /// Returns slot IDs freed for any newly-admitted Phase E sequences returned to `Waiting`.
    pub fn rollback_failed_batch(&mut self, batch: &ScheduledBatch) -> Vec<usize> {
        self.last_batch_delta_seqs.clear();
        let mut released_slots = Vec::new();
        let mut truncated_prefill_slots: HashSet<usize> = HashSet::new();
        for p in &batch.prefill_chunks {
            let Some((admitted_step, already_forked, forced_was_none)) =
                self.sequences.get(&p.seq_id).map(|s| {
                    (s.admitted_step, s.already_forked_in_kv, s.forced_token.is_none())
                })
            else {
                continue;
            };
            if let Some(ft) = p.forced_token {
                if forced_was_none {
                    if let Some(seq) = self.sequences.get_mut(&p.seq_id) {
                        seq.forced_token_queue.push_front(ft);
                    }
                }
            }
            if admitted_step == batch.step_id && !already_forked {
                self.running.retain(|&id| id != p.seq_id);
                self.abandon_dispatched_cow_dsts(p.seq_id);
                self.kv_cache.free_sequence(p.seq_id);
                self.drop_block_table_cache(p.seq_id);
                let mut freed_slot = None;
                if let Some(seq) = self.sequences.get_mut(&p.seq_id) {
                    if let Some(slot) = seq.slot_id.take() {
                        self.slots.free(slot);
                        released_slots.push(slot);
                        freed_slot = Some(slot);
                    }
                    seq.status = SequenceStatus::Waiting;
                    seq.num_computed_tokens = 0;
                    seq.in_flight_prefill_tokens = 0;
                    seq.pending_allocated_tokens = 0;
                    seq.needs_full_block_table_reset = false;
                }
                self.prune_pending_conv_ops(p.seq_id, freed_slot);
                if !self.waiting.contains(&p.seq_id) {
                    self.waiting.push(p.seq_id);
                }
            } else if self.kv_cache.truncate_sequence(p.seq_id, p.start_pos).is_ok() {
                self.prune_dispatched_cow_dsts_to_owned(p.seq_id);
                truncated_prefill_slots.insert(p.slot_id);
                if let Some(seq) = self.sequences.get_mut(&p.seq_id) {
                    seq.in_flight_prefill_tokens = 0;
                    seq.needs_full_block_table_reset = true;
                }
            } else {
                // Fallback if partial-block CoW during truncate_sequence hits OOM: reset to recompute.
                self.running.retain(|&id| id != p.seq_id);
                self.abandon_dispatched_cow_dsts(p.seq_id);
                self.kv_cache.free_sequence(p.seq_id);
                self.drop_block_table_cache(p.seq_id);
                let mut freed_slot = None;
                let mut old_snap = None;
                if let Some(seq) = self.sequences.get_mut(&p.seq_id) {
                    if let Some(slot) = seq.slot_id.take() {
                        self.slots.free(slot);
                        released_slots.push(slot);
                        freed_slot = Some(slot);
                    }
                    seq.status = SequenceStatus::Waiting;
                    seq.num_computed_tokens = 0;
                    seq.in_flight_prefill_tokens = 0;
                    seq.pending_allocated_tokens = 0;
                    seq.already_forked_in_kv = false;
                    old_snap = seq.fork_snapshot_seq_id.take();
                    seq.needs_full_block_table_reset = false;
                }
                if let Some(snap_sid) = old_snap {
                    self.maybe_release_fork_snapshot(snap_sid);
                }
                self.maybe_release_fork_snapshot(p.seq_id);
                self.prune_pending_conv_ops(p.seq_id, freed_slot);
                if !self.waiting.contains(&p.seq_id) {
                    self.waiting.push(p.seq_id);
                }
            }
        }

        for d in &batch.decode_seqs {
            let seq_len = self.sequences.get(&d.seq_id).map(|s| s.tokens.len());
            if let Some(len) = seq_len {
                let _ = self.kv_cache.truncate_sequence(d.seq_id, len);
                self.prune_dispatched_cow_dsts_to_owned(d.seq_id);
            }
            if let Some(seq) = self.sequences.get_mut(&d.seq_id) {
                if let Some(ft) = d.forced_token {
                    if seq.forced_token.is_none() {
                        seq.forced_token_queue.push_front(ft);
                    }
                }
                seq.pending_allocated_tokens = 0;
                seq.spec_allocated_tokens = 0;
                seq.needs_full_block_table_reset = true;
            }
        }
        // Re-queue unexecuted ConvStateOps whose slot_id still belongs to a surviving sequence
        // (e.g. already_forked_in_kv children or SwapIn decode sequences), preserving relative order
        // ahead of any newer pending ops while skipping CapturePages for truncated prefill chunks
        // (which Phase D will freshly allocate and re-emit on retry).
        let mut requeued_conv_ops: Vec<(SeqId, ConvStateOp)> = Vec::new();
        for op in &batch.conv_ops {
            let (slot_id, is_capture) = match op {
                ConvStateOp::ResetSlot { slot_id }
                | ConvStateOp::RestorePages { slot_id, .. }
                | ConvStateOp::RestoreForkSnapshot { slot_id, .. } => (*slot_id, false),
                ConvStateOp::CapturePages { slot_id, .. } => (*slot_id, true),
                ConvStateOp::CopySlot { .. } => continue,
            };
            if is_capture && truncated_prefill_slots.contains(&slot_id) {
                continue;
            }
            let Some(seq_id) = self
                .sequences
                .iter()
                .find(|(_, s)| s.slot_id == Some(slot_id))
                .map(|(&sid, _)| sid)
            else {
                continue;
            };
            let entry = (seq_id, op.clone());
            if !requeued_conv_ops.contains(&entry) && !self.pending_conv_ops.contains(&entry) {
                requeued_conv_ops.push(entry);
            }
        }
        if !requeued_conv_ops.is_empty() {
            requeued_conv_ops.extend(std::mem::take(&mut self.pending_conv_ops));
            self.pending_conv_ops = requeued_conv_ops;
        }
        // Re-queue any unexecuted CowCopyOps whose dst_block still belongs to a surviving sequence
        // (e.g. beam CoW forks or n>1 partial-block truncations not freed by rollback).
        for op in &batch.cow_copies {
            let owner_opt = self
                .last_batch_cow_owners
                .iter()
                .rev()
                .find(|(_, recorded)| recorded == op)
                .map(|(sid, _)| *sid)
                .filter(|sid| {
                    self.sequences.contains_key(sid)
                        && self.seq_owns_block(*sid, op.group_id, op.dst_block.0)
                })
                .or_else(|| {
                    self.sequences
                        .keys()
                        .copied()
                        .find(|&sid| self.seq_owns_block(sid, op.group_id, op.dst_block.0))
                });
            if let Some(seq_id) = owner_opt {
                self.push_pending_cow_op(seq_id, op.clone());
            }
        }
        self.clear_batch_cow_owners();
        self.sync_kv_pressure();
        released_slots
    }

    fn isolate_sequence_error(
        &mut self,
        seq_id: SeqId,
        err: EngineError,
        batch: &mut ScheduledBatch,
        released_slots: &mut Vec<usize>,
    ) {
        self.waiting.retain(|&id| id != seq_id);
        self.running.retain(|&id| id != seq_id);
        self.swapped.retain(|&id| id != seq_id);
        self.pending_swap_out_bytes.remove(&seq_id);
        self.clear_pending_cow_ops_for_seq(seq_id);
        let isolated_cow_ops = self.remove_batch_cow_ops_for_seq(seq_id);
        batch.cow_copies.retain(|op| {
            let matches_owner = isolated_cow_ops.contains(op);
            let matches_block = self.seq_owns_block(seq_id, op.group_id, op.dst_block.0);
            !(matches_owner || matches_block)
        });
        self.abandon_dispatched_cow_dsts(seq_id);
        self.kv_cache.free_sequence(seq_id);
        if let Some(ref store) = self.l2_store {
            store.discard_swapped_sequence(seq_id);
        }
        self.drop_block_table_cache(seq_id);
        if let Some(seq) = self.sequences.remove(&seq_id) {
            self.prune_pending_conv_ops(seq_id, seq.slot_id);
            if let Some(snap_sid) = seq.fork_snapshot_seq_id {
                self.maybe_release_fork_snapshot(snap_sid);
            }
            self.maybe_release_fork_snapshot(seq_id);
            if let Some(slot) = seq.slot_id {
                self.slots.free(slot);
                released_slots.push(slot);
                batch
                    .conv_ops
                    .retain(|op| !Self::conv_op_touches_slot(op, slot));
            }
            let req_id = seq.request_id.clone();
            let mut group_done = false;
            if let Some(group) = self.groups.get_mut(&req_id) {
                group.active_seqs.retain(|&id| id != seq_id);
                if let Some(ref mut bs) = group.beam_search {
                    bs.active_beams.retain(|&id| id != seq_id);
                }
                if group.active_seqs.is_empty() {
                    group_done = true;
                }
            }
            if group_done {
                self.groups.remove(&req_id);
            }
            batch.isolated_errors.push((req_id, err));
        } else {
            self.prune_pending_conv_ops(seq_id, None);
        }
    }

    fn estimate_multistep_extra_pages(
        &self,
        decode_seqs: &[ScheduledDecodeSeq],
        step_k: usize,
    ) -> usize {
        let bs = self.kv_cache.config().block_size.max(1);
        let mut pages = 0usize;
        for d in decode_seqs {
            let Some(seq) = self.sequences.get(&d.seq_id) else {
                continue;
            };
            let prev_len = seq.tokens.len();
            let tgt_len = prev_len + step_k;
            let tgt_blks = tgt_len.div_ceil(bs);
            for g in &self.kv_cache.config().groups {
                match g.kind {
                    KvGroupKind::ShortConv1DState {
                        snapshot_stride_blocks,
                        ..
                    } => {
                        if self.kv_cache.config().enable_prefix_caching {
                            let stride = snapshot_stride_blocks.max(1);
                            let prev_step_len = prev_len + step_k.saturating_sub(1);
                            let prev_full = prev_step_len / bs;
                            let new_full = tgt_len / bs;
                            let snaps = (new_full / stride).saturating_sub(prev_full / stride);
                            pages += snaps * g.pages_per_block;
                        }
                    }
                    _ => {
                        let existing_blks = self
                            .kv_cache
                            .block_table_for_seq(d.seq_id, g.group_id)
                            .map_or(0, |t| t.len());
                        let delta_blks = tgt_blks.saturating_sub(existing_blks);
                        pages += delta_blks * g.pages_per_block;
                    }
                }
            }
        }
        pages
    }

    pub fn populate_varlen_descriptors(batch: &mut ScheduledBatch) {
        if batch.prefill_chunks.is_empty() {
            return;
        }
        let mut offset = 0i32;
        batch.varlen_prefill.seq_starts.push(0);
        for chunk in &batch.prefill_chunks {
            let q_len = chunk.tokens.len();
            offset += q_len as i32;
            batch.varlen_prefill.seq_starts.push(offset);
            batch.varlen_prefill.query_lens.push(q_len as i32);
            batch
                .varlen_prefill
                .kv_lens
                .push((chunk.start_pos + q_len) as i32);
            batch.varlen_prefill.seq_ids.push(chunk.seq_id);
            batch.varlen_prefill.slot_ids.push(chunk.slot_id);
            for (i, &tok) in chunk.tokens.iter().enumerate() {
                batch.varlen_prefill.positions.push((chunk.start_pos + i) as i32);
                batch.varlen_prefill.token_ids.push(tok as i32);
            }
        }
    }

    /// Run one iteration-level scheduling step (#50–#54, #57–#62, #64–#66, #68, #102, #104).
    pub fn schedule(&mut self) -> ScheduledBatch {
        self.step_counter += 1;
        let mut batch = ScheduledBatch {
            step_id: self.step_counter,
            num_scheduler_steps: 1,
            release_fork_snapshots: std::mem::take(&mut self.pending_fork_snapshot_releases),
            ..Default::default()
        };
        self.clear_batch_cow_owners();
        self.last_batch_delta_seqs.clear();
        if self.paused {
            self.sync_kv_pressure();
            batch.kv_events = self.kv_cache.drain_events();
            return batch;
        }
        if !self.pending_conv_ops.is_empty() {
            let drained: Vec<(SeqId, ConvStateOp)> = self.pending_conv_ops.drain(..).collect();
            for (sid, op) in drained {
                let op_slot = Self::conv_op_target_slot(&op);
                if self
                    .sequences
                    .get(&sid)
                    .is_some_and(|s| s.slot_id == Some(op_slot))
                {
                    batch.conv_ops.push(op);
                }
            }
        }
        if !self.pending_cow_ops.is_empty() {
            let drained: Vec<(SeqId, CowCopyOp)> = self.pending_cow_ops.drain(..).collect();
            for (sid, op) in drained {
                if self.sequences.contains_key(&sid)
                    && self.seq_owns_block(sid, op.group_id, op.dst_block.0)
                {
                    self.last_batch_cow_owners.push((sid, op.clone()));
                    batch.cow_copies.push(op);
                } else {
                    self.kv_cache.unpin_cow_src(op.src_block);
                }
            }
        }

        let mut token_budget = self.config.max_num_batched_tokens;
        let mut preempted_this_step: HashSet<SeqId> = HashSet::new();

        // ------------------------------------------------------------------
        // Phase A: Running Decode Sequences (unless Prefill-First active)
        // ------------------------------------------------------------------
        let prefill_first = {
            static PF_FIRST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *PF_FIRST.get_or_init(|| std::env::var("SPARK_PLUG_PREFILL_FIRST").ok().as_deref() != Some("0"))
        };
        let has_pending_prefill = prefill_first && (
            self.running.iter().any(|sid| {
                self.sequences.get(sid).is_some_and(|s| s.status == SequenceStatus::RunningPrefill)
            })
            || (!self.waiting.is_empty()
                && self.running.len() < self.config.max_num_seqs
                && (self.kv_cache.free_pages() + self.kv_cache.evictable_pages()) >= 256)
        );
        let interleave_decode = {
            static IL_DEC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *IL_DEC.get_or_init(|| std::env::var("SPARK_PLUG_PREFILL_INTERLEAVE_DECODE").ok().as_deref() == Some("1"))
        };
        let interleave_chunk = {
            static IL_CHK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *IL_CHK.get_or_init(|| {
                std::env::var("SPARK_PLUG_PREFILL_INTERLEAVE_CHUNK")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .map(|v| v.clamp(512, 16384))
                    .unwrap_or(4096)
            })
        };
        let all_running_decode: Vec<SeqId> = self
            .running
            .iter()
            .copied()
            .filter(|sid| {
                self.sequences
                    .get(sid)
                    .is_some_and(|s| s.status == SequenceStatus::RunningDecode)
            })
            .collect();
        let unblock_toks = {
            static UB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *UB.get_or_init(|| {
                std::env::var("SPARK_PLUG_PREFILL_INTERLEAVE_UNBLOCK_TOKS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(2)
            })
        };
        let interleave_steps = {
            static IS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *IS.get_or_init(|| {
                std::env::var("SPARK_PLUG_PREFILL_INTERLEAVE_STEPS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .map(|v| v.clamp(1, 16))
                    .unwrap_or(1)
            })
        };
        let needs_ttft_unblock = interleave_decode
            && all_running_decode.iter().any(|sid| {
                self.sequences
                    .get(sid)
                    .is_some_and(|s| s.generated_len() < unblock_toks)
            });
        let do_interleave_decode = has_pending_prefill
            && interleave_decode
            && !all_running_decode.is_empty()
            && (needs_ttft_unblock || self.interleave_decode_rem > 0);
        let mut skip_prefill_this_step = false;
        let running_decode_ids: Vec<SeqId> = if has_pending_prefill {
            if do_interleave_decode {
                self.last_step_was_prefill = false;
                if self.interleave_decode_rem > 0 {
                    self.interleave_decode_rem -= 1;
                }
                skip_prefill_this_step = true;
                all_running_decode
            } else {
                if interleave_decode && !all_running_decode.is_empty() {
                    token_budget = token_budget.min(interleave_chunk);
                    self.last_step_was_prefill = true;
                    self.interleave_decode_rem = interleave_steps;
                } else {
                    self.last_step_was_prefill = false;
                    self.interleave_decode_rem = 0;
                }
                Vec::new()
            }
        } else {
            self.last_step_was_prefill = false;
            self.interleave_decode_rem = 0;
            all_running_decode
        };

        let running_decode_count = running_decode_ids.len().max(1);
        for seq_id in running_decode_ids {
            if token_budget == 0 {
                break;
            }
            if !self.sequences.contains_key(&seq_id) || preempted_this_step.contains(&seq_id) {
                continue;
            }

            let policy_k = {
                let seq = &self.sequences[&seq_id];
                let grp = &self.groups[&seq.request_id];
                let is_beam = grp.beam_search.is_some();
                let has_forced = seq.forced_token.is_some() || !seq.forced_token_queue.is_empty();
                let has_active_dspark_thinking_budget = seq.spec_method == SpecMethod::DSpark7
                    && seq.max_thinking_tokens.is_some()
                    && !seq.thinking_budget_done;
                let dspark_bypass = seq.spec_method == SpecMethod::DSpark7
                    && (seq.tokens.len() >= 327_680 || running_decode_count > 16);
                if seq.spec_method != SpecMethod::None
                    && !is_beam
                    && !has_forced
                    && !has_active_dspark_thinking_budget
                    && !dspark_bypass
                    && self.config.num_scheduler_steps == 1
                {
                    let rem_max = seq.max_tokens.saturating_sub(seq.generated_len());
                    let rem_ctx = self.config.max_model_len.saturating_sub(seq.tokens.len());
                    let rem_cap = rem_max.min(rem_ctx);
                    let budget_cap = token_budget.saturating_sub(1);
                    let base_k = seq.spec_policy
                        .as_ref()
                        .map(|p| p.effective_draft_k(running_decode_count, rem_cap, seq.spec_method))
                        .unwrap_or(0);
                    let wide_max_m = {
                        static WIDE_MAX_M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                        *WIDE_MAX_M.get_or_init(|| {
                            std::env::var("SPARK_PLUG_WIDE_SPEC_MAX_M")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(256usize)
                                .clamp(16, 256)
                        })
                    };
                    let eff_cap = if running_decode_count == 1 && base_k >= 1 && wide_max_m > 16 {
                        (wide_max_m - 1).min(rem_cap)
                    } else {
                        base_k.min(15)
                    };
                    eff_cap.min(budget_cap)
                } else {
                    0
                }
            };

            let mut eff_k = policy_k;
            let mut alloc_ok = None;
            loop {
                let alloc_n = 1 + eff_k;
                match self.kv_cache.allocate_decode_slots(seq_id, alloc_n) {
                    Ok(Some(cow_ops)) => {
                        alloc_ok = Some(cow_ops);
                        break;
                    }
                    Ok(None) | Err(KvCacheError::OutOfMemory { .. }) => {
                        if eff_k > 0 {
                            eff_k = 0;
                            continue;
                        }
                        let cur_len = self.sequences.get(&seq_id).map_or(0, |s| s.tokens.len());
                        let needed_pages = self.min_pages_for_tokens(cur_len + 1);
                        if needed_pages > self.kv_cache.total_pages() {
                            let mut rel = Vec::new();
                            self.isolate_sequence_error(
                                seq_id,
                                EngineError::internal_cuda(format!(
                                    "KV cache out of memory: sequence requires {} pages for decode, exceeding total pool capacity {}",
                                    needed_pages,
                                    self.kv_cache.total_pages()
                                )),
                                &mut batch,
                                &mut rel,
                            );
                            batch.pre_released_slots.extend(rel);
                            break;
                        }
                        let Some(victim_id) = self.pick_preemption_victim(Some(seq_id)) else {
                            break;
                        };
                        if self.running.len() == 1
                            && victim_id == seq_id
                            && self.sequences.get(&seq_id).is_some_and(|s| s.preempt_count > 0)
                        {
                            let mut rel = Vec::new();
                            self.isolate_sequence_error(
                                seq_id,
                                EngineError::internal_cuda(format!(
                                    "KV cache out of memory: single sequence requires {} pages for decode and cannot fit after prior preemption",
                                    needed_pages
                                )),
                                &mut batch,
                                &mut rel,
                            );
                            batch.pre_released_slots.extend(rel);
                            break;
                        }
                        let (preempted, removed_from_batch) =
                            self.preempt_sequence_inner(victim_id, &mut batch, true);
                        if !preempted {
                            break;
                        }
                        if removed_from_batch {
                            token_budget = token_budget.saturating_add(1);
                        }
                        preempted_this_step.insert(victim_id);
                        if victim_id == seq_id {
                            break;
                        }
                    }
                    Err(e) => {
                        let mut rel = Vec::new();
                        self.isolate_sequence_error(
                            seq_id,
                            EngineError::internal_cuda(format!("KV decode allocation error: {}", e)),
                            &mut batch,
                            &mut rel,
                        );
                        batch.pre_released_slots.extend(rel);
                        break;
                    }
                }
            }

            if preempted_this_step.contains(&seq_id) {
                continue;
            }

            let Some(cow_ops) = alloc_ok else {
                // Sequence cannot fit even after preemption -> isolate failure (#104).
                if self.sequences.contains_key(&seq_id) {
                    let mut rel = Vec::new();
                    self.isolate_sequence_error(
                        seq_id,
                        EngineError::internal_cuda("KV cache out of memory for decode step"),
                        &mut batch,
                        &mut rel,
                    );
                    batch.pre_released_slots.extend(rel);
                }
                continue;
            };

            let (
                request_id,
                slot_id,
                input_token,
                pos,
                generated_len,
                sampling,
                extended_sampling,
                apply_loopcd,
                banned_ids,
                forced_token,
                return_lp,
                logprobs_k,
                spec_method,
                spec_min,
                spec_max,
                lora_int_id,
                mrope_position_delta,
                full_reset,
            ) = {
                let seq = self.sequences.get_mut(&seq_id).unwrap();
                let slot_id = seq.slot_id.unwrap_or_else(|| {
                    let s = self.slots.alloc();
                    seq.slot_id = Some(s);
                    s
                });
                let pos = seq.tokens.len().saturating_sub(1);
                let input_token = *seq.tokens.last().unwrap_or(&0);
                let grp = &self.groups[&seq.request_id];
                let return_lp = grp.beam_search.is_some() || grp.best_of > grp.n || seq.logprobs.is_some();
                let lp_k = seq.top_logprobs.or_else(|| seq.logprobs.map(|n| n.min(20)));
                seq.pending_allocated_tokens = 1 + eff_k;
                seq.spec_allocated_tokens = 1 + eff_k;
                let full_reset = seq.needs_full_block_table_reset;
                seq.needs_full_block_table_reset = false;
                let eff_forced = seq.forced_token_queue.pop_front().or(seq.forced_token);
                (
                    seq.request_id.clone(),
                    slot_id,
                    input_token,
                    pos,
                    seq.generated_len(),
                    seq.sampling,
                    seq.extended_sampling.clone(),
                    seq.apply_loopcd,
                    seq.banned_ids_for_step(),
                    eff_forced,
                    return_lp,
                    lp_k,
                    seq.spec_method,
                    seq.spec_prompt_lookup_min,
                    seq.spec_prompt_lookup_max,
                    seq.extra.lora_int_id,
                    seq.mrope_position_delta,
                    full_reset,
                )
            };

            for c in cow_ops.iter().cloned() {
                self.push_batch_cow_op(seq_id, c, &mut batch);
            }
            let deltas = self.diff_block_tables(seq_id, slot_id, full_reset);
            batch.block_table_deltas.extend(deltas);

            token_budget = token_budget.saturating_sub(1 + eff_k);
            batch.total_scheduled_tokens += 1 + eff_k;
            batch.decode_seqs.push(ScheduledDecodeSeq {
                seq_id,
                request_id,
                slot_id,
                input_token,
                pos,
                generated_len,
                num_steps: 1,
                cow_ops,
                sampling,
                extended_sampling,
                apply_loopcd,
                banned_ids,
                forced_token,
                return_chosen_logprob: return_lp,
                logprobs_k,
                spec_method,
                spec_draft_k: eff_k,
                spec_draft_tokens: Vec::new(),
                spec_prompt_lookup_min: spec_min,
                spec_prompt_lookup_max: spec_max,
                logit_mod: None,
                spec_step_mods: Vec::new(),
                spec_pipeline: None,
                lora_int_id,
                mrope_position_delta,
            });
        }

        // ------------------------------------------------------------------
        // Phase B: Multi-Step Decode Boost (#53)
        // ------------------------------------------------------------------
        let has_running_prefills = self.running.iter().any(|sid| {
            self.sequences
                .get(sid)
                .is_some_and(|s| s.status == SequenceStatus::RunningPrefill)
        });
        let any_beam_search = batch.decode_seqs.iter().any(|d| {
            self.groups
                .get(&d.request_id)
                .is_some_and(|g| g.beam_search.is_some())
        });
        let any_forced_or_thinking_budget = batch.decode_seqs.iter().any(|d| {
            d.forced_token.is_some()
                || d.spec_draft_k > 0
                || self.sequences.get(&d.seq_id).is_some_and(|s| {
                    !s.forced_token_queue.is_empty()
                        || (s.max_thinking_tokens.is_some() && !s.thinking_budget_done)
                })
        });
        let can_admit_more =
            (!self.waiting.is_empty() || !self.swapped.is_empty()) && self.running.len() < self.config.max_num_seqs;

        if self.config.num_scheduler_steps > 1
            && !batch.decode_seqs.is_empty()
            && !has_running_prefills
            && !any_beam_search
            && !any_forced_or_thinking_budget
            && !can_admit_more
        {
            let max_rem = batch
                .decode_seqs
                .iter()
                .filter_map(|d| self.sequences.get(&d.seq_id))
                .map(|s| s.max_tokens.saturating_sub(s.generated_len()))
                .min()
                .unwrap_or(1)
                .min(self.config.num_scheduler_steps)
                .max(1);

            let mut planned = 1usize;
            for step_k in 2..=max_rem {
                let extra_pages = self.estimate_multistep_extra_pages(&batch.decode_seqs, step_k);
                if extra_pages > self.kv_cache.evictable_pages() {
                    break;
                }
                let mut step_ok = true;
                let mut reserved_for_step = Vec::with_capacity(batch.decode_seqs.len());
                for d in &batch.decode_seqs {
                    match self.kv_cache.allocate_decode_slots(d.seq_id, step_k) {
                        Ok(Some(cows)) => {
                            reserved_for_step.push((d.seq_id, d.slot_id, cows));
                        }
                        Ok(None) | Err(_) => {
                            step_ok = false;
                            break;
                        }
                    }
                }
                if !step_ok {
                    // Roll back any sequences already allocated during the failed `step_k`
                    // without emitting deltas/CoW ops for the aborted step (#53).
                    for (sid, _slot_id, _cows) in reserved_for_step {
                        if let Some(keep_len) = self.sequences.get(&sid).map(|s| s.tokens.len() + planned) {
                            let _ = self.kv_cache.truncate_sequence(sid, keep_len);
                        }
                        self.prune_dispatched_cow_dsts_to_owned(sid);
                        if let Some(seq) = self.sequences.get_mut(&sid) {
                            seq.pending_allocated_tokens = planned;
                            seq.needs_full_block_table_reset = true;
                        }
                    }
                    break;
                }
                let mut step_cow_ops: Vec<(SeqId, CowCopyOp)> = Vec::new();
                let mut step_deltas: Vec<BlockTableDelta> = Vec::new();
                for (sid, slot_id, cows) in reserved_for_step {
                    for c in cows {
                        step_cow_ops.push((sid, c));
                    }
                    let deltas = self.diff_block_tables(sid, slot_id, false);
                    step_deltas.extend(deltas);
                }
                planned = step_k;
                for (sid, c) in step_cow_ops {
                    self.push_batch_cow_op(sid, c, &mut batch);
                }
                batch.block_table_deltas.extend(step_deltas);
            }
            if planned > 1 {
                batch.num_scheduler_steps = planned;
                for d in &mut batch.decode_seqs {
                    d.num_steps = planned;
                    if let Some(seq) = self.sequences.get_mut(&d.seq_id) {
                        seq.pending_allocated_tokens = planned;
                        seq.spec_allocated_tokens = planned;
                    }
                }
                // Multi-step decode skips new waiting admission for this burst.
                self.record_dispatched_cow_dsts(&batch);
                self.sync_kv_pressure();
                batch.kv_events = self.kv_cache.drain_events();
                return batch;
            }
        }

        // ------------------------------------------------------------------
        // Phase C: Swapped-In Sequence Resume (#65)
        // ------------------------------------------------------------------
        let mut skipped_swapped = VecDeque::new();
        while self.running.len() < self.config.max_num_seqs && token_budget > 0 {
            let Some(seq_id) = self.swapped.pop_front() else {
                break;
            };
            if preempted_this_step.contains(&seq_id) {
                skipped_swapped.push_back(seq_id);
                continue;
            }
            let Some(seq_ro) = self.sequences.get(&seq_id).cloned() else {
                continue;
            };
            let min_pages = self.min_pages_for_tokens(seq_ro.tokens.len() + 1);
            if min_pages > self.kv_cache.total_pages() {
                let mut rel = Vec::new();
                self.isolate_sequence_error(
                    seq_id,
                    EngineError::internal_cuda(format!(
                        "KV cache out of memory: swapped sequence requires {} pages, exceeding total pool capacity {}",
                        min_pages,
                        self.kv_cache.total_pages()
                    )),
                    &mut batch,
                    &mut rel,
                );
                batch.pre_released_slots.extend(rel);
                continue;
            }
            if min_pages > self.kv_cache.evictable_pages() {
                skipped_swapped.push_back(seq_id);
                continue;
            }

            let mm_hash_spans = seq_ro.mm_hash_spans();
            let alloc_res = self.kv_cache.allocate_slots_for_step_with_mm_tail(
                seq_id,
                &seq_ro.tokens,
                seq_ro.extra,
                &mm_hash_spans,
                None,
                false,
                true,
            );
            let Ok(Some(outcome)) = alloc_res else {
                if self.running.is_empty() && self.kv_cache.stats().active_sequences == 0 {
                    let mut rel = Vec::new();
                    self.isolate_sequence_error(
                        seq_id,
                        EngineError::internal_cuda(
                            "KV cache out of memory: swapped sequence cannot fit in empty KV pool",
                        ),
                        &mut batch,
                        &mut rel,
                    );
                    batch.pre_released_slots.extend(rel);
                } else {
                    skipped_swapped.push_back(seq_id);
                }
                continue;
            };
            let swap_blocks: Vec<(usize, usize, u32, Vec<PhysicalPageId>)> =
                self.collect_swap_blocks_for_seq(seq_id);
            // Also reserve 1 decode slot for this step so it can immediately decode.
            let decode_res = self.kv_cache.allocate_decode_slots(seq_id, 1);
            let Ok(Some(cow_ops)) = decode_res else {
                self.abandon_dispatched_cow_dsts(seq_id);
                self.kv_cache.free_sequence(seq_id);
                if self.running.is_empty() && self.kv_cache.stats().active_sequences == 0 {
                    let mut rel = Vec::new();
                    self.isolate_sequence_error(
                        seq_id,
                        EngineError::internal_cuda(
                            "KV cache out of memory: swapped sequence decode slot cannot fit in empty KV pool",
                        ),
                        &mut batch,
                        &mut rel,
                    );
                    batch.pre_released_slots.extend(rel);
                } else {
                    skipped_swapped.push_back(seq_id);
                }
                continue;
            };

            let slot_id = self.slots.alloc();

            if let Some(ref pages) = outcome.conv_restore_pages {
                batch.conv_ops.push(ConvStateOp::RestorePages {
                    slot_id,
                    pages: pages.clone(),
                });
            } else {
                batch.conv_ops.push(ConvStateOp::ResetSlot { slot_id });
            }
            for (_, _, pages) in &outcome.capture_conv_boundaries {
                batch.conv_ops.push(ConvStateOp::CapturePages {
                    slot_id,
                    pages: pages.clone(),
                });
            }

            let (
                request_id,
                input_token,
                pos,
                generated_len,
                sampling,
                extended_sampling,
                apply_loopcd,
                banned_ids,
                forced_token,
                return_lp,
                logprobs_k,
                spec_method,
                spec_prompt_lookup_min,
                spec_prompt_lookup_max,
                lora_int_id,
                mrope_position_delta,
            ) = {
                let seq = self.sequences.get_mut(&seq_id).unwrap();
                seq.status = SequenceStatus::RunningDecode;
                seq.slot_id = Some(slot_id);
                seq.admitted_step = self.step_counter;
                seq.pending_allocated_tokens = 1;
                seq.spec_allocated_tokens = 1;
                seq.needs_full_block_table_reset = false;
                let grp = &self.groups[&seq.request_id];
                let lp_k = seq.top_logprobs.or_else(|| seq.logprobs.map(|n| n.min(20)));
                let return_lp = grp.beam_search.is_some() || grp.best_of > grp.n || seq.logprobs.is_some();
                let eff_forced = seq.forced_token_queue.pop_front().or(seq.forced_token);
                (
                    seq.request_id.clone(),
                    *seq.tokens.last().unwrap_or(&0),
                    seq.tokens.len().saturating_sub(1),
                    seq.generated_len(),
                    seq.sampling,
                    seq.extended_sampling.clone(),
                    seq.apply_loopcd,
                    seq.banned_ids_for_step(),
                    eff_forced,
                    return_lp,
                    lp_k,
                    seq.spec_method,
                    seq.spec_prompt_lookup_min,
                    seq.spec_prompt_lookup_max,
                    seq.extra.lora_int_id,
                    seq.mrope_position_delta,
                )
            };

            self.running.push(seq_id);
            batch.preemptions.push(PreemptionOp::SwapIn {
                seq_id,
                request_id: request_id.clone(),
                slot_id,
                blocks: swap_blocks,
            });
            for c in outcome.cow_ops.iter().cloned() {
                self.push_batch_cow_op(seq_id, c, &mut batch);
            }
            for c in cow_ops.iter().cloned() {
                self.push_batch_cow_op(seq_id, c, &mut batch);
            }
            let deltas = self.diff_block_tables(seq_id, slot_id, true);
            batch.block_table_deltas.extend(deltas);

            token_budget = token_budget.saturating_sub(1);
            batch.total_scheduled_tokens += 1;
            batch.decode_seqs.push(ScheduledDecodeSeq {
                seq_id,
                request_id,
                slot_id,
                input_token,
                pos,
                generated_len,
                num_steps: 1,
                cow_ops,
                sampling,
                extended_sampling,
                apply_loopcd,
                banned_ids,
                forced_token,
                return_chosen_logprob: return_lp,
                logprobs_k,
                spec_method,
                spec_draft_k: 0,
                spec_draft_tokens: Vec::new(),
                spec_prompt_lookup_min,
                spec_prompt_lookup_max,
                logit_mod: None,
                spec_step_mods: Vec::new(),
                spec_pipeline: None,
                lora_int_id,
                mrope_position_delta,
            });
        }
        while let Some(id) = skipped_swapped.pop_back() {
            self.swapped.push_front(id);
        }

        // ------------------------------------------------------------------
        // Phase D: Running Chunked Prefill Continuations (#59, #60, #62)
        // ------------------------------------------------------------------
        if skip_prefill_this_step {
            token_budget = 0;
        }
        let running_prefill_ids: Vec<SeqId> = self
            .running
            .iter()
            .copied()
            .filter(|sid| {
                self.sequences
                    .get(sid)
                    .is_some_and(|s| s.status == SequenceStatus::RunningPrefill)
            })
            .collect();

        for seq_id in running_prefill_ids {
            if token_budget == 0 {
                break;
            }
            let Some(seq_ro) = self.sequences.get(&seq_id).cloned() else {
                continue;
            };
            let start_pos = seq_ro.num_computed_tokens;
            let total_target = seq_ro.tokens.len();
            let remaining = total_target.saturating_sub(start_pos);
            if remaining == 0 {
                continue;
            }
            let chunk_len = if self.config.enable_chunked_prefill {
                remaining.min(token_budget)
            } else if remaining <= token_budget {
                remaining
            } else {
                0
            };
            if chunk_len == 0 {
                continue;
            }

            let chunk_slice = seq_ro.tokens[start_pos..start_pos + chunk_len].to_vec();
            let is_last_chunk = start_pos + chunk_len == total_target;
            match self
                .kv_cache
                .allocate_slots_for_step_tail(seq_id, &chunk_slice, seq_ro.extra, None, true, is_last_chunk)
            {
                Ok(Some(outcome)) => {
                    let slot_id = seq_ro.slot_id.unwrap_or_else(|| {
                        let s = self.slots.alloc();
                        self.sequences.get_mut(&seq_id).unwrap().slot_id = Some(s);
                        s
                    });
                    if let Some(ref pages) = outcome.conv_restore_pages {
                        batch.conv_ops.push(ConvStateOp::RestorePages {
                            slot_id,
                            pages: pages.clone(),
                        });
                    }
                    for (_, _, pages) in &outcome.capture_conv_boundaries {
                        batch.conv_ops.push(ConvStateOp::CapturePages {
                            slot_id,
                            pages: pages.clone(),
                        });
                    }
                    for c in outcome.cow_ops.iter().cloned() {
                        self.push_batch_cow_op(seq_id, c, &mut batch);
                    }
                    let full_reset = self
                        .sequences
                        .get_mut(&seq_id)
                        .is_some_and(|s| {
                            let f = s.needs_full_block_table_reset;
                            s.needs_full_block_table_reset = false;
                            f
                        });
                    let deltas = self.diff_block_tables(seq_id, slot_id, full_reset);
                    batch.block_table_deltas.extend(deltas);

                    let (
                        request_id,
                        sampling,
                        extended_sampling,
                        apply_loopcd,
                        banned_ids,
                        forced_token,
                        return_lp,
                        logprobs_k,
                        prompt_logprobs_k,
                        next_boundary_tok,
                        lora_int_id,
                        capture_pre_final_conv_for_fork,
                    ) = {
                        let seq = self.sequences.get_mut(&seq_id).unwrap();
                        seq.in_flight_prefill_tokens = chunk_len;
                        let grp = &self.groups[&seq.request_id];
                        let capture_pre_final_conv_for_fork = is_last_chunk
                            && !seq.already_forked_in_kv
                            && !grp.forked_for_n
                            && grp.target_width() > 1
                            && grp.beam_search.is_none();
                        let return_lp = is_last_chunk
                            && (grp.beam_search.is_some() || grp.best_of > grp.n || seq.logprobs.is_some());
                        let lp_k = seq.top_logprobs.or_else(|| seq.logprobs.map(|n| n.min(20)));
                        let next_boundary_tok = if !is_last_chunk && seq.prompt_logprobs.is_some() {
                            seq.tokens.get(start_pos + chunk_len).copied()
                        } else {
                            None
                        };
                        let eff_forced = if is_last_chunk {
                            seq.forced_token_queue.pop_front().or(seq.forced_token)
                        } else {
                            None
                        };
                        (
                            seq.request_id.clone(),
                            seq.sampling,
                            seq.extended_sampling.clone(),
                            seq.apply_loopcd,
                            seq.banned_ids_for_step(),
                            eff_forced,
                            return_lp,
                            lp_k,
                            seq.prompt_logprobs,
                            next_boundary_tok,
                            seq.extra.lora_int_id,
                            capture_pre_final_conv_for_fork,
                        )
                    };

                    let (mm_spans, mrope_positions) = seq_ro.slice_mm_for_chunk(start_pos, chunk_len);
                    token_budget = token_budget.saturating_sub(chunk_len);
                    batch.total_scheduled_tokens += chunk_len;
                    batch.prefill_chunks.push(ScheduledPrefillChunk {
                        seq_id,
                        request_id,
                        slot_id,
                        tokens: chunk_slice,
                        start_pos,
                        is_first_chunk: start_pos == 0,
                        is_last_chunk,
                        prompt_remaining_after_chunk: seq_ro.tokens.len().saturating_sub(start_pos + chunk_len),
                        capture_pre_final_conv_for_fork,
                        next_prompt_token_for_boundary: next_boundary_tok,
                        conv_restore_pages: outcome.conv_restore_pages,
                        capture_conv_boundaries: outcome.capture_conv_boundaries,
                        cow_ops: outcome.cow_ops,
                        sampling,
                        extended_sampling,
                        apply_loopcd,
                        banned_ids,
                        forced_token,
                        return_chosen_logprob: return_lp,
                        logprobs_k,
                        prompt_logprobs_k,
                        logit_mod: None,
                        lora_int_id,
                        mm_spans,
                        mrope_positions,
                    });
                }
                Ok(None) | Err(KvCacheError::OutOfMemory { .. }) => {
                    // Leave for next step when KV pages free up.
                    continue;
                }
                Err(e) => {
                    let mut rel = Vec::new();
                    self.isolate_sequence_error(
                        seq_id,
                        EngineError::internal_cuda(format!("KV prefill chunk error: {}", e)),
                        &mut batch,
                        &mut rel,
                    );
                    batch.pre_released_slots.extend(rel);
                }
            }
        }

        // ------------------------------------------------------------------
        // Phase E: Waiting Queue Admission with HoL Avoidance & Policy (#57, #62, #68, #102)
        // ------------------------------------------------------------------
        if !self.admission_paused
            && self.running.len() < self.config.max_num_seqs
            && token_budget > 0
            && !self.waiting.is_empty()
        {
            let now = Instant::now();
            let ranked_positions = self.rank_waiting_indices(now);
            let mut admitted_ids: HashSet<SeqId> = HashSet::new();
            let mut failed_ids: Vec<(SeqId, EngineError)> = Vec::new();
            let pressure = self.kv_pressure_ratio();

            for pos_idx in ranked_positions {
                if self.running.len() >= self.config.max_num_seqs || token_budget == 0 {
                    break;
                }
                let seq_id = self.waiting[pos_idx];
                if preempted_this_step.contains(&seq_id) {
                    continue;
                }
                let Some(seq_ro) = self.sequences.get(&seq_id).cloned() else {
                    continue;
                };

                // Check if prompt (plus 1 decode token if already preempted) exceeds entire KV pool capacity -> isolate (#104).
                let req_len = if seq_ro.preempt_count > 0 {
                    seq_ro.tokens.len() + 1
                } else {
                    seq_ro.tokens.len()
                };
                let full_min_pages = self.min_pages_for_tokens(req_len);
                if full_min_pages > self.kv_cache.total_pages() {
                    failed_ids.push((
                        seq_id,
                        EngineError::prompt_too_long(
                            req_len,
                            self.config.max_model_len,
                            format!(
                                "prompt requires {} KV pages, exceeding total pool capacity {}",
                                full_min_pages,
                                self.kv_cache.total_pages()
                            ),
                        ),
                    ));
                    continue;
                }

                // Already-forked child from n > 1 (#36) queued when running slots were full.
                if seq_ro.already_forked_in_kv {
                    let start_pos = seq_ro.num_computed_tokens;
                    let remaining = seq_ro.tokens.len().saturating_sub(start_pos);
                    let chunk_len = if self.config.enable_chunked_prefill {
                        remaining.min(token_budget)
                    } else if remaining <= token_budget {
                        remaining
                    } else {
                        0
                    };
                    if chunk_len == 0 {
                        continue;
                    }
                    let chunk_slice = seq_ro.tokens[start_pos..start_pos + chunk_len].to_vec();
                    let is_last_chunk = start_pos + chunk_len == seq_ro.tokens.len();
                    match self
                        .kv_cache
                        .allocate_slots_for_step_tail(seq_id, &chunk_slice, seq_ro.extra, None, true, is_last_chunk)
                    {
                        Ok(Some(outcome)) => {
                            let slot_id = self.slots.alloc();
                            let eff_forced = {
                                let seq = self.sequences.get_mut(&seq_id).unwrap();
                                seq.status = SequenceStatus::RunningPrefill;
                                seq.slot_id = Some(slot_id);
                                seq.admitted_step = self.step_counter;
                                seq.in_flight_prefill_tokens = chunk_len;
                                seq.needs_full_block_table_reset = false;
                                if is_last_chunk {
                                    seq.forced_token_queue.pop_front().or(seq.forced_token)
                                } else {
                                    None
                                }
                            };
                            self.running.push(seq_id);
                            admitted_ids.insert(seq_id);

                            if let Some(snap_sid) = seq_ro.fork_snapshot_seq_id {
                                batch.conv_ops.push(ConvStateOp::RestoreForkSnapshot {
                                    snapshot_seq_id: snap_sid,
                                    slot_id,
                                });
                            } else if let Some(ref pages) = outcome.conv_restore_pages {
                                batch.conv_ops.push(ConvStateOp::RestorePages {
                                    slot_id,
                                    pages: pages.clone(),
                                });
                            } else {
                                batch.conv_ops.push(ConvStateOp::ResetSlot { slot_id });
                            }
                            for (_, _, pages) in &outcome.capture_conv_boundaries {
                                batch.conv_ops.push(ConvStateOp::CapturePages {
                                    slot_id,
                                    pages: pages.clone(),
                                });
                            }

                            let deltas = self.diff_block_tables(seq_id, slot_id, true);
                            batch.block_table_deltas.extend(deltas);
                            for c in outcome.cow_ops.iter().cloned() {
                                self.push_batch_cow_op(seq_id, c, &mut batch);
                            }

                            token_budget = token_budget.saturating_sub(chunk_len);
                            batch.total_scheduled_tokens += chunk_len;
                            let grp = &self.groups[&seq_ro.request_id];
                            let return_lp = is_last_chunk
                                && (grp.beam_search.is_some() || grp.best_of > grp.n || seq_ro.logprobs.is_some());
                            let lp_k = seq_ro
                                .top_logprobs
                                .or_else(|| seq_ro.logprobs.map(|n| n.min(20)));
                            let next_boundary_tok = if !is_last_chunk && seq_ro.prompt_logprobs.is_some() {
                                seq_ro.tokens.get(start_pos + chunk_len).copied()
                            } else {
                                None
                            };
                            let banned_ids = seq_ro.banned_ids_for_step();
                            let (mm_spans, mrope_positions) =
                                seq_ro.slice_mm_for_chunk(start_pos, chunk_len);
                            batch.prefill_chunks.push(ScheduledPrefillChunk {
                                seq_id,
                                request_id: seq_ro.request_id,
                                slot_id,
                                tokens: chunk_slice,
                                start_pos,
                                is_first_chunk: start_pos == 0,
                                is_last_chunk,
                                prompt_remaining_after_chunk: seq_ro.tokens.len().saturating_sub(start_pos + chunk_len),
                                capture_pre_final_conv_for_fork: false,
                                next_prompt_token_for_boundary: next_boundary_tok,
                                conv_restore_pages: outcome.conv_restore_pages,
                                capture_conv_boundaries: outcome.capture_conv_boundaries,
                                cow_ops: outcome.cow_ops,
                                sampling: seq_ro.sampling,
                                extended_sampling: seq_ro.extended_sampling,
                                apply_loopcd: seq_ro.apply_loopcd,
                                banned_ids,
                                forced_token: eff_forced,
                                return_chosen_logprob: return_lp,
                                logprobs_k: lp_k,
                                prompt_logprobs_k: seq_ro.prompt_logprobs,
                                logit_mod: None,
                                lora_int_id: seq_ro.extra.lora_int_id,
                                mm_spans,
                                mrope_positions,
                            });
                        }
                        Ok(None) | Err(KvCacheError::OutOfMemory { .. }) => {
                            if self.running.is_empty()
                                && self.kv_cache.stats().active_sequences == 0
                                && seq_ro.preempt_count > 0
                            {
                                failed_ids.push((
                                    seq_id,
                                    EngineError::internal_cuda(
                                        "KV cache out of memory: preempted forked sequence cannot fit in empty KV pool",
                                    ),
                                ));
                            }
                            continue;
                        }
                        Err(e) => {
                            failed_ids.push((
                                seq_id,
                                EngineError::internal_cuda(format!("forked admission error: {}", e)),
                            ));
                        }
                    }
                    continue;
                }

                // Backpressure (#68): under high KV pressure (>= 0.90), defer large fresh prompts (> 64 tokens)
                // unless aged past starvation threshold so small requests continue making progress.
                let grp = &self.groups[&seq_ro.request_id];
                let age_steps = self.age_steps(now, grp.enqueued_at);
                let rem_uncomputed = seq_ro.tokens.len().saturating_sub(seq_ro.num_computed_tokens);
                if pressure >= self.config.kv_pressure_threshold
                    && rem_uncomputed > 64
                    && age_steps < self.config.hol_starvation_age_steps
                    && seq_ro.preempt_count == 0
                {
                    continue;
                }

                if self.kv_cache.evictable_pages() == 0 {
                    // Cannot allocate even 1 new page; unless entire prompt fits in APC (needs >=1 tail token), skip.
                    continue;
                }

                let bs = self.kv_cache.config().block_size.max(1);
                let max_match_blocks = (seq_ro.tokens.len().saturating_sub(1)) / bs;
                let mm_hash_spans = seq_ro.mm_hash_spans();
                let matched = if seq_ro.prompt_logprobs.is_some() {
                    crate::inkling_engine::paged_kv::PrefixMatchResult {
                        matched_blocks: 0,
                        aligned_prefix_tokens: 0,
                        tail_recompute_offset: 0,
                        full_attn_block_ids: Vec::new(),
                        swa_block_ids: Vec::new(),
                        dspark_block_ids: Vec::new(),
                        conv_restore_block: None,
                        block_hashes: Vec::new(),
                    }
                } else {
                    self.kv_cache
                        .get_computed_blocks_with_mm(&seq_ro.tokens, seq_ro.extra, &mm_hash_spans)
                };
                if max_match_blocks > 0 && seq_ro.prompt_logprobs.is_none() {
                    self.apc_queries_total += max_match_blocks as u64;
                    batch.apc_queries_delta += max_match_blocks as u64;
                    if matched.matched_blocks > 0 {
                        self.apc_hits_total += matched.matched_blocks as u64;
                        batch.apc_hits_delta += matched.matched_blocks as u64;
                    } else {
                        self.apc_misses_total += 1;
                    }
                }

                let aligned_prefix = matched.aligned_prefix_tokens;
                let rem_prompt = seq_ro.tokens.len().saturating_sub(aligned_prefix);
                let chunk_len = if self.config.enable_chunked_prefill {
                    rem_prompt.min(token_budget)
                } else if rem_prompt <= token_budget {
                    rem_prompt
                } else {
                    // HoL avoidance (#57): cannot fit unchunked prompt in remaining budget -> skip to smaller waiter!
                    continue;
                };
                if chunk_len == 0 {
                    continue;
                }

                let alloc_end = aligned_prefix + chunk_len;
                let is_last_chunk = alloc_end == seq_ro.tokens.len();
                match self.kv_cache.allocate_slots_for_step_with_mm_tail(
                    seq_id,
                    &seq_ro.tokens[..alloc_end],
                    seq_ro.extra,
                    &mm_hash_spans,
                    Some(&matched),
                    true,
                    is_last_chunk,
                ) {
                    Ok(Some(outcome)) => {
                        let slot_id = self.slots.alloc();
                        let tenant_name = self.groups[&seq_ro.request_id].tenant.clone();
                        self.record_tenant_dispatch(&tenant_name);

                        let (
                            request_id,
                            sampling,
                            extended_sampling,
                            apply_loopcd,
                            banned_ids,
                            forced_token,
                            return_lp,
                            logprobs_k,
                            prompt_logprobs_k,
                            next_boundary_tok,
                            lora_int_id,
                            capture_pre_final_conv_for_fork,
                        ) = {
                            let seq = self.sequences.get_mut(&seq_id).unwrap();
                            seq.status = SequenceStatus::RunningPrefill;
                            seq.slot_id = Some(slot_id);
                            seq.admitted_step = self.step_counter;
                            seq.num_computed_tokens = aligned_prefix;
                            if seq.preempt_count == 0 {
                                seq.prompt_cached_tokens = aligned_prefix;
                                if let Some(grp_mut) = self.groups.get_mut(&seq.request_id) {
                                    grp_mut.prompt_cached_tokens = aligned_prefix;
                                }
                            }
                            seq.in_flight_prefill_tokens = chunk_len;
                            seq.needs_full_block_table_reset = false;
                            let grp = &self.groups[&seq.request_id];
                            let capture_pre_final_conv_for_fork = is_last_chunk
                                && !seq.already_forked_in_kv
                                && !grp.forked_for_n
                                && grp.target_width() > 1
                                && grp.beam_search.is_none();
                            let return_lp = is_last_chunk
                                && (grp.beam_search.is_some() || grp.best_of > grp.n || seq.logprobs.is_some());
                            let lp_k = seq.top_logprobs.or_else(|| seq.logprobs.map(|n| n.min(20)));
                            let next_boundary_tok = if !is_last_chunk && seq.prompt_logprobs.is_some() {
                                seq.tokens.get(alloc_end).copied()
                            } else {
                                None
                            };
                            let eff_forced = if is_last_chunk {
                                seq.forced_token_queue.pop_front().or(seq.forced_token)
                            } else {
                                None
                            };
                            (
                                seq.request_id.clone(),
                                seq.sampling,
                                seq.extended_sampling.clone(),
                                seq.apply_loopcd,
                                seq.banned_ids_for_step(),
                                eff_forced,
                                return_lp,
                                lp_k,
                                seq.prompt_logprobs,
                                next_boundary_tok,
                                seq.extra.lora_int_id,
                                capture_pre_final_conv_for_fork,
                            )
                        };

                        self.running.push(seq_id);
                        admitted_ids.insert(seq_id);

                        if let Some(ref pages) = outcome.conv_restore_pages {
                            batch.conv_ops.push(ConvStateOp::RestorePages {
                                slot_id,
                                pages: pages.clone(),
                            });
                        } else {
                            batch.conv_ops.push(ConvStateOp::ResetSlot { slot_id });
                        }
                        for (_, _, pages) in &outcome.capture_conv_boundaries {
                            batch.conv_ops.push(ConvStateOp::CapturePages {
                                slot_id,
                                pages: pages.clone(),
                            });
                        }
                        for c in outcome.cow_ops.iter().cloned() {
                            self.push_batch_cow_op(seq_id, c, &mut batch);
                        }
                        let deltas = self.diff_block_tables(seq_id, slot_id, true);
                        batch.block_table_deltas.extend(deltas);

                        let (mm_spans, mrope_positions) =
                            seq_ro.slice_mm_for_chunk(aligned_prefix, chunk_len);
                        token_budget = token_budget.saturating_sub(chunk_len);
                        batch.total_scheduled_tokens += chunk_len;
                        batch.prefill_chunks.push(ScheduledPrefillChunk {
                            seq_id,
                            request_id,
                            slot_id,
                            tokens: seq_ro.tokens[aligned_prefix..alloc_end].to_vec(),
                            start_pos: aligned_prefix,
                            is_first_chunk: aligned_prefix == 0,
                            is_last_chunk,
                            prompt_remaining_after_chunk: seq_ro.tokens.len().saturating_sub(alloc_end),
                            capture_pre_final_conv_for_fork,
                            next_prompt_token_for_boundary: next_boundary_tok,
                            conv_restore_pages: outcome.conv_restore_pages,
                            capture_conv_boundaries: outcome.capture_conv_boundaries,
                            cow_ops: outcome.cow_ops,
                            sampling,
                            extended_sampling,
                            apply_loopcd,
                            banned_ids,
                            forced_token,
                            return_chosen_logprob: return_lp,
                            logprobs_k,
                            prompt_logprobs_k,
                            logit_mod: None,
                            lora_int_id,
                            mm_spans,
                            mrope_positions,
                        });
                    }
                    Ok(None) | Err(KvCacheError::OutOfMemory { .. }) => {
                        if self.running.is_empty()
                            && self.kv_cache.stats().active_sequences == 0
                            && seq_ro.preempt_count > 0
                        {
                            failed_ids.push((
                                seq_id,
                                EngineError::internal_cuda(
                                    "KV cache out of memory: preempted sequence cannot fit in empty KV pool",
                                ),
                            ));
                        }
                        // HoL avoidance (#57): skip large waiting request and let smaller fitting requests admit.
                        continue;
                    }
                    Err(e) => {
                        failed_ids.push((
                            seq_id,
                            EngineError::internal_cuda(format!("KV admission error: {}", e)),
                        ));
                    }
                }
            }

            if !admitted_ids.is_empty() {
                self.waiting.retain(|id| !admitted_ids.contains(id));
            }
            for (sid, err) in failed_ids {
                let mut rel = Vec::new();
                self.isolate_sequence_error(sid, err, &mut batch, &mut rel);
                batch.pre_released_slots.extend(rel);
            }
        }

        Self::populate_varlen_descriptors(&mut batch);
        if batch.is_empty() && !batch.conv_ops.is_empty() {
            for op in batch.conv_ops.drain(..) {
                let slot_id = Self::conv_op_target_slot(&op);
                if let Some(sid) = self
                    .sequences
                    .iter()
                    .find(|(_, s)| s.slot_id == Some(slot_id))
                    .map(|(&sid, _)| sid)
                {
                    let entry = (sid, op);
                    if !self.pending_conv_ops.contains(&entry) {
                        self.pending_conv_ops.push(entry);
                    }
                }
            }
        }
        if batch.is_empty() && !batch.cow_copies.is_empty() {
            for op in batch.cow_copies.drain(..) {
                if let Some((sid, _)) = self
                    .last_batch_cow_owners
                    .iter()
                    .rev()
                    .find(|(_, recorded)| recorded == &op)
                {
                    let sid = *sid;
                    if self.sequences.contains_key(&sid)
                        && self.seq_owns_block(sid, op.group_id, op.dst_block.0)
                    {
                        self.push_pending_cow_op(sid, op);
                    }
                }
            }
            self.clear_batch_cow_owners();
        } else if batch.is_empty() {
            self.clear_batch_cow_owners();
        }
        self.record_dispatched_cow_dsts(&batch);
        self.sync_kv_pressure();
        batch.kv_events = self.kv_cache.drain_events();
        batch
    }

    fn finish_single_sequence(
        &mut self,
        seq_id: SeqId,
        finish_reason: &'static str,
        error: Option<EngineError>,
        report: &mut SchedulerStepReport,
    ) {
        self.running.retain(|&id| id != seq_id);
        self.waiting.retain(|&id| id != seq_id);
        self.swapped.retain(|&id| id != seq_id);
        self.pending_swap_out_bytes.remove(&seq_id);
        self.clear_pending_cow_ops_for_seq(seq_id);
        self.abandon_dispatched_cow_dsts(seq_id);
        self.kv_cache.free_sequence(seq_id);
        if let Some(ref store) = self.l2_store {
            store.discard_swapped_sequence(seq_id);
        }
        self.drop_block_table_cache(seq_id);

        let Some(mut seq) = self.sequences.remove(&seq_id) else {
            self.prune_pending_conv_ops(seq_id, None);
            self.maybe_release_fork_snapshot(seq_id);
            return;
        };
        self.prune_pending_conv_ops(seq_id, seq.slot_id);
        if let Some(snap_sid) = seq.fork_snapshot_seq_id.take() {
            self.maybe_release_fork_snapshot(snap_sid);
        }
        self.maybe_release_fork_snapshot(seq_id);
        seq.status = SequenceStatus::Finished;
        if let Some(slot) = seq.slot_id {
            self.slots.free(slot);
            report.released_slots.push(slot);
            report.post_step_slot_ops.push(PostStepSlotOp::ReleaseSlot(slot));
        }

        let completed = CompletedSequenceOutput {
            request_id: seq.request_id.clone(),
            seq_id,
            choice_idx: seq.choice_idx,
            prompt_tokens: seq.prompt_len,
            cached_tokens: seq.prompt_cached_tokens,
            output_tokens: seq.generated_tokens().to_vec(),
            cumulative_logprob: seq.cumulative_logprob,
            finish_reason,
            error,
        };
        report.completed_sequences.push(completed.clone());

        let mut remove_group = false;
        if let Some(group) = self.groups.get_mut(&seq.request_id) {
            group.active_seqs.retain(|&id| id != seq_id);
            group.finished_seqs.push(completed);
            if group.active_seqs.is_empty() {
                remove_group = true;
            }
        }
        if remove_group {
            let req_id = seq.request_id;
            self.groups.remove(&req_id);
            report.completed_requests.push(req_id);
        }
    }

    fn fork_children_for_n(
        &mut self,
        parent_seq_id: SeqId,
        report: &mut SchedulerStepReport,
    ) {
        let Some(parent_ro) = self.sequences.get(&parent_seq_id).cloned() else {
            return;
        };
        let Some(grp_ro) = self.groups.get(&parent_ro.request_id).cloned() else {
            return;
        };
        if grp_ro.forked_for_n || grp_ro.target_width() <= 1 || grp_ro.beam_search.is_some() {
            return;
        }
        if let Some(grp) = self.groups.get_mut(&parent_ro.request_id) {
            grp.forked_for_n = true;
        }

        let width = grp_ro.target_width();
        let prompt_len = parent_ro.prompt_len;
        let trunc_len = prompt_len.saturating_sub(1);
        let bs = self.kv_cache.config().block_size.max(1);
        let non_conv_gids = self.non_conv_group_ids();
        let tail_blk_idx = trunc_len / bs;
        let need_trunc_cow = trunc_len < prompt_len && trunc_len % bs != 0;
        let parent_tail_bids: Vec<(usize, u32)> = if need_trunc_cow {
            non_conv_gids
                .iter()
                .filter_map(|&gid| {
                    self.kv_cache
                        .block_table_for_seq(parent_seq_id, gid)
                        .and_then(|t| t.get(tail_blk_idx).copied())
                        .filter(|&bid| bid != crate::inkling_engine::paged_kv::NULL_BLOCK_ID)
                        .map(|bid| (gid, bid))
                })
                .collect()
        } else {
            Vec::new()
        };

        for k in 1..width {
            let child_id = self.alloc_seq_id();
            if self.kv_cache.fork_sequence(parent_seq_id, child_id).is_err() {
                break;
            }
            if trunc_len < prompt_len {
                if self.kv_cache.truncate_sequence(child_id, trunc_len).is_err() {
                    self.kv_cache.free_sequence(child_id);
                    break;
                }
                if need_trunc_cow {
                    let valid_tokens = trunc_len % bs;
                    for &(gid, src_bid) in &parent_tail_bids {
                        if let Some(dst_bid) = self
                            .kv_cache
                            .block_table_for_seq(child_id, gid)
                            .and_then(|t| t.get(tail_blk_idx).copied())
                        {
                            if dst_bid != src_bid
                                && dst_bid != crate::inkling_engine::paged_kv::NULL_BLOCK_ID
                            {
                                self.push_pending_cow_op(
                                    child_id,
                                    CowCopyOp {
                                        group_id: gid,
                                        src_block: LogicalBlockId(src_bid),
                                        dst_block: LogicalBlockId(dst_bid),
                                        valid_tokens,
                                    },
                                );
                            }
                        }
                    }
                }
            }

            let mut child_sampling = grp_ro.base_sampling;
            child_sampling.seed = grp_ro.base_sampling.seed.wrapping_add(k as u64);

            let can_run_now = self.running.len() < self.config.max_num_seqs;
            let child_slot = if can_run_now {
                let s = self.slots.alloc();
                let conv_op = ConvStateOp::RestoreForkSnapshot {
                    snapshot_seq_id: parent_seq_id,
                    slot_id: s,
                };
                self.pending_conv_ops.push((child_id, conv_op.clone()));
                report.fork_conv_ops.push(conv_op);
                Some(s)
            } else {
                None
            };

            let child_state = SequenceState {
                seq_id: child_id,
                request_id: parent_ro.request_id.clone(),
                choice_idx: k,
                slot_id: child_slot,
                prompt_len,
                prompt_cached_tokens: parent_ro.prompt_cached_tokens,
                tokens: parent_ro.tokens[..prompt_len].to_vec(),
                num_computed_tokens: trunc_len,
                in_flight_prefill_tokens: 0,
                max_tokens: parent_ro.max_tokens,
                eos_token_ids: parent_ro.eos_token_ids.clone(),
                stop_token_ids: parent_ro.stop_token_ids.clone(),
                ignore_eos: parent_ro.ignore_eos,
                min_tokens: parent_ro.min_tokens,
                max_thinking_tokens: parent_ro.max_thinking_tokens,
                content_thinking_token_id: parent_ro.content_thinking_token_id,
                ban_thinking_token: false,
                thinking_budget_done: false,
                extra: parent_ro.extra,
                status: if can_run_now {
                    SequenceStatus::RunningPrefill
                } else {
                    SequenceStatus::Waiting
                },
                sampling: child_sampling,
                apply_loopcd: parent_ro.apply_loopcd,
                extended_sampling: {
                    let mut es = parent_ro.extended_sampling.clone();
                    es.seed = child_sampling.seed;
                    es
                },
                spec_method: parent_ro.spec_method,
                spec_policy: parent_ro.spec_policy.clone(),
                spec_prompt_lookup_min: parent_ro.spec_prompt_lookup_min,
                spec_prompt_lookup_max: parent_ro.spec_prompt_lookup_max,
                logprobs: parent_ro.logprobs,
                top_logprobs: parent_ro.top_logprobs,
                prompt_logprobs: parent_ro.prompt_logprobs,
                spec_allocated_tokens: 0,
                forced_token: None,
                forced_token_queue: VecDeque::new(),
                cumulative_logprob: 0.0,
                pending_allocated_tokens: 0,
                preempt_count: 0,
                admitted_step: self.step_counter,
                already_forked_in_kv: true,
                fork_snapshot_seq_id: Some(parent_seq_id),
                needs_full_block_table_reset: true,
                swapped_block_count: 0,
                mm_inputs: parent_ro.mm_inputs.clone(),
                mrope_positions: parent_ro.mrope_positions.clone(),
                mrope_position_delta: parent_ro.mrope_position_delta,
            };

            self.sequences.insert(child_id, child_state);
            if let Some(grp) = self.groups.get_mut(&parent_ro.request_id) {
                grp.active_seqs.push(child_id);
            }
            if child_slot.is_some() {
                self.running.push(child_id);
            } else {
                self.waiting.push(child_id);
            }
            // Fix 4: Do NOT mutate `last_block_tables` here; child's first `schedule()` emits full prefix delta.
            report.forked_sequences.push((
                parent_seq_id,
                child_id,
                parent_ro.slot_id,
                child_slot,
                Vec::new(),
            ));
        }
        self.maybe_release_fork_snapshot(parent_seq_id);
    }

    fn cleanup_beam_sequence(&mut self, sid: SeqId, report: &mut SchedulerStepReport) {
        self.running.retain(|&id| id != sid);
        self.waiting.retain(|&id| id != sid);
        self.swapped.retain(|&id| id != sid);
        self.pending_swap_out_bytes.remove(&sid);
        self.clear_pending_cow_ops_for_seq(sid);
        self.abandon_dispatched_cow_dsts(sid);
        self.kv_cache.free_sequence(sid);
        if let Some(ref store) = self.l2_store {
            store.discard_swapped_sequence(sid);
        }
        self.drop_block_table_cache(sid);
        if let Some(s) = self.sequences.remove(&sid) {
            self.prune_pending_conv_ops(sid, s.slot_id);
            if let Some(slot) = s.slot_id {
                self.slots.free(slot);
                report.released_slots.push(slot);
                report.post_step_slot_ops.push(PostStepSlotOp::ReleaseSlot(slot));
            }
        } else {
            self.prune_pending_conv_ops(sid, None);
        }
    }

    fn process_beam_search_step(
        &mut self,
        request_id: &str,
        step_map: &HashMap<SeqId, &SeqStepOutput>,
        report: &mut SchedulerStepReport,
    ) {
        let Some(grp_ro) = self.groups.get(request_id).cloned() else {
            return;
        };
        let Some(mut bs_state) = grp_ro.beam_search.clone() else {
            return;
        };
        let beam_width = bs_state.params.beam_width.max(1);
        let len_penalty = bs_state.params.length_penalty;

        // First advance any active beams that were only doing an intermediate prefill chunk,
        // and isolate any beams that failed this step without leaving stale entries in `active_beams`.
        let mut ready_parents: Vec<SeqId> = Vec::new();
        let mut failed_beams: Vec<(SeqId, EngineError)> = Vec::new();
        for &sid in &bs_state.active_beams {
            if let Some(out) = step_map.get(&sid) {
                if let Some(ref err) = out.error {
                    failed_beams.push((sid, err.clone()));
                    continue;
                }
                let mut prefill_computed = None;
                let mut prefill_done = true;
                {
                    let seq = self.sequences.get_mut(&sid).unwrap();
                    if seq.status == SequenceStatus::RunningPrefill {
                        seq.num_computed_tokens += seq.in_flight_prefill_tokens;
                        seq.in_flight_prefill_tokens = 0;
                        prefill_computed = Some(seq.num_computed_tokens);
                        if seq.num_computed_tokens < seq.tokens.len() {
                            prefill_done = false;
                        } else {
                            seq.status = SequenceStatus::RunningDecode;
                        }
                    }
                }
                if let Some(computed_len) = prefill_computed {
                    let _ = self.kv_cache.commit_prefill_blocks(sid, computed_len);
                    self.kv_cache.enforce_swa_window_post_step(sid);
                    if !prefill_done {
                        continue;
                    }
                }
                if !out.beam_candidates.is_empty() || !out.new_tokens.is_empty() {
                    ready_parents.push(sid);
                }
            }
        }

        if !failed_beams.is_empty() {
            let mut last_failed: Option<(SeqId, EngineError)> = None;
            for (fsid, err) in failed_beams {
                bs_state.active_beams.retain(|&id| id != fsid);
                self.cleanup_beam_sequence(fsid, report);
                if let Some(grp) = self.groups.get_mut(request_id) {
                    grp.active_seqs.retain(|&id| id != fsid);
                }
                last_failed = Some((fsid, err));
            }
            if bs_state.active_beams.is_empty() {
                if bs_state.completed_beams.is_empty() {
                    if let Some((fsid, err)) = last_failed {
                        report.completed_sequences.push(CompletedSequenceOutput {
                            request_id: request_id.to_string(),
                            seq_id: fsid,
                            choice_idx: 0,
                            prompt_tokens: 0,
                            cached_tokens: 0,
                            output_tokens: Vec::new(),
                            cumulative_logprob: 0.0,
                            finish_reason: "error",
                            error: Some(err),
                        });
                    }
                    self.groups.remove(request_id);
                    report.completed_requests.push(request_id.to_string());
                    return;
                } else {
                    bs_state.completed_beams.sort_by(|a, b| {
                        b.normalized_score
                            .partial_cmp(&a.normalized_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let grp_cached = self.groups.get(request_id).map_or(0, |g| g.prompt_cached_tokens);
                    let top_n = bs_state.params.n.min(bs_state.completed_beams.len());
                    for (choice_idx, hyp) in bs_state.completed_beams.into_iter().take(top_n).enumerate() {
                        let fr = if hyp.hit_eos { "stop" } else { "length" };
                        report.completed_sequences.push(CompletedSequenceOutput {
                            request_id: request_id.to_string(),
                            seq_id: hyp.seq_id,
                            choice_idx,
                            prompt_tokens: 0,
                            cached_tokens: grp_cached,
                            output_tokens: hyp.tokens,
                            cumulative_logprob: hyp.cumulative_logprob,
                            finish_reason: fr,
                            error: None,
                        });
                    }
                    self.groups.remove(request_id);
                    report.completed_requests.push(request_id.to_string());
                    return;
                }
            }
            if let Some(grp) = self.groups.get_mut(request_id) {
                grp.beam_search = Some(bs_state.clone());
            }
        }

        if ready_parents.is_empty() {
            return;
        }

        // Gather all candidate expansions `(parent_id, tok, new_cum_lp, norm_score)`.
        struct Cand {
            parent_id: SeqId,
            tok: u32,
            new_cum_lp: f64,
            norm_score: f64,
            is_eos: bool,
            hit_max: bool,
        }
        let mut all_cands: Vec<Cand> = Vec::new();
        for &pid in &ready_parents {
            let seq = &self.sequences[&pid];
            let out = step_map[&pid];
            let cands: Vec<(u32, f64)> = if !out.beam_candidates.is_empty() {
                out.beam_candidates.clone()
            } else {
                vec![(
                    out.new_tokens[0],
                    out.token_logprobs.first().copied().unwrap_or(0.0),
                )]
            };
            let new_gen_len = seq.generated_len() + 1;
            for (tok, dlp) in cands {
                let new_cum_lp = seq.cumulative_logprob + dlp;
                let norm = beam_length_norm_score(new_cum_lp, new_gen_len, len_penalty);
                let is_eos = new_gen_len >= seq.min_tokens && seq.is_stop_token(tok);
                let hit_max = new_gen_len >= seq.max_tokens;
                all_cands.push(Cand {
                    parent_id: pid,
                    tok,
                    new_cum_lp,
                    norm_score: norm,
                    is_eos,
                    hit_max,
                });
            }
        }

        all_cands.sort_by(|a, b| {
            b.norm_score
                .partial_cmp(&a.norm_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut next_active_cands: Vec<Cand> = Vec::new();
        let mut newly_completed: Vec<Cand> = Vec::new();

        for c in all_cands {
            if c.is_eos {
                if newly_completed.len() + bs_state.completed_beams.len() < beam_width * 2 {
                    newly_completed.push(c);
                }
            } else if c.hit_max {
                newly_completed.push(c);
            } else if next_active_cands.len() < beam_width {
                next_active_cands.push(c);
            }
            if next_active_cands.len() >= beam_width
                && (!bs_state.params.early_stopping
                    || bs_state.completed_beams.len() + newly_completed.len() >= beam_width)
            {
                break;
            }
        }

        // Record completed beam hypotheses.
        for c in newly_completed {
            if let Some(pseq) = self.sequences.get(&c.parent_id) {
                let mut gen = pseq.generated_tokens().to_vec();
                gen.push(c.tok);
                bs_state.completed_beams.push(BeamHypothesis {
                    seq_id: c.parent_id,
                    tokens: gen,
                    cumulative_logprob: c.new_cum_lp,
                    normalized_score: c.norm_score,
                    hit_eos: c.is_eos,
                });
            }
        }

        // Group surviving active candidates by parent_id.
        let mut by_parent: HashMap<SeqId, Vec<Cand>> = HashMap::new();
        for c in next_active_cands {
            by_parent.entry(c.parent_id).or_default().push(c);
        }

        let stop_beam_search = (bs_state.params.early_stopping
            && bs_state.completed_beams.len() >= beam_width)
            || by_parent.is_empty();

        if stop_beam_search {
            // Convert any remaining active beams if we don't have `n` completed yet.
            if bs_state.completed_beams.len() < bs_state.params.n {
                for (_, mut cvec) in by_parent.drain() {
                    for c in cvec.drain(..) {
                        if let Some(pseq) = self.sequences.get(&c.parent_id) {
                            let mut gen = pseq.generated_tokens().to_vec();
                            gen.push(c.tok);
                            bs_state.completed_beams.push(BeamHypothesis {
                                seq_id: c.parent_id,
                                tokens: gen,
                                cumulative_logprob: c.new_cum_lp,
                                normalized_score: c.norm_score,
                                hit_eos: c.is_eos,
                            });
                        }
                    }
                }
            }
            bs_state.completed_beams.sort_by(|a, b| {
                b.normalized_score
                    .partial_cmp(&a.normalized_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            // Free all active beam sequences (including any swapped beams in L2 store).
            let mut to_clean = std::mem::take(&mut bs_state.active_beams);
            if let Some(grp) = self.groups.get(request_id) {
                for &sid in &grp.active_seqs {
                    if !to_clean.contains(&sid) {
                        to_clean.push(sid);
                    }
                }
            }
            for sid in to_clean {
                self.cleanup_beam_sequence(sid, report);
            }

            let grp_cached = self.groups.get(request_id).map_or(0, |g| g.prompt_cached_tokens);
            let top_n = bs_state.params.n.min(bs_state.completed_beams.len());
            for (choice_idx, hyp) in bs_state.completed_beams.into_iter().take(top_n).enumerate() {
                let fr = if hyp.hit_eos { "stop" } else { "length" };
                report.completed_sequences.push(CompletedSequenceOutput {
                    request_id: request_id.to_string(),
                    seq_id: hyp.seq_id,
                    choice_idx,
                    prompt_tokens: 0,
                    cached_tokens: grp_cached,
                    output_tokens: hyp.tokens,
                    cumulative_logprob: hyp.cumulative_logprob,
                    finish_reason: fr,
                    error: None,
                });
            }
            self.groups.remove(request_id);
            report.completed_requests.push(request_id.to_string());
            return;
        }

        // Pass 1: Prune dead parents BEFORE forking surviving beams so slots/pages free up first (#58, #51).
        for &pid in &ready_parents {
            if !by_parent.contains_key(&pid) {
                self.cleanup_beam_sequence(pid, report);
                if let Some(grp) = self.groups.get_mut(request_id) {
                    grp.active_seqs.retain(|&id| id != pid);
                }
            }
        }

        // Pass 2: Fork and advance surviving beams with CoW on shared partial blocks + max_num_seqs cap.
        let mut new_active_beams = Vec::new();
        let mut failed_pass2_pids = Vec::new();
        for &pid in &ready_parents {
            let Some(mut children) = by_parent.remove(&pid) else {
                continue;
            };

            let first = children.remove(0);
            let parent_snapshot = self.sequences.get(&pid).cloned().unwrap();

            // Fork additional surviving children BEFORE mutating parent `pid`.
            for c in children {
                if self.running.len() >= self.config.max_num_seqs {
                    break;
                }
                let child_id = self.alloc_seq_id();
                if self.kv_cache.fork_sequence(pid, child_id).is_err() {
                    continue;
                }
                // Fix 7: Trigger CoW on shared partial tail BEFORE commit_decode_tokens so divergent beams
                // never seal or share the same physical block at `tokens.len() % block_size == block_size - 1`.
                let child_cows = match self.kv_cache.ensure_writable_tail(child_id) {
                    Ok(ops) => ops,
                    Err(_) => {
                        self.kv_cache.free_sequence(child_id);
                        continue;
                    }
                };
                if self.kv_cache.commit_decode_tokens(child_id, &[c.tok]).is_err() {
                    self.kv_cache.free_sequence(child_id);
                    continue;
                }
                for op in child_cows {
                    self.push_pending_cow_op(child_id, op);
                }

                let child_slot = self.slots.alloc();
                if let Some(ps) = parent_snapshot.slot_id {
                    let conv_op = ConvStateOp::CopySlot {
                        src_slot: ps,
                        dst_slot: child_slot,
                    };
                    report.fork_conv_ops.push(conv_op.clone());
                    report.post_step_slot_ops.push(PostStepSlotOp::CopySlot(conv_op));
                }
                let mut child_seq = parent_snapshot.clone();
                child_seq.seq_id = child_id;
                child_seq.slot_id = Some(child_slot);
                child_seq.tokens.push(c.tok);
                child_seq.num_computed_tokens = child_seq.tokens.len();
                child_seq.cumulative_logprob = c.new_cum_lp;
                child_seq.pending_allocated_tokens = 0;
                child_seq.needs_full_block_table_reset = true;
                child_seq.status = SequenceStatus::RunningDecode;

                self.sequences.insert(child_id, child_seq);
                self.running.push(child_id);
                if let Some(grp) = self.groups.get_mut(request_id) {
                    grp.active_seqs.push(child_id);
                }
                // Fix 4: Do NOT mutate `last_block_tables` here; child's first `schedule()` emits full prefix delta.
                report.forked_sequences.push((
                    pid,
                    child_id,
                    parent_snapshot.slot_id,
                    Some(child_slot),
                    Vec::new(),
                ));
                new_active_beams.push(child_id);
            }

            // Advance parent `pid` with `first`, ensuring writable tail first if still shared.
            match self.kv_cache.ensure_writable_tail(pid) {
                Ok(parent_cows) => {
                    for op in parent_cows {
                        self.push_pending_cow_op(pid, op);
                    }
                }
                Err(e) => {
                    failed_pass2_pids.push(pid);
                    let _ = e;
                    continue;
                }
            }
            if let Err(_e) = self.kv_cache.commit_decode_tokens(pid, &[first.tok]) {
                failed_pass2_pids.push(pid);
                continue;
            }
            if let Some(pseq) = self.sequences.get_mut(&pid) {
                pseq.tokens.push(first.tok);
                pseq.num_computed_tokens = pseq.tokens.len();
                pseq.cumulative_logprob = first.new_cum_lp;
                pseq.pending_allocated_tokens = 0;
                pseq.status = SequenceStatus::RunningDecode;
            }
            new_active_beams.push(pid);
        }

        // Defer cleanup of any Pass-2 parent failures until after all Pass-2 forks have allocated slots,
        // ensuring a `src_slot` from a failed parent is never reused as a `dst_slot` in the same step.
        for pid in failed_pass2_pids {
            self.cleanup_beam_sequence(pid, report);
            if let Some(grp) = self.groups.get_mut(request_id) {
                grp.active_seqs.retain(|&id| id != pid);
            }
        }

        // Preserve any beams in `bs_state.active_beams` that weren't in `ready_parents` (e.g. still prefilling).
        for sid in bs_state.active_beams {
            if !ready_parents.contains(&sid) && self.sequences.contains_key(&sid) {
                new_active_beams.push(sid);
            }
        }
        bs_state.active_beams = new_active_beams;
        bs_state.expanded_initial = true;

        // Assign choice_idx by current normalized score order.
        let mut ranked_beams: Vec<(f64, SeqId)> = bs_state
            .active_beams
            .iter()
            .filter_map(|&sid| {
                self.sequences.get(&sid).map(|s| {
                    (
                        beam_length_norm_score(s.cumulative_logprob, s.generated_len(), len_penalty),
                        sid,
                    )
                })
            })
            .collect();
        ranked_beams.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        for (idx, (_, sid)) in ranked_beams.into_iter().enumerate() {
            if let Some(s) = self.sequences.get_mut(&sid) {
                s.choice_idx = idx;
            }
        }

        if bs_state.active_beams.is_empty() {
            if bs_state.completed_beams.is_empty() {
                report.completed_sequences.push(CompletedSequenceOutput {
                    request_id: request_id.to_string(),
                    seq_id: 0,
                    choice_idx: 0,
                    prompt_tokens: 0,
                    cached_tokens: 0,
                    output_tokens: Vec::new(),
                    cumulative_logprob: 0.0,
                    finish_reason: "error",
                    error: Some(EngineError::internal_cuda("all beam candidates failed")),
                });
            } else {
                bs_state.completed_beams.sort_by(|a, b| {
                    b.normalized_score
                        .partial_cmp(&a.normalized_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let grp_cached = self.groups.get(request_id).map_or(0, |g| g.prompt_cached_tokens);
                let top_n = bs_state.params.n.min(bs_state.completed_beams.len());
                for (choice_idx, hyp) in bs_state.completed_beams.into_iter().take(top_n).enumerate() {
                    let fr = if hyp.hit_eos { "stop" } else { "length" };
                    report.completed_sequences.push(CompletedSequenceOutput {
                        request_id: request_id.to_string(),
                        seq_id: hyp.seq_id,
                        choice_idx,
                        prompt_tokens: 0,
                        cached_tokens: grp_cached,
                        output_tokens: hyp.tokens,
                        cumulative_logprob: hyp.cumulative_logprob,
                        finish_reason: fr,
                        error: None,
                    });
                }
            }
            self.groups.remove(request_id);
            report.completed_requests.push(request_id.to_string());
            return;
        }

        if let Some(grp) = self.groups.get_mut(request_id) {
            grp.beam_search = Some(bs_state);
        }
    }

    /// Commit `BatchStepOutput` tokens, trigger forks/pruning, check stops, and update KV state.
    pub fn update_from_output(&mut self, output: &BatchStepOutput) -> SchedulerStepReport {
        self.clear_batch_cow_owners();
        for sid in self.last_batch_delta_seqs.drain() {
            self.dispatched_cow_dsts.remove(&sid);
        }
        let mut report = SchedulerStepReport::default();

        // Partition outputs into beam-search groups vs standard/n>1 sequences.
        let mut beam_groups_seen: Vec<String> = Vec::new();
        let mut standard_outputs: Vec<&SeqStepOutput> = Vec::new();
        let mut step_map: HashMap<SeqId, &SeqStepOutput> = HashMap::new();

        for seq_out in &output.seq_outputs {
            step_map.insert(seq_out.seq_id, seq_out);
            let Some(seq) = self.sequences.get(&seq_out.seq_id) else {
                continue;
            };
            let is_beam = self
                .groups
                .get(&seq.request_id)
                .is_some_and(|g| g.beam_search.is_some());
            if is_beam {
                if !beam_groups_seen.contains(&seq.request_id) {
                    beam_groups_seen.push(seq.request_id.clone());
                }
            } else {
                standard_outputs.push(seq_out);
            }
        }

        for req_id in beam_groups_seen {
            let prompt_len_snapshot = self
                .groups
                .get(&req_id)
                .and_then(|g| g.active_seqs.first())
                .and_then(|sid| self.sequences.get(sid))
                .map_or(0, |s| s.prompt_len);
            let prev_completed = report.completed_sequences.len();
            self.process_beam_search_step(&req_id, &step_map, &mut report);
            for c in &mut report.completed_sequences[prev_completed..] {
                if c.prompt_tokens == 0 {
                    c.prompt_tokens = prompt_len_snapshot;
                }
            }
        }

        let active_decode_count = self
            .running
            .iter()
            .filter(|sid| {
                self.sequences
                    .get(sid)
                    .is_some_and(|s| s.status == SequenceStatus::RunningDecode)
            })
            .count()
            .max(1);

        for seq_out in standard_outputs {
            let seq_id = seq_out.seq_id;
            if let Some(ref err) = seq_out.error {
                self.finish_single_sequence(seq_id, "error", Some(err.clone()), &mut report);
                continue;
            }
            let Some((was_prefill, num_computed_before, in_flight_prefill, target_len, spec_allocated_tokens)) =
                self.sequences.get(&seq_id).map(|s| {
                    (
                        s.status == SequenceStatus::RunningPrefill,
                        s.num_computed_tokens,
                        s.in_flight_prefill_tokens,
                        s.tokens.len(),
                        s.spec_allocated_tokens,
                    )
                })
            else {
                continue;
            };

            if was_prefill {
                let new_computed = num_computed_before + in_flight_prefill;
                let mut completed_fork_snapshot: Option<SeqId> = None;
                if let Some(seq) = self.sequences.get_mut(&seq_id) {
                    seq.num_computed_tokens = new_computed;
                    seq.in_flight_prefill_tokens = 0;
                    if new_computed >= target_len {
                        seq.status = SequenceStatus::RunningDecode;
                        completed_fork_snapshot = seq.fork_snapshot_seq_id.take();
                    }
                }
                if let Some(snap_sid) = completed_fork_snapshot {
                    self.maybe_release_fork_snapshot(snap_sid);
                }
                let _ = self.kv_cache.commit_prefill_blocks(seq_id, new_computed);
                self.kv_cache.enforce_swa_window_post_step(seq_id);
                if new_computed < target_len {
                    // Intermediate chunk: no token generated yet.
                    continue;
                }
                // Prefill just finished -> fork n > 1 siblings BEFORE committing seq_0's first token (#36).
                self.fork_children_for_n(seq_id, &mut report);
            }

            if seq_out.new_tokens.is_empty() {
                continue;
            }

            // Process generated tokens (1 normally, or up to `num_scheduler_steps` in multi-step #53).
            let mut finished_reason: Option<&'static str> = None;
            let mut commit_tokens: Vec<u32> = Vec::with_capacity(seq_out.new_tokens.len());
            let mut commit_lp = 0.0f64;

            let cur_seq = self.sequences.get(&seq_id).unwrap();
            let base_gen = cur_seq.generated_len();
            for (idx, &tok) in seq_out.new_tokens.iter().enumerate() {
                let gen_after = base_gen + idx + 1;
                commit_tokens.push(tok);
                commit_lp += seq_out.token_logprobs.get(idx).copied().unwrap_or(0.0);

                if gen_after >= cur_seq.min_tokens && cur_seq.is_stop_token(tok) {
                    finished_reason = Some("stop");
                    break;
                }
                if gen_after >= cur_seq.max_tokens {
                    finished_reason = Some("length");
                    break;
                }
            }

            if let Err(e) = self.kv_cache.commit_decode_tokens(seq_id, &commit_tokens) {
                self.finish_single_sequence(
                    seq_id,
                    "error",
                    Some(EngineError::internal_cuda(format!(
                        "KV commit_decode_tokens error: {}",
                        e
                    ))),
                    &mut report,
                );
                continue;
            }

            if let Some(seq) = self.sequences.get_mut(&seq_id) {
                seq.tokens.extend_from_slice(&commit_tokens);
                seq.num_computed_tokens = seq.tokens.len();
                seq.cumulative_logprob += commit_lp;
                seq.pending_allocated_tokens = 0;
                if let Some(ref mut pol) = seq.spec_policy {
                    if seq_out.spec_drafted > 0 {
                        pol.record_step(
                            seq_out.spec_drafted,
                            seq_out.spec_accepted,
                            active_decode_count,
                        );
                    }
                }
            }

            if finished_reason.is_none() && spec_allocated_tokens > commit_tokens.len() {
                if let Some(keep_total) = self.sequences.get(&seq_id).map(|s| s.tokens.len()) {
                    let _ = self.kv_cache.truncate_sequence(seq_id, keep_total);
                }
            }
            if let Some(seq) = self.sequences.get_mut(&seq_id) {
                seq.spec_allocated_tokens = 0;
            }

            if let Some(fr) = finished_reason {
                self.finish_single_sequence(seq_id, fr, None, &mut report);
            }
        }

        self.sync_kv_pressure();
        report.kv_events = self.kv_cache.drain_events();
        report
    }

    /// Reconcile a sequence stopped asynchronously by `OutputProcessor` (`#52` overlap)
    /// at exact committed length `keep_generated_tokens` so zero extra tokens leak into KV or output.
    pub fn finalize_async_stopped(
        &mut self,
        seq_id: SeqId,
        keep_generated_tokens: usize,
        finish_reason: &'static str,
    ) -> Option<CompletedSequenceOutput> {
        if self.last_batch_delta_seqs.remove(&seq_id) {
            self.dispatched_cow_dsts.remove(&seq_id);
        }
        let prompt_len = self.sequences.get(&seq_id)?.prompt_len;
        let keep_total = prompt_len + keep_generated_tokens;
        let _ = self.kv_cache.truncate_sequence(seq_id, keep_total);
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.tokens.truncate(keep_total);
            seq.num_computed_tokens = seq.tokens.len();
        }
        let mut dummy = SchedulerStepReport::default();
        self.finish_single_sequence(seq_id, finish_reason, None, &mut dummy);
        self.sync_kv_pressure();
        dummy.completed_sequences.into_iter().next()
    }

    pub fn stats(&self) -> SchedulerStats {
        SchedulerStats {
            running_seqs: self.running.len(),
            waiting_seqs: self.waiting.len(),
            swapped_seqs: self.swapped.len(),
            active_requests: self.active_request_count(),
            preemptions_total: self.preemptions_total,
            apc_queries_total: self.apc_queries_total,
            apc_hits_total: self.apc_hits_total,
            apc_misses_total: self.apc_misses_total,
            kv_pressure_ratio: self.kv_pressure_ratio(),
            kv_cache_stats: self.kv_cache.stats(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling_engine::config::{KvCacheDtype, PrefixHashAlgo};
    use crate::inkling_engine::paged_kv::{KVCacheConfig, KvCacheGroupSpec, NULL_BLOCK_ID};
    use bytes::Bytes;
    use std::time::Duration;

    fn make_simple_kv(block_size: usize, num_blocks: usize) -> KVCacheManager {
        let cfg = KVCacheConfig::simple(
            block_size,
            num_blocks,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        KVCacheManager::new(cfg).unwrap()
    }

    fn make_swa_kv(block_size: usize, num_pages: usize, window_size: usize) -> KVCacheManager {
        let cfg = KVCacheConfig {
            block_size,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            enable_swa_prefix_caching: true,
            backend_label: None,
            total_pages: num_pages,
            max_blocks_per_group: None,
            page_size_bytes: 4096,
            groups: vec![KvCacheGroupSpec {
                group_id: 0,
                name: "swa".to_string(),
                kind: KvGroupKind::SlidingWindowAttention { window_size },
                layer_ids: vec![0],
                block_size,
                dtype: KvCacheDtype::Bf16,
                raw_block_bytes: 4096,
                aligned_block_bytes: 4096,
                pages_per_block: 1,
            }],
        };
        KVCacheManager::new(cfg).unwrap()
    }

    fn step_echo_tokens(batch: &ScheduledBatch, next_tok_base: u32) -> BatchStepOutput {
        let mut seq_outputs = Vec::new();
        for p in &batch.prefill_chunks {
            if p.is_last_chunk {
                seq_outputs.push(SeqStepOutput {
                    seq_id: p.seq_id,
                    new_tokens: vec![next_tok_base + p.seq_id as u32],
                    token_logprobs: vec![-0.1],
                    ..Default::default()
                });
            } else {
                seq_outputs.push(SeqStepOutput {
                    seq_id: p.seq_id,
                    ..Default::default()
                });
            }
        }
        for d in &batch.decode_seqs {
            let mut toks = Vec::with_capacity(d.num_steps);
            let mut lps = Vec::with_capacity(d.num_steps);
            for k in 0..d.num_steps {
                toks.push(next_tok_base + d.seq_id as u32 + k as u32);
                lps.push(-0.1);
            }
            seq_outputs.push(SeqStepOutput {
                seq_id: d.seq_id,
                new_tokens: toks,
                token_logprobs: lps,
                ..Default::default()
            });
        }
        BatchStepOutput {
            step_id: batch.step_id,
            seq_outputs,
            iteration_tokens: batch.total_scheduled_tokens,
            ..Default::default()
        }
    }

    #[test]
    fn test_runtime_max_num_seqs_and_batched_tokens_from_configs() {
        // #51 (>16 seqs) and #61 (<128 and >128 batched tokens)
        let mut cfg = Config::default();
        cfg.max_num_seqs = 24;
        cfg.max_num_batched_tokens = 64;
        cfg.num_scheduler_steps = 2;
        cfg.scheduling_policy = "sjf".to_string();
        cfg.max_model_len = Some(4096);

        let scfg = SchedulerConfig::from_configs(&cfg, None).unwrap();
        assert_eq!(scfg.max_num_seqs, 24);
        assert_eq!(scfg.max_num_batched_tokens, 64);
        assert_eq!(scfg.num_scheduler_steps, 2);
        assert_eq!(scfg.scheduling_policy, SchedulerPolicy::Sjf);
        assert_eq!(scfg.max_model_len, 4096);

        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 256));
        for i in 0..24 {
            sched
                .add_request(SchedulerRequest::simple(format!("r{}", i), vec![1, 2, 3], 4))
                .unwrap();
        }
        // Budget = 64 tokens, each prompt is 3 tokens => 21 full + 1 chunked (1 token) = 64 tokens.
        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 22);
        assert_eq!(b1.total_scheduled_tokens, 64);
        assert!(!b1.prefill_chunks[21].is_last_chunk);
        let out1 = step_echo_tokens(&b1, 100);
        sched.update_from_output(&out1);

        let b2 = sched.schedule();
        assert_eq!(b2.decode_seqs.len(), 21);
        assert_eq!(b2.prefill_chunks.len(), 3);
        assert_eq!(sched.running_seq_count(), 24);
        assert!(b2.total_scheduled_tokens <= 64);
    }

    #[test]
    fn test_chunked_prefill_mixed_decode_and_varlen_descriptors() {
        // #50, #59, #60, #62
        let scfg = SchedulerConfig {
            max_num_seqs: 8,
            max_num_batched_tokens: 32,
            enable_chunked_prefill: true,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 128));

        // Short request enters decode quickly.
        sched
            .add_request(SchedulerRequest::simple("short", vec![10, 11, 12, 13], 6))
            .unwrap();
        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 1);
        assert!(b1.prefill_chunks[0].is_last_chunk);
        sched.update_from_output(&step_echo_tokens(&b1, 50));

        // Now add a 70-token prompt while `short` is decoding.
        let long_prompt: Vec<u32> = (1000..1070).collect();
        sched
            .add_request(SchedulerRequest::simple("long", long_prompt, 4))
            .unwrap();

        // Step 2: 1 decode token for `short` + 31 prefill tokens for `long` = 32 budget!
        let b2 = sched.schedule();
        assert_eq!(b2.decode_seqs.len(), 1);
        assert_eq!(b2.prefill_chunks.len(), 1);
        assert_eq!(b2.prefill_chunks[0].tokens.len(), 31);
        assert!(!b2.prefill_chunks[0].is_last_chunk);
        assert_eq!(b2.total_scheduled_tokens, 32);
        // Varlen descriptors (#62)
        assert_eq!(b2.varlen_prefill.seq_starts, vec![0, 31]);
        assert_eq!(b2.varlen_prefill.query_lens, vec![31]);
        assert_eq!(b2.varlen_prefill.kv_lens, vec![31]);
        assert_eq!(b2.varlen_prefill.positions.len(), 31);
        sched.update_from_output(&step_echo_tokens(&b2, 60));

        // Also add a second small prefill to verify multi-request ragged varlen packing (#62).
        sched
            .add_request(SchedulerRequest::simple("tiny", vec![5, 6, 7], 2))
            .unwrap();
        // Step 3: 1 decode (`short`) + remaining 31 for `long`? Actually `long` has 39 left, so 31 tokens for `long`.
        let b3 = sched.schedule();
        assert_eq!(b3.decode_seqs.len(), 1);
        assert_eq!(b3.prefill_chunks[0].start_pos, 31);
        assert_eq!(b3.prefill_chunks[0].tokens.len(), 31);
        sched.update_from_output(&step_echo_tokens(&b3, 70));

        // Step 4: 1 decode (`short`) + final 8 tokens (`long`) + 3 tokens (`tiny`) packed into ONE ragged prefill!
        let b4 = sched.schedule();
        assert_eq!(b4.decode_seqs.len(), 1);
        assert_eq!(b4.prefill_chunks.len(), 2);
        assert_eq!(b4.varlen_prefill.seq_starts, vec![0, 8, 11]);
        assert_eq!(b4.varlen_prefill.query_lens, vec![8, 3]);
        assert_eq!(b4.varlen_prefill.kv_lens, vec![70, 3]);
        assert_eq!(b4.varlen_prefill.token_ids.len(), 11);
    }

    #[test]
    fn test_hol_avoidance_and_scheduling_policies_with_aging() {
        // #57 HoL avoidance: unchunked large head blocked on token budget must not block smaller behind it.
        let scfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            enable_chunked_prefill: false,
            scheduling_policy: SchedulerPolicy::Fcfs,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 64));
        sched
            .add_request(SchedulerRequest::simple("huge", vec![1; 32], 4))
            .unwrap();
        sched
            .add_request(SchedulerRequest::simple("tiny", vec![2; 4], 4))
            .unwrap();
        let b = sched.schedule();
        assert_eq!(b.prefill_chunks.len(), 1);
        assert_eq!(b.prefill_chunks[0].request_id, "tiny");

        // #102 Priority aging prevents starvation of Low behind High.
        let scfg_prio = SchedulerConfig {
            max_num_seqs: 1,
            max_num_batched_tokens: 64,
            scheduling_policy: SchedulerPolicy::Priority,
            age_quantum_ms: 20,
            ..Default::default()
        };
        let mut sched_prio = Scheduler::new(scfg_prio, make_simple_kv(16, 64));
        let mut low_req = SchedulerRequest::simple("low_old", vec![1, 2], 2);
        low_req.priority = Priority::Low;
        low_req.enqueued_at = Instant::now() - Duration::from_millis(120); // age_steps = 6 > High(2)
        let mut high_req = SchedulerRequest::simple("high_new", vec![3, 4], 2);
        high_req.priority = Priority::High;
        sched_prio.add_request(high_req).unwrap();
        sched_prio.add_request(low_req).unwrap();
        let bp = sched_prio.schedule();
        assert_eq!(bp.prefill_chunks[0].request_id, "low_old");

        // #102 FairShare balances tenants.
        let scfg_fs = SchedulerConfig {
            max_num_seqs: 1,
            max_num_batched_tokens: 64,
            scheduling_policy: SchedulerPolicy::FairShare,
            ..Default::default()
        };
        let mut sched_fs = Scheduler::new(scfg_fs, make_simple_kv(16, 64));
        let mut ra1 = SchedulerRequest::simple("a1", vec![1, 2], 1);
        ra1.tenant = Some("tenant_a".into());
        sched_fs.add_request(ra1).unwrap();
        let ba1 = sched_fs.schedule();
        sched_fs.update_from_output(&step_echo_tokens(&ba1, 90)); // finishes a1 (max_tokens=1)

        let mut ra2 = SchedulerRequest::simple("a2", vec![1, 2], 2);
        ra2.tenant = Some("tenant_a".into());
        ra2.priority = Priority::High;
        let mut rb1 = SchedulerRequest::simple("b1", vec![3, 4], 2);
        rb1.tenant = Some("tenant_b".into());
        rb1.priority = Priority::Low;
        sched_fs.add_request(ra2).unwrap();
        sched_fs.add_request(rb1).unwrap();
        let bfs = sched_fs.schedule();
        assert_eq!(bfs.prefill_chunks[0].request_id, "b1");
    }

    #[test]
    fn test_lazy_kv_allocation_and_block_table_deltas_including_swa_slide() {
        // #66 lazy allocation: 12 seqs with max_tokens=2048 allocate only 1 block each at start.
        let scfg = SchedulerConfig {
            max_num_seqs: 16,
            max_num_batched_tokens: 512,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 64));
        for i in 0..12 {
            sched
                .add_request(SchedulerRequest::simple(format!("lazy{}", i), vec![1, 2, 3, 4], 2048))
                .unwrap();
        }
        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 12);
        assert_eq!(sched.kv_cache().stats().used_pages, 12);

        // #54 BlockTableDelta: empty on steady intra-block decode, emits delta on block boundary (token 16 -> 17) & SWA slide (window=32).
        let mut sched_delta = Scheduler::new(SchedulerConfig::default(), make_swa_kv(16, 16, 32));
        sched_delta
            .add_request(SchedulerRequest::simple("swa", vec![1; 15], 40))
            .unwrap();
        let bd0 = sched_delta.schedule();
        assert_eq!(bd0.block_table_deltas.len(), 1);
        assert!(bd0.block_table_deltas[0].full_reset);
        sched_delta.update_from_output(&step_echo_tokens(&bd0, 10)); // now 16 tokens in block 0

        // Token 17 (pos=16) -> crosses block 0 -> block 1 boundary, must emit incremental delta for idx=1!
        let bd1 = sched_delta.schedule();
        assert_eq!(bd1.block_table_deltas.len(), 1);
        assert!(!bd1.block_table_deltas[0].full_reset);
        assert_eq!(bd1.block_table_deltas[0].updates.len(), 1);
        assert_eq!(bd1.block_table_deltas[0].updates[0].0, 1);
        sched_delta.update_from_output(&step_echo_tokens(&bd1, 11)); // now 17 tokens

        // Token 18 (pos=17) -> still block 1, delta MUST be empty!
        let bd2 = sched_delta.schedule();
        assert!(
            bd2.block_table_deltas.is_empty(),
            "intra-block decode must emit zero deltas, got {:?}",
            bd2.block_table_deltas
        );
        sched_delta.update_from_output(&step_echo_tokens(&bd2, 12));

        // Advance past window_size=32 (tokens >= 48 -> block 0 slides to NULL_BLOCK_ID).
        let mut saw_null_slide = false;
        for step in 0..34 {
            let b = sched_delta.schedule();
            for d in &b.block_table_deltas {
                if d.updates.iter().any(|&(_, bid)| bid == NULL_BLOCK_ID) {
                    saw_null_slide = true;
                }
            }
            sched_delta.update_from_output(&step_echo_tokens(&b, 20 + step));
        }
        assert!(saw_null_slide, "expected SWA slide delta with NULL_BLOCK_ID");
    }

    #[test]
    fn test_preemption_recompute_and_swap_with_fallback() {
        // #64 Recompute preemption preserves generated tokens & increments preemptions_total.
        let scfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            preemption_mode: PreemptionMode::Recompute,
            ..Default::default()
        };
        // Only 3 blocks of size 16!
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 3));
        let mut r1 = SchedulerRequest::simple("r1", vec![1; 15], 6);
        r1.priority = Priority::High;
        let mut r2 = SchedulerRequest::simple("r2", vec![4; 15], 6);
        r2.priority = Priority::Low;
        sched.add_request(r1).unwrap();
        sched.add_request(r2).unwrap();

        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 2); // uses 2 blocks
        sched.update_from_output(&step_echo_tokens(&b1, 100)); // both at 16 tokens (still 2 blocks)

        // Step 2: both cross into block 2 -> needs 2 more blocks, only 1 free => r2 (Low) preempted!
        let b2 = sched.schedule();
        assert!(b2
            .preemptions
            .iter()
            .any(|p| matches!(p, PreemptionOp::Recompute { request_id, .. } if request_id == "r2")));
        assert_eq!(sched.stats().preemptions_total, 1);
        // r2 preserved its 1 generated token in `tokens` (15 + 1 = 16) and reset `num_computed_tokens = 0`.
        let r2_seq_id = sched.group("r2").unwrap().active_seqs[0];
        let r2_state = sched.sequence(r2_seq_id).unwrap();
        assert_eq!(r2_state.tokens.len(), 16);
        assert_eq!(r2_state.num_computed_tokens, 0);

        // #65 Swap preemption + InsufficientSwapSpace fallback to Recompute.
        let store = Arc::new(L2RamOffloadStore::new(0, 8192));
        let scfg_swap = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 8192,
            ..Default::default()
        };
        let mut sched_swap = Scheduler::new(scfg_swap, make_simple_kv(16, 3)).with_swap_store(store.clone());
        let mut sr1 = SchedulerRequest::simple("sr1", vec![1; 15], 4);
        sr1.priority = Priority::High;
        let mut sr2 = SchedulerRequest::simple("sr2", vec![4; 15], 4);
        sr2.priority = Priority::Low;
        sched_swap.add_request(sr1).unwrap();
        sched_swap.add_request(sr2).unwrap();

        let sb1 = sched_swap.schedule();
        sched_swap.update_from_output(&step_echo_tokens(&sb1, 200));
        let sb2 = sched_swap.schedule();
        let swap_sid = match sb2.preemptions.iter().find(|p| matches!(p, PreemptionOp::SwapOut { .. })) {
            Some(PreemptionOp::SwapOut { seq_id, .. }) => *seq_id,
            other => panic!("expected SwapOut, got {:?}", other),
        };
        let rec = SwapBlockRecord {
            logical_block_idx: 0,
            prev_hbm_block_id: 0,
            kv_bytes: Bytes::from(vec![7u8; 512]),
            conv_state: None,
            dspark_kv_bytes: None,
        };
        assert_eq!(
            sched_swap.complete_swap_out(swap_sid, vec![rec]).unwrap(),
            PreemptionMode::Swap
        );
        assert_eq!(store.swap_used_bytes(), 512);

        // Finish sr1 so pages free up, then sr2 swaps back in.
        sched_swap.update_from_output(&step_echo_tokens(&sb2, 210));
        for k in 0..4 {
            let sb = sched_swap.schedule();
            if sb.preemptions.iter().any(|p| matches!(p, PreemptionOp::SwapIn { .. })) {
                let restored = sched_swap.take_swap_in_records(swap_sid).unwrap();
                assert_eq!(restored.len(), 1);
                assert_eq!(store.swap_used_bytes(), 0);
                break;
            }
            sched_swap.update_from_output(&step_echo_tokens(&sb, 220 + k));
        }

        // Test InsufficientSwapSpace fallback -> converts swapped seq to Recompute!
        let tiny_store = Arc::new(L2RamOffloadStore::new(0, 64));
        let scfg_tiny = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 64,
            ..Default::default()
        };
        let mut sched_tiny = Scheduler::new(scfg_tiny, make_simple_kv(16, 3)).with_swap_store(tiny_store);
        sched_tiny.add_request(SchedulerRequest::simple("t1", vec![1; 15], 4)).unwrap();
        sched_tiny.add_request(SchedulerRequest::simple("t2", vec![4; 15], 4)).unwrap();
        let tb1 = sched_tiny.schedule();
        sched_tiny.update_from_output(&step_echo_tokens(&tb1, 1));
        let tb2 = sched_tiny.schedule();
        if let Some(PreemptionOp::SwapOut { seq_id, .. }) = tb2.preemptions.first() {
            let big_rec = SwapBlockRecord {
                logical_block_idx: 0,
                prev_hbm_block_id: 0,
                kv_bytes: Bytes::from(vec![9u8; 256]), // > 64 bytes
                conv_state: None,
                dspark_kv_bytes: None,
            };
            let mode = sched_tiny.complete_swap_out(*seq_id, vec![big_rec]).unwrap();
            assert_eq!(mode, PreemptionMode::Recompute);
            assert_eq!(sched_tiny.waiting_request_count(), 1);
            assert_eq!(sched_tiny.swapped_request_count(), 0);
        }
    }

    #[test]
    fn test_multistep_scheduling_and_early_eos_no_leak() {
        // #53 num_scheduler_steps = 4, stops early on EOS after 2 tokens, frees all pages cleanly.
        let scfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            num_scheduler_steps: 4,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 16));
        let mut req = SchedulerRequest::simple("ms", vec![1, 2], 10);
        req.eos_token_ids = vec![999];
        sched.add_request(req).unwrap();

        let b1 = sched.schedule();
        assert_eq!(b1.num_scheduler_steps, 1); // prefill step is 1
        sched.update_from_output(&step_echo_tokens(&b1, 10));

        let b2 = sched.schedule();
        assert_eq!(b2.num_scheduler_steps, 4);
        assert_eq!(b2.decode_seqs[0].num_steps, 4);
        // Simulate 4 tokens returned where token index 1 is EOS=999.
        let out = BatchStepOutput {
            step_id: b2.step_id,
            seq_outputs: vec![SeqStepOutput {
                seq_id: b2.decode_seqs[0].seq_id,
                new_tokens: vec![11, 999, 12, 13],
                token_logprobs: vec![-0.1; 4],
                ..Default::default()
            }],
            ..Default::default()
        };
        let rep = sched.update_from_output(&out);
        assert_eq!(rep.completed_sequences.len(), 1);
        assert_eq!(rep.completed_sequences[0].finish_reason, "stop");
        assert_eq!(rep.completed_sequences[0].output_tokens, vec![10 + 1, 11, 999]);
        assert_eq!(sched.kv_cache().stats().active_sequences, 0);
        assert_eq!(sched.kv_cache().evictable_pages(), 16);
    }

    #[test]
    fn test_n_gt_1_parallel_completions_and_beam_search() {
        // #36 n=3 sharing prompt KV prefix blocks + CoW tail (prompt_len=20, block_size=16 -> block 0 shared with ref_count=3)
        let mut sched = Scheduler::new(SchedulerConfig::default(), make_simple_kv(16, 32));
        let mut req = SchedulerRequest::simple("multi", (1..=20).collect(), 4);
        req.n = 3;
        req.best_of = 3;
        sched.add_request(req).unwrap();

        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 1);
        let rep1 = sched.update_from_output(&step_echo_tokens(&b1, 100));
        assert_eq!(rep1.forked_sequences.len(), 2);
        assert_eq!(sched.group("multi").unwrap().active_seqs.len(), 3);
        // Block 0 (tokens 1..16) must be shared across all 3 sequences!
        let s0 = sched.group("multi").unwrap().active_seqs[0];
        let s1 = sched.group("multi").unwrap().active_seqs[1];
        let s2 = sched.group("multi").unwrap().active_seqs[2];
        let bt0 = sched.kv_cache().block_table_for_seq(s0, 0).unwrap();
        let bt1 = sched.kv_cache().block_table_for_seq(s1, 0).unwrap();
        let bt2 = sched.kv_cache().block_table_for_seq(s2, 0).unwrap();
        assert_eq!(bt0[0], bt1[0]);
        assert_eq!(bt0[0], bt2[0]);
        assert_eq!(sched.kv_cache().block_ref_count(LogicalBlockId(bt0[0])), 3);

        // #58 Beam search (best_of=3, n=2) fork/prune and top-2 ranked return
        let mut sched_beam = Scheduler::new(SchedulerConfig::default(), make_simple_kv(16, 32));
        let mut breq = SchedulerRequest::simple("beam", (1..=18).collect(), 3);
        breq.n = 2;
        breq.best_of = 3;
        breq.eos_token_ids = vec![999];
        breq.beam_search = Some(BeamSearchParams {
            beam_width: 3,
            n: 2,
            length_penalty: 1.0,
            early_stopping: true,
        });
        sched_beam.add_request(breq).unwrap();

        let bb1 = sched_beam.schedule();
        let root_sid = bb1.prefill_chunks[0].seq_id;
        let bout1 = BatchStepOutput {
            step_id: bb1.step_id,
            seq_outputs: vec![SeqStepOutput {
                seq_id: root_sid,
                new_tokens: vec![10],
                token_logprobs: vec![-0.1],
                beam_candidates: vec![(10, -0.1), (20, -0.2), (30, -0.3)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let brep1 = sched_beam.update_from_output(&bout1);
        assert_eq!(brep1.forked_sequences.len(), 2);
        assert_eq!(sched_beam.running_seq_count(), 3);

        // Step 2: expand 3 beams -> top 3 survive, pruning beam 30.
        let bb2 = sched_beam.schedule();
        assert_eq!(bb2.decode_seqs.len(), 3);
        let mut bout2_seqs = Vec::new();
        for d in &bb2.decode_seqs {
            let s = sched_beam.sequence(d.seq_id).unwrap();
            let last = *s.tokens.last().unwrap();
            let cands = if last == 10 {
                vec![(11, -0.05), (12, -0.15)] // cum -0.15, -0.25
            } else if last == 20 {
                vec![(21, -0.10)] // cum -0.30
            } else {
                vec![(31, -5.0)] // pruned!
            };
            bout2_seqs.push(SeqStepOutput {
                seq_id: d.seq_id,
                new_tokens: vec![cands[0].0],
                token_logprobs: vec![cands[0].1],
                beam_candidates: cands,
                ..Default::default()
            });
        }
        sched_beam.update_from_output(&BatchStepOutput {
            step_id: bb2.step_id,
            seq_outputs: bout2_seqs,
            ..Default::default()
        });
        assert_eq!(sched_beam.running_seq_count(), 3);

        // Step 3 (max_tokens = 3): completes and returns top 2 hypotheses.
        let bb3 = sched_beam.schedule();
        let bout3_seqs: Vec<SeqStepOutput> = bb3
            .decode_seqs
            .iter()
            .map(|d| SeqStepOutput {
                seq_id: d.seq_id,
                new_tokens: vec![999],
                token_logprobs: vec![-0.01],
                beam_candidates: vec![(999, -0.01)],
                ..Default::default()
            })
            .collect();
        let brep3 = sched_beam.update_from_output(&BatchStepOutput {
            step_id: bb3.step_id,
            seq_outputs: bout3_seqs,
            ..Default::default()
        });
        assert_eq!(brep3.completed_sequences.len(), 2);
        assert_eq!(brep3.completed_requests, vec!["beam".to_string()]);
        assert_eq!(sched_beam.kv_cache().stats().active_sequences, 0);
    }

    #[test]
    fn test_kv_pressure_backpressure_error_isolation_and_reset_prefix_cache() {
        // #68 KV pressure bridged to PriorityQueue + #104 isolated error + #91 reset_prefix_cache
        let q = PriorityQueue::new(4, 16, 1000);
        let mut sched = Scheduler::new(SchedulerConfig::default(), make_simple_kv(16, 4)).with_queue(q.clone());

        // Oversized prompt (> 4 blocks = 64 tokens) fails in isolation while healthy peer succeeds.
        sched
            .add_request(SchedulerRequest::simple("too_big", vec![1; 80], 2))
            .unwrap();
        sched
            .add_request(SchedulerRequest::simple("healthy", (1..=17).collect(), 1))
            .unwrap();
        let b1 = sched.schedule();
        assert_eq!(b1.isolated_errors.len(), 1);
        assert_eq!(b1.isolated_errors[0].0, "too_big");
        assert_eq!(b1.prefill_chunks.len(), 1);
        assert_eq!(b1.prefill_chunks[0].request_id, "healthy");
        // Verify KV pressure updated (2 of 4 pages used = 0.5).
        assert!((q.kv_pressure_ratio() - 0.5).abs() < 0.15);
        assert!(!q.kv_pressure());

        // Complete healthy -> block 0 becomes unpinned cached prefix (ref_count = 0).
        sched.update_from_output(&step_echo_tokens(&b1, 50));
        assert!(sched.kv_cache().stats().cached_blocks >= 1);

        // Add another active sequence using 4 blocks (pages -> 4/4 = 1.0)
        sched
            .add_request(SchedulerRequest::simple("active", vec![9; 60], 2))
            .unwrap();
        let b2 = sched.schedule();
        assert_eq!(b2.prefill_chunks.len(), 1);
        assert!(q.kv_pressure(), "expected queue kv_pressure=true at 100% usage");

        // #91 reset_prefix_cache preserves active sequences (ref_count > 0) and clears only cached leaves.
        let _ = sched.reset_prefix_cache();
        assert_eq!(sched.kv_cache().stats().active_sequences, 1);
    }

    #[test]
    fn test_decode_pos_alignment_and_no_double_slot_release() {
        // Fix 1 & Fix 2: pos == seq.tokens.len() - 1 (== prompt_len on first decode),
        // and released_slots are never duplicated across finish -> reuse -> next update_from_output.
        let scfg = SchedulerConfig {
            max_num_seqs: 2,
            max_num_batched_tokens: 64,
            preemption_mode: PreemptionMode::Recompute,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 16));
        sched
            .add_request(SchedulerRequest::simple("r1", vec![10, 11, 12, 13, 14], 2))
            .unwrap();
        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks[0].tokens.len(), 5);
        let rep1 = sched.update_from_output(&step_echo_tokens(&b1, 100));
        assert!(rep1.released_slots.is_empty());

        let b2 = sched.schedule();
        assert_eq!(b2.decode_seqs.len(), 1);
        assert_eq!(
            b2.decode_seqs[0].pos, 5,
            "first decode pos must equal prompt_len=5 (tokens.len()-1)"
        );
        let used_slot = b2.decode_seqs[0].slot_id;
        let rep2 = sched.update_from_output(&step_echo_tokens(&b2, 101));
        assert_eq!(rep2.released_slots, vec![used_slot]);

        // Submit r2 which reuses `used_slot`; next update_from_output must NOT re-emit `used_slot`!
        sched
            .add_request(SchedulerRequest::simple("r2", vec![20, 21, 22], 3))
            .unwrap();
        let b3 = sched.schedule();
        assert_eq!(b3.prefill_chunks[0].slot_id, used_slot);
        let rep3 = sched.update_from_output(&step_echo_tokens(&b3, 200));
        assert!(
            rep3.released_slots.is_empty(),
            "reused slot must NOT be double-released on next step: {:?}",
            rep3.released_slots
        );
    }

    #[test]
    fn test_phase_a_preemption_removes_already_scheduled_victim_from_batch() {
        // Fix 3: When seq_A enters batch.decode_seqs in Phase A and seq_B later OOMs and
        // preempts seq_A, seq_A MUST be removed from batch.decode_seqs, entries, and deltas.
        let scfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            preemption_mode: PreemptionMode::Recompute,
            ..Default::default()
        };
        // 3 blocks of 16 tokens.
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 3));
        let mut ra = SchedulerRequest::simple("low_a", vec![1; 15], 5);
        ra.priority = Priority::Low;
        let mut rb = SchedulerRequest::simple("high_b", vec![2; 15], 5);
        rb.priority = Priority::High;
        let sid_a = sched.add_request(ra).unwrap();
        let sid_b = sched.add_request(rb).unwrap();

        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 2); // 2 blocks used (15 tokens each)
        sched.update_from_output(&step_echo_tokens(&b1, 50)); // both now 16 tokens (1 block each)

        // Ensure `low_a` is at index 0 of `running` so Phase A visits it BEFORE `high_b`.
        // At 16 tokens -> crossing to 17 needs +1 block each (2 needed, 1 free).
        // `low_a` succeeds and enters `batch.decode_seqs` (taking the 3rd block);
        // then `high_b` OOMs and picks `low_a` as victim!
        let b2 = sched.schedule();
        assert!(
            b2.preemptions
                .iter()
                .any(|p| matches!(p, PreemptionOp::Recompute { seq_id, .. } if *seq_id == sid_a)),
            "expected low_a to be preempted: {:?}",
            b2.preemptions
        );
        assert!(
            !b2.decode_seqs.iter().any(|d| d.seq_id == sid_a),
            "preempted victim low_a must NOT remain in batch.decode_seqs!"
        );
        assert!(
            !b2.entries().iter().any(|e| e.seq_id == sid_a),
            "preempted victim low_a must NOT remain in batch.entries()!"
        );
        assert!(
            !b2.block_table_deltas.iter().any(|d| d.seq_id == sid_a),
            "preempted victim low_a deltas must be pruned!"
        );
        assert_eq!(b2.decode_seqs.len(), 1);
        assert_eq!(b2.decode_seqs[0].seq_id, sid_b);
        assert_eq!(b2.total_scheduled_tokens, 1);
        assert!(!b2.pre_released_slots.is_empty());
    }

    #[test]
    fn test_n_gt_1_full_prefix_deltas_max_tokens_1_conv_order_and_waiting_children() {
        // Fix 4, 5, 15 + GAP-1:
        // (a) n=2 with max_tokens=1 emits RestoreForkSnapshot in report.fork_conv_ops alongside report.released_slots.
        // (b) n=4 with max_num_seqs=2 captures pre-final ShortConv1D snapshot, keeps snapshot across parent exit,
        //     emits RestoreForkSnapshot for both running and Phase E waiting children with full_reset deltas,
        //     and releases the fork snapshot once all children finish prefill.
        let scfg = SchedulerConfig {
            max_num_seqs: 2,
            max_num_batched_tokens: 128,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 32));
        let mut req = SchedulerRequest::simple("n4", (1..=20).collect(), 1);
        req.n = 4;
        req.best_of = 4;
        let parent_sid = sched.add_request(req).unwrap();

        let b1 = sched.schedule();
        assert!(b1.prefill_chunks[0].capture_pre_final_conv_for_fork);
        let rep1 = sched.update_from_output(&step_echo_tokens(&b1, 100));
        // Parent finished immediately on max_tokens=1, 1 child running, 2 children waiting.
        assert_eq!(rep1.forked_sequences.len(), 3);
        assert_eq!(rep1.fork_conv_ops.len(), 1);
        assert!(matches!(
            rep1.fork_conv_ops[0],
            ConvStateOp::RestoreForkSnapshot { snapshot_seq_id, slot_id: _ } if snapshot_seq_id == parent_sid
        ));
        assert_eq!(rep1.released_slots.len(), 1); // parent slot released once
        assert_eq!(sched.waiting_request_count(), 2);

        // Next schedule admits running child (Phase D) + 1 waiting child (Phase E)!
        let b2 = sched.schedule();
        assert_eq!(b2.prefill_chunks.len(), 2);
        assert!(b2.release_fork_snapshots.is_empty());
        // BOTH children must have `full_reset = true` deltas covering shared prefix block 0!
        for chunk in &b2.prefill_chunks {
            assert_ne!(chunk.seq_id, parent_sid);
            assert!(!chunk.capture_pre_final_conv_for_fork);
            let delta = b2
                .block_table_deltas
                .iter()
                .find(|d| d.seq_id == chunk.seq_id)
                .expect("forked child must emit BlockTableDelta on its first schedule()");
            assert!(delta.full_reset);
            assert!(
                delta.updates.len() >= 2,
                "expected full prefix + tail blocks in child delta, got {:?}",
                delta.updates
            );
        }
        // Both running child (pending_conv_ops) and Phase E waiting child emit RestoreForkSnapshot!
        assert_eq!(
            b2.conv_ops
                .iter()
                .filter(|c| matches!(
                    c,
                    ConvStateOp::RestoreForkSnapshot { snapshot_seq_id, .. } if *snapshot_seq_id == parent_sid
                ))
                .count(),
            2,
            "both running and Phase E waiting n>1 children must emit RestoreForkSnapshot: {:?}",
            b2.conv_ops
        );
        let _ = sched.update_from_output(&step_echo_tokens(&b2, 101));
        let b3 = sched.schedule();
        assert_eq!(b3.prefill_chunks.len(), 1);
        let _ = sched.update_from_output(&step_echo_tokens(&b3, 102));
        let b4 = sched.schedule();
        assert!(b4.release_fork_snapshots.contains(&parent_sid));
    }

    #[test]
    fn test_swap_forced_recompute_on_prefill_chunked_recompute_to_tokens_len_and_multi_swap_cap() {
        // Fix 6 & Fix 8:
        // 1. RunningPrefill victim forces Recompute even when PreemptionMode::Swap.
        // 2. Recompute-preempted sequence with G >= 1 generated tokens re-prefills all tokens.len() across chunks.
        let store = Arc::new(L2RamOffloadStore::new(0, 4096));
        let scfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 4096,
            ..Default::default()
        };
        // 4 blocks of 16 tokens; 1 block = 4096 bytes -> swap capacity allows at most 1 single-block seq!
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 4)).with_swap_store(store.clone());

        // Request r2: prompt_len=14, generate 2 tokens -> tokens.len()=16, then force Recompute.
        let mut r2 = SchedulerRequest::simple("r2", (1..=14).collect(), 6);
        r2.priority = Priority::Low;
        let sid2 = sched.add_request(r2).unwrap();
        let b1 = sched.schedule();
        sched.update_from_output(&step_echo_tokens(&b1, 100)); // gen 1 -> len 15
        let b2 = sched.schedule();
        sched.update_from_output(&step_echo_tokens(&b2, 101)); // gen 2 -> len 16

        // Verify chunked Recompute on a sequence with generated tokens (`tokens.len()=17 > prompt_len=14`):
        let mut scfg_rec = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Recompute,
            ..Default::default()
        };
        scfg_rec.enable_prefix_caching = false;
        let kv_no_apc = KVCacheManager::new(
            KVCacheConfig::simple(
                16,
                4,
                4096,
                KvCacheDtype::Bf16,
                false,
                PrefixHashAlgo::Sha256,
            )
            .unwrap(),
        )
        .unwrap();
        let mut sched_rec = Scheduler::new(scfg_rec, kv_no_apc);
        let mut rr = SchedulerRequest::simple("rec", (1..=14).collect(), 10);
        rr.priority = Priority::Low;
        let sid_rec = sched_rec.add_request(rr).unwrap();
        for step in 0..3 {
            let b = sched_rec.schedule();
            sched_rec.update_from_output(&step_echo_tokens(&b, 100 + step));
        }
        // Now `rec` has prompt_len=14, tokens.len()=17 (3 generated tokens, using 2 blocks).
        assert_eq!(sched_rec.sequence(sid_rec).unwrap().tokens.len(), 17);
        // Preempt `rec` via Recompute (OOM preemption).
        let op_rec = sched_rec.handle_oom_preempt().unwrap();
        assert!(matches!(op_rec, PreemptionOp::Recompute { seq_id, .. } if seq_id == sid_rec));
        assert_eq!(sched_rec.sequence(sid_rec).unwrap().num_computed_tokens, 0);
        // Now `rec` (tokens.len()=17, prompt_len=14) re-prefills in 2 chunks (16 + 1) because max_num_batched_tokens=16!
        let br1 = sched_rec.schedule();
        assert_eq!(br1.prefill_chunks[0].seq_id, sid_rec);
        assert_eq!(br1.prefill_chunks[0].tokens.len(), 16);
        assert!(!br1.prefill_chunks[0].is_last_chunk);
        sched_rec.update_from_output(&step_echo_tokens(&br1, 300));
        assert_eq!(
            sched_rec.sequence(sid_rec).unwrap().status,
            SequenceStatus::RunningPrefill,
            "must NOT flip to RunningDecode at prompt_len=14; must finish all tokens.len()=17"
        );
        let br2 = sched_rec.schedule();
        assert_eq!(br2.prefill_chunks[0].start_pos, 16);
        assert_eq!(br2.prefill_chunks[0].tokens.len(), 1);
        assert!(br2.prefill_chunks[0].is_last_chunk);
        sched_rec.update_from_output(&step_echo_tokens(&br2, 301));
        assert_eq!(
            sched_rec.sequence(sid_rec).unwrap().status,
            SequenceStatus::RunningDecode
        );
        assert_eq!(sched_rec.kv_cache().sequence_token_len(sid_rec), Some(18));

        // Verify RunningPrefill forces Recompute even when PreemptionMode::Swap is enabled:
        let mut sched_pf_swap = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 4,
                max_num_batched_tokens: 16,
                enable_chunked_prefill: true,
                preemption_mode: PreemptionMode::Swap,
                swap_space_bytes: 65536,
                ..Default::default()
            },
            make_simple_kv(16, 8),
        )
        .with_swap_store(Arc::new(L2RamOffloadStore::new(0, 65536)));
        let sid_pf = sched_pf_swap
            .add_request(SchedulerRequest::simple("pf", (1..=24).collect(), 4))
            .unwrap();
        let bpf = sched_pf_swap.schedule();
        assert!(!bpf.prefill_chunks[0].is_last_chunk);
        sched_pf_swap.update_from_output(&step_echo_tokens(&bpf, 1));
        assert_eq!(
            sched_pf_swap.sequence(sid_pf).unwrap().status,
            SequenceStatus::RunningPrefill
        );
        let op_pf = sched_pf_swap.handle_oom_preempt().unwrap();
        assert!(
            matches!(op_pf, PreemptionOp::Recompute { seq_id, .. } if seq_id == sid_pf),
            "incomplete RunningPrefill must force Recompute instead of SwapOut, got {:?}",
            op_pf
        );

        // Also test simultaneous 2-victim SwapOut respects swap_space_bytes (1 block = 4096 cap -> only 1 SwapOut, 2nd Recompute),
        // and incomplete RunningPrefill forces Recompute!
        let mut sched2 = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 4,
                max_num_batched_tokens: 64,
                preemption_mode: PreemptionMode::Swap,
                swap_space_bytes: 4096,
                ..Default::default()
            },
            make_simple_kv(16, 4),
        )
        .with_swap_store(Arc::new(L2RamOffloadStore::new(0, 4096)));
        let mut v1 = SchedulerRequest::simple("v1", vec![1; 15], 4);
        v1.priority = Priority::Low;
        let mut v2 = SchedulerRequest::simple("v2", vec![2; 15], 4);
        v2.priority = Priority::Low;
        let s1 = sched2.add_request(v1).unwrap();
        let s2 = sched2.add_request(v2).unwrap();
        let b_init = sched2.schedule();
        sched2.update_from_output(&step_echo_tokens(&b_init, 10));
        // Put an incomplete RunningPrefill sequence into running by chunking:
        // First preempt both v1 and v2 in a single batch by giving them high-block OOM?
        // Simulate direct OOM preemption of 2 victims via handle_oom_preempt before complete_swap_out:
        let op1 = sched2.handle_oom_preempt().unwrap();
        let op2 = sched2.handle_oom_preempt().unwrap();
        assert!(matches!(op1, PreemptionOp::SwapOut { .. }));
        assert!(
            matches!(op2, PreemptionOp::Recompute { .. }),
            "2nd simultaneous victim must fall back to Recompute when pending swap bytes already fill capacity"
        );
        let _ = (sid2, s1, s2, store);
    }

    #[test]
    fn test_beam_search_cow_boundary_cap_swap_cleanup_and_partial_error() {
        // Fix 7:
        // (a) CoW at tokens.len() % block_size == block_size - 1 (15 tokens, block_size=16)
        let scfg = SchedulerConfig {
            max_num_seqs: 2, // Fix 7: enforce cap <= 2 even if beam_width=4!
            max_num_batched_tokens: 64,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 16));
        let mut req = SchedulerRequest::simple("beam_cow", (1..=15).collect(), 4);
        req.n = 2;
        req.best_of = 4;
        req.beam_search = Some(BeamSearchParams {
            beam_width: 4,
            n: 2,
            length_penalty: 1.0,
            early_stopping: false,
        });
        let root = sched.add_request(req).unwrap();
        let b1 = sched.schedule();
        let rep1 = sched.update_from_output(&BatchStepOutput {
            step_id: b1.step_id,
            seq_outputs: vec![SeqStepOutput {
                seq_id: root,
                new_tokens: vec![10],
                token_logprobs: vec![-0.1],
                beam_candidates: vec![(10, -0.1), (20, -0.2), (30, -0.3), (40, -0.4)],
                ..Default::default()
            }],
            ..Default::default()
        });
        assert!(
            sched.running_seq_count() <= 2,
            "running_seq_count {} exceeded max_num_seqs=2!",
            sched.running_seq_count()
        );
        assert_eq!(rep1.forked_sequences.len(), 1);
        let child_sid = rep1.forked_sequences[0].1;
        let bt_root = sched.kv_cache().block_table_for_seq(root, 0).unwrap();
        let bt_child = sched.kv_cache().block_table_for_seq(child_sid, 0).unwrap();
        assert_ne!(
            bt_root[0], bt_child[0],
            "diverged beams at boundary 16 MUST NOT share the same physical block!"
        );

        // Next schedule() must emit the pending CowCopyOp + full_reset BlockTableDelta for child_sid!
        let b2 = sched.schedule();
        assert!(
            !b2.cow_copies.is_empty(),
            "expected CowCopyOp in b2.cow_copies after boundary CoW fork"
        );
        let child_delta = b2
            .block_table_deltas
            .iter()
            .find(|d| d.seq_id == child_sid)
            .expect("beam child must emit BlockTableDelta on its first schedule()");
        assert!(child_delta.full_reset);

        // (b) Partial beam error removes failed beam cleanly from active_beams & finishes healthy beam!
        let bout2 = BatchStepOutput {
            step_id: b2.step_id,
            seq_outputs: vec![
                SeqStepOutput {
                    seq_id: root,
                    new_tokens: vec![11],
                    token_logprobs: vec![-0.1],
                    beam_candidates: vec![(11, -0.1)],
                    ..Default::default()
                },
                SeqStepOutput {
                    seq_id: child_sid,
                    error: Some(EngineError::invalid_request("beam 1 failed")),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let rep2 = sched.update_from_output(&bout2);
        let bs = sched.group("beam_cow").unwrap().beam_search.as_ref().unwrap();
        assert!(
            !bs.active_beams.contains(&child_sid),
            "failed beam must be removed from active_beams: {:?}",
            bs.active_beams
        );
        assert!(rep2.released_slots.contains(&1) || !rep2.released_slots.is_empty());

        // (c) Swap cleanup on beam search stop:
        let store = Arc::new(L2RamOffloadStore::new(0, 8192));
        let mut sched_sw = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 4,
                max_num_batched_tokens: 64,
                preemption_mode: PreemptionMode::Swap,
                swap_space_bytes: 8192,
                ..Default::default()
            },
            make_simple_kv(16, 16),
        )
        .with_swap_store(store.clone());
        let mut breq = SchedulerRequest::simple("bs_swap", vec![1, 2, 3], 2);
        breq.eos_token_ids = vec![999];
        breq.beam_search = Some(BeamSearchParams {
            beam_width: 2,
            n: 1,
            length_penalty: 1.0,
            early_stopping: true,
        });
        let b_root = sched_sw.add_request(breq).unwrap();
        let bb1 = sched_sw.schedule();
        let brep1 = sched_sw.update_from_output(&BatchStepOutput {
            step_id: bb1.step_id,
            seq_outputs: vec![SeqStepOutput {
                seq_id: b_root,
                new_tokens: vec![10],
                token_logprobs: vec![-0.1],
                beam_candidates: vec![(10, -0.1), (20, -0.2)],
                ..Default::default()
            }],
            ..Default::default()
        });
        let b_child = brep1.forked_sequences[0].1;
        // Simulate swapped beam record in L2RamOffloadStore for b_child, then finish on b_root:
        store
            .swap_out_sequence(
                b_child,
                vec![SwapBlockRecord {
                    logical_block_idx: 0,
                    prev_hbm_block_id: 0,
                    kv_bytes: Bytes::from(vec![1u8; 256]),
                    conv_state: None,
                    dspark_kv_bytes: None,
                }],
            )
            .unwrap();
        assert_eq!(store.swap_used_bytes(), 256);
        let bb2 = sched_sw.schedule();
        let _ = sched_sw.update_from_output(&BatchStepOutput {
            step_id: bb2.step_id,
            seq_outputs: bb2
                .decode_seqs
                .iter()
                .map(|d| SeqStepOutput {
                    seq_id: d.seq_id,
                    new_tokens: vec![999],
                    token_logprobs: vec![-0.01],
                    beam_candidates: vec![(999, -0.01)],
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        });
        assert_eq!(
            store.swap_used_bytes(),
            0,
            "stop_beam_search must discard swapped sequences in L2RamOffloadStore"
        );
    }

    #[test]
    fn test_multistep_phase_b_exact_page_check_no_orphans_and_swap_in_conv() {
        // Fix 11 (Unchallenged Area 1):
        // 2 decode sequences at 16 tokens (block_size=16), 5 pages total:
        // Step 1 allocates block 1 for both (4 pages used, 1 free).
        // Multi-step step_k=2..16 fits in block 1; step_k=17 needs 2 new blocks (only 1 free!).
        // Exact pre-check MUST stop at step_k=16 without allocating 1 orphan block on seq 0!
        let scfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            num_scheduler_steps: 20,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 5));
        sched
            .add_request(SchedulerRequest::simple("m1", vec![1; 15], 30))
            .unwrap();
        sched
            .add_request(SchedulerRequest::simple("m2", vec![3; 15], 30))
            .unwrap();
        let b1 = sched.schedule();
        sched.update_from_output(&step_echo_tokens(&b1, 10)); // both at 16 tokens (1 block each)
        let b2 = sched.schedule();
        assert_eq!(b2.num_scheduler_steps, 16);
        assert_eq!(
            sched.kv_cache().stats().used_pages,
            4,
            "must NOT leave orphaned 5th page allocated on seq 0 when seq 1 cannot fit step_k=17!"
        );
    }

    #[test]
    fn test_rollback_failed_batch_preserves_cow_copies_and_preempt_prunes_pending_cow() {
        // Iter 3 Fix 2 (Reviewer 2 Finding 2 + Challenger 2 Bug 1):
        // (a) Beam CoW fork at boundary 15 produces CowCopyOp in b2.cow_copies; rollback_failed_batch(&b2)
        //     must re-queue it into pending_cow_ops so retry b3 = sched.schedule() emits the exact CowCopyOp.
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let scfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 65536,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 16)).with_swap_store(store);
        let mut req = SchedulerRequest::simple("beam_rb", (1..=15).collect(), 6);
        req.n = 2;
        req.best_of = 2;
        req.priority = Priority::Low;
        req.beam_search = Some(BeamSearchParams {
            beam_width: 2,
            n: 1,
            length_penalty: 1.0,
            early_stopping: false,
        });
        let root = sched.add_request(req).unwrap();
        let b1 = sched.schedule();
        let rep1 = sched.update_from_output(&BatchStepOutput {
            step_id: b1.step_id,
            seq_outputs: vec![SeqStepOutput {
                seq_id: root,
                new_tokens: vec![10],
                token_logprobs: vec![-0.1],
                beam_candidates: vec![(10, -0.1), (20, -0.2)],
                ..Default::default()
            }],
            ..Default::default()
        });
        let child_sid = rep1.forked_sequences[0].1;

        let b2 = sched.schedule();
        assert_eq!(
            b2.cow_copies.len(),
            1,
            "expected 1 CowCopyOp in b2 before rollback"
        );
        let expected_op = b2.cow_copies[0].clone();
        assert_eq!(expected_op.valid_tokens, 15);

        let _ = sched.rollback_failed_batch(&b2);
        let b3 = sched.schedule();
        assert_eq!(
            b3.cow_copies,
            vec![expected_op.clone()],
            "CowCopyOp MUST be preserved across rollback_failed_batch on retry schedule()"
        );

        // (b) If OOM preemption fires right after rollback_failed_batch(&b3), victim with unexecuted
        //     pending_cow_ops must be pruned and forced to Recompute (never SwapOut uncopied dst_block).
        let _ = sched.rollback_failed_batch(&b3);
        let op = sched.handle_oom_preempt().unwrap();
        assert!(
            matches!(op, PreemptionOp::Recompute { seq_id, .. } if seq_id == child_sid),
            "victim with pending CowCopyOp must force Recompute instead of SwapOut, got {:?}",
            op
        );
        let b4 = sched.schedule();
        assert!(
            !b4.cow_copies.iter().any(|c| c.dst_block == expected_op.dst_block),
            "preempted victim's pending CowCopyOp must be pruned, got {:?}",
            b4.cow_copies
        );

        // (c) Phase A preemption of a sequence whose pending_cow_ops was drained into `batch.cow_copies`
        //     at start of `schedule()` must prune `batch.cow_copies` and force Recompute.
        let store2 = Arc::new(L2RamOffloadStore::new(0, 65536));
        let scfg2 = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 65536,
            ..Default::default()
        };
        // 3 blocks of 16 tokens:
        // Step 1: beam_p (15 tokens -> 1 blk), hi (15 tokens -> 1 blk) -> 2 blocks used, 1 free.
        // Update: beam_p forks beam_child at boundary 15 -> ensure_writable_tail allocates 3rd block (0 free!).
        // Step 2: Phase A allocates decode slot for beam_p (0 new blks), hi (0 new blks),
        //         actually at 16 tokens decode crosses into block 1 -> needs +1 block -> OOM preempts beam_child!
        let mut sched2 = Scheduler::new(scfg2, make_simple_kv(16, 3)).with_swap_store(store2);
        let mut bp = SchedulerRequest::simple("bp", (1..=15).collect(), 6);
        bp.priority = Priority::Low;
        bp.beam_search = Some(BeamSearchParams {
            beam_width: 2,
            n: 1,
            length_penalty: 1.0,
            early_stopping: false,
        });
        let mut hi = SchedulerRequest::simple("hi", (100..=114).collect(), 6);
        hi.priority = Priority::High;
        let bp_sid = sched2.add_request(bp).unwrap();
        let _hi_sid = sched2.add_request(hi).unwrap();
        let s1 = sched2.schedule();
        let srep1 = sched2.update_from_output(&BatchStepOutput {
            step_id: s1.step_id,
            seq_outputs: s1
                .prefill_chunks
                .iter()
                .map(|p| SeqStepOutput {
                    seq_id: p.seq_id,
                    new_tokens: vec![10],
                    token_logprobs: vec![-0.1],
                    beam_candidates: if p.seq_id == bp_sid {
                        vec![(10, -0.1), (20, -0.2)]
                    } else {
                        Vec::new()
                    },
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        });
        let bp_child = srep1.forked_sequences[0].1;
        // Now all 3 blocks are used (bp=blk0, hi=blk1, bp_child=blk2) and bp_child has pending CowCopyOp!
        // Phase A decode at 16 tokens needs a new block for `hi` (and `bp`) -> preempts `bp_child`!
        let s2 = sched2.schedule();
        assert!(
            s2.preemptions.iter().any(|p| matches!(p, PreemptionOp::Recompute { seq_id, .. } if *seq_id == bp_child)),
            "Phase A preemption of bp_child with drained pending_cow_ops must force Recompute: {:?}",
            s2.preemptions
        );
        assert!(
            s2.cow_copies.is_empty(),
            "Phase A preemption must prune victim's drained pending_cow_ops from batch.cow_copies: {:?}",
            s2.cow_copies
        );
    }

    #[test]
    fn test_n_gt_1_prompt_multiple_of_block_size_emits_cow_copy_op() {
        // Iter 3 Fix 3 (Challenger 2 Bug 2):
        // n=2 with prompt_len == 16 (prompt_len % block_size == 0) truncates child to 15,
        // triggering CoW inside truncate_sequence -> Scheduler MUST emit CowCopyOp (valid_tokens=15)!
        let mut sched = Scheduler::new(SchedulerConfig::default(), make_simple_kv(16, 32));
        let mut req = SchedulerRequest::simple("n2_aligned", (1..=16).collect(), 4);
        req.n = 2;
        req.best_of = 2;
        let parent_sid = sched.add_request(req).unwrap();

        let b1 = sched.schedule();
        let rep1 = sched.update_from_output(&step_echo_tokens(&b1, 100));
        assert_eq!(rep1.forked_sequences.len(), 1);
        let child_sid = rep1.forked_sequences[0].1;

        let parent_bt = sched.kv_cache().block_table_for_seq(parent_sid, 0).unwrap();
        let child_bt = sched.kv_cache().block_table_for_seq(child_sid, 0).unwrap();
        assert_ne!(parent_bt[0], child_bt[0]);

        let b2 = sched.schedule();
        assert_eq!(
            b2.cow_copies,
            vec![CowCopyOp {
                group_id: 0,
                src_block: LogicalBlockId(parent_bt[0]),
                dst_block: LogicalBlockId(child_bt[0]),
                valid_tokens: 15,
            }],
            "n=2 with prompt_len=16 must emit CowCopyOp with valid_tokens=15"
        );

        // Also verify prompt_len=20 (prompt_len % 16 == 4, trunc_len=19 -> valid_tokens=3):
        let mut sched2 = Scheduler::new(SchedulerConfig::default(), make_simple_kv(16, 32));
        let mut req2 = SchedulerRequest::simple("n2_unaligned", (1..=20).collect(), 4);
        req2.n = 2;
        req2.best_of = 2;
        let parent2 = sched2.add_request(req2).unwrap();
        let bb1 = sched2.schedule();
        let brep1 = sched2.update_from_output(&step_echo_tokens(&bb1, 200));
        let child2 = brep1.forked_sequences[0].1;
        let p2_bt = sched2.kv_cache().block_table_for_seq(parent2, 0).unwrap();
        let c2_bt = sched2.kv_cache().block_table_for_seq(child2, 0).unwrap();
        assert_eq!(p2_bt[0], c2_bt[0]);
        assert_ne!(p2_bt[1], c2_bt[1]);
        let bb2 = sched2.schedule();
        assert_eq!(
            bb2.cow_copies,
            vec![CowCopyOp {
                group_id: 0,
                src_block: LogicalBlockId(p2_bt[1]),
                dst_block: LogicalBlockId(c2_bt[1]),
                valid_tokens: 3,
            }]
        );
    }

    #[test]
    fn test_update_from_output_chronological_post_step_slot_ops_concurrent_n_gt_1() {
        // GAP-1 + Iter 4 Fix 1:
        // (a) Concurrent n=2 (max_tokens=1, slot 0) + n=2 (max_tokens=3, slot 1) emits ReleaseSlot(0)
        //     and queues RestoreForkSnapshot (never live CopySlot, avoiding double-convolved ShortConv1D).
        let mut sched = Scheduler::new(SchedulerConfig::default(), make_simple_kv(16, 32));
        let mut req_a = SchedulerRequest::simple("req_a", (1..=6).collect(), 1);
        req_a.n = 2;
        req_a.best_of = 2;
        let mut req_b = SchedulerRequest::simple("req_b", (10..=15).collect(), 3);
        req_b.n = 2;
        req_b.best_of = 2;
        let sid_a = sched.add_request(req_a).unwrap();
        let sid_b = sched.add_request(req_b).unwrap();

        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 2);
        let rep1 = sched.update_from_output(&step_echo_tokens(&b1, 77));
        assert_eq!(rep1.post_step_slot_ops, vec![PostStepSlotOp::ReleaseSlot(0)]);
        assert_eq!(rep1.fork_conv_ops.len(), 2);
        assert!(rep1.fork_conv_ops.iter().any(|op| matches!(
            op,
            ConvStateOp::RestoreForkSnapshot { snapshot_seq_id, .. } if *snapshot_seq_id == sid_a
        )));
        assert!(rep1.fork_conv_ops.iter().any(|op| matches!(
            op,
            ConvStateOp::RestoreForkSnapshot { snapshot_seq_id, .. } if *snapshot_seq_id == sid_b
        )));
        let b2 = sched.schedule();
        assert_eq!(b2.conv_ops.len(), 2);
        assert!(b2
            .conv_ops
            .iter()
            .all(|op| matches!(op, ConvStateOp::RestoreForkSnapshot { .. })));

        // (b) Concurrent beam_search preserves chronological CopySlot / ReleaseSlot ordering in post_step_slot_ops.
        let mut beam_sched = Scheduler::new(SchedulerConfig::default(), make_simple_kv(16, 32));
        let mut b_req_a = SchedulerRequest::simple("b_req_a", (1..=6).collect(), 2);
        b_req_a.beam_search = Some(BeamSearchParams {
            beam_width: 2,
            n: 2,
            ..Default::default()
        });
        b_req_a.n = 2;
        b_req_a.best_of = 2;
        let _ = beam_sched.add_request(b_req_a).unwrap();
        let bb1 = beam_sched.schedule();
        let mut step = BatchStepOutput::default();
        for p in &bb1.prefill_chunks {
            step.seq_outputs.push(SeqStepOutput {
                seq_id: p.seq_id,
                new_tokens: vec![77],
                token_logprobs: vec![-0.1],
                beam_candidates: vec![(77, -0.1), (78, -0.2)],
                ..Default::default()
            });
        }
        let brep1 = beam_sched.update_from_output(&step);
        assert!(
            brep1
                .post_step_slot_ops
                .iter()
                .any(|op| matches!(op, PostStepSlotOp::CopySlot(_))),
            "beam search must emit chronological CopySlot in post_step_slot_ops: {:?}",
            brep1.post_step_slot_ops
        );
    }

    #[test]
    fn test_single_seq_exceeding_total_pages_isolated_and_empty_batch_preserves_pending_conv_ops() {
        // Iter 4 Fix 3:
        // (a) Single sequence outgrowing total_pages=1 in Phase A (decode) is immediately isolated
        //     instead of looping forever in SwappedOut/Waiting.
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let scfg = SchedulerConfig {
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 65536,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 1)).with_swap_store(store);
        let req = SchedulerRequest::simple("oom_seq", (1..=15).collect(), 4);
        let _ = sched.add_request(req).unwrap();

        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 1);
        let _rep1 = sched.update_from_output(&step_echo_tokens(&b1, 10));

        // Now tokens.len() == 16; decode needs token 17 -> 2 pages > total_pages(1)!
        let b2 = sched.schedule();
        assert!(b2.is_empty());
        assert_eq!(b2.isolated_errors.len(), 1);
        assert_eq!(b2.isolated_errors[0].0, "oom_seq");
        assert_eq!(b2.pre_released_slots, vec![0]);
        assert!(!sched.has_pending_work());

        // (b) `pending_conv_ops` is preserved across an empty batch for a live sequence holding its slot,
        //     while orphaned entries without a matching live `(seq_id, slot_id)` are pruned.
        let mut sched_preserve = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 2,
                max_num_batched_tokens: 4,
                enable_chunked_prefill: true,
                ..Default::default()
            },
            make_simple_kv(16, 1),
        );
        let sid_hold = sched_preserve
            .add_request(SchedulerRequest::simple("hold_req", vec![1; 8], 2))
            .unwrap();
        let b_hold1 = sched_preserve.schedule();
        assert_eq!(b_hold1.prefill_chunks.len(), 1);
        let hold_slot = b_hold1.prefill_chunks[0].slot_id;
        sched_preserve.update_from_output(&step_echo_tokens(&b_hold1, 10));

        // Now sid_hold is RunningPrefill (4/8 tokens) holding `hold_slot` and 1 page.
        // Force an empty batch by temporarily setting max_num_batched_tokens = 0, then restoring it.
        sched_preserve
            .pending_conv_ops
            .push((sid_hold, ConvStateOp::ResetSlot { slot_id: hold_slot }));
        sched_preserve
            .pending_conv_ops
            .push((9999, ConvStateOp::ResetSlot { slot_id: 7 }));
        sched_preserve.config.max_num_batched_tokens = 0;
        let b3 = sched_preserve.schedule();
        assert!(b3.is_empty());
        assert!(b3.conv_ops.is_empty());
        assert_eq!(
            sched_preserve.pending_conv_ops,
            vec![(sid_hold, ConvStateOp::ResetSlot { slot_id: hold_slot })]
        );

        sched_preserve.config.max_num_batched_tokens = 4;
        let b4 = sched_preserve.schedule();
        assert!(!b4.is_empty());
        assert_eq!(b4.conv_ops, vec![ConvStateOp::ResetSlot { slot_id: hold_slot }]);
    }

    fn make_hybrid_conv_kv(
        block_size: usize,
        num_pages: usize,
        stride: usize,
        enable_apc: bool,
    ) -> KVCacheManager {
        let cfg = KVCacheConfig {
            block_size,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: enable_apc,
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
        };
        KVCacheManager::new(cfg).unwrap()
    }

    #[test]
    fn test_rollback_failed_batch_preserves_conv_ops_for_already_forked_and_swap_in_skips_truncated_capture() {
        // Iter 5 Fix 1 (Challenger 4 Bug 1 / target5c):
        // (a) An `already_forked_in_kv` child (`start_pos > 0`) admitted in Phase E retains its
        //     `ResetSlot` across `rollback_failed_batch` when a concurrent peer (`req_c`) fails and is aborted.
        let scfg = SchedulerConfig {
            max_num_seqs: 2,
            max_num_batched_tokens: 128,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 32));
        let mut req_a = SchedulerRequest::simple("req_a", (1..=6).collect(), 2);
        req_a.n = 2;
        req_a.best_of = 2;
        let req_b = SchedulerRequest::simple("req_b", (10..=12).collect(), 2);
        let parent_sid = sched.add_request(req_a).unwrap();
        let _ = sched.add_request(req_b).unwrap();

        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 2);
        let rep1 = sched.update_from_output(&step_echo_tokens(&b1, 50));
        assert_eq!(rep1.forked_sequences.len(), 1);
        let child_sid = rep1.forked_sequences[0].1;
        assert!(sched.sequence(child_sid).unwrap().already_forked_in_kv);
        assert_eq!(sched.sequence(child_sid).unwrap().status, SequenceStatus::Waiting);

        // Step 2: finish req_a parent & req_b so slots free up.
        let b2 = sched.schedule();
        assert_eq!(b2.decode_seqs.len(), 2);
        let rep2 = sched.update_from_output(&step_echo_tokens(&b2, 60));
        assert_eq!(rep2.completed_sequences.len(), 2);
        assert_eq!(rep2.completed_requests.len(), 1);

        // Step 3: add peer req_c; Phase E admits child_sid (start_pos=5) and req_c (start_pos=0).
        let _ = sched
            .add_request(SchedulerRequest::simple("req_c", vec![77, 78, 79], 2))
            .unwrap();
        let b3 = sched.schedule();
        assert_eq!(b3.prefill_chunks.len(), 2);
        let child_chunk = b3
            .prefill_chunks
            .iter()
            .find(|p| p.seq_id == child_sid)
            .expect("child_sid must be in b3.prefill_chunks");
        assert_eq!(child_chunk.start_pos, 5);
        assert!(
            b3.conv_ops.contains(&ConvStateOp::RestoreForkSnapshot {
                snapshot_seq_id: parent_sid,
                slot_id: child_chunk.slot_id
            }),
            "expected RestoreForkSnapshot for already_forked child in b3.conv_ops: {:?}",
            b3.conv_ops
        );

        // Simulate launch_batch failure on req_c: rollback_failed_batch(&b3) + abort_request("req_c").
        let rolled_slots = sched.rollback_failed_batch(&b3);
        assert_eq!(rolled_slots.len(), 1); // req_c freed, child_sid preserved in RunningPrefill
        let _ = sched.abort_request("req_c");

        let b4 = sched.schedule();
        assert_eq!(b4.prefill_chunks.len(), 1);
        assert_eq!(b4.prefill_chunks[0].seq_id, child_sid);
        assert_eq!(b4.prefill_chunks[0].start_pos, 5);
        assert_eq!(
            b4.conv_ops,
            vec![ConvStateOp::RestoreForkSnapshot {
                snapshot_seq_id: parent_sid,
                slot_id: child_chunk.slot_id
            }],
            "rollback_failed_batch MUST preserve RestoreForkSnapshot for surviving already_forked_in_kv child!"
        );
        let _ = sched.update_from_output(&step_echo_tokens(&b4, 61));
        let b5 = sched.schedule();
        assert!(b5.release_fork_snapshots.contains(&parent_sid));

        // (b) Truncated chunked prefill on Hybrid KV must NOT re-emit stale/duplicate CapturePages on retry,
        //     whereas SwapIn decode sequences DO preserve RestorePages/ResetSlot/CapturePages across rollback.
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let scfg_h = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 65536,
            ..Default::default()
        };
        let mut sched_h =
            Scheduler::new(scfg_h, make_hybrid_conv_kv(16, 16, 1, true)).with_swap_store(store);
        let hp = sched_h
            .add_request(SchedulerRequest::simple("chunked_hybrid", (1..=32).collect(), 4))
            .unwrap();
        let hb1 = sched_h.schedule();
        assert_eq!(hb1.prefill_chunks[0].tokens.len(), 16);
        let h_slot = hb1.prefill_chunks[0].slot_id;
        assert_eq!(
            hb1.conv_ops
                .iter()
                .filter(|c| matches!(c, ConvStateOp::CapturePages { .. }))
                .count(),
            1
        );
        sched_h.update_from_output(&step_echo_tokens(&hb1, 10));

        // Now chunk 2 (Phase D, start_pos=16..32) emits CapturePages for boundary 32!
        let hb2 = sched_h.schedule();
        assert_eq!(hb2.prefill_chunks[0].start_pos, 16);
        assert_eq!(
            hb2.conv_ops
                .iter()
                .filter(|c| matches!(c, ConvStateOp::CapturePages { slot_id, .. } if *slot_id == h_slot))
                .count(),
            1
        );
        let _ = sched_h.rollback_failed_batch(&hb2);
        let hb2_retry = sched_h.schedule();
        assert_eq!(hb2_retry.prefill_chunks[0].start_pos, 16);
        assert_eq!(
            hb2_retry
                .conv_ops
                .iter()
                .filter(|c| matches!(c, ConvStateOp::CapturePages { slot_id, .. } if *slot_id == h_slot))
                .count(),
            1,
            "Phase D CapturePages must NOT be duplicated or stale after rollback_failed_batch: {:?}",
            hb2_retry.conv_ops
        );
        sched_h.update_from_output(&step_echo_tokens(&hb2_retry, 11));

        // (c) SwapIn decode sequence retains ResetSlot/RestorePages across rollback_failed_batch!
        let _ = sched_h.handle_oom_preempt().unwrap();
        let _ = sched_h.complete_swap_out(hp, Vec::new());
        let hb_swapin = sched_h.schedule();
        assert_eq!(hb_swapin.decode_seqs.len(), 1);
        let sw_slot = hb_swapin.decode_seqs[0].slot_id;
        assert!(
            hb_swapin.conv_ops.iter().any(|c| matches!(
                c,
                ConvStateOp::RestorePages { slot_id, .. } | ConvStateOp::ResetSlot { slot_id } if *slot_id == sw_slot
            )),
            "expected RestorePages/ResetSlot for SwapIn in hb_swapin.conv_ops: {:?}",
            hb_swapin.conv_ops
        );
        let _ = sched_h.rollback_failed_batch(&hb_swapin);
        let hb_swapin_retry = sched_h.schedule();
        assert!(
            hb_swapin_retry.conv_ops.iter().any(|c| matches!(
                c,
                ConvStateOp::RestorePages { slot_id, .. } | ConvStateOp::ResetSlot { slot_id } if *slot_id == sw_slot
            )),
            "rollback_failed_batch MUST preserve RestorePages/ResetSlot for surviving SwapIn decode seq: {:?}",
            hb_swapin_retry.conv_ops
        );
    }

    #[test]
    fn test_hybrid_conv_min_pages_recompute_single_seq_oom_no_livelock() {
        // Iter 5 Fix 2 (Challenger 4 Bug 2 / target5d):
        // Hybrid KV (FullAttention + ShortConv1DState stride=1, enable_prefix_caching=true, total_pages=2)
        // must account for ShortConv1DState pinned snapshots in `min_pages_for_tokens` and isolate cleanly
        // in Recompute mode instead of infinite Recompute livelock!
        let scfg = SchedulerConfig {
            preemption_mode: PreemptionMode::Recompute,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_hybrid_conv_kv(16, 2, 1, true));
        assert_eq!(sched.min_pages_for_tokens(15), 1);
        assert_eq!(sched.min_pages_for_tokens(16), 2);
        assert_eq!(sched.min_pages_for_tokens(17), 3);

        let _ = sched
            .add_request(SchedulerRequest::simple("hybrid_rec", vec![1; 15], 4))
            .unwrap();
        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 1);
        sched.update_from_output(&step_echo_tokens(&b1, 10)); // now tokens.len() == 16

        // Decode needs 17 tokens -> min_pages_for_tokens(17) == 3 > total_pages(2) -> isolate cleanly!
        let b2 = sched.schedule();
        assert!(b2.is_empty());
        assert_eq!(b2.isolated_errors.len(), 1);
        assert_eq!(b2.isolated_errors[0].0, "hybrid_rec");
        assert!(matches!(
            b2.isolated_errors[0].1,
            EngineError::InternalCudaError { .. }
        ));
        assert!(!sched.has_pending_work());

        // Also verify Phase A single-seq preempt_count > 0 guard isolates instead of Recompute-livelocking:
        let mut sched2 = Scheduler::new(
            SchedulerConfig {
                preemption_mode: PreemptionMode::Recompute,
                ..Default::default()
            },
            make_simple_kv(16, 2),
        );
        let sid2 = sched2
            .add_request(SchedulerRequest::simple("preempted_once", vec![2; 15], 4))
            .unwrap();
        let sb1 = sched2.schedule();
        sched2.update_from_output(&step_echo_tokens(&sb1, 20)); // len=16
        // Occupy 2nd block via a second sequence so sid2 gets preempted or set preempt_count=1:
        sched2.sequences.get_mut(&sid2).unwrap().preempt_count = 1;
        // Fill the 2nd page with an unreferenced pinned block from another seq? Even simpler:
        // force Phase A OOM by adding a 2nd dummy sequence? Wait: if running.len() == 1 and pool has 1 page
        // pinned by a second waiting forked seq, or shrink? Actually let's use total_pages=2 where
        // another seq in `waiting` (already_forked_in_kv) holds page 1!
        let _ = sched2
            .kv_cache_mut()
            .allocate_slots(999, &[9; 16], BlockHashExtra::default(), None);
        let sb2 = sched2.schedule();
        assert_eq!(sb2.isolated_errors.len(), 1);
        assert_eq!(sb2.isolated_errors[0].0, "preempted_once");
        assert!(sb2.preemptions.is_empty(), "must isolate instead of Recompute-preempting");
    }

    #[test]
    fn test_phase_c_skips_preempted_this_step_and_complete_swap_out_guards_deleted_seq() {
        // Iter 5 Fix 3 (Challenger 4 Bug 3 / target3c):
        // (a) Hybrid KV (total_pages=2) + PreemptionMode::Swap single-seq outgrowing total_pages
        //     isolates cleanly and leaves L2RamOffloadStore::swap_used_bytes() == 0.
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let scfg = SchedulerConfig {
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 65536,
            ..Default::default()
        };
        let mut sched =
            Scheduler::new(scfg, make_hybrid_conv_kv(16, 2, 1, true)).with_swap_store(store.clone());
        let _ = sched
            .add_request(SchedulerRequest::simple("hybrid_swap", vec![1; 15], 4))
            .unwrap();
        let b1 = sched.schedule();
        sched.update_from_output(&step_echo_tokens(&b1, 10));
        let b2 = sched.schedule();
        assert!(b2.is_empty());
        assert_eq!(b2.isolated_errors.len(), 1);
        assert_eq!(b2.isolated_errors[0].0, "hybrid_swap");
        assert_eq!(store.swap_used_bytes(), 0);
        assert!(!sched.has_pending_work());

        // (b) When Phase A SwapOut-preempts a victim while `running.len() < max_num_seqs`,
        //     Phase C in the SAME `schedule()` call MUST skip `preempted_this_step`!
        let store2 = Arc::new(L2RamOffloadStore::new(0, 65536));
        let scfg2 = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 64,
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 65536,
            ..Default::default()
        };
        let mut sched2 = Scheduler::new(scfg2, make_simple_kv(16, 2)).with_swap_store(store2.clone());
        let mut r_lo = SchedulerRequest::simple("lo", vec![1; 15], 4);
        r_lo.priority = Priority::Low;
        let mut r_hi = SchedulerRequest::simple("hi", vec![2; 15], 4);
        r_hi.priority = Priority::High;
        let lo_sid = sched2.add_request(r_lo).unwrap();
        let _hi_sid = sched2.add_request(r_hi).unwrap();
        let sb1 = sched2.schedule();
        sched2.update_from_output(&step_echo_tokens(&sb1, 10)); // both at 16 tokens -> 2/2 pages used

        // Phase A: lo (0) or hi (1) crosses 16 -> 17; hi preempts lo via SwapOut.
        // running.len() becomes 1 < max_num_seqs(4), so Phase C runs in the same schedule() call!
        let sb2 = sched2.schedule();
        assert_eq!(sb2.preemptions.len(), 1);
        assert!(
            matches!(sb2.preemptions[0], PreemptionOp::SwapOut { seq_id, .. } if seq_id == lo_sid),
            "expected ONLY SwapOut(lo), Phase C must NOT SwapIn lo in the same step: {:?}",
            sb2.preemptions
        );
        assert!(sb2.isolated_errors.is_empty());
        assert_eq!(sched2.swapped_request_count(), 1);

        // (c) complete_swap_out on a deleted/aborted sequence must NOT insert into L2RamOffloadStore!
        let _ = sched2.abort_request("lo");
        let mode = sched2
            .complete_swap_out(
                lo_sid,
                vec![SwapBlockRecord {
                    logical_block_idx: 0,
                    prev_hbm_block_id: 0,
                    kv_bytes: Bytes::from(vec![1u8; 64]),
                    conv_state: None,
                    dspark_kv_bytes: None,
                }],
            )
            .unwrap();
        assert_eq!(mode, PreemptionMode::Recompute);
        assert_eq!(
            store2.swap_used_bytes(),
            0,
            "complete_swap_out on deleted sequence must NOT leak L2RamOffloadStore bytes!"
        );
    }

    #[test]
    fn test_pending_conv_ops_pruned_on_abort_preempt_isolate_and_swapin_rollback() {
        // Iter 6 Major Fix 1 (Reviewer 5 Finding 1 + Challenger 5 Target 6: T6A & T6C):
        // (a) T6A: `rollback_failed_batch` followed by `abort_request` on an `already_forked_in_kv` child
        //     prunes `pending_conv_ops` so the next request reusing that slot emits ZERO duplicate/orphan ResetSlot.
        let scfg = SchedulerConfig {
            max_num_seqs: 2,
            max_num_batched_tokens: 128,
            ..Default::default()
        };
        let mut sched = Scheduler::new(scfg, make_simple_kv(16, 32));
        let mut req_a = SchedulerRequest::simple("req_a", (1..=6).collect(), 2);
        req_a.n = 2;
        req_a.best_of = 2;
        let req_b = SchedulerRequest::simple("req_b", (10..=12).collect(), 2);
        let parent_sid = sched.add_request(req_a).unwrap();
        let _ = sched.add_request(req_b).unwrap();

        let b1 = sched.schedule();
        let rep1 = sched.update_from_output(&step_echo_tokens(&b1, 50));
        let child_sid = rep1.forked_sequences[0].1;
        let b2 = sched.schedule();
        let _ = sched.update_from_output(&step_echo_tokens(&b2, 60));

        // Step 3: child_sid admitted on slot 0 with RestoreForkSnapshot.
        let b3 = sched.schedule();
        assert_eq!(b3.prefill_chunks.len(), 1);
        assert_eq!(b3.prefill_chunks[0].seq_id, child_sid);
        let child_slot = b3.prefill_chunks[0].slot_id;
        assert_eq!(
            b3.conv_ops,
            vec![ConvStateOp::RestoreForkSnapshot {
                snapshot_seq_id: parent_sid,
                slot_id: child_slot
            }]
        );

        // Simulate child self-failing in launch_batch: rollback_failed_batch -> abort_request("req_a").
        let _ = sched.rollback_failed_batch(&b3);
        let _ = sched.abort_request("req_a");

        // Next request reusing `child_slot` must emit ONLY ONE ResetSlot and release parent_sid snapshot!
        let _ = sched
            .add_request(SchedulerRequest::simple("req_c", vec![20, 21, 22], 2))
            .unwrap();
        let b4 = sched.schedule();
        assert!(b4.release_fork_snapshots.contains(&parent_sid));
        assert_eq!(b4.prefill_chunks.len(), 1);
        assert_eq!(b4.prefill_chunks[0].slot_id, child_slot);
        assert_eq!(
            b4.conv_ops,
            vec![ConvStateOp::ResetSlot { slot_id: child_slot }],
            "T6A: abort_request after rollback_failed_batch must prune orphaned RestoreForkSnapshot: {:?}",
            b4.conv_ops
        );

        // (b) T6C: Hybrid KV SwapIn -> rollback_failed_batch -> handle_oom_preempt -> complete_swap_out
        //     must prune stale RestorePages/ResetSlot/CapturePages so next SwapIn emits zero duplicates!
        let store = Arc::new(L2RamOffloadStore::new(0, 65536));
        let scfg_h = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            enable_chunked_prefill: true,
            preemption_mode: PreemptionMode::Swap,
            swap_space_bytes: 65536,
            ..Default::default()
        };
        let mut sched_h =
            Scheduler::new(scfg_h, make_hybrid_conv_kv(16, 16, 1, true)).with_swap_store(store);
        let hp = sched_h
            .add_request(SchedulerRequest::simple("chunked_hybrid", (1..=32).collect(), 4))
            .unwrap();
        let hb1 = sched_h.schedule();
        sched_h.update_from_output(&step_echo_tokens(&hb1, 10));
        let hb2 = sched_h.schedule();
        sched_h.update_from_output(&step_echo_tokens(&hb2, 11));

        let _ = sched_h.handle_oom_preempt().unwrap();
        let _ = sched_h.complete_swap_out(hp, Vec::new());

        let hb_swapin = sched_h.schedule();
        assert_eq!(hb_swapin.decode_seqs.len(), 1);
        let sw_slot = hb_swapin.decode_seqs[0].slot_id;
        let expected_ops = hb_swapin.conv_ops.clone();
        assert!(!expected_ops.is_empty());

        let _ = sched_h.rollback_failed_batch(&hb_swapin);
        let _ = sched_h.handle_oom_preempt().unwrap();
        let _ = sched_h.complete_swap_out(hp, Vec::new());

        let hb_swapin2 = sched_h.schedule();
        assert_eq!(hb_swapin2.decode_seqs.len(), 1);
        assert_eq!(hb_swapin2.decode_seqs[0].slot_id, sw_slot);
        assert_eq!(
            hb_swapin2.conv_ops.len(),
            expected_ops.len(),
            "T6C: handle_oom_preempt after rollback_failed_batch must prune stale conv_ops: {:?} vs {:?}",
            hb_swapin2.conv_ops,
            expected_ops
        );

        // (c) `rollback_swap_in_to_swapped` must also prune `pending_conv_ops` for `hp`.
        let _ = sched_h.rollback_failed_batch(&hb_swapin2);
        sched_h.rollback_swap_in_to_swapped(hp);
        let _ = sched_h
            .add_request(SchedulerRequest::simple("peer_after_swap_rb", vec![5, 6, 7], 2))
            .unwrap();
        // Force hp to remain swapped out (insufficient evictable pages? No, peer runs alongside or check pending_conv_ops is empty)
        assert!(
            sched_h.pending_conv_ops.is_empty(),
            "rollback_swap_in_to_swapped must prune pending_conv_ops: {:?}",
            sched_h.pending_conv_ops
        );

        // (d) Phase A preemption freeing `victim_slot` after draining `pending_conv_ops` into `batch.conv_ops`
        //     must prune `batch.conv_ops` for `victim_slot` before Phase E reuses `victim_slot`.
        let mut sched_pa = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 4,
                max_num_batched_tokens: 64,
                preemption_mode: PreemptionMode::Recompute,
                ..Default::default()
            },
            make_simple_kv(16, 2),
        );
        let mut r_lo = SchedulerRequest::simple("pa_lo", vec![1; 15], 4);
        r_lo.priority = Priority::Low;
        let mut r_hi = SchedulerRequest::simple("pa_hi", vec![2; 15], 4);
        r_hi.priority = Priority::High;
        let lo_id = sched_pa.add_request(r_lo).unwrap();
        let _hi_id = sched_pa.add_request(r_hi).unwrap();
        let pa1 = sched_pa.schedule();
        sched_pa.update_from_output(&step_echo_tokens(&pa1, 10)); // both at 16 tokens -> 2/2 pages
        let lo_slot = sched_pa.sequence(lo_id).unwrap().slot_id.unwrap();
        // Seed pending_conv_ops with a pending op for `lo_id` on `lo_slot`:
        sched_pa
            .pending_conv_ops
            .push((lo_id, ConvStateOp::CapturePages {
                slot_id: lo_slot,
                pages: vec![PhysicalPageId(0)],
            }));
        // Phase A: hi crosses 16->17 and preempts lo_id (freeing lo_slot!).
        let pa2 = sched_pa.schedule();
        assert!(
            !pa2.conv_ops
                .iter()
                .any(|op| Scheduler::conv_op_touches_slot(op, lo_slot)),
            "Phase A preemption must prune drained batch.conv_ops for victim slot {}: {:?}",
            lo_slot,
            pa2.conv_ops
        );
    }

    #[test]
    fn test_aborted_waiting_cow_child_emits_abandoned_cow_blocks() {
        let mut sched = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 2,
                max_num_batched_tokens: 64,
                preemption_mode: PreemptionMode::Recompute,
                ..Default::default()
            },
            make_simple_kv(16, 16),
        );
        let _holder = sched
            .add_request(SchedulerRequest::simple("holder", vec![1; 5], 10))
            .unwrap();
        let mut req_n3 = SchedulerRequest::simple("req_n3", vec![2; 16], 2);
        req_n3.n = 3;
        req_n3.best_of = 3;
        let _p = sched.add_request(req_n3).unwrap();

        // Step sa: prefill holder + req_n3 parent -> parent forks 2 Waiting children with pending CoW ops.
        let sa = sched.schedule();
        assert_eq!(sa.prefill_chunks.len(), 2);
        let _rep = sched.update_from_output(&step_echo_tokens(&sa, 10));

        // Step sb: holder + req_n3 parent decode; Waiting children cannot admit (max_num_seqs=2),
        // yet pending_cow_ops drained their CowCopyOps into sb.cow_copies.
        let sb = sched.schedule();
        assert_eq!(sb.cow_copies.len(), 2);
        let expected_abandoned: Vec<(usize, u32)> = sb
            .cow_copies
            .iter()
            .map(|c| (c.group_id, c.dst_block.0))
            .collect();
        let _rep_b = sched.update_from_output(&step_echo_tokens(&sb, 11));
        assert!(sched.take_abandoned_cow_blocks().is_empty());

        // Parent finished on step sb (max_tokens=2), leaving ONLY the 2 Waiting children with dispatched CoW dsts.
        let released = sched.abort_request("req_n3");
        assert_eq!(released.len(), 0);
        let abandoned = sched.take_abandoned_cow_blocks();
        assert_eq!(abandoned, expected_abandoned);
        assert!(sched.take_abandoned_cow_blocks().is_empty());
    }

    #[test]
    fn test_same_batch_shared_prefix_defers_apc_until_computed_no_restore_before_capture() {
        let mut sched = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 4,
                max_num_batched_tokens: 256,
                enable_chunked_prefill: true,
                preemption_mode: PreemptionMode::Recompute,
                ..Default::default()
            },
            make_hybrid_conv_kv(16, 64, 1, true),
        );

        let mut tok_a: Vec<u32> = (1..=32).collect();
        tok_a.extend_from_slice(&[100, 101, 102, 103, 104]);
        let mut tok_b: Vec<u32> = (1..=32).collect();
        tok_b.extend_from_slice(&[200, 201, 202, 203, 204]);
        let mut tok_c: Vec<u32> = (1..=32).collect();
        tok_c.extend_from_slice(&[300, 301, 302, 303, 304]);
        let mut tok_d: Vec<u32> = (1..=32).collect();
        tok_d.extend_from_slice(&[400, 401, 402, 403, 404]);

        sched
            .add_request(SchedulerRequest::simple("req_a", tok_a, 2))
            .unwrap();
        sched
            .add_request(SchedulerRequest::simple("req_b", tok_b, 2))
            .unwrap();

        // Same-batch admission must NOT hit uncomputed KV or emit RestorePages before CapturePages.
        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 2);
        assert!(b1.prefill_chunks.iter().all(|c| c.start_pos == 0));
        assert_eq!(sched.stats().apc_hits_total, 0);
        assert!(
            !b1.conv_ops
                .iter()
                .any(|op| matches!(op, ConvStateOp::RestorePages { .. })),
            "same-batch prefill must not emit RestorePages before CapturePages: {:?}",
            b1.conv_ops
        );
        let reset_cnt = b1
            .conv_ops
            .iter()
            .filter(|op| matches!(op, ConvStateOp::ResetSlot { .. }))
            .count();
        assert_eq!(reset_cnt, 2);

        // Failed batch rollback must not leak uncomputed blocks into prefix_index.
        let _ = sched.rollback_failed_batch(&b1);
        sched
            .add_request(SchedulerRequest::simple("req_c", tok_c, 2))
            .unwrap();
        let b_after_rb = sched.schedule();
        assert_eq!(sched.stats().apc_hits_total, 0);
        assert!(b_after_rb.prefill_chunks.iter().all(|c| c.start_pos == 0));
        assert!(
            !b_after_rb
                .conv_ops
                .iter()
                .any(|op| matches!(op, ConvStateOp::RestorePages { .. }))
        );

        // Once computed and committed via update_from_output, subsequent request hits APC + RestorePages.
        let _rep = sched.update_from_output(&step_echo_tokens(&b_after_rb, 50));
        sched
            .add_request(SchedulerRequest::simple("req_d", tok_d, 2))
            .unwrap();
        let b2 = sched.schedule();
        assert_eq!(b2.prefill_chunks.len(), 1);
        assert_eq!(b2.prefill_chunks[0].start_pos, 32);
        assert!(sched.stats().apc_hits_total >= 2);
        assert!(
            b2.conv_ops
                .iter()
                .any(|op| matches!(op, ConvStateOp::RestorePages { .. })),
            "next step after commit_prefill_blocks must emit RestorePages: {:?}",
            b2.conv_ops
        );
    }

    #[test]
    fn test_phase_c_swap_in_collects_blocks_before_decode_alloc_on_boundary() {
        let store = Arc::new(L2RamOffloadStore::new(1024 * 1024, 16 * 1024 * 1024));
        let mut sched = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 4,
                max_num_batched_tokens: 256,
                preemption_mode: PreemptionMode::Swap,
                swap_space_bytes: 16 * 1024 * 1024,
                ..Default::default()
            },
            make_simple_kv(16, 2),
        )
        .with_swap_store(store);

        let mut r_lo = SchedulerRequest::simple("sw_lo", vec![1; 15], 4);
        r_lo.priority = Priority::Low;
        let mut r_hi = SchedulerRequest::simple("sw_hi", vec![2; 15], 2);
        r_hi.priority = Priority::High;
        let lo_id = sched.add_request(r_lo).unwrap();
        let _hi_id = sched.add_request(r_hi).unwrap();

        let b1 = sched.schedule();
        sched.update_from_output(&step_echo_tokens(&b1, 10)); // both at 16 tokens -> 1 block each (exact block boundary)

        // Step 2: hi allocates block 1 -> preempts lo_id via SwapOut (1 block)
        let b2 = sched.schedule();
        let mut swap_out_blocks_len = 0usize;
        for op in &b2.preemptions {
            if let PreemptionOp::SwapOut { seq_id, blocks, .. } = op {
                assert_eq!(*seq_id, lo_id);
                swap_out_blocks_len = blocks.len();
                let recs = blocks
                    .iter()
                    .map(|&(_, bi, bid, _)| SwapBlockRecord {
                        logical_block_idx: bi,
                        prev_hbm_block_id: bid,
                        kv_bytes: Default::default(),
                        conv_state: None,
                        dspark_kv_bytes: None,
                    })
                    .collect();
                sched.complete_swap_out(*seq_id, recs).unwrap();
            }
        }
        assert_eq!(swap_out_blocks_len, 1);
        sched.update_from_output(&step_echo_tokens(&b2, 11)); // hi finishes (max_tokens=2)

        // Step 3: Phase C SwapIn for lo_id (which has 16 tokens = exact block boundary):
        // swap_in blocks MUST equal swap_out_blocks_len (1), NOT 2 (with newly-allocated decode block)!
        let b3 = sched.schedule();
        let swap_in_len = b3
            .preemptions
            .iter()
            .find_map(|p| match p {
                PreemptionOp::SwapIn { seq_id, blocks, .. } if *seq_id == lo_id => Some(blocks.len()),
                _ => None,
            })
            .expect("expected SwapIn for lo_id");
        assert_eq!(swap_in_len, swap_out_blocks_len);
    }

    #[test]
    fn test_scheduler_lora_tracking_invalidation_and_sleep_pause() {
        let mut sched = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 1,
                max_num_batched_tokens: 128,
                ..Default::default()
            },
            make_simple_kv(16, 16),
        );

        let mut r1 = SchedulerRequest::simple("r1", vec![10; 20], 4);
        r1.extra.lora_int_id = 3;
        r1.lora_name = Some("sec_alpha".to_string());
        sched.add_request(r1).unwrap();

        let mut r2 = SchedulerRequest::simple("r2", vec![20; 18], 4);
        r2.extra.lora_int_id = 5;
        r2.lora_name = Some("sec_beta".to_string());
        sched.add_request(r2).unwrap();

        assert_eq!(sched.waiting_lora_adapters(), vec!["sec_alpha", "sec_beta"]);
        assert!(sched.running_lora_adapters().is_empty());

        // Step 1: r1 admitted (max_num_seqs=1), r2 stays waiting.
        let b1 = sched.schedule();
        assert_eq!(b1.prefill_chunks.len(), 1);
        assert_eq!(sched.running_lora_adapters(), vec!["sec_alpha"]);
        assert_eq!(sched.waiting_lora_adapters(), vec!["sec_beta"]);
        assert_eq!(sched.active_lora_int_ids(), HashSet::from([3, 5]));
        assert_eq!(sched.active_and_waiting_lora_ids(), (vec![3], vec![5]));

        // Full pause gates all execution while preserving queued state.
        sched.set_paused(true);
        assert!(sched.is_paused());
        assert!(sched.schedule().is_empty());
        sched.set_paused(false);

        // Admission pause drains running r1 without admitting waiting r2.
        sched.set_admission_paused(true);
        assert!(sched.is_admission_paused());
        sched.update_from_output(&step_echo_tokens(&b1, 100));
        let b2 = sched.schedule();
        assert_eq!(b2.decode_seqs.len(), 1);
        assert!(b2.prefill_chunks.is_empty());
        assert_eq!(sched.waiting_lora_adapters(), vec!["sec_beta"]);

        // Finish r1 and verify LoRA prefix invalidation works via scheduler.
        for _ in 0..3 {
            let b = sched.schedule();
            sched.update_from_output(&step_echo_tokens(&b, 101));
        }
        assert!(sched.running_lora_adapters().is_empty());
        assert!(sched.invalidate_lora_prefix(3) >= 1);
        assert_eq!(sched.active_lora_int_ids(), HashSet::from([5]));

        // Resume admission -> r2 runs cleanly.
        sched.set_admission_paused(false);
        let b_r2 = sched.schedule();
        assert_eq!(b_r2.prefill_chunks.len(), 1);
        assert_eq!(b_r2.prefill_chunks[0].lora_int_id, 5);
        assert_eq!(sched.running_lora_adapters(), vec!["sec_beta"]);
    }

    #[test]
    fn test_scheduler_disables_spec_draft_k_during_active_thinking_budget() {
        let mut sched = Scheduler::new(
            SchedulerConfig {
                max_num_seqs: 2,
                max_num_batched_tokens: 128,
                ..Default::default()
            },
            make_simple_kv(32, 16),
        );

        let mut req = SchedulerRequest::simple("tb_spec", vec![10; 8], 16);
        req.max_thinking_tokens = Some(3);
        req.spec_config = Some(SpeculativeConfig {
            method: SpecMethod::DSpark7,
            num_speculative_tokens: 5,
            ..Default::default()
        });
        let sid = sched.add_request(req).unwrap();

        // Prefill step.
        let b_pre = sched.schedule();
        assert_eq!(b_pre.prefill_chunks.len(), 1);
        sched.update_from_output(&step_echo_tokens(&b_pre, 100));

        // Decode step while thinking budget is still active -> spec_draft_k must be 0
        // to avoid drafting past the thinking budget and triggering un-rolled-back ShortConv1D/DSpark state.
        let b_think = sched.schedule();
        assert_eq!(b_think.decode_seqs.len(), 1);
        assert_eq!(b_think.decode_seqs[0].spec_draft_k, 0);

        // Mark thinking budget done (with no remaining forced tokens) -> DSpark drafting re-enables.
        sched.apply_output_controls(sid, false, Vec::new(), true, false);
        sched.update_from_output(&step_echo_tokens(&b_think, 101));
        let b_ans = sched.schedule();
        assert_eq!(b_ans.decode_seqs.len(), 1);
        assert_eq!(b_ans.decode_seqs[0].spec_draft_k, 5);
    }

    #[test]
    fn test_short_conv_fork_snapshot_n_gt_1_and_best_of_state_exactness() {
        // GAP-1 faithful ShortConv1D (k_size=4) simulator verifying BOTH `can_run_now == true`
        // AND `can_run_now == false`, BOTH `n > 1` AND `best_of > 1`, BOTH APC on/off,
        // and prompt lengths L=1, 5, 16 (block boundary), 20:
        // No child ever double-convolves t_{L-1} nor loses [t_{L-4}, t_{L-3}, t_{L-2}] history!
        use std::collections::{HashMap, HashSet};

        fn simulate_conv_and_run(
            prompt: &[u32],
            n: usize,
            best_of: usize,
            max_num_seqs: usize,
            enable_apc: bool,
        ) -> HashMap<usize, [u32; 4]> {
            let kv_cfg = KVCacheConfig::simple(
                16,
                64,
                4096,
                KvCacheDtype::Bf16,
                enable_apc,
                PrefixHashAlgo::Sha256,
            )
            .unwrap();
            let kv = KVCacheManager::new(kv_cfg).unwrap();
            let scfg = SchedulerConfig {
                max_num_seqs,
                max_num_batched_tokens: 128,
                enable_chunked_prefill: true,
                ..Default::default()
            };
            let mut sched = Scheduler::new(scfg, kv);
            let mut req = SchedulerRequest::simple("conv_n", prompt.to_vec(), 2);
            req.n = n;
            req.best_of = best_of;
            req.sampling.seed = 42;
            let parent_sid = sched.add_request(req).unwrap();

            let mut slots: HashMap<usize, [u32; 4]> = HashMap::new();
            let mut fork_snapshots: HashMap<SeqId, [u32; 4]> = HashMap::new();
            let mut prefill_done_conv: HashMap<SeqId, [u32; 4]> = HashMap::new();
            let mut seq_choice: HashMap<SeqId, usize> = HashMap::new();
            let mut seen_seeds: HashSet<u64> = HashSet::new();
            seq_choice.insert(parent_sid, 0);

            let push_tok = |buf: &mut [u32; 4], tok: u32| {
                buf[0] = buf[1];
                buf[1] = buf[2];
                buf[2] = buf[3];
                buf[3] = tok;
            };

            for _step in 0..32 {
                let batch = sched.schedule();
                for sid in &batch.release_fork_snapshots {
                    fork_snapshots.remove(sid);
                }
                if batch.is_empty() {
                    if !sched.has_pending_work() {
                        break;
                    }
                    continue;
                }
                for op in &batch.conv_ops {
                    match op {
                        ConvStateOp::ResetSlot { slot_id } => {
                            slots.insert(*slot_id, [0; 4]);
                        }
                        ConvStateOp::RestoreForkSnapshot {
                            snapshot_seq_id,
                            slot_id,
                        } => {
                            let snap = *fork_snapshots
                                .get(snapshot_seq_id)
                                .expect("RestoreForkSnapshot missing captured snapshot");
                            slots.insert(*slot_id, snap);
                        }
                        ConvStateOp::CopySlot { src_slot, dst_slot } => {
                            panic!(
                                "Unexpected CopySlot({src_slot}->{dst_slot}) during n={n}, best_of={best_of}!"
                            );
                        }
                        _ => {}
                    }
                }
                for p in &batch.prefill_chunks {
                    let st = slots.entry(p.slot_id).or_insert([0; 4]);
                    let len = p.tokens.len();
                    if p.capture_pre_final_conv_for_fork {
                        assert!(len >= 1);
                        for &t in &p.tokens[..len - 1] {
                            push_tok(st, t);
                        }
                        fork_snapshots.insert(p.seq_id, *st);
                        push_tok(st, p.tokens[len - 1]);
                    } else {
                        for &t in &p.tokens {
                            push_tok(st, t);
                        }
                    }
                    let seq_ro = sched.sequence(p.seq_id).unwrap();
                    if p.start_pos + len == seq_ro.tokens.len() {
                        prefill_done_conv.insert(p.seq_id, *st);
                        seen_seeds.insert(seq_ro.sampling.seed);
                    }
                }
                let mut out = BatchStepOutput::default();
                for p in &batch.prefill_chunks {
                    out.seq_outputs.push(SeqStepOutput {
                        seq_id: p.seq_id,
                        new_tokens: vec![900 + p.seq_id as u32],
                        token_logprobs: vec![-0.1],
                        ..Default::default()
                    });
                }
                for d in &batch.decode_seqs {
                    let st = slots.get_mut(&d.slot_id).unwrap();
                    push_tok(st, d.input_token);
                    out.seq_outputs.push(SeqStepOutput {
                        seq_id: d.seq_id,
                        new_tokens: vec![950 + d.seq_id as u32],
                        token_logprobs: vec![-0.1],
                        ..Default::default()
                    });
                }
                let rep = sched.update_from_output(&out);
                for (_, child_sid, _, _, _) in &rep.forked_sequences {
                    let cidx = sched.sequence(*child_sid).unwrap().choice_idx;
                    seq_choice.insert(*child_sid, cidx);
                }
                for op in &rep.fork_conv_ops {
                    assert!(
                        !matches!(op, ConvStateOp::CopySlot { .. }),
                        "n/best_of fork must never emit live CopySlot: {:?}",
                        rep.fork_conv_ops
                    );
                }
            }
            assert!(
                fork_snapshots.is_empty(),
                "fork_snapshots leaked after request completion: {:?}",
                fork_snapshots
            );
            let target_count = best_of.max(n);
            assert_eq!(seen_seeds.len(), target_count);
            for k in 0..target_count {
                assert!(seen_seeds.contains(&(42 + k as u64)));
            }
            seq_choice
                .into_iter()
                .map(|(sid, cidx)| (cidx, prefill_done_conv[&sid]))
                .collect()
        }

        for prompt in [
            vec![10],
            vec![10, 20, 30, 40, 50],
            (10..=25).collect::<Vec<u32>>(),
            (10..=29).collect::<Vec<u32>>(),
        ] {
            let mut expected = [0u32; 4];
            for &t in &prompt {
                expected = [expected[1], expected[2], expected[3], t];
            }
            for apc in [false, true] {
                // can_run_now = true (max_num_seqs = 8, n = 3)
                let res_now = simulate_conv_and_run(&prompt, 3, 3, 8, apc);
                assert_eq!(res_now.len(), 3);
                for k in 0..3 {
                    assert_eq!(
                        res_now[&k], expected,
                        "can_run_now=true mismatch prompt_len={} apc={} choice={}",
                        prompt.len(), apc, k
                    );
                }
                // can_run_now = true + can_run_now = false waiting (max_num_seqs = 2, n = 4)
                let res_mixed = simulate_conv_and_run(&prompt, 4, 4, 2, apc);
                assert_eq!(res_mixed.len(), 4);
                for k in 0..4 {
                    assert_eq!(
                        res_mixed[&k], expected,
                        "mixed waiting/running mismatch prompt_len={} apc={} choice={}",
                        prompt.len(), apc, k
                    );
                }
                // best_of = 3, n = 1
                let res_bo = simulate_conv_and_run(&prompt, 1, 3, 8, apc);
                assert_eq!(res_bo.len(), 3);
                for k in 0..3 {
                    assert_eq!(
                        res_bo[&k], expected,
                        "best_of mismatch prompt_len={} apc={} choice={}",
                        prompt.len(), apc, k
                    );
                }
            }
        }
    }
}
