//! Native Pure-Rust + CUDA `DSpark-N` Speculative Drafter (`mtp.safetensors`).
//!
//! Loads the BF16 tensors of `Inkling`'s embedded dense drafter + recurrent
//! `Inkling2MarkovHead` directly into GPU VRAM using config-driven dimensions (#237)
//! and drafts `k = mtp.block_size - 1` tokens in parallel per step for lossless
//! speculative verification against the target model.

use crate::inkling_engine::attention::RopeConfig;
use crate::inkling_engine::config::{InklingConfig, MtpConfig, SpeculativeCliConfig};
#[cfg(feature = "native")]
use crate::inkling_engine::ffi::{KernelLibrary, SampleParamsGpu, SpecVerifySeqGpu};
#[cfg(feature = "native")]
use crate::inkling_engine::moe::ParallelLMHead;
use crate::inkling_engine::paged_kv::{KVCacheManager, KvCacheError};
#[cfg(feature = "native")]
use crate::inkling_engine::runner::DeviceBuf;
#[cfg(feature = "native")]
use crate::inkling_engine::safetensors_loader::LoadedShardHeader;
use crate::inkling_engine::sampler::{
    mix_step_seed, rng_uniform_f64, sample_f32_cpu, ExtendedSamplingParams,
};
use crate::inkling_engine::EngineError;
#[cfg(feature = "native")]
use std::collections::HashMap;
#[cfg(feature = "native")]
use std::path::Path;
#[cfg(feature = "native")]
use std::sync::Arc;

/// Config-driven model and drafter dimensions for `DSpark` (`#237`).
#[derive(Debug, Clone, PartialEq)]
pub struct DSparkDimensions {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub kv_block_tokens: usize,
    pub unpadded_vocab: usize,
    pub markov_rank: usize,
    pub rnn_in_dim: usize,
    pub rnn_out_dim: usize,
    pub block_size: usize,
    pub draft_k: usize,
    pub sliding_window_size: usize,
    pub rope_theta: f32,
    pub rope_cfg: RopeConfig,
    pub rms_norm_eps: f32,
    pub local_layer_ids: Vec<usize>,
    pub target_layer_ids: Vec<usize>,
    pub max_batch_tokens: usize,
}

impl DSparkDimensions {
    pub fn from_configs(
        cfg: &InklingConfig,
        mtp: &MtpConfig,
        max_batch_tokens: usize,
    ) -> Result<Self, String> {
        if mtp.block_size < 2 {
            return Err(format!(
                "invalid mtp_config.block_size={}: must be >= 2",
                mtp.block_size
            ));
        }
        if mtp.target_layer_ids.len() != 4 {
            return Err(format!(
                "invalid mtp_config.target_layer_ids length {}: expected 4 for DSpark aux mix",
                mtp.target_layer_ids.len()
            ));
        }
        if mtp.num_hidden_layers == 0
            || mtp.hidden_size == 0
            || mtp.num_attention_heads == 0
            || mtp.num_key_value_heads == 0
            || mtp.head_dim == 0
            || mtp.intermediate_size == 0
            || mtp.markov_rank == 0
        {
            return Err("invalid mtp_config: all layer and hidden dimensions must be > 0".into());
        }
        if cfg.text_config.vocab_size == 0 || cfg.text_config.unpadded_vocab_size == 0 {
            return Err("invalid text_config: vocab_size and unpadded_vocab_size must be > 0".into());
        }
        if max_batch_tokens == 0 {
            return Err("invalid max_batch_tokens=0: must be > 0".into());
        }

        let q_dim = mtp
            .num_attention_heads
            .checked_mul(mtp.head_dim)
            .ok_or_else(|| "mtp q_dim overflow".to_string())?;
        let kv_dim = mtp
            .num_key_value_heads
            .checked_mul(mtp.head_dim)
            .ok_or_else(|| "mtp kv_dim overflow".to_string())?;
        let rnn_in_dim = 2usize
            .checked_mul(mtp.markov_rank)
            .and_then(|v| v.checked_add(2 * mtp.hidden_size))
            .ok_or_else(|| "mtp rnn_in_dim overflow".to_string())?;
        let rnn_out_dim = 3usize
            .checked_mul(mtp.markov_rank)
            .ok_or_else(|| "mtp rnn_out_dim overflow".to_string())?;

        Ok(Self {
            hidden_size: mtp.hidden_size,
            num_hidden_layers: mtp.num_hidden_layers,
            num_attention_heads: mtp.num_attention_heads,
            num_key_value_heads: mtp.num_key_value_heads,
            head_dim: mtp.head_dim,
            intermediate_size: mtp.intermediate_size,
            q_dim,
            kv_dim,
            kv_block_tokens: cfg.text_config.kv_block_tokens.max(1),
            unpadded_vocab: cfg
                .text_config
                .unpadded_vocab_size
                .min(cfg.text_config.vocab_size),
            markov_rank: mtp.markov_rank,
            rnn_in_dim,
            rnn_out_dim,
            block_size: mtp.block_size,
            draft_k: mtp.block_size - 1,
            sliding_window_size: mtp.sliding_window_size,
            rope_theta: mtp.rope_theta as f32,
            rope_cfg: RopeConfig::from_mtp_config(mtp),
            rms_norm_eps: mtp.rms_norm_eps,
            local_layer_ids: mtp.local_layer_ids.clone(),
            target_layer_ids: mtp.target_layer_ids.clone(),
            max_batch_tokens,
        })
    }

    /// Construct DSpark dimensions with an explicit configurable KV `block_size` (`16/32/64/128`, `#71`, `#76`).
    pub fn from_configs_with_block_size(
        cfg: &InklingConfig,
        mtp: &MtpConfig,
        max_batch_tokens: usize,
        kv_block_tokens: usize,
    ) -> Result<Self, String> {
        let valid_bs = crate::inkling_engine::paged_kv::validate_block_size(kv_block_tokens)?;
        let mut dims = Self::from_configs(cfg, mtp, max_batch_tokens)?;
        dims.kv_block_tokens = valid_bs;
        Ok(dims)
    }
}

// ============================================================================
// Pure-Rust Speculative Decoding Building Blocks (#165, #169, #170, #171, #172, #173, #187)
// Compiles unconditionally under both `default` and `--features native`.
// ============================================================================

/// Seed salt used for residual resampling on rejection (`#169`, `#187`).
/// MUST match `SPEC_RESIDUAL_SEED_SALT` in `spark_plug_inkling_kernels.cu` identically.
pub const SPEC_RESIDUAL_SEED_SALT: u64 = 0x517CC1B727220A95;

const MASK_LOGIT_THRESHOLD: f32 = -1e29;

/// Active speculative decoding proposer method (`#162`, `#165`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecMethod {
    #[default]
    None,
    DSpark7,
    Ngram,
}

/// Resolved per-request speculative decoding configuration (`#165`, `#170`).
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeConfig {
    pub method: SpecMethod,
    pub num_speculative_tokens: usize,
    pub prompt_lookup_min: usize,
    pub prompt_lookup_max: usize,
    pub adaptive_draft_len: bool,
    pub ema_alpha: f32,
    pub disable_by_batch_size: Option<usize>,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            method: SpecMethod::None,
            num_speculative_tokens: 0,
            prompt_lookup_min: 2,
            prompt_lookup_max: 4,
            adaptive_draft_len: false,
            ema_alpha: 0.2,
            disable_by_batch_size: None,
        }
    }
}

impl SpeculativeConfig {
    /// Resolve speculative configuration from server CLI settings and per-request overrides.
    pub fn from_cli_and_request(
        cli: Option<&SpeculativeCliConfig>,
        cli_num_spec: Option<i64>,
        enable_dspark: bool,
        req_num_spec: Option<usize>,
        req_lookup_min: Option<usize>,
        req_lookup_max: Option<usize>,
    ) -> Result<Self, EngineError> {
        if let Some(n) = cli_num_spec {
            if n <= 0 {
                return Err(EngineError::invalid_request(format!(
                    "Parameter 'num_speculative_tokens' must be >= 1, got {}",
                    n
                ))
                .with_param("num_speculative_tokens")
                .with_code("invalid_value"));
            }
        }
        if let Some(c) = cli {
            if let Some(n) = c.num_speculative_tokens {
                if n <= 0 {
                    return Err(EngineError::invalid_request(format!(
                        "Parameter 'speculative_config.num_speculative_tokens' must be >= 1, got {}",
                        n
                    ))
                    .with_param("speculative_config.num_speculative_tokens")
                    .with_code("invalid_value"));
                }
            }
            if let Some(min_n) = c.prompt_lookup_min {
                if min_n < 1 {
                    return Err(EngineError::invalid_request(format!(
                        "Parameter 'speculative_config.prompt_lookup_min' must be >= 1, got {}",
                        min_n
                    ))
                    .with_param("speculative_config.prompt_lookup_min")
                    .with_code("invalid_value"));
                }
            }
            if let Some(max_n) = c.prompt_lookup_max {
                if max_n < 1 {
                    return Err(EngineError::invalid_request(format!(
                        "Parameter 'speculative_config.prompt_lookup_max' must be >= 1, got {}",
                        max_n
                    ))
                    .with_param("speculative_config.prompt_lookup_max")
                    .with_code("invalid_value"));
                }
            }
        }

        if req_num_spec == Some(0) {
            return Err(EngineError::invalid_request(
                "Parameter 'num_speculative_tokens' must be >= 1",
            )
            .with_param("num_speculative_tokens")
            .with_code("invalid_value"));
        }
        if req_lookup_min == Some(0) {
            return Err(EngineError::invalid_request(
                "Parameter 'prompt_lookup_min' must be >= 1",
            )
            .with_param("prompt_lookup_min")
            .with_code("invalid_value"));
        }
        if req_lookup_max == Some(0) {
            return Err(EngineError::invalid_request(
                "Parameter 'prompt_lookup_max' must be >= 1",
            )
            .with_param("prompt_lookup_max")
            .with_code("invalid_value"));
        }

        let cli_method = match cli.and_then(|c| c.method.as_deref()) {
            Some(raw) => {
                let norm = raw.trim().to_ascii_lowercase();
                match norm.as_str() {
                    "none" => SpecMethod::None,
                    "ngram" | "prompt_lookup" | "suffix" => SpecMethod::Ngram,
                    "dspark" | "dspark7" | "mtp" => SpecMethod::DSpark7,
                    _ => {
                        return Err(EngineError::invalid_request(format!(
                            "Invalid speculative_config.method '{}': expected dspark, dspark7, mtp, ngram, prompt_lookup, suffix, or none",
                            raw
                        ))
                        .with_param("speculative_config.method")
                        .with_code("invalid_value"));
                    }
                }
            }
            None => {
                if enable_dspark {
                    SpecMethod::DSpark7
                } else {
                    SpecMethod::None
                }
            }
        };

        let method = if req_lookup_max.is_some() || req_lookup_min.is_some() {
            SpecMethod::Ngram
        } else {
            cli_method
        };

        let cli_min = cli.and_then(|c| c.prompt_lookup_min).map(|v| v as usize);
        let cli_max = cli.and_then(|c| c.prompt_lookup_max).map(|v| v as usize);
        let prompt_lookup_min = req_lookup_min.or(cli_min).unwrap_or(2);
        let prompt_lookup_max = req_lookup_max
            .or(cli_max)
            .unwrap_or_else(|| 4.max(prompt_lookup_min));

        if prompt_lookup_min > prompt_lookup_max {
            return Err(EngineError::invalid_request(format!(
                "Parameter 'prompt_lookup_min' ({}) must be <= 'prompt_lookup_max' ({})",
                prompt_lookup_min, prompt_lookup_max
            ))
            .with_param("prompt_lookup_min")
            .with_code("invalid_value"));
        }

        let cli_spec_n = cli
            .and_then(|c| c.num_speculative_tokens)
            .or(cli_num_spec)
            .map(|v| v as usize);
        let num_speculative_tokens = match method {
            SpecMethod::None => 0,
            SpecMethod::DSpark7 => req_num_spec.or(cli_spec_n).unwrap_or(7),
            SpecMethod::Ngram => req_num_spec.or(cli_spec_n).unwrap_or(5),
        };

        let out = Self {
            method,
            num_speculative_tokens,
            prompt_lookup_min,
            prompt_lookup_max,
            adaptive_draft_len: method != SpecMethod::None,
            ema_alpha: 0.2,
            disable_by_batch_size: cli.and_then(|c| c.disable_by_batch_size),
        };
        out.validate()?;
        Ok(out)
    }

    pub fn validate(&self) -> Result<(), EngineError> {
        if self.prompt_lookup_min < 1 {
            return Err(EngineError::invalid_request(
                "Parameter 'prompt_lookup_min' must be >= 1",
            )
            .with_param("prompt_lookup_min")
            .with_code("invalid_value"));
        }
        if self.prompt_lookup_max < self.prompt_lookup_min {
            return Err(EngineError::invalid_request(format!(
                "Parameter 'prompt_lookup_max' ({}) must be >= 'prompt_lookup_min' ({})",
                self.prompt_lookup_max, self.prompt_lookup_min
            ))
            .with_param("prompt_lookup_max")
            .with_code("invalid_value"));
        }
        if self.method != SpecMethod::None && self.num_speculative_tokens == 0 {
            return Err(EngineError::invalid_request(
                "Parameter 'num_speculative_tokens' must be >= 1 when speculation is active",
            )
            .with_param("num_speculative_tokens")
            .with_code("invalid_value"));
        }
        Ok(())
    }

    pub fn to_dynamic_policy(&self) -> DynamicDraftPolicy {
        let base_k = self.num_speculative_tokens;
        DynamicDraftPolicy::new(
            base_k,
            usize::from(base_k > 0),
            base_k,
            self.adaptive_draft_len,
            self.ema_alpha,
            self.disable_by_batch_size,
        )
    }
}

/// Sliding-window prompt-lookup / n-gram speculative proposer (`#165`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramProposer {
    pub default_min_n: usize,
    pub default_max_n: usize,
}

impl Default for NgramProposer {
    fn default() -> Self {
        Self {
            default_min_n: 2,
            default_max_n: 4,
        }
    }
}

impl NgramProposer {
    pub fn new(default_min_n: usize, default_max_n: usize) -> Self {
        Self {
            default_min_n,
            default_max_n,
        }
    }

    /// Searches `tokens` for the longest suffix n-gram (`max_n` down to `min_n`),
    /// preferring the most recent prior occurrence, and returns up to `max_draft`
    /// continuation tokens immediately following that match.
    pub fn propose(tokens: &[u32], min_n: usize, max_n: usize, max_draft: usize) -> Vec<u32> {
        if max_draft == 0 || min_n == 0 || min_n > max_n || tokens.len() <= min_n {
            return Vec::new();
        }
        let upper_n = max_n.min(tokens.len() - 1);
        for n in (min_n..=upper_n).rev() {
            let suffix = &tokens[tokens.len() - n..];
            let first = suffix[0];
            let max_start = tokens.len() - n - 1;
            for i in (0..=max_start).rev() {
                if tokens[i] == first && &tokens[i..i + n] == suffix {
                    let cont_start = i + n;
                    let cont_end = (cont_start + max_draft).min(tokens.len());
                    return tokens[cont_start..cont_end].to_vec();
                }
            }
        }
        Vec::new()
    }

    pub fn propose_with_defaults(&self, tokens: &[u32], max_draft: usize) -> Vec<u32> {
        Self::propose(tokens, self.default_min_n, self.default_max_n, max_draft)
    }
}

/// Dynamic & adaptive draft-length policy with batch clamping and `max_tokens` cutoff (`#170`).
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicDraftPolicy {
    pub base_k: usize,
    pub min_k: usize,
    pub max_k: usize,
    pub adaptive: bool,
    pub ema_alpha: f32,
    pub ema_acceptance: f32,
    pub disable_by_batch_size: Option<usize>,
    pub active_k: usize,
}

impl DynamicDraftPolicy {
    pub fn new(
        base_k: usize,
        min_k: usize,
        max_k: usize,
        adaptive: bool,
        ema_alpha: f32,
        disable_by_batch_size: Option<usize>,
    ) -> Self {
        let lo = min_k.min(max_k);
        let active_k = base_k.clamp(lo, max_k);
        Self {
            base_k,
            min_k: lo,
            max_k,
            adaptive,
            ema_alpha: ema_alpha.clamp(0.0, 1.0),
            ema_acceptance: 0.5,
            disable_by_batch_size,
            active_k,
        }
    }

    /// Compute effective draft length `k`, strictly preventing `max_tokens` overshoot.
    /// Returns `0` when `remaining_max_tokens <= 1` because target decode already emits 1 token.
    pub fn effective_draft_k(
        &self,
        batch_size: usize,
        remaining_max_tokens: usize,
        method: SpecMethod,
    ) -> usize {
        if method == SpecMethod::None || remaining_max_tokens <= 1 || self.max_k == 0 {
            return 0;
        }
        if self
            .disable_by_batch_size
            .is_some_and(|limit| batch_size > limit)
        {
            return 0;
        }
        let max_allowed = remaining_max_tokens.saturating_sub(1);
        self.active_k.clamp(self.min_k, self.max_k).min(max_allowed)
    }

    /// Update EMA acceptance rate and tune `active_k` (`[min_k, max_k]`) with large-batch clamping.
    pub fn record_step(&mut self, drafted: usize, accepted: usize, batch_size: usize) {
        if drafted > 0 {
            let rate = (accepted.min(drafted) as f32) / (drafted as f32);
            self.ema_acceptance =
                (1.0 - self.ema_alpha) * self.ema_acceptance + self.ema_alpha * rate;
        }
        if self.adaptive && self.max_k > 0 && std::env::var_os("SPARK_PLUG_DFLASH2_DIR").map(|v| v.is_empty()).unwrap_or(true) {
            if self.ema_acceptance < 0.25 {
                self.active_k = self.active_k.saturating_sub(1).max(self.min_k);
            } else if self.ema_acceptance > 0.65 {
                self.active_k = (self.active_k + 1).min(self.max_k);
            }
            if batch_size >= 8 && self.ema_acceptance < 0.5 {
                let large_batch_cap = (self.max_k / 2).max(self.min_k).max(1);
                self.active_k = self.active_k.min(large_batch_cap);
            }
        }
    }
}

/// LoopCD contrastive logit parameters for speculative target verification (`#173`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopCdContrastSpec {
    pub protect_from_id: usize,
    pub omega_max: f32,
}

/// Pure-Rust LoopCD-Logits contrast (`z3 + omega * (z3 - z1)` for `v < protect_from_id`),
/// matching `spark_plug_loopcd_contrast_bf16` and `spark_plug_loopcd_contrast_batch_bf16` (`#173`)
/// while preserving `-inf` / masked logits safely.
pub fn apply_loopcd_contrast_f32(
    logits_p3: &mut [f32],
    logits_p1: &[f32],
    protect_from_id: usize,
    omega_max: f32,
) -> f32 {
    if logits_p3.is_empty() || logits_p1.len() < logits_p3.len() || omega_max <= 0.0 {
        return 0.0;
    }
    let mut t1 = f32::NEG_INFINITY;
    let mut t2 = f32::NEG_INFINITY;
    let mut has_finite = false;
    for &v in logits_p3.iter() {
        if !v.is_finite() || v <= MASK_LOGIT_THRESHOLD {
            continue;
        }
        has_finite = true;
        if v >= t1 {
            t2 = t1;
            t1 = v;
        } else if v > t2 {
            t2 = v;
        }
    }
    if !has_finite {
        return 0.0;
    }
    let z_sum: f32 = logits_p3
        .iter()
        .filter(|&&v| v.is_finite() && v > MASK_LOGIT_THRESHOLD)
        .map(|&v| (v - t1).exp())
        .sum::<f32>()
        .max(1e-12);
    let p1 = 1.0 / z_sum;
    let p2 = if t2.is_finite() && t2 > MASK_LOGIT_THRESHOLD {
        (t2 - t1).exp() / z_sum
    } else {
        0.0
    };
    let margin = (p1 - p2).clamp(0.0, 1.0);
    let omega = omega_max * (1.0 - margin);
    if omega <= 0.0 {
        return 0.0;
    }
    let limit = protect_from_id.min(logits_p3.len());
    for i in 0..limit {
        let z3 = logits_p3[i];
        let z1 = logits_p1[i];
        if z3.is_finite() && z3 > MASK_LOGIT_THRESHOLD && z1.is_finite() && z1 > MASK_LOGIT_THRESHOLD
        {
            logits_p3[i] = z3 + omega * (z3 - z1);
        }
    }
    omega
}

/// Draft distribution representation per speculative draft step (`#169`).
#[derive(Debug, Clone)]
pub enum DraftDistribution {
    /// Greedy or N-gram one-hot proposal: `q_draft(token_id) = 1.0`, `0.0` elsewhere.
    OneHot { token_id: u32 },
    /// Post-mask, post-warper normalized probability vector over `0..unpadded_vocab`.
    DenseProbs { probs: Vec<f32> },
    /// Raw draft logits over `0..unpadded_vocab` (warped with the request's sampling params).
    RawLogits { logits: Vec<f32> },
}

#[derive(Debug, Clone)]
pub struct RejectionVerifyInput<'a> {
    pub seq_id: u64,
    pub step_pos: usize,
    pub params: &'a ExtendedSamplingParams,
    pub draft_tokens: &'a [u32],
    pub draft_dists: &'a [DraftDistribution],
    pub target_logits_rows: &'a [Vec<f32>],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectionOutcome {
    pub emitted_tokens: Vec<u32>,
    pub accepted_draft_count: usize,
    pub accepted_mask: Vec<bool>,
    pub bonus_sampled: bool,
}

#[derive(Clone, Copy)]
struct WarperCand {
    idx: usize,
    v: f32,
    u: f64,
    w: f64,
    d: f64,
}

fn target_probs_f64_from_logits(
    logits: &[f32],
    params: &ExtendedSamplingParams,
) -> Result<(Vec<f64>, usize), EngineError> {
    params.validate()?;
    let active_vocab = params.unpadded_vocab_size;
    if logits.len() < active_vocab {
        return Err(EngineError::invalid_request(format!(
            "logits len {} < unpadded_vocab_size {}",
            logits.len(),
            active_vocab
        )));
    }

    let mut best_idx: Option<usize> = None;
    let mut z_max = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().take(active_vocab).enumerate() {
        if v.is_finite() && v > MASK_LOGIT_THRESHOLD && (best_idx.is_none() || v > z_max) {
            z_max = v;
            best_idx = Some(i);
        }
    }
    let Some(best_idx) = best_idx else {
        let mut out = vec![0.0f64; active_vocab];
        if !out.is_empty() {
            out[0] = 1.0;
        }
        return Ok((out, 0));
    };

    if params.temperature <= 1e-5 || params.top_k == 1 {
        let mut out = vec![0.0f64; active_vocab];
        out[best_idx] = 1.0;
        return Ok((out, best_idx));
    }

    let t = params.temperature as f64;
    let mut cands: Vec<WarperCand> = Vec::with_capacity(active_vocab.min(4096));
    for (i, &v) in logits.iter().take(active_vocab).enumerate() {
        if v.is_finite() && v > MASK_LOGIT_THRESHOLD {
            cands.push(WarperCand {
                idx: i,
                v,
                u: 0.0,
                w: 0.0,
                d: 0.0,
            });
        }
    }

    if params.top_k > 1 && (params.top_k as usize) < cands.len() {
        cands.sort_by(|a, b| b.v.total_cmp(&a.v).then_with(|| a.idx.cmp(&b.idx)));
        cands.truncate(params.top_k as usize);
    }

    if params.min_p > 0.0 {
        let min_p_clamped = (params.min_p as f64).clamp(1e-30, 1.0);
        let min_p_logit = (z_max as f64) + t * min_p_clamped.ln();
        cands.retain(|c| (c.v as f64) >= min_p_logit || c.idx == best_idx);
    }

    let mut z_sum = 0.0f64;
    let mut s1_sum = 0.0f64;
    for c in &mut cands {
        let u = ((c.v as f64) - (z_max as f64)) / t;
        let w = u.exp();
        c.u = u;
        c.w = w;
        z_sum += w;
        if w > 0.0 && u.is_finite() {
            s1_sum += u * w;
        }
    }
    let z_safe = z_sum.max(1e-30);
    let p_max = 1.0 / z_safe;
    let entropy = z_safe.ln() - (s1_sum / z_safe);

    let mut p_floor = 0.0f64;
    if params.top_a > 0.0 {
        p_floor = p_floor.max((params.top_a as f64) * p_max * p_max);
    }
    if params.epsilon_cutoff > 0.0 {
        p_floor = p_floor.max(params.epsilon_cutoff as f64);
    }
    if params.eta_cutoff > 0.0 {
        let eta = params.eta_cutoff as f64;
        p_floor = p_floor.max(eta.min(eta.sqrt() * (-entropy).exp()));
    }
    if p_floor > 0.0 {
        let w_floor = p_floor * z_safe;
        cands.retain(|c| c.w >= w_floor || c.idx == best_idx);
    }

    if params.typical_p > 0.0 && params.typical_p < 1.0 && cands.len() > 1 {
        let mut z_surv = 0.0f64;
        let mut s1_surv = 0.0f64;
        for c in &cands {
            z_surv += c.w;
            if c.w > 0.0 && c.u.is_finite() {
                s1_surv += c.u * c.w;
            }
        }
        let inv_t_f32 = 1.0f32 / params.temperature;
        let u_bar_f32 = (s1_surv / z_surv.max(1e-30)) as f32;
        for c in &mut cands {
            let u_f32 = (c.v - z_max) * inv_t_f32;
            c.d = (u_f32 - u_bar_f32).abs() as f64;
        }
        cands.sort_by(|a, b| a.d.total_cmp(&b.d).then_with(|| a.idx.cmp(&b.idx)));
        let target = (params.typical_p as f64) * z_surv;
        let mut cum = 0.0f64;
        let mut keep = cands.len();
        for (i, c) in cands.iter().enumerate() {
            cum += c.w;
            if cum >= target && i + 1 >= 1 {
                keep = i + 1;
                break;
            }
        }
        cands.truncate(keep.max(1));
    }

    if params.top_p > 0.0 && params.top_p < 1.0 && cands.len() > 1 {
        cands.sort_by(|a, b| b.v.total_cmp(&a.v).then_with(|| a.idx.cmp(&b.idx)));
        let z_surv: f64 = cands.iter().map(|c| c.w).sum();
        let target = (params.top_p as f64) * z_surv;
        let mut cum = 0.0f64;
        let mut keep = cands.len();
        for (i, c) in cands.iter().enumerate() {
            cum += c.w;
            if cum >= target && i + 1 >= 1 {
                keep = i + 1;
                break;
            }
        }
        cands.truncate(keep.max(1));
    }

    let sum_w: f64 = cands.iter().map(|c| c.w).sum();
    let mut probs = vec![0.0f64; active_vocab];
    if sum_w <= 0.0 || !sum_w.is_finite() {
        probs[best_idx] = 1.0;
    } else {
        for c in &cands {
            probs[c.idx] += c.w / sum_w;
        }
    }
    Ok((probs, best_idx))
}

fn draft_probs_f64(
    dist: &DraftDistribution,
    active_vocab: usize,
    params: &ExtendedSamplingParams,
) -> Result<Vec<f64>, EngineError> {
    match dist {
        DraftDistribution::OneHot { token_id } => {
            let mut probs = vec![0.0f64; active_vocab];
            if (*token_id as usize) < active_vocab {
                probs[*token_id as usize] = 1.0;
            }
            Ok(probs)
        }
        DraftDistribution::DenseProbs { probs } => {
            if probs.len() < active_vocab {
                return Err(EngineError::invalid_request(format!(
                    "draft DenseProbs len {} < unpadded_vocab_size {}",
                    probs.len(),
                    active_vocab
                )));
            }
            let mut out = vec![0.0f64; active_vocab];
            let mut sum = 0.0f64;
            for (dst, &p) in out.iter_mut().zip(probs.iter().take(active_vocab)) {
                if p.is_finite() && p > 0.0 {
                    let v = p as f64;
                    *dst = v;
                    sum += v;
                }
            }
            if sum > 0.0 {
                for dst in &mut out {
                    *dst /= sum;
                }
            }
            Ok(out)
        }
        DraftDistribution::RawLogits { logits } => {
            let (probs, _) = target_probs_f64_from_logits(logits, params)?;
            Ok(probs)
        }
    }
}

/// Lossless speculative rejection sampler (`#169`, `#187`).
pub struct RejectionSampler;

impl RejectionSampler {
    /// Compute exact post-warper normalized target probabilities over `0..params.unpadded_vocab_size`.
    pub fn target_probs_from_logits(
        logits: &[f32],
        params: &ExtendedSamplingParams,
    ) -> Result<Vec<f32>, EngineError> {
        let (probs, _) = target_probs_f64_from_logits(logits, params)?;
        Ok(probs.into_iter().map(|p| p as f32).collect())
    }

    /// Losslessly verify one sequence's `k` draft tokens against `k + 1` target logit rows.
    /// Batch-invariant (`#187`): RNG depends strictly on `(params.seed, step_pos + j)`.
    pub fn verify_sequence_cpu(
        input: &RejectionVerifyInput<'_>,
    ) -> Result<RejectionOutcome, EngineError> {
        input.params.validate()?;
        let k = input.draft_tokens.len();
        if input.target_logits_rows.len() < k + 1 {
            return Err(EngineError::invalid_request(format!(
                "target_logits_rows len {} < draft_tokens.len() + 1 ({})",
                input.target_logits_rows.len(),
                k + 1
            )));
        }
        if !input.draft_dists.is_empty() && input.draft_dists.len() != k {
            return Err(EngineError::invalid_request(format!(
                "draft_dists len {} != draft_tokens len {}",
                input.draft_dists.len(),
                k
            )));
        }

        let active_vocab = input.params.unpadded_vocab_size;
        let greedy = input.params.temperature <= 1e-5 || input.params.top_k == 1;
        let mut emitted_tokens = Vec::with_capacity(k + 1);
        let mut accepted_mask = vec![false; k];
        let mut accepted_draft_count = 0usize;

        for j in 0..k {
            let pos_j = input.step_pos + j;
            let d_tok = input.draft_tokens[j];
            let (p_t, best_idx) =
                target_probs_f64_from_logits(&input.target_logits_rows[j], input.params)?;

            if greedy {
                if d_tok as usize == best_idx {
                    emitted_tokens.push(d_tok);
                    accepted_mask[j] = true;
                    accepted_draft_count += 1;
                    continue;
                } else {
                    emitted_tokens.push(best_idx as u32);
                    return Ok(RejectionOutcome {
                        emitted_tokens,
                        accepted_draft_count,
                        accepted_mask,
                        bonus_sampled: false,
                    });
                }
            }

            let one_hot = DraftDistribution::OneHot { token_id: d_tok };
            let dist_j = input.draft_dists.get(j).unwrap_or(&one_hot);
            let p_d = draft_probs_f64(dist_j, active_vocab, input.params)?;

            let pt_x = p_t.get(d_tok as usize).copied().unwrap_or(0.0);
            let pd_x = p_d.get(d_tok as usize).copied().unwrap_or(0.0);
            let u_j = rng_uniform_f64(mix_step_seed(input.params.seed, pos_j as u64));
            let ratio = if pd_x > 0.0 {
                (pt_x / pd_x).min(1.0)
            } else {
                0.0
            };
            let accept = pt_x > 0.0 && u_j < ratio;

            if accept {
                emitted_tokens.push(d_tok);
                accepted_mask[j] = true;
                accepted_draft_count += 1;
                continue;
            }

            let mut residual = vec![0.0f64; active_vocab];
            let mut sum_res = 0.0f64;
            for v in 0..active_vocab {
                let r = (p_t[v] - p_d[v]).max(0.0);
                residual[v] = r;
                sum_res += r;
            }

            let rec_tok = if sum_res <= 1e-12 {
                let mut row_copy = input.target_logits_rows[j].clone();
                let mut res_params = input.params.clone();
                res_params.seed ^= SPEC_RESIDUAL_SEED_SALT;
                sample_f32_cpu(&mut row_copy, &res_params, pos_j)?
            } else {
                let res_seed = mix_step_seed(
                    input.params.seed ^ SPEC_RESIDUAL_SEED_SALT,
                    pos_j as u64,
                );
                let u_res = rng_uniform_f64(res_seed);
                let target = u_res * sum_res;
                let mut acc = 0.0f64;
                let mut picked: Option<u32> = None;
                for (v, &r) in residual.iter().enumerate() {
                    if r > 0.0 {
                        acc += r;
                        if acc > target {
                            picked = Some(v as u32);
                            break;
                        }
                    }
                }
                picked.unwrap_or_else(|| {
                    residual
                        .iter()
                        .rposition(|&r| r > 0.0)
                        .map(|v| v as u32)
                        .unwrap_or(best_idx as u32)
                })
            };

            emitted_tokens.push(rec_tok);
            return Ok(RejectionOutcome {
                emitted_tokens,
                accepted_draft_count,
                accepted_mask,
                bonus_sampled: false,
            });
        }

        let pos_k = input.step_pos + k;
        let mut bonus_row = input.target_logits_rows[k].clone();
        let bonus_tok = sample_f32_cpu(&mut bonus_row, input.params, pos_k)?;
        emitted_tokens.push(bonus_tok);
        Ok(RejectionOutcome {
            emitted_tokens,
            accepted_draft_count,
            accepted_mask,
            bonus_sampled: true,
        })
    }

    /// Batch verification wrapper calling `verify_sequence_cpu` independently per sequence (`#168`, `#187`).
    pub fn verify_batch_cpu(
        inputs: &[RejectionVerifyInput<'_>],
    ) -> Result<Vec<RejectionOutcome>, EngineError> {
        let mut out = Vec::with_capacity(inputs.len());
        for inp in inputs {
            out.push(Self::verify_sequence_cpu(inp)?);
        }
        Ok(out)
    }
}

/// Paged KV & `ShortConv1D` rollback plan after speculative verification (`#171`, `#172`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeRollbackPlan {
    pub seq_id: u64,
    pub slot_id: usize,
    pub prev_pos: usize,
    pub drafted_k: usize,
    pub accepted_drafts: usize,
    pub kept_new: usize,
    pub keep_total: usize,
    pub need_conv_restore: bool,
    pub need_target_replay: bool,
    pub need_kv_truncate: bool,
    pub prev_block_count: usize,
    pub keep_block_count: usize,
    pub blocks_to_free: usize,
}

impl SpeculativeRollbackPlan {
    pub fn plan(
        seq_id: u64,
        slot_id: usize,
        prev_pos: usize,
        drafted_k: usize,
        accepted_drafts: usize,
        kept_new: usize,
        block_size: usize,
    ) -> Self {
        let total_verified = 1 + drafted_k;
        let clamped_accepted = accepted_drafts.min(drafted_k);
        let clamped_kept = kept_new.min(1 + clamped_accepted);
        let prev_total = prev_pos + total_verified;
        let keep_total = prev_pos + clamped_kept;
        let bs = block_size.max(1);
        let prev_block_count = prev_total.div_ceil(bs);
        let keep_block_count = keep_total.div_ceil(bs);
        let blocks_to_free = prev_block_count.saturating_sub(keep_block_count);
        let need_conv_restore = clamped_kept < total_verified;
        let need_target_replay = clamped_kept < total_verified && clamped_kept > 0;
        let need_kv_truncate = keep_total < prev_total;
        Self {
            seq_id,
            slot_id,
            prev_pos,
            drafted_k,
            accepted_drafts: clamped_accepted,
            kept_new: clamped_kept,
            keep_total,
            need_conv_restore,
            need_target_replay,
            need_kv_truncate,
            prev_block_count,
            keep_block_count,
            blocks_to_free,
        }
    }
}

/// Execute paged KV truncation across all hybrid groups (`FullAttention`, `SWA`, `ShortConv1D`,
/// `DSparkDraft`) using `SpeculativeRollbackPlan` (`#171`, `#172`).
pub fn execute_kv_rollback(
    kv_cache: &mut KVCacheManager,
    seq_id: u64,
    plan: &SpeculativeRollbackPlan,
) -> Result<usize, KvCacheError> {
    if !plan.need_kv_truncate {
        return Ok(0);
    }
    kv_cache.truncate_sequence(seq_id, plan.keep_total)
}

#[cfg(feature = "native")]
struct DraftLayerWeights {
    is_local: bool,
    dflare_norm: DeviceBuf,
    input_layernorm: DeviceBuf,
    post_attention_layernorm: DeviceBuf,
    q_proj: DeviceBuf,
    k_proj: DeviceBuf,
    v_proj: DeviceBuf,
    k_proj_ctx: DeviceBuf,
    v_proj_ctx: DeviceBuf,
    o_proj: DeviceBuf,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    k_norm_ctx: DeviceBuf,
    gate_proj: DeviceBuf,
    up_proj: DeviceBuf,
    down_proj: DeviceBuf,
}

/// RAII wrapper around an instantiated CUDA graph executable for `DSpark7Drafter` (`#174`).
#[cfg(feature = "native")]
pub struct DSparkGraphExec {
    lib: Arc<KernelLibrary>,
    exec: *mut std::ffi::c_void,
}

#[cfg(feature = "native")]
unsafe impl Send for DSparkGraphExec {}
#[cfg(feature = "native")]
unsafe impl Sync for DSparkGraphExec {}

#[cfg(feature = "native")]
impl DSparkGraphExec {
    pub fn launch(&self, stream: *mut std::ffi::c_void) -> Result<(), String> {
        let rc = unsafe { (self.lib.cuda_graph_launch)(self.exec, stream) };
        if rc != 0 {
            return Err(format!("dspark cuda_graph_launch failed rc={}", rc));
        }
        Ok(())
    }
}

#[cfg(feature = "native")]
impl Drop for DSparkGraphExec {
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
pub struct DSpark7Drafter {
    lib: Arc<KernelLibrary>,
    dims: DSparkDimensions,
    fuse_alpha: [[f32; 4]; 4], // softmax(fuse_weight[4, 4], dim=-1)
    mask_embed: DeviceBuf,     // [H] BF16
    final_norm: DeviceBuf,     // [H] BF16
    layers: Vec<DraftLayerWeights>,
    // Markov head weights
    markov_dflare_norm: DeviceBuf,
    markov_w1: DeviceBuf,        // [vocab, markov_rank] BF16
    rnn_proj_w: DeviceBuf,       // [rnn_out_dim, rnn_in_dim] BF16
    rnn_proj_b: DeviceBuf,       // [rnn_out_dim] BF16
    // Pre-folded lm_head @ hidden_out_w ([unpadded_vocab, markov_rank]) and lm_head @ hidden_out_b ([unpadded_vocab])
    fold_weight: DeviceBuf,
    fold_bias: DeviceBuf,
    // Context KV caches for draft layers: [max_kv_blocks, kv_block_tokens, kv_heads, head_dim] BF16
    k_caches: Vec<DeviceBuf>,
    v_caches: Vec<DeviceBuf>,
    // Scratch buffers for block_size drafting & context KV ingestion (max T=max_batch_tokens)
    ctx_mix: DeviceBuf,
    ctx_k: DeviceBuf,
    ctx_v: DeviceBuf,
    x: DeviceBuf,
    x_norm: DeviceBuf,
    q: DeviceBuf,
    k_blk: DeviceBuf,
    v_blk: DeviceBuf,
    attn_out: DeviceBuf,
    proj_out: DeviceBuf,
    mlp_gate: DeviceBuf,
    mlp_up: DeviceBuf,
    mlp_inter: DeviceBuf,
    draft_h: DeviceBuf,
    base_logits: DeviceBuf,
    f_rnn: DeviceBuf,
    rnn_in: DeviceBuf,
    rnn_raw: DeviceBuf,
    rnn_state: DeviceBuf,
    rnn_latent: DeviceBuf,
    argmax_out: DeviceBuf,
    // Batched, per-slot APC & CUDA-graphed draft state (#162, #168, #169, #171, #172, #174)
    max_slots: usize,
    max_draft_batch: usize,
    max_blocks_per_seq: usize,
    slot_aux_last: [DeviceBuf; 4],
    slot_ctx_pos: Vec<usize>,
    slot_ctx_pos_dev: DeviceBuf,
    slot_block_tables_dev: DeviceBuf,
    d_batch_slots: DeviceBuf,
    d_batch_last_tok: DeviceBuf,
    d_cur_tokens: DeviceBuf,
    d_batch_ctx_pos: DeviceBuf,
    d_draft_tokens_out: DeviceBuf,
    d_draft_sample_params: DeviceBuf,
    d_draft_verify_params: DeviceBuf,
    d_draft_z_max: DeviceBuf,
    d_draft_log_z: DeviceBuf,
    d_draft_best_idx: DeviceBuf,
    d_fold_scratch_vals: DeviceBuf,
    d_fold_scratch_ids: DeviceBuf,
    d_draft_h_packed: DeviceBuf,
    d_lm_act_q: DeviceBuf,
    d_lm_act_sc: DeviceBuf,
    draft_graphs: HashMap<(usize, usize, bool), DSparkGraphExec>,
    graphed_ptr_stamp: Option<(usize, usize, usize)>,
}

#[cfg(feature = "native")]
fn bf16_to_f32_host(lo: u8, hi: u8) -> f32 {
    let bits = u32::from(u16::from_le_bytes([lo, hi])) << 16;
    f32::from_bits(bits)
}

#[cfg(feature = "native")]
fn load_mtp(shard: &LoadedShardHeader, lib: &Arc<KernelLibrary>, name: &str) -> Result<DeviceBuf, String> {
    let bytes = shard.read_tensor_bytes(name).map_err(|e| format!("mtp read {}: {}", name, e))?;
    DeviceBuf::from_host(lib.clone(), &bytes)
}

#[cfg(feature = "native")]
impl DSpark7Drafter {
    pub fn try_load(
        model_dir: &Path,
        lib: Arc<KernelLibrary>,
        lm_head: &ParallelLMHead,
        max_kv_blocks: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<Option<Self>, String> {
        let cfg = InklingConfig::from_dir(model_dir).unwrap_or_else(|_| InklingConfig {
            model_type: String::new(),
            architectures: Vec::new(),
            text_config: Default::default(),
            mtp_config: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_config: None,
            vision_config: None,
        });
        Self::try_load_with_config(model_dir, lib, lm_head, max_kv_blocks, &cfg, 128, stream)
    }

    pub fn try_load_with_config(
        model_dir: &Path,
        lib: Arc<KernelLibrary>,
        lm_head: &ParallelLMHead,
        max_kv_blocks: usize,
        cfg: &InklingConfig,
        max_batch_tokens: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<Option<Self>, String> {
        Self::try_load_with_block_size(
            model_dir,
            lib,
            lm_head,
            max_kv_blocks,
            cfg,
            max_batch_tokens,
            None,
            stream,
        )
    }

    /// Load DSpark weights, pre-folded `lm_head`, and scratch buffers without yet allocating
    /// KV caches so VRAM profiling (`#97`) can measure actual remaining free VRAM first.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load_weights_and_scratch_with_block_size(
        model_dir: &Path,
        lib: Arc<KernelLibrary>,
        lm_head: &ParallelLMHead,
        cfg: &InklingConfig,
        max_batch_tokens: usize,
        kv_block_tokens_override: Option<usize>,
        stream: *mut std::ffi::c_void,
    ) -> Result<Option<Self>, String> {
        let mtp_path = model_dir.join("mtp.safetensors");
        if !mtp_path.exists() {
            return Ok(None);
        }
        let mtp_cfg = cfg.parsed_mtp_config();
        let dims = match kv_block_tokens_override {
            Some(bs) => DSparkDimensions::from_configs_with_block_size(
                cfg,
                &mtp_cfg,
                max_batch_tokens,
                bs,
            )?,
            None => DSparkDimensions::from_configs(cfg, &mtp_cfg, max_batch_tokens)?,
        };
        let shard = LoadedShardHeader::open(&mtp_path).map_err(|e| format!("open mtp.safetensors: {}", e))?;

        // Read fuse_weight [4, 4] BF16 and compute row-wise softmax -> fuse_alpha
        let n_aux = dims.target_layer_ids.len();
        let fw_bytes = shard.read_tensor_bytes("fuse_weight").map_err(|e| format!("fuse_weight: {}", e))?;
        let mut fuse_alpha = [[0.25f32; 4]; 4];
        for (r, alpha_row) in fuse_alpha.iter_mut().enumerate() {
            let mut row = [0.0f32; 4];
            let mut mx = f32::NEG_INFINITY;
            for (c, val) in row.iter_mut().enumerate() {
                let idx = (r * n_aux + c) * 2;
                *val = bf16_to_f32_host(fw_bytes[idx], fw_bytes[idx + 1]);
                if *val > mx {
                    mx = *val;
                }
            }
            let mut sum = 0.0f32;
            for val in &mut row {
                *val = (*val - mx).exp();
                sum += *val;
            }
            for (dst, &val) in alpha_row.iter_mut().zip(row.iter()) {
                *dst = val / sum.max(1e-12);
            }
        }

        let mask_embed = load_mtp(&shard, &lib, "mask_embed")?;
        let final_norm = load_mtp(&shard, &lib, "norm.weight")?;
        let markov_dflare_norm = load_mtp(&shard, &lib, "markov_head.dflare_norm.weight")?;
        let markov_w1 = load_mtp(&shard, &lib, "markov_head.markov_w1.weight")?;
        let rnn_proj_w = load_mtp(&shard, &lib, "markov_head.rnn_proj.weight")?;
        let rnn_proj_b = load_mtp(&shard, &lib, "markov_head.rnn_proj.bias")?;
        let hidden_out_w = load_mtp(&shard, &lib, "markov_head.hidden_out.weight")?;
        let hidden_out_b = load_mtp(&shard, &lib, "markov_head.hidden_out.bias")?;

        // Fold lm_head[unpadded_vocab, H] @ hidden_out_w[H, rank] -> fold_weight[unpadded_vocab, rank] ONCE at startup
        let unpadded_vocab = dims.unpadded_vocab;
        let rank = dims.markov_rank;
        let h_dim = dims.hidden_size;
        let mut fold_weight = DeviceBuf::alloc(lib.clone(), unpadded_vocab * rank * 2)?;
        let mut fold_bias = DeviceBuf::alloc(lib.clone(), unpadded_vocab * 2)?;
        unsafe {
            if let Some(bf16_lm) = lm_head.bf16_weight() {
                let rc1 = (lib.bf16_gemm_nn)(
                    bf16_lm.as_ptr(),
                    hidden_out_w.as_ptr(),
                    fold_weight.as_mut_ptr(),
                    unpadded_vocab as i32,
                    rank as i32,
                    h_dim as i32,
                    stream,
                );
                let rc2 = (lib.bf16_gemv)(
                    bf16_lm.as_ptr(),
                    hidden_out_b.as_ptr(),
                    fold_bias.as_mut_ptr(),
                    unpadded_vocab as i32,
                    h_dim as i32,
                    stream,
                );
                let _ = (lib.cuda_stream_sync)(stream);
                if rc1 != 0 || rc2 != 0 {
                    return Err(format!("dspark fold_weight init failed rc=({}, {})", rc1, rc2));
                }
            } else {
                // Chunked BF16 row dequant staging buffer, freed strictly before mem_get_info() (#153)
                let chunk_rows = 4096usize.min(unpadded_vocab.max(1));
                let mut temp_bf16 = DeviceBuf::alloc(lib.clone(), chunk_rows * h_dim * 2)?;
                let mut row_start = 0usize;
                while row_start < unpadded_vocab {
                    let cur_rows = (unpadded_vocab - row_start).min(chunk_rows);
                    lm_head.dequant_rows_to_bf16(
                        &lib,
                        temp_bf16.as_mut_ptr(),
                        row_start,
                        cur_rows,
                        stream,
                    )?;
                    let fold_w_dst = (fold_weight.as_mut_ptr() as *mut u8)
                        .add(row_start * rank * 2)
                        as *mut std::ffi::c_void;
                    let fold_b_dst = (fold_bias.as_mut_ptr() as *mut u8).add(row_start * 2)
                        as *mut std::ffi::c_void;
                    let rc1 = (lib.bf16_gemm_nn)(
                        temp_bf16.as_ptr(),
                        hidden_out_w.as_ptr(),
                        fold_w_dst,
                        cur_rows as i32,
                        rank as i32,
                        h_dim as i32,
                        stream,
                    );
                    let rc2 = (lib.bf16_gemv)(
                        temp_bf16.as_ptr(),
                        hidden_out_b.as_ptr(),
                        fold_b_dst,
                        cur_rows as i32,
                        h_dim as i32,
                        stream,
                    );
                    if rc1 != 0 || rc2 != 0 {
                        let _ = (lib.cuda_stream_sync)(stream);
                        return Err(format!(
                            "dspark quantized fold_weight init failed at row {} rc=({}, {})",
                            row_start, rc1, rc2
                        ));
                    }
                    row_start += cur_rows;
                }
                let _ = (lib.cuda_stream_sync)(stream);
                drop(temp_bf16);
            }
        }

        let n_layers = dims.num_hidden_layers;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("layers.{}", i);
            layers.push(DraftLayerWeights {
                is_local: dims.local_layer_ids.contains(&i),
                dflare_norm: load_mtp(&shard, &lib, &format!("{}.dflare_norm.weight", p))?,
                input_layernorm: load_mtp(&shard, &lib, &format!("{}.input_layernorm.weight", p))?,
                post_attention_layernorm: load_mtp(&shard, &lib, &format!("{}.post_attention_layernorm.weight", p))?,
                q_proj: load_mtp(&shard, &lib, &format!("{}.self_attn.q_proj.weight", p))?,
                k_proj: load_mtp(&shard, &lib, &format!("{}.self_attn.k_proj.weight", p))?,
                v_proj: load_mtp(&shard, &lib, &format!("{}.self_attn.v_proj.weight", p))?,
                k_proj_ctx: load_mtp(&shard, &lib, &format!("{}.self_attn.k_proj_ctx.weight", p))?,
                v_proj_ctx: load_mtp(&shard, &lib, &format!("{}.self_attn.v_proj_ctx.weight", p))?,
                o_proj: load_mtp(&shard, &lib, &format!("{}.self_attn.o_proj.weight", p))?,
                q_norm: load_mtp(&shard, &lib, &format!("{}.self_attn.q_norm.weight", p))?,
                k_norm: load_mtp(&shard, &lib, &format!("{}.self_attn.k_norm.weight", p))?,
                k_norm_ctx: load_mtp(&shard, &lib, &format!("{}.self_attn.k_norm_ctx.weight", p))?,
                gate_proj: load_mtp(&shard, &lib, &format!("{}.mlp.gate_proj.weight", p))?,
                up_proj: load_mtp(&shard, &lib, &format!("{}.mlp.up_proj.weight", p))?,
                down_proj: load_mtp(&shard, &lib, &format!("{}.mlp.down_proj.weight", p))?,
            });
        }
        let k_caches = Vec::new();
        let v_caches = Vec::new();

        let bsz = dims.block_size;
        let max_t = dims.max_batch_tokens;
        tracing::info!(
            layers = n_layers,
            hidden_size = h_dim,
            markov_rank = rank,
            block_size = bsz,
            draft_k = dims.draft_k,
            "Loaded native DSpark drafter (mtp.safetensors)"
        );
        Ok(Some(Self {
            fuse_alpha,
            mask_embed,
            final_norm,
            layers,
            markov_dflare_norm,
            markov_w1,
            rnn_proj_w,
            rnn_proj_b,
            fold_weight,
            fold_bias,
            k_caches,
            v_caches,
            ctx_mix: DeviceBuf::alloc(lib.clone(), max_t * h_dim * 2)?,
            ctx_k: DeviceBuf::alloc(lib.clone(), max_t * dims.kv_dim * 2)?,
            ctx_v: DeviceBuf::alloc(lib.clone(), max_t * dims.kv_dim * 2)?,
            x: DeviceBuf::alloc(lib.clone(), bsz * h_dim * 2)?,
            x_norm: DeviceBuf::alloc(lib.clone(), bsz * h_dim * 2)?,
            q: DeviceBuf::alloc(lib.clone(), bsz * dims.q_dim * 2)?,
            k_blk: DeviceBuf::alloc(lib.clone(), bsz * dims.kv_dim * 2)?,
            v_blk: DeviceBuf::alloc(lib.clone(), bsz * dims.kv_dim * 2)?,
            attn_out: DeviceBuf::alloc(lib.clone(), bsz * dims.q_dim * 2)?,
            proj_out: DeviceBuf::alloc(lib.clone(), bsz * h_dim * 2)?,
            mlp_gate: DeviceBuf::alloc(lib.clone(), bsz * dims.intermediate_size * 2)?,
            mlp_up: DeviceBuf::alloc(lib.clone(), bsz * dims.intermediate_size * 2)?,
            mlp_inter: DeviceBuf::alloc(lib.clone(), bsz * dims.intermediate_size * 2)?,
            draft_h: DeviceBuf::alloc(lib.clone(), bsz * h_dim * 2)?,
            base_logits: DeviceBuf::alloc(lib.clone(), dims.draft_k * unpadded_vocab * 2)?,
            f_rnn: DeviceBuf::alloc(lib.clone(), h_dim * 2)?,
            rnn_in: DeviceBuf::alloc(lib.clone(), dims.rnn_in_dim * 2)?,
            rnn_raw: DeviceBuf::alloc(lib.clone(), dims.rnn_out_dim * 2)?,
            rnn_state: DeviceBuf::alloc(lib.clone(), rank * 2)?,
            rnn_latent: DeviceBuf::alloc(lib.clone(), rank * 2)?,
            argmax_out: DeviceBuf::alloc(lib.clone(), 4)?,
            max_slots: 1,
            max_draft_batch: 1,
            max_blocks_per_seq: 1,
            slot_aux_last: [
                DeviceBuf::alloc(lib.clone(), h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), h_dim * 2)?,
                DeviceBuf::alloc(lib.clone(), h_dim * 2)?,
            ],
            slot_ctx_pos: vec![0usize; 1],
            slot_ctx_pos_dev: DeviceBuf::alloc(lib.clone(), 4)?,
            slot_block_tables_dev: DeviceBuf::alloc(lib.clone(), 4)?,
            d_batch_slots: DeviceBuf::alloc(lib.clone(), 4)?,
            d_batch_last_tok: DeviceBuf::alloc(lib.clone(), 4)?,
            d_cur_tokens: DeviceBuf::alloc(lib.clone(), 4)?,
            d_batch_ctx_pos: DeviceBuf::alloc(lib.clone(), 4)?,
            d_draft_tokens_out: DeviceBuf::alloc(lib.clone(), dims.draft_k.max(1) * 4)?,
            d_draft_sample_params: DeviceBuf::alloc(
                lib.clone(),
                dims.draft_k.max(1) * std::mem::size_of::<SampleParamsGpu>(),
            )?,
            d_draft_verify_params: DeviceBuf::alloc(
                lib.clone(),
                dims.draft_k.max(1) * std::mem::size_of::<SampleParamsGpu>(),
            )?,
            d_draft_z_max: DeviceBuf::alloc(lib.clone(), dims.draft_k.max(1) * 4)?,
            d_draft_log_z: DeviceBuf::alloc(lib.clone(), dims.draft_k.max(1) * 4)?,
            d_draft_best_idx: DeviceBuf::alloc(lib.clone(), dims.draft_k.max(1) * 4)?,
            d_fold_scratch_vals: DeviceBuf::alloc(lib.clone(), 256 * 4)?,
            d_fold_scratch_ids: DeviceBuf::alloc(lib.clone(), 256 * 4)?,
            d_draft_h_packed: DeviceBuf::alloc(lib.clone(), dims.draft_k.max(1) * h_dim * 2)?,
            d_lm_act_q: DeviceBuf::alloc(lib.clone(), dims.draft_k.max(1) * h_dim * 2)?,
            d_lm_act_sc: DeviceBuf::alloc(
                lib.clone(),
                dims.draft_k.max(1) * (h_dim.div_ceil(16).max(1) * 4),
            )?,
            draft_graphs: HashMap::new(),
            graphed_ptr_stamp: None,
            dims,
            lib,
        }))
    }

    /// Allocate DSpark BF16 KV caches for `max_kv_blocks` once VRAM budgeting has completed.
    pub fn allocate_kv_caches(&mut self, max_kv_blocks: usize) -> Result<(), String> {
        let n_layers = self.dims.num_hidden_layers;
        let kv_bytes = max_kv_blocks
            .max(1)
            .saturating_mul(self.dims.kv_block_tokens)
            .saturating_mul(self.dims.num_key_value_heads)
            .saturating_mul(self.dims.head_dim)
            .saturating_mul(2);
        let mut k_caches = Vec::with_capacity(n_layers);
        let mut v_caches = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            k_caches.push(DeviceBuf::alloc(self.lib.clone(), kv_bytes)?);
            v_caches.push(DeviceBuf::alloc(self.lib.clone(), kv_bytes)?);
        }
        self.k_caches = k_caches;
        self.v_caches = v_caches;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_load_with_block_size(
        model_dir: &Path,
        lib: Arc<KernelLibrary>,
        lm_head: &ParallelLMHead,
        max_kv_blocks: usize,
        cfg: &InklingConfig,
        max_batch_tokens: usize,
        kv_block_tokens_override: Option<usize>,
        stream: *mut std::ffi::c_void,
    ) -> Result<Option<Self>, String> {
        let Some(mut drafter) = Self::try_load_weights_and_scratch_with_block_size(
            model_dir,
            lib,
            lm_head,
            cfg,
            max_batch_tokens,
            kv_block_tokens_override,
            stream,
        )? else {
            return Ok(None);
        };
        drafter.allocate_kv_caches(max_kv_blocks)?;
        Ok(Some(drafter))
    }

    pub fn dims(&self) -> &DSparkDimensions {
        &self.dims
    }

    /// Byte size of one KV block (K or V) per DSpark layer.
    pub fn kv_block_bytes(&self) -> usize {
        self.dims.kv_block_tokens * self.dims.num_key_value_heads * self.dims.head_dim * 2
    }

    /// Copy `valid_tokens` rows of DSpark KV cache from `src_blk` to `dst_blk` across all draft layers (`#73`, `#76`).
    pub fn copy_kv_block(
        &mut self,
        src_blk: usize,
        dst_blk: usize,
        valid_tokens: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if src_blk == dst_blk || valid_tokens == 0 {
            return Ok(());
        }
        let blk_bytes = self.kv_block_bytes();
        let tok_bytes = self.dims.num_key_value_heads * self.dims.head_dim * 2;
        let copy_bytes = (valid_tokens.min(self.dims.kv_block_tokens) * tok_bytes).min(blk_bytes);
        let src_off = src_blk * blk_bytes;
        let dst_off = dst_blk * blk_bytes;
        for i in 0..self.layers.len() {
            if src_off + copy_bytes > self.k_caches[i].bytes || dst_off + copy_bytes > self.k_caches[i].bytes {
                return Err(format!(
                    "dspark copy_kv_block OOB: src={} dst={} bytes={}",
                    src_blk, dst_blk, self.k_caches[i].bytes
                ));
            }
            unsafe {
                let k_dst = (self.k_caches[i].as_mut_ptr() as *mut u8).add(dst_off) as *mut std::ffi::c_void;
                let k_src = (self.k_caches[i].as_ptr() as *const u8).add(src_off) as *const std::ffi::c_void;
                let rc1 = (self.lib.cuda_d2d)(k_dst, k_src, copy_bytes, stream);
                let v_dst = (self.v_caches[i].as_mut_ptr() as *mut u8).add(dst_off) as *mut std::ffi::c_void;
                let v_src = (self.v_caches[i].as_ptr() as *const u8).add(src_off) as *const std::ffi::c_void;
                let rc2 = (self.lib.cuda_d2d)(v_dst, v_src, copy_bytes, stream);
                if rc1 != 0 || rc2 != 0 {
                    return Err(format!("dspark copy_kv_block cuda_d2d failed rc=({}, {})", rc1, rc2));
                }
            }
        }
        Ok(())
    }

    /// Swap out one DSpark KV block across all layers (K then V per layer) into a host buffer (`#65`, `#76`).
    pub fn swap_out_kv_block(
        &self,
        blk_id: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<Vec<u8>, String> {
        let blk_bytes = self.kv_block_bytes();
        let off = blk_id * blk_bytes;
        let mut out = vec![0u8; self.layers.len() * 2 * blk_bytes];
        for i in 0..self.layers.len() {
            if off + blk_bytes > self.k_caches[i].bytes {
                return Err(format!("dspark swap_out_kv_block OOB blk_id={}", blk_id));
            }
            let base = i * 2 * blk_bytes;
            unsafe {
                let k_src = (self.k_caches[i].as_ptr() as *const u8).add(off) as *const std::ffi::c_void;
                let v_src = (self.v_caches[i].as_ptr() as *const u8).add(off) as *const std::ffi::c_void;
                let rc1 = (self.lib.cuda_d2h)(
                    out[base..base + blk_bytes].as_mut_ptr() as *mut std::ffi::c_void,
                    k_src,
                    blk_bytes,
                    stream,
                );
                let rc2 = (self.lib.cuda_d2h)(
                    out[base + blk_bytes..base + 2 * blk_bytes].as_mut_ptr() as *mut std::ffi::c_void,
                    v_src,
                    blk_bytes,
                    stream,
                );
                if rc1 != 0 || rc2 != 0 {
                    return Err(format!("dspark swap_out_kv_block d2h failed rc=({}, {})", rc1, rc2));
                }
            }
        }
        let s = unsafe { (self.lib.cuda_stream_sync)(stream) };
        if s != 0 {
            return Err(format!("dspark swap_out_kv_block sync failed rc={}", s));
        }
        Ok(out)
    }

    /// Swap in one DSpark KV block across all layers from a host buffer (`#65`, `#76`).
    pub fn swap_in_kv_block(
        &mut self,
        blk_id: usize,
        data: &[u8],
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let blk_bytes = self.kv_block_bytes();
        let expected = self.layers.len() * 2 * blk_bytes;
        if data.len() != expected {
            return Err(format!(
                "dspark swap_in_kv_block size mismatch: {} != {}",
                data.len(),
                expected
            ));
        }
        let off = blk_id * blk_bytes;
        for i in 0..self.layers.len() {
            if off + blk_bytes > self.k_caches[i].bytes {
                return Err(format!("dspark swap_in_kv_block OOB blk_id={}", blk_id));
            }
            let base = i * 2 * blk_bytes;
            unsafe {
                let k_dst = (self.k_caches[i].as_mut_ptr() as *mut u8).add(off) as *mut std::ffi::c_void;
                let v_dst = (self.v_caches[i].as_mut_ptr() as *mut u8).add(off) as *mut std::ffi::c_void;
                let rc1 = (self.lib.cuda_h2d)(
                    k_dst,
                    data[base..base + blk_bytes].as_ptr() as *const std::ffi::c_void,
                    blk_bytes,
                    stream,
                );
                let rc2 = (self.lib.cuda_h2d)(
                    v_dst,
                    data[base + blk_bytes..base + 2 * blk_bytes].as_ptr() as *const std::ffi::c_void,
                    blk_bytes,
                    stream,
                );
                if rc1 != 0 || rc2 != 0 {
                    return Err(format!("dspark swap_in_kv_block h2d failed rc=({}, {})", rc1, rc2));
                }
            }
        }
        let s = unsafe { (self.lib.cuda_stream_sync)(stream) };
        if s != 0 {
            return Err(format!("dspark swap_in_kv_block sync failed rc={}", s));
        }
        Ok(())
    }

    /// Ingest `T` committed target tokens' 4 aux hidden states into DSpark's paged context KV cache (`#76`).
    pub fn store_context_kv_paged(
        &mut self,
        aux: [*const std::ffi::c_void; 4],
        block_table: Option<&DeviceBuf>,
        start_pos: i32,
        t_len: i32,
        stream: *mut std::ffi::c_void,
    ) {
        if t_len <= 0 {
            return;
        }
        let h_i32 = self.dims.hidden_size as i32;
        let kv_dim_i32 = self.dims.kv_dim as i32;
        let kv_heads_i32 = self.dims.num_key_value_heads as i32;
        let head_dim_i32 = self.dims.head_dim as i32;
        let kv_block_tokens_i32 = self.dims.kv_block_tokens as i32;
        let eps = self.dims.rms_norm_eps;
        let rope_theta = self.dims.rope_theta;
        let bt_ptr = block_table.map_or(std::ptr::null(), |bt| bt.as_ptr() as *const i32);

        for (i, lw) in self.layers.iter().enumerate() {
            let a = self.fuse_alpha[i.min(3)];
            unsafe {
                (self.lib.dspark_mix_norm_bf16)(
                    aux[0],
                    aux[1],
                    aux[2],
                    aux[3],
                    a[0],
                    a[1],
                    a[2],
                    a[3],
                    lw.dflare_norm.as_ptr(),
                    self.ctx_mix.as_mut_ptr(),
                    t_len,
                    h_i32,
                    eps,
                    stream,
                );
                if let Some(f_qkv) = self.lib.bf16_gemm_qkv_batch {
                    f_qkv(
                        std::ptr::null(),
                        lw.k_proj_ctx.as_ptr(),
                        lw.v_proj_ctx.as_ptr(),
                        std::ptr::null(),
                        self.ctx_mix.as_ptr(),
                        self.ctx_mix.as_ptr(),
                        std::ptr::null_mut(),
                        self.ctx_k.as_mut_ptr(),
                        self.ctx_v.as_mut_ptr(),
                        t_len,
                        0,
                        kv_dim_i32,
                        h_i32,
                        stream,
                    );
                } else {
                    (self.lib.bf16_gemm_batch)(
                        lw.k_proj_ctx.as_ptr(),
                        self.ctx_mix.as_ptr(),
                        self.ctx_k.as_mut_ptr(),
                        t_len,
                        kv_dim_i32,
                        h_i32,
                        stream,
                    );
                    (self.lib.bf16_gemm_batch)(
                        lw.v_proj_ctx.as_ptr(),
                        self.ctx_mix.as_ptr(),
                        self.ctx_v.as_mut_ptr(),
                        t_len,
                        kv_dim_i32,
                        h_i32,
                        stream,
                    );
                }
                if self.lib.qk_norm_rope_multi_bf16.is_some() {
                    let rope_gpu = self.dims.rope_cfg.to_gpu_abi(std::ptr::null());
                    let _ = self.lib.qk_norm_rope_multi_bf16(
                        self.ctx_k.as_mut_ptr(),
                        std::ptr::null_mut(),
                        lw.k_norm_ctx.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        start_pos,
                        t_len as usize,
                        kv_heads_i32 as usize,
                        0,
                        head_dim_i32 as usize,
                        eps,
                        &rope_gpu,
                        stream,
                    );
                } else {
                    (self.lib.dspark_head_norm_rope_bf16)(
                        self.ctx_k.as_mut_ptr(),
                        lw.k_norm_ctx.as_ptr(),
                        start_pos,
                        t_len,
                        kv_heads_i32,
                        head_dim_i32,
                        rope_theta,
                        eps,
                        stream,
                    );
                }
                (self.lib.write_kv_batch_bf16)(
                    self.ctx_k.as_ptr(),
                    self.ctx_v.as_ptr(),
                    self.k_caches[i].as_mut_ptr(),
                    self.v_caches[i].as_mut_ptr(),
                    bt_ptr,
                    start_pos,
                    t_len,
                    kv_block_tokens_i32,
                    kv_heads_i32,
                    head_dim_i32,
                    stream,
                );
            }
        }
    }

    /// Draft `draft_k = block_size - 1` speculative tokens in parallel from `last_tok` at `ctx_len`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &mut self,
        last_tok: i32,
        ctx_len: i32,
        aux_last: [*const std::ffi::c_void; 4],
        embed_tokens: &DeviceBuf,
        embed_norm: &DeviceBuf,
        lm_head: &ParallelLMHead,
        block_table: &DeviceBuf,
        stream: *mut std::ffi::c_void,
    ) -> Result<Vec<i32>, String> {
        let h_usize = self.dims.hidden_size;
        let h_i32 = h_usize as i32;
        let h_bytes = h_usize * 2;
        let bsz = self.dims.block_size;
        let bsz_i32 = bsz as i32;
        let draft_k = self.dims.draft_k;
        let q_dim_i32 = self.dims.q_dim as i32;
        let kv_dim_i32 = self.dims.kv_dim as i32;
        let n_heads_i32 = self.dims.num_attention_heads as i32;
        let n_kv_heads_i32 = self.dims.num_key_value_heads as i32;
        let head_dim_i32 = self.dims.head_dim as i32;
        let kv_block_tokens_i32 = self.dims.kv_block_tokens as i32;
        let inter_i32 = self.dims.intermediate_size as i32;
        let unpadded_vocab = self.dims.unpadded_vocab;
        let unpadded_vocab_i32 = unpadded_vocab as i32;
        let rank = self.dims.markov_rank;
        let rank_i32 = rank as i32;
        let rnn_in_i32 = self.dims.rnn_in_dim as i32;
        let rnn_out_i32 = self.dims.rnn_out_dim as i32;
        let swa_window = self.dims.sliding_window_size as i32;
        let eps = self.dims.rms_norm_eps;
        let rope_theta = self.dims.rope_theta;
        let scale = 1.0f32 / (self.dims.head_dim as f32).sqrt();

        unsafe {
            // 1. Build block_size-token input block: slot 0 = embed_norm(embed(last_tok)), slots 1..block_size = mask_embed
            (self.lib.embedding_lookup_bf16)(
                embed_tokens.as_ptr(),
                self.proj_out.as_mut_ptr(),
                last_tok,
                h_i32,
                stream,
            );
            (self.lib.rmsnorm_bf16)(
                self.proj_out.as_ptr(),
                embed_norm.as_ptr(),
                self.x.as_mut_ptr(),
                1,
                h_i32,
                eps,
                stream,
            );
            for s in 1..bsz {
                let dst = (self.x.as_mut_ptr() as *mut u8).add(s * h_bytes) as *mut std::ffi::c_void;
                (self.lib.cuda_d2d)(dst, self.mask_embed.as_ptr(), h_bytes, stream);
            }

            // 2. Run dense BF16 draft layers over block_size with bidirectional block attention
            for (i, lw) in self.layers.iter().enumerate() {
                (self.lib.rmsnorm_bf16)(
                    self.x.as_ptr(),
                    lw.input_layernorm.as_ptr(),
                    self.x_norm.as_mut_ptr(),
                    bsz_i32,
                    h_i32,
                    eps,
                    stream,
                );
                if let Some(f_qkv) = self.lib.bf16_gemm_qkv_batch {
                    f_qkv(
                        lw.q_proj.as_ptr(),
                        lw.k_proj.as_ptr(),
                        lw.v_proj.as_ptr(),
                        self.x_norm.as_ptr(),
                        self.x_norm.as_ptr(),
                        self.x_norm.as_ptr(),
                        self.q.as_mut_ptr(),
                        self.k_blk.as_mut_ptr(),
                        self.v_blk.as_mut_ptr(),
                        bsz_i32,
                        q_dim_i32,
                        kv_dim_i32,
                        h_i32,
                        stream,
                    );
                } else {
                    (self.lib.bf16_gemm_batch)(
                        lw.q_proj.as_ptr(),
                        self.x_norm.as_ptr(),
                        self.q.as_mut_ptr(),
                        bsz_i32,
                        q_dim_i32,
                        h_i32,
                        stream,
                    );
                    (self.lib.bf16_gemm_batch)(
                        lw.k_proj.as_ptr(),
                        self.x_norm.as_ptr(),
                        self.k_blk.as_mut_ptr(),
                        bsz_i32,
                        kv_dim_i32,
                        h_i32,
                        stream,
                    );
                    (self.lib.bf16_gemm_batch)(
                        lw.v_proj.as_ptr(),
                        self.x_norm.as_ptr(),
                        self.v_blk.as_mut_ptr(),
                        bsz_i32,
                        kv_dim_i32,
                        h_i32,
                        stream,
                    );
                }
                if self.lib.qk_norm_rope_multi_bf16.is_some() {
                    let rope_gpu = self.dims.rope_cfg.to_gpu_abi(std::ptr::null());
                    self.lib.qk_norm_rope_multi_bf16(
                        self.q.as_mut_ptr(),
                        self.k_blk.as_mut_ptr(),
                        lw.q_norm.as_ptr(),
                        lw.k_norm.as_ptr(),
                        std::ptr::null(),
                        ctx_len,
                        bsz_i32 as usize,
                        n_heads_i32 as usize,
                        n_kv_heads_i32 as usize,
                        head_dim_i32 as usize,
                        eps,
                        &rope_gpu,
                        stream,
                    )?;
                } else {
                    (self.lib.dspark_head_norm_rope_bf16)(
                        self.q.as_mut_ptr(),
                        lw.q_norm.as_ptr(),
                        ctx_len,
                        bsz_i32,
                        n_heads_i32,
                        head_dim_i32,
                        rope_theta,
                        eps,
                        stream,
                    );
                    (self.lib.dspark_head_norm_rope_bf16)(
                        self.k_blk.as_mut_ptr(),
                        lw.k_norm.as_ptr(),
                        ctx_len,
                        bsz_i32,
                        n_kv_heads_i32,
                        head_dim_i32,
                        rope_theta,
                        eps,
                        stream,
                    );
                }

                let swa = if lw.is_local { swa_window } else { 0 };
                (self.lib.dspark_block_attn_bf16)(
                    self.q.as_ptr(),
                    self.k_caches[i].as_ptr(),
                    self.v_caches[i].as_ptr(),
                    self.k_blk.as_ptr(),
                    self.v_blk.as_ptr(),
                    block_table.as_ptr() as *const i32,
                    self.attn_out.as_mut_ptr(),
                    ctx_len,
                    bsz_i32,
                    n_heads_i32,
                    n_kv_heads_i32,
                    head_dim_i32,
                    kv_block_tokens_i32,
                    swa,
                    scale,
                    stream,
                );
                (self.lib.bf16_gemm_batch)(
                    lw.o_proj.as_ptr(),
                    self.attn_out.as_ptr(),
                    self.proj_out.as_mut_ptr(),
                    bsz_i32,
                    h_i32,
                    q_dim_i32,
                    stream,
                );
                self.lib.fused_add_rms_norm_bf16(
                    self.x.as_mut_ptr(),
                    self.proj_out.as_ptr(),
                    lw.post_attention_layernorm.as_ptr(),
                    self.x_norm.as_mut_ptr(),
                    bsz_i32 as usize,
                    h_i32 as usize,
                    eps,
                    stream,
                )?;
                (self.lib.bf16_gemm_batch)(
                    lw.gate_proj.as_ptr(),
                    self.x_norm.as_ptr(),
                    self.mlp_gate.as_mut_ptr(),
                    bsz_i32,
                    inter_i32,
                    h_i32,
                    stream,
                );
                (self.lib.bf16_gemm_batch)(
                    lw.up_proj.as_ptr(),
                    self.x_norm.as_ptr(),
                    self.mlp_up.as_mut_ptr(),
                    bsz_i32,
                    inter_i32,
                    h_i32,
                    stream,
                );
                (self.lib.swiglu_bf16)(
                    self.mlp_gate.as_ptr(),
                    self.mlp_up.as_ptr(),
                    self.mlp_inter.as_mut_ptr(),
                    bsz_i32 * inter_i32,
                    stream,
                );
                (self.lib.bf16_gemm_batch)(
                    lw.down_proj.as_ptr(),
                    self.mlp_inter.as_ptr(),
                    self.proj_out.as_mut_ptr(),
                    bsz_i32,
                    h_i32,
                    inter_i32,
                    stream,
                );
                (self.lib.add_bf16)(
                    self.x.as_ptr(),
                    self.proj_out.as_ptr(),
                    self.x.as_mut_ptr(),
                    bsz_i32 * h_i32,
                    stream,
                );
            }
            (self.lib.rmsnorm_bf16)(
                self.x.as_ptr(),
                self.final_norm.as_ptr(),
                self.draft_h.as_mut_ptr(),
                bsz_i32,
                h_i32,
                eps,
                stream,
            );

            // 3. Compute f_rnn from last committed token's 4 aux features
            let am = self.fuse_alpha[3];
            (self.lib.dspark_mix_norm_bf16)(
                aux_last[0],
                aux_last[1],
                aux_last[2],
                aux_last[3],
                am[0],
                am[1],
                am[2],
                am[3],
                self.markov_dflare_norm.as_ptr(),
                self.f_rnn.as_mut_ptr(),
                1,
                h_i32,
                eps,
                stream,
            );
            // Zero initial RNN state [rank]
            (self.lib.cuda_memset_zero)(self.rnn_state.as_mut_ptr(), rank * 2, stream);
            // Copy constant f_rnn into rnn_in[2*rank + H .. rnn_in_dim)
            let f_rnn_dst = (self.rnn_in.as_mut_ptr() as *mut u8)
                .add((2 * rank + h_usize) * 2) as *mut std::ffi::c_void;
            (self.lib.cuda_d2d)(f_rnn_dst, self.f_rnn.as_ptr(), h_bytes, stream);

            // 4. Compute base_logits[draft_k, unpadded_vocab] ONCE via ParallelLMHead
            let dh_base = (self.draft_h.as_ptr() as *const u8).add(h_bytes) as *const std::ffi::c_void;
            lm_head.forward(
                &self.lib,
                dh_base,
                self.base_logits.as_mut_ptr(),
                self.d_lm_act_q.as_mut_ptr(),
                self.d_lm_act_sc.as_mut_ptr(),
                std::ptr::null_mut(),
                draft_k,
                unpadded_vocab,
                None,
                stream,
            )?;

            // 5. Recurrent Markov head using pre-folded rank projection (0 mid-loop stream syncs!)
            let mut drafted = vec![0i32; draft_k];
            let row_bytes = unpadded_vocab * 2;
            let rank_bytes = rank * 2;
            let has_batch_fold = self.lib.dspark_fold_logits_argmax_batch_bf16.is_some();
            if has_batch_fold {
                for step in 0..draft_k {
                    // rnn_in = [state(rank), markov_w1[prev_tok](rank), draft_h[step+1](H), f_rnn(H)]
                    (self.lib.cuda_d2d)(self.rnn_in.as_mut_ptr(), self.rnn_state.as_ptr(), rank_bytes, stream);
                    let w1_dst = (self.rnn_in.as_mut_ptr() as *mut u8).add(rank_bytes) as *mut std::ffi::c_void;
                    if step == 0 {
                        (self.lib.embedding_lookup_bf16)(
                            self.markov_w1.as_ptr(),
                            w1_dst,
                            last_tok,
                            rank_i32,
                            stream,
                        );
                    } else {
                        (self.lib.embedding_lookup_bf16_batch)(
                            self.markov_w1.as_ptr(),
                            w1_dst,
                            self.argmax_out.as_ptr() as *const i32,
                            1,
                            rank_i32,
                            stream,
                        );
                    }
                    let dh_src = (self.draft_h.as_ptr() as *const u8).add((step + 1) * h_bytes) as *const std::ffi::c_void;
                    let dh_dst = (self.rnn_in.as_mut_ptr() as *mut u8).add(2 * rank_bytes) as *mut std::ffi::c_void;
                    (self.lib.cuda_d2d)(dh_dst, dh_src, h_bytes, stream);

                    (self.lib.bf16_gemv)(
                        self.rnn_proj_w.as_ptr(),
                        self.rnn_in.as_ptr(),
                        self.rnn_raw.as_mut_ptr(),
                        rnn_out_i32,
                        rnn_in_i32,
                        stream,
                    );
                    (self.lib.dspark_markov_gate_bf16)(
                        self.rnn_raw.as_ptr(),
                        self.rnn_proj_b.as_ptr(),
                        self.rnn_state.as_mut_ptr(),
                        self.rnn_latent.as_mut_ptr(),
                        rank_i32,
                        stream,
                    );
                    let base_row = (self.base_logits.as_ptr() as *const u8).add(step * row_bytes) as *const std::ffi::c_void;
                    self.lib.dspark_fold_logits_argmax_batch_bf16(
                        self.fold_weight.as_ptr(),
                        self.fold_bias.as_ptr(),
                        base_row,
                        self.rnn_latent.as_ptr(),
                        self.d_fold_scratch_vals.as_mut_ptr() as *mut f32,
                        self.d_fold_scratch_ids.as_mut_ptr() as *mut i32,
                        self.argmax_out.as_mut_ptr() as *mut i32,
                        self.d_draft_tokens_out.as_mut_ptr() as *mut i32,
                        1,
                        unpadded_vocab,
                        rank,
                        unpadded_vocab,
                        0,
                        draft_k,
                        step,
                        stream,
                    )?;
                }
                let rc = (self.lib.cuda_d2h)(
                    drafted.as_mut_ptr() as *mut std::ffi::c_void,
                    self.d_draft_tokens_out.as_ptr(),
                    draft_k * 4,
                    stream,
                );
                if rc != 0 {
                    return Err(format!("dspark batch argmax d2h failed rc={}", rc));
                }
                let s = (self.lib.cuda_stream_sync)(stream);
                if s != 0 {
                    return Err(format!("dspark stream_sync failed rc={}", s));
                }
            } else {
                let mut prev_tok = last_tok;
                for (step, draft_slot) in drafted.iter_mut().enumerate() {
                    (self.lib.cuda_d2d)(self.rnn_in.as_mut_ptr(), self.rnn_state.as_ptr(), rank_bytes, stream);
                    let w1_dst = (self.rnn_in.as_mut_ptr() as *mut u8).add(rank_bytes) as *mut std::ffi::c_void;
                    (self.lib.embedding_lookup_bf16)(
                        self.markov_w1.as_ptr(),
                        w1_dst,
                        prev_tok,
                        rank_i32,
                        stream,
                    );
                    let dh_src = (self.draft_h.as_ptr() as *const u8).add((step + 1) * h_bytes) as *const std::ffi::c_void;
                    let dh_dst = (self.rnn_in.as_mut_ptr() as *mut u8).add(2 * rank_bytes) as *mut std::ffi::c_void;
                    (self.lib.cuda_d2d)(dh_dst, dh_src, h_bytes, stream);

                    (self.lib.bf16_gemv)(
                        self.rnn_proj_w.as_ptr(),
                        self.rnn_in.as_ptr(),
                        self.rnn_raw.as_mut_ptr(),
                        rnn_out_i32,
                        rnn_in_i32,
                        stream,
                    );
                    (self.lib.dspark_markov_gate_bf16)(
                        self.rnn_raw.as_ptr(),
                        self.rnn_proj_b.as_ptr(),
                        self.rnn_state.as_mut_ptr(),
                        self.rnn_latent.as_mut_ptr(),
                        rank_i32,
                        stream,
                    );
                    let base_row = (self.base_logits.as_ptr() as *const u8).add(step * row_bytes) as *const std::ffi::c_void;
                    (self.lib.dspark_fold_logits_argmax_bf16)(
                        self.fold_weight.as_ptr(),
                        self.fold_bias.as_ptr(),
                        base_row,
                        self.rnn_latent.as_ptr(),
                        self.argmax_out.as_mut_ptr() as *mut i32,
                        unpadded_vocab_i32,
                        stream,
                    );
                    let mut tok_bytes = [0u8; 4];
                    let rc = (self.lib.cuda_d2h)(
                        tok_bytes.as_mut_ptr() as *mut std::ffi::c_void,
                        self.argmax_out.as_ptr(),
                        4,
                        stream,
                    );
                    if rc != 0 {
                        return Err(format!("dspark argmax d2h failed rc={}", rc));
                    }
                    let s = (self.lib.cuda_stream_sync)(stream);
                    if s != 0 {
                        return Err(format!("dspark stream_sync failed rc={}", s));
                    }
                    prev_tok = i32::from_le_bytes(tok_bytes);
                    *draft_slot = prev_tok;
                }
            }
            Ok(drafted)
        }
    }

    // ========================================================================
    // Batched, Per-Slot APC, LoopCD & CUDA-Graphed Speculative Methods (#162, #168, #169, #171-#174)
    // ========================================================================

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn max_draft_batch(&self) -> usize {
        self.max_draft_batch
    }

    pub fn graph_cache_len(&self) -> usize {
        self.draft_graphs.len()
    }

    pub fn max_blocks_per_seq(&self) -> usize {
        self.max_blocks_per_seq
    }

    pub fn slot_ctx_pos(&self, slot_id: usize) -> Option<usize> {
        self.slot_ctx_pos.get(slot_id).copied()
    }

    pub fn copy_slot_state(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if src_slot >= self.max_slots || dst_slot >= self.max_slots {
            return Err(format!(
                "copy_slot_state: slot out of range src={} dst={} max_slots={}",
                src_slot, dst_slot, self.max_slots
            ));
        }
        if src_slot == dst_slot {
            return Ok(());
        }
        let h_bytes = self.dims.hidden_size * 2;
        let src_off = src_slot * h_bytes;
        let dst_off = dst_slot * h_bytes;
        unsafe {
            for k in 0..4 {
                let src = (self.slot_aux_last[k].as_ptr() as *const u8).add(src_off)
                    as *const std::ffi::c_void;
                let dst = (self.slot_aux_last[k].as_mut_ptr() as *mut u8).add(dst_off)
                    as *mut std::ffi::c_void;
                let rc = (self.lib.cuda_d2d)(dst, src, h_bytes, stream);
                if rc != 0 {
                    return Err(format!("copy_slot_state aux d2d failed rc={}", rc));
                }
            }
        }
        let pos = self.slot_ctx_pos.get(src_slot).copied().unwrap_or(0);
        self.set_slot_ctx_pos(dst_slot, pos, stream)?;
        Ok(())
    }

    pub fn capture_slot_aux_snapshot(
        &self,
        slot_id: usize,
        dst_ptrs: [*mut std::ffi::c_void; 4],
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "capture_slot_aux_snapshot: slot out of range slot={} max_slots={}",
                slot_id, self.max_slots
            ));
        }
        let h_bytes = self.dims.hidden_size * 2;
        let src_off = slot_id * h_bytes;
        unsafe {
            for k in 0..4 {
                let src = (self.slot_aux_last[k].as_ptr() as *const u8).add(src_off)
                    as *const std::ffi::c_void;
                let rc = (self.lib.cuda_d2d)(dst_ptrs[k], src, h_bytes, stream);
                if rc != 0 {
                    return Err(format!("capture_slot_aux_snapshot d2d failed rc={}", rc));
                }
            }
        }
        Ok(())
    }

    pub fn restore_slot_aux_snapshot(
        &mut self,
        dst_slot: usize,
        src_ptrs: [*const std::ffi::c_void; 4],
        ctx_pos: usize,
        aux_ready: bool,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if dst_slot >= self.max_slots {
            return Err(format!(
                "restore_slot_aux_snapshot: slot out of range slot={} max_slots={}",
                dst_slot, self.max_slots
            ));
        }
        if aux_ready {
            let h_bytes = self.dims.hidden_size * 2;
            let dst_off = dst_slot * h_bytes;
            unsafe {
                for k in 0..4 {
                    let dst = (self.slot_aux_last[k].as_mut_ptr() as *mut u8).add(dst_off)
                        as *mut std::ffi::c_void;
                    let rc = (self.lib.cuda_d2d)(dst, src_ptrs[k], h_bytes, stream);
                    if rc != 0 {
                        return Err(format!("restore_slot_aux_snapshot d2d failed rc={}", rc));
                    }
                }
            }
        }
        self.set_slot_ctx_pos(dst_slot, ctx_pos, stream)?;
        Ok(())
    }

    pub fn sync_slot_block_table_from_dev(
        &mut self,
        slot_id: usize,
        src_slot_bt_dev: *const std::ffi::c_void,
        src_max_blocks_per_seq: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "sync_slot_block_table_from_dev: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        let copy_blocks = src_max_blocks_per_seq.min(self.max_blocks_per_seq);
        if copy_blocks == 0 {
            return Ok(());
        }
        unsafe {
            let src = (src_slot_bt_dev as *const u8).add(slot_id * src_max_blocks_per_seq * 4)
                as *const std::ffi::c_void;
            let dst = (self.slot_block_tables_dev.as_mut_ptr() as *mut u8)
                .add(slot_id * self.max_blocks_per_seq * 4)
                as *mut std::ffi::c_void;
            let rc = (self.lib.cuda_d2d)(dst, src, copy_blocks * 4, stream);
            if rc != 0 {
                return Err(format!(
                    "sync_slot_block_table_from_dev d2d failed rc={}",
                    rc
                ));
            }
        }
        Ok(())
    }

    pub fn slot_aux_last_ptrs(&self) -> [*const std::ffi::c_void; 4] {
        [
            self.slot_aux_last[0].as_ptr(),
            self.slot_aux_last[1].as_ptr(),
            self.slot_aux_last[2].as_ptr(),
            self.slot_aux_last[3].as_ptr(),
        ]
    }

    pub fn slot_aux_last_ptrs_for_slot(
        &self,
        slot_id: usize,
    ) -> Result<[*const std::ffi::c_void; 4], String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "slot_aux_last_ptrs_for_slot: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        let off = slot_id * self.dims.hidden_size * 2;
        unsafe {
            Ok([
                (self.slot_aux_last[0].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                (self.slot_aux_last[1].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                (self.slot_aux_last[2].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
                (self.slot_aux_last[3].as_ptr() as *const u8).add(off) as *const std::ffi::c_void,
            ])
        }
    }

    pub fn slot_block_tables_dev(&self) -> &DeviceBuf {
        &self.slot_block_tables_dev
    }

    pub fn draft_tokens_dev(&self) -> &DeviceBuf {
        &self.d_draft_tokens_out
    }

    pub fn draft_logits_dev(&self) -> &DeviceBuf {
        &self.base_logits
    }

    pub fn draft_z_max_dev(&self) -> &DeviceBuf {
        &self.d_draft_z_max
    }

    pub fn draft_log_z_dev(&self) -> &DeviceBuf {
        &self.d_draft_log_z
    }

    pub fn draft_sample_params_dev(&self) -> &DeviceBuf {
        &self.d_draft_sample_params
    }

    pub fn draft_verify_params_dev(&self) -> &DeviceBuf {
        &self.d_draft_verify_params
    }

    /// Resize drafter scratch buffers and per-slot APC/KV state for continuous batching (`B >= 1`).
    pub fn configure_batched_scratch(
        &mut self,
        max_slots: usize,
        max_draft_batch: usize,
        max_blocks_per_seq: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if max_slots == 0 || max_draft_batch == 0 || max_blocks_per_seq == 0 {
            return Err("configure_batched_scratch requires max_slots, max_draft_batch, max_blocks_per_seq >= 1".into());
        }
        let h_dim = self.dims.hidden_size;
        let bsz = self.dims.block_size;
        let draft_k = self.dims.draft_k.max(1);
        let rank = self.dims.markov_rank;
        let unpadded_vocab = self.dims.unpadded_vocab;
        let b_bsz = max_draft_batch.saturating_mul(bsz);
        let b_dk = max_draft_batch.saturating_mul(draft_k);

        self.x = DeviceBuf::alloc(self.lib.clone(), b_bsz * h_dim * 2)?;
        self.x_norm = DeviceBuf::alloc(self.lib.clone(), b_bsz * h_dim * 2)?;
        self.q = DeviceBuf::alloc(self.lib.clone(), b_bsz * self.dims.q_dim * 2)?;
        self.k_blk = DeviceBuf::alloc(self.lib.clone(), b_bsz * self.dims.kv_dim * 2)?;
        self.v_blk = DeviceBuf::alloc(self.lib.clone(), b_bsz * self.dims.kv_dim * 2)?;
        self.attn_out = DeviceBuf::alloc(self.lib.clone(), b_bsz * self.dims.q_dim * 2)?;
        self.proj_out = DeviceBuf::alloc(self.lib.clone(), b_bsz * h_dim * 2)?;
        self.mlp_gate = DeviceBuf::alloc(self.lib.clone(), b_bsz * self.dims.intermediate_size * 2)?;
        self.mlp_up = DeviceBuf::alloc(self.lib.clone(), b_bsz * self.dims.intermediate_size * 2)?;
        self.mlp_inter = DeviceBuf::alloc(self.lib.clone(), b_bsz * self.dims.intermediate_size * 2)?;
        self.draft_h = DeviceBuf::alloc(self.lib.clone(), b_bsz * h_dim * 2)?;
        self.base_logits = DeviceBuf::alloc(self.lib.clone(), b_dk * unpadded_vocab * 2)?;
        self.f_rnn = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * h_dim * 2)?;
        self.rnn_in = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * self.dims.rnn_in_dim * 2)?;
        self.rnn_raw = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * self.dims.rnn_out_dim * 2)?;
        self.rnn_state = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * rank * 2)?;
        self.rnn_latent = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * rank * 2)?;

        self.slot_aux_last = [
            DeviceBuf::alloc(self.lib.clone(), max_slots * h_dim * 2)?,
            DeviceBuf::alloc(self.lib.clone(), max_slots * h_dim * 2)?,
            DeviceBuf::alloc(self.lib.clone(), max_slots * h_dim * 2)?,
            DeviceBuf::alloc(self.lib.clone(), max_slots * h_dim * 2)?,
        ];
        self.slot_ctx_pos = vec![0usize; max_slots];
        self.slot_ctx_pos_dev = DeviceBuf::alloc(self.lib.clone(), max_slots * 4)?;
        self.slot_ctx_pos_dev.zero()?;
        self.slot_block_tables_dev =
            DeviceBuf::alloc(self.lib.clone(), max_slots * max_blocks_per_seq * 4)?;
        let neg_ones = vec![-1i32; max_slots * max_blocks_per_seq];
        unsafe {
            self.lib.h2d_async(
                self.slot_block_tables_dev.as_mut_ptr(),
                neg_ones.as_ptr() as *const std::ffi::c_void,
                neg_ones.len() * 4,
                stream,
            )?;
        }

        self.d_batch_slots = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * 4)?;
        self.d_batch_last_tok = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * 4)?;
        self.d_cur_tokens = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * 4)?;
        self.d_batch_ctx_pos = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * 4)?;
        self.d_draft_tokens_out = DeviceBuf::alloc(self.lib.clone(), b_dk * 4)?;
        self.d_draft_sample_params = DeviceBuf::alloc(
            self.lib.clone(),
            b_dk * std::mem::size_of::<SampleParamsGpu>(),
        )?;
        self.d_draft_verify_params = DeviceBuf::alloc(
            self.lib.clone(),
            b_dk * std::mem::size_of::<SampleParamsGpu>(),
        )?;
        self.d_draft_z_max = DeviceBuf::alloc(self.lib.clone(), b_dk * 4)?;
        self.d_draft_log_z = DeviceBuf::alloc(self.lib.clone(), b_dk * 4)?;
        self.d_draft_best_idx = DeviceBuf::alloc(self.lib.clone(), b_dk * 4)?;
        self.d_fold_scratch_vals = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * 256 * 4)?;
        self.d_fold_scratch_ids = DeviceBuf::alloc(self.lib.clone(), max_draft_batch * 256 * 4)?;
        self.d_draft_h_packed = DeviceBuf::alloc(self.lib.clone(), b_dk * h_dim * 2)?;
        self.d_lm_act_q = DeviceBuf::alloc(self.lib.clone(), b_dk * h_dim * 2)?;
        self.d_lm_act_sc = DeviceBuf::alloc(
            self.lib.clone(),
            b_dk * (h_dim.div_ceil(16).max(1) * 4),
        )?;

        self.max_slots = max_slots;
        self.max_draft_batch = max_draft_batch;
        self.max_blocks_per_seq = max_blocks_per_seq;
        self.draft_graphs.clear();
        self.graphed_ptr_stamp = None;
        Ok(())
    }

    /// Capture each sequence's last-token 4-layer target aux features into `slot_aux_last`
    /// at the end of varlen/APC prefills (`#172`).
    pub fn capture_varlen_aux(
        &mut self,
        aux_varlen: [*const std::ffi::c_void; 4],
        seq_starts_dev: *const i32,
        seq_slot_ids_dev: *const i32,
        num_seqs: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if num_seqs == 0 {
            return Ok(());
        }
        unsafe {
            self.lib.dspark_capture_varlen_aux_bf16(
                aux_varlen[0],
                aux_varlen[1],
                aux_varlen[2],
                aux_varlen[3],
                seq_starts_dev,
                seq_slot_ids_dev,
                self.slot_aux_last[0].as_mut_ptr(),
                self.slot_aux_last[1].as_mut_ptr(),
                self.slot_aux_last[2].as_mut_ptr(),
                self.slot_aux_last[3].as_mut_ptr(),
                num_seqs,
                self.dims.hidden_size,
                stream,
            )
        }
    }

    /// Update `slot_id`'s DSpark paged context KV, per-slot `slot_aux_last`, and `slot_ctx_pos` (`#168`, `#171`, `#172`).
    pub fn commit_slot_aux_and_ctx(
        &mut self,
        slot_id: usize,
        aux_last: [*const std::ffi::c_void; 4],
        block_table_dev: Option<&DeviceBuf>,
        start_pos: usize,
        t_len: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "commit_slot_aux_and_ctx: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        if t_len == 0 {
            return Ok(());
        }
        self.store_context_kv_paged(
            aux_last,
            block_table_dev,
            start_pos as i32,
            t_len as i32,
            stream,
        );
        let h_bytes = self.dims.hidden_size * 2;
        let src_off = (t_len - 1) * h_bytes;
        let dst_off = slot_id * h_bytes;
        unsafe {
            for k in 0..4 {
                let src = (aux_last[k] as *const u8).add(src_off) as *const std::ffi::c_void;
                let dst = (self.slot_aux_last[k].as_mut_ptr() as *mut u8).add(dst_off)
                    as *mut std::ffi::c_void;
                let rc = (self.lib.cuda_d2d)(dst, src, h_bytes, stream);
                if rc != 0 {
                    return Err(format!("commit_slot_aux_and_ctx d2d failed rc={}", rc));
                }
            }
        }
        self.set_slot_ctx_pos(slot_id, start_pos + t_len, stream)?;
        Ok(())
    }

    pub fn set_slot_ctx_pos(
        &mut self,
        slot_id: usize,
        ctx_pos: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "set_slot_ctx_pos: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        self.slot_ctx_pos[slot_id] = ctx_pos;
        let pos_i32 = ctx_pos as i32;
        unsafe {
            let dst = (self.slot_ctx_pos_dev.as_mut_ptr() as *mut u8).add(slot_id * 4)
                as *mut std::ffi::c_void;
            self.lib
                .h2d_async(dst, &pos_i32 as *const i32 as *const std::ffi::c_void, 4, stream)
        }
    }

    pub fn sync_slot_block_table(
        &mut self,
        slot_id: usize,
        block_table: &[i32],
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        if slot_id >= self.max_slots {
            return Err(format!(
                "sync_slot_block_table: slot_id {} >= max_slots {}",
                slot_id, self.max_slots
            ));
        }
        let mut padded = vec![-1i32; self.max_blocks_per_seq];
        let n = block_table.len().min(self.max_blocks_per_seq);
        padded[..n].copy_from_slice(&block_table[..n]);
        unsafe {
            let dst = (self.slot_block_tables_dev.as_mut_ptr() as *mut u8)
                .add(slot_id * self.max_blocks_per_seq * 4)
                as *mut std::ffi::c_void;
            self.lib.h2d_async(
                dst,
                padded.as_ptr() as *const std::ffi::c_void,
                padded.len() * 4,
                stream,
            )
        }
    }

    /// Execute the `k`-step batched DSpark-7 draft loop inside a captured CUDA graph (`#162`, `#168`, `#169`, `#174`)
    /// with ZERO per-step `cuda_d2h` or `cuda_stream_sync`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_batched_graphed(
        &mut self,
        slot_ids: &[i32],
        last_tokens: &[i32],
        ctx_positions: &[i32],
        draft_k: usize,
        draft_sample_params: Option<&[SampleParamsGpu]>,
        emit_full_logits: bool,
        embed_tokens: &DeviceBuf,
        embed_norm: &DeviceBuf,
        lm_head: &ParallelLMHead,
        stream: *mut std::ffi::c_void,
    ) -> Result<Vec<Vec<i32>>, String> {
        let b = slot_ids.len();
        if b == 0 || draft_k == 0 {
            return Ok(vec![Vec::new(); b]);
        }
        if b > self.max_draft_batch {
            return Err(format!(
                "draft_block_batched_graphed: batch {} > max_draft_batch {}",
                b, self.max_draft_batch
            ));
        }
        if last_tokens.len() != b || ctx_positions.len() != b {
            return Err("draft_block_batched_graphed: slice lengths must match".into());
        }
        if draft_k > self.dims.draft_k {
            return Err(format!(
                "draft_block_batched_graphed: draft_k {} > model draft_k {}",
                draft_k, self.dims.draft_k
            ));
        }

        let b_pad = b.next_power_of_two().min(self.max_draft_batch);
        let is_greedy = draft_sample_params.is_none() && !emit_full_logits;
        let mut h_slots = vec![-1i32; b_pad];
        let mut h_toks = vec![-1i32; b_pad];
        let mut h_ctx = vec![-1i32; b_pad];
        for i in 0..b {
            h_slots[i] = slot_ids[i];
            h_toks[i] = last_tokens[i];
            h_ctx[i] = ctx_positions[i];
            if let Ok(su) = usize::try_from(slot_ids[i]) {
                if su < self.slot_ctx_pos.len() && ctx_positions[i] >= 0 {
                    self.slot_ctx_pos[su] = ctx_positions[i] as usize;
                }
            }
        }

        unsafe {
            self.lib.h2d_async(
                self.d_batch_slots.as_mut_ptr(),
                h_slots.as_ptr() as *const std::ffi::c_void,
                b_pad * 4,
                stream,
            )?;
            self.lib.h2d_async(
                self.d_batch_last_tok.as_mut_ptr(),
                h_toks.as_ptr() as *const std::ffi::c_void,
                b_pad * 4,
                stream,
            )?;
            self.lib.h2d_async(
                self.d_batch_ctx_pos.as_mut_ptr(),
                h_ctx.as_ptr() as *const std::ffi::c_void,
                b_pad * 4,
                stream,
            )?;
            if !is_greedy {
                let model_draft_k = self.dims.draft_k.max(1);
                let mut padded_params = vec![SampleParamsGpu::default(); draft_k * b_pad];
                let mut verify_params = vec![SampleParamsGpu::default(); b * model_draft_k];
                if let Some(src_params) = draft_sample_params {
                    let per_step = if src_params.len() == b * draft_k {
                        true
                    } else if src_params.len() == b {
                        false
                    } else {
                        return Err("draft_sample_params len must be B or B * draft_k".into());
                    };
                    for step in 0..draft_k {
                        for i in 0..b {
                            let param = if per_step {
                                src_params[i * draft_k + step]
                            } else {
                                let mut p = src_params[i];
                                p.seed = mix_step_seed(
                                    src_params[i].seed,
                                    (ctx_positions[i].max(0) as u64).wrapping_add(step as u64),
                                );
                                p
                            };
                            padded_params[step * b_pad + i] = param;
                            verify_params[i * model_draft_k + step] = param;
                        }
                    }
                }
                self.lib.h2d_async(
                    self.d_draft_sample_params.as_mut_ptr(),
                    padded_params.as_ptr() as *const std::ffi::c_void,
                    padded_params.len() * std::mem::size_of::<SampleParamsGpu>(),
                    stream,
                )?;
                self.lib.h2d_async(
                    self.d_draft_verify_params.as_mut_ptr(),
                    verify_params.as_ptr() as *const std::ffi::c_void,
                    verify_params.len() * std::mem::size_of::<SampleParamsGpu>(),
                    stream,
                )?;
            }
        }

        let stamp = (
            embed_tokens.as_ptr() as usize,
            embed_norm.as_ptr() as usize,
            lm_head.linear.weight.as_ptr() as usize,
        );
        if self.graphed_ptr_stamp != Some(stamp) {
            self.draft_graphs.clear();
            self.graphed_ptr_stamp = Some(stamp);
        }

        let key = (b_pad, draft_k, is_greedy);
        if !self.draft_graphs.contains_key(&key) {
            let h_dim = self.dims.hidden_size;
            let bsz = self.dims.block_size;
            let model_draft_k = self.dims.draft_k;
            let q_dim = self.dims.q_dim;
            let kv_dim = self.dims.kv_dim;
            let n_heads = self.dims.num_attention_heads;
            let n_kv_heads = self.dims.num_key_value_heads;
            let head_dim = self.dims.head_dim;
            let inter = self.dims.intermediate_size;
            let unpadded_vocab = self.dims.unpadded_vocab;
            let rank = self.dims.markov_rank;
            let eps = self.dims.rms_norm_eps;
            let rope_theta = self.dims.rope_theta;
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let b_bsz_i32 = (b_pad * bsz) as i32;

            unsafe {
                let rc_beg = (self.lib.cuda_graph_begin_capture)(stream);
                if rc_beg != 0 {
                    return Err(format!("dspark cuda_graph_begin_capture failed rc={}", rc_beg));
                }

                let capture_res: Result<(), String> = (|| {
                    self.lib.dspark_build_block_embed_bf16(
                        embed_tokens.as_ptr(),
                        embed_norm.as_ptr(),
                        self.mask_embed.as_ptr(),
                        self.d_batch_last_tok.as_ptr() as *const i32,
                        self.x.as_mut_ptr(),
                        b_pad,
                        bsz,
                        h_dim,
                        eps,
                        stream,
                    )?;

                    for (i, lw) in self.layers.iter().enumerate() {
                        (self.lib.rmsnorm_bf16)(
                            self.x.as_ptr(),
                            lw.input_layernorm.as_ptr(),
                            self.x_norm.as_mut_ptr(),
                            b_bsz_i32,
                            h_dim as i32,
                            eps,
                            stream,
                        );
                        if let Some(f_qkv) = self.lib.bf16_gemm_qkv_batch {
                            f_qkv(
                                lw.q_proj.as_ptr(),
                                lw.k_proj.as_ptr(),
                                lw.v_proj.as_ptr(),
                                self.x_norm.as_ptr(),
                                self.x_norm.as_ptr(),
                                self.x_norm.as_ptr(),
                                self.q.as_mut_ptr(),
                                self.k_blk.as_mut_ptr(),
                                self.v_blk.as_mut_ptr(),
                                b_bsz_i32,
                                q_dim as i32,
                                kv_dim as i32,
                                h_dim as i32,
                                stream,
                            );
                        } else {
                            (self.lib.bf16_gemm_batch)(
                                lw.q_proj.as_ptr(),
                                self.x_norm.as_ptr(),
                                self.q.as_mut_ptr(),
                                b_bsz_i32,
                                q_dim as i32,
                                h_dim as i32,
                                stream,
                            );
                            (self.lib.bf16_gemm_batch)(
                                lw.k_proj.as_ptr(),
                                self.x_norm.as_ptr(),
                                self.k_blk.as_mut_ptr(),
                                b_bsz_i32,
                                kv_dim as i32,
                                h_dim as i32,
                                stream,
                            );
                            (self.lib.bf16_gemm_batch)(
                                lw.v_proj.as_ptr(),
                                self.x_norm.as_ptr(),
                                self.v_blk.as_mut_ptr(),
                                b_bsz_i32,
                                kv_dim as i32,
                                h_dim as i32,
                                stream,
                            );
                        }
                        self.lib.dspark_head_norm_rope_block_dev_bf16(
                            self.q.as_mut_ptr(),
                            lw.q_norm.as_ptr(),
                            self.d_batch_ctx_pos.as_ptr() as *const i32,
                            b_pad,
                            bsz,
                            n_heads,
                            head_dim,
                            rope_theta,
                            eps,
                            stream,
                        )?;
                        self.lib.dspark_head_norm_rope_block_dev_bf16(
                            self.k_blk.as_mut_ptr(),
                            lw.k_norm.as_ptr(),
                            self.d_batch_ctx_pos.as_ptr() as *const i32,
                            b_pad,
                            bsz,
                            n_kv_heads,
                            head_dim,
                            rope_theta,
                            eps,
                            stream,
                        )?;

                        let swa = if lw.is_local {
                            self.dims.sliding_window_size
                        } else {
                            0
                        };
                        self.lib.dspark_block_attn_batch_bf16(
                            self.q.as_ptr(),
                            self.k_caches[i].as_ptr(),
                            self.v_caches[i].as_ptr(),
                            self.k_blk.as_ptr(),
                            self.v_blk.as_ptr(),
                            self.slot_block_tables_dev.as_ptr() as *const i32,
                            self.d_batch_ctx_pos.as_ptr() as *const i32,
                            self.d_batch_slots.as_ptr() as *const i32,
                            self.attn_out.as_mut_ptr(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            b_pad,
                            self.max_blocks_per_seq,
                            bsz,
                            n_heads,
                            n_kv_heads,
                            head_dim,
                            self.dims.kv_block_tokens,
                            swa,
                            1,
                            scale,
                            stream,
                        )?;

                        (self.lib.bf16_gemm_batch)(
                            lw.o_proj.as_ptr(),
                            self.attn_out.as_ptr(),
                            self.proj_out.as_mut_ptr(),
                            b_bsz_i32,
                            h_dim as i32,
                            q_dim as i32,
                            stream,
                        );
                        self.lib.fused_add_rms_norm_bf16(
                            self.x.as_mut_ptr(),
                            self.proj_out.as_ptr(),
                            lw.post_attention_layernorm.as_ptr(),
                            self.x_norm.as_mut_ptr(),
                            b_bsz_i32 as usize,
                            h_dim,
                            eps,
                            stream,
                        )?;
                        (self.lib.bf16_gemm_batch)(
                            lw.gate_proj.as_ptr(),
                            self.x_norm.as_ptr(),
                            self.mlp_gate.as_mut_ptr(),
                            b_bsz_i32,
                            inter as i32,
                            h_dim as i32,
                            stream,
                        );
                        (self.lib.bf16_gemm_batch)(
                            lw.up_proj.as_ptr(),
                            self.x_norm.as_ptr(),
                            self.mlp_up.as_mut_ptr(),
                            b_bsz_i32,
                            inter as i32,
                            h_dim as i32,
                            stream,
                        );
                        (self.lib.swiglu_bf16)(
                            self.mlp_gate.as_ptr(),
                            self.mlp_up.as_ptr(),
                            self.mlp_inter.as_mut_ptr(),
                            b_bsz_i32 * inter as i32,
                            stream,
                        );
                        (self.lib.bf16_gemm_batch)(
                            lw.down_proj.as_ptr(),
                            self.mlp_inter.as_ptr(),
                            self.proj_out.as_mut_ptr(),
                            b_bsz_i32,
                            h_dim as i32,
                            inter as i32,
                            stream,
                        );
                        (self.lib.add_bf16)(
                            self.x.as_ptr(),
                            self.proj_out.as_ptr(),
                            self.x.as_mut_ptr(),
                            b_bsz_i32 * h_dim as i32,
                            stream,
                        );
                    }

                    (self.lib.rmsnorm_bf16)(
                        self.x.as_ptr(),
                        self.final_norm.as_ptr(),
                        self.draft_h.as_mut_ptr(),
                        b_bsz_i32,
                        h_dim as i32,
                        eps,
                        stream,
                    );
                    self.lib.dspark_pack_draft_h_bf16(
                        self.draft_h.as_ptr(),
                        self.d_draft_h_packed.as_mut_ptr(),
                        b_pad,
                        bsz,
                        h_dim,
                        stream,
                    )?;
                    let am = self.fuse_alpha[3];
                    self.lib.dspark_mix_norm_slotted_bf16(
                        self.slot_aux_last[0].as_ptr(),
                        self.slot_aux_last[1].as_ptr(),
                        self.slot_aux_last[2].as_ptr(),
                        self.slot_aux_last[3].as_ptr(),
                        self.d_batch_slots.as_ptr() as *const i32,
                        am[0],
                        am[1],
                        am[2],
                        am[3],
                        self.markov_dflare_norm.as_ptr(),
                        self.f_rnn.as_mut_ptr(),
                        b_pad,
                        h_dim,
                        eps,
                        stream,
                    )?;
                    (self.lib.cuda_memset_zero)(
                        self.rnn_state.as_mut_ptr(),
                        b_pad * rank * 2,
                        stream,
                    );
                    lm_head.forward(
                        &self.lib,
                        self.d_draft_h_packed.as_ptr(),
                        self.base_logits.as_mut_ptr(),
                        self.d_lm_act_q.as_mut_ptr(),
                        self.d_lm_act_sc.as_mut_ptr(),
                        std::ptr::null_mut(),
                        b_pad * model_draft_k,
                        unpadded_vocab,
                        None,
                        stream,
                    )?;

                    // Unrolled k-step Markov loop captured completely on GPU (ZERO D2H / stream_sync)
                    for step in 0..draft_k {
                        let (tok_ptr, tok_stride) = if step == 0 {
                            (self.d_batch_last_tok.as_ptr() as *const i32, 1usize)
                        } else {
                            (
                                (self.d_draft_tokens_out.as_ptr() as *const i32).add(step - 1),
                                model_draft_k,
                            )
                        };
                        self.lib.dspark_prep_rnn_in_batch_bf16(
                            self.rnn_state.as_ptr(),
                            self.markov_w1.as_ptr(),
                            tok_ptr,
                            self.d_draft_h_packed.as_ptr(),
                            self.f_rnn.as_ptr(),
                            self.rnn_in.as_mut_ptr(),
                            b_pad,
                            model_draft_k,
                            step,
                            tok_stride,
                            rank,
                            h_dim,
                            stream,
                        )?;
                        (self.lib.bf16_gemm_batch)(
                            self.rnn_proj_w.as_ptr(),
                            self.rnn_in.as_ptr(),
                            self.rnn_raw.as_mut_ptr(),
                            b_pad as i32,
                            self.dims.rnn_out_dim as i32,
                            self.dims.rnn_in_dim as i32,
                            stream,
                        );
                        self.lib.dspark_markov_gate_batch_bf16(
                            self.rnn_raw.as_ptr(),
                            self.rnn_proj_b.as_ptr(),
                            self.rnn_state.as_mut_ptr(),
                            self.rnn_latent.as_mut_ptr(),
                            b_pad,
                            rank,
                            stream,
                        )?;

                        if is_greedy {
                            self.lib.dspark_fold_logits_argmax_batch_bf16(
                                self.fold_weight.as_ptr(),
                                self.fold_bias.as_ptr(),
                                self.base_logits.as_ptr(),
                                self.rnn_latent.as_ptr(),
                                self.d_fold_scratch_vals.as_mut_ptr() as *mut f32,
                                self.d_fold_scratch_ids.as_mut_ptr() as *mut i32,
                                self.d_cur_tokens.as_mut_ptr() as *mut i32,
                                self.d_draft_tokens_out.as_mut_ptr() as *mut i32,
                                b_pad,
                                unpadded_vocab,
                                rank,
                                model_draft_k * unpadded_vocab,
                                step * unpadded_vocab,
                                model_draft_k,
                                step,
                                stream,
                            )?;
                        } else {
                            let out_step_ptr = (self.base_logits.as_mut_ptr() as *mut u8)
                                .add(step * unpadded_vocab * 2)
                                as *mut std::ffi::c_void;
                            self.lib.dspark_fold_logits_batch_bf16(
                                self.fold_weight.as_ptr(),
                                self.fold_bias.as_ptr(),
                                self.base_logits.as_ptr(),
                                self.rnn_latent.as_ptr(),
                                out_step_ptr,
                                b_pad,
                                unpadded_vocab,
                                rank,
                                model_draft_k * unpadded_vocab,
                                step * unpadded_vocab,
                                model_draft_k * unpadded_vocab,
                                stream,
                            )?;
                            let params_step_ptr = (self.d_draft_sample_params.as_ptr()
                                as *const SampleParamsGpu)
                                .add(step * b_pad);
                            self.lib.sample_warp_batch_bf16(
                                out_step_ptr,
                                params_step_ptr,
                                self.d_draft_tokens_out.as_mut_ptr() as *mut i32,
                                self.d_draft_z_max.as_mut_ptr() as *mut f32,
                                self.d_draft_log_z.as_mut_ptr() as *mut f32,
                                self.d_draft_best_idx.as_mut_ptr() as *mut i32,
                                b_pad,
                                unpadded_vocab,
                                model_draft_k * unpadded_vocab,
                                model_draft_k,
                                step,
                                stream,
                            )?;
                        }
                    }
                    Ok(())
                })();

                let mut exec: *mut std::ffi::c_void = std::ptr::null_mut();
                let rc_end = (self.lib.cuda_graph_end_capture)(stream, &mut exec);
                capture_res?;
                if rc_end != 0 || exec.is_null() {
                    return Err(format!("dspark cuda_graph_end_capture failed rc={}", rc_end));
                }
                self.draft_graphs.insert(
                    key,
                    DSparkGraphExec {
                        lib: self.lib.clone(),
                        exec,
                    },
                );
            }
        }

        self.draft_graphs[&key].launch(stream)?;

        let model_draft_k = self.dims.draft_k;
        let mut flat_tokens = vec![0i32; b * model_draft_k];
        unsafe {
            self.lib.d2h_async(
                flat_tokens.as_mut_ptr() as *mut std::ffi::c_void,
                self.d_draft_tokens_out.as_ptr(),
                flat_tokens.len() * 4,
                stream,
            )?;
            let rc_sync = (self.lib.cuda_stream_sync)(stream);
            if rc_sync != 0 {
                return Err(format!("dspark graphed draft sync failed rc={}", rc_sync));
            }
        }
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            let row = &flat_tokens[i * model_draft_k..i * model_draft_k + draft_k];
            out.push(row.to_vec());
        }
        Ok(out)
    }

    /// Warp target verify logits in-place and execute batch-invariant lossless GPU speculative
    /// rejection sampling (`#168`, `#169`, `#187`).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_speculative_batch_gpu(
        &self,
        target_logits: &mut DeviceBuf,
        target_params_dev: &DeviceBuf,
        target_z_max: &mut DeviceBuf,
        target_log_z: &mut DeviceBuf,
        target_best_idx: &mut DeviceBuf,
        seqs: &[SpecVerifySeqGpu],
        seqs_dev: &mut DeviceBuf,
        draft_tokens_dev: &DeviceBuf,
        out_accepted_counts: &mut DeviceBuf,
        out_committed_tokens: &mut DeviceBuf,
        unpadded_vocab: usize,
        target_vocab_stride: usize,
        stream: *mut std::ffi::c_void,
    ) -> Result<(), String> {
        let b = seqs.len();
        if b == 0 {
            return Ok(());
        }
        let total_verify_rows = seqs
            .iter()
            .map(|s| s.verify_row_start.max(0) as usize + s.draft_len.max(0) as usize + 1)
            .max()
            .unwrap_or(0);
        if total_verify_rows == 0 {
            return Ok(());
        }

        let all_ngram = seqs.iter().all(|s| s.is_ngram != 0);
        let (d_logits_ptr, d_params_ptr, d_zmax_ptr, d_logz_ptr) = if all_ngram {
            (
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            )
        } else {
            (
                self.base_logits.as_ptr(),
                self.d_draft_verify_params.as_ptr() as *const SampleParamsGpu,
                self.d_draft_z_max.as_ptr() as *const f32,
                self.d_draft_log_z.as_ptr() as *const f32,
            )
        };

        unsafe {
            self.lib.h2d_async(
                seqs_dev.as_mut_ptr(),
                seqs.as_ptr() as *const std::ffi::c_void,
                std::mem::size_of_val(seqs),
                stream,
            )?;
            self.lib.sample_warp_batch_bf16(
                target_logits.as_mut_ptr(),
                target_params_dev.as_ptr() as *const SampleParamsGpu,
                std::ptr::null_mut(),
                target_z_max.as_mut_ptr() as *mut f32,
                target_log_z.as_mut_ptr() as *mut f32,
                target_best_idx.as_mut_ptr() as *mut i32,
                total_verify_rows,
                unpadded_vocab,
                target_vocab_stride,
                1,
                0,
                stream,
            )?;
            self.lib.spec_reject_verify_batch_bf16(
                target_logits.as_ptr(),
                target_params_dev.as_ptr() as *const SampleParamsGpu,
                target_z_max.as_ptr() as *const f32,
                target_log_z.as_ptr() as *const f32,
                target_best_idx.as_ptr() as *const i32,
                d_logits_ptr,
                d_params_ptr,
                d_zmax_ptr,
                d_logz_ptr,
                draft_tokens_dev.as_ptr() as *const i32,
                seqs_dev.as_ptr() as *const SpecVerifySeqGpu,
                out_accepted_counts.as_mut_ptr() as *mut i32,
                out_committed_tokens.as_mut_ptr() as *mut i32,
                b,
                self.dims.draft_k,
                unpadded_vocab,
                target_vocab_stride,
                unpadded_vocab,
                stream,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling_engine::config::{InklingConfig, MtpConfig, TextConfig};

    #[test]
    fn test_dspark_dimensions_from_real_inkling_and_custom_configs() {
        let json = r#"{
            "model_type": "inkling2_loop",
            "text_config": {
                "hidden_size": 2304,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "kv_block_tokens": 16
            },
            "mtp_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 3,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 9216,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "local_layer_ids": [0, 2],
                "sliding_window_size": 1024,
                "block_size": 8,
                "markov_rank": 256,
                "target_layer_ids": [5, 23, 41, 48]
            }
        }"#;
        let cfg: InklingConfig = serde_json::from_str(json).unwrap();
        let mtp = cfg.parsed_mtp_config();
        let dims = DSparkDimensions::from_configs(&cfg, &mtp, 128).unwrap();
        assert_eq!(dims.hidden_size, 2304);
        assert_eq!(dims.q_dim, 3072);
        assert_eq!(dims.kv_dim, 1024);
        assert_eq!(dims.unpadded_vocab, 200058);
        assert_eq!(dims.markov_rank, 256);
        assert_eq!(dims.rnn_in_dim, 5120);
        assert_eq!(dims.rnn_out_dim, 768);
        assert_eq!(dims.block_size, 8);
        assert_eq!(dims.draft_k, 7);
        assert_eq!(dims.local_layer_ids, vec![0, 2]);
        assert_eq!(dims.target_layer_ids, vec![5, 23, 41, 48]);

        // Custom non-default dimensions (#237)
        let custom_cfg = InklingConfig {
            model_type: "custom".into(),
            architectures: vec![],
            text_config: TextConfig {
                vocab_size: 65536,
                unpadded_vocab_size: 64000,
                kv_block_tokens: 32,
                ..TextConfig::default()
            },
            mtp_config: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_config: None,
            vision_config: None,
        };
        let custom_mtp = MtpConfig {
            hidden_size: 1024,
            num_hidden_layers: 2,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 64,
            intermediate_size: 4096,
            max_position_embeddings: 8192,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            local_layer_ids: vec![1],
            sliding_window_size: 512,
            block_size: 4,
            markov_rank: 128,
            target_layer_ids: vec![2, 6, 10, 12],
            ..MtpConfig::default()
        };
        let cdims = DSparkDimensions::from_configs(&custom_cfg, &custom_mtp, 64).unwrap();
        assert_eq!(cdims.hidden_size, 1024);
        assert_eq!(cdims.num_hidden_layers, 2);
        assert_eq!(cdims.q_dim, 1024);
        assert_eq!(cdims.kv_dim, 256);
        assert_eq!(cdims.kv_block_tokens, 32);
        assert_eq!(cdims.unpadded_vocab, 64000);
        assert_eq!(cdims.markov_rank, 128);
        assert_eq!(cdims.rnn_in_dim, 2304); // 2*128 + 2*1024
        assert_eq!(cdims.rnn_out_dim, 384); // 3*128
        assert_eq!(cdims.block_size, 4);
        assert_eq!(cdims.draft_k, 3);
        assert_eq!(cdims.local_layer_ids, vec![1]);
        assert!((cdims.rope_theta - 500_000.0).abs() < 1e-3);
        assert!((cdims.rms_norm_eps - 1e-5).abs() < 1e-8);
    }

    #[test]
    fn test_dspark_dimensions_validation_rejects_bad_configs() {
        let cfg = InklingConfig {
            model_type: String::new(),
            architectures: vec![],
            text_config: TextConfig::default(),
            mtp_config: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_config: None,
            vision_config: None,
        };
        let mut bad_targets = MtpConfig::default();
        bad_targets.target_layer_ids = vec![1, 2, 3];
        assert!(DSparkDimensions::from_configs(&cfg, &bad_targets, 128).is_err());

        let mut bad_block = MtpConfig::default();
        bad_block.block_size = 1;
        assert!(DSparkDimensions::from_configs(&cfg, &bad_block, 128).is_err());

        let mut bad_rank = MtpConfig::default();
        bad_rank.markov_rank = 0;
        assert!(DSparkDimensions::from_configs(&cfg, &bad_rank, 128).is_err());
    }

    #[test]
    fn test_dspark_dimensions_configurable_block_size() {
        let cfg = InklingConfig {
            model_type: String::new(),
            architectures: vec![],
            text_config: TextConfig::default(),
            mtp_config: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_config: None,
            vision_config: None,
        };
        let mtp = MtpConfig::default();
        for bs in [16usize, 32, 64, 128] {
            let d = DSparkDimensions::from_configs_with_block_size(&cfg, &mtp, 128, bs).unwrap();
            assert_eq!(d.kv_block_tokens, bs);
        }
        assert!(DSparkDimensions::from_configs_with_block_size(&cfg, &mtp, 128, 24).is_err());
    }

    #[test]
    fn test_ngram_proposer_longest_most_recent_and_edge_cases() {
        // Longest match wins over shorter match, and most recent occurrence wins on ties.
        // Tokens: [1, 2, 10, 11, 2, 3, 20, 21, 1, 2, 30, 31, 1, 2, 3]
        // Suffix len 3: [1, 2, 3] -> no prior len-3 match.
        // Suffix len 2: [2, 3] -> prior at idx 4 -> continuation [20, 21, 1].
        let tokens = vec![1, 2, 10, 11, 2, 3, 20, 21, 1, 2, 30, 31, 1, 2, 3];
        assert_eq!(NgramProposer::propose(&tokens, 2, 4, 3), vec![20, 21, 1]);

        // Longer match (n=3) beats more-recent shorter match (n=2):
        // Prior [1, 2, 3] at idx 0 -> [99, 98]; prior [2, 3] at idx 6 -> [77, 76].
        let tokens_long = vec![1, 2, 3, 99, 98, 9, 2, 3, 77, 76, 1, 2, 3];
        assert_eq!(
            NgramProposer::propose(&tokens_long, 2, 4, 2),
            vec![99, 98]
        );

        // Most recent occurrence wins among equal-length matches:
        let tokens_recent = vec![5, 6, 100, 101, 5, 6, 200, 201, 5, 6];
        assert_eq!(
            NgramProposer::propose(&tokens_recent, 2, 3, 2),
            vec![200, 201]
        );

        // Zero-match fallback -> empty Vec
        let no_match = vec![1, 2, 3, 4, 5, 6];
        assert!(NgramProposer::propose(&no_match, 2, 4, 5).is_empty());

        // Edge cases
        assert!(NgramProposer::propose(&[], 2, 4, 4).is_empty());
        assert!(NgramProposer::propose(&[1], 2, 4, 4).is_empty());
        assert!(NgramProposer::propose(&[1, 2], 2, 4, 4).is_empty());
        assert!(NgramProposer::propose(&[1, 2, 1, 2], 3, 2, 4).is_empty()); // min_n > max_n
        assert!(NgramProposer::propose(&[1, 2, 1, 2], 0, 2, 4).is_empty()); // min_n == 0
        assert!(NgramProposer::propose(&[1, 2, 1, 2], 2, 4, 0).is_empty()); // max_draft == 0

        // Overlapping suffix repeat
        let overlap = vec![7, 8, 7, 8];
        assert_eq!(NgramProposer::propose(&overlap, 2, 3, 4), vec![7, 8]);
        let proposer = NgramProposer::new(2, 4);
        assert_eq!(proposer.propose_with_defaults(&overlap, 2), vec![7, 8]);
    }

    #[test]
    fn test_speculative_config_cli_and_request_resolution() {
        let none_cfg = SpeculativeConfig::from_cli_and_request(None, None, false, None, None, None)
            .unwrap();
        assert_eq!(none_cfg.method, SpecMethod::None);
        assert_eq!(none_cfg.num_speculative_tokens, 0);

        let dspark_cfg =
            SpeculativeConfig::from_cli_and_request(None, None, true, None, None, None).unwrap();
        assert_eq!(dspark_cfg.method, SpecMethod::DSpark7);
        assert_eq!(dspark_cfg.num_speculative_tokens, 7);

        // Request prompt_lookup_max activates Ngram even when DSpark is enabled on server
        let ngram_override =
            SpeculativeConfig::from_cli_and_request(None, None, true, Some(4), Some(2), Some(5))
                .unwrap();
        assert_eq!(ngram_override.method, SpecMethod::Ngram);
        assert_eq!(ngram_override.num_speculative_tokens, 4);
        assert_eq!(ngram_override.prompt_lookup_min, 2);
        assert_eq!(ngram_override.prompt_lookup_max, 5);

        let cli = SpeculativeCliConfig {
            method: Some("prompt_lookup".into()),
            num_speculative_tokens: Some(6),
            prompt_lookup_min: Some(2),
            prompt_lookup_max: Some(4),
            model: None,
            draft_tensor_parallel_size: None,
            disable_by_batch_size: Some(16),
        };
        let from_cli =
            SpeculativeConfig::from_cli_and_request(Some(&cli), None, false, None, None, None)
                .unwrap();
        assert_eq!(from_cli.method, SpecMethod::Ngram);
        assert_eq!(from_cli.num_speculative_tokens, 6);
        assert_eq!(from_cli.disable_by_batch_size, Some(16));

        // Invalid bounds rejected
        assert!(SpeculativeConfig::from_cli_and_request(None, Some(0), true, None, None, None).is_err());
        assert!(SpeculativeConfig::from_cli_and_request(None, None, true, Some(0), None, None).is_err());
        assert!(SpeculativeConfig::from_cli_and_request(None, None, false, None, Some(0), Some(4)).is_err());
        assert!(SpeculativeConfig::from_cli_and_request(None, None, false, None, Some(5), Some(3)).is_err());

        let bad_method = SpeculativeCliConfig {
            method: Some("eagle".into()),
            ..Default::default()
        };
        assert!(SpeculativeConfig::from_cli_and_request(Some(&bad_method), None, false, None, None, None).is_err());
    }

    #[test]
    fn test_dynamic_draft_policy_ema_batch_and_short_cutoff() {
        let mut policy = DynamicDraftPolicy::new(7, 1, 7, true, 0.3, Some(16));
        assert_eq!(policy.active_k, 7);

        // Short max_tokens cutoff: never overshoot
        assert_eq!(policy.effective_draft_k(1, 0, SpecMethod::DSpark7), 0);
        assert_eq!(policy.effective_draft_k(1, 1, SpecMethod::DSpark7), 0);
        assert_eq!(policy.effective_draft_k(1, 2, SpecMethod::DSpark7), 1);
        assert_eq!(policy.effective_draft_k(1, 7, SpecMethod::DSpark7), 6);
        assert_eq!(policy.effective_draft_k(1, 8, SpecMethod::DSpark7), 7);
        assert_eq!(policy.effective_draft_k(1, 100, SpecMethod::None), 0);

        // disable_by_batch_size cutoff
        assert_eq!(policy.effective_draft_k(17, 100, SpecMethod::DSpark7), 0);
        assert!(policy.effective_draft_k(16, 100, SpecMethod::DSpark7) > 0);

        // Low acceptance steps active_k down to min_k = 1
        for _ in 0..8 {
            policy.record_step(7, 0, 1);
        }
        assert_eq!(policy.active_k, 1);
        assert!(policy.ema_acceptance < 0.25);

        // High acceptance steps active_k back up toward max_k = 7
        for _ in 0..12 {
            policy.record_step(policy.active_k, policy.active_k, 1);
        }
        assert_eq!(policy.active_k, 7);
        assert!(policy.ema_acceptance > 0.65);

        // Large-batch clamp when ema_acceptance < 0.5
        policy.ema_acceptance = 0.4;
        policy.active_k = 7;
        policy.record_step(7, 2, 8);
        assert!(policy.active_k <= 3);
    }

    #[test]
    fn test_rejection_sampler_greedy_and_lossless_non_greedy() {
        use crate::inkling_engine::sampler::LogitMaskBuffer;

        // 1. Greedy exact match + bonus
        let greedy_params = ExtendedSamplingParams {
            temperature: 0.0,
            seed: 42,
            unpadded_vocab_size: 8,
            vocab_stride: 8,
            ..Default::default()
        };
        let r0 = vec![0.0, 1.0, 5.0, 2.0, 0.0, 0.0, 0.0, 0.0]; // argmax 2
        let r1 = vec![0.0, 0.0, 0.0, 6.0, 1.0, 0.0, 0.0, 0.0]; // argmax 3
        let r2 = vec![4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // bonus argmax 0
        let out_greedy_accept = RejectionSampler::verify_sequence_cpu(&RejectionVerifyInput {
            seq_id: 1,
            step_pos: 10,
            params: &greedy_params,
            draft_tokens: &[2, 3],
            draft_dists: &[],
            target_logits_rows: &[r0.clone(), r1.clone(), r2.clone()],
        })
        .unwrap();
        assert_eq!(out_greedy_accept.emitted_tokens, vec![2, 3, 0]);
        assert_eq!(out_greedy_accept.accepted_draft_count, 2);
        assert_eq!(out_greedy_accept.accepted_mask, vec![true, true]);
        assert!(out_greedy_accept.bonus_sampled);

        let out_greedy_reject = RejectionSampler::verify_sequence_cpu(&RejectionVerifyInput {
            seq_id: 1,
            step_pos: 10,
            params: &greedy_params,
            draft_tokens: &[2, 7],
            draft_dists: &[],
            target_logits_rows: &[r0.clone(), r1.clone(), r2.clone()],
        })
        .unwrap();
        assert_eq!(out_greedy_reject.emitted_tokens, vec![2, 3]);
        assert_eq!(out_greedy_reject.accepted_draft_count, 1);
        assert_eq!(out_greedy_reject.accepted_mask, vec![true, false]);
        assert!(!out_greedy_reject.bonus_sampled);

        // 2. Masked/guided token: p_target[draft] == 0 -> ALWAYS rejected (100% over 1000 seeds)
        let mut mask = LogitMaskBuffer::new(8);
        mask.ban_token(5);
        let mut masked_row = vec![1.0f32; 8];
        mask.apply_f32(&mut masked_row);
        let stochastic_params = ExtendedSamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 6,
            seed: 1,
            unpadded_vocab_size: 8,
            vocab_stride: 8,
            ..Default::default()
        };
        for seed in 0u64..1000 {
            let mut p = stochastic_params.clone();
            p.seed = seed;
            let out = RejectionSampler::verify_sequence_cpu(&RejectionVerifyInput {
                seq_id: 2,
                step_pos: 5,
                params: &p,
                draft_tokens: &[5],
                draft_dists: &[DraftDistribution::OneHot { token_id: 5 }],
                target_logits_rows: &[masked_row.clone(), masked_row.clone()],
            })
            .unwrap();
            assert_eq!(out.accepted_draft_count, 0);
            assert!(!out.bonus_sampled);
            assert_ne!(out.emitted_tokens[0], 5);
        }

        // 3. Zero-residual edge case (p_draft == p_target everywhere -> 100% acceptance, and if forced reject fallback is clean)
        let target_logits = vec![2.2, 1.4, 0.8, -0.5, -1.2, 0.3, -2.0, -3.0];
        let p_t = RejectionSampler::target_probs_from_logits(&target_logits, &stochastic_params)
            .unwrap();
        let out_exact = RejectionSampler::verify_sequence_cpu(&RejectionVerifyInput {
            seq_id: 3,
            step_pos: 0,
            params: &stochastic_params,
            draft_tokens: &[0],
            draft_dists: &[DraftDistribution::DenseProbs { probs: p_t }],
            target_logits_rows: &[target_logits.clone(), target_logits.clone()],
        })
        .unwrap();
        assert_eq!(out_exact.accepted_draft_count, 1);
        assert!(out_exact.bonus_sampled);

        // 4. Lossless marginal distribution parity across T in {0.01, 0.8, 1.5} over 20,000 samples
        for &temp in &[0.01f32, 0.8f32, 1.5f32] {
            let mut params = ExtendedSamplingParams {
                temperature: temp,
                top_p: 0.95,
                top_k: 6,
                min_p: 0.05,
                typical_p: 0.9,
                seed: 7,
                unpadded_vocab_size: 8,
                vocab_stride: 8,
                ..Default::default()
            };
            let draft_logits = vec![1.0, 2.5, 0.5, 0.1, -0.5, -1.0, -2.0, -2.5];
            let target_row = vec![2.0, 1.2, 1.8, 0.4, -0.3, 0.2, -1.5, -2.0];
            let exact_p = RejectionSampler::target_probs_from_logits(&target_row, &params).unwrap();
            let mut counts = vec![0usize; 8];
            let n_trials = 20_000usize;
            for trial in 0..n_trials {
                params.seed = (trial as u64).wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(11);
                let mut dl_copy = draft_logits.clone();
                let mut draft_params = params.clone();
                draft_params.seed = params.seed ^ 0x123456789ABCDEF0;
                let d_tok = sample_f32_cpu(&mut dl_copy, &draft_params, 13).unwrap();
                let out = RejectionSampler::verify_sequence_cpu(&RejectionVerifyInput {
                    seq_id: 10,
                    step_pos: 13,
                    params: &params,
                    draft_tokens: &[d_tok],
                    draft_dists: &[DraftDistribution::RawLogits {
                        logits: draft_logits.clone(),
                    }],
                    target_logits_rows: &[target_row.clone(), target_row.clone()],
                })
                .unwrap();
                counts[out.emitted_tokens[0] as usize] += 1;
            }
            let tv_dist: f64 = counts
                .iter()
                .zip(exact_p.iter())
                .map(|(&c, &p)| ((c as f64 / n_trials as f64) - p as f64).abs())
                .sum::<f64>()
                * 0.5;
            assert!(
                tv_dist < 0.02,
                "T={} TV distance {} too large (counts={:?}, exact={:?})",
                temp,
                tv_dist,
                counts,
                exact_p
            );
        }

        // 5. Batch invariance (#187): row 0 vs row 7 yields identical result for same (seed, step_pos)
        let mut p_inv = stochastic_params;
        p_inv.seed = 987654321;
        let row_a = vec![1.1, 1.9, 1.7, 0.5, -0.2, 0.4, -1.0, -2.0];
        let row_b = vec![3.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let solo = RejectionSampler::verify_sequence_cpu(&RejectionVerifyInput {
            seq_id: 100,
            step_pos: 42,
            params: &p_inv,
            draft_tokens: &[1, 2],
            draft_dists: &[
                DraftDistribution::OneHot { token_id: 1 },
                DraftDistribution::OneHot { token_id: 2 },
            ],
            target_logits_rows: &[row_a.clone(), row_a.clone(), row_a.clone()],
        })
        .unwrap();
        let mut batch_inputs = Vec::new();
        let rows_b = vec![row_b.clone(), row_b.clone(), row_b];
        let rows_a = vec![row_a.clone(), row_a.clone(), row_a];
        for slot in 0..7usize {
            batch_inputs.push(RejectionVerifyInput {
                seq_id: slot as u64,
                step_pos: slot,
                params: &greedy_params,
                draft_tokens: &[0, 0],
                draft_dists: &[],
                target_logits_rows: &rows_b,
            });
        }
        batch_inputs.push(RejectionVerifyInput {
            seq_id: 100,
            step_pos: 42,
            params: &p_inv,
            draft_tokens: &[1, 2],
            draft_dists: &[
                DraftDistribution::OneHot { token_id: 1 },
                DraftDistribution::OneHot { token_id: 2 },
            ],
            target_logits_rows: &rows_a,
        });
        let batch_out = RejectionSampler::verify_batch_cpu(&batch_inputs).unwrap();
        assert_eq!(batch_out[7], solo);
    }

    #[test]
    fn test_rejection_sampler_with_loopcd_contrast() {
        let spec = LoopCdContrastSpec {
            protect_from_id: 6,
            omega_max: 0.75,
        };
        // Contrast flips argmax from token 0 (p1=5.0, p3=2.0) to token 1 (p1=0.0, p3=1.9)
        let mut z3 = vec![2.0, 1.9, 0.5, 0.1, -1.0, -2.0, 10.0, -10.0];
        let z1 = vec![5.0, 0.0, 0.5, 0.1, -1.0, -2.0, 0.0, 0.0];
        // Mask out token 6 (protected special token >= protect_from_id) first as target logits would be
        z3[6] = f32::NEG_INFINITY;
        z3[7] = f32::NEG_INFINITY;
        let orig_6 = z3[6];
        let omega = apply_loopcd_contrast_f32(&mut z3, &z1, spec.protect_from_id, spec.omega_max);
        assert!(omega > 0.0 && omega <= spec.omega_max);
        assert_eq!(z3[6], orig_6); // protected & -inf untouched
        assert!(z3[1] > z3[0]);

        // Greedy RejectionSampler rejects draft=0 and recovers token 1
        let greedy = ExtendedSamplingParams {
            temperature: 0.0,
            unpadded_vocab_size: 8,
            vocab_stride: 8,
            ..Default::default()
        };
        let out_g = RejectionSampler::verify_sequence_cpu(&RejectionVerifyInput {
            seq_id: 7,
            step_pos: 3,
            params: &greedy,
            draft_tokens: &[0],
            draft_dists: &[],
            target_logits_rows: &[z3.clone(), z3.clone()],
        })
        .unwrap();
        assert_eq!(out_g.accepted_draft_count, 0);
        assert_eq!(out_g.emitted_tokens, vec![1]);

        // T=0.8 RejectionSampler executes cleanly against LoopCD-contrasted logits
        let stoch = ExtendedSamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            seed: 123,
            unpadded_vocab_size: 8,
            vocab_stride: 8,
            ..Default::default()
        };
        let out_s = RejectionSampler::verify_sequence_cpu(&RejectionVerifyInput {
            seq_id: 7,
            step_pos: 3,
            params: &stoch,
            draft_tokens: &[1],
            draft_dists: &[DraftDistribution::OneHot { token_id: 1 }],
            target_logits_rows: &[z3.clone(), z3],
        })
        .unwrap();
        assert!(!out_s.emitted_tokens.is_empty());
        assert!(out_s.emitted_tokens.iter().all(|&t| t < 6));
    }

    #[test]
    fn test_speculative_rollback_plan_across_block_boundaries() {
        use crate::inkling_engine::config::{KvCacheDtype, PrefixHashAlgo};
        use crate::inkling_engine::paged_kv::{BlockHashExtra, KVCacheConfig, KVCacheManager};

        // 1. Unit assertions on SpeculativeRollbackPlan across block boundaries
        let plan_reject = SpeculativeRollbackPlan::plan(1, 0, 13, 7, 1, 2, 16);
        // prev_total = 13 + 8 = 21 (2 blocks); keep_total = 13 + 2 = 15 (1 block)
        assert_eq!(plan_reject.prev_block_count, 2);
        assert_eq!(plan_reject.keep_block_count, 1);
        assert_eq!(plan_reject.blocks_to_free, 1);
        assert!(plan_reject.need_conv_restore);
        assert!(plan_reject.need_target_replay);
        assert!(plan_reject.need_kv_truncate);

        let plan_full = SpeculativeRollbackPlan::plan(1, 0, 13, 7, 7, 8, 16);
        assert_eq!(plan_full.keep_total, 21);
        assert_eq!(plan_full.blocks_to_free, 0);
        assert!(!plan_full.need_conv_restore);
        assert!(!plan_full.need_target_replay);
        assert!(!plan_full.need_kv_truncate);

        // 2. Integration test with real KVCacheManager (FullAttention + SWA + ShortConv1D + DSparkDraft + APC)
        let cfg: InklingConfig = serde_json::from_str(
            r#"{
            "text_config": {
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "sconv_kernel_size": 4,
                "local_layer_ids": [0, 2],
                "sliding_window_size": 64,
                "kv_block_tokens": 16
            },
            "mtp_config": {
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "intermediate_size": 512,
                "local_layer_ids": [0],
                "sliding_window_size": 64,
                "block_size": 8,
                "markov_rank": 64,
                "target_layer_ids": [0, 1, 2, 3]
            }
        }"#,
        )
        .unwrap();
        let kv_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            true,
            true,
            PrefixHashAlgo::Sha256,
            128,
        )
        .unwrap();
        assert_eq!(kv_cfg.groups.len(), 4);
        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();
        let initial_free = mgr.stats().free_pages;

        // Prompt of 13 tokens (< 16), then allocate 8 verify tokens (spanning blocks 0 and 1 across all groups)
        let prompt: Vec<u32> = (100..113).collect();
        mgr.allocate_slots(1, &prompt, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let verify_toks: Vec<u32> = (200..208).collect();
        mgr.allocate_decode_slots(1, verify_toks.len())
            .unwrap()
            .unwrap();
        mgr.commit_decode_tokens(1, &verify_toks).unwrap();
        assert_eq!(mgr.sequence_token_len(1), Some(21));
        assert_eq!(mgr.block_table_for_seq(1, 0).unwrap().len(), 2);
        assert_eq!(mgr.block_table_for_seq(1, 3).unwrap().len(), 2); // DSparkDraft group

        // Rollback to 15 tokens (1 input + 1 accepted draft -> frees block 1 across all groups)
        let freed = execute_kv_rollback(&mut mgr, 1, &plan_reject).unwrap();
        assert!(freed >= 3); // 1 block freed in each of FullAttention, SWA, DSparkDraft (plus any conv snapshot)
        assert_eq!(mgr.sequence_token_len(1), Some(15));
        assert_eq!(mgr.block_table_for_seq(1, 0).unwrap().len(), 1);
        assert_eq!(mgr.block_table_for_seq(1, 3).unwrap().len(), 1);

        // Seal a full block via 2 more tokens (total 17 tokens -> block 0 sealed in APC)
        mgr.allocate_decode_slots(1, 2).unwrap().unwrap();
        mgr.commit_decode_tokens(1, &[300, 301]).unwrap();
        mgr.free_sequence(1);

        // Warm APC hit on a 20-token prompt sharing first 16 tokens
        let prompt2: Vec<u32> = (100..113)
            .chain([200, 201, 300, 301, 400, 401, 402])
            .collect();
        let hit = mgr.get_computed_blocks(&prompt2, BlockHashExtra::default());
        assert_eq!(hit.matched_blocks, 1);
        assert_eq!(hit.aligned_prefix_tokens, 16);
        assert_eq!(hit.dspark_block_ids.len(), 1);

        // Reset prefix cache -> zero cached blocks, all pages reclaimed
        mgr.reset_prefix_cache();
        let miss = mgr.get_computed_blocks(&prompt2, BlockHashExtra::default());
        assert_eq!(miss.matched_blocks, 0);
        assert_eq!(mgr.stats().free_pages, initial_free);
    }

    #[cfg(feature = "native")]
    #[test]
    fn test_dspark_batched_graphed_draft_and_verify_params_layout_and_seed_mixing() {
        use std::process::Command;

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let unique = format!(
            "spark_plug_m43_layout_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let tmp_dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let _guard = TempDirGuard(tmp_dir.clone());

        // 1. Build minimal synthetic mtp.safetensors for model_draft_k = 7 (block_size = 8).
        let h_dim = 16usize;
        let rank = 8usize;
        let vocab = 32usize;
        let inter = 32usize;
        let q_dim = 16usize;
        let kv_dim = 8usize;
        let head_dim = 8usize;
        let rnn_in_dim = 2 * rank + 2 * h_dim;
        let rnn_out_dim = 3 * rank;

        let specs: Vec<(String, Vec<usize>)> = vec![
            ("fuse_weight".into(), vec![4, 4]),
            ("mask_embed".into(), vec![h_dim]),
            ("norm.weight".into(), vec![h_dim]),
            ("markov_head.dflare_norm.weight".into(), vec![h_dim]),
            ("markov_head.markov_w1.weight".into(), vec![vocab, rank]),
            ("markov_head.rnn_proj.weight".into(), vec![rnn_out_dim, rnn_in_dim]),
            ("markov_head.rnn_proj.bias".into(), vec![rnn_out_dim]),
            ("markov_head.hidden_out.weight".into(), vec![h_dim, rank]),
            ("markov_head.hidden_out.bias".into(), vec![h_dim]),
            ("layers.0.dflare_norm.weight".into(), vec![h_dim]),
            ("layers.0.input_layernorm.weight".into(), vec![h_dim]),
            ("layers.0.post_attention_layernorm.weight".into(), vec![h_dim]),
            ("layers.0.self_attn.q_proj.weight".into(), vec![q_dim, h_dim]),
            ("layers.0.self_attn.k_proj.weight".into(), vec![kv_dim, h_dim]),
            ("layers.0.self_attn.v_proj.weight".into(), vec![kv_dim, h_dim]),
            ("layers.0.self_attn.k_proj_ctx.weight".into(), vec![kv_dim, h_dim]),
            ("layers.0.self_attn.v_proj_ctx.weight".into(), vec![kv_dim, h_dim]),
            ("layers.0.self_attn.o_proj.weight".into(), vec![h_dim, q_dim]),
            ("layers.0.self_attn.q_norm.weight".into(), vec![head_dim]),
            ("layers.0.self_attn.k_norm.weight".into(), vec![head_dim]),
            ("layers.0.self_attn.k_norm_ctx.weight".into(), vec![head_dim]),
            ("layers.0.mlp.gate_proj.weight".into(), vec![inter, h_dim]),
            ("layers.0.mlp.up_proj.weight".into(), vec![inter, h_dim]),
            ("layers.0.mlp.down_proj.weight".into(), vec![h_dim, inter]),
        ];

        let mut header_map = serde_json::Map::new();
        let mut cursor = 0u64;
        for (name, shape) in &specs {
            let elems: usize = shape.iter().product();
            let bytes = (elems * 2) as u64;
            let mut desc = serde_json::Map::new();
            desc.insert("dtype".into(), serde_json::Value::String("BF16".into()));
            desc.insert(
                "shape".into(),
                serde_json::Value::Array(
                    shape.iter().map(|&d| serde_json::json!(d)).collect(),
                ),
            );
            desc.insert(
                "data_offsets".into(),
                serde_json::json!([cursor, cursor + bytes]),
            );
            header_map.insert(name.clone(), serde_json::Value::Object(desc));
            cursor += bytes;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + cursor as usize);
        st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&header_bytes);
        st_bytes.resize(8 + header_bytes.len() + cursor as usize, 0u8);
        std::fs::write(tmp_dir.join("mtp.safetensors"), &st_bytes).unwrap();

        // 2. Compile mock .so recording exact SampleParamsGpu seen by sample_warp_batch_bf16 & spec_reject_verify_batch_bf16.
        let c_path = tmp_dir.join("mock_dspark_layout.c");
        let so_path = tmp_dir.join("libmock_dspark_layout.so");

        let required_zero_stubs = [
            "spark_plug_rmsnorm_bf16",
            "spark_plug_nvfp4_topk_moe_w13_swiglu_bf16",
            "spark_plug_nvfp4_topk_moe_w2_accum_bf16",
            "spark_plug_short_conv1d_step_bf16",
            "spark_plug_paged_gqa_rel_decode_bf16",
            "spark_plug_bf16_gemv",
            "spark_plug_bf16_gemv_q_r_gate_sink",
            "spark_plug_bf16_gemv_gated_o",
            "spark_plug_bf16_gemv_kv",
            "spark_plug_short_conv1d_residual_add_bf16",
            "spark_plug_fp8_topk_moe_w13_swiglu_bf16",
            "spark_plug_fp8_topk_moe_w2_accum_bf16",
            "spark_plug_embedding_lookup_bf16",
            "spark_plug_add_bf16",
            "spark_plug_write_kv_bf16",
            "spark_plug_topk_router_bias_bf16",
            "spark_plug_attn_res_mix_norm_bf16",
            "spark_plug_attn_res_mix_raw_f32",
            "spark_plug_controller_blend_norm_bf16",
            "spark_plug_qkv_clip_norm_bf16",
            "spark_plug_rel_bias_bf16",
            "spark_plug_mul_sigmoid_gate_bf16",
            "spark_plug_bf16_to_f32",
            "spark_plug_argmax_bf16",
            "spark_plug_cuda_sync",
            "spark_plug_embedding_lookup_bf16_dev",
            "spark_plug_write_kv_bf16_dev",
            "spark_plug_paged_gqa_rel_decode_bf16_dev",
            "spark_plug_paged_gqa_init_scratch",
            "spark_plug_cuda_stream_create",
            "spark_plug_cuda_stream_destroy",
            "spark_plug_cuda_stream_sync",
            "spark_plug_bf16_gemm_batch",
            "spark_plug_embedding_lookup_bf16_batch",
            "spark_plug_attn_res_mix_norm_bf16_batch",
            "spark_plug_attn_res_mix_raw_f32_batch",
            "spark_plug_controller_blend_norm_bf16_batch",
            "spark_plug_short_conv1d_batch_bf16",
            "spark_plug_short_conv1d_residual_add_batch_bf16",
            "spark_plug_qkv_clip_norm_batch_bf16",
            "spark_plug_rel_bias_batch_bf16",
            "spark_plug_write_kv_batch_bf16",
            "spark_plug_paged_gqa_rel_batch_bf16",
            "spark_plug_topk_router_bias_batch_bf16",
            "spark_plug_nvfp4_topk_moe_w13_swiglu_batch_bf16",
            "spark_plug_nvfp4_topk_moe_w2_accum_batch_bf16",
            "spark_plug_fp8_topk_moe_w13_swiglu_batch_bf16",
            "spark_plug_fp8_topk_moe_w2_accum_batch_bf16",
            "spark_plug_argmax_batch_bf16",
            "spark_plug_cublas_init",
            "spark_plug_dspark_mix_norm_bf16",
            "spark_plug_dspark_head_norm_rope_bf16",
            "spark_plug_dspark_block_attn_bf16",
            "spark_plug_swiglu_bf16",
            "spark_plug_dspark_markov_gate_bf16",
            "spark_plug_write_kv_batch_bf16_dev",
            "spark_plug_paged_gqa_rel_batch_bf16_dev",
            "spark_plug_bf16_gemm_nn",
            "spark_plug_dspark_fold_logits_argmax_bf16",
            "spark_plug_sample_top_p_bf16",
            "spark_plug_short_conv1d_multi_bf16",
            "spark_plug_short_conv1d_residual_add_multi_bf16",
            "spark_plug_write_kv_multi_bf16",
            "spark_plug_paged_gqa_rel_multi_bf16",
            "spark_plug_loopcd_contrast_bf16",
            "spark_plug_dspark_fold_logits_argmax_batch_bf16",
            "spark_plug_dspark_fold_logits_batch_bf16",
            "spark_plug_dspark_capture_varlen_aux_bf16",
            "spark_plug_dspark_mix_norm_slotted_bf16",
            "spark_plug_dspark_build_block_embed_bf16",
            "spark_plug_dspark_head_norm_rope_block_dev_bf16",
            "spark_plug_dspark_head_norm_rope_varlen_bf16",
            "spark_plug_dspark_block_attn_batch_bf16",
            "spark_plug_dspark_pack_draft_h_bf16",
            "spark_plug_dspark_prep_rnn_in_batch_bf16",
            "spark_plug_dspark_markov_gate_batch_bf16",
            "spark_plug_loopcd_contrast_batch_bf16",
            "spark_plug_pack_verify_tokens_batch",
            "spark_plug_snapshot_slots_conv_bf16",
            "spark_plug_restore_slots_conv_bf16",
        ];

        let mut c_src = String::from(
            "#include <stddef.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n",
        );
        for sym in required_zero_stubs {
            c_src.push_str(&format!("int {}(void) {{ return 0; }}\n", sym));
        }
        c_src.push_str(
            r#"
typedef struct {
    uint64_t seed;
    float temperature;
    float top_p;
    float min_p;
    float typical_p;
    float top_a;
    float epsilon_cutoff;
    float eta_cutoff;
    int32_t top_k;
} MockSampleParamsGpu;

typedef struct {
    uint64_t req_seed;
    int32_t ctx_pos;
    int32_t verify_row_start;
    int32_t draft_len;
    int32_t is_ngram;
} MockSpecVerifySeqGpu;

typedef struct {
    const MockSampleParamsGpu* params;
    int32_t* out_tokens;
    float* out_z_max;
    float* out_log_z;
    int32_t* out_best_idx;
    int nr;
    int os;
    int oo;
} CapturedWarpCall;

typedef struct {
    int32_t b;
    int32_t step;
    float temperature;
    uint64_t seed;
} ParamReadLog;

static int g_capturing = 0;
static CapturedWarpCall g_cap_warps[32];
static int g_cap_count = 0;

static ParamReadLog g_draft_warp_logs[128];
static int g_draft_warp_log_len = 0;
static ParamReadLog g_verify_logs[128];
static int g_verify_log_len = 0;

int spark_plug_cuda_malloc(void** ptr, size_t bytes) {
    *ptr = calloc(1, bytes > 0 ? bytes : 16);
    return (*ptr != NULL) ? 0 : 1;
}
int spark_plug_cuda_free(void* ptr) {
    free(ptr);
    return 0;
}
int spark_plug_cuda_h2d(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_d2h(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_d2d(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_h2d_async(void* dst, const void* src, size_t bytes, void* st) {
    return spark_plug_cuda_h2d(dst, src, bytes, st);
}
int spark_plug_cuda_d2h_async(void* dst, const void* src, size_t bytes, void* st) {
    return spark_plug_cuda_d2h(dst, src, bytes, st);
}
int spark_plug_cuda_memset_zero(void* ptr, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0) memset(ptr, 0, bytes);
    return 0;
}

static void exec_draft_warp(const CapturedWarpCall* c) {
    for (int b = 0; b < c->nr; ++b) {
        MockSampleParamsGpu p = c->params[b];
        if (g_draft_warp_log_len < 128) {
            g_draft_warp_logs[g_draft_warp_log_len++] =
                (ParamReadLog){b, c->oo, p.temperature, p.seed};
        }
        size_t idx = (size_t)b * c->os + c->oo;
        if (c->out_tokens) c->out_tokens[idx] = 10 + b * 10 + c->oo;
        if (c->out_z_max) c->out_z_max[idx] = p.temperature;
        if (c->out_log_z) c->out_log_z[idx] = (float)(p.seed & 0xFFFFULL);
        if (c->out_best_idx) c->out_best_idx[idx] = 10 + c->oo;
    }
}

int spark_plug_cuda_graph_begin_capture(void* st) {
    (void)st;
    g_capturing = 1;
    g_cap_count = 0;
    return 0;
}

int spark_plug_cuda_graph_end_capture(void* st, void** exec_out) {
    (void)st;
    g_capturing = 0;
    CapturedWarpCall* cloned = (CapturedWarpCall*)malloc(sizeof(CapturedWarpCall) * (size_t)(g_cap_count + 1));
    if (!cloned) return 1;
    for (int i = 0; i < g_cap_count; ++i) cloned[i] = g_cap_warps[i];
    cloned[g_cap_count].nr = -1;
    *exec_out = (void*)cloned;
    return 0;
}

int spark_plug_cuda_graph_launch(void* exec, void* st) {
    (void)st;
    const CapturedWarpCall* calls = (const CapturedWarpCall*)exec;
    for (int i = 0; calls[i].nr >= 0; ++i) {
        exec_draft_warp(&calls[i]);
    }
    return 0;
}

int spark_plug_cuda_graph_destroy(void* exec) {
    free(exec);
    return 0;
}

int spark_plug_sample_warp_batch_bf16(
    void* l, const MockSampleParamsGpu* p, int32_t* ot, float* ozm, float* olz,
    int32_t* obi, int nr, int uv, int vs, int os, int oo, void* st
) {
    (void)l; (void)uv; (void)vs; (void)st;
    if (g_capturing) {
        if (g_cap_count < 32) {
            g_cap_warps[g_cap_count++] = (CapturedWarpCall){p, ot, ozm, olz, obi, nr, os, oo};
        }
        return 0;
    }
    for (int r = 0; r < nr; ++r) {
        if (ozm) ozm[r] = 1.0f;
        if (olz) olz[r] = 0.0f;
        if (obi) obi[r] = 0;
    }
    return 0;
}

int spark_plug_spec_reject_verify_batch_bf16(
    const void* tl, const MockSampleParamsGpu* tp, const float* tzm,
    const float* tlz, const int32_t* tbi, const void* dl, const MockSampleParamsGpu* dp,
    const float* dzm, const float* dlz, const int32_t* dt, const MockSpecVerifySeqGpu* seqs,
    int32_t* oac, int32_t* oct, int B, int mdk, int uv, int tvs, int dvs, void* st
) {
    (void)tl; (void)tp; (void)tzm; (void)tlz; (void)tbi; (void)dl; (void)dzm; (void)dlz;
    (void)uv; (void)tvs; (void)dvs; (void)st;
    for (int b = 0; b < B; ++b) {
        int k_b = seqs[b].draft_len;
        for (int j = 0; j < k_b; ++j) {
            size_t d_idx = (size_t)b * (size_t)mdk + (size_t)j;
            MockSampleParamsGpu p = dp[d_idx];
            if (g_verify_log_len < 128) {
                g_verify_logs[g_verify_log_len++] =
                    (ParamReadLog){b, j, p.temperature, p.seed};
            }
            if (oct && dt) {
                oct[(size_t)b * (size_t)(mdk + 1) + (size_t)j] = dt[d_idx];
            }
        }
        if (oac) oac[b] = k_b;
        if (oct) oct[(size_t)b * (size_t)(mdk + 1) + (size_t)k_b] = 99;
    }
    return 0;
}

void mock_reset_logs(void) {
    g_draft_warp_log_len = 0;
    g_verify_log_len = 0;
}
int mock_draft_warp_log_len(void) { return g_draft_warp_log_len; }
int mock_verify_log_len(void) { return g_verify_log_len; }
ParamReadLog mock_draft_warp_log_at(int i) { return g_draft_warp_logs[i]; }
ParamReadLog mock_verify_log_at(int i) { return g_verify_logs[i]; }
"#,
        );
        std::fs::write(&c_path, c_src).unwrap();

        let cc_bin = if Path::new("/usr/bin/cc").exists() {
            "/usr/bin/cc"
        } else {
            "cc"
        };
        let status = Command::new(cc_bin)
            .arg("-shared")
            .arg("-fPIC")
            .arg(&c_path)
            .arg("-o")
            .arg(&so_path)
            .status()
            .expect("failed to invoke C compiler for mock .so");
        assert!(status.success(), "mock .so compilation failed");

        #[repr(C)]
        #[derive(Clone, Copy, Debug)]
        struct ParamReadLog {
            b: i32,
            step: i32,
            temperature: f32,
            seed: u64,
        }

        let lib = Arc::new(unsafe { KernelLibrary::load(&so_path) }.expect("load mock .so"));
        let inspect_lib = unsafe { libloading::Library::new(&so_path) }.expect("open inspect .so");
        let mock_reset_logs: unsafe extern "C" fn() =
            unsafe { *inspect_lib.get(b"mock_reset_logs\0").unwrap() };
        let mock_draft_warp_log_len: unsafe extern "C" fn() -> i32 =
            unsafe { *inspect_lib.get(b"mock_draft_warp_log_len\0").unwrap() };
        let mock_verify_log_len: unsafe extern "C" fn() -> i32 =
            unsafe { *inspect_lib.get(b"mock_verify_log_len\0").unwrap() };
        let mock_draft_warp_log_at: unsafe extern "C" fn(i32) -> ParamReadLog =
            unsafe { *inspect_lib.get(b"mock_draft_warp_log_at\0").unwrap() };
        let mock_verify_log_at: unsafe extern "C" fn(i32) -> ParamReadLog =
            unsafe { *inspect_lib.get(b"mock_verify_log_at\0").unwrap() };

        // 3. Load DSpark7Drafter (model_draft_k = 7) and configure batched scratch.
        let cfg = InklingConfig {
            model_type: "inkling2_loop".into(),
            architectures: vec![],
            text_config: TextConfig {
                hidden_size: h_dim,
                vocab_size: vocab,
                unpadded_vocab_size: vocab,
                kv_block_tokens: 16,
                ..TextConfig::default()
            },
            mtp_config: Some(
                serde_json::to_value(MtpConfig {
                    hidden_size: h_dim,
                    num_hidden_layers: 1,
                    num_attention_heads: 2,
                    num_key_value_heads: 1,
                    head_dim,
                    intermediate_size: inter,
                    max_position_embeddings: 256,
                    rms_norm_eps: 1e-6,
                    rope_theta: 1_000_000.0,
                    local_layer_ids: vec![0],
                    sliding_window_size: 64,
                    block_size: 8, // model_draft_k = 7
                    markov_rank: rank,
                    target_layer_ids: vec![0, 1, 2, 3],
                    ..MtpConfig::default()
                })
                .unwrap(),
            ),
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_config: None,
            vision_config: None,
        };

        let embed_tokens = DeviceBuf::alloc(lib.clone(), vocab * h_dim * 2).unwrap();
        let embed_norm = DeviceBuf::alloc(lib.clone(), h_dim * 2).unwrap();
        let lm_head = ParallelLMHead::from_bf16(
            vocab,
            h_dim,
            DeviceBuf::alloc(lib.clone(), vocab * h_dim * 2).unwrap(),
        );

        let mut drafter = DSpark7Drafter::try_load_with_block_size(
            &tmp_dir,
            lib.clone(),
            &lm_head,
            4,
            &cfg,
            32,
            Some(16),
            std::ptr::null_mut(),
        )
        .unwrap()
        .expect("mtp.safetensors present");
        assert_eq!(drafter.dims().draft_k, 7);
        drafter
            .configure_batched_scratch(4, 4, 4, std::ptr::null_mut())
            .unwrap();
        assert_eq!(
            drafter.draft_verify_params_dev().bytes,
            4 * 7 * std::mem::size_of::<SampleParamsGpu>()
        );

        let b_batch = 2usize;
        let draft_k = 3usize;
        let ctx_positions = [10i32, 20i32];

        // Allocate verify buffers for B = 2, draft_k = 3 < model_draft_k = 7.
        let total_verify_rows = 8usize;
        let mut target_logits =
            DeviceBuf::alloc(lib.clone(), total_verify_rows * vocab * 2).unwrap();
        let target_params_dev = DeviceBuf::alloc(
            lib.clone(),
            total_verify_rows * std::mem::size_of::<SampleParamsGpu>(),
        )
        .unwrap();
        let mut target_z_max = DeviceBuf::alloc(lib.clone(), total_verify_rows * 4).unwrap();
        let mut target_log_z = DeviceBuf::alloc(lib.clone(), total_verify_rows * 4).unwrap();
        let mut target_best_idx = DeviceBuf::alloc(lib.clone(), total_verify_rows * 4).unwrap();
        let mut seqs_dev =
            DeviceBuf::alloc(lib.clone(), b_batch * std::mem::size_of::<SpecVerifySeqGpu>())
                .unwrap();
        let mut out_accepted_counts = DeviceBuf::alloc(lib.clone(), b_batch * 4).unwrap();
        let mut out_committed_tokens =
            DeviceBuf::alloc(lib.clone(), b_batch * (7 + 1) * 4).unwrap();

        let seqs = [
            SpecVerifySeqGpu {
                req_seed: 1000,
                ctx_pos: 10,
                verify_row_start: 0,
                draft_len: draft_k as i32,
                is_ngram: 0,
            },
            SpecVerifySeqGpu {
                req_seed: 2000,
                ctx_pos: 20,
                verify_row_start: 4,
                draft_len: draft_k as i32,
                is_ngram: 0,
            },
        ];

        // 4A. Case 1: draft_sample_params.len() == B (distinct temps 0.8 vs 1.5, per-step mixed seeds).
        unsafe { mock_reset_logs() };
        let per_seq_params = [
            SampleParamsGpu {
                seed: 1000,
                temperature: 0.8,
                top_p: 0.95,
                top_k: 32,
                ..SampleParamsGpu::default()
            },
            SampleParamsGpu {
                seed: 2000,
                temperature: 1.5,
                top_p: 0.9,
                top_k: 16,
                ..SampleParamsGpu::default()
            },
        ];
        let drafted = drafter
            .draft_block_batched_graphed(
                &[0, 1],
                &[5, 9],
                &ctx_positions,
                draft_k,
                Some(&per_seq_params),
                true,
                &embed_tokens,
                &embed_norm,
                &lm_head,
                std::ptr::null_mut(),
            )
            .unwrap();
        assert_eq!(drafted.len(), b_batch);
        assert_eq!(drafted[0], vec![10, 11, 12]);
        assert_eq!(drafted[1], vec![20, 21, 22]);
        assert_eq!(drafter.graph_cache_len(), 1);

        drafter
            .verify_speculative_batch_gpu(
                &mut target_logits,
                &target_params_dev,
                &mut target_z_max,
                &mut target_log_z,
                &mut target_best_idx,
                &seqs,
                &mut seqs_dev,
                drafter.draft_tokens_dev(),
                &mut out_accepted_counts,
                &mut out_committed_tokens,
                vocab,
                vocab,
                std::ptr::null_mut(),
            )
            .unwrap();

        let warp_len = unsafe { mock_draft_warp_log_len() } as usize;
        let verify_len = unsafe { mock_verify_log_len() } as usize;
        assert_eq!(warp_len, b_batch * draft_k);
        assert_eq!(verify_len, b_batch * draft_k);

        let mut warp_seen = [[(0.0f32, 0u64); 3]; 2];
        for idx in 0..warp_len {
            let entry = unsafe { mock_draft_warp_log_at(idx as i32) };
            warp_seen[entry.b as usize][entry.step as usize] = (entry.temperature, entry.seed);
        }
        let mut verify_seen = [[(0.0f32, 0u64); 3]; 2];
        for idx in 0..verify_len {
            let entry = unsafe { mock_verify_log_at(idx as i32) };
            verify_seen[entry.b as usize][entry.step as usize] = (entry.temperature, entry.seed);
        }

        for b in 0..b_batch {
            let expected_temp = if b == 0 { 0.8f32 } else { 1.5f32 };
            let base_seed = if b == 0 { 1000u64 } else { 2000u64 };
            let mut step_seeds = Vec::new();
            for step in 0..draft_k {
                let expected_seed = mix_step_seed(base_seed, (ctx_positions[b] as u64) + step as u64);
                assert!(
                    (warp_seen[b][step].0 - expected_temp).abs() < 1e-6,
                    "sample_warp_batch_bf16 temp mismatch at (b={}, step={}): got {}",
                    b,
                    step,
                    warp_seen[b][step].0
                );
                assert_eq!(
                    warp_seen[b][step].1, expected_seed,
                    "sample_warp_batch_bf16 seed mismatch at (b={}, step={})",
                    b, step
                );
                assert!(
                    (verify_seen[b][step].0 - expected_temp).abs() < 1e-6,
                    "spec_reject_verify_batch_bf16 temp mismatch at (b={}, step={}): got {}",
                    b,
                    step,
                    verify_seen[b][step].0
                );
                assert_eq!(
                    verify_seen[b][step].1, expected_seed,
                    "spec_reject_verify_batch_bf16 seed mismatch at (b={}, step={})",
                    b, step
                );
                step_seeds.push(expected_seed);
            }
            // Verify distinct per-step mixed seeds
            assert_ne!(step_seeds[0], step_seeds[1]);
            assert_ne!(step_seeds[1], step_seeds[2]);
            assert_ne!(step_seeds[0], step_seeds[2]);
        }

        // 4B. Case 2: draft_sample_params.len() == B * draft_k (cached graph replay preserves caller-supplied per-step params).
        unsafe { mock_reset_logs() };
        let per_step_params = [
            // b = 0, steps 0..3
            SampleParamsGpu {
                seed: 111,
                temperature: 0.6,
                ..SampleParamsGpu::default()
            },
            SampleParamsGpu {
                seed: 222,
                temperature: 0.7,
                ..SampleParamsGpu::default()
            },
            SampleParamsGpu {
                seed: 333,
                temperature: 0.8,
                ..SampleParamsGpu::default()
            },
            // b = 1, steps 0..3
            SampleParamsGpu {
                seed: 444,
                temperature: 1.3,
                ..SampleParamsGpu::default()
            },
            SampleParamsGpu {
                seed: 555,
                temperature: 1.5,
                ..SampleParamsGpu::default()
            },
            SampleParamsGpu {
                seed: 666,
                temperature: 1.7,
                ..SampleParamsGpu::default()
            },
        ];
        drafter
            .draft_block_batched_graphed(
                &[0, 1],
                &[5, 9],
                &ctx_positions,
                draft_k,
                Some(&per_step_params),
                true,
                &embed_tokens,
                &embed_norm,
                &lm_head,
                std::ptr::null_mut(),
            )
            .unwrap();
        assert_eq!(drafter.graph_cache_len(), 1);

        drafter
            .verify_speculative_batch_gpu(
                &mut target_logits,
                &target_params_dev,
                &mut target_z_max,
                &mut target_log_z,
                &mut target_best_idx,
                &seqs,
                &mut seqs_dev,
                drafter.draft_tokens_dev(),
                &mut out_accepted_counts,
                &mut out_committed_tokens,
                vocab,
                vocab,
                std::ptr::null_mut(),
            )
            .unwrap();

        let warp_len2 = unsafe { mock_draft_warp_log_len() } as usize;
        let verify_len2 = unsafe { mock_verify_log_len() } as usize;
        assert_eq!(warp_len2, b_batch * draft_k);
        assert_eq!(verify_len2, b_batch * draft_k);

        let mut warp_seen2 = [[(0.0f32, 0u64); 3]; 2];
        for idx in 0..warp_len2 {
            let entry = unsafe { mock_draft_warp_log_at(idx as i32) };
            warp_seen2[entry.b as usize][entry.step as usize] = (entry.temperature, entry.seed);
        }
        let mut verify_seen2 = [[(0.0f32, 0u64); 3]; 2];
        for idx in 0..verify_len2 {
            let entry = unsafe { mock_verify_log_at(idx as i32) };
            verify_seen2[entry.b as usize][entry.step as usize] = (entry.temperature, entry.seed);
        }

        for b in 0..b_batch {
            for step in 0..draft_k {
                let expected = per_step_params[b * draft_k + step];
                assert!((warp_seen2[b][step].0 - expected.temperature).abs() < 1e-6);
                assert_eq!(warp_seen2[b][step].1, expected.seed);
                assert!((verify_seen2[b][step].0 - expected.temperature).abs() < 1e-6);
                assert_eq!(verify_seen2[b][step].1, expected.seed);
            }
        }

        // Verify per-slot aux_last pointer offsets (single source of truth for Path B1 & batched draft)
        let base_ptrs = drafter.slot_aux_last_ptrs();
        let slot_stride = drafter.dims().hidden_size * 2;
        for s in 0..drafter.max_slots() {
            let slot_ptrs = drafter.slot_aux_last_ptrs_for_slot(s).unwrap();
            for k in 0..4 {
                assert_eq!(
                    slot_ptrs[k] as usize,
                    base_ptrs[k] as usize + s * slot_stride
                );
            }
        }
        assert!(drafter.slot_aux_last_ptrs_for_slot(drafter.max_slots()).is_err());

        // Verify commit_slot_aux_and_ctx updates slot_ctx_pos on Path B / B1 / A1
        let dummy_aux = DeviceBuf::alloc(lib.clone(), 3 * slot_stride).unwrap();
        let aux_ptrs = [
            dummy_aux.as_ptr(),
            dummy_aux.as_ptr(),
            dummy_aux.as_ptr(),
            dummy_aux.as_ptr(),
        ];
        drafter
            .commit_slot_aux_and_ctx(2, aux_ptrs, None, 10, 3, std::ptr::null_mut())
            .unwrap();
        assert_eq!(drafter.slot_ctx_pos(2), Some(13));
    }
}
