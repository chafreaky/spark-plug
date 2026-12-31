//! Exact Full-Vocab Sampling, `LogitsProcessor` Pipeline, Penalties, Bad Words & Logprobs
//! (`#177`, `#180`–`#193`, `#195`, `#200`, `#202`).
//!
//! Pure-Rust module usable under both `default` (`cpu-gateway`) and `--features native`,
//! with zero Python or compile-time CUDA dependencies.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use crate::inkling_engine::guided::GuidedSession;
use crate::inkling_engine::EngineError;

/// Legacy BF16 masked sentinel (`-1.077e35`, `< -1e30f`).
pub const BF16_MASK_NEG_INF: u16 = 0xF9A6;
/// Canonical IEEE BF16 `-inf` (`-INFINITY`).
pub const BF16_NEG_INF: u16 = 0xFF80;

const MASK_LOGIT_THRESHOLD: f32 = -1e29;

/// Convert raw IEEE-754 BF16 bits to `f32`.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Convert `f32` to IEEE-754 BF16 bits using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7FC0;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

// ============================================================================
// Batch-Invariant SplitMix64 RNG (#187)
// ============================================================================

/// SplitMix64 finalizer avalanche matching CUDA kernel `splitmix64_avalanche`.
#[inline]
pub fn splitmix64_avalanche(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

/// Full SplitMix64 step (`x + gamma` followed by avalanche).
#[inline]
pub fn splitmix64(x: u64) -> u64 {
    splitmix64_avalanche(x.wrapping_add(0x9E3779B97F4A7C15))
}

/// Batch-invariant per-step RNG seed derived STRICTLY from `(req_seed, step_pos)`.
///
/// Never incorporates batch row index `b` or KV slot ID (`#187`).
#[inline]
pub fn mix_step_seed(req_seed: u64, step_pos: u64) -> u64 {
    splitmix64(req_seed ^ step_pos.wrapping_mul(0x9E3779B97F4A7C15))
}

/// Deterministic uniform `f64` in `[0.0, 1.0)` matching the exact CUDA kernel draw:
/// `(double)(z >> 11) * (1.0 / 9007199254740992.0)` where `z = splitmix64_avalanche(mixed_seed)`.
#[inline]
pub fn rng_uniform_f64(mixed_seed: u64) -> f64 {
    let z = splitmix64_avalanche(mixed_seed);
    ((z >> 11) as f64) * (1.0 / 9007199254740992.0)
}

/// Convenience `f32` projection of `rng_uniform_f64`.
#[inline]
pub fn rng_uniform_f32(mixed_seed: u64) -> f32 {
    rng_uniform_f64(mixed_seed) as f32
}

// ============================================================================
// Extended Sampling Parameters & Validation (#177, #180-#193, #195)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct ExtendedSamplingParams {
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
    pub min_tokens: usize,
    pub max_thinking_tokens: Option<usize>,
    pub logit_bias: HashMap<u32, f32>,
    pub bad_words_ids: Vec<Vec<u32>>,
    pub allowed_token_ids: Option<Vec<u32>>,
    pub logprobs: Option<u32>,
    pub top_logprobs: Option<u32>,
    pub prompt_logprobs: Option<u32>,
    pub unpadded_vocab_size: usize,
    pub vocab_stride: usize,
}

impl Default for ExtendedSamplingParams {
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
            min_tokens: 0,
            max_thinking_tokens: None,
            logit_bias: HashMap::new(),
            bad_words_ids: Vec::new(),
            allowed_token_ids: None,
            logprobs: None,
            top_logprobs: None,
            prompt_logprobs: None,
            unpadded_vocab_size: 200058,
            vocab_stride: 200058,
        }
    }
}

impl ExtendedSamplingParams {
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.unpadded_vocab_size == 0 {
            return Err(EngineError::invalid_request(
                "unpadded_vocab_size must be > 0",
            ));
        }
        if self.vocab_stride < self.unpadded_vocab_size {
            return Err(EngineError::invalid_request(format!(
                "vocab_stride ({}) must be >= unpadded_vocab_size ({})",
                self.vocab_stride, self.unpadded_vocab_size
            )));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(
                EngineError::invalid_request("Parameter 'temperature' must be >= 0.0")
                    .with_param("temperature")
                    .with_code("invalid_value"),
            );
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(
                EngineError::invalid_request("Parameter 'top_p' must be in (0.0, 1.0]")
                    .with_param("top_p")
                    .with_code("invalid_value"),
            );
        }
        if self.top_k < -1 {
            return Err(
                EngineError::invalid_request("Parameter 'top_k' must be >= -1")
                    .with_param("top_k")
                    .with_code("invalid_value"),
            );
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(
                EngineError::invalid_request("Parameter 'min_p' must be in [0.0, 1.0]")
                    .with_param("min_p")
                    .with_code("invalid_value"),
            );
        }
        if !self.typical_p.is_finite() || self.typical_p <= 0.0 || self.typical_p > 1.0 {
            return Err(
                EngineError::invalid_request("Parameter 'typical_p' must be in (0.0, 1.0]")
                    .with_param("typical_p")
                    .with_code("invalid_value"),
            );
        }
        if !self.top_a.is_finite() || self.top_a < 0.0 {
            return Err(
                EngineError::invalid_request("Parameter 'top_a' must be >= 0.0")
                    .with_param("top_a")
                    .with_code("invalid_value"),
            );
        }
        if !self.epsilon_cutoff.is_finite() || self.epsilon_cutoff < 0.0 {
            return Err(
                EngineError::invalid_request("Parameter 'epsilon_cutoff' must be >= 0.0")
                    .with_param("epsilon_cutoff")
                    .with_code("invalid_value"),
            );
        }
        if !self.eta_cutoff.is_finite() || self.eta_cutoff < 0.0 {
            return Err(
                EngineError::invalid_request("Parameter 'eta_cutoff' must be >= 0.0")
                    .with_param("eta_cutoff")
                    .with_code("invalid_value"),
            );
        }
        if !self.presence_penalty.is_finite()
            || !(-2.0..=2.0).contains(&self.presence_penalty)
        {
            return Err(EngineError::invalid_request(
                "Parameter 'presence_penalty' must be in [-2.0, 2.0]",
            )
            .with_param("presence_penalty")
            .with_code("invalid_value"));
        }
        if !self.frequency_penalty.is_finite()
            || !(-2.0..=2.0).contains(&self.frequency_penalty)
        {
            return Err(EngineError::invalid_request(
                "Parameter 'frequency_penalty' must be in [-2.0, 2.0]",
            )
            .with_param("frequency_penalty")
            .with_code("invalid_value"));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(
                EngineError::invalid_request("Parameter 'repetition_penalty' must be > 0.0")
                    .with_param("repetition_penalty")
                    .with_code("invalid_value"),
            );
        }
        if let Some(tlp) = self.top_logprobs {
            if tlp > 20 {
                return Err(
                    EngineError::invalid_request("Parameter 'top_logprobs' must be in [0, 20]")
                        .with_param("top_logprobs")
                        .with_code("invalid_value"),
                );
            }
        }
        for (&tok, &bias) in &self.logit_bias {
            if (tok as usize) >= self.unpadded_vocab_size {
                return Err(EngineError::invalid_request(format!(
                    "logit_bias token ID {} out of vocab range [0, {})",
                    tok, self.unpadded_vocab_size
                ))
                .with_param("logit_bias")
                .with_code("invalid_value"));
            }
            if !bias.is_finite() {
                return Err(EngineError::invalid_request(format!(
                    "logit_bias[{}] value must be finite",
                    tok
                ))
                .with_param("logit_bias")
                .with_code("invalid_value"));
            }
        }
        if let Some(ref allowed) = self.allowed_token_ids {
            if allowed.is_empty() {
                return Err(EngineError::invalid_request(
                    "Parameter 'allowed_token_ids' must not be empty",
                )
                .with_param("allowed_token_ids")
                .with_code("invalid_value"));
            }
            for &tok in allowed {
                if (tok as usize) >= self.unpadded_vocab_size {
                    return Err(EngineError::invalid_request(format!(
                        "allowed_token_ids entry {} out of vocab range [0, {})",
                        tok, self.unpadded_vocab_size
                    ))
                    .with_param("allowed_token_ids")
                    .with_code("invalid_value"));
                }
            }
        }
        for (idx, seq) in self.bad_words_ids.iter().enumerate() {
            if seq.is_empty() {
                return Err(EngineError::invalid_request(format!(
                    "bad_words_ids[{}] must not be empty",
                    idx
                ))
                .with_param("bad_words_ids")
                .with_code("invalid_value"));
            }
            for &tok in seq {
                if (tok as usize) >= self.unpadded_vocab_size {
                    return Err(EngineError::invalid_request(format!(
                        "bad_words_ids[{}] token {} out of vocab range [0, {})",
                        idx, tok, self.unpadded_vocab_size
                    ))
                    .with_param("bad_words_ids")
                    .with_code("invalid_value"));
                }
            }
        }
        Ok(())
    }

    pub fn to_sample_params_gpu(
        &self,
        step_pos: usize,
    ) -> crate::inkling_engine::ffi::SampleParamsGpu {
        crate::inkling_engine::ffi::SampleParamsGpu {
            seed: mix_step_seed(self.seed, step_pos as u64),
            temperature: self.temperature,
            top_p: self.top_p,
            min_p: self.min_p,
            typical_p: self.typical_p,
            top_a: self.top_a,
            epsilon_cutoff: self.epsilon_cutoff,
            eta_cutoff: self.eta_cutoff,
            top_k: self.top_k,
        }
    }
}

// ============================================================================
// LogitMaskBuffer & LogitsProcessor Pipeline (#193)
// ============================================================================

/// Per-row packed LSB-first `u32` bitmask, sparse banned IDs, and sparse additive biases.
///
/// Bit layout (`word = idx >> 5`, `1u32 << (idx & 31)`) matches
/// `guided::GuidedSession::compute_mask_u32`.
#[derive(Debug, Clone, Default)]
pub struct LogitMaskBuffer {
    pub vocab_size: usize,
    pub allowed_bitmask: Option<Vec<u32>>,
    pub banned_tokens: Vec<u32>,
    pub logit_biases: Vec<(u32, f32)>,
}

impl LogitMaskBuffer {
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            allowed_bitmask: None,
            banned_tokens: Vec::new(),
            logit_biases: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.allowed_bitmask = None;
        self.banned_tokens.clear();
        self.logit_biases.clear();
    }

    #[inline]
    fn clear_unused_tail_bits(bm: &mut [u32], vocab_size: usize) {
        let rem = vocab_size & 31;
        if rem != 0 && !bm.is_empty() {
            let last_idx = bm.len() - 1;
            bm[last_idx] &= (1u32 << rem) - 1;
        }
    }

    pub fn ban_token(&mut self, tok: u32) {
        let idx = tok as usize;
        if idx >= self.vocab_size {
            return;
        }
        if let Some(ref mut bm) = self.allowed_bitmask {
            let word = idx >> 5;
            if let Some(slot) = bm.get_mut(word) {
                *slot &= !(1u32 << (idx & 31));
            }
        } else {
            self.banned_tokens.push(tok);
        }
    }

    pub fn intersect_bitmask(&mut self, mask_u32: &[u32]) {
        let words = self.vocab_size.div_ceil(32);
        if words == 0 {
            return;
        }
        match self.allowed_bitmask {
            Some(ref mut bm) => {
                if bm.len() < words {
                    bm.resize(words, 0);
                }
                for (w, slot) in bm.iter_mut().take(words).enumerate() {
                    *slot &= mask_u32.get(w).copied().unwrap_or(0);
                }
                Self::clear_unused_tail_bits(&mut bm[..words], self.vocab_size);
            }
            None => {
                let mut bm = vec![0u32; words];
                let copy_n = mask_u32.len().min(words);
                bm[..copy_n].copy_from_slice(&mask_u32[..copy_n]);
                Self::clear_unused_tail_bits(&mut bm, self.vocab_size);
                for &banned in &self.banned_tokens {
                    let idx = banned as usize;
                    if idx < self.vocab_size {
                        bm[idx >> 5] &= !(1u32 << (idx & 31));
                    }
                }
                self.banned_tokens.clear();
                self.allowed_bitmask = Some(bm);
            }
        }
    }

    pub fn restrict_to_allowed_ids(&mut self, allowed: &[u32]) {
        let words = self.vocab_size.div_ceil(32);
        let mut mask = vec![0u32; words];
        for &tok in allowed {
            let idx = tok as usize;
            if idx < self.vocab_size {
                mask[idx >> 5] |= 1u32 << (idx & 31);
            }
        }
        self.intersect_bitmask(&mask);
    }

    pub fn add_bias(&mut self, tok: u32, bias: f32) {
        if (tok as usize) < self.vocab_size && bias.is_finite() {
            self.logit_biases.push((tok, bias));
        }
    }

    pub fn is_allowed(&self, tok: u32) -> bool {
        let idx = tok as usize;
        if idx >= self.vocab_size {
            return false;
        }
        if let Some(ref bm) = self.allowed_bitmask {
            let word = idx >> 5;
            if word >= bm.len() || ((bm[word] >> (idx & 31)) & 1) == 0 {
                return false;
            }
        }
        !self.banned_tokens.contains(&tok)
    }

    /// Apply biases first, then bitmask, sparse banned tokens, and padding clamp to `f32` logits.
    pub fn apply_f32(&self, logits: &mut [f32]) {
        let active_len = self.vocab_size.min(logits.len());
        for &(tok, bias) in &self.logit_biases {
            let idx = tok as usize;
            if idx < active_len {
                let v = logits[idx];
                if v.is_finite() && v > MASK_LOGIT_THRESHOLD {
                    logits[idx] = v + bias;
                }
            }
        }
        if let Some(ref bm) = self.allowed_bitmask {
            for (i, slot) in logits.iter_mut().take(active_len).enumerate() {
                let word = i >> 5;
                let allowed = word < bm.len() && ((bm[word] >> (i & 31)) & 1) != 0;
                if !allowed {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
        for &tok in &self.banned_tokens {
            let idx = tok as usize;
            if idx < active_len {
                logits[idx] = f32::NEG_INFINITY;
            }
        }
        for slot in logits.iter_mut().skip(self.vocab_size) {
            *slot = f32::NEG_INFINITY;
        }
    }
}

#[derive(Debug, Clone)]
pub struct LogitsBatchEntry<'a> {
    pub seq_id: u64,
    pub step_pos: usize,
    pub generated_len: usize,
    pub thinking_len: usize,
    pub in_thinking: bool,
    pub apply_loopcd: bool,
    pub params: &'a ExtendedSamplingParams,
}

pub struct LogitsBatchContext<'a> {
    pub entries: &'a [LogitsBatchEntry<'a>],
    pub unpadded_vocab_size: usize,
    pub protect_special_from_id: u32,
}

pub struct BatchLogitMods<'a> {
    pub masks: &'a mut [LogitMaskBuffer],
    pub host_logits_f32: Option<&'a mut [Vec<f32>]>,
    pub penalty_entries: &'a mut [Vec<(u32, u32)>],
    pub loopcd_active: &'a mut [bool],
    pub forced_tokens: &'a mut [Option<u32>],
}

#[derive(Debug, Clone, Default)]
pub struct StepLogitMod {
    pub mask: LogitMaskBuffer,
    pub penalty_entries: Vec<(u32, u32)>,
    pub loopcd_active: bool,
    pub forced_token: Option<u32>,
}

pub trait LogitsProcessor: Send + Sync {
    fn name(&self) -> &'static str;
    fn clone_box(&self) -> Box<dyn LogitsProcessor>;
    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError>;
    fn on_tokens_committed(&mut self, _seq_id: u64, _tokens: &[u32]) {}
    fn on_rollback(&mut self, _seq_id: u64, _n: usize) {}
    fn on_fork_sequence(&mut self, _parent_seq_id: u64, _child_seq_id: u64) {}
    fn on_remove_sequence(&mut self, _seq_id: u64) {}
}

#[derive(Default)]
pub struct LogitsProcessorPipeline {
    processors: Vec<Box<dyn LogitsProcessor>>,
}

impl Clone for LogitsProcessorPipeline {
    fn clone(&self) -> Self {
        Self {
            processors: self.processors.iter().map(|p| p.clone_box()).collect(),
        }
    }
}

impl std::fmt::Debug for LogitsProcessorPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&'static str> = self.processors.iter().map(|p| p.name()).collect();
        f.debug_struct("LogitsProcessorPipeline")
            .field("processors", &names)
            .finish()
    }
}

impl LogitsProcessorPipeline {
    pub fn new() -> Self {
        Self {
            processors: Vec::new(),
        }
    }

    pub fn clone_for_fork(&self, parent_seq_id: u64, child_seq_id: u64) -> Self {
        let mut child = self.clone();
        child.on_fork_sequence(parent_seq_id, child_seq_id);
        if parent_seq_id != child_seq_id {
            child.on_remove_sequence(parent_seq_id);
        }
        child
    }

    pub fn compute_step_mod(
        &mut self,
        entry: &LogitsBatchEntry<'_>,
        unpadded_vocab_size: usize,
        protect_special_from_id: u32,
    ) -> Result<StepLogitMod, EngineError> {
        let ctx = LogitsBatchContext {
            entries: std::slice::from_ref(entry),
            unpadded_vocab_size,
            protect_special_from_id,
        };
        let mut masks = vec![LogitMaskBuffer::new(unpadded_vocab_size)];
        let mut penalty_entries = vec![Vec::new()];
        let mut loopcd_active = vec![false];
        let mut forced_tokens = vec![None];
        {
            let mut mods = BatchLogitMods {
                masks: &mut masks,
                host_logits_f32: None,
                penalty_entries: &mut penalty_entries,
                loopcd_active: &mut loopcd_active,
                forced_tokens: &mut forced_tokens,
            };
            self.apply_batch(&ctx, &mut mods)?;
        }
        Ok(StepLogitMod {
            mask: masks.pop().unwrap_or_else(|| LogitMaskBuffer::new(unpadded_vocab_size)),
            penalty_entries: penalty_entries.pop().unwrap_or_default(),
            loopcd_active: loopcd_active[0],
            forced_token: forced_tokens[0],
        })
    }

    pub fn register(&mut self, processor: Box<dyn LogitsProcessor>) {
        self.processors.push(processor);
    }

    pub fn processors(&self) -> &[Box<dyn LogitsProcessor>] {
        &self.processors
    }

    pub fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        let n = ctx.entries.len();
        if mods.masks.len() != n
            || mods.penalty_entries.len() != n
            || mods.loopcd_active.len() != n
            || mods.forced_tokens.len() != n
        {
            return Err(EngineError::invalid_request(
                "BatchLogitMods slice length mismatch with LogitsBatchContext.entries",
            ));
        }
        if let Some(ref rows) = mods.host_logits_f32 {
            if rows.len() != n {
                return Err(EngineError::invalid_request(
                    "host_logits_f32 length mismatch with LogitsBatchContext.entries",
                ));
            }
        }
        for proc in &mut self.processors {
            proc.apply_batch(ctx, mods)?;
        }
        for (row, mask) in mods.masks.iter().enumerate() {
            if let Some(forced) = mods.forced_tokens[row] {
                if !mask.is_allowed(forced) {
                    mods.forced_tokens[row] = None;
                }
            }
        }
        Ok(())
    }

    /// Convenience helper for pure-CPU pipelines: runs all registered processors
    /// (applying penalties directly to `logits_rows`) and then applies each row's
    /// `LogitMaskBuffer` (`logit_biases`, `allowed_bitmask`, `banned_tokens`, padding clamp)
    /// exactly once, returning per-row `forced_tokens`.
    pub fn apply_batch_f32(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        logits_rows: &mut [Vec<f32>],
    ) -> Result<Vec<Option<u32>>, EngineError> {
        let n = ctx.entries.len();
        if logits_rows.len() != n {
            return Err(EngineError::invalid_request(
                "logits_rows length mismatch with LogitsBatchContext.entries",
            ));
        }
        let mut masks: Vec<LogitMaskBuffer> = (0..n)
            .map(|_| LogitMaskBuffer::new(ctx.unpadded_vocab_size))
            .collect();
        let mut penalty_entries = vec![Vec::new(); n];
        let mut loopcd_active = vec![false; n];
        let mut forced_tokens = vec![None; n];
        {
            let mut mods = BatchLogitMods {
                masks: &mut masks,
                host_logits_f32: Some(logits_rows),
                penalty_entries: &mut penalty_entries,
                loopcd_active: &mut loopcd_active,
                forced_tokens: &mut forced_tokens,
            };
            self.apply_batch(ctx, &mut mods)?;
        }
        for (row, mask) in masks.iter().enumerate() {
            mask.apply_f32(&mut logits_rows[row]);
            if let Some(forced) = forced_tokens[row] {
                let idx = forced as usize;
                if mask.is_allowed(forced)
                    && idx < ctx.unpadded_vocab_size
                    && idx < logits_rows[row].len()
                {
                    logits_rows[row].fill(f32::NEG_INFINITY);
                    logits_rows[row][idx] = 0.0;
                } else {
                    forced_tokens[row] = None;
                }
            }
        }
        Ok(forced_tokens)
    }

    pub fn on_tokens_committed(&mut self, seq_id: u64, tokens: &[u32]) {
        for proc in &mut self.processors {
            proc.on_tokens_committed(seq_id, tokens);
        }
    }

    pub fn on_rollback(&mut self, seq_id: u64, n: usize) {
        for proc in &mut self.processors {
            proc.on_rollback(seq_id, n);
        }
    }

    pub fn on_fork_sequence(&mut self, parent_seq_id: u64, child_seq_id: u64) {
        for proc in &mut self.processors {
            proc.on_fork_sequence(parent_seq_id, child_seq_id);
        }
    }

    pub fn on_remove_sequence(&mut self, seq_id: u64) {
        for proc in &mut self.processors {
            proc.on_remove_sequence(seq_id);
        }
    }
}

// ============================================================================
// Built-in Processors (#184-#186, #190-#192, #195, #200, #202, #23-#34)
// ============================================================================

/// Clamps `[unpadded_vocab_size..vocab_stride)` padding columns and optional protected control/pad IDs (#195).
#[derive(Debug, Clone)]
pub struct SpecialTokenGuard {
    pub unpadded_vocab_size: usize,
    pub vocab_stride: usize,
    pub protected_special_ids: Vec<u32>,
}

impl SpecialTokenGuard {
    pub fn new(
        unpadded_vocab_size: usize,
        vocab_stride: usize,
        protected_special_ids: Vec<u32>,
    ) -> Self {
        Self {
            unpadded_vocab_size,
            vocab_stride,
            protected_special_ids,
        }
    }
}

impl LogitsProcessor for SpecialTokenGuard {
    fn name(&self) -> &'static str {
        "SpecialTokenGuard"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        let clamp_from = self.unpadded_vocab_size.min(ctx.unpadded_vocab_size);
        for (row, _) in ctx.entries.iter().enumerate() {
            for &tok in &self.protected_special_ids {
                mods.masks[row].ban_token(tok);
            }
            if let Some(ref mut rows) = mods.host_logits_f32 {
                for slot in rows[row].iter_mut().skip(clamp_from) {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct SeqPenaltyState {
    prompt_unique: HashSet<u32>,
    output_counts: HashMap<u32, u32>,
    output_history: Vec<u32>,
}

/// Tracks per-sequence prompt unique tokens and output token counts with O(n) rollback & CoW fork (#184-#186).
#[derive(Debug, Clone, Default)]
pub struct PenaltyTracker {
    states: HashMap<u64, SeqPenaltyState>,
}

impl PenaltyTracker {
    pub fn new() -> Self {
        Self {
            states: HashMap::new(),
        }
    }

    pub fn register_sequence(&mut self, seq_id: u64, prompt_tokens: &[u32]) {
        let mut st = SeqPenaltyState::default();
        st.prompt_unique.reserve(prompt_tokens.len());
        for &tok in prompt_tokens {
            st.prompt_unique.insert(tok);
        }
        self.states.insert(seq_id, st);
    }

    pub fn output_count(&self, seq_id: u64, tok: u32) -> u32 {
        self.states
            .get(&seq_id)
            .and_then(|s| s.output_counts.get(&tok).copied())
            .unwrap_or(0)
    }

    pub fn has_prompt_token(&self, seq_id: u64, tok: u32) -> bool {
        self.states
            .get(&seq_id)
            .is_some_and(|s| s.prompt_unique.contains(&tok))
    }

    pub fn export_csr_row(
        &self,
        seq_id: u64,
        need_rep: bool,
        need_pres_freq: bool,
    ) -> Vec<(u32, u32)> {
        if !need_rep && !need_pres_freq {
            return Vec::new();
        }
        let Some(st) = self.states.get(&seq_id) else {
            return Vec::new();
        };
        let mut out: Vec<(u32, u32)> = Vec::new();
        out.reserve(
            st.output_counts.len() + if need_rep { st.prompt_unique.len() } else { 0 },
        );
        for (&tok, &cnt) in &st.output_counts {
            if cnt > 0 {
                out.push((tok, cnt));
            }
        }
        if need_rep {
            for &tok in &st.prompt_unique {
                if !st.output_counts.contains_key(&tok) {
                    out.push((tok, 0));
                }
            }
        }
        out.sort_unstable_by_key(|&(tok, _)| tok);
        out
    }

    pub fn apply_penalties_f32(
        logits: &mut [f32],
        entries: &[(u32, u32)],
        presence_penalty: f32,
        frequency_penalty: f32,
        repetition_penalty: f32,
    ) {
        let apply_rep = (repetition_penalty - 1.0).abs() > 1e-6 && repetition_penalty > 0.0;
        let apply_pf = presence_penalty.abs() > 1e-6 || frequency_penalty.abs() > 1e-6;
        if !apply_rep && !apply_pf {
            return;
        }
        for &(tok, out_count) in entries {
            let Some(slot) = logits.get_mut(tok as usize) else {
                continue;
            };
            let mut v = *slot;
            if !v.is_finite() || v <= MASK_LOGIT_THRESHOLD {
                continue;
            }
            if apply_rep {
                v = if v > 0.0 {
                    v / repetition_penalty
                } else {
                    v * repetition_penalty
                };
            }
            if apply_pf && out_count > 0 {
                v -= presence_penalty + frequency_penalty * (out_count as f32);
            }
            *slot = v;
        }
    }
}

impl LogitsProcessor for PenaltyTracker {
    fn name(&self) -> &'static str {
        "PenaltyTracker"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        for (row, entry) in ctx.entries.iter().enumerate() {
            let need_rep = (entry.params.repetition_penalty - 1.0).abs() > 1e-6;
            let need_pf = entry.params.presence_penalty.abs() > 1e-6
                || entry.params.frequency_penalty.abs() > 1e-6;
            let csr = self.export_csr_row(entry.seq_id, need_rep, need_pf);
            if let Some(ref mut rows) = mods.host_logits_f32 {
                Self::apply_penalties_f32(
                    &mut rows[row],
                    &csr,
                    entry.params.presence_penalty,
                    entry.params.frequency_penalty,
                    entry.params.repetition_penalty,
                );
            }
            mods.penalty_entries[row] = csr;
        }
        Ok(())
    }

    fn on_tokens_committed(&mut self, seq_id: u64, tokens: &[u32]) {
        let st = self.states.entry(seq_id).or_default();
        for &tok in tokens {
            st.output_history.push(tok);
            *st.output_counts.entry(tok).or_insert(0) += 1;
        }
    }

    fn on_rollback(&mut self, seq_id: u64, n: usize) {
        let Some(st) = self.states.get_mut(&seq_id) else {
            return;
        };
        for _ in 0..n {
            let Some(tok) = st.output_history.pop() else {
                break;
            };
            if let Some(cnt) = st.output_counts.get_mut(&tok) {
                if *cnt <= 1 {
                    st.output_counts.remove(&tok);
                } else {
                    *cnt -= 1;
                }
            }
        }
    }

    fn on_fork_sequence(&mut self, parent_seq_id: u64, child_seq_id: u64) {
        if let Some(parent) = self.states.get(&parent_seq_id).cloned() {
            self.states.insert(child_seq_id, parent);
        }
    }

    fn on_remove_sequence(&mut self, seq_id: u64) {
        self.states.remove(&seq_id);
    }
}

/// Sparse per-token additive logit bias processor (#190).
#[derive(Debug, Clone, Default)]
pub struct LogitBiasProcessor;

impl LogitsProcessor for LogitBiasProcessor {
    fn name(&self) -> &'static str {
        "LogitBiasProcessor"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        for (row, entry) in ctx.entries.iter().enumerate() {
            for (&tok, &bias) in &entry.params.logit_bias {
                if (tok as usize) < ctx.unpadded_vocab_size {
                    mods.masks[row].add_bias(tok, bias);
                }
            }
        }
        Ok(())
    }
}

/// Vocabulary whitelist processor restricting sampling to `allowed_token_ids` (#192).
#[derive(Debug, Clone, Default)]
pub struct AllowedTokenIdsProcessor;

impl LogitsProcessor for AllowedTokenIdsProcessor {
    fn name(&self) -> &'static str {
        "AllowedTokenIdsProcessor"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        for (row, entry) in ctx.entries.iter().enumerate() {
            if let Some(ref allowed) = entry.params.allowed_token_ids {
                mods.masks[row].restrict_to_allowed_ids(allowed);
            }
        }
        Ok(())
    }
}

// ============================================================================
// Pure-Rust u32 Aho-Corasick BadWordsMatcher (#191)
// ============================================================================

#[derive(Debug, Clone, Default)]
struct AcNode {
    next: BTreeMap<u32, usize>,
    fail: usize,
    is_terminal: bool,
}

/// Pure-Rust `u32` Aho-Corasick prefix state machine for `bad_words_ids` (#191).
#[derive(Debug, Clone)]
pub struct BadWordsMatcher {
    nodes: Vec<AcNode>,
    always_banned: Vec<u32>,
    ban_next_tokens: Vec<Vec<u32>>,
}

impl BadWordsMatcher {
    pub fn new(bad_words_ids: &[Vec<u32>]) -> Self {
        let mut nodes = vec![AcNode::default()];
        let mut always_banned = Vec::new();

        for seq in bad_words_ids {
            if seq.is_empty() {
                continue;
            }
            if seq.len() == 1 {
                always_banned.push(seq[0]);
                continue;
            }
            let mut cur = 0usize;
            for &tok in seq {
                if let Some(&nxt) = nodes[cur].next.get(&tok) {
                    cur = nxt;
                } else {
                    let nxt = nodes.len();
                    nodes.push(AcNode::default());
                    nodes[cur].next.insert(tok, nxt);
                    cur = nxt;
                }
            }
            nodes[cur].is_terminal = true;
        }

        always_banned.sort_unstable();
        always_banned.dedup();

        // Build failure links via BFS
        let mut q = VecDeque::new();
        let root_children: Vec<usize> = nodes[0].next.values().copied().collect();
        for child in root_children {
            nodes[child].fail = 0;
            q.push_back(child);
        }

        while let Some(u) = q.pop_front() {
            let transitions: Vec<(u32, usize)> =
                nodes[u].next.iter().map(|(&k, &v)| (k, v)).collect();
            for (tok, v) in transitions {
                let mut f = nodes[u].fail;
                while f != 0 && !nodes[f].next.contains_key(&tok) {
                    f = nodes[f].fail;
                }
                let fail_target = nodes[f].next.get(&tok).copied().unwrap_or(0);
                nodes[v].fail = fail_target;
                if nodes[fail_target].is_terminal {
                    nodes[v].is_terminal = true;
                }
                q.push_back(v);
            }
        }

        // Precompute per-state next tokens whose transition (directly or via failure link)
        // completes a banned sequence.
        let mut ban_next_tokens = vec![Vec::new(); nodes.len()];
        for state in 0..nodes.len() {
            let mut bans = Vec::new();
            let mut cur = state;
            loop {
                for (&tok, &nxt) in &nodes[cur].next {
                    if nodes[nxt].is_terminal {
                        bans.push(tok);
                    }
                }
                if cur == 0 {
                    break;
                }
                cur = nodes[cur].fail;
            }
            bans.sort_unstable();
            bans.dedup();
            ban_next_tokens[state] = bans;
        }

        Self {
            nodes,
            always_banned,
            ban_next_tokens,
        }
    }

    #[inline]
    pub fn next_state(&self, mut state: usize, tok: u32) -> usize {
        while state != 0 && !self.nodes[state].next.contains_key(&tok) {
            state = self.nodes[state].fail;
        }
        self.nodes[state].next.get(&tok).copied().unwrap_or(0)
    }

    pub fn always_banned(&self) -> &[u32] {
        &self.always_banned
    }

    pub fn ban_next_for_state(&self, state: usize) -> &[u32] {
        self.ban_next_tokens
            .get(state)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

/// Per-sequence rollback-capable state for `BadWordsMatcher` (#191).
#[derive(Debug, Clone)]
pub struct BadWordsState {
    matcher: Arc<BadWordsMatcher>,
    state_stack: Vec<usize>,
}

impl BadWordsState {
    pub fn new(matcher: Arc<BadWordsMatcher>) -> Self {
        Self {
            matcher,
            state_stack: vec![0],
        }
    }

    pub fn seed_prompt(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.commit_token(tok);
        }
    }

    #[inline]
    pub fn current_state(&self) -> usize {
        self.state_stack.last().copied().unwrap_or(0)
    }

    #[inline]
    pub fn commit_token(&mut self, tok: u32) {
        let cur = self.current_state();
        let nxt = self.matcher.next_state(cur, tok);
        self.state_stack.push(nxt);
    }

    #[inline]
    pub fn rollback(&mut self, n: usize) {
        let keep = self.state_stack.len().saturating_sub(n).max(1);
        self.state_stack.truncate(keep);
    }

    #[inline]
    pub fn banned_tokens(&self) -> (&[u32], &[u32]) {
        (
            self.matcher.always_banned(),
            self.matcher.ban_next_for_state(self.current_state()),
        )
    }
}

/// Tokenize string `bad_words` into both unspaced and leading-space variants (`--features native`).
#[cfg(feature = "native")]
pub fn tokenize_bad_words(tokenizer: &tokenizers::Tokenizer, words: &[String]) -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut seen: HashSet<Vec<u32>> = HashSet::new();
    for w in words {
        if w.is_empty() {
            continue;
        }
        for variant in [w.clone(), format!(" {}", w)] {
            if let Ok(enc) = tokenizer.encode(variant, false) {
                let ids: Vec<u32> = enc.get_ids().to_vec();
                if !ids.is_empty() && seen.insert(ids.clone()) {
                    out.push(ids);
                }
            }
        }
    }
    out
}

/// Multi-sequence `bad_words_ids` processor with O(1) commit/rollback/fork (#191).
#[derive(Debug, Clone, Default)]
pub struct BadWordsProcessor {
    states: HashMap<u64, BadWordsState>,
}

impl BadWordsProcessor {
    pub fn new() -> Self {
        Self {
            states: HashMap::new(),
        }
    }

    pub fn register_sequence(&mut self, seq_id: u64, bad_words_ids: &[Vec<u32>]) {
        if bad_words_ids.is_empty() {
            self.states.remove(&seq_id);
            return;
        }
        let matcher = Arc::new(BadWordsMatcher::new(bad_words_ids));
        self.states.insert(seq_id, BadWordsState::new(matcher));
    }

    pub fn register_sequence_with_matcher(
        &mut self,
        seq_id: u64,
        matcher: Arc<BadWordsMatcher>,
    ) {
        self.states.insert(seq_id, BadWordsState::new(matcher));
    }
}

impl LogitsProcessor for BadWordsProcessor {
    fn name(&self) -> &'static str {
        "BadWordsProcessor"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        for (row, entry) in ctx.entries.iter().enumerate() {
            if !self.states.contains_key(&entry.seq_id) && !entry.params.bad_words_ids.is_empty() {
                self.register_sequence(entry.seq_id, &entry.params.bad_words_ids);
            }
            if let Some(st) = self.states.get(&entry.seq_id) {
                let (always, next) = st.banned_tokens();
                for &tok in always {
                    mods.masks[row].ban_token(tok);
                }
                for &tok in next {
                    mods.masks[row].ban_token(tok);
                }
            }
        }
        Ok(())
    }

    fn on_tokens_committed(&mut self, seq_id: u64, tokens: &[u32]) {
        if let Some(st) = self.states.get_mut(&seq_id) {
            for &tok in tokens {
                st.commit_token(tok);
            }
        }
    }

    fn on_rollback(&mut self, seq_id: u64, n: usize) {
        if let Some(st) = self.states.get_mut(&seq_id) {
            st.rollback(n);
        }
    }

    fn on_fork_sequence(&mut self, parent_seq_id: u64, child_seq_id: u64) {
        if let Some(parent) = self.states.get(&parent_seq_id).cloned() {
            self.states.insert(child_seq_id, parent);
        }
    }

    fn on_remove_sequence(&mut self, seq_id: u64) {
        self.states.remove(&seq_id);
    }
}

/// Bans EOS and stop token IDs while `generated_len < params.min_tokens` (#200).
#[derive(Debug, Clone, Default)]
pub struct MinTokensProcessor {
    pub default_eos_ids: Vec<u32>,
    per_seq: HashMap<u64, (Vec<u32>, bool)>,
}

impl MinTokensProcessor {
    pub fn new(default_eos_ids: Vec<u32>) -> Self {
        Self {
            default_eos_ids,
            per_seq: HashMap::new(),
        }
    }

    pub fn register_sequence(&mut self, seq_id: u64, stop_token_ids: Vec<u32>, ignore_eos: bool) {
        self.per_seq.insert(seq_id, (stop_token_ids, ignore_eos));
    }
}

impl LogitsProcessor for MinTokensProcessor {
    fn name(&self) -> &'static str {
        "MinTokensProcessor"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        for (row, entry) in ctx.entries.iter().enumerate() {
            if entry.generated_len < entry.params.min_tokens {
                let (stop_ids, ignore_eos) = self
                    .per_seq
                    .get(&entry.seq_id)
                    .map(|(s, ig)| (s.as_slice(), *ig))
                    .unwrap_or((&[], false));
                for &tok in stop_ids {
                    mods.masks[row].ban_token(tok);
                }
                if !ignore_eos {
                    for &tok in &self.default_eos_ids {
                        mods.masks[row].ban_token(tok);
                    }
                }
            }
        }
        Ok(())
    }

    fn on_fork_sequence(&mut self, parent_seq_id: u64, child_seq_id: u64) {
        if let Some(v) = self.per_seq.get(&parent_seq_id).cloned() {
            self.per_seq.insert(child_seq_id, v);
        }
    }

    fn on_remove_sequence(&mut self, seq_id: u64) {
        self.per_seq.remove(&seq_id);
    }
}

/// Enforces `max_thinking_tokens` by banning thinking entry tokens and optionally forcing end-of-thinking (#202).
#[derive(Debug, Clone, Default)]
pub struct MaxThinkingTokensProcessor {
    pub thinking_token_ids: Vec<u32>,
    pub thinking_end_token_id: Option<u32>,
}

impl MaxThinkingTokensProcessor {
    pub fn new(thinking_token_ids: Vec<u32>, thinking_end_token_id: Option<u32>) -> Self {
        Self {
            thinking_token_ids,
            thinking_end_token_id,
        }
    }
}

impl LogitsProcessor for MaxThinkingTokensProcessor {
    fn name(&self) -> &'static str {
        "MaxThinkingTokensProcessor"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        for (row, entry) in ctx.entries.iter().enumerate() {
            if let Some(limit) = entry.params.max_thinking_tokens {
                if entry.in_thinking && entry.thinking_len >= limit {
                    for &tok in &self.thinking_token_ids {
                        mods.masks[row].ban_token(tok);
                    }
                    if let Some(end_tok) = self.thinking_end_token_id {
                        mods.forced_tokens[row] = Some(end_tok);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Bridges per-sequence `GuidedSession` (`llguidance`) into `LogitsProcessorPipeline` (#23, #25, #31-#34).
#[derive(Clone, Default)]
pub struct GuidedBitmaskProcessor {
    sessions: HashMap<u64, GuidedSession>,
    scratch_mask: Vec<u32>,
}

impl GuidedBitmaskProcessor {
    pub fn new() -> Self {
        Self {
            sessions: HashMap::new(),
            scratch_mask: Vec::new(),
        }
    }

    pub fn register_sequence(&mut self, seq_id: u64, session: GuidedSession) {
        self.sessions.insert(seq_id, session);
    }

    pub fn get(&self, seq_id: u64) -> Option<&GuidedSession> {
        self.sessions.get(&seq_id)
    }

    pub fn get_mut(&mut self, seq_id: u64) -> Option<&mut GuidedSession> {
        self.sessions.get_mut(&seq_id)
    }
}

impl LogitsProcessor for GuidedBitmaskProcessor {
    fn name(&self) -> &'static str {
        "GuidedBitmaskProcessor"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        let ctx_words = ctx.unpadded_vocab_size.div_ceil(32);
        for (row, entry) in ctx.entries.iter().enumerate() {
            if let Some(sess) = self.sessions.get_mut(&entry.seq_id) {
                let sess_words = sess.vocab_size().div_ceil(32).max(ctx_words);
                if self.scratch_mask.len() < sess_words {
                    self.scratch_mask.resize(sess_words, 0);
                }
                let constrained =
                    sess.compute_mask_u32(&mut self.scratch_mask[..sess_words])?;
                if constrained {
                    mods.masks[row].intersect_bitmask(&self.scratch_mask[..ctx_words]);
                }
            }
        }
        Ok(())
    }

    fn on_tokens_committed(&mut self, seq_id: u64, tokens: &[u32]) {
        if let Some(sess) = self.sessions.get_mut(&seq_id) {
            for &tok in tokens {
                if let Err(e) = sess.commit_token(tok) {
                    tracing::warn!(seq_id, tok, error = %e, "GuidedSession::commit_token failed");
                    break;
                }
            }
        }
    }

    fn on_rollback(&mut self, seq_id: u64, n: usize) {
        if let Some(sess) = self.sessions.get_mut(&seq_id) {
            if let Err(e) = sess.rollback(n) {
                tracing::warn!(seq_id, n, error = %e, "GuidedSession::rollback failed");
            }
        }
    }

    fn on_fork_sequence(&mut self, parent_seq_id: u64, child_seq_id: u64) {
        if let Some(parent) = self.sessions.get(&parent_seq_id).cloned() {
            self.sessions.insert(child_seq_id, parent);
        }
    }

    fn on_remove_sequence(&mut self, seq_id: u64) {
        self.sessions.remove(&seq_id);
    }
}

/// Propagates per-row LoopCD-Logits contrast activation flag into `BatchLogitMods` (#193/#194).
#[derive(Debug, Clone, Default)]
pub struct LoopCdProcessor;

impl LogitsProcessor for LoopCdProcessor {
    fn name(&self) -> &'static str {
        "LoopCdProcessor"
    }

    fn clone_box(&self) -> Box<dyn LogitsProcessor> {
        Box::new(self.clone())
    }

    fn apply_batch(
        &mut self,
        ctx: &LogitsBatchContext<'_>,
        mods: &mut BatchLogitMods<'_>,
    ) -> Result<(), EngineError> {
        for (row, entry) in ctx.entries.iter().enumerate() {
            mods.loopcd_active[row] = entry.apply_loopcd;
        }
        Ok(())
    }
}

// ============================================================================
// Exact CPU Reference Samplers (#177, #180-#183, #187, #189)
// ============================================================================

#[derive(Clone, Copy)]
struct SampleCand {
    idx: usize,
    v: f32,
    u: f64,
    w: f64,
    d: f64,
}

/// Exact full-vocab CPU reference sampler matching GPU `spark_plug_sample_batch_bf16` semantics.
///
/// Clamps `[params.unpadded_vocab_size..logits.len())` to `-inf`, supports greedy (`T <= 1e-5`
/// or `top_k == 1`), `top_k` (arbitrary `k`, no `K=64` truncation), `min_p`, `top_a`,
/// `epsilon_cutoff`, `eta_cutoff`, `typical_p`, `top_p`, and batch-invariant SplitMix64 sampling.
pub fn sample_f32_cpu(
    logits: &mut [f32],
    params: &ExtendedSamplingParams,
    step_pos: usize,
) -> Result<u32, EngineError> {
    if params.unpadded_vocab_size == 0 || logits.len() < params.unpadded_vocab_size {
        return Err(EngineError::invalid_request(format!(
            "logits len {} < unpadded_vocab_size {}",
            logits.len(),
            params.unpadded_vocab_size
        )));
    }
    params.validate()?;

    let active_vocab = params.unpadded_vocab_size;
    for slot in logits.iter_mut().skip(active_vocab) {
        *slot = f32::NEG_INFINITY;
    }

    let mut best_idx: Option<usize> = None;
    let mut z_max = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().take(active_vocab).enumerate() {
        if v.is_finite() && v > MASK_LOGIT_THRESHOLD {
            if best_idx.is_none() || v > z_max {
                z_max = v;
                best_idx = Some(i);
            }
        }
    }
    let Some(best_idx) = best_idx else {
        return Ok(0);
    };

    if params.temperature <= 1e-5 || params.top_k == 1 {
        return Ok(best_idx as u32);
    }

    let t = params.temperature as f64;
    let mut cands: Vec<SampleCand> = Vec::with_capacity(active_vocab.min(4096));
    for (i, &v) in logits.iter().take(active_vocab).enumerate() {
        if v.is_finite() && v > MASK_LOGIT_THRESHOLD {
            cands.push(SampleCand {
                idx: i,
                v,
                u: 0.0,
                w: 0.0,
                d: 0.0,
            });
        }
    }

    // 1. Exact top_k (arbitrary k, deterministic lowest-ID tie-break)
    if params.top_k > 1 && (params.top_k as usize) < cands.len() {
        cands.sort_by(|a, b| b.v.total_cmp(&a.v).then_with(|| a.idx.cmp(&b.idx)));
        cands.truncate(params.top_k as usize);
    }

    // 2. Exact min_p (always keeping best_idx)
    if params.min_p > 0.0 {
        let min_p_clamped = (params.min_p as f64).clamp(1e-30, 1.0);
        let min_p_logit = (z_max as f64) + t * min_p_clamped.ln();
        cands.retain(|c| (c.v as f64) >= min_p_logit || c.idx == best_idx);
    }

    // 3. Compute u_i, w_i, Z, S1, entropy H, and scalar p_floor (top_a / epsilon / eta)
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

    // 4. Exact typical_p (tie-break by token ID ascending to match GPU radix/tile tie-scan)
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

    // 5. Exact full-vocab top_p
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

    // 6. Deterministic token-ID order CDF draw matching GPU tile scan
    cands.sort_by_key(|c| c.idx);
    let sum_w: f64 = cands.iter().map(|c| c.w).sum();
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return Ok(best_idx as u32);
    }

    let mixed_seed = mix_step_seed(params.seed, step_pos as u64);
    let u01 = rng_uniform_f64(mixed_seed);
    let target = u01 * sum_w;
    let mut acc = 0.0f64;
    for c in &cands {
        acc += c.w;
        if acc > target && c.w > 0.0 {
            return Ok(c.idx as u32);
        }
    }
    Ok(cands
        .iter()
        .rev()
        .find(|c| c.w > 0.0)
        .map(|c| c.idx as u32)
        .unwrap_or(best_idx as u32))
}

/// Batch CPU reference sampler (`#187`, `#189`) deriving each row's RNG strictly from `(seed, step_pos)`.
pub fn sample_batch_f32_cpu(
    logits_rows: &mut [Vec<f32>],
    params: &[&ExtendedSamplingParams],
    step_positions: &[usize],
) -> Result<Vec<u32>, EngineError> {
    let n = logits_rows.len();
    if params.len() != n || step_positions.len() != n {
        return Err(EngineError::invalid_request(
            "sample_batch_f32_cpu slice lengths must match",
        ));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(sample_f32_cpu(
            &mut logits_rows[i],
            params[i],
            step_positions[i],
        )?);
    }
    Ok(out)
}

// ============================================================================
// Exact FP32 Logprobs, Top-Logprobs & Prompt Logprobs (#188)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct TopLogprobEntry {
    pub token_id: u32,
    pub logprob: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprobResult {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprobEntry>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct LogprobsResult {
    pub completion_logprobs: Vec<TokenLogprobResult>,
    pub prompt_logprobs: Option<Vec<Option<TokenLogprobResult>>>,
}

/// Exact FP32 `log_softmax` + top-K matching `runner::beam_log_softmax_topk_ref` and
/// GPU `spark_plug_log_softmax_topk_bf16` (`#188`).
pub fn compute_logprobs_f32(
    logits: &[f32],
    chosen_tok: u32,
    top_k: usize,
) -> TokenLogprobResult {
    if logits.is_empty() {
        return TokenLogprobResult {
            token_id: chosen_tok,
            logprob: f32::NEG_INFINITY,
            top_logprobs: Vec::new(),
        };
    }

    let mut row_max = f32::NEG_INFINITY;
    let mut has_finite = false;
    for &v in logits {
        if v.is_finite() && v > MASK_LOGIT_THRESHOLD {
            if !has_finite || v > row_max {
                row_max = v;
                has_finite = true;
            }
        }
    }

    let log_z = if has_finite {
        let mut sum_exp = 0.0f64;
        for &v in logits {
            if v.is_finite() && v > MASK_LOGIT_THRESHOLD {
                sum_exp += ((v as f64) - (row_max as f64)).exp();
            }
        }
        (row_max as f64) + sum_exp.max(1e-30).ln()
    } else {
        f64::NEG_INFINITY
    };

    let to_lp = |v: f32| -> f32 {
        if !v.is_finite() || v <= MASK_LOGIT_THRESHOLD || !log_z.is_finite() {
            f32::NEG_INFINITY
        } else {
            ((v as f64) - log_z) as f32
        }
    };

    let chosen_lp = logits
        .get(chosen_tok as usize)
        .copied()
        .map(to_lp)
        .unwrap_or(f32::NEG_INFINITY);

    let eff_k = top_k.min(logits.len());
    let top_logprobs = if eff_k == 0 {
        Vec::new()
    } else {
        let mut ranked: Vec<TopLogprobEntry> = logits
            .iter()
            .enumerate()
            .map(|(id, &v)| TopLogprobEntry {
                token_id: id as u32,
                logprob: to_lp(v),
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.logprob
                .total_cmp(&a.logprob)
                .then_with(|| a.token_id.cmp(&b.token_id))
        });
        ranked.truncate(eff_k);
        ranked
    };

    TokenLogprobResult {
        token_id: chosen_tok,
        logprob: chosen_lp,
        top_logprobs,
    }
}

/// Compute `prompt_logprobs` matching OpenAI/vLLM semantics:
/// position `0` is `None` (no prior context), positions `1..prompt_len` use
/// `prompt_logits_rows[i - 1]` to score `prompt_tokens[i]`.
pub fn compute_prompt_logprobs_f32(
    prompt_logits_rows: &[&[f32]],
    prompt_tokens: &[u32],
    top_k: usize,
) -> Result<Vec<Option<TokenLogprobResult>>, EngineError> {
    if prompt_tokens.is_empty() {
        return Ok(Vec::new());
    }
    let needed_rows = prompt_tokens.len() - 1;
    if prompt_logits_rows.len() < needed_rows {
        return Err(EngineError::invalid_request(format!(
            "prompt_logits_rows len {} < needed {} for prompt_tokens len {}",
            prompt_logits_rows.len(),
            needed_rows,
            prompt_tokens.len()
        )));
    }
    let mut out = Vec::with_capacity(prompt_tokens.len());
    out.push(None);
    for i in 1..prompt_tokens.len() {
        out.push(Some(compute_logprobs_f32(
            prompt_logits_rows[i - 1],
            prompt_tokens[i],
            top_k,
        )));
    }
    Ok(out)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling_engine::guided::{
        build_mock_tok_env, create_parser_factory, GuidedDecodingConfig, GuidedSpecialTokens,
    };
    use crate::inkling_engine::runner::beam_log_softmax_topk_ref;

    fn base_params(vocab: usize) -> ExtendedSamplingParams {
        ExtendedSamplingParams {
            unpadded_vocab_size: vocab,
            vocab_stride: vocab,
            ..Default::default()
        }
    }

    #[test]
    fn test_batch_invariant_rng_and_batch_parity() {
        // #187: Seed depends strictly on (req_seed, step_pos), never batch slot b
        let s0 = mix_step_seed(777, 0);
        let s1 = mix_step_seed(777, 1);
        let s2 = mix_step_seed(778, 0);
        assert_ne!(s0, s1);
        assert_ne!(s0, s2);
        let u = rng_uniform_f64(s0);
        assert!((0.0..1.0).contains(&u));

        // Verify exact B=1 vs B=8 heterogeneous batch parity
        let vocab = 256usize;
        let mut p_target = base_params(vocab);
        p_target.temperature = 0.7;
        p_target.top_p = 0.95;
        p_target.top_k = 100;
        p_target.seed = 777;

        let target_logits: Vec<f32> = (0..vocab)
            .map(|i| ((i as f32 * 0.13).sin()) * 2.5)
            .collect();

        let mut solo_seq = Vec::new();
        for step in 0..8 {
            let mut row = target_logits.clone();
            // Slightly vary logits per step deterministically
            row[step % vocab] += 0.3;
            solo_seq.push(sample_f32_cpu(&mut row, &p_target, step).unwrap());
        }

        // Now run inside a heterogeneous B=8 batch with target at row 3
        let mut p_greedy = base_params(vocab);
        p_greedy.temperature = 0.0;
        let mut p_pen = base_params(vocab);
        p_pen.temperature = 0.9;
        p_pen.seed = 999;
        let mut p_minp = base_params(vocab);
        p_minp.temperature = 0.8;
        p_minp.min_p = 0.1;
        p_minp.seed = 123;

        let mut batch_seq = Vec::new();
        for step in 0..8 {
            let mut rows: Vec<Vec<f32>> = (0..8)
                .map(|b| {
                    if b == 3 {
                        let mut r = target_logits.clone();
                        r[step % vocab] += 0.3;
                        r
                    } else {
                        (0..vocab).map(|i| ((i + b * 7) as f32 * 0.1).cos()).collect()
                    }
                })
                .collect();
            let params_refs: Vec<&ExtendedSamplingParams> = vec![
                &p_greedy, &p_pen, &p_minp, &p_target, &p_greedy, &p_pen, &p_minp, &p_greedy,
            ];
            let steps = vec![0, 1, 2, step, 4, 5, 6, 7];
            let sampled = sample_batch_f32_cpu(&mut rows, &params_refs, &steps).unwrap();
            batch_seq.push(sampled[3]);
        }
        assert_eq!(solo_seq, batch_seq);
    }

    #[test]
    fn test_exact_full_vocab_top_k_gt_64_and_top_p() {
        // #177, #180, #181: 1000-token distribution where indices 65..200 can be sampled
        // when top_k=200 (would be dropped by K=64 truncation).
        let vocab = 1000usize;
        let mut p = base_params(vocab);
        p.temperature = 1.0;
        p.top_k = 200;

        let base_logits: Vec<f32> = (0..vocab)
            .map(|i| if i < 200 { 5.0 - (i as f32) * 0.0005 } else { -20.0 })
            .collect();

        let mut saw_above_64 = false;
        for seed in 1..200u64 {
            p.seed = seed;
            let mut row = base_logits.clone();
            let tok = sample_f32_cpu(&mut row, &p, 0).unwrap();
            assert!((tok as usize) < 200, "top_k=200 must never pick index >= 200");
            if (tok as usize) >= 64 {
                saw_above_64 = true;
            }
        }
        assert!(
            saw_above_64,
            "top_k=200 must be able to sample tokens ranked >= 64"
        );

        // Flat 500-token distribution with top_p=0.98
        let vocab2 = 500usize;
        let mut p2 = base_params(vocab2);
        p2.temperature = 1.0;
        p2.top_p = 0.98;
        let mut saw_p_above_64 = false;
        for seed in 1..200u64 {
            p2.seed = seed;
            let mut row = vec![1.0f32; vocab2];
            let tok = sample_f32_cpu(&mut row, &p2, 0).unwrap();
            if (tok as usize) >= 64 {
                saw_p_above_64 = true;
                break;
            }
        }
        assert!(
            saw_p_above_64,
            "top_p=0.98 over flat 500 tokens must include tokens >= 64"
        );
    }

    #[test]
    fn test_min_p_typical_p_top_a_epsilon_eta_and_boundaries() {
        // #182, #183
        let vocab = 32usize;

        // min_p = 0.5 filters out tokens with exp(z - z_max) < 0.5
        let mut p = base_params(vocab);
        p.temperature = 1.0;
        p.min_p = 0.5;
        let mut base = vec![-10.0f32; vocab];
        base[0] = 4.0;
        base[1] = 3.8; // exp(-0.2) = 0.818 >= 0.5 (kept)
        base[2] = 2.0; // exp(-2.0) = 0.135 < 0.5 (filtered)
        for seed in 0..50u64 {
            p.seed = seed;
            let mut row = base.clone();
            let tok = sample_f32_cpu(&mut row, &p, 0).unwrap();
            assert!(tok == 0 || tok == 1, "min_p failed: sampled {}", tok);
        }

        // extreme epsilon_cutoff=0.99 always preserves argmax (min_tokens_to_keep=1)
        let mut p_eps = base_params(vocab);
        p_eps.temperature = 1.0;
        p_eps.epsilon_cutoff = 0.99;
        let mut flat = vec![0.0f32; vocab];
        flat[7] = 0.5;
        assert_eq!(sample_f32_cpu(&mut flat, &p_eps, 0).unwrap(), 7);

        // top_a=0.5 filters low-prob tail while preserving argmax
        let mut p_topa = base_params(vocab);
        p_topa.temperature = 1.0;
        p_topa.top_a = 0.5;
        for seed in 0..30u64 {
            p_topa.seed = seed;
            let mut row = base.clone();
            let tok = sample_f32_cpu(&mut row, &p_topa, 0).unwrap();
            assert!(tok == 0 || tok == 1);
        }

        // eta_cutoff=0.2
        let mut p_eta = base_params(vocab);
        p_eta.temperature = 1.0;
        p_eta.eta_cutoff = 0.2;
        for seed in 0..30u64 {
            p_eta.seed = seed;
            let mut row = base.clone();
            let tok = sample_f32_cpu(&mut row, &p_eta, 0).unwrap();
            assert!(tok == 0 || tok == 1);
        }

        // typical_p=0.3 keeps tokens closest to entropy, and boundary typical_p=1.0 / eps=0 / eta=0 succeed
        let mut p_typ = base_params(vocab);
        p_typ.temperature = 1.0;
        p_typ.typical_p = 1.0;
        p_typ.epsilon_cutoff = 0.0;
        p_typ.eta_cutoff = 0.0;
        let mut row = base.clone();
        let _ = sample_f32_cpu(&mut row, &p_typ, 0).unwrap();

        p_typ.typical_p = 0.5;
        let mut skewed = vec![-20.0f32; vocab];
        skewed[3] = 5.0;
        skewed[4] = 4.9;
        let tok_typ = sample_f32_cpu(&mut skewed, &p_typ, 0).unwrap();
        assert!(tok_typ == 3 || tok_typ == 4);
    }

    #[test]
    fn test_penalties_prompt_output_rollback_and_fork() {
        // #184, #185, #186
        let mut tracker = PenaltyTracker::new();
        tracker.register_sequence(1, &[2, 3]);
        tracker.on_tokens_committed(1, &[4, 4, 5]);
        assert_eq!(tracker.output_count(1, 2), 0);
        assert_eq!(tracker.output_count(1, 4), 2);
        assert_eq!(tracker.output_count(1, 5), 1);

        // Fork to seq 2 (CoW)
        tracker.on_fork_sequence(1, 2);
        assert_eq!(tracker.output_count(2, 4), 2);

        // Rollback 2 tokens on seq 1 -> removes [5, 4], leaving [4] (count=1)
        tracker.on_rollback(1, 2);
        assert_eq!(tracker.output_count(1, 4), 1);
        assert_eq!(tracker.output_count(1, 5), 0);
        // Seq 2 unaffected
        assert_eq!(tracker.output_count(2, 4), 2);
        assert_eq!(tracker.output_count(2, 5), 1);

        // Test exact math:
        // tok 2: prompt-only -> repetition_penalty only (pos / rep, neg * rep)
        // tok 4: output count=1 -> repetition_penalty, then -(pres + freq * 1)
        // tok 6: unseen -> untouched
        let csr = tracker.export_csr_row(1, true, true);
        assert_eq!(csr, vec![(2, 0), (3, 0), (4, 1)]);

        let mut logits = vec![1.0f32, 1.0, 2.0, -2.0, 3.0, 1.0, 5.0];
        PenaltyTracker::apply_penalties_f32(&mut logits, &csr, 0.5, 0.25, 2.0);
        assert!((logits[2] - 1.0).abs() < 1e-6); // 2.0 / 2.0
        assert!((logits[3] - (-4.0)).abs() < 1e-6); // -2.0 * 2.0
        assert!((logits[4] - (1.5 - 0.75)).abs() < 1e-6); // 3.0/2.0 - (0.5 + 0.25)
        assert!((logits[6] - 5.0).abs() < 1e-6); // unseen
    }

    #[test]
    fn test_bad_words_aho_corasick_overlapping_and_rollback() {
        // #191: "New York" bans York after New, allows Jersey; overlapping [[1,2,3], [2,3]] and len-1 [9]
        let new_id = 10u32;
        let york_id = 11u32;
        let jersey_id = 12u32;
        let matcher = Arc::new(BadWordsMatcher::new(&[
            vec![new_id, york_id],
            vec![1, 2, 3],
            vec![2, 3],
            vec![9],
        ]));
        let mut st = BadWordsState::new(matcher);

        let (always, next) = st.banned_tokens();
        assert_eq!(always, &[9]);
        assert!(next.is_empty()); // "New" is allowed at step 0

        st.commit_token(new_id);
        let (_, next) = st.banned_tokens();
        assert_eq!(next, &[york_id]);
        assert!(!next.contains(&jersey_id));

        // Rollback 1 unbans York
        st.rollback(1);
        let (_, next) = st.banned_tokens();
        assert!(next.is_empty());

        // Overlapping patterns: commit 1 then 2 -> 3 must be banned via failure link to [2, 3]
        st.commit_token(1);
        assert!(st.banned_tokens().1.is_empty());
        st.commit_token(2);
        assert_eq!(st.banned_tokens().1, &[3]);
        st.rollback(1);
        assert!(st.banned_tokens().1.is_empty());
    }

    #[test]
    fn test_logit_mask_buffer_special_guard_allowed_ids_and_bias() {
        // #190, #192, #195
        let unpadded = 10usize;
        let stride = 16usize;
        let mut p = ExtendedSamplingParams {
            unpadded_vocab_size: unpadded,
            vocab_stride: stride,
            allowed_token_ids: Some(vec![2, 5]),
            ..Default::default()
        };
        p.logit_bias.insert(2, 100.0);
        p.logit_bias.insert(7, 500.0); // disallowed by allowed_token_ids!

        let mut pipe = LogitsProcessorPipeline::new();
        pipe.register(Box::new(SpecialTokenGuard::new(unpadded, stride, vec![5])));
        pipe.register(Box::new(LogitBiasProcessor));
        pipe.register(Box::new(AllowedTokenIdsProcessor));

        let entry = LogitsBatchEntry {
            seq_id: 1,
            step_pos: 0,
            generated_len: 0,
            thinking_len: 0,
            in_thinking: false,
            apply_loopcd: false,
            params: &p,
        };
        let ctx = LogitsBatchContext {
            entries: &[entry],
            unpadded_vocab_size: unpadded,
            protect_special_from_id: 8,
        };

        let mut rows = vec![vec![1.0f32; stride]];
        rows[0][12] = 1e4; // padded token has huge raw logit; must be clamped!
        let _forced = pipe.apply_batch_f32(&ctx, &mut rows).unwrap();

        assert_eq!(rows[0][12], f32::NEG_INFINITY);
        assert_eq!(rows[0][5], f32::NEG_INFINITY); // protected special
        assert_eq!(rows[0][7], f32::NEG_INFINITY); // bias cannot revive disallowed token
        assert!((rows[0][2] - 101.0).abs() < 1e-6);

        let tok = sample_f32_cpu(&mut rows[0], &p, 0).unwrap();
        assert_eq!(tok, 2);
    }

    #[test]
    fn test_guided_bitmask_processor_and_full_pipeline() {
        // #193 + #33 + #200 + #191 + #184-#186
        let mut words: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        let eos_id = words.len() as u32;
        words.push(b"\xFF<|end|>".to_vec());
        let vocab = words.len();
        let tok_env = build_mock_tok_env(words, &[eos_id]);
        let factory = create_parser_factory(&tok_env).unwrap();

        let cfg = GuidedDecodingConfig::Choice(vec!["ab".to_string(), "ac".to_string()]);
        let specials = GuidedSpecialTokens::from_eos_slice(&[eos_id]);
        let session = GuidedSession::new(&factory, &cfg, vocab, true, specials).unwrap();

        let mut guided_proc = GuidedBitmaskProcessor::new();
        guided_proc.register_sequence(10, session);

        let mut bad_words_proc = BadWordsProcessor::new();
        bad_words_proc.register_sequence(10, &[vec![b'a' as u32, b'b' as u32]]);

        let mut min_toks_proc = MinTokensProcessor::new(vec![eos_id]);
        min_toks_proc.register_sequence(10, vec![], false);

        let mut pipe = LogitsProcessorPipeline::new();
        pipe.register(Box::new(PenaltyTracker::new()));
        pipe.register(Box::new(LogitBiasProcessor));
        pipe.register(Box::new(min_toks_proc));
        pipe.register(Box::new(bad_words_proc));
        pipe.register(Box::new(guided_proc));

        let mut p = base_params(vocab);
        p.min_tokens = 2;
        p.temperature = 0.0;

        // Step 0: only 'a' is valid under Choice(["ab", "ac"])
        let entry0 = LogitsBatchEntry {
            seq_id: 10,
            step_pos: 0,
            generated_len: 0,
            thinking_len: 0,
            in_thinking: false,
            apply_loopcd: false,
            params: &p,
        };
        let ctx0 = LogitsBatchContext {
            entries: &[entry0],
            unpadded_vocab_size: vocab,
            protect_special_from_id: eos_id,
        };
        let mut rows0 = vec![vec![0.0f32; vocab]];
        rows0[0][b'z' as usize] = 10.0;
        let _ = pipe.apply_batch_f32(&ctx0, &mut rows0).unwrap();
        let tok0 = sample_f32_cpu(&mut rows0[0], &p, 0).unwrap();
        assert_eq!(tok0, b'a' as u32);
        pipe.on_tokens_committed(10, &[tok0]);

        // Step 1: 'b' is banned by BadWordsProcessor, so only 'c' survives!
        let entry1 = LogitsBatchEntry {
            seq_id: 10,
            step_pos: 1,
            generated_len: 1,
            thinking_len: 0,
            in_thinking: false,
            apply_loopcd: false,
            params: &p,
        };
        let ctx1 = LogitsBatchContext {
            entries: &[entry1],
            unpadded_vocab_size: vocab,
            protect_special_from_id: eos_id,
        };
        let mut rows1 = vec![vec![0.0f32; vocab]];
        rows1[0][b'b' as usize] = 10.0; // higher raw logit on banned 'b'
        rows1[0][b'c' as usize] = 1.0;
        let _ = pipe.apply_batch_f32(&ctx1, &mut rows1).unwrap();
        let tok1 = sample_f32_cpu(&mut rows1[0], &p, 1).unwrap();
        assert_eq!(tok1, b'c' as u32);

        // Verify rollback restores GuidedSession + BadWordsState cleanly
        pipe.on_rollback(10, 1);
        let mut rows_after_rb = vec![vec![0.0f32; vocab]];
        let _ = pipe.apply_batch_f32(&ctx0, &mut rows_after_rb).unwrap();
        assert_eq!(sample_f32_cpu(&mut rows_after_rb[0], &p, 0).unwrap(), b'a' as u32);
    }

    #[test]
    fn test_compute_logprobs_and_prompt_logprobs_parity() {
        // #188: parity with runner::beam_log_softmax_topk_ref + top_k=0/5/20 + prompt_logprobs
        let logits: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 4.0).collect();
        for top_k in [0usize, 5, 20] {
            let res = compute_logprobs_f32(&logits, 60, top_k);
            let (ref_lp, ref_top) = beam_log_softmax_topk_ref(&logits, Some(60), top_k);
            assert!((res.logprob as f64 - ref_lp).abs() < 1e-6);
            assert_eq!(res.top_logprobs.len(), ref_top.len());
            for (got, (exp_id, exp_lp)) in res.top_logprobs.iter().zip(ref_top.iter()) {
                assert_eq!(got.token_id, *exp_id);
                assert!((got.logprob as f64 - *exp_lp).abs() < 1e-6);
            }
            for w in res.top_logprobs.windows(2) {
                assert!(w[0].logprob >= w[1].logprob);
            }
        }

        // Masked -inf token must return -inf without NaN
        let masked_logits = vec![1.0f32, f32::NEG_INFINITY, 2.0];
        let mres = compute_logprobs_f32(&masked_logits, 1, 3);
        assert_eq!(mres.logprob, f32::NEG_INFINITY);
        assert!(mres.top_logprobs[0].logprob.is_finite());

        // Prompt logprobs: index 0 = None, indices 1..L = Some(...)
        let r0 = vec![0.0f32, 3.0, 1.0];
        let r1 = vec![2.0f32, 0.0, 5.0];
        let plp = compute_prompt_logprobs_f32(&[&r0, &r1], &[0, 1, 2], 2).unwrap();
        assert_eq!(plp.len(), 3);
        assert!(plp[0].is_none());
        let p1 = plp[1].as_ref().unwrap();
        assert_eq!(p1.token_id, 1);
        assert_eq!(p1.top_logprobs[0].token_id, 1);
        let p2 = plp[2].as_ref().unwrap();
        assert_eq!(p2.token_id, 2);
        assert_eq!(p2.top_logprobs[0].token_id, 2);
    }

    #[test]
    fn test_bf16_roundtrip_and_sampling_params_validation() {
        let neg_inf_val = bf16_to_f32(BF16_NEG_INF);
        assert!(neg_inf_val.is_infinite() && neg_inf_val.is_sign_negative());
        assert!(bf16_to_f32(BF16_MASK_NEG_INF) < -1e30);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), BF16_NEG_INF);

        let mut p = base_params(100);
        assert!(p.validate().is_ok());

        p.presence_penalty = 2.5;
        assert!(p.validate().is_err());
        p.presence_penalty = 0.0;

        p.allowed_token_ids = Some(vec![]);
        assert!(p.validate().is_err());
        p.allowed_token_ids = Some(vec![100]);
        assert!(p.validate().is_err());
        p.allowed_token_ids = Some(vec![99]);
        assert!(p.validate().is_ok());

        p.logit_bias.insert(100, 1.0);
        assert!(p.validate().is_err());
        p.logit_bias.clear();
        p.logit_bias.insert(5, f32::NAN);
        assert!(p.validate().is_err());
        p.logit_bias.clear();

        p.top_k = -2;
        assert!(p.validate().is_err());
        p.top_k = -1;
        assert!(p.validate().is_ok());
        p.top_k = 0;
        assert!(p.validate().is_ok());
    }

    #[test]
    fn test_typical_p_tie_break_matches_gpu_token_id_order() {
        // Equal-distance tie in f32: db[0..4] == 0x3f0c9f54, target_W = 0.4,
        // token-ID ascending order keeps {0, 1} rather than sorting v descending ({1}).
        let mut p = base_params(4);
        p.temperature = 1.0 / 3.0_f32.ln();
        p.typical_p = 0.2;

        let mut sampled = Vec::new();
        for seed in 0..12u64 {
            p.seed = seed;
            let mut row = vec![-1.0f32, 0.0, -1.0, -1.0];
            sampled.push(sample_f32_cpu(&mut row, &p, 0).unwrap());
        }
        assert!(
            sampled.contains(&0) && sampled.contains(&1),
            "expected both 0 and 1 in typical_p tie survivors, got {:?}",
            sampled
        );
        assert!(
            !sampled.contains(&2) && !sampled.contains(&3),
            "tokens 2 and 3 must be pruned after cumsum >= target_W, got {:?}",
            sampled
        );
        // Exact seed-by-seed match with GPU tie-break policy using mix_step_seed(seed, 0):
        // survivor weights are w[0] = 1/3, w[1] = 1 -> P(0) = 0.25, P(1) = 0.75.
        assert_eq!(sampled, vec![1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1]);
    }

    #[test]
    fn test_extreme_dynamic_range_s1_no_nan() {
        // Guard against (-INF) * 0.0 = NaN in S1/s1_sum when dynamic range overflows f32/exp
        let mut p = base_params(4);
        p.temperature = 0.01;
        p.typical_p = 0.2;
        p.eta_cutoff = 0.01;

        for seed in 0..16u64 {
            p.seed = seed;
            let mut row = vec![-1e28f32, 1e38, 1e38 - 1e31, 1e38 - 1e31];
            let tok = sample_f32_cpu(&mut row, &p, 0).unwrap();
            assert!(
                tok == 1 || tok == 2 || tok == 3,
                "extreme outlier token 0 must never be sampled (got {})",
                tok
            );
        }
    }

    #[test]
    fn test_max_thinking_tokens_does_not_override_disallowed_mask() {
        // Hard vocabulary/grammar masks (AllowedTokenIdsProcessor / GuidedBitmaskProcessor)
        // must never be overridden by MaxThinkingTokensProcessor forced_tokens.
        let vocab = 160usize;
        let mut p = base_params(vocab);
        p.allowed_token_ids = Some(vec![b'x' as u32]);
        p.max_thinking_tokens = Some(5);
        p.temperature = 0.0;

        let mut pipe = LogitsProcessorPipeline::new();
        pipe.register(Box::new(AllowedTokenIdsProcessor));
        pipe.register(Box::new(MaxThinkingTokensProcessor::new(
            vec![],
            Some(129),
        )));

        let entry = LogitsBatchEntry {
            seq_id: 1,
            step_pos: 5,
            generated_len: 5,
            thinking_len: 5,
            in_thinking: true,
            apply_loopcd: false,
            params: &p,
        };
        let ctx = LogitsBatchContext {
            entries: &[entry.clone()],
            unpadded_vocab_size: vocab,
            protect_special_from_id: 128,
        };

        let mut rows = vec![vec![0.0f32; vocab]];
        rows[0][129] = 10.0;
        rows[0][b'x' as usize] = 1.0;
        let forced = pipe.apply_batch_f32(&ctx, &mut rows).unwrap();

        assert_eq!(forced, vec![None]);
        assert_eq!(rows[0][129], f32::NEG_INFINITY);
        assert!((rows[0][b'x' as usize] - 1.0).abs() < 1e-6);
        assert_eq!(sample_f32_cpu(&mut rows[0], &p, 5).unwrap(), b'x' as u32);

        // When 129 IS allowed, MaxThinkingTokensProcessor still forces it normally.
        let mut p_allow = base_params(vocab);
        p_allow.allowed_token_ids = Some(vec![b'x' as u32, 129]);
        p_allow.max_thinking_tokens = Some(5);
        let entry_allow = LogitsBatchEntry {
            params: &p_allow,
            ..entry
        };
        let ctx_allow = LogitsBatchContext {
            entries: &[entry_allow],
            unpadded_vocab_size: vocab,
            protect_special_from_id: 128,
        };
        let mut rows_allow = vec![vec![0.0f32; vocab]];
        rows_allow[0][b'x' as usize] = 10.0;
        rows_allow[0][129] = 1.0;
        let forced_allow = pipe.apply_batch_f32(&ctx_allow, &mut rows_allow).unwrap();
        assert_eq!(forced_allow, vec![Some(129)]);
        assert_eq!(rows_allow[0][b'x' as usize], f32::NEG_INFINITY);
        assert_eq!(rows_allow[0][129], 0.0);
    }
}
