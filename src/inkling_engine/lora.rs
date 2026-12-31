//! Dynamic Multi-LoRA subsystem (#223–#233):
//! - PEFT `adapter_config.json` parsing (`r`, `lora_alpha`, `use_rslora`, `use_dora`, `rank_pattern`, `alpha_pattern`)
//! - Inkling checkpoint, HF PEFT, and SkyRL/Megatron tensor key normalization
//! - Pure-Rust `.safetensors`, `.pt`/`.bin`, and zero-disk-I/O `InMemoryLoRAPayload` loading
//! - Two-tier GPU-CPU LRU cache (`LoRACacheManager`) with batch pinning & deferred retirement
//! - Punica SGMV/BGMV, MoE-LoRA (`w13`/`w2` & router gate), embedding LoRA, and DoRA CPU reference math

use crate::inkling_engine::config::{LoRAConfig, LoRADtype, TextConfig};
use crate::inkling_engine::ffi::{
    SPARK_PLUG_LORA_DTYPE_BF16, SPARK_PLUG_LORA_DTYPE_FP16, SPARK_PLUG_LORA_DTYPE_FP32,
};
use crate::inkling_engine::safetensors_loader::{
    convert_f16_bytes_to_bf16, LoadedShardHeader, PyTorchZipShard, TensorDesc, WeightDtype,
};
use crate::inkling_engine::EngineError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_INMEM_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;

// ============================================================================
// Errors (#226)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoRAError {
    Disabled(String),
    NotFound(String),
    InvalidConfig(String),
    InvalidRequest(String),
    WeightLoad(String),
    CacheExhausted(String),
}

impl LoRAError {
    pub fn http_status_code(&self) -> u16 {
        match self {
            Self::Disabled(_)
            | Self::InvalidConfig(_)
            | Self::InvalidRequest(_)
            | Self::WeightLoad(_) => 400,
            Self::NotFound(_) => 404,
            Self::CacheExhausted(_) => 503,
        }
    }

    pub fn error_type(&self) -> &'static str {
        match self {
            Self::NotFound(_) => "not_found_error",
            Self::CacheExhausted(_) => "service_unavailable_error",
            Self::Disabled(_)
            | Self::InvalidConfig(_)
            | Self::InvalidRequest(_)
            | Self::WeightLoad(_) => "invalid_request_error",
        }
    }

    pub fn to_engine_error(&self) -> EngineError {
        match self {
            Self::Disabled(msg) => EngineError::invalid_request(msg.clone())
                .with_param("lora_name")
                .with_code("lora_disabled"),
            Self::NotFound(msg) => EngineError::not_found(msg.clone()),
            Self::InvalidConfig(msg) => EngineError::invalid_request(msg.clone())
                .with_param("lora_path")
                .with_code("invalid_lora_config"),
            Self::InvalidRequest(msg) => EngineError::invalid_request(msg.clone())
                .with_param("lora_name")
                .with_code("invalid_lora_request"),
            Self::WeightLoad(msg) => EngineError::invalid_request(msg.clone())
                .with_param("lora_path")
                .with_code("invalid_lora_weights"),
            Self::CacheExhausted(msg) => EngineError::unavailable(msg.clone()),
        }
    }
}

impl fmt::Display for LoRAError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled(m)
            | Self::NotFound(m)
            | Self::InvalidConfig(m)
            | Self::InvalidRequest(m)
            | Self::WeightLoad(m)
            | Self::CacheExhausted(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for LoRAError {}

impl From<LoRAError> for EngineError {
    fn from(err: LoRAError) -> Self {
        err.to_engine_error()
    }
}

// ============================================================================
// PEFT Adapter Config (#231)
// ============================================================================

fn default_peft_type() -> String {
    "LORA".to_string()
}
fn default_lora_alpha() -> f32 {
    8.0
}
fn default_bias_mode() -> String {
    "none".to_string()
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct PeftAdapterConfig {
    #[serde(default = "default_peft_type")]
    pub peft_type: String,
    pub task_type: Option<String>,
    pub base_model_name_or_path: Option<String>,
    pub r: usize,
    #[serde(default = "default_lora_alpha")]
    pub lora_alpha: f32,
    pub use_rslora: bool,
    pub use_dora: bool,
    pub rank_pattern: HashMap<String, usize>,
    pub alpha_pattern: HashMap<String, f32>,
    pub target_modules: Option<serde_json::Value>,
    #[serde(default = "default_bias_mode")]
    pub bias: String,
    pub lora_bias: bool,
    pub fan_in_fan_out: bool,
    #[serde(default = "default_true")]
    pub inference_mode: bool,
    pub lora_dropout: f32,
}

impl Default for PeftAdapterConfig {
    fn default() -> Self {
        Self {
            peft_type: default_peft_type(),
            task_type: Some("CAUSAL_LM".to_string()),
            base_model_name_or_path: None,
            r: 0,
            lora_alpha: default_lora_alpha(),
            use_rslora: false,
            use_dora: false,
            rank_pattern: HashMap::new(),
            alpha_pattern: HashMap::new(),
            target_modules: None,
            bias: default_bias_mode(),
            lora_bias: false,
            fan_in_fan_out: false,
            inference_mode: true,
            lora_dropout: 0.0,
        }
    }
}

impl PeftAdapterConfig {
    pub fn from_json_str(raw: &str) -> Result<Self, LoRAError> {
        let cfg: Self = serde_json::from_str(raw)
            .map_err(|e| LoRAError::InvalidConfig(format!("invalid adapter_config.json: {}", e)))?;
        Ok(cfg)
    }

    pub fn from_dir(dir: &Path) -> Result<Self, LoRAError> {
        if !dir.is_dir() {
            return Err(LoRAError::InvalidConfig(format!(
                "invalid LoRA adapter directory '{}': does not exist or is not a directory",
                dir.display()
            )));
        }
        let cfg_path = dir.join("adapter_config.json");
        if !cfg_path.is_file() {
            return Err(LoRAError::InvalidConfig(format!(
                "invalid LoRA adapter '{}': missing adapter_config.json",
                dir.display()
            )));
        }
        let raw = fs::read_to_string(&cfg_path).map_err(|e| {
            LoRAError::InvalidConfig(format!(
                "failed to read adapter_config.json '{}': {}",
                cfg_path.display(),
                e
            ))
        })?;
        Self::from_json_str(&raw)
    }

    pub fn validate(&self, max_lora_rank: usize) -> Result<(), LoRAError> {
        if !self.peft_type.trim().eq_ignore_ascii_case("LORA") {
            return Err(LoRAError::InvalidConfig(format!(
                "invalid peft_type '{}': only LORA is supported",
                self.peft_type
            )));
        }
        if self.r == 0 {
            return Err(LoRAError::InvalidConfig(
                "invalid LoRA rank r=0: rank must be >= 1".to_string(),
            ));
        }
        if self.r > max_lora_rank {
            return Err(LoRAError::InvalidConfig(format!(
                "invalid LoRA rank {} exceeds max_lora_rank {}",
                self.r, max_lora_rank
            )));
        }
        if !self.lora_alpha.is_finite() || self.lora_alpha < 0.0 {
            return Err(LoRAError::InvalidConfig(format!(
                "invalid lora_alpha {}: must be finite and >= 0",
                self.lora_alpha
            )));
        }
        for (pat, &pat_r) in &self.rank_pattern {
            if pat_r == 0 || pat_r > max_lora_rank {
                return Err(LoRAError::InvalidConfig(format!(
                    "invalid rank_pattern['{}'] = {}: must be in 1..={}",
                    pat, pat_r, max_lora_rank
                )));
            }
        }
        for (pat, &pat_a) in &self.alpha_pattern {
            if !pat_a.is_finite() || pat_a < 0.0 {
                return Err(LoRAError::InvalidConfig(format!(
                    "invalid alpha_pattern['{}'] = {}: must be finite and >= 0",
                    pat, pat_a
                )));
            }
        }
        let b = self.bias.trim().to_ascii_lowercase();
        if !matches!(b.as_str(), "none" | "all" | "lora_only") {
            return Err(LoRAError::InvalidConfig(format!(
                "invalid bias '{}': expected none, all, or lora_only",
                self.bias
            )));
        }
        Ok(())
    }

    fn segment_match_kind(haystack: &str, pat: &str) -> Option<u8> {
        if pat.is_empty() {
            return None;
        }
        if haystack == pat {
            Some(3)
        } else if haystack.ends_with(&format!(".{}", pat)) {
            Some(2)
        } else if haystack.starts_with(&format!("{}.", pat))
            || haystack.contains(&format!(".{}.", pat))
        {
            Some(1)
        } else {
            None
        }
    }

    fn lookup_pattern<'a, T: Copy>(
        map: &'a HashMap<String, T>,
        canonical_key: &str,
        raw_key: Option<&str>,
    ) -> Option<T> {
        if map.is_empty() {
            return None;
        }
        if let Some(&v) = map.get(canonical_key) {
            return Some(v);
        }
        if let Some(rk) = raw_key {
            if let Some(&v) = map.get(rk) {
                return Some(v);
            }
        }
        let mut best: Option<(usize, u8, &str, T)> = None;
        for (pat, &val) in map {
            let canon_kind = Self::segment_match_kind(canonical_key, pat);
            let raw_kind = raw_key.and_then(|rk| Self::segment_match_kind(rk, pat));
            let Some(kind) = canon_kind.into_iter().chain(raw_kind).max() else {
                continue;
            };
            let len = pat.len();
            let take = match best {
                None => true,
                Some((best_len, best_kind, best_pat, _)) => {
                    (len, kind) > (best_len, best_kind)
                        || ((len, kind) == (best_len, best_kind) && pat.as_str() < best_pat)
                }
            };
            if take {
                best = Some((len, kind, pat.as_str(), val));
            }
        }
        best.map(|(_, _, _, v)| v)
    }

    pub fn resolve_rank(&self, canonical_key: &str, raw_key: Option<&str>) -> usize {
        Self::lookup_pattern(&self.rank_pattern, canonical_key, raw_key).unwrap_or(self.r)
    }

    pub fn resolve_alpha(&self, canonical_key: &str, raw_key: Option<&str>) -> f32 {
        Self::lookup_pattern(&self.alpha_pattern, canonical_key, raw_key).unwrap_or(self.lora_alpha)
    }

    pub fn scaling_for(&self, canonical_key: &str, raw_key: Option<&str>) -> f32 {
        let eff_r = self.resolve_rank(canonical_key, raw_key).max(1) as f32;
        let eff_alpha = self.resolve_alpha(canonical_key, raw_key);
        if self.use_rslora {
            eff_alpha / eff_r.sqrt()
        } else {
            eff_alpha / eff_r
        }
    }
}

// ============================================================================
// Tensor Key Normalization & Inkling Projections (#227, #228)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LoRAProjection {
    Embed,
    Unembed,
    AttnQ,
    AttnK,
    AttnV,
    AttnR,
    AttnGate,
    AttnSink,
    AttnO,
    CtrlAttnDown,
    CtrlAttnGain,
    CtrlAttnForget,
    CtrlKDown,
    CtrlKGain,
    CtrlKForget,
    CtrlVDown,
    CtrlVGain,
    CtrlVForget,
    CtrlMlpDown,
    CtrlMlpGain,
    CtrlMlpForget,
    MoeGate,
    MoeExpertsW13,
    MoeExpertsW2,
}

impl LoRAProjection {
    pub fn canonical_suffix(&self) -> &'static str {
        match self {
            Self::Embed => "embed",
            Self::Unembed => "unembed",
            Self::AttnQ => "attn.wq_du",
            Self::AttnK => "attn.wk_dv",
            Self::AttnV => "attn.wv_dv",
            Self::AttnR => "attn.wr_du",
            Self::AttnGate => "attn.gate_attn",
            Self::AttnSink => "attn.attn_sink_proj",
            Self::AttnO => "attn.wo_ud",
            Self::CtrlAttnDown => "controllers.attn.down_weight",
            Self::CtrlAttnGain => "controllers.attn.gain_weight",
            Self::CtrlAttnForget => "controllers.attn.forget_weight",
            Self::CtrlKDown => "controllers.k.down_weight",
            Self::CtrlKGain => "controllers.k.gain_weight",
            Self::CtrlKForget => "controllers.k.forget_weight",
            Self::CtrlVDown => "controllers.v.down_weight",
            Self::CtrlVGain => "controllers.v.gain_weight",
            Self::CtrlVForget => "controllers.v.forget_weight",
            Self::CtrlMlpDown => "controllers.mlp.down_weight",
            Self::CtrlMlpGain => "controllers.mlp.gain_weight",
            Self::CtrlMlpForget => "controllers.mlp.forget_weight",
            Self::MoeGate => "mlp.gate",
            Self::MoeExpertsW13 => "mlp.experts.w13_weight",
            Self::MoeExpertsW2 => "mlp.experts.w2_weight",
        }
    }

    pub fn is_moe_experts(&self) -> bool {
        matches!(self, Self::MoeExpertsW13 | Self::MoeExpertsW2)
    }

    /// Returns `(num_experts_opt, out_dim, in_dim)`.
    pub fn expected_dims(&self, cfg: &TextConfig) -> (Option<usize>, usize, usize) {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let r_dim = cfg.num_attention_heads * cfg.d_rel;
        let gate_rank = cfg.loop_config.as_ref().map_or(64, |lc| lc.gate_rank);
        let inter = cfg.intermediate_size;
        let experts = cfg.num_routed_experts;
        match self {
            Self::Embed => (None, h, cfg.vocab_size),
            Self::Unembed => (None, cfg.vocab_size, h),
            Self::AttnQ => (None, q_dim, h),
            Self::AttnK => (None, kv_dim, h),
            Self::AttnV => (None, kv_dim, h),
            Self::AttnR => (None, r_dim, h),
            Self::AttnGate => (None, q_dim, h),
            Self::AttnSink => (None, cfg.num_attention_heads, h),
            Self::AttnO => (None, h, q_dim),
            Self::CtrlAttnDown | Self::CtrlKDown | Self::CtrlVDown | Self::CtrlMlpDown => {
                (None, gate_rank, 2 * h)
            }
            Self::CtrlAttnGain
            | Self::CtrlAttnForget
            | Self::CtrlKGain
            | Self::CtrlKForget
            | Self::CtrlVGain
            | Self::CtrlVForget
            | Self::CtrlMlpGain
            | Self::CtrlMlpForget => (None, h, gate_rank),
            Self::MoeGate => (None, experts, h),
            Self::MoeExpertsW13 => (Some(experts), 2 * inter, h),
            Self::MoeExpertsW2 => (Some(experts), h, inter),
        }
    }

    fn matches_in_dim(&self, cfg: &TextConfig, got_in: usize) -> bool {
        let (_, _, exp_in) = self.expected_dims(cfg);
        if got_in == exp_in {
            return true;
        }
        if matches!(self, Self::Embed) && got_in == cfg.unpadded_vocab_size {
            return true;
        }
        false
    }

    fn matches_out_dim(&self, cfg: &TextConfig, got_out: usize) -> bool {
        let (_, exp_out, _) = self.expected_dims(cfg);
        if got_out == exp_out {
            return true;
        }
        if matches!(self, Self::Unembed) && got_out == cfg.unpadded_vocab_size {
            return true;
        }
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LoRAModuleKey {
    pub layer: Option<usize>,
    pub projection: LoRAProjection,
}

impl LoRAModuleKey {
    pub fn canonical_name(&self) -> String {
        match self.layer {
            Some(l) => format!("model.llm.layers.{}.{}", l, self.projection.canonical_suffix()),
            None => format!("model.llm.{}", self.projection.canonical_suffix()),
        }
    }
}

impl fmt::Display for LoRAModuleKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.canonical_name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoRATensorRole {
    LoraA,
    LoraB,
    LoraMagnitude,
    LoraEmbeddingA,
    LoraEmbeddingB,
    LoraBias,
}

fn strip_peft_role(raw_name: &str) -> Option<(&str, LoRATensorRole)> {
    const SUFFIXES: &[(&str, LoRATensorRole)] = &[
        (".lora_A.default.weight", LoRATensorRole::LoraA),
        (".lora_A.weight", LoRATensorRole::LoraA),
        (".lora_B.default.weight", LoRATensorRole::LoraB),
        (".lora_B.weight", LoRATensorRole::LoraB),
        (".adapter.linear_in.weight", LoRATensorRole::LoraA),
        (".adapter.linear_in", LoRATensorRole::LoraA),
        (".adapter.linear_out.weight", LoRATensorRole::LoraB),
        (".adapter.linear_out", LoRATensorRole::LoraB),
        (
            ".lora_magnitude_vector.default.weight",
            LoRATensorRole::LoraMagnitude,
        ),
        (
            ".lora_magnitude_vector.default",
            LoRATensorRole::LoraMagnitude,
        ),
        (
            ".lora_magnitude_vector.weight",
            LoRATensorRole::LoraMagnitude,
        ),
        (".lora_magnitude_vector", LoRATensorRole::LoraMagnitude),
        (".lora_embedding_A.default", LoRATensorRole::LoraEmbeddingA),
        (".lora_embedding_A", LoRATensorRole::LoraEmbeddingA),
        (".lora_embedding_B.default", LoRATensorRole::LoraEmbeddingB),
        (".lora_embedding_B", LoRATensorRole::LoraEmbeddingB),
        (".lora_B.default.bias", LoRATensorRole::LoraBias),
        (".lora_B.bias", LoRATensorRole::LoraBias),
        (".bias", LoRATensorRole::LoraBias),
    ];
    for &(sfx, role) in SUFFIXES {
        if let Some(prefix) = raw_name.strip_suffix(sfx) {
            return Some((prefix, role));
        }
    }
    None
}

fn normalize_module_prefix(prefix: &str) -> String {
    let mut s = prefix.trim().to_string();
    loop {
        if let Some(rest) = s.strip_prefix("base_model.model.") {
            s = rest.to_string();
        } else if let Some(rest) = s.strip_prefix("base_model.") {
            s = rest.to_string();
        } else {
            break;
        }
    }
    if let Some(rest) = s.strip_suffix(".base_layer") {
        s = rest.to_string();
    }
    if let Some(rest) = s.strip_prefix("model.language_model.") {
        s = format!("model.llm.{}", rest);
    } else if let Some(rest) = s.strip_prefix("language_model.model.") {
        s = format!("model.llm.{}", rest);
    } else if let Some(rest) = s.strip_prefix("language_model.") {
        s = format!("model.llm.{}", rest);
    } else if let Some(rest) = s.strip_prefix("decoder.layers.") {
        s = format!("model.llm.layers.{}", rest);
    } else if let Some(rest) = s.strip_prefix("model.decoder.layers.") {
        s = format!("model.llm.layers.{}", rest);
    }
    s
}

fn parse_projection_suffix(suffix: &str) -> Option<LoRAProjection> {
    match suffix {
        // Attention
        "attn.wq_du"
        | "self_attn.wq_du"
        | "self_attn.q_proj"
        | "self_attn.q_proj.linear"
        | "self_attention.linear_q" => Some(LoRAProjection::AttnQ),
        "attn.wk_dv"
        | "self_attn.wk_dv"
        | "self_attn.k_proj"
        | "self_attn.k_proj.linear"
        | "self_attention.linear_k" => Some(LoRAProjection::AttnK),
        "attn.wv_dv"
        | "self_attn.wv_dv"
        | "self_attn.v_proj"
        | "self_attn.v_proj.linear"
        | "self_attention.linear_v" => Some(LoRAProjection::AttnV),
        "attn.wr_du"
        | "self_attn.wr_du"
        | "self_attn.r_proj"
        | "self_attn.r_proj.linear"
        | "self_attn.relative_position_bias.linear"
        | "self_attention.linear_r" => Some(LoRAProjection::AttnR),
        "attn.gate_attn"
        | "self_attn.gate_attn"
        | "self_attn.o_proj.gate_proj"
        | "self_attn.gate_proj"
        | "self_attention.linear_gate" => Some(LoRAProjection::AttnGate),
        "attn.attn_sink_proj"
        | "self_attn.attn_sink_proj"
        | "self_attn.sink_proj"
        | "self_attention.linear_sink" => Some(LoRAProjection::AttnSink),
        "attn.wo_ud"
        | "self_attn.wo_ud"
        | "self_attn.o_proj"
        | "self_attn.o_proj.linear"
        | "self_attention.linear_proj" => Some(LoRAProjection::AttnO),
        // Controllers
        "controllers.attn.down_weight" | "q_message_gate.down_proj" => {
            Some(LoRAProjection::CtrlAttnDown)
        }
        "controllers.attn.gain_weight" | "q_message_gate.message_gate_proj" => {
            Some(LoRAProjection::CtrlAttnGain)
        }
        "controllers.attn.forget_weight" | "q_message_gate.forget_gate_proj" => {
            Some(LoRAProjection::CtrlAttnForget)
        }
        "controllers.k.down_weight" | "k_message_gate.down_proj" => {
            Some(LoRAProjection::CtrlKDown)
        }
        "controllers.k.gain_weight" | "k_message_gate.message_gate_proj" => {
            Some(LoRAProjection::CtrlKGain)
        }
        "controllers.k.forget_weight" | "k_message_gate.forget_gate_proj" => {
            Some(LoRAProjection::CtrlKForget)
        }
        "controllers.v.down_weight" | "v_message_gate.down_proj" => {
            Some(LoRAProjection::CtrlVDown)
        }
        "controllers.v.gain_weight" | "v_message_gate.message_gate_proj" => {
            Some(LoRAProjection::CtrlVGain)
        }
        "controllers.v.forget_weight" | "v_message_gate.forget_gate_proj" => {
            Some(LoRAProjection::CtrlVForget)
        }
        "controllers.mlp.down_weight" | "mlp_message_gate.down_proj" => {
            Some(LoRAProjection::CtrlMlpDown)
        }
        "controllers.mlp.gain_weight" | "mlp_message_gate.message_gate_proj" => {
            Some(LoRAProjection::CtrlMlpGain)
        }
        "controllers.mlp.forget_weight" | "mlp_message_gate.forget_gate_proj" => {
            Some(LoRAProjection::CtrlMlpForget)
        }
        // MoE
        "mlp.gate" | "mlp.router" => Some(LoRAProjection::MoeGate),
        "mlp.experts.w13_weight"
        | "mlp.experts.w13_packed_u8"
        | "mlp.experts.linear_fc1"
        | "mlp.shared_expert.linear_fc1" => Some(LoRAProjection::MoeExpertsW13),
        "mlp.experts.w2_weight"
        | "mlp.experts.w2_packed_u8"
        | "mlp.experts.linear_fc2"
        | "mlp.shared_expert.linear_fc2" => Some(LoRAProjection::MoeExpertsW2),
        _ => None,
    }
}

/// Normalize an Inkling checkpoint, HF PEFT, or Megatron/SkyRL tensor key into `(LoRAModuleKey, LoRATensorRole, raw_module_path)`.
pub fn parse_peft_tensor_name(raw_name: &str) -> Option<(LoRAModuleKey, LoRATensorRole, String)> {
    let (raw_prefix, role) = strip_peft_role(raw_name)?;
    let norm = normalize_module_prefix(raw_prefix);

    // Check global embed / unembed
    match norm.as_str() {
        "model.llm.embed"
        | "model.llm.embed_tokens"
        | "model.embed_tokens"
        | "embed_tokens"
        | "embed"
        | "embedding.word_embeddings" => {
            return Some((
                LoRAModuleKey {
                    layer: None,
                    projection: LoRAProjection::Embed,
                },
                role,
                raw_prefix.to_string(),
            ));
        }
        "model.llm.unembed"
        | "model.llm.lm_head"
        | "model.lm_head"
        | "lm_head"
        | "unembed"
        | "output_layer" => {
            return Some((
                LoRAModuleKey {
                    layer: None,
                    projection: LoRAProjection::Unembed,
                },
                role,
                raw_prefix.to_string(),
            ));
        }
        _ => {}
    }

    // Layered module: find "layers.{L}."
    let after_layers = norm
        .strip_prefix("model.llm.layers.")
        .or_else(|| norm.strip_prefix("model.layers."))
        .or_else(|| norm.strip_prefix("layers."))?;
    let (layer_str, mod_suffix) = after_layers.split_once('.')?;
    let layer_idx: usize = layer_str.parse().ok()?;
    let projection = parse_projection_suffix(mod_suffix)?;
    Some((
        LoRAModuleKey {
            layer: Some(layer_idx),
            projection,
        },
        role,
        raw_prefix.to_string(),
    ))
}

// ============================================================================
// Adapter Weights & In-Memory Payloads (#227, #228, #229, #231)
// ============================================================================

#[derive(Debug, Clone)]
pub struct InMemoryLoRATensor {
    pub dtype: WeightDtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone)]
pub enum InMemoryLoRAPayload {
    SafetensorsBytes {
        config_json: Option<Vec<u8>>,
        config: Option<PeftAdapterConfig>,
        safetensors_bytes: Vec<u8>,
    },
    TensorMap {
        config: PeftAdapterConfig,
        tensors: HashMap<String, InMemoryLoRATensor>,
    },
}

#[derive(Debug, Clone)]
pub struct LoRATensorPair {
    pub key: LoRAModuleKey,
    pub rank: usize,
    pub alpha: f32,
    pub scaling: f32,
    pub dtype: WeightDtype,
    pub num_experts: Option<usize>,
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[r, in]` (or `[E, r, in]` for MoE) in target `dtype`.
    pub lora_a: Vec<u8>,
    /// Row-major `[out, r]` (or `[E, out, r]` for MoE) in target `dtype`.
    pub lora_b: Vec<u8>,
    /// Optional DoRA magnitude vector `[out]` (or `[E, out]`) stored as `f32`.
    pub magnitude_f32: Option<Vec<f32>>,
    /// Optional LoRA bias `[out]` stored as `f32`.
    pub bias_f32: Option<Vec<f32>>,
    pub is_embedding: bool,
}

#[derive(Debug, Clone)]
pub struct LoRAAdapterData {
    pub config: PeftAdapterConfig,
    pub target_dtype: WeightDtype,
    pub max_rank_used: usize,
    pub modules: BTreeMap<LoRAModuleKey, LoRATensorPair>,
}

impl LoRAAdapterData {
    pub fn total_weight_bytes(&self) -> usize {
        self.modules
            .values()
            .map(|p| {
                p.lora_a.len()
                    + p.lora_b.len()
                    + p.magnitude_f32.as_ref().map_or(0, |m| m.len() * 4)
                    + p.bias_f32.as_ref().map_or(0, |b| b.len() * 4)
            })
            .sum()
    }
}

fn resolve_target_weight_dtype(cfg_dtype: LoRADtype) -> WeightDtype {
    match cfg_dtype {
        LoRADtype::Auto | LoRADtype::Bf16 => WeightDtype::BF16,
        LoRADtype::Fp16 => WeightDtype::F16,
        LoRADtype::Fp32 => WeightDtype::F32,
    }
}

pub fn weight_dtype_to_gpu_code(dtype: WeightDtype) -> i32 {
    match dtype {
        WeightDtype::BF16 => SPARK_PLUG_LORA_DTYPE_BF16,
        WeightDtype::F16 => SPARK_PLUG_LORA_DTYPE_FP16,
        WeightDtype::F32 => SPARK_PLUG_LORA_DTYPE_FP32,
        _ => SPARK_PLUG_LORA_DTYPE_BF16,
    }
}

pub(crate) fn bytes_to_f32_vec(src: &[u8], dtype: WeightDtype) -> Result<Vec<f32>, LoRAError> {
    match dtype {
        WeightDtype::BF16 => {
            if src.len() % 2 != 0 {
                return Err(LoRAError::WeightLoad("odd BF16 byte buffer".into()));
            }
            Ok(src
                .chunks_exact(2)
                .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect())
        }
        WeightDtype::F16 => {
            if src.len() % 2 != 0 {
                return Err(LoRAError::WeightLoad("odd F16 byte buffer".into()));
            }
            Ok(src
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect())
        }
        WeightDtype::F32 => {
            if src.len() % 4 != 0 {
                return Err(LoRAError::WeightLoad("unaligned F32 byte buffer".into()));
            }
            Ok(src
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        }
        other => Err(LoRAError::WeightLoad(format!(
            "unsupported LoRA tensor dtype {:?}: expected BF16, F16, or F32",
            other
        ))),
    }
}

fn convert_tensor_bytes(
    src: &[u8],
    src_dtype: WeightDtype,
    dst_dtype: WeightDtype,
) -> Result<Vec<u8>, LoRAError> {
    match (src_dtype, dst_dtype) {
        (a, b) if a == b => {
            if !matches!(a, WeightDtype::BF16 | WeightDtype::F16 | WeightDtype::F32) {
                return Err(LoRAError::WeightLoad(format!(
                    "unsupported LoRA tensor dtype {:?}",
                    a
                )));
            }
            Ok(src.to_vec())
        }
        (WeightDtype::F16, WeightDtype::BF16) => {
            convert_f16_bytes_to_bf16(src).map_err(LoRAError::WeightLoad)
        }
        _ => {
            let f32s = bytes_to_f32_vec(src, src_dtype)?;
            let mut out = Vec::with_capacity(f32s.len() * dst_dtype.elem_bytes());
            match dst_dtype {
                WeightDtype::BF16 => {
                    for v in f32s {
                        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
                    }
                }
                WeightDtype::F16 => {
                    for v in f32s {
                        out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                    }
                }
                WeightDtype::F32 => {
                    for v in f32s {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                other => {
                    return Err(LoRAError::WeightLoad(format!(
                        "unsupported target LoRA dtype {:?}",
                        other
                    )))
                }
            }
            Ok(out)
        }
    }
}

fn broadcast_2d_to_3d(bytes: &[u8], num_experts: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() * num_experts);
    for _ in 0..num_experts {
        out.extend_from_slice(bytes);
    }
    out
}

/// Pure-Rust in-memory parser for raw `.safetensors` byte slices (#229, zero disk I/O).
pub fn parse_safetensors_slice(
    bytes: &[u8],
) -> Result<HashMap<String, InMemoryLoRATensor>, LoRAError> {
    if bytes.len() < 8 {
        return Err(LoRAError::WeightLoad(format!(
            "invalid weight buffer: length {} < 8 bytes",
            bytes.len()
        )));
    }
    let mut len_buf = [0u8; 8];
    len_buf.copy_from_slice(&bytes[0..8]);
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len < 2 || hdr_len > MAX_INMEM_SAFETENSORS_HEADER_BYTES {
        return Err(LoRAError::WeightLoad(format!(
            "invalid weight header length {}",
            hdr_len
        )));
    }
    let data_start = 8u64
        .checked_add(hdr_len)
        .ok_or_else(|| LoRAError::WeightLoad("weight header length overflow".into()))?;
    let data_start_usize = usize::try_from(data_start)
        .map_err(|_| LoRAError::WeightLoad("weight header offset exceeds usize".into()))?;
    if data_start_usize > bytes.len() {
        return Err(LoRAError::WeightLoad(format!(
            "weight header length {} exceeds buffer length {}",
            data_start_usize,
            bytes.len()
        )));
    }
    let raw: HashMap<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..data_start_usize]).map_err(|e| {
            LoRAError::WeightLoad(format!("corrupt weight header JSON: {}", e))
        })?;
    let mut out = HashMap::with_capacity(raw.len());
    for (k, v) in raw {
        if k == "__metadata__" {
            continue;
        }
        let desc: TensorDesc = serde_json::from_value(v).map_err(|e| {
            LoRAError::WeightLoad(format!("invalid tensor descriptor '{}': {}", k, e))
        })?;
        let dtype = WeightDtype::from_safetensors_str(&desc.dtype)
            .map_err(|e| LoRAError::WeightLoad(format!("tensor '{}': {}", k, e)))?;
        if desc.data_offsets[1] < desc.data_offsets[0] {
            return Err(LoRAError::WeightLoad(format!(
                "reversed data_offsets for tensor '{}'",
                k
            )));
        }
        let span = usize::try_from(desc.data_offsets[1] - desc.data_offsets[0])
            .map_err(|_| LoRAError::WeightLoad(format!("tensor '{}' size overflow", k)))?;
        let mut numel = 1usize;
        for &d in &desc.shape {
            numel = numel
                .checked_mul(d)
                .ok_or_else(|| LoRAError::WeightLoad(format!("tensor '{}' shape overflow", k)))?;
        }
        let expected_bytes = numel
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| LoRAError::WeightLoad(format!("tensor '{}' byte overflow", k)))?;
        if expected_bytes != span {
            return Err(LoRAError::WeightLoad(format!(
                "tensor '{}' byte mismatch: expected {}, got {}",
                k, expected_bytes, span
            )));
        }
        let start = data_start_usize
            .checked_add(
                usize::try_from(desc.data_offsets[0])
                    .map_err(|_| LoRAError::WeightLoad("offset overflow".into()))?,
            )
            .ok_or_else(|| LoRAError::WeightLoad("offset overflow".into()))?;
        let end = data_start_usize
            .checked_add(
                usize::try_from(desc.data_offsets[1])
                    .map_err(|_| LoRAError::WeightLoad("offset overflow".into()))?,
            )
            .ok_or_else(|| LoRAError::WeightLoad("offset overflow".into()))?;
        if end > bytes.len() {
            return Err(LoRAError::WeightLoad(format!(
                "tensor '{}' data out of bounds ({} > {})",
                k,
                end,
                bytes.len()
            )));
        }
        out.insert(
            k,
            InMemoryLoRATensor {
                dtype,
                shape: desc.shape,
                data: bytes[start..end].to_vec(),
            },
        );
    }
    Ok(out)
}

fn collect_sorted_ext(dir: &Path, exts: &[&str]) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() {
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    if exts.iter().any(|e| ext.eq_ignore_ascii_case(e)) {
                        out.push(p);
                    }
                }
            }
        }
    }
    out.sort();
    out
}

fn read_disk_adapter_tensors(dir: &Path) -> Result<HashMap<String, InMemoryLoRATensor>, LoRAError> {
    let st_candidates = [
        dir.join("adapter_model.safetensors"),
        dir.join("model.safetensors"),
    ];
    let mut st_files: Vec<std::path::PathBuf> = st_candidates
        .into_iter()
        .filter(|p| p.is_file())
        .collect();
    if st_files.is_empty() {
        st_files = collect_sorted_ext(dir, &["safetensors"]);
    }
    if !st_files.is_empty() {
        let mut out = HashMap::new();
        for path in st_files {
            let shard = LoadedShardHeader::open(&path).map_err(|e| {
                LoRAError::WeightLoad(format!("failed to open LoRA archive '{}': {}", path.display(), e))
            })?;
            for (name, desc) in &shard.tensors {
                let dtype = WeightDtype::from_safetensors_str(&desc.dtype).map_err(|e| {
                    LoRAError::WeightLoad(format!("tensor '{}' dtype error: {}", name, e))
                })?;
                let bytes = shard.read_tensor_bytes(name).map_err(|e| {
                    LoRAError::WeightLoad(format!("failed to read tensor '{}': {}", name, e))
                })?;
                out.insert(
                    name.clone(),
                    InMemoryLoRATensor {
                        dtype,
                        shape: desc.shape.clone(),
                        data: bytes,
                    },
                );
            }
        }
        return Ok(out);
    }

    let pt_candidates = [
        dir.join("adapter_model.bin"),
        dir.join("adapter_model.pt"),
        dir.join("pytorch_model.bin"),
    ];
    let mut pt_files: Vec<std::path::PathBuf> = pt_candidates
        .into_iter()
        .filter(|p| p.is_file())
        .collect();
    if pt_files.is_empty() {
        pt_files = collect_sorted_ext(dir, &["bin", "pt"]);
    }
    if !pt_files.is_empty() {
        let mut out = HashMap::new();
        for path in pt_files {
            let shard = PyTorchZipShard::open(&path).map_err(|e| {
                LoRAError::WeightLoad(format!("failed to open PyTorch LoRA archive '{}': {}", path.display(), e))
            })?;
            for (name, tref) in &shard.tensors {
                let bytes = shard.read_tensor_bytes(name).map_err(|e| {
                    LoRAError::WeightLoad(format!("failed to read tensor '{}': {}", name, e))
                })?;
                out.insert(
                    name.clone(),
                    InMemoryLoRATensor {
                        dtype: tref.dtype,
                        shape: tref.shape.clone(),
                        data: bytes,
                    },
                );
            }
        }
        return Ok(out);
    }

    Err(LoRAError::WeightLoad(format!(
        "no supported LoRA weight files (.safetensors, .bin, .pt) found in '{}'",
        dir.display()
    )))
}

#[derive(Default)]
struct StagedModuleTensors {
    raw_module_key: String,
    a: Option<InMemoryLoRATensor>,
    b: Option<InMemoryLoRATensor>,
    mag: Option<InMemoryLoRATensor>,
    bias: Option<InMemoryLoRATensor>,
    is_embedding: bool,
}

fn assemble_lora_adapter(
    config: PeftAdapterConfig,
    raw_tensors: HashMap<String, InMemoryLoRATensor>,
    text_cfg: &TextConfig,
    lora_cfg: &LoRAConfig,
) -> Result<LoRAAdapterData, LoRAError> {
    config.validate(lora_cfg.max_lora_rank)?;
    if raw_tensors.is_empty() {
        return Err(LoRAError::WeightLoad(
            "LoRA adapter weight archive contains zero tensors".to_string(),
        ));
    }
    let target_dtype = resolve_target_weight_dtype(lora_cfg.lora_dtype);
    let mut staged: BTreeMap<LoRAModuleKey, StagedModuleTensors> = BTreeMap::new();

    for (raw_name, tensor) in raw_tensors {
        let Some((mod_key, role, raw_prefix)) = parse_peft_tensor_name(&raw_name) else {
            return Err(LoRAError::WeightLoad(format!(
                "unrecognized LoRA tensor key '{}'",
                raw_name
            )));
        };
        if let Some(layer_idx) = mod_key.layer {
            if layer_idx >= text_cfg.num_hidden_layers {
                return Err(LoRAError::WeightLoad(format!(
                    "LoRA tensor '{}' targets layer {} >= num_hidden_layers {}",
                    raw_name, layer_idx, text_cfg.num_hidden_layers
                )));
            }
        }
        let mut expected_bytes = 1usize;
        for &d in &tensor.shape {
            expected_bytes = expected_bytes.saturating_mul(d);
        }
        expected_bytes = expected_bytes.saturating_mul(tensor.dtype.elem_bytes());
        if tensor.data.len() != expected_bytes {
            return Err(LoRAError::WeightLoad(format!(
                "tensor '{}' byte length {} != expected {} for shape {:?} ({:?})",
                raw_name,
                tensor.data.len(),
                expected_bytes,
                tensor.shape,
                tensor.dtype
            )));
        }

        let entry = staged.entry(mod_key).or_insert_with(|| StagedModuleTensors {
            raw_module_key: raw_prefix.clone(),
            ..Default::default()
        });
        match role {
            LoRATensorRole::LoraA => entry.a = Some(tensor),
            LoRATensorRole::LoraB => entry.b = Some(tensor),
            LoRATensorRole::LoraEmbeddingA => {
                entry.is_embedding = true;
                entry.a = Some(tensor);
            }
            LoRATensorRole::LoraEmbeddingB => {
                entry.is_embedding = true;
                entry.b = Some(tensor);
            }
            LoRATensorRole::LoraMagnitude => entry.mag = Some(tensor),
            LoRATensorRole::LoraBias => entry.bias = Some(tensor),
        }
    }

    let mut modules = BTreeMap::new();
    let mut max_rank_used = 0usize;

    for (mod_key, st) in staged {
        let a = st.a.ok_or_else(|| {
            LoRAError::WeightLoad(format!("module '{}' missing lora_A weights", mod_key))
        })?;
        let b = st.b.ok_or_else(|| {
            LoRAError::WeightLoad(format!("module '{}' missing lora_B weights", mod_key))
        })?;

        let canon = mod_key.canonical_name();
        let eff_rank = config.resolve_rank(&canon, Some(&st.raw_module_key));
        if eff_rank == 0 || eff_rank > lora_cfg.max_lora_rank {
            return Err(LoRAError::InvalidConfig(format!(
                "module '{}' effective rank {} exceeds max_lora_rank {}",
                canon, eff_rank, lora_cfg.max_lora_rank
            )));
        }
        let eff_alpha = config.resolve_alpha(&canon, Some(&st.raw_module_key));
        let scaling = config.scaling_for(&canon, Some(&st.raw_module_key));

        let (exp_opt, _exp_out, _exp_in) = mod_key.projection.expected_dims(text_cfg);
        let (num_experts, r_a, in_dim, a_bytes) = if let Some(exp_e) = exp_opt {
            match (a.shape.as_slice(), b.shape.as_slice()) {
                ([ea, ra, ia], [eb, ob, rb]) => {
                    if *ea != exp_e || *eb != exp_e {
                        return Err(LoRAError::WeightLoad(format!(
                            "MoE module '{}' expert count mismatch: A={:?}, B={:?}, expected E={}",
                            canon, a.shape, b.shape, exp_e
                        )));
                    }
                    if *ra != eff_rank || *rb != eff_rank {
                        return Err(LoRAError::WeightLoad(format!(
                            "MoE module '{}' rank mismatch: A={:?}, B={:?}, expected r={}",
                            canon, a.shape, b.shape, eff_rank
                        )));
                    }
                    if !mod_key.projection.matches_in_dim(text_cfg, *ia)
                        || !mod_key.projection.matches_out_dim(text_cfg, *ob)
                    {
                        return Err(LoRAError::WeightLoad(format!(
                            "MoE module '{}' dim mismatch: A={:?}, B={:?}",
                            canon, a.shape, b.shape
                        )));
                    }
                    let conv = convert_tensor_bytes(&a.data, a.dtype, target_dtype)?;
                    (Some(exp_e), *ra, *ia, conv)
                }
                ([ra, ia], [ob, rb]) => {
                    // Shared 2D MoE expert weights broadcast across E experts (#227)
                    if *ra != eff_rank || *rb != eff_rank {
                        return Err(LoRAError::WeightLoad(format!(
                            "shared MoE module '{}' rank mismatch: A={:?}, B={:?}, expected r={}",
                            canon, a.shape, b.shape, eff_rank
                        )));
                    }
                    if !mod_key.projection.matches_in_dim(text_cfg, *ia)
                        || !mod_key.projection.matches_out_dim(text_cfg, *ob)
                    {
                        return Err(LoRAError::WeightLoad(format!(
                            "shared MoE module '{}' dim mismatch: A={:?}, B={:?}",
                            canon, a.shape, b.shape
                        )));
                    }
                    let conv = convert_tensor_bytes(&a.data, a.dtype, target_dtype)?;
                    (Some(exp_e), *ra, *ia, broadcast_2d_to_3d(&conv, exp_e))
                }
                _ => {
                    return Err(LoRAError::WeightLoad(format!(
                        "invalid MoE LoRA shapes for '{}': A={:?}, B={:?}",
                        canon, a.shape, b.shape
                    )));
                }
            }
        } else {
            let [ra, ia] = a.shape.as_slice() else {
                return Err(LoRAError::WeightLoad(format!(
                    "expected 2D lora_A for '{}', got {:?}",
                    canon, a.shape
                )));
            };
            let [ob, rb] = b.shape.as_slice() else {
                return Err(LoRAError::WeightLoad(format!(
                    "expected 2D lora_B for '{}', got {:?}",
                    canon, b.shape
                )));
            };
            if *ra != eff_rank || *rb != eff_rank {
                return Err(LoRAError::WeightLoad(format!(
                    "module '{}' rank mismatch: A={:?}, B={:?}, expected r={}",
                    canon, a.shape, b.shape, eff_rank
                )));
            }
            if !mod_key.projection.matches_in_dim(text_cfg, *ia)
                || !mod_key.projection.matches_out_dim(text_cfg, *ob)
            {
                return Err(LoRAError::WeightLoad(format!(
                    "module '{}' shape mismatch: A={:?}, B={:?}",
                    canon, a.shape, b.shape
                )));
            }
            let conv = convert_tensor_bytes(&a.data, a.dtype, target_dtype)?;
            (None, *ra, *ia, conv)
        };

        let out_dim = if num_experts.is_some() {
            if b.shape.len() == 3 {
                b.shape[1]
            } else {
                b.shape[0]
            }
        } else {
            b.shape[0]
        };

        let b_bytes = {
            let conv = convert_tensor_bytes(&b.data, b.dtype, target_dtype)?;
            if let Some(exp_e) = num_experts {
                if b.shape.len() == 2 {
                    broadcast_2d_to_3d(&conv, exp_e)
                } else {
                    conv
                }
            } else {
                conv
            }
        };

        let magnitude_f32 = match st.mag {
            Some(mag) => {
                let mut m = bytes_to_f32_vec(&mag.data, mag.dtype)?;
                if let Some(exp_e) = num_experts {
                    if mag.shape == [exp_e, out_dim] {
                        // ok
                    } else if mag.shape == [out_dim] {
                        let mut bcast = Vec::with_capacity(exp_e * out_dim);
                        for _ in 0..exp_e {
                            bcast.extend_from_slice(&m);
                        }
                        m = bcast;
                    } else {
                        return Err(LoRAError::WeightLoad(format!(
                            "DoRA magnitude shape {:?} mismatch for MoE '{}' (expected [{}, {}])",
                            mag.shape, canon, exp_e, out_dim
                        )));
                    }
                } else if mag.shape != [out_dim] {
                    return Err(LoRAError::WeightLoad(format!(
                        "DoRA magnitude shape {:?} mismatch for '{}' (expected [{}])",
                        mag.shape, canon, out_dim
                    )));
                }
                Some(m)
            }
            None => None,
        };

        let bias_f32 = match st.bias {
            Some(bias) => {
                let bv = bytes_to_f32_vec(&bias.data, bias.dtype)?;
                if bias.shape != [out_dim] {
                    return Err(LoRAError::WeightLoad(format!(
                        "LoRA bias shape {:?} mismatch for '{}' (expected [{}])",
                        bias.shape, canon, out_dim
                    )));
                }
                Some(bv)
            }
            None => None,
        };

        max_rank_used = max_rank_used.max(r_a);
        let is_embedding = st.is_embedding || mod_key.projection == LoRAProjection::Embed;
        modules.insert(
            mod_key,
            LoRATensorPair {
                key: mod_key,
                rank: r_a,
                alpha: eff_alpha,
                scaling,
                dtype: target_dtype,
                num_experts,
                in_dim,
                out_dim,
                lora_a: a_bytes,
                lora_b: b_bytes,
                magnitude_f32,
                bias_f32,
                is_embedding,
            },
        );
    }

    Ok(LoRAAdapterData {
        config,
        target_dtype,
        max_rank_used,
        modules,
    })
}

// ============================================================================
// Two-Tier GPU-CPU LRU Cache with Active Batch Pinning (#230)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LoRACacheStats {
    pub gpu_slots_total: usize,
    pub gpu_slots_used: usize,
    pub cpu_slots_total: usize,
    pub cpu_slots_used: usize,
    pub pinned_adapters: usize,
    pub retired_pending: usize,
    pub promotions: u64,
    pub demotions: u64,
    pub cpu_evictions: u64,
}

#[derive(Debug)]
pub struct LoRACacheManager {
    max_gpu_loras: usize,
    max_cpu_loras: usize,
    gpu_slots: Vec<Option<u32>>,
    gpu_resident: HashMap<u32, Arc<LoRAAdapterData>>,
    gpu_lru: VecDeque<u32>,
    cpu_resident: HashMap<u32, Arc<LoRAAdapterData>>,
    cpu_lru: VecDeque<u32>,
    pin_counts: HashMap<u32, usize>,
    retired: HashSet<u32>,
    promotions: u64,
    demotions: u64,
    cpu_evictions: u64,
}

impl LoRACacheManager {
    pub fn new(max_gpu_loras: usize, max_cpu_loras: usize) -> Self {
        let gpu = max_gpu_loras.max(1);
        let cpu = max_cpu_loras.max(gpu);
        Self {
            max_gpu_loras: gpu,
            max_cpu_loras: cpu,
            gpu_slots: vec![None; gpu],
            gpu_resident: HashMap::new(),
            gpu_lru: VecDeque::new(),
            cpu_resident: HashMap::new(),
            cpu_lru: VecDeque::new(),
            pin_counts: HashMap::new(),
            retired: HashSet::new(),
            promotions: 0,
            demotions: 0,
            cpu_evictions: 0,
        }
    }

    fn touch_gpu_lru(&mut self, id: u32) {
        self.gpu_lru.retain(|&x| x != id);
        self.gpu_lru.push_back(id);
    }

    fn touch_cpu_lru(&mut self, id: u32) {
        self.cpu_lru.retain(|&x| x != id);
        self.cpu_lru.push_back(id);
    }

    fn evict_one_cpu_if_needed(&mut self) -> Result<(), LoRAError> {
        if self.cpu_resident.len() < self.max_cpu_loras {
            return Ok(());
        }
        // Prefer evicting retired entries first, then unpinned LRU entries.
        let retired_victim = self
            .cpu_lru
            .iter()
            .copied()
            .find(|id| self.retired.contains(id) && self.pin_counts.get(id).copied().unwrap_or(0) == 0);
        let victim = retired_victim.or_else(|| {
            self.cpu_lru
                .iter()
                .copied()
                .find(|id| self.pin_counts.get(id).copied().unwrap_or(0) == 0)
        });
        let Some(vid) = victim else {
            return Err(LoRAError::CacheExhausted(
                "all CPU LoRA cache slots are pinned by active requests".to_string(),
            ));
        };
        self.cpu_lru.retain(|&x| x != vid);
        self.cpu_resident.remove(&vid);
        self.retired.remove(&vid);
        self.cpu_evictions += 1;
        Ok(())
    }

    /// Insert or refresh an adapter in CPU tier.
    pub fn insert_cpu(&mut self, id: u32, data: Arc<LoRAAdapterData>) -> Result<(), LoRAError> {
        if id == 0 {
            return Ok(());
        }
        self.retired.remove(&id);
        if self.cpu_resident.contains_key(&id) {
            self.cpu_resident.insert(id, data);
            self.touch_cpu_lru(id);
            return Ok(());
        }
        self.evict_one_cpu_if_needed()?;
        self.cpu_resident.insert(id, data);
        self.touch_cpu_lru(id);
        Ok(())
    }

    pub fn gpu_slot_of(&self, id: u32) -> Option<usize> {
        self.gpu_slots.iter().position(|&s| s == Some(id))
    }

    pub fn is_gpu_resident(&self, id: u32) -> bool {
        self.gpu_resident.contains_key(&id)
    }

    pub fn is_cpu_resident(&self, id: u32) -> bool {
        self.cpu_resident.contains_key(&id)
    }

    pub fn pin_count(&self, id: u32) -> usize {
        self.pin_counts.get(&id).copied().unwrap_or(0)
    }

    /// Pin all distinct nonzero `lora_int_id`s for an execution step, promoting from CPU to GPU
    /// as needed without ever evicting any currently pinned adapter (#230).
    /// Returns a map `lora_int_id -> gpu_slot_index` (`0..max_gpu_loras`).
    pub fn pin_batch(
        &mut self,
        lora_int_ids: &[u32],
        backing_store: &HashMap<u32, Arc<LoRAAdapterData>>,
    ) -> Result<HashMap<u32, usize>, LoRAError> {
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for &id in lora_int_ids {
            if id != 0 && seen.insert(id) {
                unique.push(id);
            }
        }
        if unique.len() > self.max_gpu_loras {
            return Err(LoRAError::CacheExhausted(format!(
                "batch requires {} concurrent LoRAs exceeding max_loras {}",
                unique.len(),
                self.max_gpu_loras
            )));
        }

        let mut pinned_here: Vec<u32> = Vec::new();
        let mut slot_map = HashMap::with_capacity(unique.len());

        // Phase 1: pin any IDs already resident on GPU first so they cannot be evicted during Phase 2.
        let mut to_promote = Vec::new();
        for &id in &unique {
            if let Some(slot) = self.gpu_slot_of(id) {
                *self.pin_counts.entry(id).or_insert(0) += 1;
                pinned_here.push(id);
                self.touch_gpu_lru(id);
                slot_map.insert(id, slot);
            } else {
                to_promote.push(id);
            }
        }

        // Phase 2: promote missing IDs into free or unpinned LRU GPU slots.
        for id in to_promote {
            let data = self
                .cpu_resident
                .get(&id)
                .cloned()
                .or_else(|| backing_store.get(&id).cloned());
            let Some(adapter_data) = data else {
                self.rollback_pins(&pinned_here);
                return Err(LoRAError::NotFound(format!(
                    "LoRA adapter id {} is not loaded",
                    id
                )));
            };

            let target_slot = if let Some(free_idx) = self.gpu_slots.iter().position(|s| s.is_none()) {
                free_idx
            } else {
                let victim_opt = self
                    .gpu_lru
                    .iter()
                    .copied()
                    .find(|vid| self.pin_counts.get(vid).copied().unwrap_or(0) == 0);
                let Some(victim_id) = victim_opt else {
                    self.rollback_pins(&pinned_here);
                    return Err(LoRAError::CacheExhausted(format!(
                        "all {} GPU LoRA slots are pinned; cannot promote LoRA id {}",
                        self.max_gpu_loras, id
                    )));
                };
                let slot_idx = self.gpu_slot_of(victim_id).unwrap();
                self.gpu_lru.retain(|&x| x != victim_id);
                self.gpu_slots[slot_idx] = None;
                if let Some(victim_data) = self.gpu_resident.remove(&victim_id) {
                    self.demotions += 1;
                    if self.retired.remove(&victim_id) {
                        self.cpu_resident.remove(&victim_id);
                        self.cpu_lru.retain(|&x| x != victim_id);
                    } else if !self.cpu_resident.contains_key(&victim_id) {
                        let _ = self.insert_cpu(victim_id, victim_data);
                    } else {
                        self.touch_cpu_lru(victim_id);
                    }
                }
                slot_idx
            };

            self.gpu_slots[target_slot] = Some(id);
            self.gpu_resident.insert(id, adapter_data);
            self.touch_gpu_lru(id);
            *self.pin_counts.entry(id).or_insert(0) += 1;
            pinned_here.push(id);
            self.promotions += 1;
            slot_map.insert(id, target_slot);
        }

        Ok(slot_map)
    }

    fn rollback_pins(&mut self, ids: &[u32]) {
        for &id in ids {
            if let Some(cnt) = self.pin_counts.get_mut(&id) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.pin_counts.remove(&id);
                }
            }
        }
    }

    /// Release batch pins for all distinct nonzero IDs in `lora_int_ids`, purging retired adapters
    /// once their pin count drops to zero.
    pub fn unpin_batch(&mut self, lora_int_ids: &[u32]) {
        let mut seen = HashSet::new();
        for &id in lora_int_ids {
            if id == 0 || !seen.insert(id) {
                continue;
            }
            if let Some(cnt) = self.pin_counts.get_mut(&id) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.pin_counts.remove(&id);
                    if self.retired.remove(&id) {
                        self.purge_unpinned(id);
                    }
                }
            }
        }
    }

    fn purge_unpinned(&mut self, id: u32) {
        if let Some(slot) = self.gpu_slot_of(id) {
            self.gpu_slots[slot] = None;
        }
        self.gpu_resident.remove(&id);
        self.gpu_lru.retain(|&x| x != id);
        self.cpu_resident.remove(&id);
        self.cpu_lru.retain(|&x| x != id);
    }

    /// Retire an unloaded or `load_inplace`-replaced adapter ID.
    /// If currently pinned, defers eviction until `unpin_batch` drops `pin_count == 0`.
    pub fn retire_adapter(&mut self, id: u32) {
        if id == 0 {
            return;
        }
        if self.pin_count(id) == 0 {
            self.retired.remove(&id);
            self.purge_unpinned(id);
        } else {
            self.retired.insert(id);
        }
    }

    pub fn stats(&self) -> LoRACacheStats {
        LoRACacheStats {
            gpu_slots_total: self.max_gpu_loras,
            gpu_slots_used: self.gpu_resident.len(),
            cpu_slots_total: self.max_cpu_loras,
            cpu_slots_used: self.cpu_resident.len(),
            pinned_adapters: self.pin_counts.len(),
            retired_pending: self.retired.len(),
            promotions: self.promotions,
            demotions: self.demotions,
            cpu_evictions: self.cpu_evictions,
        }
    }
}

// ============================================================================
// LoRAManager, LoRARequest, /v1/models Metadata & Metrics (#223,#225,#226,#229,#233)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoRARequest {
    pub lora_name: String,
    pub lora_int_id: u32,
    pub lora_path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoRAModelEntry {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub owned_by: String,
    pub root: String,
    pub parent: Option<String>,
    pub lora_int_id: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LoRAMetricsSnapshot {
    pub running_lora_adapters: Vec<String>,
    pub waiting_lora_adapters: Vec<String>,
    pub max_lora: usize,
    pub loaded_loras: usize,
    pub gpu_resident_loras: usize,
    pub cpu_resident_loras: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoRALoadResult {
    pub request: LoRARequest,
    pub invalidated_old_lora_int_id: Option<u32>,
}

#[derive(Debug, Clone)]
struct RegisteredLoRA {
    request: LoRARequest,
    created: i64,
}

pub type SharedLoRAManager = Arc<RwLock<LoRAManager>>;

#[derive(Debug)]
pub struct LoRAManager {
    config: LoRAConfig,
    text_config: TextConfig,
    base_model_name: String,
    next_lora_int_id: u32,
    adapters: BTreeMap<String, RegisteredLoRA>,
    id_to_data: HashMap<u32, Arc<LoRAAdapterData>>,
    id_to_name: HashMap<u32, String>,
    cache: LoRACacheManager,
}

impl LoRAManager {
    pub fn new(
        config: LoRAConfig,
        text_config: TextConfig,
        base_model_name: impl Into<String>,
    ) -> Result<Self, LoRAError> {
        config.validate().map_err(LoRAError::InvalidConfig)?;
        let cpu_cap = config.effective_max_cpu_loras();
        let gpu_cap = config.max_loras.max(1);
        Ok(Self {
            config,
            text_config,
            base_model_name: base_model_name.into(),
            next_lora_int_id: 1,
            adapters: BTreeMap::new(),
            id_to_data: HashMap::new(),
            id_to_name: HashMap::new(),
            cache: LoRACacheManager::new(gpu_cap, cpu_cap),
        })
    }

    pub fn new_shared(
        config: LoRAConfig,
        text_config: TextConfig,
        base_model_name: impl Into<String>,
    ) -> Result<SharedLoRAManager, LoRAError> {
        Ok(Arc::new(RwLock::new(Self::new(
            config,
            text_config,
            base_model_name,
        )?)))
    }

    pub fn is_enabled(&self) -> bool {
        self.config.enable_lora
    }

    pub fn config(&self) -> &LoRAConfig {
        &self.config
    }

    pub fn base_model_name(&self) -> &str {
        &self.base_model_name
    }

    pub fn ensure_enabled(&self) -> Result<(), LoRAError> {
        if !self.config.enable_lora {
            return Err(LoRAError::Disabled(
                "LoRA support is not enabled; start server with --enable-lora".to_string(),
            ));
        }
        Ok(())
    }

    fn alloc_lora_int_id(&mut self) -> u32 {
        let id = self.next_lora_int_id.max(1);
        self.next_lora_int_id = id.checked_add(1).unwrap_or(1);
        id
    }

    fn now_unix_secs() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    /// Load all startup `--lora-modules` entries (#223).
    pub fn load_startup_modules(&mut self) -> Result<Vec<LoRALoadResult>, LoRAError> {
        let specs = self.config.lora_modules.clone();
        if specs.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_enabled()?;
        let mut results = Vec::with_capacity(specs.len());
        for spec in specs {
            let res = self.load_adapter(&spec.name, Path::new(&spec.path), false)?;
            results.push(res);
        }
        Ok(results)
    }

    fn register_loaded_adapter(
        &mut self,
        lora_name: &str,
        lora_path: &str,
        data: LoRAAdapterData,
        load_inplace: bool,
    ) -> Result<LoRALoadResult, LoRAError> {
        let new_id = self.next_lora_int_id.max(1);
        let arc_data = Arc::new(data);
        let old_id = if load_inplace {
            self.adapters
                .get(lora_name)
                .map(|old| old.request.lora_int_id)
        } else {
            None
        };

        self.cache.insert_cpu(new_id, arc_data.clone())?;
        let committed_id = self.alloc_lora_int_id();
        debug_assert_eq!(committed_id, new_id);
        if let Some(oid) = old_id {
            self.cache.retire_adapter(oid);
            self.id_to_data.remove(&oid);
            self.id_to_name.remove(&oid);
        }

        let req = LoRARequest {
            lora_name: lora_name.to_string(),
            lora_int_id: new_id,
            lora_path: lora_path.to_string(),
        };
        self.id_to_data.insert(new_id, arc_data);
        self.id_to_name.insert(new_id, lora_name.to_string());
        self.adapters.insert(
            lora_name.to_string(),
            RegisteredLoRA {
                request: req.clone(),
                created: Self::now_unix_secs(),
            },
        );
        Ok(LoRALoadResult {
            request: req,
            invalidated_old_lora_int_id: old_id,
        })
    }

    fn validate_load_args(&self, lora_name: &str, load_inplace: bool) -> Result<(), LoRAError> {
        self.ensure_enabled()?;
        let trimmed = lora_name.trim();
        if trimmed.is_empty() {
            return Err(LoRAError::InvalidRequest(
                "lora_name must not be empty".to_string(),
            ));
        }
        if trimmed == self.base_model_name || trimmed == "default" {
            return Err(LoRAError::InvalidRequest(format!(
                "lora_name '{}' conflicts with base model name",
                trimmed
            )));
        }
        if !load_inplace && self.adapters.contains_key(trimmed) {
            return Err(LoRAError::InvalidRequest(format!(
                "LoRA adapter '{}' is already loaded; pass load_inplace=true to replace it",
                trimmed
            )));
        }
        Ok(())
    }

    /// Hot-load a PEFT LoRA adapter directory from disk (`.safetensors` or `.bin`/`.pt`, zero Python, #226, #231).
    pub fn load_adapter(
        &mut self,
        lora_name: &str,
        lora_path: &Path,
        load_inplace: bool,
    ) -> Result<LoRALoadResult, LoRAError> {
        self.validate_load_args(lora_name, load_inplace)?;
        let peft_cfg = PeftAdapterConfig::from_dir(lora_path)?;
        peft_cfg.validate(self.config.max_lora_rank)?;
        let raw_tensors = read_disk_adapter_tensors(lora_path)?;
        let data = assemble_lora_adapter(peft_cfg, raw_tensors, &self.text_config, &self.config)?;
        self.register_loaded_adapter(
            lora_name.trim(),
            &lora_path.to_string_lossy(),
            data,
            load_inplace,
        )
    }

    /// Zero-disk-I/O in-memory RLVR weight sync (#229) with atomic `load_inplace` ID rotation.
    pub fn load_adapter_in_memory(
        &mut self,
        lora_name: &str,
        source_label: &str,
        payload: InMemoryLoRAPayload,
        load_inplace: bool,
    ) -> Result<LoRALoadResult, LoRAError> {
        self.validate_load_args(lora_name, load_inplace)?;
        let (peft_cfg, raw_tensors) = match payload {
            InMemoryLoRAPayload::SafetensorsBytes {
                config_json,
                config,
                safetensors_bytes,
            } => {
                let cfg = match (config, config_json) {
                    (Some(c), _) => c,
                    (None, Some(bytes)) => {
                        let s = std::str::from_utf8(&bytes).map_err(|e| {
                            LoRAError::InvalidConfig(format!("invalid UTF-8 adapter_config: {}", e))
                        })?;
                        PeftAdapterConfig::from_json_str(s)?
                    }
                    (None, None) => {
                        return Err(LoRAError::InvalidConfig(
                            "in-memory LoRA payload missing adapter_config".to_string(),
                        ))
                    }
                };
                cfg.validate(self.config.max_lora_rank)?;
                let tensors = parse_safetensors_slice(&safetensors_bytes)?;
                (cfg, tensors)
            }
            InMemoryLoRAPayload::TensorMap { config, tensors } => {
                config.validate(self.config.max_lora_rank)?;
                (config, tensors)
            }
        };
        let data = assemble_lora_adapter(peft_cfg, raw_tensors, &self.text_config, &self.config)?;
        self.register_loaded_adapter(lora_name.trim(), source_label, data, load_inplace)
    }

    /// Unload a registered LoRA adapter (#226). Returns its retired `lora_int_id` for APC invalidation (#232).
    pub fn unload_adapter(&mut self, lora_name: &str) -> Result<u32, LoRAError> {
        self.ensure_enabled()?;
        let trimmed = lora_name.trim();
        let Some(reg) = self.adapters.remove(trimmed) else {
            return Err(LoRAError::NotFound(format!(
                "LoRA adapter '{}' not found",
                trimmed
            )));
        };
        let old_id = reg.request.lora_int_id;
        self.id_to_data.remove(&old_id);
        self.id_to_name.remove(&old_id);
        self.cache.retire_adapter(old_id);
        Ok(old_id)
    }

    /// Resolve a request's `model` field (#225):
    /// - Returns `Ok(None)` for the base model (`base_model_name` or `"default"`).
    /// - Returns `Ok(Some(LoRARequest))` for a loaded adapter.
    /// - Returns `Err(LoRAError::NotFound)` for any unknown model/adapter.
    pub fn resolve_model(&self, model_name: &str) -> Result<Option<LoRARequest>, LoRAError> {
        let trimmed = model_name.trim();
        if trimmed == self.base_model_name || trimmed == "default" {
            return Ok(None);
        }
        if self.config.enable_lora {
            if let Some(reg) = self.adapters.get(trimmed) {
                return Ok(Some(reg.request.clone()));
            }
        }
        Err(LoRAError::NotFound(format!(
            "Model '{}' not found",
            model_name
        )))
    }

    pub fn adapter_name_for_id(&self, lora_int_id: u32) -> Option<&str> {
        self.id_to_name.get(&lora_int_id).map(|s| s.as_str())
    }

    pub fn get_adapter_data(&self, lora_int_id: u32) -> Option<Arc<LoRAAdapterData>> {
        self.id_to_data.get(&lora_int_id).cloned()
    }

    pub fn list_models(&self) -> Vec<LoRAModelEntry> {
        self.adapters
            .values()
            .map(|reg| LoRAModelEntry {
                id: reg.request.lora_name.clone(),
                object: "model".to_string(),
                created: reg.created,
                owned_by: "spark_plug-lora".to_string(),
                root: self.base_model_name.clone(),
                parent: Some(self.base_model_name.clone()),
                lora_int_id: reg.request.lora_int_id,
            })
            .collect()
    }

    pub fn get_model(&self, model_id: &str) -> Option<LoRAModelEntry> {
        let reg = self.adapters.get(model_id.trim())?;
        Some(LoRAModelEntry {
            id: reg.request.lora_name.clone(),
            object: "model".to_string(),
            created: reg.created,
            owned_by: "spark_plug-lora".to_string(),
            root: self.base_model_name.clone(),
            parent: Some(self.base_model_name.clone()),
            lora_int_id: reg.request.lora_int_id,
        })
    }

    pub fn pin_batch(&mut self, lora_int_ids: &[u32]) -> Result<HashMap<u32, usize>, LoRAError> {
        self.cache.pin_batch(lora_int_ids, &self.id_to_data)
    }

    pub fn unpin_batch(&mut self, lora_int_ids: &[u32]) {
        self.cache.unpin_batch(lora_int_ids);
    }

    pub fn cache_stats(&self) -> LoRACacheStats {
        self.cache.stats()
    }

    pub fn metrics_snapshot(
        &self,
        running_lora_ids: &[u32],
        waiting_lora_ids: &[u32],
    ) -> LoRAMetricsSnapshot {
        let map_names = |ids: &[u32]| -> Vec<String> {
            let mut set = std::collections::BTreeSet::new();
            for &id in ids {
                if id != 0 {
                    let name = self
                        .id_to_name
                        .get(&id)
                        .cloned()
                        .unwrap_or_else(|| format!("lora_{}", id));
                    set.insert(name);
                }
            }
            set.into_iter().collect()
        };
        let cs = self.cache.stats();
        LoRAMetricsSnapshot {
            running_lora_adapters: map_names(running_lora_ids),
            waiting_lora_adapters: map_names(waiting_lora_ids),
            max_lora: self.config.max_loras,
            loaded_loras: self.adapters.len(),
            gpu_resident_loras: cs.gpu_slots_used,
            cpu_resident_loras: cs.cpu_slots_used,
        }
    }
}

// ============================================================================
// Punica Batch Plan & Exact CPU Reference Kernels (#224, #227, #228, #231)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PunicaBatchPlan {
    pub num_tokens: usize,
    pub token_lora_slots: Vec<i32>,
    pub seg_indptr: Vec<i32>,
    pub seg_lora_slots: Vec<i32>,
    pub has_active_lora: bool,
}

impl PunicaBatchPlan {
    /// Build a Punica BGMV + segmented SGMV dispatch plan from per-token `lora_int_id`s.
    /// Base tokens (`0`) and unmapped IDs map to `-1` (no-op).
    pub fn from_token_lora_ids(
        token_lora_int_ids: &[u32],
        id_to_slot: &HashMap<u32, usize>,
    ) -> Self {
        let mut token_lora_slots = Vec::with_capacity(token_lora_int_ids.len());
        let mut seg_indptr = vec![0i32];
        let mut seg_lora_slots = Vec::new();
        let mut has_active_lora = false;

        for (idx, &lid) in token_lora_int_ids.iter().enumerate() {
            let slot = if lid == 0 {
                -1
            } else {
                id_to_slot.get(&lid).map_or(-1, |&s| s as i32)
            };
            if slot >= 0 {
                has_active_lora = true;
            }
            token_lora_slots.push(slot);
            if idx == 0 {
                seg_lora_slots.push(slot);
            } else if *seg_lora_slots.last().unwrap() != slot {
                seg_indptr.push(idx as i32);
                seg_lora_slots.push(slot);
            }
        }
        if !token_lora_int_ids.is_empty() {
            seg_indptr.push(token_lora_int_ids.len() as i32);
        }

        Self {
            num_tokens: token_lora_int_ids.len(),
            token_lora_slots,
            seg_indptr,
            seg_lora_slots,
            has_active_lora,
        }
    }
}

/// Exact DoRA effective row scale: `m[o] / ||W_base[o, :] + scale * (B @ A)[o, :]||_2` (#231).
pub fn compute_dora_row_scales_f32(
    w_base_row_major: &[f32],
    a_mat: &[f32],
    b_mat: &[f32],
    magnitude: &[f32],
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    scale: f32,
) -> Vec<f32> {
    let mut scales = vec![1.0f32; out_dim];
    for o in 0..out_dim {
        let mut norm_sq = 0.0f64;
        let w_row = &w_base_row_major[o * in_dim..(o + 1) * in_dim];
        let b_row = &b_mat[o * rank..(o + 1) * rank];
        for i in 0..in_dim {
            let mut ba = 0.0f64;
            for k in 0..rank {
                ba += (b_row[k] as f64) * (a_mat[k * in_dim + i] as f64);
            }
            let eff = (w_row[i] as f64) + (scale as f64) * ba;
            norm_sq += eff * eff;
        }
        let norm = norm_sq.sqrt().max(1e-12);
        scales[o] = ((magnitude[o] as f64) / norm) as f32;
    }
    scales
}

/// CPU reference Punica BGMV (`y_inout += scale * x @ A^T @ B^T`, with optional DoRA scaling, #224).
#[allow(clippy::too_many_arguments)]
pub fn punica_bgmv_cpu_f32(
    x: &[f32],
    a_slots: &[Option<&[f32]>],
    b_slots: &[Option<&[f32]>],
    dora_scale_slots: &[Option<&[f32]>],
    token_lora_slots: &[i32],
    lora_ranks: &[usize],
    lora_scales: &[f32],
    in_dim: usize,
    out_dim: usize,
    add_to_output: bool,
    y_inout: &mut [f32],
) {
    let num_tokens = token_lora_slots.len();
    for t in 0..num_tokens {
        let slot = token_lora_slots[t];
        if slot < 0 {
            if !add_to_output {
                y_inout[t * out_dim..(t + 1) * out_dim].fill(0.0);
            }
            continue;
        }
        let s = slot as usize;
        let r = lora_ranks.get(s).copied().unwrap_or(0);
        let a_opt = a_slots.get(s).and_then(|v| *v);
        let b_opt = b_slots.get(s).and_then(|v| *v);
        if r == 0 || a_opt.is_none() || b_opt.is_none() {
            if !add_to_output {
                y_inout[t * out_dim..(t + 1) * out_dim].fill(0.0);
            }
            continue;
        }
        let a = a_opt.unwrap();
        let b = b_opt.unwrap();
        let scale = lora_scales.get(s).copied().unwrap_or(1.0);
        let dora_opt = dora_scale_slots.get(s).and_then(|v| *v);
        let x_row = &x[t * in_dim..(t + 1) * in_dim];

        let mut tmp = vec![0.0f32; r];
        for k in 0..r {
            let mut acc = 0.0f64;
            let a_row = &a[k * in_dim..(k + 1) * in_dim];
            for i in 0..in_dim {
                acc += (x_row[i] as f64) * (a_row[i] as f64);
            }
            tmp[k] = acc as f32;
        }

        for o in 0..out_dim {
            let b_row = &b[o * r..(o + 1) * r];
            let mut dot = 0.0f64;
            for k in 0..r {
                dot += (tmp[k] as f64) * (b_row[k] as f64);
            }
            let delta = scale * (dot as f32);
            let idx = t * out_dim + o;
            let y_base = if add_to_output { y_inout[idx] } else { 0.0 };
            let mut y_out = y_base + delta;
            if let Some(ds) = dora_opt {
                y_out *= ds[o];
            }
            y_inout[idx] = y_out;
        }
    }
}

/// CPU reference Punica SGMV over CSR segments (`seg_indptr`, `seg_lora_slots`, #224).
#[allow(clippy::too_many_arguments)]
pub fn punica_sgmv_cpu_f32(
    x: &[f32],
    a_slots: &[Option<&[f32]>],
    b_slots: &[Option<&[f32]>],
    dora_scale_slots: &[Option<&[f32]>],
    plan: &PunicaBatchPlan,
    lora_ranks: &[usize],
    lora_scales: &[f32],
    in_dim: usize,
    out_dim: usize,
    add_to_output: bool,
    y_inout: &mut [f32],
) {
    for seg in 0..plan.seg_lora_slots.len() {
        let start = plan.seg_indptr[seg] as usize;
        let end = plan.seg_indptr[seg + 1] as usize;
        let slot = plan.seg_lora_slots[seg];
        if slot < 0 {
            if !add_to_output {
                y_inout[start * out_dim..end * out_dim].fill(0.0);
            }
            continue;
        }
        let s = slot as usize;
        let r = lora_ranks.get(s).copied().unwrap_or(0);
        let a_opt = a_slots.get(s).and_then(|v| *v);
        let b_opt = b_slots.get(s).and_then(|v| *v);
        if r == 0 || a_opt.is_none() || b_opt.is_none() {
            if !add_to_output {
                y_inout[start * out_dim..end * out_dim].fill(0.0);
            }
            continue;
        }
        let a = a_opt.unwrap();
        let b = b_opt.unwrap();
        let scale = lora_scales.get(s).copied().unwrap_or(1.0);
        let dora_opt = dora_scale_slots.get(s).and_then(|v| *v);

        for t in start..end {
            let x_row = &x[t * in_dim..(t + 1) * in_dim];
            let mut tmp = vec![0.0f32; r];
            for k in 0..r {
                let mut acc = 0.0f64;
                let a_row = &a[k * in_dim..(k + 1) * in_dim];
                for i in 0..in_dim {
                    acc += (x_row[i] as f64) * (a_row[i] as f64);
                }
                tmp[k] = acc as f32;
            }
            for o in 0..out_dim {
                let b_row = &b[o * r..(o + 1) * r];
                let mut dot = 0.0f64;
                for k in 0..r {
                    dot += (tmp[k] as f64) * (b_row[k] as f64);
                }
                let delta = scale * (dot as f32);
                let idx = t * out_dim + o;
                let y_base = if add_to_output { y_inout[idx] } else { 0.0 };
                let mut y_out = y_base + delta;
                if let Some(ds) = dora_opt {
                    y_out *= ds[o];
                }
                y_inout[idx] = y_out;
            }
        }
    }
}

/// CPU reference MoE 3D expert LoRA (`w13` pre-activation when `topk_weights == None`,
/// or `w2` deterministic weighted reduction when `topk_weights == Some(...)`, #227).
#[allow(clippy::too_many_arguments)]
pub fn moe_lora_cpu_f32(
    x: &[f32],
    x_is_per_topk_slot: bool,
    a_slots: &[Option<&[f32]>],
    b_slots: &[Option<&[f32]>],
    dora_scale_slots: &[Option<&[f32]>],
    token_lora_slots: &[i32],
    topk_ids: &[i32],
    topk_weights: Option<&[f32]>,
    lora_ranks: &[usize],
    lora_scales: &[f32],
    num_experts: usize,
    top_k: usize,
    in_dim: usize,
    out_dim: usize,
    add_to_output: bool,
    y_inout: &mut [f32],
) {
    let num_tokens = token_lora_slots.len();
    for t in 0..num_tokens {
        let slot = token_lora_slots[t];
        if slot < 0 {
            if !add_to_output {
                if topk_weights.is_some() {
                    y_inout[t * out_dim..(t + 1) * out_dim].fill(0.0);
                } else {
                    y_inout[t * top_k * out_dim..(t + 1) * top_k * out_dim].fill(0.0);
                }
            }
            continue;
        }
        let s = slot as usize;
        let r = lora_ranks.get(s).copied().unwrap_or(0);
        let a_opt = a_slots.get(s).and_then(|v| *v);
        let b_opt = b_slots.get(s).and_then(|v| *v);
        if r == 0 || a_opt.is_none() || b_opt.is_none() {
            if !add_to_output {
                if topk_weights.is_some() {
                    y_inout[t * out_dim..(t + 1) * out_dim].fill(0.0);
                } else {
                    y_inout[t * top_k * out_dim..(t + 1) * top_k * out_dim].fill(0.0);
                }
            }
            continue;
        }
        let a = a_opt.unwrap();
        let b = b_opt.unwrap();
        let scale = lora_scales.get(s).copied().unwrap_or(1.0);
        let dora_opt = dora_scale_slots.get(s).and_then(|v| *v);

        if let Some(weights) = topk_weights {
            for o in 0..out_dim {
                let mut acc = 0.0f64;
                for sk in 0..top_k {
                    let tk = t * top_k + sk;
                    let eid = topk_ids[tk];
                    if eid < 0 || (eid as usize) >= num_experts {
                        continue;
                    }
                    let e = eid as usize;
                    let x_row_idx = if x_is_per_topk_slot { tk } else { t };
                    let x_row = &x[x_row_idx * in_dim..(x_row_idx + 1) * in_dim];
                    let mut tmp = vec![0.0f64; r];
                    for k in 0..r {
                        let a_off = (e * r + k) * in_dim;
                        let mut dot_a = 0.0f64;
                        for i in 0..in_dim {
                            dot_a += (x_row[i] as f64) * (a[a_off + i] as f64);
                        }
                        tmp[k] = dot_a;
                    }
                    let b_off = (e * out_dim + o) * r;
                    let mut dot_b = 0.0f64;
                    for k in 0..r {
                        dot_b += tmp[k] * (b[b_off + k] as f64);
                    }
                    let mut delta_s = (scale as f64) * dot_b;
                    if let Some(ds) = dora_opt {
                        delta_s *= ds[e * out_dim + o] as f64;
                    }
                    acc += (weights[tk] as f64) * delta_s;
                }
                let idx = t * out_dim + o;
                let base = if add_to_output { y_inout[idx] } else { 0.0 };
                y_inout[idx] = base + (acc as f32);
            }
        } else {
            for sk in 0..top_k {
                let tk = t * top_k + sk;
                let eid = topk_ids[tk];
                if eid < 0 || (eid as usize) >= num_experts {
                    if !add_to_output {
                        y_inout[tk * out_dim..(tk + 1) * out_dim].fill(0.0);
                    }
                    continue;
                }
                let e = eid as usize;
                let x_row_idx = if x_is_per_topk_slot { tk } else { t };
                let x_row = &x[x_row_idx * in_dim..(x_row_idx + 1) * in_dim];
                let mut tmp = vec![0.0f64; r];
                for k in 0..r {
                    let a_off = (e * r + k) * in_dim;
                    let mut dot_a = 0.0f64;
                    for i in 0..in_dim {
                        dot_a += (x_row[i] as f64) * (a[a_off + i] as f64);
                    }
                    tmp[k] = dot_a;
                }
                for o in 0..out_dim {
                    let b_off = (e * out_dim + o) * r;
                    let mut dot_b = 0.0f64;
                    for k in 0..r {
                        dot_b += tmp[k] * (b[b_off + k] as f64);
                    }
                    let delta = scale * (dot_b as f32);
                    let idx = tk * out_dim + o;
                    let base = if add_to_output { y_inout[idx] } else { 0.0 };
                    let mut out = base + delta;
                    if let Some(ds) = dora_opt {
                        out *= ds[e * out_dim + o];
                    }
                    y_inout[idx] = out;
                }
            }
        }
    }
}

/// CPU reference LoRA embedding lookup delta (`hidden[t, :] += scale * B @ A[:, token_id]`, #228).
#[allow(clippy::too_many_arguments)]
pub fn lora_embed_add_cpu_f32(
    token_ids: &[i32],
    embed_a_slots: &[Option<&[f32]>],
    embed_b_slots: &[Option<&[f32]>],
    token_lora_slots: &[i32],
    lora_ranks: &[usize],
    lora_scales: &[f32],
    vocab_size: usize,
    hidden_size: usize,
    hidden_inout: &mut [f32],
) {
    for (t, &tok) in token_ids.iter().enumerate() {
        let slot = token_lora_slots[t];
        if slot < 0 || tok < 0 || (tok as usize) >= vocab_size {
            continue;
        }
        let s = slot as usize;
        let r = lora_ranks.get(s).copied().unwrap_or(0);
        let Some(a) = embed_a_slots.get(s).and_then(|v| *v) else {
            continue;
        };
        let Some(b) = embed_b_slots.get(s).and_then(|v| *v) else {
            continue;
        };
        if r == 0 {
            continue;
        }
        let scale = lora_scales.get(s).copied().unwrap_or(1.0);
        let tok_u = tok as usize;
        for h in 0..hidden_size {
            let mut dot = 0.0f64;
            for k in 0..r {
                dot += (a[k * vocab_size + tok_u] as f64) * (b[h * r + k] as f64);
            }
            hidden_inout[t * hidden_size + h] += scale * (dot as f32);
        }
    }
}

// ============================================================================
// Unit Tests (#223–#233)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;
    use uuid::Uuid;

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!("spark_plug-lora-test-{}", Uuid::new_v4()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn small_text_cfg() -> TextConfig {
        TextConfig {
            hidden_size: 8,
            num_hidden_layers: 4,
            vocab_size: 32,
            unpadded_vocab_size: 30,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 4,
            intermediate_size: 6,
            d_rel: 2,
            num_routed_experts: 4,
            num_experts_per_tok: 2,
            loop_config: Some(crate::inkling_engine::config::LoopConfig {
                core_start: 1,
                core_end: 3,
                num_passes: 2,
                gate_rank: 4,
                is_varloop: false,
            }),
            ..TextConfig::default()
        }
    }

    fn build_safetensors_bytes(entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut offset = 0u64;
        let mut hdr = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, dtype, shape, data) in entries {
            let end = offset + data.len() as u64;
            hdr.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end]
                }),
            );
            body.extend_from_slice(data);
            offset = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        while hdr_bytes.len() % 8 != 0 {
            hdr_bytes.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + body.len());
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr_bytes);
        out.extend_from_slice(&body);
        out
    }

    fn f16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    #[test]
    fn test_peft_adapter_config_rslora_patterns_and_errors() {
        let raw = r#"{
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": "thinkingmachines/Inkling-2-Mini",
            "r": 8,
            "lora_alpha": 16,
            "use_rslora": true,
            "use_dora": true,
            "rank_pattern": {"wq_du": 4, "layers.0.attn.wo_ud": 16},
            "alpha_pattern": {"wq_du": 8},
            "target_modules": ["wq_du", "wo_ud"],
            "bias": "none"
        }"#;
        let cfg = PeftAdapterConfig::from_json_str(raw).unwrap();
        cfg.validate(16).unwrap();
        assert_eq!(cfg.resolve_rank("model.llm.layers.0.attn.wq_du", None), 4);
        assert_eq!(cfg.resolve_rank("model.llm.layers.0.attn.wo_ud", None), 16);
        assert_eq!(cfg.resolve_rank("model.llm.layers.1.attn.wk_dv", None), 8);
        // rsLoRA scaling: alpha / sqrt(r)
        assert!((cfg.scaling_for("model.llm.layers.0.attn.wq_du", None) - 4.0).abs() < 1e-6);
        assert!((cfg.scaling_for("model.llm.layers.0.attn.wo_ud", None) - 4.0).abs() < 1e-6);

        assert_eq!(cfg.validate(8).unwrap_err().http_status_code(), 400);

        let zero_rank = PeftAdapterConfig::from_json_str(r#"{"peft_type":"LORA","r":0}"#).unwrap();
        assert_eq!(zero_rank.validate(16).unwrap_err().http_status_code(), 400);

        assert_eq!(
            PeftAdapterConfig::from_json_str("{not json")
                .unwrap_err()
                .http_status_code(),
            400
        );
    }

    #[test]
    fn test_lora_key_normalization_inkling_hf_and_megatron() {
        let cases = [
            (
                "base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight",
                Some(0),
                LoRAProjection::AttnQ,
                LoRATensorRole::LoraA,
            ),
            (
                "base_model.model.model.language_model.layers.2.self_attn.q_proj.lora_B.default.weight",
                Some(2),
                LoRAProjection::AttnQ,
                LoRATensorRole::LoraB,
            ),
            (
                "model.language_model.layers.1.self_attn.o_proj.gate_proj.lora_A.weight",
                Some(1),
                LoRAProjection::AttnGate,
                LoRATensorRole::LoraA,
            ),
            (
                "model.language_model.layers.1.self_attn.o_proj.lora_B.weight",
                Some(1),
                LoRAProjection::AttnO,
                LoRATensorRole::LoraB,
            ),
            (
                "model.language_model.layers.3.self_attn.relative_position_bias.linear.lora_A.weight",
                Some(3),
                LoRAProjection::AttnR,
                LoRATensorRole::LoraA,
            ),
            (
                "model.language_model.layers.3.self_attn.sink_proj.lora_magnitude_vector",
                Some(3),
                LoRAProjection::AttnSink,
                LoRATensorRole::LoraMagnitude,
            ),
            (
                "model.llm.layers.6.controllers.attn.down_weight.lora_A.weight",
                Some(6),
                LoRAProjection::CtrlAttnDown,
                LoRATensorRole::LoraA,
            ),
            (
                "model.language_model.layers.7.mlp_message_gate.message_gate_proj.lora_B.weight",
                Some(7),
                LoRAProjection::CtrlMlpGain,
                LoRATensorRole::LoraB,
            ),
            (
                "model.language_model.layers.8.v_message_gate.forget_gate_proj.lora_A.weight",
                Some(8),
                LoRAProjection::CtrlVForget,
                LoRATensorRole::LoraA,
            ),
            (
                "decoder.layers.5.mlp.experts.linear_fc1.lora_A.weight",
                Some(5),
                LoRAProjection::MoeExpertsW13,
                LoRATensorRole::LoraA,
            ),
            (
                "decoder.layers.5.mlp.experts.linear_fc2.lora_B.weight",
                Some(5),
                LoRAProjection::MoeExpertsW2,
                LoRATensorRole::LoraB,
            ),
            (
                "model.llm.layers.4.mlp.gate.lora_A.weight",
                Some(4),
                LoRAProjection::MoeGate,
                LoRATensorRole::LoraA,
            ),
            (
                "base_model.model.model.embed_tokens.lora_embedding_A",
                None,
                LoRAProjection::Embed,
                LoRATensorRole::LoraEmbeddingA,
            ),
            (
                "lm_head.lora_B.bias",
                None,
                LoRAProjection::Unembed,
                LoRATensorRole::LoraBias,
            ),
        ];

        for (raw, exp_layer, exp_proj, exp_role) in cases {
            let (mk, role, _) = parse_peft_tensor_name(raw)
                .unwrap_or_else(|| panic!("failed to normalize '{}'", raw));
            assert_eq!(mk.layer, exp_layer, "layer mismatch for {}", raw);
            assert_eq!(mk.projection, exp_proj, "proj mismatch for {}", raw);
            assert_eq!(role, exp_role, "role mismatch for {}", raw);
        }
    }

    #[test]
    fn test_lora_manager_disk_load_unload_errors_and_pytorch_bin() {
        let tmp = TempDirGuard::new();
        let text_cfg = small_text_cfg();

        // 1. Disabled --enable-lora rejects load/unload with 400.
        let mut disabled_mgr = LoRAManager::new(
            LoRAConfig::default(),
            text_cfg.clone(),
            "Inkling-2-Mini",
        )
        .unwrap();
        let dis_err = disabled_mgr.load_adapter("a", &tmp.0, false).unwrap_err();
        assert_eq!(dis_err.http_status_code(), 400);
        assert_eq!(
            dis_err.to_engine_error(),
            EngineError::invalid_request(
                "LoRA support is not enabled; start server with --enable-lora"
            )
            .with_param("lora_name")
            .with_code("lora_disabled")
        );

        // 2. Write a valid F16 safetensors adapter (rank=2, with AttnQ + DoRA + MoE w13/w2).
        let adir = tmp.0.join("adapter_a");
        fs::create_dir_all(&adir).unwrap();
        fs::write(
            adir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"use_dora":true,"use_rslora":false}"#,
        )
        .unwrap();
        let st_bytes = build_safetensors_bytes(&[
            (
                "base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight",
                "F16",
                vec![2, 8],
                f16_bytes(&vec![1.0; 16]),
            ),
            (
                "base_model.model.model.llm.layers.0.attn.wq_du.lora_B.weight",
                "F16",
                vec![8, 2],
                f16_bytes(&vec![0.25; 16]),
            ),
            (
                "base_model.model.model.llm.layers.0.attn.wq_du.lora_magnitude_vector",
                "F16",
                vec![8],
                f16_bytes(&vec![1.0; 8]),
            ),
            (
                "model.llm.layers.0.mlp.experts.w13_weight.lora_A.weight",
                "F16",
                vec![4, 2, 8],
                f16_bytes(&vec![0.5; 4 * 2 * 8]),
            ),
            (
                "model.llm.layers.0.mlp.experts.w13_weight.lora_B.weight",
                "F16",
                vec![4, 12, 2],
                f16_bytes(&vec![0.1; 4 * 12 * 2]),
            ),
        ]);
        fs::write(adir.join("adapter_model.safetensors"), st_bytes).unwrap();

        let mut mgr = LoRAManager::new(
            LoRAConfig {
                enable_lora: true,
                max_loras: 2,
                max_lora_rank: 4,
                max_cpu_loras: Some(3),
                lora_dtype: LoRADtype::Auto,
                ..Default::default()
            },
            text_cfg.clone(),
            "Inkling-2-Mini",
        )
        .unwrap();

        let res = mgr.load_adapter("sec_a", &adir, false).unwrap();
        assert_eq!(res.request.lora_int_id, 1);
        assert_eq!(res.invalidated_old_lora_int_id, None);
        assert_eq!(
            mgr.resolve_model("Inkling-2-Mini").unwrap(),
            None,
            "base model resolves to None"
        );
        assert_eq!(
            mgr.resolve_model("sec_a").unwrap().unwrap().lora_int_id,
            1
        );
        let listed = mgr.list_models();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].parent.as_deref(), Some("Inkling-2-Mini"));
        assert_eq!(listed[0].owned_by, "spark_plug-lora");
        assert!(mgr.get_model("sec_a").is_some());

        // Duplicate load without load_inplace -> 400
        assert_eq!(
            mgr.load_adapter("sec_a", &adir, false)
                .unwrap_err()
                .http_status_code(),
            400
        );
        // Unload unknown -> 404
        assert_eq!(
            mgr.unload_adapter("unknown").unwrap_err().http_status_code(),
            404
        );
        // Missing weights dir -> 400
        let empty_cfg_dir = tmp.0.join("no_weights");
        fs::create_dir_all(&empty_cfg_dir).unwrap();
        fs::write(
            empty_cfg_dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
        )
        .unwrap();
        assert_eq!(
            mgr.load_adapter("bad_w", &empty_cfg_dir, false)
                .unwrap_err()
                .http_status_code(),
            400
        );

        // Unload sec_a -> 200 & removed from /v1/models
        assert_eq!(mgr.unload_adapter("sec_a").unwrap(), 1);
        assert!(mgr.list_models().is_empty());
        assert_eq!(
            mgr.resolve_model("sec_a").unwrap_err().http_status_code(),
            404
        );

        // 3. Pure-Rust PyTorch .bin ZIP+pickle load check (zero Python)
        let bin_dir = tmp.0.join("adapter_bin");
        fs::create_dir_all(&bin_dir).unwrap();
        fs::write(
            bin_dir.join("adapter_config.json"),
            r#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#,
        )
        .unwrap();
        // Build a minimal valid PyTorch ZIP archive (data.pkl + data/0 + data/1) for BF16 A=[2,8], B=[8,2]
        let a_bf16 = bf16_bytes(&vec![1.0; 16]);
        let b_bf16 = bf16_bytes(&vec![0.5; 16]);
        // Pickle protocol 2 dict:
        // MARK, STRING "layers.0.attn.wq_du.lora_A.weight", GLOBAL torch._utils._rebuild_tensor_v2,
        //   (BINPERSID ('storage', GLOBAL torch.BFloat16Storage, '0', 'cpu', 16), 0, (2, 8), (8, 1), False, {}), REDUCE,
        // ... SETITEMS
        let mut pkl: Vec<u8> = vec![0x80, 0x02, b'}', b'(']; // PROTO 2, EMPTY_DICT, MARK
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.push(b'X');
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_global = |buf: &mut Vec<u8>, m: &str, a: &str| {
            buf.push(b'c');
            buf.extend_from_slice(m.as_bytes());
            buf.push(b'\n');
            buf.extend_from_slice(a.as_bytes());
            buf.push(b'\n');
        };
        let push_tensor = |buf: &mut Vec<u8>, name: &str, skey: &str, r0: u8, r1: u8, st0: u8, st1: u8| {
            push_str(buf, name);
            push_global(buf, "torch._utils", "_rebuild_tensor_v2");
            buf.push(b'(');
            // storage tuple -> BINPERSID ('Q')
            buf.push(b'(');
            push_str(buf, "storage");
            push_global(buf, "torch", "BFloat16Storage");
            push_str(buf, skey);
            push_str(buf, "cpu");
            buf.extend_from_slice(&[b'K', 16, b't', b'Q']);
            // storage_offset = 0
            buf.extend_from_slice(&[b'K', 0]);
            // size tuple
            buf.extend_from_slice(&[b'K', r0, b'K', r1, 0x86]);
            // stride tuple
            buf.extend_from_slice(&[b'K', st0, b'K', st1, 0x86]);
            // requires_grad = False, backward_hooks = {}
            buf.extend_from_slice(&[0x89, b'}', b't', b'R']);
        };
        push_tensor(&mut pkl, "model.llm.layers.0.attn.wq_du.lora_A.weight", "0", 2, 8, 8, 1);
        push_tensor(&mut pkl, "model.llm.layers.0.attn.wq_du.lora_B.weight", "1", 8, 2, 2, 1);
        pkl.extend_from_slice(&[b'u', b'.']); // SETITEMS, STOP

        let bin_file = fs::File::create(bin_dir.join("adapter_model.bin")).unwrap();
        let mut zipw = zip::ZipWriter::new(bin_file);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zipw.start_file("archive/data.pkl", opts).unwrap();
        zipw.write_all(&pkl).unwrap();
        zipw.start_file("archive/data/0", opts).unwrap();
        zipw.write_all(&a_bf16).unwrap();
        zipw.start_file("archive/data/1", opts).unwrap();
        zipw.write_all(&b_bf16).unwrap();
        zipw.finish().unwrap();

        let bin_res = mgr.load_adapter("sec_bin", &bin_dir, false).unwrap();
        assert_eq!(bin_res.request.lora_int_id, 2);
    }

    #[test]
    fn test_lora_manager_in_memory_payload_and_monotonic_id_rotation() {
        let text_cfg = small_text_cfg();
        let mut mgr = LoRAManager::new(
            LoRAConfig {
                enable_lora: true,
                max_loras: 2,
                max_lora_rank: 4,
                ..Default::default()
            },
            text_cfg,
            "Inkling-2-Mini",
        )
        .unwrap();

        let st_bytes = build_safetensors_bytes(&[
            (
                "model.llm.layers.0.attn.wq_du.lora_A.weight",
                "F16",
                vec![2, 8],
                f16_bytes(&vec![1.0; 16]),
            ),
            (
                "model.llm.layers.0.attn.wq_du.lora_B.weight",
                "F16",
                vec![8, 2],
                f16_bytes(&vec![0.0; 16]),
            ),
        ]);
        let r1 = mgr
            .load_adapter_in_memory(
                "rlvr_policy",
                "mem://step1",
                InMemoryLoRAPayload::SafetensorsBytes {
                    config_json: Some(br#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#.to_vec()),
                    config: None,
                    safetensors_bytes: st_bytes,
                },
                false,
            )
            .unwrap();
        assert_eq!(r1.request.lora_int_id, 1);
        assert_eq!(r1.invalidated_old_lora_int_id, None);

        // In-place RLVR sync via TensorMap with 2D shared-expert MoE broadcast -> rotates ID 1 -> 2
        let mut tmap = HashMap::new();
        tmap.insert(
            "decoder.layers.0.mlp.experts.linear_fc1.lora_A.weight".to_string(),
            InMemoryLoRATensor {
                dtype: WeightDtype::F32,
                shape: vec![2, 8],
                data: vec![0u8; 2 * 8 * 4],
            },
        );
        tmap.insert(
            "decoder.layers.0.mlp.experts.linear_fc1.lora_B.weight".to_string(),
            InMemoryLoRATensor {
                dtype: WeightDtype::F32,
                shape: vec![12, 2],
                data: vec![0u8; 12 * 2 * 4],
            },
        );
        let r2 = mgr
            .load_adapter_in_memory(
                "rlvr_policy",
                "mem://step2",
                InMemoryLoRAPayload::TensorMap {
                    config: PeftAdapterConfig {
                        r: 2,
                        lora_alpha: 4.0,
                        ..Default::default()
                    },
                    tensors: tmap,
                },
                true,
            )
            .unwrap();
        assert_eq!(r2.request.lora_int_id, 2);
        assert_eq!(r2.invalidated_old_lora_int_id, Some(1));
        assert!(mgr.get_adapter_data(1).is_none());
        let d2 = mgr.get_adapter_data(2).unwrap();
        let w13_pair = d2
            .modules
            .get(&LoRAModuleKey {
                layer: Some(0),
                projection: LoRAProjection::MoeExpertsW13,
            })
            .unwrap();
        assert_eq!(w13_pair.num_experts, Some(4));
        assert_eq!(w13_pair.lora_a.len(), 4 * 2 * 8 * 2); // broadcast to 4 experts in BF16
    }

    #[test]
    fn test_lora_cache_manager_gpu_cpu_lru_pinning_and_deferred_retirement() {
        let mk_data = || {
            Arc::new(LoRAAdapterData {
                config: PeftAdapterConfig {
                    r: 2,
                    lora_alpha: 4.0,
                    ..Default::default()
                },
                target_dtype: WeightDtype::BF16,
                max_rank_used: 2,
                modules: BTreeMap::new(),
            })
        };
        let mut backing = HashMap::new();
        backing.insert(1, mk_data());
        backing.insert(2, mk_data());
        backing.insert(3, mk_data());

        let mut cache = LoRACacheManager::new(2, 3);
        cache.insert_cpu(1, backing[&1].clone()).unwrap();
        cache.insert_cpu(2, backing[&2].clone()).unwrap();
        cache.insert_cpu(3, backing[&3].clone()).unwrap();

        let slots_12 = cache.pin_batch(&[0, 1, 2, 1], &backing).unwrap();
        assert_eq!(slots_12.len(), 2);
        assert!(cache.is_gpu_resident(1) && cache.is_gpu_resident(2));
        assert_eq!(cache.pin_count(1), 1);
        assert_eq!(cache.pin_count(2), 1);

        // Cannot pin 3 concurrent adapters when max_loras=2
        assert_eq!(
            cache.pin_batch(&[1, 2, 3], &backing).unwrap_err().http_status_code(),
            503
        );
        // Existing pins remain intact after rollback
        assert_eq!(cache.pin_count(1), 1);
        assert_eq!(cache.pin_count(2), 1);

        // Retire 2 while pinned -> stays GPU-resident until unpinned!
        cache.retire_adapter(2);
        assert!(cache.is_gpu_resident(2));
        cache.unpin_batch(&[1, 2]);
        assert!(!cache.is_gpu_resident(2));
        assert!(!cache.is_cpu_resident(2));

        // Pin [3], then touch [1] -> [3] gets evicted to CPU when [1] & [4] fill GPU.
        let _ = cache.pin_batch(&[3], &backing).unwrap();
        cache.unpin_batch(&[3]);
        backing.insert(4, mk_data());
        cache.insert_cpu(4, backing[&4].clone()).unwrap();
        let _ = cache.pin_batch(&[1, 4], &backing).unwrap();
        assert!(cache.is_gpu_resident(1));
        assert!(cache.is_gpu_resident(4));
        assert!(!cache.is_gpu_resident(3));
        assert!(cache.is_cpu_resident(3));
    }

    #[test]
    fn test_punica_sgmv_bgmv_moe_embed_dora_cpu_parity_and_zero_b() {
        // Mixed batch of 4 tokens:
        // t0: base (0 -> slot -1)
        // t1: LoRA 1 (slot 0, non-zero)
        // t2: LoRA 1 (slot 0, contiguous segment)
        // t3: LoRA 2 (slot 1, zero-B -> bit-identical to base!)
        let mut id_to_slot = HashMap::new();
        id_to_slot.insert(1u32, 0usize);
        id_to_slot.insert(2u32, 1usize);
        let plan = PunicaBatchPlan::from_token_lora_ids(&[0, 1, 1, 2], &id_to_slot);
        assert_eq!(plan.token_lora_slots, vec![-1, 0, 0, 1]);
        assert_eq!(plan.seg_indptr, vec![0, 1, 3, 4]);
        assert_eq!(plan.seg_lora_slots, vec![-1, 0, 1]);
        assert!(plan.has_active_lora);

        let in_dim = 4;
        let out_dim = 3;
        let x = vec![
            1.0f32, -2.0, 0.5, 1.5, // t0
            0.25, 1.0, -1.5, 2.0, // t1
            -0.5, 0.75, 1.25, -1.0, // t2
            2.0, -1.0, 0.25, 0.5, // t3
        ];
        let w_base = vec![
            0.5f32, -0.2, 0.1, 0.4, // o0
            -0.3, 0.8, 0.2, -0.1, // o1
            0.25, 0.1, -0.6, 0.7, // o2
        ];
        let mut y_base = vec![0.0f32; 4 * out_dim];
        for t in 0..4 {
            for o in 0..out_dim {
                let mut s = 0.0;
                for i in 0..in_dim {
                    s += w_base[o * in_dim + i] * x[t * in_dim + i];
                }
                y_base[t * out_dim + o] = s;
            }
        }

        let a1 = vec![
            0.3f32, -0.4, 0.2, 0.1, // r0
            -0.1, 0.5, 0.6, -0.2, // r1
        ];
        let b1 = vec![
            0.2f32, -0.3, // o0
            0.4, 0.1, // o1
            -0.5, 0.25, // o2
        ];
        let a2 = vec![1.0f32; 2 * in_dim];
        let b2 = vec![0.0f32; out_dim * 2];
        let mag1 = vec![1.2f32, 0.8, 1.5];
        let scale1 = 1.5f32;
        let dora1 = compute_dora_row_scales_f32(&w_base, &a1, &b1, &mag1, out_dim, in_dim, 2, scale1);

        let mut y_bgmv = y_base.clone();
        let mut y_sgmv = y_base.clone();
        punica_bgmv_cpu_f32(
            &x,
            &[Some(&a1), Some(&a2)],
            &[Some(&b1), Some(&b2)],
            &[Some(&dora1), None],
            &plan.token_lora_slots,
            &[2, 2],
            &[scale1, 2.0],
            in_dim,
            out_dim,
            true,
            &mut y_bgmv,
        );
        punica_sgmv_cpu_f32(
            &x,
            &[Some(&a1), Some(&a2)],
            &[Some(&b1), Some(&b2)],
            &[Some(&dora1), None],
            &plan,
            &[2, 2],
            &[scale1, 2.0],
            in_dim,
            out_dim,
            true,
            &mut y_sgmv,
        );
        // SGMV == BGMV parity
        for (g, s) in y_bgmv.iter().zip(y_sgmv.iter()) {
            assert!((g - s).abs() < 1e-6);
        }
        // Base token t0 and zero-B token t3 match y_base bit-for-bit!
        assert_eq!(&y_bgmv[0..out_dim], &y_base[0..out_dim]);
        assert_eq!(&y_bgmv[3 * out_dim..4 * out_dim], &y_base[3 * out_dim..4 * out_dim]);

        // Verify DoRA tokens t1, t2 match materialized W_eff @ x
        for t in 1..=2 {
            for o in 0..out_dim {
                let mut w_eff = vec![0.0f32; in_dim];
                let mut norm_sq = 0.0f32;
                for i in 0..in_dim {
                    let ba = b1[o * 2] * a1[i] + b1[o * 2 + 1] * a1[in_dim + i];
                    w_eff[i] = w_base[o * in_dim + i] + scale1 * ba;
                    norm_sq += w_eff[i] * w_eff[i];
                }
                let norm = norm_sq.sqrt();
                let mut expected = 0.0f32;
                for i in 0..in_dim {
                    expected += (mag1[o] / norm) * w_eff[i] * x[t * in_dim + i];
                }
                assert!((y_bgmv[t * out_dim + o] - expected).abs() < 1e-5);
            }
        }

        // MoE w2 deterministic weighted reduction & embedding LoRA
        let topk_ids = vec![1i32, 0]; // 1 token, top_k=2
        let topk_w = vec![0.7f32, 0.3];
        // 2 experts, r=1, in=2, out=2
        let moe_a = vec![1.0f32, 2.0, -1.0, 0.5];
        let moe_b = vec![0.5f32, -0.25, 2.0, 1.0];
        let mut moe_y = vec![0.0f32; 2];
        moe_lora_cpu_f32(
            &[1.0f32, 3.0],
            false,
            &[Some(&moe_a)],
            &[Some(&moe_b)],
            &[None],
            &[0],
            &topk_ids,
            Some(&topk_w),
            &[1],
            &[2.0],
            2,
            2,
            2,
            2,
            false,
            &mut moe_y,
        );
        // expert 1: x=[1,3], a=[-1,0.5] => 0.5; b=[2,1] => [1, 0.5] * scale 2 * w 0.7 = [1.4, 0.7]
        // expert 0: x=[1,3], a=[1,2] => 7; b=[0.5,-0.25] => [3.5, -1.75] * scale 2 * w 0.3 = [2.1, -1.05]
        assert!((moe_y[0] - 3.5).abs() < 1e-5);
        assert!((moe_y[1] - (-0.35)).abs() < 1e-5);

        // Embedding LoRA: vocab=4, H=3, r=2
        let emb_a = vec![0.1f32, 0.2, 0.3, 0.4, -0.5, 0.6, 0.7, 0.8]; // [2, 4]
        let emb_b = vec![1.0f32, 2.0, 0.5, -1.0, 0.25, 0.5]; // [3, 2]
        let mut hidden = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        lora_embed_add_cpu_f32(
            &[2, 1],
            &[Some(&emb_a)],
            &[Some(&emb_b)],
            &[0, -1],
            &[2],
            &[2.0],
            4,
            3,
            &mut hidden,
        );
        // tok 2: a[:, 2] = [0.3, 0.7]; scale 2 * [1*0.3+2*0.7, ...] = 2*[1.7, -0.55, 0.425] = [3.4, -1.1, 0.85]
        assert!((hidden[0] - 4.4).abs() < 1e-5);
        assert!((hidden[1] - 0.9).abs() < 1e-5);
        assert!((hidden[2] - 3.85).abs() < 1e-5);
        // tok 1 has slot -1 -> untouched
        assert_eq!(&hidden[3..6], &[4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_moe_lora_cpu_add_to_output_false_zeros_skipped_tokens_and_experts() {
        // Weighted accum mode: t0=base(-1), t1=valid slot 0 but r=0, t2=valid slot 1 with missing B,
        // t3=valid slot 2 with all invalid expert IDs.
        let mut y_weighted = vec![9.0f32; 4 * 2];
        let a_dummy = vec![1.0f32; 2 * 1 * 2];
        let b_dummy = vec![1.0f32; 2 * 2 * 1];
        moe_lora_cpu_f32(
            &[1.0f32; 4 * 2],
            false,
            &[Some(&a_dummy), Some(&a_dummy), Some(&a_dummy)],
            &[Some(&b_dummy), None, Some(&b_dummy)],
            &[None, None, None],
            &[-1, 0, 1, 2],
            &[0, 1, 0, 1, 0, 1, -1, 99],
            Some(&[0.5f32; 8]),
            &[0, 1, 1],
            &[1.0, 1.0, 1.0],
            2,
            2,
            2,
            2,
            false,
            &mut y_weighted,
        );
        assert_eq!(y_weighted, vec![0.0f32; 8]);

        // Unreduced mode: t0=base(-1), t1=slot 0 (r=0), t2=slot 1 (eid0=invalid -1, eid1=valid 0)
        let mut y_unreduced = vec![7.5f32; 3 * 2 * 2];
        moe_lora_cpu_f32(
            &[1.0f32; 3 * 2],
            false,
            &[Some(&a_dummy), Some(&a_dummy)],
            &[Some(&b_dummy), Some(&b_dummy)],
            &[None, None],
            &[-1, 0, 1],
            &[0, 1, 0, 1, -1, 0],
            None,
            &[0, 1],
            &[1.0, 1.0],
            2,
            2,
            2,
            2,
            false,
            &mut y_unreduced,
        );
        // t0 (0..4) and t1 (4..8) and t2 sk=0 (8..10) must be 0.0; t2 sk=1 (10..12) is computed = [2.0, 2.0].
        assert_eq!(&y_unreduced[0..10], &[0.0f32; 10]);
        assert!((y_unreduced[10] - 2.0).abs() < 1e-6);
        assert!((y_unreduced[11] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_peft_lookup_pattern_dot_segment_boundary_and_multi_digit_layers() {
        let mut text_cfg = small_text_cfg();
        text_cfg.num_hidden_layers = 12;

        let cfg = PeftAdapterConfig::from_json_str(
            r#"{
                "peft_type": "LORA",
                "r": 8,
                "lora_alpha": 16,
                "rank_pattern": {"layers.1": 4, "gate": 2},
                "alpha_pattern": {"layers.1": 8, "gate": 4}
            }"#,
        )
        .unwrap();
        cfg.validate(16).unwrap();

        // "layers.1" matches layer 1, NOT layer 10 or 11.
        assert_eq!(cfg.resolve_rank("model.llm.layers.1.attn.wq_du", None), 4);
        assert_eq!(cfg.resolve_rank("model.llm.layers.10.attn.wq_du", None), 8);
        assert_eq!(cfg.resolve_rank("model.llm.layers.11.attn.wq_du", None), 8);
        assert!((cfg.resolve_alpha("model.llm.layers.10.attn.wq_du", None) - 16.0).abs() < 1e-6);

        // "gate" matches "mlp.gate" ONLY, NOT "attn.gate_attn" or "q_message_gate".
        assert_eq!(cfg.resolve_rank("model.llm.layers.2.mlp.gate", None), 2);
        assert_eq!(cfg.resolve_rank("model.llm.layers.2.attn.gate_attn", None), 8);
        assert_eq!(
            cfg.resolve_rank(
                "model.llm.layers.2.controllers.attn.down_weight",
                Some("model.language_model.layers.2.q_message_gate.down_proj")
            ),
            8
        );

        // Deterministic equal-length tie-breaking (suffix > infix, then lexicographical).
        let tie_cfg = PeftAdapterConfig::from_json_str(
            r#"{
                "peft_type": "LORA",
                "r": 8,
                "rank_pattern": {"layers.1": 4, "mlp.gate": 6}
            }"#,
        )
        .unwrap();
        // Both "layers.1" and "mlp.gate" have length 8, but "mlp.gate" is suffix > infix.
        assert_eq!(tie_cfg.resolve_rank("model.llm.layers.1.mlp.gate", None), 6);

        // End-to-end load with layer 1 (rank 4) and layer 10 (rank 8) succeeds cleanly.
        let mut mgr = LoRAManager::new(
            LoRAConfig {
                enable_lora: true,
                max_loras: 2,
                max_lora_rank: 16,
                ..Default::default()
            },
            text_cfg,
            "Inkling-2-Mini",
        )
        .unwrap();
        let st_bytes = build_safetensors_bytes(&[
            (
                "model.llm.layers.1.attn.wq_du.lora_A.weight",
                "F16",
                vec![4, 8],
                f16_bytes(&vec![0.1; 4 * 8]),
            ),
            (
                "model.llm.layers.1.attn.wq_du.lora_B.weight",
                "F16",
                vec![8, 4],
                f16_bytes(&vec![0.2; 8 * 4]),
            ),
            (
                "model.llm.layers.10.attn.wq_du.lora_A.weight",
                "F16",
                vec![8, 8],
                f16_bytes(&vec![0.1; 8 * 8]),
            ),
            (
                "model.llm.layers.10.attn.wq_du.lora_B.weight",
                "F16",
                vec![8, 8],
                f16_bytes(&vec![0.2; 8 * 8]),
            ),
        ]);
        let res = mgr
            .load_adapter_in_memory(
                "multi_digit",
                "mem://multi_digit",
                InMemoryLoRAPayload::SafetensorsBytes {
                    config_json: None,
                    config: Some(cfg),
                    safetensors_bytes: st_bytes,
                },
                false,
            )
            .unwrap();
        let loaded = mgr.get_adapter_data(res.request.lora_int_id).unwrap();
        assert_eq!(
            loaded.modules[&LoRAModuleKey {
                layer: Some(1),
                projection: LoRAProjection::AttnQ
            }]
            .rank,
            4
        );
        assert_eq!(
            loaded.modules[&LoRAModuleKey {
                layer: Some(10),
                projection: LoRAProjection::AttnQ
            }]
            .rank,
            8
        );
    }

    #[test]
    fn test_lora_key_normalization_hf_vlm_self_attn_and_raw_skyrl() {
        let cases = [
            (
                "base_model.model.model.language_model.embed_tokens.lora_embedding_A",
                None,
                LoRAProjection::Embed,
                LoRATensorRole::LoraEmbeddingA,
            ),
            (
                "base_model.model.model.language_model.lm_head.lora_A.weight",
                None,
                LoRAProjection::Unembed,
                LoRATensorRole::LoraA,
            ),
            (
                "model.llm.lm_head.lora_A.weight",
                None,
                LoRAProjection::Unembed,
                LoRATensorRole::LoraA,
            ),
            (
                "model.llm.layers.0.self_attn.wq_du.lora_A.weight",
                Some(0),
                LoRAProjection::AttnQ,
                LoRATensorRole::LoraA,
            ),
            (
                "model.llm.layers.0.self_attn.wk_dv.lora_A.weight",
                Some(0),
                LoRAProjection::AttnK,
                LoRATensorRole::LoraA,
            ),
            (
                "model.llm.layers.0.self_attn.wv_dv.lora_B.weight",
                Some(0),
                LoRAProjection::AttnV,
                LoRATensorRole::LoraB,
            ),
            (
                "model.llm.layers.0.self_attn.wr_du.lora_A.weight",
                Some(0),
                LoRAProjection::AttnR,
                LoRATensorRole::LoraA,
            ),
            (
                "model.llm.layers.0.self_attn.gate_attn.lora_B.weight",
                Some(0),
                LoRAProjection::AttnGate,
                LoRATensorRole::LoraB,
            ),
            (
                "model.llm.layers.0.self_attn.attn_sink_proj.lora_A.weight",
                Some(0),
                LoRAProjection::AttnSink,
                LoRATensorRole::LoraA,
            ),
            (
                "model.llm.layers.0.self_attn.wo_ud.lora_B.weight",
                Some(0),
                LoRAProjection::AttnO,
                LoRATensorRole::LoraB,
            ),
            (
                "decoder.layers.0.self_attention.linear_q.adapter.linear_in.weight",
                Some(0),
                LoRAProjection::AttnQ,
                LoRATensorRole::LoraA,
            ),
            (
                "decoder.layers.2.self_attention.linear_proj.adapter.linear_out.weight",
                Some(2),
                LoRAProjection::AttnO,
                LoRATensorRole::LoraB,
            ),
            (
                "decoder.layers.3.mlp.experts.linear_fc1.adapter.linear_in",
                Some(3),
                LoRAProjection::MoeExpertsW13,
                LoRATensorRole::LoraA,
            ),
            (
                "decoder.layers.3.mlp.experts.linear_fc2.adapter.linear_out",
                Some(3),
                LoRAProjection::MoeExpertsW2,
                LoRATensorRole::LoraB,
            ),
        ];

        for (raw, exp_layer, exp_proj, exp_role) in cases {
            let (mk, role, _) = parse_peft_tensor_name(raw)
                .unwrap_or_else(|| panic!("failed to normalize '{}'", raw));
            assert_eq!(mk.layer, exp_layer, "layer mismatch for {}", raw);
            assert_eq!(mk.projection, exp_proj, "proj mismatch for {}", raw);
            assert_eq!(role, exp_role, "role mismatch for {}", raw);
        }
    }

    #[test]
    fn test_register_loaded_adapter_does_not_burn_id_on_cache_exhausted() {
        let text_cfg = small_text_cfg();
        let mut mgr = LoRAManager::new(
            LoRAConfig {
                enable_lora: true,
                max_loras: 2,
                max_lora_rank: 4,
                max_cpu_loras: Some(2),
                ..Default::default()
            },
            text_cfg,
            "Inkling-2-Mini",
        )
        .unwrap();

        let mk_payload = || {
            let st_bytes = build_safetensors_bytes(&[
                (
                    "model.llm.layers.0.attn.wq_du.lora_A.weight",
                    "F16",
                    vec![2, 8],
                    f16_bytes(&vec![1.0; 16]),
                ),
                (
                    "model.llm.layers.0.attn.wq_du.lora_B.weight",
                    "F16",
                    vec![8, 2],
                    f16_bytes(&vec![0.0; 16]),
                ),
            ]);
            InMemoryLoRAPayload::SafetensorsBytes {
                config_json: Some(br#"{"peft_type":"LORA","r":2,"lora_alpha":4}"#.to_vec()),
                config: None,
                safetensors_bytes: st_bytes,
            }
        };

        let r1 = mgr
            .load_adapter_in_memory("a1", "mem://1", mk_payload(), false)
            .unwrap();
        let r2 = mgr
            .load_adapter_in_memory("a2", "mem://2", mk_payload(), false)
            .unwrap();
        assert_eq!(r1.request.lora_int_id, 1);
        assert_eq!(r2.request.lora_int_id, 2);

        // Pin both slots [1, 2] so all max_cpu_loras=2 slots are pinned.
        let backing = mgr.id_to_data.clone();
        mgr.cache.pin_batch(&[1, 2], &backing).unwrap();

        // Attempt in-place reload -> fails with 503 CacheExhausted, MUST NOT burn ID 3!
        let err = mgr
            .load_adapter_in_memory("a1", "mem://1_v2", mk_payload(), true)
            .unwrap_err();
        assert_eq!(err.http_status_code(), 503);

        // Unpin [1, 2] and retry -> gets ID 3 (not 4).
        mgr.cache.unpin_batch(&[1, 2]);
        let r3 = mgr
            .load_adapter_in_memory("a1", "mem://1_v2", mk_payload(), true)
            .unwrap();
        assert_eq!(r3.request.lora_int_id, 3);
        assert_eq!(r3.invalidated_old_lora_int_id, Some(1));
    }
}
