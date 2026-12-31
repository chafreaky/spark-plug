use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(i32),
    Multiple(Vec<i32>),
}

impl EosTokenId {
    pub fn to_vec(&self) -> Vec<i32> {
        let raw = match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        };
        let mut seen = HashSet::new();
        let mut out = Vec::with_capacity(raw.len());
        for id in raw {
            if seen.insert(id) {
                out.push(id);
            }
        }
        out
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    #[serde(default = "default_gate_rank")]
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

fn default_gate_rank() -> usize {
    64
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vocab")]
    pub vocab_size: usize,
    #[serde(default = "default_unpadded_vocab")]
    pub unpadded_vocab_size: usize,
    #[serde(default = "default_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_d_rel")]
    pub d_rel: usize,
    #[serde(default = "default_rel_extent")]
    pub rel_extent: usize,
    #[serde(alias = "k_conv", default = "default_sconv_kernel_size")]
    pub sconv_kernel_size: usize,
    #[serde(alias = "swa_window", alias = "sliding_window", default = "default_swa_window")]
    pub sliding_window_size: usize,
    #[serde(alias = "n_routed_experts", default = "default_experts")]
    pub num_routed_experts: usize,
    #[serde(default = "default_topk")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_block")]
    pub n_layers_per_attn_res_block: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_qk_l2_clip_threshold")]
    pub qk_l2_clip_threshold: f32,
    #[serde(default = "default_rel_l2_clip_threshold")]
    pub rel_l2_clip_threshold: f32,
    #[serde(default = "default_route_scale")]
    pub route_scale: f32,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub mlp_gate_softcap: Option<f32>,
    #[serde(default)]
    pub mlp_up_softcap: Option<f32>,
    #[serde(default = "default_log_scaling_n_floor")]
    pub log_scaling_n_floor: usize,
    #[serde(default = "default_log_scaling_alpha")]
    pub log_scaling_alpha: f32,
    #[serde(alias = "model_max_length", default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_kv_block_tokens")]
    pub kv_block_tokens: usize,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    #[serde(default)]
    pub loop_config: Option<LoopConfig>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
}

fn default_hidden_size() -> usize { 2304 }
fn default_num_hidden_layers() -> usize { 24 }
fn default_vocab() -> usize { 201024 }
fn default_unpadded_vocab() -> usize { 200058 }
fn default_heads() -> usize { 24 }
fn default_kv_heads() -> usize { 8 }
fn default_head_dim() -> usize { 128 }
fn default_intermediate_size() -> usize { 1152 }
fn default_d_rel() -> usize { 16 }
fn default_rel_extent() -> usize { 1024 }
fn default_sconv_kernel_size() -> usize { 4 }
fn default_swa_window() -> usize { 1024 }
fn default_experts() -> usize { 128 }
fn default_topk() -> usize { 8 }
fn default_block() -> usize { 6 }
fn default_rms_norm_eps() -> f32 { 1e-6 }
fn default_qk_l2_clip_threshold() -> f32 { 22.627417 }
fn default_rel_l2_clip_threshold() -> f32 { 8.0 }
fn default_route_scale() -> f32 { 8.0 }
fn default_log_scaling_n_floor() -> usize { 8192 }
fn default_log_scaling_alpha() -> f32 { 0.1 }
fn default_max_pos() -> usize { 1_048_576 }
fn default_kv_block_tokens() -> usize { 16 }

impl Default for TextConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            num_hidden_layers: default_num_hidden_layers(),
            vocab_size: default_vocab(),
            unpadded_vocab_size: default_unpadded_vocab(),
            num_attention_heads: default_heads(),
            num_key_value_heads: default_kv_heads(),
            head_dim: default_head_dim(),
            intermediate_size: default_intermediate_size(),
            d_rel: default_d_rel(),
            rel_extent: default_rel_extent(),
            sconv_kernel_size: default_sconv_kernel_size(),
            sliding_window_size: default_swa_window(),
            num_routed_experts: default_experts(),
            num_experts_per_tok: default_topk(),
            n_layers_per_attn_res_block: default_block(),
            rms_norm_eps: default_rms_norm_eps(),
            qk_l2_clip_threshold: default_qk_l2_clip_threshold(),
            rel_l2_clip_threshold: default_rel_l2_clip_threshold(),
            route_scale: default_route_scale(),
            final_logit_softcapping: Some(30.0),
            mlp_gate_softcap: Some(4.0),
            mlp_up_softcap: Some(25.0),
            log_scaling_n_floor: default_log_scaling_n_floor(),
            log_scaling_alpha: default_log_scaling_alpha(),
            max_position_embeddings: default_max_pos(),
            kv_block_tokens: default_kv_block_tokens(),
            eos_token_id: None,
            local_layer_ids: Vec::new(),
            loop_config: None,
            rope_theta: None,
            partial_rotary_factor: None,
            rope_scaling: None,
        }
    }
}

impl TextConfig {
    /// Returns true iff this text config explicitly configures RoPE (`#241`, `#143`).
    /// Inkling-2-Mini text layers use NoPE (`rope_theta = None`, `partial_rotary_factor = None`, `rope_scaling = None`).
    pub fn uses_rope(&self) -> bool {
        self.rope_theta.is_some()
            || self.partial_rotary_factor.is_some()
            || self.rope_scaling.is_some()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MtpConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_mtp_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_mtp_intermediate")]
    pub intermediate_size: usize,
    #[serde(alias = "model_max_length", default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_mtp_local_layers")]
    pub local_layer_ids: Vec<usize>,
    #[serde(alias = "swa_window", alias = "sliding_window", default = "default_swa_window")]
    pub sliding_window_size: usize,
    #[serde(default = "default_mtp_block_size")]
    pub block_size: usize,
    #[serde(default = "default_mtp_markov_rank")]
    pub markov_rank: usize,
    #[serde(default = "default_mtp_target_layers")]
    pub target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
}

fn default_mtp_layers() -> usize { 3 }
fn default_mtp_intermediate() -> usize { 9216 }
fn default_rope_theta() -> f64 { 1_000_000.0 }
fn default_mtp_local_layers() -> Vec<usize> { vec![0, 2] }
fn default_mtp_block_size() -> usize { 8 }
fn default_mtp_markov_rank() -> usize { 256 }
fn default_mtp_target_layers() -> Vec<usize> { vec![5, 23, 41, 48] }

impl Default for MtpConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden_size(),
            num_hidden_layers: default_mtp_layers(),
            num_attention_heads: default_heads(),
            num_key_value_heads: default_kv_heads(),
            head_dim: default_head_dim(),
            intermediate_size: default_mtp_intermediate(),
            max_position_embeddings: default_max_pos(),
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            local_layer_ids: default_mtp_local_layers(),
            sliding_window_size: default_swa_window(),
            block_size: default_mtp_block_size(),
            markov_rank: default_mtp_markov_rank(),
            target_layer_ids: default_mtp_target_layers(),
            partial_rotary_factor: None,
            rope_scaling: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InklingConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub text_config: TextConfig,
    #[serde(default)]
    pub mtp_config: Option<serde_json::Value>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(alias = "model_max_length", default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
    #[serde(default)]
    pub vision_config: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct AddedTokenEntry {
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub special: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct TokenizerConfigMeta {
    #[serde(default)]
    pub clean_up_tokenization_spaces: Option<bool>,
    #[serde(default)]
    pub add_bos_token: Option<bool>,
    #[serde(default)]
    pub chat_template: Option<serde_json::Value>,
    #[serde(default)]
    pub added_tokens_decoder: HashMap<String, AddedTokenEntry>,
    #[serde(default)]
    pub eos_token: Option<serde_json::Value>,
    #[serde(default)]
    pub bos_token: Option<serde_json::Value>,
    #[serde(default)]
    pub pad_token: Option<serde_json::Value>,
    #[serde(default)]
    pub unk_token: Option<serde_json::Value>,
}

impl TokenizerConfigMeta {
    pub fn from_dir(model_dir: &Path) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        let p = model_dir.join("tokenizer_config.json");
        if !p.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(p)?;
        let meta: Self = serde_json::from_str(&raw)?;
        Ok(Some(meta))
    }

    pub fn bos_token_str(&self) -> Option<&str> {
        match self.bos_token.as_ref()? {
            serde_json::Value::String(s) if !s.is_empty() => Some(s.as_str()),
            serde_json::Value::Object(map) => map
                .get("content")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty()),
            _ => None,
        }
    }

    pub fn min_special_token_id(&self) -> Option<i32> {
        self.added_tokens_decoder
            .iter()
            .filter(|(_, entry)| entry.special)
            .filter_map(|(k, _)| k.parse::<i32>().ok())
            .min()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationConfigMode {
    Auto,
    Vllm,
    Path(PathBuf),
}

impl FromStr for GenerationConfigMode {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("auto") || trimmed.is_empty() {
            Ok(Self::Auto)
        } else if trimmed.eq_ignore_ascii_case("vllm") {
            Ok(Self::Vllm)
        } else {
            Ok(Self::Path(PathBuf::from(trimmed)))
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, Default, PartialEq)]
pub struct GenerationConfig {
    #[serde(default)]
    pub do_sample: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub max_new_tokens: Option<usize>,
    #[serde(default)]
    pub max_length: Option<usize>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub pad_token_id: Option<EosTokenId>,
    #[serde(default)]
    pub bos_token_id: Option<EosTokenId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DefaultSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Default for DefaultSamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

impl GenerationConfig {
    pub fn vllm_default() -> Self {
        Self {
            do_sample: Some(true),
            temperature: Some(1.0),
            top_p: Some(1.0),
            top_k: Some(0),
            min_p: Some(0.0),
            repetition_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            max_new_tokens: None,
            max_length: None,
            eos_token_id: None,
            pad_token_id: None,
            bos_token_id: None,
        }
    }

    pub fn load(
        model_dir: &Path,
        mode: &str,
        override_json: Option<&str>,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let parsed_mode = GenerationConfigMode::from_str(mode).unwrap();
        let mut cfg = match parsed_mode {
            GenerationConfigMode::Auto => {
                let p = model_dir.join("generation_config.json");
                if p.is_file() {
                    let raw = fs::read_to_string(p)?;
                    serde_json::from_str::<Self>(&raw)?
                } else {
                    Self::vllm_default()
                }
            }
            GenerationConfigMode::Vllm => Self::vllm_default(),
            GenerationConfigMode::Path(path) => {
                if !path.is_file() {
                    return Err(format!(
                        "generation_config file not found: {}",
                        path.display()
                    )
                    .into());
                }
                let raw = fs::read_to_string(path)?;
                serde_json::from_str::<Self>(&raw)?
            }
        };

        if let Some(ov_raw) = override_json.filter(|s| !s.trim().is_empty()) {
            let ov_val: serde_json::Value = serde_json::from_str(ov_raw)?;
            let ov_obj = ov_val
                .as_object()
                .ok_or("override_generation_config must be a JSON object")?;
            let mut base_val = serde_json::to_value(&cfg)?;
            let base_obj = base_val
                .as_object_mut()
                .ok_or("failed to serialize base generation_config")?;
            for (k, v) in ov_obj {
                base_obj.insert(k.clone(), v.clone());
            }
            cfg = serde_json::from_value(base_val)?;
        }

        Ok(cfg)
    }

    /// Resolve default sampling parameters strictly from `GenerationConfig` (#251).
    /// Intentionally independent of whether `tools` are present in a request (#30).
    pub fn resolve_sampling_defaults(&self) -> DefaultSamplingParams {
        if self.do_sample == Some(false) {
            return DefaultSamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: self.repetition_penalty.unwrap_or(1.0),
                presence_penalty: self.presence_penalty.unwrap_or(0.0),
                frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            };
        }
        DefaultSamplingParams {
            temperature: self.temperature.unwrap_or(1.0),
            top_p: self.top_p.unwrap_or(1.0),
            top_k: self.top_k.unwrap_or(0),
            min_p: self.min_p.unwrap_or(0.0),
            repetition_penalty: self.repetition_penalty.unwrap_or(1.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
        }
    }
}

impl InklingConfig {
    pub fn from_dir(model_dir: &Path) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let raw = fs::read_to_string(model_dir.join("config.json"))?;
        let cfg: Self = serde_json::from_str(&raw)?;
        Ok(cfg)
    }

    /// Parse `mtp_config` JSON into typed `MtpConfig` (falling back to Inkling-2-Mini defaults).
    pub fn parsed_mtp_config(&self) -> MtpConfig {
        match &self.mtp_config {
            Some(v) => serde_json::from_value(v.clone()).unwrap_or_default(),
            None => MtpConfig::default(),
        }
    }

    /// Parse typed `QuantizationConfig` from `config.json` / `hf_quant_config.json` and CLI mode (#129).
    pub fn parsed_quantization_config(
        &self,
        model_dir: Option<&Path>,
        cli_mode: crate::inkling_engine::quantization::QuantCliMode,
    ) -> Result<crate::inkling_engine::quantization::QuantizationConfig, String> {
        match model_dir {
            Some(dir) => crate::inkling_engine::quantization::QuantizationConfig::from_model_dir(
                dir, self, cli_mode,
            ),
            None => crate::inkling_engine::quantization::QuantizationConfig::from_json_sources(
                self.quantization_config.as_ref(),
                None,
                cli_mode,
            ),
        }
    }

    /// Parse `vision_config` JSON into typed `VisionConfig` when present (#239, #240, #241).
    pub fn parsed_vision_config(&self) -> Result<Option<VisionConfig>, String> {
        let Some(ref raw_val) = self.vision_config else {
            return Ok(None);
        };
        if raw_val.is_null() {
            return Ok(None);
        }
        let mut vc: VisionConfig = serde_json::from_value(raw_val.clone())
            .map_err(|e| format!("invalid vision_config in config.json: {}", e))?;
        let raw_obj = raw_val.as_object();
        if raw_obj.is_some_and(|o| !o.contains_key("intermediate_size")) {
            if let Some(ratio) = vc.mlp_ratio {
                if ratio.is_finite() && ratio > 0.0 {
                    vc.intermediate_size = ((vc.hidden_size as f64) * ratio).round() as usize;
                }
            }
        }
        if raw_obj.is_some_and(|o| {
            !o.contains_key("image_size")
                && !o.contains_key("img_size")
                && !o.contains_key("resolution")
        }) {
            if let Some(grid) = vc.posemb_grid_size {
                if grid > 0 && vc.patch_size > 0 {
                    vc.image_size = grid * vc.patch_size;
                }
            }
        }
        if vc.model_type == "inkling2_vision" {
            if raw_obj.is_some_and(|o| !o.contains_key("hidden_act")) {
                vc.hidden_act = "gelu".to_string();
            }
            if raw_obj.is_some_and(|o| !o.contains_key("do_resize")) {
                vc.do_resize = false;
            }
            if raw_obj.is_some_and(|o| {
                !o.contains_key("anyres_enabled")
                    && !o.contains_key("enable_anyres")
                    && !o.contains_key("use_anyres")
            }) {
                vc.anyres_enabled = false;
            }
            if raw_obj.is_some_and(|o| !o.contains_key("include_thumbnail")) {
                vc.include_thumbnail = false;
            }
            if raw_obj.is_some_and(|o| !o.contains_key("image_mean")) {
                vc.image_mean = [0.5, 0.5, 0.5];
            }
            if raw_obj.is_some_and(|o| !o.contains_key("image_std")) {
                vc.image_std = [0.5, 0.5, 0.5];
            }
            if raw_obj.is_some_and(|o| !o.contains_key("image_token")) {
                vc.image_token = "<|unused_200054|>".to_string();
            }
        }
        if vc.projector_hidden_size == 0 {
            vc.projector_hidden_size = vc.text_hidden_size.unwrap_or(self.text_config.hidden_size);
        }
        vc.validate()?;
        Ok(Some(vc))
    }

    /// Resolve effective `VisionConfig` from `config.json` and optional `preprocessor_config.json` (#240, #241).
    pub fn effective_vision_config(&self, model_dir: Option<&Path>) -> Result<VisionConfig, String> {
        let mut vc = self.parsed_vision_config()?.unwrap_or_else(|| VisionConfig {
            projector_hidden_size: self.text_config.hidden_size,
            ..VisionConfig::default()
        });
        if vc.projector_hidden_size == 0 {
            vc.projector_hidden_size = self.text_config.hidden_size;
        }
        if let Some(dir) = model_dir {
            let pp_path = dir.join("preprocessor_config.json");
            if pp_path.is_file() {
                let raw = fs::read_to_string(&pp_path).map_err(|e| {
                    format!(
                        "failed to read preprocessor_config.json '{}': {}",
                        pp_path.display(),
                        e
                    )
                })?;
                let pp_val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
                    format!(
                        "invalid preprocessor_config.json '{}': {}",
                        pp_path.display(),
                        e
                    )
                })?;
                vc.merge_preprocessor_json(&pp_val)?;
            }
            let proc_path = dir.join("processor_config.json");
            if proc_path.is_file() {
                let raw = fs::read_to_string(&proc_path).map_err(|e| {
                    format!(
                        "failed to read processor_config.json {}: {}",
                        proc_path.display(),
                        e
                    )
                })?;
                let proc_val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
                    format!(
                        "invalid processor_config.json {}: {}",
                        proc_path.display(),
                        e
                    )
                })?;
                if let Some(obj) = proc_val.as_object() {
                    if let Some(tok) = obj.get("image_token").and_then(|v| v.as_str()) {
                        if !tok.is_empty() {
                            vc.image_token = tok.to_string();
                        }
                    }
                    if let Some(img_proc) = obj.get("image_processor") {
                        let prev_img_size = vc.image_size;
                        vc.merge_preprocessor_json(img_proc)?;
                        let is_ink2_proc = vc.model_type == "inkling2_vision"
                            || img_proc
                                .get("image_processor_type")
                                .and_then(|v| v.as_str())
                                == Some("Inkling2ImageProcessor");
                        if is_ink2_proc {
                            // processor_config.json size={height:40,width:40} is the native 40px cell size,
                            // not a fixed resize target or pos_embed grid size.
                            vc.image_size = prev_img_size;
                            vc.do_resize = false;
                            vc.anyres_enabled = false;
                            vc.include_thumbnail = false;
                        }
                    }
                }
            }
        }
        vc.validate()?;
        Ok(vc)
    }

    /// Resolve effective maximum context length (`max_position_embeddings` / `model_max_length`) (#252).
    pub fn max_model_len(&self) -> usize {
        self.max_position_embeddings
            .unwrap_or(self.text_config.max_position_embeddings)
    }

    /// Merge and deduplicate EOS token IDs from `generation_config`, top-level `config.json`,
    /// and `text_config` (#252). Falls back to Inkling default `[200006, 200000, 151645]` if unset.
    pub fn eos_token_ids(&self, gen_cfg: Option<&GenerationConfig>) -> Vec<i32> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let mut push_opt = |opt: Option<&EosTokenId>| {
            if let Some(eos) = opt {
                for id in eos.to_vec() {
                    if seen.insert(id) {
                        out.push(id);
                    }
                }
            }
        };
        if let Some(gc) = gen_cfg {
            push_opt(gc.eos_token_id.as_ref());
        }
        push_opt(self.eos_token_id.as_ref());
        push_opt(self.text_config.eos_token_id.as_ref());
        if out.is_empty() {
            vec![200006, 200000, 151645]
        } else {
            out
        }
    }

    /// Determine lowest special token ID to protect from greedy sampling/penalties.
    pub fn protect_special_tokens_from_id(&self, model_dir: Option<&Path>) -> i32 {
        if let Some(dir) = model_dir {
            if let Ok(Some(meta)) = TokenizerConfigMeta::from_dir(dir) {
                if let Some(min_id) = meta.min_special_token_id() {
                    return min_id;
                }
            }
        }
        if self.text_config.unpadded_vocab_size > 0 && self.text_config.unpadded_vocab_size < i32::MAX as usize {
            self.text_config.unpadded_vocab_size.min(199998) as i32
        } else {
            199998
        }
    }

    /// Total effective layer executions per forward pass (e.g. 6 prelude + 12*3 core + 6 coda = 48).
    pub fn effective_layers(&self) -> usize {
        let n = self.text_config.num_hidden_layers;
        match &self.text_config.loop_config {
            Some(lc) => {
                let core_len = lc.core_end.saturating_sub(lc.core_start);
                n.saturating_sub(core_len)
                    .saturating_add(core_len.saturating_mul(lc.num_passes))
            }
            None => n,
        }
    }
}

/// Supported KV cache element dtypes (`--kv-cache-dtype`, Wave 3 #78/#79).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheDtype {
    #[default]
    Auto,
    Bf16,
    Fp16,
    Fp8,
    Fp8E4m3,
    Fp8E5m2,
    Int8,
    Int4,
}

impl KvCacheDtype {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Fp8E5m2 => "fp8_e5m2",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
        }
    }
}

impl FromStr for KvCacheDtype {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "fp16" => Ok(Self::Fp16),
            "fp8" => Ok(Self::Fp8),
            "fp8_e4m3" | "fp8_e4m3fn" => Ok(Self::Fp8E4m3),
            "fp8_e5m2" => Ok(Self::Fp8E5m2),
            "int8" => Ok(Self::Int8),
            "int4" => Ok(Self::Int4),
            other => Err(format!(
                "unsupported kv_cache_dtype '{}': expected one of auto, bf16, fp16, fp8, fp8_e4m3, fp8_e4m3fn, fp8_e5m2, int8, int4",
                other
            )),
        }
    }
}

/// Supported block-hashing algorithms for automatic prefix caching (`--prefix-caching-hash-algo`, Wave 3 #77).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PrefixHashAlgo {
    #[default]
    Sha256,
    Xxhash64,
}

impl PrefixHashAlgo {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::Xxhash64 => "xxhash64",
        }
    }
}

impl FromStr for PrefixHashAlgo {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sha256" => Ok(Self::Sha256),
            "xxhash64" => Ok(Self::Xxhash64),
            other => Err(format!(
                "unsupported prefix_caching_hash_algo '{}': expected sha256 or xxhash64",
                other
            )),
        }
    }
}

/// Typed P/D & offloading KV connector configuration (`--kv-transfer-config`, Wave 3 #92-#95).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Default)]
#[serde(default)]
pub struct KvTransferConfig {
    pub kv_connector: Option<String>,
    pub kv_role: Option<String>,
    pub kv_rank: Option<usize>,
    pub kv_parallel_size: Option<usize>,
    pub kv_buffer_size: Option<u64>,
    pub kv_port: Option<u16>,
    pub kv_ip: Option<String>,
    pub kv_connector_extra_config: Option<serde_json::Value>,
}

impl KvTransferConfig {
    pub fn parse_and_validate(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("kv_transfer_config must not be empty".to_string());
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON for kv_transfer_config: {}", e))?;
        if !val.is_object() {
            return Err("kv_transfer_config must be a JSON object".to_string());
        }
        let cfg: Self = serde_json::from_value(val)
            .map_err(|e| format!("invalid kv_transfer_config schema: {}", e))?;
        if let Some(ref conn) = cfg.kv_connector {
            if conn.trim().is_empty() {
                return Err("kv_transfer_config.kv_connector must not be empty".to_string());
            }
        }
        if let Some(ref role) = cfg.kv_role {
            let r = role.trim();
            if !matches!(r, "kv_producer" | "kv_consumer" | "kv_both" | "kv_none") {
                return Err(format!(
                    "invalid kv_transfer_config.kv_role '{}': expected kv_producer, kv_consumer, kv_both, or kv_none",
                    role
                ));
            }
        }
        if let Some(ps) = cfg.kv_parallel_size {
            if ps == 0 {
                return Err("kv_transfer_config.kv_parallel_size must be > 0".to_string());
            }
            if let Some(rank) = cfg.kv_rank {
                if rank >= ps {
                    return Err(format!(
                        "kv_transfer_config.kv_rank {} must be < kv_parallel_size {}",
                        rank, ps
                    ));
                }
            }
        }
        if let Some(ref extra) = cfg.kv_connector_extra_config {
            if !extra.is_object() && !extra.is_null() {
                return Err(
                    "kv_transfer_config.kv_connector_extra_config must be a JSON object"
                        .to_string(),
                );
            }
        }
        Ok(cfg)
    }
}

/// Typed speculative decoding CLI/JSON configuration (`--speculative-config`, Wave 4 #162, #165, #170).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Default)]
#[serde(default)]
pub struct SpeculativeCliConfig {
    pub method: Option<String>,
    pub num_speculative_tokens: Option<i64>,
    pub prompt_lookup_min: Option<i64>,
    pub prompt_lookup_max: Option<i64>,
    pub model: Option<String>,
    pub draft_tensor_parallel_size: Option<usize>,
    pub disable_by_batch_size: Option<usize>,
}

impl SpeculativeCliConfig {
    pub fn parse_and_validate(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("speculative_config must not be empty".to_string());
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON for speculative_config: {}", e))?;
        if !val.is_object() {
            return Err("speculative_config must be a JSON object".to_string());
        }
        let cfg: Self = serde_json::from_value(val)
            .map_err(|e| format!("invalid speculative_config schema: {}", e))?;
        if let Some(ref m) = cfg.method {
            let norm = m.trim().to_ascii_lowercase();
            if !matches!(
                norm.as_str(),
                "dspark" | "dspark7" | "mtp" | "ngram" | "prompt_lookup" | "suffix" | "none"
            ) {
                return Err(format!(
                    "invalid speculative_config.method '{}': expected dspark, dspark7, mtp, ngram, prompt_lookup, suffix, or none",
                    m
                ));
            }
        }
        if let Some(n) = cfg.num_speculative_tokens {
            if n <= 0 {
                return Err(format!(
                    "invalid speculative_config.num_speculative_tokens {}: must be > 0",
                    n
                ));
            }
        }
        if let Some(min_n) = cfg.prompt_lookup_min {
            if min_n < 1 {
                return Err(format!(
                    "invalid speculative_config.prompt_lookup_min {}: must be >= 1",
                    min_n
                ));
            }
        }
        if let Some(max_n) = cfg.prompt_lookup_max {
            if max_n < 1 {
                return Err(format!(
                    "invalid speculative_config.prompt_lookup_max {}: must be >= 1",
                    max_n
                ));
            }
            if let Some(min_n) = cfg.prompt_lookup_min {
                if min_n > max_n {
                    return Err(format!(
                        "invalid speculative_config: prompt_lookup_min {} must be <= prompt_lookup_max {}",
                        min_n, max_n
                    ));
                }
            }
        }
        Ok(cfg)
    }
}

fn default_vis_hidden_size() -> usize {
    1152
}
fn default_vis_intermediate_size() -> usize {
    4304
}
fn default_vis_num_layers() -> usize {
    27
}
fn default_vis_num_heads() -> usize {
    16
}
fn default_vis_image_size() -> usize {
    384
}
fn default_vis_patch_size() -> usize {
    14
}
fn default_vis_num_channels() -> usize {
    3
}
fn default_vis_projector_hidden() -> usize {
    2304
}
fn default_vis_spatial_merge() -> usize {
    2
}
fn default_vis_image_token() -> String {
    "<|image|>".to_string()
}
fn default_vis_pinpoints() -> Vec<[usize; 2]> {
    vec![[384, 384], [384, 768], [768, 384], [768, 768]]
}
fn default_true() -> bool {
    true
}
fn default_vis_max_tiles() -> usize {
    9
}
fn default_vis_mean() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_vis_std() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn default_vis_rescale() -> f32 {
    1.0 / 255.0
}
fn default_vis_ln_eps() -> f64 {
    1e-6
}
fn default_vis_hidden_act() -> String {
    "gelu_pytorch_tanh".to_string()
}

/// Vision encoder & preprocessor configuration for `Inkling2LoopForConditionalGeneration` (#239-#241).
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(default)]
pub struct VisionConfig {
    pub model_type: String,
    #[serde(default = "default_vis_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_vis_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_vis_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vis_num_heads")]
    pub num_attention_heads: usize,
    #[serde(
        alias = "img_size",
        alias = "resolution",
        default = "default_vis_image_size"
    )]
    pub image_size: usize,
    #[serde(alias = "native_patch_size", default = "default_vis_patch_size")]
    pub patch_size: usize,
    #[serde(alias = "in_channels", default = "default_vis_num_channels")]
    pub num_channels: usize,
    #[serde(
        alias = "mm_hidden_size",
        alias = "out_hidden_size",
        alias = "projection_hidden_dim",
        default = "default_vis_projector_hidden"
    )]
    pub projector_hidden_size: usize,
    #[serde(alias = "adapter_merge_size", default = "default_vis_spatial_merge")]
    pub spatial_merge_size: usize,
    #[serde(default)]
    pub text_hidden_size: Option<usize>,
    #[serde(default)]
    pub temporal_patch_size: Option<usize>,
    #[serde(default)]
    pub projector_bias: Option<bool>,
    #[serde(default)]
    pub mlp_ratio: Option<f64>,
    #[serde(default)]
    pub posemb_grid_size: Option<usize>,
    pub image_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    #[serde(default = "default_vis_image_token")]
    pub image_token: String,
    #[serde(default = "default_vis_pinpoints")]
    pub image_grid_pinpoints: Vec<[usize; 2]>,
    #[serde(
        alias = "enable_anyres",
        alias = "use_anyres",
        default = "default_true"
    )]
    pub anyres_enabled: bool,
    #[serde(default = "default_true")]
    pub include_thumbnail: bool,
    #[serde(default = "default_vis_max_tiles")]
    pub max_num_tiles: usize,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    #[serde(default = "default_vis_mean")]
    pub image_mean: [f32; 3],
    #[serde(default = "default_vis_std")]
    pub image_std: [f32; 3],
    #[serde(default = "default_vis_rescale")]
    pub rescale_factor: f32,
    #[serde(default = "default_vis_ln_eps")]
    pub layer_norm_eps: f64,
    #[serde(default = "default_true")]
    pub do_resize: bool,
    #[serde(default = "default_true")]
    pub do_normalize: bool,
    #[serde(default = "default_true")]
    pub do_rescale: bool,
    #[serde(default = "default_vis_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub apply_embed_norm_to_vision: bool,
    #[serde(default)]
    pub use_pre_layernorm: Option<bool>,
    #[serde(default)]
    pub use_post_layernorm: Option<bool>,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            model_type: String::new(),
            hidden_size: default_vis_hidden_size(),
            intermediate_size: default_vis_intermediate_size(),
            num_hidden_layers: default_vis_num_layers(),
            num_attention_heads: default_vis_num_heads(),
            image_size: default_vis_image_size(),
            patch_size: default_vis_patch_size(),
            num_channels: default_vis_num_channels(),
            projector_hidden_size: default_vis_projector_hidden(),
            spatial_merge_size: default_vis_spatial_merge(),
            text_hidden_size: None,
            temporal_patch_size: None,
            projector_bias: None,
            mlp_ratio: None,
            posemb_grid_size: None,
            image_token_id: None,
            vision_start_token_id: None,
            vision_end_token_id: None,
            image_token: default_vis_image_token(),
            image_grid_pinpoints: default_vis_pinpoints(),
            anyres_enabled: true,
            include_thumbnail: true,
            max_num_tiles: default_vis_max_tiles(),
            min_pixels: None,
            max_pixels: None,
            image_mean: default_vis_mean(),
            image_std: default_vis_std(),
            rescale_factor: default_vis_rescale(),
            layer_norm_eps: default_vis_ln_eps(),
            do_resize: true,
            do_normalize: true,
            do_rescale: true,
            hidden_act: default_vis_hidden_act(),
            apply_embed_norm_to_vision: false,
            use_pre_layernorm: None,
            use_post_layernorm: None,
        }
    }
}

impl VisionConfig {
    pub fn patch_grid_per_tile(&self) -> (usize, usize) {
        let g = (self.image_size / self.patch_size.max(1)).max(1);
        (g, g)
    }

    pub fn merged_grid_per_tile(&self) -> (usize, usize) {
        let (gh, gw) = self.patch_grid_per_tile();
        let m = self.spatial_merge_size.max(1);
        (gh.div_ceil(m).max(1), gw.div_ceil(m).max(1))
    }

    pub fn tokens_per_tile(&self) -> usize {
        let (mh, mw) = self.merged_grid_per_tile();
        mh * mw
    }

    pub fn preprocess_config_hash(&self) -> [u8; 32] {
        let mut h = crate::inkling_engine::paged_kv::Sha256Hasher::new();
        h.update(b"SPARK_PLUG_MM_PREPROC_V1");
        h.update(&(self.image_size as u64).to_le_bytes());
        h.update(&(self.patch_size as u64).to_le_bytes());
        h.update(&(self.num_channels as u64).to_le_bytes());
        h.update(&(self.spatial_merge_size as u64).to_le_bytes());
        h.update(&[
            self.anyres_enabled as u8,
            self.include_thumbnail as u8,
            self.do_resize as u8,
            self.do_normalize as u8,
            self.do_rescale as u8,
        ]);
        h.update(&(self.max_num_tiles as u64).to_le_bytes());
        h.update(&(self.min_pixels.unwrap_or(0) as u64).to_le_bytes());
        h.update(&(self.max_pixels.unwrap_or(0) as u64).to_le_bytes());
        h.update(&(self.image_grid_pinpoints.len() as u64).to_le_bytes());
        for [ph, pw] in &self.image_grid_pinpoints {
            h.update(&(*ph as u64).to_le_bytes());
            h.update(&(*pw as u64).to_le_bytes());
        }
        for v in self.image_mean {
            h.update(&v.to_le_bytes());
        }
        for v in self.image_std {
            h.update(&v.to_le_bytes());
        }
        h.update(&self.rescale_factor.to_le_bytes());
        h.finalize()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.image_size == 0 {
            return Err("vision_config.image_size must be > 0".to_string());
        }
        if self.patch_size == 0 {
            return Err("vision_config.patch_size must be > 0".to_string());
        }
        if self.num_channels != 3 {
            return Err(format!(
                "vision_config.num_channels {} must be 3",
                self.num_channels
            ));
        }
        if self.spatial_merge_size == 0 {
            return Err("vision_config.spatial_merge_size must be >= 1".to_string());
        }
        if self.max_num_tiles == 0 {
            return Err("vision_config.max_num_tiles must be >= 1".to_string());
        }
        if let (Some(min_p), Some(max_p)) = (self.min_pixels, self.max_pixels) {
            if min_p > max_p {
                return Err(format!(
                    "vision_config.min_pixels {} must be <= max_pixels {}",
                    min_p, max_p
                ));
            }
        }
        for (idx, s) in self.image_std.iter().enumerate() {
            if !s.is_finite() || *s <= 0.0 {
                return Err(format!(
                    "vision_config.image_std[{}] ({}) must be finite and > 0.0",
                    idx, s
                ));
            }
        }
        for (idx, m) in self.image_mean.iter().enumerate() {
            if !m.is_finite() {
                return Err(format!(
                    "vision_config.image_mean[{}] ({}) must be finite",
                    idx, m
                ));
            }
        }
        if !self.rescale_factor.is_finite() || self.rescale_factor <= 0.0 {
            return Err(format!(
                "vision_config.rescale_factor ({}) must be finite and > 0.0",
                self.rescale_factor
            ));
        }
        Ok(())
    }

    pub fn merge_preprocessor_json(&mut self, val: &serde_json::Value) -> Result<(), String> {
        let Some(obj) = val.as_object() else {
            return Err("preprocessor_config.json must be a JSON object".to_string());
        };
        if let Some(arr) = obj.get("image_mean").and_then(|v| v.as_array()) {
            if arr.len() == 3 {
                let mut mean = self.image_mean;
                for (i, item) in arr.iter().enumerate() {
                    if let Some(f) = item.as_f64() {
                        mean[i] = f as f32;
                    }
                }
                self.image_mean = mean;
            }
        }
        if let Some(arr) = obj.get("image_std").and_then(|v| v.as_array()) {
            if arr.len() == 3 {
                let mut std = self.image_std;
                for (i, item) in arr.iter().enumerate() {
                    if let Some(f) = item.as_f64() {
                        std[i] = f as f32;
                    }
                }
                self.image_std = std;
            }
        }
        if let Some(rf) = obj.get("rescale_factor").and_then(|v| v.as_f64()) {
            self.rescale_factor = rf as f32;
        }
        if let Some(do_resize) = obj.get("do_resize").and_then(|v| v.as_bool()) {
            self.do_resize = do_resize;
        }
        if let Some(do_normalize) = obj.get("do_normalize").and_then(|v| v.as_bool()) {
            self.do_normalize = do_normalize;
        }
        if let Some(do_rescale) = obj.get("do_rescale").and_then(|v| v.as_bool()) {
            self.do_rescale = do_rescale;
            if !do_rescale {
                self.rescale_factor = 1.0;
            }
        }
        if let Some(sz) = obj.get("size").and_then(|v| v.as_object()) {
            if let Some(h) = sz
                .get("height")
                .or_else(|| sz.get("shortest_edge"))
                .and_then(|v| v.as_u64())
            {
                if h > 0 {
                    self.image_size = h as usize;
                }
            }
        }
        if let Some(pin) = obj.get("image_grid_pinpoints").and_then(|v| v.as_array()) {
            let mut pts = Vec::new();
            for item in pin {
                if let Some(pair) = item.as_array() {
                    if pair.len() == 2 {
                        if let (Some(h), Some(w)) = (pair[0].as_u64(), pair[1].as_u64()) {
                            if h > 0 && w > 0 {
                                pts.push([h as usize, w as usize]);
                            }
                        }
                    }
                }
            }
            if !pts.is_empty() {
                self.image_grid_pinpoints = pts;
            }
        }
        if let Some(mp) = obj.get("min_pixels").and_then(|v| v.as_u64()) {
            self.min_pixels = Some(mp as usize);
        }
        if let Some(mp) = obj.get("max_pixels").and_then(|v| v.as_u64()) {
            self.max_pixels = Some(mp as usize);
        }
        if let Some(mt) = obj.get("max_num_tiles").and_then(|v| v.as_u64()) {
            if mt > 0 {
                self.max_num_tiles = mt as usize;
            }
        }
        Ok(())
    }

    /// Apply CLI/startup `--mm-processor-kwargs` overrides and re-validate (#240, #246).
    pub fn apply_processor_kwargs(
        &mut self,
        kw: &crate::inkling_engine::vision::MmProcessorKwargs,
    ) -> Result<(), String> {
        if let Some(mp) = kw.min_pixels {
            self.min_pixels = Some(mp);
        }
        if let Some(mp) = kw.max_pixels {
            self.max_pixels = Some(mp);
        }
        if let Some(ts) = kw.tile_size {
            self.image_size = ts;
        }
        if let Some(mt) = kw.max_num_tiles {
            self.max_num_tiles = mt;
        }
        if let Some(dr) = kw.do_resize {
            self.do_resize = dr;
        }
        if let Some(dn) = kw.do_normalize {
            self.do_normalize = dn;
        }
        if let Some(ds) = kw.do_rescale {
            self.do_rescale = ds;
        }
        self.validate()
    }
}

/// Supported LoRA adapter weight element dtypes (`--lora-dtype`, #223).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LoRADtype {
    #[default]
    Auto,
    Bf16,
    Fp16,
    Fp32,
}

impl LoRADtype {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
        }
    }
}

impl std::fmt::Display for LoRADtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LoRADtype {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp16" | "float16" | "half" => Ok(Self::Fp16),
            "fp32" | "float32" | "float" => Ok(Self::Fp32),
            other => Err(format!(
                "unsupported lora_dtype '{}': expected auto, bf16, fp16, or fp32",
                other
            )),
        }
    }
}

/// Static `--lora-modules` entry specification (`name=path` or JSON object, #223).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoRAModuleSpec {
    pub name: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_name: Option<String>,
}

impl LoRAModuleSpec {
    /// Parse a single `--lora-modules` CLI argument (`name=path`, JSON object, JSON array,
    /// or comma-separated `name=path` list).
    pub fn parse_arg(raw: &str) -> Result<Vec<Self>, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("lora_modules entry must not be empty".to_string());
        }
        if trimmed.starts_with('[') {
            let specs: Vec<Self> = serde_json::from_str(trimmed)
                .map_err(|e| format!("invalid JSON array for --lora-modules: {}", e))?;
            if specs.is_empty() {
                return Err("--lora-modules JSON array must not be empty".to_string());
            }
            for s in &specs {
                s.validate()?;
            }
            return Ok(specs);
        }
        if trimmed.starts_with('{') {
            let spec: Self = serde_json::from_str(trimmed)
                .map_err(|e| format!("invalid JSON object for --lora-modules: {}", e))?;
            spec.validate()?;
            return Ok(vec![spec]);
        }
        let mut out = Vec::new();
        for part in trimmed.split(',') {
            let item = part.trim();
            if item.is_empty() {
                return Err("empty segment in --lora-modules".to_string());
            }
            let Some((name_raw, path_raw)) = item.split_once('=') else {
                return Err(format!(
                    "invalid --lora-modules entry '{}': expected name=path or JSON",
                    item
                ));
            };
            let spec = Self {
                name: name_raw.trim().to_string(),
                path: path_raw.trim().to_string(),
                base_model_name: None,
            };
            spec.validate()?;
            out.push(spec);
        }
        Ok(out)
    }

    pub fn parse_many(items: &[String]) -> Result<Vec<Self>, String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for item in items {
            for spec in Self::parse_arg(item)? {
                if !seen.insert(spec.name.clone()) {
                    return Err(format!(
                        "duplicate LoRA module name '{}' in --lora-modules",
                        spec.name
                    ));
                }
                out.push(spec);
            }
        }
        Ok(out)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("lora_modules.name must not be empty".to_string());
        }
        if self.path.trim().is_empty() {
            return Err(format!(
                "lora_modules.path for '{}' must not be empty",
                self.name
            ));
        }
        Ok(())
    }
}

fn default_max_loras() -> usize {
    1
}
fn default_max_lora_rank() -> usize {
    16
}
fn default_lora_extra_vocab_size() -> usize {
    256
}

/// Multi-LoRA runtime configuration (`--enable-lora`, `--max-loras`, `--max-lora-rank`, etc., #223).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LoRAConfig {
    pub enable_lora: bool,
    #[serde(default = "default_max_loras")]
    pub max_loras: usize,
    #[serde(default = "default_max_lora_rank")]
    pub max_lora_rank: usize,
    pub max_cpu_loras: Option<usize>,
    pub lora_dtype: LoRADtype,
    pub lora_modules: Vec<LoRAModuleSpec>,
    pub fully_sharded_loras: bool,
    pub default_mm_loras: Option<HashMap<String, String>>,
    #[serde(default = "default_lora_extra_vocab_size")]
    pub lora_extra_vocab_size: usize,
}

impl Default for LoRAConfig {
    fn default() -> Self {
        Self {
            enable_lora: false,
            max_loras: default_max_loras(),
            max_lora_rank: default_max_lora_rank(),
            max_cpu_loras: None,
            lora_dtype: LoRADtype::Auto,
            lora_modules: Vec::new(),
            fully_sharded_loras: false,
            default_mm_loras: None,
            lora_extra_vocab_size: default_lora_extra_vocab_size(),
        }
    }
}

impl LoRAConfig {
    pub fn effective_max_cpu_loras(&self) -> usize {
        self.max_cpu_loras.unwrap_or(self.max_loras).max(self.max_loras)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.enable_lora {
            if !self.lora_modules.is_empty() {
                return Err("--lora-modules requires --enable-lora".to_string());
            }
            return Ok(());
        }
        if self.max_loras == 0 {
            return Err("--max-loras must be >= 1 when --enable-lora is set".to_string());
        }
        if self.max_lora_rank == 0 {
            return Err("--max-lora-rank must be >= 1 when --enable-lora is set".to_string());
        }
        if let Some(cpu) = self.max_cpu_loras {
            if cpu == 0 {
                return Err("--max-cpu-loras must be >= 1 when --enable-lora is set".to_string());
            }
            if cpu < self.max_loras {
                return Err(format!(
                    "--max-cpu-loras ({}) must be >= --max-loras ({})",
                    cpu, self.max_loras
                ));
            }
        }
        let mut seen = HashSet::new();
        for m in &self.lora_modules {
            m.validate()?;
            if !seen.insert(m.name.clone()) {
                return Err(format!("duplicate LoRA module name '{}'", m.name));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!("spark_plug-cfg-test-{}", Uuid::new_v4()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_parse_real_inkling2_mini_config() {
        let json = r#"{
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 200006,
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
            "text_config": {
                "model_max_length": 1048576,
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "vocab_size": 201024,
                "unpadded_vocab_size": 200058,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "d_rel": 16,
                "rel_extent": 1024,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "sconv_kernel_size": 4,
                "sliding_window_size": 1024,
                "n_layers_per_attn_res_block": 6,
                "n_routed_experts": 64,
                "num_experts_per_tok": 8,
                "intermediate_size": 1152,
                "route_scale": 8.0,
                "final_logit_softcapping": 30.0,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "log_scaling_n_floor": 8192,
                "log_scaling_alpha": 0.1,
                "loop_config": {
                    "core_start": 6,
                    "core_end": 18,
                    "num_passes": 3,
                    "gate_rank": 64,
                    "is_varloop": false
                }
            },
            "mtp_config": {
                "hidden_size": 2304,
                "num_hidden_layers": 3,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 9216,
                "max_position_embeddings": 1048576,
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
        assert_eq!(cfg.model_type, "inkling2_loop");
        assert_eq!(cfg.architectures, vec!["Inkling2LoopForConditionalGeneration"]);
        assert_eq!(cfg.text_config.num_routed_experts, 64); // aliased from n_routed_experts
        assert_eq!(cfg.text_config.n_layers_per_attn_res_block, 6);
        assert_eq!(cfg.text_config.unpadded_vocab_size, 200058);
        assert_eq!(cfg.text_config.sconv_kernel_size, 4);
        assert_eq!(cfg.text_config.sliding_window_size, 1024);
        assert_eq!(cfg.max_model_len(), 1_048_576);
        assert_eq!(cfg.effective_layers(), 48);
        assert_eq!(cfg.eos_token_ids(None), vec![200006]);

        let mtp = cfg.parsed_mtp_config();
        assert_eq!(mtp.num_hidden_layers, 3);
        assert_eq!(mtp.intermediate_size, 9216);
        assert_eq!(mtp.target_layer_ids, vec![5, 23, 41, 48]);
    }

    #[test]
    fn test_scalar_and_array_eos_and_generation_config_modes() {
        let dir = TempDirGuard::new();
        fs::write(
            dir.0.join("generation_config.json"),
            r#"{"do_sample": true, "temperature": 0.7, "top_p": 0.9, "eos_token_id": [200006, 200000, 200006], "pad_token_id": 199999}"#,
        )
        .unwrap();
        fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"clean_up_tokenization_spaces": false, "added_tokens_decoder": {"199998": {"content": "<|unused|>", "special": true}, "200006": {"content": "<|content_model_end_sampling|>", "special": true}}}"#,
        )
        .unwrap();

        let gc_auto = GenerationConfig::load(&dir.0, "auto", None).unwrap();
        assert_eq!(gc_auto.temperature, Some(0.7));
        assert_eq!(gc_auto.top_p, Some(0.9));
        assert_eq!(
            gc_auto.eos_token_id.as_ref().unwrap().to_vec(),
            vec![200006, 200000]
        );

        let gc_vllm = GenerationConfig::load(&dir.0, "vllm", None).unwrap();
        assert_eq!(gc_vllm.temperature, Some(1.0));
        assert_eq!(gc_vllm.top_p, Some(1.0));

        let custom_path = dir.0.join("custom_gen.json");
        fs::write(&custom_path, r#"{"do_sample": false, "repetition_penalty": 1.1}"#).unwrap();
        let gc_path = GenerationConfig::load(
            &dir.0,
            custom_path.to_str().unwrap(),
            Some(r#"{"top_k": 40}"#),
        )
        .unwrap();
        let defaults = gc_path.resolve_sampling_defaults();
        assert_eq!(defaults.temperature, 0.0); // do_sample: false overrides to greedy
        assert_eq!(defaults.repetition_penalty, 1.1);

        // #30: resolve_sampling_defaults takes no `tools` flag and is completely consistent
        let defaults_with_tools = gc_auto.resolve_sampling_defaults();
        let defaults_without_tools = gc_auto.resolve_sampling_defaults();
        assert_eq!(defaults_with_tools, defaults_without_tools);

        // Tokenizer meta
        let meta = TokenizerConfigMeta::from_dir(&dir.0).unwrap().unwrap();
        assert_eq!(meta.clean_up_tokenization_spaces, Some(false));
        assert_eq!(meta.min_special_token_id(), Some(199998));

        let model_cfg = InklingConfig {
            model_type: "inkling2_loop".into(),
            architectures: vec![],
            text_config: TextConfig {
                eos_token_id: Some(EosTokenId::Single(151645)),
                ..TextConfig::default()
            },
            mtp_config: None,
            eos_token_id: Some(EosTokenId::Single(200006)),
            max_position_embeddings: None,
            quantization_config: None,
            vision_config: None,
        };
        assert_eq!(
            model_cfg.eos_token_ids(Some(&gc_auto)),
            vec![200006, 200000, 151645]
        );
        assert_eq!(model_cfg.protect_special_tokens_from_id(Some(&dir.0)), 199998);
    }

    #[test]
    fn test_effective_layers_saturating_on_malformed_loop_bounds() {
        let cfg = InklingConfig {
            model_type: "inkling2_loop".into(),
            architectures: vec![],
            text_config: TextConfig {
                num_hidden_layers: 8,
                loop_config: Some(LoopConfig {
                    core_start: 2,
                    core_end: 20, // core_len=18 > num_hidden_layers=8
                    num_passes: 3,
                    gate_rank: 64,
                    is_varloop: false,
                }),
                ..TextConfig::default()
            },
            mtp_config: None,
            eos_token_id: None,
            max_position_embeddings: None,
            quantization_config: None,
            vision_config: None,
        };
        assert_eq!(cfg.effective_layers(), 54);
    }

    #[test]
    fn test_kv_cache_dtype_prefix_hash_algo_and_kv_transfer_config() {
        assert_eq!(KvCacheDtype::from_str("auto").unwrap(), KvCacheDtype::Auto);
        assert_eq!(KvCacheDtype::from_str("fp8_e4m3fn").unwrap(), KvCacheDtype::Fp8E4m3);
        assert_eq!(KvCacheDtype::from_str("int4").unwrap(), KvCacheDtype::Int4);
        assert!(KvCacheDtype::from_str("invalid_kv").is_err());

        assert_eq!(PrefixHashAlgo::from_str("sha256").unwrap(), PrefixHashAlgo::Sha256);
        assert_eq!(PrefixHashAlgo::from_str("xxhash64").unwrap(), PrefixHashAlgo::Xxhash64);
        assert!(PrefixHashAlgo::from_str("md5").is_err());

        let parsed = KvTransferConfig::parse_and_validate(
            r#"{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_rank":0,"kv_parallel_size":2}"#,
        )
        .unwrap();
        assert_eq!(parsed.kv_connector.as_deref(), Some("OffloadingConnector"));
        assert_eq!(parsed.kv_role.as_deref(), Some("kv_both"));

        assert!(KvTransferConfig::parse_and_validate("not json").is_err());
        assert!(KvTransferConfig::parse_and_validate("[]").is_err());
        assert!(KvTransferConfig::parse_and_validate(r#"{"kv_role":"bad_role"}"#).is_err());
        assert!(KvTransferConfig::parse_and_validate(r#"{"kv_rank":2,"kv_parallel_size":2}"#).is_err());
    }

    #[test]
    fn test_speculative_cli_config_validation() {
        let ok = SpeculativeCliConfig::parse_and_validate(
            r#"{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}"#,
        )
        .unwrap();
        assert_eq!(ok.method.as_deref(), Some("ngram"));
        assert_eq!(ok.num_speculative_tokens, Some(4));

        for bad in [
            "",
            "{bad",
            "[]",
            r#"{"method":"unknown_spec"}"#,
            r#"{"num_speculative_tokens":0}"#,
            r#"{"num_speculative_tokens":-1}"#,
            r#"{"prompt_lookup_min":0}"#,
            r#"{"prompt_lookup_min":5,"prompt_lookup_max":2}"#,
        ] {
            let err = SpeculativeCliConfig::parse_and_validate(bad).unwrap_err();
            assert!(
                err.to_ascii_lowercase().contains("speculative"),
                "expected 'speculative' in '{}'",
                err
            );
        }
    }

    #[test]
    fn test_inkling2_mini_vision_config_parsing() {
        let raw = r#"{
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "text_config": { "hidden_size": 2304 },
            "vision_config": {
                "model_type": "inkling2_vision",
                "text_hidden_size": 2304,
                "temporal_patch_size": 2,
                "native_patch_size": 20,
                "adapter_merge_size": 2,
                "projection_hidden_dim": 4096,
                "projector_bias": false,
                "hidden_size": 1024,
                "num_hidden_layers": 23,
                "num_attention_heads": 16,
                "mlp_ratio": 4.0,
                "posemb_grid_size": 32,
                "layer_norm_eps": 1e-05
            }
        }"#;
        let cfg: InklingConfig = serde_json::from_str(raw).unwrap();
        let vc = cfg.parsed_vision_config().unwrap().unwrap();
        assert_eq!(vc.model_type, "inkling2_vision");
        assert_eq!(vc.hidden_size, 1024);
        assert_eq!(vc.intermediate_size, 4096);
        assert_eq!(vc.num_hidden_layers, 23);
        assert_eq!(vc.num_attention_heads, 16);
        assert_eq!(vc.patch_size, 20);
        assert_eq!(vc.spatial_merge_size, 2);
        assert_eq!(vc.projector_hidden_size, 4096);
        assert_eq!(vc.image_size, 640);
        assert_eq!(vc.hidden_act, "gelu");
        assert_eq!(vc.projector_bias, Some(false));
        assert_eq!(vc.text_hidden_size, Some(2304));
        assert_eq!(vc.temporal_patch_size, Some(2));
        assert_eq!(vc.patch_grid_per_tile(), (32, 32));
        assert_eq!(vc.merged_grid_per_tile(), (16, 16));
        assert_eq!(vc.tokens_per_tile(), 256);
    }

    #[test]
    fn test_lora_config_dtype_and_module_parsing() {
        assert_eq!(LoRADtype::from_str("auto").unwrap(), LoRADtype::Auto);
        assert_eq!(LoRADtype::from_str("bfloat16").unwrap(), LoRADtype::Bf16);
        assert_eq!(LoRADtype::from_str("float16").unwrap(), LoRADtype::Fp16);
        assert_eq!(LoRADtype::from_str("fp32").unwrap(), LoRADtype::Fp32);
        assert!(LoRADtype::from_str("int8").is_err());

        let kv = LoRAModuleSpec::parse_many(&[
            "sec_a=/weights/a,sec_b=/weights/b".to_string(),
            r#"{"name":"sec_c","path":"/weights/c","base_model_name":"Inkling-2-Mini"}"#.to_string(),
            r#"[{"name":"sec_d","path":"/weights/d"}]"#.to_string(),
        ])
        .unwrap();
        assert_eq!(kv.len(), 4);
        assert_eq!(kv[0].name, "sec_a");
        assert_eq!(kv[0].path, "/weights/a");
        assert_eq!(kv[2].base_model_name.as_deref(), Some("Inkling-2-Mini"));

        assert!(LoRAModuleSpec::parse_arg("missing_eq").is_err());
        assert!(LoRAModuleSpec::parse_arg("=only_path").is_err());
        assert!(LoRAModuleSpec::parse_arg("only_name=").is_err());
        assert!(LoRAModuleSpec::parse_many(&["dup=/a".into(), "dup=/b".into()]).is_err());

        let bad_rank = LoRAConfig {
            enable_lora: true,
            max_lora_rank: 0,
            ..Default::default()
        };
        assert!(bad_rank.validate().is_err());

        let bad_cpu = LoRAConfig {
            enable_lora: true,
            max_loras: 4,
            max_cpu_loras: Some(2),
            ..Default::default()
        };
        assert!(bad_cpu.validate().is_err());

        let valid = LoRAConfig {
            enable_lora: true,
            max_loras: 4,
            max_lora_rank: 16,
            max_cpu_loras: None,
            lora_dtype: LoRADtype::Bf16,
            lora_modules: kv,
            ..Default::default()
        };
        assert_eq!(valid.effective_max_cpu_loras(), 4);
        valid.validate().unwrap();
    }
}
