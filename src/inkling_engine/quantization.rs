//! Unified `QuantizationConfig` registry (#129) and CUTLASS `SfAtom` 128x4 scale
//! swizzling / quantized weight repacking helpers (#160).
//!
//! Pure-Rust implementation with zero Python dependencies; compiles and passes unit
//! tests under both `default` and `--features native`.

use crate::inkling_engine::config::InklingConfig;
use crate::inkling_engine::ffi::GpuArchInfo;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

/// CLI quantization selection flag (`--quantization` / `SPARK_PLUG_QUANTIZATION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum QuantCliMode {
    #[default]
    Auto,
    None,
    Nvfp4,
    Mxfp8,
    Fp8,
    Fp8Blockwise,
    CompressedTensors,
    ModelOpt,
    Quark,
}

impl QuantCliMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Nvfp4 => "nvfp4",
            Self::Mxfp8 => "mxfp8",
            Self::Fp8 => "fp8",
            Self::Fp8Blockwise => "fp8_blockwise",
            Self::CompressedTensors => "compressed_tensors",
            Self::ModelOpt => "modelopt",
            Self::Quark => "quark",
        }
    }
}

impl fmt::Display for QuantCliMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QuantCliMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "auto" => Ok(Self::Auto),
            "none" | "unquantized" | "bf16" | "fp16" => Ok(Self::None),
            "nvfp4" | "modelopt_nvfp4" => Ok(Self::Nvfp4),
            "mxfp8" | "modelopt_mxfp8" => Ok(Self::Mxfp8),
            "fp8" => Ok(Self::Fp8),
            "fp8_blockwise" | "fp8_block" | "block_fp8" => Ok(Self::Fp8Blockwise),
            "compressed_tensors" => Ok(Self::CompressedTensors),
            "modelopt" => Ok(Self::ModelOpt),
            "quark" => Ok(Self::Quark),
            _ => Err(format!(
                "unsupported quantization mode '{}': expected auto|none|nvfp4|mxfp8|fp8|fp8_blockwise|compressed_tensors|modelopt|quark",
                s.trim()
            )),
        }
    }
}

/// Resolved quantization method for a checkpoint or layer (#129).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum QuantMethod {
    #[default]
    None,
    ModelOptNvfp4,
    ModelOptMxfp8,
    Fp8Blockwise128,
    Fp8ScaledMm,
    CompressedTensors,
    Quark,
}

impl QuantMethod {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ModelOptNvfp4 => "modelopt_nvfp4",
            Self::ModelOptMxfp8 => "modelopt_mxfp8",
            Self::Fp8Blockwise128 => "fp8_blockwise_128",
            Self::Fp8ScaledMm => "fp8_scaled_mm",
            Self::CompressedTensors => "compressed_tensors",
            Self::Quark => "quark",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ActivationScheme {
    Dynamic,
    Static,
    #[default]
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ScaleGranularity {
    #[default]
    PerTensor,
    PerChannel,
    PerGroup(usize),
    Block2D([usize; 2]),
    Nvfp4Block16,
    Mxfp8Block32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerQuantScheme {
    pub method: QuantMethod,
    pub weight_bits: u8,
    pub act_bits: u8,
    pub group_size: Option<usize>,
    pub weight_block_size: Option<[usize; 2]>,
    pub scale_granularity: ScaleGranularity,
    pub activation_scheme: ActivationScheme,
}

impl Default for LayerQuantScheme {
    fn default() -> Self {
        Self::unquantized()
    }
}

impl LayerQuantScheme {
    pub fn unquantized() -> Self {
        Self {
            method: QuantMethod::None,
            weight_bits: 16,
            act_bits: 16,
            group_size: None,
            weight_block_size: None,
            scale_granularity: ScaleGranularity::PerTensor,
            activation_scheme: ActivationScheme::None,
        }
    }

    pub fn nvfp4() -> Self {
        Self {
            method: QuantMethod::ModelOptNvfp4,
            weight_bits: 4,
            act_bits: 4,
            group_size: Some(16),
            weight_block_size: None,
            scale_granularity: ScaleGranularity::Nvfp4Block16,
            activation_scheme: ActivationScheme::Dynamic,
        }
    }

    pub fn mxfp8() -> Self {
        Self {
            method: QuantMethod::ModelOptMxfp8,
            weight_bits: 8,
            act_bits: 8,
            group_size: Some(32),
            weight_block_size: None,
            scale_granularity: ScaleGranularity::Mxfp8Block32,
            activation_scheme: ActivationScheme::Dynamic,
        }
    }

    pub fn fp8_blockwise(block: [usize; 2]) -> Self {
        Self {
            method: QuantMethod::Fp8Blockwise128,
            weight_bits: 8,
            act_bits: 8,
            group_size: None,
            weight_block_size: Some(block),
            scale_granularity: ScaleGranularity::Block2D(block),
            activation_scheme: ActivationScheme::Dynamic,
        }
    }

    pub fn fp8_scaled_mm(act_scheme: ActivationScheme) -> Self {
        Self {
            method: QuantMethod::Fp8ScaledMm,
            weight_bits: 8,
            act_bits: 8,
            group_size: None,
            weight_block_size: None,
            scale_granularity: ScaleGranularity::PerTensor,
            activation_scheme: act_scheme,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum QuantConfigSource {
    #[default]
    None,
    ConfigJson,
    HfQuantConfigJson,
    CliOverride,
    Inkling2TensorSniff,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct QuantizationConfig {
    pub method: QuantMethod,
    pub default_scheme: LayerQuantScheme,
    pub modules_to_not_convert: Vec<String>,
    pub layer_overrides: HashMap<String, LayerQuantScheme>,
    pub kv_cache_quant: Option<String>,
    pub source: QuantConfigSource,
}

impl QuantizationConfig {
    pub fn unquantized() -> Self {
        Self {
            method: QuantMethod::None,
            default_scheme: LayerQuantScheme::unquantized(),
            modules_to_not_convert: Vec::new(),
            layer_overrides: HashMap::new(),
            kv_cache_quant: None,
            source: QuantConfigSource::None,
        }
    }

    /// Load and reconcile quantization configuration from `config.json` (`InklingConfig`),
    /// `hf_quant_config.json`, and CLI `--quantization`.
    pub fn from_model_dir(
        model_dir: &Path,
        cfg: &InklingConfig,
        cli_mode: QuantCliMode,
    ) -> Result<Self, String> {
        let hf_quant_path = model_dir.join("hf_quant_config.json");
        let hf_quant_val: Option<serde_json::Value> = if hf_quant_path.is_file() {
            let raw = std::fs::read_to_string(&hf_quant_path).map_err(|e| {
                format!("failed to read {}: {}", hf_quant_path.display(), e)
            })?;
            let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
                format!("failed to parse {}: {}", hf_quant_path.display(), e)
            })?;
            Some(val)
        } else {
            None
        };

        Self::from_json_sources(
            cfg.quantization_config.as_ref(),
            hf_quant_val.as_ref(),
            cli_mode,
        )
    }

    /// Parse `QuantizationConfig` directly from optional `config.json` `quantization_config`
    /// and `hf_quant_config.json` JSON values, reconciling with `cli_mode`.
    pub fn from_json_sources(
        config_json_quant: Option<&serde_json::Value>,
        hf_quant_json: Option<&serde_json::Value>,
        cli_mode: QuantCliMode,
    ) -> Result<Self, String> {
        if cli_mode == QuantCliMode::None {
            return Ok(Self {
                source: QuantConfigSource::CliOverride,
                ..Self::unquantized()
            });
        }

        let parsed_from_files = if let Some(val) = config_json_quant.filter(|v| !v.is_null()) {
            Some(parse_quant_value(val, QuantConfigSource::ConfigJson)?)
        } else if let Some(val) = hf_quant_json.filter(|v| !v.is_null()) {
            Some(parse_quant_value(val, QuantConfigSource::HfQuantConfigJson)?)
        } else {
            None
        };

        match (parsed_from_files, cli_mode) {
            (Some(mut qcfg), QuantCliMode::Auto) => {
                // If hf_quant_config.json has extra exclude_modules not in config.json, merge them.
                if config_json_quant.is_some() {
                    if let Some(hf_val) = hf_quant_json.filter(|v| !v.is_null()) {
                        let extra_ex = collect_exclusions(hf_val);
                        for ex in extra_ex {
                            if !qcfg.modules_to_not_convert.contains(&ex) {
                                qcfg.modules_to_not_convert.push(ex);
                            }
                        }
                    }
                }
                Ok(qcfg)
            }
            (Some(qcfg), explicit) => {
                if !cli_mode_compatible_with_config(explicit, &qcfg) {
                    return Err(format!(
                        "--quantization={} conflicts with checkpoint quantization_config method '{}' (scheme '{}', {} bits)",
                        explicit.as_str(),
                        qcfg.method.as_str(),
                        qcfg.default_scheme.method.as_str(),
                        qcfg.default_scheme.weight_bits
                    ));
                }
                Ok(qcfg)
            }
            (None, QuantCliMode::Auto) => Ok(Self {
                method: QuantMethod::None,
                default_scheme: LayerQuantScheme::unquantized(),
                modules_to_not_convert: Vec::new(),
                layer_overrides: HashMap::new(),
                kv_cache_quant: None,
                source: QuantConfigSource::Inkling2TensorSniff,
            }),
            (None, explicit) => Ok(from_cli_mode_only(explicit)),
        }
    }

    /// Match `module_or_tensor` against `modules_to_not_convert` / `ignore` / `exclude`.
    /// Supports exact match, dot-segment prefix/suffix match (e.g. `"lm_head"`, `"unembed"`,
    /// `"model.llm.layers.0.mlp.gate"`), glob patterns (`*`), and `"re:..."` regular-like patterns.
    pub fn is_module_excluded(&self, module_or_tensor: &str) -> bool {
        let name = module_or_tensor.trim();
        if name.is_empty() {
            return false;
        }
        for pat in &self.modules_to_not_convert {
            let p = pat.trim();
            if p.is_empty() {
                continue;
            }
            if let Some(re_pat) = p.strip_prefix("re:") {
                if simple_regex_match(re_pat, name) {
                    return true;
                }
                continue;
            }
            if p.contains('*') {
                if wildcard_match(p, name) {
                    return true;
                }
                continue;
            }
            if name == p {
                return true;
            }
            // Dot-segment prefix: e.g. pattern "model.llm.embed" matches "model.llm.embed.weight"
            if name
                .strip_prefix(p)
                .is_some_and(|rest| rest.starts_with('.'))
            {
                return true;
            }
            // Dot-segment suffix (for short names like "lm_head" or "gate" or "gate.weight"):
            if !p.contains('.') {
                if name.split('.').any(|seg| seg == p) {
                    return true;
                }
            } else if name
                .strip_suffix(p)
                .is_some_and(|prefix| prefix.ends_with('.'))
            {
                return true;
            }
        }
        false
    }

    /// Return the resolved `LayerQuantScheme` for a named module/tensor.
    pub fn scheme_for_module(&self, module_name: &str) -> LayerQuantScheme {
        if self.is_module_excluded(module_name) {
            return LayerQuantScheme::unquantized();
        }
        if let Some(ov) = self.layer_overrides.get(module_name) {
            return ov.clone();
        }
        for (k, ov) in &self.layer_overrides {
            if module_name
                .strip_prefix(k.as_str())
                .is_some_and(|rest| rest.starts_with('.'))
                || (!k.contains('.') && module_name.split('.').any(|seg| seg == k))
            {
                return ov.clone();
            }
        }
        self.default_scheme.clone()
    }

    /// Resolve the MoE quantization scheme for layer `layer_idx` (`#129`).
    /// When checkpoint config lacks explicit `quantization_config` (`Inkling2TensorSniff`),
    /// falls back cleanly to tensor inspection (`w13_packed_u8`, `w13_weight` U8 -> NVFP4,
    /// `w13_weight` F8 -> FP8/MXFP8, else unquantized).
    pub fn resolve_moe_layer_scheme(
        &self,
        layer_idx: usize,
        tensor_meta: &dyn Fn(&str) -> Option<(String, Vec<usize>)>,
    ) -> LayerQuantScheme {
        let prefix = format!("model.llm.layers.{}.mlp.experts", layer_idx);
        if self.is_module_excluded(&prefix)
            || self.is_module_excluded(&format!("{}.w13_weight", prefix))
            || self.is_module_excluded(&format!("{}.w13_packed_u8", prefix))
        {
            return LayerQuantScheme::unquantized();
        }

        if self.source != QuantConfigSource::Inkling2TensorSniff {
            // Check per-layer overrides first (e.g. Quark layer_quant_config or CompressedTensors targets).
            let layer_key = format!("model.llm.layers.{}", layer_idx);
            if let Some(ov) = self.layer_overrides.get(&prefix).or_else(|| self.layer_overrides.get(&layer_key)) {
                return ov.clone();
            }
        }

        // Inkling-2-Mini mixed-precision tensor inspection (e.g., 0..19 NVFP4 U8, 20..23 MXFP8/FP8 F8_E4M3):
        // Authoritative tensor dtypes override global config.json quant_algo when mixed-precision layers exist.
        let w13_nv_key = format!("{}.w13_packed_u8", prefix);
        if tensor_meta(&w13_nv_key).is_some() {
            return LayerQuantScheme::nvfp4();
        }
        let w13_key = format!("{}.w13_weight", prefix);
        if let Some((dtype, _shape)) = tensor_meta(&w13_key) {
            let dt = dtype.to_ascii_uppercase();
            if dt == "U8" {
                return LayerQuantScheme::nvfp4();
            }
            if dt == "F8_E4M3" || dt == "F8_E5M2" {
                let scale_is_u8 = tensor_meta(&format!("{}_scale", w13_key))
                    .is_some_and(|(sd, _)| sd.to_ascii_uppercase() == "U8");
                if self.method == QuantMethod::ModelOptMxfp8 || scale_is_u8 {
                    return LayerQuantScheme::mxfp8();
                }
                if self.method == QuantMethod::Fp8Blockwise128 {
                    return LayerQuantScheme::fp8_blockwise([128, 128]);
                }
                return LayerQuantScheme::fp8_scaled_mm(ActivationScheme::Dynamic);
            }
            if dt == "BF16" || dt == "F16" || dt == "F32" {
                return LayerQuantScheme::unquantized();
            }
        }
        self.default_scheme.clone()
    }
}

fn cli_mode_compatible_with_config(cli: QuantCliMode, qcfg: &QuantizationConfig) -> bool {
    let method = qcfg.method;
    let scheme_method = qcfg.default_scheme.method;
    let w_bits = qcfg.default_scheme.weight_bits;
    match cli {
        QuantCliMode::Auto => true,
        QuantCliMode::None => method == QuantMethod::None,
        QuantCliMode::Nvfp4 => {
            scheme_method == QuantMethod::ModelOptNvfp4
                || (matches!(method, QuantMethod::CompressedTensors | QuantMethod::Quark)
                    && w_bits == 4)
        }
        QuantCliMode::Mxfp8 => scheme_method == QuantMethod::ModelOptMxfp8,
        QuantCliMode::Fp8 => {
            w_bits == 8
                && matches!(
                    scheme_method,
                    QuantMethod::Fp8ScaledMm
                        | QuantMethod::Fp8Blockwise128
                        | QuantMethod::CompressedTensors
                        | QuantMethod::Quark
                )
        }
        QuantCliMode::Fp8Blockwise => scheme_method == QuantMethod::Fp8Blockwise128,
        QuantCliMode::CompressedTensors => method == QuantMethod::CompressedTensors,
        QuantCliMode::ModelOpt => matches!(
            method,
            QuantMethod::ModelOptNvfp4 | QuantMethod::ModelOptMxfp8 | QuantMethod::Fp8ScaledMm
        ),
        QuantCliMode::Quark => method == QuantMethod::Quark,
    }
}

fn from_cli_mode_only(cli: QuantCliMode) -> QuantizationConfig {
    let (method, default_scheme) = match cli {
        QuantCliMode::Auto | QuantCliMode::None => {
            (QuantMethod::None, LayerQuantScheme::unquantized())
        }
        QuantCliMode::Nvfp4 | QuantCliMode::ModelOpt => {
            (QuantMethod::ModelOptNvfp4, LayerQuantScheme::nvfp4())
        }
        QuantCliMode::Mxfp8 => (QuantMethod::ModelOptMxfp8, LayerQuantScheme::mxfp8()),
        QuantCliMode::Fp8 => (
            QuantMethod::Fp8ScaledMm,
            LayerQuantScheme::fp8_scaled_mm(ActivationScheme::Dynamic),
        ),
        QuantCliMode::Fp8Blockwise => (
            QuantMethod::Fp8Blockwise128,
            LayerQuantScheme::fp8_blockwise([128, 128]),
        ),
        QuantCliMode::CompressedTensors => (
            QuantMethod::CompressedTensors,
            LayerQuantScheme::fp8_scaled_mm(ActivationScheme::Dynamic),
        ),
        QuantCliMode::Quark => (
            QuantMethod::Quark,
            LayerQuantScheme::fp8_scaled_mm(ActivationScheme::Dynamic),
        ),
    };
    QuantizationConfig {
        method,
        default_scheme,
        modules_to_not_convert: Vec::new(),
        layer_overrides: HashMap::new(),
        kv_cache_quant: None,
        source: QuantConfigSource::CliOverride,
    }
}

fn collect_exclusions(val: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    for key in ["modules_to_not_convert", "ignore", "exclude", "exclude_modules"] {
        if let Some(arr) = val.get(key).and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    let t = s.trim();
                    if !t.is_empty() && !out.iter().any(|x| x == t) {
                        out.push(t.to_string());
                    }
                }
            }
        }
    }
    out
}

fn parse_activation_scheme(val: Option<&serde_json::Value>) -> ActivationScheme {
    let Some(v) = val else {
        return ActivationScheme::None;
    };
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "dynamic" => ActivationScheme::Dynamic,
            "static" => ActivationScheme::Static,
            "none" | "" => ActivationScheme::None,
            _ => ActivationScheme::Dynamic,
        };
    }
    if let Some(obj) = v.as_object() {
        if let Some(dyn_flag) = obj.get("dynamic").and_then(|x| x.as_bool()) {
            return if dyn_flag {
                ActivationScheme::Dynamic
            } else {
                ActivationScheme::Static
            };
        }
    }
    ActivationScheme::Dynamic
}

fn parse_block_2d(val: Option<&serde_json::Value>) -> Option<[usize; 2]> {
    let arr = val?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let r = arr[0].as_u64()? as usize;
    let c = arr[1].as_u64()? as usize;
    if r == 0 || c == 0 {
        return None;
    }
    Some([r, c])
}

fn parse_quant_value(
    val: &serde_json::Value,
    source: QuantConfigSource,
) -> Result<QuantizationConfig, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "quantization_config must be a JSON object".to_string())?;

    let raw_method = obj
        .get("quant_method")
        .or_else(|| obj.get("quantization_method"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase().replace('-', "_"));

    let raw_algo = obj
        .get("quant_algo")
        .or_else(|| obj.get("quantization").and_then(|q| q.get("quant_algo")))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_uppercase());

    let exclusions = collect_exclusions(val);
    let kv_cache_quant = obj
        .get("kv_cache_quant_algo")
        .or_else(|| obj.get("kv_cache_scheme").and_then(|k| k.get("type")))
        .or_else(|| obj.get("quantization").and_then(|q| q.get("kv_cache_quant_algo")))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    // 1. ModelOpt (either quant_method="modelopt" or hf_quant_config.json with quant_algo)
    if raw_method.as_deref() == Some("modelopt")
        || (raw_method.is_none() && raw_algo.is_some())
    {
        let algo = raw_algo.as_deref().unwrap_or("NVFP4");
        let (method, default_scheme) = match algo {
            "NVFP4" | "W4A4_NVFP4" | "FP4" => {
                (QuantMethod::ModelOptNvfp4, LayerQuantScheme::nvfp4())
            }
            "MXFP8" | "W8A8_MXFP8" => (QuantMethod::ModelOptMxfp8, LayerQuantScheme::mxfp8()),
            "FP8" | "FP8_PER_CHANNEL" | "FP8_SCALED_MM" => (
                QuantMethod::Fp8ScaledMm,
                LayerQuantScheme::fp8_scaled_mm(ActivationScheme::Static),
            ),
            "FP8_BLOCKWISE" | "FP8_BLOCK" => (
                QuantMethod::Fp8Blockwise128,
                LayerQuantScheme::fp8_blockwise([128, 128]),
            ),
            other => {
                return Err(format!("unsupported ModelOpt quant_algo '{}'", other));
            }
        };
        return Ok(QuantizationConfig {
            method,
            default_scheme,
            modules_to_not_convert: exclusions,
            layer_overrides: HashMap::new(),
            kv_cache_quant,
            source,
        });
    }

    // 2. FP8 (blockwise 128x128 or scaled_mm)
    if raw_method.as_deref() == Some("fp8") {
        let block = parse_block_2d(obj.get("weight_block_size"));
        let act_scheme = parse_activation_scheme(obj.get("activation_scheme"));
        let eff_act = if act_scheme == ActivationScheme::None {
            ActivationScheme::Dynamic
        } else {
            act_scheme
        };
        let (method, default_scheme) = if let Some(b) = block {
            let mut s = LayerQuantScheme::fp8_blockwise(b);
            s.activation_scheme = eff_act;
            (QuantMethod::Fp8Blockwise128, s)
        } else {
            (
                QuantMethod::Fp8ScaledMm,
                LayerQuantScheme::fp8_scaled_mm(eff_act),
            )
        };
        return Ok(QuantizationConfig {
            method,
            default_scheme,
            modules_to_not_convert: exclusions,
            layer_overrides: HashMap::new(),
            kv_cache_quant,
            source,
        });
    }

    // 3. compressed-tensors
    if raw_method.as_deref() == Some("compressed_tensors") {
        return parse_compressed_tensors(obj, exclusions, kv_cache_quant, source);
    }

    // 4. AMD Quark
    if raw_method.as_deref() == Some("quark") {
        return parse_quark(obj, exclusions, kv_cache_quant, source);
    }

    // 5. Explicit none / unquantized
    if raw_method.as_deref() == Some("none") {
        return Ok(QuantizationConfig {
            source,
            ..unquantized_with(exclusions, kv_cache_quant)
        });
    }

    if let Some(m) = raw_method {
        return Err(format!("unsupported quantization quant_method '{}'", m));
    }

    Ok(unquantized_with(exclusions, kv_cache_quant))
}

fn unquantized_with(
    modules_to_not_convert: Vec<String>,
    kv_cache_quant: Option<String>,
) -> QuantizationConfig {
    QuantizationConfig {
        method: QuantMethod::None,
        default_scheme: LayerQuantScheme::unquantized(),
        modules_to_not_convert,
        layer_overrides: HashMap::new(),
        kv_cache_quant,
        source: QuantConfigSource::ConfigJson,
    }
}

fn parse_compressed_tensors(
    obj: &serde_json::Map<String, serde_json::Value>,
    exclusions: Vec<String>,
    kv_cache_quant: Option<String>,
    source: QuantConfigSource,
) -> Result<QuantizationConfig, String> {
    let format_str = obj
        .get("format")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let mut default_scheme = if format_str.contains("nvfp4") {
        let mut s = LayerQuantScheme::nvfp4();
        s.method = QuantMethod::CompressedTensors;
        s
    } else if format_str.contains("mxfp8") {
        let mut s = LayerQuantScheme::mxfp8();
        s.method = QuantMethod::CompressedTensors;
        s
    } else {
        let mut s = LayerQuantScheme::fp8_scaled_mm(ActivationScheme::Dynamic);
        s.method = QuantMethod::CompressedTensors;
        s
    };

    let mut layer_overrides = HashMap::new();
    let mut set_default = false;

    if let Some(groups) = obj.get("config_groups").and_then(|v| v.as_object()) {
        for (_group_name, group_val) in groups {
            let Some(g_obj) = group_val.as_object() else {
                continue;
            };
            let w_obj = g_obj.get("weights").and_then(|v| v.as_object());
            let a_obj = g_obj.get("input_activations").and_then(|v| v.as_object());
            let num_bits = w_obj
                .and_then(|w| w.get("num_bits"))
                .and_then(|v| v.as_u64())
                .unwrap_or(8) as u8;
            let w_type = w_obj
                .and_then(|w| w.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or("float")
                .to_ascii_lowercase();
            let strategy = w_obj
                .and_then(|w| w.get("strategy"))
                .and_then(|v| v.as_str())
                .unwrap_or("tensor")
                .to_ascii_lowercase();
            let group_size = w_obj
                .and_then(|w| w.get("group_size"))
                .and_then(|v| v.as_u64())
                .map(|g| g as usize);
            let block_struct =
                parse_block_2d(w_obj.and_then(|w| w.get("block_structure")));
            let act_bits = a_obj
                .and_then(|a| a.get("num_bits"))
                .and_then(|v| v.as_u64())
                .unwrap_or(16) as u8;
            let act_scheme = parse_activation_scheme(g_obj.get("input_activations"));

            let (method, scale_granularity) = if num_bits == 4 && w_type == "float" {
                (QuantMethod::ModelOptNvfp4, ScaleGranularity::Nvfp4Block16)
            } else if num_bits == 8 && w_type == "float" && strategy == "group" && group_size == Some(32) {
                (QuantMethod::ModelOptMxfp8, ScaleGranularity::Mxfp8Block32)
            } else if num_bits == 8 && w_type == "float" && (strategy == "block" || block_struct.is_some()) {
                (
                    QuantMethod::Fp8Blockwise128,
                    ScaleGranularity::Block2D(block_struct.unwrap_or([128, 128])),
                )
            } else {
                let gran = match strategy.as_str() {
                    "channel" => ScaleGranularity::PerChannel,
                    "group" => ScaleGranularity::PerGroup(group_size.unwrap_or(128)),
                    "block" => ScaleGranularity::Block2D(block_struct.unwrap_or([128, 128])),
                    _ => ScaleGranularity::PerTensor,
                };
                (QuantMethod::CompressedTensors, gran)
            };

            let scheme = LayerQuantScheme {
                method,
                weight_bits: num_bits,
                act_bits,
                group_size,
                weight_block_size: block_struct,
                scale_granularity,
                activation_scheme: act_scheme,
            };

            let targets: Vec<String> = g_obj
                .get("targets")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|t| t.as_str().map(ToString::to_string))
                        .collect()
                })
                .unwrap_or_default();

            if targets.is_empty() || targets.iter().any(|t| t == "Linear") {
                if !set_default {
                    default_scheme = scheme.clone();
                    set_default = true;
                }
            } else {
                for t in targets {
                    layer_overrides.insert(t, scheme.clone());
                }
            }
        }
    }

    Ok(QuantizationConfig {
        method: QuantMethod::CompressedTensors,
        default_scheme,
        modules_to_not_convert: exclusions,
        layer_overrides,
        kv_cache_quant,
        source,
    })
}

fn parse_quark_spec(spec: &serde_json::Map<String, serde_json::Value>) -> LayerQuantScheme {
    let w_obj = spec.get("weight").and_then(|v| v.as_object());
    let a_obj = spec.get("input_tensors").and_then(|v| v.as_object());
    let dtype = w_obj
        .and_then(|w| w.get("dtype"))
        .and_then(|v| v.as_str())
        .unwrap_or("fp8_e4m3")
        .to_ascii_lowercase();
    let qscheme = w_obj
        .and_then(|w| w.get("qscheme"))
        .and_then(|v| v.as_str())
        .unwrap_or("per_tensor")
        .to_ascii_lowercase();
    let group_size = w_obj
        .and_then(|w| w.get("group_size"))
        .and_then(|v| v.as_u64())
        .map(|g| g as usize);
    let is_dynamic = a_obj
        .and_then(|a| a.get("is_dynamic"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    if dtype.contains("fp4") {
        let mut s = LayerQuantScheme::nvfp4();
        s.group_size = group_size.or(Some(16));
        s.activation_scheme = if is_dynamic {
            ActivationScheme::Dynamic
        } else {
            ActivationScheme::Static
        };
        s
    } else if dtype.contains("mxfp8") || (dtype.contains("fp8") && qscheme == "per_group" && group_size == Some(32)) {
        let mut s = LayerQuantScheme::mxfp8();
        s.activation_scheme = if is_dynamic {
            ActivationScheme::Dynamic
        } else {
            ActivationScheme::Static
        };
        s
    } else {
        let gran = if qscheme.contains("channel") {
            ScaleGranularity::PerChannel
        } else if qscheme.contains("group") {
            ScaleGranularity::PerGroup(group_size.unwrap_or(128))
        } else {
            ScaleGranularity::PerTensor
        };
        LayerQuantScheme {
            method: QuantMethod::Quark,
            weight_bits: 8,
            act_bits: if a_obj.is_some() { 8 } else { 16 },
            group_size,
            weight_block_size: None,
            scale_granularity: gran,
            activation_scheme: if a_obj.is_none() {
                ActivationScheme::None
            } else if is_dynamic {
                ActivationScheme::Dynamic
            } else {
                ActivationScheme::Static
            },
        }
    }
}

fn parse_quark(
    obj: &serde_json::Map<String, serde_json::Value>,
    exclusions: Vec<String>,
    kv_cache_quant: Option<String>,
    source: QuantConfigSource,
) -> Result<QuantizationConfig, String> {
    let default_scheme = obj
        .get("global_quant_config")
        .and_then(|v| v.as_object())
        .map(parse_quark_spec)
        .unwrap_or_else(|| {
            let mut s = LayerQuantScheme::fp8_scaled_mm(ActivationScheme::Dynamic);
            s.method = QuantMethod::Quark;
            s
        });

    let mut layer_overrides = HashMap::new();
    if let Some(lq) = obj.get("layer_quant_config").and_then(|v| v.as_object()) {
        for (layer_pat, spec_val) in lq {
            if let Some(spec_obj) = spec_val.as_object() {
                layer_overrides.insert(layer_pat.clone(), parse_quark_spec(spec_obj));
            }
        }
    }

    Ok(QuantizationConfig {
        method: QuantMethod::Quark,
        default_scheme,
        modules_to_not_convert: exclusions,
        layer_overrides,
        kv_cache_quant,
        source,
    })
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut match_ti) = (None, 0usize);

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            match_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Pure-Rust subset matcher for `re:...` module exclusion patterns (supports `^`, `$`,
/// `.*`, `.`, escaped `\.`, `[0-9]+`, `\d+`, and alternation `a|b`) with zero extra crates.
fn simple_regex_match(pattern: &str, text: &str) -> bool {
    for branch in pattern.split('|') {
        if simple_regex_branch_match(branch, text) {
            return true;
        }
    }
    false
}

fn simple_regex_branch_match(pattern: &str, text: &str) -> bool {
    let anchored_start = pattern.starts_with('^');
    let anchored_end = pattern.ends_with('$');
    let core = pattern
        .strip_prefix('^')
        .unwrap_or(pattern)
        .strip_suffix('$')
        .unwrap_or_else(|| pattern.strip_prefix('^').unwrap_or(pattern));

    // Convert regex core tokens into simple glob-like match over characters.
    let chars: Vec<char> = text.chars().collect();
    let tokens = parse_simple_regex_tokens(core);
    if anchored_start {
        match_tokens(&tokens, &chars, 0, anchored_end)
    } else {
        for start in 0..=chars.len() {
            if match_tokens(&tokens, &chars, start, anchored_end) {
                return true;
            }
        }
        false
    }
}

#[derive(Clone, Debug)]
enum ReTok {
    Lit(char),
    Any,
    Digit,
    Star(Box<ReTok>),
    Plus(Box<ReTok>),
}

fn parse_simple_regex_tokens(core: &str) -> Vec<ReTok> {
    let raw: Vec<char> = core.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let base = if raw[i] == '\\' && i + 1 < raw.len() {
            i += 1;
            if raw[i] == 'd' {
                ReTok::Digit
            } else {
                ReTok::Lit(raw[i])
            }
        } else if raw[i] == '.' {
            ReTok::Any
        } else if raw[i] == '[' {
            // Handle simple [0-9]
            if i + 4 < raw.len() && raw[i + 1] == '0' && raw[i + 2] == '-' && raw[i + 3] == '9' && raw[i + 4] == ']' {
                i += 4;
                ReTok::Digit
            } else {
                ReTok::Lit(raw[i])
            }
        } else {
            ReTok::Lit(raw[i])
        };
        i += 1;
        if i < raw.len() && raw[i] == '*' {
            out.push(ReTok::Star(Box::new(base)));
            i += 1;
        } else if i < raw.len() && raw[i] == '+' {
            out.push(ReTok::Plus(Box::new(base)));
            i += 1;
        } else {
            out.push(base);
        }
    }
    out
}

fn tok_matches_char(tok: &ReTok, c: char) -> bool {
    match tok {
        ReTok::Lit(x) => *x == c,
        ReTok::Any => true,
        ReTok::Digit => c.is_ascii_digit(),
        ReTok::Star(_) | ReTok::Plus(_) => false,
    }
}

fn match_tokens(tokens: &[ReTok], chars: &[char], pos: usize, anchored_end: bool) -> bool {
    if tokens.is_empty() {
        return !anchored_end || pos == chars.len();
    }
    match &tokens[0] {
        ReTok::Star(inner) => {
            if match_tokens(&tokens[1..], chars, pos, anchored_end) {
                return true;
            }
            let mut k = pos;
            while k < chars.len() && tok_matches_char(inner, chars[k]) {
                k += 1;
                if match_tokens(&tokens[1..], chars, k, anchored_end) {
                    return true;
                }
            }
            false
        }
        ReTok::Plus(inner) => {
            let mut k = pos;
            while k < chars.len() && tok_matches_char(inner, chars[k]) {
                k += 1;
                if match_tokens(&tokens[1..], chars, k, anchored_end) {
                    return true;
                }
            }
            false
        }
        single => {
            if pos < chars.len() && tok_matches_char(single, chars[pos]) {
                match_tokens(&tokens[1..], chars, pos + 1, anchored_end)
            } else {
                false
            }
        }
    }
}

// ============================================================================
// #160 — CUTLASS SfAtom 128x4 Scale Swizzling & Weight Repacking Helpers
// ============================================================================

/// Scale factor layout format for Tensor Core GEMM / MoE execution (#160).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SwizzleFormat {
    /// Linear row-major `[E, rows, k_blocks]` (used by M4 CUDA kernels & non-Blackwell fallback).
    #[default]
    Identity,
    /// CUTLASS 128x4 `SfAtom` layout for NVFP4 (`FP8 E4M3`, `SFVecSize = 16`).
    CutlassSfAtomNvfp4,
    /// CUTLASS 128x4 `SfAtom` layout for MXFP8 (`UE8M0`, `SFVecSize = 32`).
    CutlassSfAtomMxfp8,
}

impl SwizzleFormat {
    pub fn for_arch(method: QuantMethod, arch: &GpuArchInfo) -> Self {
        if !arch.is_blackwell() {
            return Self::Identity;
        }
        match method {
            QuantMethod::ModelOptNvfp4 => Self::CutlassSfAtomNvfp4,
            QuantMethod::ModelOptMxfp8 => Self::CutlassSfAtomMxfp8,
            _ => Self::Identity,
        }
    }
}

/// Compute padded byte length for CUTLASS 128x4 `SfAtom` swizzled scales:
/// `num_experts * padded_rows * padded_k_blocks`, where `padded_rows = ceil(rows / 128) * 128`
/// and `padded_k_blocks = ceil(k_blocks / 4) * 4`.
pub fn swizzled_scale_len(
    num_experts: usize,
    rows: usize,
    k_blocks: usize,
) -> Result<usize, String> {
    if num_experts == 0 || rows == 0 || k_blocks == 0 {
        return Err(format!(
            "swizzled_scale_len requires positive dims, got ({}, {}, {})",
            num_experts, rows, k_blocks
        ));
    }
    let padded_rows = rows
        .checked_next_multiple_of(128)
        .ok_or_else(|| "padded_rows overflow".to_string())?;
    let padded_k_blocks = k_blocks
        .checked_next_multiple_of(4)
        .ok_or_else(|| "padded_k_blocks overflow".to_string())?;
    num_experts
        .checked_mul(padded_rows)
        .and_then(|v| v.checked_mul(padded_k_blocks))
        .ok_or_else(|| "swizzled_scale_len byte size overflow".to_string())
}

/// Swizzle linear `[num_experts, rows, k_blocks]` 1-byte scales into CUTLASS `SfAtom` 128x4 layout:
/// ```text
/// row_tile = r / 128, k_tile = c / 4,
/// r_group = (r % 128) / 32, r_local = r % 32, c_local = c % 4
/// swizzled_idx = e * expert_stride + row_tile * (k_tiles * 512) + k_tile * 512
///              + r_local * 16 + r_group * 4 + c_local
/// ```
/// Padding slots outside `(rows, k_blocks)` are zero-filled (`0u8`).
pub fn swizzle_scales_sf_atom_128x4(
    src: &[u8],
    num_experts: usize,
    rows: usize,
    k_blocks: usize,
) -> Result<Vec<u8>, String> {
    let expected_src = num_experts
        .checked_mul(rows)
        .and_then(|v| v.checked_mul(k_blocks))
        .ok_or_else(|| "source scale size overflow".to_string())?;
    if src.len() != expected_src {
        return Err(format!(
            "swizzle_scales_sf_atom_128x4: expected {} bytes for [{}, {}, {}], got {}",
            expected_src,
            num_experts,
            rows,
            k_blocks,
            src.len()
        ));
    }
    let total_dst = swizzled_scale_len(num_experts, rows, k_blocks)?;
    let padded_rows = rows.next_multiple_of(128);
    let padded_k_blocks = k_blocks.next_multiple_of(4);
    let k_tiles = padded_k_blocks / 4;
    let dst_expert_stride = padded_rows * padded_k_blocks;
    let src_expert_stride = rows * k_blocks;

    let mut dst = vec![0u8; total_dst];
    for e in 0..num_experts {
        let src_e = &src[e * src_expert_stride..(e + 1) * src_expert_stride];
        let dst_e = &mut dst[e * dst_expert_stride..(e + 1) * dst_expert_stride];
        for r in 0..rows {
            let row_tile = r / 128;
            let r_in_tile = r % 128;
            let r_group = r_in_tile / 32;
            let r_local = r % 32;
            let row_tile_base = row_tile * k_tiles * 512;
            for c in 0..k_blocks {
                let k_tile = c / 4;
                let c_local = c % 4;
                let dst_idx = row_tile_base + k_tile * 512 + r_local * 16 + r_group * 4 + c_local;
                dst_e[dst_idx] = src_e[r * k_blocks + c];
            }
        }
    }
    Ok(dst)
}

pub fn swizzle_nvfp4_scales(
    src: &[u8],
    num_experts: usize,
    rows: usize,
    k_blocks: usize,
) -> Result<Vec<u8>, String> {
    swizzle_scales_sf_atom_128x4(src, num_experts, rows, k_blocks)
}

pub fn swizzle_mxfp8_scales(
    src: &[u8],
    num_experts: usize,
    rows: usize,
    k_blocks: usize,
) -> Result<Vec<u8>, String> {
    swizzle_scales_sf_atom_128x4(src, num_experts, rows, k_blocks)
}

/// Exact inverse of `swizzle_scales_sf_atom_128x4` for unit verification and diagnostics.
pub fn unswizzle_scales_sf_atom_128x4(
    swizzled: &[u8],
    num_experts: usize,
    rows: usize,
    k_blocks: usize,
) -> Result<Vec<u8>, String> {
    let expected_swizzled = swizzled_scale_len(num_experts, rows, k_blocks)?;
    if swizzled.len() != expected_swizzled {
        return Err(format!(
            "unswizzle_scales_sf_atom_128x4: expected {} bytes for [{}, {}, {}], got {}",
            expected_swizzled,
            num_experts,
            rows,
            k_blocks,
            swizzled.len()
        ));
    }
    let padded_rows = rows.next_multiple_of(128);
    let padded_k_blocks = k_blocks.next_multiple_of(4);
    let k_tiles = padded_k_blocks / 4;
    let dst_expert_stride = padded_rows * padded_k_blocks;
    let src_expert_stride = rows * k_blocks;

    let mut out = vec![0u8; num_experts * src_expert_stride];
    for e in 0..num_experts {
        let src_e = &swizzled[e * dst_expert_stride..(e + 1) * dst_expert_stride];
        let out_e = &mut out[e * src_expert_stride..(e + 1) * src_expert_stride];
        for r in 0..rows {
            let row_tile = r / 128;
            let r_in_tile = r % 128;
            let r_group = r_in_tile / 32;
            let r_local = r % 32;
            let row_tile_base = row_tile * k_tiles * 512;
            for c in 0..k_blocks {
                let k_tile = c / 4;
                let c_local = c % 4;
                let idx = row_tile_base + k_tile * 512 + r_local * 16 + r_group * 4 + c_local;
                out_e[r * k_blocks + c] = src_e[idx];
            }
        }
    }
    Ok(out)
}

/// Repack `[K/2, N]` packed 4-bit weights (low nibble = even k, high nibble = odd k)
/// into K-major row-major `[N, K/2]` layout matching `decode_fp4_e2m1` (#160).
pub fn repack_packed_u4_transpose_2d(
    src_col_major: &[u8],
    k_elems: usize,
    n_cols: usize,
) -> Result<Vec<u8>, String> {
    if k_elems % 2 != 0 {
        return Err(format!(
            "repack_packed_u4_transpose_2d requires even k_elems, got {}",
            k_elems
        ));
    }
    let k_bytes = k_elems / 2;
    let expected = k_bytes
        .checked_mul(n_cols)
        .ok_or_else(|| "repack_packed_u4_transpose_2d size overflow".to_string())?;
    if src_col_major.len() != expected {
        return Err(format!(
            "repack_packed_u4_transpose_2d: expected {} bytes for [{}, {}], got {}",
            expected,
            k_bytes,
            n_cols,
            src_col_major.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    for kb in 0..k_bytes {
        let src_row = &src_col_major[kb * n_cols..(kb + 1) * n_cols];
        for n in 0..n_cols {
            dst[n * k_bytes + kb] = src_row[n];
        }
    }
    Ok(dst)
}

/// Repack ModelOpt / `compressed-tensors` `int32`/`uint32` packed-8-nibble FP4 weights
/// (`[rows, K/8]` little-endian `u32`) into K-major `[rows, K/2]` `u8` (`low = even k`, `high = odd k`).
pub fn repack_u32_fp4_to_u8_k_major(
    src_u32_le: &[u8],
    rows: usize,
    k_elems: usize,
) -> Result<Vec<u8>, String> {
    if k_elems % 8 != 0 {
        return Err(format!(
            "repack_u32_fp4_to_u8_k_major requires k_elems divisible by 8, got {}",
            k_elems
        ));
    }
    let k_words = k_elems / 8;
    let expected_src = rows
        .checked_mul(k_words)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| "repack_u32_fp4_to_u8_k_major size overflow".to_string())?;
    if src_u32_le.len() != expected_src {
        return Err(format!(
            "repack_u32_fp4_to_u8_k_major: expected {} bytes for [{}, {}] u32, got {}",
            expected_src,
            rows,
            k_words,
            src_u32_le.len()
        ));
    }
    let k_bytes = k_elems / 2;
    let mut dst = Vec::with_capacity(rows * k_bytes);
    for chunk in src_u32_le.chunks_exact(4) {
        let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        for pair in 0..4 {
            let even_nib = ((word >> (pair * 8)) & 0x0F) as u8;
            let odd_nib = ((word >> (pair * 8 + 4)) & 0x0F) as u8;
            dst.push(even_nib | (odd_nib << 4));
        }
    }
    Ok(dst)
}

/// Transpose `[rows, cols]` 2D tensor with `elem_bytes` per element into `[cols, rows]`.
pub fn repack_bf16_or_fp8_transpose_2d(
    src: &[u8],
    rows: usize,
    cols: usize,
    elem_bytes: usize,
) -> Result<Vec<u8>, String> {
    if elem_bytes == 0 {
        return Err("elem_bytes must be > 0".to_string());
    }
    let expected = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(elem_bytes))
        .ok_or_else(|| "repack_bf16_or_fp8_transpose_2d size overflow".to_string())?;
    if src.len() != expected {
        return Err(format!(
            "repack_bf16_or_fp8_transpose_2d: expected {} bytes for [{}, {}, elem={}], got {}",
            expected,
            rows,
            cols,
            elem_bytes,
            src.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    for r in 0..rows {
        for c in 0..cols {
            let s_off = (r * cols + c) * elem_bytes;
            let d_off = (c * rows + r) * elem_bytes;
            dst[d_off..d_off + elem_bytes].copy_from_slice(&src[s_off..s_off + elem_bytes]);
        }
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_quant_cli_mode_parsing() {
        assert_eq!(QuantCliMode::from_str("auto").unwrap(), QuantCliMode::Auto);
        assert_eq!(QuantCliMode::from_str("NONE").unwrap(), QuantCliMode::None);
        assert_eq!(QuantCliMode::from_str("nvfp4").unwrap(), QuantCliMode::Nvfp4);
        assert_eq!(QuantCliMode::from_str("mxfp8").unwrap(), QuantCliMode::Mxfp8);
        assert_eq!(QuantCliMode::from_str("fp8").unwrap(), QuantCliMode::Fp8);
        assert_eq!(
            QuantCliMode::from_str("fp8-blockwise").unwrap(),
            QuantCliMode::Fp8Blockwise
        );
        assert_eq!(
            QuantCliMode::from_str("compressed-tensors").unwrap(),
            QuantCliMode::CompressedTensors
        );
        assert_eq!(QuantCliMode::from_str("modelopt").unwrap(), QuantCliMode::ModelOpt);
        assert_eq!(QuantCliMode::from_str("quark").unwrap(), QuantCliMode::Quark);
        assert!(QuantCliMode::from_str("bogus_quant_xyz").is_err());
    }

    #[test]
    fn test_parse_all_quant_formats_and_exclusions() {
        // 1. ModelOpt NVFP4 via hf_quant_config.json
        let hf_nvfp4 = json!({
            "quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"},
            "exclude_modules": ["lm_head", "re:model\\.llm\\.layers\\.0\\.mlp\\.gate"]
        });
        let q_nv = QuantizationConfig::from_json_sources(None, Some(&hf_nvfp4), QuantCliMode::Auto).unwrap();
        assert_eq!(q_nv.method, QuantMethod::ModelOptNvfp4);
        assert_eq!(q_nv.default_scheme.weight_bits, 4);
        assert_eq!(q_nv.default_scheme.group_size, Some(16));
        assert_eq!(q_nv.kv_cache_quant.as_deref(), Some("FP8"));
        assert_eq!(q_nv.source, QuantConfigSource::HfQuantConfigJson);
        assert!(q_nv.is_module_excluded("model.llm.lm_head.weight"));
        assert!(q_nv.is_module_excluded("model.llm.layers.0.mlp.gate.weight"));
        assert!(!q_nv.is_module_excluded("model.llm.layers.1.mlp.gate.weight"));

        // 2. FP8 128x128 blockwise
        let fp8_bw = json!({
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["unembed"]
        });
        let q_bw = QuantizationConfig::from_json_sources(Some(&fp8_bw), None, QuantCliMode::Auto).unwrap();
        assert_eq!(q_bw.method, QuantMethod::Fp8Blockwise128);
        assert_eq!(q_bw.default_scheme.weight_block_size, Some([128, 128]));
        assert_eq!(q_bw.default_scheme.activation_scheme, ActivationScheme::Dynamic);
        assert!(q_bw.is_module_excluded("model.llm.unembed.weight"));

        // 3. FP8 scaled_mm
        let fp8_sm = json!({
            "quant_method": "fp8",
            "activation_scheme": "static"
        });
        let q_sm = QuantizationConfig::from_json_sources(Some(&fp8_sm), None, QuantCliMode::Auto).unwrap();
        assert_eq!(q_sm.method, QuantMethod::Fp8ScaledMm);
        assert_eq!(q_sm.default_scheme.activation_scheme, ActivationScheme::Static);

        // 4. compressed-tensors
        let ct = json!({
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "ignore": ["lm_head"],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 4, "type": "float", "strategy": "group", "group_size": 16},
                    "input_activations": {"num_bits": 4, "type": "float", "dynamic": true}
                }
            }
        });
        let q_ct = QuantizationConfig::from_json_sources(Some(&ct), None, QuantCliMode::Auto).unwrap();
        assert_eq!(q_ct.method, QuantMethod::CompressedTensors);
        assert_eq!(q_ct.default_scheme.weight_bits, 4);
        assert!(q_ct.is_module_excluded("lm_head"));

        // 5. Quark
        let qk = json!({
            "quant_method": "quark",
            "exclude": ["lm_head"],
            "global_quant_config": {
                "weight": {"dtype": "fp8_e4m3", "qscheme": "per_tensor"},
                "input_tensors": {"dtype": "fp8_e4m3", "is_dynamic": true}
            },
            "layer_quant_config": {
                "model.llm.layers.0": {
                    "weight": {"dtype": "mxfp8", "qscheme": "per_group", "group_size": 32}
                }
            }
        });
        let q_qk = QuantizationConfig::from_json_sources(Some(&qk), None, QuantCliMode::Auto).unwrap();
        assert_eq!(q_qk.method, QuantMethod::Quark);
        assert_eq!(q_qk.scheme_for_module("model.llm.layers.0.attn.wq_du").method, QuantMethod::ModelOptMxfp8);
        assert_eq!(q_qk.scheme_for_module("model.llm.lm_head").method, QuantMethod::None);

        // 6. Conflict rejection when CLI disagrees with checkpoint config
        assert!(QuantizationConfig::from_json_sources(Some(&fp8_bw), None, QuantCliMode::Nvfp4).is_err());
        // CLI none forces unquantized
        let forced_none = QuantizationConfig::from_json_sources(Some(&fp8_bw), None, QuantCliMode::None).unwrap();
        assert_eq!(forced_none.method, QuantMethod::None);
    }

    #[test]
    fn test_inkling2_mixed_precision_sniff_fallback() {
        let q = QuantizationConfig::from_json_sources(None, None, QuantCliMode::Auto).unwrap();
        assert_eq!(q.source, QuantConfigSource::Inkling2TensorSniff);
        let sniff = |name: &str| -> Option<(String, Vec<usize>)> {
            if name.starts_with("model.llm.layers.0.mlp.experts.w13_packed_u8") {
                Some(("U8".to_string(), vec![128, 512, 1024]))
            } else if name.starts_with("model.llm.layers.20.mlp.experts.w13_weight") {
                Some(("F8_E4M3".to_string(), vec![128, 512, 2048]))
            } else {
                None
            }
        };
        assert_eq!(q.resolve_moe_layer_scheme(0, &sniff).method, QuantMethod::ModelOptNvfp4);
        assert_eq!(q.resolve_moe_layer_scheme(20, &sniff).method, QuantMethod::Fp8ScaledMm);

        // Even when config.json says quant_algo=NVFP4, mixed-precision layers 20..23 with F8_E4M3 + U8 scale resolve to MXFP8
        let cfg_nv = serde_json::json!({"quant_method": "modelopt", "quant_algo": "NVFP4"});
        let q_cfg = QuantizationConfig::from_json_sources(Some(&cfg_nv), None, QuantCliMode::Auto).unwrap();
        assert_eq!(q_cfg.source, QuantConfigSource::ConfigJson);
        let mixed_sniff = |name: &str| -> Option<(String, Vec<usize>)> {
            if name == "model.llm.layers.0.mlp.experts.w13_weight" {
                Some(("U8".to_string(), vec![128, 2304, 1152]))
            } else if name == "model.llm.layers.20.mlp.experts.w13_weight" {
                Some(("F8_E4M3".to_string(), vec![128, 2304, 2304]))
            } else if name == "model.llm.layers.20.mlp.experts.w13_weight_scale" {
                Some(("U8".to_string(), vec![128, 2304, 72]))
            } else if name == "model.llm.layers.21.mlp.experts.w13_weight" {
                Some(("BF16".to_string(), vec![128, 2304, 2304]))
            } else {
                None
            }
        };
        assert_eq!(q_cfg.resolve_moe_layer_scheme(0, &mixed_sniff).method, QuantMethod::ModelOptNvfp4);
        assert_eq!(q_cfg.resolve_moe_layer_scheme(20, &mixed_sniff).method, QuantMethod::ModelOptMxfp8);
        assert_eq!(q_cfg.resolve_moe_layer_scheme(21, &mixed_sniff).method, QuantMethod::None);
    }

    #[test]
    fn test_sf_atom_128x4_swizzle_unswizzle_multi_tile_and_padding() {
        // Test rows > 128 (e.g., 133 -> padded 256) and k_blocks not mult of 4 (e.g., 5 -> padded 8)
        let num_experts = 2usize;
        let rows = 133usize;
        let k_blocks = 5usize;
        let mut linear = vec![0u8; num_experts * rows * k_blocks];
        for (i, b) in linear.iter_mut().enumerate() {
            *b = ((i * 37 + 11) % 251) as u8 + 1;
        }
        let swizzled = swizzle_nvfp4_scales(&linear, num_experts, rows, k_blocks).unwrap();
        assert_eq!(swizzled.len(), swizzled_scale_len(num_experts, rows, k_blocks).unwrap());
        assert_eq!(swizzled.len(), 2 * 256 * 8);

        // Verify r=128 lands in row_tile=1, r_group=0, r_local=0 (not r_group=4!)
        let k_tiles = 2usize; // padded_k_blocks=8 -> 2 k-tiles
        let r128_c0_idx = k_tiles * 512; // expert 0, row_tile=1, k_tile=0, r_local=0, r_group=0, c_local=0
        assert_eq!(swizzled[r128_c0_idx], linear[128 * k_blocks]);

        // Verify padding slots (e.g. c=3 when k_blocks=5, k_tile=1, c_local=1..4) are zero
        assert_eq!(swizzled[512 + 1], 0);

        let roundtrip = unswizzle_scales_sf_atom_128x4(&swizzled, num_experts, rows, k_blocks).unwrap();
        assert_eq!(roundtrip, linear);
    }

    #[test]
    fn test_repack_helpers() {
        // [K/2=2, N=3] -> [N=3, K/2=2]
        let col_major = vec![1, 2, 3, 4, 5, 6];
        let k_major = repack_packed_u4_transpose_2d(&col_major, 4, 3).unwrap();
        assert_eq!(k_major, vec![1, 4, 2, 5, 3, 6]);

        // u32 packed 8-nibbles: 0x76543210 -> [0x10, 0x32, 0x54, 0x76]
        let word = 0x7654_3210u32.to_le_bytes();
        let unpacked = repack_u32_fp4_to_u8_k_major(&word, 1, 8).unwrap();
        assert_eq!(unpacked, vec![0x10, 0x32, 0x54, 0x76]);

        // BF16 2x3 -> 3x2 transpose (elem_bytes=2)
        let bf16 = vec![1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6];
        let trans = repack_bf16_or_fp8_transpose_2d(&bf16, 2, 3, 2).unwrap();
        assert_eq!(trans, vec![1, 1, 4, 4, 2, 2, 5, 5, 3, 3, 6, 6]);
    }
}
