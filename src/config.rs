use clap::parser::ValueSource;
use clap::{ArgAction, CommandFactory, FromArgMatches, Parser};
use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::HashSet;
use std::ffi::OsString;
use std::fmt;
use std::path::Path;

fn deserialize_string_or_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct StringOrVecVisitor;

    impl<'de> Visitor<'de> for StringOrVecVisitor {
        type Value = Vec<String>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a string, comma-separated string, or sequence of strings")
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(value
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect())
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            self.visit_str(&value)
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut out = Vec::new();
            while let Some(elem) = seq.next_element::<String>()? {
                let trimmed = elem.trim().to_string();
                if !trimmed.is_empty() {
                    out.push(trimmed);
                }
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(StringOrVecVisitor)
}

fn deserialize_usize_or_vec<'de, D>(deserializer: D) -> Result<Vec<usize>, D::Error>
where
    D: Deserializer<'de>,
{
    struct UsizeOrVecVisitor;

    impl<'de> Visitor<'de> for UsizeOrVecVisitor {
        type Value = Vec<usize>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("an integer, comma-separated string, or sequence of integers")
        }

        fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(vec![value as usize])
        }

        fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            if value < 0 {
                return Err(de::Error::custom(format!(
                    "expected non-negative integer, got {}",
                    value
                )));
            }
            Ok(vec![value as usize])
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            let mut out = Vec::new();
            for part in value.split(',') {
                let t = part.trim();
                if !t.is_empty() {
                    let parsed = t.parse::<usize>().map_err(|e| {
                        de::Error::custom(format!("invalid integer '{}': {}", t, e))
                    })?;
                    out.push(parsed);
                }
            }
            Ok(out)
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            self.visit_str(&value)
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut out = Vec::new();
            while let Some(elem) = seq.next_element::<serde_json::Value>()? {
                match elem {
                    serde_json::Value::Number(n) => {
                        let v = n.as_u64().ok_or_else(|| {
                            de::Error::custom(format!("expected non-negative integer, got {}", n))
                        })?;
                        out.push(v as usize);
                    }
                    serde_json::Value::String(s) => {
                        let t = s.trim();
                        if !t.is_empty() {
                            let v = t.parse::<usize>().map_err(|e| {
                                de::Error::custom(format!("invalid integer '{}': {}", t, e))
                            })?;
                            out.push(v);
                        }
                    }
                    other => {
                        return Err(de::Error::custom(format!(
                            "expected integer or string in list, got {}",
                            other
                        )));
                    }
                }
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(UsizeOrVecVisitor)
}

fn parse_usize_allow_empty(s: &str) -> Result<usize, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(usize::MAX)
    } else {
        trimmed.parse::<usize>().map_err(|e| e.to_string())
    }
}

fn parse_u64_allow_empty(s: &str) -> Result<u64, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(u64::MAX)
    } else {
        trimmed.parse::<u64>().map_err(|e| e.to_string())
    }
}

fn parse_i64_allow_empty(s: &str) -> Result<i64, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(i64::MAX)
    } else {
        trimmed.parse::<i64>().map_err(|e| e.to_string())
    }
}

fn parse_u32_allow_empty(s: &str) -> Result<u32, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(u32::MAX)
    } else {
        trimmed.parse::<u32>().map_err(|e| e.to_string())
    }
}

fn parse_f32_allow_empty(s: &str) -> Result<f32, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(f32::NAN)
    } else {
        trimmed.parse::<f32>().map_err(|e| e.to_string())
    }
}

fn parse_f64_allow_empty(s: &str) -> Result<f64, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(f64::NAN)
    } else {
        trimmed.parse::<f64>().map_err(|e| e.to_string())
    }
}

fn parse_u16_allow_empty(s: &str) -> Result<u16, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(u16::MAX)
    } else {
        trimmed.parse::<u16>().map_err(|e| e.to_string())
    }
}

fn deserialize_lora_modules<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct LoraModulesVisitor;

    impl<'de> Visitor<'de> for LoraModulesVisitor {
        type Value = Vec<String>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a string, mapping, or sequence of strings/objects")
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                Ok(Vec::new())
            } else {
                Ok(vec![trimmed.to_string()])
            }
        }

        fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            self.visit_str(&value)
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
        where
            A: de::MapAccess<'de>,
        {
            let mut obj = serde_json::Map::new();
            while let Some((k, v)) = map.next_entry::<String, serde_json::Value>()? {
                obj.insert(k, v);
            }
            let s = serde_json::to_string(&serde_json::Value::Object(obj))
                .map_err(de::Error::custom)?;
            Ok(vec![s])
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut out = Vec::new();
            while let Some(elem) = seq.next_element::<serde_json::Value>()? {
                match elem {
                    serde_json::Value::String(s) => {
                        let t = s.trim();
                        if !t.is_empty() {
                            out.push(t.to_string());
                        }
                    }
                    serde_json::Value::Object(map) => {
                        let s = serde_json::to_string(&serde_json::Value::Object(map))
                            .map_err(de::Error::custom)?;
                        out.push(s);
                    }
                    other => {
                        return Err(de::Error::custom(format!(
                            "expected string or object in lora_modules, got {}",
                            other
                        )));
                    }
                }
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(LoraModulesVisitor)
}

#[derive(Parser, Debug, Clone, Deserialize)]
#[serde(default)]
#[command(name = "spark-plug", version, about = "Lightweight Rust inference engine gateway with queuing, concurrency, metrics, tracing, and recovery")]
pub struct Config {
    /// Listen address (e.g. 0.0.0.0:8080)
    #[arg(long, env = "SPARK_PLUG_LISTEN", default_value = "0.0.0.0:8080")]
    pub listen: String,

    /// Comma-separated upstream inference backend base URLs (e.g. http://127.0.0.1:8000)
    #[arg(long, env = "SPARK_PLUG_BACKENDS", value_delimiter = ',', default_value = "http://127.0.0.1:8000")]
    #[serde(deserialize_with = "deserialize_string_or_vec")]
    pub backends: Vec<String>,

    /// Exposed logical model name
    #[arg(long, env = "SPARK_PLUG_MODEL_NAME", default_value = "thinkingmachines/Inkling-2-Mini")]
    pub model_name: String,

    /// Optional LoRA adapter name to inject/route if client omits model
    #[arg(long, env = "SPARK_PLUG_LORA_ADAPTER")]
    pub lora_adapter: Option<String>,

    /// Maximum concurrent in-flight inference requests across backends
    #[arg(long, env = "SPARK_PLUG_MAX_CONCURRENCY", default_value_t = 32, value_parser = parse_usize_allow_empty)]
    pub max_concurrency: usize,

    /// Maximum queued requests waiting for a slot before returning 429
    #[arg(long, env = "SPARK_PLUG_MAX_QUEUE_DEPTH", default_value_t = 256, value_parser = parse_usize_allow_empty)]
    pub max_queue_depth: usize,

    /// Max milliseconds a request may wait in queue before returning 504
    #[arg(long, env = "SPARK_PLUG_QUEUE_TIMEOUT_MS", default_value_t = 30000, value_parser = parse_u64_allow_empty)]
    pub queue_timeout_ms: u64,

    /// Upstream request timeout in seconds
    #[arg(long, env = "SPARK_PLUG_REQUEST_TIMEOUT_SECS", default_value_t = 1800, value_parser = parse_u64_allow_empty)]
    pub request_timeout_secs: u64,

    /// Max retries across healthy backends on transient 5xx / transport errors
    #[arg(long, env = "SPARK_PLUG_MAX_RETRIES", default_value_t = 2, value_parser = parse_usize_allow_empty)]
    pub max_retries: usize,

    /// Consecutive failures before opening circuit breaker for a backend
    #[arg(long, env = "SPARK_PLUG_CB_THRESHOLD", default_value_t = 3, value_parser = parse_u32_allow_empty)]
    pub cb_failure_threshold: u32,

    /// Seconds a tripped circuit breaker stays open before half-open probe
    #[arg(long, env = "SPARK_PLUG_CB_COOLDOWN_SECS", default_value_t = 15, value_parser = parse_u64_allow_empty)]
    pub cb_cooldown_secs: u64,

    /// Health probe interval in seconds
    #[arg(long, env = "SPARK_PLUG_HEALTH_INTERVAL_SECS", default_value_t = 5, value_parser = parse_u64_allow_empty)]
    pub health_interval_secs: u64,

    /// Emit JSON-formatted structured logs
    #[arg(long, env = "SPARK_PLUG_JSON_LOGS", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub json_logs: bool,

    /// Optional path to local GGUF model for native in-process Candle engine (--features native|cuda)
    #[arg(long, env = "SPARK_PLUG_NATIVE_GGUF")]
    pub native_gguf: Option<String>,

    /// Path to tokenizer.json for native in-process Candle engine
    #[arg(long, env = "SPARK_PLUG_NATIVE_TOKENIZER")]
    pub native_tokenizer: Option<String>,

    /// Device preference for native Candle engine: auto | cuda:0 | cpu
    #[arg(long, env = "SPARK_PLUG_NATIVE_DEVICE", default_value = "auto")]
    pub native_device: String,

    /// Target TTFT SLO in milliseconds (tracked in Prometheus buckets & /v1/status)
    #[arg(long, env = "SPARK_PLUG_TTFT_SLO_MS", default_value_t = 50, value_parser = parse_u64_allow_empty)]
    pub ttft_slo_ms: u64,

    /// Optional path to Inkling-2-Mini safetensors checkpoint for Pure-Rust + CUDA Zero-vLLM engine
    #[arg(long, env = "SPARK_PLUG_INKLING_MODEL")]
    pub inkling_model: Option<String>,

    /// Path to compiled libspark_plug_kernels.so (NVIDIA DGX Spark GB10 sm_121a CUDA kernels)
    #[arg(long, env = "SPARK_PLUG_INKLING_KERNELS")]
    pub inkling_kernels: Option<String>,

    /// Optional Inkling-2-Mini loop core passes override (1 = 24L fast-lane, 3 = 48L lossless)
    #[arg(long, env = "SPARK_PLUG_INKLING_PASSES", value_parser = parse_usize_allow_empty)]
    pub inkling_passes: Option<usize>,

    /// Optional U-MoLT asymmetric prefill core passes override (e.g. 2-pass prefill + 3-pass decode, arXiv:2611.34923)
    #[arg(long, env = "SPARK_PLUG_INKLING_PREFILL_PASSES", value_parser = parse_usize_allow_empty)]
    pub inkling_prefill_passes: Option<usize>,

    /// Max paged KV cache blocks (16 tokens/block) for native Inkling engine (default 1024 = 16K ctx)
    #[arg(long, env = "SPARK_PLUG_INKLING_KV_BLOCKS", default_value_t = 1024, value_parser = parse_usize_allow_empty)]
    pub inkling_kv_blocks: usize,

    /// Enable native DSpark-7 (mtp.safetensors) speculative decoding on 3-pass lossless Inkling engine
    #[arg(long, env = "SPARK_PLUG_INKLING_DSPARK", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub inkling_dspark: bool,

    /// Enable training-free LoopCD-Logits (arXiv:2610.02185) contrastive decoding (Pass 3 vs Pass 1) on non-thinking blocks
    #[arg(long, env = "SPARK_PLUG_INKLING_LOOPCD", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub inkling_loopcd: bool,

    /// Max adaptive contrast strength omega_max for LoopCD-Logits (default 0.5)
    #[arg(long, env = "SPARK_PLUG_INKLING_LOOPCD_OMEGA_MAX", default_value_t = 0.5, value_parser = parse_f32_allow_empty, allow_hyphen_values = true)]
    pub inkling_loopcd_omega_max: f32,

    /// Optional JSONL file of prompts (`{"prompt": "..."}`) to generate on-policy DSpark-7 distillation data and exit
    #[arg(long)]
    pub dump_dspark_prompts: Option<String>,

    /// Output binary path for `--dump-dspark-prompts`
    #[arg(long)]
    pub dump_dspark_out: Option<String>,

    // --- Wave 1 M1.1 additions (#17, #28, #29, #30, #205, #238, #250) ---

    /// Optional path to a Jinja chat template file or inline Jinja template string
    #[arg(long, env = "SPARK_PLUG_CHAT_TEMPLATE")]
    pub chat_template: Option<String>,

    /// Tool call parser plugin name (e.g. inkling, hermes, qwen3_coder, llama3_json, mistral, openai, xml)
    #[arg(long, env = "SPARK_PLUG_TOOL_CALL_PARSER")]
    pub tool_call_parser: Option<String>,

    /// Reasoning parser plugin name (e.g. inkling, deepseek_r1, qwen3, mistral, granite, gpt_oss, none)
    #[arg(long, env = "SPARK_PLUG_REASONING_PARSER")]
    pub reasoning_parser: Option<String>,

    /// Enable automatic tool call extraction when tools are supplied
    #[arg(long, env = "SPARK_PLUG_ENABLE_AUTO_TOOL_CHOICE", default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_auto_tool_choice: bool,

    /// Enable optional tool-loop guard (disabled by default)
    #[arg(long, env = "SPARK_PLUG_ENABLE_TOOL_LOOP_GUARD", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_tool_loop_guard: bool,

    /// Maximum tool calls allowed per turn before stopping generation
    #[arg(long, env = "SPARK_PLUG_MAX_TOOL_CALLS_PER_TURN", value_parser = parse_usize_allow_empty)]
    pub max_tool_calls_per_turn: Option<usize>,

    /// Maximum consecutive empty-argument tool calls allowed per turn
    #[arg(long, env = "SPARK_PLUG_MAX_EMPTY_TOOL_CALLS", value_parser = parse_usize_allow_empty)]
    pub max_empty_tool_calls: Option<usize>,

    /// Hugging Face Hub revision (branch, tag, or commit SHA) for model download
    #[arg(long, env = "SPARK_PLUG_REVISION")]
    pub revision: Option<String>,

    /// Hugging Face Hub access token (falls back to HF_TOKEN / HUGGING_FACE_HUB_TOKEN)
    #[arg(long, env = "SPARK_PLUG_HF_TOKEN")]
    pub hf_token: Option<String>,

    /// Generation config loading mode: auto | vllm | <path>
    #[arg(long, env = "SPARK_PLUG_GENERATION_CONFIG", default_value = "auto")]
    pub generation_config: String,

    /// JSON object overriding fields from generation_config.json
    #[arg(long, env = "SPARK_PLUG_OVERRIDE_GENERATION_CONFIG")]
    pub override_generation_config: Option<String>,

    /// Insert spaces between adjacent special tokens when skip_special_tokens=false
    #[arg(long, env = "SPARK_PLUG_SPACES_BETWEEN_SPECIAL_TOKENS", default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub spaces_between_special_tokens: bool,

    /// Clean up tokenization spaces during detokenization (None = inherit from tokenizer_config.json)
    #[arg(long, env = "SPARK_PLUG_CLEAN_UP_TOKENIZATION_SPACES", num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub clean_up_tokenization_spaces: Option<bool>,

    // --- Wave 2 M2.1 additions (#269, #271, #277-#279, #285, #289, #293, #295-#300, #303, #305) ---

    /// Optional YAML or TOML configuration file path (precedence: CLI > Env > ConfigFile > Default)
    #[arg(long, env = "SPARK_PLUG_CONFIG")]
    pub config: Option<String>,

    /// Optional served model name override for /v1/models and Prometheus labels
    #[arg(long, env = "SPARK_PLUG_SERVED_MODEL_NAME")]
    pub served_model_name: Option<String>,

    /// Engine instance identifier label for Prometheus metrics
    #[arg(long, env = "SPARK_PLUG_ENGINE_ID", default_value = "0")]
    pub engine_id: String,

    /// Enable structured HTTP request/access logging
    #[arg(long, env = "SPARK_PLUG_ENABLE_LOG_REQUESTS", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_log_requests: bool,

    /// Disable uvicorn-style HTTP access logging
    #[arg(long, env = "SPARK_PLUG_DISABLE_UVICORN_ACCESS_LOG", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub disable_uvicorn_access_log: bool,

    /// Disable request/response payload logging and redact previews
    #[arg(long, env = "SPARK_PLUG_DISABLE_LOG_REQUESTS", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub disable_log_requests: bool,

    /// Max character length for logged request/response previews
    #[arg(long, env = "SPARK_PLUG_MAX_LOG_LEN", value_parser = parse_usize_allow_empty)]
    pub max_log_len: Option<usize>,

    /// Path to logging configuration file
    #[arg(long, env = "SPARK_PLUG_LOG_CONFIG_FILE")]
    pub log_config_file: Option<String>,

    /// Interval in seconds for periodic engine StatLogger emission
    #[arg(long, env = "SPARK_PLUG_STAT_LOGGER_INTERVAL_SECS", default_value_t = 5, value_parser = parse_u64_allow_empty)]
    pub stat_logger_interval_secs: u64,

    /// Bounded in-flight drain timeout in seconds on graceful shutdown
    #[arg(long, env = "SPARK_PLUG_SHUTDOWN_DRAIN_TIMEOUT_SECS", default_value_t = 30, value_parser = parse_u64_allow_empty)]
    pub shutdown_drain_timeout_secs: u64,

    /// Engine isolation mode: in_process | subprocess
    #[arg(long, env = "SPARK_PLUG_ENGINE_ISOLATION", default_value = "in_process")]
    pub engine_isolation: String,

    /// Engine watchdog probe interval in seconds
    #[arg(long, env = "SPARK_PLUG_ENGINE_WATCHDOG_INTERVAL_SECS", default_value_t = 2, value_parser = parse_u64_allow_empty)]
    pub engine_watchdog_interval_secs: u64,

    /// Base exponential retry backoff in milliseconds
    #[arg(long, env = "SPARK_PLUG_RETRY_BACKOFF_MS", default_value_t = 50, value_parser = parse_u64_allow_empty)]
    pub retry_backoff_ms: u64,

    /// Max fraction of active requests allowed as retries
    #[arg(long, env = "SPARK_PLUG_RETRY_BUDGET_RATIO", default_value_t = 0.2, value_parser = parse_f64_allow_empty, allow_hyphen_values = true)]
    pub retry_budget_ratio: f64,

    /// Comma-separated Bearer API keys for request authentication
    #[arg(long, env = "VLLM_API_KEY", value_delimiter = ',')]
    #[serde(deserialize_with = "deserialize_string_or_vec")]
    pub api_key: Vec<String>,

    /// Path to PEM TLS server certificate chain
    #[arg(long, env = "SPARK_PLUG_SSL_CERTFILE")]
    pub ssl_certfile: Option<String>,

    /// Path to PEM TLS server private key
    #[arg(long, env = "SPARK_PLUG_SSL_KEYFILE")]
    pub ssl_keyfile: Option<String>,

    /// Path to PEM CA certificates for mTLS client verification
    #[arg(long, env = "SPARK_PLUG_SSL_CA_CERTS")]
    pub ssl_ca_certs: Option<String>,

    /// Enable automatic TLS certificate/key/CA hot-reload
    #[arg(long, env = "SPARK_PLUG_ENABLE_SSL_REFRESH", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_ssl_refresh: bool,

    /// Interval in seconds to poll TLS files for rotation
    #[arg(long, env = "SPARK_PLUG_SSL_REFRESH_INTERVAL_SECS", default_value_t = 30, value_parser = parse_u64_allow_empty)]
    pub ssl_refresh_interval_secs: u64,

    /// Comma-separated allowed CORS origins (empty or '*' allows any)
    #[arg(long, env = "SPARK_PLUG_ALLOWED_ORIGINS", value_delimiter = ',')]
    #[serde(deserialize_with = "deserialize_string_or_vec")]
    pub allowed_origins: Vec<String>,

    /// Comma-separated allowed CORS HTTP methods
    #[arg(long, env = "SPARK_PLUG_ALLOWED_METHODS", value_delimiter = ',')]
    #[serde(deserialize_with = "deserialize_string_or_vec")]
    pub allowed_methods: Vec<String>,

    /// Comma-separated allowed CORS headers
    #[arg(long, env = "SPARK_PLUG_ALLOWED_HEADERS", value_delimiter = ',')]
    #[serde(deserialize_with = "deserialize_string_or_vec")]
    pub allowed_headers: Vec<String>,

    /// Allow CORS credentials (`Access-Control-Allow-Credentials: true`)
    #[arg(long, env = "SPARK_PLUG_ALLOW_CREDENTIALS", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub allow_credentials: bool,

    /// Maximum HTTP request body size in bytes (default 64 MiB for 128K prompts)
    #[arg(long, env = "VLLM_MAX_BODY_SIZE", default_value_t = 64 * 1024 * 1024, value_parser = parse_usize_allow_empty)]
    pub max_body_size: usize,

    /// Optional per-tenant requests-per-minute quota
    #[arg(long, env = "SPARK_PLUG_RATE_LIMIT_RPM", value_parser = parse_u64_allow_empty)]
    pub rate_limit_rpm: Option<u64>,

    /// Optional per-tenant tokens-per-minute quota
    #[arg(long, env = "SPARK_PLUG_RATE_LIMIT_TPM", value_parser = parse_u64_allow_empty)]
    pub rate_limit_tpm: Option<u64>,

    /// Optional local directory root permitted for file:// / local media paths
    #[arg(long, env = "SPARK_PLUG_ALLOWED_LOCAL_MEDIA_PATH")]
    pub allowed_local_media_path: Option<String>,

    /// Comma-separated domain allowlist for remote media URLs
    #[arg(long, env = "SPARK_PLUG_ALLOWED_MEDIA_DOMAINS", value_delimiter = ',')]
    #[serde(deserialize_with = "deserialize_string_or_vec")]
    pub allowed_media_domains: Vec<String>,

    /// Permit HTTP redirects when fetching remote media URLs
    #[arg(long, env = "VLLM_MEDIA_URL_ALLOW_REDIRECTS", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub media_url_allow_redirects: bool,

    /// Optional directory path for profiler / trace artifacts
    #[arg(long, env = "SPARK_PLUG_PROFILER_DIR")]
    pub profiler_dir: Option<String>,

    // --- Wave 3 M3.1 additions (#51, #53, #59, #61, #71, #77-#79, #85, #92, #93, #95, #97, #99-#103) ---

    /// Maximum model context length (prompt + completion tokens) enforced upfront
    #[arg(long, env = "SPARK_PLUG_MAX_MODEL_LEN", value_parser = parse_usize_allow_empty)]
    pub max_model_len: Option<usize>,

    /// Maximum concurrent sequences per scheduler iteration
    #[arg(long, env = "SPARK_PLUG_MAX_NUM_SEQS", default_value_t = 16, value_parser = parse_usize_allow_empty)]
    pub max_num_seqs: usize,

    /// Maximum batched tokens scheduled per iteration
    #[arg(long, env = "SPARK_PLUG_MAX_NUM_BATCHED_TOKENS", default_value_t = 2048, value_parser = parse_usize_allow_empty)]
    pub max_num_batched_tokens: usize,

    /// Number of forward steps per scheduler call
    #[arg(long, env = "SPARK_PLUG_NUM_SCHEDULER_STEPS", default_value_t = 1, value_parser = parse_usize_allow_empty)]
    pub num_scheduler_steps: usize,

    /// Enable chunked prefill scheduling
    #[arg(long, env = "SPARK_PLUG_ENABLE_CHUNKED_PREFILL", default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_chunked_prefill: bool,

    /// Queue / scheduler policy: fcfs | priority | sjf | fair_share
    #[arg(long, visible_alias = "scheduler-policy", env = "SPARK_PLUG_SCHEDULING_POLICY", default_value = "priority")]
    pub scheduling_policy: String,

    /// KV cache block size in tokens (16, 32, 64, 128)
    #[arg(long, env = "SPARK_PLUG_BLOCK_SIZE", default_value_t = 16, value_parser = parse_usize_allow_empty)]
    pub block_size: usize,

    /// KV cache storage dtype (auto | bf16 | fp16 | fp8 | fp8_e4m3 | fp8_e4m3fn | fp8_e5m2 | int8 | int4)
    #[arg(long, env = "SPARK_PLUG_KV_CACHE_DTYPE", default_value = "auto")]
    pub kv_cache_dtype: String,

    /// Fraction of GPU VRAM allocated to engine/KV cache in (0.0, 1.0]
    #[arg(long, env = "SPARK_PLUG_GPU_MEMORY_UTILIZATION", default_value_t = 0.90, value_parser = parse_f64_allow_empty, allow_hyphen_values = true)]
    pub gpu_memory_utilization: f64,

    /// Enable automatic prefix caching (APC)
    #[arg(long, env = "SPARK_PLUG_ENABLE_PREFIX_CACHING", default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_prefix_caching: bool,

    /// Hash algorithm for APC block addressing (sha256 | xxhash64)
    #[arg(long, env = "SPARK_PLUG_PREFIX_CACHING_HASH_ALGO", default_value = "sha256")]
    pub prefix_caching_hash_algo: String,

    /// L2 CPU host-RAM KV offloading capacity in MiB (0 = disabled)
    #[arg(long, env = "SPARK_PLUG_KV_OFFLOADING_SIZE", default_value_t = 0, value_parser = parse_usize_allow_empty)]
    pub kv_offloading_size: usize,

    /// Directory path for L3 NVMe/disk KV offloading
    #[arg(long, env = "SPARK_PLUG_KV_OFFLOADING_DIR")]
    pub kv_offloading_dir: Option<String>,

    /// L3 NVMe/disk KV offloading capacity in MiB (0 = disabled)
    #[arg(long, env = "SPARK_PLUG_KV_OFFLOADING_NVME_SIZE", default_value_t = 0, value_parser = parse_usize_allow_empty)]
    pub kv_offloading_nvme_size: usize,

    /// JSON configuration for KV connector / P-D disaggregation
    #[arg(long, env = "SPARK_PLUG_KV_TRANSFER_CONFIG")]
    pub kv_transfer_config: Option<String>,

    /// Comma-separated batch sizes for CUDA graph capture
    #[arg(long, env = "SPARK_PLUG_CUDA_GRAPH_SIZES", value_delimiter = ',', value_parser = parse_usize_allow_empty)]
    #[serde(deserialize_with = "deserialize_usize_or_vec")]
    pub cuda_graph_sizes: Vec<usize>,

    /// Disable CUDA graph capture and enforce eager execution
    #[arg(long, env = "SPARK_PLUG_ENFORCE_EAGER", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enforce_eager: bool,

    /// Host RAM swap space per GPU in GiB
    #[arg(long, env = "SPARK_PLUG_SWAP_SPACE", default_value_t = 4.0, value_parser = parse_f64_allow_empty, allow_hyphen_values = true)]
    pub swap_space: f64,

    // --- Wave 4 M4.1 additions (#23, #25, #31-#34, #162, #165, #170) ---

    /// Number of speculative draft tokens per verification step
    #[arg(long, env = "SPARK_PLUG_NUM_SPECULATIVE_TOKENS", value_parser = parse_i64_allow_empty, allow_hyphen_values = true)]
    pub num_speculative_tokens: Option<i64>,

    /// JSON configuration for speculative decoding (--speculative-config)
    #[arg(long, env = "SPARK_PLUG_SPECULATIVE_CONFIG")]
    pub speculative_config: Option<String>,

    /// Guided decoding backend (llguidance | auto)
    #[arg(long, env = "SPARK_PLUG_GUIDED_DECODING_BACKEND", default_value = "llguidance")]
    pub guided_decoding_backend: String,

    /// Maximum N-gram prompt lookup window size
    #[arg(long, env = "SPARK_PLUG_PROMPT_LOOKUP_MAX", value_parser = parse_i64_allow_empty, allow_hyphen_values = true)]
    pub prompt_lookup_max: Option<i64>,

    /// Minimum N-gram prompt lookup window size
    #[arg(long, env = "SPARK_PLUG_PROMPT_LOOKUP_MIN", value_parser = parse_i64_allow_empty, allow_hyphen_values = true)]
    pub prompt_lookup_min: Option<i64>,

    // --- Wave 5 M5.1 additions (#129, #161) ---

    /// Quantization scheme (auto|none|nvfp4|mxfp8|fp8|fp8_blockwise|compressed_tensors|modelopt|quark)
    #[arg(long, env = "SPARK_PLUG_QUANTIZATION", default_value = "auto")]
    pub quantization: String,

    /// Weight checkpoint load format (auto|safetensors|pt|bin|sharded_state)
    #[arg(long, env = "SPARK_PLUG_LOAD_FORMAT", default_value = "auto")]
    pub load_format: String,

    // --- Wave 5 M5.2 additions (#105, #106, #107) ---

    /// Attention backend (auto|fa2|fa3|fa4_rel|flashinfer|simt_splitk)
    #[arg(long, env = "SPARK_PLUG_ATTENTION_BACKEND", default_value = "auto")]
    pub attention_backend: String,

    // --- Wave 5 M5.4 additions (#240, #246) ---

    /// Per-prompt multimodal item limits (e.g. "image=4" or '{"image":4}')
    #[arg(long, env = "SPARK_PLUG_LIMIT_MM_PER_PROMPT", default_value = "image=4")]
    pub limit_mm_per_prompt: String,

    /// Optional JSON kwargs forwarded to multimodal vision preprocessor
    #[arg(long, env = "SPARK_PLUG_MM_PROCESSOR_KWARGS")]
    pub mm_processor_kwargs: Option<String>,

    /// Multimodal encoder tensor-parallel mode (weights|data)
    #[arg(long, env = "SPARK_PLUG_MM_ENCODER_TP_MODE", default_value = "weights")]
    pub mm_encoder_tp_mode: String,

    // --- Wave 6 additions (#209-#233) ---

    /// Enable dynamic Multi-LoRA serving
    #[arg(long, env = "SPARK_PLUG_ENABLE_LORA", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_lora: bool,

    /// Maximum number of concurrent active LoRAs resident on GPU
    #[arg(long, env = "SPARK_PLUG_MAX_LORAS", default_value_t = 1, value_parser = parse_usize_allow_empty)]
    pub max_loras: usize,

    /// Maximum LoRA rank permitted
    #[arg(long, env = "SPARK_PLUG_MAX_LORA_RANK", default_value_t = 16, value_parser = parse_usize_allow_empty)]
    pub max_lora_rank: usize,

    /// Maximum LoRA adapters cached in CPU RAM
    #[arg(long, env = "SPARK_PLUG_MAX_CPU_LORAS", value_parser = parse_usize_allow_empty)]
    pub max_cpu_loras: Option<usize>,

    /// LoRA compute/storage dtype (auto|bf16|fp16|fp32)
    #[arg(long, env = "SPARK_PLUG_LORA_DTYPE", default_value = "auto")]
    pub lora_dtype: String,

    /// Pre-registered LoRA modules (`name=path` or JSON)
    #[arg(long, env = "SPARK_PLUG_LORA_MODULES")]
    #[serde(deserialize_with = "deserialize_lora_modules")]
    pub lora_modules: Vec<String>,

    /// Enable fully sharded LoRAs across TP ranks
    #[arg(long, env = "SPARK_PLUG_FULLY_SHARDED_LORAS", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub fully_sharded_loras: bool,

    /// Allow runtime /v1/load_lora_adapter and /v1/unload_lora_adapter
    #[arg(long, env = "SPARK_PLUG_ALLOW_RUNTIME_LORA_UPDATING", default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub allow_runtime_lora_updating: bool,

    /// Enable /sleep and /wake_up CuMemAllocator offload endpoints
    #[arg(long, env = "SPARK_PLUG_ENABLE_SLEEP_MODE", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_sleep_mode: bool,

    /// Tensor parallelism world size
    #[arg(long, env = "SPARK_PLUG_TENSOR_PARALLEL_SIZE", default_value_t = 1, value_parser = parse_usize_allow_empty)]
    pub tensor_parallel_size: usize,

    /// Pipeline parallelism world size
    #[arg(long, env = "SPARK_PLUG_PIPELINE_PARALLEL_SIZE", default_value_t = 1, value_parser = parse_usize_allow_empty)]
    pub pipeline_parallel_size: usize,

    /// Data parallelism world size
    #[arg(long, env = "SPARK_PLUG_DATA_PARALLEL_SIZE", default_value_t = 1, value_parser = parse_usize_allow_empty)]
    pub data_parallel_size: usize,

    /// Enable MoE Expert Parallelism
    #[arg(long, env = "SPARK_PLUG_ENABLE_EXPERT_PARALLEL", default_value_t = false, num_args = 0..=1, default_missing_value = "true", action = ArgAction::Set)]
    pub enable_expert_parallel: bool,

    /// Expert Tensor Parallelism size
    #[arg(long, env = "SPARK_PLUG_EXPERT_TENSOR_PARALLEL_SIZE", default_value_t = 1, value_parser = parse_usize_allow_empty)]
    pub expert_tensor_parallel_size: usize,

    /// Decode Context / Sequence Parallelism size
    #[arg(long, env = "SPARK_PLUG_DECODE_CONTEXT_PARALLEL_SIZE", default_value_t = 1, value_parser = parse_usize_allow_empty)]
    pub decode_context_parallel_size: usize,

    /// Distributed executor backend (auto|mp|external_launcher|uni)
    #[arg(long, env = "SPARK_PLUG_DISTRIBUTED_EXECUTOR_BACKEND", default_value = "auto")]
    pub distributed_executor_backend: String,

    /// Number of nodes for multi-node orchestration
    #[arg(long, env = "SPARK_PLUG_NNODES", default_value_t = 1, value_parser = parse_usize_allow_empty)]
    pub nnodes: usize,

    /// Zero-based index of this node
    #[arg(long, env = "SPARK_PLUG_NODE_RANK", default_value_t = 0, value_parser = parse_usize_allow_empty)]
    pub node_rank: usize,

    /// Rendezvous master address
    #[arg(long, env = "SPARK_PLUG_MASTER_ADDR", default_value = "127.0.0.1")]
    pub master_addr: String,

    /// Rendezvous master TCP port
    #[arg(long, env = "SPARK_PLUG_MASTER_PORT", default_value_t = 29500, value_parser = parse_u16_allow_empty)]
    pub master_port: u16,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: "0.0.0.0:8080".to_string(),
            backends: vec!["http://127.0.0.1:8000".to_string()],
            model_name: "thinkingmachines/Inkling-2-Mini".to_string(),
            lora_adapter: None,
            max_concurrency: 32,
            max_queue_depth: 256,
            queue_timeout_ms: 30000,
            request_timeout_secs: 1800,
            max_retries: 2,
            cb_failure_threshold: 3,
            cb_cooldown_secs: 15,
            health_interval_secs: 5,
            json_logs: false,
            native_gguf: None,
            native_tokenizer: None,
            native_device: "auto".to_string(),
            ttft_slo_ms: 50,
            inkling_model: None,
            inkling_kernels: None,
            inkling_passes: None,
            inkling_prefill_passes: None,
            inkling_kv_blocks: 1024,
            inkling_dspark: false,
            inkling_loopcd: false,
            inkling_loopcd_omega_max: 0.5,
            dump_dspark_prompts: None,
            dump_dspark_out: None,
            chat_template: None,
            tool_call_parser: None,
            reasoning_parser: None,
            enable_auto_tool_choice: true,
            enable_tool_loop_guard: false,
            max_tool_calls_per_turn: None,
            max_empty_tool_calls: None,
            revision: None,
            hf_token: None,
            generation_config: "auto".to_string(),
            override_generation_config: None,
            spaces_between_special_tokens: true,
            clean_up_tokenization_spaces: None,
            config: None,
            served_model_name: None,
            engine_id: "0".to_string(),
            enable_log_requests: false,
            disable_uvicorn_access_log: false,
            disable_log_requests: false,
            max_log_len: None,
            log_config_file: None,
            stat_logger_interval_secs: 5,
            shutdown_drain_timeout_secs: 30,
            engine_isolation: "in_process".to_string(),
            engine_watchdog_interval_secs: 2,
            retry_backoff_ms: 50,
            retry_budget_ratio: 0.2,
            api_key: Vec::new(),
            ssl_certfile: None,
            ssl_keyfile: None,
            ssl_ca_certs: None,
            enable_ssl_refresh: false,
            ssl_refresh_interval_secs: 30,
            allowed_origins: Vec::new(),
            allowed_methods: Vec::new(),
            allowed_headers: Vec::new(),
            allow_credentials: false,
            max_body_size: 64 * 1024 * 1024,
            rate_limit_rpm: None,
            rate_limit_tpm: None,
            allowed_local_media_path: None,
            allowed_media_domains: Vec::new(),
            media_url_allow_redirects: false,
            profiler_dir: None,
            max_model_len: None,
            max_num_seqs: 16,
            max_num_batched_tokens: 2048,
            num_scheduler_steps: 1,
            enable_chunked_prefill: true,
            scheduling_policy: "priority".to_string(),
            block_size: 16,
            kv_cache_dtype: "auto".to_string(),
            gpu_memory_utilization: 0.90,
            enable_prefix_caching: true,
            prefix_caching_hash_algo: "sha256".to_string(),
            kv_offloading_size: 0,
            kv_offloading_dir: None,
            kv_offloading_nvme_size: 0,
            kv_transfer_config: None,
            cuda_graph_sizes: Vec::new(),
            enforce_eager: false,
            swap_space: 4.0,
            num_speculative_tokens: None,
            speculative_config: None,
            guided_decoding_backend: "llguidance".to_string(),
            prompt_lookup_max: None,
            prompt_lookup_min: None,
            quantization: "auto".to_string(),
            load_format: "auto".to_string(),
            attention_backend: "auto".to_string(),
            limit_mm_per_prompt: "image=4".to_string(),
            mm_processor_kwargs: None,
            mm_encoder_tp_mode: "weights".to_string(),
            enable_lora: false,
            max_loras: 1,
            max_lora_rank: 16,
            max_cpu_loras: None,
            lora_dtype: "auto".to_string(),
            lora_modules: Vec::new(),
            fully_sharded_loras: false,
            allow_runtime_lora_updating: true,
            enable_sleep_mode: false,
            tensor_parallel_size: 1,
            pipeline_parallel_size: 1,
            data_parallel_size: 1,
            enable_expert_parallel: false,
            expert_tensor_parallel_size: 1,
            decode_context_parallel_size: 1,
            distributed_executor_backend: "auto".to_string(),
            nnodes: 1,
            node_rank: 0,
            master_addr: "127.0.0.1".to_string(),
            master_port: 29500,
        }
    }
}

/// Load a YAML or TOML config file and return `(parsed_config, present_normalized_keys)`.
pub fn load_config_file(path: &Path) -> Result<(Config, HashSet<String>), String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read config file '{}': {}", path.display(), e))?;

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    let json_val: serde_json::Value = match ext.as_deref() {
        Some("toml") => {
            let tv: toml::Value = toml::from_str(&raw)
                .map_err(|e| format!("failed to parse TOML config '{}': {}", path.display(), e))?;
            serde_json::to_value(tv)
                .map_err(|e| format!("failed to convert TOML config '{}': {}", path.display(), e))?
        }
        Some("yaml") | Some("yml") => {
            if raw.trim().is_empty() {
                serde_json::Value::Object(serde_json::Map::new())
            } else {
                let jv: serde_json::Value = serde_saphyr::from_str(&raw).map_err(|e| {
                    format!("failed to parse YAML config '{}': {}", path.display(), e)
                })?;
                if jv.is_null() {
                    serde_json::Value::Object(serde_json::Map::new())
                } else {
                    jv
                }
            }
        }
        _ => match if raw.trim().is_empty() {
            Ok(serde_json::Value::Null)
        } else {
            serde_saphyr::from_str::<serde_json::Value>(&raw)
        } {
            Ok(jv) if jv.is_null() => serde_json::Value::Object(serde_json::Map::new()),
            Ok(jv) if jv.is_object() => jv,
            Ok(_) => {
                // Non-mapping YAML (e.g. TOML parsed as a scalar String) -> fall back to TOML.
                let tv: toml::Value = toml::from_str(&raw).map_err(|toml_err| {
                    format!(
                        "config file '{}' must contain a top-level mapping/table (TOML parse failed: {})",
                        path.display(),
                        toml_err
                    )
                })?;
                serde_json::to_value(tv).map_err(|e| {
                    format!("failed to convert TOML config '{}': {}", path.display(), e)
                })?
            }
            Err(yaml_err) => {
                let tv: toml::Value = toml::from_str(&raw).map_err(|toml_err| {
                    format!(
                        "failed to parse config '{}' as YAML ({}) or TOML ({})",
                        path.display(),
                        yaml_err,
                        toml_err
                    )
                })?;
                serde_json::to_value(tv).map_err(|e| {
                    format!("failed to convert TOML config '{}': {}", path.display(), e)
                })?
            }
        },
    };

    let obj = json_val.as_object().ok_or_else(|| {
        format!(
            "config file '{}' must contain a top-level mapping/table",
            path.display()
        )
    })?;

    let mut normalized = serde_json::Map::with_capacity(obj.len());
    let mut present_keys = HashSet::with_capacity(obj.len());
    for (k, v) in obj {
        let mut norm_k = k.replace('-', "_");
        if norm_k == "scheduler_policy" && !obj.contains_key("scheduling_policy") && !obj.contains_key("scheduling-policy") {
            norm_k = "scheduling_policy".to_string();
        }
        present_keys.insert(norm_k.clone());
        normalized.insert(norm_k, v.clone());
    }

    let cfg: Config = serde_json::from_value(serde_json::Value::Object(normalized)).map_err(|e| {
        format!(
            "invalid field value in config file '{}': {}",
            path.display(),
            e
        )
    })?;

    Ok((cfg, present_keys))
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn is_numeric_config_field(fname: &str) -> bool {
    matches!(
        fname,
        "max_concurrency"
            | "max_queue_depth"
            | "queue_timeout_ms"
            | "request_timeout_secs"
            | "max_retries"
            | "cb_failure_threshold"
            | "cb_cooldown_secs"
            | "health_interval_secs"
            | "ttft_slo_ms"
            | "inkling_passes"
            | "inkling_prefill_passes"
            | "inkling_kv_blocks"
            | "inkling_loopcd_omega_max"
            | "max_tool_calls_per_turn"
            | "max_empty_tool_calls"
            | "max_log_len"
            | "stat_logger_interval_secs"
            | "shutdown_drain_timeout_secs"
            | "engine_watchdog_interval_secs"
            | "retry_backoff_ms"
            | "retry_budget_ratio"
            | "ssl_refresh_interval_secs"
            | "max_body_size"
            | "rate_limit_rpm"
            | "rate_limit_tpm"
            | "max_model_len"
            | "max_num_seqs"
            | "max_num_batched_tokens"
            | "num_scheduler_steps"
            | "block_size"
            | "gpu_memory_utilization"
            | "kv_offloading_size"
            | "kv_offloading_nvme_size"
            | "cuda_graph_sizes"
            | "swap_space"
            | "num_speculative_tokens"
            | "prompt_lookup_max"
            | "prompt_lookup_min"
            | "max_loras"
            | "max_lora_rank"
            | "max_cpu_loras"
            | "tensor_parallel_size"
            | "pipeline_parallel_size"
            | "data_parallel_size"
            | "expert_tensor_parallel_size"
            | "decode_context_parallel_size"
            | "nnodes"
            | "node_rank"
            | "master_port"
    )
}

/// Apply secondary env aliases and `--config` YAML/TOML file values with strict
/// `CLI > Env > ConfigFile > Default` precedence.
pub fn apply_file_and_env_precedence(
    mut cfg: Config,
    matches: &clap::ArgMatches,
) -> Result<Config, String> {
    let cmd = Config::command();
    let default_cfg = Config::default();
    let mut empty_env_fields: HashSet<&'static str> = HashSet::new();
    let mut env_alias_fields: HashSet<&'static str> = HashSet::new();

    macro_rules! for_all_config_fields {
        ($callback:ident) => {
            $callback!(
                listen,
                backends,
                model_name,
                lora_adapter,
                max_concurrency,
                max_queue_depth,
                queue_timeout_ms,
                request_timeout_secs,
                max_retries,
                cb_failure_threshold,
                cb_cooldown_secs,
                health_interval_secs,
                json_logs,
                native_gguf,
                native_tokenizer,
                native_device,
                ttft_slo_ms,
                inkling_model,
                inkling_kernels,
                inkling_passes,
                inkling_prefill_passes,
                inkling_kv_blocks,
                inkling_dspark,
                inkling_loopcd,
                inkling_loopcd_omega_max,
                dump_dspark_prompts,
                dump_dspark_out,
                chat_template,
                tool_call_parser,
                reasoning_parser,
                enable_auto_tool_choice,
                enable_tool_loop_guard,
                max_tool_calls_per_turn,
                max_empty_tool_calls,
                revision,
                hf_token,
                generation_config,
                override_generation_config,
                spaces_between_special_tokens,
                clean_up_tokenization_spaces,
                config,
                served_model_name,
                engine_id,
                enable_log_requests,
                disable_uvicorn_access_log,
                disable_log_requests,
                max_log_len,
                log_config_file,
                stat_logger_interval_secs,
                shutdown_drain_timeout_secs,
                engine_isolation,
                engine_watchdog_interval_secs,
                retry_backoff_ms,
                retry_budget_ratio,
                api_key,
                ssl_certfile,
                ssl_keyfile,
                ssl_ca_certs,
                enable_ssl_refresh,
                ssl_refresh_interval_secs,
                allowed_origins,
                allowed_methods,
                allowed_headers,
                allow_credentials,
                max_body_size,
                rate_limit_rpm,
                rate_limit_tpm,
                allowed_local_media_path,
                allowed_media_domains,
                media_url_allow_redirects,
                profiler_dir,
                max_model_len,
                max_num_seqs,
                max_num_batched_tokens,
                num_scheduler_steps,
                enable_chunked_prefill,
                scheduling_policy,
                block_size,
                kv_cache_dtype,
                gpu_memory_utilization,
                enable_prefix_caching,
                prefix_caching_hash_algo,
                kv_offloading_size,
                kv_offloading_dir,
                kv_offloading_nvme_size,
                kv_transfer_config,
                cuda_graph_sizes,
                enforce_eager,
                swap_space,
                num_speculative_tokens,
                speculative_config,
                guided_decoding_backend,
                prompt_lookup_max,
                prompt_lookup_min,
                quantization,
                load_format,
                attention_backend,
                limit_mm_per_prompt,
                mm_processor_kwargs,
                mm_encoder_tp_mode,
                enable_lora,
                max_loras,
                max_lora_rank,
                max_cpu_loras,
                lora_dtype,
                lora_modules,
                fully_sharded_loras,
                allow_runtime_lora_updating,
                enable_sleep_mode,
                tensor_parallel_size,
                pipeline_parallel_size,
                data_parallel_size,
                enable_expert_parallel,
                expert_tensor_parallel_size,
                decode_context_parallel_size,
                distributed_executor_backend,
                nnodes,
                node_rank,
                master_addr,
                master_port,
            );
        };
    }

    macro_rules! sanitize_cli_and_empty_env {
        ($($field:ident),* $(,)?) => {
            $(
                let fname = stringify!($field);
                match matches.value_source(fname) {
                    Some(ValueSource::CommandLine) => {
                        if is_numeric_config_field(fname) {
                            let has_empty_raw = matches
                                .get_raw(fname)
                                .map(|mut it| it.any(|s| s.to_string_lossy().trim().is_empty()))
                                .unwrap_or(false);
                            if has_empty_raw {
                                return Err(format!(
                                    "invalid value '' for '--{}': cannot parse number from empty string",
                                    fname.replace('_', "-")
                                ));
                            }
                        }
                    }
                    Some(ValueSource::EnvVariable) => {
                        if let Some(env_name) = cmd
                            .get_arguments()
                            .find(|a| a.get_id().as_str() == fname)
                            .and_then(|a| a.get_env())
                            .and_then(|s| s.to_str())
                        {
                            if non_empty_env(env_name).is_none() {
                                cfg.$field = default_cfg.$field;
                                empty_env_fields.insert(fname);
                            }
                        }
                    }
                    _ => {}
                }
            )*
        };
    }

    for_all_config_fields!(sanitize_cli_and_empty_env);

    if cfg.cuda_graph_sizes.contains(&usize::MAX) {
        return Err(
            "invalid value '' for '--cuda-graph-sizes': cannot parse integer from empty string"
                .to_string(),
        );
    }

    // api_key secondary alias: SPARK_PLUG_API_KEY (when CLI --api-key and non-empty VLLM_API_KEY are absent)
    if matches.value_source("api_key") != Some(ValueSource::CommandLine)
        && non_empty_env("VLLM_API_KEY").is_none()
    {
        if let Some(raw_keys) = non_empty_env("SPARK_PLUG_API_KEY") {
            cfg.api_key = raw_keys
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            env_alias_fields.insert("api_key");
        }
    }

    // max_body_size secondary alias: SPARK_PLUG_MAX_BODY_SIZE
    if matches.value_source("max_body_size") != Some(ValueSource::CommandLine)
        && non_empty_env("VLLM_MAX_BODY_SIZE").is_none()
    {
        if let Some(raw_size) = non_empty_env("SPARK_PLUG_MAX_BODY_SIZE") {
            let parsed = raw_size.parse::<usize>().map_err(|e| {
                format!("invalid SPARK_PLUG_MAX_BODY_SIZE='{}': {}", raw_size, e)
            })?;
            cfg.max_body_size = parsed;
            env_alias_fields.insert("max_body_size");
        }
    }

    // scheduling_policy secondary alias: SPARK_PLUG_SCHEDULER_POLICY
    if matches.value_source("scheduling_policy") != Some(ValueSource::CommandLine)
        && non_empty_env("SPARK_PLUG_SCHEDULING_POLICY").is_none()
    {
        if let Some(pol) = non_empty_env("SPARK_PLUG_SCHEDULER_POLICY") {
            cfg.scheduling_policy = pol;
            env_alias_fields.insert("scheduling_policy");
        }
    }

    // allow_runtime_lora_updating secondary alias: VLLM_ALLOW_RUNTIME_LORA_UPDATING
    if matches.value_source("allow_runtime_lora_updating") != Some(ValueSource::CommandLine)
        && non_empty_env("SPARK_PLUG_ALLOW_RUNTIME_LORA_UPDATING").is_none()
    {
        if let Some(raw) = non_empty_env("VLLM_ALLOW_RUNTIME_LORA_UPDATING") {
            match raw.to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => {
                    cfg.allow_runtime_lora_updating = true;
                    env_alias_fields.insert("allow_runtime_lora_updating");
                }
                "0" | "false" | "no" | "off" => {
                    cfg.allow_runtime_lora_updating = false;
                    env_alias_fields.insert("allow_runtime_lora_updating");
                }
                _ => {
                    return Err(format!(
                        "invalid VLLM_ALLOW_RUNTIME_LORA_UPDATING='{}': expected boolean",
                        raw
                    ));
                }
            }
        }
    }

    if let Some(ref config_path) = cfg.config.clone() {
        let (file_cfg, present_keys) = load_config_file(Path::new(config_path))?;

        macro_rules! merge_file_fields {
            ($($field:ident),* $(,)?) => {
                $(
                    let fname = stringify!($field);
                    let active_env = matches.value_source(fname) == Some(ValueSource::EnvVariable)
                        && !empty_env_fields.contains(fname);
                    let from_cli_or_env = matches.value_source(fname) == Some(ValueSource::CommandLine)
                        || active_env
                        || env_alias_fields.contains(fname);
                    if !from_cli_or_env && present_keys.contains(fname) {
                        cfg.$field = file_cfg.$field;
                    }
                )*
            };
        }

        for_all_config_fields!(merge_file_fields);
    }

    Ok(cfg)
}

/// Parse `Config` from an arbitrary argument list with `--config` YAML/TOML and
/// `CLI > Env > ConfigFile > Default` precedence.
pub fn load_from_args<I, T>(args: I) -> Result<Config, String>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let matches = Config::command()
        .try_get_matches_from(args)
        .map_err(|e| e.to_string())?;
    let cli_cfg = Config::from_arg_matches(&matches).map_err(|e| e.to_string())?;
    apply_file_and_env_precedence(cli_cfg, &matches)
}

/// Parse `Config` from process CLI arguments (`std::env::args_os`), preserving clap's
/// `--help` / `--version` exit behavior while returning `Err` on `--config` failures.
pub fn parse_with_config_file() -> Result<Config, String> {
    let matches = Config::command()
        .try_get_matches()
        .unwrap_or_else(|e| e.exit());
    let cli_cfg = Config::from_arg_matches(&matches).map_err(|e| e.to_string())?;
    apply_file_and_env_precedence(cli_cfg, &matches)
}

/// Resolve a Hugging Face token from an explicit value or environment variables
/// (`SPARK_PLUG_HF_TOKEN`, `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`).
#[cfg(feature = "native")]
pub(crate) fn effective_hf_token(explicit: Option<&str>) -> Option<String> {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            std::env::var("SPARK_PLUG_HF_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .or_else(|| std::env::var("HF_TOKEN").ok().filter(|s| !s.trim().is_empty()))
        .or_else(|| {
            std::env::var("HUGGING_FACE_HUB_TOKEN")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
}

impl Config {
    /// Resolve Hugging Face token from `--hf-token` / `SPARK_PLUG_HF_TOKEN`, falling back to
    /// `HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN`.
    pub fn effective_hf_token(&self) -> Option<String> {
        self.hf_token
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| std::env::var("HF_TOKEN").ok().filter(|s| !s.trim().is_empty()))
            .or_else(|| {
                std::env::var("HUGGING_FACE_HUB_TOKEN")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
    }

    /// Returns `(enabled, max_tool_calls, max_empty_calls)`.
    /// Disabled `(false, None, None)` by default unless `--enable-tool-loop-guard` or
    /// either cap is explicitly set.
    pub fn tool_loop_guard(&self) -> (bool, Option<usize>, Option<usize>) {
        let any_cap =
            self.max_tool_calls_per_turn.is_some() || self.max_empty_tool_calls.is_some();
        if !self.enable_tool_loop_guard && !any_cap {
            return (false, None, None);
        }
        let max_calls = self.max_tool_calls_per_turn.or(if self.enable_tool_loop_guard {
            Some(8)
        } else {
            None
        });
        let max_empty = self.max_empty_tool_calls.or(if self.enable_tool_loop_guard {
            Some(2)
        } else {
            None
        });
        (true, max_calls, max_empty)
    }

    pub fn effective_tool_call_parser(&self) -> &str {
        self.tool_call_parser.as_deref().unwrap_or("inkling")
    }

    pub fn effective_reasoning_parser(&self) -> &str {
        self.reasoning_parser.as_deref().unwrap_or("inkling")
    }

    pub fn effective_clean_up_tokenization_spaces(&self, tokenizer_default: Option<bool>) -> bool {
        self.clean_up_tokenization_spaces
            .or(tokenizer_default)
            .unwrap_or(false)
    }

    pub fn effective_model_name(&self) -> &str {
        self.served_model_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(self.model_name.as_str())
    }

    pub fn effective_api_keys(&self) -> Vec<String> {
        self.api_key
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect()
    }

    pub fn should_log_access(&self) -> bool {
        self.enable_log_requests && !self.disable_uvicorn_access_log
    }

    pub fn effective_max_log_len(&self) -> Option<usize> {
        if self.disable_log_requests {
            Some(0)
        } else {
            self.max_log_len
        }
    }

    pub fn tls_enabled(&self) -> Result<bool, String> {
        let cert = self
            .ssl_certfile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let key = self
            .ssl_keyfile
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let ca = self
            .ssl_ca_certs
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        match (cert, key, ca) {
            (Some(_), Some(_), _) => Ok(true),
            (Some(_), None, _) => Err("--ssl-certfile requires --ssl-keyfile".to_string()),
            (None, Some(_), _) => Err("--ssl-keyfile requires --ssl-certfile".to_string()),
            (None, None, Some(_)) => {
                Err("--ssl-ca-certs requires --ssl-certfile and --ssl-keyfile".to_string())
            }
            (None, None, None) => Ok(false),
        }
    }

    /// Build and validate `LoRAConfig` from CLI/env/file flags.
    pub fn to_lora_config(&self) -> Result<crate::inkling_engine::config::LoRAConfig, String> {
        use std::str::FromStr;
        let lora_dtype = crate::inkling_engine::config::LoRADtype::from_str(&self.lora_dtype)
            .map_err(|e| format!("invalid --lora-dtype '{}': {}", self.lora_dtype, e))?;
        let lora_modules =
            crate::inkling_engine::config::LoRAModuleSpec::parse_many(&self.lora_modules)?;
        let mut cfg = crate::inkling_engine::config::LoRAConfig {
            enable_lora: self.enable_lora,
            max_loras: self.max_loras,
            max_lora_rank: self.max_lora_rank,
            max_cpu_loras: self.max_cpu_loras,
            lora_dtype,
            lora_modules,
            fully_sharded_loras: self.fully_sharded_loras,
            ..Default::default()
        };
        if cfg.max_loras == 0 {
            return Err("invalid --max-loras 0: must be >= 1".to_string());
        }
        if cfg.max_cpu_loras == Some(0) {
            return Err("invalid --max-cpu-loras 0: must be >= 1".to_string());
        }
        cfg.validate()?;
        let _ = &mut cfg;
        Ok(cfg)
    }

    /// Build and validate `ParallelismTopology` from CLI/env/file flags.
    pub fn to_parallelism_topology(
        &self,
    ) -> Result<crate::inkling_engine::distributed::ParallelismTopology, String> {
        use std::str::FromStr;
        let backend = crate::inkling_engine::distributed::DistributedBackend::from_str(
            &self.distributed_executor_backend,
        )?;
        let topo = crate::inkling_engine::distributed::ParallelismTopology {
            tp_size: self.tensor_parallel_size,
            pp_size: self.pipeline_parallel_size,
            dp_size: self.data_parallel_size,
            ep_enabled: self.enable_expert_parallel,
            etp_size: self.expert_tensor_parallel_size,
            cp_size: self.decode_context_parallel_size,
            nnodes: self.nnodes,
            node_rank: self.node_rank,
            global_rank: 0,
            local_rank: 0,
            backend,
        };
        topo.validate()?;
        Ok(topo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::fs;
    use std::path::PathBuf;
    use uuid::Uuid;

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(format!("{}_{}", prefix, Uuid::new_v4()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct EnvVarGuard {
        saved: Vec<(&'static str, Option<String>)>,
    }
    impl EnvVarGuard {
        fn new(vars: &[(&'static str, Option<&str>)]) -> Self {
            let mut saved = Vec::with_capacity(vars.len());
            for (k, v) in vars {
                saved.push((*k, std::env::var(k).ok()));
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
            Self { saved }
        }
    }
    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            for (k, prev) in &self.saved {
                match prev {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    }

    #[test]
    fn test_default_matches_clap_defaults() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let _env = EnvVarGuard::new(&[
            ("VLLM_API_KEY", None),
            ("SPARK_PLUG_API_KEY", None),
            ("VLLM_MAX_BODY_SIZE", None),
            ("SPARK_PLUG_MAX_BODY_SIZE", None),
            ("SPARK_PLUG_SCHEDULING_POLICY", None),
            ("SPARK_PLUG_SCHEDULER_POLICY", None),
            ("SPARK_PLUG_MAX_MODEL_LEN", None),
            ("SPARK_PLUG_CUDA_GRAPH_SIZES", None),
        ]);
        let parsed = Config::try_parse_from(["spark-plug"]).unwrap();
        let def = Config::default();

        assert_eq!(parsed.listen, def.listen);
        assert_eq!(parsed.backends, def.backends);
        assert_eq!(parsed.model_name, def.model_name);
        assert_eq!(parsed.max_concurrency, def.max_concurrency);
        assert_eq!(parsed.max_queue_depth, def.max_queue_depth);
        assert_eq!(parsed.inkling_kv_blocks, def.inkling_kv_blocks);
        assert_eq!(parsed.enable_auto_tool_choice, true);
        assert_eq!(parsed.enable_auto_tool_choice, def.enable_auto_tool_choice);
        assert_eq!(parsed.enable_tool_loop_guard, false);
        assert_eq!(parsed.enable_tool_loop_guard, def.enable_tool_loop_guard);
        assert_eq!(parsed.max_tool_calls_per_turn, None);
        assert_eq!(parsed.max_empty_tool_calls, None);
        assert_eq!(parsed.generation_config, "auto");
        assert_eq!(parsed.generation_config, def.generation_config);
        assert_eq!(parsed.spaces_between_special_tokens, true);
        assert_eq!(
            parsed.spaces_between_special_tokens,
            def.spaces_between_special_tokens
        );
        assert_eq!(parsed.clean_up_tokenization_spaces, None);
        assert_eq!(parsed.tool_loop_guard(), (false, None, None));

        // Wave 2 defaults
        assert_eq!(parsed.config, def.config);
        assert_eq!(parsed.served_model_name, def.served_model_name);
        assert_eq!(parsed.engine_id, def.engine_id);
        assert_eq!(parsed.enable_log_requests, def.enable_log_requests);
        assert_eq!(parsed.disable_uvicorn_access_log, def.disable_uvicorn_access_log);
        assert_eq!(parsed.disable_log_requests, def.disable_log_requests);
        assert_eq!(parsed.max_log_len, def.max_log_len);
        assert_eq!(parsed.log_config_file, def.log_config_file);
        assert_eq!(parsed.stat_logger_interval_secs, def.stat_logger_interval_secs);
        assert_eq!(parsed.shutdown_drain_timeout_secs, def.shutdown_drain_timeout_secs);
        assert_eq!(parsed.engine_isolation, def.engine_isolation);
        assert_eq!(parsed.engine_watchdog_interval_secs, def.engine_watchdog_interval_secs);
        assert_eq!(parsed.retry_backoff_ms, def.retry_backoff_ms);
        assert_eq!(parsed.retry_budget_ratio, def.retry_budget_ratio);
        assert_eq!(parsed.api_key, def.api_key);
        assert_eq!(parsed.ssl_certfile, def.ssl_certfile);
        assert_eq!(parsed.ssl_keyfile, def.ssl_keyfile);
        assert_eq!(parsed.ssl_ca_certs, def.ssl_ca_certs);
        assert_eq!(parsed.enable_ssl_refresh, def.enable_ssl_refresh);
        assert_eq!(parsed.ssl_refresh_interval_secs, def.ssl_refresh_interval_secs);
        assert_eq!(parsed.allowed_origins, def.allowed_origins);
        assert_eq!(parsed.allowed_methods, def.allowed_methods);
        assert_eq!(parsed.allowed_headers, def.allowed_headers);
        assert_eq!(parsed.allow_credentials, def.allow_credentials);
        assert_eq!(parsed.max_body_size, 64 * 1024 * 1024);
        assert_eq!(parsed.max_body_size, def.max_body_size);
        assert_eq!(parsed.rate_limit_rpm, def.rate_limit_rpm);
        assert_eq!(parsed.rate_limit_tpm, def.rate_limit_tpm);
        assert_eq!(parsed.allowed_local_media_path, def.allowed_local_media_path);
        assert_eq!(parsed.allowed_media_domains, def.allowed_media_domains);
        assert_eq!(parsed.media_url_allow_redirects, def.media_url_allow_redirects);
        assert_eq!(parsed.profiler_dir, def.profiler_dir);

        // Wave 3 M3.1 defaults
        assert_eq!(parsed.max_model_len, def.max_model_len);
        assert_eq!(parsed.max_num_seqs, 16);
        assert_eq!(parsed.max_num_seqs, def.max_num_seqs);
        assert_eq!(parsed.max_num_batched_tokens, 2048);
        assert_eq!(parsed.max_num_batched_tokens, def.max_num_batched_tokens);
        assert_eq!(parsed.num_scheduler_steps, 1);
        assert_eq!(parsed.num_scheduler_steps, def.num_scheduler_steps);
        assert_eq!(parsed.enable_chunked_prefill, true);
        assert_eq!(parsed.enable_chunked_prefill, def.enable_chunked_prefill);
        assert_eq!(parsed.scheduling_policy, "priority");
        assert_eq!(parsed.scheduling_policy, def.scheduling_policy);
        assert_eq!(parsed.block_size, 16);
        assert_eq!(parsed.block_size, def.block_size);
        assert_eq!(parsed.kv_cache_dtype, "auto");
        assert_eq!(parsed.kv_cache_dtype, def.kv_cache_dtype);
        assert_eq!(parsed.gpu_memory_utilization, 0.90);
        assert_eq!(parsed.gpu_memory_utilization, def.gpu_memory_utilization);
        assert_eq!(parsed.enable_prefix_caching, true);
        assert_eq!(parsed.enable_prefix_caching, def.enable_prefix_caching);
        assert_eq!(parsed.prefix_caching_hash_algo, "sha256");
        assert_eq!(parsed.prefix_caching_hash_algo, def.prefix_caching_hash_algo);
        assert_eq!(parsed.kv_offloading_size, 0);
        assert_eq!(parsed.kv_offloading_size, def.kv_offloading_size);
        assert_eq!(parsed.kv_offloading_dir, None);
        assert_eq!(parsed.kv_offloading_dir, def.kv_offloading_dir);
        assert_eq!(parsed.kv_offloading_nvme_size, 0);
        assert_eq!(parsed.kv_offloading_nvme_size, def.kv_offloading_nvme_size);
        assert_eq!(parsed.kv_transfer_config, None);
        assert_eq!(parsed.kv_transfer_config, def.kv_transfer_config);
        assert_eq!(parsed.cuda_graph_sizes, Vec::<usize>::new());
        assert_eq!(parsed.cuda_graph_sizes, def.cuda_graph_sizes);
        assert_eq!(parsed.enforce_eager, false);
        assert_eq!(parsed.enforce_eager, def.enforce_eager);
        assert_eq!(parsed.swap_space, 4.0);
        assert_eq!(parsed.swap_space, def.swap_space);

        // Wave 4 M4.1 defaults
        assert_eq!(parsed.num_speculative_tokens, None);
        assert_eq!(parsed.num_speculative_tokens, def.num_speculative_tokens);
        assert_eq!(parsed.speculative_config, None);
        assert_eq!(parsed.speculative_config, def.speculative_config);
        assert_eq!(parsed.guided_decoding_backend, "llguidance");
        assert_eq!(parsed.guided_decoding_backend, def.guided_decoding_backend);
        assert_eq!(parsed.prompt_lookup_max, None);
        assert_eq!(parsed.prompt_lookup_max, def.prompt_lookup_max);
        assert_eq!(parsed.prompt_lookup_min, None);
        assert_eq!(parsed.prompt_lookup_min, def.prompt_lookup_min);

        // Wave 5 M5.1 defaults
        assert_eq!(parsed.quantization, "auto");
        assert_eq!(parsed.quantization, def.quantization);
        assert_eq!(parsed.load_format, "auto");
        assert_eq!(parsed.load_format, def.load_format);

        // Wave 5 M5.2 defaults
        assert_eq!(parsed.attention_backend, "auto");
        assert_eq!(parsed.attention_backend, def.attention_backend);

        // Wave 5 M5.4 defaults
        assert_eq!(parsed.limit_mm_per_prompt, "image=4");
        assert_eq!(parsed.limit_mm_per_prompt, def.limit_mm_per_prompt);
        assert_eq!(parsed.mm_processor_kwargs, None);
        assert_eq!(parsed.mm_processor_kwargs, def.mm_processor_kwargs);
        assert_eq!(parsed.mm_encoder_tp_mode, "weights");
        assert_eq!(parsed.mm_encoder_tp_mode, def.mm_encoder_tp_mode);

        // Wave 6 defaults
        assert_eq!(parsed.enable_lora, false);
        assert_eq!(parsed.enable_lora, def.enable_lora);
        assert_eq!(parsed.max_loras, 1);
        assert_eq!(parsed.max_loras, def.max_loras);
        assert_eq!(parsed.max_lora_rank, 16);
        assert_eq!(parsed.max_lora_rank, def.max_lora_rank);
        assert_eq!(parsed.max_cpu_loras, None);
        assert_eq!(parsed.max_cpu_loras, def.max_cpu_loras);
        assert_eq!(parsed.lora_dtype, "auto");
        assert_eq!(parsed.lora_dtype, def.lora_dtype);
        assert_eq!(parsed.lora_modules, Vec::<String>::new());
        assert_eq!(parsed.lora_modules, def.lora_modules);
        assert_eq!(parsed.fully_sharded_loras, false);
        assert_eq!(parsed.fully_sharded_loras, def.fully_sharded_loras);
        assert_eq!(parsed.allow_runtime_lora_updating, true);
        assert_eq!(parsed.allow_runtime_lora_updating, def.allow_runtime_lora_updating);
        assert_eq!(parsed.enable_sleep_mode, false);
        assert_eq!(parsed.enable_sleep_mode, def.enable_sleep_mode);
        assert_eq!(parsed.tensor_parallel_size, 1);
        assert_eq!(parsed.tensor_parallel_size, def.tensor_parallel_size);
        assert_eq!(parsed.pipeline_parallel_size, 1);
        assert_eq!(parsed.pipeline_parallel_size, def.pipeline_parallel_size);
        assert_eq!(parsed.data_parallel_size, 1);
        assert_eq!(parsed.data_parallel_size, def.data_parallel_size);
        assert_eq!(parsed.enable_expert_parallel, false);
        assert_eq!(parsed.enable_expert_parallel, def.enable_expert_parallel);
        assert_eq!(parsed.expert_tensor_parallel_size, 1);
        assert_eq!(parsed.expert_tensor_parallel_size, def.expert_tensor_parallel_size);
        assert_eq!(parsed.decode_context_parallel_size, 1);
        assert_eq!(parsed.decode_context_parallel_size, def.decode_context_parallel_size);
        assert_eq!(parsed.distributed_executor_backend, "auto");
        assert_eq!(parsed.distributed_executor_backend, def.distributed_executor_backend);
        assert_eq!(parsed.nnodes, 1);
        assert_eq!(parsed.nnodes, def.nnodes);
        assert_eq!(parsed.node_rank, 0);
        assert_eq!(parsed.node_rank, def.node_rank);
        assert_eq!(parsed.master_addr, "127.0.0.1");
        assert_eq!(parsed.master_addr, def.master_addr);
        assert_eq!(parsed.master_port, 29500);
        assert_eq!(parsed.master_port, def.master_port);
    }

    #[test]
    fn test_cli_flags_override_defaults() {
        let cfg = Config::try_parse_from([
            "spark-plug",
            "--chat-template",
            "/tmp/ct.jinja",
            "--tool-call-parser",
            "qwen3_coder",
            "--reasoning-parser",
            "deepseek_r1",
            "--enable-auto-tool-choice",
            "false",
            "--enable-tool-loop-guard",
            "true",
            "--max-tool-calls-per-turn",
            "12",
            "--max-empty-tool-calls",
            "3",
            "--revision",
            "main",
            "--hf-token",
            "hf_abc123",
            "--generation-config",
            "vllm",
            "--override-generation-config",
            r#"{"temperature":0.2}"#,
            "--spaces-between-special-tokens",
            "false",
            "--clean-up-tokenization-spaces",
            "true",
        ])
        .unwrap();

        assert_eq!(cfg.chat_template.as_deref(), Some("/tmp/ct.jinja"));
        assert_eq!(cfg.tool_call_parser.as_deref(), Some("qwen3_coder"));
        assert_eq!(cfg.reasoning_parser.as_deref(), Some("deepseek_r1"));
        assert!(!cfg.enable_auto_tool_choice);
        assert!(cfg.enable_tool_loop_guard);
        assert_eq!(cfg.tool_loop_guard(), (true, Some(12), Some(3)));
        assert_eq!(cfg.revision.as_deref(), Some("main"));
        assert_eq!(cfg.effective_hf_token().as_deref(), Some("hf_abc123"));
        assert_eq!(cfg.generation_config, "vllm");
        assert_eq!(
            cfg.override_generation_config.as_deref(),
            Some(r#"{"temperature":0.2}"#)
        );
        assert!(!cfg.spaces_between_special_tokens);
        assert_eq!(cfg.clean_up_tokenization_spaces, Some(true));
        assert_eq!(cfg.effective_tool_call_parser(), "qwen3_coder");
        assert_eq!(cfg.effective_reasoning_parser(), "deepseek_r1");
        assert!(cfg.effective_clean_up_tokenization_spaces(Some(false)));
    }

    #[test]
    fn test_bare_and_explicit_bool_cli_flags() {
        let bare = Config::try_parse_from(["spark-plug", "--enable-tool-loop-guard"]).unwrap();
        assert!(bare.enable_tool_loop_guard);
        assert_eq!(bare.tool_loop_guard(), (true, Some(8), Some(2)));

        let bare_followed = Config::try_parse_from([
            "spark-plug",
            "--enable-tool-loop-guard",
            "--clean-up-tokenization-spaces",
            "--chat-template",
            "foo.jinja",
        ])
        .unwrap();
        assert!(bare_followed.enable_tool_loop_guard);
        assert_eq!(bare_followed.clean_up_tokenization_spaces, Some(true));
        assert_eq!(bare_followed.chat_template.as_deref(), Some("foo.jinja"));

        let explicit_false = Config::try_parse_from([
            "spark-plug",
            "--enable-tool-loop-guard",
            "false",
            "--enable-auto-tool-choice",
            "false",
            "--spaces-between-special-tokens",
            "false",
            "--clean-up-tokenization-spaces",
            "false",
        ])
        .unwrap();
        assert!(!explicit_false.enable_tool_loop_guard);
        assert!(!explicit_false.enable_auto_tool_choice);
        assert!(!explicit_false.spaces_between_special_tokens);
        assert_eq!(explicit_false.clean_up_tokenization_spaces, Some(false));
        assert_eq!(explicit_false.tool_loop_guard(), (false, None, None));
    }

    #[test]
    fn test_wave2_bool_and_list_delimiters() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let _env = EnvVarGuard::new(&[("VLLM_API_KEY", None), ("SPARK_PLUG_API_KEY", None)]);
        let cfg = load_from_args([
            "spark-plug",
            "--enable-log-requests",
            "--disable-uvicorn-access-log",
            "false",
            "--disable-log-requests",
            "--allow-credentials",
            "--media-url-allow-redirects",
            "--enable-ssl-refresh",
            "--api-key",
            "k1, k2 , ",
            "--allowed-origins",
            "https://a.example,https://b.example",
            "--allowed-methods",
            "GET,POST",
            "--allowed-headers",
            "Authorization,Content-Type",
            "--allowed-media-domains",
            "cdn.example.com,images.example.org",
        ])
        .unwrap();

        assert!(cfg.enable_log_requests);
        assert!(!cfg.disable_uvicorn_access_log);
        assert!(cfg.should_log_access());
        assert!(cfg.disable_log_requests);
        assert_eq!(cfg.effective_max_log_len(), Some(0));
        assert!(cfg.allow_credentials);
        assert!(cfg.media_url_allow_redirects);
        assert!(cfg.enable_ssl_refresh);
        assert_eq!(cfg.effective_api_keys(), vec!["k1", "k2"]);
        assert_eq!(
            cfg.allowed_origins,
            vec!["https://a.example", "https://b.example"]
        );
        assert_eq!(cfg.allowed_methods, vec!["GET", "POST"]);
        assert_eq!(cfg.allowed_headers, vec!["Authorization", "Content-Type"]);
        assert_eq!(
            cfg.allowed_media_domains,
            vec!["cdn.example.com", "images.example.org"]
        );
    }

    #[test]
    fn test_yaml_and_toml_config_precedence_cli_gt_env_gt_file_gt_default() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let dir = TempDirGuard::new("test_cfg_prec");
        let yaml_path = dir.0.join("cfg.yaml");
        fs::write(
            &yaml_path,
            r#"
listen: "127.0.0.1:9001"
backends: "http://127.0.0.1:9100,http://127.0.0.1:9101"
model-name: "yaml-model"
served_model_name: "yaml-served"
max_concurrency: 12
ttft_slo_ms: 80
api_key: "file-key"
max_body_size: 4096
"#,
        )
        .unwrap();

        let toml_path = dir.0.join("cfg.toml");
        fs::write(
            &toml_path,
            r#"
listen = "127.0.0.1:9002"
backends = ["http://127.0.0.1:9200"]
model_name = "toml-model"
max_concurrency = 24
rate_limit_rpm = 60
rate_limit_tpm = 10000
enable_log_requests = true
"#,
        )
        .unwrap();

        // 1. YAML precedence: CLI > Env > File > Default
        {
            let _env = EnvVarGuard::new(&[
                ("SPARK_PLUG_MODEL_NAME", Some("env-model")),
                ("SPARK_PLUG_MAX_CONCURRENCY", None),
                ("VLLM_API_KEY", None),
                ("SPARK_PLUG_API_KEY", Some("env-alias-key-1,env-alias-key-2")),
                ("VLLM_MAX_BODY_SIZE", None),
                ("SPARK_PLUG_MAX_BODY_SIZE", None),
            ]);
            let cfg = load_from_args([
                "spark-plug",
                "--config",
                yaml_path.to_str().unwrap(),
                "--listen",
                "127.0.0.1:7777", // CLI overrides YAML
            ])
            .unwrap();

            assert_eq!(cfg.listen, "127.0.0.1:7777"); // CLI
            assert_eq!(cfg.model_name, "env-model"); // Env beats YAML
            assert_eq!(cfg.effective_model_name(), "yaml-served"); // YAML served_model_name
            assert_eq!(cfg.max_concurrency, 12); // YAML beats Default (32)
            assert_eq!(cfg.ttft_slo_ms, 80); // YAML
            assert_eq!(
                cfg.backends,
                vec!["http://127.0.0.1:9100", "http://127.0.0.1:9101"]
            ); // YAML string-to-vec
            assert_eq!(
                cfg.effective_api_keys(),
                vec!["env-alias-key-1", "env-alias-key-2"]
            ); // Env alias beats YAML
            assert_eq!(cfg.max_body_size, 4096); // YAML beats Default
            assert_eq!(cfg.max_queue_depth, 256); // Default
        }

        // 2. TOML loading + secondary env aliases
        {
            let _env = EnvVarGuard::new(&[
                ("SPARK_PLUG_MODEL_NAME", None),
                ("VLLM_API_KEY", None),
                ("SPARK_PLUG_API_KEY", None),
                ("VLLM_MAX_BODY_SIZE", None),
                ("SPARK_PLUG_MAX_BODY_SIZE", Some("8388608")),
            ]);
            let cfg = load_from_args([
                "spark-plug",
                "--config",
                toml_path.to_str().unwrap(),
                "--max-concurrency",
                "48",
            ])
            .unwrap();
            assert_eq!(cfg.listen, "127.0.0.1:9002");
            assert_eq!(cfg.backends, vec!["http://127.0.0.1:9200"]);
            assert_eq!(cfg.model_name, "toml-model");
            assert_eq!(cfg.max_concurrency, 48); // CLI beats TOML
            assert_eq!(cfg.rate_limit_rpm, Some(60));
            assert_eq!(cfg.rate_limit_tpm, Some(10000));
            assert!(cfg.enable_log_requests);
            assert_eq!(cfg.max_body_size, 8_388_608);
        }
    }

    #[test]
    fn test_missing_or_malformed_config_file_errors_cleanly() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let dir = TempDirGuard::new("test_cfg_err");

        let missing = dir.0.join("does_not_exist.yaml");
        let err_missing = load_from_args(["spark-plug", "--config", missing.to_str().unwrap()])
            .unwrap_err();
        assert!(err_missing.contains("failed to read config file"));

        let bad_yaml = dir.0.join("bad.yaml");
        fs::write(&bad_yaml, "listen: [unterminated\n").unwrap();
        let err_yaml =
            load_from_args(["spark-plug", "--config", bad_yaml.to_str().unwrap()]).unwrap_err();
        assert!(err_yaml.contains("failed to parse YAML config"));

        let bad_root = dir.0.join("list.yaml");
        fs::write(&bad_root, "- item1\n- item2\n").unwrap();
        let err_root =
            load_from_args(["spark-plug", "--config", bad_root.to_str().unwrap()]).unwrap_err();
        assert!(err_root.contains("top-level mapping"));

        let bad_type = dir.0.join("bad_type.toml");
        fs::write(&bad_type, "max_concurrency = \"not_an_int\"\n").unwrap();
        let err_type =
            load_from_args(["spark-plug", "--config", bad_type.to_str().unwrap()]).unwrap_err();
        assert!(err_type.contains("invalid field value"));
    }

    #[test]
    fn test_tls_enabled_validation() {
        let mut cfg = Config::default();
        assert!(!cfg.tls_enabled().unwrap());

        cfg.ssl_certfile = Some("/tmp/cert.pem".into());
        assert!(cfg.tls_enabled().is_err());

        cfg.ssl_certfile = None;
        cfg.ssl_keyfile = Some("/tmp/key.pem".into());
        assert!(cfg.tls_enabled().is_err());

        cfg.ssl_keyfile = None;
        cfg.ssl_ca_certs = Some("/tmp/ca.pem".into());
        assert!(cfg.tls_enabled().is_err());

        cfg.ssl_certfile = Some("/tmp/cert.pem".into());
        cfg.ssl_keyfile = Some("/tmp/key.pem".into());
        assert!(cfg.tls_enabled().unwrap());
    }

    #[test]
    fn test_conf_and_extensionless_toml_loading() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let _env = EnvVarGuard::new(&[
            ("SPARK_PLUG_LISTEN", None),
            ("SPARK_PLUG_MAX_CONCURRENCY", None),
        ]);
        let dir = TempDirGuard::new("test_cfg_conf");

        let conf_path = dir.0.join("spark_plug.conf");
        fs::write(
            &conf_path,
            "listen = \"127.0.0.1:9999\"\nmax_concurrency = 17\n",
        )
        .unwrap();
        let cfg_conf = load_from_args(["spark-plug", "--config", conf_path.to_str().unwrap()])
            .unwrap();
        assert_eq!(cfg_conf.listen, "127.0.0.1:9999");
        assert_eq!(cfg_conf.max_concurrency, 17);

        let no_ext_path = dir.0.join("spark_plug_config");
        fs::write(
            &no_ext_path,
            "listen = \"127.0.0.1:8888\"\nrate_limit_rpm = 42\n",
        )
        .unwrap();
        let cfg_no_ext =
            load_from_args(["spark-plug", "--config", no_ext_path.to_str().unwrap()]).unwrap();
        assert_eq!(cfg_no_ext.listen, "127.0.0.1:8888");
        assert_eq!(cfg_no_ext.rate_limit_rpm, Some(42));
    }

    #[test]
    fn test_empty_env_vars_preserve_config_and_fallbacks_and_reject_empty_cli() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let dir = TempDirGuard::new("test_empty_env");
        let yaml_path = dir.0.join("cfg.yaml");
        fs::write(
            &yaml_path,
            "api_key: \"file-secret\"\nmax_body_size: 4096\nrate_limit_rpm: 75\n",
        )
        .unwrap();

        // Empty VLLM_API_KEY="", VLLM_MAX_BODY_SIZE="", SPARK_PLUG_MAX_BODY_SIZE="", SPARK_PLUG_RATE_LIMIT_RPM=""
        // must NOT wipe --config file values.
        {
            let _env = EnvVarGuard::new(&[
                ("VLLM_API_KEY", Some("")),
                ("SPARK_PLUG_API_KEY", None),
                ("VLLM_MAX_BODY_SIZE", Some("")),
                ("SPARK_PLUG_MAX_BODY_SIZE", Some("")),
                ("SPARK_PLUG_RATE_LIMIT_RPM", Some("  ")),
            ]);
            let cfg = load_from_args(["spark-plug", "--config", yaml_path.to_str().unwrap()])
                .unwrap();
            assert_eq!(cfg.effective_api_keys(), vec!["file-secret"]);
            assert_eq!(cfg.max_body_size, 4096);
            assert_eq!(cfg.rate_limit_rpm, Some(75));
        }

        // Empty VLLM_API_KEY="" + empty VLLM_MAX_BODY_SIZE="" fall back to SPARK_PLUG_* aliases when set
        {
            let _env = EnvVarGuard::new(&[
                ("VLLM_API_KEY", Some("  ")),
                ("SPARK_PLUG_API_KEY", Some("alias-secret")),
                ("VLLM_MAX_BODY_SIZE", Some("")),
                ("SPARK_PLUG_MAX_BODY_SIZE", Some("16384")),
                ("SPARK_PLUG_RATE_LIMIT_RPM", None),
            ]);
            let cfg = load_from_args(["spark-plug", "--config", yaml_path.to_str().unwrap()])
                .unwrap();
            assert_eq!(cfg.effective_api_keys(), vec!["alias-secret"]);
            assert_eq!(cfg.max_body_size, 16384);
        }

        // Empty VLLM_MAX_BODY_SIZE="" without --config or SPARK_PLUG_MAX_BODY_SIZE falls back to 64 MiB default
        {
            let _env = EnvVarGuard::new(&[
                ("VLLM_API_KEY", Some("")),
                ("SPARK_PLUG_API_KEY", None),
                ("VLLM_MAX_BODY_SIZE", Some("")),
                ("SPARK_PLUG_MAX_BODY_SIZE", None),
            ]);
            let cfg = load_from_args(["spark-plug"]).unwrap();
            assert!(cfg.effective_api_keys().is_empty());
            assert_eq!(cfg.max_body_size, 64 * 1024 * 1024);
        }

        // Explicit empty CLI --max-body-size "" MUST still fail with a clear error
        {
            let _env = EnvVarGuard::new(&[("VLLM_MAX_BODY_SIZE", None)]);
            let err = load_from_args(["spark-plug", "--max-body-size", ""]).unwrap_err();
            assert!(err.contains("cannot parse number from empty string"));
        }
    }

    #[test]
    fn test_wave0_bool_flags_override_yaml_true_to_false() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let _env = EnvVarGuard::new(&[
            ("SPARK_PLUG_JSON_LOGS", None),
            ("SPARK_PLUG_INKLING_DSPARK", None),
            ("SPARK_PLUG_INKLING_LOOPCD", None),
        ]);
        let dir = TempDirGuard::new("test_wave0_bool");
        let yaml_path = dir.0.join("cfg.yaml");
        fs::write(
            &yaml_path,
            "json_logs: true\ninkling_dspark: true\ninkling_loopcd: true\n",
        )
        .unwrap();

        let cfg_from_file =
            load_from_args(["spark-plug", "--config", yaml_path.to_str().unwrap()]).unwrap();
        assert!(cfg_from_file.json_logs);
        assert!(cfg_from_file.inkling_dspark);
        assert!(cfg_from_file.inkling_loopcd);

        let cfg_overridden = load_from_args([
            "spark-plug",
            "--config",
            yaml_path.to_str().unwrap(),
            "--json-logs",
            "false",
            "--inkling-dspark",
            "false",
            "--inkling-loopcd",
            "false",
        ])
        .unwrap();
        assert!(!cfg_overridden.json_logs);
        assert!(!cfg_overridden.inkling_dspark);
        assert!(!cfg_overridden.inkling_loopcd);

        let cfg_bare = load_from_args([
            "spark-plug",
            "--json-logs",
            "--inkling-dspark",
            "--inkling-loopcd",
            "--model-name",
            "custom-model",
        ])
        .unwrap();
        assert!(cfg_bare.json_logs);
        assert!(cfg_bare.inkling_dspark);
        assert!(cfg_bare.inkling_loopcd);
        assert_eq!(cfg_bare.model_name, "custom-model");
    }

    #[test]
    fn test_wave3_m31_flags_precedence_aliases_and_yaml_toml() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let dir = TempDirGuard::new("test_wave3_cfg");
        let yaml_path = dir.0.join("m3.yaml");
        fs::write(
            &yaml_path,
            r#"
max_model_len: 4096
max_num_seqs: 32
max_num_batched_tokens: 4096
num_scheduler_steps: 2
enable_chunked_prefill: false
scheduler-policy: "sjf"
block_size: 32
kv_cache_dtype: "fp8"
gpu_memory_utilization: 0.85
enable_prefix_caching: false
prefix_caching_hash_algo: "xxhash64"
kv_offloading_size: 1024
kv_offloading_dir: "/tmp/kv_nvme"
kv_offloading_nvme_size: 8192
kv_transfer_config: '{"kv_connector":"OffloadingConnector","kv_role":"kv_both"}'
cuda_graph_sizes: "1,2,4,8"
enforce_eager: true
swap_space: 8.5
"#,
        )
        .unwrap();

        let toml_path = dir.0.join("m3.toml");
        fs::write(
            &toml_path,
            r#"
scheduler_policy = "fair_share"
cuda_graph_sizes = [2, 4, 16]
block_size = 64
max_model_len = 8192
"#,
        )
        .unwrap();

        {
            let _env = EnvVarGuard::new(&[
                ("SPARK_PLUG_SCHEDULING_POLICY", None),
                ("SPARK_PLUG_SCHEDULER_POLICY", Some("fcfs")),
                ("SPARK_PLUG_BLOCK_SIZE", None),
                ("SPARK_PLUG_MAX_MODEL_LEN", None),
            ]);
            let cfg = load_from_args([
                "spark-plug",
                "--config",
                yaml_path.to_str().unwrap(),
                "--max-model-len",
                "2048",
                "--enable-chunked-prefill",
                "true",
            ])
            .unwrap();

            assert_eq!(cfg.max_model_len, Some(2048)); // CLI overrides YAML
            assert_eq!(cfg.max_num_seqs, 32);
            assert_eq!(cfg.max_num_batched_tokens, 4096);
            assert_eq!(cfg.num_scheduler_steps, 2);
            assert!(cfg.enable_chunked_prefill); // CLI overrides YAML false
            assert_eq!(cfg.scheduling_policy, "fcfs"); // Env alias beats YAML scheduler-policy
            assert_eq!(cfg.block_size, 32);
            assert_eq!(cfg.kv_cache_dtype, "fp8");
            assert_eq!(cfg.gpu_memory_utilization, 0.85);
            assert!(!cfg.enable_prefix_caching);
            assert_eq!(cfg.prefix_caching_hash_algo, "xxhash64");
            assert_eq!(cfg.kv_offloading_size, 1024);
            assert_eq!(cfg.kv_offloading_dir.as_deref(), Some("/tmp/kv_nvme"));
            assert_eq!(cfg.kv_offloading_nvme_size, 8192);
            assert_eq!(
                cfg.kv_transfer_config.as_deref(),
                Some(r#"{"kv_connector":"OffloadingConnector","kv_role":"kv_both"}"#)
            );
            assert_eq!(cfg.cuda_graph_sizes, vec![1, 2, 4, 8]);
            assert!(cfg.enforce_eager);
            assert_eq!(cfg.swap_space, 8.5);
        }

        // TOML + CLI --scheduler-policy alias
        {
            let _env = EnvVarGuard::new(&[
                ("SPARK_PLUG_SCHEDULING_POLICY", None),
                ("SPARK_PLUG_SCHEDULER_POLICY", None),
            ]);
            let cfg = load_from_args([
                "spark-plug",
                "--config",
                toml_path.to_str().unwrap(),
                "--scheduler-policy",
                "priority",
                "--cuda-graph-sizes",
                "1,8,32",
            ])
            .unwrap();
            assert_eq!(cfg.scheduling_policy, "priority");
            assert_eq!(cfg.cuda_graph_sizes, vec![1, 8, 32]);
            assert_eq!(cfg.block_size, 64);
            assert_eq!(cfg.max_model_len, Some(8192));

            let cfg_toml_only =
                load_from_args(["spark-plug", "--config", toml_path.to_str().unwrap()]).unwrap();
            assert_eq!(cfg_toml_only.scheduling_policy, "fair_share");
            assert_eq!(cfg_toml_only.cuda_graph_sizes, vec![2, 4, 16]);
        }
    }

    #[test]
    fn test_empty_cuda_graph_sizes_env_falls_back_and_rejects_empty_cli() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let dir = TempDirGuard::new("test_empty_cuda_graphs");
        let toml_path = dir.0.join("cfg.toml");
        fs::write(&toml_path, "cuda_graph_sizes = [2, 4, 16]\n").unwrap();

        // Empty SPARK_PLUG_CUDA_GRAPH_SIZES="" without --config falls back to empty default
        {
            let _env = EnvVarGuard::new(&[("SPARK_PLUG_CUDA_GRAPH_SIZES", Some(""))]);
            let cfg = load_from_args(["spark-plug"]).unwrap();
            assert!(cfg.cuda_graph_sizes.is_empty());
        }

        // Empty/whitespace SPARK_PLUG_CUDA_GRAPH_SIZES="  " with --config preserves TOML value
        {
            let _env = EnvVarGuard::new(&[("SPARK_PLUG_CUDA_GRAPH_SIZES", Some("  "))]);
            let cfg = load_from_args(["spark-plug", "--config", toml_path.to_str().unwrap()])
                .unwrap();
            assert_eq!(cfg.cuda_graph_sizes, vec![2, 4, 16]);
        }

        // Non-empty SPARK_PLUG_CUDA_GRAPH_SIZES="1,,4" with empty element fails cleanly
        {
            let _env = EnvVarGuard::new(&[("SPARK_PLUG_CUDA_GRAPH_SIZES", Some("1,,4"))]);
            let err = load_from_args(["spark-plug"]).unwrap_err();
            assert!(err.contains("cannot parse integer from empty string"), "got: {}", err);
        }

        // Explicit CLI --cuda-graph-sizes "" or "1,,4" fails cleanly
        {
            let _env = EnvVarGuard::new(&[("SPARK_PLUG_CUDA_GRAPH_SIZES", None)]);
            let err_empty =
                load_from_args(["spark-plug", "--cuda-graph-sizes", ""]).unwrap_err();
            assert!(
                err_empty.contains("cannot parse number from empty string"),
                "got: {}",
                err_empty
            );
            let err_mid =
                load_from_args(["spark-plug", "--cuda-graph-sizes", "1,,4"]).unwrap_err();
            assert!(
                err_mid.contains("cannot parse number from empty string"),
                "got: {}",
                err_mid
            );
        }
    }

    #[test]
    fn test_space_separated_negative_float_flags_reach_validation() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let _env = EnvVarGuard::new(&[
            ("SPARK_PLUG_GPU_MEMORY_UTILIZATION", None),
            ("SPARK_PLUG_SWAP_SPACE", None),
            ("SPARK_PLUG_RETRY_BUDGET_RATIO", None),
            ("SPARK_PLUG_INKLING_LOOPCD_OMEGA_MAX", None),
        ]);
        let cfg = load_from_args([
            "spark-plug",
            "--gpu-memory-utilization",
            "-0.1",
            "--swap-space",
            "-1.0",
            "--retry-budget-ratio",
            "-0.2",
            "--inkling-loopcd-omega-max",
            "-0.5",
        ])
        .unwrap();
        assert_eq!(cfg.gpu_memory_utilization, -0.1);
        assert_eq!(cfg.swap_space, -1.0);
        assert_eq!(cfg.retry_budget_ratio, -0.2);
        assert_eq!(cfg.inkling_loopcd_omega_max, -0.5);
    }

    #[test]
    fn test_wave4_speculative_and_guided_cli_flags_and_negative_values() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let _env = EnvVarGuard::new(&[
            ("SPARK_PLUG_NUM_SPECULATIVE_TOKENS", None),
            ("SPARK_PLUG_SPECULATIVE_CONFIG", None),
            ("SPARK_PLUG_GUIDED_DECODING_BACKEND", None),
            ("SPARK_PLUG_PROMPT_LOOKUP_MAX", None),
            ("SPARK_PLUG_PROMPT_LOOKUP_MIN", None),
        ]);

        let cfg = load_from_args([
            "spark-plug",
            "--num-speculative-tokens",
            "-1",
            "--speculative-config",
            r#"{"method":"dspark7","num_speculative_tokens":4}"#,
            "--guided-decoding-backend",
            "auto",
            "--prompt-lookup-min",
            "2",
            "--prompt-lookup-max",
            "6",
        ])
        .unwrap();
        assert_eq!(cfg.num_speculative_tokens, Some(-1));
        assert_eq!(
            cfg.speculative_config.as_deref(),
            Some(r#"{"method":"dspark7","num_speculative_tokens":4}"#)
        );
        assert_eq!(cfg.guided_decoding_backend, "auto");
        assert_eq!(cfg.prompt_lookup_min, Some(2));
        assert_eq!(cfg.prompt_lookup_max, Some(6));

        let cfg_eq = load_from_args(["spark-plug", "--num-speculative-tokens=-1"]).unwrap();
        assert_eq!(cfg_eq.num_speculative_tokens, Some(-1));

        let cfg_zero = load_from_args(["spark-plug", "--num-speculative-tokens", "0"]).unwrap();
        assert_eq!(cfg_zero.num_speculative_tokens, Some(0));

        let err_empty = load_from_args(["spark-plug", "--num-speculative-tokens", ""]).unwrap_err();
        assert!(
            err_empty.contains("cannot parse number from empty string"),
            "got: {}",
            err_empty
        );
    }
}
