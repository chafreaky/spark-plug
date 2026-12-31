pub mod api;
pub mod backend;
pub mod chat_template;
pub mod config;
pub mod error;
pub mod inkling_engine;
pub mod kv_locality;
pub mod metrics;
pub mod queue;
pub mod security;
pub mod server;
pub mod tool_parser;

#[cfg(test)]
pub(crate) static TEST_ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

use crate::config::Config;
use crate::inkling_engine::attention::AttentionBackend;
use crate::inkling_engine::config::{
    KvCacheDtype, KvTransferConfig, PrefixHashAlgo, SpeculativeCliConfig,
};
use crate::inkling_engine::quantization::QuantCliMode;
use crate::inkling_engine::safetensors_loader::LoadFormat;
use crate::inkling_engine::vision::{
    parse_and_validate_mm_processor_kwargs, MmEncoderTpMode, MmLimitConfig,
};
use crate::queue::SchedulerPolicy;
use crate::tool_parser::{ReasoningParserRegistry, ToolParserRegistry};
use std::path::Path;
use std::str::FromStr;

pub fn validate_startup_parsers(cfg: &Config) -> Result<(), String> {
    if let Some(ref tp) = cfg.tool_call_parser {
        ToolParserRegistry::get(tp).map_err(|e| format!("invalid --tool-call-parser: {}", e))?;
    }
    if let Some(ref rp) = cfg.reasoning_parser {
        ReasoningParserRegistry::get(rp)
            .map_err(|e| format!("invalid --reasoning-parser: {}", e))?;
    }
    Ok(())
}

pub fn validate_startup_config(cfg: &Config) -> Result<(), String> {
    validate_startup_parsers(cfg)?;
    if cfg.tls_enabled()? {
        if let Some(ref cert) = cfg.ssl_certfile {
            let cert = cert.trim();
            if !Path::new(cert).is_file() {
                return Err(format!("--ssl-certfile does not exist or is not a file: {}", cert));
            }
        }
        if let Some(ref key) = cfg.ssl_keyfile {
            let key = key.trim();
            if !Path::new(key).is_file() {
                return Err(format!("--ssl-keyfile does not exist or is not a file: {}", key));
            }
        }
        if let Some(ref ca) = cfg.ssl_ca_certs {
            let ca = ca.trim();
            if !ca.is_empty() && !Path::new(ca).is_file() {
                return Err(format!("--ssl-ca-certs does not exist or is not a file: {}", ca));
            }
        }
    }
    if let Some(ref log_cfg) = cfg.log_config_file {
        let log_cfg = log_cfg.trim();
        let p = Path::new(log_cfg);
        if !p.is_file() {
            return Err(format!("--log-config-file not found or not a file: {}", log_cfg));
        }
    }
    if !cfg.retry_budget_ratio.is_finite() || cfg.retry_budget_ratio < 0.0 || cfg.retry_budget_ratio > 1.0 {
        return Err(format!(
            "invalid --retry-budget-ratio {:?}: must be between 0.0 and 1.0",
            cfg.retry_budget_ratio
        ));
    }
    let isolation = cfg.engine_isolation.trim();
    if !matches!(isolation, "in_process" | "subprocess") {
        return Err(format!(
            "invalid --engine-isolation '{}': must be 'in_process' or 'subprocess'",
            cfg.engine_isolation
        ));
    }
    let _ = crate::security::build_cors_layer(cfg)?;

    if cfg.max_model_len == Some(0) {
        return Err("invalid --max-model-len 0: must be > 0".to_string());
    }
    if cfg.max_num_seqs == 0 {
        return Err("invalid --max-num-seqs 0: must be > 0".to_string());
    }
    if cfg.max_num_batched_tokens == 0 {
        return Err("invalid --max-num-batched-tokens 0: must be > 0".to_string());
    }
    if cfg.num_scheduler_steps == 0 {
        return Err("invalid --num-scheduler-steps 0: must be > 0".to_string());
    }
    SchedulerPolicy::from_str(&cfg.scheduling_policy).map_err(|e| {
        format!(
            "invalid --scheduling-policy '{}': {}",
            cfg.scheduling_policy, e
        )
    })?;
    if !matches!(cfg.block_size, 16 | 32 | 64 | 128) {
        return Err(format!(
            "invalid --block-size {}: must be one of 16, 32, 64, 128",
            cfg.block_size
        ));
    }
    KvCacheDtype::from_str(&cfg.kv_cache_dtype)
        .map_err(|e| format!("invalid --kv-cache-dtype '{}': {}", cfg.kv_cache_dtype, e))?;
    if !cfg.gpu_memory_utilization.is_finite()
        || cfg.gpu_memory_utilization <= 0.0
        || cfg.gpu_memory_utilization > 1.0
    {
        return Err(format!(
            "invalid --gpu-memory-utilization {:?}: must be in (0.0, 1.0]",
            cfg.gpu_memory_utilization
        ));
    }
    PrefixHashAlgo::from_str(&cfg.prefix_caching_hash_algo).map_err(|e| {
        format!(
            "invalid --prefix-caching-hash-algo '{}': {}",
            cfg.prefix_caching_hash_algo, e
        )
    })?;
    if let Some(ref raw_transfer) = cfg.kv_transfer_config {
        KvTransferConfig::parse_and_validate(raw_transfer)
            .map_err(|e| format!("invalid --kv-transfer-config: {}", e))?;
    }
    if cfg.cuda_graph_sizes.contains(&0) {
        return Err("invalid --cuda-graph-sizes: 0 is not a valid batch size".to_string());
    }
    if !cfg.swap_space.is_finite() || cfg.swap_space < 0.0 {
        return Err(format!(
            "invalid --swap-space {:?}: must be finite and >= 0.0",
            cfg.swap_space
        ));
    }
    if let Some(ref dir) = cfg.kv_offloading_dir {
        let trimmed = dir.trim();
        if trimmed.is_empty() {
            return Err("invalid --kv-offloading-dir: path must not be empty".to_string());
        }
        let p = Path::new(trimmed);
        if p.exists() && !p.is_dir() {
            return Err(format!(
                "invalid --kv-offloading-dir '{}': path exists and is not a directory",
                trimmed
            ));
        }
    }

    if let Some(n) = cfg.num_speculative_tokens {
        if n <= 0 {
            return Err(format!(
                "invalid --num-speculative-tokens {}: speculative token count must be > 0",
                n
            ));
        }
    }
    if let Some(ref raw_spec) = cfg.speculative_config {
        SpeculativeCliConfig::parse_and_validate(raw_spec)
            .map_err(|e| format!("invalid --speculative-config: {}", e))?;
    }
    if let Some(min_n) = cfg.prompt_lookup_min {
        if min_n < 1 {
            return Err(format!(
                "invalid --prompt-lookup-min {}: must be >= 1",
                min_n
            ));
        }
    }
    if let Some(max_n) = cfg.prompt_lookup_max {
        if max_n < 1 {
            return Err(format!(
                "invalid --prompt-lookup-max {}: must be >= 1",
                max_n
            ));
        }
        if let Some(min_n) = cfg.prompt_lookup_min {
            if min_n > max_n {
                return Err(format!(
                    "invalid --prompt-lookup-min {}: must be <= --prompt-lookup-max {}",
                    min_n, max_n
                ));
            }
        }
    }
    let guided_backend = cfg.guided_decoding_backend.trim().to_ascii_lowercase();
    if !matches!(guided_backend.as_str(), "llguidance" | "auto") {
        return Err(format!(
            "invalid --guided-decoding-backend '{}': expected 'llguidance' or 'auto'",
            cfg.guided_decoding_backend
        ));
    }

    QuantCliMode::from_str(&cfg.quantization)
        .map_err(|e| format!("invalid --quantization '{}': {}", cfg.quantization, e))?;
    LoadFormat::from_str(&cfg.load_format)
        .map_err(|e| format!("invalid --load-format '{}': {}", cfg.load_format, e))?;
    AttentionBackend::from_str(&cfg.attention_backend)
        .map_err(|e| format!("invalid --attention-backend '{}': {}", cfg.attention_backend, e))?;
    MmLimitConfig::parse(&cfg.limit_mm_per_prompt)?;
    if let Some(ref raw_kwargs) = cfg.mm_processor_kwargs {
        parse_and_validate_mm_processor_kwargs(raw_kwargs)?;
    }
    MmEncoderTpMode::from_str(&cfg.mm_encoder_tp_mode)?;

    // Wave 6 (#209-#233) startup validation
    crate::inkling_engine::distributed::validate_native_device(
        &cfg.native_device,
        crate::inkling_engine::distributed::query_cuda_device_count(),
    )
    .map_err(|e| format!("invalid --native-device '{}': {}", cfg.native_device, e))?;
    let _ = cfg.to_parallelism_topology()?;
    if cfg.master_addr.trim().is_empty() {
        return Err("invalid --master-addr: must not be empty".to_string());
    }
    if cfg.master_port == 0 {
        return Err("invalid --master-port 0: must be in 1..=65535".to_string());
    }
    let _ = cfg.to_lora_config()?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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

    #[test]
    fn test_validate_startup_config_trims_tls_and_log_paths() {
        let dir = TempDirGuard::new("test_lib_trim");
        let cert = dir.0.join("cert.pem");
        let key = dir.0.join("key.pem");
        let ca = dir.0.join("ca.pem");
        let log_cfg = dir.0.join("log.yaml");
        fs::write(&cert, "cert").unwrap();
        fs::write(&key, "key").unwrap();
        fs::write(&ca, "ca").unwrap();
        fs::write(&log_cfg, "level: info\n").unwrap();

        let mut cfg = Config::default();
        cfg.ssl_certfile = Some(format!("  {} \n", cert.display()));
        cfg.ssl_keyfile = Some(format!("\t{}  ", key.display()));
        cfg.ssl_ca_certs = Some(format!(" {} ", ca.display()));
        cfg.log_config_file = Some(format!(" {} ", log_cfg.display()));

        assert!(validate_startup_config(&cfg).is_ok());

        // Whitespace-only ssl_ca_certs is treated as unset, matching tls_enabled() & TlsPaths::from_config
        cfg.ssl_ca_certs = Some("   ".to_string());
        assert!(validate_startup_config(&cfg).is_ok());
        assert!(crate::security::TlsPaths::from_config(&cfg).unwrap().unwrap().ca_certs.is_none());

        // Non-existent trimmed path still errors
        cfg.log_config_file = Some(format!(" {}/missing.yaml ", dir.0.display()));
        assert!(validate_startup_config(&cfg).is_err());
    }

    #[test]
    fn test_validate_startup_config_m31_bounds() {
        let dir = TempDirGuard::new("test_lib_m31");
        let existing_file = dir.0.join("not_a_dir.txt");
        fs::write(&existing_file, "hi").unwrap();

        let mut ok_cfg = Config::default();
        ok_cfg.block_size = 32;
        ok_cfg.kv_cache_dtype = "fp8_e4m3fn".to_string();
        ok_cfg.gpu_memory_utilization = 0.85;
        ok_cfg.kv_transfer_config =
            Some(r#"{"kv_connector":"OffloadingConnector","kv_role":"kv_both"}"#.to_string());
        ok_cfg.cuda_graph_sizes = vec![1, 2, 4, 8];
        ok_cfg.kv_offloading_dir = Some(dir.0.to_str().unwrap().to_string());
        assert!(validate_startup_config(&ok_cfg).is_ok());

        // block_size 17
        let mut c = Config::default();
        c.block_size = 17;
        let err = validate_startup_config(&c).unwrap_err();
        assert!(err.contains("17"), "expected '17' in {}", err);

        // kv_cache_dtype invalid_kv
        let mut c = Config::default();
        c.kv_cache_dtype = "invalid_kv".to_string();
        let err = validate_startup_config(&c).unwrap_err();
        assert!(err.contains("invalid_kv"), "expected 'invalid_kv' in {}", err);

        // gpu_memory_utilization 1.5
        let mut c = Config::default();
        c.gpu_memory_utilization = 1.5;
        let err = validate_startup_config(&c).unwrap_err();
        assert!(err.contains("1.5"), "expected '1.5' in {}", err);

        // gpu_memory_utilization 0.0 -> MUST contain "0.0"
        let mut c = Config::default();
        c.gpu_memory_utilization = 0.0;
        let err = validate_startup_config(&c).unwrap_err();
        assert!(err.contains("0.0"), "expected '0.0' in {}", err);

        // max_model_len 0
        let mut c = Config::default();
        c.max_model_len = Some(0);
        assert!(validate_startup_config(&c).unwrap_err().contains("0"));

        // max_num_seqs 0
        let mut c = Config::default();
        c.max_num_seqs = 0;
        assert!(validate_startup_config(&c).is_err());

        // max_num_batched_tokens 0 & num_scheduler_steps 0
        let mut c = Config::default();
        c.max_num_batched_tokens = 0;
        assert!(validate_startup_config(&c).is_err());
        let mut c = Config::default();
        c.num_scheduler_steps = 0;
        assert!(validate_startup_config(&c).is_err());

        // invalid scheduling_policy
        let mut c = Config::default();
        c.scheduling_policy = "random_policy".to_string();
        assert!(validate_startup_config(&c).is_err());

        // invalid prefix_caching_hash_algo
        let mut c = Config::default();
        c.prefix_caching_hash_algo = "md5".to_string();
        assert!(validate_startup_config(&c).is_err());

        // invalid kv_transfer_config JSON
        let mut c = Config::default();
        c.kv_transfer_config = Some("{bad json".to_string());
        assert!(validate_startup_config(&c).is_err());

        // cuda_graph_sizes containing 0
        let mut c = Config::default();
        c.cuda_graph_sizes = vec![1, 0, 4];
        assert!(validate_startup_config(&c).is_err());

        // negative swap_space
        let mut c = Config::default();
        c.swap_space = -1.0;
        assert!(validate_startup_config(&c).is_err());

        // kv_offloading_dir pointing to existing file
        let mut c = Config::default();
        c.kv_offloading_dir = Some(existing_file.to_str().unwrap().to_string());
        assert!(validate_startup_config(&c).is_err());
    }

    #[test]
    fn test_validate_startup_config_negative_float_cli_flags() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let cfg_gpu = config::load_from_args([
            "dactyl-serve",
            "--gpu-memory-utilization",
            "-0.1",
        ])
        .unwrap();
        let err_gpu = validate_startup_config(&cfg_gpu).unwrap_err();
        assert!(
            err_gpu.contains("--gpu-memory-utilization") && err_gpu.contains("-0.1"),
            "unexpected err: {}",
            err_gpu
        );

        let cfg_swap = config::load_from_args([
            "dactyl-serve",
            "--swap-space",
            "-1.0",
        ])
        .unwrap();
        let err_swap = validate_startup_config(&cfg_swap).unwrap_err();
        assert!(
            err_swap.contains("--swap-space") && err_swap.contains("-1.0"),
            "unexpected err: {}",
            err_swap
        );

        let cfg_retry = config::load_from_args([
            "dactyl-serve",
            "--retry-budget-ratio",
            "-0.2",
        ])
        .unwrap();
        let err_retry = validate_startup_config(&cfg_retry).unwrap_err();
        assert!(
            err_retry.contains("--retry-budget-ratio") && err_retry.contains("-0.2"),
            "unexpected err: {}",
            err_retry
        );

        let cfg_cg = config::load_from_args([
            "dactyl-serve",
            "--cuda-graph-sizes",
            "1,0,4",
        ])
        .unwrap();
        let err_cg = validate_startup_config(&cfg_cg).unwrap_err();
        assert!(
            err_cg.contains("--cuda-graph-sizes") && err_cg.contains('0'),
            "unexpected err: {}",
            err_cg
        );
    }

    #[test]
    fn test_validate_startup_config_wave4_speculative_and_guided_bounds() {
        let _lock = crate::TEST_ENV_LOCK.blocking_lock();
        let mut ok = Config::default();
        ok.num_speculative_tokens = Some(4);
        ok.speculative_config =
            Some(r#"{"method":"dspark7","num_speculative_tokens":4}"#.to_string());
        ok.prompt_lookup_min = Some(2);
        ok.prompt_lookup_max = Some(5);
        ok.guided_decoding_backend = "llguidance".to_string();
        assert!(validate_startup_config(&ok).is_ok());

        let cfg_neg = config::load_from_args(["dactyl-serve", "--num-speculative-tokens=-1"]).unwrap();
        let err_neg = validate_startup_config(&cfg_neg).unwrap_err();
        assert!(
            err_neg.contains("-1") && err_neg.contains("speculative"),
            "unexpected err: {}",
            err_neg
        );

        let cfg_zero = config::load_from_args(["dactyl-serve", "--num-speculative-tokens", "0"]).unwrap();
        let err_zero = validate_startup_config(&cfg_zero).unwrap_err();
        assert!(
            err_zero.contains('0') && err_zero.contains("speculative"),
            "unexpected err: {}",
            err_zero
        );

        let cfg_bad_spec =
            config::load_from_args(["dactyl-serve", "--speculative-config", "{malformed_json"])
                .unwrap();
        let err_spec = validate_startup_config(&cfg_bad_spec).unwrap_err();
        assert!(
            err_spec.to_ascii_lowercase().contains("speculative"),
            "unexpected err: {}",
            err_spec
        );

        let mut cfg_lookup = Config::default();
        cfg_lookup.prompt_lookup_min = Some(0);
        assert!(validate_startup_config(&cfg_lookup).is_err());

        let mut cfg_lookup_order = Config::default();
        cfg_lookup_order.prompt_lookup_min = Some(6);
        cfg_lookup_order.prompt_lookup_max = Some(3);
        assert!(validate_startup_config(&cfg_lookup_order).is_err());

        let mut cfg_backend = Config::default();
        cfg_backend.guided_decoding_backend = "unknown_backend".to_string();
        assert!(validate_startup_config(&cfg_backend).is_err());
    }
}
