#[global_allocator]
static GLOBAL_ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

use chrono::Utc;
use clap::{CommandFactory, FromArgMatches};
use spark_plug::backend::BackendPool;
use spark_plug::chat_template::ChatTemplateEngine;
use spark_plug::config::{apply_file_and_env_precedence, Config};
use spark_plug::inkling_engine::config::{DefaultSamplingParams, GenerationConfig};
use spark_plug::inkling_engine::quantization::QuantCliMode;
use spark_plug::inkling_engine::distributed::{DistributedBackend, MultiNodeCoordinator};
use spark_plug::inkling_engine::runner::{
    InklingEngineOptions, InklingNativeEngine,
};
use spark_plug::inkling_engine::safetensors_loader::{
    preflight_inkling_model_dir, resolve_model_dir_async, LoadFormat,
};
use spark_plug::inkling_engine::vision::parse_and_validate_mm_processor_kwargs;
use spark_plug::kv_locality::KvLocalityIndex;
use spark_plug::metrics::Metrics;
use spark_plug::queue::{PriorityQueue, SchedulerPolicy};
use spark_plug::security::{ReloadableTlsConfig, TlsPaths};
use spark_plug::server::{build_router_with_runtime, AppState, ServerRuntime};
use spark_plug::tool_parser::ToolLoopGuardConfig;
use spark_plug::validate_startup_config;
use hyper::body::Incoming;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as AutoConnBuilder;
use hyper_util::service::TowerToHyperService;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct ParsedLogConfig {
    level: Option<String>,
    format: Option<String>,
}

fn parse_log_config_file(path: &Path) -> Result<ParsedLogConfig, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read --log-config-file '{}': {}", path.display(), e))?;
    let val: serde_json::Value = if let Ok(v) = serde_json::from_str(&raw) {
        v
    } else if let Ok(v) = serde_saphyr::from_str::<serde_json::Value>(&raw) {
        v
    } else if let Ok(v) = toml::from_str::<serde_json::Value>(&raw) {
        v
    } else {
        return Err(format!(
            "failed to parse --log-config-file '{}' as JSON, YAML, or TOML",
            path.display()
        ));
    };
    let level = val
        .get("level")
        .or_else(|| val.get("log_level"))
        .or_else(|| val.pointer("/root/level"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let format = val
        .get("format")
        .or_else(|| val.get("log_format"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    Ok(ParsedLogConfig { level, format })
}

fn server_cli_command() -> clap::Command {
    Config::command()
        .arg(
            clap::Arg::new("internal_loopback_worker")
                .long("internal-loopback-worker")
                .hide(true)
                .action(clap::ArgAction::SetTrue),
        )
}

#[cfg(test)]
fn parse_server_config_from_args<I, T>(args: I) -> Result<Config, String>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let cmd = server_cli_command();
    let matches = cmd.try_get_matches_from(args).map_err(|e| e.to_string())?;
    let cli_cfg = Config::from_arg_matches(&matches).map_err(|e| e.to_string())?;
    let mut cfg = apply_file_and_env_precedence(cli_cfg, &matches)?;
    if matches.get_flag("internal_loopback_worker") {
        cfg.rate_limit_rpm = None;
        cfg.rate_limit_tpm = None;
        cfg.backends.retain(|b| !b.trim().is_empty());
    }
    validate_startup_config(&cfg)?;
    Ok(cfg)
}

fn parse_server_config_exit_on_help() -> Result<Config, Box<dyn std::error::Error>> {
    let cmd = server_cli_command();
    let matches = cmd.try_get_matches().unwrap_or_else(|e| e.exit());
    let cli_cfg = Config::from_arg_matches(&matches)?;
    let mut cfg = apply_file_and_env_precedence(cli_cfg, &matches)?;
    if matches.get_flag("internal_loopback_worker") {
        cfg.rate_limit_rpm = None;
        cfg.rate_limit_tpm = None;
        cfg.backends.retain(|b| !b.trim().is_empty());
    }
    validate_startup_config(&cfg)?;
    Ok(cfg)
}

fn build_worker_subprocess_args_from(raw_args: &[String], worker_listen: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(raw_args.len() + 24);
    let skip_with_val = [
        "--listen",
        "--backends",
        "--engine-isolation",
        "--ssl-certfile",
        "--ssl-keyfile",
        "--ssl-ca-certs",
        "--ssl-refresh-interval-secs",
        "--api-key",
        "--allowed-origins",
        "--allowed-methods",
        "--allowed-headers",
        "--rate-limit-rpm",
        "--rate-limit-tpm",
    ];
    let skip_bool_flags = [
        "--enable-ssl-refresh",
        "--allow-credentials",
        "--allow-insecure-http",
    ];
    let mut i = 0;
    while i < raw_args.len() {
        let arg = &raw_args[i];
        if arg == "--internal-loopback-worker" {
            i += 1;
            continue;
        }
        if skip_bool_flags
            .iter()
            .any(|k| arg == k || arg.strip_prefix(k).is_some_and(|r| r.starts_with('=')))
        {
            if !arg.contains('=')
                && raw_args
                    .get(i + 1)
                    .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "true" | "false"))
            {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if skip_with_val
            .iter()
            .any(|k| arg == k || arg.strip_prefix(k).is_some_and(|r| r.starts_with('=')))
        {
            if !arg.contains('=') {
                i = (i + 2).min(raw_args.len());
            } else {
                i += 1;
            }
            continue;
        }
        out.push(arg.clone());
        i += 1;
    }
    out.extend([
        "--listen".to_string(),
        worker_listen.to_string(),
        "--engine-isolation".to_string(),
        "in_process".to_string(),
        "--backends".to_string(),
        "".to_string(),
        "--ssl-certfile".to_string(),
        "".to_string(),
        "--ssl-keyfile".to_string(),
        "".to_string(),
        "--ssl-ca-certs".to_string(),
        "".to_string(),
        "--enable-ssl-refresh=false".to_string(),
        "--api-key".to_string(),
        "".to_string(),
        "--allowed-origins".to_string(),
        "".to_string(),
        "--allow-credentials=false".to_string(),
        "--internal-loopback-worker".to_string(),
    ]);
    out
}

fn build_worker_subprocess_args(cfg: &Config, worker_listen: &str) -> Vec<String> {
    let _ = cfg;
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    build_worker_subprocess_args_from(&raw_args, worker_listen)
}

fn reserve_loopback_port() -> Result<u16, String> {
    let sock = std::net::TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to allocate loopback port for engine worker: {}", e))?;
    let port = sock
        .local_addr()
        .map_err(|e| format!("failed to inspect loopback port: {}", e))?
        .port();
    drop(sock);
    Ok(port)
}

async fn spawn_and_wait_worker(
    exe: &Path,
    args: &[String],
    worker_url: &str,
    client: &reqwest::Client,
) -> Result<tokio::process::Child, String> {
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(args)
        .env_remove("VLLM_API_KEY")
        .env_remove("SPARK_PLUG_API_KEY")
        .env_remove("SPARK_PLUG_SSL_CERTFILE")
        .env_remove("SPARK_PLUG_SSL_KEYFILE")
        .env_remove("SPARK_PLUG_SSL_CA_CERTS")
        .env_remove("SPARK_PLUG_ENABLE_SSL_REFRESH")
        .env_remove("SPARK_PLUG_SSL_REFRESH_INTERVAL_SECS")
        .env_remove("SPARK_PLUG_ALLOWED_ORIGINS")
        .env_remove("SPARK_PLUG_ALLOWED_METHODS")
        .env_remove("SPARK_PLUG_ALLOWED_HEADERS")
        .env_remove("SPARK_PLUG_ALLOW_CREDENTIALS")
        .env_remove("SPARK_PLUG_RATE_LIMIT_RPM")
        .env_remove("SPARK_PLUG_RATE_LIMIT_TPM")
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn isolated engine worker: {}", e))?;

    let health_url = format!("{}/health", worker_url);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    loop {
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!(
                "isolated engine worker exited prematurely with status {}",
                status
            ));
        }
        if let Ok(resp) = client
            .get(&health_url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
        {
            if resp.status().is_success() {
                return Ok(child);
            }
        }
        if tokio::time::Instant::now() >= deadline {
            let _ = child.kill().await;
            return Err("timed out waiting for isolated engine worker /health".to_string());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var_os("CUBLAS_WORKSPACE_CONFIG").is_none() {
        std::env::set_var("CUBLAS_WORKSPACE_CONFIG", ":4096:8");
    }
    let mut cfg = parse_server_config_exit_on_help()?;

    let parsed_log_cfg = match cfg.log_config_file.as_deref() {
        Some(p) => Some(parse_log_config_file(Path::new(p.trim()))?),
        None => None,
    };
    let default_level = parsed_log_cfg
        .as_ref()
        .and_then(|c| c.level.as_deref())
        .unwrap_or("info");
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));
    let use_json_logs = cfg.json_logs
        || parsed_log_cfg
            .as_ref()
            .and_then(|c| c.format.as_deref())
            == Some("json");
    if use_json_logs {
        tracing_subscriber::fmt().with_env_filter(filter).json().init();
    } else {
        tracing_subscriber::fmt().with_env_filter(filter).init();
    }

    let tls_paths = TlsPaths::from_config(&cfg)?;
    let cancel_token = CancellationToken::new();
    let mut bg_handles: Vec<tokio::task::JoinHandle<()>> = Vec::new();

    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .pool_max_idle_per_host(cfg.max_concurrency.max(64))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()?;

    let isolated_subprocess = cfg.engine_isolation.trim() == "subprocess"
        && (cfg.inkling_model.is_some() || cfg.native_gguf.is_some());

    if !isolated_subprocess && cfg.nnodes > 1 {
        let topology = cfg
            .to_parallelism_topology()
            .map_err(|e| format!("invalid parallelism topology: {}", e))?;
        let dist_backend = cfg
            .distributed_executor_backend
            .parse::<DistributedBackend>()
            .unwrap_or(DistributedBackend::Mp);
        let coord = MultiNodeCoordinator {
            backend: dist_backend,
            nnodes: cfg.nnodes,
            node_rank: cfg.node_rank,
            master_addr: cfg.master_addr.clone(),
            master_port: cfg.master_port,
            global_rank: cfg.node_rank,
            local_rank: 0,
            world_size: topology.world_size(),
        };
        coord
            .validate()
            .map_err(|e| format!("multi-node coordinator validation failed: {}", e))?;
        info!(
            nnodes = coord.nnodes,
            node_rank = coord.node_rank,
            master_addr = %coord.master_addr,
            master_port = coord.master_port,
            backend = %coord.backend,
            world_size = coord.world_size,
            "MultiNodeCoordinator validated"
        );
    }

    let mut subprocess_child: Option<(PathBuf, Vec<String>, String, tokio::process::Child)> = None;
    if isolated_subprocess {
        let worker_port = reserve_loopback_port()?;
        let worker_listen = format!("127.0.0.1:{}", worker_port);
        let worker_url = format!("http://{}", worker_listen);
        let exe = std::env::current_exe()?;
        let worker_args = build_worker_subprocess_args(&cfg, &worker_listen);
        let child = spawn_and_wait_worker(&exe, &worker_args, &worker_url, &client).await?;
        cfg.backends = vec![worker_url.clone()];
        subprocess_child = Some((exe, worker_args, worker_url, child));
        info!(worker_listen = %worker_listen, "Isolated engine subprocess started");
    }

    let pool = Arc::new(BackendPool::new(
        cfg.backends.clone(),
        cfg.cb_failure_threshold,
        cfg.cb_cooldown_secs,
    ));
    bg_handles.push(pool.clone().spawn_health_monitor_with_cancel(
        client.clone(),
        cfg.health_interval_secs,
        cancel_token.clone(),
    ));

    let sched_policy = cfg
        .scheduling_policy
        .parse::<SchedulerPolicy>()
        .unwrap_or(SchedulerPolicy::Priority);
    let eff_max_concurrency = cfg.max_concurrency.max(cfg.max_num_seqs);
    let queue = PriorityQueue::new_with_policy(
        eff_max_concurrency,
        cfg.max_queue_depth.max(eff_max_concurrency * 4),
        cfg.queue_timeout_ms,
        sched_policy,
        150,
    );
    let metrics = Arc::new(Metrics::from_config(&cfg));
    if let Some(ref lora) = cfg.lora_adapter {
        metrics.set_lora_requests_info(&[lora.clone()], &[], 1);
    }
    let kv_locality = Arc::new(KvLocalityIndex::new(8192));

    let hf_tok = cfg.effective_hf_token();

    // Resolve model directory ONLY when --inkling-model or --native-tokenizer is provided
    // (never hit HF Hub in pure proxy mode!).
    let resolved_inkling_dir: Option<PathBuf> = if !isolated_subprocess {
        match &cfg.inkling_model {
            Some(m) => {
                let p = Path::new(m);
                if p.is_dir() {
                    Some(p.to_path_buf())
                } else {
                    Some(
                        resolve_model_dir_async(
                            m,
                            cfg.revision.as_deref(),
                            hf_tok.as_deref(),
                            &client,
                        )
                        .await
                        .map_err(|e| format!("failed to resolve --inkling-model '{}': {}", m, e))?,
                    )
                }
            }
            None => None,
        }
    } else {
        None
    };

    let load_format = cfg
        .load_format
        .parse::<LoadFormat>()
        .map_err(|e| format!("invalid --load-format: {}", e))?;
    let quant_mode = cfg
        .quantization
        .parse::<QuantCliMode>()
        .map_err(|e| format!("invalid --quantization: {}", e))?;

    if let Some(ref model_dir) = resolved_inkling_dir {
        preflight_inkling_model_dir(model_dir, load_format, quant_mode)
            .map_err(|e| format!("model preflight failed for '{}': {}", model_dir.display(), e))?;
    }

    let resolved_tok_dir: Option<PathBuf> = if !isolated_subprocess && resolved_inkling_dir.is_none()
    {
        match &cfg.native_tokenizer {
            Some(tok) => {
                let p = Path::new(tok);
                if p.is_file() {
                    p.parent().map(Path::to_path_buf)
                } else if p.is_dir() {
                    Some(p.to_path_buf())
                } else {
                    Some(
                        resolve_model_dir_async(
                            tok,
                            cfg.revision.as_deref(),
                            hf_tok.as_deref(),
                            &client,
                        )
                        .await
                        .map_err(|e| {
                            format!("failed to resolve --native-tokenizer '{}': {}", tok, e)
                        })?,
                    )
                }
            }
            None => None,
        }
    } else {
        None
    };

    let template_dir = resolved_inkling_dir
        .as_deref()
        .or(resolved_tok_dir.as_deref());
    let chat_template = Arc::new(
        ChatTemplateEngine::load(cfg.chat_template.as_deref(), template_dir)
            .map_err(|e| format!("failed to load chat template: {}", e))?,
    );

    let (tl_enabled, tl_max_calls, tl_max_empty) = cfg.tool_loop_guard();
    let loopcd_omega_max = if cfg.inkling_loopcd {
        cfg.inkling_loopcd_omega_max.max(0.0)
    } else {
        0.0
    };
    let mm_processor_kwargs = match cfg.mm_processor_kwargs.as_deref() {
        Some(raw) => Some(
            parse_and_validate_mm_processor_kwargs(raw)
                .map_err(|e| format!("invalid --mm-processor-kwargs: {}", e))?,
        ),
        None => None,
    };
    let inkling_opts = InklingEngineOptions {
        max_kv_blocks: cfg.inkling_kv_blocks,
        num_passes_override: cfg.inkling_passes,
        prefill_passes_override: cfg.inkling_prefill_passes,
        enable_dspark: cfg.inkling_dspark,
        loopcd_omega_max,
        revision: cfg.revision.clone(),
        hf_token: hf_tok.clone(),
        generation_config: cfg.generation_config.clone(),
        override_generation_config: cfg.override_generation_config.clone(),
        tool_call_parser: cfg.tool_call_parser.clone(),
        reasoning_parser: cfg.reasoning_parser.clone(),
        enable_auto_tool_choice: cfg.enable_auto_tool_choice,
        tool_loop_guard: ToolLoopGuardConfig::from_flags(tl_enabled, tl_max_calls, tl_max_empty),
        spaces_between_special_tokens: cfg.spaces_between_special_tokens,
        clean_up_tokenization_spaces: cfg.clean_up_tokenization_spaces,
        quantization: quant_mode,
        load_format,
        mm_processor_kwargs,
    };

    let resolved_inkling_kernels: Option<std::path::PathBuf> = if !isolated_subprocess {
        if let Some(ref k) = cfg.inkling_kernels {
            Some(std::path::PathBuf::from(k))
        } else if resolved_inkling_dir.is_some() {
            let mut candidates = vec![std::path::PathBuf::from("./libspark_plug_kernels.so")];
            if let Ok(exe) = std::env::current_exe() {
                if let Some(exe_dir) = exe.parent() {
                    candidates.push(exe_dir.join("libspark_plug_kernels.so"));
                    candidates.push(exe_dir.join("../../libspark_plug_kernels.so"));
                }
            }
            if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
                Some(found)
            } else {
                return Err(
                    "libspark_plug_kernels.so not found (probed ./libspark_plug_kernels.so, <exe_dir>/libspark_plug_kernels.so, and <exe_dir>/../../libspark_plug_kernels.so); run ./build.sh or pass --inkling-kernels <path>"
                        .into(),
                );
            }
        } else {
            None
        }
    } else {
        None
    };

    #[cfg_attr(not(feature = "native"), allow(unused_mut))]
    let mut inkling_engine = if !isolated_subprocess {
        match (&resolved_inkling_dir, &resolved_inkling_kernels) {
            (Some(model_dir), Some(kernels_so)) => {
                let model_str = model_dir.to_string_lossy().to_string();
                let eng = InklingNativeEngine::load_from_config(
                    &model_str,
                    kernels_so.as_path(),
                    &inkling_opts,
                    &cfg,
                )
                .map_err(|e| format!("failed to load pure-Rust InklingNativeEngine: {}", e))?;
                eng.attach_priority_queue(queue.clone());
                eng.attach_locality_index(kv_locality.clone());
                if let (Some(prompts_path), Some(out_path)) =
                    (&cfg.dump_dspark_prompts, &cfg.dump_dspark_out)
                {
                    let raw = std::fs::read_to_string(prompts_path)?;
                    let mut prompts = Vec::new();
                    for line in raw.lines() {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                            if let Some(p) = v.get("prompt").and_then(|x| x.as_str()) {
                                prompts.push(p.to_string());
                            }
                        }
                    }
                    let (n_seqs, n_toks) = eng
                        .dump_dspark_dataset(&prompts, 128, Path::new(out_path))
                        .map_err(|e| format!("dump_dspark_dataset failed: {}", e))?;
                    info!(
                        n_seqs = n_seqs,
                        n_toks = n_toks,
                        out = %out_path,
                        "Dumped on-policy DSpark-7 distillation dataset"
                    );
                    return Ok(());
                }
                Some(Arc::new(eng))
            }
            _ => None,
        }
    } else {
        None
    };

    // Validate/load explicit --generation-config / --override-generation-config even in proxy mode (#250)
    let explicit_gen_cfg = if !isolated_subprocess
        && inkling_engine.is_none()
        && ((cfg.generation_config != "auto" && cfg.generation_config != "vllm")
            || cfg.override_generation_config.is_some())
    {
        Some(
            GenerationConfig::load(
                template_dir.unwrap_or_else(|| Path::new("/__spark_plug_no_model_dir__")),
                &cfg.generation_config,
                cfg.override_generation_config.as_deref(),
            )
            .map_err(|e| format!("failed to load generation_config: {}", e))?,
        )
    } else {
        None
    };

    let default_sampling = if let Some(ref eng) = inkling_engine {
        eng.default_sampling_params()
    } else if let Some(ref gc) = explicit_gen_cfg {
        gc.resolve_sampling_defaults()
    } else {
        DefaultSamplingParams::default()
    };

    let listen_addr = cfg.listen.clone();
    let drain_timeout_secs = cfg.shutdown_drain_timeout_secs;
    let stat_interval_secs = cfg.stat_logger_interval_secs;
    let watchdog_interval_secs = cfg.engine_watchdog_interval_secs;
    let enable_ssl_refresh = cfg.enable_ssl_refresh;
    let ssl_refresh_interval_secs = cfg.ssl_refresh_interval_secs;

    let mut runtime_val = ServerRuntime::from_config_with_cancel(
        &cfg,
        cancel_token.clone(),
    );
    if let Some(ref eng) = inkling_engine {
        runtime_val.attach_inkling_engine(eng);
        let snap = eng.lora_metrics();
        if snap.loaded_loras > 0 {
            metrics.set_lora_requests_info_with_loaded(
                &snap.running_lora_adapters,
                &snap.waiting_lora_adapters,
                snap.max_lora,
                true,
            );
        }
    } else if !isolated_subprocess && cfg.enable_lora && !cfg.lora_modules.is_empty() {
        let loaded = runtime_val
            .lora_manager
            .write()
            .map_err(|_| "LoRAManager lock poisoned".to_string())?
            .load_startup_modules()
            .map_err(|e| format!("failed to load startup --lora-modules: {}", e))?;
        if !loaded.is_empty() {
            if let Ok(guard) = runtime_val.lora_manager.read() {
                let snap = guard.metrics_snapshot(&[], &[]);
                metrics.set_lora_requests_info_with_loaded(
                    &snap.running_lora_adapters,
                    &snap.waiting_lora_adapters,
                    snap.max_lora,
                    snap.loaded_loras > 0,
                );
            }
            info!(
                count = loaded.len(),
                "Loaded startup --lora-modules adapters in gateway mode"
            );
        }
    }
    let runtime = Arc::new(runtime_val);
    let initial_dp_size = cfg.data_parallel_size.max(1);
    let state = Arc::new(AppState {
        cfg,
        client: client.clone(),
        pool: pool.clone(),
        queue: queue.clone(),
        metrics: metrics.clone(),
        kv_locality,
        inkling_engine: inkling_engine.clone(),
        chat_template,
        default_sampling,
        created_at: Utc::now().timestamp(),
        elastic_dp_size: Arc::new(AtomicUsize::new(initial_dp_size)),
    });

    // Periodic StatLogger (#279)
    if stat_interval_secs > 0 {
        let m_cl = metrics.clone();
        let q_cl = queue.clone();
        let eng_cl = inkling_engine.clone();
        let cancel_cl = cancel_token.clone();
        bg_handles.push(tokio::spawn(async move {
            let period = Duration::from_secs(stat_interval_secs.max(1));
            let mut ticker = tokio::time::interval(period);
            ticker.tick().await;
            let mut last_at = Instant::now();
            let mut last_prompt_toks = m_cl.prompt_tokens_total.load(Ordering::Relaxed);
            let mut last_comp_toks = m_cl.completion_tokens_total.load(Ordering::Relaxed);
            loop {
                tokio::select! {
                    _ = cancel_cl.cancelled() => break,
                    _ = ticker.tick() => {}
                }
                m_cl.sync_queue_state(&q_cl);
                let eng_lm = if let Some(ref eng) = eng_cl {
                    let lm = eng.load_metrics();
                    m_cl.sync_engine_metrics(&lm);
                    let snap = eng.lora_metrics();
                    if snap.loaded_loras > 0
                        || !snap.running_lora_adapters.is_empty()
                        || !snap.waiting_lora_adapters.is_empty()
                    {
                        m_cl.set_lora_requests_info_with_loaded(
                            &snap.running_lora_adapters,
                            &snap.waiting_lora_adapters,
                            snap.max_lora,
                            snap.loaded_loras > 0,
                        );
                    }
                    Some(lm)
                } else {
                    None
                };
                let now = Instant::now();
                let dt = now.duration_since(last_at).as_secs_f64().max(1e-6);
                let p_toks = m_cl.prompt_tokens_total.load(Ordering::Relaxed);
                let c_toks = m_cl.completion_tokens_total.load(Ordering::Relaxed);
                let avg_prompt_tps = (p_toks.saturating_sub(last_prompt_toks) as f64) / dt;
                let avg_gen_tps = (c_toks.saturating_sub(last_comp_toks) as f64) / dt;
                last_at = now;
                last_prompt_toks = p_toks;
                last_comp_toks = c_toks;
                let running = m_cl.requests_in_flight.load(Ordering::Relaxed);
                let waiting = q_cl.waiting_count();
                let kv_cache_usage = eng_lm.as_ref().map_or(0.0, |lm| lm.kv_cache_usage_ratio);
                let apc_cache_queries = eng_lm.as_ref().map_or(0, |lm| lm.apc_cache_queries);
                let apc_cache_hits = eng_lm.as_ref().map_or(0, |lm| lm.apc_cache_hits);
                let preemptions_total = eng_lm.as_ref().map_or(0, |lm| lm.preemptions_total);
                info!(
                    avg_prompt_throughput = avg_prompt_tps,
                    avg_generation_throughput = avg_gen_tps,
                    running,
                    waiting,
                    kv_cache_usage,
                    apc_cache_queries,
                    apc_cache_hits,
                    preemptions_total,
                    "StatLogger: avg_prompt_throughput={:.1} tok/s, avg_generation_throughput={:.1} tok/s, running={}, waiting={}, kv_cache_usage={:.3}, apc_queries={}, apc_hits={}, preemptions={}",
                    avg_prompt_tps,
                    avg_gen_tps,
                    running,
                    waiting,
                    kv_cache_usage,
                    apc_cache_queries,
                    apc_cache_hits,
                    preemptions_total
                );
            }
        }));
    }

    // Engine watchdog (#289)
    if let Some((exe, worker_args, worker_url, mut child)) = subprocess_child {
        let rt_cl = runtime.clone();
        let client_cl = client.clone();
        let cancel_cl = cancel_token.clone();
        bg_handles.push(tokio::spawn(async move {
            let period = Duration::from_secs(watchdog_interval_secs.max(1));
            let mut ticker = tokio::time::interval(period);
            let health_url = format!("{}/health", worker_url);
            loop {
                tokio::select! {
                    _ = cancel_cl.cancelled() => {
                        let _ = child.kill().await;
                        let _ = child.wait().await;
                        break;
                    }
                    _ = ticker.tick() => {}
                }
                let exited = match child.try_wait() {
                    Ok(Some(st)) => {
                        warn!(status = %st, "Isolated engine subprocess exited unexpectedly");
                        true
                    }
                    Ok(None) => false,
                    Err(e) => {
                        warn!(error = %e, "Failed to poll isolated engine subprocess");
                        true
                    }
                };
                let healthy = if exited {
                    false
                } else {
                    match client_cl
                        .get(&health_url)
                        .timeout(Duration::from_secs(2))
                        .send()
                        .await
                    {
                        Ok(r) => r.status().is_success(),
                        Err(_) => false,
                    }
                };
                rt_cl.engine_healthy.store(healthy, Ordering::Release);
                if exited {
                    match spawn_and_wait_worker(&exe, &worker_args, &worker_url, &client_cl).await {
                        Ok(new_child) => {
                            child = new_child;
                            rt_cl.engine_healthy.store(true, Ordering::Release);
                            info!("Restarted isolated engine subprocess");
                        }
                        Err(e) => {
                            error!(error = %e, "Failed to restart isolated engine subprocess");
                        }
                    }
                }
            }
        }));
    } else if inkling_engine.is_some() {
        let ink_cl = inkling_engine.clone();
        let rt_cl = runtime.clone();
        let cancel_cl = cancel_token.clone();
        bg_handles.push(tokio::spawn(async move {
            let period = Duration::from_secs(watchdog_interval_secs.max(1));
            let mut ticker = tokio::time::interval(period);
            loop {
                tokio::select! {
                    _ = cancel_cl.cancelled() => break,
                    _ = ticker.tick() => {}
                }
                let ok = ink_cl.as_ref().map(|e| e.check_health()).unwrap_or(true);
                let prev = rt_cl.engine_healthy.swap(ok, Ordering::Release);
                if prev && !ok {
                    error!("Engine health watchdog detected EngineDeadError -> marking unhealthy");
                } else if !prev && ok {
                    info!("Engine health watchdog recovered -> marking healthy");
                }
            }
        }));
    }

    let app = build_router_with_runtime(state.clone(), runtime.clone());
    let listener = TcpListener::bind(&listen_addr).await?;
    let tls_active = tls_paths.is_some();
    let reloadable_tls = if let Some(paths) = tls_paths {
        Some(ReloadableTlsConfig::load(paths)?)
    } else {
        None
    };
    #[cfg(unix)]
    if let Some(h) = spawn_sighup_handler(reloadable_tls.clone(), cancel_token.clone()) {
        bg_handles.push(h);
    }
    info!(listen = %listen_addr, tls = tls_active, "spark-plug started");

    if let Some(reloadable) = reloadable_tls {
        if enable_ssl_refresh {
            bg_handles.push(reloadable.clone().spawn_refresh_task(
                Duration::from_secs(ssl_refresh_interval_secs.max(1)),
                cancel_token.clone(),
            ));
        }
        serve_tls_with_drain(
            listener,
            reloadable,
            app,
            runtime.clone(),
            metrics.clone(),
            drain_timeout_secs,
        )
        .await;
    } else {
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .tcp_nodelay(true)
        .with_graceful_shutdown(run_two_phase_drain(
            runtime.clone(),
            metrics.clone(),
            drain_timeout_secs,
        ))
        .await?;
    }

    cancel_token.cancel();
    for h in bg_handles {
        let _ = tokio::time::timeout(Duration::from_secs(2), h).await;
    }
    drop(state);
    #[cfg(feature = "native")]
    if let Some(eng) = inkling_engine.take() {
        let _ = tokio::task::spawn_blocking(move || {
            eng.engine_core().shutdown();
        })
        .await;
    }
    #[cfg(not(feature = "native"))]
    drop(inkling_engine);
    info!("spark-plug shut down gracefully");
    Ok(())
}

async fn serve_tls_with_drain(
    listener: TcpListener,
    tls_cfg: ReloadableTlsConfig,
    app: axum::Router,
    runtime: Arc<ServerRuntime>,
    metrics: Arc<Metrics>,
    drain_timeout_secs: u64,
) {
    let drain_done = tokio::sync::Notify::new();
    let rt_cl = runtime.clone();
    let m_cl = metrics.clone();
    tokio::pin!(let drain_fut = async move {
        run_two_phase_drain(rt_cl, m_cl, drain_timeout_secs).await;
        drain_done.notify_waiters();
    };);

    let mut conn_handles = tokio::task::JoinSet::new();
    loop {
        tokio::select! {
            _ = &mut drain_fut => {
                break;
            }
            accept_res = listener.accept() => {
                let (tcp_stream, peer_addr) = match accept_res {
                    Ok(v) => v,
                    Err(e) => {
                        warn!(error = %e, "TLS TCP accept error");
                        continue;
                    }
                };
                let _ = tcp_stream.set_nodelay(true);
                let acceptor = tls_cfg.acceptor();
                let svc = app.clone().map_request(move |mut req: axum::http::Request<Incoming>| {
                    req.extensions_mut().insert(axum::extract::ConnectInfo(peer_addr));
                    req
                });
                conn_handles.spawn(async move {
                    let tls_stream = match acceptor.accept(tcp_stream).await {
                        Ok(s) => s,
                        Err(e) => {
                            warn!(peer = %peer_addr, error = %e, "TLS handshake failed");
                            return;
                        }
                    };
                    let io = TokioIo::new(tls_stream);
                    let hyper_svc = TowerToHyperService::new(svc);
                    let builder = AutoConnBuilder::new(TokioExecutor::new());
                    if let Err(e) = builder.serve_connection_with_upgrades(io, hyper_svc).await {
                        warn!(peer = %peer_addr, error = %e, "TLS HTTP connection error");
                    }
                });
            }
        }
        while conn_handles.try_join_next().is_some() {}
    }

    let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    while tokio::time::Instant::now() < deadline && !conn_handles.is_empty() {
        let _ = tokio::time::timeout(Duration::from_millis(100), conn_handles.join_next()).await;
    }
    conn_handles.abort_all();
}

async fn run_two_phase_drain(
    runtime: Arc<ServerRuntime>,
    metrics: Arc<Metrics>,
    drain_timeout_secs: u64,
) {
    shutdown_signal().await;
    runtime.draining.store(true, Ordering::Release);
    if metrics.requests_in_flight.load(Ordering::Acquire) > 0 && drain_timeout_secs > 0 {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(drain_timeout_secs);
        while metrics.requests_in_flight.load(Ordering::Acquire) > 0
            && tokio::time::Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    info!(
        remaining_in_flight = metrics.requests_in_flight.load(Ordering::Acquire),
        "Shutdown drain phase complete"
    );
}

#[cfg(unix)]
fn spawn_sighup_handler(
    reloadable_tls: Option<ReloadableTlsConfig>,
    cancel_token: CancellationToken,
) -> Option<tokio::task::JoinHandle<()>> {
    match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()) {
        Ok(mut sig) => Some(tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = cancel_token.cancelled() => break,
                    res = sig.recv() => {
                        if res.is_none() {
                            break;
                        }
                        if let Some(ref tls) = reloadable_tls {
                            match tls.reload_if_changed() {
                                Ok(true) => info!("Received SIGHUP — reloaded TLS certificates"),
                                Ok(false) => info!("Received SIGHUP — TLS certificates unchanged"),
                                Err(e) => warn!(error = %e, "Received SIGHUP — TLS reload failed; retaining active certificate"),
                            }
                        } else {
                            info!("Received SIGHUP — reload signal acknowledged");
                        }
                    }
                }
            }
        })),
        Err(e) => {
            warn!(error = %e, "Failed to install SIGHUP handler");
            None
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutdown signal received — draining in-flight requests");
}

#[cfg(test)]
mod tests {
    use super::*;
    use spark_plug::server::build_router;
    use spark_plug::validate_startup_parsers;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::routing::{get, post};
    use axum::Json;
    use serde_json::{json, Value};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tower::ServiceExt;

    async fn spawn_mock_backend(fail_first_n: usize) -> (String, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let c_cl = calls.clone();
        let app = axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/v1/chat/completions",
                post(move |Json(req): Json<Value>| {
                    let c = c_cl.clone();
                    async move {
                        let n = c.fetch_add(1, Ordering::Relaxed);
                        if n < fail_first_n {
                            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "boom"})));
                        }
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "chatcmpl-mock",
                                "model": req.get("model").cloned().unwrap_or(json!("mock")),
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "patch ok"}}],
                                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
                            })),
                        )
                    }
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{}", addr), calls)
    }

    #[tokio::test]
    async fn test_failover_metrics_and_trace_introspection() {
        let (bad_url, _) = spawn_mock_backend(10).await;
        let (good_url, good_calls) = spawn_mock_backend(0).await;

        let cfg = Config {
            listen: "127.0.0.1:0".into(),
            backends: vec![bad_url, good_url],
            model_name: "thinkingmachines/Inkling-2-Mini".into(),
            lora_adapter: Some("sec-v3-lora128".into()),
            max_concurrency: 4,
            max_queue_depth: 16,
            queue_timeout_ms: 5000,
            request_timeout_secs: 10,
            max_retries: 2,
            cb_failure_threshold: 1,
            cb_cooldown_secs: 30,
            health_interval_secs: 60,
            json_logs: false,
            native_gguf: None,
            native_tokenizer: None,
            native_device: "auto".into(),
            ttft_slo_ms: 50,
            inkling_model: None,
            inkling_kernels: None,
            inkling_passes: None,
            inkling_prefill_passes: None,
            inkling_kv_blocks: 256,
            inkling_dspark: false,
            inkling_loopcd: false,
            inkling_loopcd_omega_max: 0.5,
            dump_dspark_prompts: None,
            dump_dspark_out: None,
            ..Config::default()
        };
        let state = Arc::new(AppState {
            cfg: cfg.clone(),
            client: reqwest::Client::new(),
            pool: Arc::new(BackendPool::new(cfg.backends, 1, 30)),
            queue: PriorityQueue::new(4, 16, 5000),
            metrics: Arc::new(Metrics::default()),
            kv_locality: Arc::new(KvLocalityIndex::new(256)),
            inkling_engine: None,
            chat_template: Arc::new(ChatTemplateEngine::inkling_fallback()),
            default_sampling: DefaultSamplingParams::default(),
            created_at: 1_700_000_000,
            elastic_dp_size: Arc::new(AtomicUsize::new(1)),
        });
        let app = build_router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("x-priority", "high")
            .header("x-trace-id", "trace-test-001")
            .body(Body::from(
                json!({"messages": [{"role": "user", "content": "audit"}]}).to_string(),
            ))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(good_calls.load(Ordering::Relaxed), 1);

        // Verify Prometheus metrics
        let m_req = Request::builder().uri("/metrics").body(Body::empty()).unwrap();
        let m_resp = app.oneshot(m_req).await.unwrap();
        assert_eq!(m_resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(m_resp.into_body(), 1024 * 64).await.unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("spark_plug_requests_total{outcome=\"ok\"} 1"));
        assert!(text.contains("spark_plug_tokens_total{kind=\"prompt\"} 12"));
    }

    #[test]
    fn test_startup_parser_validation_and_gen_config_override() {
        let mut cfg = Config::default();
        assert!(validate_startup_parsers(&cfg).is_ok());

        cfg.tool_call_parser = Some("hermes".into());
        cfg.reasoning_parser = Some("deepseek_r1".into());
        assert!(validate_startup_parsers(&cfg).is_ok());

        cfg.tool_call_parser = Some("unknown_parser_xyz".into());
        assert!(validate_startup_parsers(&cfg).is_err());

        cfg.tool_call_parser = None;
        cfg.reasoning_parser = Some("unknown_reasoning_xyz".into());
        assert!(validate_startup_parsers(&cfg).is_err());

        let gc = GenerationConfig::load(
            Path::new("/__spark_plug_no_model_dir__"),
            "auto",
            Some(r#"{"temperature":0.3,"top_p":0.85}"#),
        )
        .unwrap();
        let defs = gc.resolve_sampling_defaults();
        assert!((defs.temperature - 0.3).abs() < 1e-6);
        assert!((defs.top_p - 0.85).abs() < 1e-6);
    }

    #[test]
    fn test_cli_help_contains_wave2_env_and_precedence() {
        let mut cmd = Config::command();
        let help_text = cmd.render_help().to_string();
        assert!(help_text.contains("SPARK_PLUG_MODEL_NAME"));
        assert!(help_text.contains("SPARK_PLUG_MAX_CONCURRENCY"));
        assert!(help_text.contains("SPARK_PLUG_TTFT_SLO_MS"));

        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("test_main_cfg_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_yaml = dir.join("cfg.yaml");
        std::fs::write(
            &cfg_yaml,
            "model_name: yaml-model\nmax_concurrency: 12\nengine_isolation: subprocess\n",
        )
        .unwrap();

        let parsed = parse_server_config_from_args([
            "spark-plug",
            "--config",
            cfg_yaml.to_str().unwrap(),
            "--model-name",
            "cli-model",
        ])
        .unwrap();
        assert_eq!(parsed.model_name, "cli-model");
        assert_eq!(parsed.max_concurrency, 12);
        assert_eq!(parsed.engine_isolation, "subprocess");

        let bad_iso = parse_server_config_from_args([
            "spark-plug",
            "--engine-isolation",
            "invalid_mode",
        ]);
        assert!(bad_iso.is_err());

        let log_json = dir.join("log.json");
        std::fs::write(&log_json, r#"{"level":"debug","format":"json"}"#).unwrap();
        let lcfg = parse_log_config_file(&log_json).unwrap();
        assert_eq!(lcfg.level.as_deref(), Some("debug"));
        assert_eq!(lcfg.format.as_deref(), Some("json"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_tls_h2_and_http1_alpn_and_connect_info() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("test_main_tls_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let ca_cert = dir.join("ca.crt");
        let ca_key = dir.join("ca.key");
        let srv_csr = dir.join("srv.csr");
        let srv_ext = dir.join("srv.ext");
        let cert_path = dir.join("srv.crt");
        let key_path = dir.join("srv.key");

        let ok_ca = std::process::Command::new("openssl")
            .args([
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                ca_key.to_str().unwrap(),
                "-out",
                ca_cert.to_str().unwrap(),
                "-days",
                "2",
                "-subj",
                "/CN=SparkPlug Test CA",
                "-addext",
                "basicConstraints=critical,CA:TRUE",
                "-addext",
                "keyUsage=critical,keyCertSign,cRLSign",
            ])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        let ok_csr = ok_ca
            && std::process::Command::new("openssl")
                .args([
                    "req",
                    "-newkey",
                    "rsa:2048",
                    "-nodes",
                    "-keyout",
                    key_path.to_str().unwrap(),
                    "-out",
                    srv_csr.to_str().unwrap(),
                    "-subj",
                    "/CN=127.0.0.1",
                ])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        std::fs::write(
            &srv_ext,
            "basicConstraints=critical,CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=IP:127.0.0.1,DNS:localhost\n",
        )
        .unwrap();
        let ok_sign = ok_csr
            && std::process::Command::new("openssl")
                .args([
                    "x509",
                    "-req",
                    "-in",
                    srv_csr.to_str().unwrap(),
                    "-CA",
                    ca_cert.to_str().unwrap(),
                    "-CAkey",
                    ca_key.to_str().unwrap(),
                    "-CAcreateserial",
                    "-out",
                    cert_path.to_str().unwrap(),
                    "-days",
                    "2",
                    "-extfile",
                    srv_ext.to_str().unwrap(),
                ])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        if !ok_sign {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }

        let mut cfg = Config::default();
        cfg.ssl_certfile = Some(cert_path.to_string_lossy().to_string());
        cfg.ssl_keyfile = Some(key_path.to_string_lossy().to_string());
        cfg.rate_limit_rpm = Some(10);
        let tls_paths = TlsPaths::from_config(&cfg).unwrap().unwrap();
        let reloadable = ReloadableTlsConfig::load(tls_paths).unwrap();
        let runtime = Arc::new(ServerRuntime::from_config(&cfg));
        let metrics = Arc::new(Metrics::from_config(&cfg));
        let state = Arc::new(AppState {
            cfg: cfg.clone(),
            client: reqwest::Client::new(),
            pool: Arc::new(BackendPool::new(vec![], 1, 30)),
            queue: PriorityQueue::new(4, 16, 5000),
            metrics: metrics.clone(),
            kv_locality: Arc::new(KvLocalityIndex::new(64)),
            inkling_engine: None,
            chat_template: Arc::new(ChatTemplateEngine::inkling_fallback()),
            default_sampling: DefaultSamplingParams::default(),
            created_at: 1_700_000_000,
            elastic_dp_size: Arc::new(AtomicUsize::new(1)),
        });
        let app = build_router_with_runtime(state, runtime.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (tx_stop, rx_stop) = tokio::sync::oneshot::channel::<()>();
        let srv_handle = tokio::spawn(async move {
            let mut conn_handles = tokio::task::JoinSet::new();
            tokio::pin!(rx_stop);
            loop {
                tokio::select! {
                    _ = &mut rx_stop => break,
                    accept_res = listener.accept() => {
                        let Ok((tcp_stream, peer_addr)) = accept_res else { continue };
                        let acceptor = reloadable.acceptor();
                        let svc = app.clone().map_request(move |mut req: axum::http::Request<Incoming>| {
                            req.extensions_mut().insert(axum::extract::ConnectInfo(peer_addr));
                            req
                        });
                        conn_handles.spawn(async move {
                            if let Ok(tls_stream) = acceptor.accept(tcp_stream).await {
                                let io = TokioIo::new(tls_stream);
                                let hyper_svc = TowerToHyperService::new(svc);
                                let _ = AutoConnBuilder::new(TokioExecutor::new())
                                    .serve_connection_with_upgrades(io, hyper_svc)
                                    .await;
                            }
                        });
                    }
                }
            }
            conn_handles.abort_all();
        });

        let cert_bytes = std::fs::read(&ca_cert).unwrap();
        let reqwest_cert = reqwest::Certificate::from_pem(&cert_bytes).unwrap();
        let client_h1 = reqwest::Client::builder()
            .add_root_certificate(reqwest_cert)
            .use_rustls_tls()
            .http1_only()
            .build()
            .unwrap();
        let r_h1 = client_h1
            .get(format!("https://{}/v1/models", addr))
            .send()
            .await
            .unwrap();
        assert_eq!(r_h1.status(), StatusCode::OK);
        assert_eq!(r_h1.version(), reqwest::Version::HTTP_11);

        // Verify true `h2` ALPN negotiation + HTTP/2 server SETTINGS frame over TLS
        {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut roots = rustls::RootCertStore::empty();
            use rustls_pki_types::pem::PemObject;
            let parsed_ca: Vec<_> = rustls_pki_types::CertificateDer::pem_slice_iter(&cert_bytes)
                .filter_map(Result::ok)
                .collect();
            let (added, _) = roots.add_parsable_certificates(parsed_ca);
            assert!(added > 0);
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let mut client_cfg = rustls::ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_root_certificates(roots)
                .with_no_client_auth();
            client_cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
            let connector = tokio_rustls::TlsConnector::from(Arc::new(client_cfg));
            let tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
            let server_name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
            let mut tls_stream = connector.connect(server_name, tcp).await.unwrap();
            assert_eq!(
                tls_stream.get_ref().1.alpn_protocol(),
                Some(b"h2".as_slice()),
                "server must negotiate h2 ALPN when client offers h2"
            );
            // HTTP/2 connection preface + empty client SETTINGS frame
            tls_stream
                .write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\x00\x00\x00\x04\x00\x00\x00\x00\x00")
                .await
                .unwrap();
            tls_stream.flush().await.unwrap();
            let mut frame_hdr = [0u8; 9];
            tokio::time::timeout(Duration::from_secs(2), tls_stream.read_exact(&mut frame_hdr))
                .await
                .unwrap()
                .unwrap();
            // Frame type 0x04 == HTTP/2 SETTINGS
            assert_eq!(frame_hdr[3], 0x04);
        }

        let _ = tx_stop.send(());
        let _ = srv_handle.await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn test_sighup_handler_survives_signal() {
        let cancel = CancellationToken::new();
        let handle = spawn_sighup_handler(None, cancel.clone())
            .expect("SIGHUP handler should register on unix");
        // Yield briefly so signal registration is active, then send SIGHUP to self.
        tokio::task::yield_now().await;
        let status = std::process::Command::new("kill")
            .arg("-HUP")
            .arg(std::process::id().to_string())
            .status()
            .expect("kill -HUP");
        assert!(status.success());
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !handle.is_finished(),
            "SIGHUP handler task should stay running until cancelled"
        );
        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("SIGHUP handler should stop on cancel")
            .unwrap();
    }

    #[test]
    fn test_build_worker_subprocess_args_strips_and_overrides_config_tls_auth_cors_ratelimit() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("test_worker_subproc_cfg_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_yaml = dir.join("gateway.yaml");
        std::fs::write(
            &cfg_yaml,
            r#"
model_name: yaml-sec-model
inkling_model: /tmp/yaml-inkling-model
listen: 0.0.0.0:9999
backends:
  - http://10.0.0.1:8000
  - http://10.0.0.2:8000
ssl_certfile: /nonexistent/srv.crt
ssl_keyfile: /nonexistent/srv.key
ssl_ca_certs: /nonexistent/ca.crt
enable_ssl_refresh: true
ssl_refresh_interval_secs: 7
api_key:
  - top-secret-key-1
  - top-secret-key-2
allowed_origins:
  - https://ui.example.com
allow_credentials: true
rate_limit_rpm: 120
rate_limit_tpm: 50000
"#,
        )
        .unwrap();

        let raw_args: Vec<String> = vec![
            "--config",
            cfg_yaml.to_str().unwrap(),
            "--engine-isolation",
            "subprocess",
            "--inkling-model",
            "/tmp/m",
            "--listen=0.0.0.0:8443",
            "--backends",
            "http://127.0.0.1:9001",
            "--ssl-certfile=/tmp/a.crt",
            "--ssl-keyfile",
            "/tmp/a.key",
            "--ssl-ca-certs",
            "/tmp/ca.crt",
            "--ssl-refresh-interval-secs=10",
            "--enable-ssl-refresh",
            "true",
            "--api-key=cli-secret",
            "--allowed-origins",
            "https://foo.example.com",
            "--allowed-methods=GET,POST",
            "--allowed-headers",
            "Authorization",
            "--allow-credentials",
            "true",
            "--rate-limit-rpm=50",
            "--rate-limit-tpm",
            "1000",
            "--allow-insecure-http",
        ]
        .into_iter()
        .map(ToString::to_string)
        .collect();

        let worker_listen = "127.0.0.1:43210";
        let worker_args = build_worker_subprocess_args_from(&raw_args, worker_listen);
        assert!(
            !worker_args.iter().any(|a| a == "--allow-insecure-http"),
            "worker args must strip --allow-insecure-http: {:?}",
            worker_args
        );
        assert!(
            !worker_args.iter().any(|a| a == "cli-secret" || a == "true"),
            "worker args must strip bool/secret tokens from gateway args: {:?}",
            worker_args
        );

        let mut parse_argv = vec!["spark-plug".to_string()];
        parse_argv.extend(worker_args);
        let parsed = parse_server_config_from_args(&parse_argv)
            .expect("worker subprocess args must parse cleanly with --config");

        assert_eq!(parsed.listen, worker_listen);
        assert_eq!(parsed.engine_isolation, "in_process");
        assert_eq!(parsed.tls_enabled(), Ok(false));
        assert!(parsed.effective_api_keys().is_empty());
        assert!(!parsed.enable_ssl_refresh);
        assert!(!parsed.allow_credentials);
        assert!(parsed.rate_limit_rpm.is_none());
        assert!(parsed.rate_limit_tpm.is_none());
        assert!(parsed.backends.is_empty());
        assert_eq!(parsed.model_name, "yaml-sec-model");
        assert_eq!(parsed.inkling_model.as_deref(), Some("/tmp/m"));

        // Also verify inkling_model inherited from --config when not passed on CLI
        let raw_cfg_only: Vec<String> = vec![
            "--config".to_string(),
            cfg_yaml.to_str().unwrap().to_string(),
            "--engine-isolation=subprocess".to_string(),
        ];
        let mut parse_cfg_only = vec!["spark-plug".to_string()];
        parse_cfg_only.extend(build_worker_subprocess_args_from(&raw_cfg_only, worker_listen));
        let parsed_cfg_only = parse_server_config_from_args(&parse_cfg_only).unwrap();
        assert_eq!(
            parsed_cfg_only.inkling_model.as_deref(),
            Some("/tmp/yaml-inkling-model")
        );
        assert_eq!(parsed_cfg_only.model_name, "yaml-sec-model");
        assert_eq!(parsed_cfg_only.tls_enabled(), Ok(false));
        assert!(parsed_cfg_only.effective_api_keys().is_empty());
        assert!(parsed_cfg_only.rate_limit_rpm.is_none());
        assert!(parsed_cfg_only.rate_limit_tpm.is_none());
        assert!(parsed_cfg_only.backends.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
