use crate::api::{
    admin, chat, completions, models, tokenize,
    attach_request_headers, extract_request_ids,
};
use crate::backend::{BackendInFlightGuard, BackendPool};
use crate::chat_template::ChatTemplateEngine;
use crate::config::Config;
use crate::error::ApiError;
use crate::inkling_engine::config::{DefaultSamplingParams, LoRAConfig, TextConfig};
use crate::inkling_engine::distributed::{
    CollectiveRpcDispatcher, ElasticEpCoordinator, WorkerExecutionPool,
};
use crate::inkling_engine::lora::{LoRAManager, SharedLoRAManager};
use crate::inkling_engine::runner::InklingNativeEngine;
use crate::kv_locality::KvLocalityIndex;
use crate::metrics::{Metrics, MetricsInFlightGuard};
use crate::queue::{PriorityQueue, SlotGuard};
use crate::security::{
    build_cors_layer, extract_tenant_key_with_user, BearerAuth, MediaUrlValidator, RateLimiter,
};
use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Extension};
use axum::http::{HeaderValue, Method, Request, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use futures_util::Stream;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use tokio_util::sync::CancellationToken;
use tower_http::catch_panic::CatchPanicLayer;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

pub const CSP_POLICY: &str = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'";

pub struct AppState {
    pub cfg: Config,
    pub client: reqwest::Client,
    pub pool: Arc<BackendPool>,
    pub queue: Arc<PriorityQueue>,
    pub metrics: Arc<Metrics>,
    pub kv_locality: Arc<KvLocalityIndex>,
    pub inkling_engine: Option<Arc<InklingNativeEngine>>,
    pub chat_template: Arc<ChatTemplateEngine>,
    pub default_sampling: DefaultSamplingParams,
    pub created_at: i64,
    pub elastic_dp_size: Arc<AtomicUsize>,
}

/// Wave 2 runtime controls attached to the router via `Extension<Arc<ServerRuntime>>`
/// so `AppState`'s 14 fields remain 100% backward-compatible with Wave 1 tests.
pub struct ServerRuntime {
    pub draining: Arc<AtomicBool>,
    pub sleeping: Arc<AtomicBool>,
    pub sleep_level: Arc<AtomicU8>,
    pub enable_sleep_mode: bool,
    pub allow_runtime_lora_updating: bool,
    pub engine_healthy: Arc<AtomicBool>,
    pub profiler_active: Arc<AtomicBool>,
    pub bearer_auth: Arc<BearerAuth>,
    pub rate_limiter: Arc<RateLimiter>,
    pub media_validator: Arc<MediaUrlValidator>,
    pub cancel_token: CancellationToken,
    pub active_retries: Arc<AtomicUsize>,
    pub max_body_size: usize,
    pub mm_limits: crate::inkling_engine::vision::MmLimitConfig,
    pub lora_manager: SharedLoRAManager,
    pub collective_rpc: Arc<CollectiveRpcDispatcher>,
    pub elastic_coordinator: Arc<ElasticEpCoordinator>,
}

impl ServerRuntime {
    pub fn from_config(cfg: &Config) -> Self {
        Self::from_config_with_cancel(cfg, CancellationToken::new())
    }

    pub fn from_config_with_cancel(cfg: &Config, cancel_token: CancellationToken) -> Self {
        let base_model = cfg.effective_model_name().to_string();
        let lora_cfg = cfg.to_lora_config().unwrap_or_default();
        let lora_manager = LoRAManager::new_shared(lora_cfg, TextConfig::default(), base_model.clone())
            .unwrap_or_else(|_| {
                LoRAManager::new_shared(LoRAConfig::default(), TextConfig::default(), base_model)
                    .expect("default LoRAManager must initialize")
            });
        let topology = cfg.to_parallelism_topology().unwrap_or_default();
        let worker_pool = Arc::new(
            WorkerExecutionPool::spawn(1).expect("default WorkerExecutionPool(1) must spawn"),
        );
        let elastic_coordinator = Arc::new(
            ElasticEpCoordinator::new(cfg.data_parallel_size.max(1), 1, 1024)
                .unwrap_or_else(|_| ElasticEpCoordinator::new(1, 1, 1024).unwrap()),
        );
        let collective_rpc = Arc::new(
            CollectiveRpcDispatcher::new(topology, worker_pool, None).unwrap_or_else(|_| {
                CollectiveRpcDispatcher::new(
                    Default::default(),
                    Arc::new(WorkerExecutionPool::spawn(1).unwrap()),
                    None,
                )
                .unwrap()
            }),
        );
        Self {
            draining: Arc::new(AtomicBool::new(false)),
            sleeping: Arc::new(AtomicBool::new(false)),
            sleep_level: Arc::new(AtomicU8::new(0)),
            enable_sleep_mode: cfg.enable_sleep_mode,
            allow_runtime_lora_updating: cfg.allow_runtime_lora_updating,
            engine_healthy: Arc::new(AtomicBool::new(true)),
            profiler_active: Arc::new(AtomicBool::new(false)),
            bearer_auth: Arc::new(BearerAuth::from_config(cfg)),
            rate_limiter: Arc::new(RateLimiter::from_config(cfg)),
            media_validator: Arc::new(MediaUrlValidator::from_config(cfg)),
            cancel_token,
            active_retries: Arc::new(AtomicUsize::new(0)),
            max_body_size: cfg.max_body_size,
            mm_limits: crate::inkling_engine::vision::MmLimitConfig::parse(
                &cfg.limit_mm_per_prompt,
            )
            .unwrap_or_default(),
            lora_manager,
            collective_rpc,
            elastic_coordinator,
        }
    }

    pub fn attach_inkling_engine(&mut self, eng: &InklingNativeEngine) {
        if let Some(lm) = eng.lora_manager() {
            self.lora_manager = lm.clone();
        }
        if let Some(rpc) = eng.collective_rpc_dispatcher() {
            self.collective_rpc = rpc.clone();
        }
        if let Some(ec) = eng.elastic_coordinator() {
            self.elastic_coordinator = ec.clone();
        }
        self.sleeping.store(eng.is_sleeping(), Ordering::Release);
        self.sleep_level.store(
            eng.sleep_level().map_or(0, |l| l.as_u8()),
            Ordering::Release,
        );
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedTenant(pub String);

/// RAII guard wrapping `metrics.requests_in_flight`, optional `SlotGuard`,
/// optional `BackendInFlightGuard`, and optional engine disconnect `cancel` flag (#55, #260).
pub struct InFlightGuard {
    _metrics: MetricsInFlightGuard,
    _slot: Option<SlotGuard>,
    _backend: Option<BackendInFlightGuard>,
    cancel: Option<Arc<AtomicBool>>,
    completed: Arc<AtomicBool>,
}

impl InFlightGuard {
    pub fn new(
        metrics: &Arc<Metrics>,
        slot: Option<SlotGuard>,
        backend: Option<BackendInFlightGuard>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self {
            _metrics: metrics.track_in_flight(),
            _slot: slot,
            _backend: backend,
            cancel,
            completed: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn set_backend(&mut self, backend: BackendInFlightGuard) {
        self._backend = Some(backend);
    }

    pub fn completed_flag(&self) -> Arc<AtomicBool> {
        self.completed.clone()
    }

    pub fn mark_completed(&self) {
        self.completed.store(true, Ordering::Release);
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.completed.load(Ordering::Acquire) {
            if let Some(ref cancel) = self.cancel {
                cancel.store(true, Ordering::Release);
            }
        }
    }
}

/// Stream wrapper ensuring `InFlightGuard` is held for the exact lifetime of the HTTP body
/// and dropped unconditionally on client disconnect or EOF (#55, #260).
pub struct GuardedStream {
    inner: Pin<Box<dyn Stream<Item = Result<Bytes, std::io::Error>> + Send>>,
    guard: Option<InFlightGuard>,
}

impl GuardedStream {
    pub fn new<S>(stream: S, guard: InFlightGuard) -> Self
    where
        S: Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
    {
        Self {
            inner: Box::pin(stream),
            guard: Some(guard),
        }
    }
}

impl Stream for GuardedStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = self.inner.as_mut().poll_next(cx);
        if matches!(poll, Poll::Ready(None)) {
            self.guard = None;
        }
        poll
    }
}

async fn request_id_middleware(mut req: Request<Body>, next: Next) -> Response {
    let ids = extract_request_ids(req.headers());
    req.extensions_mut().insert(ids.clone());
    let mut resp = next.run(req).await;
    attach_request_headers(resp.headers_mut(), &ids);
    resp
}

async fn security_headers_middleware(req: Request<Body>, next: Next) -> Response {
    let mut resp = next.run(req).await;
    let headers = resp.headers_mut();
    headers.insert(
        axum::http::header::HeaderName::from_static("content-security-policy"),
        HeaderValue::from_static(CSP_POLICY),
    );
    headers.insert(
        axum::http::header::HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        axum::http::header::HeaderName::from_static("x-frame-options"),
        HeaderValue::from_static("DENY"),
    );
    headers.insert(
        axum::http::header::HeaderName::from_static("referrer-policy"),
        HeaderValue::from_static("no-referrer"),
    );
    resp
}

async fn bearer_auth_middleware(
    axum::extract::State(runtime): axum::extract::State<Arc<ServerRuntime>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let ids = req
        .extensions()
        .get::<crate::api::RequestIds>()
        .cloned()
        .unwrap_or_else(|| extract_request_ids(req.headers()));
    if let Err(err) = runtime
        .bearer_auth
        .authorize_request(req.method(), req.uri().path(), req.headers())
    {
        return err.with_request_id(&ids.request_id).into_response();
    }
    next.run(req).await
}

fn is_drain_rejected_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions"
            | "/v1/completions"
            | "/tokenize"
            | "/detokenize"
    )
}

#[derive(Clone)]
struct DrainAndTenantState {
    runtime: Arc<ServerRuntime>,
    queue: Arc<PriorityQueue>,
}

async fn rate_limit_and_drain_middleware(
    axum::extract::State(mw_state): axum::extract::State<DrainAndTenantState>,
    mut req: Request<Body>,
    next: Next,
) -> Response {
    let runtime = &mw_state.runtime;
    let queue = &mw_state.queue;
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let ids = req
        .extensions()
        .get::<crate::api::RequestIds>()
        .cloned()
        .unwrap_or_else(|| extract_request_ids(req.headers()));

    if method != Method::OPTIONS {
        if runtime.draining.load(Ordering::Acquire) && is_drain_rejected_path(&path) {
            return ApiError::service_unavailable("Server is draining; not accepting new requests")
                .with_request_id(&ids.request_id)
                .into_response();
        }
        if runtime.sleeping.load(Ordering::Acquire) && is_drain_rejected_path(&path) {
            return ApiError::service_unavailable(
                "Engine is sleeping; call POST /wake_up before inference",
            )
            .with_request_id(&ids.request_id)
            .into_response();
        }
        let rate_limit_enabled = runtime.rate_limiter.is_enabled();
        let fair_share_active = queue.policy() == crate::queue::SchedulerPolicy::FairShare;
        if (rate_limit_enabled || fair_share_active)
            && !matches!(path.as_str(), "/health" | "/ready" | "/ping" | "/metrics")
        {
            let peer_ip = req
                .extensions()
                .get::<ConnectInfo<SocketAddr>>()
                .map(|c| c.0.ip());
            let is_json_post = method == Method::POST
                && req
                    .headers()
                    .get(axum::http::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .map(|ct| {
                        let media = ct.split(';').next().unwrap_or("").trim();
                        media.eq_ignore_ascii_case("application/json")
                    })
                    .unwrap_or(false);
            let body_user = if is_json_post {
                let (parts, body) = req.into_parts();
                let bytes = match axum::body::to_bytes(body, runtime.max_body_size).await {
                    Ok(b) => b,
                    Err(err) => {
                        let msg = err.to_string();
                        let api_err = if msg.to_ascii_lowercase().contains("length limit") {
                            ApiError::payload_too_large(msg)
                        } else {
                            ApiError::bad_request(msg).with_code("invalid_request")
                        };
                        return api_err.with_request_id(&ids.request_id).into_response();
                    }
                };
                let parsed_user = serde_json::from_slice::<serde_json::Value>(&bytes)
                    .ok()
                    .and_then(|v| {
                        v.get("user")
                            .and_then(|u| u.as_str())
                            .map(ToString::to_string)
                    });
                req = Request::from_parts(parts, Body::from(bytes));
                parsed_user
            } else {
                None
            };
            let tenant = extract_tenant_key_with_user(
                req.headers(),
                body_user.as_deref(),
                peer_ip,
            );
            if rate_limit_enabled {
                if let Err(rej) = runtime.rate_limiter.check_and_consume(&tenant, 0) {
                    return rej.into_api_error_response(&ids.request_id);
                }
            }
            req.extensions_mut().insert(ResolvedTenant(tenant));
        }
    }
    next.run(req).await
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let mut runtime = ServerRuntime::from_config(&state.cfg);
    if let Some(ref eng) = state.inkling_engine {
        runtime.attach_inkling_engine(eng);
    }
    build_router_with_runtime(state, Arc::new(runtime))
}

pub fn build_router_with_runtime(state: Arc<AppState>, runtime: Arc<ServerRuntime>) -> Router {
    if !state.queue.is_policy_explicit() {
        if let Ok(policy) = state.cfg.scheduling_policy.parse::<crate::queue::SchedulerPolicy>() {
            state.queue.set_policy(policy);
        }
    }

    let cors_layer = build_cors_layer(&state.cfg).unwrap_or_else(|_| CorsLayer::permissive());
    let metrics_for_panic = state.metrics.clone();
    let body_limit = state.cfg.max_body_size;
    let enable_access_log = state.cfg.should_log_access();

    let mw_state = DrainAndTenantState {
        runtime: runtime.clone(),
        queue: state.queue.clone(),
    };
    let base_router = Router::new()
        .route("/", get(dashboard_handler))
        .route("/dashboard", get(dashboard_handler))
        .route("/dashboard.js", get(dashboard_js_handler))
        .route("/dashboard.css", get(dashboard_css_handler))
        .route("/health", get(admin::health))
        .route("/ready", get(admin::ready))
        .route("/ping", get(admin::ping).post(admin::ping))
        .route("/version", get(admin::version))
        .route("/load", get(admin::load))
        .route("/scale_elastic_ep", post(admin::scale_elastic_ep))
        .route("/sleep", post(admin::sleep))
        .route("/wake_up", post(admin::wake_up))
        .route("/is_sleeping", get(admin::is_sleeping))
        .route("/collective_rpc", post(admin::collective_rpc))
        .route("/v1/load_lora_adapter", post(admin::load_lora_adapter))
        .route("/v1/unload_lora_adapter", post(admin::unload_lora_adapter))
        .route("/start_profile", post(admin::start_profile))
        .route("/stop_profile", post(admin::stop_profile))
        .route("/metrics", get(admin::metrics_handler))
        .route("/v1/status", get(admin::status_handler))
        .route("/v1/cache/stats", get(admin::cache_stats_handler))
        .route("/reset_prefix_cache", post(admin::reset_prefix_cache))
        .route("/v1/kv_events", get(admin::kv_events))
        .route("/v1/models", get(models::list_models))
        .route("/v1/models/*model", get(models::get_model))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/tokenize", post(tokenize::tokenize))
        .route("/detokenize", post(tokenize::detokenize))
        .with_state(state)
        .layer(DefaultBodyLimit::max(body_limit))
        .layer(axum::middleware::from_fn_with_state(
            mw_state,
            rate_limit_and_drain_middleware,
        ))
        .layer(axum::middleware::from_fn_with_state(
            runtime.clone(),
            bearer_auth_middleware,
        ));

    let logged_router = if enable_access_log {
        base_router.layer(
            TraceLayer::new_for_http()
                .make_span_with(|req: &Request<Body>| {
                    tracing::info_span!(
                        "http_access",
                        method = %req.method(),
                        path = %req.uri().path()
                    )
                })
                .on_request(|req: &Request<Body>, _span: &tracing::Span| {
                    tracing::info!(
                        target: "spark_plug::http_access",
                        method = %req.method(),
                        path = %req.uri().path(),
                        "http_access"
                    );
                })
                .on_response(
                    |resp: &Response, latency: std::time::Duration, _span: &tracing::Span| {
                        tracing::info!(
                            target: "spark_plug::http_access",
                            status = resp.status().as_u16(),
                            latency_ms = latency.as_millis() as u64,
                            "http_access response"
                        );
                    },
                ),
        )
    } else {
        base_router
    };

    logged_router
        .layer(CatchPanicLayer::custom(
            move |_err: Box<dyn std::any::Any + Send + 'static>| {
                metrics_for_panic
                    .requests_err
                    .fetch_add(1, Ordering::Relaxed);
                tracing::error!("Recovered from handler panic");
                ApiError::internal("Internal server error: handler panicked").into_response()
            },
        ))
        .layer(cors_layer)
        .layer(axum::middleware::from_fn(security_headers_middleware))
        .layer(Extension(runtime))
        .layer(axum::middleware::from_fn(request_id_middleware))
}

async fn dashboard_handler() -> impl IntoResponse {
    const HTML: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>spark-plug — Live Inference & Prometheus Dashboard</title>
<link rel="stylesheet" href="/dashboard.css">
</head><body>
<h1>spark-plug — Live Inference &amp; Prometheus Dashboard</h1>
<div class="sub">
  Endpoint: <code>/v1</code> ·
  <a href="/metrics" target="_blank" rel="noopener noreferrer">/metrics (Prometheus)</a> ·
  <a href="/v1/status" target="_blank" rel="noopener noreferrer">/v1/status</a>
</div>
<div class="grid">
  <div class="card"><div class="k">Model</div><div class="v model-val" id="model">—</div><div class="sub" id="health">—</div></div>
  <div class="card"><div class="k">TTFT p50 / p95 / p99</div><div class="v" id="ttft">—</div><div class="sub" id="slo">—</div></div>
  <div class="card"><div class="k">In-Flight / Queue</div><div class="v" id="inflight">—</div><div class="sub" id="reqs">—</div></div>
  <div class="card"><div class="k">Tokens (Prompt / Comp)</div><div class="v toks-val" id="toks">—</div><div class="sub" id="kv">—</div></div>
</div>
<div class="row2">
  <div class="card"><div class="k card-title">Prometheus TTFT Histogram (spark_plug_ttft_ms_bucket)</div><div id="hist"></div></div>
  <div class="card"><div class="k card-title">Backend Pool &amp; Circuit Breakers</div><div id="backends"></div></div>
</div>
<script src="/dashboard.js"></script>
</body></html>"#;
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")],
        HTML,
    )
}

async fn dashboard_css_handler() -> impl IntoResponse {
    const CSS: &str = r#":root { color-scheme: dark; --bg:#0b0f14; --card:#131a22; --border:#223040; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; --muted:#8b9bb0; }
body { margin:0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background:var(--bg); color:#e6edf3; padding:20px; }
h1 { margin:0 0 4px; font-size:20px; color:var(--accent); }
.sub { color:var(--muted); font-size:12px; margin-bottom:16px; }
.grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:12px; margin-bottom:16px; }
.card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
.k { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
.card-title { margin-bottom:8px; }
.v { font-size:24px; font-weight:700; margin-top:6px; }
.model-val { font-size:15px; }
.toks-val { font-size:18px; }
.ok { color:var(--ok); } .warn { color:var(--warn); } .err { color:var(--err); }
.bar-row { display:flex; align-items:center; gap:8px; margin:5px 0; font-size:12px; }
.bar-lbl { width:76px; color:var(--muted); text-align:right; }
.bar-bg { flex:1; height:14px; background:#0d131a; border-radius:4px; overflow:hidden; border:1px solid var(--border); }
.bar-fill { height:100%; background:linear-gradient(90deg,#0284c7,#38bdf8); transition:width .25s; }
.bar-cnt { width:68px; text-align:right; }
.backend-row { margin:6px 0; font-size:12px; }
.trace-preview { color:var(--muted); max-width:340px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
table { width:100%; border-collapse:collapse; font-size:12px; }
th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--border); }
th { color:var(--muted); font-weight:600; }
a { color:var(--accent); text-decoration:none; }
.row2 { display:grid; grid-template-columns: 1fr 1fr; gap:12px; margin-bottom:16px; }
@media (max-width: 900px) { .row2 { grid-template-columns: 1fr; } }
"#;
    (
        StatusCode::OK,
        [(axum::http::header::CONTENT_TYPE, "text/css; charset=utf-8")],
        CSS,
    )
}

async fn dashboard_js_handler() -> impl IntoResponse {
    const JS: &str = r#"function textEl(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  el.textContent = text;
  return el;
}

async function refresh() {
  try {
    const [st, cs, met] = await Promise.all([
      fetch('/v1/status').then(r => r.json()),
      fetch('/v1/cache/stats').then(r => r.json()),
      fetch('/metrics').then(r => r.text()),
    ]);

    document.getElementById('model').textContent =
      String(st.model || '') + (st.lora_adapter ? ' (' + String(st.lora_adapter) + ')' : '');

    const healthy = (st.backends || []).filter(b => b.healthy).length;
    const healthEl = document.getElementById('health');
    if (healthy > 0) {
      healthEl.replaceChildren(
        textEl('span', 'ok', '\u25cf HEALTHY'),
        document.createTextNode(' (' + healthy + ' backend)')
      );
    } else {
      healthEl.replaceChildren(textEl('span', 'err', '\u25cf DOWN'));
    }

    const p50 = st.ttft_p50_ms || 0, p95 = st.ttft_p95_ms || 0, p99 = st.ttft_p99_ms || 0;
    const cls = p50 <= (st.ttft_slo_ms || 50) ? 'ok' : (p50 <= 100 ? 'warn' : 'err');
    document.getElementById('ttft').replaceChildren(
      textEl('span', cls, String(p50)),
      document.createTextNode(' / ' + p95 + ' / ' + p99 + ' ms')
    );

    const hitPct = ((st.ttft_slo_hit_rate || 0) * 100).toFixed(1);
    document.getElementById('slo').textContent =
      `SLO <=${st.ttft_slo_ms}ms: ${hitPct}% (${st.ttft_slo_met} met / ${st.ttft_slo_missed} missed)`;
    document.getElementById('inflight').textContent = `${st.in_flight} / ${st.queue_depth}`;

    const getM = (k) => {
      const m = met.match(new RegExp('^' + k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\s+([0-9.]+)', 'm'));
      return m ? Number(m[1]) : 0;
    };
    const okR = getM('spark_plug_requests_total{outcome="ok"}');
    const errR = getM('spark_plug_requests_total{outcome="error"}');
    document.getElementById('reqs').textContent =
      `OK: ${okR} · Err: ${errR} · MaxConc: ${st.max_concurrency}`;

    const pt = getM('spark_plug_tokens_total{kind="prompt"}');
    const ct = getM('spark_plug_tokens_total{kind="completion"}');
    document.getElementById('toks').textContent = `${pt.toLocaleString()} / ${ct.toLocaleString()}`;
    document.getElementById('kv').textContent =
      `KV Locality: HBM=${cs.hbm_hits} RAM=${cs.ram_hits} NVMe=${cs.nvme_hits} Miss=${cs.misses}`;

    const buckets = ['10', '25', '50', '100', '250', '500', '1000', '+Inf'];
    const total = Math.max(getM('spark_plug_ttft_ms_count'), 1);
    let prev = 0;
    const histRows = buckets.map(b => {
      const cum = getM(`spark_plug_ttft_ms_bucket{le="${b}"}`);
      const cnt = Math.max(cum - prev, 0);
      prev = cum;
      const pct = (100 * cnt / total).toFixed(1);
      const row = textEl('div', 'bar-row', '');
      const lbl = textEl('div', 'bar-lbl', `<=${b}ms`);
      const bg = textEl('div', 'bar-bg', '');
      const fill = textEl('div', 'bar-fill', '');
      fill.style.width = `${pct}%`;
      bg.appendChild(fill);
      const cntEl = textEl('div', 'bar-cnt', `${cnt} (${pct}%)`);
      row.append(lbl, bg, cntEl);
      return row;
    });
    document.getElementById('hist').replaceChildren(...histRows);

    const backendRows = (st.backends || []).map(b => {
      const div = textEl('div', 'backend-row', '');
      const bold = textEl('b', '', String(b.url || ''));
      const statusSpan = b.healthy ? textEl('span', 'ok', 'HEALTHY') : textEl('span', 'err', 'DOWN');
      const rest = document.createTextNode(
        ` · CB=${b.circuit_open ? 'OPEN' : 'CLOSED'} · in_flight=${b.in_flight} · reqs=${b.total_requests} · errs=${b.total_errors}`
      );
      div.append(bold, document.createTextNode(' · '), statusSpan, rest);
      return div;
    });
    document.getElementById('backends').replaceChildren(...backendRows);

  } catch (_e) {}
}

refresh();
setInterval(refresh, 1000);
"#;
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        JS,
    )
}

#[cfg(test)]
pub(crate) fn build_inkling_prompt(payload: &serde_json::Value) -> String {
    ChatTemplateEngine::inkling_fallback()
        .render_payload(payload)
        .map(|r| r.text)
        .unwrap_or_default()
}

#[cfg(test)]
pub(crate) fn parse_tool_calls(text: &str) -> (String, Vec<serde_json::Value>) {
    use crate::tool_parser::{ToolParseOptions, ToolParserRegistry};
    let parser = ToolParserRegistry::get("hermes").expect("hermes parser");
    let res = parser.extract_tool_calls(text, &ToolParseOptions::default());
    let calls = res
        .tool_calls
        .into_iter()
        .map(|tc| {
            serde_json::json!({
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments,
                }
            })
        })
        .collect();
    (res.content, calls)
}

#[cfg(test)]
mod tool_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_build_inkling_prompt_and_parse_tool_calls() {
        let payload = json!({
            "reasoning_effort": "medium",
            "tools": [{"type": "function", "function": {"name": "read", "description": "Read file", "parameters": {"type": "object"}}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Inspect main.c"}]}]
        });
        let p = build_inkling_prompt(&payload);
        assert!(p.contains("<|message_system|>tool_declare<|content_xml|>"));
        assert!(p.contains("Thinking effort level: 0.7"));
        let p_kw = build_inkling_prompt(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"reasoning_effort": 0.2}
        }));
        assert!(p_kw.contains("Thinking effort level: 0.2"));
        let p_ro = build_inkling_prompt(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning": {"effort": "low"}
        }));
        assert!(p_ro.contains("Thinking effort level: 0.2"));
        assert!(p.contains("\"name\":\"read\""));
        assert!(p.contains("Inspect main.c"));
        assert!(p.ends_with("<|end_message|>"));

        let out = "Let me check.\n<tool_call>{\"name\": \"read\", \"arguments\": {\"path\": \"main.c\"}}</tool_call>";
        let (clean, calls) = parse_tool_calls(out);
        assert_eq!(clean, "Let me check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "read");
        assert!(calls[0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .contains("main.c"));
    }
}

#[cfg(test)]
mod m1_3_tests {
    use super::*;
    use axum::body::to_bytes;
    use axum::routing::post as route_post;
    use futures_util::StreamExt;
    use serde_json::{json, Value};
    use std::sync::atomic::AtomicUsize;
    use tokio::net::TcpListener;
    use tower::ServiceExt;

    fn test_state_custom(
        backends: Vec<String>,
        model_name: &str,
        default_sampling: DefaultSamplingParams,
    ) -> Arc<AppState> {
        let cfg = Config {
            listen: "127.0.0.1:0".into(),
            backends: backends.clone(),
            model_name: model_name.into(),
            lora_adapter: Some("sec-v3-lora128".into()),
            max_concurrency: 8,
            max_queue_depth: 32,
            queue_timeout_ms: 2000,
            request_timeout_secs: 10,
            max_retries: 0,
            ..Config::default()
        };
        Arc::new(AppState {
            cfg,
            client: reqwest::Client::new(),
            pool: Arc::new(BackendPool::new(backends, 2, 10)),
            queue: PriorityQueue::new(8, 32, 2000),
            metrics: Arc::new(Metrics::default()),
            kv_locality: Arc::new(KvLocalityIndex::new(256)),
            inkling_engine: None,
            chat_template: Arc::new(ChatTemplateEngine::inkling_fallback()),
            default_sampling,
            created_at: 1_700_000_000,
            elastic_dp_size: Arc::new(AtomicUsize::new(1)),
        })
    }

    fn test_state(backends: Vec<String>) -> Arc<AppState> {
        test_state_custom(
            backends,
            "thinkingmachines/Inkling-2-Mini",
            DefaultSamplingParams::default(),
        )
    }

    async fn spawn_slow_sse_backend() -> String {
        let app = axum::Router::new().route(
            "/v1/chat/completions",
            route_post(|| async {
                let s = async_stream::stream! {
                    yield Ok::<Bytes, std::io::Error>(Bytes::from_static(
                        b"data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"}}]}\n\n",
                    ));
                    tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                    yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n"));
                };
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "text/event-stream")
                    .body(Body::from_stream(s))
                    .unwrap()
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{}", addr)
    }

    #[tokio::test]
    async fn test_proxy_sse_disconnect_decrements_in_flight_guards() {
        let backend_url = spawn_slow_sse_backend().await;
        let state = test_state(vec![backend_url]);
        let app = build_router(state.clone());

        let req = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"messages": [{"role": "user", "content": "hi"}], "stream": true})
                    .to_string(),
            ))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let mut data_stream = resp.into_body().into_data_stream();
        let first = data_stream.next().await.expect("first chunk").unwrap();
        assert!(String::from_utf8_lossy(&first).contains("chat.completion.chunk"));
        assert_eq!(state.metrics.requests_in_flight.load(Ordering::Relaxed), 1);
        let statuses = state.pool.statuses().await;
        assert_eq!(statuses[0].in_flight, 1);

        // Simulate abrupt client disconnect mid-stream
        drop(data_stream);
        tokio::task::yield_now().await;

        assert_eq!(state.metrics.requests_in_flight.load(Ordering::Relaxed), 0);
        let statuses_after = state.pool.statuses().await;
        assert_eq!(statuses_after[0].in_flight, 0);
    }

    #[tokio::test]
    async fn test_native_guarded_stream_drop_flips_cancel_and_decrements() {
        let state = test_state(vec![]);
        let cancel = Arc::new(AtomicBool::new(false));
        let (slot, _) = state.queue.acquire(crate::queue::Priority::Normal).await.unwrap();
        let guard = InFlightGuard::new(&state.metrics, Some(slot), None, Some(cancel.clone()));
        assert_eq!(state.metrics.requests_in_flight.load(Ordering::Relaxed), 1);

        let stream = GuardedStream::new(
            async_stream::stream! {
                yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: chunk1\n\n"));
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
            },
            guard,
        );
        let mut body_stream = Body::from_stream(stream).into_data_stream();
        let _ = body_stream.next().await;
        assert!(!cancel.load(Ordering::Acquire));

        drop(body_stream);
        assert_eq!(state.metrics.requests_in_flight.load(Ordering::Relaxed), 0);
        assert!(cancel.load(Ordering::Acquire));

        // Clean completion should NOT set cancel
        let cancel_ok = Arc::new(AtomicBool::new(false));
        let guard_ok = InFlightGuard::new(&state.metrics, None, None, Some(cancel_ok.clone()));
        let completed_flag = guard_ok.completed_flag();
        let mut ok_stream = GuardedStream::new(
            async_stream::stream! {
                completed_flag.store(true, Ordering::Release);
                yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n"));
            },
            guard_ok,
        );
        while ok_stream.next().await.is_some() {}
        drop(ok_stream);
        assert_eq!(state.metrics.requests_in_flight.load(Ordering::Relaxed), 0);
        assert!(!cancel_ok.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn test_dashboard_xss_and_security_headers() {
        let state = test_state(vec!["http://127.0.0.1:9999".into()]);
        let app = build_router(state);

        let dash = app
            .clone()
            .oneshot(Request::builder().uri("/dashboard").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(dash.status(), StatusCode::OK);
        let csp = dash
            .headers()
            .get("content-security-policy")
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(!csp.contains("unsafe-inline"));
        assert!(csp.contains("script-src 'self'"));
        assert_eq!(
            dash.headers().get("x-content-type-options").unwrap(),
            "nosniff"
        );
        assert_eq!(dash.headers().get("x-frame-options").unwrap(), "DENY");
        assert_eq!(dash.headers().get("referrer-policy").unwrap(), "no-referrer");
        assert!(dash.headers().get("x-request-id").is_some());

        let html = String::from_utf8(
            to_bytes(dash.into_body(), 1024 * 64)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(!html.contains("innerHTML"));
        assert!(!html.contains("<style"));
        assert!(!html.contains("style=\""));
        assert!(html.contains("<script src=\"/dashboard.js\"></script>"));

        let js_resp = app
            .clone()
            .oneshot(Request::builder().uri("/dashboard.js").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(js_resp.status(), StatusCode::OK);
        assert!(js_resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("application/javascript"));
        let js = String::from_utf8(
            to_bytes(js_resp.into_body(), 1024 * 64)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap();
        assert!(!js.contains("innerHTML"));
        assert!(!js.contains("outerHTML"));
        assert!(!js.contains("insertAdjacentHTML"));
        assert!(js.contains(".textContent"));
        assert!(js.contains("createElement"));
    }

    #[tokio::test]
    async fn test_validation_error_envelope_and_request_id() {
        let state = test_state(vec![]);
        let app = build_router(state.clone());

        // 1. Malformed JSON -> OpenAI ErrorResponse 400 + x-request-id
        let bad_json = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-request-id", "rid-bad-json")
                    .body(Body::from("{not valid json"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);
        assert_eq!(bad_json.headers().get("x-request-id").unwrap(), "rid-bad-json");
        let v: Value = serde_json::from_slice(
            &to_bytes(bad_json.into_body(), 65536).await.unwrap(),
        )
        .unwrap();
        assert_eq!(v["error"]["code"], "invalid_json");

        // 2. Unknown model -> 404 model_not_found
        let unk = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": "nonexistent-99b", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unk.status(), StatusCode::NOT_FOUND);
        let uv: Value =
            serde_json::from_slice(&to_bytes(unk.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(uv["error"]["code"], "model_not_found");

        // 3. Invalid bounds -> 400
        let invalid_cases = vec![
            json!({"messages": [{"role": "user", "content": "hi"}], "temperature": -0.1}),
            json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}),
            json!({"messages": [{"role": "user", "content": "hi"}], "top_k": -5}),
            json!({"messages": [{"role": "user", "content": "hi"}], "min_p": 1.5}),
            json!({"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 0.0}),
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}),
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "min_tokens": 6}),
            json!({"messages": [{"role": "user", "content": "hi"}], "n": 2, "best_of": 1}),
            json!({"messages": [{"role": "user", "content": "hi"}], "truncate_prompt_tokens": 0}),
            json!({"messages": [{"role": "user", "content": "hi"}], "max_thinking_tokens": -1}),
            json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "bogus"}),
            json!({"messages": []}),
        ];
        for case in invalid_cases {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(case.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::BAD_REQUEST, "expected 400 for {}", case);
        }
    }

    #[tokio::test]
    async fn test_new_endpoints_models_tokenize_admin_messages_responses_batches() {
        let mock_app = axum::Router::new()
            .route(
                "/v1/chat/completions",
                route_post(|axum::Json(req): axum::Json<Value>| async move {
                    // Verify stream_options was NOT injected when omitted (#43)
                    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                    if is_stream {
                        assert!(req.get("stream_options").is_none());
                    }
                    (
                        StatusCode::OK,
                        axum::Json(json!({
                            "id": "chatcmpl-m",
                            "object": "chat.completion",
                            "model": req.get("model").cloned().unwrap_or(json!("m")),
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
                        })),
                    )
                }),
            )
            .route(
                "/v1/completions",
                route_post(|axum::Json(req): axum::Json<Value>| async move {
                    (
                        StatusCode::OK,
                        axum::Json(json!({
                            "id": "cmpl-m",
                            "object": "text_completion",
                            "model": req.get("model").cloned().unwrap_or(json!("m")),
                            "choices": [{"index": 0, "text": "world", "logprobs": null, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
                        })),
                    )
                }),
            )
            .route(
                "/tokenize",
                route_post(|axum::Json(req): axum::Json<Value>| async move {
                    let prompt = req.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
                    (
                        StatusCode::OK,
                        axum::Json(json!({
                            "count": prompt.len(),
                            "tokens": vec![1u32; prompt.len().min(8)],
                            "max_model_len": 16384
                        })),
                    )
                }),
            )
            .route(
                "/detokenize",
                route_post(|| async {
                    (StatusCode::OK, axum::Json(json!({"prompt": "decoded"})))
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, mock_app).await.unwrap();
        });

        let state = test_state(vec![format!("http://{}", addr)]);
        let app = build_router(state.clone());

        // /version, /load, /ping, /scale_elastic_ep
        let ver = app
            .clone()
            .oneshot(Request::builder().uri("/version").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(ver.status(), StatusCode::OK);

        let ping_post = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/ping")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ping_post.status(), StatusCode::OK);

        let scale_bad = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/scale_elastic_ep")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"new_data_parallel_size": 0}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(scale_bad.status(), StatusCode::BAD_REQUEST);

        let scale_ok = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/scale_elastic_ep")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"new_data_parallel_size": 4}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(scale_ok.status(), StatusCode::OK);
        assert_eq!(state.elastic_dp_size.load(Ordering::Relaxed), 4);

        // /v1/models & /v1/models/:model
        let m_ok = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/thinkingmachines/Inkling-2-Mini")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(m_ok.status(), StatusCode::OK);
        let m_404 = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/does-not-exist")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(m_404.status(), StatusCode::NOT_FOUND);

        // /tokenize & /detokenize
        let tok_both = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/tokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"prompt": "a", "messages": [{"role": "user", "content": "b"}]})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tok_both.status(), StatusCode::BAD_REQUEST);

        let tok_msg = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/tokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"messages": [{"role": "user", "content": "hello"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tok_msg.status(), StatusCode::OK);

        let detok_empty = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/detokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"tokens": []}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(detok_empty.status(), StatusCode::OK);
        let de_v: Value = serde_json::from_slice(
            &to_bytes(detok_empty.into_body(), 4096).await.unwrap(),
        )
        .unwrap();
        assert_eq!(de_v["prompt"], "");

        let detok_neg = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/detokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"tokens": [-1]}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(detok_neg.status(), StatusCode::BAD_REQUEST);

        // /v1/completions returns text_completion
        let cmpl = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .header("x-request-id", "req-cmpl-1")
                    .body(Body::from(
                        json!({"prompt": [1, 2, 3], "user": "alice"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cmpl.status(), StatusCode::OK);
        let cmpl_v: Value =
            serde_json::from_slice(&to_bytes(cmpl.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(cmpl_v["object"], "text_completion");
    }

    #[tokio::test]
    async fn test_sampling_defaults_tool_independence_ping_unhealthy_and_engine_error_mapping() {
        let state = test_state_custom(
            vec![],
            "thinkingmachines/Inkling-2-Mini",
            DefaultSamplingParams {
                temperature: 0.25,
                top_p: 0.88,
                ..DefaultSamplingParams::default()
            },
        );
        let app = build_router(state.clone());

        // #282: /ping returns 503 when unhealthy (no backends, no native engine)
        let ping_503 = app
            .clone()
            .oneshot(Request::builder().uri("/ping").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(ping_503.status(), StatusCode::SERVICE_UNAVAILABLE);

        // #30 & #251: DefaultSamplingParams are preserved identically whether tools are present or absent
        let p_no_tools = crate::api::build_inkling_sampling_params(
            &state,
            &json!({"messages": [{"role": "user", "content": "hi"}]}),
            None,
            true,
            false,
        );
        let p_with_tools = crate::api::build_inkling_sampling_params(
            &state,
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "read", "parameters": {}}}]
            }),
            None,
            true,
            false,
        );
        assert!((p_no_tools.temperature - 0.25).abs() < 1e-6);
        assert!((p_with_tools.temperature - 0.25).abs() < 1e-6);
        assert!((p_no_tools.top_p - 0.88).abs() < 1e-6);
        assert!((p_with_tools.top_p - 0.88).abs() < 1e-6);

        let p_short_tools = crate::api::build_inkling_sampling_params(
            &state,
            &json!({"messages": [{"role": "user", "content": "ok"}], "max_tokens": 16}),
            None,
            true,
            false,
        );
        assert_eq!(p_short_tools.max_thinking_tokens, Some(0));

        let p_med_tools = crate::api::build_inkling_sampling_params(
            &state,
            &json!({"messages": [{"role": "user", "content": "call"}], "max_tokens": 96}),
            None,
            true,
            false,
        );
        assert_eq!(p_med_tools.max_thinking_tokens, Some(48));

        let p_explicit_effort = crate::api::build_inkling_sampling_params(
            &state,
            &json!({"messages": [{"role": "user", "content": "ok"}], "max_tokens": 16, "reasoning_effort": "low"}),
            None,
            true,
            false,
        );
        assert_eq!(p_explicit_effort.max_thinking_tokens, None);

        // #46: EngineError param & code preservation
        let ee = crate::inkling_engine::EngineError::invalid_request("bad top_p")
            .with_param("top_p")
            .with_code("invalid_value");
        let api_err = crate::api::api_error_from_engine(&ee, "rid-999");
        assert_eq!(api_err.status, StatusCode::BAD_REQUEST);
        assert_eq!(api_err.body.error.param.as_deref(), Some("top_p"));
        assert_eq!(api_err.body.error.code.as_deref(), Some("invalid_value"));
        assert_eq!(api_err.request_id.as_deref(), Some("rid-999"));
        assert!(api_err.to_sse_event().contains("\"invalid_value\""));

        // #4: /v1/models/*model handles org/name with slash
        let slash_state = test_state_custom(
            vec![],
            "thinkingmachines/Inkling-2-Mini",
            DefaultSamplingParams::default(),
        );
        let slash_app = build_router(slash_state);
        let slash_resp = slash_app
            .oneshot(
                Request::builder()
                    .uri("/v1/models/thinkingmachines/Inkling-2-Mini")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(slash_resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_proxy_envelope_backfill_continue_final_message_and_completions_token_ids() {
        let mock_app = axum::Router::new()
            .route(
                "/v1/chat/completions",
                route_post(|axum::Json(req): axum::Json<Value>| async move {
                    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                    if is_stream {
                        let s = async_stream::stream! {
                            yield Ok::<Bytes, std::io::Error>(Bytes::from_static(
                                b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"}}]}\n\n",
                            ));
                            yield Ok::<Bytes, std::io::Error>(Bytes::from_static(
                                b"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7,\"prompt_tokens_details\":{\"audio_tokens\":1}}}\n\ndata: [DONE]\n\n",
                            ));
                        };
                        Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .body(Body::from_stream(s))
                            .unwrap()
                    } else {
                        (
                            StatusCode::OK,
                            axum::Json(json!({
                                "id": "chatcmpl-min",
                                "object": "chat.completion",
                                "model": "thinkingmachines/Inkling-2-Mini",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
                            })),
                        )
                            .into_response()
                    }
                }),
            )
            .route(
                "/v1/completions",
                route_post(|| async {
                    (
                        StatusCode::OK,
                        axum::Json(json!({
                            "id": "cmpl-min",
                            "object": "text_completion",
                            "model": "thinkingmachines/Inkling-2-Mini",
                            "choices": [{"index": 0, "text": "done", "logprobs": null, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}
                        })),
                    )
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, mock_app).await.unwrap();
        });

        let state = test_state(vec![format!("http://{}", addr)]);
        let app = build_router(state.clone());

        // 1. Non-streaming chat completions envelope backfill (#45)
        let chat_ns = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"messages": [{"role": "user", "content": "hi"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(chat_ns.status(), StatusCode::OK);
        let cv: Value =
            serde_json::from_slice(&to_bytes(chat_ns.into_body(), 65536).await.unwrap()).unwrap();
        assert!(cv["created"].as_i64().unwrap() > 1_700_000_000);
        assert_eq!(cv["system_fingerprint"], "fp_spark_plug");
        assert_eq!(cv["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        assert_eq!(
            cv["usage"]["completion_tokens_details"]["reasoning_tokens"],
            0
        );

        // 2. Non-streaming /v1/completions envelope backfill (#45)
        let cmpl_ns = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({"prompt": "hi"}).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cmpl_ns.status(), StatusCode::OK);
        let cmv: Value =
            serde_json::from_slice(&to_bytes(cmpl_ns.into_body(), 65536).await.unwrap()).unwrap();
        assert!(cmv["created"].as_i64().unwrap() > 1_700_000_000);
        assert_eq!(cmv["system_fingerprint"], "fp_spark_plug");
        assert_eq!(cmv["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        assert_eq!(
            cmv["usage"]["completion_tokens_details"]["reasoning_tokens"],
            0
        );

        // 3. Streaming chat completions SSE backfill (#45), preserving sibling fields
        let chat_s = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"messages": [{"role": "user", "content": "hi"}], "stream": true})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(chat_s.status(), StatusCode::OK);
        let sse_body =
            String::from_utf8(to_bytes(chat_s.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        let data_lines: Vec<Value> = sse_body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|s| *s != "[DONE]")
            .map(|s| serde_json::from_str::<Value>(s).unwrap())
            .collect();
        assert_eq!(data_lines.len(), 2);
        assert!(data_lines[0]["created"].as_i64().unwrap() > 1_700_000_000);
        assert_eq!(data_lines[0]["system_fingerprint"], "fp_spark_plug");
        assert_eq!(
            data_lines[1]["usage"]["prompt_tokens_details"]["audio_tokens"],
            1
        );
        assert_eq!(
            data_lines[1]["usage"]["prompt_tokens_details"]["cached_tokens"],
            0
        );
        assert_eq!(
            data_lines[1]["usage"]["completion_tokens_details"]["reasoning_tokens"],
            0
        );

        // 4. continue_final_message: true with non-assistant last role -> 400 (#20, #47)
        let cfm_bad = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "messages": [{"role": "user", "content": "hi"}],
                            "add_generation_prompt": false,
                            "continue_final_message": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cfm_bad.status(), StatusCode::BAD_REQUEST);
        let cfm_v: Value =
            serde_json::from_slice(&to_bytes(cfm_bad.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(cfm_v["error"]["param"], "continue_final_message");
        assert_eq!(cfm_v["error"]["code"], "invalid_value");

        let cfm_ok = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "messages": [
                                {"role": "user", "content": "hi"},
                                {"role": "assistant", "content": "Hel"}
                            ],
                            "add_generation_prompt": false,
                            "continue_final_message": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cfm_ok.status(), StatusCode::OK);

        // 5. completions n > 1 / multi-prompt finish chunk return_token_ids (#42)
        let fin_with_ids = completions::build_multi_completion_finish_chunk(
            "rid-1",
            1_700_000_000,
            "thinkingmachines/Inkling-2-Mini",
            1,
            "stop",
            &None,
            Some(&[10, 20]),
            Some(&[30, 40]),
            true,
        );
        assert_eq!(fin_with_ids["prompt_token_ids"], json!([10, 20]));
        assert_eq!(fin_with_ids["choices"][0]["index"], 1);
        assert_eq!(fin_with_ids["choices"][0]["token_ids"], json!([30, 40]));

        let fin_no_ids = completions::build_multi_completion_finish_chunk(
            "rid-2",
            1_700_000_000,
            "thinkingmachines/Inkling-2-Mini",
            0,
            "stop",
            &None,
            Some(&[10, 20]),
            Some(&[30, 40]),
            false,
        );
        assert!(fin_no_ids.get("prompt_token_ids").is_none());
        assert!(fin_no_ids["choices"][0].get("token_ids").is_none());
    }

}

#[cfg(test)]
mod m2_3_tests {
    use super::*;
    use axum::body::to_bytes;
    use axum::routing::{get as route_get, post as route_post};
    use axum::Json;
    use futures_util::StreamExt;
    use serde_json::{json, Value};
    use std::sync::atomic::AtomicUsize;
    use tokio::net::TcpListener;
    use tower::ServiceExt;

    fn state_from_cfg(cfg: Config) -> Arc<AppState> {
        Arc::new(AppState {
            cfg: cfg.clone(),
            client: reqwest::Client::new(),
            pool: Arc::new(BackendPool::new(
                cfg.backends.clone(),
                cfg.cb_failure_threshold,
                cfg.cb_cooldown_secs,
            )),
            queue: PriorityQueue::new(
                cfg.max_concurrency,
                cfg.max_queue_depth,
                cfg.queue_timeout_ms,
            ),
            metrics: Arc::new(Metrics::from_config(&cfg)),
            kv_locality: Arc::new(KvLocalityIndex::new(256)),
            inkling_engine: None,
            chat_template: Arc::new(ChatTemplateEngine::inkling_fallback()),
            default_sampling: DefaultSamplingParams::default(),
            created_at: 1_700_000_000,
            elastic_dp_size: Arc::new(AtomicUsize::new(1)),
        })
    }

    #[tokio::test]
    async fn test_bearer_auth_middleware_and_exempt_routes() {
        let mut cfg = Config::default();
        cfg.api_key = vec!["secret-token-123".into()];
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        // Exempt routes pass without Authorization header
        for uri in ["/health", "/ready", "/ping"] {
            let resp = app
                .clone()
                .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "route {} should be exempt", uri);
        }

        // Protected route without Bearer token -> 401 OpenAI JSON with x-request-id
        let unauth = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("x-request-id", "req-auth-1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(unauth.headers().get("x-request-id").unwrap(), "req-auth-1");
        let body: Value =
            serde_json::from_slice(&to_bytes(unauth.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(body["error"]["type"], "authentication_error");

        // Protected route with valid Bearer token -> 200
        let auth_ok = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("authorization", "Bearer secret-token-123")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(auth_ok.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_catch_panic_layer_returns_openai_500_with_request_id() {
        let cfg = Config::default();
        let state = state_from_cfg(cfg);
        let metrics_cl = state.metrics.clone();
        let panic_router = Router::new()
            .route(
                "/boom",
                route_get(|| async move {
                    panic!("deliberate test panic");
                    #[allow(unreachable_code)]
                    StatusCode::OK
                }),
            )
            .layer(CatchPanicLayer::custom(
                move |_err: Box<dyn std::any::Any + Send + 'static>| {
                    metrics_cl.requests_err.fetch_add(1, Ordering::Relaxed);
                    ApiError::internal("Internal server error: handler panicked").into_response()
                },
            ))
            .layer(axum::middleware::from_fn(request_id_middleware));

        let resp = panic_router
            .oneshot(
                Request::builder()
                    .uri("/boom")
                    .header("x-request-id", "req-panic-1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(resp.headers().get("x-request-id").unwrap(), "req-panic-1");
        assert_eq!(state.metrics.requests_err.load(Ordering::Relaxed), 1);
        let body: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(body["error"]["type"], "server_error");
    }

    #[tokio::test]
    async fn test_cors_and_body_limit_413_json() {
        let mut cfg = Config::default();
        cfg.allowed_origins = vec!["https://app.example.com".into()];
        cfg.max_body_size = 64;
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        // Preflight OPTIONS
        let preflight = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("OPTIONS")
                    .uri("/v1/chat/completions")
                    .header("origin", "https://app.example.com")
                    .header("access-control-request-method", "POST")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(preflight.status(), StatusCode::OK);
        assert_eq!(
            preflight.headers().get("access-control-allow-origin").unwrap(),
            "https://app.example.com"
        );

        // Body > 64 bytes returns 413 OpenAI JSON with x-request-id
        let big = "x".repeat(256);
        let too_big = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-request-id", "req-413")
                    .body(Body::from(format!("{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}]}}", big)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(too_big.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(too_big.headers().get("x-request-id").unwrap(), "req-413");
        let body: Value =
            serde_json::from_slice(&to_bytes(too_big.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn test_rate_limit_429_and_tpm_recording() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cl = calls.clone();
        let mock = Router::new().route(
            "/v1/chat/completions",
            route_post(move || {
                calls_cl.fetch_add(1, Ordering::Relaxed);
                async {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "chatcmpl-rl",
                            "model": "m",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}
                        })),
                    )
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![format!("http://{}", addr)];
        cfg.rate_limit_rpm = Some(1);
        cfg.rate_limit_tpm = Some(100);
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        let r1 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-tenant-id", "tenant-x")
                    .body(Body::from(
                        json!({"messages":[{"role":"user","content":"hi"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r1.status(), StatusCode::OK);

        let r2 = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-tenant-id", "tenant-x")
                    .body(Body::from(
                        json!({"messages":[{"role":"user","content":"hi2"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r2.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(r2.headers().get("retry-after").is_some());
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn test_ready_health_profile_and_ssrf_and_retries_and_ttfb() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_cl = attempts.clone();
        let mock = Router::new().route(
            "/v1/chat/completions",
            route_post(move |Json(req): Json<Value>| {
                let n = attempts_cl.fetch_add(1, Ordering::Relaxed);
                async move {
                    let msg = req["messages"][0]["content"].as_str().unwrap_or("");
                    if msg == "rate_limit_once" && n == 0 {
                        return (
                            StatusCode::TOO_MANY_REQUESTS,
                            [(axum::http::header::RETRY_AFTER, "0")],
                            Json(json!({"error": {"message": "slow down"}})),
                        )
                            .into_response();
                    }
                    if msg == "always_400" {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({"error": {"message": "bad prompt"}})),
                        )
                            .into_response();
                    }
                    if msg == "always_500" {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({"error": {"message": "boom"}})),
                        )
                            .into_response();
                    }
                    if msg == "sleep_slow" {
                        tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
                    }
                    (
                        StatusCode::OK,
                        [(axum::http::header::HeaderName::from_static("x-ttft-ms"), "7.5")],
                        Json(json!({
                            "id": "chatcmpl-ok",
                            "model": "served-m",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
                        })),
                    )
                        .into_response()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![format!("http://{}", addr)];
        cfg.served_model_name = Some("served-m".into());
        cfg.max_retries = 2;
        cfg.cb_failure_threshold = 10;
        cfg.request_timeout_secs = 1;
        let state = state_from_cfg(cfg);
        let runtime = Arc::new(ServerRuntime::from_config(&state.cfg));
        let app = build_router_with_runtime(state.clone(), runtime.clone());

        // /v1/models reflects --served-model-name
        let m = app
            .clone()
            .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let m_json: Value = serde_json::from_slice(&to_bytes(m.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(m_json["data"][0]["id"], "served-m");

        // /ready -> 503 when draining = true, /health stays 200 in proxy mode
        runtime.draining.store(true, Ordering::Release);
        assert_eq!(
            app.clone()
                .oneshot(Request::builder().uri("/ready").body(Body::empty()).unwrap())
                .await
                .unwrap()
                .status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            app.clone()
                .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        runtime.draining.store(false, Ordering::Release);

        // /start_profile and /stop_profile work
        assert_eq!(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/start_profile")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert!(runtime.profiler_active.load(Ordering::Acquire));
        assert_eq!(
            app.clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/stop_profile")
                        .body(Body::empty())
                        .unwrap()
                )
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert!(!runtime.profiler_active.load(Ordering::Acquire));

        // SSRF check blocks 169.254.169.254 before reaching upstream
        let prev_calls = attempts.load(Ordering::Relaxed);
        let ssrf_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "served-m",
                            "messages": [{
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data/"}}
                                ]
                            }]
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ssrf_resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(attempts.load(Ordering::Relaxed), prev_calls);

        // Single-backend 429 retry recovers -> 200 and records non-streaming TTFT
        let r_429 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": "served-m", "messages":[{"role":"user","content":"rate_limit_once"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_429.status(), StatusCode::OK);
        let metrics_resp = app
            .clone()
            .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert!(metrics_resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("application/openmetrics-text"));
        let metrics_text =
            String::from_utf8(to_bytes(metrics_resp.into_body(), 65536).await.unwrap().to_vec())
                .unwrap();
        let ttft_count_line = metrics_text
            .lines()
            .find(|l| l.starts_with("vllm:time_to_first_token_seconds_count{"))
            .unwrap_or("");
        assert!(
            ttft_count_line.ends_with("} 1"),
            "expected ttft count == 1, got: {}",
            ttft_count_line
        );

        // 400 is NEVER retried (1 attempt)
        let before_400 = attempts.load(Ordering::Relaxed);
        let r_400 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": "served-m", "messages":[{"role":"user","content":"always_400"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_400.status(), StatusCode::BAD_REQUEST);
        assert_eq!(attempts.load(Ordering::Relaxed), before_400 + 1);

        // 500 with max_retries=2 returns 503 after <= 3 attempts
        let r_500 = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": "served-m", "messages":[{"role":"user","content":"always_500"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_500.status(), StatusCode::SERVICE_UNAVAILABLE);

        // Slow request > request_timeout_secs=1 returns 504
        let r_504 = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": "served-m", "messages":[{"role":"user","content":"sleep_slow"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_504.status(), StatusCode::GATEWAY_TIMEOUT);
    }

    #[tokio::test]
    async fn test_circuit_breaker_max_retries_zero_does_not_double_count_500() {
        let mock = Router::new().route(
            "/v1/chat/completions",
            route_post(|| async {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"error": {"message": "upstream err"}})),
                )
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![format!("http://{}", addr)];
        cfg.max_retries = 0;
        cfg.cb_failure_threshold = 2;
        cfg.cb_cooldown_secs = 30;
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        // Two 500s pass through before circuit breaker opens on the 3rd request (503)
        for expected in [
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::INTERNAL_SERVER_ERROR,
            StatusCode::SERVICE_UNAVAILABLE,
        ] {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({"messages":[{"role":"user","content":"hi"}]}).to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), expected);
        }
    }

    #[tokio::test]
    async fn test_rate_limit_isolates_json_user_buckets_same_ip() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cl = calls.clone();
        let mock = Router::new().route(
            "/v1/chat/completions",
            route_post(move || {
                calls_cl.fetch_add(1, Ordering::Relaxed);
                async {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "chatcmpl-user",
                            "model": "m",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 12, "completion_tokens": 10, "total_tokens": 22}
                        })),
                    )
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![format!("http://{}", addr)];
        cfg.served_model_name = Some("m".into());
        cfg.rate_limit_rpm = Some(5);
        cfg.rate_limit_tpm = Some(20);
        cfg.max_body_size = 512;
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        let peer: SocketAddr = "127.0.0.1:41234".parse().unwrap();

        // Alice consumes 22 tokens (> TPM 20)
        let mut req_alice = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "APPLICATION/JSON; charset=utf-8")
            .body(Body::from(
                json!({"model": "m", "user": "alice", "messages":[{"role":"user","content":"hi"}]}).to_string(),
            ))
            .unwrap();
        req_alice.extensions_mut().insert(ConnectInfo(peer));
        let r_alice1 = app.clone().oneshot(req_alice).await.unwrap();
        assert_eq!(r_alice1.status(), StatusCode::OK);

        // Bob from the EXACT SAME peer IP is isolated and succeeds
        let mut req_bob = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"model": "m", "user": "bob", "messages":[{"role":"user","content":"hi"}]}).to_string(),
            ))
            .unwrap();
        req_bob.extensions_mut().insert(ConnectInfo(peer));
        let r_bob = app.clone().oneshot(req_bob).await.unwrap();
        assert_eq!(r_bob.status(), StatusCode::OK);

        // Alice's 2nd request hits her TPM limit
        let mut req_alice2 = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"model": "m", "user": "alice", "messages":[{"role":"user","content":"hi2"}]}).to_string(),
            ))
            .unwrap();
        req_alice2.extensions_mut().insert(ConnectInfo(peer));
        let r_alice2 = app.clone().oneshot(req_alice2).await.unwrap();
        assert_eq!(r_alice2.status(), StatusCode::TOO_MANY_REQUESTS);
        let err_body: Value =
            serde_json::from_slice(&to_bytes(r_alice2.into_body(), 8192).await.unwrap()).unwrap();
        assert!(
            err_body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("user:alice"),
            "expected user:alice in error, got: {:?}",
            err_body
        );

        // Oversized JSON POST with rate limiter enabled preserves 413 OpenAI JSON + x-request-id
        let big = "a".repeat(1024);
        let req_big = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .header("x-request-id", "req-rl-413")
            .body(Body::from(
                json!({"model": "m", "user": "charlie", "messages":[{"role":"user","content": big}]}).to_string(),
            ))
            .unwrap();
        let r_big = app.oneshot(req_big).await.unwrap();
        assert_eq!(r_big.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(r_big.headers().get("x-request-id").unwrap(), "req-rl-413");
        let big_json: Value =
            serde_json::from_slice(&to_bytes(r_big.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(big_json["error"]["code"], "payload_too_large");
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn test_proxy_slow_body_timeout_returns_504() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req_txt = String::from_utf8_lossy(&buf[..n]);
                    let is_stream = req_txt.contains("\"stream\":true");
                    if is_stream {
                        let _ = sock
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                            .await;
                    } else {
                        let _ = sock
                            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n")
                            .await;
                    }
                    let _ = sock.flush().await;
                    tokio::time::sleep(std::time::Duration::from_millis(1600)).await;
                    if !is_stream {
                        let _ = sock.write_all(b"{}").await;
                    }
                });
            }
        });

        let mut cfg = Config::default();
        cfg.backends = vec![format!("http://{}", addr)];
        cfg.served_model_name = Some("m".into());
        cfg.request_timeout_secs = 1;
        cfg.max_retries = 0;
        cfg.cb_failure_threshold = 10;
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        // Non-streaming slow body across /v1/chat/completions, /v1/messages, /v1/responses -> 504
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/messages",
                json!({"model": "m", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/responses",
                json!({"model": "m", "input": "hi"}),
            ),
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::GATEWAY_TIMEOUT,
                "expected 504 for slow body on {}",
                uri
            );
            let err_json: Value =
                serde_json::from_slice(&to_bytes(resp.into_body(), 8192).await.unwrap()).unwrap();
            assert_eq!(err_json["error"]["type"], "timeout_error");
        }

        // Streaming slow body -> emits SSE gateway_timeout error event
        let s_resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(s_resp.status(), StatusCode::OK);
        let sse_bytes = to_bytes(s_resp.into_body(), 16384).await.unwrap();
        let sse_text = String::from_utf8_lossy(&sse_bytes);
        assert!(
            sse_text.contains("gateway_timeout") || sse_text.contains("timeout_error"),
            "expected SSE timeout error event, got: {}",
            sse_text
        );
    }

    #[tokio::test]
    async fn test_video_and_audio_url_ssrf_blocked_at_router() {
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cl = hits.clone();
        let mock = Router::new().route(
            "/v1/chat/completions",
            route_post(move || {
                hits_cl.fetch_add(1, Ordering::Relaxed);
                async { (StatusCode::OK, Json(json!({"id": "ok"}))) }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, mock).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![format!("http://{}", addr)];
        cfg.served_model_name = Some("m".into());
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        for content in [
            json!([{"type": "video_url", "video_url": {"url": "http://127.0.0.1:8080/v.mp4"}}]),
            json!([{"type": "audio_url", "audio_url": {"url": "http://169.254.169.254/a.mp3"}}]),
            json!([{"type": "input_video", "url": "http://10.0.0.1/v2.mp4"}]),
        ] {
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            json!({"model": "m", "messages": [{"role": "user", "content": content}]})
                                .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        }
        assert_eq!(hits.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn test_catch_panic_layer_includes_cors_headers() {
        let mut cfg = Config::default();
        cfg.allowed_origins = vec!["https://app.example.com".into()];
        let state = state_from_cfg(cfg);
        let cors_layer = build_cors_layer(&state.cfg).unwrap();
        let metrics_cl = state.metrics.clone();
        let panic_router = Router::new()
            .route(
                "/boom",
                route_get(|| async move {
                    panic!("deliberate cors panic");
                    #[allow(unreachable_code)]
                    StatusCode::OK
                }),
            )
            .layer(CatchPanicLayer::custom(
                move |_err: Box<dyn std::any::Any + Send + 'static>| {
                    metrics_cl.requests_err.fetch_add(1, Ordering::Relaxed);
                    ApiError::internal("Internal server error: handler panicked").into_response()
                },
            ))
            .layer(cors_layer)
            .layer(axum::middleware::from_fn(request_id_middleware));

        let resp = panic_router
            .oneshot(
                Request::builder()
                    .uri("/boom")
                    .header("origin", "https://app.example.com")
                    .header("x-request-id", "req-cors-panic")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            resp.headers().get("access-control-allow-origin").unwrap(),
            "https://app.example.com"
        );
        assert_eq!(resp.headers().get("x-request-id").unwrap(), "req-cors-panic");
    }

    #[tokio::test]
    async fn test_m31_reset_prefix_cache_and_kv_events_endpoints() {
        let reset_hits_b1 = Arc::new(AtomicUsize::new(0));
        let reset_hits_b1_cl = reset_hits_b1.clone();
        let b1_app = Router::new()
            .route(
                "/reset_prefix_cache",
                route_post(move || {
                    let h = reset_hits_b1_cl.clone();
                    async move {
                        h.fetch_add(1, Ordering::Relaxed);
                        (StatusCode::OK, Json(json!({"status": "ok"})))
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                route_post(|| async {
                    let s = async_stream::stream! {
                        yield Ok::<Bytes, std::io::Error>(Bytes::from_static(
                            b"data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hello\"}}]}\n\n",
                        ));
                        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                        yield Ok::<Bytes, std::io::Error>(Bytes::from_static(
                            b"data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                        ));
                        yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n"));
                    };
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .body(Body::from_stream(s))
                        .unwrap()
                }),
            );
        let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b1_url = format!("http://{}", l1.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l1, b1_app).await.unwrap() });

        // Backend 2 does NOT implement /reset_prefix_cache (returns 404) -> must be tolerated without tripping CB
        let b2_app = Router::new().route(
            "/health",
            route_get(|| async { (StatusCode::OK, Json(json!({"status": "ok"}))) }),
        );
        let l2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b2_url = format!("http://{}", l2.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(l2, b2_app).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![b1_url.clone(), b2_url.clone()];
        cfg.cb_failure_threshold = 1;
        cfg.api_key = vec!["m31-secret".into()];
        let state = state_from_cfg(cfg);
        let app = build_router(state.clone());

        // Unauthenticated requests are rejected by bearer_auth_middleware
        let unauth = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/reset_prefix_cache")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Record a prefix entry and start a live SSE request
        state.kv_locality.record(999, b1_url.clone(), 64).await;
        assert_eq!(state.kv_locality.stats().await.tracked_prefixes, 1);

        let stream_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer m31-secret")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "thinkingmachines/Inkling-2-Mini",
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(stream_resp.status(), StatusCode::OK);
        let mut body_stream = stream_resp.into_body().into_data_stream();
        let first_chunk = body_stream.next().await.unwrap().unwrap();
        assert!(String::from_utf8_lossy(&first_chunk).contains("hello"));

        // Call POST /reset_prefix_cache mid-stream
        let reset_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/reset_prefix_cache")
                    .header("authorization", "Bearer m31-secret")
                    .header("x-request-id", "req-reset-1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(reset_resp.status(), StatusCode::OK);
        assert_eq!(reset_resp.headers().get("x-request-id").unwrap(), "req-reset-1");
        let reset_bytes = to_bytes(reset_resp.into_body(), 1024 * 1024).await.unwrap();
        let reset_json: Value = serde_json::from_slice(&reset_bytes).unwrap();
        assert_eq!(reset_json["status"], "ok");
        assert!(reset_json["cleared_entries"].as_u64().unwrap() >= 1);
        assert_eq!(reset_json["backends_reset"], 1);
        assert_eq!(reset_json["backends_skipped"], 1);
        assert_eq!(reset_hits_b1.load(Ordering::Relaxed), 1);

        // Backend 2 circuit breaker must NOT be tripped by 404
        assert!(state.pool.healthy_backends().await.len() == 2);

        // Active stream finishes cleanly with [DONE]
        let mut tail = String::new();
        while let Some(chunk) = body_stream.next().await {
            tail.push_str(&String::from_utf8_lossy(&chunk.unwrap()));
        }
        assert!(tail.contains("[DONE]"), "expected [DONE] in {}", tail);
        assert_eq!(state.kv_locality.stats().await.tracked_prefixes, 0);

        // GET /v1/kv_events (JSON snapshot) returns BlockStored + AllBlocksCleared
        let ev_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/kv_events?limit=20")
                    .header("authorization", "Bearer m31-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ev_resp.status(), StatusCode::OK);
        let ev_bytes = to_bytes(ev_resp.into_body(), 1024 * 1024).await.unwrap();
        let ev_json: Value = serde_json::from_slice(&ev_bytes).unwrap();
        assert_eq!(ev_json["object"], "list");
        let evs = ev_json["events"].as_array().unwrap();
        assert!(evs.iter().any(|e| e["event_type"] == "block_stored"));
        assert!(evs.iter().any(|e| e["event_type"] == "all_blocks_cleared"));

        // GET /v1/kv_events SSE mode replays buffered events
        let sse_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri("/v1/kv_events?stream=true")
                    .header("authorization", "Bearer m31-secret")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK);
        assert!(sse_resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("text/event-stream"));
        let mut sse_stream = sse_resp.into_body().into_data_stream();
        let first_ev = tokio::time::timeout(
            std::time::Duration::from_millis(500),
            sse_stream.next(),
        )
        .await
        .unwrap()
        .unwrap()
        .unwrap();
        let first_ev_str = String::from_utf8_lossy(&first_ev);
        assert!(first_ev_str.starts_with("data: "));
    }

    #[tokio::test]
    async fn test_m31_prestream_max_model_len_400_zero_upstream_hits_all_endpoints() {
        let upstream_hits = Arc::new(AtomicUsize::new(0));
        let hits_cl = upstream_hits.clone();
        let mock_app = Router::new()
            .route(
                "/tokenize",
                route_post(|| async {
                    (
                        StatusCode::OK,
                        Json(json!({"count": 2, "tokens": [1, 2], "max_model_len": 32768})),
                    )
                }),
            )
            .fallback(move || {
                let h = hits_cl.clone();
                async move {
                    h.fetch_add(1, Ordering::Relaxed);
                    (StatusCode::OK, Json(json!({"id": "should-not-reach"})))
                }
            });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, mock_app).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![mock_url];
        cfg.max_model_len = Some(64);
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        // /v1/models reflects max_model_len = 64
        let models_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(models_resp.status(), StatusCode::OK);
        let models_json: Value = serde_json::from_slice(
            &to_bytes(models_resp.into_body(), 1024 * 1024)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(models_json["data"][0]["max_model_len"], 64);

        // /tokenize clamps upstream max_model_len (32768) to cfg.max_model_len (64)
        let tok_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/tokenize")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": "thinkingmachines/Inkling-2-Mini", "prompt": "hi"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(tok_resp.status(), StatusCode::OK);
        let tok_json: Value = serde_json::from_slice(
            &to_bytes(tok_resp.into_body(), 1024 * 1024).await.unwrap(),
        )
        .unwrap();
        assert_eq!(tok_json["max_model_len"], 64);

        // All 4 endpoints reject overflow for both stream=false and stream=true with 0 upstream hits
        let big_text = "word ".repeat(120);
        let cases: Vec<(&str, Value)> = vec![
            (
                "/v1/chat/completions",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200, "stream": false}),
            ),
            (
                "/v1/chat/completions",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "messages": [{"role": "user", "content": big_text.clone()}], "max_tokens": 8, "stream": true}),
            ),
            (
                "/v1/completions",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "prompt": "hi", "max_tokens": 200, "stream": false}),
            ),
            (
                "/v1/completions",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "prompt": big_text.clone(), "max_tokens": 8, "stream": true}),
            ),
            (
                "/v1/responses",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "input": "hi", "max_output_tokens": 200, "stream": false}),
            ),
            (
                "/v1/responses",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "input": big_text.clone(), "max_output_tokens": 8, "stream": true}),
            ),
            (
                "/v1/messages",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 200, "stream": false}),
            ),
            (
                "/v1/messages",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "messages": [{"role": "user", "content": big_text}], "max_tokens": 8, "stream": true}),
            ),
        ];

        for (idx, (uri, body)) in cases.into_iter().enumerate() {
            let rid = format!("req-overflow-{}", idx);
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .header("x-request-id", &rid)
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "case {} ({}) expected 400",
                idx,
                uri
            );
            assert_eq!(resp.headers().get("x-request-id").unwrap(), &rid);
            let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
            let err_json: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err_json["error"]["type"], "invalid_request_error");
            assert_eq!(err_json["error"]["code"], "context_length_exceeded");
        }
        assert_eq!(upstream_hits.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn test_m31_fair_share_without_rate_limiter_resolves_x_tenant_id_and_body_user() {
        let recorded = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let rec_cl = recorded.clone();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            route_post(move |axum::Json(body): axum::Json<Value>| {
                let rec = rec_cl.clone();
                async move {
                    let tag = body["messages"][0]["content"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    let is_blocker = tag == "blocker";
                    rec.lock().unwrap().push(tag);
                    if is_blocker {
                        tokio::time::sleep(std::time::Duration::from_millis(160)).await;
                    }
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "chatcmpl-fs",
                            "object": "chat.completion",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                        })),
                    )
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, mock_app).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![mock_url];
        cfg.max_concurrency = 1;
        cfg.max_queue_depth = 16;
        cfg.queue_timeout_ms = 5000;
        cfg.scheduling_policy = "fair_share".to_string();
        cfg.rate_limit_rpm = None;
        cfg.rate_limit_tpm = None;
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        // 1. Warm tenant-a via x-tenant-id without rate limiting enabled
        for i in 0..3 {
            let r = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .header("x-tenant-id", "tenant-a")
                        .body(Body::from(
                            json!({
                                "model": "thinkingmachines/Inkling-2-Mini",
                                "user": "tenant-a",
                                "messages": [{"role": "user", "content": format!("warm_{}", i)}]
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r.status(), StatusCode::OK);
        }

        // 2. Hold the single concurrency slot with a blocker, then enqueue tenant-a (High) before tenant-b (Low)
        let app_b = app.clone();
        let blocker_task = tokio::spawn(async move {
            app_b
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .header("x-tenant-id", "blocker-tenant")
                        .body(Body::from(
                            json!({
                                "model": "thinkingmachines/Inkling-2-Mini",
                                "messages": [{"role": "user", "content": "blocker"}]
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap()
        });
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;

        let app_a = app.clone();
        let ta_task = tokio::spawn(async move {
            app_a
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .header("x-tenant-id", "tenant-a")
                        .header("x-priority", "high")
                        .body(Body::from(
                            json!({
                                "model": "thinkingmachines/Inkling-2-Mini",
                                "user": "tenant-a",
                                "messages": [{"role": "user", "content": "tenant_a"}]
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap()
        });
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;

        let app_tb = app.clone();
        let tb_task = tokio::spawn(async move {
            app_tb
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .header("x-tenant-id", "tenant-b")
                        .header("x-priority", "low")
                        .body(Body::from(
                            json!({
                                "model": "thinkingmachines/Inkling-2-Mini",
                                "messages": [{"role": "user", "content": "tenant_b"}]
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap()
        });

        assert_eq!(blocker_task.await.unwrap().status(), StatusCode::OK);
        assert_eq!(ta_task.await.unwrap().status(), StatusCode::OK);
        assert_eq!(tb_task.await.unwrap().status(), StatusCode::OK);

        let tail: Vec<String> = recorded.lock().unwrap().iter().skip(3).cloned().collect();
        assert_eq!(tail, vec!["blocker", "tenant_b", "tenant_a"]);

        // 3. Body-only "user" (without x-tenant-id) also resolves distinct tenants without rate limiter
        recorded.lock().unwrap().clear();
        let peer: SocketAddr = "127.0.0.1:50001".parse().unwrap();
        for _ in 0..2 {
            let mut req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "thinkingmachines/Inkling-2-Mini",
                        "user": "alice",
                        "messages": [{"role": "user", "content": "warm_alice"}]
                    })
                    .to_string(),
                ))
                .unwrap();
            req.extensions_mut().insert(ConnectInfo(peer));
            assert_eq!(app.clone().oneshot(req).await.unwrap().status(), StatusCode::OK);
        }

        let app_b2 = app.clone();
        let blocker2 = tokio::spawn(async move {
            let mut req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "thinkingmachines/Inkling-2-Mini",
                        "user": "blocker2",
                        "messages": [{"role": "user", "content": "blocker"}]
                    })
                    .to_string(),
                ))
                .unwrap();
            req.extensions_mut().insert(ConnectInfo(peer));
            app_b2.oneshot(req).await.unwrap()
        });
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;

        let app_alice = app.clone();
        let alice_task = tokio::spawn(async move {
            let mut req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-priority", "high")
                .body(Body::from(
                    json!({
                        "model": "thinkingmachines/Inkling-2-Mini",
                        "user": "alice",
                        "messages": [{"role": "user", "content": "alice"}]
                    })
                    .to_string(),
                ))
                .unwrap();
            req.extensions_mut().insert(ConnectInfo(peer));
            app_alice.oneshot(req).await.unwrap()
        });
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;

        let app_bob = app.clone();
        let bob_task = tokio::spawn(async move {
            let mut req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("x-priority", "low")
                .body(Body::from(
                    json!({
                        "model": "thinkingmachines/Inkling-2-Mini",
                        "user": "bob",
                        "messages": [{"role": "user", "content": "bob"}]
                    })
                    .to_string(),
                ))
                .unwrap();
            req.extensions_mut().insert(ConnectInfo(peer));
            app_bob.oneshot(req).await.unwrap()
        });

        assert_eq!(blocker2.await.unwrap().status(), StatusCode::OK);
        assert_eq!(alice_task.await.unwrap().status(), StatusCode::OK);
        assert_eq!(bob_task.await.unwrap().status(), StatusCode::OK);

        let tail2: Vec<String> = recorded.lock().unwrap().iter().skip(2).cloned().collect();
        assert_eq!(tail2, vec!["blocker", "bob", "alice"]);
    }

    #[tokio::test]
    async fn test_m31_null_max_tokens_and_responses_prompt_token_ids_prestream_400() {
        let upstream_hits = Arc::new(AtomicUsize::new(0));
        let hits_cl = upstream_hits.clone();
        let mock_app = Router::new().fallback(move || {
            let h = hits_cl.clone();
            async move {
                h.fetch_add(1, Ordering::Relaxed);
                (StatusCode::OK, Json(json!({"id": "should-not-reach"})))
            }
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, mock_app).await.unwrap() });

        let mut cfg = Config::default();
        cfg.backends = vec![mock_url];
        cfg.max_model_len = Some(64);
        let state = state_from_cfg(cfg);
        let app = build_router(state);

        let token_ids_64: Vec<u32> = (0..64).collect();
        let cases: Vec<(&str, Value)> = vec![
            (
                "/v1/chat/completions",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": null, "max_tokens": 100, "stream": false}),
            ),
            (
                "/v1/chat/completions",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": null, "max_tokens": 100, "stream": true}),
            ),
            (
                "/v1/responses",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "input": "hi", "max_completion_tokens": null, "max_output_tokens": 100, "stream": false}),
            ),
            (
                "/v1/responses",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "input": "hi", "max_completion_tokens": null, "max_output_tokens": 100, "stream": true}),
            ),
            (
                "/v1/responses",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "input": "hi", "prompt_token_ids": token_ids_64, "max_output_tokens": 1, "stream": false}),
            ),
            (
                "/v1/responses",
                json!({"model": "thinkingmachines/Inkling-2-Mini", "input": "hi", "prompt_token_ids": token_ids_64, "max_output_tokens": 1, "stream": true}),
            ),
        ];

        for (idx, (uri, body)) in cases.into_iter().enumerate() {
            let rid = format!("req-m31-repro-{}", idx);
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(uri)
                        .header("content-type", "application/json")
                        .header("x-request-id", &rid)
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "case {} ({}) expected 400",
                idx,
                uri
            );
            assert_eq!(resp.headers().get("x-request-id").unwrap(), &rid);
            let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
            let err_json: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err_json["error"]["type"], "invalid_request_error");
            assert_eq!(err_json["error"]["code"], "context_length_exceeded");
        }
        assert_eq!(upstream_hits.load(Ordering::Relaxed), 0);
    }
}
