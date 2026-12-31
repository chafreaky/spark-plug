use crate::api::{
    api_error_from_engine, attach_request_headers, extract_request_ids, normalize_upstream_error,
    send_with_failover, OpenAiJson, RequestIds,
};
use crate::error::ApiError;
use crate::inkling_engine::distributed::SleepLevel;
use crate::inkling_engine::lora::LoRAError;
use crate::server::{AppState, ServerRuntime};
use crate::tool_parser::{ReasoningParserRegistry, ToolParserRegistry};
use axum::body::{Body, Bytes};
use axum::extract::{Extension, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

async fn check_readiness(state: &AppState, runtime: Option<&ServerRuntime>) -> Result<(), &'static str> {
    if runtime
        .map(|r| r.draining.load(Ordering::Acquire))
        .unwrap_or(false)
    {
        return Err("draining");
    }
    if runtime
        .map(|r| r.sleeping.load(Ordering::Acquire))
        .unwrap_or(false)
        || state
            .inkling_engine
            .as_ref()
            .is_some_and(|eng| eng.is_sleeping())
    {
        return Err("sleeping");
    }
    if !runtime
        .map(|r| r.engine_healthy.load(Ordering::Acquire))
        .unwrap_or(true)
    {
        return Err("engine_unhealthy");
    }
    if let Some(ref eng) = state.inkling_engine {
        if !eng.check_health() {
            return Err("inkling_engine_unhealthy");
        }
    } else if !state.pool.any_healthy().await {
        return Err("no_healthy_backends");
    }

    if state.queue.kv_pressure() {
        return Err("kv_cache_saturated");
    }
    let running = state.queue.running_count();
    let waiting = state.queue.waiting_count();
    if running >= state.cfg.max_concurrency.max(1) && waiting >= state.cfg.max_queue_depth {
        return Err("saturated");
    }
    Ok(())
}

pub async fn health(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
) -> Response {
    let rid = ids
        .map(|Extension(i)| i.request_id)
        .unwrap_or_else(|| extract_request_ids(&headers).request_id);
    if let Some(ref eng) = state.inkling_engine {
        if !eng.check_health() {
            let reason = eng
                .dead_reason()
                .unwrap_or_else(|| "Inkling engine unhealthy".to_string());
            return ApiError::internal(reason)
                .with_request_id(&rid)
                .into_response();
        }
    }
    (
        StatusCode::OK,
        Json(json!({ "status": "ok", "service": "dactyl-serve" })),
    )
        .into_response()
}

pub async fn ready(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
) -> impl IntoResponse {
    match check_readiness(&state, runtime.as_deref().map(Arc::as_ref)).await {
        Ok(()) => (StatusCode::OK, Json(json!({ "ready": true }))),
        Err(reason) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "ready": false, "reason": reason })),
        ),
    }
}

/// `#282`: `GET /ping` & `POST /ping` returning 200 when healthy or 503 otherwise.
pub async fn ping(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
) -> Response {
    let rid = ids
        .map(|Extension(i)| i.request_id)
        .unwrap_or_else(|| extract_request_ids(&headers).request_id);
    match check_readiness(&state, runtime.as_deref().map(Arc::as_ref)).await {
        Ok(()) => (StatusCode::OK, Json(json!({ "status": "ok" }))).into_response(),
        Err(reason) => ApiError::service_unavailable(format!("Service is not ready: {}", reason))
            .with_request_id(&rid)
            .into_response(),
    }
}

/// `#13`: `GET /version`
pub async fn version() -> impl IntoResponse {
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "service": "dactyl-serve",
        "tool_call_parsers": ToolParserRegistry::list_supported(),
        "reasoning_parsers": ReasoningParserRegistry::list_supported(),
    }))
}

/// `#14`: `GET /load`
pub async fn load(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let in_flight = state
        .metrics
        .requests_in_flight
        .load(Ordering::Relaxed)
        .max(0) as usize;
    let queue_depth = state.queue.depth().await;
    if let Some(ref eng) = state.inkling_engine {
        let lm = eng.load_metrics();
        let load_val = lm.active_requests + lm.queued_requests + in_flight + queue_depth;
        Json(json!({
            "server_load_metrics": load_val,
            "in_flight": in_flight,
            "queue_depth": queue_depth,
            "elastic_data_parallel_size": state.elastic_dp_size.load(Ordering::Relaxed),
            "engine": lm,
        }))
    } else {
        Json(json!({
            "server_load_metrics": in_flight + queue_depth,
            "in_flight": in_flight,
            "queue_depth": queue_depth,
            "elastic_data_parallel_size": state.elastic_dp_size.load(Ordering::Relaxed),
        }))
    }
}

/// `#15`: `POST /scale_elastic_ep`
pub async fn scale_elastic_ep(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    OpenAiJson(payload): OpenAiJson<Value>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));

    let dp_val = match payload.get("new_data_parallel_size") {
        Some(Value::Number(n)) => n.as_i64(),
        _ => None,
    };
    let Some(dp) = dp_val.filter(|&v| v >= 1) else {
        return ApiError::bad_request(
            "Parameter 'new_data_parallel_size' must be an integer >= 1",
        )
        .with_param("new_data_parallel_size")
        .with_code("invalid_value")
        .with_request_id(&ids.request_id)
        .into_response();
    };
    let dp_usize = dp as usize;

    if let Some(ref eng) = state.inkling_engine {
        match eng.scale_elastic_ep(dp_usize).await {
            Ok(effective_dp) => {
                state
                    .elastic_dp_size
                    .store(effective_dp, Ordering::Relaxed);
                return (
                    StatusCode::OK,
                    Json(json!({
                        "status": "ok",
                        "new_data_parallel_size": effective_dp,
                    })),
                )
                    .into_response();
            }
            Err(e) => {
                return api_error_from_engine(&e, &ids.request_id).into_response();
            }
        }
    }

    if state.pool.any_healthy().await {
        match send_with_failover(
            &state,
            None,
            "/scale_elastic_ep",
            &payload,
            &ids,
            None,
            None,
            None,
        )
        .await
        {
            Ok(outcome) => {
                let status = outcome.response.status();
                let bytes = outcome.response.bytes().await.unwrap_or_default();
                drop(outcome.backend_guard);
                if status.is_success() {
                    let _ = state.pool.scale_elastic_dp(dp_usize).await;
                    if let Some(Extension(ref rt)) = runtime {
                        let _ = rt.elastic_coordinator.scale_dp(dp_usize);
                    }
                    state
                        .elastic_dp_size
                        .store(dp_usize, Ordering::Relaxed);
                    if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                        return (status, Json(v)).into_response();
                    }
                    return (
                        status,
                        Json(json!({
                            "status": "ok",
                            "new_data_parallel_size": dp_usize
                        })),
                    )
                        .into_response();
                }
                if status != StatusCode::NOT_FOUND {
                    return normalize_upstream_error(status, &bytes, &ids.request_id)
                        .into_response();
                }
            }
            Err(_) => {}
        }
    }

    let pool_report = match state.pool.scale_elastic_dp(dp_usize).await {
        Ok(rep) => Some(rep),
        Err(msg) => {
            return ApiError::bad_request(msg)
                .with_param("new_data_parallel_size")
                .with_code("invalid_value")
                .with_request_id(&ids.request_id)
                .into_response();
        }
    };
    if let Some(Extension(ref rt)) = runtime {
        if let Err(msg) = rt.elastic_coordinator.scale_dp(dp_usize) {
            return ApiError::bad_request(msg)
                .with_param("new_data_parallel_size")
                .with_code("invalid_value")
                .with_request_id(&ids.request_id)
                .into_response();
        }
    }
    state
        .elastic_dp_size
        .store(dp_usize, Ordering::Relaxed);
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "new_data_parallel_size": dp_usize,
            "effective_dp_size": pool_report.as_ref().map_or(dp_usize, |r| r.new_dp_size),
            "membership_version": pool_report.as_ref().map_or(0, |r| r.membership_version),
        })),
    )
        .into_response()
}

pub async fn metrics_handler(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
) -> impl IntoResponse {
    state.metrics.sync_queue_state(&state.queue);
    let mut lora_synced = false;
    if let Some(ref eng) = state.inkling_engine {
        let lm = eng.load_metrics();
        state.metrics.sync_engine_metrics(&lm);
        let snap = eng.lora_metrics();
        if snap.loaded_loras > 0
            || !snap.running_lora_adapters.is_empty()
            || !snap.waiting_lora_adapters.is_empty()
        {
            state.metrics.set_lora_requests_info_with_loaded(
                &snap.running_lora_adapters,
                &snap.waiting_lora_adapters,
                snap.max_lora,
                snap.loaded_loras > 0,
            );
            lora_synced = true;
        }
    } else if let Some(Extension(ref rt)) = runtime {
        if let Ok(guard) = rt.lora_manager.read() {
            let snap = guard.metrics_snapshot(&[], &[]);
            if snap.loaded_loras > 0 {
                state.metrics.set_lora_requests_info_with_loaded(
                    &snap.running_lora_adapters,
                    &snap.waiting_lora_adapters,
                    snap.max_lora,
                    true,
                );
                lora_synced = true;
            }
        }
    }
    if !lora_synced {
        if let Some(ref lora) = state.cfg.lora_adapter {
            state
                .metrics
                .set_lora_requests_info(&[lora.clone()], &[], 1);
        }
    }
    let mut backend_lines = state.pool.prometheus_lines().await;
    backend_lines.push_str(&state.kv_locality.prometheus_lines());
    let body = state.metrics.render_prometheus(&backend_lines);
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "application/openmetrics-text; version=1.0.0; charset=utf-8",
        )],
        body,
    )
}

/// `#305`: `POST /start_profile`
pub async fn start_profile(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    body: Bytes,
) -> Response {
    let rid = ids
        .map(|Extension(i)| i.request_id)
        .unwrap_or_else(|| extract_request_ids(&headers).request_id);
    let payload: Value = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body).unwrap_or_else(|_| json!({}))
    };
    let dir_opt = payload
        .get("profiler_dir")
        .or_else(|| payload.get("dir"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            state
                .cfg
                .profiler_dir
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        });

    if let Some(ref eng) = state.inkling_engine {
        match eng.start_profile_to_dir(dir_opt.as_deref()) {
            Ok(status) => {
                if let Some(Extension(ref rt)) = runtime {
                    rt.profiler_active.store(true, Ordering::Release);
                }
                return (StatusCode::OK, Json(status)).into_response();
            }
            Err(e) => return api_error_from_engine(&e, &rid).into_response(),
        }
    }
    if let Some(Extension(ref rt)) = runtime {
        rt.profiler_active.store(true, Ordering::Release);
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "started",
            "active": true,
            "profiler_dir": dir_opt.map(|p| p.display().to_string()),
        })),
    )
        .into_response()
}

/// `#305`: `POST /stop_profile`
pub async fn stop_profile(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    _body: Bytes,
) -> Response {
    let rid = ids
        .map(|Extension(i)| i.request_id)
        .unwrap_or_else(|| extract_request_ids(&headers).request_id);

    if let Some(ref eng) = state.inkling_engine {
        match eng.stop_profile() {
            Ok(status) => {
                if let Some(Extension(ref rt)) = runtime {
                    rt.profiler_active.store(false, Ordering::Release);
                }
                return (StatusCode::OK, Json(status)).into_response();
            }
            Err(e) => return api_error_from_engine(&e, &rid).into_response(),
        }
    }
    if let Some(Extension(ref rt)) = runtime {
        rt.profiler_active.store(false, Ordering::Release);
    }
    (
        StatusCode::OK,
        Json(json!({ "status": "stopped", "active": false })),
    )
        .into_response()
}

pub async fn cache_stats_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.kv_locality.stats().await)
}

/// `#91`: `POST /reset_prefix_cache`
/// Clears gateway `KvLocalityIndex` (emitting `AllBlocksCleared`) and fans out to healthy
/// upstream backends in proxy mode without disrupting active in-flight streams.
pub async fn reset_prefix_cache(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));

    let cleared_entries = state.kv_locality.clear().await;
    let mut cleared_blocks: usize = 0;
    if let Some(ref eng) = state.inkling_engine {
        match eng.reset_prefix_cache().await {
            Ok(n) => cleared_blocks = n,
            Err(e) => return api_error_from_engine(&e, &ids.request_id).into_response(),
        }
    }
    let mut backends_reset: usize = 0;
    let mut backends_skipped: usize = 0;
    let mut backend_errors: Vec<Value> = Vec::new();

    if state.inkling_engine.is_none() {
        let healthy = state.pool.healthy_backends().await;
        let timeout = Duration::from_secs(state.cfg.request_timeout_secs.clamp(1, 5));
        let futs = healthy.into_iter().map(|b| {
            let client = state.client.clone();
            let rid = ids.request_id.clone();
            async move {
                let url = format!("{}/reset_prefix_cache", b.url);
                let res = client
                    .post(&url)
                    .header("x-request-id", &rid)
                    .timeout(timeout)
                    .send()
                    .await;
                (b.url.clone(), res)
            }
        });
        for (url, res) in futures_util::future::join_all(futs).await {
            match res {
                Ok(resp) if resp.status().is_success() => {
                    backends_reset += 1;
                }
                Ok(resp)
                    if resp.status() == StatusCode::NOT_FOUND
                        || resp.status() == StatusCode::METHOD_NOT_ALLOWED =>
                {
                    backends_skipped += 1;
                }
                Ok(resp) => {
                    backend_errors.push(json!({
                        "backend": url,
                        "status": resp.status().as_u16(),
                    }));
                }
                Err(e) => {
                    backend_errors.push(json!({
                        "backend": url,
                        "error": e.to_string(),
                    }));
                }
            }
        }
    }

    let mut body = json!({
        "status": "ok",
        "cleared_entries": cleared_entries,
        "cleared_blocks": cleared_blocks,
        "backends_reset": backends_reset,
        "backends_skipped": backends_skipped,
    });
    if !backend_errors.is_empty() {
        body.as_object_mut()
            .unwrap()
            .insert("backend_errors".to_string(), Value::Array(backend_errors));
    }
    let mut r = (StatusCode::OK, Json(body)).into_response();
    attach_request_headers(r.headers_mut(), &ids);
    r
}

#[derive(Deserialize, Default)]
pub struct KvEventsQuery {
    pub since_seq: Option<u64>,
    pub limit: Option<usize>,
    pub stream: Option<bool>,
}

/// `#96`: `GET /v1/kv_events`
/// Returns an SSE stream when `Accept: text/event-stream` or `?stream=true`, else a JSON snapshot.
pub async fn kv_events(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    Query(q): Query<KvEventsQuery>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));

    let wants_sse = q.stream == Some(true)
        || headers
            .get(axum::http::header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .map(|a| a.to_ascii_lowercase().contains("text/event-stream"))
            .unwrap_or(false);
    let limit = q.limit.unwrap_or(100).clamp(1, 2048);

    if !wants_sse {
        let events = state.kv_locality.recent_events(q.since_seq, limit);
        let latest_seq = state.kv_locality.latest_event_seq();
        let mut r = (
            StatusCode::OK,
            Json(json!({
                "object": "list",
                "events": events,
                "count": events.len(),
                "latest_seq": latest_seq,
            })),
        )
            .into_response();
        attach_request_headers(r.headers_mut(), &ids);
        return r;
    }

    let mut rx = state.kv_locality.subscribe_events();
    let replay = state.kv_locality.recent_events(q.since_seq, limit);

    let sse_stream = async_stream::stream! {
        let mut last_seq = q.since_seq.unwrap_or(0);
        for ev in replay {
            if ev.seq > last_seq {
                last_seq = ev.seq;
            }
            if let Ok(line) = serde_json::to_string(&ev) {
                yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}\n\n", line)));
            }
        }
        loop {
            match rx.recv().await {
                Ok(ev) => {
                    if ev.seq > last_seq {
                        last_seq = ev.seq;
                        if let Ok(line) = serde_json::to_string(&ev) {
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}\n\n", line)));
                        }
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                    yield Ok::<Bytes, std::io::Error>(Bytes::from(format!(": lagged {}\n\n", skipped)));
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    };

    let mut r = Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(sse_stream))
        .unwrap();
    attach_request_headers(r.headers_mut(), &ids);
    r
}

pub async fn status_handler(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let backends = state.pool.statuses().await;
    let qd = state.queue.depth().await;
    let slo_met = state.metrics.ttft_slo_met.load(Ordering::Relaxed);
    let slo_missed = state.metrics.ttft_slo_missed.load(Ordering::Relaxed);
    let slo_total = slo_met + slo_missed;
    let slo_hit_rate = if slo_total > 0 {
        (slo_met as f64) / (slo_total as f64)
    } else {
        1.0
    };
    let (p50_ttft, p95_ttft, p99_ttft) = state.metrics.ttft_percentiles();
    Json(json!({
        "service": "dactyl-serve",
        "model": state.cfg.effective_model_name(),
        "lora_adapter": state.cfg.lora_adapter,
        "max_concurrency": state.cfg.max_concurrency,
        "in_flight": state.metrics.requests_in_flight.load(Ordering::Relaxed),
        "queue_depth": qd,
        "max_queue_depth": state.cfg.max_queue_depth,
        "ttft_slo_ms": state.cfg.ttft_slo_ms,
        "ttft_slo_met": slo_met,
        "ttft_slo_missed": slo_missed,
        "ttft_slo_hit_rate": slo_hit_rate,
        "ttft_p50_ms": p50_ttft,
        "ttft_p95_ms": p95_ttft,
        "ttft_p99_ms": p99_ttft,
        "backends": backends,
    }))
}

fn lora_error_to_api(err: &LoRAError, rid: &str) -> ApiError {
    let status = StatusCode::from_u16(err.http_status_code()).unwrap_or(StatusCode::BAD_REQUEST);
    let mut api = ApiError::new(status, err.error_type(), err.to_string()).with_request_id(rid);
    match err {
        LoRAError::NotFound(_) => {
            api = api.with_param("lora_name").with_code("lora_not_found");
        }
        LoRAError::Disabled(_) => {
            api = api.with_param("lora_name").with_code("lora_disabled");
        }
        LoRAError::InvalidConfig(_) | LoRAError::WeightLoad(_) => {
            api = api.with_param("lora_path").with_code("invalid_lora_adapter");
        }
        LoRAError::InvalidRequest(_) => {
            api = api.with_param("lora_name").with_code("invalid_request");
        }
        LoRAError::CacheExhausted(_) => {
            api = api.with_code("lora_cache_exhausted");
        }
    }
    api
}

fn sync_lora_metrics_snapshot(state: &AppState, runtime: Option<&ServerRuntime>) {
    if let Some(ref eng) = state.inkling_engine {
        let snap = eng.lora_metrics();
        state.metrics.set_lora_requests_info_with_loaded(
            &snap.running_lora_adapters,
            &snap.waiting_lora_adapters,
            snap.max_lora,
            snap.loaded_loras > 0,
        );
    } else if let Some(rt) = runtime {
        if let Ok(guard) = rt.lora_manager.read() {
            let snap = guard.metrics_snapshot(&[], &[]);
            state.metrics.set_lora_requests_info_with_loaded(
                &snap.running_lora_adapters,
                &snap.waiting_lora_adapters,
                snap.max_lora,
                snap.loaded_loras > 0,
            );
        }
    }
}

/// `#226`, `#229`: `POST /v1/load_lora_adapter`
pub async fn load_lora_adapter(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    OpenAiJson(payload): OpenAiJson<Value>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));
    let rt_opt = runtime.as_ref().map(|Extension(r)| r.as_ref());

    let allow_update = rt_opt
        .map(|r| r.allow_runtime_lora_updating)
        .unwrap_or(state.cfg.allow_runtime_lora_updating);
    if !allow_update {
        return ApiError::bad_request(
            "Runtime LoRA updating is disabled (allow_runtime_lora_updating=false)",
        )
        .with_param("lora_name")
        .with_code("runtime_lora_updating_disabled")
        .with_request_id(&ids.request_id)
        .into_response();
    }

    let Some(lora_name) = payload
        .get("lora_name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return ApiError::bad_request("Parameter 'lora_name' must be a non-empty string")
            .with_param("lora_name")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
    };
    let Some(lora_path) = payload
        .get("lora_path")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return ApiError::bad_request("Parameter 'lora_path' must be a non-empty string")
            .with_param("lora_path")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
    };
    let load_inplace = match payload.get("load_inplace") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return ApiError::bad_request("Parameter 'load_inplace' must be a boolean")
                .with_param("load_inplace")
                .with_code("invalid_type")
                .with_request_id(&ids.request_id)
                .into_response();
        }
    };

    if let Some(ref eng) = state.inkling_engine {
        return match eng.load_lora(lora_name, lora_path, load_inplace).await {
            Ok(res) => {
                sync_lora_metrics_snapshot(&state, rt_opt);
                (
                    StatusCode::OK,
                    Json(json!({
                        "status": "ok",
                        "message": format!("Success: LoRA adapter '{}' added successfully.", res.request.lora_name),
                        "lora_name": res.request.lora_name,
                        "lora_int_id": res.request.lora_int_id,
                        "lora_path": res.request.lora_path,
                        "invalidated_old_lora_int_id": res.invalidated_old_lora_int_id,
                    })),
                )
                    .into_response()
            }
            Err(e) => lora_error_to_api(&e, &ids.request_id).into_response(),
        };
    }

    if state.pool.any_healthy().await {
        if let Ok(outcome) = send_with_failover(
            &state,
            None,
            "/v1/load_lora_adapter",
            &payload,
            &ids,
            None,
            None,
            None,
        )
        .await
        {
            let status = outcome.response.status();
            let bytes = outcome.response.bytes().await.unwrap_or_default();
            drop(outcome.backend_guard);
            if status.is_success() {
                if let Some(rt) = rt_opt {
                    if let Ok(mut guard) = rt.lora_manager.write() {
                        let _ = guard.load_adapter(
                            lora_name,
                            std::path::Path::new(lora_path),
                            load_inplace,
                        );
                    }
                    sync_lora_metrics_snapshot(&state, Some(rt));
                }
                if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                    return (status, Json(v)).into_response();
                }
                return (
                    status,
                    Json(json!({
                        "status": "ok",
                        "message": format!("Success: LoRA adapter '{}' added successfully.", lora_name),
                        "lora_name": lora_name,
                        "lora_path": lora_path,
                    })),
                )
                    .into_response();
            }
            if status != StatusCode::NOT_FOUND {
                return normalize_upstream_error(status, &bytes, &ids.request_id).into_response();
            }
        }
    }

    let Some(rt) = rt_opt else {
        return ApiError::service_unavailable("LoRA manager unavailable")
            .with_request_id(&ids.request_id)
            .into_response();
    };
    let res = {
        let Ok(mut guard) = rt.lora_manager.write() else {
            return ApiError::internal("LoRAManager lock poisoned")
                .with_request_id(&ids.request_id)
                .into_response();
        };
        guard.load_adapter(lora_name, std::path::Path::new(lora_path), load_inplace)
    };
    match res {
        Ok(loaded) => {
            sync_lora_metrics_snapshot(&state, Some(rt));
            (
                StatusCode::OK,
                Json(json!({
                    "status": "ok",
                    "message": format!("Success: LoRA adapter '{}' added successfully.", loaded.request.lora_name),
                    "lora_name": loaded.request.lora_name,
                    "lora_int_id": loaded.request.lora_int_id,
                    "lora_path": loaded.request.lora_path,
                    "invalidated_old_lora_int_id": loaded.invalidated_old_lora_int_id,
                })),
            )
                .into_response()
        }
        Err(e) => lora_error_to_api(&e, &ids.request_id).into_response(),
    }
}

/// `#226`: `POST /v1/unload_lora_adapter`
pub async fn unload_lora_adapter(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    OpenAiJson(payload): OpenAiJson<Value>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));
    let rt_opt = runtime.as_ref().map(|Extension(r)| r.as_ref());

    let allow_update = rt_opt
        .map(|r| r.allow_runtime_lora_updating)
        .unwrap_or(state.cfg.allow_runtime_lora_updating);
    if !allow_update {
        return ApiError::bad_request(
            "Runtime LoRA updating is disabled (allow_runtime_lora_updating=false)",
        )
        .with_param("lora_name")
        .with_code("runtime_lora_updating_disabled")
        .with_request_id(&ids.request_id)
        .into_response();
    }

    let Some(lora_name) = payload
        .get("lora_name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return ApiError::bad_request("Parameter 'lora_name' must be a non-empty string")
            .with_param("lora_name")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
    };

    if let Some(ref eng) = state.inkling_engine {
        return match eng.unload_lora(lora_name).await {
            Ok(old_id) => {
                sync_lora_metrics_snapshot(&state, rt_opt);
                (
                    StatusCode::OK,
                    Json(json!({
                        "status": "ok",
                        "message": format!("Success: LoRA adapter '{}' removed successfully.", lora_name),
                        "lora_name": lora_name,
                        "lora_int_id": old_id,
                    })),
                )
                    .into_response()
            }
            Err(e) => lora_error_to_api(&e, &ids.request_id).into_response(),
        };
    }

    if state.pool.any_healthy().await {
        if let Ok(outcome) = send_with_failover(
            &state,
            None,
            "/v1/unload_lora_adapter",
            &payload,
            &ids,
            None,
            None,
            None,
        )
        .await
        {
            let status = outcome.response.status();
            let bytes = outcome.response.bytes().await.unwrap_or_default();
            drop(outcome.backend_guard);
            if status.is_success() {
                if let Some(rt) = rt_opt {
                    if let Ok(mut guard) = rt.lora_manager.write() {
                        let _ = guard.unload_adapter(lora_name);
                    }
                    sync_lora_metrics_snapshot(&state, Some(rt));
                }
                if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                    return (status, Json(v)).into_response();
                }
                return (
                    status,
                    Json(json!({
                        "status": "ok",
                        "message": format!("Success: LoRA adapter '{}' removed successfully.", lora_name),
                        "lora_name": lora_name,
                    })),
                )
                    .into_response();
            }
            if status != StatusCode::NOT_FOUND {
                return normalize_upstream_error(status, &bytes, &ids.request_id).into_response();
            }
        }
    }

    let Some(rt) = rt_opt else {
        return ApiError::service_unavailable("LoRA manager unavailable")
            .with_request_id(&ids.request_id)
            .into_response();
    };
    let res = {
        let Ok(mut guard) = rt.lora_manager.write() else {
            return ApiError::internal("LoRAManager lock poisoned")
                .with_request_id(&ids.request_id)
                .into_response();
        };
        guard.unload_adapter(lora_name)
    };
    match res {
        Ok(old_id) => {
            sync_lora_metrics_snapshot(&state, Some(rt));
            (
                StatusCode::OK,
                Json(json!({
                    "status": "ok",
                    "message": format!("Success: LoRA adapter '{}' removed successfully.", lora_name),
                    "lora_name": lora_name,
                    "lora_int_id": old_id,
                })),
            )
                .into_response()
        }
        Err(e) => lora_error_to_api(&e, &ids.request_id).into_response(),
    }
}

/// `#220`: `POST /sleep` (`?level=1|2` and/or JSON `{"level": 1|2}`)
pub async fn sleep(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    Query(query): Query<std::collections::HashMap<String, String>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    body: Bytes,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));
    let rt_opt = runtime.as_ref().map(|Extension(r)| r.as_ref());
    let sleep_enabled = state
        .inkling_engine
        .as_ref()
        .map(|e| e.sleep_mode_enabled())
        .unwrap_or_else(|| {
            rt_opt
                .map(|rt| rt.enable_sleep_mode)
                .unwrap_or(state.cfg.enable_sleep_mode)
        });
    if !sleep_enabled {
        return ApiError::bad_request(
            "Sleep mode is disabled; start the server with --enable-sleep-mode to use /sleep",
        )
        .with_code("sleep_mode_disabled")
        .with_request_id(&ids.request_id)
        .into_response();
    }

    let mut query_level: Option<u8> = None;
    if let Some(raw_lvl) = query.get("level") {
        let parsed = raw_lvl.trim().parse::<u64>().ok();
        let Some(v) = parsed.filter(|&v| v <= u8::MAX as u64) else {
            return ApiError::bad_request(format!(
                "Invalid sleep level '{}': expected 1 or 2",
                raw_lvl
            ))
            .with_param("level")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
        };
        query_level = Some(v as u8);
    }
    let mut body_level: Option<u8> = None;
    if !body.is_empty() {
        let parsed: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return ApiError::bad_request(format!("Invalid JSON body: {}", e))
                    .with_code("invalid_json")
                    .with_request_id(&ids.request_id)
                    .into_response();
            }
        };
        if let Some(lvl_val) = parsed.get("level") {
            if !lvl_val.is_null() {
                let Some(n) = lvl_val.as_i64().filter(|&n| n >= 0 && n <= u8::MAX as i64) else {
                    return ApiError::bad_request(
                        "Invalid sleep 'level': expected integer 1 or 2",
                    )
                    .with_param("level")
                    .with_code("invalid_value")
                    .with_request_id(&ids.request_id)
                    .into_response();
                };
                body_level = Some(n as u8);
            }
        }
    }
    if let (Some(ql), Some(bl)) = (query_level, body_level) {
        if ql != bl {
            return ApiError::bad_request(
                "Query 'level' and JSON body 'level' do not match",
            )
            .with_param("level")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
        }
    }
    let level_u8 = body_level.or(query_level);
    let level = match SleepLevel::from_u8(level_u8.unwrap_or(1)) {
        Ok(l) => l,
        Err(msg) => {
            return ApiError::bad_request(msg)
                .with_param("level")
                .with_code("invalid_value")
                .with_request_id(&ids.request_id)
                .into_response();
        }
    };

    if let Some(ref eng) = state.inkling_engine {
        return match eng.sleep(level).await {
            Ok(rep) => {
                if let Some(rt) = rt_opt {
                    rt.sleeping.store(true, Ordering::Release);
                    rt.sleep_level.store(level.as_u8(), Ordering::Release);
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "status": "ok",
                        "is_sleeping": true,
                        "level": level.as_u8(),
                        "unmapped_bytes": rep.unmapped_bytes,
                        "offloaded_bytes": rep.offloaded_bytes,
                        "discarded_bytes": rep.discarded_bytes,
                    })),
                )
                    .into_response()
            }
            Err(e) => api_error_from_engine(&e, &ids.request_id).into_response(),
        };
    }

    if let Some(rt) = rt_opt {
        if rt.sleeping.load(Ordering::Acquire)
            && rt.sleep_level.load(Ordering::Acquire) == 2
            && level == SleepLevel::Level1
        {
            return ApiError::bad_request(
                "cannot transition from SleepLevel::Level2 to Level1 while sleeping; call POST /wake_up first",
            )
            .with_param("level")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
        }
        rt.sleeping.store(true, Ordering::Release);
        rt.sleep_level.store(level.as_u8(), Ordering::Release);
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "is_sleeping": true,
            "level": level.as_u8(),
        })),
    )
        .into_response()
}

/// `#220`: `POST /wake_up`
pub async fn wake_up(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    Query(query): Query<std::collections::HashMap<String, String>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    body: Bytes,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));
    let rt_opt = runtime.as_ref().map(|Extension(r)| r.as_ref());

    let mut tags: Vec<String> = Vec::new();
    if let Some(raw_tags) = query.get("tags") {
        tags.extend(
            raw_tags
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string),
        );
    }
    if !body.is_empty() {
        let parsed: Value = match serde_json::from_slice(&body) {
            Ok(v) => v,
            Err(e) => {
                return ApiError::bad_request(format!("Invalid JSON body: {}", e))
                    .with_code("invalid_json")
                    .with_request_id(&ids.request_id)
                    .into_response();
            }
        };
        if let Some(arr) = parsed.get("tags").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    tags.push(s.to_string());
                }
            }
        }
    }

    if let Some(ref eng) = state.inkling_engine {
        return match eng.wake_up(tags).await {
            Ok(rep) => {
                if let Some(rt) = rt_opt {
                    rt.sleeping.store(false, Ordering::Release);
                    rt.sleep_level.store(0, Ordering::Release);
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "status": "ok",
                        "is_sleeping": false,
                        "remapped_bytes": rep.remapped_bytes,
                        "restored_bytes": rep.restored_bytes,
                        "preserved_vaddrs": rep.preserved_vaddrs,
                    })),
                )
                    .into_response()
            }
            Err(e) => api_error_from_engine(&e, &ids.request_id).into_response(),
        };
    }

    if let Some(rt) = rt_opt {
        rt.sleeping.store(false, Ordering::Release);
        rt.sleep_level.store(0, Ordering::Release);
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "is_sleeping": false,
        })),
    )
        .into_response()
}

/// `#220`: `GET /is_sleeping`
pub async fn is_sleeping(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
) -> impl IntoResponse {
    let sleeping = if let Some(ref eng) = state.inkling_engine {
        eng.is_sleeping()
    } else {
        runtime
            .as_ref()
            .map(|Extension(rt)| rt.sleeping.load(Ordering::Acquire))
            .unwrap_or(false)
    };
    Json(json!({ "is_sleeping": sleeping }))
}

/// `#221`: `POST /collective_rpc`
pub async fn collective_rpc(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    OpenAiJson(payload): OpenAiJson<Value>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));
    let rt_opt = runtime.as_ref().map(|Extension(r)| r.as_ref());

    let Some(method) = payload.get("method").and_then(|v| v.as_str()) else {
        return ApiError::bad_request("Parameter 'method' must be a non-empty string")
            .with_param("method")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
    };
    let trimmed_method = method.trim();
    if trimmed_method.is_empty() {
        return ApiError::bad_request("Parameter 'method' must not be empty")
            .with_param("method")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
    }
    if trimmed_method == "sleep" {
        let sleep_enabled = state
            .inkling_engine
            .as_ref()
            .map(|e| e.sleep_mode_enabled())
            .unwrap_or_else(|| {
                rt_opt
                    .map(|rt| rt.enable_sleep_mode)
                    .unwrap_or(state.cfg.enable_sleep_mode)
            });
        if !sleep_enabled {
            return ApiError::bad_request(
                "Sleep mode is disabled; start the server with --enable-sleep-mode to use sleep",
            )
            .with_code("sleep_mode_disabled")
            .with_request_id(&ids.request_id)
            .into_response();
        }
    }
    let args = match payload.get("args") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => arr.clone(),
        Some(_) => {
            return ApiError::bad_request("Parameter 'args' must be an array")
                .with_param("args")
                .with_code("invalid_type")
                .with_request_id(&ids.request_id)
                .into_response();
        }
    };
    let kwargs = match payload.get("kwargs") {
        None | Some(Value::Null) => serde_json::Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            return ApiError::bad_request("Parameter 'kwargs' must be an object")
                .with_param("kwargs")
                .with_code("invalid_type")
                .with_request_id(&ids.request_id)
                .into_response();
        }
    };

    if let Some(ref eng) = state.inkling_engine {
        return match eng.collective_rpc(trimmed_method, args, kwargs).await {
            Ok(res) => {
                if let Some(rt) = rt_opt {
                    rt.sleeping.store(eng.is_sleeping(), Ordering::Release);
                    rt.sleep_level.store(
                        eng.sleep_level().map_or(0, |l| l.as_u8()),
                        Ordering::Release,
                    );
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "status": "ok",
                        "method": res.method,
                        "world_size": res.world_size,
                        "results": res.results,
                    })),
                )
                    .into_response()
            }
            Err(e) => api_error_from_engine(&e, &ids.request_id).into_response(),
        };
    }

    if state.pool.any_healthy().await {
        if let Ok(outcome) = send_with_failover(
            &state,
            None,
            "/collective_rpc",
            &payload,
            &ids,
            None,
            None,
            None,
        )
        .await
        {
            let status = outcome.response.status();
            let bytes = outcome.response.bytes().await.unwrap_or_default();
            drop(outcome.backend_guard);
            if status.is_success() {
                if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                    return (status, Json(v)).into_response();
                }
                return (
                    status,
                    Json(json!({ "status": "ok", "method": trimmed_method, "results": [] })),
                )
                    .into_response();
            }
            if status != StatusCode::NOT_FOUND {
                return normalize_upstream_error(status, &bytes, &ids.request_id).into_response();
            }
        }
    }

    let Some(rt) = rt_opt else {
        return ApiError::service_unavailable("CollectiveRpcDispatcher unavailable")
            .with_request_id(&ids.request_id)
            .into_response();
    };
    match rt.collective_rpc.dispatch(trimmed_method, args, kwargs) {
        Ok(res) => (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "method": res.method,
                "world_size": res.world_size,
                "results": res.results,
            })),
        )
            .into_response(),
        Err(e) => api_error_from_engine(&e, &ids.request_id).into_response(),
    }
}
