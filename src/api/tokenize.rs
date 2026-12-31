use crate::api::{
    api_error_from_engine, attach_request_headers, default_model_name, effective_max_model_len,
    extract_request_ids, normalize_upstream_error, resolve_model_target, send_with_failover,
    validate_common_sampling_for_endpoint, EndpointKind, OpenAiJson, RequestIds,
};
use crate::error::ApiError;
use crate::server::{AppState, ServerRuntime};
use axum::extract::{Extension, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

/// `#9`: `POST /tokenize`
pub async fn tokenize(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    OpenAiJson(payload): OpenAiJson<Value>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));

    if let Err(e) = validate_common_sampling_for_endpoint(
        &payload,
        false,
        EndpointKind::Tokenize,
        &ids.request_id,
    ) {
        return e.into_response();
    }
    let model = match resolve_model_target(
        &state,
        runtime.as_deref().map(Arc::as_ref),
        payload.get("model"),
        &ids.request_id,
    ) {
        Ok(m) => m.model_name,
        Err(e) => return e.into_response(),
    };

    let has_prompt = payload.get("prompt").map(|v| !v.is_null()).unwrap_or(false);
    let has_messages = payload.get("messages").map(|v| !v.is_null()).unwrap_or(false);
    if has_prompt == has_messages {
        return ApiError::bad_request(
            "Exactly one of 'prompt' or 'messages' must be provided (not both and not neither)",
        )
        .with_param(if has_prompt { "messages" } else { "prompt" })
        .with_code("invalid_request")
        .with_request_id(&ids.request_id)
        .into_response();
    }

    let (text, default_add_special) = if has_messages {
        let Some(arr) = payload.get("messages").and_then(|v| v.as_array()) else {
            return ApiError::bad_request("Parameter 'messages' must be a non-empty array")
                .with_param("messages")
                .with_code("invalid_type")
                .with_request_id(&ids.request_id)
                .into_response();
        };
        if arr.is_empty() {
            return ApiError::bad_request("Parameter 'messages' must not be empty")
                .with_param("messages")
                .with_code("invalid_value")
                .with_request_id(&ids.request_id)
                .into_response();
        }
        match state.chat_template.render_payload(&payload) {
            Ok(rendered) => (rendered.text, false),
            Err(e) => return e.with_request_id(&ids.request_id).into_response(),
        }
    } else {
        let Some(p) = payload.get("prompt").and_then(|v| v.as_str()) else {
            return ApiError::bad_request("Parameter 'prompt' must be a string")
                .with_param("prompt")
                .with_code("invalid_type")
                .with_request_id(&ids.request_id)
                .into_response();
        };
        (p.to_string(), true)
    };

    let add_special = payload
        .get("add_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(default_add_special);

    if let Some(ref eng) = state.inkling_engine {
        let max_len = effective_max_model_len(&state);
        return match eng.tokenize(&text, add_special) {
            Ok(tokens) => {
                let mut r = (
                    StatusCode::OK,
                    Json(json!({
                        "count": tokens.len(),
                        "max_model_len": max_len,
                        "tokens": tokens,
                    })),
                )
                    .into_response();
                attach_request_headers(r.headers_mut(), &ids);
                r
            }
            Err(e) => api_error_from_engine(&e, &ids.request_id).into_response(),
        };
    }

    // Proxy mode: render chat_template locally (so custom --chat-template applies!) and forward
    // as `{ model, prompt, add_special_tokens }` to upstream `/tokenize`.
    let proxy_body = json!({
        "model": model,
        "prompt": text,
        "add_special_tokens": add_special,
    });
    match send_with_failover(&state, None, "/tokenize", &proxy_body, &ids, None, None, None).await {
        Ok(outcome) => {
            let status = outcome.response.status();
            let req_timeout =
                std::time::Duration::from_secs(state.cfg.request_timeout_secs.max(1));
            let bytes = match tokio::time::timeout(req_timeout, outcome.response.bytes()).await {
                Ok(Ok(b)) => b,
                Ok(Err(e)) if e.is_timeout() => {
                    drop(outcome.backend_guard);
                    outcome.backend.record_failure().await;
                    return ApiError::gateway_timeout("Upstream response body timed out")
                        .with_request_id(&ids.request_id)
                        .into_response();
                }
                Ok(Err(e)) => {
                    drop(outcome.backend_guard);
                    outcome.backend.record_failure().await;
                    return ApiError::bad_gateway(e.to_string())
                        .with_request_id(&ids.request_id)
                        .into_response();
                }
                Err(_) => {
                    drop(outcome.backend_guard);
                    outcome.backend.record_failure().await;
                    return ApiError::gateway_timeout("Upstream response body timed out")
                        .with_request_id(&ids.request_id)
                        .into_response();
                }
            };
            drop(outcome.backend_guard);
            if !status.is_success() {
                return normalize_upstream_error(status, &bytes, &ids.request_id).into_response();
            }
            if let Ok(mut v) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(obj) = v.as_object_mut() {
                    if !obj.contains_key("count") {
                        if let Some(len) = obj.get("tokens").and_then(|t| t.as_array()).map(|a| a.len()) {
                            obj.insert("count".to_string(), json!(len));
                        }
                    }
                    if let Some(cfg_max) = state.cfg.max_model_len.filter(|&m| m > 0) {
                        let up_max = obj
                            .get("max_model_len")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize);
                        let clamped = up_max.map(|u| u.min(cfg_max)).unwrap_or(cfg_max);
                        obj.insert("max_model_len".to_string(), json!(clamped));
                    } else if !obj.contains_key("max_model_len") {
                        obj.insert(
                            "max_model_len".to_string(),
                            json!(effective_max_model_len(&state)),
                        );
                    }
                }
                let mut r = (status, Json(v)).into_response();
                attach_request_headers(r.headers_mut(), &ids);
                return r;
            }
            ApiError::bad_gateway("Invalid JSON from upstream /tokenize")
                .with_request_id(&ids.request_id)
                .into_response()
        }
        Err(err) => {
            let api_err = if err.is_timeout {
                ApiError::gateway_timeout(err.message)
            } else {
                ApiError::service_unavailable(err.message)
            };
            api_err.with_request_id(&ids.request_id).into_response()
        }
    }
}

/// `#10`: `POST /detokenize`
pub async fn detokenize(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    OpenAiJson(payload): OpenAiJson<Value>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));

    if let Err(e) = validate_common_sampling_for_endpoint(
        &payload,
        false,
        EndpointKind::Tokenize,
        &ids.request_id,
    ) {
        return e.into_response();
    }
    let model = match resolve_model_target(
        &state,
        runtime.as_deref().map(Arc::as_ref),
        payload.get("model"),
        &ids.request_id,
    ) {
        Ok(m) => m.model_name,
        Err(e) => return e.into_response(),
    };

    let Some(tokens_arr) = payload.get("tokens").and_then(|v| v.as_array()) else {
        return ApiError::bad_request("Parameter 'tokens' must be an array of integers")
            .with_param("tokens")
            .with_code("invalid_type")
            .with_request_id(&ids.request_id)
            .into_response();
    };

    if tokens_arr.is_empty() {
        let mut r = (StatusCode::OK, Json(json!({ "prompt": "" }))).into_response();
        attach_request_headers(r.headers_mut(), &ids);
        return r;
    }

    let mut token_ids = Vec::with_capacity(tokens_arr.len());
    for item in tokens_arr {
        let Some(n) = item.as_i64() else {
            return ApiError::bad_request("Parameter 'tokens' elements must be integers")
                .with_param("tokens")
                .with_code("invalid_type")
                .with_request_id(&ids.request_id)
                .into_response();
        };
        if n < 0 || n > u32::MAX as i64 {
            return ApiError::bad_request(format!(
                "Invalid token ID {} in 'tokens': must be >= 0",
                n
            ))
            .with_param("tokens")
            .with_code("invalid_value")
            .with_request_id(&ids.request_id)
            .into_response();
        }
        token_ids.push(n as u32);
    }

    let skip_special = payload
        .get("skip_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let spaces = payload
        .get("spaces_between_special_tokens")
        .and_then(|v| v.as_bool());
    let cleanup = payload
        .get("clean_up_tokenization_spaces")
        .and_then(|v| v.as_bool());

    if let Some(ref eng) = state.inkling_engine {
        return match eng.detokenize(&token_ids, skip_special, spaces, cleanup) {
            Ok(prompt) => {
                let mut r = (StatusCode::OK, Json(json!({ "prompt": prompt }))).into_response();
                attach_request_headers(r.headers_mut(), &ids);
                r
            }
            Err(e) => api_error_from_engine(&e, &ids.request_id).into_response(),
        };
    }

    let proxy_body = json!({
        "model": if model.is_empty() { default_model_name(&state) } else { model },
        "tokens": token_ids,
        "skip_special_tokens": skip_special,
        "spaces_between_special_tokens": spaces.unwrap_or(state.cfg.spaces_between_special_tokens),
        "clean_up_tokenization_spaces": cleanup.or(state.cfg.clean_up_tokenization_spaces),
    });
    match send_with_failover(
        &state,
        None,
        "/detokenize",
        &proxy_body,
        &ids,
        None,
        None,
        None,
    )
    .await
    {
        Ok(outcome) => {
            let status = outcome.response.status();
            let req_timeout =
                std::time::Duration::from_secs(state.cfg.request_timeout_secs.max(1));
            let bytes = match tokio::time::timeout(req_timeout, outcome.response.bytes()).await {
                Ok(Ok(b)) => b,
                Ok(Err(e)) if e.is_timeout() => {
                    drop(outcome.backend_guard);
                    outcome.backend.record_failure().await;
                    return ApiError::gateway_timeout("Upstream response body timed out")
                        .with_request_id(&ids.request_id)
                        .into_response();
                }
                Ok(Err(e)) => {
                    drop(outcome.backend_guard);
                    outcome.backend.record_failure().await;
                    return ApiError::bad_gateway(e.to_string())
                        .with_request_id(&ids.request_id)
                        .into_response();
                }
                Err(_) => {
                    drop(outcome.backend_guard);
                    outcome.backend.record_failure().await;
                    return ApiError::gateway_timeout("Upstream response body timed out")
                        .with_request_id(&ids.request_id)
                        .into_response();
                }
            };
            drop(outcome.backend_guard);
            if !status.is_success() {
                return normalize_upstream_error(status, &bytes, &ids.request_id).into_response();
            }
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                let mut r = (status, Json(v)).into_response();
                attach_request_headers(r.headers_mut(), &ids);
                return r;
            }
            ApiError::bad_gateway("Invalid JSON from upstream /detokenize")
                .with_request_id(&ids.request_id)
                .into_response()
        }
        Err(err) => {
            let api_err = if err.is_timeout {
                ApiError::gateway_timeout(err.message)
            } else {
                ApiError::service_unavailable(err.message)
            };
            api_err.with_request_id(&ids.request_id).into_response()
        }
    }
}
