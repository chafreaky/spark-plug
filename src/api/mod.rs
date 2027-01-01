pub mod admin;
pub mod chat;
pub mod completions;
pub mod models;
pub mod tokenize;

use crate::backend::{Backend, BackendInFlightGuard};
use crate::error::{ApiError, ErrorResponse};
use crate::inkling_engine::detokenizer::StopReason;
use crate::inkling_engine::runner::{
    DecodedPromptLogprobEntry, DecodedTokenLogprob, EngineGenerateResult, EngineInput,
    EngineSamplingParams, EngineTimingSummary, InklingNativeEngine,
};
use crate::inkling_engine::vision::{
    decode_and_validate_image, decode_data_image_uri, fetch_image_bytes_ssrf_safe, MmItemSpec,
    MmLimitConfig, PreprocessedImage, VisionFetchConfig,
};
use crate::inkling_engine::EngineError;
use crate::queue::{Priority, QueueError, SlotGuard};
use crate::security::MediaUrlValidator;
use crate::server::{AppState, GuardedStream, InFlightGuard, ServerRuntime};
use crate::tool_parser::{ReasoningParserRegistry, ToolParserRegistry};
use axum::body::{Body, Bytes};
use axum::extract::FromRequest;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use chrono::Utc;
use futures_util::StreamExt;
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tracing::{error, info, warn};
use uuid::Uuid;

#[derive(Clone, Debug)]
pub struct RequestIds {
    pub request_id: String,
    pub trace_id: String,
}

pub(crate) fn extract_request_ids(headers: &HeaderMap) -> RequestIds {
    let req_hdr = headers
        .get("x-request-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let trace_hdr = headers
        .get("x-trace-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);

    let request_id = req_hdr
        .clone()
        .or_else(|| trace_hdr.clone())
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let trace_id = trace_hdr.unwrap_or_else(|| request_id.clone());

    RequestIds {
        request_id,
        trace_id,
    }
}

pub(crate) fn attach_request_headers(headers: &mut HeaderMap, ids: &RequestIds) {
    if let Ok(hv) = HeaderValue::from_str(&ids.request_id) {
        headers.insert("x-request-id", hv);
    }
    if let Ok(hv) = HeaderValue::from_str(&ids.trace_id) {
        headers.insert("x-trace-id", hv);
    }
}

/// JSON body extractor returning OpenAI-formatted `ApiError` responses on malformed JSON,
/// invalid types, or payload size rejections (`#46`).
pub struct OpenAiJson<T>(pub T);

#[axum::async_trait]
impl<S, T> FromRequest<S> for OpenAiJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = ApiError;

    async fn from_request(req: Request<Body>, state: &S) -> Result<Self, Self::Rejection> {
        let ids = req
            .extensions()
            .get::<RequestIds>()
            .cloned()
            .unwrap_or_else(|| extract_request_ids(req.headers()));
        let bytes = match Bytes::from_request(req, state).await {
            Ok(b) => b,
            Err(rej) => {
                let status = rej.status();
                let api_err = if status == StatusCode::PAYLOAD_TOO_LARGE {
                    ApiError::payload_too_large(rej.body_text())
                } else {
                    ApiError::bad_request(rej.body_text()).with_code("invalid_request")
                };
                return Err(api_err.with_request_id(&ids.request_id));
            }
        };
        if bytes.is_empty() {
            return Err(ApiError::bad_request("Request body must not be empty")
                .with_code("invalid_json")
                .with_request_id(&ids.request_id));
        }
        serde_json::from_slice::<T>(&bytes)
            .map(OpenAiJson)
            .map_err(|e| ApiError::from(e).with_request_id(&ids.request_id))
    }
}

pub(crate) fn api_error_from_engine(err: &EngineError, rid: &str) -> ApiError {
    api_error_from_engine_with_param(err, "messages", rid)
}

pub(crate) fn api_error_from_engine_with_param(
    err: &EngineError,
    default_param: &str,
    rid: &str,
) -> ApiError {
    let api = match err {
        EngineError::PromptTooLong { .. } => ApiError::bad_request(err.to_string())
            .with_code("context_length_exceeded")
            .with_param(default_param),
        EngineError::InvalidRequest {
            param,
            code,
            message,
        } => {
            let mut a = ApiError::bad_request(message.clone());
            if let Some(p) = param {
                a = a.with_param(p.clone());
            }
            if let Some(c) = code {
                a = a.with_code(c.clone());
            }
            a
        }
        EngineError::NotFound { message } => ApiError::not_found(message.clone()),
        EngineError::RateLimited { message } => ApiError::too_many_requests(message.clone()),
        EngineError::Timeout { message } => ApiError::gateway_timeout(message.clone()),
        EngineError::Unavailable { message } => ApiError::service_unavailable(message.clone()),
        EngineError::InternalCudaError { message } => ApiError::internal(message.clone()),
    };
    api.with_request_id(rid)
}

pub(crate) fn api_error_from_boxed(
    err: &(dyn std::error::Error + Send + Sync + 'static),
    rid: &str,
) -> ApiError {
    if let Some(ee) = err.downcast_ref::<EngineError>() {
        return api_error_from_engine(ee, rid);
    }
    ApiError::classify_engine_error(&err.to_string()).with_request_id(rid)
}

pub(crate) fn normalize_upstream_error(status: StatusCode, body: &[u8], rid: &str) -> ApiError {
    if let Ok(parsed) = serde_json::from_slice::<ErrorResponse>(body) {
        return ApiError {
            status,
            body: parsed,
            request_id: if rid.is_empty() {
                None
            } else {
                Some(rid.to_string())
            },
        };
    }
    let msg = if let Ok(v) = serde_json::from_slice::<Value>(body) {
        v.pointer("/error/message")
            .or_else(|| v.get("error"))
            .or_else(|| v.get("message"))
            .or_else(|| v.get("detail"))
            .and_then(|x| x.as_str())
            .map(ToString::to_string)
            .unwrap_or_else(|| v.to_string())
    } else {
        let raw = String::from_utf8_lossy(body).trim().to_string();
        if raw.is_empty() {
            format!("Upstream returned HTTP {}", status.as_u16())
        } else {
            raw
        }
    };
    let err_type = if status == StatusCode::NOT_FOUND {
        "not_found_error"
    } else if status == StatusCode::TOO_MANY_REQUESTS {
        "rate_limit_error"
    } else if status == StatusCode::UNAUTHORIZED {
        "authentication_error"
    } else if status == StatusCode::UNPROCESSABLE_ENTITY {
        "unprocessable_entity_error"
    } else if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    ApiError::new(status, err_type, msg).with_request_id(rid)
}

pub(crate) fn default_model_name(state: &AppState) -> String {
    state
        .cfg
        .lora_adapter
        .clone()
        .unwrap_or_else(|| state.cfg.effective_model_name().to_string())
}

/// Validate any media/image URLs inside a request JSON payload against SSRF (#300).
pub(crate) async fn validate_request_media_urls(
    state: &AppState,
    runtime: Option<&ServerRuntime>,
    payload: &Value,
    rid: &str,
) -> Result<(), ApiError> {
    let urls = crate::security::extract_media_urls_from_json(payload);
    if urls.is_empty() {
        return Ok(());
    }
    let fallback;
    let validator = match runtime {
        Some(rt) => rt.media_validator.as_ref(),
        None => {
            fallback = MediaUrlValidator::from_config(&state.cfg);
            &fallback
        }
    };
    for raw in urls {
        validator.validate_media_url_async(&raw).await.map_err(|e| {
            ApiError::bad_request(e)
                .with_param("messages")
                .with_code("invalid_media_url")
                .with_request_id(rid)
        })?;
    }
    Ok(())
}

/// Validated image part extracted from `/v1/chat/completions`, `/v1/messages`, or `/v1/responses` (#240, #246).
#[derive(Debug, Clone)]
pub(crate) struct ValidatedImagePart {
    pub preprocessed: Option<Arc<PreprocessedImage>>,
}

fn extract_responses_image_url(obj: &serde_json::Map<String, Value>) -> Option<String> {
    if let Some(iv) = obj.get("image_url") {
        if let Some(s) = iv.as_str() {
            let t = s.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        } else if let Some(u) = iv.get("url").and_then(|v| v.as_str()) {
            let t = u.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    if let Some(u) = obj.get("url").and_then(|v| v.as_str()) {
        let t = u.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    None
}

/// Strict multimodal content-part schema validation, `--limit-mm-per-prompt` enforcement,
/// inline `data:` URI image decode, and (in native mode) SSRF-safe fetch + AnyRes caching (#240, #245, #246).
///
/// MUST run immediately after `validate_request_media_urls` so SSRF URLs fail first with `invalid_media_url`.
pub(crate) async fn validate_and_extract_multimodal_parts(
    state: &AppState,
    runtime: Option<&ServerRuntime>,
    payload: &Value,
    endpoint: EndpointKind,
    rid: &str,
) -> Result<Vec<ValidatedImagePart>, ApiError> {
    let param = match endpoint {
        EndpointKind::Responses => "input",
        _ => "messages",
    };

    let mut raw_images: Vec<(String, Option<String>)> = Vec::new();

    match endpoint {
        EndpointKind::Chat => {
            if let Some(msgs) = payload.get("messages").and_then(|v| v.as_array()) {
                for (midx, msg) in msgs.iter().enumerate() {
                    let Some(content) = msg.get("content") else {
                        continue;
                    };
                    match content {
                        Value::Null | Value::String(_) => {}
                        Value::Array(parts) => {
                            for (pidx, part) in parts.iter().enumerate() {
                                match part {
                                    Value::String(_) => {}
                                    Value::Object(obj) => {
                                        let ptype = obj
                                            .get("type")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        match ptype {
                                            "text" => {
                                                if obj.get("text").and_then(|v| v.as_str()).is_none()
                                                {
                                                    return Err(ApiError::bad_request(format!(
                                                        "messages[{}].content[{}].text must be a string",
                                                        midx, pidx
                                                    ))
                                                    .with_param("messages")
                                                    .with_code("invalid_value")
                                                    .with_request_id(rid));
                                                }
                                            }
                                            "image_url" => {
                                                let img_obj = obj
                                                    .get("image_url")
                                                    .and_then(|v| v.as_object())
                                                    .ok_or_else(|| {
                                                        ApiError::bad_request(format!(
                                                            "messages[{}].content[{}].image_url must be an object",
                                                            midx, pidx
                                                        ))
                                                        .with_param("messages")
                                                        .with_code("invalid_value")
                                                        .with_request_id(rid)
                                                    })?;
                                                let url = img_obj
                                                    .get("url")
                                                    .and_then(|v| v.as_str())
                                                    .map(str::trim)
                                                    .filter(|s| !s.is_empty())
                                                    .ok_or_else(|| {
                                                        ApiError::bad_request(format!(
                                                            "messages[{}].content[{}].image_url.url must be a non-empty string",
                                                            midx, pidx
                                                        ))
                                                        .with_param("messages")
                                                        .with_code("invalid_value")
                                                        .with_request_id(rid)
                                                    })?;
                                                let detail = match img_obj.get("detail") {
                                                    None | Some(Value::Null) => None,
                                                    Some(Value::String(d))
                                                        if matches!(
                                                            d.as_str(),
                                                            "auto" | "low" | "high"
                                                        ) =>
                                                    {
                                                        Some(d.clone())
                                                    }
                                                    _ => {
                                                        return Err(ApiError::bad_request(format!(
                                                            "messages[{}].content[{}].image_url.detail must be 'auto', 'low', or 'high'",
                                                            midx, pidx
                                                        ))
                                                        .with_param("messages")
                                                        .with_code("invalid_value")
                                                        .with_request_id(rid));
                                                    }
                                                };
                                                raw_images.push((url.to_string(), detail));
                                            }
                                            other => {
                                                return Err(ApiError::bad_request(format!(
                                                    "Unsupported content part type '{}' in messages[{}].content[{}]: only 'text' and 'image_url' are supported",
                                                    other, midx, pidx
                                                ))
                                                .with_param("messages")
                                                .with_code("unsupported_content_type")
                                                .with_request_id(rid));
                                            }
                                        }
                                    }
                                    _ => {
                                        return Err(ApiError::bad_request(format!(
                                            "messages[{}].content[{}] must be a string or content-part object",
                                            midx, pidx
                                        ))
                                        .with_param("messages")
                                        .with_code("invalid_type")
                                        .with_request_id(rid));
                                    }
                                }
                            }
                        }
                        _ => {
                            return Err(ApiError::bad_request(format!(
                                "messages[{}].content must be a string, array, or null",
                                midx
                            ))
                            .with_param("messages")
                            .with_code("invalid_type")
                            .with_request_id(rid));
                        }
                    }
                }
            }
        }
        EndpointKind::Messages => {
            if let Some(msgs) = payload.get("messages").and_then(|v| v.as_array()) {
                for (midx, msg) in msgs.iter().enumerate() {
                    let Some(content) = msg.get("content") else {
                        continue;
                    };
                    match content {
                        Value::Null | Value::String(_) => {}
                        Value::Array(blocks) => {
                            for (bidx, block) in blocks.iter().enumerate() {
                                let obj = block.as_object().ok_or_else(|| {
                                    ApiError::bad_request(format!(
                                        "messages[{}].content[{}] must be an object",
                                        midx, bidx
                                    ))
                                    .with_param("messages")
                                    .with_code("invalid_type")
                                    .with_request_id(rid)
                                })?;
                                let btype = obj
                                    .get("type")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("");
                                match btype {
                                    "text" => {
                                        if obj.get("text").and_then(|v| v.as_str()).is_none() {
                                            return Err(ApiError::bad_request(format!(
                                                "messages[{}].content[{}].text must be a string",
                                                midx, bidx
                                            ))
                                            .with_param("messages")
                                            .with_code("invalid_value")
                                            .with_request_id(rid));
                                        }
                                    }
                                    "thinking"
                                    | "redacted_thinking"
                                    | "tool_use"
                                    | "tool_result" => {}
                                    "image" => {
                                        let src = obj
                                            .get("source")
                                            .and_then(|v| v.as_object())
                                            .ok_or_else(|| {
                                                ApiError::bad_request(format!(
                                                    "messages[{}].content[{}].source must be an object",
                                                    midx, bidx
                                                ))
                                                .with_param("messages")
                                                .with_code("invalid_value")
                                                .with_request_id(rid)
                                            })?;
                                        let stype = src
                                            .get("type")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        match stype {
                                            "base64" => {
                                                let media_type = src
                                                    .get("media_type")
                                                    .and_then(|v| v.as_str())
                                                    .map(str::trim)
                                                    .unwrap_or("");
                                                if !media_type
                                                    .to_ascii_lowercase()
                                                    .starts_with("image/")
                                                {
                                                    return Err(ApiError::bad_request(format!(
                                                        "messages[{}].content[{}].source.media_type '{}' must be image/*",
                                                        midx, bidx, media_type
                                                    ))
                                                    .with_param("messages")
                                                    .with_code("invalid_image")
                                                    .with_request_id(rid));
                                                }
                                                let data = src
                                                    .get("data")
                                                    .and_then(|v| v.as_str())
                                                    .map(str::trim)
                                                    .filter(|s| !s.is_empty())
                                                    .ok_or_else(|| {
                                                        ApiError::bad_request(format!(
                                                            "messages[{}].content[{}].source.data must be non-empty",
                                                            midx, bidx
                                                        ))
                                                        .with_param("messages")
                                                        .with_code("invalid_image")
                                                        .with_request_id(rid)
                                                    })?;
                                                raw_images.push((
                                                    format!(
                                                        "data:{};base64,{}",
                                                        media_type, data
                                                    ),
                                                    None,
                                                ));
                                            }
                                            "url" => {
                                                let url = src
                                                    .get("url")
                                                    .and_then(|v| v.as_str())
                                                    .map(str::trim)
                                                    .filter(|s| !s.is_empty())
                                                    .ok_or_else(|| {
                                                        ApiError::bad_request(format!(
                                                            "messages[{}].content[{}].source.url must be non-empty",
                                                            midx, bidx
                                                        ))
                                                        .with_param("messages")
                                                        .with_code("invalid_value")
                                                        .with_request_id(rid)
                                                    })?;
                                                raw_images.push((url.to_string(), None));
                                            }
                                            other => {
                                                return Err(ApiError::bad_request(format!(
                                                    "Unsupported image source type '{}' in messages[{}].content[{}]",
                                                    other, midx, bidx
                                                ))
                                                .with_param("messages")
                                                .with_code("invalid_value")
                                                .with_request_id(rid));
                                            }
                                        }
                                    }
                                    other => {
                                        return Err(ApiError::bad_request(format!(
                                            "Unsupported content block type '{}' in messages[{}].content[{}]",
                                            other, midx, bidx
                                        ))
                                        .with_param("messages")
                                        .with_code("unsupported_content_type")
                                        .with_request_id(rid));
                                    }
                                }
                            }
                        }
                        _ => {
                            return Err(ApiError::bad_request(format!(
                                "messages[{}].content must be a string, array, or null",
                                midx
                            ))
                            .with_param("messages")
                            .with_code("invalid_type")
                            .with_request_id(rid));
                        }
                    }
                }
            }
        }
        EndpointKind::Responses => {
            if let Some(Value::Array(items)) = payload.get("input") {
                for (iidx, item) in items.iter().enumerate() {
                    if item.is_string() {
                        continue;
                    }
                    let obj = item.as_object().ok_or_else(|| {
                        ApiError::bad_request(format!(
                            "input[{}] must be a string or item object",
                            iidx
                        ))
                        .with_param("input")
                        .with_code("invalid_type")
                        .with_request_id(rid)
                    })?;
                    let itype = obj
                        .get("type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("message");
                    match itype {
                        "function_call" | "function_call_output" => {}
                        "input_image" => {
                            let url = extract_responses_image_url(obj).ok_or_else(|| {
                                ApiError::bad_request(format!(
                                    "input[{}] input_image must include a non-empty image_url or url",
                                    iidx
                                ))
                                .with_param("input")
                                .with_code("invalid_value")
                                .with_request_id(rid)
                            })?;
                            raw_images.push((url, None));
                        }
                        "message" => {
                            let Some(content) = obj.get("content") else {
                                continue;
                            };
                            match content {
                                Value::Null | Value::String(_) => {}
                                Value::Array(parts) => {
                                    for (pidx, p) in parts.iter().enumerate() {
                                        if p.is_string() {
                                            continue;
                                        }
                                        let pobj = p.as_object().ok_or_else(|| {
                                            ApiError::bad_request(format!(
                                                "input[{}].content[{}] must be a string or object",
                                                iidx, pidx
                                            ))
                                            .with_param("input")
                                            .with_code("invalid_type")
                                            .with_request_id(rid)
                                        })?;
                                        let ptype = pobj
                                            .get("type")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("");
                                        match ptype {
                                            "input_text" | "text" => {
                                                if pobj
                                                    .get("text")
                                                    .and_then(|v| v.as_str())
                                                    .is_none()
                                                {
                                                    return Err(ApiError::bad_request(format!(
                                                        "input[{}].content[{}].text must be a string",
                                                        iidx, pidx
                                                    ))
                                                    .with_param("input")
                                                    .with_code("invalid_value")
                                                    .with_request_id(rid));
                                                }
                                            }
                                            "" if pobj.get("text").and_then(|v| v.as_str()).is_some() => {}
                                            "input_image" | "image_url" => {
                                                let url = extract_responses_image_url(pobj)
                                                    .ok_or_else(|| {
                                                        ApiError::bad_request(format!(
                                                            "input[{}].content[{}] input_image must include a non-empty image_url or url",
                                                            iidx, pidx
                                                        ))
                                                        .with_param("input")
                                                        .with_code("invalid_value")
                                                        .with_request_id(rid)
                                                    })?;
                                                raw_images.push((url, None));
                                            }
                                            other => {
                                                return Err(ApiError::bad_request(format!(
                                                    "Unsupported content part type '{}' in input[{}].content[{}]",
                                                    other, iidx, pidx
                                                ))
                                                .with_param("input")
                                                .with_code("unsupported_content_type")
                                                .with_request_id(rid));
                                            }
                                        }
                                    }
                                }
                                _ => {
                                    return Err(ApiError::bad_request(format!(
                                        "input[{}].content must be a string, array, or null",
                                        iidx
                                    ))
                                    .with_param("input")
                                    .with_code("invalid_type")
                                    .with_request_id(rid));
                                }
                            }
                        }
                        other => {
                            return Err(ApiError::bad_request(format!(
                                "Unsupported input item type '{}' in input[{}]",
                                other, iidx
                            ))
                            .with_param("input")
                            .with_code("unsupported_content_type")
                            .with_request_id(rid));
                        }
                    }
                }
            }
        }
        _ => {}
    }

    if raw_images.is_empty() {
        return Ok(Vec::new());
    }

    if let Some(ref eng) = state.inkling_engine {
        if !eng.has_vision_tower() {
            return Err(ApiError::bad_request(
                "This model checkpoint does not contain vision_tower weights and cannot process image inputs",
            )
            .with_param(param)
            .with_code("unsupported_multimodal")
            .with_request_id(rid));
        }
    }

    let mm_limits = match runtime {
        Some(rt) => rt.mm_limits,
        None => MmLimitConfig::parse(&state.cfg.limit_mm_per_prompt).unwrap_or_default(),
    };
    if raw_images.len() > mm_limits.image {
        return Err(ApiError::bad_request(format!(
            "Prompt contains {} image(s), exceeding --limit-mm-per-prompt image={}",
            raw_images.len(),
            mm_limits.image
        ))
        .with_param(param)
        .with_code("limit_mm_per_prompt_exceeded")
        .with_request_id(rid));
    }

    let fallback_validator;
    let validator = match runtime {
        Some(rt) => rt.media_validator.as_ref(),
        None => {
            fallback_validator = MediaUrlValidator::from_config(&state.cfg);
            &fallback_validator
        }
    };
    let fetch_cfg = VisionFetchConfig::default();
    let mut out = Vec::with_capacity(raw_images.len());

    for (url, _detail) in raw_images {
        let is_data_uri = url.len() >= 5 && url[..5].eq_ignore_ascii_case("data:");
        let preprocessed = if is_data_uri {
            let bytes = decode_data_image_uri(&url, fetch_cfg.max_bytes)
                .map_err(|e| api_error_from_engine_with_param(&e, param, rid))?;
            let img = decode_and_validate_image(&bytes, &fetch_cfg)
                .map_err(|e| api_error_from_engine_with_param(&e, param, rid))?;
            if let Some(ref eng) = state.inkling_engine {
                let entry = eng
                    .mm_encoder_cache()
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .get_or_preprocess(&bytes, &img, eng.effective_vision_config())
                    .map_err(|e| api_error_from_engine_with_param(&e, param, rid))?;
                Some(entry.preprocessed.clone())
            } else {
                None
            }
        } else if let Some(ref eng) = state.inkling_engine {
            let bytes = fetch_image_bytes_ssrf_safe(&url, validator, &fetch_cfg)
                .await
                .map_err(|e| api_error_from_engine_with_param(&e, param, rid))?;
            let img = decode_and_validate_image(&bytes, &fetch_cfg)
                .map_err(|e| api_error_from_engine_with_param(&e, param, rid))?;
            let entry = eng
                .mm_encoder_cache()
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_preprocess(&bytes, &img, eng.effective_vision_config())
                .map_err(|e| api_error_from_engine_with_param(&e, param, rid))?;
            Some(entry.preprocessed.clone())
        } else {
            None
        };

        out.push(ValidatedImagePart { preprocessed });
    }

    Ok(out)
}

/// Tokenize rendered prompt text and inject multimodal placeholder spans into `EngineInput::Multimodal` (#244).
pub(crate) fn assemble_multimodal_token_ids_with_tokenizer<F>(
    mut tokenize: F,
    rendered_text: String,
    image_marker_spans: &[(usize, usize)],
    add_special_tokens: bool,
    images: &[ValidatedImagePart],
    vc_image_token: &str,
    placeholder_tok: u32,
    max_ctx: usize,
    explicit_max: Option<usize>,
    truncate_prompt_tokens: Option<isize>,
    param: &str,
    rid: &str,
) -> Result<(EngineInput, usize), ApiError>
where
    F: FnMut(&str, bool) -> Result<Vec<u32>, EngineError>,
{
    let pre_list: Vec<Arc<PreprocessedImage>> = images
        .iter()
        .filter_map(|p| p.preprocessed.clone())
        .collect();
    if pre_list.is_empty() || pre_list.len() != images.len() {
        let ids_vec = tokenize(&rendered_text, add_special_tokens)
            .map_err(|e| api_error_from_engine_with_param(&e, param, rid))?;
        let est = ids_vec.len();
        validate_context_length(max_ctx, est, explicit_max, truncate_prompt_tokens, param, rid)?;
        return Ok((EngineInput::TokenIds(ids_vec), est));
    }

    let mut segments: Vec<&str> = Vec::new();
    if !image_marker_spans.is_empty() {
        let mut cursor = 0usize;
        let mut valid_count = 0usize;
        for &(start, end) in image_marker_spans {
            if start >= cursor
                && end >= start
                && end <= rendered_text.len()
                && rendered_text.is_char_boundary(start)
                && rendered_text.is_char_boundary(end)
            {
                segments.push(&rendered_text[cursor..start]);
                cursor = end;
                valid_count += 1;
            }
        }
        if valid_count > 0 {
            segments.push(&rendered_text[cursor..]);
        } else {
            segments.clear();
        }
    }
    if segments.is_empty() {
        let marker = if rendered_text.contains("<|unused_200054|>") {
            "<|unused_200054|>"
        } else if rendered_text.contains("<|content_image|>") {
            "<|content_image|>"
        } else if !vc_image_token.is_empty() && rendered_text.contains(vc_image_token) {
            vc_image_token
        } else {
            "<|content_image|>"
        };
        segments = rendered_text.split(marker).collect();
    }

    let mut token_ids = Vec::new();
    let mut mm_inputs = Vec::with_capacity(pre_list.len());

    for (seg_idx, seg) in segments.iter().enumerate() {
        if !seg.is_empty() || (seg_idx == 0 && add_special_tokens) {
            let seg_toks = tokenize(seg, seg_idx == 0 && add_special_tokens)
                .map_err(|e| api_error_from_engine_with_param(&e, param, rid))?;
            token_ids.extend_from_slice(&seg_toks);
        }
        if seg_idx < segments.len() - 1 && seg_idx < pre_list.len() {
            let pre = &pre_list[seg_idx];
            let offset = token_ids.len();
            let item = Arc::new(MmItemSpec::from_preprocessed(seg_idx, offset, pre.clone()));
            token_ids.resize(offset + item.len, placeholder_tok);
            mm_inputs.push(item);
        }
    }

    for (extra_idx, pre) in pre_list.iter().enumerate().skip(mm_inputs.len()) {
        let offset = token_ids.len();
        let item = Arc::new(MmItemSpec::from_preprocessed(extra_idx, offset, pre.clone()));
        token_ids.resize(offset + item.len, placeholder_tok);
        mm_inputs.push(item);
    }

    let est = token_ids.len();
    validate_context_length(max_ctx, est, explicit_max, truncate_prompt_tokens, param, rid)?;
    Ok((
        EngineInput::Multimodal {
            prompt: Some(rendered_text),
            token_ids,
            mm_inputs,
        },
        est,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_native_multimodal_engine_input(
    eng: &InklingNativeEngine,
    rendered_text: String,
    image_marker_spans: &[(usize, usize)],
    add_special_tokens: bool,
    images: &[ValidatedImagePart],
    max_ctx: usize,
    explicit_max: Option<usize>,
    truncate_prompt_tokens: Option<isize>,
    param: &str,
    rid: &str,
) -> Result<(EngineInput, usize), ApiError> {
    if !images.is_empty() && !eng.has_vision_tower() {
        return Err(ApiError::bad_request(
            "This model checkpoint does not contain vision_tower weights and cannot process image inputs",
        )
        .with_param(param)
        .with_code("unsupported_multimodal")
        .with_request_id(rid));
    }
    let vc = eng.effective_vision_config();
    let vocab_sz = eng.vocab_size();
    let placeholder_tok = vc
        .image_token_id
        .filter(|&id| vocab_sz == 0 || (id as usize) < vocab_sz)
        .unwrap_or(0);
    assemble_multimodal_token_ids_with_tokenizer(
        |text, add_sp| eng.tokenize(text, add_sp),
        rendered_text,
        image_marker_spans,
        add_special_tokens,
        images,
        &vc.image_token,
        placeholder_tok,
        max_ctx,
        explicit_max,
        truncate_prompt_tokens,
        param,
        rid,
    )
}



pub(crate) fn record_tenant_tokens(
    runtime: Option<&ServerRuntime>,
    tenant: Option<&str>,
    prompt_tokens: u64,
    completion_tokens: u64,
) {
    if let (Some(rt), Some(t)) = (runtime, tenant) {
        rt.rate_limiter
            .record_tokens(t, prompt_tokens.saturating_add(completion_tokens));
    }
}

pub(crate) fn record_inkling_result_metrics(
    state: &AppState,
    res: &EngineGenerateResult,
    finish_reason: &str,
) {
    let timing = EngineTimingSummary {
        prefill_ms: res.prefill_ms,
        decode_ms: res.decode_ms,
        inference_ms: res.inference_ms,
        spec_draft_tokens: res.spec_draft_tokens,
        spec_accepted_tokens: res.spec_accepted_tokens,
        spec_accepted_per_pos: res.spec_accepted_per_pos.clone(),
        iteration_tokens: res.iteration_tokens,
    };
    state.metrics.record_engine_timing(&timing);
    if res.completion_tokens > 1 && res.decode_ms > 0.0 {
        let tpot_secs = (res.decode_ms / 1000.0) / ((res.completion_tokens - 1) as f64);
        state.metrics.record_tpot_seconds(tpot_secs);
        state.metrics.record_itl_seconds(tpot_secs);
    } else if res.decode_tps > 0.0 && res.decode_tps.is_finite() {
        let inv = 1.0 / res.decode_tps;
        state.metrics.record_tpot_seconds(inv);
        state.metrics.record_itl_seconds(inv);
    }
    state.metrics.record_request_success(finish_reason);
}


pub(crate) fn mark_runtime_unhealthy_if_dead(
    err: &EngineError,
    inkling_engine: Option<&InklingNativeEngine>,
    runtime: Option<&ServerRuntime>,
) {
    if err.is_engine_dead() {
        if let Some(eng) = inkling_engine {
            eng.mark_dead(err.to_string());
        }
        if let Some(rt) = runtime {
            rt.engine_healthy.store(false, Ordering::Release);
        }
    }
}

pub(crate) struct ResolvedModelTarget {
    pub model_name: String,
    pub lora_int_id: u32,
    pub lora_name: Option<String>,
}

pub(crate) fn resolve_model_target(
    state: &AppState,
    runtime: Option<&ServerRuntime>,
    requested: Option<&Value>,
    rid: &str,
) -> Result<ResolvedModelTarget, ApiError> {
    match requested {
        None | Some(Value::Null) => Ok(ResolvedModelTarget {
            model_name: default_model_name(state),
            lora_int_id: 0,
            lora_name: None,
        }),
        Some(Value::String(m)) => {
            let trimmed = m.trim();
            if trimmed.is_empty() {
                return Err(ApiError::bad_request("Parameter 'model' must not be empty")
                    .with_param("model")
                    .with_code("invalid_value")
                    .with_request_id(rid));
            }
            if trimmed == state.cfg.effective_model_name()
                || trimmed == state.cfg.model_name
                || trimmed == "default"
            {
                return Ok(ResolvedModelTarget {
                    model_name: trimmed.to_string(),
                    lora_int_id: 0,
                    lora_name: None,
                });
            }
            let lm_opt = runtime
                .map(|rt| &rt.lora_manager)
                .or_else(|| state.inkling_engine.as_ref().and_then(|e| e.lora_manager()));
            if let Some(lm) = lm_opt {
                if let Ok(guard) = lm.read() {
                    if let Ok(opt) = guard.resolve_model(trimmed) {
                        return match opt {
                            Some(req) => Ok(ResolvedModelTarget {
                                model_name: req.lora_name.clone(),
                                lora_int_id: req.lora_int_id,
                                lora_name: Some(req.lora_name),
                            }),
                            None => Ok(ResolvedModelTarget {
                                model_name: trimmed.to_string(),
                                lora_int_id: 0,
                                lora_name: None,
                            }),
                        };
                    }
                }
            }
            if state.cfg.lora_adapter.as_deref() == Some(trimmed) {
                return Ok(ResolvedModelTarget {
                    model_name: trimmed.to_string(),
                    lora_int_id: 0,
                    lora_name: None,
                });
            }
            Err(ApiError::not_found(format!("Model '{}' not found", trimmed))
                .with_param("model")
                .with_code("model_not_found")
                .with_request_id(rid))
        }
        Some(_) => Err(ApiError::bad_request("Parameter 'model' must be a string")
            .with_param("model")
            .with_code("invalid_type")
            .with_request_id(rid)),
    }
}

pub(crate) fn validate_reasoning_effort_val(
    val: &Value,
    param: &str,
    rid: &str,
) -> Result<(), ApiError> {
    match val {
        Value::Null => Ok(()),
        Value::String(s) => {
            let norm = s.trim().to_ascii_lowercase();
            let valid = matches!(
                norm.as_str(),
                "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max" | "0"
            );
            if valid {
                Ok(())
            } else {
                Err(ApiError::bad_request(format!(
                    "Invalid {} '{}': expected one of none, minimal, low, medium, high, xhigh, max, or a number in [0.0, 1.0]",
                    param, s
                ))
                .with_param(param)
                .with_code("invalid_value")
                .with_request_id(rid))
            }
        }
        Value::Number(n) => {
            let f = n.as_f64().unwrap_or(f64::NAN);
            if f.is_finite() && (0.0..=1.0).contains(&f) {
                Ok(())
            } else {
                Err(ApiError::bad_request(format!(
                    "Invalid {}: numeric reasoning_effort must be between 0.0 and 1.0",
                    param
                ))
                .with_param(param)
                .with_code("invalid_value")
                .with_request_id(rid))
            }
        }
        _ => Err(ApiError::bad_request(format!(
            "Parameter '{}' must be a string or number in [0.0, 1.0]",
            param
        ))
        .with_param(param)
        .with_code("invalid_type")
        .with_request_id(rid)),
    }
}

fn check_opt_bool(payload: &Value, key: &str, rid: &str) -> Result<Option<bool>, ApiError> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ApiError::bad_request(format!(
            "Parameter '{}' must be a boolean",
            key
        ))
        .with_param(key)
        .with_code("invalid_type")
        .with_request_id(rid)),
    }
}

fn check_opt_f64(payload: &Value, key: &str, rid: &str) -> Result<Option<f64>, ApiError> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let f = n.as_f64().unwrap_or(f64::NAN);
            if !f.is_finite() {
                return Err(ApiError::bad_request(format!(
                    "Parameter '{}' must be a finite number",
                    key
                ))
                .with_param(key)
                .with_code("invalid_value")
                .with_request_id(rid));
            }
            Ok(Some(f))
        }
        Some(_) => Err(ApiError::bad_request(format!(
            "Parameter '{}' must be a number",
            key
        ))
        .with_param(key)
        .with_code("invalid_type")
        .with_request_id(rid)),
    }
}

fn check_opt_i64(payload: &Value, key: &str, rid: &str) -> Result<Option<i64>, ApiError> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                Ok(Some(i))
            } else {
                Err(ApiError::bad_request(format!(
                    "Parameter '{}' must be an integer",
                    key
                ))
                .with_param(key)
                .with_code("invalid_type")
                .with_request_id(rid))
            }
        }
        Some(_) => Err(ApiError::bad_request(format!(
            "Parameter '{}' must be an integer",
            key
        ))
        .with_param(key)
        .with_code("invalid_type")
        .with_request_id(rid)),
    }
}

fn check_opt_u32_vec(
    payload: &Value,
    key: &str,
    rid: &str,
) -> Result<Option<Vec<u32>>, ApiError> {
    match payload.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(n) = item.as_i64() else {
                    return Err(ApiError::bad_request(format!(
                        "Parameter '{}' elements must be non-negative integers",
                        key
                    ))
                    .with_param(key)
                    .with_code("invalid_type")
                    .with_request_id(rid));
                };
                if n < 0 || n > u32::MAX as i64 {
                    return Err(ApiError::bad_request(format!(
                        "Parameter '{}' token ID {} is out of u32 range",
                        key, n
                    ))
                    .with_param(key)
                    .with_code("invalid_value")
                    .with_request_id(rid));
                }
                out.push(n as u32);
            }
            Ok(Some(out))
        }
        Some(_) => Err(ApiError::bad_request(format!(
            "Parameter '{}' must be an array of integers",
            key
        ))
        .with_param(key)
        .with_code("invalid_type")
        .with_request_id(rid)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EndpointKind {
    Chat,
    Completions,
    Messages,
    Responses,
    Tokenize,
}

pub fn validate_allowed_token_ids_vocab(
    payload: &Value,
    vocab_size: usize,
    rid: &str,
) -> Result<(), ApiError> {
    if vocab_size == 0 {
        return Ok(());
    }
    if let Some(ids) = check_opt_u32_vec(payload, "allowed_token_ids", rid)? {
        for tok_id in ids {
            if (tok_id as usize) >= vocab_size {
                return Err(ApiError::bad_request(format!(
                    "Parameter 'allowed_token_ids' token ID {} is >= vocab_size {}",
                    tok_id, vocab_size
                ))
                .with_param("allowed_token_ids")
                .with_code("invalid_value")
                .with_request_id(rid));
            }
        }
    }
    Ok(())
}

pub fn validate_common_sampling(
    payload: &Value,
    is_stream: bool,
    rid: &str,
) -> Result<(), ApiError> {
    validate_common_sampling_for_endpoint(payload, is_stream, EndpointKind::Chat, rid)
}

pub const MAX_SAMPLING_N: i64 = 128;

pub(crate) fn validate_common_sampling_for_endpoint(
    payload: &Value,
    is_stream: bool,
    endpoint: EndpointKind,
    rid: &str,
) -> Result<(), ApiError> {
    if !payload.is_object() {
        return Err(
            ApiError::bad_request("Request body must be a JSON object")
                .with_code("invalid_json")
                .with_request_id(rid),
        );
    }

    if let Some(temp) = check_opt_f64(payload, "temperature", rid)? {
        if temp < 0.0 {
            return Err(
                ApiError::bad_request("Parameter 'temperature' must be >= 0.0")
                    .with_param("temperature")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }
    if let Some(top_p) = check_opt_f64(payload, "top_p", rid)? {
        if top_p <= 0.0 || top_p > 1.0 {
            return Err(
                ApiError::bad_request("Parameter 'top_p' must be in (0.0, 1.0]")
                    .with_param("top_p")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }
    if let Some(top_k) = check_opt_i64(payload, "top_k", rid)? {
        if top_k < -1 {
            return Err(
                ApiError::bad_request("Parameter 'top_k' must be >= -1")
                    .with_param("top_k")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }
    if let Some(min_p) = check_opt_f64(payload, "min_p", rid)? {
        if !(0.0..=1.0).contains(&min_p) {
            return Err(
                ApiError::bad_request("Parameter 'min_p' must be in [0.0, 1.0]")
                    .with_param("min_p")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }
    if let Some(rep_pen) = check_opt_f64(payload, "repetition_penalty", rid)? {
        if rep_pen <= 0.0 {
            return Err(
                ApiError::bad_request("Parameter 'repetition_penalty' must be > 0.0")
                    .with_param("repetition_penalty")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }

    let max_tok_completion = check_opt_i64(payload, "max_completion_tokens", rid)?;
    if let Some(m) = max_tok_completion {
        if m < 1 {
            return Err(
                ApiError::bad_request("Parameter 'max_completion_tokens' must be >= 1")
                    .with_param("max_completion_tokens")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }
    let max_tok_plain = check_opt_i64(payload, "max_tokens", rid)?;
    if let Some(m) = max_tok_plain {
        if m < 1 {
            return Err(
                ApiError::bad_request("Parameter 'max_tokens' must be >= 1")
                    .with_param("max_tokens")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }
    let max_tok_output = check_opt_i64(payload, "max_output_tokens", rid)?;
    if let Some(m) = max_tok_output {
        if m < 1 {
            return Err(
                ApiError::bad_request("Parameter 'max_output_tokens' must be >= 1")
                    .with_param("max_output_tokens")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }
    let eff_max_tokens = max_tok_completion.or(max_tok_plain).or(max_tok_output);

    if let Some(min_tok) = check_opt_i64(payload, "min_tokens", rid)? {
        if min_tok < 0 {
            return Err(
                ApiError::bad_request("Parameter 'min_tokens' must be >= 0")
                    .with_param("min_tokens")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
        if let Some(max_tok) = eff_max_tokens {
            if min_tok > max_tok {
                return Err(
                    ApiError::bad_request("Parameter 'min_tokens' must be <= max_tokens")
                        .with_param("min_tokens")
                        .with_code("invalid_value")
                        .with_request_id(rid),
                );
            }
        }
    }

    let n = check_opt_i64(payload, "n", rid)?;
    if let Some(n_val) = n {
        if n_val < 1 || n_val > MAX_SAMPLING_N {
            return Err(ApiError::bad_request(format!(
                "Parameter 'n' must be in [1, {}]",
                MAX_SAMPLING_N
            ))
            .with_param("n")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }
    let n_eff = n.unwrap_or(1);

    if let Some(best_of) = check_opt_i64(payload, "best_of", rid)? {
        if best_of < n_eff {
            return Err(
                ApiError::bad_request("Parameter 'best_of' must be >= n")
                    .with_param("best_of")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
        if best_of > MAX_SAMPLING_N {
            return Err(ApiError::bad_request(format!(
                "Parameter 'best_of' must be <= {}",
                MAX_SAMPLING_N
            ))
            .with_param("best_of")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
        if is_stream && best_of > n_eff {
            return Err(ApiError::bad_request(
                "Parameter 'best_of' > n is not supported when stream=true",
            )
            .with_param("best_of")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }

    if let Some(trunc) = check_opt_i64(payload, "truncate_prompt_tokens", rid)? {
        if trunc == 0 || trunc < -1 {
            return Err(ApiError::bad_request(
                "Parameter 'truncate_prompt_tokens' must be >= 1 or -1",
            )
            .with_param("truncate_prompt_tokens")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }

    if let Some(mt) = check_opt_i64(payload, "max_thinking_tokens", rid)? {
        if mt < 0 {
            return Err(
                ApiError::bad_request("Parameter 'max_thinking_tokens' must be >= 0")
                    .with_param("max_thinking_tokens")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }

    let _ = check_opt_bool(payload, "parallel_tool_calls", rid)?;
    let _ = check_opt_bool(payload, "return_token_ids", rid)?;
    let _ = check_opt_bool(payload, "add_special_tokens", rid)?;
    let _ = check_opt_bool(payload, "skip_special_tokens", rid)?;
    let _ = check_opt_bool(payload, "spaces_between_special_tokens", rid)?;
    let _ = check_opt_bool(payload, "clean_up_tokenization_spaces", rid)?;
    let _ = check_opt_bool(payload, "ignore_eos", rid)?;
    let _ = check_opt_bool(payload, "include_stop_str_in_output", rid)?;
    let _ = check_opt_bool(payload, "echo", rid)?;
    let _ = check_opt_bool(payload, "stream", rid)?;
    let _ = check_opt_bool(payload, "use_beam_search", rid)?;
    if let Some(bw) = check_opt_i64(payload, "beam_width", rid)? {
        if bw < 1 || bw > MAX_SAMPLING_N {
            return Err(ApiError::bad_request(format!(
                "Parameter 'beam_width' must be in [1, {}]",
                MAX_SAMPLING_N
            ))
            .with_param("beam_width")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }
    let _ = check_opt_f64(payload, "length_penalty", rid)?;
    let _ = check_opt_bool(payload, "early_stopping", rid)?;
    if let Some(cs) = payload.get("cache_salt") {
        if !cs.is_null() && !cs.is_string() {
            return Err(ApiError::bad_request("Parameter cache_salt must be a string")
                .with_param("cache_salt")
                .with_code("invalid_type")
                .with_request_id(rid));
        }
    }

    let agp = check_opt_bool(payload, "add_generation_prompt", rid)?;
    let cfm = check_opt_bool(payload, "continue_final_message", rid)?;
    if agp == Some(true) && cfm == Some(true) {
        return Err(ApiError::bad_request(
            "add_generation_prompt and continue_final_message cannot both be true",
        )
        .with_param("continue_final_message")
        .with_code("invalid_value")
        .with_request_id(rid));
    }

    if let Some(kwargs) = payload.get("chat_template_kwargs") {
        if !kwargs.is_null() && !kwargs.is_object() {
            return Err(
                ApiError::bad_request("Parameter 'chat_template_kwargs' must be an object")
                    .with_param("chat_template_kwargs")
                    .with_code("invalid_type")
                    .with_request_id(rid),
            );
        }
        if let Some(eff) = kwargs.get("reasoning_effort") {
            validate_reasoning_effort_val(eff, "chat_template_kwargs.reasoning_effort", rid)?;
        }
    }

    if let Some(user_val) = payload.get("user") {
        if !user_val.is_null() && !user_val.is_string() {
            return Err(ApiError::bad_request("Parameter 'user' must be a string")
                .with_param("user")
                .with_code("invalid_type")
                .with_request_id(rid));
        }
    }

    if let Some(eff) = payload.get("reasoning_effort") {
        validate_reasoning_effort_val(eff, "reasoning_effort", rid)?;
    }
    if let Some(eff) = payload.get("reasoning").and_then(|r| r.get("effort")) {
        validate_reasoning_effort_val(eff, "reasoning.effort", rid)?;
    }

    if let Some(stop) = payload.get("stop") {
        match stop {
            Value::Null | Value::String(_) => {}
            Value::Array(arr) => {
                if !arr.iter().all(|v| v.is_string()) {
                    return Err(
                        ApiError::bad_request("Parameter 'stop' array elements must be strings")
                            .with_param("stop")
                            .with_code("invalid_type")
                            .with_request_id(rid),
                    );
                }
            }
            _ => {
                return Err(ApiError::bad_request(
                    "Parameter 'stop' must be a string or array of strings",
                )
                .with_param("stop")
                .with_code("invalid_type")
                .with_request_id(rid));
            }
        }
    }

    let _ = check_opt_u32_vec(payload, "stop_token_ids", rid)?;
    let _ = check_opt_u32_vec(payload, "prompt_token_ids", rid)?;

    if let Some(tp) = payload.get("tool_call_parser") {
        if !tp.is_null() {
            let name = tp.as_str().ok_or_else(|| {
                ApiError::bad_request("Parameter 'tool_call_parser' must be a string")
                    .with_param("tool_call_parser")
                    .with_code("invalid_type")
                    .with_request_id(rid)
            })?;
            ToolParserRegistry::get(name).map_err(|e| {
                ApiError::bad_request(e)
                    .with_param("tool_call_parser")
                    .with_code("invalid_value")
                    .with_request_id(rid)
            })?;
        }
    }

    if let Some(rp) = payload.get("reasoning_parser") {
        if !rp.is_null() {
            let name = rp.as_str().ok_or_else(|| {
                ApiError::bad_request("Parameter 'reasoning_parser' must be a string")
                    .with_param("reasoning_parser")
                    .with_code("invalid_type")
                    .with_request_id(rid)
            })?;
            ReasoningParserRegistry::get(name).map_err(|e| {
                ApiError::bad_request(e)
                    .with_param("reasoning_parser")
                    .with_code("invalid_value")
                    .with_request_id(rid)
            })?;
        }
    }

    // --- Wave 4 M4.1 sampling, logprobs, guided, and speculative validations ---

    if let Some(pp) = check_opt_f64(payload, "presence_penalty", rid)? {
        if !(-2.0..=2.0).contains(&pp) {
            return Err(ApiError::bad_request(
                "Parameter 'presence_penalty' must be in [-2.0, 2.0]",
            )
            .with_param("presence_penalty")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }

    if let Some(fp) = check_opt_f64(payload, "frequency_penalty", rid)? {
        if !(-2.0..=2.0).contains(&fp) {
            return Err(ApiError::bad_request(
                "Parameter 'frequency_penalty' must be in [-2.0, 2.0]",
            )
            .with_param("frequency_penalty")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }

    if let Some(tp) = check_opt_f64(payload, "typical_p", rid)? {
        if tp <= 0.0 || tp > 1.0 {
            return Err(
                ApiError::bad_request("Parameter 'typical_p' must be in (0.0, 1.0]")
                    .with_param("typical_p")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }

    if let Some(ta) = check_opt_f64(payload, "top_a", rid)? {
        if ta < 0.0 {
            return Err(ApiError::bad_request("Parameter 'top_a' must be >= 0.0")
                .with_param("top_a")
                .with_code("invalid_value")
                .with_request_id(rid));
        }
    }

    if let Some(eps) = check_opt_f64(payload, "epsilon_cutoff", rid)? {
        if eps < 0.0 {
            return Err(
                ApiError::bad_request("Parameter 'epsilon_cutoff' must be >= 0.0")
                    .with_param("epsilon_cutoff")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }

    if let Some(eta) = check_opt_f64(payload, "eta_cutoff", rid)? {
        if eta < 0.0 {
            return Err(
                ApiError::bad_request("Parameter 'eta_cutoff' must be >= 0.0")
                    .with_param("eta_cutoff")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }

    if let Some(seed_val) = payload.get("seed") {
        if !seed_val.is_null() && !(seed_val.is_i64() || seed_val.is_u64()) {
            return Err(ApiError::bad_request("Parameter 'seed' must be an integer")
                .with_param("seed")
                .with_code("invalid_type")
                .with_request_id(rid));
        }
    }

    let top_logprobs = check_opt_i64(payload, "top_logprobs", rid)?;
    if let Some(tlp) = top_logprobs {
        if !(0..=20).contains(&tlp) {
            return Err(
                ApiError::bad_request("Parameter 'top_logprobs' must be in [0, 20]")
                    .with_param("top_logprobs")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
    }

    match endpoint {
        EndpointKind::Completions => {
            if let Some(lp) = payload.get("logprobs") {
                match lp {
                    Value::Null | Value::Bool(_) => {}
                    Value::Number(n) => {
                        let Some(v) = n.as_i64() else {
                            return Err(ApiError::bad_request(
                                "Parameter 'logprobs' must be an integer >= 0 or boolean",
                            )
                            .with_param("logprobs")
                            .with_code("invalid_type")
                            .with_request_id(rid));
                        };
                        if v < 0 {
                            return Err(ApiError::bad_request(
                                "Parameter 'logprobs' must be >= 0",
                            )
                            .with_param("logprobs")
                            .with_code("invalid_value")
                            .with_request_id(rid));
                        }
                    }
                    _ => {
                        return Err(ApiError::bad_request(
                            "Parameter 'logprobs' must be a non-negative integer or boolean",
                        )
                        .with_param("logprobs")
                        .with_code("invalid_type")
                        .with_request_id(rid));
                    }
                }
            }
        }
        EndpointKind::Chat | EndpointKind::Messages | EndpointKind::Responses | EndpointKind::Tokenize => {
            let lp_bool = check_opt_bool(payload, "logprobs", rid)?;
            if top_logprobs.is_some() && lp_bool != Some(true) {
                return Err(ApiError::bad_request(
                    "Parameter 'top_logprobs' requires 'logprobs' to be true",
                )
                .with_param("top_logprobs")
                .with_code("invalid_value")
                .with_request_id(rid));
            }
        }
    }

    if let Some(plp) = payload.get("prompt_logprobs") {
        match plp {
            Value::Null | Value::Bool(_) => {}
            Value::Number(n) => {
                let Some(v) = n.as_i64() else {
                    return Err(ApiError::bad_request(
                        "Parameter 'prompt_logprobs' must be an integer >= 0 or boolean",
                    )
                    .with_param("prompt_logprobs")
                    .with_code("invalid_type")
                    .with_request_id(rid));
                };
                if v < 0 {
                    return Err(ApiError::bad_request(
                        "Parameter 'prompt_logprobs' must be >= 0",
                    )
                    .with_param("prompt_logprobs")
                    .with_code("invalid_value")
                    .with_request_id(rid));
                }
            }
            _ => {
                return Err(ApiError::bad_request(
                    "Parameter 'prompt_logprobs' must be an integer >= 0 or boolean",
                )
                .with_param("prompt_logprobs")
                .with_code("invalid_type")
                .with_request_id(rid));
            }
        }
    }

    if let Some(allowed) = check_opt_u32_vec(payload, "allowed_token_ids", rid)? {
        if allowed.is_empty() {
            return Err(ApiError::bad_request(
                "Parameter 'allowed_token_ids' must not be empty",
            )
            .with_param("allowed_token_ids")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }

    if let Some(lb) = payload.get("logit_bias") {
        if !lb.is_null() {
            let Some(obj) = lb.as_object() else {
                return Err(
                    ApiError::bad_request("Parameter 'logit_bias' must be a JSON object")
                        .with_param("logit_bias")
                        .with_code("invalid_type")
                        .with_request_id(rid),
                );
            };
            for (k, v) in obj {
                if k.is_empty() || !k.bytes().all(|b| b.is_ascii_digit()) || k.parse::<u32>().is_err() {
                    return Err(ApiError::bad_request(format!(
                        "Parameter 'logit_bias' key '{}' must be a non-negative integer token ID",
                        k
                    ))
                    .with_param("logit_bias")
                    .with_code("invalid_value")
                    .with_request_id(rid));
                }
                let Some(bias) = v.as_f64() else {
                    return Err(ApiError::bad_request(format!(
                        "Parameter 'logit_bias[{}]' value must be a finite number",
                        k
                    ))
                    .with_param("logit_bias")
                    .with_code("invalid_type")
                    .with_request_id(rid));
                };
                if !bias.is_finite() {
                    return Err(ApiError::bad_request(format!(
                        "Parameter 'logit_bias[{}]' value must be finite",
                        k
                    ))
                    .with_param("logit_bias")
                    .with_code("invalid_value")
                    .with_request_id(rid));
                }
            }
        }
    }

    if let Some(bw) = payload.get("bad_words") {
        if !bw.is_null() {
            let Some(arr) = bw.as_array() else {
                return Err(ApiError::bad_request(
                    "Parameter 'bad_words' must be an array of non-empty strings",
                )
                .with_param("bad_words")
                .with_code("invalid_type")
                .with_request_id(rid));
            };
            for (idx, item) in arr.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(ApiError::bad_request(format!(
                        "Parameter 'bad_words[{}]' must be a non-empty string",
                        idx
                    ))
                    .with_param("bad_words")
                    .with_code("invalid_type")
                    .with_request_id(rid));
                };
                if s.is_empty() {
                    return Err(ApiError::bad_request(format!(
                        "Parameter 'bad_words[{}]' must not be empty",
                        idx
                    ))
                    .with_param("bad_words")
                    .with_code("invalid_value")
                    .with_request_id(rid));
                }
            }
        }
    }

    if let Some(bwi) = payload.get("bad_words_ids") {
        if !bwi.is_null() {
            let Some(arr) = bwi.as_array() else {
                return Err(ApiError::bad_request(
                    "Parameter 'bad_words_ids' must be an array of token ID arrays",
                )
                .with_param("bad_words_ids")
                .with_code("invalid_type")
                .with_request_id(rid));
            };
            for (idx, item) in arr.iter().enumerate() {
                let Some(seq) = item.as_array() else {
                    return Err(ApiError::bad_request(format!(
                        "Parameter 'bad_words_ids[{}]' must be a non-empty array of integers",
                        idx
                    ))
                    .with_param("bad_words_ids")
                    .with_code("invalid_type")
                    .with_request_id(rid));
                };
                if seq.is_empty() {
                    return Err(ApiError::bad_request(format!(
                        "Parameter 'bad_words_ids[{}]' must not be empty",
                        idx
                    ))
                    .with_param("bad_words_ids")
                    .with_code("invalid_value")
                    .with_request_id(rid));
                }
                for tok in seq {
                    let Some(id) = tok.as_i64() else {
                        return Err(ApiError::bad_request(format!(
                            "Parameter 'bad_words_ids[{}]' elements must be non-negative integers",
                            idx
                        ))
                        .with_param("bad_words_ids")
                        .with_code("invalid_type")
                        .with_request_id(rid));
                    };
                    if id < 0 || id > u32::MAX as i64 {
                        return Err(ApiError::bad_request(format!(
                            "Parameter 'bad_words_ids[{}]' token ID {} is out of u32 range",
                            idx, id
                        ))
                        .with_param("bad_words_ids")
                        .with_code("invalid_value")
                        .with_request_id(rid));
                    }
                }
            }
        }
    }

    if let Some(nst) = check_opt_i64(payload, "num_speculative_tokens", rid)? {
        if nst < 1 {
            return Err(ApiError::bad_request(
                "Parameter 'num_speculative_tokens' must be >= 1",
            )
            .with_param("num_speculative_tokens")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }

    let lookup_max = check_opt_i64(payload, "prompt_lookup_max", rid)?;
    if let Some(max_n) = lookup_max {
        if max_n < 1 {
            return Err(ApiError::bad_request(
                "Parameter 'prompt_lookup_max' must be >= 1",
            )
            .with_param("prompt_lookup_max")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }
    if let Some(min_n) = check_opt_i64(payload, "prompt_lookup_min", rid)? {
        if min_n < 1 {
            return Err(ApiError::bad_request(
                "Parameter 'prompt_lookup_min' must be >= 1",
            )
            .with_param("prompt_lookup_min")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
        if let Some(max_n) = lookup_max {
            if min_n > max_n {
                return Err(ApiError::bad_request(
                    "Parameter 'prompt_lookup_min' must be <= 'prompt_lookup_max'",
                )
                .with_param("prompt_lookup_min")
                .with_code("invalid_value")
                .with_request_id(rid));
            }
        }
    }

    let _ = crate::inkling_engine::guided::validate_guided_request_with_id(payload, rid)?;

    Ok(())
}

pub(crate) fn extract_user(payload: &Value) -> Option<String> {
    payload
        .get("user")
        .and_then(|v| v.as_str())
        .or_else(|| {
            payload
                .get("metadata")
                .and_then(|m| m.get("user_id"))
                .and_then(|v| v.as_str())
        })
        .map(ToString::to_string)
}

pub(crate) fn parse_stop_strings(payload: &Value, key: &str) -> Vec<String> {
    match payload.get(key) {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

pub(crate) fn parse_u32_vec(payload: &Value, key: &str) -> Option<Vec<u32>> {
    payload.get(key).and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|x| x.as_u64())
            .filter_map(|n| u32::try_from(n).ok())
            .collect()
    })
}

pub(crate) fn random_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
}

pub(crate) fn parse_seed_u64(payload: &Value) -> u64 {
    payload
        .get("seed")
        .and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i as u64)))
        .unwrap_or_else(random_seed)
}

pub(crate) fn parse_logit_bias_map(
    payload: &Value,
    rid: &str,
) -> Result<HashMap<u32, f32>, ApiError> {
    let mut map = HashMap::new();
    let Some(lb) = payload.get("logit_bias") else {
        return Ok(map);
    };
    if lb.is_null() {
        return Ok(map);
    }
    let Some(obj) = lb.as_object() else {
        return Err(
            ApiError::bad_request("Parameter 'logit_bias' must be a JSON object")
                .with_param("logit_bias")
                .with_code("invalid_type")
                .with_request_id(rid),
        );
    };
    for (k, v) in obj {
        let tok_id = k.parse::<u32>().map_err(|_| {
            ApiError::bad_request(format!(
                "Parameter 'logit_bias' key '{}' must be a non-negative integer token ID",
                k
            ))
            .with_param("logit_bias")
            .with_code("invalid_value")
            .with_request_id(rid)
        })?;
        let bias = v.as_f64().ok_or_else(|| {
            ApiError::bad_request(format!(
                "Parameter 'logit_bias[{}]' value must be a finite number",
                k
            ))
            .with_param("logit_bias")
            .with_code("invalid_type")
            .with_request_id(rid)
        })?;
        if !bias.is_finite() {
            return Err(ApiError::bad_request(format!(
                "Parameter 'logit_bias[{}]' value must be finite",
                k
            ))
            .with_param("logit_bias")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
        map.insert(tok_id, bias as f32);
    }
    Ok(map)
}

pub(crate) fn parse_bad_words(payload: &Value) -> Vec<String> {
    payload
        .get("bad_words")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn parse_bad_words_ids(payload: &Value) -> Vec<Vec<u32>> {
    payload
        .get("bad_words_ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|seq| seq.as_array())
                .map(|seq| {
                    seq.iter()
                        .filter_map(|t| t.as_u64())
                        .filter_map(|id| u32::try_from(id).ok())
                        .collect::<Vec<u32>>()
                })
                .filter(|v| !v.is_empty())
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn parse_logprobs_params(
    payload: &Value,
) -> (Option<u32>, Option<u32>, Option<u32>) {
    let top_logprobs = payload
        .get("top_logprobs")
        .and_then(|v| v.as_u64())
        .map(|n| (n as u32).min(20));

    let logprobs = match payload.get("logprobs") {
        Some(Value::Bool(true)) => Some(top_logprobs.unwrap_or(0)),
        Some(Value::Number(n)) => n.as_u64().map(|v| v as u32),
        _ => None,
    };

    let prompt_logprobs = match payload.get("prompt_logprobs") {
        Some(Value::Bool(true)) => Some(0),
        Some(Value::Number(n)) => n.as_u64().map(|v| v as u32),
        _ => None,
    };

    (logprobs, top_logprobs, prompt_logprobs)
}

pub fn format_chat_logprob_entry(lp: &DecodedTokenLogprob) -> Value {
    let mut sorted_tops = lp.top_logprobs.clone();
    sorted_tops.sort_by(|a, b| b.logprob.total_cmp(&a.logprob));
    let tops: Vec<Value> = sorted_tops
        .iter()
        .map(|t| {
            json!({
                "token": t.token,
                "logprob": t.logprob,
                "bytes": t.bytes,
            })
        })
        .collect();
    json!({
        "token": lp.token,
        "logprob": lp.logprob,
        "bytes": lp.bytes,
        "top_logprobs": tops,
    })
}

pub fn format_chat_logprobs(lps: &[DecodedTokenLogprob]) -> Value {
    let content: Vec<Value> = lps.iter().map(format_chat_logprob_entry).collect();
    json!({ "content": content })
}

pub fn format_completions_logprobs(
    lps: &[DecodedTokenLogprob],
    base_offset: usize,
) -> Value {
    let mut text_offset = Vec::with_capacity(lps.len());
    let mut token_logprobs = Vec::with_capacity(lps.len());
    let mut tokens = Vec::with_capacity(lps.len());
    let mut top_logprobs = Vec::with_capacity(lps.len());
    let mut cur_offset = base_offset;

    for lp in lps {
        text_offset.push(cur_offset);
        cur_offset += lp.token.len();
        token_logprobs.push(lp.logprob);
        tokens.push(lp.token.clone());
        let mut sorted_tops = lp.top_logprobs.clone();
        sorted_tops.sort_by(|a, b| b.logprob.total_cmp(&a.logprob));
        let mut top_map = serde_json::Map::new();
        for t in sorted_tops {
            top_map.insert(t.token, json!(t.logprob));
        }
        top_logprobs.push(Value::Object(top_map));
    }

    json!({
        "text_offset": text_offset,
        "token_logprobs": token_logprobs,
        "tokens": tokens,
        "top_logprobs": top_logprobs,
    })
}

pub fn format_prompt_logprobs(
    plps: &[Option<DecodedPromptLogprobEntry>],
) -> Value {
    let items: Vec<Value> = plps
        .iter()
        .map(|opt| match opt {
            None => Value::Null,
            Some(entry) => {
                let mut sorted_tops = entry.top_logprobs.clone();
                sorted_tops.sort_by(|a, b| {
                    b.logprob
                        .total_cmp(&a.logprob)
                        .then_with(|| a.token_id.cmp(&b.token_id))
                });
                let target_rank = if let Some(pos) = sorted_tops
                    .iter()
                    .position(|t| t.token_id == entry.token_id)
                {
                    pos + 1
                } else if sorted_tops.is_empty() {
                    1
                } else {
                    sorted_tops
                        .iter()
                        .take_while(|t| t.logprob >= entry.logprob)
                        .count()
                        + 1
                };
                let mut pos_map = serde_json::Map::new();
                pos_map.insert(
                    entry.token_id.to_string(),
                    json!({
                        "logprob": entry.logprob,
                        "rank": target_rank,
                        "decoded_token": entry.token,
                    }),
                );
                for (idx, t) in sorted_tops.iter().enumerate() {
                    pos_map
                        .entry(t.token_id.to_string())
                        .or_insert_with(|| {
                            json!({
                                "logprob": t.logprob,
                                "rank": idx + 1,
                                "decoded_token": t.token,
                            })
                        });
                }
                Value::Object(pos_map)
            }
        })
        .collect();
    Value::Array(items)
}

pub fn try_build_inkling_sampling_params(
    state: &AppState,
    payload: &Value,
    resolved_thinking_budget: Option<usize>,
    enable_thinking: bool,
    disable_tools_for_request: bool,
    rid: &str,
) -> Result<EngineSamplingParams, ApiError> {
    let defs = state
        .inkling_engine
        .as_ref()
        .map(|e| e.default_sampling_params())
        .unwrap_or(state.default_sampling);

    let temperature = payload
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(defs.temperature);
    let top_p = payload
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(defs.top_p);
    let top_k = payload
        .get("top_k")
        .and_then(|v| v.as_i64())
        .map(|i| i as i32)
        .unwrap_or(defs.top_k);
    let min_p = payload
        .get("min_p")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(defs.min_p);
    let typical_p = payload
        .get("typical_p")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(1.0);
    let top_a = payload
        .get("top_a")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.0);
    let epsilon_cutoff = payload
        .get("epsilon_cutoff")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.0);
    let eta_cutoff = payload
        .get("eta_cutoff")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(0.0);
    let presence_penalty = payload
        .get("presence_penalty")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(defs.presence_penalty);
    let frequency_penalty = payload
        .get("frequency_penalty")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(defs.frequency_penalty);
    let repetition_penalty = payload
        .get("repetition_penalty")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(defs.repetition_penalty);
    let seed = parse_seed_u64(payload);
    let explicit_max_tokens = extract_explicit_max_tokens(payload);
    let max_tokens = explicit_max_tokens.unwrap_or(8192);
    let min_tokens = payload
        .get("min_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;

    let explicit_reasoning_requested = payload.get("reasoning_effort").is_some()
        || payload.get("thinking").is_some()
        || payload.get("reasoning").is_some()
        || payload
            .get("chat_template_kwargs")
            .and_then(|v| v.as_object())
            .is_some_and(|m| {
                m.contains_key("enable_thinking") || m.contains_key("reasoning_effort")
            });

    let explicit_disable_thinking = payload
        .get("chat_template_kwargs")
        .and_then(|v| v.as_object())
        .is_some_and(|m| {
            m.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false)
                || m.get("thinking").and_then(|v| v.as_bool()) == Some(false)
        });
    let max_thinking_tokens = payload
        .get("max_thinking_tokens")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .or(resolved_thinking_budget)
        .or(if explicit_disable_thinking {
            Some(0)
        } else {
            None
        });

    let stop = parse_stop_strings(payload, "stop");
    let stop_token_ids = parse_u32_vec(payload, "stop_token_ids").unwrap_or_default();
    let ignore_eos = payload
        .get("ignore_eos")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let include_stop_str_in_output = payload
        .get("include_stop_str_in_output")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let skip_special_tokens = payload
        .get("skip_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let spaces_between_special_tokens = payload
        .get("spaces_between_special_tokens")
        .and_then(|v| v.as_bool());
    let clean_up_tokenization_spaces = payload
        .get("clean_up_tokenization_spaces")
        .and_then(|v| v.as_bool());
    let add_special_tokens = payload
        .get("add_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let truncate_prompt_tokens = extract_truncate_prompt_tokens(payload);
    let return_token_ids = payload
        .get("return_token_ids")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let parallel_tool_calls = payload
        .get("parallel_tool_calls")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let tool_choice_none = match payload.get("tool_choice") {
        Some(Value::String(s)) => s.eq_ignore_ascii_case("none"),
        Some(Value::Object(obj)) => obj
            .get("type")
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("none")),
        _ => false,
    };
    let has_tools = !disable_tools_for_request
        && !tool_choice_none
        && payload
            .get("tools")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| !arr.is_empty());
    let enable_tool_parsing =
        !disable_tools_for_request && !tool_choice_none && state.cfg.enable_auto_tool_choice;

    let tool_call_parser = payload
        .get("tool_call_parser")
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .or_else(|| state.cfg.tool_call_parser.clone());
    let reasoning_parser = payload
        .get("reasoning_parser")
        .and_then(|v| v.as_str())
        .map(ToString::to_string)
        .or_else(|| state.cfg.reasoning_parser.clone());

    let logit_bias = parse_logit_bias_map(payload, rid)?;
    let bad_words = parse_bad_words(payload);
    let bad_words_ids = parse_bad_words_ids(payload);
    let allowed_token_ids = parse_u32_vec(payload, "allowed_token_ids");
    let (logprobs, top_logprobs, prompt_logprobs) = parse_logprobs_params(payload);

    let need_eff_guided_payload = (!disable_tools_for_request
        && payload.get("tool_call_parser").is_none()
        && state.cfg.tool_call_parser.is_some())
        || tool_choice_none
        || disable_tools_for_request;
    let guided = if need_eff_guided_payload {
        let mut eff = payload.clone();
        if let Some(obj) = eff.as_object_mut() {
            if disable_tools_for_request || tool_choice_none {
                obj.remove("tools");
                obj.insert("tool_choice".to_string(), Value::String("none".to_string()));
            } else if obj.get("tool_call_parser").is_none() {
                if let Some(ref parser) = state.cfg.tool_call_parser {
                    obj.insert("tool_call_parser".to_string(), Value::String(parser.clone()));
                }
            }
        }
        crate::inkling_engine::guided::parse_guided_config(&eff)
            .map_err(|e| api_error_from_engine(&e, rid))?
    } else {
        crate::inkling_engine::guided::parse_guided_config(payload)
            .map_err(|e| api_error_from_engine(&e, rid))?
    };

    let num_speculative_tokens = payload
        .get("num_speculative_tokens")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let prompt_lookup_min = payload
        .get("prompt_lookup_min")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    let prompt_lookup_max = payload
        .get("prompt_lookup_max")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    Ok(EngineSamplingParams {
        temperature,
        top_p,
        top_k,
        min_p,
        typical_p,
        top_a,
        epsilon_cutoff,
        eta_cutoff,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        seed,
        max_tokens,
        min_tokens,
        max_thinking_tokens,
        stop,
        stop_token_ids,
        ignore_eos,
        include_stop_str_in_output,
        skip_special_tokens,
        spaces_between_special_tokens,
        clean_up_tokenization_spaces,
        add_special_tokens,
        truncate_prompt_tokens,
        return_token_ids,
        parallel_tool_calls,
        has_tools,
        enable_tool_parsing,
        tool_call_parser,
        reasoning_parser,
        tool_loop_guard: None,
        logit_bias,
        bad_words,
        bad_words_ids,
        allowed_token_ids,
        logprobs,
        top_logprobs,
        prompt_logprobs,
        guided,
        num_speculative_tokens,
        prompt_lookup_min,
        prompt_lookup_max,
    })
}

#[cfg(test)]
pub(crate) fn build_inkling_sampling_params(
    state: &AppState,
    payload: &Value,
    resolved_thinking_budget: Option<usize>,
    enable_thinking: bool,
    disable_tools_for_request: bool,
) -> EngineSamplingParams {
    try_build_inkling_sampling_params(
        state,
        payload,
        resolved_thinking_budget,
        enable_thinking,
        disable_tools_for_request,
        "internal",
    )
    .expect("valid sampling parameters")
}

pub(crate) fn estimate_reasoning_tokens(eng: &InklingNativeEngine, reasoning: &str) -> usize {
    if reasoning.is_empty() {
        0
    } else {
        eng.tokenize(reasoning, false)
            .map(|v| v.len())
            .unwrap_or_else(|_| reasoning.split_whitespace().count().max(1))
    }
}

pub(crate) fn stop_reason_to_value(sr: &Option<StopReason>) -> Value {
    match sr {
        Some(sr) => serde_json::to_value(sr).unwrap_or(Value::Null),
        None => Value::Null,
    }
}

pub(crate) fn determine_priority(headers: &HeaderMap, payload: &Value) -> Priority {
    match headers.get("x-priority").and_then(|v| v.to_str().ok()) {
        Some(h) => Priority::from_header(Some(h)),
        None => {
            let est_chars = estimate_prompt_chars(payload);
            if est_chars <= 8192 || headers.contains_key("x-session-id") {
                Priority::High
            } else {
                Priority::Normal
            }
        }
    }
}

pub(crate) fn estimate_prompt_chars(payload: &Value) -> usize {
    if let Some(p) = payload.get("prompt") {
        match p {
            Value::String(s) => return s.len(),
            Value::Array(arr) => {
                return arr
                    .iter()
                    .map(|item| match item {
                        Value::String(s) => s.len(),
                        Value::Array(ids) => ids.len() * 4,
                        Value::Number(_) => 4,
                        _ => 0,
                    })
                    .sum();
            }
            _ => {}
        }
    }
    if let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) {
        return msgs
            .iter()
            .map(|m| match m.get("content") {
                Some(Value::String(s)) => s.len(),
                Some(Value::Array(parts)) => parts
                    .iter()
                    .map(|p| {
                        p.as_str()
                            .map(|s| s.len())
                            .or_else(|| p.get("text").and_then(|v| v.as_str()).map(|s| s.len()))
                            .unwrap_or(0)
                    })
                    .sum(),
                _ => 0,
            })
            .sum();
    }
    if let Some(input) = payload.get("input") {
        match input {
            Value::String(s) => return s.len(),
            Value::Array(arr) => return arr.iter().map(|v| v.to_string().len()).sum(),
            _ => {}
        }
    }
    0
}

pub(crate) fn compute_prefix_hash(headers: &HeaderMap, payload: &Value) -> Option<u64> {
    let mut h: u64 = 0xcbf29ce484222325;
    let feed = |state: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *state ^= b as u64;
            *state = state.wrapping_mul(0x100000001b3);
        }
    };
    let feed_text_with_tail = |state: &mut u64, text: &str| {
        let bytes = text.as_bytes();
        feed(state, &(bytes.len() as u64).to_le_bytes());
        if bytes.len() <= 2048 {
            feed(state, bytes);
        } else {
            feed(state, &bytes[..1024]);
            feed(state, &[0xff]);
            feed(state, &bytes[bytes.len() - 1024..]);
        }
    };
    let feed_raw_prompt = |state: &mut u64, text: &str| {
        let bytes = text.as_bytes();
        // Hash beyond a shared leading system prompt by locating the first user marker:
        // when found, hash ONLY the first 2048 bytes starting at that marker (no total
        // length or tail) so consecutive turns of the same conversation remain sticky
        // to the same replica for KV prefix cache reuse while distinct rollouts spread.
        let markers = [
            "<|message_user|>",
            "<|im_start|>user",
            "\nUser:",
            "\n### User",
        ];
        if let Some(pos) = markers.iter().filter_map(|m| text.find(m)).min() {
            let after = &text[pos..];
            let end_markers = [
                "<|end_message|>",
                "<|im_end|>",
                "<|message_model|>",
                "<|im_start|>assistant",
                "\nAssistant:",
                "\n### Assistant",
            ];
            let turn_len = end_markers
                .iter()
                .filter_map(|em| after.find(em))
                .min()
                .unwrap_or(after.len());
            let end = pos + turn_len.min(2048);
            feed(state, &bytes[pos..end]);
        } else {
            feed(state, &(bytes.len() as u64).to_le_bytes());
            let tail_start = bytes.len().saturating_sub(2048);
            feed(state, &bytes[tail_start..]);
        }
    };
    let feed_message = |state: &mut u64, m: &Value| -> bool {
        let mut fed = false;
        match m.get("content") {
            Some(Value::String(c)) => {
                feed_text_with_tail(state, c);
                fed = true;
            }
            Some(Value::Array(parts)) => {
                for part in parts {
                    if let Some(txt) =
                        part.as_str().or_else(|| part.get("text").and_then(|v| v.as_str()))
                    {
                        feed_text_with_tail(state, txt);
                        fed = true;
                    } else if let Some(url) = part
                        .get("image_url")
                        .and_then(|v| v.get("url"))
                        .and_then(|v| v.as_str())
                    {
                        feed_text_with_tail(state, url);
                        fed = true;
                    }
                }
            }
            _ => {}
        }
        fed
    };

    if let Some(sid) = headers.get("x-session-id").and_then(|v| v.to_str().ok()) {
        if !sid.is_empty() {
            feed(&mut h, sid.as_bytes());
            return Some(h);
        }
    }
    if let Some(sid) = payload
        .get("metadata")
        .and_then(|m| m.get("session_id"))
        .and_then(|v| v.as_str())
    {
        if !sid.is_empty() {
            feed(&mut h, sid.as_bytes());
            return Some(h);
        }
    }
    if let Some(user) = payload.get("user").and_then(|v| v.as_str()) {
        if !user.is_empty() {
            feed(&mut h, user.as_bytes());
            return Some(h);
        }
    }

    if let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) {
        // Prefer the first user message so rollouts sharing an identical system/developer
        // prompt do not all hash to the same backend replica.
        for m in msgs {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
            if role == "user" && feed_message(&mut h, m) {
                return Some(h);
            }
        }
        // Fallback: first non-system/non-developer message.
        for m in msgs {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
            if !matches!(role, "system" | "developer") && feed_message(&mut h, m) {
                return Some(h);
            }
        }
        // Final fallback: hash up to the first 2 messages (e.g. system-only payloads).
        let mut fed = false;
        for m in msgs.iter().take(2) {
            if feed_message(&mut h, m) {
                fed = true;
            }
        }
        if fed {
            return Some(h);
        }
    } else if let Some(p) = payload.get("prompt").and_then(|v| v.as_str()) {
        feed_raw_prompt(&mut h, p);
        return Some(h);
    } else if let Some(inp) = payload.get("input").and_then(|v| v.as_str()) {
        feed_raw_prompt(&mut h, inp);
        return Some(h);
    }
    None
}

pub(crate) fn effective_max_model_len(state: &AppState) -> usize {
    let engine_max = if let Some(ref eng) = state.inkling_engine {
        eng.model_metadata().effective_max_model_len
    } else {
        0
    };
    match state.cfg.max_model_len {
        Some(cfg_len) if cfg_len > 0 => {
            if engine_max > 0 {
                engine_max.min(cfg_len)
            } else {
                cfg_len
            }
        }
        _ => {
            if engine_max > 0 {
                engine_max
            } else {
                16384
            }
        }
    }
}

/// Returns `Some(max_model_len)` when a local engine is loaded or `--max-model-len` was
/// explicitly configured; returns `None` in unconfigured pure-proxy mode so large upstream
/// payloads (e.g. 128K / >2 MiB body-size tests) are not rejected against an assumed 16K cap.
pub(crate) fn enforced_max_model_len(state: &AppState) -> Option<usize> {
    if state.inkling_engine.is_some()
        || state.cfg.max_model_len.is_some()
    {
        let max_len = effective_max_model_len(state);
        if max_len > 0 {
            return Some(max_len);
        }
    }
    None
}

pub(crate) fn extract_explicit_max_tokens(payload: &Value) -> Option<usize> {
    payload
        .get("max_completion_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| payload.get("max_tokens").filter(|v| !v.is_null()))
        .or_else(|| payload.get("max_output_tokens").filter(|v| !v.is_null()))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
}

#[derive(Debug, Clone)]
pub(crate) struct SubmissionControls {
    pub n: usize,
    pub best_of: Option<usize>,
    pub use_beam_search: bool,
    pub beam_width: usize,
    pub length_penalty: f32,
    pub early_stopping: bool,
    pub priority: Priority,
    pub tenant: Option<String>,
    pub cache_salt: Option<String>,
}

pub(crate) fn extract_submission_controls(
    payload: &Value,
    n: usize,
    best_of: Option<usize>,
    priority: Priority,
    tenant: Option<String>,
) -> SubmissionControls {
    let cap = MAX_SAMPLING_N as usize;
    let n = n.clamp(1, cap);
    let best_of = best_of.map(|b| b.clamp(n, cap));
    let use_beam_search = payload
        .get("use_beam_search")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let beam_width = payload
        .get("beam_width")
        .and_then(|v| v.as_u64())
        .map(|v| (v as usize).clamp(1, cap))
        .unwrap_or(1);
    let length_penalty = payload
        .get("length_penalty")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let early_stopping = payload
        .get("early_stopping")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let cache_salt = payload
        .get("cache_salt")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    SubmissionControls {
        n,
        best_of,
        use_beam_search,
        beam_width,
        length_penalty,
        early_stopping,
        priority,
        tenant,
        cache_salt,
    }
}

pub(crate) fn extract_truncate_prompt_tokens(payload: &Value) -> Option<isize> {
    payload
        .get("truncate_prompt_tokens")
        .filter(|v| !v.is_null())
        .and_then(|v| v.as_i64())
        .map(|v| v as isize)
}

pub(crate) fn estimate_text_tokens(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.split_whitespace().count().max(text.len().div_ceil(4))
    }
}

pub(crate) fn estimate_payload_prompt_tokens(payload: &Value) -> usize {
    if let Some(ids) = payload.get("prompt_token_ids").and_then(|v| v.as_array()) {
        if !ids.is_empty() {
            return ids.len();
        }
    }
    if let Some(msgs) = payload.get("messages").and_then(|m| m.as_array()) {
        let mut total = 0usize;
        for m in msgs {
            total = total.saturating_add(4);
            match m.get("content") {
                Some(Value::String(s)) => {
                    total = total.saturating_add(estimate_text_tokens(s));
                }
                Some(Value::Array(parts)) => {
                    for p in parts {
                        if let Some(txt) =
                            p.as_str().or_else(|| p.get("text").and_then(|v| v.as_str()))
                        {
                            total = total.saturating_add(estimate_text_tokens(txt));
                        }
                    }
                }
                _ => {}
            }
            if let Some(r) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                total = total.saturating_add(estimate_text_tokens(r));
            }
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    total = total.saturating_add(estimate_text_tokens(&tc.to_string()));
                }
            }
        }
        return total;
    }
    if let Some(p) = payload.get("prompt") {
        match p {
            Value::String(s) => return estimate_text_tokens(s),
            Value::Array(arr) => {
                if arr.iter().all(|v| v.is_number()) {
                    return arr.len();
                }
                return arr
                    .iter()
                    .map(|item| match item {
                        Value::String(s) => estimate_text_tokens(s),
                        Value::Array(ids) => ids.len(),
                        Value::Number(_) => 1,
                        _ => 0,
                    })
                    .max()
                    .unwrap_or(0);
            }
            _ => {}
        }
    }
    if let Some(input) = payload.get("input") {
        match input {
            Value::String(s) => return estimate_text_tokens(s),
            Value::Array(arr) => {
                return arr
                    .iter()
                    .map(|v| estimate_text_tokens(&v.to_string()))
                    .sum();
            }
            _ => {}
        }
    }
    0
}

pub(crate) fn validate_context_length(
    max_ctx: usize,
    raw_prompt_tokens: usize,
    explicit_max_tokens: Option<usize>,
    truncate_prompt_tokens: Option<isize>,
    param: &str,
    rid: &str,
) -> Result<(), ApiError> {
    if max_ctx == 0 {
        return Ok(());
    }
    let effective_prompt = match truncate_prompt_tokens {
        Some(k) if k > 0 => raw_prompt_tokens.min(k as usize),
        Some(k) if k < 0 => raw_prompt_tokens.min(max_ctx.saturating_sub(1)),
        _ => raw_prompt_tokens,
    };
    let required_output = explicit_max_tokens.unwrap_or(1);
    let total_requested = effective_prompt.saturating_add(required_output);
    if total_requested > max_ctx {
        let msg = if let Some(req_max) = explicit_max_tokens {
            format!(
                "This model's maximum context length is {} tokens. However, you requested {} tokens ({} in the prompt, {} in the completion).",
                max_ctx, total_requested, effective_prompt, req_max
            )
        } else {
            format!(
                "This model's maximum context length is {} tokens. However, your prompt has {} tokens (exceeds max_model_len {}).",
                max_ctx, effective_prompt, max_ctx
            )
        };
        return Err(ApiError::bad_request(msg)
            .with_param(param)
            .with_code("context_length_exceeded")
            .with_request_id(rid));
    }
    Ok(())
}


pub(crate) async fn acquire_queue_slot_with_meta(
    state: &AppState,
    priority: Priority,
    est_tokens: usize,
    tenant: Option<String>,
    rid: &str,
) -> Result<(SlotGuard, u64), ApiError> {
    match state
        .queue
        .acquire_with_meta(priority, est_tokens, tenant)
        .await
    {
        Ok(res) => {
            state.metrics.record_queue_wait(res.1);
            Ok(res)
        }
        Err(QueueError::Full) => {
            state
                .metrics
                .requests_rejected_queue
                .fetch_add(1, Ordering::Relaxed);
            warn!(request_id = %rid, "Rejected request: queue full");
            Err(ApiError::too_many_requests("Request queue is full")
                .with_code("queue_full")
                .with_request_id(rid))
        }
        Err(QueueError::Timeout) => {
            state
                .metrics
                .requests_timeout_queue
                .fetch_add(1, Ordering::Relaxed);
            warn!(request_id = %rid, "Rejected request: queue timeout");
            Err(ApiError::gateway_timeout("Timed out waiting in request queue")
                .with_code("queue_timeout")
                .with_request_id(rid))
        }
    }
}

pub(crate) struct ProxyOutcome {
    pub response: reqwest::Response,
    pub backend: Arc<Backend>,
    pub backend_guard: BackendInFlightGuard,
    pub retries: usize,
}

#[derive(Debug)]
pub(crate) struct ProxyFailoverError {
    pub message: String,
    pub retries: usize,
    pub tried: Vec<String>,
    pub is_timeout: bool,
}

struct RetryBudgetGuard {
    counter: Option<Arc<AtomicUsize>>,
}

impl Drop for RetryBudgetGuard {
    fn drop(&mut self) {
        if let Some(ref c) = self.counter {
            c.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

fn try_acquire_retry_budget(
    state: &AppState,
    runtime: Option<&ServerRuntime>,
) -> Option<RetryBudgetGuard> {
    let ratio = state.cfg.retry_budget_ratio;
    if !ratio.is_finite() || ratio <= 0.0 {
        return None;
    }
    let Some(rt) = runtime else {
        return Some(RetryBudgetGuard { counter: None });
    };
    if ratio >= 1.0 {
        rt.active_retries.fetch_add(1, Ordering::AcqRel);
        return Some(RetryBudgetGuard {
            counter: Some(rt.active_retries.clone()),
        });
    }
    let in_flight = state.metrics.requests_in_flight.load(Ordering::Relaxed).max(1) as f64;
    let max_active = (in_flight * ratio).ceil() as usize;
    let mut cur = rt.active_retries.load(Ordering::Acquire);
    loop {
        if cur >= max_active {
            return None;
        }
        match rt.active_retries.compare_exchange(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                return Some(RetryBudgetGuard {
                    counter: Some(rt.active_retries.clone()),
                });
            }
            Err(next) => cur = next,
        }
    }
}

fn compute_retry_backoff(
    base_ms: u64,
    attempt: usize,
    retry_after_hdr: Option<&str>,
    remaining: Duration,
) -> Option<Duration> {
    if remaining <= Duration::from_millis(2) {
        return None;
    }
    let raw = if let Some(ra) = retry_after_hdr {
        if let Ok(secs) = ra.trim().parse::<u64>() {
            if secs >= 1 {
                Duration::from_secs(secs.min(5))
            } else {
                let exp = base_ms.saturating_mul(1u64 << attempt.min(6));
                let jitter = (random_seed() % 17) + 3;
                Duration::from_millis(exp.saturating_add(jitter))
            }
        } else {
            let exp = base_ms.saturating_mul(1u64 << attempt.min(6));
            let jitter = (random_seed() % 17) + 3;
            Duration::from_millis(exp.saturating_add(jitter))
        }
    } else {
        let exp = base_ms.saturating_mul(1u64 << attempt.min(6));
        let jitter = (random_seed() % 17) + 3;
        Duration::from_millis(exp.saturating_add(jitter))
    };
    let cap = remaining.saturating_sub(Duration::from_millis(1));
    Some(raw.min(cap))
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn send_with_failover(
    state: &AppState,
    runtime: Option<&ServerRuntime>,
    endpoint: &str,
    payload: &Value,
    ids: &RequestIds,
    _outbound_w3c: Option<()>,
    preferred_backend: Option<&str>,
    prefix_hash: Option<u64>,
) -> Result<ProxyOutcome, ProxyFailoverError> {
    let mut tried: Vec<String> = Vec::new();
    let mut retries = 0usize;
    let mut last_err = String::from("no_healthy_backends");
    let mut last_is_timeout = false;
    let deadline = Instant::now() + Duration::from_secs(state.cfg.request_timeout_secs.max(1));

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(ProxyFailoverError {
                message: if last_err == "no_healthy_backends" {
                    "upstream request timed out".to_string()
                } else {
                    last_err
                },
                retries,
                tried,
                is_timeout: true,
            });
        }

        let max_skew = crate::backend::BackendPool::prefix_affinity_max_skew();
        let picked = match state
            .pool
            .pick_with_affinity(&tried, preferred_backend, prefix_hash, max_skew)
            .await
        {
            Some(b) => Some(b),
            None if !tried.is_empty() && retries <= state.cfg.max_retries => {
                // Single-backend or all-backends-tried fallback so retries (429/5xx) can hit
                // an available backend again.
                state
                    .pool
                    .pick_with_affinity(&[], preferred_backend, prefix_hash, max_skew)
                    .await
            }
            None => None,
        };
        let Some(backend) = picked else {
            return Err(ProxyFailoverError {
                message: last_err,
                retries,
                tried,
                is_timeout: last_is_timeout,
            });
        };
        if !tried.iter().any(|u| u == &backend.url) {
            tried.push(backend.url.clone());
        }
        let backend_guard = backend.track_in_flight();
        backend.total_requests.fetch_add(1, Ordering::Relaxed);

        let url = format!("{}{}", backend.url, endpoint);
        let req = state
            .client
            .post(&url)
            .timeout(remaining)
            .header("x-request-id", &ids.request_id)
            .header("x-trace-id", &ids.trace_id);
        let send_res = req.json(payload).send().await;

        match send_res {
            Ok(resp) if resp.status() == StatusCode::TOO_MANY_REQUESTS => {
                let ra_hdr = resp
                    .headers()
                    .get("retry-after")
                    .and_then(|v| v.to_str().ok())
                    .map(ToString::to_string);
                if retries < state.cfg.max_retries {
                    if let Some(_budget_guard) = try_acquire_retry_budget(state, runtime) {
                        let rem = deadline.saturating_duration_since(Instant::now());
                        if let Some(delay) = compute_retry_backoff(
                            state.cfg.retry_backoff_ms,
                            retries,
                            ra_hdr.as_deref(),
                            rem,
                        ) {
                            drop(resp);
                            drop(backend_guard);
                            retries += 1;
                            state.metrics.retries_total.fetch_add(1, Ordering::Relaxed);
                            last_err = "upstream_429".to_string();
                            last_is_timeout = false;
                            warn!(
                                request_id = %ids.request_id,
                                trace_id = %ids.trace_id,
                                backend = %backend.url,
                                delay_ms = delay.as_millis() as u64,
                                retries,
                                "Retrying after 429"
                            );
                            tokio::time::sleep(delay).await;
                            continue;
                        }
                    }
                }
                return Ok(ProxyOutcome {
                    response: resp,
                    backend,
                    backend_guard,
                    retries,
                });
            }
            Ok(resp) if resp.status().is_server_error() => {
                let code = resp.status();
                backend.record_failure().await;
                last_err = format!("upstream_5xx: {}", code);
                last_is_timeout = false;
                if retries < state.cfg.max_retries {
                    if let Some(_budget_guard) = try_acquire_retry_budget(state, runtime) {
                        let rem = deadline.saturating_duration_since(Instant::now());
                        if let Some(delay) =
                            compute_retry_backoff(state.cfg.retry_backoff_ms, retries, None, rem)
                        {
                            drop(resp);
                            drop(backend_guard);
                            retries += 1;
                            state.metrics.retries_total.fetch_add(1, Ordering::Relaxed);
                            warn!(
                                request_id = %ids.request_id,
                                trace_id = %ids.trace_id,
                                backend = %backend.url,
                                %code,
                                delay_ms = delay.as_millis() as u64,
                                retries,
                                "Retrying after 5xx"
                            );
                            tokio::time::sleep(delay).await;
                            continue;
                        }
                    }
                }
                if state.cfg.max_retries == 0 {
                    return Ok(ProxyOutcome {
                        response: resp,
                        backend,
                        backend_guard,
                        retries,
                    });
                }
                drop(resp);
                drop(backend_guard);
                return Err(ProxyFailoverError {
                    message: last_err,
                    retries,
                    tried,
                    is_timeout: false,
                });
            }
            Ok(resp) => {
                // 2xx, 3xx, 400/404/422 etc. (never retry 4xx client errors)
                return Ok(ProxyOutcome {
                    response: resp,
                    backend,
                    backend_guard,
                    retries,
                });
            }
            Err(e) => {
                drop(backend_guard);
                backend.record_failure().await;
                last_is_timeout = e.is_timeout();
                last_err = if last_is_timeout {
                    format!("upstream_timeout: {}", e)
                } else {
                    format!("transport_error: {}", e)
                };
                if retries < state.cfg.max_retries {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if !rem.is_zero() {
                        if let Some(_budget_guard) = try_acquire_retry_budget(state, runtime) {
                            if let Some(delay) = compute_retry_backoff(
                                state.cfg.retry_backoff_ms,
                                retries,
                                None,
                                rem,
                            ) {
                                retries += 1;
                                state.metrics.retries_total.fetch_add(1, Ordering::Relaxed);
                                warn!(
                                    request_id = %ids.request_id,
                                    trace_id = %ids.trace_id,
                                    backend = %backend.url,
                                    error = %e,
                                    retries,
                                    "Retrying after transport error"
                                );
                                tokio::time::sleep(delay).await;
                                continue;
                            }
                        }
                    }
                }
                return Err(ProxyFailoverError {
                    message: last_err,
                    retries,
                    tried,
                    is_timeout: last_is_timeout,
                });
            }
        }
    }
}

pub(crate) fn backfill_openai_envelope(v: &mut Value, created_ts: i64) {
    let Some(obj) = v.as_object_mut() else {
        return;
    };
    if !obj.contains_key("created") || obj.get("created").map(|x| x.is_null()).unwrap_or(false) {
        obj.insert("created".to_string(), serde_json::json!(created_ts));
    }
    if !obj.contains_key("system_fingerprint")
        || obj
            .get("system_fingerprint")
            .map(|x| x.is_null())
            .unwrap_or(false)
    {
        obj.insert(
            "system_fingerprint".to_string(),
            Value::String("fp_spark_plug".to_string()),
        );
    }
    if let Some(usage) = obj.get_mut("usage").and_then(|u| u.as_object_mut()) {
        match usage.get_mut("prompt_tokens_details") {
            Some(Value::Object(ptd)) => {
                if !ptd.contains_key("cached_tokens")
                    || ptd
                        .get("cached_tokens")
                        .map(|x| x.is_null())
                        .unwrap_or(false)
                {
                    ptd.insert("cached_tokens".to_string(), serde_json::json!(0));
                }
            }
            Some(Value::Null) | None => {
                usage.insert(
                    "prompt_tokens_details".to_string(),
                    serde_json::json!({ "cached_tokens": 0 }),
                );
            }
            _ => {}
        }
        match usage.get_mut("completion_tokens_details") {
            Some(Value::Object(ctd)) => {
                if !ctd.contains_key("reasoning_tokens")
                    || ctd
                        .get("reasoning_tokens")
                        .map(|x| x.is_null())
                        .unwrap_or(false)
                {
                    ctd.insert("reasoning_tokens".to_string(), serde_json::json!(0));
                }
            }
            Some(Value::Null) | None => {
                usage.insert(
                    "completion_tokens_details".to_string(),
                    serde_json::json!({ "reasoning_tokens": 0 }),
                );
            }
            _ => {}
        }
    }
}

pub(crate) fn maybe_apply_proxy_gen_defaults(state: &AppState, payload: &mut Value) {
    let has_custom_gen = (state.cfg.generation_config != "auto"
        && state.cfg.generation_config != "vllm")
        || state.cfg.override_generation_config.is_some();
    if !has_custom_gen {
        return;
    }
    if let Some(obj) = payload.as_object_mut() {
        if !obj.contains_key("temperature") {
            obj.insert(
                "temperature".to_string(),
                serde_json::json!(state.default_sampling.temperature),
            );
        }
        if !obj.contains_key("top_p") {
            obj.insert(
                "top_p".to_string(),
                serde_json::json!(state.default_sampling.top_p),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_proxy_inference(
    state: Arc<AppState>,
    runtime: Option<Arc<ServerRuntime>>,
    headers: HeaderMap,
    mut payload: Value,
    endpoint: &'static str,
    model: String,
    ids: RequestIds,
    tenant: Option<String>,
    priority: Priority,
    stream: bool,
    user: Option<String>,
) -> Response {
    maybe_apply_proxy_gen_defaults(&state, &mut payload);

    let req_start = Instant::now();
    let est_tokens = estimate_prompt_chars(&payload) / 4;
    let effective_tenant = tenant.clone().or_else(|| {
        let body_user = payload.get("user").and_then(|v| v.as_str());
        Some(crate::security::extract_tenant_key_with_user(
            &headers,
            body_user,
            None,
        ))
    });
    let queue_sys_start = SystemTime::now();
    let (slot_guard, queue_wait_ms) = match acquire_queue_slot_with_meta(
        &state,
        priority,
        est_tokens,
        effective_tenant,
        &ids.request_id,
    )
    .await
    {
        Ok(res) => res,
        Err(e) => {
            return e.into_response();
        }
    };
    let mut guard = InFlightGuard::new(&state.metrics, Some(slot_guard), None, None);

    let prefix_hash = compute_prefix_hash(&headers, &payload);
    let preferred_backend = match prefix_hash {
        Some(h) => state.kv_locality.lookup(h).await.map(|(url, _tier)| url),
        None => None,
    };
    let req_timeout = Duration::from_secs(state.cfg.request_timeout_secs.max(1));
    let stream_deadline = tokio::time::Instant::from_std(req_start + req_timeout);

    let outcome = match send_with_failover(
        &state,
        runtime.as_deref(),
        endpoint,
        &payload,
        &ids,
        None,
        preferred_backend.as_deref(),
        prefix_hash,
    )
    .await
    {
        Ok(o) => o,
        Err(fail_err) => {
            guard.mark_completed();
            drop(guard);
            state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            let total_ms = req_start.elapsed().as_millis() as u64;
            state.metrics.record_latency(total_ms);
            let err_status: u16 = if fail_err.is_timeout { 504 } else { 503 };
            error!(
                request_id = %ids.request_id,
                trace_id = %ids.trace_id,
                error = %fail_err.message,
                status = err_status,
                "Inference request failed"
            );
            let api_err = if fail_err.is_timeout {
                ApiError::gateway_timeout(fail_err.message)
            } else {
                ApiError::service_unavailable(fail_err.message)
            };
            return api_err.with_request_id(&ids.request_id).into_response();
        }
    };

    let ProxyOutcome {
        response: resp,
        backend,
        backend_guard,
        retries,
    } = outcome;
    let ttfb_ms_f64 = req_start.elapsed().as_secs_f64() * 1000.0;
    let hdr_ttft_ms = resp
        .headers()
        .get("x-ttft-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0);

    guard.set_backend(backend_guard);
    let status = resp.status();

    let is_openai_endpoint =
        endpoint == "/v1/chat/completions" || endpoint == "/v1/completions";
    let fallback_created = Utc::now().timestamp();

    if stream && status.is_success() {
        backend.record_success().await;
        if let Some(h) = prefix_hash {
            state
                .kv_locality
                .record(h, backend.url.clone(), est_tokens)
                .await;
        }
        let state_cl = state.clone();
        let runtime_cl = runtime.clone();
        let tenant_cl = tenant.clone();
        let ids_cl = ids.clone();
        let backend_url = backend.url.clone();
        let mut byte_stream = resp.bytes_stream();
        let completed_flag = guard.completed_flag();
        let endpoint_str = endpoint.to_string();
        let model_cl = model.clone();
        let prio_str = priority.as_str().to_string();
        let user_cl = user.clone();

        let wrapped = async_stream::stream! {
            let mut ttft_ms: Option<u64> = None;
            let mut prev_chunk_at: Option<Instant> = None;
            let mut stream_prompt_toks: Option<u64> = None;
            let mut stream_comp_toks: Option<u64> = None;
            let mut finish_reason_seen: Option<String> = None;
            let mut sse_buf = String::new();
            let mut byte_buf: Vec<u8> = Vec::new();
            let mut timed_out = false;
            loop {
                let next_res = match tokio::time::timeout_at(stream_deadline, byte_stream.next()).await {
                    Ok(Some(res)) => res,
                    Ok(None) => break,
                    Err(_) => {
                        timed_out = true;
                        break;
                    }
                };
                match next_res {
                    Ok(bytes) => {
                        let now = Instant::now();
                        if ttft_ms.is_none() {
                            let ms_f = now.duration_since(req_start).as_secs_f64() * 1000.0;
                            ttft_ms = Some(ms_f.round() as u64);
                            state_cl.metrics.record_ttft_precise(ms_f, state_cl.cfg.ttft_slo_ms);
                        } else if let Some(prev) = prev_chunk_at {
                            state_cl.metrics.record_itl_seconds(now.duration_since(prev).as_secs_f64());
                        }
                        prev_chunk_at = Some(now);
                        if is_openai_endpoint {
                            byte_buf.extend_from_slice(&bytes);
                            let mut out_chunk: Vec<u8> = Vec::new();
                            while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
                                let line_bytes: Vec<u8> = byte_buf.drain(..=pos).collect();
                                let line_str = String::from_utf8_lossy(&line_bytes);
                                let line_ending = if line_str.ends_with("\r\n") {
                                    "\r\n"
                                } else {
                                    "\n"
                                };
                                let trimmed = line_str.trim();
                                if let Some(rest) = trimmed.strip_prefix("data:") {
                                    let payload_str = rest.trim();
                                    if payload_str != "[DONE]" {
                                        if let Ok(mut v) = serde_json::from_str::<Value>(payload_str) {
                                            if let Some(p) = v
                                                .pointer("/usage/prompt_tokens")
                                                .or_else(|| v.pointer("/usage/input_tokens"))
                                                .and_then(|x| x.as_u64())
                                            {
                                                stream_prompt_toks = Some(p);
                                            }
                                            if let Some(c) = v
                                                .pointer("/usage/completion_tokens")
                                                .or_else(|| v.pointer("/usage/output_tokens"))
                                                .and_then(|x| x.as_u64())
                                            {
                                                stream_comp_toks = Some(c);
                                            }
                                            if let Some(fr) = v
                                                .pointer("/choices/0/finish_reason")
                                                .and_then(|x| x.as_str())
                                            {
                                                finish_reason_seen = Some(fr.to_string());
                                            }
                                            backfill_openai_envelope(&mut v, fallback_created);
                                            let formatted = format!("data: {}{}", v, line_ending);
                                            out_chunk.extend_from_slice(formatted.as_bytes());
                                            continue;
                                        }
                                    }
                                }
                                out_chunk.extend_from_slice(&line_bytes);
                            }
                            if !out_chunk.is_empty() {
                                yield Ok::<Bytes, std::io::Error>(Bytes::from(out_chunk));
                            }
                        } else {
                            if let Ok(s) = std::str::from_utf8(&bytes) {
                                sse_buf.push_str(s);
                                while let Some(pos) = sse_buf.find('\n') {
                                    let line = sse_buf[..pos].trim();
                                    if let Some(json_str) = line.strip_prefix("data: ") {
                                        if json_str.contains("\"usage\"") {
                                            if let Ok(v) = serde_json::from_str::<Value>(json_str) {
                                                if let Some(p) = v
                                                    .pointer("/usage/prompt_tokens")
                                                    .or_else(|| v.pointer("/usage/input_tokens"))
                                                    .and_then(|x| x.as_u64())
                                                {
                                                    stream_prompt_toks = Some(p);
                                                }
                                                if let Some(c) = v
                                                    .pointer("/usage/completion_tokens")
                                                    .or_else(|| v.pointer("/usage/output_tokens"))
                                                    .and_then(|x| x.as_u64())
                                                {
                                                    stream_comp_toks = Some(c);
                                                }
                                            }
                                        }
                                    }
                                    sse_buf.drain(..=pos);
                                }
                            }
                            yield Ok::<Bytes, std::io::Error>(bytes);
                        }
                    }
                    Err(e) => {
                        if e.is_timeout() || tokio::time::Instant::now() >= stream_deadline {
                            timed_out = true;
                            break;
                        }
                        yield Err(std::io::Error::other(e.to_string()));
                        break;
                    }
                }
            }
            if timed_out {
                completed_flag.store(true, Ordering::Release);
                state_cl.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                let total_ms = req_start.elapsed().as_millis() as u64;
                state_cl.metrics.record_latency(total_ms);
                let err_ev = ApiError::gateway_timeout("Streaming upstream request timed out")
                    .with_request_id(&ids_cl.request_id)
                    .to_sse_event();
                yield Ok::<Bytes, std::io::Error>(Bytes::from(err_ev));
                return;
            }
            if is_openai_endpoint && !byte_buf.is_empty() {
                let tail_str = String::from_utf8_lossy(&byte_buf);
                let trimmed = tail_str.trim();
                let mut flushed = false;
                if let Some(rest) = trimmed.strip_prefix("data:") {
                    let payload_str = rest.trim();
                    if payload_str != "[DONE]" {
                        if let Ok(mut v) = serde_json::from_str::<Value>(payload_str) {
                            if let Some(p) = v
                                .pointer("/usage/prompt_tokens")
                                .or_else(|| v.pointer("/usage/input_tokens"))
                                .and_then(|x| x.as_u64())
                            {
                                stream_prompt_toks = Some(p);
                            }
                            if let Some(c) = v
                                .pointer("/usage/completion_tokens")
                                .or_else(|| v.pointer("/usage/output_tokens"))
                                .and_then(|x| x.as_u64())
                            {
                                stream_comp_toks = Some(c);
                            }
                            if let Some(fr) = v
                                .pointer("/choices/0/finish_reason")
                                .and_then(|x| x.as_str())
                            {
                                finish_reason_seen = Some(fr.to_string());
                            }
                            backfill_openai_envelope(&mut v, fallback_created);
                            let formatted = format!("data: {}\n\n", v);
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(formatted));
                            flushed = true;
                        }
                    }
                }
                if !flushed {
                    yield Ok::<Bytes, std::io::Error>(Bytes::from(byte_buf));
                }
            }
            completed_flag.store(true, Ordering::Release);
            if let (Some(p), Some(c)) = (stream_prompt_toks, stream_comp_toks) {
                state_cl.metrics.record_tokens(p, c);
                record_tenant_tokens(runtime_cl.as_deref(), tenant_cl.as_deref(), p, c);
            }
            let fr = finish_reason_seen.as_deref().unwrap_or("stop");
            state_cl.metrics.record_request_success(fr);
            state_cl.metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
            let total_ms = req_start.elapsed().as_millis() as u64;
            state_cl.metrics.record_latency(total_ms);
        };

        let guarded = GuardedStream::new(wrapped, guard);
        let mut out_resp = Response::new(Body::from_stream(guarded));
        *out_resp.status_mut() = status;
        out_resp.headers_mut().insert(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        out_resp.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        attach_request_headers(out_resp.headers_mut(), &ids);
        return out_resp;
    }

    // Non-streaming path
    let mut body_bytes = match tokio::time::timeout_at(stream_deadline, resp.bytes()).await {
        Ok(Ok(b)) => b,
        Ok(Err(e)) if e.is_timeout() || tokio::time::Instant::now() >= stream_deadline => {
            guard.mark_completed();
            drop(guard);
            backend.record_failure().await;
            state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            return ApiError::gateway_timeout("Upstream response body timed out")
                .with_request_id(&ids.request_id)
                .into_response();
        }
        Ok(Err(e)) => {
            guard.mark_completed();
            drop(guard);
            backend.record_failure().await;
            state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            return ApiError::bad_gateway(e.to_string())
                .with_request_id(&ids.request_id)
                .into_response();
        }
        Err(_) => {
            guard.mark_completed();
            drop(guard);
            backend.record_failure().await;
            state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
            return ApiError::gateway_timeout("Upstream response body timed out")
                .with_request_id(&ids.request_id)
                .into_response();
        }
    };

    guard.mark_completed();
    drop(guard);

    let total_ms_f64 = req_start.elapsed().as_secs_f64() * 1000.0;
    let total_ms = total_ms_f64.round() as u64;
    state.metrics.record_latency(total_ms);

    let mut prompt_toks = None;
    let mut comp_toks = None;
    let mut recorded_ttft_ms = ttfb_ms_f64.min(total_ms_f64);

    if status.is_success() {
        backend.record_success().await;
        if let Some(h) = prefix_hash {
            state
                .kv_locality
                .record(h, backend.url.clone(), est_tokens)
                .await;
        }
        state.metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
        let mut finish_reason = "stop".to_string();
        if let Ok(mut v) = serde_json::from_slice::<Value>(&body_bytes) {
            if let Some(json_ttft) = v
                .pointer("/spark_plug_native/ttft_ms")
                .and_then(|x| x.as_f64())
                .filter(|x| x.is_finite() && *x >= 0.0)
            {
                recorded_ttft_ms = json_ttft.min(total_ms_f64);
            } else if let Some(h_ttft) = hdr_ttft_ms {
                recorded_ttft_ms = h_ttft.min(total_ms_f64);
            }
            if let Some(fr) = v
                .pointer("/choices/0/finish_reason")
                .or_else(|| v.get("stop_reason"))
                .and_then(|x| x.as_str())
            {
                finish_reason = fr.to_string();
            }
            prompt_toks = v
                .pointer("/usage/prompt_tokens")
                .or_else(|| v.pointer("/usage/input_tokens"))
                .and_then(|x| x.as_u64());
            comp_toks = v
                .pointer("/usage/completion_tokens")
                .or_else(|| v.pointer("/usage/output_tokens"))
                .and_then(|x| x.as_u64());
            if let (Some(p), Some(c)) = (prompt_toks, comp_toks) {
                state.metrics.record_tokens(p, c);
                record_tenant_tokens(runtime.as_deref(), tenant.as_deref(), p, c);
            }
            if is_openai_endpoint && v.is_object() {
                backfill_openai_envelope(&mut v, fallback_created);
                if let Ok(encoded) = serde_json::to_vec(&v) {
                    body_bytes = Bytes::from(encoded);
                }
            }
        } else if let Some(h_ttft) = hdr_ttft_ms {
            recorded_ttft_ms = h_ttft.min(total_ms_f64);
        }
        state
            .metrics
            .record_ttft_precise(recorded_ttft_ms, state.cfg.ttft_slo_ms);
        state.metrics.record_request_success(&finish_reason);
    } else {
        state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
    }

    info!(
        request_id = %ids.request_id,
        trace_id = %ids.trace_id,
        backend = %backend.url,
        status = status.as_u16(),
        queue_wait_ms,
        total_ms,
        prompt_toks = ?prompt_toks,
        comp_toks = ?comp_toks,
        "Completed inference request"
    );


    if !status.is_success() {
        return normalize_upstream_error(status, &body_bytes, &ids.request_id).into_response();
    }

    let mut out_resp = Response::new(Body::from(body_bytes));
    *out_resp.status_mut() = status;
    out_resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    attach_request_headers(out_resp.headers_mut(), &ids);
    out_resp
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_wave4_sampling_bounds_mode_both_400_and_200() {
        let valid_cases = vec![
            json!({"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0}),
            json!({"min_p": 1.0, "presence_penalty": -2.0, "frequency_penalty": 2.0, "repetition_penalty": 0.01}),
            json!({"presence_penalty": 2.0, "frequency_penalty": -2.0}),
            json!({"typical_p": 1.0, "top_a": 0.0, "epsilon_cutoff": 0.0, "eta_cutoff": 0.0, "seed": 42}),
            json!({"logprobs": true, "top_logprobs": 0}),
            json!({"logprobs": true, "top_logprobs": 20}),
            json!({"allowed_token_ids": [1, 2, 3], "logit_bias": {"10": 1.5, "11": -2.0}}),
            json!({"bad_words": ["forbidden", "New York"], "bad_words_ids": [[1, 2], [3]]}),
            json!({"num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 5}),
        ];
        for p in valid_cases {
            validate_common_sampling_for_endpoint(&p, false, EndpointKind::Chat, "rid-ok")
                .unwrap_or_else(|e| panic!("expected ok for {}, got {}", p, e));
        }

        let invalid_cases = vec![
            json!({"temperature": -0.1}),
            json!({"top_p": 0.0}),
            json!({"top_p": -0.2}),
            json!({"top_p": 1.01}),
            json!({"top_k": -2}),
            json!({"min_p": -0.01}),
            json!({"min_p": 1.01}),
            json!({"presence_penalty": -2.1}),
            json!({"presence_penalty": 2.1}),
            json!({"frequency_penalty": -2.1}),
            json!({"frequency_penalty": 2.1}),
            json!({"repetition_penalty": 0.0}),
            json!({"repetition_penalty": -1.0}),
            json!({"typical_p": 0.0}),
            json!({"typical_p": 1.5}),
            json!({"top_a": -0.1}),
            json!({"epsilon_cutoff": -0.01}),
            json!({"eta_cutoff": -0.01}),
            json!({"seed": "42"}),
            json!({"seed": 1.5}),
            json!({"logprobs": true, "top_logprobs": 21}),
            json!({"logprobs": true, "top_logprobs": -1}),
            json!({"logprobs": false, "top_logprobs": 5}),
            json!({"top_logprobs": 5}),
            json!({"logprobs": 5}),
            json!({"prompt_logprobs": -1}),
            json!({"allowed_token_ids": []}),
            json!({"allowed_token_ids": [-1]}),
            json!({"logit_bias": {"not_an_int": 1.0}}),
            json!({"logit_bias": {"+10": 1.0}}),
            json!({"logit_bias": {"": 1.0}}),
            json!({"logit_bias": {"10": "bad"}}),
            json!({"bad_words": [""]}),
            json!({"bad_words_ids": [[]]}),
            json!({"bad_words_ids": [[-1]]}),
            json!({"num_speculative_tokens": 0}),
            json!({"prompt_lookup_min": 0}),
            json!({"prompt_lookup_max": 0}),
            json!({"prompt_lookup_max": -1}),
            json!({"prompt_lookup_min": 5, "prompt_lookup_max": 0}),
            json!({"prompt_lookup_min": 5, "prompt_lookup_max": 2}),
        ];
        for p in invalid_cases {
            let err = validate_common_sampling_for_endpoint(&p, false, EndpointKind::Chat, "rid-bad")
                .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST, "for payload {}", p);
            assert_eq!(err.request_id.as_deref(), Some("rid-bad"));
        }
    }

    #[test]
    fn test_completions_endpoint_allows_integer_logprobs_and_rejects_negative() {
        let ok = json!({"prompt": "hi", "logprobs": 5, "prompt_logprobs": 3});
        validate_common_sampling_for_endpoint(&ok, false, EndpointKind::Completions, "rid-c").unwrap();

        let bad = json!({"prompt": "hi", "logprobs": -1});
        let err = validate_common_sampling_for_endpoint(&bad, false, EndpointKind::Completions, "rid-c")
            .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn test_validate_allowed_token_ids_vocab_upper_bound() {
        let p = json!({"allowed_token_ids": [99_999_999]});
        validate_common_sampling(&p, false, "rid-v").unwrap();
        let err = validate_allowed_token_ids_vocab(&p, 201024, "rid-v").unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);
        assert_eq!(err.body.error.param.as_deref(), Some("allowed_token_ids"));
    }

    fn make_dummy_preprocessed(total_tokens: usize) -> Arc<PreprocessedImage> {
        Arc::new(PreprocessedImage {
            raw_sha256: [0x11; 32],
            preprocess_config_hash: [0x22; 32],
            orig_size: (28, 28),
            best_resolution: [28, 28],
            grid_rows: 1,
            grid_cols: 1,
            num_tiles: 1,
            tile_size: 28,
            merged_h: 1,
            merged_w: total_tokens,
            tokens_per_tile: total_tokens,
            total_tokens,
            pixel_values: vec![0.0; 3 * 28 * 28],
            local_mrope_coords: (0..total_tokens).map(|i| [0, 0, i as i32]).collect(),
            mrope_pos_advance: total_tokens as i32 + 1,
        })
    }

    #[test]
    fn test_multimodal_literal_marker_collision_and_bos_preservation() {
        use crate::chat_template::ChatTemplateEngine;

        let mock_tok = |text: &str, add_special: bool| -> Result<Vec<u32>, EngineError> {
            let mut toks = Vec::new();
            if add_special {
                toks.push(999); // BOS token
            }
            for b in text.bytes() {
                toks.push((b as u32 % 100) + 10);
            }
            Ok(toks)
        };

        let pre = make_dummy_preprocessed(3);
        let images = vec![ValidatedImagePart {
            preprocessed: Some(pre),
        }];

        // 1. Literal "<|content_image|>" in user text must NOT hijack the MM item offset!
        let tmpl = ChatTemplateEngine::load(
            Some("{% for m in messages %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endfor %}"),
            None,
        )
        .unwrap();
        let rendered = tmpl
            .render_payload(&json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "literal <|content_image|> first "},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                        {"type": "text", "text": " end"}
                    ]
                }]
            }))
            .unwrap();
        assert_eq!(rendered.image_marker_spans.len(), 1);
        let prefix_len_with_bos = mock_tok("literal <|content_image|> first ", true)
            .unwrap()
            .len();

        let (ei, est) = assemble_multimodal_token_ids_with_tokenizer(
            mock_tok,
            rendered.text.clone(),
            &rendered.image_marker_spans,
            true,
            &images,
            "<|image|>",
            777,
            4096,
            Some(16),
            None,
            "messages",
            "rid-lit",
        )
        .unwrap();
        match ei {
            EngineInput::Multimodal {
                token_ids,
                mm_inputs,
                ..
            } => {
                assert_eq!(token_ids.len(), est);
                assert_eq!(token_ids[0], 999);
                assert_eq!(mm_inputs.len(), 1);
                assert_eq!(mm_inputs[0].offset, prefix_len_with_bos);
                assert_eq!(mm_inputs[0].len, 3);
                assert_eq!(
                    &token_ids[prefix_len_with_bos..prefix_len_with_bos + 3],
                    &[777, 777, 777]
                );
            }
            other => panic!("expected Multimodal, got {:?}", other),
        }

        // 2. Image-first prompt (segments[0] is empty) preserves BOS when add_special_tokens=true
        let img_first_rendered = tmpl
            .render_payload(&json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                        {"type": "text", "text": "describe"}
                    ]
                }]
            }))
            .unwrap();
        assert_eq!(img_first_rendered.image_marker_spans, vec![(0, "<|content_image|>".len())]);

        let (ei_bos, _) = assemble_multimodal_token_ids_with_tokenizer(
            mock_tok,
            img_first_rendered.text.clone(),
            &img_first_rendered.image_marker_spans,
            true,
            &images,
            "<|image|>",
            777,
            4096,
            Some(16),
            None,
            "messages",
            "rid-bos",
        )
        .unwrap();
        match ei_bos {
            EngineInput::Multimodal {
                token_ids,
                mm_inputs,
                ..
            } => {
                assert_eq!(token_ids[0], 999, "BOS must be preserved when image is first");
                assert_eq!(mm_inputs[0].offset, 1);
                assert_eq!(&token_ids[1..4], &[777, 777, 777]);
            }
            other => panic!("expected Multimodal, got {:?}", other),
        }

        // 3. With add_special_tokens=false and image-first, no BOS is injected
        let (ei_no_bos, _) = assemble_multimodal_token_ids_with_tokenizer(
            mock_tok,
            img_first_rendered.text,
            &img_first_rendered.image_marker_spans,
            false,
            &images,
            "<|image|>",
            777,
            4096,
            Some(16),
            None,
            "messages",
            "rid-nobos",
        )
        .unwrap();
        match ei_no_bos {
            EngineInput::Multimodal {
                token_ids,
                mm_inputs,
                ..
            } => {
                assert_eq!(mm_inputs[0].offset, 0);
                assert_eq!(&token_ids[0..3], &[777, 777, 777]);
            }
            other => panic!("expected Multimodal, got {:?}", other),
        }
    }

    #[test]
    fn test_compute_prefix_hash_shared_system_prompt_and_multiturn_stickiness() {
        let headers = HeaderMap::new();
        let big_sys = "S".repeat(4096);

        let req_a = serde_json::json!({
            "messages": [
                {"role": "system", "content": big_sys},
                {"role": "user", "content": "Fix CVE-2024-0001 in libfoo"}
            ]
        });
        let req_b = serde_json::json!({
            "messages": [
                {"role": "system", "content": big_sys},
                {"role": "user", "content": "Fix CVE-2024-9999 in libbar"}
            ]
        });
        let ha = compute_prefix_hash(&headers, &req_a).unwrap();
        let hb = compute_prefix_hash(&headers, &req_b).unwrap();
        assert_ne!(ha, hb, "distinct user prompts with shared system prompt must not collide");

        let req_a_turn2 = serde_json::json!({
            "messages": [
                {"role": "system", "content": big_sys},
                {"role": "user", "content": "Fix CVE-2024-0001 in libfoo"},
                {"role": "assistant", "content": "Inspecting file..."},
                {"role": "tool", "content": "line 1: int x = 0;"}
            ]
        });
        assert_eq!(
            ha,
            compute_prefix_hash(&headers, &req_a_turn2).unwrap(),
            "multi-turn chat must stay sticky to same replica"
        );

        let raw_t1 = serde_json::json!({
            "prompt": format!("<|message_system|>{}<|end_message|><|message_user|>Fix CVE-2024-0001<|end_message|>", big_sys)
        });
        let raw_t2 = serde_json::json!({
            "prompt": format!("<|message_system|>{}<|end_message|><|message_user|>Fix CVE-2024-0001<|end_message|><|message_model|>Checking...<|end_message|>", big_sys)
        });
        let raw_other = serde_json::json!({
            "prompt": format!("<|message_system|>{}<|end_message|><|message_user|>Fix CVE-2024-9999<|end_message|>", big_sys)
        });
        let h_raw_t1 = compute_prefix_hash(&headers, &raw_t1).unwrap();
        let h_raw_t2 = compute_prefix_hash(&headers, &raw_t2).unwrap();
        let h_raw_other = compute_prefix_hash(&headers, &raw_other).unwrap();
        assert_eq!(h_raw_t1, h_raw_t2, "multi-turn raw prompt must stay sticky");
        assert_ne!(h_raw_t1, h_raw_other, "distinct raw prompts with shared system prompt must not collide");
    }
}
