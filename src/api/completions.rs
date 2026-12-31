use crate::api::{
    acquire_queue_slot_with_meta,
    api_error_from_engine_with_param,
    attach_request_headers, determine_priority,
    effective_max_model_len, enforced_max_model_len, estimate_text_tokens, execute_proxy_inference,
    extract_explicit_max_tokens, extract_request_ids, extract_submission_controls,
    extract_truncate_prompt_tokens, extract_user, format_completions_logprobs,
    format_prompt_logprobs,
    mark_runtime_unhealthy_if_dead, parse_u32_vec,
    record_inkling_result_metrics, record_tenant_tokens,
    resolve_model_target, stop_reason_to_value,
    try_build_inkling_sampling_params,
    validate_allowed_token_ids_vocab, validate_common_sampling_for_endpoint,
    validate_context_length, EndpointKind, OpenAiJson, RequestIds,
};
use crate::error::ApiError;
use crate::inkling_engine::engine_core::{ChoiceSink, EngineCoreSubmission};
use crate::inkling_engine::runner::{
    DecodedPromptLogprobEntry, EngineInput, EngineRequest, EngineStreamEvent, FinishReason,
};
use crate::server::{AppState, GuardedStream, InFlightGuard, ResolvedTenant, ServerRuntime};
use axum::body::{Body, Bytes};
use axum::extract::{Extension, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use chrono::Utc;
use futures_util::StreamExt;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

pub(crate) fn build_multi_completion_finish_chunk(
    request_id: &str,
    created: i64,
    model: &str,
    choice_idx: usize,
    finish_reason: &str,
    stop_reason: &Option<crate::inkling_engine::detokenizer::StopReason>,
    prompt_token_ids: Option<&[u32]>,
    output_token_ids: Option<&[u32]>,
    return_token_ids: bool,
) -> Value {
    let mut choice_obj = json!({
        "index": choice_idx,
        "text": "",
        "logprobs": Value::Null,
        "finish_reason": finish_reason,
        "stop_reason": stop_reason_to_value(stop_reason),
    });
    if return_token_ids {
        if let Some(o_ids) = output_token_ids {
            choice_obj
                .as_object_mut()
                .unwrap()
                .insert("token_ids".to_string(), json!(o_ids));
        }
    }
    let mut fin_chunk = json!({
        "id": format!("cmpl-{}", request_id),
        "object": "text_completion",
        "created": created,
        "model": model,
        "system_fingerprint": "fp_spark_plug",
        "choices": [choice_obj]
    });
    if return_token_ids {
        if let Some(p_ids) = prompt_token_ids {
            fin_chunk
                .as_object_mut()
                .unwrap()
                .insert("prompt_token_ids".to_string(), json!(p_ids));
        }
    }
    fin_chunk
}

enum PromptItem {
    Text(String),
    Tokens(Vec<u32>),
}

fn parse_u32_array(arr: &[Value], param: &str, rid: &str) -> Result<Vec<u32>, ApiError> {
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let Some(n) = v.as_i64() else {
            return Err(ApiError::bad_request(format!(
                "Parameter '{}' token IDs must be integers",
                param
            ))
            .with_param(param)
            .with_code("invalid_type")
            .with_request_id(rid));
        };
        if n < 0 || n > u32::MAX as i64 {
            return Err(ApiError::bad_request(format!(
                "Parameter '{}' token ID {} out of range",
                param, n
            ))
            .with_param(param)
            .with_code("invalid_value")
            .with_request_id(rid));
        }
        out.push(n as u32);
    }
    Ok(out)
}

fn parse_completion_prompts(payload: &Value, rid: &str) -> Result<Vec<PromptItem>, ApiError> {
    if let Some(ids) = parse_u32_vec(payload, "prompt_token_ids") {
        if !ids.is_empty() {
            return Ok(vec![PromptItem::Tokens(ids)]);
        }
    }

    match payload.get("prompt") {
        None | Some(Value::Null) => Err(ApiError::bad_request(
            "Parameter 'prompt' or 'prompt_token_ids' is required",
        )
        .with_param("prompt")
        .with_code("invalid_request")
        .with_request_id(rid)),
        Some(Value::String(s)) => {
            if s.is_empty() {
                return Err(ApiError::bad_request("Parameter 'prompt' must not be empty")
                    .with_param("prompt")
                    .with_code("invalid_value")
                    .with_request_id(rid));
            }
            Ok(vec![PromptItem::Text(s.clone())])
        }
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                return Err(ApiError::bad_request("Parameter 'prompt' array must not be empty")
                    .with_param("prompt")
                    .with_code("invalid_value")
                    .with_request_id(rid));
            }
            if arr.iter().all(|v| v.is_string()) {
                let mut items = Vec::with_capacity(arr.len());
                for v in arr {
                    let s = v.as_str().unwrap_or("");
                    if s.is_empty() {
                        return Err(
                            ApiError::bad_request("Parameter 'prompt' strings must not be empty")
                                .with_param("prompt")
                                .with_code("invalid_value")
                                .with_request_id(rid),
                        );
                    }
                    items.push(PromptItem::Text(s.to_string()));
                }
                Ok(items)
            } else if arr.iter().all(|v| v.is_number()) {
                Ok(vec![PromptItem::Tokens(parse_u32_array(
                    arr, "prompt", rid,
                )?)])
            } else if arr.iter().all(|v| v.is_array()) {
                let mut items = Vec::with_capacity(arr.len());
                for v in arr {
                    let inner = v.as_array().unwrap();
                    if inner.is_empty() {
                        return Err(ApiError::bad_request(
                            "Parameter 'prompt' token arrays must not be empty",
                        )
                        .with_param("prompt")
                        .with_code("invalid_value")
                        .with_request_id(rid));
                    }
                    items.push(PromptItem::Tokens(parse_u32_array(
                        inner, "prompt", rid,
                    )?));
                }
                Ok(items)
            } else {
                Err(ApiError::bad_request(
                    "Parameter 'prompt' must be a string, array of strings, array of integers, or array of integer arrays",
                )
                .with_param("prompt")
                .with_code("invalid_type")
                .with_request_id(rid))
            }
        }
        Some(_) => Err(ApiError::bad_request(
            "Parameter 'prompt' must be a string or array",
        )
        .with_param("prompt")
        .with_code("invalid_type")
        .with_request_id(rid)),
    }
}

pub async fn completions(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    tenant: Option<Extension<ResolvedTenant>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    OpenAiJson(payload): OpenAiJson<Value>,
) -> Response {
    let ids = ids
        .map(|Extension(i)| i)
        .unwrap_or_else(|| extract_request_ids(&headers));
    completions_inner_with_ctx(
        state,
        runtime.map(|Extension(r)| r),
        headers,
        payload,
        ids,
        tenant.map(|Extension(t)| t.0),
    )
    .await
}

pub(crate) async fn completions_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    payload: Value,
    ids: RequestIds,
) -> Response {
    completions_inner_with_ctx(state, None, headers, payload, ids, None).await
}

pub(crate) async fn completions_inner_with_ctx(
    state: Arc<AppState>,
    runtime: Option<Arc<ServerRuntime>>,
    headers: HeaderMap,
    mut payload: Value,
    ids: RequestIds,
    tenant: Option<String>,
) -> Response {
    let stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if let Err(e) = validate_common_sampling_for_endpoint(
        &payload,
        stream,
        EndpointKind::Completions,
        &ids.request_id,
    ) {
        return e.into_response();
    }
    let model_target = match resolve_model_target(
        &state,
        runtime.as_deref(),
        payload.get("model"),
        &ids.request_id,
    ) {
        Ok(m) => m,
        Err(e) => return e.into_response(),
    };
    let model = model_target.model_name.clone();
    let prompts = match parse_completion_prompts(&payload, &ids.request_id) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };

    if payload.get("model").is_none() || payload.get("model") == Some(&Value::Null) {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("model".to_string(), Value::String(model.clone()));
        }
    }

    let include_usage = payload
        .pointer("/stream_options/include_usage")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let echo = payload
        .get("echo")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let suffix = payload
        .get("suffix")
        .and_then(|v| v.as_str())
        .map(ToString::to_string);
    let n = payload
        .get("n")
        .and_then(|v| v.as_u64())
        .unwrap_or(1)
        .max(1) as usize;
    let best_of = payload
        .get("best_of")
        .and_then(|v| v.as_u64())
        .map(|v| (v as usize).max(n))
        .unwrap_or(n);
    let return_token_ids = payload
        .get("return_token_ids")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let user = extract_user(&payload);
    let effective_tenant = tenant.clone().or_else(|| {
        Some(crate::security::extract_tenant_key_with_user(
            &headers,
            payload.get("user").and_then(|v| v.as_str()),
            None,
        ))
    });
    let priority = determine_priority(&headers, &payload);
    let created = Utc::now().timestamp();


    // Native Candle engine path

    // Native Pure-Rust + CUDA Inkling engine path
    if let Some(ref eng) = state.inkling_engine {
        let req_start = Instant::now();
        if let Err(e) = validate_allowed_token_ids_vocab(&payload, eng.unpadded_vocab_size(), &ids.request_id) {
            return e.into_response();
        }
        let mut sampling = match try_build_inkling_sampling_params(
            &state,
            &payload,
            None,
            false,
            true,
            &ids.request_id,
        ) {
            Ok(s) => s,
            Err(e) => return e.into_response(),
        };
        sampling.enable_tool_parsing = false;
        sampling.reasoning_parser = Some("none".to_string());

        let max_ctx = effective_max_model_len(&state);
        let explicit_max = extract_explicit_max_tokens(&payload);
        let tok_param = if parse_u32_vec(&payload, "prompt_token_ids")
            .filter(|v| !v.is_empty())
            .is_some()
        {
            "prompt_token_ids"
        } else {
            "prompt"
        };
        let mut engine_inputs: Vec<(EngineInput, String)> = Vec::with_capacity(prompts.len());
        let mut est_tokens = 0usize;
        let tok_sys_start = SystemTime::now();
        for item in prompts {
            match item {
                PromptItem::Text(text) => {
                    if max_ctx > 0 {
                        match eng.tokenize(&text, sampling.add_special_tokens) {
                            Ok(ids_vec) => {
                                est_tokens = est_tokens.saturating_add(ids_vec.len());
                                if let Err(e) = validate_context_length(
                                    max_ctx,
                                    ids_vec.len(),
                                    explicit_max,
                                    sampling.truncate_prompt_tokens,
                                    "prompt",
                                    &ids.request_id,
                                ) {
                                    return e.into_response();
                                }
                                engine_inputs.push((EngineInput::TokenIds(ids_vec), text));
                            }
                            Err(e) => {
                                let api_err = api_error_from_engine_with_param(&e, "prompt", &ids.request_id);
                                return api_err.into_response();
                            }
                        }
                    } else {
                        let est = estimate_text_tokens(&text);
                        est_tokens = est_tokens.saturating_add(est);
                        if let Err(e) = validate_context_length(
                            max_ctx,
                            est,
                            explicit_max,
                            sampling.truncate_prompt_tokens,
                            "prompt",
                            &ids.request_id,
                        ) {
                            return e.into_response();
                        }
                        engine_inputs.push((EngineInput::Prompt(text.clone()), text));
                    }
                }
                PromptItem::Tokens(ids_vec) => {
                    est_tokens = est_tokens.saturating_add(ids_vec.len());
                    if let Err(e) = validate_context_length(
                        max_ctx,
                        ids_vec.len(),
                        explicit_max,
                        sampling.truncate_prompt_tokens,
                        tok_param,
                        &ids.request_id,
                    ) {
                        return e.into_response();
                    }
                    let echo_str = if echo {
                        eng.detokenize(&ids_vec, true, None, None).unwrap_or_default()
                    } else {
                        String::new()
                    };
                    engine_inputs.push((EngineInput::TokenIds(ids_vec), echo_str));
                }
            }
        }

        let queue_sys_start = SystemTime::now();
        let (slot_guard, queue_wait_ms) = match acquire_queue_slot_with_meta(
            &state,
            priority,
            est_tokens,
            effective_tenant.clone(),
            &ids.request_id,
        )
        .await
        {
            Ok(res) => res,
            Err(e) => {
                return e.into_response();
            }
        };

        let req_timeout = Duration::from_secs(state.cfg.request_timeout_secs.max(1));

        let controls = extract_submission_controls(
            &payload,
            n,
            Some(best_of),
            priority,
            effective_tenant.clone(),
        );

        if stream && engine_inputs.len() == 1 {
            let cancel = Arc::new(AtomicBool::new(false));
            let guard = InFlightGuard::new(
                &state.metrics,
                Some(slot_guard),
                None,
                Some(cancel.clone()),
            );
            let completed_flag = guard.completed_flag();
            let (first_input, echo_text) = engine_inputs.into_iter().next().unwrap();
            let mut choice_sinks = Vec::with_capacity(controls.n);
            let mut rxs = Vec::with_capacity(controls.n);
            let mut mrxs = Vec::with_capacity(controls.n);
            for _ in 0..controls.n {
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<EngineStreamEvent>();
                let (mtx, mrx) = tokio::sync::oneshot::channel();
                choice_sinks.push(ChoiceSink::engine(tx, Some(mtx)));
                rxs.push(rx);
                mrxs.push(Some(mrx));
            }
            let eng_req = EngineRequest {
                input: first_input,
                sampling: sampling.clone(),
                start_in_text: Some(true),
                start_in_thinking: None,
                cancel: Some(cancel.clone()),
            };
            let sub = EngineCoreSubmission {
                req: eng_req,
                n: controls.n,
                best_of: controls.best_of,
                use_beam_search: controls.use_beam_search,
                beam_width: controls.beam_width,
                length_penalty: controls.length_penalty,
                early_stopping: controls.early_stopping,
                priority: controls.priority,
                tenant: controls.tenant.clone(),
                cache_salt: controls.cache_salt.clone(),
                lora_int_id: model_target.lora_int_id,
                lora_name: model_target.lora_name.clone(),
                choice_sinks,
            };
            let req_id = match eng.submit_choices_streaming(sub).await {
                Ok(id) => id,
                Err(e) => {
                    guard.mark_completed();
                    drop(guard);
                    state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    mark_runtime_unhealthy_if_dead(&e, Some(eng), runtime.as_deref());
                    let api_err = api_error_from_engine_with_param(&e, tok_param, &ids.request_id);
                    return api_err.into_response();
                }
            };

            let state_cl = state.clone();
            let runtime_cl = runtime.clone();
            let tenant_cl = tenant.clone();
            let eng_for_err = eng.clone();
            let ids_cl = ids.clone();
            let model_cl = model.clone();
            let prio_str = priority.as_str().to_string();
            let user_cl = user.clone();
            let n_choices = controls.n;
            let err_param = tok_param;
            let stream_deadline = tokio::time::Instant::from_std(req_start + req_timeout);
            let cancel_cl = cancel.clone();

            let sse_stream = async_stream::stream! {
                struct CmplAcc {
                    sent_echo: bool,
                    text_offset: usize,
                    prompt_logprobs: Option<Vec<Option<DecodedPromptLogprobEntry>>>,
                    finished: bool,
                    prompt_tokens: usize,
                    completion_tokens: usize,
                    cached_tokens: usize,
                    ttft_ms: f64,
                    finish_reason: Option<FinishReason>,
                    prev_tok_at: Option<Instant>,
                }
                let mut merged = futures_util::stream::SelectAll::new();
                for (cidx, rx) in rxs.into_iter().enumerate() {
                    let s = futures_util::stream::unfold((cidx, rx), |(idx, mut r)| async move {
                        r.recv().await.map(|ev| ((idx, ev), (idx, r)))
                    });
                    merged.push(Box::pin(s));
                }
                let initial_offset = if echo { echo_text.len() } else { 0 };
                let mut accs: Vec<CmplAcc> = (0..n_choices)
                    .map(|_| CmplAcc {
                        sent_echo: false,
                        text_offset: initial_offset,
                        prompt_logprobs: None,
                        finished: false,
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        cached_tokens: 0,
                        ttft_ms: 0.0,
                        finish_reason: None,
                        prev_tok_at: None,
                    })
                    .collect();

                loop {
                    let item = match tokio::time::timeout_at(stream_deadline, merged.next()).await {
                        Ok(Some(item)) => item,
                        Ok(None) => break,
                        Err(_) => {
                            cancel_cl.store(true, Ordering::Release);
                            eng_for_err.abort_request(req_id);
                            completed_flag.store(true, Ordering::Release);
                            state_cl.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                            let total_ms = req_start.elapsed().as_millis() as u64;
                            state_cl.metrics.record_latency(total_ms);
                            let api_err = ApiError::gateway_timeout("Streaming inference request timed out")
                                .with_request_id(&ids_cl.request_id);
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(api_err.to_sse_event()));
                            return;
                        }
                    };
                    let (choice_idx, ev) = item;
                    match ev {
                        EngineStreamEvent::Reasoning(_) => {}
                        EngineStreamEvent::PromptLogprobs(plps) => {
                            accs[choice_idx].prompt_logprobs = Some(plps);
                        }
                        EngineStreamEvent::TokenLogprob(lp) => {
                            let off = accs[choice_idx].text_offset;
                            accs[choice_idx].text_offset = off + lp.token.len();
                            let lp_val = format_completions_logprobs(&[lp], off);
                            let chunk = json!({
                                "id": format!("cmpl-{}", ids_cl.request_id),
                                "object": "text_completion",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [{"index": choice_idx, "text": "", "logprobs": lp_val, "finish_reason": Value::Null}]
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}\n\n", chunk)));
                        }
                        EngineStreamEvent::Token(delta) => {
                            let now = Instant::now();
                            if let Some(prev) = accs[choice_idx].prev_tok_at {
                                state_cl.metrics.record_itl_seconds(now.duration_since(prev).as_secs_f64());
                            }
                            accs[choice_idx].prev_tok_at = Some(now);
                            let mut out_delta = String::new();
                            if echo && !accs[choice_idx].sent_echo {
                                accs[choice_idx].sent_echo = true;
                                out_delta.push_str(&echo_text);
                            }
                            out_delta.push_str(&delta);
                            if choice_idx == 0 {
                            }
                            let chunk = json!({
                                "id": format!("cmpl-{}", ids_cl.request_id),
                                "object": "text_completion",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [{"index": choice_idx, "text": out_delta, "logprobs": Value::Null, "finish_reason": Value::Null}]
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", chunk)));
                        }
                        EngineStreamEvent::ToolCallStart { .. }
                        | EngineStreamEvent::ToolCallArgsDelta { .. }
                        | EngineStreamEvent::ToolCallEnd { .. } => {}
                        EngineStreamEvent::Done {
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            cumulative_logprob: _,
                            ttft_ms,
                            decode_tps,
                            finish_reason,
                            stop_reason,
                            prompt_token_ids,
                            output_token_ids,
                        } => {
                            if echo && !accs[choice_idx].sent_echo && !echo_text.is_empty() {
                                accs[choice_idx].sent_echo = true;
                                let echo_chunk = json!({
                                    "id": format!("cmpl-{}", ids_cl.request_id),
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_cl,
                                    "system_fingerprint": "fp_spark_plug",
                                    "choices": [{"index": choice_idx, "text": echo_text, "logprobs": Value::Null, "finish_reason": Value::Null}]
                                });
                                yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", echo_chunk)));
                            }
                            if let Some(ref sfx) = suffix {
                                if !sfx.is_empty() {
                                    let sfx_chunk = json!({
                                        "id": format!("cmpl-{}", ids_cl.request_id),
                                        "object": "text_completion",
                                        "created": created,
                                        "model": model_cl,
                                        "system_fingerprint": "fp_spark_plug",
                                        "choices": [{"index": choice_idx, "text": sfx, "logprobs": Value::Null, "finish_reason": Value::Null}]
                                    });
                                    yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", sfx_chunk)));
                                }
                            }
                            if let Some(mrx) = mrxs[choice_idx].take() {
                                if let Ok(Ok(timing)) = tokio::time::timeout(Duration::from_millis(50), mrx).await {
                                    state_cl.metrics.record_engine_timing(&timing);
                                    if completion_tokens > 1 && timing.decode_ms > 0.0 {
                                        state_cl.metrics.record_tpot_seconds(
                                            (timing.decode_ms / 1000.0) / ((completion_tokens - 1) as f64),
                                        );
                                    } else if decode_tps > 0.0 && decode_tps.is_finite() {
                                        state_cl.metrics.record_tpot_seconds(1.0 / decode_tps);
                                    }
                                } else if decode_tps > 0.0 && decode_tps.is_finite() {
                                    state_cl.metrics.record_tpot_seconds(1.0 / decode_tps);
                                }
                            }
                            state_cl.metrics.record_request_success(finish_reason.as_str());
                            accs[choice_idx].finished = true;
                            accs[choice_idx].prompt_tokens = prompt_tokens;
                            accs[choice_idx].completion_tokens = completion_tokens;
                            accs[choice_idx].cached_tokens = cached_tokens;
                            accs[choice_idx].ttft_ms = ttft_ms;
                            accs[choice_idx].finish_reason = Some(finish_reason);

                            let mut choice_obj = json!({
                                "index": choice_idx,
                                "text": "",
                                "logprobs": Value::Null,
                                "finish_reason": finish_reason.as_str(),
                                "stop_reason": stop_reason_to_value(&stop_reason),
                            });
                            if let Some(ref plps) = accs[choice_idx].prompt_logprobs {
                                choice_obj.as_object_mut().unwrap().insert(
                                    "prompt_logprobs".to_string(),
                                    format_prompt_logprobs(plps),
                                );
                            }
                            if return_token_ids {
                                if let Some(ref o_ids) = output_token_ids {
                                    choice_obj.as_object_mut().unwrap().insert("token_ids".to_string(), json!(o_ids));
                                }
                            }
                            let mut finish_chunk = json!({
                                "id": format!("cmpl-{}", ids_cl.request_id),
                                "object": "text_completion",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [choice_obj],
                                "spark_plug_native": {
                                    "engine": "rust+cuda_native",
                                    "ttft_ms": ttft_ms,
                                    "decode_tok_s": decode_tps
                                }
                            });
                            if return_token_ids && choice_idx == 0 {
                                if let Some(ref p_ids) = prompt_token_ids {
                                    finish_chunk.as_object_mut().unwrap().insert("prompt_token_ids".to_string(), json!(p_ids));
                                }
                            }
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", finish_chunk)));

                            if accs.iter().all(|a| a.finished) {
                                completed_flag.store(true, Ordering::Release);
                                let total_prompt = accs.first().map(|a| a.prompt_tokens).unwrap_or(0);
                                let total_cached = accs.first().map(|a| a.cached_tokens).unwrap_or(0);
                                let total_comp: usize = accs.iter().map(|a| a.completion_tokens).sum();
                                let first_ttft = accs.first().map(|a| a.ttft_ms).unwrap_or(0.0);
                                let first_fr = accs
                                    .first()
                                    .and_then(|a| a.finish_reason)
                                    .unwrap_or(FinishReason::Stop);
                                let ttft_u64 = first_ttft.round() as u64;
                                let total_ms = req_start.elapsed().as_millis() as u64;
                                state_cl.metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
                                state_cl.metrics.record_latency(total_ms);
                                state_cl.metrics.record_ttft_precise(first_ttft, state_cl.cfg.ttft_slo_ms);
                                state_cl.metrics.record_tokens(total_prompt as u64, total_comp as u64);
                                record_tenant_tokens(
                                    runtime_cl.as_deref(),
                                    tenant_cl.as_deref(),
                                    total_prompt as u64,
                                    total_comp as u64,
                                );

                                if include_usage {
                                    let usage_chunk = json!({
                                        "id": format!("cmpl-{}", ids_cl.request_id),
                                        "object": "text_completion",
                                        "created": created,
                                        "model": model_cl,
                                        "system_fingerprint": "fp_spark_plug",
                                        "choices": [],
                                        "usage": {
                                            "prompt_tokens": total_prompt,
                                            "completion_tokens": total_comp,
                                            "total_tokens": total_prompt + total_comp,
                                            "prompt_tokens_details": { "cached_tokens": total_cached },
                                            "completion_tokens_details": { "reasoning_tokens": 0 }
                                        }
                                    });
                                    yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", usage_chunk)));
                                }
                                yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]

"));
                                return;
                            }
                        }
                        EngineStreamEvent::Error(err) => {
                            cancel_cl.store(true, Ordering::Release);
                            eng_for_err.abort_request(req_id);
                            completed_flag.store(true, Ordering::Release);
                            state_cl.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                            let total_ms = req_start.elapsed().as_millis() as u64;
                            state_cl.metrics.record_latency(total_ms);
                            mark_runtime_unhealthy_if_dead(&err, Some(&eng_for_err), runtime_cl.as_deref());
                            let api_err = api_error_from_engine_with_param(&err, err_param, &ids_cl.request_id);
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(api_err.to_sse_event()));
                            return;
                        }
                    }
                }
                if !accs.iter().all(|a| a.finished) {
                    cancel_cl.store(true, Ordering::Release);
                    eng_for_err.abort_request(req_id);
                    completed_flag.store(true, Ordering::Release);
                    state_cl.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    let total_ms = req_start.elapsed().as_millis() as u64;
                    state_cl.metrics.record_latency(total_ms);
                    let err = if !eng_for_err.check_health() {
                        crate::inkling_engine::EngineError::engine_dead(
                            eng_for_err
                                .dead_reason()
                                .unwrap_or_else(|| "EngineCore stream closed before Done".to_string()),
                        )
                    } else {
                        crate::inkling_engine::EngineError::internal_cuda("EngineCore stream closed before all choices finished")
                    };
                    mark_runtime_unhealthy_if_dead(&err, Some(&eng_for_err), runtime_cl.as_deref());
                    let api_err = api_error_from_engine_with_param(&err, err_param, &ids_cl.request_id);
                    yield Ok::<Bytes, std::io::Error>(Bytes::from(api_err.to_sse_event()));
                }
            };

            let guarded = GuardedStream::new(sse_stream, guard);
            let mut r = Response::builder()
                .status(StatusCode::OK)
                .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
                .header(axum::http::header::CACHE_CONTROL, "no-cache")
                .body(Body::from_stream(guarded))
                .unwrap();
            attach_request_headers(r.headers_mut(), &ids);
            return r;
        }

        // Non-streaming (or multi-prompt streaming fallback)
        let cancel = Arc::new(AtomicBool::new(false));
        let guard = InFlightGuard::new(
            &state.metrics,
            Some(slot_guard),
            None,
            Some(cancel.clone()),
        );
        let cancel_cl = cancel.clone();
        let gen_res = tokio::time::timeout(req_timeout, async {
            let mut out = Vec::new();
            for (p_idx, (inp, echo_str)) in engine_inputs.into_iter().enumerate() {
                let mut req_sampling = sampling.clone();
                req_sampling.seed = sampling.seed.wrapping_add((p_idx * controls.n) as u64);
                let base_req = EngineRequest {
                    input: inp,
                    sampling: req_sampling,
                    start_in_text: Some(true),
                start_in_thinking: None,
                    cancel: Some(cancel_cl.clone()),
                };
                let candidates = eng
                    .generate_choices_with_lora(
                        base_req,
                        controls.n,
                        controls.best_of,
                        controls.use_beam_search,
                        controls.beam_width,
                        controls.length_penalty,
                        controls.early_stopping,
                        controls.priority,
                        controls.tenant.clone(),
                        controls.cache_salt.clone(),
                        model_target.lora_int_id,
                        model_target.lora_name.clone(),
                    )
                    .await?;
                for (k, c) in candidates.into_iter().enumerate() {
                    out.push((p_idx * controls.n + k, echo_str.clone(), c));
                }
            }
            Ok::<_, crate::inkling_engine::EngineError>(out)
        })
        .await;

        if gen_res.is_err() {
            cancel.store(true, Ordering::Release);
        }
        guard.mark_completed();
        drop(guard);
        let total_ms = req_start.elapsed().as_millis() as u64;
        state.metrics.record_latency(total_ms);

        match gen_res {
            Ok(Ok(items)) => {
                let prompt_tokens: usize = items
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i % controls.n == 0)
                    .map(|(_, (_, _, r))| r.prompt_tokens)
                    .sum();
                let cached_tokens: usize = items
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i % controls.n == 0)
                    .map(|(_, (_, _, r))| r.cached_tokens)
                    .sum();
                let completion_tokens: usize =
                    items.iter().map(|(_, _, r)| r.completion_tokens).sum();
                let ttft_ms = items.first().map(|(_, _, r)| r.ttft_ms).unwrap_or(0.0);
                let decode_tps = items.first().map(|(_, _, r)| r.decode_tps).unwrap_or(0.0);
                let ttft_u64 = ttft_ms.round() as u64;
                state.metrics.requests_ok.fetch_add(1, Ordering::Relaxed);
                state.metrics.record_ttft_precise(ttft_ms, state.cfg.ttft_slo_ms);
                state
                    .metrics
                    .record_tokens(prompt_tokens as u64, completion_tokens as u64);
                record_tenant_tokens(
                    runtime.as_deref(),
                    tenant.as_deref(),
                    prompt_tokens as u64,
                    completion_tokens as u64,
                );
                let first_fr = items
                    .first()
                    .map(|(_, _, r)| r.finish_reason.as_str())
                    .unwrap_or("stop");
                for (_, _, c) in &items {
                    record_inkling_result_metrics(&state, c, c.finish_reason.as_str());
                }
                let preview_raw = items
                    .first()
                    .map(|(_, _, r)| r.text.as_str())
                    .unwrap_or("");

                if stream {
                    let rid_cl = ids.request_id.clone();
                    let model_cl = model.clone();
                    let sse_stream = async_stream::stream! {
                        for (choice_idx, echo_str, c) in items {
                            let mut txt = String::new();
                            let base_off = if echo { echo_str.len() } else { 0 };
                            if echo { txt.push_str(&echo_str); }
                            txt.push_str(&c.text);
                            if let Some(ref sfx) = suffix { txt.push_str(sfx); }
                            let lp_val = if !c.logprobs.is_empty() {
                                format_completions_logprobs(&c.logprobs, base_off)
                            } else {
                                Value::Null
                            };
                            let chunk = json!({
                                "id": format!("cmpl-{}", rid_cl),
                                "object": "text_completion",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [{"index": choice_idx, "text": txt, "logprobs": lp_val, "finish_reason": Value::Null}]
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}\n\n", chunk)));
                            let mut fin_chunk = build_multi_completion_finish_chunk(
                                &rid_cl,
                                created,
                                &model_cl,
                                choice_idx,
                                c.finish_reason.as_str(),
                                &c.stop_reason,
                                c.prompt_token_ids.as_deref(),
                                c.output_token_ids.as_deref(),
                                return_token_ids,
                            );
                            if let Some(ref plps) = c.prompt_logprobs {
                                if let Some(ch_obj) = fin_chunk["choices"]
                                    .as_array_mut()
                                    .and_then(|arr| arr.first_mut())
                                    .and_then(|v| v.as_object_mut())
                                {
                                    ch_obj.insert(
                                        "prompt_logprobs".to_string(),
                                        format_prompt_logprobs(plps),
                                    );
                                }
                            }
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}\n\n", fin_chunk)));
                        }
                        if include_usage {
                            let usage_chunk = json!({
                                "id": format!("cmpl-{}", rid_cl),
                                "object": "text_completion",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": { "cached_tokens": cached_tokens },
                                    "completion_tokens_details": { "reasoning_tokens": 0 }
                                }
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}\n\n", usage_chunk)));
                        }
                        yield Ok::<Bytes, std::io::Error>(Bytes::from_static(b"data: [DONE]\n\n"));
                    };
                    let mut r = Response::builder()
                        .status(StatusCode::OK)
                        .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
                        .header(axum::http::header::CACHE_CONTROL, "no-cache")
                        .body(Body::from_stream(sse_stream))
                        .unwrap();
                    attach_request_headers(r.headers_mut(), &ids);
                    return r;
                }

                let mut choices = Vec::with_capacity(items.len());
                let mut first_prompt_ids = None;
                for (choice_idx, echo_str, c) in items {
                    if first_prompt_ids.is_none() {
                        first_prompt_ids = c.prompt_token_ids.clone();
                    }
                    let mut txt = String::new();
                    let base_off = if echo { echo_str.len() } else { 0 };
                    if echo {
                        txt.push_str(&echo_str);
                    }
                    txt.push_str(&c.text);
                    if let Some(ref sfx) = suffix {
                        txt.push_str(sfx);
                    }
                    let lp_val = if !c.logprobs.is_empty() {
                        format_completions_logprobs(&c.logprobs, base_off)
                    } else {
                        Value::Null
                    };
                    let mut ch = json!({
                        "index": choice_idx,
                        "text": txt,
                        "logprobs": lp_val,
                        "finish_reason": c.finish_reason.as_str(),
                        "stop_reason": stop_reason_to_value(&c.stop_reason),
                    });
                    if let Some(ref plps) = c.prompt_logprobs {
                        ch.as_object_mut()
                            .unwrap()
                            .insert("prompt_logprobs".to_string(), format_prompt_logprobs(plps));
                    }
                    if return_token_ids {
                        if let Some(ref o_ids) = c.output_token_ids {
                            ch.as_object_mut()
                                .unwrap()
                                .insert("token_ids".to_string(), json!(o_ids));
                        }
                    }
                    choices.push(ch);
                }

                let mut resp_json = json!({
                    "id": format!("cmpl-{}", ids.request_id),
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "system_fingerprint": "fp_spark_plug",
                    "choices": choices,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": cached_tokens },
                        "completion_tokens_details": { "reasoning_tokens": 0 }
                    },
                    "spark_plug_native": {
                        "engine": "rust+cuda_native",
                        "ttft_ms": ttft_ms,
                        "decode_tok_s": decode_tps
                    }
                });
                if return_token_ids {
                    if let Some(p_ids) = first_prompt_ids {
                        resp_json
                            .as_object_mut()
                            .unwrap()
                            .insert("prompt_token_ids".to_string(), json!(p_ids));
                    }
                }
                let mut r = (StatusCode::OK, Json(resp_json)).into_response();
                attach_request_headers(r.headers_mut(), &ids);
                return r;
            }
            Ok(Err(e)) => {
                state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                mark_runtime_unhealthy_if_dead(&e, Some(eng), runtime.as_deref());
                let api_err = api_error_from_engine_with_param(&e, tok_param, &ids.request_id);
                return api_err.into_response();
            }
            Err(_) => {
                state.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                return ApiError::gateway_timeout("Native inference request timed out")
                    .with_request_id(&ids.request_id)
                    .into_response();
            }
        }
    }

    // Proxy mode: upfront pre-stream max_model_len check (#103)
    if let Some(max_ctx) = enforced_max_model_len(&state) {
        let explicit_max = extract_explicit_max_tokens(&payload);
        let truncate = extract_truncate_prompt_tokens(&payload);
        let param = if parse_u32_vec(&payload, "prompt_token_ids")
            .filter(|v| !v.is_empty())
            .is_some()
        {
            "prompt_token_ids"
        } else {
            "prompt"
        };
        for item in &prompts {
            let len = match item {
                PromptItem::Text(t) => estimate_text_tokens(t),
                PromptItem::Tokens(ids_vec) => ids_vec.len(),
            };
            if let Err(e) = validate_context_length(
                max_ctx,
                len,
                explicit_max,
                truncate,
                param,
                &ids.request_id,
            ) {
                return e.into_response();
            }
        }
    }

    execute_proxy_inference(
        state,
        runtime,
        headers,
        payload,
        "/v1/completions",
        model,
        ids,
        effective_tenant,
        priority,
        stream,
        user,
    )
    .await
}
