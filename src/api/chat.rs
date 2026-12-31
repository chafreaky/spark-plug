use crate::api::{
    acquire_queue_slot_with_meta, api_error_from_engine,
    attach_request_headers, build_native_multimodal_engine_input,
    determine_priority, effective_max_model_len, enforced_max_model_len,
    estimate_payload_prompt_tokens, estimate_reasoning_tokens, execute_proxy_inference,
    extract_explicit_max_tokens, extract_request_ids, extract_submission_controls,
    extract_truncate_prompt_tokens, extract_user, format_chat_logprob_entry, format_chat_logprobs,
    mark_runtime_unhealthy_if_dead, parse_u32_vec,
    record_inkling_result_metrics, record_tenant_tokens,
    resolve_model_target, stop_reason_to_value,
    try_build_inkling_sampling_params,
    validate_allowed_token_ids_vocab, validate_and_extract_multimodal_parts,
    validate_common_sampling_for_endpoint, validate_context_length, validate_request_media_urls,
    EndpointKind, OpenAiJson, RequestIds, ResolvedModelTarget,
};
use crate::error::ApiError;
use crate::inkling_engine::engine_core::{ChoiceSink, EngineCoreSubmission};
use crate::inkling_engine::runner::{
    EngineInput, EngineRequest, EngineStreamEvent, FinishReason,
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

fn validate_chat_payload(
    state: &AppState,
    runtime: Option<&ServerRuntime>,
    payload: &Value,
    stream: bool,
    rid: &str,
) -> Result<ResolvedModelTarget, ApiError> {
    validate_common_sampling_for_endpoint(payload, stream, EndpointKind::Chat, rid)?;
    let target = resolve_model_target(state, runtime, payload.get("model"), rid)?;

    if let Some(so) = payload.get("stream_options") {
        if !so.is_null() {
            let obj = so.as_object().ok_or_else(|| {
                ApiError::bad_request("Parameter 'stream_options' must be an object")
                    .with_param("stream_options")
                    .with_code("invalid_type")
                    .with_request_id(rid)
            })?;
            if let Some(iu) = obj.get("include_usage") {
                if !iu.is_null() && !iu.is_boolean() {
                    return Err(ApiError::bad_request(
                        "Parameter 'stream_options.include_usage' must be a boolean",
                    )
                    .with_param("stream_options.include_usage")
                    .with_code("invalid_type")
                    .with_request_id(rid));
                }
            }
        }
    }

    let has_token_ids = payload
        .get("prompt_token_ids")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);

    if !has_token_ids {
        let msgs = payload
            .get("messages")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                ApiError::bad_request("Parameter 'messages' must be a non-empty array")
                    .with_param("messages")
                    .with_code("invalid_request")
                    .with_request_id(rid)
            })?;
        if msgs.is_empty() {
            return Err(
                ApiError::bad_request("Parameter 'messages' must not be empty")
                    .with_param("messages")
                    .with_code("invalid_value")
                    .with_request_id(rid),
            );
        }
        for (idx, m) in msgs.iter().enumerate() {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
            if role.is_empty() {
                return Err(ApiError::bad_request(format!(
                    "messages[{}].role must be a non-empty string",
                    idx
                ))
                .with_param("messages")
                .with_code("invalid_value")
                .with_request_id(rid));
            }
        }
        if payload
            .get("continue_final_message")
            .and_then(|v| v.as_bool())
            == Some(true)
            && msgs.last().and_then(|m| m.get("role")).and_then(|r| r.as_str()) != Some("assistant")
        {
            return Err(ApiError::bad_request(
                "continue_final_message requires the last message to have role 'assistant'",
            )
            .with_param("continue_final_message")
            .with_code("invalid_value")
            .with_request_id(rid));
        }
    }

    Ok(target)
}

pub async fn chat_completions(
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
    chat_completions_inner_with_ctx(
        state,
        runtime.map(|Extension(r)| r),
        headers,
        payload,
        ids,
        tenant.map(|Extension(t)| t.0),
    )
    .await
}

pub(crate) async fn chat_completions_inner(
    state: Arc<AppState>,
    headers: HeaderMap,
    payload: Value,
    ids: RequestIds,
) -> Response {
    chat_completions_inner_with_ctx(state, None, headers, payload, ids, None).await
}

pub(crate) async fn chat_completions_inner_with_ctx(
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
    let model_target = match validate_chat_payload(
        &state,
        runtime.as_deref(),
        &payload,
        stream,
        &ids.request_id,
    ) {
        Ok(m) => m,
        Err(e) => return e.into_response(),
    };
    let model = model_target.model_name.clone();
    if let Err(e) =
        validate_request_media_urls(&state, runtime.as_deref(), &payload, &ids.request_id).await
    {
        return e.into_response();
    }
    let validated_images = match validate_and_extract_multimodal_parts(
        &state,
        runtime.as_deref(),
        &payload,
        EndpointKind::Chat,
        &ids.request_id,
    )
    .await
    {
        Ok(imgs) => imgs,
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



    // Native Pure-Rust + CUDA Inkling engine path
    if let Some(ref eng) = state.inkling_engine {
        let req_start = Instant::now();
        let prompt_ids_opt = parse_u32_vec(&payload, "prompt_token_ids").filter(|v| !v.is_empty());

        let (resolved_budget, enable_thinking, rendered_opt) = if prompt_ids_opt.is_some() {
            (None, true, None)
        } else {
            match state.chat_template.render_payload(&payload) {
                Ok(rendered) => (
                    rendered.resolved_thinking_budget,
                    rendered.enable_thinking,
                    Some((rendered.text, rendered.image_marker_spans)),
                ),
                Err(e) => return e.with_request_id(&ids.request_id).into_response(),
            }
        };

        if let Err(e) = validate_allowed_token_ids_vocab(&payload, eng.unpadded_vocab_size(), &ids.request_id) {
            return e.into_response();
        }
        let sampling = match try_build_inkling_sampling_params(
            &state,
            &payload,
            resolved_budget,
            enable_thinking,
            false,
            &ids.request_id,
        ) {
            Ok(s) => s,
            Err(e) => return e.into_response(),
        };

        let max_ctx = effective_max_model_len(&state);
        let explicit_max = extract_explicit_max_tokens(&payload);
        let tok_sys_start = SystemTime::now();
        let (engine_input, start_in_text, start_in_thinking, est_tokens) = if let Some(ids_vec) = prompt_ids_opt {
            let est = ids_vec.len();
            if let Err(e) = validate_context_length(
                max_ctx,
                ids_vec.len(),
                explicit_max,
                sampling.truncate_prompt_tokens,
                "prompt_token_ids",
                &ids.request_id,
            ) {
                return e.into_response();
            }
            (EngineInput::TokenIds(ids_vec), None, None, est)
        } else {
            let (text, image_marker_spans) = rendered_opt.unwrap_or_default();
            let (sit, sith) = crate::inkling_engine::runner::detect_inkling_start_sections_text(&text);
            if !validated_images.is_empty() && max_ctx > 0 {
                match build_native_multimodal_engine_input(
                    eng,
                    text,
                    &image_marker_spans,
                    sampling.add_special_tokens,
                    &validated_images,
                    max_ctx,
                    explicit_max,
                    sampling.truncate_prompt_tokens,
                    "messages",
                    &ids.request_id,
                ) {
                    Ok((ei, est)) => {
                        (ei, Some(sit), Some(sith), est)
                    }
                    Err(e) => {
                        return e.into_response();
                    }
                }
            } else if max_ctx > 0 {
                match eng.tokenize(&text, sampling.add_special_tokens) {
                    Ok(ids_vec) => {
                        let est = ids_vec.len();
                        if let Err(e) = validate_context_length(
                            max_ctx,
                            ids_vec.len(),
                            explicit_max,
                            sampling.truncate_prompt_tokens,
                            "messages",
                            &ids.request_id,
                        ) {
                            return e.into_response();
                        }
                        (EngineInput::TokenIds(ids_vec), Some(sit), Some(sith), est)
                    }
                    Err(e) => {
                        let api_err = api_error_from_engine(&e, &ids.request_id);
                        return api_err.into_response();
                    }
                }
            } else {
                let est = estimate_payload_prompt_tokens(&payload);
                if let Err(e) = validate_context_length(
                    max_ctx,
                    est,
                    explicit_max,
                    sampling.truncate_prompt_tokens,
                    "messages",
                    &ids.request_id,
                ) {
                    return e.into_response();
                }
                (EngineInput::Prompt(text), Some(sit), Some(sith), est)
            }
        };

        let n = payload
            .get("n")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .max(1) as usize;
        let best_of = payload
            .get("best_of")
            .and_then(|v| v.as_u64())
            .map(|v| (v as usize).max(n));
        let controls =
            extract_submission_controls(&payload, n, best_of, priority, effective_tenant.clone());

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

        if stream {
            let cancel = Arc::new(AtomicBool::new(false));
            let guard = InFlightGuard::new(
                &state.metrics,
                Some(slot_guard),
                None,
                Some(cancel.clone()),
            );
            let completed_flag = guard.completed_flag();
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
                input: engine_input,
                sampling: sampling.clone(),
                start_in_text,
                start_in_thinking,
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
                    let api_err = api_error_from_engine(&e, &ids.request_id);
                    return api_err.into_response();
                }
            };

            let state_cl = state.clone();
            let runtime_cl = runtime.clone();
            let tenant_cl = tenant.clone();
            let eng_for_tok = eng.clone();
            let ids_cl = ids.clone();
            let model_cl = model.clone();
            let prio_str = priority.as_str().to_string();
            let user_cl = user.clone();
            let return_token_ids = sampling.return_token_ids;
            let n_choices = controls.n;
            let stream_deadline = tokio::time::Instant::from_std(req_start + req_timeout);
            let cancel_cl = cancel.clone();

            let sse_stream = async_stream::stream! {
                struct ChoiceAcc {
                    sent_role: bool,
                    tool_idx: usize,
                    reasoning_buf: String,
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
                let mut accs: Vec<ChoiceAcc> = (0..n_choices)
                    .map(|_| ChoiceAcc {
                        sent_role: false,
                        tool_idx: 0,
                        reasoning_buf: String::new(),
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
                            eng_for_tok.abort_request(req_id);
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
                    if !accs[choice_idx].sent_role && !matches!(ev, EngineStreamEvent::Error(_)) {
                        accs[choice_idx].sent_role = true;
                        let role_chunk = json!({
                            "id": format!("chatcmpl-{}", ids_cl.request_id),
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_cl,
                            "system_fingerprint": "fp_spark_plug",
                            "choices": [{"index": choice_idx, "delta": {"role": "assistant", "content": ""}, "finish_reason": Value::Null}]
                        });
                        yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", role_chunk)));
                    }

                    match ev {
                        EngineStreamEvent::Reasoning(delta) => {
                            let now = Instant::now();
                            if let Some(prev) = accs[choice_idx].prev_tok_at {
                                state_cl.metrics.record_itl_seconds(now.duration_since(prev).as_secs_f64());
                            }
                            accs[choice_idx].prev_tok_at = Some(now);
                            accs[choice_idx].reasoning_buf.push_str(&delta);
                            let chunk = json!({
                                "id": format!("chatcmpl-{}", ids_cl.request_id),
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [{"index": choice_idx, "delta": {"reasoning_content": delta}, "finish_reason": Value::Null}]
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", chunk)));
                        }
                        EngineStreamEvent::Token(delta) => {
                            let now = Instant::now();
                            if let Some(prev) = accs[choice_idx].prev_tok_at {
                                state_cl.metrics.record_itl_seconds(now.duration_since(prev).as_secs_f64());
                            }
                            accs[choice_idx].prev_tok_at = Some(now);
                            if choice_idx == 0 {
                            }
                            let chunk = json!({
                                "id": format!("chatcmpl-{}", ids_cl.request_id),
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [{"index": choice_idx, "delta": {"content": delta}, "finish_reason": Value::Null}]
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", chunk)));
                        }
                        EngineStreamEvent::TokenLogprob(lp) => {
                            let lp_entry = format_chat_logprob_entry(&lp);
                            let chunk = json!({
                                "id": format!("chatcmpl-{}", ids_cl.request_id),
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [{
                                    "index": choice_idx,
                                    "delta": {},
                                    "logprobs": { "content": [lp_entry] },
                                    "finish_reason": Value::Null
                                }]
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}\n\n", chunk)));
                        }
                        EngineStreamEvent::PromptLogprobs(_) => {}
                        EngineStreamEvent::ToolCallStart { index, id, name } => {
                            accs[choice_idx].tool_idx = accs[choice_idx].tool_idx.max(index + 1);
                            if choice_idx == 0 {
                            }
                            let chunk = json!({
                                "id": format!("chatcmpl-{}", ids_cl.request_id),
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [{
                                    "index": choice_idx,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": index,
                                            "id": id,
                                            "type": "function",
                                            "function": { "name": name, "arguments": "" }
                                        }]
                                    },
                                    "finish_reason": Value::Null
                                }]
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", chunk)));
                        }
                        EngineStreamEvent::ToolCallArgsDelta { index, arguments_delta } => {
                            let now = Instant::now();
                            if let Some(prev) = accs[choice_idx].prev_tok_at {
                                state_cl.metrics.record_itl_seconds(now.duration_since(prev).as_secs_f64());
                            }
                            accs[choice_idx].prev_tok_at = Some(now);
                            let chunk = json!({
                                "id": format!("chatcmpl-{}", ids_cl.request_id),
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_cl,
                                "system_fingerprint": "fp_spark_plug",
                                "choices": [{
                                    "index": choice_idx,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": index,
                                            "function": { "arguments": arguments_delta }
                                        }]
                                    },
                                    "finish_reason": Value::Null
                                }]
                            });
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(format!("data: {}

", chunk)));
                        }
                        EngineStreamEvent::ToolCallEnd { .. } => {}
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
                                "delta": {},
                                "finish_reason": finish_reason.as_str(),
                                "stop_reason": stop_reason_to_value(&stop_reason),
                            });
                            if return_token_ids {
                                if let Some(ref o_ids) = output_token_ids {
                                    choice_obj.as_object_mut().unwrap().insert("token_ids".to_string(), json!(o_ids));
                                }
                            }
                            let mut finish_chunk = json!({
                                "id": format!("chatcmpl-{}", ids_cl.request_id),
                                "object": "chat.completion.chunk",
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
                                    let reasoning_toks: usize = accs
                                        .iter()
                                        .map(|a| estimate_reasoning_tokens(&eng_for_tok, &a.reasoning_buf))
                                        .sum();
                                    let usage_chunk = json!({
                                        "id": format!("chatcmpl-{}", ids_cl.request_id),
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_cl,
                                        "system_fingerprint": "fp_spark_plug",
                                        "choices": [],
                                        "usage": {
                                            "prompt_tokens": total_prompt,
                                            "completion_tokens": total_comp,
                                            "total_tokens": total_prompt + total_comp,
                                            "prompt_tokens_details": { "cached_tokens": total_cached },
                                            "completion_tokens_details": { "reasoning_tokens": reasoning_toks }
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
                            eng_for_tok.abort_request(req_id);
                            completed_flag.store(true, Ordering::Release);
                            state_cl.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                            let total_ms = req_start.elapsed().as_millis() as u64;
                            state_cl.metrics.record_latency(total_ms);
                            mark_runtime_unhealthy_if_dead(&err, Some(&eng_for_tok), runtime_cl.as_deref());
                            let api_err = api_error_from_engine(&err, &ids_cl.request_id);
                            yield Ok::<Bytes, std::io::Error>(Bytes::from(api_err.to_sse_event()));
                            return;
                        }
                    }
                }
                if !accs.iter().all(|a| a.finished) {
                    cancel_cl.store(true, Ordering::Release);
                    eng_for_tok.abort_request(req_id);
                    completed_flag.store(true, Ordering::Release);
                    state_cl.metrics.requests_err.fetch_add(1, Ordering::Relaxed);
                    let total_ms = req_start.elapsed().as_millis() as u64;
                    state_cl.metrics.record_latency(total_ms);
                    let err = if !eng_for_tok.check_health() {
                        crate::inkling_engine::EngineError::engine_dead(
                            eng_for_tok
                                .dead_reason()
                                .unwrap_or_else(|| "EngineCore stream closed before Done".to_string()),
                        )
                    } else {
                        crate::inkling_engine::EngineError::internal_cuda("EngineCore stream closed before all choices finished")
                    };
                    mark_runtime_unhealthy_if_dead(&err, Some(&eng_for_tok), runtime_cl.as_deref());
                    let api_err = api_error_from_engine(&err, &ids_cl.request_id);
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

        // Non-streaming InklingNativeEngine (supports n >= 1, best_of, beam search, cache_salt)
        let cancel = Arc::new(AtomicBool::new(false));
        let guard = InFlightGuard::new(
            &state.metrics,
            Some(slot_guard),
            None,
            Some(cancel.clone()),
        );
        let return_token_ids = sampling.return_token_ids;
        let base_req = EngineRequest {
            input: engine_input,
            sampling,
            start_in_text,
            start_in_thinking,
            cancel: Some(cancel.clone()),
        };
        let gen_res = tokio::time::timeout(
            req_timeout,
            eng.generate_choices_with_lora(
                base_req,
                controls.n,
                controls.best_of,
                controls.use_beam_search,
                controls.beam_width,
                controls.length_penalty,
                controls.early_stopping,
                controls.priority,
                controls.tenant,
                controls.cache_salt,
                model_target.lora_int_id,
                model_target.lora_name.clone(),
            ),
        )
        .await;

        if gen_res.is_err() {
            cancel.store(true, Ordering::Release);
        }
        guard.mark_completed();
        drop(guard);
        let total_ms = req_start.elapsed().as_millis() as u64;
        state.metrics.record_latency(total_ms);

        match gen_res {
            Ok(Ok(results)) => {
                let first = &results[0];
                let prompt_tokens = first.prompt_tokens;
                let completion_tokens: usize = results.iter().map(|r| r.completion_tokens).sum();
                let reasoning_tokens: usize = results
                    .iter()
                    .map(|r| estimate_reasoning_tokens(eng, &r.reasoning))
                    .sum();
                let ttft_ms = first.ttft_ms;
                let decode_tps = first.decode_tps;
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
                let first_fr = if !first.tool_calls.is_empty() {
                    FinishReason::ToolCalls.as_str()
                } else {
                    first.finish_reason.as_str()
                };
                for r in &results {
                    let fr = if !r.tool_calls.is_empty() {
                        FinishReason::ToolCalls.as_str()
                    } else {
                        r.finish_reason.as_str()
                    };
                    record_inkling_result_metrics(&state, r, fr);
                }

                let raw_preview = if !first.tool_calls.is_empty() {
                    format!("[tool:{}] {}", first.tool_calls[0].name, first.text)
                } else {
                    first.text.clone()
                };

                let mut choices = Vec::with_capacity(results.len());
                for (idx, r) in results.iter().enumerate() {
                    let tcs: Vec<Value> = r
                        .tool_calls
                        .iter()
                        .map(|tc| {
                            json!({
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                }
                            })
                        })
                        .collect();
                    let content_val = if r.text.is_empty() && !tcs.is_empty() {
                        Value::Null
                    } else {
                        Value::String(r.text.clone())
                    };
                    let mut msg = json!({
                        "role": "assistant",
                        "content": content_val,
                    });
                    if !tcs.is_empty() {
                        msg.as_object_mut()
                            .unwrap()
                            .insert("tool_calls".to_string(), Value::Array(tcs));
                    }
                    if !r.reasoning.is_empty() {
                        msg.as_object_mut().unwrap().insert(
                            "reasoning_content".to_string(),
                            Value::String(r.reasoning.clone()),
                        );
                    }
                    let fr = if !r.tool_calls.is_empty() {
                        FinishReason::ToolCalls.as_str()
                    } else {
                        r.finish_reason.as_str()
                    };
                    let mut c = json!({
                        "index": idx,
                        "message": msg,
                        "finish_reason": fr,
                        "stop_reason": stop_reason_to_value(&r.stop_reason),
                    });
                    if !r.logprobs.is_empty() {
                        c.as_object_mut()
                            .unwrap()
                            .insert("logprobs".to_string(), format_chat_logprobs(&r.logprobs));
                    }
                    if return_token_ids {
                        if let Some(ref o_ids) = r.output_token_ids {
                            c.as_object_mut()
                                .unwrap()
                                .insert("token_ids".to_string(), json!(o_ids));
                        }
                    }
                    choices.push(c);
                }

                let mut resp_json = json!({
                    "id": format!("chatcmpl-{}", ids.request_id),
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "system_fingerprint": "fp_spark_plug",
                    "choices": choices,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": first.cached_tokens },
                        "completion_tokens_details": { "reasoning_tokens": reasoning_tokens }
                    },
                    "spark_plug_native": {
                        "engine": "rust+cuda_native",
                        "ttft_ms": ttft_ms,
                        "decode_tok_s": decode_tps
                    }
                });
                if return_token_ids {
                    if let Some(ref p_ids) = first.prompt_token_ids {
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
                let api_err = api_error_from_engine(&e, &ids.request_id);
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
        let prompt_est = estimate_payload_prompt_tokens(&payload);
        let param = if parse_u32_vec(&payload, "prompt_token_ids")
            .filter(|v| !v.is_empty())
            .is_some()
        {
            "prompt_token_ids"
        } else {
            "messages"
        };
        if let Err(e) = validate_context_length(
            max_ctx,
            prompt_est,
            extract_explicit_max_tokens(&payload),
            extract_truncate_prompt_tokens(&payload),
            param,
            &ids.request_id,
        ) {
            return e.into_response();
        }
    }

    execute_proxy_inference(
        state,
        runtime,
        headers,
        payload,
        "/v1/chat/completions",
        model,
        ids,
        effective_tenant,
        priority,
        stream,
        user,
    )
    .await
}
