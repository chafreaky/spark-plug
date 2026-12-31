use crate::api::{effective_max_model_len, extract_request_ids, RequestIds};
use crate::error::ApiError;
use crate::server::{AppState, ServerRuntime};
use axum::extract::{Extension, Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::sync::Arc;

fn build_model_card(
    id: &str,
    owned_by: &str,
    root: &str,
    parent: Option<&str>,
    created: i64,
    max_model_len: usize,
) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": owned_by,
        "root": root,
        "parent": parent,
        "max_model_len": max_model_len,
        "permission": [{
            "id": format!("modelperm-{}", id),
            "object": "model_permission",
            "created": created,
            "allow_create_engine": false,
            "allow_sampling": true,
            "allow_logprobs": true,
            "allow_search_indices": false,
            "allow_view": true,
            "allow_fine_tuning": false,
            "organization": "*",
            "group": Value::Null,
            "is_blocking": false
        }]
    })
}

/// `#4`: `GET /v1/models`
pub async fn list_models(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
) -> impl IntoResponse {
    let max_len = effective_max_model_len(&state);
    let base_model = state.cfg.effective_model_name();
    let mut data = vec![build_model_card(
        base_model,
        "spark_plug",
        base_model,
        None,
        state.created_at,
        max_len,
    )];
    let mut seen = std::collections::HashSet::new();
    seen.insert(base_model.to_string());

    let lm_opt = runtime
        .as_ref()
        .map(|Extension(rt)| &rt.lora_manager)
        .or_else(|| state.inkling_engine.as_ref().and_then(|e| e.lora_manager()));
    if let Some(lm) = lm_opt {
        if let Ok(guard) = lm.read() {
            for entry in guard.list_models() {
                if seen.insert(entry.id.clone()) {
                    data.push(build_model_card(
                        &entry.id,
                        &entry.owned_by,
                        &entry.root,
                        entry.parent.as_deref(),
                        entry.created,
                        max_len,
                    ));
                }
            }
        }
    }
    if let Some(ref lora) = state.cfg.lora_adapter {
        if seen.insert(lora.clone()) {
            data.push(build_model_card(
                lora,
                "spark_plug-lora",
                base_model,
                Some(base_model),
                state.created_at,
                max_len,
            ));
        }
    }
    Json(json!({ "object": "list", "data": data }))
}

/// `#4` & `#47`: `GET /v1/models/:model`
pub async fn get_model(
    State(state): State<Arc<AppState>>,
    runtime: Option<Extension<Arc<ServerRuntime>>>,
    headers: HeaderMap,
    ids: Option<Extension<RequestIds>>,
    Path(model): Path<String>,
) -> Response {
    let rid = ids
        .map(|Extension(i)| i.request_id)
        .unwrap_or_else(|| extract_request_ids(&headers).request_id);
    let max_len = effective_max_model_len(&state);
    let base_model = state.cfg.effective_model_name();
    if model == base_model || model == state.cfg.model_name || model == "default" {
        return (
            StatusCode::OK,
            Json(build_model_card(
                base_model,
                "spark_plug",
                base_model,
                None,
                state.created_at,
                max_len,
            )),
        )
            .into_response();
    }
    let lm_opt = runtime
        .as_ref()
        .map(|Extension(rt)| &rt.lora_manager)
        .or_else(|| state.inkling_engine.as_ref().and_then(|e| e.lora_manager()));
    if let Some(lm) = lm_opt {
        if let Ok(guard) = lm.read() {
            if let Some(entry) = guard.get_model(&model) {
                return (
                    StatusCode::OK,
                    Json(build_model_card(
                        &entry.id,
                        &entry.owned_by,
                        &entry.root,
                        entry.parent.as_deref(),
                        entry.created,
                        max_len,
                    )),
                )
                    .into_response();
            }
        }
    }
    if state.cfg.lora_adapter.as_deref() == Some(model.as_str()) {
        return (
            StatusCode::OK,
            Json(build_model_card(
                &model,
                "spark_plug-lora",
                base_model,
                Some(base_model),
                state.created_at,
                max_len,
            )),
        )
            .into_response();
    }
    ApiError::not_found(format!("Model '{}' not found", model))
        .with_param("model")
        .with_code("model_not_found")
        .with_request_id(&rid)
        .into_response()
}
