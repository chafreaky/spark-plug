use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub r#type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: StatusCode,
    pub body: ErrorResponse,
    pub request_id: Option<String>,
}

impl ApiError {
    pub fn new(
        status: StatusCode,
        err_type: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            status,
            body: ErrorResponse {
                error: ErrorDetail {
                    message: message.into(),
                    r#type: err_type.into(),
                    param: None,
                    code: None,
                },
            },
            request_id: None,
        }
    }

    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.body.error.param = Some(param.into());
        self
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.body.error.code = Some(code.into());
        self
    }

    pub fn with_request_id(mut self, request_id: impl Into<String>) -> Self {
        let rid = request_id.into();
        if !rid.is_empty() {
            self.request_id = Some(rid);
        }
        self
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self::new(StatusCode::UNAUTHORIZED, "authentication_error", message)
            .with_code("invalid_api_key")
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, "not_found_error", message).with_code("not_found")
    }

    pub fn payload_too_large(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            message,
        )
        .with_code("payload_too_large")
    }

    pub fn unprocessable(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "unprocessable_entity_error",
            message,
        )
    }

    pub fn too_many_requests(message: impl Into<String>) -> Self {
        Self::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", message)
            .with_code("rate_limit_exceeded")
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message)
            .with_code("internal_error")
    }

    pub fn bad_gateway(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_GATEWAY, "bad_gateway_error", message).with_code("bad_gateway")
    }

    pub fn service_unavailable(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable_error",
            message,
        )
        .with_code("service_unavailable")
    }

    pub fn gateway_timeout(message: impl Into<String>) -> Self {
        Self::new(StatusCode::GATEWAY_TIMEOUT, "timeout_error", message)
            .with_code("gateway_timeout")
    }

    /// Deterministically classify engine/runner error strings into proper OpenAI HTTP status codes.
    pub fn classify_engine_error(msg: &str) -> Self {
        let lower = msg.to_ascii_lowercase();
        let has_word = |w: &str| {
            lower
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|tok| tok == w)
        };
        let is_internal_runtime = lower.contains("cuda")
            || lower.contains("cublas")
            || lower.contains("cutlass")
            || lower.contains("flashinfer")
            || lower.contains("nccl")
            || lower.contains("driver error")
            || lower.contains("kernel launch")
            || lower.contains("device ordinal")
            || lower.contains("out of memory")
            || has_word("oom")
            || has_word("ffi")
            || lower.contains("libloading")
            || lower.contains("dlopen")
            || lower.contains("dlsym")
            || lower.contains("shared library")
            || lower.contains("mutex")
            || lower.contains("poison")
            || lower.contains("panic")
            || lower.contains("safetensors")
            || (lower.contains("tensor") && lower.contains("not found"))
            || (lower.contains("symbol") && lower.contains("not found"))
            || (lower.contains("weight") && lower.contains("not found"))
            || lower.contains("scheduler error")
            || lower.contains("internal error");
        if is_internal_runtime {
            return Self::internal(msg);
        }
        if lower.contains("empty prompt")
            || lower.contains("exceeds max_kv_blocks")
            || lower.contains("exceeds max_model_len")
            || lower.contains("context length")
            || lower.contains("maximum context length")
            || lower.contains("invalid ")
            || lower.contains("must be")
            || lower.contains("cannot both be true")
        {
            let mut err = Self::bad_request(msg);
            if lower.contains("exceeds max_kv_blocks")
                || lower.contains("exceeds max_model_len")
                || lower.contains("context length")
            {
                err = err.with_code("context_length_exceeded").with_param("messages");
            }
            err
        } else if lower.contains("not found") || lower.contains("unknown model") {
            Self::not_found(msg)
        } else if lower.contains("timed out") || lower.contains("timeout") {
            Self::gateway_timeout(msg)
        } else if lower.contains("queue full") || lower.contains("rate limit") {
            Self::too_many_requests(msg)
        } else if lower.contains("draining") || lower.contains("not ready") {
            Self::service_unavailable(msg)
        } else {
            Self::internal(msg)
        }
    }

    /// Format an SSE error event followed by `[DONE]`.
    pub fn to_sse_event(&self) -> String {
        let json = serde_json::to_string(&self.body).unwrap_or_else(|_| {
            r#"{"error":{"message":"internal serialization error","type":"server_error","param":null,"code":"internal_error"}}"#.to_string()
        });
        format!("data: {}\n\ndata: [DONE]\n\n", json)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut resp = (self.status, Json(self.body)).into_response();
        if let Some(rid) = self.request_id {
            if let Ok(hv) = HeaderValue::from_str(&rid) {
                resp.headers_mut().insert("x-request-id", hv);
            }
        }
        resp
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ApiError({}, {}): {}",
            self.status.as_u16(),
            self.body.error.r#type,
            self.body.error.message
        )
    }
}

impl std::error::Error for ApiError {}

impl From<serde_json::Error> for ApiError {
    fn from(err: serde_json::Error) -> Self {
        Self::bad_request(format!("Invalid JSON payload: {}", err)).with_code("invalid_json")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    async fn decode_response(err: ApiError) -> (StatusCode, Option<String>, ErrorResponse) {
        let resp = err.into_response();
        let status = resp.status();
        let rid = resp
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);
        let bytes = to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
        let parsed: ErrorResponse = serde_json::from_slice(&bytes).unwrap();
        (status, rid, parsed)
    }

    #[tokio::test]
    async fn test_status_mappings_and_openai_schema() {
        let cases = vec![
            (
                ApiError::bad_request("bad param")
                    .with_param("temperature")
                    .with_code("invalid_value")
                    .with_request_id("req-123"),
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                Some("temperature"),
                Some("invalid_value"),
                Some("req-123"),
            ),
            (
                ApiError::unauthorized("missing key"),
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                None,
                Some("invalid_api_key"),
                None,
            ),
            (
                ApiError::not_found("model missing"),
                StatusCode::NOT_FOUND,
                "not_found_error",
                None,
                Some("not_found"),
                None,
            ),
            (
                ApiError::payload_too_large("body too large"),
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                None,
                Some("payload_too_large"),
                None,
            ),
            (
                ApiError::unprocessable("bad entity"),
                StatusCode::UNPROCESSABLE_ENTITY,
                "unprocessable_entity_error",
                None,
                None,
                None,
            ),
            (
                ApiError::too_many_requests("slow down"),
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                None,
                Some("rate_limit_exceeded"),
                None,
            ),
            (
                ApiError::internal("crash"),
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                None,
                Some("internal_error"),
                None,
            ),
            (
                ApiError::bad_gateway("upstream down"),
                StatusCode::BAD_GATEWAY,
                "bad_gateway_error",
                None,
                Some("bad_gateway"),
                None,
            ),
            (
                ApiError::service_unavailable("draining"),
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable_error",
                None,
                Some("service_unavailable"),
                None,
            ),
            (
                ApiError::gateway_timeout("timed out"),
                StatusCode::GATEWAY_TIMEOUT,
                "timeout_error",
                None,
                Some("gateway_timeout"),
                None,
            ),
        ];

        for (err, exp_status, exp_type, exp_param, exp_code, exp_rid) in cases {
            let (status, rid, body) = decode_response(err).await;
            assert_eq!(status, exp_status);
            assert_eq!(body.error.r#type, exp_type);
            assert_eq!(body.error.param.as_deref(), exp_param);
            assert_eq!(body.error.code.as_deref(), exp_code);
            assert_eq!(rid.as_deref(), exp_rid);
        }
    }

    #[test]
    fn test_classify_engine_error() {
        let e1 = ApiError::classify_engine_error("empty prompt is not allowed");
        assert_eq!(e1.status, StatusCode::BAD_REQUEST);
        assert_eq!(e1.body.error.r#type, "invalid_request_error");

        let e2 = ApiError::classify_engine_error("prompt length 20000 exceeds max_kv_blocks*16=16384");
        assert_eq!(e2.status, StatusCode::BAD_REQUEST);
        assert_eq!(e2.body.error.code.as_deref(), Some("context_length_exceeded"));
        assert_eq!(e2.body.error.param.as_deref(), Some("messages"));

        let e3 = ApiError::classify_engine_error("model foo not found");
        assert_eq!(e3.status, StatusCode::NOT_FOUND);

        let e4 = ApiError::classify_engine_error("cuda kernel launch failure");
        assert_eq!(e4.status, StatusCode::INTERNAL_SERVER_ERROR);

        let e5 = ApiError::classify_engine_error("CUDA driver error: invalid device ordinal");
        assert_eq!(e5.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(e5.body.error.r#type, "server_error");

        let e6 = ApiError::classify_engine_error("tensor model.layers.0.weight not found");
        assert_eq!(e6.status, StatusCode::INTERNAL_SERVER_ERROR);

        let e7 = ApiError::classify_engine_error("mutex poisoned during decode");
        assert_eq!(e7.status, StatusCode::INTERNAL_SERVER_ERROR);

        let e8 = ApiError::classify_engine_error("invalid parameter: top_p must be <= 1.0");
        assert_eq!(e8.status, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn test_sse_and_from_json_error() {
        let err = ApiError::bad_request("invalid field").with_param("top_p");
        let sse = err.to_sse_event();
        assert!(sse.starts_with("data: "));
        assert!(sse.ends_with("\n\ndata: [DONE]\n\n"));
        let json_part = sse
            .strip_prefix("data: ")
            .unwrap()
            .strip_suffix("\n\ndata: [DONE]\n\n")
            .unwrap();
        let parsed: ErrorResponse = serde_json::from_str(json_part).unwrap();
        assert_eq!(parsed.error.message, "invalid field");
        assert_eq!(parsed.error.param.as_deref(), Some("top_p"));

        let json_err: serde_json::Error = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
        let api_err: ApiError = json_err.into();
        assert_eq!(api_err.status, StatusCode::BAD_REQUEST);
        assert_eq!(api_err.body.error.code.as_deref(), Some("invalid_json"));
    }
}
