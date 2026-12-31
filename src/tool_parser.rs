use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ToolLoopGuardConfig {
    pub max_tool_calls: Option<usize>,
    pub max_empty_calls: Option<usize>,
}

impl ToolLoopGuardConfig {
    /// Recommended loop-guard defaults for Inkling tool-calling deployments
    /// (keeps `Default::default()` disabled for backwards-compatible unit tests).
    pub fn inkling_default() -> Self {
        Self {
            max_tool_calls: Some(8),
            max_empty_calls: Some(2),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.max_tool_calls.is_some() || self.max_empty_calls.is_some()
    }

    pub fn from_flags(
        enabled: bool,
        max_tool_calls: Option<usize>,
        max_empty_calls: Option<usize>,
    ) -> Self {
        if !enabled && max_tool_calls.is_none() && max_empty_calls.is_none() {
            return Self::default();
        }
        Self {
            max_tool_calls: max_tool_calls.or(if enabled { Some(8) } else { None }),
            max_empty_calls: max_empty_calls.or(if enabled { Some(2) } else { None }),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolParseOptions {
    pub parallel_tool_calls: bool,
    pub loop_guard: ToolLoopGuardConfig,
}

impl Default for ToolParseOptions {
    fn default() -> Self {
        Self {
            parallel_tool_calls: true,
            loop_guard: ToolLoopGuardConfig::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolParseResult {
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub hit_loop_guard: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolStreamEvent {
    ContentDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        arguments_delta: String,
    },
    ToolCallEnd {
        index: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReasoningParseResult {
    pub reasoning_content: Option<String>,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReasoningStreamEvent {
    ReasoningDelta(String),
    ContentDelta(String),
}

pub trait ToolCallParser: Send + Sync {
    fn name(&self) -> &'static str;
    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult;
    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor>;
}

pub trait StreamingToolCallExtractor: Send {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent>;
    fn finish(&mut self) -> Vec<ToolStreamEvent>;
    fn should_stop(&self) -> bool;
    fn hit_loop_guard(&self) -> bool;
}

pub trait ReasoningParser: Send + Sync {
    fn name(&self) -> &'static str;
    fn extract_reasoning(&self, text: &str) -> ReasoningParseResult;
    fn new_streaming(&self) -> Box<dyn StreamingReasoningExtractor>;
}

pub trait StreamingReasoningExtractor: Send {
    fn push_text(&mut self, chunk: &str) -> Vec<ReasoningStreamEvent>;
    fn finish(&mut self) -> Vec<ReasoningStreamEvent>;
}

fn new_call_id() -> String {
    format!("call_{}", Uuid::new_v4().simple())
}

fn push_json_kv(out: &mut String, first: &mut bool, key: &str, val_json: &str) {
    if !*first {
        out.push(',');
    }
    *first = false;
    out.push_str(&serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string()));
    out.push(':');
    out.push_str(val_json);
}

fn canonicalize_edit_item_json(item: &Value) -> String {
    let Some(obj) = item.as_object() else {
        return serde_json::to_string(item).unwrap_or_else(|_| "{}".to_string());
    };
    let mut out = String::from("{");
    let mut first = true;
    let old_val = obj.get("oldText").or_else(|| obj.get("old_text"));
    let new_val = obj.get("newText").or_else(|| obj.get("new_text"));
    if let Some(v) = old_val.filter(|v| !v.is_null()) {
        let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
        push_json_kv(&mut out, &mut first, "oldText", &vj);
    }
    if let Some(v) = new_val.filter(|v| !v.is_null()) {
        let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
        push_json_kv(&mut out, &mut first, "newText", &vj);
    }
    for (k, v) in obj {
        if !matches!(k.as_str(), "oldText" | "newText" | "old_text" | "new_text") {
            let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
            push_json_kv(&mut out, &mut first, k, &vj);
        }
    }
    out.push('}');
    out
}

/// Serialize tool arguments with exact canonical key ordering matching `spark_plug/core/harness.py`
/// without relying on `serde_json::Map`'s alphabetical `BTreeMap` iteration order:
/// - `read`:  `path`, `offset`, `limit`
/// - `bash`:  `command`, `timeout`
/// - `write`: `path`, `content`
/// - `edit`:  `path`, `edits: [{oldText, newText}, ...]`
pub fn canonicalize_tool_args_json(tool_name: Option<&str>, val: &Value) -> String {
    let Some(obj) = val.as_object() else {
        return serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
    };
    let Some(name) = tool_name else {
        return serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
    };

    let mut out = String::from("{");
    let mut first = true;
    match name {
        "read" => {
            if let Some(v) = obj.get("path") {
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, "path", &vj);
            }
            let emitted_offset = if let Some(v) = obj.get("offset").filter(|v| !v.is_null()) {
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, "offset", &vj);
                true
            } else {
                false
            };
            let emitted_limit = if let Some(v) = obj.get("limit").filter(|v| !v.is_null()) {
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, "limit", &vj);
                true
            } else {
                false
            };
            for (k, v) in obj {
                if k == "path"
                    || (k == "offset" && (emitted_offset || v.is_null()))
                    || (k == "limit" && (emitted_limit || v.is_null()))
                {
                    continue;
                }
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, k, &vj);
            }
        }
        "bash" => {
            if let Some(v) = obj.get("command") {
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, "command", &vj);
            }
            let emitted_timeout = if let Some(v) = obj.get("timeout").filter(|v| !v.is_null()) {
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, "timeout", &vj);
                true
            } else {
                false
            };
            for (k, v) in obj {
                if k == "command" || (k == "timeout" && (emitted_timeout || v.is_null())) {
                    continue;
                }
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, k, &vj);
            }
        }
        "write" => {
            if let Some(v) = obj.get("path") {
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, "path", &vj);
            }
            if let Some(v) = obj.get("content") {
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, "content", &vj);
            }
            for (k, v) in obj {
                if matches!(k.as_str(), "path" | "content") {
                    continue;
                }
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, k, &vj);
            }
        }
        "edit" => {
            if let Some(v) = obj.get("path") {
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, "path", &vj);
            }
            if let Some(Value::Array(raw_edits)) = obj.get("edits") {
                let mut arr_json = String::from("[");
                for (i, item) in raw_edits.iter().enumerate() {
                    if i > 0 {
                        arr_json.push(',');
                    }
                    arr_json.push_str(&canonicalize_edit_item_json(item));
                }
                arr_json.push(']');
                push_json_kv(&mut out, &mut first, "edits", &arr_json);
            } else if (obj.contains_key("oldText") || obj.contains_key("old_text"))
                && (obj.contains_key("newText") || obj.contains_key("new_text"))
            {
                let old_v = obj.get("oldText").or_else(|| obj.get("old_text"));
                let new_v = obj.get("newText").or_else(|| obj.get("new_text"));
                let mut item_json = String::from("[{");
                let mut item_first = true;
                if let Some(v) = old_v {
                    let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                    push_json_kv(&mut item_json, &mut item_first, "oldText", &vj);
                }
                if let Some(v) = new_v {
                    let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                    push_json_kv(&mut item_json, &mut item_first, "newText", &vj);
                }
                item_json.push_str("}]");
                push_json_kv(&mut out, &mut first, "edits", &item_json);
            }
            for (k, v) in obj {
                if matches!(
                    k.as_str(),
                    "path" | "edits" | "oldText" | "newText" | "old_text" | "new_text"
                ) {
                    continue;
                }
                let vj = serde_json::to_string(v).unwrap_or_else(|_| "null".to_string());
                push_json_kv(&mut out, &mut first, k, &vj);
            }
        }
        _ => {
            return serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
        }
    }
    out.push('}');
    out
}

fn normalize_args_value(tool_name: Option<&str>, val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                "{}".to_string()
            } else if matches!(tool_name, Some("read" | "bash" | "write" | "edit")) {
                if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                    if parsed.is_object() {
                        return canonicalize_tool_args_json(tool_name, &parsed);
                    }
                }
                s.clone()
            } else {
                s.clone()
            }
        }
        Some(Value::Null) | None => "{}".to_string(),
        Some(v) => canonicalize_tool_args_json(tool_name, v),
    }
}

fn is_empty_args(args: &str) -> bool {
    let mut head = String::new();
    for ch in args.chars() {
        if !ch.is_whitespace() {
            if head.len() + ch.len_utf8() > 4 {
                return false;
            }
            head.push(ch);
        }
    }
    matches!(head.as_str(), "" | "{}" | "null")
}

fn push_args_head(head: &mut String, delta: &str) {
    if head.len() >= 5 {
        return;
    }
    for ch in delta.chars() {
        if !ch.is_whitespace() {
            head.push(ch);
            if head.len() >= 5 {
                break;
            }
        }
    }
}

fn coerce_xml_param_value(raw_val: &str, trim_all: bool) -> Value {
    let trimmed = if trim_all {
        raw_val.trim()
    } else {
        let s = raw_val.strip_prefix('\n').unwrap_or(raw_val);
        s.strip_suffix('\n').unwrap_or(s)
    };
    match serde_json::from_str::<Value>(trimmed) {
        Ok(
            v @ (Value::Number(_)
            | Value::Bool(_)
            | Value::Object(_)
            | Value::Array(_)
            | Value::Null),
        ) => v,
        _ => Value::String(trimmed.to_string()),
    }
}

fn apply_options_to_calls(
    calls: Vec<ParsedToolCall>,
    opts: &ToolParseOptions,
) -> (Vec<ParsedToolCall>, bool) {
    let mut out = Vec::new();
    let mut empty_count = 0usize;
    let mut hit_guard = false;

    for call in calls {
        if !opts.parallel_tool_calls && !out.is_empty() {
            break;
        }
        if is_empty_args(&call.arguments) {
            empty_count += 1;
        }
        out.push(call);
        if opts
            .loop_guard
            .max_tool_calls
            .is_some_and(|m| out.len() >= m)
            || opts
                .loop_guard
                .max_empty_calls
                .is_some_and(|m| empty_count >= m)
        {
            hit_guard = true;
            break;
        }
    }
    (out, hit_guard)
}

fn extract_call_from_json_value(val: &Value, fallback_name: Option<&str>) -> Option<ParsedToolCall> {
    let obj = val.as_object()?;
    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .or_else(|| {
            obj.get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
        })
        .or(fallback_name)
        .filter(|s| !s.is_empty())?;
    let args_val = obj
        .get("arguments")
        .or_else(|| obj.get("args"))
        .or_else(|| obj.get("parameters"))
        .or_else(|| obj.get("function").and_then(|f| f.get("arguments")));
    Some(ParsedToolCall {
        id: new_call_id(),
        name: name.to_string(),
        arguments: normalize_args_value(Some(name), args_val),
    })
}

fn longest_tag_prefix_holdback(buf: &str, tags: &[&str]) -> usize {
    let mut hold = 0usize;
    for tag in tags {
        let max_k = buf.len().min(tag.len().saturating_sub(1));
        for k in (1..=max_k).rev() {
            if buf.is_char_boundary(buf.len() - k)
                && tag.is_char_boundary(k)
                && buf.ends_with(&tag[..k])
            {
                hold = hold.max(k);
                break;
            }
        }
    }
    hold
}

/// Find the end byte offset (inclusive of closing brace) of the first balanced JSON object
/// starting at `s[0] == '{'`.
fn find_balanced_json_object_end(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut started = false;
    for (idx, ch) in s.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                depth += 1;
                started = true;
            }
            '}' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
                if started && depth == 0 {
                    return Some(idx + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

/// Find the end byte offset (inclusive of closing `]`) of a balanced JSON array starting at `[`.
fn find_balanced_json_array_end(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    let mut started = false;
    for (idx, ch) in s.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '[' => {
                depth += 1;
                started = true;
            }
            ']' => {
                if depth == 0 {
                    return None;
                }
                depth -= 1;
                if started && depth == 0 {
                    return Some(idx + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

// ============================================================================
// Streaming Incremental JSON Tool-Call Extractor (#26)
// ============================================================================

#[derive(Debug, Clone)]
struct JsonTagSpec {
    open_tag: &'static str,
    /// `(tag, consume_tag)`: when `consume_tag` is false, the tag stays in `buf` for downstream parsing.
    close_tags: Vec<(&'static str, bool)>,
    allow_array: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonStreamState {
    Idle,
    /// Inside opening tag, scanning header until args start (or closing tag).
    InToolHeader {
        index: usize,
        id: String,
    },
    /// Streaming object-valued arguments `{...}` at brace_depth >= 1.
    StreamingObjArgs {
        index: usize,
        brace_depth: usize,
        in_string: bool,
        escaped: bool,
        emitted_any: bool,
    },
    /// Streaming JSON-string-encoded arguments `"..."`.
    StreamingStrArgs {
        index: usize,
        emitted_any: bool,
        leading_ws: String,
    },
    /// Arguments ended; waiting for outer `}` (when `outer_brace_depth > 0`) and close tag.
    AwaitClose {
        outer_brace_depth: usize,
        in_string: bool,
        escaped: bool,
    },
}

struct StreamingJsonTagExtractor {
    spec: JsonTagSpec,
    opts: ToolParseOptions,
    state: JsonStreamState,
    buf: String,
    calls_emitted: usize,
    empty_calls: usize,
    stopped: bool,
    hit_guard: bool,
    current_args_head: String,
    fallback_name: Option<String>,
}

impl StreamingJsonTagExtractor {
    fn new(spec: JsonTagSpec, opts: ToolParseOptions) -> Self {
        Self {
            spec,
            opts,
            state: JsonStreamState::Idle,
            buf: String::new(),
            calls_emitted: 0,
            empty_calls: 0,
            stopped: false,
            hit_guard: false,
            current_args_head: String::new(),
            fallback_name: None,
        }
    }

    fn new_simple(
        open_tag: &'static str,
        close_tags: Vec<&'static str>,
        allow_array: bool,
        opts: ToolParseOptions,
    ) -> Self {
        Self::new(
            JsonTagSpec {
                open_tag,
                close_tags: close_tags.into_iter().map(|t| (t, true)).collect(),
                allow_array,
            },
            opts,
        )
    }

    fn record_completed_call(&mut self, is_empty: bool) {
        self.calls_emitted += 1;
        if is_empty {
            self.empty_calls += 1;
        }
        if !self.opts.parallel_tool_calls {
            self.stopped = true;
        }
        if self
            .opts
            .loop_guard
            .max_tool_calls
            .is_some_and(|m| self.calls_emitted >= m)
            || self
                .opts
                .loop_guard
                .max_empty_calls
                .is_some_and(|m| self.empty_calls >= m)
        {
            self.hit_guard = true;
            self.stopped = true;
        }
    }

    fn find_earliest_close_tag(&self, s: &str) -> Option<(usize, &'static str, bool)> {
        let mut best: Option<(usize, &'static str, bool)> = None;
        for &(ct, consume) in &self.spec.close_tags {
            if let Some(pos) = s.find(ct) {
                if best.map_or(true, |(bpos, _, _)| pos < bpos) {
                    best = Some((pos, ct, consume));
                }
            }
        }
        best
    }

    /// Inspect `self.buf` (which starts at or before the opening `{` of a tool JSON object)
    /// to see if `"name"` (or `fallback_name`) is known AND an args key (`"args"`/`"arguments"`/`"parameters"`) value
    /// has started. Returns `Some((name, value_start_offset, is_string_encoded))`.
    fn try_locate_name_and_args_start(
        s: &str,
        fallback_name: Option<&str>,
    ) -> Option<(String, usize, bool)> {
        let brace_pos = s.find('{')?;
        let obj_slice = &s[brace_pos..];

        // Scan top-level key-value pairs inside obj_slice
        let mut idx = 1usize; // skip '{'
        let bytes = obj_slice.as_bytes();
        let mut found_name: Option<String> = None;
        let mut found_args: Option<(usize, bool)> = None;

        while idx < bytes.len() {
            // Skip whitespace and commas
            while idx < bytes.len() && (bytes[idx].is_ascii_whitespace() || bytes[idx] == b',') {
                idx += 1;
            }
            if idx >= bytes.len() || bytes[idx] == b'}' {
                break;
            }
            if bytes[idx] != b'"' {
                break;
            }
            // Parse key string
            let key_start = idx;
            let Some(key_end) = scan_json_string_end(obj_slice, key_start) else {
                break;
            };
            let key: String = serde_json::from_str(&obj_slice[key_start..key_end]).ok()?;
            idx = key_end;
            while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if idx >= bytes.len() || bytes[idx] != b':' {
                break;
            }
            idx += 1;
            while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
                idx += 1;
            }
            if idx >= bytes.len() {
                break;
            }

            if key == "name" {
                if bytes[idx] == b'"' {
                    if let Some(val_end) = scan_json_string_end(obj_slice, idx) {
                        if let Ok(name_val) = serde_json::from_str::<String>(&obj_slice[idx..val_end])
                        {
                            if !name_val.is_empty() {
                                found_name = Some(name_val);
                            }
                        }
                        idx = val_end;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else if key == "args" || key == "arguments" || key == "parameters" {
                if bytes[idx] == b'{' {
                    found_args = Some((brace_pos + idx, false));
                    break;
                } else if bytes[idx] == b'"' {
                    found_args = Some((brace_pos + idx + 1, true));
                    break;
                } else {
                    break;
                }
            } else {
                // Skip arbitrary JSON value cleanly if complete
                if let Some(next_idx) = skip_complete_json_value(obj_slice, idx) {
                    idx = next_idx;
                } else {
                    break;
                }
            }
        }

        let resolved_name = found_name.or_else(|| {
            fallback_name
                .map(str::trim)
                .filter(|n| !n.is_empty())
                .map(ToString::to_string)
        });
        if let (Some(name), Some((args_off, is_str))) = (resolved_name, found_args) {
            Some((name, args_off, is_str))
        } else {
            None
        }
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        self.process_inner(events, finishing, false);
    }

    /// Process buffered text. When `stop_on_idle` is true, returns immediately upon
    /// transitioning back to `Idle` from a non-`Idle` state (so outer extractors can
    /// regain control).
    fn process_inner(
        &mut self,
        events: &mut Vec<ToolStreamEvent>,
        finishing: bool,
        stop_on_idle: bool,
    ) {
        loop {
            match self.state.clone() {
                JsonStreamState::Idle => {
                    if self.stopped {
                        self.buf.clear();
                        break;
                    }
                    if let Some(pos) = self.buf.find(self.spec.open_tag) {
                        let before = &self.buf[..pos];
                        if !before.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(before.to_string()));
                        }
                        let after = self.buf[pos + self.spec.open_tag.len()..].to_string();
                        self.buf = after;
                        let index = self.calls_emitted;
                        self.current_args_head.clear();
                        self.state = JsonStreamState::InToolHeader {
                            index,
                            id: new_call_id(),
                        };
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(&mut self.buf)));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &[self.spec.open_tag]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                JsonStreamState::InToolHeader { index, id } => {
                    // 1. Check array format `[ {...}, {...} ]` before close-tag scan
                    let trimmed = self.buf.trim_start();
                    if self.spec.allow_array && trimmed.starts_with('[') {
                        if let Some(arr_end) = find_balanced_json_array_end(trimmed) {
                            let arr_str = trimmed[..arr_end].to_string();
                            let consumed = self.buf.len() - trimmed.len() + arr_end;
                            self.buf.drain(..consumed);
                            self.emit_complete_block(&arr_str, events);
                            self.state = JsonStreamState::AwaitClose {
                                outer_brace_depth: 0,
                                in_string: false,
                                escaped: false,
                            };
                            continue;
                        }
                        if finishing {
                            if let Some((cpos, ctag, consume)) = self.find_earliest_close_tag(&self.buf) {
                                let inner = self.buf[..cpos].trim().to_string();
                                let drain_len = if consume { cpos + ctag.len() } else { cpos };
                                self.buf.drain(..drain_len);
                                self.emit_complete_block(&inner, events);
                            } else {
                                let rem_trimmed = trimmed.to_string();
                                self.buf.clear();
                                self.emit_complete_block(&rem_trimmed, events);
                            }
                            self.state = JsonStreamState::Idle;
                            if stop_on_idle {
                                break;
                            }
                            continue;
                        }
                        break;
                    }

                    // 2. Run `try_locate_name_and_args_start` BEFORE `find_earliest_close_tag`
                    //    so `</tool_call>` inside an argument string does not prematurely close!
                    if let Some((name, args_off, is_str)) = Self::try_locate_name_and_args_start(
                        &self.buf,
                        self.fallback_name.as_deref(),
                    ) {
                        self.current_args_head.clear();
                        events.push(ToolStreamEvent::ToolCallStart {
                            index,
                            id: id.clone(),
                            name,
                        });
                        self.buf.drain(..args_off);
                        if is_str {
                            self.state = JsonStreamState::StreamingStrArgs {
                                index,
                                emitted_any: false,
                                leading_ws: String::new(),
                            };
                        } else {
                            // Keep opening '{' to emit as start of arguments_delta
                            self.state = JsonStreamState::StreamingObjArgs {
                                index,
                                brace_depth: 0,
                                in_string: false,
                                escaped: false,
                                emitted_any: false,
                            };
                        }
                        continue;
                    }

                    // 3. If a complete balanced JSON object exists (e.g. `{"name":"ping"}` with no args,
                    //    or `"arguments": null`), emit it and await close tag.
                    let trimmed_after = self.buf.trim_start();
                    if trimmed_after.starts_with('{') {
                        if let Some(obj_end) = find_balanced_json_object_end(trimmed_after) {
                            let obj_str = trimmed_after[..obj_end].to_string();
                            let consumed = self.buf.len() - trimmed_after.len() + obj_end;
                            self.buf.drain(..consumed);
                            self.emit_complete_block(&obj_str, events);
                            self.state = JsonStreamState::AwaitClose {
                                outer_brace_depth: 0,
                                in_string: false,
                                escaped: false,
                            };
                            continue;
                        }
                        if finishing {
                            if let Some((cpos, ctag, consume)) = self.find_earliest_close_tag(&self.buf) {
                                let inner = self.buf[..cpos].trim().to_string();
                                let drain_len = if consume { cpos + ctag.len() } else { cpos };
                                self.buf.drain(..drain_len);
                                self.emit_complete_block(&inner, events);
                            } else {
                                let inner = std::mem::take(&mut self.buf);
                                self.emit_complete_block(inner.trim(), events);
                            }
                            self.state = JsonStreamState::Idle;
                            if stop_on_idle {
                                break;
                            }
                            continue;
                        }
                        break;
                    }

                    // 4. Non-JSON content inside header: check close tag or finishing
                    if let Some((cpos, ctag, consume)) = self.find_earliest_close_tag(&self.buf) {
                        let inner = self.buf[..cpos].trim().to_string();
                        let drain_len = if consume { cpos + ctag.len() } else { cpos };
                        self.buf.drain(..drain_len);
                        self.emit_complete_block(&inner, events);
                        self.state = JsonStreamState::Idle;
                        if stop_on_idle {
                            break;
                        }
                        continue;
                    }

                    if finishing {
                        let inner = std::mem::take(&mut self.buf);
                        self.emit_complete_block(inner.trim(), events);
                        self.state = JsonStreamState::Idle;
                        if stop_on_idle {
                            break;
                        }
                    }
                    break;
                }
                JsonStreamState::StreamingObjArgs {
                    index,
                    mut brace_depth,
                    mut in_string,
                    mut escaped,
                    mut emitted_any,
                } => {
                    let mut split_at = None;
                    for (pos, ch) in self.buf.char_indices() {
                        if in_string {
                            if escaped {
                                escaped = false;
                            } else if ch == '\\' {
                                escaped = true;
                            } else if ch == '"' {
                                in_string = false;
                            }
                            continue;
                        }
                        match ch {
                            '"' => in_string = true,
                            '{' => brace_depth += 1,
                            '}' => {
                                brace_depth = brace_depth.saturating_sub(1);
                                if brace_depth == 0 {
                                    split_at = Some(pos + ch.len_utf8());
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }

                    if let Some(end_pos) = split_at {
                        let delta = self.buf[..end_pos].to_string();
                        self.buf.drain(..end_pos);
                        if !delta.is_empty() {
                            push_args_head(&mut self.current_args_head, &delta);
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: delta,
                            });
                        }
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.record_completed_call(is_empty_args(&self.current_args_head));
                        self.state = JsonStreamState::AwaitClose {
                            outer_brace_depth: 1,
                            in_string: false,
                            escaped: false,
                        };
                        continue;
                    } else {
                        if !self.buf.is_empty() {
                            let delta = std::mem::take(&mut self.buf);
                            push_args_head(&mut self.current_args_head, &delta);
                            emitted_any = true;
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: delta,
                            });
                        }
                        if finishing {
                            if !emitted_any {
                                push_args_head(&mut self.current_args_head, "{}");
                                events.push(ToolStreamEvent::ToolCallArgsDelta {
                                    index,
                                    arguments_delta: "{}".to_string(),
                                });
                            }
                            events.push(ToolStreamEvent::ToolCallEnd { index });
                            self.record_completed_call(is_empty_args(&self.current_args_head));
                            self.state = JsonStreamState::Idle;
                        } else {
                            self.state = JsonStreamState::StreamingObjArgs {
                                index,
                                brace_depth,
                                in_string,
                                escaped,
                                emitted_any,
                            };
                        }
                        break;
                    }
                }
                JsonStreamState::StreamingStrArgs {
                    index,
                    mut emitted_any,
                    mut leading_ws,
                } => {
                    let mut decoded = String::new();
                    let mut end_pos = None;
                    let mut idx = 0usize;
                    let bytes = self.buf.as_bytes();
                    while idx < bytes.len() {
                        let b = bytes[idx];
                        if b == b'"' {
                            end_pos = Some(idx + 1);
                            break;
                        }
                        if b == b'\\' {
                            if idx + 1 >= bytes.len() {
                                if !finishing {
                                    // Hold back trailing '\' so next chunk completes escape atomically
                                    break;
                                } else {
                                    decoded.push('\\');
                                    idx += 1;
                                    continue;
                                }
                            }
                            let esc_ch = self.buf[idx + 1..].chars().next().unwrap();
                            let elen = esc_ch.len_utf8();
                            match esc_ch {
                                '"' => {
                                    decoded.push('"');
                                    idx += 1 + elen;
                                }
                                '\\' => {
                                    decoded.push('\\');
                                    idx += 1 + elen;
                                }
                                '/' => {
                                    decoded.push('/');
                                    idx += 1 + elen;
                                }
                                'n' => {
                                    decoded.push('\n');
                                    idx += 1 + elen;
                                }
                                'r' => {
                                    decoded.push('\r');
                                    idx += 1 + elen;
                                }
                                't' => {
                                    decoded.push('\t');
                                    idx += 1 + elen;
                                }
                                'b' => {
                                    decoded.push('\u{0008}');
                                    idx += 1 + elen;
                                }
                                'f' => {
                                    decoded.push('\u{000C}');
                                    idx += 1 + elen;
                                }
                                'u' => {
                                    if idx + 6 > bytes.len() {
                                        if !finishing {
                                            // Hold back incomplete `\uXXXX`
                                            break;
                                        } else {
                                            decoded.push_str("\\u");
                                            idx += 2;
                                        }
                                    } else if bytes[idx + 2..idx + 6]
                                        .iter()
                                        .all(|h| h.is_ascii_hexdigit())
                                    {
                                        if let Ok(code) =
                                            u16::from_str_radix(&self.buf[idx + 2..idx + 6], 16)
                                        {
                                            if (0xD800..=0xDBFF).contains(&code) {
                                                // UTF-16 high surrogate: hold back until low surrogate arrives
                                                if idx + 12 > bytes.len() && !finishing {
                                                    break;
                                                }
                                                if idx + 12 <= bytes.len()
                                                    && &bytes[idx + 6..idx + 8] == b"\\u"
                                                    && bytes[idx + 8..idx + 12]
                                                        .iter()
                                                        .all(|h| h.is_ascii_hexdigit())
                                                {
                                                    if let Ok(low) = u16::from_str_radix(
                                                        &self.buf[idx + 8..idx + 12],
                                                        16,
                                                    ) {
                                                        if (0xDC00..=0xDFFF).contains(&low) {
                                                            let cp = 0x10000
                                                                + (((code as u32 - 0xD800) << 10)
                                                                    | (low as u32 - 0xDC00));
                                                            if let Some(uc) = char::from_u32(cp) {
                                                                decoded.push(uc);
                                                            }
                                                            idx += 12;
                                                            continue;
                                                        }
                                                    }
                                                }
                                                decoded.push('\u{FFFD}');
                                                idx += 6;
                                            } else if let Some(uc) = char::from_u32(code as u32) {
                                                decoded.push(uc);
                                                idx += 6;
                                            } else {
                                                decoded.push('\u{FFFD}');
                                                idx += 6;
                                            }
                                        } else {
                                            decoded.push_str("\\u");
                                            idx += 2;
                                        }
                                    } else {
                                        decoded.push_str("\\u");
                                        idx += 2;
                                    }
                                }
                                other => {
                                    decoded.push(other);
                                    idx += 1 + elen;
                                }
                            }
                            continue;
                        }
                        let ch = self.buf[idx..].chars().next().unwrap();
                        decoded.push(ch);
                        idx += ch.len_utf8();
                    }

                    if !decoded.is_empty() {
                        if emitted_any {
                            push_args_head(&mut self.current_args_head, &decoded);
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: decoded,
                            });
                        } else if decoded.chars().any(|c| !c.is_whitespace()) {
                            let mut combined = std::mem::take(&mut leading_ws);
                            combined.push_str(&decoded);
                            push_args_head(&mut self.current_args_head, &combined);
                            emitted_any = true;
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: combined,
                            });
                        } else {
                            leading_ws.push_str(&decoded);
                        }
                    }

                    if let Some(ep) = end_pos {
                        self.buf.drain(..ep);
                        if !emitted_any {
                            leading_ws.clear();
                            push_args_head(&mut self.current_args_head, "{}");
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: "{}".to_string(),
                            });
                        }
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.record_completed_call(is_empty_args(&self.current_args_head));
                        self.state = JsonStreamState::AwaitClose {
                            outer_brace_depth: 1,
                            in_string: false,
                            escaped: false,
                        };
                        continue;
                    } else {
                        self.buf.drain(..idx);
                        if finishing {
                            if !emitted_any {
                                leading_ws.clear();
                                push_args_head(&mut self.current_args_head, "{}");
                                events.push(ToolStreamEvent::ToolCallArgsDelta {
                                    index,
                                    arguments_delta: "{}".to_string(),
                                });
                            }
                            events.push(ToolStreamEvent::ToolCallEnd { index });
                            self.record_completed_call(is_empty_args(&self.current_args_head));
                            self.state = JsonStreamState::Idle;
                        } else {
                            self.state = JsonStreamState::StreamingStrArgs {
                                index,
                                emitted_any,
                                leading_ws,
                            };
                        }
                        break;
                    }
                }
                JsonStreamState::AwaitClose {
                    mut outer_brace_depth,
                    mut in_string,
                    mut escaped,
                } => {
                    if outer_brace_depth > 0 {
                        let mut closed_at = None;
                        for (pos, ch) in self.buf.char_indices() {
                            if in_string {
                                if escaped {
                                    escaped = false;
                                } else if ch == '\\' {
                                    escaped = true;
                                } else if ch == '"' {
                                    in_string = false;
                                }
                                continue;
                            }
                            match ch {
                                '"' => in_string = true,
                                '{' => outer_brace_depth += 1,
                                '}' => {
                                    outer_brace_depth -= 1;
                                    if outer_brace_depth == 0 {
                                        closed_at = Some(pos + ch.len_utf8());
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(end_pos) = closed_at {
                            self.buf.drain(..end_pos);
                            self.state = JsonStreamState::AwaitClose {
                                outer_brace_depth: 0,
                                in_string: false,
                                escaped: false,
                            };
                            continue;
                        }
                        self.buf.clear();
                        if finishing {
                            self.state = JsonStreamState::Idle;
                            if stop_on_idle {
                                break;
                            }
                            continue;
                        } else {
                            self.state = JsonStreamState::AwaitClose {
                                outer_brace_depth,
                                in_string,
                                escaped,
                            };
                            break;
                        }
                    }

                    // outer_brace_depth == 0: wrapper object closed; consume optional close tag
                    if let Some((cpos, ctag, consume)) = self.find_earliest_close_tag(&self.buf) {
                        if self.buf[..cpos].trim().is_empty() {
                            let drain_len = if consume { cpos + ctag.len() } else { cpos };
                            self.buf.drain(..drain_len);
                            self.state = JsonStreamState::Idle;
                            if stop_on_idle {
                                break;
                            }
                            continue;
                        }
                    }

                    if !self.buf.is_empty() {
                        let after_trim = self.buf.trim_start();
                        let could_match_close = self.spec.close_tags.iter().any(|&(ct, _)| {
                            if ct.trim().is_empty() {
                                self.buf.starts_with(ct) || ct.starts_with(self.buf.as_str())
                            } else {
                                after_trim.is_empty()
                                    || after_trim.starts_with(ct)
                                    || ct.starts_with(after_trim)
                            }
                        });
                        if !could_match_close || finishing {
                            self.state = JsonStreamState::Idle;
                            if stop_on_idle {
                                break;
                            }
                            continue;
                        }
                    } else if finishing {
                        self.state = JsonStreamState::Idle;
                        break;
                    }
                    break;
                }
            }
        }
    }

    fn emit_complete_block(&mut self, inner: &str, events: &mut Vec<ToolStreamEvent>) {
        if self.stopped {
            return;
        }
        let mut calls = Vec::new();
        let trimmed = inner.trim();
        let fb = self.fallback_name.as_deref();
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            match val {
                Value::Array(arr) if self.spec.allow_array => {
                    for item in arr {
                        if let Some(c) = extract_call_from_json_value(&item, fb) {
                            calls.push(c);
                        }
                    }
                }
                obj => {
                    if let Some(c) = extract_call_from_json_value(&obj, fb) {
                        calls.push(c);
                    }
                }
            }
        }
        for c in calls {
            if self.stopped {
                break;
            }
            let index = self.calls_emitted;
            let empty = is_empty_args(&c.arguments);
            events.push(ToolStreamEvent::ToolCallStart {
                index,
                id: c.id,
                name: c.name,
            });
            events.push(ToolStreamEvent::ToolCallArgsDelta {
                index,
                arguments_delta: c.arguments,
            });
            events.push(ToolStreamEvent::ToolCallEnd { index });
            self.record_completed_call(empty);
        }
    }
}

impl StreamingToolCallExtractor for StreamingJsonTagExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.stopped {
            self.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.stopped {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.hit_guard
    }
}

fn scan_json_string_end(s: &str, quote_start: usize) -> Option<usize> {
    let mut escaped = false;
    for (rel, ch) in s[quote_start + 1..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            return Some(quote_start + 1 + rel + 1);
        }
    }
    None
}

fn skip_complete_json_value(s: &str, start: usize) -> Option<usize> {
    let b = s.as_bytes().get(start).copied()?;
    match b {
        b'"' => scan_json_string_end(s, start),
        b'{' => find_balanced_json_object_end(&s[start..]).map(|end| start + end),
        b'[' => find_balanced_json_array_end(&s[start..]).map(|end| start + end),
        _ => {
            let mut idx = start;
            let bytes = s.as_bytes();
            while idx < bytes.len()
                && !matches!(bytes[idx], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                idx += 1;
            }
            if idx < bytes.len() {
                Some(idx)
            } else {
                None
            }
        }
    }
}

// ============================================================================
// Streaming Batch-per-Block Wrapper (for custom syntaxes like pythonic/deepseek/xml)
// ============================================================================

struct StreamingBatchFallbackExtractor<P: ToolCallParser + Clone + 'static> {
    parser: P,
    opts: ToolParseOptions,
    open_markers: &'static [&'static str],
    buf: String,
    emitted_content_len: usize,
    calls_emitted: usize,
    stopped: bool,
    hit_guard: bool,
}

impl<P: ToolCallParser + Clone + 'static> StreamingBatchFallbackExtractor<P> {
    fn new(parser: P, opts: ToolParseOptions, open_markers: &'static [&'static str]) -> Self {
        Self {
            parser,
            opts,
            open_markers,
            buf: String::new(),
            emitted_content_len: 0,
            calls_emitted: 0,
            stopped: false,
            hit_guard: false,
        }
    }
}

impl<P: ToolCallParser + Clone + 'static> StreamingToolCallExtractor
    for StreamingBatchFallbackExtractor<P>
{
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        // If no opening marker has appeared yet, stream content safely with prefix holdback.
        // Also hold back trailing whitespace so batch `.trim()`/separator joining matches streaming.
        if !self.open_markers.iter().any(|m| self.buf.contains(m)) {
            let hold = longest_tag_prefix_holdback(&self.buf, self.open_markers);
            let mut safe_end = self.buf.len().saturating_sub(hold);
            while safe_end > self.emitted_content_len {
                let prev = self.buf[self.emitted_content_len..safe_end]
                    .chars()
                    .next_back()
                    .unwrap();
                if prev.is_whitespace() {
                    safe_end -= prev.len_utf8();
                } else {
                    break;
                }
            }
            if safe_end > self.emitted_content_len {
                let delta = self.buf[self.emitted_content_len..safe_end].to_string();
                self.emitted_content_len = safe_end;
                return vec![ToolStreamEvent::ContentDelta(delta)];
            }
        }
        Vec::new()
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        if self.stopped {
            return Vec::new();
        }
        let mut events = Vec::new();
        let res = self.parser.extract_tool_calls(&self.buf, &self.opts);
        if res.tool_calls.is_empty() {
            if self.buf.len() > self.emitted_content_len {
                events.push(ToolStreamEvent::ContentDelta(
                    self.buf[self.emitted_content_len..].to_string(),
                ));
            }
            return events;
        }
        if self.emitted_content_len == 0 {
            let rem = res.content.trim();
            if !rem.is_empty() {
                events.push(ToolStreamEvent::ContentDelta(rem.to_string()));
            }
        } else {
            let emitted_prefix = &self.buf[..self.emitted_content_len];
            let rem = if let Some(after) = res.content.strip_prefix(emitted_prefix) {
                after
            } else {
                let trimmed_prefix = emitted_prefix.trim();
                if !trimmed_prefix.is_empty() {
                    res.content
                        .strip_prefix(trimmed_prefix)
                        .unwrap_or(&res.content)
                } else {
                    res.content.trim()
                }
            };
            if !rem.is_empty() {
                events.push(ToolStreamEvent::ContentDelta(rem.to_string()));
            }
        }
        for tc in res.tool_calls {
            let idx = self.calls_emitted;
            self.calls_emitted += 1;
            events.push(ToolStreamEvent::ToolCallStart {
                index: idx,
                id: tc.id,
                name: tc.name,
            });
            events.push(ToolStreamEvent::ToolCallArgsDelta {
                index: idx,
                arguments_delta: tc.arguments,
            });
            events.push(ToolStreamEvent::ToolCallEnd { index: idx });
        }
        self.hit_guard = res.hit_loop_guard;
        if !self.opts.parallel_tool_calls || self.hit_guard {
            self.stopped = true;
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.hit_guard
    }
}

// ============================================================================
// Streaming XML-Parameter Extractor (qwen3_coder / seed_oss / glm4)
// ============================================================================

#[derive(Debug, Clone)]
enum XmlParamMode {
    /// `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
    FunctionParameter {
        open_tag: &'static str,
        close_tag: &'static str,
    },
    /// `<tool_call>NAME\n<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`
    GlmArgKeyValue,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum XmlStreamState {
    Idle,
    InFunctionHeader { index: usize, id: String },
    InParams { index: usize, need_comma: bool },
    InParamValue { index: usize, key: String, need_comma: bool },
}

struct StreamingXmlParamExtractor {
    mode: XmlParamMode,
    opts: ToolParseOptions,
    state: XmlStreamState,
    buf: String,
    calls_emitted: usize,
    empty_calls: usize,
    params_in_current: usize,
    stopped: bool,
    hit_guard: bool,
}

impl StreamingXmlParamExtractor {
    fn new(mode: XmlParamMode, opts: ToolParseOptions) -> Self {
        Self {
            mode,
            opts,
            state: XmlStreamState::Idle,
            buf: String::new(),
            calls_emitted: 0,
            empty_calls: 0,
            params_in_current: 0,
            stopped: false,
            hit_guard: false,
        }
    }

    fn open_tag(&self) -> &'static str {
        match &self.mode {
            XmlParamMode::FunctionParameter { open_tag, .. } => open_tag,
            XmlParamMode::GlmArgKeyValue => "<tool_call>",
        }
    }

    fn close_tag(&self) -> &'static str {
        match &self.mode {
            XmlParamMode::FunctionParameter { close_tag, .. } => close_tag,
            XmlParamMode::GlmArgKeyValue => "</tool_call>",
        }
    }

    fn record_call_end(&mut self) {
        self.calls_emitted += 1;
        if self.params_in_current == 0 {
            self.empty_calls += 1;
        }
        if !self.opts.parallel_tool_calls {
            self.stopped = true;
        }
        if self
            .opts
            .loop_guard
            .max_tool_calls
            .is_some_and(|m| self.calls_emitted >= m)
            || self
                .opts
                .loop_guard
                .max_empty_calls
                .is_some_and(|m| self.empty_calls >= m)
        {
            self.hit_guard = true;
            self.stopped = true;
        }
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        self.process_inner(events, finishing, false);
    }

    fn process_inner(
        &mut self,
        events: &mut Vec<ToolStreamEvent>,
        finishing: bool,
        stop_on_idle: bool,
    ) {
        let open_tag = self.open_tag();
        let close_tag = self.close_tag();
        loop {
            match self.state.clone() {
                XmlStreamState::Idle => {
                    if self.stopped {
                        self.buf.clear();
                        break;
                    }
                    if let Some(pos) = self.buf.find(open_tag) {
                        if pos > 0 {
                            events.push(ToolStreamEvent::ContentDelta(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + open_tag.len());
                        self.params_in_current = 0;
                        self.state = XmlStreamState::InFunctionHeader {
                            index: self.calls_emitted,
                            id: new_call_id(),
                        };
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(&mut self.buf)));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &[open_tag]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                XmlStreamState::InFunctionHeader { index, id } => {
                    let close_bound = self.buf.find(close_tag);
                    match &self.mode {
                        XmlParamMode::FunctionParameter { .. } => {
                            if let Some(fpos) = self.buf.find("<function=") {
                                if close_bound.map_or(true, |cpos| fpos < cpos) {
                                    let after = &self.buf[fpos + "<function=".len()..];
                                    if let Some(gt) = after.find('>') {
                                        let fn_name = after[..gt].trim().to_string();
                                        let drain_len = fpos + "<function=".len() + gt + 1;
                                        self.buf.drain(..drain_len);
                                        events.push(ToolStreamEvent::ToolCallStart {
                                            index,
                                            id,
                                            name: fn_name,
                                        });
                                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                                            index,
                                            arguments_delta: "{".to_string(),
                                        });
                                        self.state = XmlStreamState::InParams {
                                            index,
                                            need_comma: false,
                                        };
                                        continue;
                                    }
                                }
                            }
                            if let Some(cpos) = close_bound {
                                self.buf.drain(..cpos + close_tag.len());
                                self.state = XmlStreamState::Idle;
                                if stop_on_idle {
                                    break;
                                }
                                continue;
                            }
                        }
                        XmlParamMode::GlmArgKeyValue => {
                            let trimmed = self.buf.trim_start();
                            if trimmed.starts_with('{') {
                                if let Some(obj_end) = find_balanced_json_object_end(trimmed) {
                                    let ws_len = self.buf.len() - trimmed.len();
                                    let abs_end = ws_len + obj_end;
                                    let after_json = &self.buf[abs_end..];
                                    let after_trimmed = after_json.trim_start();
                                    let emit_and_idle = |this: &mut Self,
                                                         events: &mut Vec<ToolStreamEvent>,
                                                         inner: &str,
                                                         drain_len: usize| {
                                        this.buf.drain(..drain_len);
                                        if let Ok(val) = serde_json::from_str::<Value>(inner) {
                                            if let Some(c) =
                                                extract_call_from_json_value(&val, None)
                                            {
                                                this.params_in_current =
                                                    usize::from(!is_empty_args(&c.arguments));
                                                events.push(ToolStreamEvent::ToolCallStart {
                                                    index,
                                                    id: c.id,
                                                    name: c.name,
                                                });
                                                events.push(ToolStreamEvent::ToolCallArgsDelta {
                                                    index,
                                                    arguments_delta: c.arguments,
                                                });
                                                events.push(ToolStreamEvent::ToolCallEnd { index });
                                                this.record_call_end();
                                            }
                                        }
                                        this.state = XmlStreamState::Idle;
                                    };
                                    if after_trimmed.starts_with(close_tag) {
                                        let drain_len = abs_end
                                            + (after_json.len() - after_trimmed.len())
                                            + close_tag.len();
                                        let inner = trimmed[..obj_end].to_string();
                                        emit_and_idle(self, events, &inner, drain_len);
                                        if stop_on_idle {
                                            break;
                                        }
                                        continue;
                                    } else if !finishing
                                        && (after_trimmed.is_empty()
                                            || close_tag.starts_with(after_trimmed))
                                    {
                                        break;
                                    } else {
                                        let inner = trimmed[..obj_end].to_string();
                                        emit_and_idle(self, events, &inner, abs_end);
                                        if stop_on_idle {
                                            break;
                                        }
                                        continue;
                                    }
                                }
                                if !finishing {
                                    break;
                                }
                            } else {
                                let kpos_opt = self.buf.find("<arg_key>");
                                if let Some(kpos) = kpos_opt {
                                    if close_bound.map_or(true, |cpos| kpos < cpos) {
                                        let fn_name = self.buf[..kpos].trim().to_string();
                                        self.buf.drain(..kpos);
                                        events.push(ToolStreamEvent::ToolCallStart {
                                            index,
                                            id,
                                            name: fn_name,
                                        });
                                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                                            index,
                                            arguments_delta: "{".to_string(),
                                        });
                                        self.state = XmlStreamState::InParams {
                                            index,
                                            need_comma: false,
                                        };
                                        continue;
                                    }
                                }
                            }
                            if let Some(cpos) = close_bound {
                                let inner = self.buf[..cpos].trim().to_string();
                                self.buf.drain(..cpos + close_tag.len());
                                if inner.starts_with('{') {
                                    if let Ok(val) = serde_json::from_str::<Value>(&inner) {
                                        if let Some(c) = extract_call_from_json_value(&val, None) {
                                            self.params_in_current =
                                                usize::from(!is_empty_args(&c.arguments));
                                            events.push(ToolStreamEvent::ToolCallStart {
                                                index,
                                                id: c.id,
                                                name: c.name,
                                            });
                                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                                index,
                                                arguments_delta: c.arguments,
                                            });
                                            events.push(ToolStreamEvent::ToolCallEnd { index });
                                            self.record_call_end();
                                        }
                                    }
                                } else if !inner.is_empty() && !inner.contains('<') {
                                    events.push(ToolStreamEvent::ToolCallStart {
                                        index,
                                        id,
                                        name: inner,
                                    });
                                    events.push(ToolStreamEvent::ToolCallArgsDelta {
                                        index,
                                        arguments_delta: "{}".to_string(),
                                    });
                                    events.push(ToolStreamEvent::ToolCallEnd { index });
                                    self.record_call_end();
                                }
                                self.state = XmlStreamState::Idle;
                                if stop_on_idle {
                                    break;
                                }
                                continue;
                            }
                        }
                    }
                    if finishing {
                        self.buf.clear();
                        self.state = XmlStreamState::Idle;
                        if stop_on_idle {
                            break;
                        }
                    }
                    break;
                }
                XmlStreamState::InParams { index, need_comma } => {
                    let close_bound = self.buf.find(close_tag);
                    match &self.mode {
                        XmlParamMode::FunctionParameter { .. } => {
                            let fend_bound = self.buf.find("</function>");
                            let scan_bound = match (close_bound, fend_bound) {
                                (Some(c), Some(f)) => Some(c.min(f)),
                                (Some(c), None) => Some(c),
                                (None, Some(f)) => Some(f),
                                (None, None) => None,
                            };
                            if let Some(ppos) = self.buf.find("<parameter=") {
                                if scan_bound.map_or(true, |b| ppos < b) {
                                    let after = &self.buf[ppos + "<parameter=".len()..];
                                    if let Some(gt) = after.find('>') {
                                        let key = after[..gt].trim().to_string();
                                        let drain_len = ppos + "<parameter=".len() + gt + 1;
                                        self.buf.drain(..drain_len);
                                        self.state = XmlStreamState::InParamValue {
                                            index,
                                            key,
                                            need_comma,
                                        };
                                        continue;
                                    }
                                }
                            }
                            if let Some(fend) = fend_bound {
                                if close_bound.map_or(true, |cpos| fend < cpos) {
                                    // Consume </function> and wait for close_tag
                                    self.buf.drain(..fend + "</function>".len());
                                    continue;
                                }
                            }
                            if let Some(cpos) = close_bound {
                                self.buf.drain(..cpos + close_tag.len());
                                events.push(ToolStreamEvent::ToolCallArgsDelta {
                                    index,
                                    arguments_delta: "}".to_string(),
                                });
                                events.push(ToolStreamEvent::ToolCallEnd { index });
                                self.record_call_end();
                                self.state = XmlStreamState::Idle;
                                if stop_on_idle {
                                    break;
                                }
                                continue;
                            }
                        }
                        XmlParamMode::GlmArgKeyValue => {
                            if let Some(kpos) = self.buf.find("<arg_key>") {
                                if close_bound.map_or(true, |cpos| kpos < cpos) {
                                    let after = &self.buf[kpos + "<arg_key>".len()..];
                                    if let Some(kend) = after.find("</arg_key>") {
                                        let key = after[..kend].trim().to_string();
                                        let rest = &after[kend + "</arg_key>".len()..];
                                        if let Some(vpos) = rest.find("<arg_value>") {
                                            let abs_vstart = kpos
                                                + "<arg_key>".len()
                                                + kend
                                                + "</arg_key>".len()
                                                + vpos
                                                + "<arg_value>".len();
                                            if close_bound.map_or(true, |cpos| abs_vstart < cpos) {
                                                self.buf.drain(..abs_vstart);
                                                self.state = XmlStreamState::InParamValue {
                                                    index,
                                                    key,
                                                    need_comma,
                                                };
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some(cpos) = close_bound {
                                self.buf.drain(..cpos + close_tag.len());
                                events.push(ToolStreamEvent::ToolCallArgsDelta {
                                    index,
                                    arguments_delta: "}".to_string(),
                                });
                                events.push(ToolStreamEvent::ToolCallEnd { index });
                                self.record_call_end();
                                self.state = XmlStreamState::Idle;
                                if stop_on_idle {
                                    break;
                                }
                                continue;
                            }
                        }
                    }
                    if finishing {
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: "}".to_string(),
                        });
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.record_call_end();
                        self.buf.clear();
                        self.state = XmlStreamState::Idle;
                        if stop_on_idle {
                            break;
                        }
                    }
                    break;
                }
                XmlStreamState::InParamValue {
                    index,
                    key,
                    need_comma,
                } => {
                    let (end_tag, trim_all) = match &self.mode {
                        XmlParamMode::FunctionParameter { .. } => ("</parameter>", false),
                        XmlParamMode::GlmArgKeyValue => ("</arg_value>", true),
                    };
                    if let Some(epos) = self.buf.find(end_tag) {
                        let raw_val = self.buf[..epos].to_string();
                        self.buf.drain(..epos + end_tag.len());
                        let coerced = coerce_xml_param_value(&raw_val, trim_all);
                        let encoded_val =
                            serde_json::to_string(&coerced).unwrap_or_else(|_| "\"\"".to_string());
                        let encoded_key =
                            serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                        let prefix = if need_comma { "," } else { "" };
                        let fragment = format!("{}{}:{}", prefix, encoded_key, encoded_val);
                        self.params_in_current += 1;
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: fragment,
                        });
                        self.state = XmlStreamState::InParams {
                            index,
                            need_comma: true,
                        };
                        continue;
                    }
                    if finishing {
                        let coerced = coerce_xml_param_value(&self.buf, true);
                        let encoded_val =
                            serde_json::to_string(&coerced).unwrap_or_else(|_| "\"\"".to_string());
                        let encoded_key =
                            serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                        let prefix = if need_comma { "," } else { "" };
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: format!("{}{}:{}}}", prefix, encoded_key, encoded_val),
                        });
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.record_call_end();
                        self.buf.clear();
                        self.state = XmlStreamState::Idle;
                        if stop_on_idle {
                            break;
                        }
                    }
                    break;
                }
            }
        }
    }
}

impl StreamingToolCallExtractor for StreamingXmlParamExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.stopped {
            self.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.stopped {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.hit_guard
    }
}

// ============================================================================
// Concrete ToolCallParser Implementations (19 parsers + aliases)
// ============================================================================

/// Shared helper to extract `<open_tag>...</close_tag>` JSON blocks.
fn extract_tagged_json_calls(
    text: &str,
    open_tag: &str,
    close_tags: &[&str],
    allow_array: bool,
) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut remaining = String::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = text[cursor..].find(open_tag) {
        let start = cursor + rel_start;
        remaining.push_str(&text[cursor..start]);
        let inner_start = start + open_tag.len();

        let after_open = &text[inner_start..];
        let ws_len = after_open.len() - after_open.trim_start().len();
        let trimmed_start = inner_start + ws_len;
        let json_end_opt = if text[trimmed_start..].starts_with('{') {
            find_balanced_json_object_end(&text[trimmed_start..]).map(|e| trimmed_start + e)
        } else if allow_array && text[trimmed_start..].starts_with('[') {
            find_balanced_json_array_end(&text[trimmed_start..]).map(|e| trimmed_start + e)
        } else {
            None
        };

        let (inner, next_cursor) = if let Some(json_end) = json_end_opt {
            let after_json = &text[json_end..];
            let mut best_close: Option<(usize, &str)> = None;
            for &ct in close_tags {
                if let Some(rel) = after_json.find(ct) {
                    if after_json[..rel].trim().is_empty()
                        && best_close.map_or(true, |(b, _)| rel < b)
                    {
                        best_close = Some((rel, ct));
                    }
                }
            }
            let next_cur = if let Some((rel, ct)) = best_close {
                json_end + rel + ct.len()
            } else {
                json_end
            };
            (text[trimmed_start..json_end].trim(), next_cur)
        } else {
            let mut earliest_close: Option<(usize, &str)> = None;
            for &ct in close_tags {
                if let Some(rel_end) = text[inner_start..].find(ct) {
                    if earliest_close.map_or(true, |(b, _)| rel_end < b) {
                        earliest_close = Some((rel_end, ct));
                    }
                }
            }

            if let Some((rel_end, ct)) = earliest_close {
                (
                    text[inner_start..inner_start + rel_end].trim(),
                    inner_start + rel_end + ct.len(),
                )
            } else {
                (text[inner_start..].trim(), text.len())
            }
        };

        let mut parsed_any = false;
        let json_slice = inner
            .find(|c| c == '{' || (allow_array && c == '['))
            .map(|i| &inner[i..])
            .unwrap_or(inner);
        if let Ok(val) = serde_json::from_str::<Value>(json_slice) {
            match val {
                Value::Array(arr) if allow_array => {
                    for item in arr {
                        if let Some(c) = extract_call_from_json_value(&item, None) {
                            calls.push(c);
                            parsed_any = true;
                        }
                    }
                }
                obj => {
                    if let Some(c) = extract_call_from_json_value(&obj, None) {
                        calls.push(c);
                        parsed_any = true;
                    }
                }
            }
        }

        if !parsed_any {
            remaining.push_str(&text[start..next_cursor]);
        }
        cursor = next_cursor;
    }

    if cursor < text.len() {
        remaining.push_str(&text[cursor..]);
    }
    (remaining.trim().to_string(), calls)
}

/// 1. Inkling-2-Mini native parser (`<|message_model|>[name]<|content_invoke_tool_json|>{...}<|end_message|>` + `<tool_call>` fallback)
#[derive(Clone)]
pub struct InklingToolParser;

impl ToolCallParser for InklingToolParser {
    fn name(&self) -> &'static str {
        "inkling"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let mut calls = Vec::new();
        let mut remaining = String::new();
        let mut cursor = 0usize;
        let invoke_tag = "<|content_invoke_tool_json|>";
        let end_markers = [
            "<|end_message|>",
            "<|content_model_end_sampling|>",
            "<|message_model|>",
            "<|content_text|>",
            "<|content_thinking|>",
        ];

        while let Some(rel_inv) = text[cursor..].find(invoke_tag) {
            let inv_pos = cursor + rel_inv;
            // Check if `<|message_model|>tool_name` header immediately precedes inv_pos
            let before = &text[cursor..inv_pos];
            let (keep_before, header_name) = if let Some(hdr_rel) = before.rfind("<|message_model|>") {
                let name_slice = before[hdr_rel + "<|message_model|>".len()..].trim();
                let clean_name = if !name_slice.is_empty() && !name_slice.contains('<') {
                    Some(name_slice.to_string())
                } else {
                    None
                };
                (&before[..hdr_rel], clean_name)
            } else {
                (before, None)
            };
            remaining.push_str(keep_before);

            let inner_start = inv_pos + invoke_tag.len();
            let mut earliest: Option<(usize, &str)> = None;
            for m in end_markers {
                if let Some(r) = text[inner_start..].find(m) {
                    if earliest.map_or(true, |(b, _)| r < b) {
                        earliest = Some((r, m));
                    }
                }
            }
            let (inner, next_cursor) = if let Some((r, m)) = earliest {
                (
                    text[inner_start..inner_start + r].trim(),
                    if m == "<|end_message|>" || m == "<|content_model_end_sampling|>" {
                        inner_start + r + m.len()
                    } else {
                        inner_start + r
                    },
                )
            } else {
                (text[inner_start..].trim(), text.len())
            };

            let json_start = inner.find('{').unwrap_or(0);
            let parsed_ok = serde_json::Deserializer::from_str(&inner[json_start..])
                .into_iter::<Value>()
                .next()
                .transpose()
                .ok()
                .flatten()
                .and_then(|v| extract_call_from_json_value(&v, header_name.as_deref()));

            if let Some(call) = parsed_ok {
                calls.push(call);
            } else {
                remaining.push_str(&text[inv_pos..next_cursor]);
            }
            cursor = next_cursor;
        }
        if cursor < text.len() {
            remaining.push_str(&text[cursor..]);
        }

        // Also support `<tool_call>{...}</tool_call>` fallback
        let (final_rem, mut extra_calls) =
            extract_tagged_json_calls(&remaining, "<tool_call>", &["</tool_call>"], false);
        calls.append(&mut extra_calls);
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: final_rem,
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingInklingExtractor::new(opts))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InklingStreamPhase {
    Idle,
    AfterMessageModel,
    InInvokeJson,
    InToolCallTag,
}

struct StreamingInklingExtractor {
    phase: InklingStreamPhase,
    json: StreamingJsonTagExtractor,
}

impl StreamingInklingExtractor {
    fn new(opts: ToolParseOptions) -> Self {
        Self {
            phase: InklingStreamPhase::Idle,
            json: StreamingJsonTagExtractor::new(
                JsonTagSpec {
                    open_tag: "<|content_invoke_tool_json|>",
                    close_tags: vec![
                        ("<|end_message|>", true),
                        ("<|content_model_end_sampling|>", true),
                        ("<|message_model|>", false),
                        ("<|content_text|>", false),
                        ("<|content_thinking|>", false),
                    ],
                    allow_array: false,
                },
                opts,
            ),
        }
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        const TAG_MSG_MODEL: &str = "<|message_model|>";
        const TAG_INVOKE: &str = "<|content_invoke_tool_json|>";
        const TAG_TOOL_CALL: &str = "<tool_call>";

        loop {
            match self.phase {
                InklingStreamPhase::Idle => {
                    if self.json.stopped {
                        self.json.buf.clear();
                        break;
                    }
                    let candidates = [TAG_MSG_MODEL, TAG_INVOKE, TAG_TOOL_CALL];
                    let mut earliest: Option<(usize, &str)> = None;
                    for tag in candidates {
                        if let Some(pos) = self.json.buf.find(tag) {
                            if earliest.map_or(true, |(b, _)| pos < b) {
                                earliest = Some((pos, tag));
                            }
                        }
                    }
                    if let Some((pos, tag)) = earliest {
                        if pos > 0 {
                            events.push(ToolStreamEvent::ContentDelta(
                                self.json.buf[..pos].to_string(),
                            ));
                        }
                        self.json.buf.drain(..pos + tag.len());
                        match tag {
                            TAG_MSG_MODEL => {
                                self.phase = InklingStreamPhase::AfterMessageModel;
                            }
                            TAG_INVOKE => {
                                self.json.fallback_name = None;
                                self.json.spec.close_tags = vec![
                                    ("<|end_message|>", true),
                                    ("<|content_model_end_sampling|>", true),
                                    ("<|message_model|>", false),
                                    ("<|content_text|>", false),
                                    ("<|content_thinking|>", false),
                                ];
                                self.json.current_args_head.clear();
                                self.json.state = JsonStreamState::InToolHeader {
                                    index: self.json.calls_emitted,
                                    id: new_call_id(),
                                };
                                self.phase = InklingStreamPhase::InInvokeJson;
                            }
                            _ => {
                                self.json.fallback_name = None;
                                self.json.spec.close_tags = vec![("</tool_call>", true)];
                                self.json.current_args_head.clear();
                                self.json.state = JsonStreamState::InToolHeader {
                                    index: self.json.calls_emitted,
                                    id: new_call_id(),
                                };
                                self.phase = InklingStreamPhase::InToolCallTag;
                            }
                        }
                        continue;
                    }
                    if finishing {
                        if !self.json.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(
                                &mut self.json.buf,
                            )));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.json.buf, &candidates);
                    let emit_len = self.json.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.json.buf[..emit_len].to_string();
                        self.json.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                InklingStreamPhase::AfterMessageModel => {
                    if self.json.stopped {
                        self.json.buf.clear();
                        self.phase = InklingStreamPhase::Idle;
                        break;
                    }
                    if let Some(inv_pos) = self.json.buf.find(TAG_INVOKE) {
                        if !self.json.buf[..inv_pos].contains('<') {
                            let raw_name = self.json.buf[..inv_pos].trim().to_string();
                            self.json.buf.drain(..inv_pos + TAG_INVOKE.len());
                            self.json.fallback_name =
                                if raw_name.is_empty() { None } else { Some(raw_name) };
                            self.json.spec.close_tags = vec![
                                ("<|end_message|>", true),
                                ("<|content_model_end_sampling|>", true),
                                ("<|message_model|>", false),
                                ("<|content_text|>", false),
                                ("<|content_thinking|>", false),
                            ];
                            self.json.current_args_head.clear();
                            self.json.state = JsonStreamState::InToolHeader {
                                index: self.json.calls_emitted,
                                id: new_call_id(),
                            };
                            self.phase = InklingStreamPhase::InInvokeJson;
                            continue;
                        }
                    }
                    if let Some(lt_pos) = self.json.buf.find('<') {
                        let after_lt = &self.json.buf[lt_pos..];
                        if TAG_INVOKE.starts_with(after_lt) && !finishing {
                            break;
                        }
                        let mut emitted = String::from(TAG_MSG_MODEL);
                        emitted.push_str(&self.json.buf[..lt_pos]);
                        events.push(ToolStreamEvent::ContentDelta(emitted));
                        self.json.buf.drain(..lt_pos);
                        self.phase = InklingStreamPhase::Idle;
                        continue;
                    }
                    if finishing
                        || self.json.buf.trim().contains(char::is_whitespace)
                        || self.json.buf.len() > 128
                    {
                        let mut emitted = String::from(TAG_MSG_MODEL);
                        emitted.push_str(&self.json.buf);
                        self.json.buf.clear();
                        events.push(ToolStreamEvent::ContentDelta(emitted));
                        self.phase = InklingStreamPhase::Idle;
                        if finishing {
                            break;
                        }
                        continue;
                    }
                    break;
                }
                InklingStreamPhase::InInvokeJson | InklingStreamPhase::InToolCallTag => {
                    self.json.process_inner(events, finishing, true);
                    if self.json.state == JsonStreamState::Idle {
                        self.json.fallback_name = None;
                        self.phase = InklingStreamPhase::Idle;
                        continue;
                    }
                    break;
                }
            }
        }
    }
}

impl StreamingToolCallExtractor for StreamingInklingExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.json.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.json.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.json.hit_guard
    }
}

/// 2 & 3. Hermes / Qwen2.5 (`<tool_call>{...}</tool_call>`)
#[derive(Clone)]
pub struct TaggedJsonToolParser {
    parser_name: &'static str,
    open_tag: &'static str,
    close_tag: &'static str,
    allow_array: bool,
}

impl ToolCallParser for TaggedJsonToolParser {
    fn name(&self) -> &'static str {
        self.parser_name
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let (rem, calls) =
            extract_tagged_json_calls(text, self.open_tag, &[self.close_tag], self.allow_array);
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: rem,
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingJsonTagExtractor::new_simple(
            self.open_tag,
            vec![self.close_tag],
            self.allow_array,
            opts,
        ))
    }
}

fn parse_xml_function_at(rest: &str, close_tag: &str) -> Option<(ParsedToolCall, usize)> {
    let fpos = rest.find("<function=")?;
    if rest[..fpos].contains(close_tag) {
        return None;
    }
    let after_eq = &rest[fpos + "<function=".len()..];
    let gt = after_eq.find('>')?;
    let fn_name = after_eq[..gt].trim();
    if fn_name.is_empty() {
        return None;
    }
    let mut pcur = fpos + "<function=".len() + gt + 1;
    let mut args = Map::new();

    loop {
        let close_bound = rest[pcur..].find(close_tag);
        let fend_bound = rest[pcur..].find("</function>");
        let scan_bound = match (close_bound, fend_bound) {
            (Some(c), Some(f)) => Some(c.min(f)),
            (Some(c), None) => Some(c),
            (None, Some(f)) => Some(f),
            (None, None) => None,
        };

        if let Some(rel_p) = rest[pcur..].find("<parameter=") {
            if scan_bound.map_or(true, |b| rel_p < b) {
                let p_start = pcur + rel_p + "<parameter=".len();
                let Some(p_gt) = rest[p_start..].find('>') else {
                    pcur = rest.len();
                    break;
                };
                let key = rest[p_start..p_start + p_gt].trim();
                let val_start = p_start + p_gt + 1;
                let (raw_val, trim_all, next_pcur) =
                    if let Some(ve_rel) = rest[val_start..].find("</parameter>") {
                        let ve = val_start + ve_rel;
                        (&rest[val_start..ve], false, ve + "</parameter>".len())
                    } else {
                        (&rest[val_start..], true, rest.len())
                    };
                let json_val = coerce_xml_param_value(raw_val, trim_all);
                args.insert(key.to_string(), json_val);
                pcur = next_pcur;
                continue;
            }
        }

        if let Some(fend) = fend_bound {
            if close_bound.map_or(true, |c| fend < c) {
                pcur += fend + "</function>".len();
                if let Some(cpos) = rest[pcur..].find(close_tag) {
                    if rest[pcur..pcur + cpos].trim().is_empty() {
                        pcur += cpos + close_tag.len();
                    }
                }
                break;
            }
        }
        if let Some(cpos) = close_bound {
            pcur += cpos + close_tag.len();
        } else {
            pcur = rest.len();
        }
        break;
    }

    Some((
        ParsedToolCall {
            id: new_call_id(),
            name: fn_name.to_string(),
            arguments: Value::Object(args).to_string(),
        },
        pcur,
    ))
}

/// 4 & 5 & 18. XML `<function=NAME><parameter=K>V</parameter></function>` parser (`qwen3`, `qwen3_coder`, `seed_oss`)
#[derive(Clone)]
pub struct XmlFunctionToolParser {
    parser_name: &'static str,
    open_tag: &'static str,
    close_tag: &'static str,
    allow_json_fallback: bool,
}

impl ToolCallParser for XmlFunctionToolParser {
    fn name(&self) -> &'static str {
        self.parser_name
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let mut calls = Vec::new();
        let mut remaining = String::new();
        let mut cur = 0usize;

        while let Some(rel) = text[cur..].find(self.open_tag) {
            let start = cur + rel;
            remaining.push_str(&text[cur..start]);
            let inner_start = start + self.open_tag.len();
            let rest = &text[inner_start..];
            let trimmed_after = rest.trim_start();

            if !(self.allow_json_fallback && trimmed_after.starts_with('{')) {
                if let Some((c, consumed)) = parse_xml_function_at(rest, self.close_tag) {
                    calls.push(c);
                    cur = inner_start + consumed;
                    continue;
                }
            }

            let ws_len = rest.len() - trimmed_after.len();
            let trimmed_start = inner_start + ws_len;
            let json_end_opt = if self.allow_json_fallback && trimmed_after.starts_with('{') {
                find_balanced_json_object_end(trimmed_after).map(|e| trimmed_start + e)
            } else {
                None
            };

            let (inner, next_cur) = if let Some(json_end) = json_end_opt {
                let after_json = &text[json_end..];
                let next_cur = if let Some(rel_close) = after_json.find(self.close_tag) {
                    if after_json[..rel_close].trim().is_empty() {
                        json_end + rel_close + self.close_tag.len()
                    } else {
                        json_end
                    }
                } else {
                    json_end
                };
                (text[trimmed_start..json_end].trim(), next_cur)
            } else if let Some(rel_end) = rest.find(self.close_tag) {
                (
                    rest[..rel_end].trim(),
                    inner_start + rel_end + self.close_tag.len(),
                )
            } else {
                (rest.trim(), text.len())
            };

            if self.allow_json_fallback {
                if let Ok(v) = serde_json::from_str::<Value>(inner) {
                    if let Some(c) = extract_call_from_json_value(&v, None) {
                        calls.push(c);
                    } else {
                        remaining.push_str(&text[start..next_cur]);
                    }
                } else {
                    remaining.push_str(&text[start..next_cur]);
                }
            } else {
                remaining.push_str(&text[start..next_cur]);
            }
            cur = next_cur;
        }
        if cur < text.len() {
            remaining.push_str(&text[cur..]);
        }
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: remaining.trim().to_string(),
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        if self.allow_json_fallback {
            Box::new(StreamingQwen3AutoExtractor::new(
                self.open_tag,
                self.close_tag,
                opts,
            ))
        } else {
            Box::new(StreamingXmlParamExtractor::new(
                XmlParamMode::FunctionParameter {
                    open_tag: self.open_tag,
                    close_tag: self.close_tag,
                },
                opts,
            ))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen3StreamPhase {
    Idle,
    DetectFormat,
    InJson,
    InXml,
}

struct StreamingQwen3AutoExtractor {
    open_tag: &'static str,
    close_tag: &'static str,
    phase: Qwen3StreamPhase,
    buf: String,
    json: StreamingJsonTagExtractor,
    xml: StreamingXmlParamExtractor,
}

impl StreamingQwen3AutoExtractor {
    fn new(open_tag: &'static str, close_tag: &'static str, opts: ToolParseOptions) -> Self {
        Self {
            open_tag,
            close_tag,
            phase: Qwen3StreamPhase::Idle,
            buf: String::new(),
            json: StreamingJsonTagExtractor::new_simple(
                open_tag,
                vec![close_tag],
                false,
                opts.clone(),
            ),
            xml: StreamingXmlParamExtractor::new(
                XmlParamMode::FunctionParameter {
                    open_tag,
                    close_tag,
                },
                opts,
            ),
        }
    }

    fn calls_emitted(&self) -> usize {
        self.json.calls_emitted.max(self.xml.calls_emitted)
    }

    fn empty_calls(&self) -> usize {
        self.json.empty_calls.max(self.xml.empty_calls)
    }

    fn is_stopped(&self) -> bool {
        self.json.stopped || self.xml.stopped
    }

    fn is_hit_guard(&self) -> bool {
        self.json.hit_guard || self.xml.hit_guard
    }

    fn sync_counters_to_delegates(&mut self) {
        let calls = self.calls_emitted();
        let empties = self.empty_calls();
        let stopped = self.is_stopped();
        let hit_guard = self.is_hit_guard();
        self.json.calls_emitted = calls;
        self.json.empty_calls = empties;
        self.json.stopped = stopped;
        self.json.hit_guard = hit_guard;
        self.xml.calls_emitted = calls;
        self.xml.empty_calls = empties;
        self.xml.stopped = stopped;
        self.xml.hit_guard = hit_guard;
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        loop {
            match self.phase {
                Qwen3StreamPhase::Idle => {
                    if self.is_stopped() {
                        self.buf.clear();
                        break;
                    }
                    if let Some(pos) = self.buf.find(self.open_tag) {
                        if pos > 0 {
                            events.push(ToolStreamEvent::ContentDelta(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + self.open_tag.len());
                        self.phase = Qwen3StreamPhase::DetectFormat;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(&mut self.buf)));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &[self.open_tag]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                Qwen3StreamPhase::DetectFormat => {
                    let close_pos = self.buf.find(self.close_tag);
                    let trimmed = self.buf.trim_start();
                    if trimmed.is_empty() {
                        if finishing {
                            self.buf.clear();
                            self.phase = Qwen3StreamPhase::Idle;
                        }
                        break;
                    }
                    let fn_pos = self.buf.find("<function=");
                    let is_xml = trimmed.starts_with("<function=")
                        || fn_pos.is_some_and(|fp| close_pos.map_or(true, |cp| fp < cp));
                    if trimmed.starts_with('{') {
                        self.sync_counters_to_delegates();
                        self.json.buf = std::mem::take(&mut self.buf);
                        self.json.current_args_head.clear();
                        self.json.state = JsonStreamState::InToolHeader {
                            index: self.json.calls_emitted,
                            id: new_call_id(),
                        };
                        self.phase = Qwen3StreamPhase::InJson;
                        continue;
                    } else if is_xml {
                        self.sync_counters_to_delegates();
                        self.xml.buf = std::mem::take(&mut self.buf);
                        self.xml.params_in_current = 0;
                        self.xml.state = XmlStreamState::InFunctionHeader {
                            index: self.xml.calls_emitted,
                            id: new_call_id(),
                        };
                        self.phase = Qwen3StreamPhase::InXml;
                        continue;
                    } else if let Some(cpos) = close_pos {
                        let mut raw = String::from(self.open_tag);
                        raw.push_str(&self.buf[..cpos + self.close_tag.len()]);
                        self.buf.drain(..cpos + self.close_tag.len());
                        events.push(ToolStreamEvent::ContentDelta(raw));
                        self.phase = Qwen3StreamPhase::Idle;
                        continue;
                    } else if finishing {
                        let mut raw = String::from(self.open_tag);
                        raw.push_str(&std::mem::take(&mut self.buf));
                        events.push(ToolStreamEvent::ContentDelta(raw));
                        self.phase = Qwen3StreamPhase::Idle;
                        break;
                    }
                    break;
                }
                Qwen3StreamPhase::InJson => {
                    if !self.buf.is_empty() {
                        self.json.buf.push_str(&std::mem::take(&mut self.buf));
                    }
                    self.json.process_inner(events, finishing, true);
                    if self.json.state == JsonStreamState::Idle || self.json.stopped {
                        self.buf = std::mem::take(&mut self.json.buf);
                        self.sync_counters_to_delegates();
                        self.phase = Qwen3StreamPhase::Idle;
                        continue;
                    }
                    break;
                }
                Qwen3StreamPhase::InXml => {
                    if !self.buf.is_empty() {
                        self.xml.buf.push_str(&std::mem::take(&mut self.buf));
                    }
                    self.xml.process_inner(events, finishing, true);
                    if self.xml.state == XmlStreamState::Idle || self.xml.stopped {
                        self.buf = std::mem::take(&mut self.xml.buf);
                        self.sync_counters_to_delegates();
                        self.phase = Qwen3StreamPhase::Idle;
                        continue;
                    }
                    break;
                }
            }
        }
    }
}

impl StreamingToolCallExtractor for StreamingQwen3AutoExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.is_stopped() {
            self.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.is_stopped() {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.is_stopped()
    }

    fn hit_loop_guard(&self) -> bool {
        self.is_hit_guard()
    }
}

/// 6. Llama 3 / 3.1 / 3.2 / 4 (`<|python_tag|>` + `;`-separated JSON calls)
#[derive(Clone)]
pub struct Llama3JsonToolParser;

impl ToolCallParser for Llama3JsonToolParser {
    fn name(&self) -> &'static str {
        "llama3_json"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let (prefix_content, json_region) = if let Some(pos) = text.find("<|python_tag|>") {
            (
                text[..pos].trim().to_string(),
                text[pos + "<|python_tag|>".len()..].trim(),
            )
        } else if text.trim_start().starts_with('{') {
            (String::new(), text.trim())
        } else {
            return ToolParseResult {
                content: text.trim().to_string(),
                tool_calls: Vec::new(),
                hit_loop_guard: false,
            };
        };

        let mut calls = Vec::new();
        let mut s = json_region;
        while !s.is_empty() {
            s = s.trim_start_matches(|c: char| c.is_whitespace() || c == ';');
            if let Some(end_tag) = s.strip_suffix("<|eom_id|>") {
                s = end_tag;
            }
            if !s.starts_with('{') {
                break;
            }
            if let Some(end) = find_balanced_json_object_end(s) {
                if let Ok(val) = serde_json::from_str::<Value>(&s[..end]) {
                    if let Some(c) = extract_call_from_json_value(&val, None) {
                        calls.push(c);
                    }
                }
                s = &s[end..];
            } else {
                break;
            }
        }

        if calls.is_empty() {
            return ToolParseResult {
                content: text.trim().to_string(),
                tool_calls: Vec::new(),
                hit_loop_guard: false,
            };
        }
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: prefix_content,
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingLlama3JsonExtractor::new(opts))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Llama3StreamPhase {
    Idle,
    InJsonCall,
    AfterSeparator,
}

struct StreamingLlama3JsonExtractor {
    phase: Llama3StreamPhase,
    json: StreamingJsonTagExtractor,
}

impl StreamingLlama3JsonExtractor {
    fn new(opts: ToolParseOptions) -> Self {
        Self {
            phase: Llama3StreamPhase::Idle,
            json: StreamingJsonTagExtractor::new_simple(
                "<|python_tag|>",
                vec!["<|eom_id|>", "<|eot_id|>"],
                false,
                opts,
            ),
        }
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        const OPEN_TAG: &str = "<|python_tag|>";
        const END_TAGS: &[&str] = &["<|eom_id|>", "<|eot_id|>"];

        loop {
            match self.phase {
                Llama3StreamPhase::Idle => {
                    if self.json.stopped {
                        self.json.buf.clear();
                        break;
                    }
                    if let Some(pos) = self.json.buf.find(OPEN_TAG) {
                        if pos > 0 {
                            events.push(ToolStreamEvent::ContentDelta(
                                self.json.buf[..pos].to_string(),
                            ));
                        }
                        self.json.buf.drain(..pos + OPEN_TAG.len());
                        self.json.current_args_head.clear();
                        self.json.state = JsonStreamState::InToolHeader {
                            index: self.json.calls_emitted,
                            id: new_call_id(),
                        };
                        self.phase = Llama3StreamPhase::InJsonCall;
                        continue;
                    }
                    if finishing {
                        if !self.json.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(
                                &mut self.json.buf,
                            )));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.json.buf, &[OPEN_TAG]);
                    let emit_len = self.json.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.json.buf[..emit_len].to_string();
                        self.json.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                Llama3StreamPhase::InJsonCall => {
                    self.json.process_inner(events, finishing, true);
                    if self.json.state == JsonStreamState::Idle {
                        if self.json.stopped {
                            self.json.buf.clear();
                            self.phase = Llama3StreamPhase::Idle;
                            break;
                        }
                        self.phase = Llama3StreamPhase::AfterSeparator;
                        continue;
                    }
                    break;
                }
                Llama3StreamPhase::AfterSeparator => {
                    let trimmed_len = self
                        .json
                        .buf
                        .find(|c: char| !c.is_ascii_whitespace() && c != ';')
                        .unwrap_or(self.json.buf.len());
                    if trimmed_len > 0 {
                        self.json.buf.drain(..trimmed_len);
                    }
                    if let Some(&end_tag) = END_TAGS
                        .iter()
                        .find(|&&t| self.json.buf.starts_with(t))
                    {
                        self.json.buf.drain(..end_tag.len());
                        self.phase = Llama3StreamPhase::Idle;
                        continue;
                    }
                    if !finishing
                        && !self.json.buf.is_empty()
                        && END_TAGS
                            .iter()
                            .any(|t| t.starts_with(self.json.buf.as_str()))
                    {
                        break;
                    }
                    if self.json.buf.is_empty() {
                        if finishing {
                            self.phase = Llama3StreamPhase::Idle;
                        }
                        break;
                    }
                    if self.json.buf.starts_with('{') {
                        if self.json.stopped {
                            self.json.buf.clear();
                            self.phase = Llama3StreamPhase::Idle;
                            break;
                        }
                        self.json.current_args_head.clear();
                        self.json.state = JsonStreamState::InToolHeader {
                            index: self.json.calls_emitted,
                            id: new_call_id(),
                        };
                        self.phase = Llama3StreamPhase::InJsonCall;
                        continue;
                    }
                    self.phase = Llama3StreamPhase::Idle;
                    continue;
                }
            }
        }
    }
}

impl StreamingToolCallExtractor for StreamingLlama3JsonExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.json.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.json.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.json.hit_guard
    }
}

/// 7. Mistral (`[TOOL_CALLS][{...}]` and `[TOOL_CALLS]name{...}`)
#[derive(Clone)]
pub struct MistralToolParser;

impl ToolCallParser for MistralToolParser {
    fn name(&self) -> &'static str {
        "mistral"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let marker = "[TOOL_CALLS]";
        let Some(pos) = text.find(marker) else {
            return ToolParseResult {
                content: text.trim().to_string(),
                tool_calls: Vec::new(),
                hit_loop_guard: false,
            };
        };

        let mut remaining = text[..pos].trim().to_string();
        let mut rest = text[pos + marker.len()..].trim();
        let mut calls = Vec::new();
        let append_prose = |buf: &mut String, extra: &str| {
            let t = extra.trim();
            if !t.is_empty() {
                if !buf.is_empty() {
                    buf.push(' ');
                }
                buf.push_str(t);
            }
        };

        if rest.starts_with('[') {
            if let Some(end) = find_balanced_json_array_end(rest) {
                if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&rest[..end]) {
                    for item in arr {
                        if let Some(c) = extract_call_from_json_value(&item, None) {
                            calls.push(c);
                        }
                    }
                }
                let mut tail = rest[end..].trim_start();
                if let Some(after_end) = tail.strip_prefix("</s>") {
                    tail = after_end.trim_start();
                }
                append_prose(&mut remaining, tail);
            } else {
                append_prose(&mut remaining, rest);
            }
        } else {
            while !rest.is_empty() {
                rest = rest.trim_start();
                if let Some(after_end) = rest.strip_prefix("</s>") {
                    append_prose(&mut remaining, after_end);
                    break;
                }
                if let Some(next_m) = rest.strip_prefix(marker) {
                    rest = next_m.trim_start();
                    continue;
                }
                let Some(brace) = rest.find('{') else {
                    append_prose(&mut remaining, rest);
                    break;
                };
                if let Some(end_tok_pos) = rest[..brace].find("</s>") {
                    append_prose(&mut remaining, &rest[..end_tok_pos]);
                    append_prose(&mut remaining, &rest[end_tok_pos + "</s>".len()..]);
                    break;
                }
                let fn_name = rest[..brace].trim();
                if fn_name.contains('\n') {
                    append_prose(&mut remaining, rest);
                    break;
                }
                let obj_slice = &rest[brace..];
                let Some(end) = find_balanced_json_object_end(obj_slice) else {
                    append_prose(&mut remaining, rest);
                    break;
                };
                if let Ok(val) = serde_json::from_str::<Value>(&obj_slice[..end]) {
                    if !fn_name.is_empty() {
                        calls.push(ParsedToolCall {
                            id: new_call_id(),
                            name: fn_name.to_string(),
                            arguments: val.to_string(),
                        });
                    } else if let Some(c) = extract_call_from_json_value(&val, None) {
                        calls.push(c);
                    }
                }
                rest = &obj_slice[end..];
            }
        }

        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: remaining,
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingMistralExtractor::new(opts))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MistralStreamPhase {
    Idle,
    AfterMarker,
    InJsonObject,
    StreamingNamedArgs {
        index: usize,
        brace_depth: usize,
        in_string: bool,
        escaped: bool,
        emitted_any: bool,
    },
}

struct StreamingMistralExtractor {
    phase: MistralStreamPhase,
    json: StreamingJsonTagExtractor,
}

impl StreamingMistralExtractor {
    fn new(opts: ToolParseOptions) -> Self {
        Self {
            phase: MistralStreamPhase::Idle,
            json: StreamingJsonTagExtractor::new(
                JsonTagSpec {
                    open_tag: "[TOOL_CALLS]",
                    close_tags: vec![],
                    allow_array: true,
                },
                opts,
            ),
        }
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        const MARKER: &str = "[TOOL_CALLS]";
        const END_TOK: &str = "</s>";

        loop {
            match self.phase {
                MistralStreamPhase::Idle => {
                    if self.json.stopped {
                        self.json.buf.clear();
                        break;
                    }
                    if let Some(pos) = self.json.buf.find(MARKER) {
                        if pos > 0 {
                            events.push(ToolStreamEvent::ContentDelta(
                                self.json.buf[..pos].to_string(),
                            ));
                        }
                        self.json.buf.drain(..pos + MARKER.len());
                        self.phase = MistralStreamPhase::AfterMarker;
                        continue;
                    }
                    if finishing {
                        if !self.json.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(
                                &mut self.json.buf,
                            )));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.json.buf, &[MARKER]);
                    let emit_len = self.json.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.json.buf[..emit_len].to_string();
                        self.json.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                MistralStreamPhase::AfterMarker => {
                    if self.json.stopped {
                        self.json.buf.clear();
                        self.phase = MistralStreamPhase::Idle;
                        break;
                    }
                    let ws_len = self
                        .json
                        .buf
                        .len()
                        .saturating_sub(self.json.buf.trim_start().len());
                    if ws_len > 0 {
                        self.json.buf.drain(..ws_len);
                    }
                    if self.json.buf.is_empty() {
                        if finishing {
                            self.phase = MistralStreamPhase::Idle;
                        }
                        break;
                    }
                    if self.json.buf.starts_with(END_TOK) {
                        self.json.buf.drain(..END_TOK.len());
                        self.phase = MistralStreamPhase::Idle;
                        continue;
                    }
                    if self.json.buf.starts_with(MARKER) {
                        self.json.buf.drain(..MARKER.len());
                        continue;
                    }
                    if self.json.buf.starts_with('[') {
                        if let Some(arr_end) = find_balanced_json_array_end(&self.json.buf) {
                            let arr_str = self.json.buf[..arr_end].to_string();
                            self.json.buf.drain(..arr_end);
                            self.json.emit_complete_block(&arr_str, events);
                            if self.json.stopped {
                                self.json.buf.clear();
                                self.phase = MistralStreamPhase::Idle;
                                break;
                            }
                            continue;
                        }
                        if finishing {
                            let rem = std::mem::take(&mut self.json.buf);
                            self.json.emit_complete_block(&rem, events);
                            self.phase = MistralStreamPhase::Idle;
                        }
                        break;
                    }
                    if self.json.buf.starts_with('{') {
                        self.json.current_args_head.clear();
                        self.json.state = JsonStreamState::InToolHeader {
                            index: self.json.calls_emitted,
                            id: new_call_id(),
                        };
                        self.phase = MistralStreamPhase::InJsonObject;
                        continue;
                    }
                    if !finishing
                        && (END_TOK.starts_with(self.json.buf.as_str())
                            || MARKER.starts_with(self.json.buf.as_str()))
                    {
                        break;
                    }
                    if let Some(brace_pos) = self.json.buf.find('{') {
                        let tag_before = [END_TOK, MARKER]
                            .iter()
                            .filter_map(|t| self.json.buf[..brace_pos].find(t).map(|p| (p, *t)))
                            .min_by_key(|(p, _)| *p);
                        if let Some((tpos, _)) = tag_before {
                            if tpos > 0 {
                                events.push(ToolStreamEvent::ContentDelta(
                                    self.json.buf[..tpos].to_string(),
                                ));
                            }
                            self.json.buf.drain(..tpos);
                            continue;
                        }
                        let fn_name = self.json.buf[..brace_pos].trim().to_string();
                        if fn_name.contains('\n') || fn_name.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(
                                self.json.buf[..brace_pos].to_string(),
                            ));
                            self.json.buf.drain(..brace_pos);
                            self.phase = MistralStreamPhase::Idle;
                            continue;
                        }
                        let index = self.json.calls_emitted;
                        self.json.current_args_head.clear();
                        events.push(ToolStreamEvent::ToolCallStart {
                            index,
                            id: new_call_id(),
                            name: fn_name,
                        });
                        self.json.buf.drain(..brace_pos);
                        self.phase = MistralStreamPhase::StreamingNamedArgs {
                            index,
                            brace_depth: 0,
                            in_string: false,
                            escaped: false,
                            emitted_any: false,
                        };
                        continue;
                    }
                    if finishing {
                        events.push(ToolStreamEvent::ContentDelta(std::mem::take(
                            &mut self.json.buf,
                        )));
                        self.phase = MistralStreamPhase::Idle;
                    }
                    break;
                }
                MistralStreamPhase::InJsonObject => {
                    self.json.process_inner(events, finishing, true);
                    if self.json.state == JsonStreamState::Idle {
                        self.phase = if self.json.stopped {
                            self.json.buf.clear();
                            MistralStreamPhase::Idle
                        } else {
                            MistralStreamPhase::AfterMarker
                        };
                        continue;
                    }
                    break;
                }
                MistralStreamPhase::StreamingNamedArgs {
                    index,
                    mut brace_depth,
                    mut in_string,
                    mut escaped,
                    mut emitted_any,
                } => {
                    let mut split_at = None;
                    for (pos, ch) in self.json.buf.char_indices() {
                        if in_string {
                            if escaped {
                                escaped = false;
                            } else if ch == '\\' {
                                escaped = true;
                            } else if ch == '"' {
                                in_string = false;
                            }
                            continue;
                        }
                        match ch {
                            '"' => in_string = true,
                            '{' => brace_depth += 1,
                            '}' => {
                                brace_depth = brace_depth.saturating_sub(1);
                                if brace_depth == 0 {
                                    split_at = Some(pos + ch.len_utf8());
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }

                    if let Some(end_pos) = split_at {
                        let delta = self.json.buf[..end_pos].to_string();
                        self.json.buf.drain(..end_pos);
                        if !delta.is_empty() {
                            push_args_head(&mut self.json.current_args_head, &delta);
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: delta,
                            });
                        }
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.json
                            .record_completed_call(is_empty_args(&self.json.current_args_head));
                        self.phase = if self.json.stopped {
                            self.json.buf.clear();
                            MistralStreamPhase::Idle
                        } else {
                            MistralStreamPhase::AfterMarker
                        };
                        continue;
                    } else {
                        if !self.json.buf.is_empty() {
                            let delta = std::mem::take(&mut self.json.buf);
                            push_args_head(&mut self.json.current_args_head, &delta);
                            emitted_any = true;
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: delta,
                            });
                        }
                        if finishing {
                            if !emitted_any {
                                push_args_head(&mut self.json.current_args_head, "{}");
                                events.push(ToolStreamEvent::ToolCallArgsDelta {
                                    index,
                                    arguments_delta: "{}".to_string(),
                                });
                            }
                            events.push(ToolStreamEvent::ToolCallEnd { index });
                            self.json
                                .record_completed_call(is_empty_args(&self.json.current_args_head));
                            self.phase = MistralStreamPhase::Idle;
                        } else {
                            self.phase = MistralStreamPhase::StreamingNamedArgs {
                                index,
                                brace_depth,
                                in_string,
                                escaped,
                                emitted_any,
                            };
                        }
                        break;
                    }
                }
            }
        }
    }
}

impl StreamingToolCallExtractor for StreamingMistralExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.json.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.json.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.json.hit_guard
    }
}

/// 8. OpenAI JSON (`{"name":..., "arguments":...}`, `{"tool_calls":[...]}`, or fenced ```json)
#[derive(Clone)]
pub struct OpenAiJsonToolParser;

impl ToolCallParser for OpenAiJsonToolParser {
    fn name(&self) -> &'static str {
        "openai"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let trimmed = text.trim();
        let candidate = if let Some(start) = trimmed.find("```json") {
            let after = &trimmed[start + "```json".len()..];
            after
                .find("```")
                .map(|e| after[..e].trim())
                .unwrap_or(after.trim())
        } else {
            trimmed
        };

        let mut calls = Vec::new();
        if let Ok(val) = serde_json::from_str::<Value>(candidate) {
            if let Some(arr) = val.get("tool_calls").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(c) = extract_call_from_json_value(item, None) {
                        calls.push(c);
                    }
                }
            } else if let Value::Array(arr) = val {
                for item in arr {
                    if let Some(c) = extract_call_from_json_value(&item, None) {
                        calls.push(c);
                    }
                }
            } else if let Some(c) = extract_call_from_json_value(&val, None) {
                calls.push(c);
            }
        }

        if calls.is_empty() {
            return ToolParseResult {
                content: trimmed.to_string(),
                tool_calls: Vec::new(),
                hit_loop_guard: false,
            };
        }
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: String::new(),
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingBatchFallbackExtractor::new(
            self.clone(),
            opts,
            &["{", "```json"],
        ))
    }
}

/// 9. SparkPlug XML action tags (`<bash>`, `<edit path="...">`, `<read>`, `<write path="...">`, `<done/>`)
#[derive(Clone)]
pub struct XmlSparkPlugToolParser;

impl ToolCallParser for XmlSparkPlugToolParser {
    fn name(&self) -> &'static str {
        "xml"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let mut calls = Vec::new();
        let mut remaining = String::new();
        let mut cur = 0usize;

        while cur < text.len() {
            let rest = &text[cur..];
            let tags: &[(&str, bool)] = &[
                ("<bash>", false),
                ("<edit", true),
                ("<read", true),
                ("<write", true),
                ("<done/>", false),
                ("<done>", false),
            ];
            let mut next_hit: Option<(usize, &str, bool)> = None;
            for &(tag, has_attrs) in tags {
                let mut search_from = 0usize;
                while let Some(rel) = rest[search_from..].find(tag) {
                    let pos = search_from + rel;
                    if has_attrs {
                        let valid_boundary = rest
                            .as_bytes()
                            .get(pos + tag.len())
                            .is_some_and(|&b| b.is_ascii_whitespace() || b == b'>' || b == b'/');
                        if !valid_boundary {
                            search_from = pos + tag.len();
                            continue;
                        }
                    }
                    if next_hit.map_or(true, |(bpos, _, _)| pos < bpos) {
                        next_hit = Some((pos, tag, has_attrs));
                    }
                    break;
                }
            }
            let Some((rel_pos, tag, _has_attrs)) = next_hit else {
                remaining.push_str(rest);
                break;
            };
            let abs_pos = cur + rel_pos;
            remaining.push_str(&text[cur..abs_pos]);

            if tag == "<done/>" {
                calls.push(ParsedToolCall {
                    id: new_call_id(),
                    name: "done".to_string(),
                    arguments: "{}".to_string(),
                });
                cur = abs_pos + "<done/>".len();
                continue;
            }
            if tag == "<done>" {
                let close = text[abs_pos..].find("</done>").map(|e| abs_pos + e + "</done>".len());
                calls.push(ParsedToolCall {
                    id: new_call_id(),
                    name: "done".to_string(),
                    arguments: "{}".to_string(),
                });
                cur = close.unwrap_or(abs_pos + "<done>".len());
                continue;
            }

            let tag_name = tag.trim_start_matches('<').trim_end_matches('>');
            let Some(gt_rel) = text[abs_pos..].find('>') else {
                remaining.push_str(&text[abs_pos..]);
                break;
            };
            let open_header = &text[abs_pos..abs_pos + gt_rel + 1];
            let content_start = abs_pos + gt_rel + 1;
            let is_self_closing = open_header
                .strip_suffix('>')
                .is_some_and(|s| s.trim_end().ends_with('/'));
            let close_tag = format!("</{}>", tag_name);
            let (inner, next_cur) = if is_self_closing {
                ("", content_start)
            } else if let Some(cend_rel) = text[content_start..].find(&close_tag) {
                (
                    text[content_start..content_start + cend_rel].trim(),
                    content_start + cend_rel + close_tag.len(),
                )
            } else {
                (text[content_start..].trim(), text.len())
            };

            let mut args = Map::new();
            if let Some(path_attr) = extract_xml_attr(open_header, "path") {
                args.insert("path".to_string(), Value::String(path_attr));
            }
            match tag_name {
                "bash" => {
                    args.insert("command".to_string(), Value::String(inner.to_string()));
                }
                "read" => {
                    if !args.contains_key("path") && !inner.is_empty() {
                        args.insert("path".to_string(), Value::String(inner.to_string()));
                    }
                }
                "edit" | "write" => {
                    args.insert("content".to_string(), Value::String(inner.to_string()));
                }
                _ => {}
            }
            calls.push(ParsedToolCall {
                id: new_call_id(),
                name: tag_name.to_string(),
                arguments: Value::Object(args).to_string(),
            });
            cur = next_cur;
        }

        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: remaining.trim().to_string(),
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingBatchFallbackExtractor::new(
            self.clone(),
            opts,
            &["<bash>", "<edit", "<read", "<write", "<done"],
        ))
    }
}

fn extract_xml_attr(header: &str, attr: &str) -> Option<String> {
    let needle = format!("{}=\"", attr);
    let pos = header.find(&needle)?;
    let rest = &header[pos + needle.len()..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// 10 & 17. DeepSeek V3 / R1 (`<｜tool▁calls▁begin｜>...<｜tool▁sep｜>NAME\n```json\n...\n```<｜tool▁call▁end｜>`)
/// and Step (`<｜tool_calls_begin｜>...<｜tool_sep｜>NAME\n<｜tool_args_begin｜>{...}<｜tool_args_end｜>...`).
#[derive(Clone)]
pub struct DeepSeekStepToolParser {
    parser_name: &'static str,
}

impl ToolCallParser for DeepSeekStepToolParser {
    fn name(&self) -> &'static str {
        self.parser_name
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let mut remaining = String::new();
        let mut cur = 0usize;
        let mut calls = Vec::new();

        while let Some((rel_b, begin_m)) =
            find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::CALLS_BEGIN)
        {
            let bpos = cur + rel_b;
            remaining.push_str(&text[cur..bpos]);
            cur = bpos + begin_m.len();

            // Walk sequentially inside this <｜tool_calls_begin｜> ... <｜tool_calls_end｜> block
            // without prematurely splitting on markers embedded inside JSON string literals.
            loop {
                let ce =
                    find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::CALLS_END);
                let cb =
                    find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::CALL_BEGIN);
                let sp = find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::SEP);

                let mut best: Option<(usize, &str, u8)> = None;
                if let Some((p, m)) = ce {
                    best = Some((p, m, 0));
                }
                if let Some((p, m)) = cb {
                    if best.map_or(true, |(bp, _, _)| p < bp) {
                        best = Some((p, m, 1));
                    }
                }
                if let Some((p, m)) = sp {
                    if best.map_or(true, |(bp, _, _)| p < bp) {
                        best = Some((p, m, 2));
                    }
                }

                let Some((pos, m, kind)) = best else {
                    cur = text.len();
                    break;
                };
                cur += pos + m.len();

                match kind {
                    0 => break, // CALLS_END
                    1 => {
                        // CALL_BEGIN -> await SEP (or CALL_END / CALLS_END)
                        let sp2 =
                            find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::SEP);
                        let cend2 = find_earliest_marker(
                            &text[cur..],
                            StreamingDeepSeekStepExtractor::CALL_END,
                        );
                        let csend2 = find_earliest_marker(
                            &text[cur..],
                            StreamingDeepSeekStepExtractor::CALLS_END,
                        );
                        let mut b2: Option<(usize, &str, u8)> = None;
                        if let Some((p, m)) = sp2 {
                            b2 = Some((p, m, 0));
                        }
                        if let Some((p, m)) = cend2 {
                            if b2.map_or(true, |(bp, _, _)| p < bp) {
                                b2 = Some((p, m, 1));
                            }
                        }
                        if let Some((p, m)) = csend2 {
                            if b2.map_or(true, |(bp, _, _)| p < bp) {
                                b2 = Some((p, m, 2));
                            }
                        }
                        let Some((p2, m2, k2)) = b2 else {
                            cur = text.len();
                            break;
                        };
                        cur += p2 + m2.len();
                        match k2 {
                            0 => {}
                            1 => continue,
                            _ => break,
                        }
                    }
                    _ => {} // SEP directly inside block
                }

                // InCallName: locate ARGS_BEGIN, '\n', CALL_END, or CALLS_END
                let ab =
                    find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::ARGS_BEGIN);
                let nl = text[cur..].find('\n').map(|p| (p, "\n"));
                let cend =
                    find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::CALL_END);
                let csend =
                    find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::CALLS_END);
                let mut b_name: Option<(usize, &str, u8)> = None;
                if let Some((p, m)) = ab {
                    b_name = Some((p, m, 0));
                }
                if let Some((p, m)) = nl {
                    if b_name.map_or(true, |(bp, _, _)| p < bp) {
                        b_name = Some((p, m, 1));
                    }
                }
                if let Some((p, m)) = cend {
                    if b_name.map_or(true, |(bp, _, _)| p < bp) {
                        b_name = Some((p, m, 2));
                    }
                }
                if let Some((p, m)) = csend {
                    if b_name.map_or(true, |(bp, _, _)| p < bp) {
                        b_name = Some((p, m, 3));
                    }
                }

                let Some((npos, nm, nkind)) = b_name else {
                    cur = text.len();
                    break;
                };
                let fn_name = text[cur..cur + npos].trim();
                cur += npos + nm.len();
                if nkind == 2 {
                    continue;
                }
                if nkind == 3 {
                    break;
                }

                // Skip optional whitespace, <｜tool_args_begin｜> / <｜tool▁args▁begin｜>, and ```json / ```
                loop {
                    let trimmed = text[cur..].trim_start();
                    cur = text.len() - trimmed.len();
                    if let Some(&am) = StreamingDeepSeekStepExtractor::ARGS_BEGIN
                        .iter()
                        .find(|&&t| text[cur..].starts_with(t))
                    {
                        cur += am.len();
                        continue;
                    }
                    if text[cur..].starts_with("```json") {
                        cur += "```json".len();
                        continue;
                    }
                    if text[cur..].starts_with("```") {
                        cur += "```".len();
                        continue;
                    }
                    break;
                }

                let args_str = if text[cur..].starts_with('{') {
                    if let Some(obj_end_rel) = find_balanced_json_object_end(&text[cur..]) {
                        let raw_json = &text[cur..cur + obj_end_rel];
                        cur += obj_end_rel;
                        if let Ok(v) = serde_json::from_str::<Value>(raw_json) {
                            v.to_string()
                        } else {
                            raw_json.to_string()
                        }
                    } else {
                        let ae = find_earliest_marker(
                            &text[cur..],
                            StreamingDeepSeekStepExtractor::ARGS_END,
                        );
                        let ce2 = find_earliest_marker(
                            &text[cur..],
                            StreamingDeepSeekStepExtractor::CALL_END,
                        );
                        let cse2 = find_earliest_marker(
                            &text[cur..],
                            StreamingDeepSeekStepExtractor::CALLS_END,
                        );
                        let end_rel = [ae, ce2, cse2]
                            .into_iter()
                            .flatten()
                            .map(|(p, _)| p)
                            .min()
                            .unwrap_or(text.len() - cur);
                        let raw = text[cur..cur + end_rel].trim();
                        let raw = raw.strip_suffix("```").unwrap_or(raw).trim();
                        cur += end_rel;
                        if let Ok(v) = serde_json::from_str::<Value>(raw) {
                            v.to_string()
                        } else {
                            raw.to_string()
                        }
                    }
                } else {
                    let ae = find_earliest_marker(
                        &text[cur..],
                        StreamingDeepSeekStepExtractor::ARGS_END,
                    );
                    let ce2 = find_earliest_marker(
                        &text[cur..],
                        StreamingDeepSeekStepExtractor::CALL_END,
                    );
                    let cse2 = find_earliest_marker(
                        &text[cur..],
                        StreamingDeepSeekStepExtractor::CALLS_END,
                    );
                    let end_rel = [ae, ce2, cse2]
                        .into_iter()
                        .flatten()
                        .map(|(p, _)| p)
                        .min()
                        .unwrap_or(text.len() - cur);
                    let raw = text[cur..cur + end_rel].trim();
                    let raw = raw.strip_suffix("```").unwrap_or(raw).trim();
                    cur += end_rel;
                    if raw.is_empty() {
                        "{}".to_string()
                    } else if let Ok(v) = serde_json::from_str::<Value>(raw) {
                        v.to_string()
                    } else {
                        raw.to_string()
                    }
                };

                if !fn_name.is_empty() {
                    calls.push(ParsedToolCall {
                        id: new_call_id(),
                        name: fn_name.to_string(),
                        arguments: args_str,
                    });
                }

                // AwaitCallEnd: skip optional ``` and <｜tool_args_end｜>, then consume CALL_END or CALLS_END
                let ce_after =
                    find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::CALL_END);
                let cse_after =
                    find_earliest_marker(&text[cur..], StreamingDeepSeekStepExtractor::CALLS_END);
                match (ce_after, cse_after) {
                    (Some((p, m)), Some((cp, _))) if p < cp => {
                        cur += p + m.len();
                        continue;
                    }
                    (Some((p, m)), None) => {
                        cur += p + m.len();
                        continue;
                    }
                    (_, Some((cp, cm))) => {
                        cur += cp + cm.len();
                        break;
                    }
                    (None, None) => {
                        cur = text.len();
                        break;
                    }
                }
            }
        }
        if cur < text.len() {
            remaining.push_str(&text[cur..]);
        }

        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: remaining.trim().to_string(),
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingDeepSeekStepExtractor::new(opts))
    }
}

fn find_earliest_marker<'a>(s: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &m in markers {
        if let Some(pos) = s.find(m) {
            if best.map_or(true, |(bpos, _)| pos < bpos) {
                best = Some((pos, m));
            }
        }
    }
    best
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeepSeekStreamPhase {
    Idle,
    InCallsBlock,
    AwaitSep,
    InCallName,
    AwaitJsonStart {
        index: usize,
    },
    StreamingJsonArgs {
        index: usize,
        brace_depth: usize,
        in_string: bool,
        escaped: bool,
        emitted_any: bool,
    },
    AwaitCallEnd,
}

struct StreamingDeepSeekStepExtractor {
    opts: ToolParseOptions,
    phase: DeepSeekStreamPhase,
    buf: String,
    calls_emitted: usize,
    empty_calls: usize,
    current_args_head: String,
    stopped: bool,
    hit_guard: bool,
}

impl StreamingDeepSeekStepExtractor {
    const CALLS_BEGIN: &'static [&'static str] =
        &["<｜tool▁calls▁begin｜>", "<｜tool_calls_begin｜>"];
    const CALLS_END: &'static [&'static str] = &["<｜tool▁calls▁end｜>", "<｜tool_calls_end｜>"];
    const CALL_BEGIN: &'static [&'static str] =
        &["<｜tool▁call▁begin｜>", "<｜tool_call_begin｜>"];
    const CALL_END: &'static [&'static str] = &["<｜tool▁call▁end｜>", "<｜tool_call_end｜>"];
    const SEP: &'static [&'static str] = &["<｜tool▁sep｜>", "<｜tool_sep｜>"];
    const ARGS_BEGIN: &'static [&'static str] =
        &["<｜tool_args_begin｜>", "<｜tool▁args▁begin｜>"];
    const ARGS_END: &'static [&'static str] = &["<｜tool_args_end｜>", "<｜tool▁args▁end｜>"];

    fn new(opts: ToolParseOptions) -> Self {
        Self {
            opts,
            phase: DeepSeekStreamPhase::Idle,
            buf: String::new(),
            calls_emitted: 0,
            empty_calls: 0,
            current_args_head: String::new(),
            stopped: false,
            hit_guard: false,
        }
    }

    fn record_completed_call(&mut self, is_empty: bool) {
        self.calls_emitted += 1;
        if is_empty {
            self.empty_calls += 1;
        }
        if !self.opts.parallel_tool_calls {
            self.stopped = true;
        }
        if self
            .opts
            .loop_guard
            .max_tool_calls
            .is_some_and(|m| self.calls_emitted >= m)
            || self
                .opts
                .loop_guard
                .max_empty_calls
                .is_some_and(|m| self.empty_calls >= m)
        {
            self.hit_guard = true;
            self.stopped = true;
        }
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        loop {
            match self.phase {
                DeepSeekStreamPhase::Idle => {
                    if self.stopped {
                        self.buf.clear();
                        break;
                    }
                    if let Some((pos, m)) = find_earliest_marker(&self.buf, Self::CALLS_BEGIN) {
                        if pos > 0 {
                            events.push(ToolStreamEvent::ContentDelta(self.buf[..pos].to_string()));
                        }
                        self.buf.drain(..pos + m.len());
                        self.phase = DeepSeekStreamPhase::InCallsBlock;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(&mut self.buf)));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, Self::CALLS_BEGIN);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                DeepSeekStreamPhase::InCallsBlock => {
                    if self.stopped {
                        self.buf.clear();
                        self.phase = DeepSeekStreamPhase::Idle;
                        break;
                    }
                    let ce = find_earliest_marker(&self.buf, Self::CALLS_END);
                    let cb = find_earliest_marker(&self.buf, Self::CALL_BEGIN);
                    let sp = find_earliest_marker(&self.buf, Self::SEP);

                    let mut best: Option<(usize, &str, u8)> = None;
                    if let Some((p, m)) = ce {
                        best = Some((p, m, 0));
                    }
                    if let Some((p, m)) = cb {
                        if best.map_or(true, |(bp, _, _)| p < bp) {
                            best = Some((p, m, 1));
                        }
                    }
                    if let Some((p, m)) = sp {
                        if best.map_or(true, |(bp, _, _)| p < bp) {
                            best = Some((p, m, 2));
                        }
                    }

                    if let Some((pos, m, kind)) = best {
                        self.buf.drain(..pos + m.len());
                        self.phase = match kind {
                            0 => DeepSeekStreamPhase::Idle,
                            1 => DeepSeekStreamPhase::AwaitSep,
                            _ => DeepSeekStreamPhase::InCallName,
                        };
                        continue;
                    }
                    if finishing {
                        self.buf.clear();
                        self.phase = DeepSeekStreamPhase::Idle;
                    }
                    break;
                }
                DeepSeekStreamPhase::AwaitSep => {
                    let sp = find_earliest_marker(&self.buf, Self::SEP);
                    let ce = find_earliest_marker(&self.buf, Self::CALL_END);
                    let cse = find_earliest_marker(&self.buf, Self::CALLS_END);
                    let mut best: Option<(usize, &str, u8)> = None;
                    if let Some((p, m)) = sp {
                        best = Some((p, m, 0));
                    }
                    if let Some((p, m)) = ce {
                        if best.map_or(true, |(bp, _, _)| p < bp) {
                            best = Some((p, m, 1));
                        }
                    }
                    if let Some((p, m)) = cse {
                        if best.map_or(true, |(bp, _, _)| p < bp) {
                            best = Some((p, m, 2));
                        }
                    }
                    if let Some((pos, m, kind)) = best {
                        self.buf.drain(..pos + m.len());
                        self.phase = match kind {
                            0 => DeepSeekStreamPhase::InCallName,
                            1 => DeepSeekStreamPhase::InCallsBlock,
                            _ => DeepSeekStreamPhase::Idle,
                        };
                        continue;
                    }
                    if finishing {
                        self.buf.clear();
                        self.phase = DeepSeekStreamPhase::Idle;
                    }
                    break;
                }
                DeepSeekStreamPhase::InCallName => {
                    let ab = find_earliest_marker(&self.buf, Self::ARGS_BEGIN);
                    let nl = self.buf.find('\n').map(|p| (p, "\n"));
                    let ce = find_earliest_marker(&self.buf, Self::CALL_END);
                    let cse = find_earliest_marker(&self.buf, Self::CALLS_END);

                    let mut best: Option<(usize, &str, u8)> = None;
                    if let Some((p, m)) = ab {
                        best = Some((p, m, 0));
                    }
                    if let Some((p, m)) = nl {
                        if best.map_or(true, |(bp, _, _)| p < bp) {
                            best = Some((p, m, 1));
                        }
                    }
                    if let Some((p, m)) = ce {
                        if best.map_or(true, |(bp, _, _)| p < bp) {
                            best = Some((p, m, 2));
                        }
                    }
                    if let Some((p, m)) = cse {
                        if best.map_or(true, |(bp, _, _)| p < bp) {
                            best = Some((p, m, 3));
                        }
                    }

                    if let Some((pos, m, kind)) = best {
                        let fn_name = self.buf[..pos].trim().to_string();
                        self.buf.drain(..pos + m.len());
                        match kind {
                            0 | 1 => {
                                if !fn_name.is_empty() {
                                    let index = self.calls_emitted;
                                    self.current_args_head.clear();
                                    events.push(ToolStreamEvent::ToolCallStart {
                                        index,
                                        id: new_call_id(),
                                        name: fn_name,
                                    });
                                    self.phase = DeepSeekStreamPhase::AwaitJsonStart { index };
                                } else {
                                    self.phase = DeepSeekStreamPhase::AwaitCallEnd;
                                }
                            }
                            2 => self.phase = DeepSeekStreamPhase::InCallsBlock,
                            _ => self.phase = DeepSeekStreamPhase::Idle,
                        }
                        continue;
                    }
                    if finishing {
                        self.buf.clear();
                        self.phase = DeepSeekStreamPhase::Idle;
                    }
                    break;
                }
                DeepSeekStreamPhase::AwaitJsonStart { index } => {
                    let ws_len = self.buf.len().saturating_sub(self.buf.trim_start().len());
                    if ws_len > 0 {
                        self.buf.drain(..ws_len);
                    }
                    if let Some(&m) = Self::ARGS_BEGIN
                        .iter()
                        .find(|&&t| self.buf.starts_with(t))
                    {
                        self.buf.drain(..m.len());
                        continue;
                    }
                    if self.buf.starts_with("```json") {
                        self.buf.drain(.."```json".len());
                        continue;
                    }
                    if self.buf.starts_with("```")
                        && !(!finishing && "```json".starts_with(self.buf.as_str()))
                    {
                        self.buf.drain(.."```".len());
                        continue;
                    }
                    if !finishing
                        && !self.buf.is_empty()
                        && (Self::ARGS_BEGIN
                            .iter()
                            .any(|t| t.starts_with(self.buf.as_str()))
                            || "```json".starts_with(self.buf.as_str()))
                    {
                        break;
                    }
                    if self.buf.starts_with('{') {
                        self.phase = DeepSeekStreamPhase::StreamingJsonArgs {
                            index,
                            brace_depth: 0,
                            in_string: false,
                            escaped: false,
                            emitted_any: false,
                        };
                        continue;
                    }
                    if find_earliest_marker(&self.buf, Self::ARGS_END).is_some()
                        || find_earliest_marker(&self.buf, Self::CALL_END).is_some()
                        || find_earliest_marker(&self.buf, Self::CALLS_END).is_some()
                        || finishing
                    {
                        push_args_head(&mut self.current_args_head, "{}");
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: "{}".to_string(),
                        });
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.record_completed_call(true);
                        if self.stopped {
                            self.buf.clear();
                            self.phase = DeepSeekStreamPhase::Idle;
                            break;
                        }
                        self.phase = DeepSeekStreamPhase::AwaitCallEnd;
                        continue;
                    }
                    break;
                }
                DeepSeekStreamPhase::StreamingJsonArgs {
                    index,
                    mut brace_depth,
                    mut in_string,
                    mut escaped,
                    mut emitted_any,
                } => {
                    let mut split_at = None;
                    for (pos, ch) in self.buf.char_indices() {
                        if in_string {
                            if escaped {
                                escaped = false;
                            } else if ch == '\\' {
                                escaped = true;
                            } else if ch == '"' {
                                in_string = false;
                            }
                            continue;
                        }
                        match ch {
                            '"' => in_string = true,
                            '{' => brace_depth += 1,
                            '}' => {
                                brace_depth = brace_depth.saturating_sub(1);
                                if brace_depth == 0 {
                                    split_at = Some(pos + ch.len_utf8());
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }

                    if let Some(end_pos) = split_at {
                        let delta = self.buf[..end_pos].to_string();
                        self.buf.drain(..end_pos);
                        if !delta.is_empty() {
                            push_args_head(&mut self.current_args_head, &delta);
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: delta,
                            });
                        }
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.record_completed_call(is_empty_args(&self.current_args_head));
                        if self.stopped {
                            self.buf.clear();
                            self.phase = DeepSeekStreamPhase::Idle;
                            break;
                        }
                        self.phase = DeepSeekStreamPhase::AwaitCallEnd;
                        continue;
                    } else {
                        if !self.buf.is_empty() {
                            let delta = std::mem::take(&mut self.buf);
                            push_args_head(&mut self.current_args_head, &delta);
                            emitted_any = true;
                            events.push(ToolStreamEvent::ToolCallArgsDelta {
                                index,
                                arguments_delta: delta,
                            });
                        }
                        if finishing {
                            if !emitted_any {
                                push_args_head(&mut self.current_args_head, "{}");
                                events.push(ToolStreamEvent::ToolCallArgsDelta {
                                    index,
                                    arguments_delta: "{}".to_string(),
                                });
                            }
                            events.push(ToolStreamEvent::ToolCallEnd { index });
                            self.record_completed_call(is_empty_args(&self.current_args_head));
                            self.phase = DeepSeekStreamPhase::Idle;
                        } else {
                            self.phase = DeepSeekStreamPhase::StreamingJsonArgs {
                                index,
                                brace_depth,
                                in_string,
                                escaped,
                                emitted_any,
                            };
                        }
                        break;
                    }
                }
                DeepSeekStreamPhase::AwaitCallEnd => {
                    if self.stopped {
                        self.buf.clear();
                        self.phase = DeepSeekStreamPhase::Idle;
                        break;
                    }
                    let ce = find_earliest_marker(&self.buf, Self::CALL_END);
                    let cse = find_earliest_marker(&self.buf, Self::CALLS_END);
                    if let Some((pos, m)) = ce {
                        if cse.map_or(true, |(cp, _)| pos < cp) {
                            self.buf.drain(..pos + m.len());
                            self.phase = DeepSeekStreamPhase::InCallsBlock;
                            continue;
                        }
                    }
                    if let Some((pos, m)) = cse {
                        self.buf.drain(..pos + m.len());
                        self.phase = DeepSeekStreamPhase::Idle;
                        continue;
                    }
                    if finishing {
                        self.buf.clear();
                        self.phase = DeepSeekStreamPhase::Idle;
                    }
                    break;
                }
            }
        }
    }
}

impl StreamingToolCallExtractor for StreamingDeepSeekStepExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.stopped {
            self.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.stopped {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.hit_guard
    }
}

/// 11. Granite (`<|tool_call|>[{...}]` or `<function_call>{...}`)
#[derive(Clone)]
pub struct GraniteToolParser;

impl ToolCallParser for GraniteToolParser {
    fn name(&self) -> &'static str {
        "granite"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let (rem1, mut calls) =
            extract_tagged_json_calls(text, "<|tool_call|>", &["<|end_of_text|>", "\n\n"], true);
        let (rem2, mut extra) =
            extract_tagged_json_calls(&rem1, "<function_call>", &["</function_call>", "\n\n"], true);
        calls.append(&mut extra);
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: rem2,
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingGraniteExtractor::new(opts))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GraniteStreamPhase {
    Idle,
    InTaggedCall,
}

struct StreamingGraniteExtractor {
    phase: GraniteStreamPhase,
    json: StreamingJsonTagExtractor,
}

impl StreamingGraniteExtractor {
    fn new(opts: ToolParseOptions) -> Self {
        Self {
            phase: GraniteStreamPhase::Idle,
            json: StreamingJsonTagExtractor::new_simple(
                "<|tool_call|>",
                vec!["<|end_of_text|>"],
                true,
                opts,
            ),
        }
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        const TAG_PIPE: &str = "<|tool_call|>";
        const TAG_FUNC: &str = "<function_call>";

        loop {
            match self.phase {
                GraniteStreamPhase::Idle => {
                    if self.json.stopped {
                        self.json.buf.clear();
                        break;
                    }
                    let candidates = [TAG_PIPE, TAG_FUNC];
                    let mut earliest: Option<(usize, &str)> = None;
                    for tag in candidates {
                        if let Some(pos) = self.json.buf.find(tag) {
                            if earliest.map_or(true, |(b, _)| pos < b) {
                                earliest = Some((pos, tag));
                            }
                        }
                    }
                    if let Some((pos, tag)) = earliest {
                        if pos > 0 {
                            events.push(ToolStreamEvent::ContentDelta(
                                self.json.buf[..pos].to_string(),
                            ));
                        }
                        self.json.buf.drain(..pos + tag.len());
                        self.json.spec.close_tags = if tag == TAG_PIPE {
                            vec![("<|end_of_text|>", true)]
                        } else {
                            vec![("</function_call>", true)]
                        };
                        self.json.current_args_head.clear();
                        self.json.state = JsonStreamState::InToolHeader {
                            index: self.json.calls_emitted,
                            id: new_call_id(),
                        };
                        self.phase = GraniteStreamPhase::InTaggedCall;
                        continue;
                    }
                    if finishing {
                        if !self.json.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(
                                &mut self.json.buf,
                            )));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.json.buf, &candidates);
                    let emit_len = self.json.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.json.buf[..emit_len].to_string();
                        self.json.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                GraniteStreamPhase::InTaggedCall => {
                    self.json.process_inner(events, finishing, true);
                    if self.json.state == JsonStreamState::Idle || self.json.stopped {
                        self.phase = GraniteStreamPhase::Idle;
                        continue;
                    }
                    break;
                }
            }
        }
    }
}

impl StreamingToolCallExtractor for StreamingGraniteExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.json.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.json.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.json.hit_guard
    }
}

/// 12. InternLM2 (`<|action_start|><|plugin|>{...}<|action_end|>`)
#[derive(Clone)]
pub struct InternLm2ToolParser;

impl ToolCallParser for InternLm2ToolParser {
    fn name(&self) -> &'static str {
        "internlm2"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let (rem, calls) = extract_tagged_json_calls(
            text,
            "<|action_start|><|plugin|>",
            &["<|action_end|>"],
            false,
        );
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: rem,
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingJsonTagExtractor::new_simple(
            "<|action_start|><|plugin|>",
            vec!["<|action_end|>"],
            false,
            opts,
        ))
    }
}

/// 13. GLM-4 / GLM-4.5 (`<tool_call>NAME\n<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`)
#[derive(Clone)]
pub struct Glm4ToolParser;

impl ToolCallParser for Glm4ToolParser {
    fn name(&self) -> &'static str {
        "glm4"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let mut calls = Vec::new();
        let mut remaining = String::new();
        let mut cur = 0usize;

        while let Some(rel) = text[cur..].find("<tool_call>") {
            let start = cur + rel;
            remaining.push_str(&text[cur..start]);
            let inner_start = start + "<tool_call>".len();
            let rest = &text[inner_start..];
            let close_pos_opt = rest.find("</tool_call>");

            if !rest.trim_start().starts_with('{') {
                if let Some(kpos) = rest.find("<arg_key>") {
                    if close_pos_opt.map_or(true, |cp| kpos < cp) {
                        let fn_name = rest[..kpos].trim();
                        let mut args = Map::new();
                        let mut pcur = kpos;
                        loop {
                            let close_bound = rest[pcur..].find("</tool_call>");
                            if let Some(rel_k) = rest[pcur..].find("<arg_key>") {
                                if close_bound.map_or(true, |c| rel_k < c) {
                                    let ks = pcur + rel_k + "<arg_key>".len();
                                    let Some(ke_rel) = rest[ks..].find("</arg_key>") else {
                                        pcur = rest.len();
                                        break;
                                    };
                                    let key = rest[ks..ks + ke_rel].trim();
                                    let after_k = ks + ke_rel + "</arg_key>".len();
                                    let Some(vs_rel) = rest[after_k..].find("<arg_value>") else {
                                        pcur = rest.len();
                                        break;
                                    };
                                    let vs = after_k + vs_rel + "<arg_value>".len();
                                    if close_bound.is_some_and(|c| vs >= pcur + c) {
                                        pcur += close_bound.unwrap() + "</tool_call>".len();
                                        break;
                                    }
                                    let ve = rest[vs..]
                                        .find("</arg_value>")
                                        .map(|e| vs + e)
                                        .unwrap_or(rest.len());
                                    let val_raw = &rest[vs..ve];
                                    let val_json = coerce_xml_param_value(val_raw, true);
                                    args.insert(key.to_string(), val_json);
                                    pcur = if ve < rest.len() {
                                        ve + "</arg_value>".len()
                                    } else {
                                        rest.len()
                                    };
                                    continue;
                                }
                            }
                            if let Some(cpos) = close_bound {
                                pcur += cpos + "</tool_call>".len();
                            } else {
                                pcur = rest.len();
                            }
                            break;
                        }
                        let next_cur = inner_start + pcur;
                        if !fn_name.is_empty() {
                            calls.push(ParsedToolCall {
                                id: new_call_id(),
                                name: fn_name.to_string(),
                                arguments: Value::Object(args).to_string(),
                            });
                        } else {
                            remaining.push_str(&text[start..next_cur]);
                        }
                        cur = next_cur;
                        continue;
                    }
                }
            }

            let trimmed_after = rest.trim_start();
            let ws_len = rest.len() - trimmed_after.len();
            let trimmed_start = inner_start + ws_len;
            let json_end_opt = if trimmed_after.starts_with('{') {
                find_balanced_json_object_end(trimmed_after).map(|e| trimmed_start + e)
            } else {
                None
            };
            let (inner, next_cur) = if let Some(json_end) = json_end_opt {
                let after_json = &text[json_end..];
                let next_cur = if let Some(rel_close) = after_json.find("</tool_call>") {
                    if after_json[..rel_close].trim().is_empty() {
                        json_end + rel_close + "</tool_call>".len()
                    } else {
                        json_end
                    }
                } else {
                    json_end
                };
                (text[trimmed_start..json_end].trim(), next_cur)
            } else if let Some(rel_end) = close_pos_opt {
                (
                    rest[..rel_end].trim(),
                    inner_start + rel_end + "</tool_call>".len(),
                )
            } else {
                (rest.trim(), text.len())
            };

            if let Ok(val) = serde_json::from_str::<Value>(inner) {
                if let Some(c) = extract_call_from_json_value(&val, None) {
                    calls.push(c);
                } else {
                    remaining.push_str(&text[start..next_cur]);
                }
            } else if !inner.is_empty() && !inner.contains('<') {
                calls.push(ParsedToolCall {
                    id: new_call_id(),
                    name: inner.to_string(),
                    arguments: "{}".to_string(),
                });
            } else {
                remaining.push_str(&text[start..next_cur]);
            }
            cur = next_cur;
        }
        if cur < text.len() {
            remaining.push_str(&text[cur..]);
        }
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: remaining.trim().to_string(),
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingXmlParamExtractor::new(
            XmlParamMode::GlmArgKeyValue,
            opts,
        ))
    }
}

/// 16. MiniMax (`<tool_calls>{...}</tool_calls>` or `<invoke name="NAME"><parameter name="K">V</parameter></invoke>`)
#[derive(Clone)]
pub struct MiniMaxToolParser;

impl ToolCallParser for MiniMaxToolParser {
    fn name(&self) -> &'static str {
        "minimax"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        if text.contains("<invoke ") {
            let mut calls = Vec::new();
            let mut remaining = String::new();
            let mut cur = 0usize;
            while let Some(rel) = text[cur..].find("<invoke ") {
                let start = cur + rel;
                remaining.push_str(&text[cur..start]);
                let Some(gt_rel) = text[start..].find('>') else {
                    remaining.push_str(&text[start..]);
                    cur = text.len();
                    break;
                };
                let hdr = &text[start..start + gt_rel + 1];
                let fn_name = extract_xml_attr(hdr, "name").unwrap_or_default();
                let body_start = start + gt_rel + 1;
                let rest = &text[body_start..];
                let mut args = Map::new();
                let mut pcur = 0usize;
                loop {
                    let close_bound = rest[pcur..].find("</invoke>");
                    if let Some(prel) = rest[pcur..].find("<parameter ") {
                        if close_bound.map_or(true, |c| prel < c) {
                            let ps = pcur + prel;
                            let Some(pgt) = rest[ps..].find('>') else {
                                pcur = rest.len();
                                break;
                            };
                            let key = extract_xml_attr(&rest[ps..ps + pgt + 1], "name")
                                .unwrap_or_default();
                            let vs = ps + pgt + 1;
                            let ve = rest[vs..]
                                .find("</parameter>")
                                .map(|e| vs + e)
                                .unwrap_or(rest.len());
                            args.insert(key, Value::String(rest[vs..ve].trim().to_string()));
                            pcur = if ve < rest.len() {
                                ve + "</parameter>".len()
                            } else {
                                rest.len()
                            };
                            continue;
                        }
                    }
                    if let Some(cpos) = close_bound {
                        pcur += cpos + "</invoke>".len();
                    } else {
                        pcur = rest.len();
                    }
                    break;
                }
                let next_cur = body_start + pcur;
                if !fn_name.is_empty() {
                    calls.push(ParsedToolCall {
                        id: new_call_id(),
                        name: fn_name,
                        arguments: Value::Object(args).to_string(),
                    });
                } else {
                    remaining.push_str(&text[start..next_cur]);
                }
                cur = next_cur;
            }
            if cur < text.len() {
                remaining.push_str(&text[cur..]);
            }
            let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
            return ToolParseResult {
                content: remaining.trim().to_string(),
                tool_calls: calls,
                hit_loop_guard,
            };
        }

        let (rem, calls) =
            extract_tagged_json_calls(text, "<tool_calls>", &["</tool_calls>"], true);
        let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
        ToolParseResult {
            content: rem,
            tool_calls: calls,
            hit_loop_guard,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingMiniMaxExtractor::new(opts))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MiniMaxStreamPhase {
    Idle,
    InJsonToolCalls,
    InInvokeHeader {
        index: usize,
        id: String,
    },
    InInvokeParams {
        index: usize,
        need_comma: bool,
    },
    InInvokeParamValue {
        index: usize,
        key: String,
        need_comma: bool,
    },
}

struct StreamingMiniMaxExtractor {
    phase: MiniMaxStreamPhase,
    json: StreamingJsonTagExtractor,
    params_in_current: usize,
}

impl StreamingMiniMaxExtractor {
    fn new(opts: ToolParseOptions) -> Self {
        Self {
            phase: MiniMaxStreamPhase::Idle,
            json: StreamingJsonTagExtractor::new_simple(
                "<tool_calls>",
                vec!["</tool_calls>"],
                true,
                opts,
            ),
            params_in_current: 0,
        }
    }

    fn process(&mut self, events: &mut Vec<ToolStreamEvent>, finishing: bool) {
        const TAG_JSON: &str = "<tool_calls>";
        const TAG_INVOKE: &str = "<invoke ";

        loop {
            match self.phase.clone() {
                MiniMaxStreamPhase::Idle => {
                    if self.json.stopped {
                        self.json.buf.clear();
                        break;
                    }
                    let candidates = [TAG_JSON, TAG_INVOKE];
                    let mut earliest: Option<(usize, &str)> = None;
                    for tag in candidates {
                        if let Some(pos) = self.json.buf.find(tag) {
                            if earliest.map_or(true, |(b, _)| pos < b) {
                                earliest = Some((pos, tag));
                            }
                        }
                    }
                    if let Some((pos, tag)) = earliest {
                        if pos > 0 {
                            events.push(ToolStreamEvent::ContentDelta(
                                self.json.buf[..pos].to_string(),
                            ));
                        }
                        self.json.buf.drain(..pos + tag.len());
                        if tag == TAG_JSON {
                            self.json.current_args_head.clear();
                            self.json.state = JsonStreamState::InToolHeader {
                                index: self.json.calls_emitted,
                                id: new_call_id(),
                            };
                            self.phase = MiniMaxStreamPhase::InJsonToolCalls;
                        } else {
                            self.params_in_current = 0;
                            self.phase = MiniMaxStreamPhase::InInvokeHeader {
                                index: self.json.calls_emitted,
                                id: new_call_id(),
                            };
                        }
                        continue;
                    }
                    if finishing {
                        if !self.json.buf.is_empty() {
                            events.push(ToolStreamEvent::ContentDelta(std::mem::take(
                                &mut self.json.buf,
                            )));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.json.buf, &candidates);
                    let emit_len = self.json.buf.len() - hold;
                    if emit_len > 0 {
                        let emit = self.json.buf[..emit_len].to_string();
                        self.json.buf.drain(..emit_len);
                        events.push(ToolStreamEvent::ContentDelta(emit));
                    }
                    break;
                }
                MiniMaxStreamPhase::InJsonToolCalls => {
                    self.json.process_inner(events, finishing, true);
                    if self.json.state == JsonStreamState::Idle || self.json.stopped {
                        self.phase = MiniMaxStreamPhase::Idle;
                        continue;
                    }
                    break;
                }
                MiniMaxStreamPhase::InInvokeHeader { index, id } => {
                    if let Some(gt) = self.json.buf.find('>') {
                        let fn_name = extract_xml_attr(&self.json.buf[..gt + 1], "name")
                            .unwrap_or_default();
                        if fn_name.is_empty() {
                            let mut raw = String::from(TAG_INVOKE);
                            raw.push_str(&self.json.buf[..gt + 1]);
                            self.json.buf.drain(..gt + 1);
                            if let Some(cend) = self.json.buf.find("</invoke>") {
                                raw.push_str(&self.json.buf[..cend + "</invoke>".len()]);
                                self.json.buf.drain(..cend + "</invoke>".len());
                            }
                            events.push(ToolStreamEvent::ContentDelta(raw));
                            self.phase = MiniMaxStreamPhase::Idle;
                            continue;
                        }
                        self.json.buf.drain(..gt + 1);
                        events.push(ToolStreamEvent::ToolCallStart {
                            index,
                            id,
                            name: fn_name,
                        });
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: "{".to_string(),
                        });
                        self.phase = MiniMaxStreamPhase::InInvokeParams {
                            index,
                            need_comma: false,
                        };
                        continue;
                    }
                    if finishing {
                        let mut raw = String::from(TAG_INVOKE);
                        raw.push_str(&std::mem::take(&mut self.json.buf));
                        events.push(ToolStreamEvent::ContentDelta(raw));
                        self.phase = MiniMaxStreamPhase::Idle;
                    }
                    break;
                }
                MiniMaxStreamPhase::InInvokeParams { index, need_comma } => {
                    let close_bound = self.json.buf.find("</invoke>");
                    if let Some(ppos) = self.json.buf.find("<parameter ") {
                        if close_bound.map_or(true, |c| ppos < c) {
                            let after = &self.json.buf[ppos..];
                            if let Some(gt) = after.find('>') {
                                let key = extract_xml_attr(&after[..gt + 1], "name")
                                    .unwrap_or_default();
                                self.json.buf.drain(..ppos + gt + 1);
                                self.phase = MiniMaxStreamPhase::InInvokeParamValue {
                                    index,
                                    key,
                                    need_comma,
                                };
                                continue;
                            }
                            if !finishing {
                                break;
                            }
                        }
                    }
                    if let Some(cpos) = close_bound {
                        self.json.buf.drain(..cpos + "</invoke>".len());
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: "}".to_string(),
                        });
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.json.record_completed_call(self.params_in_current == 0);
                        self.phase = MiniMaxStreamPhase::Idle;
                        continue;
                    }
                    if finishing {
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: "}".to_string(),
                        });
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.json.record_completed_call(self.params_in_current == 0);
                        self.json.buf.clear();
                        self.phase = MiniMaxStreamPhase::Idle;
                    }
                    break;
                }
                MiniMaxStreamPhase::InInvokeParamValue {
                    index,
                    key,
                    need_comma,
                } => {
                    if let Some(epos) = self.json.buf.find("</parameter>") {
                        let val = self.json.buf[..epos].trim().to_string();
                        self.json.buf.drain(..epos + "</parameter>".len());
                        let encoded_key =
                            serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                        let encoded_val = serde_json::to_string(&Value::String(val))
                            .unwrap_or_else(|_| "\"\"".to_string());
                        let prefix = if need_comma { "," } else { "" };
                        self.params_in_current += 1;
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: format!("{}{}:{}", prefix, encoded_key, encoded_val),
                        });
                        self.phase = MiniMaxStreamPhase::InInvokeParams {
                            index,
                            need_comma: true,
                        };
                        continue;
                    }
                    if finishing {
                        let val = self.json.buf.trim().to_string();
                        self.json.buf.clear();
                        let encoded_key =
                            serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                        let encoded_val = serde_json::to_string(&Value::String(val))
                            .unwrap_or_else(|_| "\"\"".to_string());
                        let prefix = if need_comma { "," } else { "" };
                        self.params_in_current += 1;
                        events.push(ToolStreamEvent::ToolCallArgsDelta {
                            index,
                            arguments_delta: format!("{}{}:{}}}", prefix, encoded_key, encoded_val),
                        });
                        events.push(ToolStreamEvent::ToolCallEnd { index });
                        self.json.record_completed_call(false);
                        self.phase = MiniMaxStreamPhase::Idle;
                    }
                    break;
                }
            }
        }
    }
}

impl StreamingToolCallExtractor for StreamingMiniMaxExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.json.buf.push_str(chunk);
            self.process(&mut events, false);
        }
        events
    }

    fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        if !self.json.stopped {
            self.process(&mut events, true);
        }
        events
    }

    fn should_stop(&self) -> bool {
        self.json.stopped
    }

    fn hit_loop_guard(&self) -> bool {
        self.json.hit_guard
    }
}

/// 19. Pythonic tool call syntax: `[func(k="v", n=42, flag=True)]`
#[derive(Clone)]
pub struct PythonicToolParser;

impl ToolCallParser for PythonicToolParser {
    fn name(&self) -> &'static str {
        "pythonic"
    }

    fn extract_tool_calls(&self, text: &str, opts: &ToolParseOptions) -> ToolParseResult {
        let trimmed = text.trim();
        let mut search_from = 0usize;
        while let Some(rel_br) = trimmed[search_from..].find('[') {
            let open_br = search_from + rel_br;
            if let Some(end_rel) = find_balanced_brackets(&trimmed[open_br..]) {
                let list_inner = trimmed[open_br + 1..open_br + end_rel - 1].trim();
                let calls = parse_pythonic_call_list(list_inner);
                if !calls.is_empty() {
                    let mut content = String::new();
                    content.push_str(trimmed[..open_br].trim());
                    let after = trimmed[open_br + end_rel..].trim();
                    if !after.is_empty() {
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(after);
                    }
                    let (calls, hit_loop_guard) = apply_options_to_calls(calls, opts);
                    return ToolParseResult {
                        content,
                        tool_calls: calls,
                        hit_loop_guard,
                    };
                }
            }
            search_from = open_br + 1;
        }
        ToolParseResult {
            content: trimmed.to_string(),
            tool_calls: Vec::new(),
            hit_loop_guard: false,
        }
    }

    fn new_streaming(&self, opts: ToolParseOptions) -> Box<dyn StreamingToolCallExtractor> {
        Box::new(StreamingBatchFallbackExtractor::new(
            self.clone(),
            opts,
            &["["],
        ))
    }
}

fn find_balanced_brackets(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut in_str: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in s.char_indices() {
        if let Some(q) = in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_str = Some(ch),
            '[' => depth += 1,
            ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut in_str: Option<char> = None;
    let mut escaped = false;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        if let Some(q) = in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                in_str = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => in_str = Some(ch),
            '(' => paren += 1,
            ')' => paren = paren.saturating_sub(1),
            '[' => bracket += 1,
            ']' => bracket = bracket.saturating_sub(1),
            '{' => brace += 1,
            '}' => brace = brace.saturating_sub(1),
            c if c == sep && paren == 0 && bracket == 0 && brace == 0 => {
                out.push(s[start..idx].trim());
                start = idx + c.len_utf8();
            }
            _ => {}
        }
    }
    if start <= s.len() {
        let tail = s[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

fn unescape_python_string(inner: &str) -> String {
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('\\') => out.push('\\'),
            Some('\'') => out.push('\''),
            Some('"') => out.push('"'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('b') => out.push('\u{0008}'),
            Some('f') => out.push('\u{000C}'),
            Some('a') => out.push('\u{0007}'),
            Some('v') => out.push('\u{000B}'),
            Some('0') => out.push('\0'),
            Some('\n') => {}
            Some('x') => {
                let h1 = chars.next();
                let h2 = chars.next();
                if let (Some(c1), Some(c2)) = (h1, h2) {
                    let hex: String = [c1, c2].iter().collect();
                    if let Ok(code) = u8::from_str_radix(&hex, 16) {
                        out.push(code as char);
                        continue;
                    }
                    out.push('\\');
                    out.push('x');
                    out.push(c1);
                    out.push(c2);
                } else {
                    out.push('\\');
                    out.push('x');
                    if let Some(c1) = h1 {
                        out.push(c1);
                    }
                }
            }
            Some('u') => {
                let mut hex = String::with_capacity(4);
                for _ in 0..4 {
                    if let Some(c) = chars.next() {
                        hex.push(c);
                    }
                }
                if hex.len() == 4 {
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(decoded) = char::from_u32(code) {
                            out.push(decoded);
                            continue;
                        }
                    }
                }
                out.push('\\');
                out.push('u');
                out.push_str(&hex);
            }
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

fn parse_python_literal(s: &str) -> Value {
    let t = s.trim();
    if t == "True" {
        return Value::Bool(true);
    }
    if t == "False" {
        return Value::Bool(false);
    }
    if t == "None" {
        return Value::Null;
    }
    if (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
        || (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
    {
        if t.starts_with('"') {
            if let Ok(v) = serde_json::from_str::<String>(t) {
                return Value::String(v);
            }
        }
        return Value::String(unescape_python_string(&t[1..t.len() - 1]));
    }
    if let Ok(i) = t.parse::<i64>() {
        return Value::Number(i.into());
    }
    if let Ok(f) = t.parse::<f64>() {
        if let Some(n) = serde_json::Number::from_f64(f) {
            return Value::Number(n);
        }
    }
    if t.starts_with('[') && t.ends_with(']') {
        let items = split_top_level(&t[1..t.len() - 1], ',')
            .into_iter()
            .map(parse_python_literal)
            .collect();
        return Value::Array(items);
    }
    if t.starts_with('{') && t.ends_with('}') {
        let mut map = Map::new();
        for kv in split_top_level(&t[1..t.len() - 1], ',') {
            let parts = split_top_level(kv, ':');
            if parts.len() == 2 {
                let k = match parse_python_literal(parts[0]) {
                    Value::String(s) => s,
                    other => other.to_string(),
                };
                map.insert(k, parse_python_literal(parts[1]));
            }
        }
        return Value::Object(map);
    }
    Value::String(t.to_string())
}

fn parse_pythonic_call_list(list_inner: &str) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    for item in split_top_level(list_inner, ',') {
        let Some(lp) = item.find('(') else {
            continue;
        };
        if !item.ends_with(')') {
            continue;
        }
        let fn_name = item[..lp].trim();
        if fn_name.is_empty()
            || !fn_name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        {
            continue;
        }
        let args_slice = &item[lp + 1..item.len() - 1];
        let mut map = Map::new();
        for arg in split_top_level(args_slice, ',') {
            if let Some(eq) = arg.find('=') {
                let k = arg[..eq].trim();
                let v = arg[eq + 1..].trim();
                if !k.is_empty() {
                    map.insert(k.to_string(), parse_python_literal(v));
                }
            }
        }
        calls.push(ParsedToolCall {
            id: new_call_id(),
            name: fn_name.to_string(),
            arguments: Value::Object(map).to_string(),
        });
    }
    calls
}

// ============================================================================
// Reasoning Parsers (12 named parsers + aliases)
// ============================================================================

#[derive(Clone)]
pub struct TagReasoningParser {
    parser_name: &'static str,
    open_tag: &'static str,
    close_tag: &'static str,
    allow_implicit_open: bool,
}

impl ReasoningParser for TagReasoningParser {
    fn name(&self) -> &'static str {
        self.parser_name
    }

    fn extract_reasoning(&self, text: &str) -> ReasoningParseResult {
        let open_pos = text.find(self.open_tag);
        let close_pos = if self.allow_implicit_open {
            text.find(self.close_tag)
        } else {
            None
        };

        if let Some(ostart) = open_pos {
            if close_pos.is_none_or(|cp| ostart < cp) {
                let rstart = ostart + self.open_tag.len();
                if let Some(cend) = text[rstart..].find(self.close_tag) {
                    let reasoning = text[rstart..rstart + cend].trim().to_string();
                    let mut content = String::with_capacity(text.len());
                    content.push_str(&text[..ostart]);
                    content.push_str(&text[rstart + cend + self.close_tag.len()..]);
                    let content = content.trim().to_string();
                    return ReasoningParseResult {
                        reasoning_content: if reasoning.is_empty() {
                            None
                        } else {
                            Some(reasoning)
                        },
                        content,
                    };
                }
                let reasoning = text[rstart..].trim().to_string();
                return ReasoningParseResult {
                    reasoning_content: if reasoning.is_empty() {
                        None
                    } else {
                        Some(reasoning)
                    },
                    content: text[..ostart].trim().to_string(),
                };
            }
        }

        if let Some(cend) = close_pos {
            let reasoning = text[..cend].trim().to_string();
            let content = text[cend + self.close_tag.len()..].trim().to_string();
            return ReasoningParseResult {
                reasoning_content: if reasoning.is_empty() {
                    None
                } else {
                    Some(reasoning)
                },
                content,
            };
        }

        ReasoningParseResult {
            reasoning_content: None,
            content: text.trim().to_string(),
        }
    }

    fn new_streaming(&self) -> Box<dyn StreamingReasoningExtractor> {
        Box::new(StreamingTagReasoningExtractor {
            open_tag: self.open_tag,
            close_tag: self.close_tag,
            allow_implicit_open: self.allow_implicit_open,
            in_reasoning: false,
            seen_close: false,
            buf: String::new(),
        })
    }
}

struct StreamingTagReasoningExtractor {
    open_tag: &'static str,
    close_tag: &'static str,
    allow_implicit_open: bool,
    in_reasoning: bool,
    seen_close: bool,
    buf: String,
}

impl StreamingReasoningExtractor for StreamingTagReasoningExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ReasoningStreamEvent> {
        self.buf.push_str(chunk);
        self.drain_events(false)
    }

    fn finish(&mut self) -> Vec<ReasoningStreamEvent> {
        self.drain_events(true)
    }
}

impl StreamingTagReasoningExtractor {
    fn drain_events(&mut self, finishing: bool) -> Vec<ReasoningStreamEvent> {
        let mut events = Vec::new();
        loop {
            if !self.in_reasoning && !self.seen_close {
                if self.allow_implicit_open {
                    let open_pos = self.buf.find(self.open_tag);
                    let close_pos = self.buf.find(self.close_tag);
                    if let Some(op) = open_pos {
                        if close_pos.is_none_or(|cp| op < cp) {
                            if op > 0 {
                                events.push(ReasoningStreamEvent::ContentDelta(
                                    self.buf[..op].to_string(),
                                ));
                            }
                            self.buf.drain(..op + self.open_tag.len());
                            self.in_reasoning = true;
                            continue;
                        }
                    }
                    if let Some(cp) = close_pos {
                        if cp > 0 {
                            events.push(ReasoningStreamEvent::ReasoningDelta(
                                self.buf[..cp].to_string(),
                            ));
                        }
                        self.buf.drain(..cp + self.close_tag.len());
                        self.seen_close = true;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                std::mem::take(&mut self.buf),
                            ));
                        }
                        break;
                    }
                    // When `allow_implicit_open` is true and neither `open_tag` nor
                    // `close_tag` has appeared yet, keep buffering until one arrives
                    // or `finish()` runs so plain text >23 bytes and long prefixes
                    // before `open_tag` match `extract_reasoning()` across chunk sizes.
                    break;
                }
                if let Some(pos) = self.buf.find(self.open_tag) {
                    if pos > 0 {
                        events.push(ReasoningStreamEvent::ContentDelta(self.buf[..pos].to_string()));
                    }
                    self.buf.drain(..pos + self.open_tag.len());
                    self.in_reasoning = true;
                    continue;
                }
                if finishing {
                    if !self.buf.is_empty() {
                        events.push(ReasoningStreamEvent::ContentDelta(std::mem::take(&mut self.buf)));
                    }
                    break;
                }
                let hold = longest_tag_prefix_holdback(&self.buf, &[self.open_tag]);
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    events.push(ReasoningStreamEvent::ContentDelta(self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            } else if self.in_reasoning {
                if let Some(pos) = self.buf.find(self.close_tag) {
                    if pos > 0 {
                        events.push(ReasoningStreamEvent::ReasoningDelta(self.buf[..pos].to_string()));
                    }
                    self.buf.drain(..pos + self.close_tag.len());
                    self.in_reasoning = false;
                    self.seen_close = true;
                    continue;
                }
                if finishing {
                    if !self.buf.is_empty() {
                        events.push(ReasoningStreamEvent::ReasoningDelta(std::mem::take(&mut self.buf)));
                    }
                    break;
                }
                let hold = longest_tag_prefix_holdback(&self.buf, &[self.close_tag]);
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    events.push(ReasoningStreamEvent::ReasoningDelta(self.buf[..emit_len].to_string()));
                    self.buf.drain(..emit_len);
                }
                break;
            } else {
                if !self.buf.is_empty() {
                    events.push(ReasoningStreamEvent::ContentDelta(std::mem::take(&mut self.buf)));
                }
                break;
            }
        }
        events
    }
}

#[derive(Clone)]
pub struct InklingReasoningParser;

impl ReasoningParser for InklingReasoningParser {
    fn name(&self) -> &'static str {
        "inkling"
    }

    fn extract_reasoning(&self, text: &str) -> ReasoningParseResult {
        let c_pos = text.find("<|content_thinking|>");
        let x_pos = text.find("<think>");
        if let Some(tpos) = c_pos {
            if x_pos.is_none_or(|xp| tpos < xp) {
                let start = tpos + "<|content_thinking|>".len();
                let markers = [
                    "<|end_message|>",
                    "<|content_text|>",
                    "<|content_invoke_tool_json|>",
                    "<|message_model|>",
                ];
                let mut end_pos = text.len();
                let mut after_start = text.len();
                for m in markers {
                    if let Some(r) = text[start..].find(m) {
                        if start + r < end_pos {
                            end_pos = start + r;
                            after_start = if m == "<|end_message|>" || m == "<|content_text|>" {
                                end_pos + m.len()
                            } else {
                                end_pos
                            };
                        }
                    }
                }
                let reasoning = text[start..end_pos].trim().to_string();
                let post_content = text[after_start..]
                    .replace("<|content_text|>", "")
                    .replace("<|end_message|>", "");
                let mut raw_content = String::with_capacity(tpos + post_content.len());
                raw_content.push_str(&text[..tpos]);
                raw_content.push_str(&post_content);
                let content = raw_content.trim().to_string();
                return ReasoningParseResult {
                    reasoning_content: if reasoning.is_empty() {
                        None
                    } else {
                        Some(reasoning)
                    },
                    content,
                };
            }
        }
        TagReasoningParser {
            parser_name: "inkling",
            open_tag: "<think>",
            close_tag: "</think>",
            allow_implicit_open: false,
        }
        .extract_reasoning(text)
    }

    fn new_streaming(&self) -> Box<dyn StreamingReasoningExtractor> {
        Box::new(StreamingInklingReasoningExtractor {
            state: InklingReasoningState::BeforeThinking,
            buf: String::new(),
        })
    }
}

enum InklingReasoningState {
    BeforeThinking,
    InInklingThinking,
    PostInklingContent,
    InXmlThinking,
    PostXmlThinking,
}

struct StreamingInklingReasoningExtractor {
    state: InklingReasoningState,
    buf: String,
}

impl StreamingReasoningExtractor for StreamingInklingReasoningExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ReasoningStreamEvent> {
        self.buf.push_str(chunk);
        self.drain_events(false)
    }

    fn finish(&mut self) -> Vec<ReasoningStreamEvent> {
        self.drain_events(true)
    }
}

impl StreamingInklingReasoningExtractor {
    fn drain_events(&mut self, finishing: bool) -> Vec<ReasoningStreamEvent> {
        const C_OPEN: &str = "<|content_thinking|>";
        const X_OPEN: &str = "<think>";
        const X_CLOSE: &str = "</think>";
        const THINKING_END_MARKERS: [&str; 4] = [
            "<|end_message|>",
            "<|content_text|>",
            "<|content_invoke_tool_json|>",
            "<|message_model|>",
        ];
        const CONTENT_STRIP_TAGS: [&str; 2] = ["<|content_text|>", "<|end_message|>"];

        let mut events = Vec::new();
        loop {
            match self.state {
                InklingReasoningState::BeforeThinking => {
                    let c_pos = self.buf.find(C_OPEN);
                    let x_pos = self.buf.find(X_OPEN);
                    if let Some(cp) = c_pos {
                        if x_pos.is_none_or(|xp| cp < xp) {
                            if cp > 0 {
                                events.push(ReasoningStreamEvent::ContentDelta(
                                    self.buf[..cp].to_string(),
                                ));
                            }
                            self.buf.drain(..cp + C_OPEN.len());
                            self.state = InklingReasoningState::InInklingThinking;
                            continue;
                        }
                    }
                    if let Some(xp) = x_pos {
                        if xp > 0 {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                self.buf[..xp].to_string(),
                            ));
                        }
                        self.buf.drain(..xp + X_OPEN.len());
                        self.state = InklingReasoningState::InXmlThinking;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                std::mem::take(&mut self.buf),
                            ));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &[C_OPEN, X_OPEN]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        events.push(ReasoningStreamEvent::ContentDelta(
                            self.buf[..emit_len].to_string(),
                        ));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                InklingReasoningState::InInklingThinking => {
                    let mut earliest: Option<(usize, &str)> = None;
                    for m in THINKING_END_MARKERS {
                        if let Some(pos) = self.buf.find(m) {
                            if earliest.is_none_or(|(ep, _)| pos < ep) {
                                earliest = Some((pos, m));
                            }
                        }
                    }
                    if let Some((end_pos, marker)) = earliest {
                        if end_pos > 0 {
                            events.push(ReasoningStreamEvent::ReasoningDelta(
                                self.buf[..end_pos].to_string(),
                            ));
                        }
                        let consume = if marker == "<|end_message|>" || marker == "<|content_text|>" {
                            end_pos + marker.len()
                        } else {
                            end_pos
                        };
                        self.buf.drain(..consume);
                        self.state = InklingReasoningState::PostInklingContent;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ReasoningStreamEvent::ReasoningDelta(
                                std::mem::take(&mut self.buf),
                            ));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &THINKING_END_MARKERS);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        events.push(ReasoningStreamEvent::ReasoningDelta(
                            self.buf[..emit_len].to_string(),
                        ));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                InklingReasoningState::PostInklingContent => {
                    let mut earliest: Option<(usize, &str)> = None;
                    for tag in CONTENT_STRIP_TAGS {
                        if let Some(pos) = self.buf.find(tag) {
                            if earliest.is_none_or(|(ep, _)| pos < ep) {
                                earliest = Some((pos, tag));
                            }
                        }
                    }
                    if let Some((pos, tag)) = earliest {
                        if pos > 0 {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                self.buf[..pos].to_string(),
                            ));
                        }
                        self.buf.drain(..pos + tag.len());
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                std::mem::take(&mut self.buf),
                            ));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &CONTENT_STRIP_TAGS);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        events.push(ReasoningStreamEvent::ContentDelta(
                            self.buf[..emit_len].to_string(),
                        ));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                InklingReasoningState::InXmlThinking => {
                    if let Some(pos) = self.buf.find(X_CLOSE) {
                        if pos > 0 {
                            events.push(ReasoningStreamEvent::ReasoningDelta(
                                self.buf[..pos].to_string(),
                            ));
                        }
                        self.buf.drain(..pos + X_CLOSE.len());
                        self.state = InklingReasoningState::PostXmlThinking;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ReasoningStreamEvent::ReasoningDelta(
                                std::mem::take(&mut self.buf),
                            ));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &[X_CLOSE]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        events.push(ReasoningStreamEvent::ReasoningDelta(
                            self.buf[..emit_len].to_string(),
                        ));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                InklingReasoningState::PostXmlThinking => {
                    if !self.buf.is_empty() {
                        events.push(ReasoningStreamEvent::ContentDelta(
                            std::mem::take(&mut self.buf),
                        ));
                    }
                    break;
                }
            }
        }
        events
    }
}

#[derive(Clone)]
pub struct GptOssHarmonyReasoningParser;

impl ReasoningParser for GptOssHarmonyReasoningParser {
    fn name(&self) -> &'static str {
        "gpt_oss"
    }

    fn extract_reasoning(&self, text: &str) -> ReasoningParseResult {
        let a_open = "<|channel|>analysis<|message|>";
        let f_open = "<|channel|>final<|message|>";
        let end_tok = "<|end|>";
        let mut reasoning = None;
        let mut content = text.to_string();

        let a_pos = text.find(a_open);
        let f_pos = text.find(f_open);

        if let Some(ap) = a_pos.filter(|&ap| f_pos.is_none_or(|fp| ap < fp)) {
            let prefix = text[..ap].trim();
            let rs = ap + a_open.len();
            let re = text[rs..].find(end_tok).map(|e| rs + e).unwrap_or(text.len());
            let r = text[rs..re].trim().to_string();
            if !r.is_empty() {
                reasoning = Some(r);
            }
            if let Some(fp) = text[re..].find(f_open) {
                let fs = re + fp + f_open.len();
                let fe = text[fs..].find(end_tok).map(|e| fs + e).unwrap_or(text.len());
                let raw_tail = &text[fs..fe];
                content = if ap == 0 {
                    raw_tail.trim().to_string()
                } else {
                    format!("{}{}", &text[..ap], raw_tail).trim().to_string()
                };
            } else {
                let mut s = &text[re..];
                loop {
                    let t = s.trim_start();
                    if let Some(rest) = t.strip_prefix(end_tok) {
                        s = rest;
                        continue;
                    }
                    let t_end = s.trim_end();
                    if let Some(rest) = t_end.strip_suffix(end_tok) {
                        s = rest;
                        continue;
                    }
                    break;
                }
                let tail = s.trim().to_string();
                content = if prefix.is_empty() {
                    tail
                } else if tail.is_empty() {
                    prefix.to_string()
                } else {
                    format!("{}{}", &text[..ap], tail).trim().to_string()
                };
            }
        } else if let Some(fp) = f_pos {
            let fs = fp + f_open.len();
            let fe = text[fs..].find(end_tok).map(|e| fs + e).unwrap_or(text.len());
            let raw_tail = &text[fs..fe];
            content = if fp == 0 {
                raw_tail.trim().to_string()
            } else {
                format!("{}{}", &text[..fp], raw_tail).trim().to_string()
            };
        }

        ReasoningParseResult {
            reasoning_content: reasoning,
            content,
        }
    }

    fn new_streaming(&self) -> Box<dyn StreamingReasoningExtractor> {
        Box::new(StreamingGptOssReasoningExtractor {
            state: GptOssReasoningState::BeforeAnalysis,
            buf: String::new(),
        })
    }
}

enum GptOssReasoningState {
    BeforeAnalysis,
    InAnalysis,
    PostAnalysis,
    InFinal,
    Done,
}

struct StreamingGptOssReasoningExtractor {
    state: GptOssReasoningState,
    buf: String,
}

impl StreamingReasoningExtractor for StreamingGptOssReasoningExtractor {
    fn push_text(&mut self, chunk: &str) -> Vec<ReasoningStreamEvent> {
        self.buf.push_str(chunk);
        self.drain_events(false)
    }

    fn finish(&mut self) -> Vec<ReasoningStreamEvent> {
        self.drain_events(true)
    }
}

impl StreamingGptOssReasoningExtractor {
    fn drain_events(&mut self, finishing: bool) -> Vec<ReasoningStreamEvent> {
        const A_OPEN: &str = "<|channel|>analysis<|message|>";
        const F_OPEN: &str = "<|channel|>final<|message|>";
        const END_TOK: &str = "<|end|>";

        let mut events = Vec::new();
        loop {
            match self.state {
                GptOssReasoningState::BeforeAnalysis => {
                    let a_pos = self.buf.find(A_OPEN);
                    let f_pos = self.buf.find(F_OPEN);
                    if let Some(ap) = a_pos {
                        if f_pos.is_none_or(|fp| ap < fp) {
                            if ap > 0 {
                                events.push(ReasoningStreamEvent::ContentDelta(
                                    self.buf[..ap].to_string(),
                                ));
                            }
                            self.buf.drain(..ap + A_OPEN.len());
                            self.state = GptOssReasoningState::InAnalysis;
                            continue;
                        }
                    }
                    if let Some(fp) = f_pos {
                        if fp > 0 {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                self.buf[..fp].to_string(),
                            ));
                        }
                        self.buf.drain(..fp + F_OPEN.len());
                        self.state = GptOssReasoningState::InFinal;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                std::mem::take(&mut self.buf),
                            ));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &[A_OPEN, F_OPEN]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        events.push(ReasoningStreamEvent::ContentDelta(
                            self.buf[..emit_len].to_string(),
                        ));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                GptOssReasoningState::InAnalysis => {
                    if let Some(pos) = self.buf.find(END_TOK) {
                        if pos > 0 {
                            events.push(ReasoningStreamEvent::ReasoningDelta(
                                self.buf[..pos].to_string(),
                            ));
                        }
                        self.buf.drain(..pos + END_TOK.len());
                        self.state = GptOssReasoningState::PostAnalysis;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ReasoningStreamEvent::ReasoningDelta(
                                std::mem::take(&mut self.buf),
                            ));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &[END_TOK]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        events.push(ReasoningStreamEvent::ReasoningDelta(
                            self.buf[..emit_len].to_string(),
                        ));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                GptOssReasoningState::PostAnalysis => {
                    loop {
                        let t = self.buf.trim_start();
                        if t.starts_with(END_TOK) {
                            let lead = self.buf.len() - t.len();
                            debug_assert!(self.buf.is_char_boundary(lead + END_TOK.len()));
                            self.buf.drain(..lead + END_TOK.len());
                        } else {
                            break;
                        }
                    }
                    if let Some(fp) = self.buf.find(F_OPEN) {
                        debug_assert!(self.buf.is_char_boundary(fp + F_OPEN.len()));
                        self.buf.drain(..fp + F_OPEN.len());
                        self.state = GptOssReasoningState::InFinal;
                        continue;
                    }
                    if finishing {
                        loop {
                            let t = self.buf.trim_start();
                            if t.starts_with(END_TOK) {
                                let lead = self.buf.len() - t.len();
                                debug_assert!(self.buf.is_char_boundary(lead + END_TOK.len()));
                                self.buf.drain(..lead + END_TOK.len());
                                continue;
                            }
                            let t_end = self.buf.trim_end();
                            if t_end.ends_with(END_TOK) {
                                let new_len = t_end.len() - END_TOK.len();
                                debug_assert!(self.buf.is_char_boundary(new_len));
                                self.buf.truncate(new_len);
                                continue;
                            }
                            break;
                        }
                        let trimmed = self.buf.trim().to_string();
                        self.buf.clear();
                        if !trimmed.is_empty() {
                            events.push(ReasoningStreamEvent::ContentDelta(trimmed));
                        }
                        break;
                    }
                    break;
                }
                GptOssReasoningState::InFinal => {
                    if let Some(pos) = self.buf.find(END_TOK) {
                        if pos > 0 {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                self.buf[..pos].to_string(),
                            ));
                        }
                        self.buf.drain(..pos + END_TOK.len());
                        self.state = GptOssReasoningState::Done;
                        continue;
                    }
                    if finishing {
                        if !self.buf.is_empty() {
                            events.push(ReasoningStreamEvent::ContentDelta(
                                std::mem::take(&mut self.buf),
                            ));
                        }
                        break;
                    }
                    let hold = longest_tag_prefix_holdback(&self.buf, &[END_TOK]);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        events.push(ReasoningStreamEvent::ContentDelta(
                            self.buf[..emit_len].to_string(),
                        ));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                GptOssReasoningState::Done => {
                    self.buf.clear();
                    break;
                }
            }
        }
        events
    }
}

#[derive(Clone)]
pub struct NoneReasoningParser;

impl ReasoningParser for NoneReasoningParser {
    fn name(&self) -> &'static str {
        "none"
    }

    fn extract_reasoning(&self, text: &str) -> ReasoningParseResult {
        ReasoningParseResult {
            reasoning_content: None,
            content: text.to_string(),
        }
    }

    fn new_streaming(&self) -> Box<dyn StreamingReasoningExtractor> {
        struct Passthrough;
        impl StreamingReasoningExtractor for Passthrough {
            fn push_text(&mut self, chunk: &str) -> Vec<ReasoningStreamEvent> {
                if chunk.is_empty() {
                    Vec::new()
                } else {
                    vec![ReasoningStreamEvent::ContentDelta(chunk.to_string())]
                }
            }
            fn finish(&mut self) -> Vec<ReasoningStreamEvent> {
                Vec::new()
            }
        }
        Box::new(Passthrough)
    }
}

// ============================================================================
// Registries (#28)
// ============================================================================

pub struct ToolParserRegistry {
    parsers: HashMap<&'static str, Arc<dyn ToolCallParser>>,
}

impl ToolParserRegistry {
    pub fn global() -> Self {
        let mut parsers: HashMap<&'static str, Arc<dyn ToolCallParser>> = HashMap::new();

        let inkling: Arc<dyn ToolCallParser> = Arc::new(InklingToolParser);
        parsers.insert("inkling", inkling.clone());
        parsers.insert("inkling2", inkling);

        let hermes: Arc<dyn ToolCallParser> = Arc::new(TaggedJsonToolParser {
            parser_name: "hermes",
            open_tag: "<tool_call>",
            close_tag: "</tool_call>",
            allow_array: false,
        });
        parsers.insert("hermes", hermes.clone());
        parsers.insert("nous", hermes.clone());
        parsers.insert("openhermes", hermes);

        let qwen: Arc<dyn ToolCallParser> = Arc::new(TaggedJsonToolParser {
            parser_name: "qwen2_5",
            open_tag: "<tool_call>",
            close_tag: "</tool_call>",
            allow_array: false,
        });
        parsers.insert("qwen", qwen.clone());
        parsers.insert("qwen2_5", qwen.clone());
        parsers.insert("qwen25", qwen);

        let qwen3: Arc<dyn ToolCallParser> = Arc::new(XmlFunctionToolParser {
            parser_name: "qwen3",
            open_tag: "<tool_call>",
            close_tag: "</tool_call>",
            allow_json_fallback: true,
        });
        parsers.insert("qwen3", qwen3);

        let qwen3_coder: Arc<dyn ToolCallParser> = Arc::new(XmlFunctionToolParser {
            parser_name: "qwen3_coder",
            open_tag: "<tool_call>",
            close_tag: "</tool_call>",
            allow_json_fallback: false,
        });
        parsers.insert("qwen3_coder", qwen3_coder.clone());
        parsers.insert("qwen3_5", qwen3_coder.clone());
        parsers.insert("qwen3_xml", qwen3_coder);

        let llama3: Arc<dyn ToolCallParser> = Arc::new(Llama3JsonToolParser);
        parsers.insert("llama3_json", llama3.clone());
        parsers.insert("llama3", llama3.clone());
        parsers.insert("llama3_1", llama3.clone());
        parsers.insert("llama3_2", llama3.clone());
        parsers.insert("llama4", llama3);

        parsers.insert("mistral", Arc::new(MistralToolParser));
        parsers.insert("openai", Arc::new(OpenAiJsonToolParser));

        let xml: Arc<dyn ToolCallParser> = Arc::new(XmlSparkPlugToolParser);
        parsers.insert("xml", xml.clone());
        parsers.insert("spark_plug_xml", xml);

        let deepseek: Arc<dyn ToolCallParser> = Arc::new(DeepSeekStepToolParser {
            parser_name: "deepseek_v3",
        });
        parsers.insert("deepseek_v3", deepseek.clone());
        parsers.insert("deepseek_v3_1", deepseek.clone());
        parsers.insert("deepseek_r1", deepseek);

        let granite: Arc<dyn ToolCallParser> = Arc::new(GraniteToolParser);
        parsers.insert("granite", granite.clone());
        parsers.insert("granite_20b", granite.clone());
        parsers.insert("granite_3_1", granite);

        let internlm: Arc<dyn ToolCallParser> = Arc::new(InternLm2ToolParser);
        parsers.insert("internlm2", internlm.clone());
        parsers.insert("internlm", internlm);

        let glm4: Arc<dyn ToolCallParser> = Arc::new(Glm4ToolParser);
        parsers.insert("glm4", glm4.clone());
        parsers.insert("glm45", glm4.clone());
        parsers.insert("chatglm", glm4);

        let jamba: Arc<dyn ToolCallParser> = Arc::new(TaggedJsonToolParser {
            parser_name: "jamba",
            open_tag: "<tool_calls>",
            close_tag: "</tool_calls>",
            allow_array: true,
        });
        parsers.insert("jamba", jamba);

        let hunyuan: Arc<dyn ToolCallParser> = Arc::new(TaggedJsonToolParser {
            parser_name: "hunyuan",
            open_tag: "<tool_calls>",
            close_tag: "</tool_calls>",
            allow_array: true,
        });
        parsers.insert("hunyuan", hunyuan.clone());
        parsers.insert("hunyuan_a13b", hunyuan);

        let minimax: Arc<dyn ToolCallParser> = Arc::new(MiniMaxToolParser);
        parsers.insert("minimax", minimax.clone());
        parsers.insert("minimax_m1", minimax);

        let step: Arc<dyn ToolCallParser> = Arc::new(DeepSeekStepToolParser {
            parser_name: "step",
        });
        parsers.insert("step", step.clone());
        parsers.insert("step3", step);

        let seed_oss: Arc<dyn ToolCallParser> = Arc::new(XmlFunctionToolParser {
            parser_name: "seed_oss",
            open_tag: "<seed:tool_call>",
            close_tag: "</seed:tool_call>",
            allow_json_fallback: false,
        });
        parsers.insert("seed_oss", seed_oss);

        parsers.insert("pythonic", Arc::new(PythonicToolParser));

        Self { parsers }
    }

    pub fn get(name: &str) -> Result<Arc<dyn ToolCallParser>, String> {
        let reg = Self::global();
        let key = name.trim().to_ascii_lowercase();
        reg.parsers.get(key.as_str()).cloned().ok_or_else(|| {
            format!(
                "Unknown --tool-call-parser '{}'. Supported: {}",
                name,
                Self::list_supported().join(", ")
            )
        })
    }

    pub fn list_supported() -> &'static [&'static str] {
        &[
            "inkling",
            "hermes",
            "qwen",
            "qwen2_5",
            "qwen3",
            "qwen3_coder",
            "llama3_json",
            "mistral",
            "openai",
            "xml",
            "deepseek_v3",
            "granite",
            "internlm2",
            "glm4",
            "jamba",
            "hunyuan",
            "minimax",
            "step",
            "seed_oss",
            "pythonic",
        ]
    }
}

pub struct ReasoningParserRegistry {
    parsers: HashMap<&'static str, Arc<dyn ReasoningParser>>,
}

impl ReasoningParserRegistry {
    pub fn global() -> Self {
        let mut parsers: HashMap<&'static str, Arc<dyn ReasoningParser>> = HashMap::new();

        let inkling: Arc<dyn ReasoningParser> = Arc::new(InklingReasoningParser);
        parsers.insert("inkling", inkling.clone());
        parsers.insert("inkling2", inkling);

        let r1: Arc<dyn ReasoningParser> = Arc::new(TagReasoningParser {
            parser_name: "deepseek_r1",
            open_tag: "<think>",
            close_tag: "</think>",
            allow_implicit_open: true,
        });
        parsers.insert("deepseek_r1", r1.clone());
        parsers.insert("deepseek", r1.clone());
        parsers.insert("r1", r1);

        let qwen3: Arc<dyn ReasoningParser> = Arc::new(TagReasoningParser {
            parser_name: "qwen3",
            open_tag: "<think>",
            close_tag: "</think>",
            allow_implicit_open: false,
        });
        parsers.insert("qwen3", qwen3.clone());
        parsers.insert("qwen3_thinking", qwen3);

        parsers.insert(
            "hermes",
            Arc::new(TagReasoningParser {
                parser_name: "hermes",
                open_tag: "<think>",
                close_tag: "</think>",
                allow_implicit_open: false,
            }),
        );
        parsers.insert(
            "mistral",
            Arc::new(TagReasoningParser {
                parser_name: "mistral",
                open_tag: "[THINK]",
                close_tag: "[/THINK]",
                allow_implicit_open: false,
            }),
        );
        parsers.insert(
            "granite",
            Arc::new(TagReasoningParser {
                parser_name: "granite",
                open_tag: "<thought>",
                close_tag: "</thought>",
                allow_implicit_open: false,
            }),
        );
        let step: Arc<dyn ReasoningParser> = Arc::new(TagReasoningParser {
            parser_name: "step",
            open_tag: "<think>",
            close_tag: "</think>",
            allow_implicit_open: false,
        });
        parsers.insert("step", step.clone());
        parsers.insert("step3", step);

        parsers.insert(
            "hunyuan",
            Arc::new(TagReasoningParser {
                parser_name: "hunyuan",
                open_tag: "<think>",
                close_tag: "</think>",
                allow_implicit_open: false,
            }),
        );
        let glm4: Arc<dyn ReasoningParser> = Arc::new(TagReasoningParser {
            parser_name: "glm4",
            open_tag: "<think>",
            close_tag: "</think>",
            allow_implicit_open: true,
        });
        parsers.insert("glm4", glm4.clone());
        parsers.insert("glm45", glm4.clone());
        parsers.insert("chatglm", glm4);

        parsers.insert(
            "seed_oss",
            Arc::new(TagReasoningParser {
                parser_name: "seed_oss",
                open_tag: "<seed:think>",
                close_tag: "</seed:think>",
                allow_implicit_open: false,
            }),
        );

        let gpt_oss: Arc<dyn ReasoningParser> = Arc::new(GptOssHarmonyReasoningParser);
        parsers.insert("gpt_oss", gpt_oss.clone());
        parsers.insert("harmony", gpt_oss);

        parsers.insert("none", Arc::new(NoneReasoningParser));

        Self { parsers }
    }

    pub fn get(name: &str) -> Result<Arc<dyn ReasoningParser>, String> {
        let reg = Self::global();
        let key = name.trim().to_ascii_lowercase();
        reg.parsers.get(key.as_str()).cloned().ok_or_else(|| {
            format!(
                "Unknown --reasoning-parser '{}'. Supported: {}",
                name,
                Self::list_supported().join(", ")
            )
        })
    }

    pub fn list_supported() -> &'static [&'static str] {
        &[
            "inkling",
            "deepseek_r1",
            "qwen3",
            "hermes",
            "mistral",
            "granite",
            "step",
            "hunyuan",
            "glm4",
            "seed_oss",
            "gpt_oss",
            "none",
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_registered_tool_parsers_extract_real_payloads() {
        let opts = ToolParseOptions::default();

        let cases: Vec<(&str, &str, &str, &str)> = vec![
            (
                "inkling",
                "<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"cmd\":\"ls -la\"}}<|end_message|>",
                "bash",
                "ls -la",
            ),
            (
                "hermes",
                "Thinking done.\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>",
                "get_weather",
                "Tokyo",
            ),
            (
                "qwen2_5",
                "<tool_call>{\"name\":\"calc\",\"arguments\":{\"expr\":\"2+2\"}}</tool_call>",
                "calc",
                "2+2",
            ),
            (
                "qwen3",
                "<tool_call><function=search><parameter=q>rust</parameter></function></tool_call>",
                "search",
                "rust",
            ),
            (
                "qwen3_coder",
                "<tool_call>\n<function=edit_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=line>42</parameter>\n</function>\n</tool_call>",
                "edit_file",
                "src/main.rs",
            ),
            (
                "llama3_json",
                "<|python_tag|>{\"name\":\"lookup\",\"parameters\":{\"key\":\"alpha\"}};{\"name\":\"lookup2\",\"parameters\":{\"key\":\"beta\"}}",
                "lookup",
                "alpha",
            ),
            (
                "mistral",
                "[TOOL_CALLS][{\"name\":\"weather\",\"arguments\":{\"loc\":\"NYC\"}}]",
                "weather",
                "NYC",
            ),
            (
                "openai",
                "{\"tool_calls\":[{\"name\":\"ping\",\"arguments\":\"{\\\"host\\\":\\\"1.1.1.1\\\"}\"}]}",
                "ping",
                "1.1.1.1",
            ),
            (
                "xml",
                "Running command:\n<bash>uname -a</bash>",
                "bash",
                "uname -a",
            ),
            (
                "deepseek_v3",
                "Sure.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>sql_exec\n```json\n{\"query\":\"SELECT 1\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
                "sql_exec",
                "SELECT 1",
            ),
            (
                "granite",
                "<|tool_call|>[{\"name\":\"fetch\",\"arguments\":{\"url\":\"https://example.com\"}}]",
                "fetch",
                "https://example.com",
            ),
            (
                "internlm2",
                "<|action_start|><|plugin|>{\"name\":\"code_run\",\"parameters\":{\"code\":\"print(1)\"}}<|action_end|>",
                "code_run",
                "print(1)",
            ),
            (
                "glm4",
                "<tool_call>grep_files\n<arg_key>pattern</arg_key><arg_value>TODO</arg_value></tool_call>",
                "grep_files",
                "TODO",
            ),
            (
                "jamba",
                "<tool_calls>[{\"name\":\"sum\",\"arguments\":{\"a\":3}}]</tool_calls>",
                "sum",
                "3",
            ),
            (
                "hunyuan",
                "<tool_calls>[{\"name\":\"translate\",\"arguments\":{\"lang\":\"fr\"}}]</tool_calls>",
                "translate",
                "fr",
            ),
            (
                "minimax",
                "<invoke name=\"search_web\"><parameter name=\"query\">spark_plug</parameter></invoke>",
                "search_web",
                "spark_plug",
            ),
            (
                "step",
                "<｜tool_calls_begin｜><｜tool_call_begin｜>function<｜tool_sep｜>read_doc\n<｜tool_args_begin｜>{\"id\":99}<｜tool_args_end｜><｜tool_call_end｜><｜tool_calls_end｜>",
                "read_doc",
                "99",
            ),
            (
                "seed_oss",
                "<seed:tool_call><function=run_test><parameter=suite>unit</parameter></function></seed:tool_call>",
                "run_test",
                "unit",
            ),
            (
                "pythonic",
                "Calling tool:\n[deploy_svc(env=\"prod\", replicas=3, dry_run=False)]",
                "deploy_svc",
                "prod",
            ),
        ];

        for (name, input, exp_fn, exp_substr) in cases {
            let parser = ToolParserRegistry::get(name).unwrap();
            let res = parser.extract_tool_calls(input, &opts);
            assert!(
                !res.tool_calls.is_empty(),
                "parser '{}' failed to extract tool call from {:?}",
                name,
                input
            );
            assert_eq!(res.tool_calls[0].name, exp_fn, "parser '{}'", name);
            assert!(
                res.tool_calls[0].arguments.contains(exp_substr),
                "parser '{}' args '{}' missing '{}'",
                name,
                res.tool_calls[0].arguments,
                exp_substr
            );
        }

        // Verify Mistral `[TOOL_CALLS]name{...}` variant as well
        let mistral = ToolParserRegistry::get("mistral").unwrap();
        let m_res = mistral.extract_tool_calls("[TOOL_CALLS]get_date{\"tz\":\"UTC\"}", &opts);
        assert_eq!(m_res.tool_calls.len(), 1);
        assert_eq!(m_res.tool_calls[0].name, "get_date");
    }

    #[test]
    fn test_all_registered_reasoning_parsers() {
        let cases = vec![
            ("inkling", "<|content_thinking|>step 1<|end_message|><|content_text|>answer", Some("step 1"), "answer"),
            ("deepseek_r1", "implicit thought</think>final text", Some("implicit thought"), "final text"),
            ("qwen3", "<think>deep thought</think>\nvisible", Some("deep thought"), "visible"),
            ("hermes", "<think>hmm</think>ok", Some("hmm"), "ok"),
            ("mistral", "[THINK]plan[/THINK]result", Some("plan"), "result"),
            ("granite", "<thought>analyze</thought>done", Some("analyze"), "done"),
            ("step", "<think>s</think>out", Some("s"), "out"),
            ("hunyuan", "<think>h</think>ans", Some("h"), "ans"),
            ("glm4", "<think>g</think>res", Some("g"), "res"),
            ("seed_oss", "<seed:think>seed</seed:think>go", Some("seed"), "go"),
            ("gpt_oss", "<|channel|>analysis<|message|>work<|end|><|channel|>final<|message|>answer<|end|>", Some("work"), "answer"),
            ("none", "<think>raw</think>", None, "<think>raw</think>"),
        ];

        for (name, input, exp_r, exp_c) in cases {
            let parser = ReasoningParserRegistry::get(name).unwrap();
            let res = parser.extract_reasoning(input);
            assert_eq!(res.reasoning_content.as_deref(), exp_r, "reasoning parser '{}'", name);
            assert_eq!(res.content, exp_c, "reasoning parser '{}'", name);
        }
    }

    #[test]
    fn test_incremental_streaming_tool_args_no_tag_leak() {
        let parser = ToolParserRegistry::get("hermes").unwrap();
        let mut ext = parser.new_streaming(ToolParseOptions::default());

        let chunks = [
            "Hello ",
            "<tool",
            "_call>{\"name\": \"write_fi",
            "le\", \"arguments\": {\"pa",
            "th\": \"a.rs\", \"content",
            "\": \"fn main() {}\"}}</to",
            "ol_call>",
        ];

        let mut all_events = Vec::new();
        for ch in chunks {
            all_events.extend(ext.push_text(ch));
        }
        all_events.extend(ext.finish());

        // Check incremental emission: ToolCallStart occurred BEFORE final chunk!
        let mut content = String::new();
        let mut started_name = None;
        let mut args_deltas = Vec::new();
        let mut ended = false;
        for ev in &all_events {
            match ev {
                ToolStreamEvent::ContentDelta(s) => content.push_str(s),
                ToolStreamEvent::ToolCallStart { name, .. } => started_name = Some(name.clone()),
                ToolStreamEvent::ToolCallArgsDelta { arguments_delta, .. } => {
                    args_deltas.push(arguments_delta.clone());
                }
                ToolStreamEvent::ToolCallEnd { .. } => ended = true,
            }
        }

        assert_eq!(content, "Hello ");
        assert_eq!(started_name.as_deref(), Some("write_file"));
        assert!(args_deltas.len() >= 2, "expected multiple incremental arg deltas, got {:?}", args_deltas);
        let full_args: String = args_deltas.concat();
        assert!(!full_args.contains("</tool_call>"));
        let parsed: Value = serde_json::from_str(&full_args).unwrap();
        assert_eq!(parsed["path"], "a.rs");
        assert_eq!(parsed["content"], "fn main() {}");
        assert!(ended);

        // Test string-encoded arguments streaming + Inkling tag
        let ink = ToolParserRegistry::get("inkling").unwrap();
        let mut ext2 = ink.new_streaming(ToolParseOptions::default());
        let mut evs2 = Vec::new();
        for c in [
            "<|content_invoke_tool_json|>{\"name\":\"bash\",",
            "\"args\":\"{\\\"cmd\\\":\\\"echo hi\\\"}\"}",
            "<|end_message|>",
        ] {
            evs2.extend(ext2.push_text(c));
        }
        evs2.extend(ext2.finish());
        let rebuilt: String = evs2
            .iter()
            .filter_map(|e| match e {
                ToolStreamEvent::ToolCallArgsDelta { arguments_delta, .. } => Some(arguments_delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(rebuilt, r#"{"cmd":"echo hi"}"#);
    }

    #[test]
    fn test_parallel_tool_calls_false_and_loop_guard_defaults() {
        let parser = ToolParserRegistry::get("hermes").unwrap();
        let multi = "<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call><tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call><tool_call>{\"name\":\"c\",\"arguments\":{}}</tool_call>";

        // Default loop_guard is disabled (None, None) -> all 3 returned (#29)
        let def_opts = ToolParseOptions::default();
        assert!(!def_opts.loop_guard.is_enabled());
        let r_all = parser.extract_tool_calls(multi, &def_opts);
        assert_eq!(r_all.tool_calls.len(), 3);
        assert!(!r_all.hit_loop_guard);

        // #24: parallel_tool_calls: false caps to 1 tool call
        let single_opts = ToolParseOptions {
            parallel_tool_calls: false,
            loop_guard: ToolLoopGuardConfig::default(),
        };
        let r_single = parser.extract_tool_calls(multi, &single_opts);
        assert_eq!(r_single.tool_calls.len(), 1);
        assert_eq!(r_single.tool_calls[0].name, "a");

        // Streaming parallel_tool_calls: false stops after 1st tool call
        let mut ext = parser.new_streaming(single_opts);
        let mut evs = ext.push_text(multi);
        evs.extend(ext.finish());
        assert!(ext.should_stop());
        let starts = evs
            .iter()
            .filter(|e| matches!(e, ToolStreamEvent::ToolCallStart { .. }))
            .count();
        assert_eq!(starts, 1);

        // #29: explicit loop_guard triggers on empty calls or max calls
        let guard_opts = ToolParseOptions {
            parallel_tool_calls: true,
            loop_guard: ToolLoopGuardConfig::from_flags(true, Some(10), Some(2)),
        };
        let r_guard = parser.extract_tool_calls(multi, &guard_opts);
        assert!(r_guard.hit_loop_guard);
        assert_eq!(r_guard.tool_calls.len(), 2);
    }

    fn collect_stream(
        parser: &dyn ToolCallParser,
        input: &str,
        opts: ToolParseOptions,
        chunk_size: usize,
    ) -> (String, Vec<(String, String)>, bool, bool, usize, bool) {
        let mut ext = parser.new_streaming(opts);
        let mut events = Vec::new();
        if chunk_size == usize::MAX {
            events.extend(ext.push_text(input));
        } else {
            let chars: Vec<char> = input.chars().collect();
            for c in chars.chunks(chunk_size) {
                let s: String = c.iter().collect();
                events.extend(ext.push_text(&s));
            }
        }
        let early_starts = events
            .iter()
            .filter(|e| matches!(e, ToolStreamEvent::ToolCallStart { .. }))
            .count();
        let stopped_before_finish = ext.should_stop();
        events.extend(ext.finish());

        let mut content = String::new();
        let mut calls: Vec<(String, String)> = Vec::new();
        let mut active: HashMap<usize, (String, String)> = HashMap::new();
        for ev in events {
            match ev {
                ToolStreamEvent::ContentDelta(s) => content.push_str(&s),
                ToolStreamEvent::ToolCallStart { index, name, .. } => {
                    active.insert(index, (name, String::new()));
                }
                ToolStreamEvent::ToolCallArgsDelta {
                    index,
                    arguments_delta,
                } => {
                    if let Some(entry) = active.get_mut(&index) {
                        entry.1.push_str(&arguments_delta);
                    }
                }
                ToolStreamEvent::ToolCallEnd { index } => {
                    if let Some(entry) = active.remove(&index) {
                        calls.push(entry);
                    }
                }
            }
        }
        (
            content,
            calls,
            ext.should_stop(),
            ext.hit_loop_guard(),
            early_starts,
            stopped_before_finish,
        )
    }

    #[test]
    fn test_streaming_str_args_unicode_surrogate_and_empty_args() {
        let ink = ToolParserRegistry::get("inkling").unwrap();

        // 1. Split \u0041 across "\", "u", "00", "41" and 1-char stream (regression for idx -= 1 panic)
        let input_u = r#"<|content_invoke_tool_json|>{"name":"u","args":"{\"x\":\"\u0041\"}"}<|end_message|>"#;
        let (c1, calls1, _, _, _, _) = collect_stream(&*ink, input_u, ToolParseOptions::default(), 1);
        assert_eq!(c1, "");
        assert_eq!(calls1, vec![("u".into(), r#"{"x":"A"}"#.into())]);

        // Explicit chunk split right between '\' and 'u'
        let mut ext = ink.new_streaming(ToolParseOptions::default());
        let mut evs = Vec::new();
        for ch in [
            "<|content_invoke_tool_json|>{\"name\":\"u\",\"args\":\"{\\\"x\\\":\\\"\\",
            "u",
            "00",
            "41\\\"}\"}<|end_message|>",
        ] {
            evs.extend(ext.push_text(ch));
        }
        evs.extend(ext.finish());
        let args: String = evs
            .iter()
            .filter_map(|e| match e {
                ToolStreamEvent::ToolCallArgsDelta { arguments_delta, .. } => {
                    Some(arguments_delta.as_str())
                }
                _ => None,
            })
            .collect();
        assert_eq!(args, r#"{"x":"A"}"#);

        // 2. UTF-16 surrogate pair split across chunks -> 😀
        let input_sur = r#"<|content_invoke_tool_json|>{"name":"emoji","args":"{\"e\":\"\uD83D\uDE00\"}"}<|end_message|>"#;
        let (_, calls_sur, _, _, _, _) =
            collect_stream(&*ink, input_sur, ToolParseOptions::default(), 1);
        assert_eq!(calls_sur, vec![("emoji".into(), r#"{"e":"😀"}"#.into())]);

        // 3. Malformed \u followed by multi-byte UTF-8 "é🦀" -> zero panic
        let input_utf8 = "<|content_invoke_tool_json|>{\"name\":\"badu\",\"args\":\"\\ué🦀\"}<|end_message|>";
        let (_, calls_utf8, _, _, _, _) =
            collect_stream(&*ink, input_utf8, ToolParseOptions::default(), 1);
        assert_eq!(calls_utf8, vec![("badu".into(), "\\ué🦀".into())]);

        // 4. Empty string-encoded args ("") emits "{}" in streaming just like batch
        let hermes = ToolParserRegistry::get("hermes").unwrap();
        let empty_str_in = r#"<tool_call>{"name":"ping","arguments":""}</tool_call>"#;
        let batch_empty = hermes.extract_tool_calls(empty_str_in, &ToolParseOptions::default());
        assert_eq!(batch_empty.tool_calls[0].arguments, "{}");
        let (_, calls_empty, _, _, _, _) =
            collect_stream(&*hermes, empty_str_in, ToolParseOptions::default(), 1);
        assert_eq!(calls_empty, vec![("ping".into(), "{}".into())]);
    }

    #[test]
    fn test_hermes_await_close_brace_tag_in_string_and_whitespace_empty_calls() {
        let hermes = ToolParserRegistry::get("hermes").unwrap();

        // 1. Sibling nested object after arguments (`,"meta":{"z":2}}`)
        let sibling = r#"<tool_call>{"name":"foo","arguments":{"a":1},"meta":{"z":2}}</tool_call>"#;
        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*hermes, sibling, ToolParseOptions::default(), chunk_sz);
            assert_eq!(content, "");
            assert_eq!(calls, vec![("foo".into(), r#"{"a":1}"#.into())]);
        }

        // 2. `</tool_call>` inside JSON string argument (batch + 1-char + whole-chunk)
        let tag_in_str = r#"Pref <tool_call>{"name":"write","arguments":{"path":"a.txt","body":"say \"</tool_call>\" and {\"k\":1}"}}</tool_call>"#;
        let batch = hermes.extract_tool_calls(tag_in_str, &ToolParseOptions::default());
        assert_eq!(batch.content, "Pref");
        assert_eq!(batch.tool_calls.len(), 1);
        assert_eq!(batch.tool_calls[0].name, "write");
        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*hermes, tag_in_str, ToolParseOptions::default(), chunk_sz);
            assert_eq!(content.trim(), "Pref");
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, "write");
            let v: Value = serde_json::from_str(&calls[0].1).unwrap();
            assert_eq!(v["body"], r#"say "</tool_call>" and {"k":1}"#);
        }

        // 3. Whitespace `{ }` counts toward max_empty_calls identically in batch and streaming
        let empty_ws = r#"<tool_call>{"name":"a","arguments":{ }}</tool_call><tool_call>{"name":"b","arguments":{   }}</tool_call><tool_call>{"name":"c","arguments":{ }}</tool_call>"#;
        let guard_opts = ToolParseOptions {
            parallel_tool_calls: true,
            loop_guard: ToolLoopGuardConfig::from_flags(true, None, Some(2)),
        };
        let b_res = hermes.extract_tool_calls(empty_ws, &guard_opts);
        assert!(b_res.hit_loop_guard);
        assert_eq!(b_res.tool_calls.len(), 2);
        for chunk_sz in [1, usize::MAX] {
            let (_, calls, stopped, hit_guard, _, _) =
                collect_stream(&*hermes, empty_ws, guard_opts.clone(), chunk_sz);
            assert!(stopped);
            assert!(hit_guard);
            assert_eq!(calls.len(), 2);
        }
    }

    #[test]
    fn test_inkling_streaming_header_fallback_and_passthrough() {
        let ink = ToolParserRegistry::get("inkling").unwrap();

        // 1. Header-only fallback name without `"name"` inside JSON
        let hdr_only = r#"<|message_model|>bash<|content_invoke_tool_json|>{"args":{"cmd":"ls -la"}}<|end_message|>"#;
        let batch = ink.extract_tool_calls(hdr_only, &ToolParseOptions::default());
        assert_eq!(batch.content, "");
        assert_eq!(batch.tool_calls.len(), 1);
        assert_eq!(batch.tool_calls[0].name, "bash");
        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*ink, hdr_only, ToolParseOptions::default(), chunk_sz);
            assert_eq!(content, "");
            assert_eq!(calls, vec![("bash".into(), r#"{"cmd":"ls -la"}"#.into())]);
        }

        // 2. Header + `"name"` inside JSON must NOT leak `<|message_model|>bash`
        let hdr_both = r#"<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"cmd":"echo \"hi\""}}<|end_message|>"#;
        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*ink, hdr_both, ToolParseOptions::default(), chunk_sz);
            assert_eq!(content, "");
            assert_eq!(
                calls,
                vec![("bash".into(), r#"{"cmd":"echo \"hi\""}"#.into())]
            );
        }

        // 3. `<tool_call>` fallback in inkling
        let tc_fb = r#"<tool_call>{"name":"bash","arguments":{"cmd":"ls"}}</tool_call>"#;
        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*ink, tc_fb, ToolParseOptions::default(), chunk_sz);
            assert_eq!(content, "");
            assert_eq!(calls, vec![("bash".into(), r#"{"cmd":"ls"}"#.into())]);
        }

        // 4. Plain text passthrough after `<|message_model|>`
        for txt in [
            "<|message_model|><|content_text|>Hello world<|end_message|>",
            "<|message_model|>plain prose here",
        ] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*ink, txt, ToolParseOptions::default(), 1);
            assert!(calls.is_empty());
            assert_eq!(content, txt);
        }

        // 5. Chained calls separated by non-consuming `<|message_model|>`
        let chained = r#"<|message_model|>a<|content_invoke_tool_json|>{"args":{"x":1}}<|message_model|>b<|content_invoke_tool_json|>{"args":{"y":2}}<|end_message|>"#;
        let (content, calls, _, _, _, _) =
            collect_stream(&*ink, chained, ToolParseOptions::default(), 1);
        assert_eq!(content, "");
        assert_eq!(
            calls,
            vec![
                ("a".into(), r#"{"x":1}"#.into()),
                ("b".into(), r#"{"y":2}"#.into()),
            ]
        );
    }

    #[test]
    fn test_inkling_streaming_header_name_trailing_newline_parity() {
        let parser = ToolParserRegistry::get("inkling").unwrap();
        for raw in [
            "<|message_model|>bash\n<|content_invoke_tool_json|>{\"args\":{\"cmd\":\"ls\"}}<|end_message|>",
            "<|message_model|>  bash \r\n  <|content_invoke_tool_json|>{\"args\":{\"cmd\":\"pwd\"}}<|end_message|>",
        ] {
            let non_stream = parser.extract_tool_calls(raw, &ToolParseOptions::default());
            assert_eq!(non_stream.content, "");
            assert_eq!(non_stream.tool_calls.len(), 1);
            assert_eq!(non_stream.tool_calls[0].name, "bash");

            for chunk_sz in [1usize, 3, usize::MAX] {
                let (content, calls, _, _, _, _) =
                    collect_stream(&*parser, raw, ToolParseOptions::default(), chunk_sz);
                assert!(content.is_empty(), "leaked header text: {:?}", content);
                assert_eq!(calls.len(), 1, "dropped tool call for raw={:?}", raw);
                assert_eq!(calls[0].0, "bash");
                assert_eq!(calls[0].1, non_stream.tool_calls[0].arguments);
            }
        }

        // Negative: multi-word prose after newline still passes through as content without dropping text
        let prose = "<|message_model|>hello\nworld";
        let (content, calls, _, _, _, _) =
            collect_stream(&*parser, prose, ToolParseOptions::default(), 1);
        assert!(calls.is_empty());
        assert_eq!(content, prose);
    }

    #[test]
    fn test_qwen3_mistral_llama3_streaming_batch_parity() {
        // 1. qwen3 XML + JSON streaming
        let qwen3 = ToolParserRegistry::get("qwen3").unwrap();
        let q_xml = "<tool_call>\n<function=edit>\n<parameter=line>42</parameter><parameter=ok>true</parameter></function>\n</tool_call>";
        let q_json = r#"<tool_call>{"name":"ping","arguments":{"n":1}}</tool_call>"#;
        for input in [q_xml, q_json] {
            let b = qwen3.extract_tool_calls(input, &ToolParseOptions::default());
            assert_eq!(b.tool_calls.len(), 1);
            for chunk_sz in [1, usize::MAX] {
                let (content, calls, _, _, _, _) =
                    collect_stream(&*qwen3, input, ToolParseOptions::default(), chunk_sz);
                assert_eq!(content.trim(), b.content);
                assert_eq!(calls.len(), 1);
                assert_eq!(calls[0].0, b.tool_calls[0].name);
                assert_eq!(
                    serde_json::from_str::<Value>(&calls[0].1).unwrap(),
                    serde_json::from_str::<Value>(&b.tool_calls[0].arguments).unwrap()
                );
            }
        }

        // 2. mistral named, array, and chained
        let mistral = ToolParserRegistry::get("mistral").unwrap();
        let m_named = r#"[TOOL_CALLS]get_date{"tz":"UTC"}"#;
        let m_chain = r#"[TOOL_CALLS]fn1{"a":1}[TOOL_CALLS]fn2{"b":2}</s>"#;
        let m_arr = r#"[TOOL_CALLS][{"name":"weather","arguments":{"loc":"NYC"}}]"#;
        for input in [m_named, m_chain, m_arr] {
            let b = mistral.extract_tool_calls(input, &ToolParseOptions::default());
            assert!(!b.tool_calls.is_empty());
            for chunk_sz in [1, usize::MAX] {
                let (content, calls, _, _, early_starts, _) =
                    collect_stream(&*mistral, input, ToolParseOptions::default(), chunk_sz);
                assert_eq!(content.trim(), b.content);
                assert_eq!(calls.len(), b.tool_calls.len());
                assert!(early_starts >= 1);
                for (sc, bc) in calls.iter().zip(b.tool_calls.iter()) {
                    assert_eq!(sc.0, bc.name);
                    assert_eq!(
                        serde_json::from_str::<Value>(&sc.1).unwrap(),
                        serde_json::from_str::<Value>(&bc.arguments).unwrap()
                    );
                }
            }
        }

        // 3. llama3_json semicolon-separated multi-call (including ';' inside string literal)
        let llama3 = ToolParserRegistry::get("llama3_json").unwrap();
        let l_in = r#"<|python_tag|>{"name":"lookup","parameters":{"key":"a;b"}};{"name":"lookup2","parameters":{"key":"beta"}}<|eom_id|>"#;
        let lb = llama3.extract_tool_calls(l_in, &ToolParseOptions::default());
        assert_eq!(lb.tool_calls.len(), 2);
        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*llama3, l_in, ToolParseOptions::default(), chunk_sz);
            assert_eq!(content, "");
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0], ("lookup".into(), r#"{"key":"a;b"}"#.into()));
            assert_eq!(calls[1], ("lookup2".into(), r#"{"key":"beta"}"#.into()));
        }
    }

    #[test]
    fn test_qwen3_coder_glm4_coercion_multicall_and_deepseek_step_incremental() {
        // 1. qwen3_coder & glm4 primitive typing + multi-call single-chunk isolation
        let q3c = ToolParserRegistry::get("qwen3_coder").unwrap();
        let q3c_in = "<tool_call><function=edit><parameter=line>42</parameter><parameter=flag>true</parameter><parameter=nil>null</parameter><parameter=meta>{\"k\":1}</parameter></function></tool_call><tool_call><function=run><parameter=cmd>ls</parameter></function></tool_call>";
        let q3c_b = q3c.extract_tool_calls(q3c_in, &ToolParseOptions::default());
        assert_eq!(q3c_b.tool_calls.len(), 2);
        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*q3c, q3c_in, ToolParseOptions::default(), chunk_sz);
            assert_eq!(content, "");
            assert_eq!(calls.len(), 2);
            for (sc, bc) in calls.iter().zip(q3c_b.tool_calls.iter()) {
                assert_eq!(sc.0, bc.name);
                assert_eq!(
                    serde_json::from_str::<Value>(&sc.1).unwrap(),
                    serde_json::from_str::<Value>(&bc.arguments).unwrap()
                );
            }
        }

        let glm4 = ToolParserRegistry::get("glm4").unwrap();
        let glm_in = "<tool_call>search\n<arg_key>limit</arg_key><arg_value>10</arg_value><arg_key>exact</arg_key><arg_value>false</arg_value><arg_key>pat</arg_key><arg_value>foo</arg_value></tool_call><tool_call>open\n<arg_key>id</arg_key><arg_value>7</arg_value></tool_call>";
        let glm_b = glm4.extract_tool_calls(glm_in, &ToolParseOptions::default());
        assert_eq!(glm_b.tool_calls.len(), 2);
        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, _, _) =
                collect_stream(&*glm4, glm_in, ToolParseOptions::default(), chunk_sz);
            assert_eq!(content, "");
            assert_eq!(calls.len(), 2);
            for (sc, bc) in calls.iter().zip(glm_b.tool_calls.iter()) {
                assert_eq!(sc.0, bc.name);
                assert_eq!(
                    serde_json::from_str::<Value>(&sc.1).unwrap(),
                    serde_json::from_str::<Value>(&bc.arguments).unwrap()
                );
            }
        }

        // 2. deepseek_v3 & step incremental streaming + parallel_tool_calls: false + Outro preservation
        let ds = ToolParserRegistry::get("deepseek_v3").unwrap();
        let ds_in = "Intro <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>sql_exec\n```json\n{\"query\":\"SELECT 1\"}\n```<｜tool▁call▁end｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>sql_exec2\n```json\n{\"query\":\"SELECT 2\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜> Outro";
        let ds_b = ds.extract_tool_calls(ds_in, &ToolParseOptions::default());
        assert_eq!(ds_b.tool_calls.len(), 2);
        assert!(ds_b.content.contains("Intro"));
        assert!(ds_b.content.contains("Outro"));

        for chunk_sz in [1, usize::MAX] {
            let (content, calls, _, _, early_starts, _) =
                collect_stream(&*ds, ds_in, ToolParseOptions::default(), chunk_sz);
            assert!(early_starts >= 2, "expected incremental starts before finish");
            assert!(content.contains("Intro"));
            assert!(content.contains("Outro"));
            assert_eq!(calls.len(), 2);
        }

        // parallel_tool_calls: false stops mid-stream before finish()
        let single_opts = ToolParseOptions {
            parallel_tool_calls: false,
            loop_guard: ToolLoopGuardConfig::default(),
        };
        let (_, calls_single, stopped, _, early_starts, stopped_before_finish) =
            collect_stream(&*ds, ds_in, single_opts.clone(), 1);
        assert!(stopped);
        assert!(stopped_before_finish);
        assert_eq!(early_starts, 1);
        assert_eq!(calls_single.len(), 1);

        // step parser incremental
        let step = ToolParserRegistry::get("step").unwrap();
        let step_in = "<｜tool_calls_begin｜><｜tool_call_begin｜>function<｜tool_sep｜>read_doc\n<｜tool_args_begin｜>{\"id\":99}<｜tool_args_end｜><｜tool_call_end｜><｜tool_calls_end｜>Done";
        let step_b = step.extract_tool_calls(step_in, &ToolParseOptions::default());
        assert_eq!(step_b.content, "Done");
        let (sc, calls_step, _, _, early_step, _) =
            collect_stream(&*step, step_in, ToolParseOptions::default(), 1);
        assert_eq!(sc, "Done");
        assert_eq!(early_step, 1);
        assert_eq!(calls_step, vec![("read_doc".into(), r#"{"id":99}"#.into())]);
    }

    #[test]
    fn test_iter3_remediations_e1_e2_e3_e9_and_seven_parsers() {
        let opts = ToolParseOptions::default();

        // E1: StreamingStrArgs whitespace-only stringified args emit "{}" while valid padded JSON preserves content
        let ink = ToolParserRegistry::get("inkling").unwrap();
        let hermes = ToolParserRegistry::get("hermes").unwrap();
        for (parser, input) in [
            (&*ink, r#"<|content_invoke_tool_json|>{"name":"p","args":"   "}<|end_message|>"#),
            (&*ink, r#"<|content_invoke_tool_json|>{"name":"p","args":" \t\n\u0020 "}<|end_message|>"#),
            (&*hermes, r#"<tool_call>{"name":"p","arguments":"   "}</tool_call>"#),
        ] {
            let b = parser.extract_tool_calls(input, &opts);
            assert_eq!(b.tool_calls.len(), 1);
            assert_eq!(b.tool_calls[0].arguments, "{}");
            for chunk_sz in [1, usize::MAX] {
                let (c, calls, _, _, _, _) = collect_stream(parser, input, opts.clone(), chunk_sz);
                assert_eq!(c, "");
                assert_eq!(calls, vec![("p".into(), "{}".into())]);
            }
        }
        // Valid JSON with leading whitespace and internal whitespace values still decodes identically
        for input in [
            r#"<|content_invoke_tool_json|>{"name":"p","args":"   {\"a\":1}"}<|end_message|>"#,
            r#"<|content_invoke_tool_json|>{"name":"p","args":"{\"a\": \"  \"}"}<|end_message|>"#,
        ] {
            let b = ink.extract_tool_calls(input, &opts);
            for chunk_sz in [1, usize::MAX] {
                let (_, calls, _, _, _, _) = collect_stream(&*ink, input, opts.clone(), chunk_sz);
                assert_eq!(calls[0].1, b.tool_calls[0].arguments);
                let _: Value = serde_json::from_str(&calls[0].1).unwrap();
            }
        }

        // E2: qwen3 JSON fallback with </tool_call> inside string argument
        let qwen3 = ToolParserRegistry::get("qwen3").unwrap();
        let e2_in = r#"<tool_call>{"name":"write","arguments":{"body":"</tool_call>"}}</tool_call>"#;
        let e2_b = qwen3.extract_tool_calls(e2_in, &opts);
        assert_eq!(e2_b.content, "");
        assert_eq!(e2_b.tool_calls.len(), 1);
        assert_eq!(e2_b.tool_calls[0].name, "write");
        for chunk_sz in [1, usize::MAX] {
            let (c, calls, _, _, _, _) = collect_stream(&*qwen3, e2_in, opts.clone(), chunk_sz);
            assert_eq!(c, "");
            assert_eq!(calls.len(), 1);
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].1).unwrap(),
                serde_json::from_str::<Value>(&e2_b.tool_calls[0].arguments).unwrap()
            );
        }

        // Mixed JSON (containing </tool_call> in string) followed by XML call in qwen3
        let e2_mixed = r#"<tool_call>{"name":"write","arguments":{"body":"</tool_call>"}}</tool_call><tool_call><function=a><parameter=x>1</parameter></function></tool_call>"#;
        let e2_mb = qwen3.extract_tool_calls(e2_mixed, &opts);
        assert_eq!(e2_mb.tool_calls.len(), 2);
        let (_, e2_ms, _, _, _, _) = collect_stream(&*qwen3, e2_mixed, opts.clone(), 1);
        assert_eq!(e2_ms.len(), 2);

        // E3: Mistral trailing prose preservation (named, array, prefix+prose)
        let mistral = ToolParserRegistry::get("mistral").unwrap();
        for (input, exp_content) in [
            (r#"[TOOL_CALLS]get_date{"tz":"UTC"} Done checking."#, "Done checking."),
            (r#"Intro [TOOL_CALLS]get_date{"tz":"UTC"} Done."#, "Intro Done."),
            (r#"[TOOL_CALLS][{"name":"get_date","arguments":{"tz":"UTC"}}] Done."#, "Done."),
        ] {
            let b = mistral.extract_tool_calls(input, &opts);
            assert_eq!(b.tool_calls.len(), 1);
            assert_eq!(b.content, exp_content);
            for chunk_sz in [1, usize::MAX] {
                let (c, calls, _, _, _, _) = collect_stream(&*mistral, input, opts.clone(), chunk_sz);
                assert_eq!(c.trim(), b.content);
                assert_eq!(calls.len(), 1);
            }
        }

        // E9 / E9b / E9c: </function> and </tool_call> inside parameter / arg_value bodies
        let q3c = ToolParserRegistry::get("qwen3_coder").unwrap();
        let e9_in = "<tool_call><function=edit><parameter=code>fn x() { /* </function> */ }</parameter></function></tool_call>";
        let e9b_in = "<tool_call><function=edit><parameter=code>say </tool_call> ok</parameter></function></tool_call>";
        for input in [e9_in, e9b_in] {
            let b = q3c.extract_tool_calls(input, &opts);
            assert_eq!(b.content, "");
            assert_eq!(b.tool_calls.len(), 1);
            for chunk_sz in [1, usize::MAX] {
                let (c, calls, _, _, _, _) = collect_stream(&*q3c, input, opts.clone(), chunk_sz);
                assert_eq!(c, "");
                assert_eq!(calls.len(), 1);
                assert_eq!(
                    serde_json::from_str::<Value>(&calls[0].1).unwrap(),
                    serde_json::from_str::<Value>(&b.tool_calls[0].arguments).unwrap()
                );
            }
        }

        let seed = ToolParserRegistry::get("seed_oss").unwrap();
        let seed_in = "<seed:tool_call><function=edit><parameter=code>say </seed:tool_call> and </function></parameter></function></seed:tool_call>";
        let seed_b = seed.extract_tool_calls(seed_in, &opts);
        assert_eq!(seed_b.content, "");
        assert_eq!(seed_b.tool_calls.len(), 1);
        for chunk_sz in [1, usize::MAX] {
            let (c, calls, _, _, _, _) = collect_stream(&*seed, seed_in, opts.clone(), chunk_sz);
            assert_eq!(c, "");
            assert_eq!(calls.len(), 1);
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].1).unwrap(),
                serde_json::from_str::<Value>(&seed_b.tool_calls[0].arguments).unwrap()
            );
        }

        let glm4 = ToolParserRegistry::get("glm4").unwrap();
        let e9c_in = "<tool_call>edit\n<arg_key>code</arg_key><arg_value>say </tool_call> ok</arg_value></tool_call>";
        let e9c_b = glm4.extract_tool_calls(e9c_in, &opts);
        assert_eq!(e9c_b.content, "");
        assert_eq!(e9c_b.tool_calls.len(), 1);
        for chunk_sz in [1, usize::MAX] {
            let (c, calls, _, _, _, _) = collect_stream(&*glm4, e9c_in, opts.clone(), chunk_sz);
            assert_eq!(c, "");
            assert_eq!(calls.len(), 1);
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].1).unwrap(),
                serde_json::from_str::<Value>(&e9c_b.tool_calls[0].arguments).unwrap()
            );
        }

        // Remaining audited parsers: granite, internlm2, jamba, hunyuan, minimax, pythonic
        let granite = ToolParserRegistry::get("granite").unwrap();
        let gr_in = "Pre <|tool_call|>[{\"name\":\"fetch\",\"arguments\":{\"url\":\"a<|end_of_text|>b\"}}]<|end_of_text|> Post";
        assert_eq!(granite.extract_tool_calls(gr_in, &opts).tool_calls.len(), 1);
        let (gr_c, gr_s, _, _, _, _) = collect_stream(&*granite, gr_in, opts.clone(), 1);
        assert_eq!(gr_s.len(), 1);
        assert!(gr_c.contains("Pre") && gr_c.contains("Post"));

        let internlm = ToolParserRegistry::get("internlm2").unwrap();
        let il_in = "<|action_start|><|plugin|>{\"name\":\"run\",\"parameters\":{\"s\":\"<|action_end|>\"}}<|action_end|>";
        assert_eq!(internlm.extract_tool_calls(il_in, &opts).tool_calls.len(), 1);
        let (_, il_s, _, _, _, _) = collect_stream(&*internlm, il_in, opts.clone(), 1);
        assert_eq!(il_s.len(), 1);

        for name in ["jamba", "hunyuan"] {
            let p = ToolParserRegistry::get(name).unwrap();
            let j_in = "<tool_calls>[{\"name\":\"fn\",\"arguments\":{\"s\":\"</tool_calls>\"}}]</tool_calls> End";
            let jb = p.extract_tool_calls(j_in, &opts);
            assert_eq!(jb.tool_calls.len(), 1);
            assert_eq!(jb.content, "End");
            let (jc, js, _, _, _, _) = collect_stream(&*p, j_in, opts.clone(), 1);
            assert_eq!(js.len(), 1);
            assert_eq!(jc.trim(), "End");
        }

        let minimax = ToolParserRegistry::get("minimax").unwrap();
        let mm_xml = "<invoke name=\"edit\"><parameter name=\"body\">say </invoke> ok</parameter></invoke>";
        let mm_b = minimax.extract_tool_calls(mm_xml, &opts);
        assert_eq!(mm_b.tool_calls.len(), 1);
        assert!(mm_b.tool_calls[0].arguments.contains("say </invoke> ok"));

        let pythonic = ToolParserRegistry::get("pythonic").unwrap();
        let py_in = "  Intro  [deploy(env=\"prod\")]  Outro";
        let py_b = pythonic.extract_tool_calls(py_in, &opts);
        assert_eq!(py_b.tool_calls.len(), 1);
        let (py_c, py_s, _, _, _, _) = collect_stream(&*pythonic, py_in, opts.clone(), 1);
        assert_eq!(py_s.len(), 1);
        assert!(py_c.contains("Intro") && py_c.contains("Outro"));
    }

    #[test]
    fn test_iter4_minimax_xml_granite_fn_pythonic_glm4_regressions() {
        let opts = ToolParseOptions::default();
        let single_opts = ToolParseOptions {
            parallel_tool_calls: false,
            loop_guard: ToolLoopGuardConfig::default(),
        };

        // 1. MiniMax <invoke> XML streaming + batch parity (standard, nested </invoke>, multi-param, parallel=false, loop_guard, <tool_calls> JSON)
        let minimax = ToolParserRegistry::get("minimax").unwrap();
        for input in [
            r#"Intro <invoke name="search_web"><parameter name="query">spark_plug</parameter></invoke> Outro"#,
            r#"Intro <invoke name="edit"><parameter name="body">say </invoke> ok</parameter><parameter name="n">1</parameter></invoke> Outro"#,
            r#"Pre <invoke name="a"><parameter name="x">1</parameter></invoke> Mid <invoke name="b"><parameter name="y">2</parameter></invoke> Post"#,
            r#"Intro <tool_calls>[{"name":"sum","arguments":{"a":3}}]</tool_calls> Outro"#,
        ] {
            let b = minimax.extract_tool_calls(input, &opts);
            assert!(!b.tool_calls.is_empty());
            for chunk_sz in [1, 7, usize::MAX] {
                let (sc, scalls, _, _, early_starts, _) =
                    collect_stream(&*minimax, input, opts.clone(), chunk_sz);
                assert_eq!(sc, b.content, "minimax content mismatch for {:?}", input);
                assert_eq!(scalls.len(), b.tool_calls.len());
                if input.contains("<invoke ") {
                    assert!(
                        early_starts >= b.tool_calls.len(),
                        "expected early ToolCallStart for <invoke>"
                    );
                }
                for (sc_item, bc_item) in scalls.iter().zip(b.tool_calls.iter()) {
                    assert_eq!(sc_item.0, bc_item.name);
                    assert_eq!(
                        serde_json::from_str::<Value>(&sc_item.1).unwrap(),
                        serde_json::from_str::<Value>(&bc_item.arguments).unwrap()
                    );
                }
            }
        }
        // MiniMax parallel_tool_calls: false & ToolLoopGuardConfig on <invoke>
        let mm_multi = r#"<invoke name="a"><parameter name="x">1</parameter></invoke><invoke name="b"><parameter name="y">2</parameter></invoke>"#;
        let mm_single_b = minimax.extract_tool_calls(mm_multi, &single_opts);
        assert_eq!(mm_single_b.tool_calls.len(), 1);
        for chunk_sz in [1, usize::MAX] {
            let (sc, scalls, stopped, hit_guard, _, stopped_before_finish) =
                collect_stream(&*minimax, mm_multi, single_opts.clone(), chunk_sz);
            assert_eq!(sc, "");
            assert!(stopped);
            assert!(!hit_guard);
            assert!(stopped_before_finish);
            assert_eq!(scalls, vec![("a".into(), r#"{"x":"1"}"#.into())]);
        }
        let mm_empty_multi =
            r#"<invoke name="p1"></invoke><invoke name="p2"></invoke><invoke name="p3"></invoke>"#;
        let guard_opts = ToolParseOptions {
            parallel_tool_calls: true,
            loop_guard: ToolLoopGuardConfig::from_flags(true, None, Some(2)),
        };
        let mm_gb = minimax.extract_tool_calls(mm_empty_multi, &guard_opts);
        assert!(mm_gb.hit_loop_guard);
        assert_eq!(mm_gb.tool_calls.len(), 2);
        let (_, mm_gs, stopped, hit_guard, _, _) =
            collect_stream(&*minimax, mm_empty_multi, guard_opts.clone(), 1);
        assert!(stopped && hit_guard);
        assert_eq!(mm_gs.len(), 2);

        // 2. Granite <function_call> streaming + batch parity (standard, nested </function_call>, multi-call, parallel=false)
        let granite = ToolParserRegistry::get("granite").unwrap();
        for input in [
            r#"Intro <function_call>{"name":"fetch","arguments":{"url":"x"}}</function_call> Outro"#,
            r#"Intro <function_call>{"name":"edit","arguments":{"body":"say </function_call> ok"}}</function_call> Outro"#,
            r#"Intro <function_call>[{"name":"a","arguments":{"x":1}},{"name":"b","arguments":{"y":2}}]</function_call> Outro"#,
            r#"Intro <|tool_call|>[{"name":"fetch","arguments":{"url":"x"}}]<|end_of_text|> Outro"#,
        ] {
            let b = granite.extract_tool_calls(input, &opts);
            assert!(!b.tool_calls.is_empty());
            for chunk_sz in [1, 5, usize::MAX] {
                let (sc, scalls, _, _, _, _) =
                    collect_stream(&*granite, input, opts.clone(), chunk_sz);
                assert_eq!(sc, b.content, "granite content mismatch for {:?}", input);
                assert_eq!(scalls.len(), b.tool_calls.len());
                for (sc_item, bc_item) in scalls.iter().zip(b.tool_calls.iter()) {
                    assert_eq!(sc_item.0, bc_item.name);
                    assert_eq!(
                        serde_json::from_str::<Value>(&sc_item.1).unwrap(),
                        serde_json::from_str::<Value>(&bc_item.arguments).unwrap()
                    );
                }
            }
        }
        let gr_multi = r#"<function_call>{"name":"a","arguments":{"x":1}}</function_call><function_call>{"name":"b","arguments":{"y":2}}</function_call>"#;
        let gr_sb = granite.extract_tool_calls(gr_multi, &single_opts);
        assert_eq!(gr_sb.tool_calls.len(), 1);
        for chunk_sz in [1, usize::MAX] {
            let (sc, scalls, stopped, _, _, _) =
                collect_stream(&*granite, gr_multi, single_opts.clone(), chunk_sz);
            assert_eq!(sc, "");
            assert!(stopped);
            assert_eq!(scalls.len(), 1);
            assert_eq!(scalls[0].0, "a");
        }

        // 3. Pythonic: (3a) content parity, (3b) [note] prose bracket before [deploy(...)], (3c) single-quote escapes
        let pythonic = ToolParserRegistry::get("pythonic").unwrap();
        for input in [
            "Intro\n[deploy(env=\"prod\", n=3, ok=False)]\nOutro",
            "Intro [deploy(env=\"prod\", n=3, ok=False)] Outro",
            "Check [note] then [deploy(env=\"prod\")] Outro",
            "Check [unclosed then [deploy(env=\"prod\")] Outro",
            r#"[say(msg='it\'s \\ ok\nline2\t🦀')]"#,
        ] {
            let b = pythonic.extract_tool_calls(input, &opts);
            assert_eq!(b.tool_calls.len(), 1, "pythonic failed on {:?}", input);
            for chunk_sz in [1, 3, usize::MAX] {
                let (sc, scalls, _, _, _, _) =
                    collect_stream(&*pythonic, input, opts.clone(), chunk_sz);
                assert_eq!(sc, b.content, "pythonic content mismatch for {:?}", input);
                assert_eq!(scalls.len(), 1);
                assert_eq!(scalls[0].0, b.tool_calls[0].name);
                assert_eq!(
                    serde_json::from_str::<Value>(&scalls[0].1).unwrap(),
                    serde_json::from_str::<Value>(&b.tool_calls[0].arguments).unwrap()
                );
            }
        }
        let py_esc = pythonic.extract_tool_calls(r#"[say(msg='it\'s \\ ok\nline2\t🦀')]"#, &opts);
        let py_esc_v: Value = serde_json::from_str(&py_esc.tool_calls[0].arguments).unwrap();
        assert_eq!(py_esc_v["msg"], "it's \\ ok\nline2\t🦀");

        let py_note = pythonic.extract_tool_calls("Check [note] then [deploy(env=\"prod\")] Outro", &opts);
        assert_eq!(py_note.content, "Check [note] then\nOutro");
        assert_eq!(py_note.tool_calls[0].name, "deploy");

        // 4. GLM-4 JSON payload containing literal "<arg_key>" (and "</tool_call>")
        let glm4 = ToolParserRegistry::get("glm4").unwrap();
        let glm_json = r#"Pre <tool_call>{"name":"edit","arguments":{"x":"<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>"}}</tool_call> Post"#;
        let glm_b = glm4.extract_tool_calls(glm_json, &opts);
        assert_eq!(glm_b.content, "Pre  Post");
        assert_eq!(glm_b.tool_calls.len(), 1);
        assert_eq!(glm_b.tool_calls[0].name, "edit");
        let glm_v: Value = serde_json::from_str(&glm_b.tool_calls[0].arguments).unwrap();
        assert_eq!(glm_v["x"], "<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>");
        for chunk_sz in [1, 4, usize::MAX] {
            let (sc, scalls, _, _, _, _) =
                collect_stream(&*glm4, glm_json, opts.clone(), chunk_sz);
            assert_eq!(sc, glm_b.content);
            assert_eq!(scalls.len(), 1);
            assert_eq!(scalls[0].0, "edit");
            assert_eq!(
                serde_json::from_str::<Value>(&scalls[0].1).unwrap(),
                glm_v
            );
        }
    }

    #[test]
    fn test_iter5_step_and_xml_regressions() {
        let opts = ToolParseOptions::default();

        // 1. DeepSeek / Step: fullwidth `▁` args tags + nested closing markers inside JSON string args
        let step = ToolParserRegistry::get("step").unwrap();
        let step_fullwidth = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_doc\n<｜tool▁args▁begin｜>{\"id\":99}<｜tool▁args▁end｜><｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let step_nested = "Intro <｜tool_calls_begin｜><｜tool_call_begin｜>function<｜tool_sep｜>edit\n<｜tool_args_begin｜>{\"code\":\"<｜tool_args_end｜><｜tool_call_end｜><｜tool_calls_end｜>\"}<｜tool_args_end｜><｜tool_call_end｜><｜tool_call_begin｜>function<｜tool_sep｜>ping\n<｜tool_args_begin｜>{}<｜tool_args_end｜><｜tool_call_end｜><｜tool_calls_end｜> Outro";
        let step_nested_fw = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>edit\n<｜tool▁args▁begin｜>{\"code\":\"<｜tool▁args▁end｜><｜tool▁call▁end｜><｜tool▁calls▁end｜>\"}<｜tool▁args▁end｜><｜tool▁call▁end｜><｜tool▁calls▁end｜> Done";

        for (input, exp_content, exp_names) in [
            (step_fullwidth, "", vec!["read_doc"]),
            (step_nested, "Intro  Outro", vec!["edit", "ping"]),
            (step_nested_fw, "Done", vec!["edit"]),
        ] {
            let b = step.extract_tool_calls(input, &opts);
            assert_eq!(b.content, exp_content, "step batch content mismatch for {:?}", input);
            let b_names: Vec<&str> = b.tool_calls.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(b_names, exp_names);
            for c in &b.tool_calls {
                let _: Value = serde_json::from_str(&c.arguments)
                    .unwrap_or_else(|e| panic!("invalid batch JSON {}: {}", c.arguments, e));
            }
            for chunk_sz in [1, 3, usize::MAX] {
                let (sc, scalls, _, _, early_starts, _) =
                    collect_stream(&*step, input, opts.clone(), chunk_sz);
                assert_eq!(sc.trim(), b.content, "step stream content mismatch (chunk={})", chunk_sz);
                assert_eq!(scalls.len(), b.tool_calls.len());
                assert!(early_starts >= 1);
                for (sc_item, bc_item) in scalls.iter().zip(b.tool_calls.iter()) {
                    assert_eq!(sc_item.0, bc_item.name);
                    assert_eq!(
                        serde_json::from_str::<Value>(&sc_item.1).unwrap(),
                        serde_json::from_str::<Value>(&bc_item.arguments).unwrap()
                    );
                }
            }
        }
        let nested_v: Value = serde_json::from_str(
            &step.extract_tool_calls(step_nested, &opts).tool_calls[0].arguments,
        )
        .unwrap();
        assert_eq!(
            nested_v["code"],
            "<｜tool_args_end｜><｜tool_call_end｜><｜tool_calls_end｜>"
        );
        let nested_fw_v: Value = serde_json::from_str(
            &step.extract_tool_calls(step_nested_fw, &opts).tool_calls[0].arguments,
        )
        .unwrap();
        assert_eq!(
            nested_fw_v["code"],
            "<｜tool▁args▁end｜><｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        );

        // 2. XML SparkPlug parser: self-closing <read .../> / <edit .../> / <write .../> and tag-boundary prose <read_only> / <editor>
        let xml = ToolParserRegistry::get("xml").unwrap();
        let xml_selfclose = "Intro <read path=\"Cargo.toml\"/> <bash>ls</bash> Outro";
        let xml_selfclose_sp = "Intro <read path=\"a.rs\" /> <edit path=\"b.rs\"/> <write path=\"c.rs\"/> <bash>pwd</bash> Outro";
        let xml_prose_prefix = "Check <read_only> and <editor> and <writer> then <bash>ls</bash> Outro";
        let xml_prose_before_read = "Check <read_only> then <read path=\"Cargo.toml\"/> <bash>ls</bash> Outro";

        for (input, exp_content, exp_calls) in [
            (
                xml_selfclose,
                "Intro   Outro",
                vec![
                    ("read", serde_json::json!({"path": "Cargo.toml"})),
                    ("bash", serde_json::json!({"command": "ls"})),
                ],
            ),
            (
                xml_selfclose_sp,
                "Intro     Outro",
                vec![
                    ("read", serde_json::json!({"path": "a.rs"})),
                    ("edit", serde_json::json!({"path": "b.rs", "content": ""})),
                    ("write", serde_json::json!({"path": "c.rs", "content": ""})),
                    ("bash", serde_json::json!({"command": "pwd"})),
                ],
            ),
            (
                xml_prose_prefix,
                "Check <read_only> and <editor> and <writer> then  Outro",
                vec![("bash", serde_json::json!({"command": "ls"}))],
            ),
            (
                xml_prose_before_read,
                "Check <read_only> then   Outro",
                vec![
                    ("read", serde_json::json!({"path": "Cargo.toml"})),
                    ("bash", serde_json::json!({"command": "ls"})),
                ],
            ),
        ] {
            let b = xml.extract_tool_calls(input, &opts);
            assert_eq!(b.content, exp_content, "xml batch content mismatch for {:?}", input);
            assert_eq!(b.tool_calls.len(), exp_calls.len());
            for (bc, (exp_name, exp_args)) in b.tool_calls.iter().zip(exp_calls.iter()) {
                assert_eq!(&bc.name, exp_name);
                assert_eq!(&serde_json::from_str::<Value>(&bc.arguments).unwrap(), exp_args);
            }
            for chunk_sz in [1, 3, usize::MAX] {
                let (sc, scalls, _, _, _, _) =
                    collect_stream(&*xml, input, opts.clone(), chunk_sz);
                assert_eq!(sc, b.content, "xml stream content mismatch (chunk={}) for {:?}", chunk_sz, input);
                assert_eq!(scalls.len(), exp_calls.len());
                for (sc_item, (exp_name, exp_args)) in scalls.iter().zip(exp_calls.iter()) {
                    assert_eq!(&sc_item.0, exp_name);
                    assert_eq!(&serde_json::from_str::<Value>(&sc_item.1).unwrap(), exp_args);
                }
            }
        }
    }

    #[test]
    fn test_canonicalize_tool_args_json_key_order() {
        let edit_val = serde_json::json!({
            "edits": [{"newText": "fixed", "oldText": "buggy"}],
            "path": "src/main.c"
        });
        assert_eq!(
            canonicalize_tool_args_json(Some("edit"), &edit_val),
            r#"{"path":"src/main.c","edits":[{"oldText":"buggy","newText":"fixed"}]}"#
        );

        let read_val = serde_json::json!({"limit": 50, "offset": 10, "path": "a.rs"});
        assert_eq!(
            canonicalize_tool_args_json(Some("read"), &read_val),
            r#"{"path":"a.rs","offset":10,"limit":50}"#
        );

        let bash_val = serde_json::json!({"timeout": 60, "command": "cargo test"});
        assert_eq!(
            canonicalize_tool_args_json(Some("bash"), &bash_val),
            r#"{"command":"cargo test","timeout":60}"#
        );

        let write_val = serde_json::json!({"content": "hi", "path": "out.txt"});
        assert_eq!(
            canonicalize_tool_args_json(Some("write"), &write_val),
            r#"{"path":"out.txt","content":"hi"}"#
        );
    }
}
