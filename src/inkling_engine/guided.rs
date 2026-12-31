use std::collections::HashSet;
use std::sync::Arc;

use llguidance::api::{GrammarInit, ParserLimits, TopLevelGrammar};
use llguidance::{Matcher, ParserFactory};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie};

use crate::error::ApiError;
use crate::inkling_engine::runner::InklingSpecialTokens;
use crate::inkling_engine::EngineError;

/// Tool schema extracted from OpenAI Chat, OpenAI Responses, or Anthropic tool definitions (`#23`, `#25`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolSchemaDef {
    pub name: String,
    pub parameters: Value,
    pub strict: bool,
}

/// Resolved `tool_choice` mode (`#23`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolChoiceMode {
    None,
    Auto,
    Required,
    Named(String),
}

/// One structured span inside a `structural_tag` response format (`#34`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralTagItem {
    pub begin: String,
    pub schema: Value,
    pub end: String,
}

/// Full `structural_tag` specification (`#34`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuralTagSpec {
    pub structures: Vec<StructuralTagItem>,
    pub triggers: Vec<String>,
}

/// Unified guided decoding / structured output configuration (`#23`, `#25`, `#31`-`#34`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GuidedDecodingConfig {
    JsonObject,
    JsonSchema {
        name: Option<String>,
        schema: Value,
        strict: bool,
    },
    Regex(String),
    Choice(Vec<String>),
    Grammar(String),
    ToolChoice {
        mode: ToolChoiceMode,
        tools: Vec<ToolSchemaDef>,
        parallel_tool_calls: bool,
        tool_call_parser: String,
    },
    StructuralTag(StructuralTagSpec),
}

/// Special token IDs tracked by `GuidedSession` for Inkling reasoning/tool sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuidedSpecialTokens {
    pub message_model: u32,
    pub content_text: u32,
    pub content_thinking: u32,
    pub end_message: u32,
    pub content_xml: u32,
    pub content_invoke_tool_json: u32,
    pub content_invoke_tool_text: u32,
    pub model_end_sampling: u32,
    pub control_range_start: u32,
    pub control_range_end: u32,
    pub eos_tokens: [u32; 4],
    pub num_eos: usize,
}

impl Default for GuidedSpecialTokens {
    fn default() -> Self {
        let def = InklingSpecialTokens::default();
        Self {
            message_model: def.message_model,
            content_text: def.content_text,
            content_thinking: def.content_thinking,
            end_message: def.end_message,
            content_xml: def.content_xml,
            content_invoke_tool_json: def.content_invoke_tool_json,
            content_invoke_tool_text: def.content_invoke_tool_text,
            model_end_sampling: 200006,
            control_range_start: def.control_range_start,
            control_range_end: def.control_range_end,
            eos_tokens: [200006, def.end_message, 0, 0],
            num_eos: 2,
        }
    }
}

impl GuidedSpecialTokens {
    pub(crate) fn from_inkling(specials: InklingSpecialTokens, eos_ids: &[u32]) -> Self {
        let mut out = Self {
            message_model: specials.message_model,
            content_text: specials.content_text,
            content_thinking: specials.content_thinking,
            end_message: specials.end_message,
            content_xml: specials.content_xml,
            content_invoke_tool_json: specials.content_invoke_tool_json,
            content_invoke_tool_text: specials.content_invoke_tool_text,
            model_end_sampling: eos_ids.first().copied().unwrap_or(200006),
            control_range_start: specials.control_range_start,
            control_range_end: specials.control_range_end,
            eos_tokens: [0; 4],
            num_eos: 0,
        };
        for &id in eos_ids.iter().take(4) {
            out.eos_tokens[out.num_eos] = id;
            out.num_eos += 1;
        }
        if out.num_eos == 0 {
            out.eos_tokens[0] = out.model_end_sampling;
            out.num_eos = 1;
        }
        out
    }

    pub fn from_eos_slice(eos_ids: &[u32]) -> Self {
        Self::from_inkling(InklingSpecialTokens::default(), eos_ids)
    }

    pub fn eos_slice(&self) -> &[u32] {
        &self.eos_tokens[..self.num_eos.min(4)]
    }

    pub fn is_eos(&self, tok: u32) -> bool {
        self.eos_slice().contains(&tok) || tok == self.model_end_sampling
    }

    pub fn is_control_token(&self, tok: u32) -> bool {
        tok == self.message_model
            || tok == self.content_text
            || tok == self.content_thinking
            || tok == self.end_message
            || tok == self.content_xml
            || tok == self.content_invoke_tool_json
            || tok == self.content_invoke_tool_text
            || tok == self.model_end_sampling
            || (tok >= self.control_range_start && tok <= self.control_range_end)
            || self.is_eos(tok)
    }
}

fn invalid_guided_err(
    param: &str,
    code: &str,
    message: impl Into<String>,
) -> EngineError {
    EngineError::invalid_request(message)
        .with_param(param)
        .with_code(code)
}

fn is_valid_schema_type(t: &str) -> bool {
    matches!(
        t,
        "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
    )
}

fn validate_regex_llg(rx: &str, param: &str) -> Result<(), EngineError> {
    if rx.is_empty() {
        return Err(invalid_guided_err(
            param,
            "invalid_value",
            format!("Parameter '{}' must not be empty", param),
        ));
    }
    let tlg = TopLevelGrammar::from_regex(rx);
    if let Some(err) = GrammarInit::Serialized(tlg)
        .validate(None, ParserLimits::default())
        .into_error()
    {
        return Err(invalid_guided_err(
            param,
            "invalid_value",
            format!("Invalid regex in '{}': {}", param, err),
        ));
    }
    Ok(())
}

fn validate_json_schema_satisfiable_rec(
    schema: &Value,
    param: &str,
    depth: usize,
) -> Result<(), EngineError> {
    if depth > 64 {
        return Err(invalid_guided_err(
            param,
            "invalid_value",
            format!("JSON schema in '{}' exceeds maximum nesting depth", param),
        ));
    }
    match schema {
        Value::Bool(true) => return Ok(()),
        Value::Bool(false) => {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!("JSON schema in '{}' is unsatisfiable (boolean false)", param),
            ));
        }
        Value::Object(_) => {}
        _ => {
            return Err(invalid_guided_err(
                param,
                "invalid_type",
                format!("JSON schema in '{}' must be a JSON object or boolean", param),
            ));
        }
    }

    let obj = schema.as_object().unwrap();

    if let Some(tp) = obj.get("type") {
        match tp {
            Value::String(s) => {
                if !is_valid_schema_type(s) {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("Invalid JSON schema type '{}' in '{}'", s, param),
                    ));
                }
            }
            Value::Array(arr) => {
                if arr.is_empty() {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("JSON schema 'type' array in '{}' must not be empty", param),
                    ));
                }
                for item in arr {
                    let Some(s) = item.as_str() else {
                        return Err(invalid_guided_err(
                            param,
                            "invalid_type",
                            format!("JSON schema 'type' array elements in '{}' must be strings", param),
                        ));
                    };
                    if !is_valid_schema_type(s) {
                        return Err(invalid_guided_err(
                            param,
                            "invalid_value",
                            format!("Invalid JSON schema type '{}' in '{}'", s, param),
                        ));
                    }
                }
            }
            _ => {
                return Err(invalid_guided_err(
                    param,
                    "invalid_type",
                    format!("JSON schema 'type' in '{}' must be a string or array of strings", param),
                ));
            }
        }
    }

    if let Some(en) = obj.get("enum") {
        let Some(arr) = en.as_array() else {
            return Err(invalid_guided_err(
                param,
                "invalid_type",
                format!("JSON schema 'enum' in '{}' must be an array", param),
            ));
        };
        if arr.is_empty() {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!("JSON schema 'enum' in '{}' must not be empty (unsatisfiable)", param),
            ));
        }
    }

    let check_u64_bound = |key: &str| -> Result<Option<u64>, EngineError> {
        match obj.get(key) {
            None => Ok(None),
            Some(v) => {
                let Some(n) = v.as_u64() else {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("JSON schema '{}' in '{}' must be a non-negative integer", key, param),
                    ));
                };
                Ok(Some(n))
            }
        }
    };

    let min_len = check_u64_bound("minLength")?;
    let max_len = check_u64_bound("maxLength")?;
    if let (Some(lo), Some(hi)) = (min_len, max_len) {
        if lo > hi {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!(
                    "Unsatisfiable JSON schema in '{}': minLength ({}) > maxLength ({})",
                    param, lo, hi
                ),
            ));
        }
    }

    let min_items = check_u64_bound("minItems")?;
    let max_items = check_u64_bound("maxItems")?;
    if let (Some(lo), Some(hi)) = (min_items, max_items) {
        if lo > hi {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!(
                    "Unsatisfiable JSON schema in '{}': minItems ({}) > maxItems ({})",
                    param, lo, hi
                ),
            ));
        }
    }

    let min_props = check_u64_bound("minProperties")?;
    let max_props = check_u64_bound("maxProperties")?;
    if let (Some(lo), Some(hi)) = (min_props, max_props) {
        if lo > hi {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!(
                    "Unsatisfiable JSON schema in '{}': minProperties ({}) > maxProperties ({})",
                    param, lo, hi
                ),
            ));
        }
    }

    let check_f64_bound = |key: &str| -> Result<Option<f64>, EngineError> {
        match obj.get(key) {
            None => Ok(None),
            Some(Value::Number(n)) => {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if !f.is_finite() {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("JSON schema '{}' in '{}' must be finite", key, param),
                    ));
                }
                Ok(Some(f))
            }
            Some(Value::Bool(_)) if key == "exclusiveMinimum" || key == "exclusiveMaximum" => {
                Ok(None)
            }
            Some(_) => Err(invalid_guided_err(
                param,
                "invalid_type",
                format!("JSON schema '{}' in '{}' must be a number", key, param),
            )),
        }
    };

    let min_v = check_f64_bound("minimum")?;
    let max_v = check_f64_bound("maximum")?;
    let ex_min = check_f64_bound("exclusiveMinimum")?;
    let ex_max = check_f64_bound("exclusiveMaximum")?;

    if let (Some(lo), Some(hi)) = (min_v, max_v) {
        if lo > hi {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!(
                    "Unsatisfiable JSON schema in '{}': minimum ({}) > maximum ({})",
                    param, lo, hi
                ),
            ));
        }
    }
    if let (Some(lo), Some(hi)) = (ex_min, ex_max) {
        if lo >= hi {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!(
                    "Unsatisfiable JSON schema in '{}': exclusiveMinimum ({}) >= exclusiveMaximum ({})",
                    param, lo, hi
                ),
            ));
        }
    }
    if let (Some(lo), Some(hi)) = (min_v, ex_max) {
        if lo >= hi {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!(
                    "Unsatisfiable JSON schema in '{}': minimum ({}) >= exclusiveMaximum ({})",
                    param, lo, hi
                ),
            ));
        }
    }
    if let (Some(lo), Some(hi)) = (ex_min, max_v) {
        if lo >= hi {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!(
                    "Unsatisfiable JSON schema in '{}': exclusiveMinimum ({}) >= maximum ({})",
                    param, lo, hi
                ),
            ));
        }
    }

    if let Some(mult) = check_f64_bound("multipleOf")? {
        if mult <= 0.0 {
            return Err(invalid_guided_err(
                param,
                "invalid_value",
                format!("JSON schema 'multipleOf' in '{}' must be > 0", param),
            ));
        }
    }

    if let Some(pat) = obj.get("pattern") {
        let Some(pat_str) = pat.as_str() else {
            return Err(invalid_guided_err(
                param,
                "invalid_type",
                format!("JSON schema 'pattern' in '{}' must be a string", param),
            ));
        };
        validate_regex_llg(pat_str, param)?;
    }

    let has_pattern_props = obj
        .get("patternProperties")
        .and_then(|v| v.as_object())
        .is_some_and(|m| !m.is_empty());

    if obj.get("additionalProperties") == Some(&Value::Bool(false)) && !has_pattern_props {
        if let Some(req_val) = obj.get("required") {
            let Some(req_arr) = req_val.as_array() else {
                return Err(invalid_guided_err(
                    param,
                    "invalid_type",
                    format!("JSON schema 'required' in '{}' must be an array", param),
                ));
            };
            let props = obj.get("properties").and_then(|v| v.as_object());
            for req in req_arr {
                let Some(req_name) = req.as_str() else {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_type",
                        format!("JSON schema 'required' elements in '{}' must be strings", param),
                    ));
                };
                let defined = props.is_some_and(|p| p.contains_key(req_name));
                if !defined {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!(
                            "Unsatisfiable JSON schema in '{}': required property '{}' missing with additionalProperties=false",
                            param, req_name
                        ),
                    ));
                }
            }
        }
    } else if let Some(req_val) = obj.get("required") {
        let Some(req_arr) = req_val.as_array() else {
            return Err(invalid_guided_err(
                param,
                "invalid_type",
                format!("JSON schema 'required' in '{}' must be an array", param),
            ));
        };
        for req in req_arr {
            if !req.is_string() {
                return Err(invalid_guided_err(
                    param,
                    "invalid_type",
                    format!("JSON schema 'required' elements in '{}' must be strings", param),
                ));
            }
        }
    }

    if let Some(props) = obj.get("properties") {
        let Some(pmap) = props.as_object() else {
            return Err(invalid_guided_err(
                param,
                "invalid_type",
                format!("JSON schema 'properties' in '{}' must be an object", param),
            ));
        };
        for sub in pmap.values() {
            validate_json_schema_satisfiable_rec(sub, param, depth + 1)?;
        }
    }

    if let Some(pprops) = obj.get("patternProperties") {
        let Some(pmap) = pprops.as_object() else {
            return Err(invalid_guided_err(
                param,
                "invalid_type",
                format!("JSON schema 'patternProperties' in '{}' must be an object", param),
            ));
        };
        for (rx, sub) in pmap {
            validate_regex_llg(rx, param)?;
            validate_json_schema_satisfiable_rec(sub, param, depth + 1)?;
        }
    }

    if let Some(addl) = obj.get("additionalProperties") {
        if !matches!(addl, Value::Bool(_)) {
            validate_json_schema_satisfiable_rec(addl, param, depth + 1)?;
        }
    }

    if let Some(items) = obj.get("items") {
        match items {
            Value::Array(arr) => {
                for sub in arr {
                    validate_json_schema_satisfiable_rec(sub, param, depth + 1)?;
                }
            }
            other => validate_json_schema_satisfiable_rec(other, param, depth + 1)?,
        }
    }

    if let Some(prefix_items) = obj.get("prefixItems") {
        let Some(arr) = prefix_items.as_array() else {
            return Err(invalid_guided_err(
                param,
                "invalid_type",
                format!("JSON schema 'prefixItems' in '{}' must be an array", param),
            ));
        };
        for sub in arr {
            validate_json_schema_satisfiable_rec(sub, param, depth + 1)?;
        }
    }

    if let Some(contains) = obj.get("contains") {
        validate_json_schema_satisfiable_rec(contains, param, depth + 1)?;
    }

    for comb in ["anyOf", "oneOf", "allOf"] {
        if let Some(v) = obj.get(comb) {
            let Some(arr) = v.as_array() else {
                return Err(invalid_guided_err(
                    param,
                    "invalid_type",
                    format!("JSON schema '{}' in '{}' must be an array", comb, param),
                ));
            };
            if arr.is_empty() {
                return Err(invalid_guided_err(
                    param,
                    "invalid_value",
                    format!("JSON schema '{}' in '{}' must not be empty", comb, param),
                ));
            }
            for sub in arr {
                validate_json_schema_satisfiable_rec(sub, param, depth + 1)?;
            }
        }
    }

    for defs_key in ["$defs", "definitions"] {
        if let Some(defs) = obj.get(defs_key) {
            let Some(dmap) = defs.as_object() else {
                return Err(invalid_guided_err(
                    param,
                    "invalid_type",
                    format!("JSON schema '{}' in '{}' must be an object", defs_key, param),
                ));
            };
            for sub in dmap.values() {
                validate_json_schema_satisfiable_rec(sub, param, depth + 1)?;
            }
        }
    }

    Ok(())
}

pub fn validate_json_schema(schema: &Value, param: &str) -> Result<(), EngineError> {
    validate_json_schema_satisfiable_rec(schema, param, 0)?;
    let tlg = TopLevelGrammar::from_json_schema(schema.clone());
    if let Some(err) = GrammarInit::Serialized(tlg)
        .validate(None, ParserLimits::default())
        .into_error()
    {
        return Err(invalid_guided_err(
            param,
            "invalid_value",
            format!("Invalid JSON schema in '{}': {}", param, err),
        ));
    }
    Ok(())
}

fn escape_lark_regex_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for ch in s.chars() {
        match ch {
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$'
            | '/' => {
                out.push('\\');
                out.push(ch);
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

/// Build a rollback-safe `TopLevelGrammar` for `structural_tag` (`#34`).
///
/// Uses `[lazy]` + `NO_TRIGGER` (`& ~`) without `stop=` or `max_tokens=` lexemes so
/// `llguidance::Matcher::rollback()` works across speculative verification rejections.
pub fn build_structural_tag_grammar(spec: &StructuralTagSpec) -> Result<TopLevelGrammar, EngineError> {
    if spec.structures.is_empty() {
        return Err(invalid_guided_err(
            "response_format",
            "invalid_value",
            "structural_tag.structures must not be empty",
        ));
    }

    let triggers: Vec<String> = if spec.triggers.is_empty() {
        spec.structures.iter().map(|s| s.begin.clone()).collect()
    } else {
        spec.triggers.clone()
    };

    let trig_alt = triggers
        .iter()
        .map(|t| escape_lark_regex_literal(t))
        .collect::<Vec<_>>()
        .join("|");

    let mut rules = Vec::new();
    let struct_names: Vec<String> = (0..spec.structures.len())
        .map(|i| format!("struct_{}", i))
        .collect();
    rules.push(format!("start: ( {} )* tail", struct_names.join(" | ")));
    rules.push("tail: NO_TRIGGER".to_string());

    for (idx, item) in spec.structures.iter().enumerate() {
        let schema_str = serde_json::to_string(&item.schema).map_err(|e| {
            invalid_guided_err(
                "response_format",
                "invalid_value",
                format!("Failed to serialize structural_tag schema: {}", e),
            )
        })?;
        let end_lit = serde_json::to_string(&item.end).unwrap();

        // If `begin` starts with one of the configured triggers (e.g. trigger="<function=",
        // begin="<function=foo>"), split at the trigger so `NO_TRIGGER` stops at the trigger
        // and the remainder matches cleanly before `%json`.
        let matched_trig = triggers
            .iter()
            .filter(|t| !t.is_empty() && item.begin.starts_with(t.as_str()))
            .max_by_key(|t| t.len());

        if let Some(trig) = matched_trig {
            let trig_lit = serde_json::to_string(trig).unwrap();
            let suffix = &item.begin[trig.len()..];
            rules.push(format!("struct_{}_hd[lazy]: NO_TRIGGER {}", idx, trig_lit));
            if suffix.is_empty() {
                rules.push(format!(
                    "struct_{}: struct_{}_hd %json {} {}",
                    idx, idx, schema_str, end_lit
                ));
            } else {
                let suffix_lit = serde_json::to_string(suffix).unwrap();
                rules.push(format!(
                    "struct_{}: struct_{}_hd {} %json {} {}",
                    idx, idx, suffix_lit, schema_str, end_lit
                ));
            }
        } else {
            let begin_lit = serde_json::to_string(&item.begin).unwrap();
            rules.push(format!(
                "struct_{}_hd[lazy]: NO_TRIGGER {}",
                idx, begin_lit
            ));
            rules.push(format!(
                "struct_{}: struct_{}_hd %json {} {}",
                idx, idx, schema_str, end_lit
            ));
        }
    }

    rules.push(format!(
        "NO_TRIGGER: /(?s:.*)/ & ~/(?s:.*)(?:{})(?s:.*)/",
        trig_alt
    ));

    Ok(TopLevelGrammar::from_lark(rules.join("\n")))
}

fn parse_tool_defs(payload: &Value) -> Result<Vec<ToolSchemaDef>, EngineError> {
    let Some(tools_val) = payload.get("tools") else {
        return Ok(Vec::new());
    };
    if tools_val.is_null() {
        return Ok(Vec::new());
    }
    let Some(arr) = tools_val.as_array() else {
        return Err(invalid_guided_err(
            "tools",
            "invalid_type",
            "Parameter 'tools' must be an array",
        ));
    };

    let mut defs = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(invalid_guided_err(
                "tools",
                "invalid_type",
                format!("tools[{}] must be a JSON object", idx),
            ));
        };

        let (name_val, params_val, strict_val) = if let Some(fn_val) = obj.get("function") {
            let Some(fn_obj) = fn_val.as_object() else {
                return Err(invalid_guided_err(
                    "tools",
                    "invalid_type",
                    format!("tools[{}].function must be a JSON object", idx),
                ));
            };
            (
                fn_obj.get("name"),
                fn_obj.get("parameters"),
                fn_obj.get("strict").or_else(|| obj.get("strict")),
            )
        } else if obj.get("input_schema").is_some() {
            // Anthropic tool format
            (obj.get("name"), obj.get("input_schema"), obj.get("strict"))
        } else {
            // Responses API flat tool format
            let ttype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("function");
            if ttype != "function" && obj.get("name").is_none() {
                continue;
            }
            (obj.get("name"), obj.get("parameters"), obj.get("strict"))
        };

        let Some(name) = name_val.and_then(|v| v.as_str()).map(str::trim) else {
            return Err(invalid_guided_err(
                "tools",
                "invalid_value",
                format!("tools[{}] function name must be a non-empty string", idx),
            ));
        };
        if name.is_empty() {
            return Err(invalid_guided_err(
                "tools",
                "invalid_value",
                format!("tools[{}] function name must not be empty", idx),
            ));
        }

        let strict = match strict_val {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => {
                return Err(invalid_guided_err(
                    "tools",
                    "invalid_type",
                    format!("tools[{}].strict must be a boolean", idx),
                ));
            }
        };

        let parameters = match params_val {
            None | Some(Value::Null) => json!({"type": "object"}),
            Some(v) => v.clone(),
        };

        if strict {
            validate_json_schema(&parameters, "tools")?;
        } else if !parameters.is_object() && !parameters.is_boolean() {
            return Err(invalid_guided_err(
                "tools",
                "invalid_type",
                format!("tools[{}] parameters schema must be a JSON object", idx),
            ));
        }

        defs.push(ToolSchemaDef {
            name: name.to_string(),
            parameters,
            strict,
        });
    }

    Ok(defs)
}

fn parse_tool_choice_val(
    payload: &Value,
    tools: &[ToolSchemaDef],
) -> Result<Option<ToolChoiceMode>, EngineError> {
    let Some(tc) = payload.get("tool_choice") else {
        return Ok(None);
    };
    if tc.is_null() {
        return Ok(None);
    }

    match tc {
        Value::String(s) => match s.as_str() {
            "none" => Ok(Some(ToolChoiceMode::None)),
            "auto" => Ok(Some(ToolChoiceMode::Auto)),
            "required" | "any" => {
                if tools.is_empty() {
                    return Err(invalid_guided_err(
                        "tool_choice",
                        "invalid_value",
                        "Parameter 'tool_choice' is 'required' but 'tools' is empty or omitted",
                    ));
                }
                Ok(Some(ToolChoiceMode::Required))
            }
            other => Err(invalid_guided_err(
                "tool_choice",
                "invalid_value",
                format!(
                    "Invalid tool_choice '{}': expected 'none', 'auto', 'required', or a function object",
                    other
                ),
            )),
        },
        Value::Object(obj) => {
            let ttype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match ttype {
                "none" => Ok(Some(ToolChoiceMode::None)),
                "auto" => Ok(Some(ToolChoiceMode::Auto)),
                "any" | "required" => {
                    if tools.is_empty() {
                        return Err(invalid_guided_err(
                            "tool_choice",
                            "invalid_value",
                            "Parameter 'tool_choice' requires non-empty 'tools'",
                        ));
                    }
                    Ok(Some(ToolChoiceMode::Required))
                }
                "function" | "tool" => {
                    let name_opt = obj
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .or_else(|| obj.get("name").and_then(|n| n.as_str()));
                    let Some(name) = name_opt.map(str::trim).filter(|s| !s.is_empty()) else {
                        return Err(invalid_guided_err(
                            "tool_choice",
                            "invalid_value",
                            "Parameter 'tool_choice' function object must specify a non-empty 'name'",
                        ));
                    };
                    if !tools.iter().any(|t| t.name == name) {
                        return Err(invalid_guided_err(
                            "tool_choice",
                            "invalid_value",
                            format!(
                                "Parameter 'tool_choice' references unknown function '{}' not present in 'tools'",
                                name
                            ),
                        ));
                    }
                    Ok(Some(ToolChoiceMode::Named(name.to_string())))
                }
                other => Err(invalid_guided_err(
                    "tool_choice",
                    "invalid_value",
                    format!("Invalid tool_choice.type '{}'", other),
                )),
            }
        }
        _ => Err(invalid_guided_err(
            "tool_choice",
            "invalid_type",
            "Parameter 'tool_choice' must be a string or object",
        )),
    }
}

fn parse_response_format_val(
    rf: &Value,
    param: &str,
) -> Result<Option<GuidedDecodingConfig>, EngineError> {
    if rf.is_null() {
        return Ok(None);
    }
    let Some(obj) = rf.as_object() else {
        return Err(invalid_guided_err(
            param,
            "invalid_type",
            format!("Parameter '{}' must be a JSON object", param),
        ));
    };
    let Some(rf_type) = obj.get("type").and_then(|v| v.as_str()) else {
        return Err(invalid_guided_err(
            param,
            "invalid_value",
            format!("Parameter '{}.type' must be a string", param),
        ));
    };

    match rf_type {
        "text" => Ok(None),
        "json_object" => Ok(Some(GuidedDecodingConfig::JsonObject)),
        "json_schema" => {
            let (name, strict, schema_val) = if let Some(js) = obj.get("json_schema") {
                let Some(js_obj) = js.as_object() else {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_type",
                        format!("Parameter '{}.json_schema' must be a JSON object", param),
                    ));
                };
                let name = js_obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let strict = js_obj
                    .get("strict")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let Some(schema) = js_obj.get("schema") else {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("Parameter '{}.json_schema.schema' is required", param),
                    ));
                };
                (name, strict, schema.clone())
            } else if let Some(schema) = obj.get("schema") {
                // Responses API `text.format` shape: `{type: "json_schema", name, schema, strict}`
                let name = obj
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let strict = obj
                    .get("strict")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                (name, strict, schema.clone())
            } else {
                return Err(invalid_guided_err(
                    param,
                    "invalid_value",
                    format!("Parameter '{}.json_schema' is required for type 'json_schema'", param),
                ));
            };

            validate_json_schema(&schema_val, param)?;
            Ok(Some(GuidedDecodingConfig::JsonSchema {
                name,
                schema: schema_val,
                strict,
            }))
        }
        "structural_tag" => {
            let Some(structs_arr) = obj.get("structures").and_then(|v| v.as_array()) else {
                return Err(invalid_guided_err(
                    param,
                    "invalid_type",
                    format!("Parameter '{}.structures' must be a non-empty array", param),
                ));
            };
            if structs_arr.is_empty() {
                return Err(invalid_guided_err(
                    param,
                    "invalid_value",
                    format!("Parameter '{}.structures' must not be empty", param),
                ));
            }
            let mut structures = Vec::with_capacity(structs_arr.len());
            for (idx, item) in structs_arr.iter().enumerate() {
                let Some(item_obj) = item.as_object() else {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_type",
                        format!("{}.structures[{}] must be an object", param, idx),
                    ));
                };
                let Some(begin) = item_obj.get("begin").and_then(|v| v.as_str()) else {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("{}.structures[{}].begin must be a non-empty string", param, idx),
                    ));
                };
                if begin.is_empty() {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("{}.structures[{}].begin must not be empty", param, idx),
                    ));
                }
                let Some(end) = item_obj.get("end").and_then(|v| v.as_str()) else {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("{}.structures[{}].end must be a string", param, idx),
                    ));
                };
                let Some(schema) = item_obj.get("schema") else {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_value",
                        format!("{}.structures[{}].schema is required", param, idx),
                    ));
                };
                validate_json_schema(schema, param)?;
                structures.push(StructuralTagItem {
                    begin: begin.to_string(),
                    schema: schema.clone(),
                    end: end.to_string(),
                });
            }

            let triggers = match obj.get("triggers") {
                None | Some(Value::Null) => {
                    structures.iter().map(|s| s.begin.clone()).collect()
                }
                Some(Value::Array(arr)) => {
                    if arr.is_empty() {
                        return Err(invalid_guided_err(
                            param,
                            "invalid_value",
                            format!("{}.triggers must not be empty when provided", param),
                        ));
                    }
                    let mut out = Vec::with_capacity(arr.len());
                    for (idx, t) in arr.iter().enumerate() {
                        let Some(ts) = t.as_str() else {
                            return Err(invalid_guided_err(
                                param,
                                "invalid_type",
                                format!("{}.triggers[{}] must be a string", param, idx),
                            ));
                        };
                        if ts.is_empty() {
                            return Err(invalid_guided_err(
                                param,
                                "invalid_value",
                                format!("{}.triggers[{}] must not be empty", param, idx),
                            ));
                        }
                        out.push(ts.to_string());
                    }
                    out
                }
                Some(_) => {
                    return Err(invalid_guided_err(
                        param,
                        "invalid_type",
                        format!("{}.triggers must be an array of strings", param),
                    ));
                }
            };

            let spec = StructuralTagSpec {
                structures,
                triggers,
            };
            let tlg = build_structural_tag_grammar(&spec)?;
            if let Some(err) = GrammarInit::Serialized(tlg)
                .validate(None, ParserLimits::default())
                .into_error()
            {
                return Err(invalid_guided_err(
                    param,
                    "invalid_value",
                    format!("Invalid structural_tag grammar in '{}': {}", param, err),
                ));
            }

            Ok(Some(GuidedDecodingConfig::StructuralTag(spec)))
        }
        other => Err(invalid_guided_err(
            param,
            "invalid_value",
            format!(
                "Invalid {}.type '{}': expected 'text', 'json_object', 'json_schema', or 'structural_tag'",
                param, other
            ),
        )),
    }
}

/// Validate and parse all guided / structured output & tool-choice fields in a request payload.
///
/// Validates each present field independently (supporting requests that combine `response_format`,
/// `tools`, `tool_choice`, `guided_regex`, `guided_choice`, etc.) and resolves precedence cleanly.
pub fn parse_guided_config(payload: &Value) -> Result<Option<GuidedDecodingConfig>, EngineError> {
    let tools = parse_tool_defs(payload)?;
    let tool_choice = parse_tool_choice_val(payload, &tools)?;

    let rf_cfg = match payload.get("response_format") {
        Some(rf) => parse_response_format_val(rf, "response_format")?,
        None => None,
    };

    let text_format_cfg = match payload.get("text").and_then(|t| t.get("format")) {
        Some(fmt) => parse_response_format_val(fmt, "text.format")?,
        None => None,
    };

    let guided_choice_cfg = match payload.get("guided_choice") {
        None | Some(Value::Null) => None,
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                return Err(invalid_guided_err(
                    "guided_choice",
                    "invalid_value",
                    "Parameter 'guided_choice' must not be empty",
                ));
            }
            let mut choices = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let Some(s) = item.as_str() else {
                    return Err(invalid_guided_err(
                        "guided_choice",
                        "invalid_type",
                        format!("guided_choice[{}] must be a string", idx),
                    ));
                };
                choices.push(s.to_string());
            }
            let cfg = GuidedDecodingConfig::Choice(choices);
            let tlg = build_top_level_grammar(&cfg)?;
            if let Some(err) = GrammarInit::Serialized(tlg)
                .validate(None, ParserLimits::default())
                .into_error()
            {
                return Err(invalid_guided_err(
                    "guided_choice",
                    "invalid_value",
                    format!("Invalid guided_choice grammar: {}", err),
                ));
            }
            Some(cfg)
        }
        Some(_) => {
            return Err(invalid_guided_err(
                "guided_choice",
                "invalid_type",
                "Parameter 'guided_choice' must be an array of strings",
            ));
        }
    };

    let guided_regex_cfg = match payload.get("guided_regex") {
        None | Some(Value::Null) => None,
        Some(Value::String(rx)) => {
            validate_regex_llg(rx, "guided_regex")?;
            Some(GuidedDecodingConfig::Regex(rx.clone()))
        }
        Some(_) => {
            return Err(invalid_guided_err(
                "guided_regex",
                "invalid_type",
                "Parameter 'guided_regex' must be a string",
            ));
        }
    };

    let guided_grammar_cfg = match payload.get("guided_grammar") {
        None | Some(Value::Null) => None,
        Some(Value::String(g)) => {
            if g.trim().is_empty() {
                return Err(invalid_guided_err(
                    "guided_grammar",
                    "invalid_value",
                    "Parameter 'guided_grammar' must not be empty",
                ));
            }
            let tlg = TopLevelGrammar::from_lark_or_grammar_list(g).map_err(|e| {
                invalid_guided_err(
                    "guided_grammar",
                    "invalid_value",
                    format!("Invalid guided_grammar: {}", e),
                )
            })?;
            if let Some(err) = GrammarInit::Serialized(tlg)
                .validate(None, ParserLimits::default())
                .into_error()
            {
                return Err(invalid_guided_err(
                    "guided_grammar",
                    "invalid_value",
                    format!("Invalid guided_grammar: {}", err),
                ));
            }
            Some(GuidedDecodingConfig::Grammar(g.clone()))
        }
        Some(_) => {
            return Err(invalid_guided_err(
                "guided_grammar",
                "invalid_type",
                "Parameter 'guided_grammar' must be a string",
            ));
        }
    };

    let guided_json_cfg = match payload.get("guided_json") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let parsed: Value = serde_json::from_str(s).map_err(|e| {
                invalid_guided_err(
                    "guided_json",
                    "invalid_value",
                    format!("Invalid JSON in 'guided_json': {}", e),
                )
            })?;
            validate_json_schema(&parsed, "guided_json")?;
            Some(GuidedDecodingConfig::JsonSchema {
                name: None,
                schema: parsed,
                strict: true,
            })
        }
        Some(v) => {
            validate_json_schema(v, "guided_json")?;
            Some(GuidedDecodingConfig::JsonSchema {
                name: None,
                schema: v.clone(),
                strict: true,
            })
        }
    };

    let parallel_tool_calls = payload
        .get("parallel_tool_calls")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let tool_call_parser = payload
        .get("tool_call_parser")
        .and_then(|v| v.as_str())
        .unwrap_or("inkling")
        .to_string();

    let tool_cfg = match tool_choice {
        Some(mode) => Some(GuidedDecodingConfig::ToolChoice {
            mode,
            tools,
            parallel_tool_calls,
            tool_call_parser,
        }),
        None if !tools.is_empty()
            && (tools.iter().any(|t| t.strict)
                || (!parallel_tool_calls && tool_call_parser.eq_ignore_ascii_case("hermes"))) =>
        {
            Some(GuidedDecodingConfig::ToolChoice {
                mode: ToolChoiceMode::Auto,
                tools,
                parallel_tool_calls,
                tool_call_parser,
            })
        }
        None => None,
    };

    if let Some(GuidedDecodingConfig::ToolChoice {
        ref mode,
        ref tools,
        ref tool_call_parser,
        ..
    }) = tool_cfg
    {
        let args_key = if tool_call_parser.eq_ignore_ascii_case("hermes") {
            "arguments"
        } else {
            "args"
        };
        if let Some(combined_schema) = build_tool_json_schema_for_mode(mode, tools, args_key) {
            validate_json_schema(&combined_schema, "tools")?;
        }
    }

    Ok(guided_grammar_cfg
        .or(guided_regex_cfg)
        .or(guided_choice_cfg)
        .or(guided_json_cfg)
        .or(rf_cfg)
        .or(text_format_cfg)
        .or(tool_cfg))
}

pub fn validate_guided_request(payload: &Value) -> Result<Option<GuidedDecodingConfig>, ApiError> {
    validate_guided_request_with_id(payload, "")
}

pub fn validate_guided_request_with_id(
    payload: &Value,
    rid: &str,
) -> Result<Option<GuidedDecodingConfig>, ApiError> {
    parse_guided_config(payload).map_err(|e| crate::api::api_error_from_engine(&e, rid))
}

fn tool_args_schema(params: &Value) -> Value {
    match params {
        Value::Object(map) if !map.is_empty() => params.clone(),
        _ => json!({"type": "object"}),
    }
}

fn rewrite_embedded_tool_refs(
    val: &mut Value,
    tool_idx: usize,
    branch_prefix: &str,
) {
    match val {
        Value::Object(map) => {
            if let Some(Value::String(ref_str)) = map.get_mut("$ref") {
                if let Some(tail) = ref_str.strip_prefix("#/$defs/") {
                    let (name, rest) = match tail.split_once('/') {
                        Some((n, r)) => (n, Some(r)),
                        None => (tail, None),
                    };
                    if !name.is_empty() {
                        *ref_str = match rest {
                            Some(r) => format!("#/$defs/__spark_plug_t{tool_idx}_d_{name}/{r}"),
                            None => format!("#/$defs/__spark_plug_t{tool_idx}_d_{name}"),
                        };
                    }
                } else if let Some(tail) = ref_str.strip_prefix("#/definitions/") {
                    let (name, rest) = match tail.split_once('/') {
                        Some((n, r)) => (n, Some(r)),
                        None => (tail, None),
                    };
                    if !name.is_empty() {
                        *ref_str = match rest {
                            Some(r) => format!("#/$defs/__spark_plug_t{tool_idx}_l_{name}/{r}"),
                            None => format!("#/$defs/__spark_plug_t{tool_idx}_l_{name}"),
                        };
                    }
                } else if ref_str == "#" {
                    *ref_str = format!("#/{branch_prefix}");
                } else if let Some(rest) = ref_str.strip_prefix("#/") {
                    *ref_str = format!("#/{branch_prefix}/{rest}");
                }
            }
            for (k, v) in map.iter_mut() {
                if matches!(k.as_str(), "const" | "enum" | "default" | "examples") {
                    continue;
                }
                rewrite_embedded_tool_refs(v, tool_idx, branch_prefix);
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                rewrite_embedded_tool_refs(item, tool_idx, branch_prefix);
            }
        }
        _ => {}
    }
}

fn hoist_and_rewrite_tool_params(
    mut params: Value,
    tool_idx: usize,
    branch_prefix: &str,
    hoisted_defs: &mut serde_json::Map<String, Value>,
) -> Value {
    let mut local_defs: Vec<(String, Value)> = Vec::new();

    if let Some(obj) = params.as_object_mut() {
        if let Some(Value::Object(dmap)) = obj.remove("$defs") {
            for (k, v) in dmap {
                let new_key = format!("__spark_plug_t{tool_idx}_d_{k}");
                local_defs.push((new_key, v));
            }
        }
        if let Some(Value::Object(dmap)) = obj.remove("definitions") {
            for (k, v) in dmap {
                let new_key = format!("__spark_plug_t{tool_idx}_l_{k}");
                local_defs.push((new_key, v));
            }
        }
    }

    rewrite_embedded_tool_refs(&mut params, tool_idx, branch_prefix);
    for (new_key, mut def_val) in local_defs {
        rewrite_embedded_tool_refs(&mut def_val, tool_idx, branch_prefix);
        hoisted_defs.insert(new_key, def_val);
    }

    params
}

fn build_tool_json_schema_for_mode(
    mode: &ToolChoiceMode,
    tools: &[ToolSchemaDef],
    args_key: &str,
) -> Option<Value> {
    let resolved_params = |tool: &ToolSchemaDef| -> Value {
        if !tool.strict && validate_json_schema(&tool.parameters, "tools").is_err() {
            json!({"type": "object"})
        } else {
            tool_args_schema(&tool.parameters)
        }
    };
    let mut hoisted_defs = serde_json::Map::new();
    let single_schema = |tool: &ToolSchemaDef,
                         tool_idx: usize,
                         branch_prefix: &str,
                         hoisted: &mut serde_json::Map<String, Value>|
     -> Value {
        let params = hoist_and_rewrite_tool_params(
            resolved_params(tool),
            tool_idx,
            branch_prefix,
            hoisted,
        );
        json!({
            "type": "object",
            "properties": {
                "name": { "const": tool.name },
                args_key: params
            },
            "required": ["name", args_key],
            "additionalProperties": false
        })
    };
    let attach_hoisted_defs = |mut root: Value, hoisted: serde_json::Map<String, Value>| -> Value {
        if !hoisted.is_empty() {
            if let Some(obj) = root.as_object_mut() {
                obj.insert("$defs".to_string(), Value::Object(hoisted));
            }
        }
        root
    };

    match mode {
        ToolChoiceMode::None => None,
        ToolChoiceMode::Named(target) => tools
            .iter()
            .find(|t| &t.name == target)
            .map(|tool| {
                let branch_prefix = format!("properties/{args_key}");
                let s = single_schema(tool, 0, &branch_prefix, &mut hoisted_defs);
                attach_hoisted_defs(s, hoisted_defs)
            })
            .or_else(|| {
                Some(json!({
                    "type": "object",
                    "properties": {
                        "name": { "const": target },
                        args_key: { "type": "object" }
                    },
                    "required": ["name", args_key],
                    "additionalProperties": false
                }))
            }),
        ToolChoiceMode::Required => {
            if tools.is_empty() {
                None
            } else if tools.len() == 1 {
                let branch_prefix = format!("properties/{args_key}");
                let s = single_schema(&tools[0], 0, &branch_prefix, &mut hoisted_defs);
                Some(attach_hoisted_defs(s, hoisted_defs))
            } else {
                let branches: Vec<Value> = tools
                    .iter()
                    .enumerate()
                    .map(|(idx, t)| {
                        let branch_prefix = format!("anyOf/{idx}/properties/{args_key}");
                        single_schema(t, idx, &branch_prefix, &mut hoisted_defs)
                    })
                    .collect();
                Some(attach_hoisted_defs(json!({ "anyOf": branches }), hoisted_defs))
            }
        }
        ToolChoiceMode::Auto => {
            let strict_tools: Vec<&ToolSchemaDef> = tools.iter().filter(|t| t.strict).collect();
            if strict_tools.is_empty() {
                None
            } else {
                let non_strict_names: Vec<Value> = tools
                    .iter()
                    .filter(|t| !t.strict)
                    .map(|t| Value::String(t.name.clone()))
                    .collect();
                let use_any_of = strict_tools.len() + usize::from(!non_strict_names.is_empty()) > 1;
                let mut branches: Vec<Value> = strict_tools
                    .into_iter()
                    .enumerate()
                    .map(|(idx, t)| {
                        let branch_prefix = if use_any_of {
                            format!("anyOf/{idx}/properties/{args_key}")
                        } else {
                            format!("properties/{args_key}")
                        };
                        single_schema(t, idx, &branch_prefix, &mut hoisted_defs)
                    })
                    .collect();
                if !non_strict_names.is_empty() {
                    branches.push(json!({
                        "type": "object",
                        "properties": {
                            "name": { "enum": non_strict_names },
                            args_key: { "type": "object" }
                        },
                        "required": ["name", args_key]
                    }));
                }
                let root = if branches.len() == 1 {
                    branches.remove(0)
                } else {
                    json!({ "anyOf": branches })
                };
                Some(attach_hoisted_defs(root, hoisted_defs))
            }
        }
    }
}

pub fn build_top_level_grammar(config: &GuidedDecodingConfig) -> Result<TopLevelGrammar, EngineError> {
    match config {
        GuidedDecodingConfig::JsonObject => {
            Ok(TopLevelGrammar::from_json_schema(json!({"type": "object"})))
        }
        GuidedDecodingConfig::JsonSchema { schema, .. } => {
            Ok(TopLevelGrammar::from_json_schema(schema.clone()))
        }
        GuidedDecodingConfig::Regex(rx) => Ok(TopLevelGrammar::from_regex(rx)),
        GuidedDecodingConfig::Choice(choices) => {
            let alts = choices
                .iter()
                .map(|c| serde_json::to_string(c).unwrap())
                .collect::<Vec<_>>()
                .join(" | ");
            Ok(TopLevelGrammar::from_lark(format!("start: {}", alts)))
        }
        GuidedDecodingConfig::Grammar(g) => TopLevelGrammar::from_lark_or_grammar_list(g)
            .map_err(|e| invalid_guided_err("guided_grammar", "invalid_value", e.to_string())),
        GuidedDecodingConfig::StructuralTag(spec) => build_structural_tag_grammar(spec),
        GuidedDecodingConfig::ToolChoice {
            mode,
            tools,
            parallel_tool_calls,
            tool_call_parser,
        } => {
            let is_hermes = tool_call_parser.eq_ignore_ascii_case("hermes");
            if is_hermes {
                let schema = match build_tool_json_schema_for_mode(mode, tools, "arguments") {
                    Some(s) => s,
                    None if matches!(mode, ToolChoiceMode::Auto)
                        && !*parallel_tool_calls
                        && !tools.is_empty() =>
                    {
                        json!({"type": "object"})
                    }
                    None => {
                        return Ok(TopLevelGrammar::from_lark("start: /(?s:.*)/".to_string()));
                    }
                };
                let schema_str = serde_json::to_string(&schema).map_err(|e| {
                    invalid_guided_err("tools", "invalid_value", e.to_string())
                })?;
                if *parallel_tool_calls && matches!(mode, ToolChoiceMode::Required) {
                    Ok(TopLevelGrammar::from_lark(format!(
                        "start: call+\ncall: \"<tool_call>\" %json {} \"</tool_call>\"",
                        schema_str
                    )))
                } else if matches!(mode, ToolChoiceMode::Auto) {
                    if *parallel_tool_calls {
                        let spec = StructuralTagSpec {
                            structures: vec![StructuralTagItem {
                                begin: "<tool_call>".to_string(),
                                schema,
                                end: "</tool_call>".to_string(),
                            }],
                            triggers: vec!["<tool_call>".to_string()],
                        };
                        build_structural_tag_grammar(&spec)
                    } else {
                        let trig_lit = serde_json::to_string("<tool_call>").unwrap();
                        let end_lit = serde_json::to_string("</tool_call>").unwrap();
                        let trig_rx = escape_lark_regex_literal("<tool_call>");
                        let lark = format!(
                            "start: ( struct_0 )? tail\ntail: NO_TRIGGER\nstruct_0_hd[lazy]: NO_TRIGGER {}\nstruct_0: struct_0_hd %json {} {}\nNO_TRIGGER: /(?s:.*)/ & ~/(?s:.*)(?:{})(?s:.*)/",
                            trig_lit, schema_str, end_lit, trig_rx
                        );
                        Ok(TopLevelGrammar::from_lark(lark))
                    }
                } else {
                    Ok(TopLevelGrammar::from_lark(format!(
                        "start: \"<tool_call>\" %json {} \"</tool_call>\"",
                        schema_str
                    )))
                }
            } else {
                let schema = build_tool_json_schema_for_mode(mode, tools, "args")
                    .unwrap_or_else(|| json!({"type": "object"}));
                Ok(TopLevelGrammar::from_json_schema(schema))
            }
        }
    }
}

/// Build a pure-Rust mock `TokEnv` from byte words and EOS token IDs (usable in `default`-feature tests).
pub fn build_mock_tok_env(words: Vec<Vec<u8>>, eos_token_ids: &[u32]) -> TokEnv {
    let vocab_size = words.len() as u32;
    let tok_eos = eos_token_ids
        .first()
        .copied()
        .filter(|&id| id < vocab_size)
        .unwrap_or(0);
    let info = TokRxInfo::new(vocab_size, tok_eos);
    let mut trie = TokTrie::from(&info, &words);
    let valid_eos: Vec<u32> = eos_token_ids
        .iter()
        .copied()
        .filter(|&id| id < vocab_size)
        .collect();
    if valid_eos.len() > 1 {
        trie = trie.with_eos_tokens(&valid_eos);
    }
    Arc::new(ApproximateTokEnv::new(trie))
}

/// Build an exact `TokEnv` from a HuggingFace `tokenizers::Tokenizer` (`--features native`).
///
/// Explicitly sets `eos_token_ids` via `ByteTokenizer::set_eos_tokens` before `into_tok_env`
/// because `ByteTokenizer::from_tokenizer` only auto-detects legacy EOS markers.
#[cfg(feature = "native")]
pub fn build_hf_tok_env(
    tokenizer: &tokenizers::Tokenizer,
    vocab_size: usize,
    eos_token_ids: &[u32],
) -> Result<TokEnv, EngineError> {
    let mut byte_tok = toktrie_hf_tokenizers::ByteTokenizer::from_tokenizer(tokenizer.clone())
        .map_err(|e| EngineError::invalid_request(format!("failed to build ByteTokenizer: {}", e)))?;
    let tok_vocab = byte_tok.tokrx_info().vocab_size as usize;
    let valid_eos: Vec<u32> = eos_token_ids
        .iter()
        .copied()
        .filter(|&id| (id as usize) < tok_vocab)
        .collect();
    if !valid_eos.is_empty() {
        byte_tok.set_eos_tokens(&valid_eos);
    }
    let target_vocab = vocab_size.max(tok_vocab);
    byte_tok
        .into_tok_env(Some(target_vocab))
        .map_err(|e| EngineError::invalid_request(format!("failed to build TokEnv: {}", e)))
}

pub fn create_parser_factory(tok_env: &TokEnv) -> Result<ParserFactory, EngineError> {
    let mut factory = ParserFactory::new_simple(tok_env)
        .map_err(|e| EngineError::invalid_request(format!("failed to initialize ParserFactory: {}", e)))?;
    factory.quiet();
    Ok(factory)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum GuidedSectionState {
    Header,
    Thinking,
    XmlThinking,
    GuidedContent,
    FreeText,
    ToolJson,
    Done,
}

#[derive(Clone)]
struct SessionStepSnapshot {
    prev_state: GuidedSectionState,
    prev_tool_calls_completed: usize,
    prev_in_message_model: bool,
    prev_header_buf: Vec<u8>,
    prev_xml_tail: Vec<u8>,
    matcher_steps: usize,
    replaced_matcher: Option<Matcher>,
}

/// Stateful per-sequence guided decoding session (`#23`, `#25`, `#31`-`#34`).
///
/// Synchronously tracks Inkling reasoning/tool sections (`<|content_thinking|>`,
/// `<think>...</think>`, `<|message_model|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`)
/// alongside an `llguidance::Matcher` with exact `rollback(n)` support for speculative decoding.
pub struct GuidedSession {
    tok_env: TokEnv,
    config: GuidedDecodingConfig,
    vocab_size: usize,
    specials: GuidedSpecialTokens,
    matcher: Option<Matcher>,
    fresh_tool_matcher: Option<Matcher>,
    state: GuidedSectionState,
    tool_calls_completed: usize,
    in_message_model: bool,
    header_buf: Vec<u8>,
    xml_tail: Vec<u8>,
    history: Vec<SessionStepSnapshot>,
    cached_accepting: bool,
    xml_close_tokens: Vec<(u32, Vec<u8>)>,
    xml_close_tail_tokens: [Vec<(u32, Vec<u8>)>; 7],
    cached_step_mask: Option<Vec<u32>>,
}

pub type GuidedMatcher = GuidedSession;

impl Clone for GuidedSession {
    fn clone(&self) -> Self {
        Self {
            tok_env: self.tok_env.clone(),
            config: self.config.clone(),
            vocab_size: self.vocab_size,
            specials: self.specials,
            matcher: self.matcher.as_ref().map(Matcher::deep_clone),
            fresh_tool_matcher: self.fresh_tool_matcher.as_ref().map(Matcher::deep_clone),
            state: self.state.clone(),
            tool_calls_completed: self.tool_calls_completed,
            in_message_model: self.in_message_model,
            header_buf: self.header_buf.clone(),
            xml_tail: self.xml_tail.clone(),
            history: self.history.clone(),
            cached_accepting: self.cached_accepting,
            xml_close_tokens: self.xml_close_tokens.clone(),
            xml_close_tail_tokens: self.xml_close_tail_tokens.clone(),
            cached_step_mask: self.cached_step_mask.clone(),
        }
    }
}

impl GuidedSession {
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
    pub fn new(
        factory: &ParserFactory,
        config: &GuidedDecodingConfig,
        vocab_size: usize,
        start_in_text: bool,
        specials: GuidedSpecialTokens,
    ) -> Result<Self, EngineError> {
        Self::new_with_sections(factory, config, vocab_size, start_in_text, false, specials)
    }

    pub fn new_with_sections(
        factory: &ParserFactory,
        config: &GuidedDecodingConfig,
        vocab_size: usize,
        start_in_text: bool,
        start_in_thinking: bool,
        specials: GuidedSpecialTokens,
    ) -> Result<Self, EngineError> {
        let tok_env = factory.tok_env().clone();
        let has_inkling_tokens = (specials.content_invoke_tool_json as usize) < vocab_size
            && (specials.content_text as usize) < vocab_size;

        let (matcher, fresh_tool_matcher, initial_state) = match config {
            GuidedDecodingConfig::ToolChoice {
                mode,
                tools,
                parallel_tool_calls,
                tool_call_parser,
            } => {
                let use_hermes =
                    tool_call_parser.eq_ignore_ascii_case("hermes") || !has_inkling_tokens;
                if *mode == ToolChoiceMode::None {
                    (None, None, GuidedSectionState::FreeText)
                } else if use_hermes {
                    let tlg = build_top_level_grammar(config)?;
                    let parser = factory.create_parser(tlg);
                    let m = Matcher::new(parser);
                    if let Some(err) = m.get_error() {
                        return Err(invalid_guided_err("tool_choice", "invalid_value", err));
                    }
                    let is_hermes_parser = tool_call_parser.eq_ignore_ascii_case("hermes");
                    let st = if *mode == ToolChoiceMode::Auto
                        && tools.iter().all(|t| !t.strict)
                        && (*parallel_tool_calls || tools.is_empty() || !is_hermes_parser)
                    {
                        GuidedSectionState::FreeText
                    } else {
                        GuidedSectionState::GuidedContent
                    };
                    (Some(m), None, st)
                } else {
                    let has_json_constraint = !matches!(mode, ToolChoiceMode::Auto)
                        || tools.iter().any(|t| t.strict);
                    let m_opt = if has_json_constraint {
                        let tlg = build_top_level_grammar(config)?;
                        let parser = factory.create_parser(tlg);
                        let m = Matcher::new(parser);
                        if let Some(err) = m.get_error() {
                            return Err(invalid_guided_err("tool_choice", "invalid_value", err));
                        }
                        Some(m)
                    } else {
                        None
                    };
                    let fresh = m_opt.as_ref().map(|m| m.deep_clone());
                    let st = if start_in_text {
                        if matches!(mode, ToolChoiceMode::Auto) {
                            GuidedSectionState::FreeText
                        } else {
                            GuidedSectionState::Header
                        }
                    } else if start_in_thinking {
                        GuidedSectionState::Thinking
                    } else {
                        GuidedSectionState::Header
                    };
                    (m_opt, fresh, st)
                }
            }
            _ => {
                let tlg = build_top_level_grammar(config)?;
                let parser = factory.create_parser(tlg);
                let m = Matcher::new(parser);
                if let Some(err) = m.get_error() {
                    return Err(invalid_guided_err("response_format", "invalid_value", err));
                }
                let st = if start_in_text || !has_inkling_tokens {
                    GuidedSectionState::GuidedContent
                } else if start_in_thinking {
                    GuidedSectionState::Thinking
                } else {
                    GuidedSectionState::Header
                };
                (Some(m), None, st)
            }
        };

        let mut xml_close_tokens: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut xml_close_tail_tokens: [Vec<(u32, Vec<u8>)>; 7] = Default::default();
        if matches!(config, GuidedDecodingConfig::StructuralTag(_)) && matcher.is_some() {
            let trie = tok_env.tok_trie();
            let limit = vocab_size.min(trie.vocab_size());
            let close_tag = b"</think>";
            for tid in 0..limit {
                let tid_u32 = tid as u32;
                if specials.is_control_token(tid_u32) {
                    continue;
                }
                let bytes = trie.token(tid_u32);
                if let Some(pos) = bytes.windows(close_tag.len()).position(|w| w == close_tag) {
                    let suffix = &bytes[pos + close_tag.len()..];
                    if !suffix.is_empty() {
                        xml_close_tokens.push((tid_u32, suffix.to_vec()));
                    }
                }
                for p in 1..close_tag.len() {
                    let rest = &close_tag[p..];
                    if bytes.len() > rest.len() && bytes.starts_with(rest) {
                        xml_close_tail_tokens[p - 1].push((tid_u32, bytes[rest.len()..].to_vec()));
                    }
                }
            }
        }

        let mut sess = Self {
            tok_env,
            config: config.clone(),
            vocab_size,
            specials,
            matcher,
            fresh_tool_matcher,
            state: initial_state,
            tool_calls_completed: 0,
            in_message_model: false,
            header_buf: Vec::new(),
            xml_tail: Vec::new(),
            history: Vec::new(),
            cached_accepting: false,
            xml_close_tokens,
            xml_close_tail_tokens,
            cached_step_mask: None,
        };
        sess.cached_accepting = sess.compute_is_accepting_mut();
        Ok(sess)
    }

    pub fn is_accepting(&self) -> bool {
        self.cached_accepting
    }

    pub fn is_stopped(&self) -> bool {
        self.state == GuidedSectionState::Done
            || self.matcher.as_ref().is_some_and(Matcher::is_stopped)
    }

    fn compute_is_accepting_mut(&mut self) -> bool {
        match self.state {
            GuidedSectionState::Done | GuidedSectionState::FreeText => true,
            GuidedSectionState::Thinking | GuidedSectionState::XmlThinking => false,
            GuidedSectionState::Header => match &self.config {
                GuidedDecodingConfig::ToolChoice { mode, .. } => match mode {
                    ToolChoiceMode::None | ToolChoiceMode::Auto => true,
                    ToolChoiceMode::Required | ToolChoiceMode::Named(_) => {
                        self.tool_calls_completed >= 1
                    }
                },
                _ => self
                    .matcher
                    .as_mut()
                    .and_then(|m| m.is_accepting().ok())
                    .unwrap_or(false),
            },
            GuidedSectionState::GuidedContent | GuidedSectionState::ToolJson => self
                .matcher
                .as_mut()
                .and_then(|m| m.is_accepting().ok())
                .unwrap_or(false),
        }
    }

    #[inline]
    fn allow_tok(&self, out: &mut [u32], tok: u32) {
        let idx = tok as usize;
        if idx < self.vocab_size {
            let word = idx >> 5;
            if word < out.len() {
                out[word] |= 1u32 << (idx & 31);
            }
        }
    }

    #[inline]
    fn clear_tok(&self, out: &mut [u32], tok: u32) {
        let idx = tok as usize;
        if idx < self.vocab_size {
            let word = idx >> 5;
            if word < out.len() {
                out[word] &= !(1u32 << (idx & 31));
            }
        }
    }

    #[inline]
    fn fill_all_allowed(&self, out: &mut [u32]) {
        let words = self.vocab_size.div_ceil(32);
        for w in out.iter_mut().take(words) {
            *w = u32::MAX;
        }
        let rem = self.vocab_size & 31;
        if rem != 0 && words > 0 && words <= out.len() {
            out[words - 1] = (1u32 << rem) - 1;
        }
        for w in out.iter_mut().skip(words) {
            *w = 0;
        }
    }

    fn allow_eos_and_end(&self, out: &mut [u32]) {
        self.allow_tok(out, self.specials.end_message);
        self.allow_tok(out, self.specials.model_end_sampling);
        for &eos in self.specials.eos_slice() {
            self.allow_tok(out, eos);
        }
    }

    fn allow_tool_header_tokens(&self, out: &mut [u32], mode: &ToolChoiceMode, tools: &[ToolSchemaDef]) {
        let trie = self.tok_env.tok_trie();
        let candidates: Vec<&str> = match mode {
            ToolChoiceMode::Named(target) => vec![target.as_str()],
            ToolChoiceMode::Required | ToolChoiceMode::Auto => {
                tools.iter().map(|t| t.name.as_str()).collect()
            }
            ToolChoiceMode::None => Vec::new(),
        };

        let mut allowed_ids: HashSet<u32> = HashSet::new();
        let mut exact_match = false;
        for name in candidates {
            let name_bytes = name.as_bytes();
            if name_bytes == self.header_buf.as_slice() {
                exact_match = true;
            } else if name_bytes.starts_with(self.header_buf.as_slice()) {
                let rem = &name_bytes[self.header_buf.len()..];
                for tid in trie.all_prefixes(rem) {
                    allowed_ids.insert(tid);
                }
            }
        }

        for tid in allowed_ids {
            self.allow_tok(out, tid);
        }
        if exact_match {
            self.allow_tok(out, self.specials.content_invoke_tool_json);
        }
    }

    fn tool_invocation_disallowed(&self) -> bool {
        match &self.config {
            GuidedDecodingConfig::ToolChoice {
                mode,
                parallel_tool_calls,
                ..
            } => {
                *mode == ToolChoiceMode::None
                    || (!*parallel_tool_calls && self.tool_calls_completed >= 1)
            }
            _ => false,
        }
    }

    fn eos_disallowed_in_thinking(&self) -> bool {
        matches!(
            &self.config,
            GuidedDecodingConfig::ToolChoice {
                mode: ToolChoiceMode::Required | ToolChoiceMode::Named(_),
                ..
            }
        ) && self.tool_calls_completed == 0
    }

    #[inline]
    fn is_cached_allowed(&self, tok: u32) -> bool {
        let Some(ref mask) = self.cached_step_mask else {
            return false;
        };
        let idx = tok as usize;
        let word = idx >> 5;
        word < mask.len() && (mask[word] & (1u32 << (idx & 31))) != 0
    }

    fn restore_snapshot_on_err(&mut self, snap: SessionStepSnapshot) {
        self.state = snap.prev_state;
        self.tool_calls_completed = snap.prev_tool_calls_completed;
        self.in_message_model = snap.prev_in_message_model;
        self.header_buf = snap.prev_header_buf;
        self.xml_tail = snap.prev_xml_tail;
        if let Some(prev_m) = snap.replaced_matcher {
            self.matcher = Some(prev_m);
        }
    }

    fn post_close_bytes_accepted(tok_env: &TokEnv, m: &Matcher, suffix: &[u8]) -> bool {
        let mut in_think = false;
        let mut rem = suffix;
        let mut cloned: Option<Matcher> = None;
        while !rem.is_empty() {
            if !in_think {
                if let Some(tpos) = rem.windows(b"<think>".len()).position(|w| w == b"<think>") {
                    let guided_seg = &rem[..tpos];
                    if !guided_seg.is_empty() {
                        let toks = tok_env.tokenize_bytes(guided_seg);
                        let cm = cloned.get_or_insert_with(|| m.deep_clone());
                        match cm.try_consume_tokens(&toks) {
                            Ok(consumed) if consumed == toks.len() => {}
                            _ => return false,
                        }
                    }
                    in_think = true;
                    rem = &rem[tpos + b"<think>".len()..];
                } else {
                    let toks = tok_env.tokenize_bytes(rem);
                    let cm = cloned.get_or_insert_with(|| m.deep_clone());
                    return matches!(
                        cm.try_consume_tokens(&toks),
                        Ok(consumed) if consumed == toks.len()
                    );
                }
            } else if let Some(cpos) = rem
                .windows(b"</think>".len())
                .position(|w| w == b"</think>")
            {
                in_think = false;
                rem = &rem[cpos + b"</think>".len()..];
            } else {
                return true;
            }
        }
        true
    }

    fn consume_token_safe(
        matcher: &mut Option<Matcher>,
        tok: u32,
        known_allowed: bool,
        ctx: &str,
    ) -> Result<usize, EngineError> {
        let Some(ref mut m) = matcher else {
            return Ok(0);
        };
        let backup = if known_allowed {
            None
        } else {
            Some(m.deep_clone())
        };
        if let Err(e) = m.consume_token(tok) {
            if let Some(prev_m) = backup {
                *m = prev_m;
            }
            return Err(EngineError::invalid_request(format!(
                "llguidance consume_token({}) failed{}: {}",
                tok, ctx, e
            )));
        }
        Ok(1)
    }

    fn consume_bytes_with_backup(
        tok_env: &TokEnv,
        matcher: &mut Option<Matcher>,
        m_backup: &mut Option<Matcher>,
        bytes: &[u8],
        ctx: &str,
    ) -> Result<usize, EngineError> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let Some(ref mut m) = matcher else {
            return Ok(0);
        };
        if m_backup.is_none() {
            *m_backup = Some(m.deep_clone());
        }
        let seg_toks = tok_env.tokenize_bytes(bytes);
        match m.try_consume_tokens(&seg_toks) {
            Ok(consumed) if consumed == seg_toks.len() => Ok(consumed),
            Ok(consumed) => {
                if let Some(prev_m) = m_backup.take() {
                    *m = prev_m;
                }
                Err(EngineError::invalid_request(format!(
                    "llguidance rejected token {} ({}/{} consumed)",
                    ctx,
                    consumed,
                    seg_toks.len()
                )))
            }
            Err(e) => {
                if let Some(prev_m) = m_backup.take() {
                    *m = prev_m;
                }
                Err(EngineError::invalid_request(format!(
                    "llguidance try_consume_tokens failed {}: {}",
                    ctx, e
                )))
            }
        }
    }

    fn process_structural_segments(
        &mut self,
        pre_bytes: &[u8],
        post_bytes: &[u8],
        start_in_think: bool,
        mut snap: SessionStepSnapshot,
    ) -> Result<SessionStepSnapshot, EngineError> {
        let mut m_backup: Option<Matcher> = None;
        let mut total_consumed = 0usize;

        if !pre_bytes.is_empty() {
            match Self::consume_bytes_with_backup(
                &self.tok_env,
                &mut self.matcher,
                &mut m_backup,
                pre_bytes,
                "before <think>",
            ) {
                Ok(n) => total_consumed += n,
                Err(e) => {
                    self.restore_snapshot_on_err(snap);
                    return Err(e);
                }
            }
        }

        let mut in_think = start_in_think;
        let mut rem = post_bytes;
        let mut new_xml_tail = Vec::new();

        while !rem.is_empty() {
            if !in_think {
                if let Some(tpos) = rem.windows(b"<think>".len()).position(|w| w == b"<think>") {
                    let guided_seg = &rem[..tpos];
                    if !guided_seg.is_empty() {
                        match Self::consume_bytes_with_backup(
                            &self.tok_env,
                            &mut self.matcher,
                            &mut m_backup,
                            guided_seg,
                            "after </think>",
                        ) {
                            Ok(n) => total_consumed += n,
                            Err(e) => {
                                self.restore_snapshot_on_err(snap);
                                return Err(e);
                            }
                        }
                    }
                    in_think = true;
                    rem = &rem[tpos + b"<think>".len()..];
                } else {
                    match Self::consume_bytes_with_backup(
                        &self.tok_env,
                        &mut self.matcher,
                        &mut m_backup,
                        rem,
                        "after </think>",
                    ) {
                        Ok(n) => total_consumed += n,
                        Err(e) => {
                            self.restore_snapshot_on_err(snap);
                            return Err(e);
                        }
                    }
                    if matches!(self.config, GuidedDecodingConfig::StructuralTag(_)) {
                        new_xml_tail.extend_from_slice(rem);
                        if new_xml_tail.len() > 64 {
                            let drop_n = new_xml_tail.len() - 64;
                            new_xml_tail.drain(0..drop_n);
                        }
                    }
                    rem = &[];
                }
            } else if let Some(cpos) = rem
                .windows(b"</think>".len())
                .position(|w| w == b"</think>")
            {
                in_think = false;
                rem = &rem[cpos + b"</think>".len()..];
            } else {
                new_xml_tail.extend_from_slice(rem);
                if new_xml_tail.len() > 64 {
                    let drop_n = new_xml_tail.len() - 64;
                    new_xml_tail.drain(0..drop_n);
                }
                rem = &[];
            }
        }

        self.xml_tail = new_xml_tail;
        self.state = if in_think {
            GuidedSectionState::XmlThinking
        } else if self.matcher.is_some() {
            GuidedSectionState::GuidedContent
        } else {
            GuidedSectionState::FreeText
        };
        snap.matcher_steps += total_consumed;
        Ok(snap)
    }

    /// Populate `out` (`len >= ceil(vocab_size / 32)`) with allowed token bits (`1` = allowed).
    /// Returns `Ok(true)` if an active constraint restricts tokens, `Ok(false)` if unconstrained.
    pub fn compute_mask_u32(&mut self, out: &mut [u32]) -> Result<bool, EngineError> {
        let needed_words = self.vocab_size.div_ceil(32);
        if out.len() < needed_words {
            return Err(EngineError::invalid_request(format!(
                "mask buffer length {} too small for vocab_size {} (need {} u32 words)",
                out.len(),
                self.vocab_size,
                needed_words
            )));
        }

        let constrained = match self.state {
            GuidedSectionState::XmlThinking => {
                self.fill_all_allowed(out);
                let mut masked_any = false;
                if let Some(ref m) = self.matcher {
                    for (tid, suffix) in &self.xml_close_tokens {
                        if !Self::post_close_bytes_accepted(&self.tok_env, m, suffix) {
                            self.clear_tok(out, *tid);
                            masked_any = true;
                        }
                    }
                    let close_tag = b"</think>";
                    for p in 1..close_tag.len() {
                        if self.xml_tail.ends_with(&close_tag[..p]) {
                            for (tid, suffix) in &self.xml_close_tail_tokens[p - 1] {
                                if !Self::post_close_bytes_accepted(&self.tok_env, m, suffix) {
                                    self.clear_tok(out, *tid);
                                    masked_any = true;
                                }
                            }
                        }
                    }
                }
                masked_any
            }
            GuidedSectionState::Thinking => {
                self.fill_all_allowed(out);
                let mut constrained = false;
                if self.tool_invocation_disallowed() {
                    self.clear_tok(out, self.specials.content_invoke_tool_json);
                    self.clear_tok(out, self.specials.content_invoke_tool_text);
                    constrained = true;
                }
                if self.eos_disallowed_in_thinking() {
                    for &eos in self.specials.eos_slice() {
                        if eos != self.specials.end_message {
                            self.clear_tok(out, eos);
                        }
                    }
                    if self.specials.model_end_sampling != self.specials.end_message {
                        self.clear_tok(out, self.specials.model_end_sampling);
                    }
                    self.clear_tok(out, self.specials.content_text);
                    constrained = true;
                }
                constrained
            }
            GuidedSectionState::FreeText => {
                self.fill_all_allowed(out);
                if self.tool_invocation_disallowed() {
                    self.clear_tok(out, self.specials.content_invoke_tool_json);
                    self.clear_tok(out, self.specials.content_invoke_tool_text);
                    true
                } else {
                    false
                }
            }
            GuidedSectionState::Done => {
                out.fill(0);
                self.allow_eos_and_end(out);
                true
            }
            GuidedSectionState::Header => {
                out.fill(0);
                if self.header_buf.is_empty() {
                    self.allow_tok(out, self.specials.message_model);
                    self.allow_tok(out, self.specials.content_thinking);
                }

                match &self.config {
                    GuidedDecodingConfig::ToolChoice {
                        mode,
                        tools,
                        parallel_tool_calls,
                        ..
                    } => {
                        match mode {
                            ToolChoiceMode::None => {
                                if self.header_buf.is_empty() {
                                    self.allow_tok(out, self.specials.content_text);
                                    self.allow_eos_and_end(out);
                                }
                            }
                            ToolChoiceMode::Auto => {
                                if self.header_buf.is_empty() {
                                    self.allow_tok(out, self.specials.content_text);
                                    if !self.in_message_model || self.tool_calls_completed >= 1 {
                                        self.allow_eos_and_end(out);
                                    }
                                }
                                if self.tool_calls_completed == 0 || *parallel_tool_calls {
                                    self.allow_tool_header_tokens(out, mode, tools);
                                }
                            }
                            ToolChoiceMode::Required | ToolChoiceMode::Named(_) => {
                                if self.tool_calls_completed == 0 || *parallel_tool_calls {
                                    self.allow_tool_header_tokens(out, mode, tools);
                                }
                                if self.header_buf.is_empty() && self.tool_calls_completed >= 1 {
                                    self.allow_tok(out, self.specials.content_text);
                                    self.allow_eos_and_end(out);
                                }
                            }
                        }
                    }
                    _ => {
                        if self.header_buf.is_empty() {
                            if !self.in_message_model {
                                // Also allow `<think>` token or prefix if StructuralTag
                                if matches!(self.config, GuidedDecodingConfig::StructuralTag(_)) {
                                    if let Some(tid) = self.tok_env.tok_trie().token_id(b"<think>")
                                    {
                                        self.allow_tok(out, tid);
                                    }
                                }
                            }
                            self.allow_tok(out, self.specials.content_text);
                        }
                    }
                }
                true
            }
            GuidedSectionState::GuidedContent | GuidedSectionState::ToolJson => {
                if let Some(ref mut m) = self.matcher {
                    if m.is_stopped() {
                        out.fill(0);
                        self.allow_eos_and_end(out);
                    } else {
                        let vob = m.compute_mask().map_err(|e| {
                            EngineError::invalid_request(format!(
                                "llguidance compute_mask failed: {}",
                                e
                            ))
                        })?;
                        let src = vob.as_slice();
                        let copy_n = src.len().min(out.len());
                        out[..copy_n].copy_from_slice(&src[..copy_n]);
                        if copy_n < out.len() {
                            out[copy_n..].fill(0);
                        }
                        if m.is_accepting().unwrap_or(false) {
                            self.allow_eos_and_end(out);
                        }
                    }
                    true
                } else {
                    self.fill_all_allowed(out);
                    if self.state == GuidedSectionState::ToolJson {
                        self.clear_tok(out, self.specials.content_text);
                        self.clear_tok(out, self.specials.content_thinking);
                        self.clear_tok(out, self.specials.content_invoke_tool_json);
                        self.clear_tok(out, self.specials.content_invoke_tool_text);
                        true
                    } else {
                        false
                    }
                }
            }
        };

        self.cached_step_mask = Some(out[..needed_words].to_vec());
        Ok(constrained)
    }

    pub fn commit_token(&mut self, tok: u32) -> Result<(), EngineError> {
        let known_allowed = self.is_cached_allowed(tok);
        self.cached_step_mask = None;

        let mut snap = SessionStepSnapshot {
            prev_state: self.state.clone(),
            prev_tool_calls_completed: self.tool_calls_completed,
            prev_in_message_model: self.in_message_model,
            prev_header_buf: self.header_buf.clone(),
            prev_xml_tail: self.xml_tail.clone(),
            matcher_steps: 0,
            replaced_matcher: None,
        };

        let tok_bytes = self.tok_env.tok_trie().token(tok).to_vec();

        match self.state.clone() {
            GuidedSectionState::Header => {
                if tok == self.specials.message_model {
                    self.in_message_model = true;
                    self.header_buf.clear();
                } else if tok == self.specials.content_thinking {
                    self.state = GuidedSectionState::Thinking;
                    self.header_buf.clear();
                } else if tok == self.specials.content_text {
                    self.header_buf.clear();
                    self.state = match &self.config {
                        GuidedDecodingConfig::ToolChoice { .. } => GuidedSectionState::FreeText,
                        _ => GuidedSectionState::GuidedContent,
                    };
                } else if tok == self.specials.content_invoke_tool_json {
                    if !self.tool_invocation_disallowed()
                        && (matches!(self.config, GuidedDecodingConfig::ToolChoice { .. })
                            || self.matcher.is_some())
                    {
                        self.header_buf.clear();
                        self.state = GuidedSectionState::ToolJson;
                    }
                } else if self.specials.is_eos(tok) || tok == self.specials.end_message {
                    self.header_buf.clear();
                    self.state = GuidedSectionState::Done;
                } else if matches!(self.config, GuidedDecodingConfig::ToolChoice { .. }) {
                    self.header_buf.extend_from_slice(&tok_bytes);
                } else if matches!(self.config, GuidedDecodingConfig::StructuralTag(_)) {
                    self.xml_tail.extend_from_slice(&tok_bytes);
                    if self.xml_tail.len() > 64 {
                        let drop_n = self.xml_tail.len() - 64;
                        self.xml_tail.drain(0..drop_n);
                    }
                    if self.xml_tail.ends_with(b"<think>") {
                        self.state = GuidedSectionState::XmlThinking;
                        self.xml_tail.clear();
                    }
                }
            }
            GuidedSectionState::Thinking => {
                if tok == self.specials.end_message {
                    self.state = GuidedSectionState::Header;
                    self.in_message_model = false;
                    self.header_buf.clear();
                } else if tok == self.specials.content_text {
                    if self.eos_disallowed_in_thinking() {
                        return Err(invalid_guided_err(
                            "tool_choice",
                            "invalid_value",
                            "content_text token is disallowed during thinking before a required tool call is completed",
                        ));
                    }
                    self.state = match &self.config {
                        GuidedDecodingConfig::ToolChoice { .. } => GuidedSectionState::FreeText,
                        _ => GuidedSectionState::GuidedContent,
                    };
                } else if tok == self.specials.content_invoke_tool_json {
                    if !self.tool_invocation_disallowed()
                        && (matches!(self.config, GuidedDecodingConfig::ToolChoice { .. })
                            || self.matcher.is_some())
                    {
                        self.state = GuidedSectionState::ToolJson;
                    }
                } else if self.specials.is_eos(tok) {
                    if self.eos_disallowed_in_thinking() {
                        return Err(invalid_guided_err(
                            "tool_choice",
                            "invalid_value",
                            "EOS token is disallowed during thinking before a required tool call is completed",
                        ));
                    }
                    self.state = GuidedSectionState::Done;
                }
            }
            GuidedSectionState::XmlThinking => {
                self.xml_tail.extend_from_slice(&tok_bytes);
                if let Some(pos) = self
                    .xml_tail
                    .windows(b"</think>".len())
                    .position(|w| w == b"</think>")
                {
                    let end_pos = pos + b"</think>".len();
                    let suffix = self.xml_tail[end_pos..].to_vec();
                    self.xml_tail.clear();
                    snap = self.process_structural_segments(&[], &suffix, false, snap)?;
                } else if self.xml_tail.len() > 64 {
                    let drop_n = self.xml_tail.len() - 64;
                    self.xml_tail.drain(0..drop_n);
                }
            }
            GuidedSectionState::FreeText => {
                if tok == self.specials.end_message {
                    self.state = GuidedSectionState::Header;
                    self.in_message_model = false;
                    self.header_buf.clear();
                } else if tok == self.specials.content_invoke_tool_json {
                    if !self.tool_invocation_disallowed()
                        && (matches!(self.config, GuidedDecodingConfig::ToolChoice { .. })
                            || self.matcher.is_some())
                    {
                        self.state = GuidedSectionState::ToolJson;
                    }
                } else if self.specials.is_eos(tok) {
                    self.state = GuidedSectionState::Done;
                }
            }
            GuidedSectionState::ToolJson => {
                if tok == self.specials.end_message {
                    self.tool_calls_completed += 1;
                    if let Some(ref fresh) = self.fresh_tool_matcher {
                        let prev = self.matcher.replace(fresh.deep_clone());
                        snap.replaced_matcher = prev;
                    }
                    self.state = GuidedSectionState::Header;
                    self.in_message_model = false;
                    self.header_buf.clear();
                } else if self.specials.is_eos(tok) {
                    self.tool_calls_completed += 1;
                    self.state = GuidedSectionState::Done;
                } else {
                    match Self::consume_token_safe(
                        &mut self.matcher,
                        tok,
                        known_allowed,
                        " in ToolJson",
                    ) {
                        Ok(steps) => snap.matcher_steps += steps,
                        Err(e) => {
                            self.restore_snapshot_on_err(snap);
                            return Err(e);
                        }
                    }
                }
            }
            GuidedSectionState::GuidedContent => {
                if tok == self.specials.end_message || self.specials.is_eos(tok) {
                    let can_finish = self
                        .matcher
                        .as_mut()
                        .and_then(|m| m.is_accepting().ok())
                        .unwrap_or(true);
                    if can_finish {
                        self.state = GuidedSectionState::Done;
                    } else {
                        match Self::consume_token_safe(&mut self.matcher, tok, known_allowed, "") {
                            Ok(steps) => snap.matcher_steps += steps,
                            Err(e) => {
                                self.restore_snapshot_on_err(snap);
                                return Err(e);
                            }
                        }
                    }
                } else {
                    // Reasoning-aware `<think>` detection for structural_tag (#34),
                    // supporting merged `pre<think>post` and boundary-spanning `<thin` + `k>post`.
                    if matches!(self.config, GuidedDecodingConfig::StructuralTag(_)) {
                        let prev_tail_len = self.xml_tail.len();
                        self.xml_tail.extend_from_slice(&tok_bytes);
                        if let Some(open_pos) = self
                            .xml_tail
                            .windows(b"<think>".len())
                            .position(|w| w == b"<think>")
                        {
                            let (pre_len_in_tok, post_start_in_tok) = if open_pos >= prev_tail_len {
                                let open_in_tok = open_pos - prev_tail_len;
                                (open_in_tok, open_in_tok + b"<think>".len())
                            } else {
                                let tag_end_in_tok = open_pos + b"<think>".len() - prev_tail_len;
                                (tag_end_in_tok, tag_end_in_tok)
                            };
                            snap = self.process_structural_segments(
                                &tok_bytes[..pre_len_in_tok],
                                &tok_bytes[post_start_in_tok..],
                                true,
                                snap,
                            )?;
                            self.history.push(snap);
                            self.cached_accepting = self.compute_is_accepting_mut();
                            return Ok(());
                        }
                        if self.xml_tail.len() > 64 {
                            let drop_n = self.xml_tail.len() - 64;
                            self.xml_tail.drain(0..drop_n);
                        }
                    }

                    match Self::consume_token_safe(&mut self.matcher, tok, known_allowed, "") {
                        Ok(steps) => snap.matcher_steps += steps,
                        Err(e) => {
                            self.restore_snapshot_on_err(snap);
                            return Err(e);
                        }
                    }
                }
            }
            GuidedSectionState::Done => {}
        }

        self.history.push(snap);
        self.cached_accepting = self.compute_is_accepting_mut();
        Ok(())
    }

    pub fn rollback(&mut self, n: usize) -> Result<(), EngineError> {
        if n > self.history.len() {
            return Err(EngineError::invalid_request(format!(
                "cannot rollback {} tokens: only {} committed",
                n,
                self.history.len()
            )));
        }
        self.cached_step_mask = None;
        let mut matcher_steps = 0usize;
        for _ in 0..n {
            let frame = self.history.pop().unwrap();
            self.state = frame.prev_state;
            self.tool_calls_completed = frame.prev_tool_calls_completed;
            self.in_message_model = frame.prev_in_message_model;
            self.header_buf = frame.prev_header_buf;
            self.xml_tail = frame.prev_xml_tail;
            if let Some(prev_m) = frame.replaced_matcher {
                self.matcher = Some(prev_m);
                matcher_steps = 0;
            } else {
                matcher_steps += frame.matcher_steps;
            }
        }
        if matcher_steps > 0 {
            if let Some(ref mut m) = self.matcher {
                m.rollback(matcher_steps).map_err(|e| {
                    EngineError::invalid_request(format!(
                        "llguidance rollback({}) failed: {}",
                        matcher_steps, e
                    ))
                })?;
            }
        }
        self.cached_accepting = self.compute_is_accepting_mut();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ascii_mock_env() -> (TokEnv, GuidedSpecialTokens) {
        let mut words: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        // Add special tokens starting at 128
        let msg_model = words.len() as u32;
        words.push(b"\xFF<|message_model|>".to_vec());
        let cnt_text = words.len() as u32;
        words.push(b"\xFF<|content_text|>".to_vec());
        let cnt_think = words.len() as u32;
        words.push(b"\xFF<|content_thinking|>".to_vec());
        let end_msg = words.len() as u32;
        words.push(b"\xFF<|end_message|>".to_vec());
        let cnt_xml = words.len() as u32;
        words.push(b"\xFF<|content_xml|>".to_vec());
        let cnt_tool_json = words.len() as u32;
        words.push(b"\xFF<|content_invoke_tool_json|>".to_vec());
        let cnt_tool_text = words.len() as u32;
        words.push(b"\xFF<|content_invoke_tool_text|>".to_vec());
        let eos = words.len() as u32;
        words.push(b"\xFF<|content_model_end_sampling|>".to_vec());

        let specials = GuidedSpecialTokens {
            message_model: msg_model,
            content_text: cnt_text,
            content_thinking: cnt_think,
            end_message: end_msg,
            content_xml: cnt_xml,
            content_invoke_tool_json: cnt_tool_json,
            content_invoke_tool_text: cnt_tool_text,
            model_end_sampling: eos,
            control_range_start: u32::MAX,
            control_range_end: 0,
            eos_tokens: [eos, end_msg, 0, 0],
            num_eos: 2,
        };
        let env = build_mock_tok_env(words, &[eos, end_msg]);
        (env, specials)
    }

    fn is_bit_set(mask: &[u32], tok: u32) -> bool {
        let idx = tok as usize;
        (mask[idx >> 5] & (1u32 << (idx & 31))) != 0
    }

    #[test]
    fn test_validation_catches_bad_schemas_regex_choice_tool_choice_and_structural_tag() {
        let bad_cases = vec![
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bad", "strict": true, "schema": {"type": "bogus_type"}}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "unsat", "strict": true, "schema": {"type": "string", "minLength": 10, "maxLength": 2}}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "unsat_items", "strict": true, "schema": {"type": "array", "minItems": 5, "maxItems": 2}}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "unsat_props", "strict": true, "schema": {"type": "object", "minProperties": 4, "maxProperties": 1}}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "unsat_num", "strict": true, "schema": {"type": "number", "minimum": 10, "maximum": 5}}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "unsat_ex", "strict": true, "schema": {"type": "number", "exclusiveMinimum": 5, "exclusiveMaximum": 5}}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "empty_enum", "strict": true, "schema": {"enum": []}}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bad_pat", "strict": true, "schema": {"type": "string", "pattern": "[unclosed("}}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "false_schema", "strict": true, "schema": false}
                }
            }),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "missing_req",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "properties": {"a": {"type": "string"}},
                            "required": ["missing_key"],
                            "additionalProperties": false
                        }
                    }
                }
            }),
            json!({"guided_regex": "[unclosed("}),
            json!({"guided_choice": []}),
            json!({"guided_grammar": "not valid lark :::: ["}),
            json!({"response_format": {"type": "xml_unknown"}}),
            json!({"response_format": {"type": "structural_tag", "structures": "not_a_list"}}),
            json!({"response_format": {"type": "structural_tag", "structures": []}}),
            json!({"response_format": {"type": "structural_tag", "structures": [{"begin": "", "end": "</j>", "schema": {"type": "object"}}]}}),
            json!({"response_format": {"type": "structural_tag", "structures": [{"begin": "<j>", "end": 123, "schema": {"type": "object"}}]}}),
            json!({"tool_choice": "bogus"}),
            json!({"tool_choice": "required"}),
            json!({
                "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
                "tool_choice": {"type": "function", "function": {"name": "missing_fn"}}
            }),
            json!({
                "tools": [{"type": "function", "function": {"name": "bad_fn", "strict": true, "parameters": {"type": "invalid_schema_type"}}}]
            }),
            json!({
                "tools": [{"type": "function", "name": "flat_bad", "strict": true, "parameters": {"type": "string", "minLength": 5, "maxLength": 1}}]
            }),
        ];

        for (i, payload) in bad_cases.iter().enumerate() {
            let res = parse_guided_config(payload);
            assert!(res.is_err(), "case {} unexpectedly succeeded: {}", i, payload);
            let api_err = validate_guided_request(payload).unwrap_err();
            assert_eq!(api_err.status, axum::http::StatusCode::BAD_REQUEST);
        }
    }

    #[test]
    fn test_multi_field_guided_request_accepted_like_fa09_forwarding() {
        let payload = json!({
            "model": "thinkingmachines/Inkling-2-Mini",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "out",
                    "strict": true,
                    "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
                }
            },
            "tools": [
                {"type": "function", "function": {"name": "fn1", "parameters": {"type": "object"}}}
            ],
            "tool_choice": "auto",
            "guided_regex": "[A-Z]+",
            "guided_choice": ["YES", "NO"]
        });
        let cfg = validate_guided_request(&payload).unwrap().unwrap();
        assert_eq!(cfg, GuidedDecodingConfig::Regex("[A-Z]+".to_string()));
    }

    #[test]
    fn test_guided_session_json_schema_thinking_and_rollback() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let cfg = GuidedDecodingConfig::JsonSchema {
            name: Some("pair".to_string()),
            schema: json!({
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": false
            }),
            strict: true,
        };

        // Start in Header (start_in_text = false), allowing thinking before JSON!
        let mut sess = GuidedSession::new(&factory, &cfg, vocab_size, false, specials).unwrap();
        assert!(!sess.is_accepting());
        assert!(sess.compute_mask_u32(&mut mask).unwrap());
        assert!(is_bit_set(&mask, specials.content_thinking));
        assert!(is_bit_set(&mask, specials.content_text));
        assert!(!is_bit_set(&mask, b'{' as u32));

        // Enter thinking: unconstrained!
        sess.commit_token(specials.message_model).unwrap();
        sess.commit_token(specials.content_thinking).unwrap();
        assert!(!sess.compute_mask_u32(&mut mask).unwrap());
        assert!(is_bit_set(&mask, b'z' as u32));
        for b in b"let me think" {
            sess.commit_token(*b as u32).unwrap();
        }
        sess.commit_token(specials.end_message).unwrap();

        // Enter content_text -> GuidedContent!
        sess.commit_token(specials.message_model).unwrap();
        sess.commit_token(specials.content_text).unwrap();
        assert!(sess.compute_mask_u32(&mut mask).unwrap());
        assert!(is_bit_set(&mask, b'{' as u32));
        assert!(!is_bit_set(&mask, b'z' as u32));

        // Feed `{"ok":true`
        for b in br#"{"ok":true"# {
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(!sess.is_accepting());

        // Feed `}` -> now accepting!
        sess.commit_token(b'}' as u32).unwrap();
        assert!(sess.is_accepting());
        assert!(sess.compute_mask_u32(&mut mask).unwrap());
        assert!(is_bit_set(&mask, specials.end_message));

        // Rollback 5 tokens (`true}`), verify no longer accepting and can branch to `false}`
        sess.rollback(5).unwrap();
        assert!(!sess.is_accepting());
        for b in br#"false}"# {
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(sess.is_accepting());
    }

    #[test]
    fn test_guided_session_regex_choice_grammar_and_structural_tag() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        // 1. guided_choice (#33)
        let choice_cfg = GuidedDecodingConfig::Choice(vec!["alpha".into(), "beta".into()]);
        let mut sess = GuidedSession::new(&factory, &choice_cfg, vocab_size, true, specials).unwrap();
        sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, b'a' as u32));
        assert!(is_bit_set(&mask, b'b' as u32));
        assert!(!is_bit_set(&mask, b'c' as u32));
        for b in b"alpha" {
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(sess.is_accepting());

        // 2. guided_regex (#33)
        let rx_cfg = GuidedDecodingConfig::Regex("[A-Z]{2}-[0-9]{2}".into());
        let mut rx_sess = GuidedSession::new(&factory, &rx_cfg, vocab_size, true, specials).unwrap();
        for b in b"AB-12" {
            rx_sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            rx_sess.commit_token(*b as u32).unwrap();
        }
        assert!(rx_sess.is_accepting());

        // 3. guided_grammar (#33)
        let g_cfg = GuidedDecodingConfig::Grammar(r#"start: "YES" | "NO""#.into());
        let mut g_sess = GuidedSession::new(&factory, &g_cfg, vocab_size, true, specials).unwrap();
        for b in b"NO" {
            g_sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            g_sess.commit_token(*b as u32).unwrap();
        }
        assert!(g_sess.is_accepting());

        // 4. structural_tag (#34) with unconstrained <think>...</think> + rollback
        let st_cfg = GuidedDecodingConfig::StructuralTag(StructuralTagSpec {
            structures: vec![StructuralTagItem {
                begin: "<json>".to_string(),
                schema: json!({
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                    "additionalProperties": false
                }),
                end: "</json>".to_string(),
            }],
            triggers: vec!["<json>".to_string()],
        });
        let mut st_sess = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        // `<think>ignored <json>bad</think>` should NOT trigger JSON constraint!
        for b in b"<think>ignored <json>bad</think>" {
            st_sess.commit_token(*b as u32).unwrap();
        }
        // Now outside thinking, emit free text + `<json>{"n":7}</json>`
        for b in br#"Answer: <json>{"n":7}</json>"# {
            st_sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32), "byte '{}' disallowed", *b as char);
            st_sess.commit_token(*b as u32).unwrap();
        }
        assert!(st_sess.is_accepting());

        // Rollback inside `<json>` span and verify invalid JSON char `x` is rejected!
        st_sess.rollback(9).unwrap(); // rollback `7}</json>`
        st_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, b'9' as u32));
        assert!(!is_bit_set(&mask, b'x' as u32));
    }

    #[test]
    fn test_guided_session_tool_choice_named_required_none_and_rollback() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let tools = vec![ToolSchemaDef {
            name: "read_file".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }),
            strict: true,
        }];

        // 1. Named tool_choice (#23, #25)
        let named_cfg = GuidedDecodingConfig::ToolChoice {
            mode: ToolChoiceMode::Named("read_file".into()),
            tools: tools.clone(),
            parallel_tool_calls: true,
            tool_call_parser: "inkling".into(),
        };
        let mut sess = GuidedSession::new(&factory, &named_cfg, vocab_size, false, specials).unwrap();
        assert!(!sess.is_accepting());
        sess.compute_mask_u32(&mut mask).unwrap();
        assert!(!is_bit_set(&mask, specials.content_text));
        assert!(is_bit_set(&mask, b'r' as u32));
        assert!(!is_bit_set(&mask, b'w' as u32));

        sess.commit_token(specials.message_model).unwrap();
        for b in b"read_file" {
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            sess.commit_token(*b as u32).unwrap();
        }
        sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, specials.content_invoke_tool_json));
        sess.commit_token(specials.content_invoke_tool_json).unwrap();

        for b in br#"{"name":"read_file","args":{"path":"a.rs"}}"# {
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(sess.is_accepting());
        sess.commit_token(specials.end_message).unwrap();
        // After 1 completed tool call, Header allows EOS/text OR a 2nd parallel call
        assert!(sess.is_accepting());

        // Rollback across `<|end_message|>` boundary and verify ToolJson state restores cleanly
        sess.rollback(2).unwrap(); // rollback `<|end_message|>` + `}`
        assert!(!sess.is_accepting());
        sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, b'}' as u32));
        sess.commit_token(b'}' as u32).unwrap();
        assert!(sess.is_accepting());

        // 2. tool_choice = "none" bans tool invocation tokens
        let none_cfg = GuidedDecodingConfig::ToolChoice {
            mode: ToolChoiceMode::None,
            tools,
            parallel_tool_calls: true,
            tool_call_parser: "inkling".into(),
        };
        let mut none_sess = GuidedSession::new(&factory, &none_cfg, vocab_size, true, specials).unwrap();
        assert!(none_sess.compute_mask_u32(&mut mask).unwrap());
        assert!(!is_bit_set(&mask, specials.content_invoke_tool_json));
        assert!(!is_bit_set(&mask, specials.content_invoke_tool_text));
        assert!(is_bit_set(&mask, b'h' as u32));
    }

    #[cfg(feature = "native")]
    #[test]
    fn test_build_hf_tok_env_with_byte_level_bpe_and_set_eos() {
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
        use tokenizers::models::bpe::{Vocab, BPE};
        use tokenizers::pre_tokenizers::byte_level::ByteLevel;
        use tokenizers::{AddedToken, Tokenizer};

        let mut vocab = Vocab::default();
        // Minimal byte-level vocab for ASCII printable + special tokens
        for b in 32u8..=126u8 {
            let s = if b == b' ' {
                "Ġ".to_string()
            } else {
                (b as char).to_string()
            };
            vocab.insert(s, vocab.len() as u32);
        }
        let bpe = BPE::builder().vocab_and_merges(vocab, vec![]).build().unwrap();
        let mut tok = Tokenizer::new(bpe);
        tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
        tok.with_decoder(Some(ByteLevelDecoder::new(false, true, true)));
        tok.add_special_tokens(&[
            AddedToken::from("<|message_model|>", true),
            AddedToken::from("<|content_text|>", true),
            AddedToken::from("<|content_thinking|>", true),
            AddedToken::from("<|end_message|>", true),
            AddedToken::from("<|content_model_end_sampling|>", true),
        ]);

        let eos_id = tok.token_to_id("<|content_model_end_sampling|>").unwrap();
        let end_msg_id = tok.token_to_id("<|end_message|>").unwrap();
        let env = build_hf_tok_env(&tok, tok.get_vocab_size(true), &[eos_id, end_msg_id]).unwrap();
        assert_eq!(env.tok_trie().eos_token(), eos_id);
        assert!(env.tok_trie().eos_tokens().contains(&end_msg_id));

        let factory = create_parser_factory(&env).unwrap();
        let cfg = GuidedDecodingConfig::JsonObject;
        let specials = GuidedSpecialTokens {
            message_model: tok.token_to_id("<|message_model|>").unwrap(),
            content_text: tok.token_to_id("<|content_text|>").unwrap(),
            content_thinking: tok.token_to_id("<|content_thinking|>").unwrap(),
            end_message: end_msg_id,
            content_xml: end_msg_id,
            content_invoke_tool_json: end_msg_id,
            content_invoke_tool_text: end_msg_id,
            model_end_sampling: eos_id,
            control_range_start: u32::MAX,
            control_range_end: 0,
            eos_tokens: [eos_id, end_msg_id, 0, 0],
            num_eos: 2,
        };
        let mut sess =
            GuidedSession::new(&factory, &cfg, env.tok_trie().vocab_size(), true, specials).unwrap();
        let mut mask = vec![0u32; env.tok_trie().vocab_size().div_ceil(32)];
        sess.compute_mask_u32(&mut mask).unwrap();
        let lbrace = tok.token_to_id("{").unwrap();
        assert!(is_bit_set(&mask, lbrace));
        sess.commit_token(lbrace).unwrap();
        let rbrace = tok.token_to_id("}").unwrap();
        sess.commit_token(rbrace).unwrap();
        assert!(sess.is_accepting());
    }

    #[test]
    fn test_xml_thinking_merged_closing_token_suffix_and_rollback() {
        let mut words: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        let msg_model = words.len() as u32;
        words.push(b"\xFF<|message_model|>".to_vec());
        let cnt_text = words.len() as u32;
        words.push(b"\xFF<|content_text|>".to_vec());
        let cnt_think = words.len() as u32;
        words.push(b"\xFF<|content_thinking|>".to_vec());
        let end_msg = words.len() as u32;
        words.push(b"\xFF<|end_message|>".to_vec());
        let cnt_xml = words.len() as u32;
        words.push(b"\xFF<|content_xml|>".to_vec());
        let cnt_tool_json = words.len() as u32;
        words.push(b"\xFF<|content_invoke_tool_json|>".to_vec());
        let cnt_tool_text = words.len() as u32;
        words.push(b"\xFF<|content_invoke_tool_text|>".to_vec());
        let eos = words.len() as u32;
        words.push(b"\xFF<|content_model_end_sampling|>".to_vec());
        let merged_close_json = words.len() as u32;
        words.push(b"</think><json>".to_vec());

        let specials = GuidedSpecialTokens {
            message_model: msg_model,
            content_text: cnt_text,
            content_thinking: cnt_think,
            end_message: end_msg,
            content_xml: cnt_xml,
            content_invoke_tool_json: cnt_tool_json,
            content_invoke_tool_text: cnt_tool_text,
            model_end_sampling: eos,
            control_range_start: u32::MAX,
            control_range_end: 0,
            eos_tokens: [eos, end_msg, 0, 0],
            num_eos: 2,
        };
        let env = build_mock_tok_env(words, &[eos, end_msg]);
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let st_cfg = GuidedDecodingConfig::StructuralTag(StructuralTagSpec {
            structures: vec![StructuralTagItem {
                begin: "<json>".to_string(),
                schema: json!({
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                    "additionalProperties": false
                }),
                end: "</json>".to_string(),
            }],
            triggers: vec!["<json>".to_string()],
        });

        let mut sess = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        for b in b"<think>reasoning" {
            sess.commit_token(*b as u32).unwrap();
        }
        assert_eq!(sess.state, GuidedSectionState::XmlThinking);
        assert!(!sess.is_accepting());

        // Emit single merged token `</think><json>`: must enter GuidedContent and consume `<json>`.
        sess.commit_token(merged_close_json).unwrap();
        assert_eq!(sess.state, GuidedSectionState::GuidedContent);
        assert!(sess.compute_mask_u32(&mut mask).unwrap());
        assert!(is_bit_set(&mask, b'{' as u32));
        assert!(!is_bit_set(&mask, b'a' as u32));

        // Invalid payload `{"n":"WRONG"}</json>` must be rejected by bitmask (`"` for string value disallowed).
        for b in br#"{"n":"# {
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            sess.commit_token(*b as u32).unwrap();
        }
        sess.compute_mask_u32(&mut mask).unwrap();
        assert!(
            !is_bit_set(&mask, b'"' as u32),
            "integer field n must reject string quote"
        );

        // Rollback across `{"n":` (5) + merged `</think><json>` (1) = 6 tokens back to XmlThinking.
        sess.rollback(6).unwrap();
        assert_eq!(sess.state, GuidedSectionState::XmlThinking);
        assert!(!sess.is_accepting());
        assert!(!sess.compute_mask_u32(&mut mask).unwrap());

        // Recommit merged `</think><json>` + valid `{"n":1}</json>` -> accepted!
        sess.commit_token(merged_close_json).unwrap();
        for b in br#"{"n":1}</json>"# {
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(
                is_bit_set(&mask, *b as u32),
                "valid byte '{}' unexpectedly masked",
                *b as char
            );
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(sess.is_accepting());

        // Also verify direct commit_token of invalid `"` on a fresh session errors cleanly.
        let mut err_sess = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        for b in b"<think>reasoning" {
            err_sess.commit_token(*b as u32).unwrap();
        }
        err_sess.commit_token(merged_close_json).unwrap();
        for b in br#"{"n":"# {
            err_sess.commit_token(*b as u32).unwrap();
        }
        assert!(err_sess.commit_token(b'"' as u32).is_err());
    }

    #[test]
    fn test_nonstrict_tool_with_invalid_schema_and_required_tool_choice() {
        let payload = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "a",
                    "strict": false,
                    "parameters": {"type": "bogus"}
                }
            }],
            "tool_choice": "required"
        });
        let cfg = validate_guided_request(&payload)
            .expect("strict:false with bogus schema should validate at HTTP layer")
            .unwrap();

        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let mut sess = GuidedSession::new(&factory, &cfg, vocab_size, false, specials).unwrap();
        assert!(!sess.is_accepting());

        sess.commit_token(specials.message_model).unwrap();
        sess.commit_token(b'a' as u32).unwrap();
        sess.commit_token(specials.content_invoke_tool_json).unwrap();

        // Still enforces tool_choice="required" JSON object envelope & object args!
        for b in br#"{"name":"a","args":"# {
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            sess.commit_token(*b as u32).unwrap();
        }
        sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, b'{' as u32));
        assert!(!is_bit_set(&mask, b'1' as u32));

        for b in br#"{"k":1}}"# {
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(sess.is_accepting());

        // strict:true with bogus schema still fails HTTP validation 400.
        let strict_bad = json!({
            "tools": [{
                "type": "function",
                "function": {"name": "a", "strict": true, "parameters": {"type": "bogus"}}
            }],
            "tool_choice": "required"
        });
        assert!(validate_guided_request(&strict_bad).is_err());

        // strict:false with a VALID schema still enforces that schema under tool_choice="required".
        let valid_nonstrict = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "a",
                    "strict": false,
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                        "required": ["x"],
                        "additionalProperties": false
                    }
                }
            }],
            "tool_choice": "required"
        });
        let valid_cfg = validate_guided_request(&valid_nonstrict).unwrap().unwrap();
        let mut valid_sess =
            GuidedSession::new(&factory, &valid_cfg, vocab_size, false, specials).unwrap();
        valid_sess.commit_token(specials.message_model).unwrap();
        valid_sess.commit_token(b'a' as u32).unwrap();
        valid_sess.commit_token(specials.content_invoke_tool_json).unwrap();
        for b in br#"{"name":"a","args":{"x":"# {
            valid_sess.commit_token(*b as u32).unwrap();
        }
        valid_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(!is_bit_set(&mask, b'"' as u32));
    }

    #[test]
    fn test_tool_choice_header_partial_name_and_parallel_false_gating() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let tools = vec![ToolSchemaDef {
            name: "read_file".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }),
            strict: true,
        }];

        // [2C] Partial tool name in Header must disallow content_text, content_thinking, message_model, EOS.
        let auto_cfg = GuidedDecodingConfig::ToolChoice {
            mode: ToolChoiceMode::Auto,
            tools: tools.clone(),
            parallel_tool_calls: true,
            tool_call_parser: "inkling".into(),
        };
        let mut auto_sess =
            GuidedSession::new(&factory, &auto_cfg, vocab_size, false, specials).unwrap();
        auto_sess.commit_token(specials.message_model).unwrap();
        // Before tool name bytes, content_text IS allowed.
        auto_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, specials.content_text));
        assert!(is_bit_set(&mask, specials.content_thinking));

        for b in b"read_" {
            auto_sess.commit_token(*b as u32).unwrap();
            auto_sess.compute_mask_u32(&mut mask).unwrap();
            assert!(!is_bit_set(&mask, specials.content_text));
            assert!(!is_bit_set(&mask, specials.content_thinking));
            assert!(!is_bit_set(&mask, specials.message_model));
            assert!(!is_bit_set(&mask, specials.end_message));
            assert!(!is_bit_set(&mask, specials.model_end_sampling));
        }

        // [2D] parallel_tool_calls: false disallows 2nd tool call from Header, FreeText, and Thinking.
        let req_seq_cfg = GuidedDecodingConfig::ToolChoice {
            mode: ToolChoiceMode::Required,
            tools,
            parallel_tool_calls: false,
            tool_call_parser: "inkling".into(),
        };
        let mut seq_sess =
            GuidedSession::new(&factory, &req_seq_cfg, vocab_size, false, specials).unwrap();
        seq_sess.commit_token(specials.message_model).unwrap();
        for b in b"read_file" {
            seq_sess.commit_token(*b as u32).unwrap();
        }
        seq_sess.commit_token(specials.content_invoke_tool_json).unwrap();
        for b in br#"{"name":"read_file","args":{"path":"x"}}"# {
            seq_sess.commit_token(*b as u32).unwrap();
        }
        seq_sess.commit_token(specials.end_message).unwrap();
        assert_eq!(seq_sess.tool_calls_completed, 1);

        // Header after 1 completed call with parallel_tool_calls=false disallows new tool name.
        seq_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(!is_bit_set(&mask, b'r' as u32));
        assert!(is_bit_set(&mask, specials.content_text));
        assert!(is_bit_set(&mask, specials.content_thinking));

        // FreeText after 1 completed call with parallel_tool_calls=false disallows invoke tokens & transition.
        seq_sess.commit_token(specials.content_text).unwrap();
        assert_eq!(seq_sess.state, GuidedSectionState::FreeText);
        assert!(seq_sess.compute_mask_u32(&mut mask).unwrap());
        assert!(!is_bit_set(&mask, specials.content_invoke_tool_json));
        assert!(!is_bit_set(&mask, specials.content_invoke_tool_text));
        seq_sess
            .commit_token(specials.content_invoke_tool_json)
            .unwrap();
        assert_eq!(seq_sess.state, GuidedSectionState::FreeText);

        // Thinking after 1 completed call with parallel_tool_calls=false disallows invoke tokens & transition.
        seq_sess.commit_token(specials.end_message).unwrap();
        seq_sess.commit_token(specials.content_thinking).unwrap();
        assert_eq!(seq_sess.state, GuidedSectionState::Thinking);
        assert!(seq_sess.compute_mask_u32(&mut mask).unwrap());
        assert!(!is_bit_set(&mask, specials.content_invoke_tool_json));
        assert!(!is_bit_set(&mask, specials.content_invoke_tool_text));
        seq_sess
            .commit_token(specials.content_invoke_tool_json)
            .unwrap();
        assert_eq!(seq_sess.state, GuidedSectionState::Thinking);
    }

    #[test]
    fn test_eos_in_thinking_and_nonstrict_auto_tool_json() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        // 1. EOS inside Thinking transitions to Done & rollback restores Thinking.
        let mut sess = GuidedSession::new(
            &factory,
            &GuidedDecodingConfig::JsonObject,
            vocab_size,
            false,
            specials,
        )
        .unwrap();
        sess.commit_token(specials.content_thinking).unwrap();
        sess.commit_token(b'h' as u32).unwrap();
        assert!(!sess.is_stopped());
        assert!(!sess.is_accepting());
        sess.commit_token(specials.model_end_sampling).unwrap();
        assert_eq!(sess.state, GuidedSectionState::Done);
        assert!(sess.is_stopped());
        assert!(sess.is_accepting());

        sess.rollback(1).unwrap();
        assert_eq!(sess.state, GuidedSectionState::Thinking);
        assert!(!sess.is_stopped());
        assert!(!sess.is_accepting());

        // end_message inside Thinking still returns to Header (not Done).
        sess.commit_token(specials.end_message).unwrap();
        assert_eq!(sess.state, GuidedSectionState::Header);

        // 2. Non-strict Auto tool invocation enters ToolJson (not Thinking), masks control tokens,
        //    tracks tool_calls_completed on <|end_message|> and EOS, and gates parallel_tool_calls=false.
        let nonstrict_auto = GuidedDecodingConfig::ToolChoice {
            mode: ToolChoiceMode::Auto,
            tools: vec![ToolSchemaDef {
                name: "read_file".to_string(),
                parameters: json!({"type": "object"}),
                strict: false,
            }],
            parallel_tool_calls: false,
            tool_call_parser: "inkling".into(),
        };
        let mut auto_sess =
            GuidedSession::new(&factory, &nonstrict_auto, vocab_size, false, specials).unwrap();
        assert!(auto_sess.matcher.is_none());
        auto_sess.commit_token(specials.message_model).unwrap();
        for b in b"read_file" {
            auto_sess.commit_token(*b as u32).unwrap();
        }
        auto_sess
            .commit_token(specials.content_invoke_tool_json)
            .unwrap();
        assert_eq!(auto_sess.state, GuidedSectionState::ToolJson);
        assert!(!auto_sess.is_accepting());

        assert!(auto_sess.compute_mask_u32(&mut mask).unwrap());
        assert!(is_bit_set(&mask, b'{' as u32));
        assert!(!is_bit_set(&mask, specials.content_text));
        assert!(!is_bit_set(&mask, specials.content_thinking));
        assert!(!is_bit_set(&mask, specials.content_invoke_tool_json));
        assert!(!is_bit_set(&mask, specials.content_invoke_tool_text));

        for b in br#"{"name":"read_file","args":{}}"# {
            auto_sess.commit_token(*b as u32).unwrap();
        }
        auto_sess.commit_token(specials.end_message).unwrap();
        assert_eq!(auto_sess.state, GuidedSectionState::Header);
        assert_eq!(auto_sess.tool_calls_completed, 1);
        assert!(auto_sess.is_accepting());

        // Parallel=false Auto must disallow starting a 2nd tool from Header.
        auto_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(!is_bit_set(&mask, b'r' as u32));
    }

    #[test]
    fn test_tool_schemas_with_defs_definitions_and_internal_refs() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let defs_schema = json!({
            "type": "object",
            "$defs": {
                "Sub": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "required": ["count"],
                    "additionalProperties": false
                }
            },
            "properties": {
                "sub": {"$ref": "#/$defs/Sub"}
            },
            "required": ["sub"],
            "additionalProperties": false
        });

        let definitions_schema = json!({
            "type": "object",
            "definitions": {
                "Item": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "label": {"type": "string"}
                    },
                    "required": ["id"],
                    "additionalProperties": false
                }
            },
            "properties": {
                "item": {"$ref": "#/definitions/Item"},
                "only_id": {"$ref": "#/definitions/Item/properties/id"}
            },
            "required": ["item"],
            "additionalProperties": false
        });

        let root_rel_schema = json!({
            "type": "object",
            "properties": {
                "first": {"type": "integer"},
                "second": {"$ref": "#/properties/first"}
            },
            "required": ["first", "second"],
            "additionalProperties": false
        });

        // 1. $defs/$ref across strict=true/false and Required (single & multi), Named, Auto
        for strict in [true, false] {
            for tool_choice in [
                json!("required"),
                json!({"type": "function", "function": {"name": "fn_a"}}),
                json!("auto"),
            ] {
                let single_payload = json!({
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "fn_a",
                            "strict": strict,
                            "parameters": defs_schema.clone()
                        }
                    }],
                    "tool_choice": tool_choice.clone()
                });
                let cfg = validate_guided_request(&single_payload)
                    .expect("single tool with $defs/$ref must pass HTTP validation")
                    .unwrap();
                let mut sess =
                    GuidedSession::new(&factory, &cfg, vocab_size, false, specials).unwrap();

                // Exercise schema enforcement when tool_choice != Auto or strict=true
                if strict || tool_choice != json!("auto") {
                    sess.commit_token(specials.message_model).unwrap();
                    for b in b"fn_a" {
                        sess.commit_token(*b as u32).unwrap();
                    }
                    sess.commit_token(specials.content_invoke_tool_json).unwrap();
                    for b in br#"{"name":"fn_a","args":{"sub":{"count":"# {
                        sess.compute_mask_u32(&mut mask).unwrap();
                        assert!(is_bit_set(&mask, *b as u32));
                        sess.commit_token(*b as u32).unwrap();
                    }
                    // `count` is integer, so string quote must be masked out!
                    sess.compute_mask_u32(&mut mask).unwrap();
                    assert!(!is_bit_set(&mask, b'"' as u32));
                    assert!(is_bit_set(&mask, b'5' as u32));
                    for b in br#"5}}}"# {
                        sess.commit_token(*b as u32).unwrap();
                    }
                    assert!(sess.is_accepting());
                }
            }

            // Multi-tool Required + Auto (strict + non-strict mixed) with $defs + definitions + root-rel #/properties
            let multi_payload = json!({
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "fn_defs",
                            "strict": strict,
                            "parameters": defs_schema.clone()
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "fn_legacy",
                            "strict": true,
                            "parameters": definitions_schema.clone()
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "fn_rel",
                            "strict": true,
                            "parameters": root_rel_schema.clone()
                        }
                    }
                ],
                "tool_choice": "required"
            });
            let multi_cfg = validate_guided_request(&multi_payload).unwrap().unwrap();
            let mut multi_sess =
                GuidedSession::new(&factory, &multi_cfg, vocab_size, false, specials).unwrap();
            multi_sess.commit_token(specials.message_model).unwrap();
            for b in b"fn_legacy" {
                multi_sess.commit_token(*b as u32).unwrap();
            }
            multi_sess
                .commit_token(specials.content_invoke_tool_json)
                .unwrap();
            for b in br#"{"name":"fn_legacy","args":{"item":{"id":1},"only_id":"# {
                multi_sess.compute_mask_u32(&mut mask).unwrap();
                assert!(is_bit_set(&mask, *b as u32));
                multi_sess.commit_token(*b as u32).unwrap();
            }
            multi_sess.compute_mask_u32(&mut mask).unwrap();
            assert!(!is_bit_set(&mask, b'"' as u32));
            for b in br#"2}}"# {
                multi_sess.commit_token(*b as u32).unwrap();
            }
            assert!(multi_sess.is_accepting());

            // Also verify Auto with 1 strict ($defs) + 1 non-strict (uses anyOf)
            let auto_mix_payload = json!({
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "fn_rel",
                            "strict": true,
                            "parameters": root_rel_schema.clone()
                        }
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "fn_loose",
                            "strict": false,
                            "parameters": {"type": "object"}
                        }
                    }
                ],
                "tool_choice": "auto"
            });
            let auto_cfg = validate_guided_request(&auto_mix_payload).unwrap().unwrap();
            let mut auto_sess =
                GuidedSession::new(&factory, &auto_cfg, vocab_size, false, specials).unwrap();
            auto_sess.commit_token(specials.message_model).unwrap();
            for b in b"fn_rel" {
                auto_sess.commit_token(*b as u32).unwrap();
            }
            auto_sess
                .commit_token(specials.content_invoke_tool_json)
                .unwrap();
            for b in br#"{"name":"fn_rel","args":{"first":3,"second":"# {
                auto_sess.commit_token(*b as u32).unwrap();
            }
            auto_sess.compute_mask_u32(&mut mask).unwrap();
            assert!(!is_bit_set(&mask, b'"' as u32));
            for b in br#"4}}"# {
                auto_sess.commit_token(*b as u32).unwrap();
            }
            assert!(auto_sess.is_accepting());
        }

        // Unresolvable $ref with strict=true fails HTTP validation 400
        let broken_strict = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "broken",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/Missing"}}
                    }
                }
            }],
            "tool_choice": "required"
        });
        assert!(validate_guided_request(&broken_strict).is_err());
    }

    #[test]
    fn test_xml_thinking_presample_mask_no_poisoning_and_reopen_think() {
        let mut words: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        let msg_model = words.len() as u32;
        words.push(b"\xFF<|message_model|>".to_vec());
        let cnt_text = words.len() as u32;
        words.push(b"\xFF<|content_text|>".to_vec());
        let cnt_think = words.len() as u32;
        words.push(b"\xFF<|content_thinking|>".to_vec());
        let end_msg = words.len() as u32;
        words.push(b"\xFF<|end_message|>".to_vec());
        let cnt_xml = words.len() as u32;
        words.push(b"\xFF<|content_xml|>".to_vec());
        let cnt_tool_json = words.len() as u32;
        words.push(b"\xFF<|content_invoke_tool_json|>".to_vec());
        let cnt_tool_text = words.len() as u32;
        words.push(b"\xFF<|content_invoke_tool_text|>".to_vec());
        let eos = words.len() as u32;
        words.push(b"\xFF<|content_model_end_sampling|>".to_vec());

        let tok_bad_full = words.len() as u32;
        words.push(br#"</think><json>{"n":"BAD"}</json>"#.to_vec());
        let tok_bad_mid = words.len() as u32;
        words.push(br#"</think><json>{"n":"BAD""#.to_vec());
        let tok_good_close = words.len() as u32;
        words.push(b"</think><json>".to_vec());
        let tok_close_reopen = words.len() as u32;
        words.push(b"</think><think>".to_vec());
        let tok_close_text_reopen = words.len() as u32;
        words.push(b"</think>ok<think>more".to_vec());
        let tok_tail_bad = words.len() as u32;
        words.push(br#"k><json>{"n":"BAD""#.to_vec());
        let tok_tail_good = words.len() as u32;
        words.push(br#"k><json>{"n":1"#.to_vec());

        let specials = GuidedSpecialTokens {
            message_model: msg_model,
            content_text: cnt_text,
            content_thinking: cnt_think,
            end_message: end_msg,
            content_xml: cnt_xml,
            content_invoke_tool_json: cnt_tool_json,
            content_invoke_tool_text: cnt_tool_text,
            model_end_sampling: eos,
            control_range_start: u32::MAX,
            control_range_end: 0,
            eos_tokens: [eos, end_msg, 0, 0],
            num_eos: 2,
        };
        let env = build_mock_tok_env(words, &[eos, end_msg]);
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let st_cfg = GuidedDecodingConfig::StructuralTag(StructuralTagSpec {
            structures: vec![StructuralTagItem {
                begin: "<json>".to_string(),
                schema: json!({
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                    "additionalProperties": false
                }),
                end: "</json>".to_string(),
            }],
            triggers: vec!["<json>".to_string()],
        });

        // 7(a): XmlThinking pre-sample mask filters invalid `</think>...` merged tokens & tail-split tokens
        let mut sess = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        for b in b"<think>hi" {
            sess.commit_token(*b as u32).unwrap();
        }
        assert_eq!(sess.state, GuidedSectionState::XmlThinking);
        assert!(sess.compute_mask_u32(&mut mask).unwrap());
        assert!(!is_bit_set(&mask, tok_bad_full));
        assert!(!is_bit_set(&mask, tok_bad_mid));
        assert!(is_bit_set(&mask, tok_good_close));
        assert!(is_bit_set(&mask, tok_close_reopen));
        assert!(is_bit_set(&mask, tok_close_text_reopen));

        // Partial `</thin` in xml_tail filters `k><json>{"n":"BAD"` while keeping `k><json>{"n":1`
        for b in b"</thin" {
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(sess.compute_mask_u32(&mut mask).unwrap());
        assert!(!is_bit_set(&mask, tok_tail_bad));
        assert!(is_bit_set(&mask, tok_tail_good));

        // 7(c): `</think><think>` and `</think>ok<think>more` re-enter XmlThinking cleanly
        sess.rollback(6).unwrap(); // rollback `</thin`
        sess.commit_token(tok_close_reopen).unwrap();
        assert_eq!(sess.state, GuidedSectionState::XmlThinking);
        // Inside re-opened XmlThinking, `<json>` trigger must NOT be enforced
        for b in b"<json>ignored" {
            sess.commit_token(*b as u32).unwrap();
        }
        sess.commit_token(tok_close_text_reopen).unwrap();
        assert_eq!(sess.state, GuidedSectionState::XmlThinking);
        assert_eq!(sess.xml_tail, b"more");
        sess.commit_token(tok_good_close).unwrap();
        assert_eq!(sess.state, GuidedSectionState::GuidedContent);
        for b in br#"{"n":7}</json>"# {
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(sess.is_accepting());

        // 7(b): Failed commit_token(bad) in GuidedContent must NOT poison Matcher or rollback()
        let mut p_sess =
            GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        for b in br#"<think>x</think><json>{"n":"# {
            p_sess.commit_token(*b as u32).unwrap();
        }
        // Force invalid `"` without crashing/poisoning
        assert!(p_sess.commit_token(b'"' as u32).is_err());
        // Rollback 1 token (`:`) and re-commit `:` + `4}</json>` cleanly
        p_sess.rollback(1).unwrap();
        p_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, b':' as u32));
        for b in br#":4}</json>"# {
            p_sess.commit_token(*b as u32).unwrap();
        }
        assert!(p_sess.is_accepting());
    }

    #[test]
    fn test_hermes_auto_parallel_false_and_required_thinking_eos() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let tools = vec![ToolSchemaDef {
            name: "ping".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"host": {"type": "string"}},
                "required": ["host"],
                "additionalProperties": false
            }),
            strict: true,
        }];

        // 8(a): Hermes Auto + parallel_tool_calls=false allows 1 call and rejects a 2nd `<tool_call>`
        let hermes_auto_seq = GuidedDecodingConfig::ToolChoice {
            mode: ToolChoiceMode::Auto,
            tools: tools.clone(),
            parallel_tool_calls: false,
            tool_call_parser: "hermes".into(),
        };
        let mut h_sess =
            GuidedSession::new(&factory, &hermes_auto_seq, vocab_size, true, specials).unwrap();
        for b in br#"Let me check. <tool_call>{"name":"ping","arguments":{"host":"a"}}</tool_call>"#
        {
            h_sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            h_sess.commit_token(*b as u32).unwrap();
        }
        assert!(h_sess.is_accepting());
        // A second `<tool_call>` must be rejected!
        for b in b" <tool_call" {
            h_sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            h_sess.commit_token(*b as u32).unwrap();
        }
        h_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(
            !is_bit_set(&mask, b'>' as u32),
            "2nd <tool_call> must be blocked when parallel_tool_calls=false"
        );
        // Rollback still works cleanly on Hermes Auto parallel=false
        h_sess.rollback(11).unwrap();
        assert!(h_sess.is_accepting());

        // 8(b): Inkling Required (and Named) with tool_calls_completed==0 must mask EOS in Thinking
        let req_cfg = GuidedDecodingConfig::ToolChoice {
            mode: ToolChoiceMode::Required,
            tools,
            parallel_tool_calls: true,
            tool_call_parser: "inkling".into(),
        };
        let mut r_sess =
            GuidedSession::new(&factory, &req_cfg, vocab_size, false, specials).unwrap();
        r_sess.commit_token(specials.message_model).unwrap();
        r_sess.commit_token(specials.content_thinking).unwrap();
        assert_eq!(r_sess.state, GuidedSectionState::Thinking);
        assert!(r_sess.compute_mask_u32(&mut mask).unwrap());
        assert!(!is_bit_set(&mask, specials.model_end_sampling));
        assert!(is_bit_set(&mask, specials.end_message));
        assert!(r_sess.commit_token(specials.model_end_sampling).is_err());
        assert_eq!(r_sess.state, GuidedSectionState::Thinking);
        assert!(!r_sess.is_stopped());

        // end_message exits Thinking -> Header, completes 1 tool call, then Thinking allows EOS
        r_sess.commit_token(specials.end_message).unwrap();
        assert_eq!(r_sess.state, GuidedSectionState::Header);
        for b in b"ping" {
            r_sess.commit_token(*b as u32).unwrap();
        }
        r_sess
            .commit_token(specials.content_invoke_tool_json)
            .unwrap();
        for b in br#"{"name":"ping","args":{"host":"b"}}"# {
            r_sess.commit_token(*b as u32).unwrap();
        }
        r_sess.commit_token(specials.end_message).unwrap();
        assert_eq!(r_sess.tool_calls_completed, 1);

        r_sess.commit_token(specials.content_thinking).unwrap();
        r_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, specials.model_end_sampling));
    }

    #[test]
    fn test_thinking_content_text_masked_and_rejected_before_required_tool_call() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let tools = vec![ToolSchemaDef {
            name: "ping".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"host": {"type": "string"}},
                "required": ["host"],
                "additionalProperties": false
            }),
            strict: true,
        }];

        for mode in [ToolChoiceMode::Required, ToolChoiceMode::Named("ping".into())] {
            for parallel_tool_calls in [true, false] {
                let cfg = GuidedDecodingConfig::ToolChoice {
                    mode: mode.clone(),
                    tools: tools.clone(),
                    parallel_tool_calls,
                    tool_call_parser: "inkling".into(),
                };
                let mut sess =
                    GuidedSession::new(&factory, &cfg, vocab_size, false, specials).unwrap();
                sess.commit_token(specials.message_model).unwrap();
                sess.commit_token(specials.content_thinking).unwrap();
                assert_eq!(sess.state, GuidedSectionState::Thinking);

                // Before any tool call completes, content_text must be masked AND rejected.
                assert!(sess.compute_mask_u32(&mut mask).unwrap());
                assert!(
                    !is_bit_set(&mask, specials.content_text),
                    "content_text must be masked in Thinking for {:?} (parallel={})",
                    mode,
                    parallel_tool_calls
                );
                assert!(sess.commit_token(specials.content_text).is_err());
                assert_eq!(sess.state, GuidedSectionState::Thinking);

                // Complete 1 tool call, then re-enter Thinking: content_text must now be allowed.
                sess.commit_token(specials.end_message).unwrap();
                for b in b"ping" {
                    sess.commit_token(*b as u32).unwrap();
                }
                sess.commit_token(specials.content_invoke_tool_json).unwrap();
                for b in br#"{"name":"ping","args":{"host":"a"}}"# {
                    sess.commit_token(*b as u32).unwrap();
                }
                sess.commit_token(specials.end_message).unwrap();
                assert_eq!(sess.tool_calls_completed, 1);

                sess.commit_token(specials.content_thinking).unwrap();
                sess.compute_mask_u32(&mut mask).unwrap();
                assert!(is_bit_set(&mask, specials.content_text));
                sess.commit_token(specials.content_text).unwrap();
                assert_eq!(sess.state, GuidedSectionState::FreeText);
            }
        }

        // Auto still allows content_text inside Thinking with 0 tool calls.
        let auto_cfg = GuidedDecodingConfig::ToolChoice {
            mode: ToolChoiceMode::Auto,
            tools,
            parallel_tool_calls: false,
            tool_call_parser: "inkling".into(),
        };
        let mut auto_sess =
            GuidedSession::new(&factory, &auto_cfg, vocab_size, false, specials).unwrap();
        auto_sess.commit_token(specials.content_thinking).unwrap();
        auto_sess.compute_mask_u32(&mut mask).unwrap();
        assert!(is_bit_set(&mask, specials.content_text));
        auto_sess.commit_token(specials.content_text).unwrap();
        assert_eq!(auto_sess.state, GuidedSectionState::FreeText);
    }

    #[test]
    fn test_guided_content_merged_and_split_think_tokens_and_rollback() {
        let mut words: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        let msg_model = words.len() as u32;
        words.push(b"\xFF<|message_model|>".to_vec());
        let cnt_text = words.len() as u32;
        words.push(b"\xFF<|content_text|>".to_vec());
        let cnt_think = words.len() as u32;
        words.push(b"\xFF<|content_thinking|>".to_vec());
        let end_msg = words.len() as u32;
        words.push(b"\xFF<|end_message|>".to_vec());
        let cnt_xml = words.len() as u32;
        words.push(b"\xFF<|content_xml|>".to_vec());
        let cnt_tool_json = words.len() as u32;
        words.push(b"\xFF<|content_invoke_tool_json|>".to_vec());
        let cnt_tool_text = words.len() as u32;
        words.push(b"\xFF<|content_invoke_tool_text|>".to_vec());
        let eos = words.len() as u32;
        words.push(b"\xFF<|content_model_end_sampling|>".to_vec());

        let tok_close_json_think = words.len() as u32;
        words.push(b"</json><think>".to_vec());
        let tok_think_inside = words.len() as u32;
        words.push(b"<think>inside".to_vec());
        let tok_split_open_a = words.len() as u32;
        words.push(b"<thin".to_vec());
        let tok_split_open_b = words.len() as u32;
        words.push(br#"k>inside</think><json>{"n":1}</json>"#.to_vec());
        let tok_merged_full = words.len() as u32;
        words.push(br#"</json><think>mid</think><json>{"n":2}"#.to_vec());

        let specials = GuidedSpecialTokens {
            message_model: msg_model,
            content_text: cnt_text,
            content_thinking: cnt_think,
            end_message: end_msg,
            content_xml: cnt_xml,
            content_invoke_tool_json: cnt_tool_json,
            content_invoke_tool_text: cnt_tool_text,
            model_end_sampling: eos,
            control_range_start: u32::MAX,
            control_range_end: 0,
            eos_tokens: [eos, end_msg, 0, 0],
            num_eos: 2,
        };
        let env = build_mock_tok_env(words, &[eos, end_msg]);
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();

        let st_cfg = GuidedDecodingConfig::StructuralTag(StructuralTagSpec {
            structures: vec![StructuralTagItem {
                begin: "<json>".to_string(),
                schema: json!({
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                    "additionalProperties": false
                }),
                end: "</json>".to_string(),
            }],
            triggers: vec!["<json>".to_string()],
        });

        // 1. Merged `</json><think>` feeds `</json>` to matcher before entering XmlThinking.
        let mut s1 = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        for b in br#"<json>{"n":5}"# {
            s1.commit_token(*b as u32).unwrap();
        }
        s1.commit_token(tok_close_json_think).unwrap();
        assert_eq!(s1.state, GuidedSectionState::XmlThinking);
        assert!(!s1.is_accepting());
        for b in b"note</think>hello" {
            s1.commit_token(*b as u32).unwrap();
        }
        assert_eq!(s1.state, GuidedSectionState::GuidedContent);
        assert!(s1.is_accepting());

        // Rollback back across `note</think>hello` (17) + `</json><think>` (1) restores GuidedContent awaiting `</json>`.
        s1.rollback(b"note</think>hello".len() + 1).unwrap();
        assert_eq!(s1.state, GuidedSectionState::GuidedContent);
        assert!(!s1.is_accepting());
        for b in b"</json>" {
            s1.commit_token(*b as u32).unwrap();
        }
        assert!(s1.is_accepting());

        // 2. Merged `<think>inside` transitions directly into XmlThinking with `xml_tail = b"inside"`.
        let mut s2 = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        s2.commit_token(tok_think_inside).unwrap();
        assert_eq!(s2.state, GuidedSectionState::XmlThinking);
        assert_eq!(s2.xml_tail, b"inside");
        assert!(!s2.is_accepting());
        for b in b"<json>ignored</think>ok" {
            s2.commit_token(*b as u32).unwrap();
        }
        assert_eq!(s2.state, GuidedSectionState::GuidedContent);
        assert!(s2.is_accepting());

        // 3. Split `<thin` + `k>inside</think><json>{"n":1}</json>` + rollback.
        let mut s3 = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        s3.commit_token(tok_split_open_a).unwrap();
        assert_eq!(s3.state, GuidedSectionState::GuidedContent);
        s3.commit_token(tok_split_open_b).unwrap();
        assert_eq!(s3.state, GuidedSectionState::GuidedContent);
        assert!(s3.is_accepting());

        s3.rollback(1).unwrap();
        assert_eq!(s3.state, GuidedSectionState::GuidedContent);
        assert_eq!(s3.xml_tail, b"<thin");
        s3.commit_token(tok_split_open_b).unwrap();
        assert!(s3.is_accepting());

        // 4. Merged `</json><think>mid</think><json>{"n":2}` + error recovery (no poisoning).
        let mut s4 = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        for b in br#"<json>{"n":5}"# {
            s4.commit_token(*b as u32).unwrap();
        }
        s4.commit_token(tok_merged_full).unwrap();
        assert_eq!(s4.state, GuidedSectionState::GuidedContent);
        assert!(!s4.is_accepting());
        for b in b"</json>" {
            s4.commit_token(*b as u32).unwrap();
        }
        assert!(s4.is_accepting());

        let mut s_err = GuidedSession::new(&factory, &st_cfg, vocab_size, true, specials).unwrap();
        for b in br#"<json>{"n":"# {
            s_err.commit_token(*b as u32).unwrap();
        }
        assert!(s_err.commit_token(tok_close_json_think).is_err());
        assert_eq!(s_err.state, GuidedSectionState::GuidedContent);
        for b in br#"5}</json>"# {
            s_err.commit_token(*b as u32).unwrap();
        }
        assert!(s_err.is_accepting());
    }

    #[test]
    fn test_same_tool_defs_def_a_and_definitions_a_no_collision() {
        let payload = json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "t",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "$defs": {
                            "A": {"type": "string"},
                            "def_A": {"type": "integer"}
                        },
                        "definitions": {
                            "A": {"type": "boolean"}
                        },
                        "properties": {
                            "x": {"$ref": "#/$defs/A"},
                            "y": {"$ref": "#/$defs/def_A"},
                            "z": {"$ref": "#/definitions/A"}
                        },
                        "required": ["x", "y", "z"],
                        "additionalProperties": false
                    }
                }
            }],
            "tool_choice": "required"
        });
        let cfg = validate_guided_request(&payload)
            .expect("disjoint $defs and definitions keys must validate")
            .unwrap();

        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        let mut sess = GuidedSession::new(&factory, &cfg, vocab_size, false, specials).unwrap();
        sess.commit_token(specials.message_model).unwrap();
        sess.commit_token(b't' as u32).unwrap();
        sess.commit_token(specials.content_invoke_tool_json).unwrap();

        // `y` must require integer (not string), `z` must require boolean (not string or integer).
        for b in br#"{"name":"t","args":{"x":"hi","y":"# {
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(is_bit_set(&mask, *b as u32));
            sess.commit_token(*b as u32).unwrap();
        }
        sess.compute_mask_u32(&mut mask).unwrap();
        assert!(!is_bit_set(&mask, b'"' as u32));
        for b in br#"7,"z":"# {
            sess.commit_token(*b as u32).unwrap();
        }
        sess.compute_mask_u32(&mut mask).unwrap();
        assert!(!is_bit_set(&mask, b'"' as u32));
        assert!(!is_bit_set(&mask, b'1' as u32));
        assert!(is_bit_set(&mask, b't' as u32));
        for b in br#"true}}"# {
            sess.commit_token(*b as u32).unwrap();
        }
        assert!(sess.is_accepting());
    }

    #[test]
    fn test_hermes_auto_nonstrict_parallel_false_blocks_second_tool_call() {
        let (env, specials) = test_ascii_mock_env();
        let factory = create_parser_factory(&env).unwrap();
        let vocab_size = env.tok_trie().vocab_size();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];

        // Validate both explicit tool_choice="auto" and omitted tool_choice with hermes + parallel=false.
        for payload in [
            json!({
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "strict": false,
                        "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}
                    }
                }],
                "tool_choice": "auto",
                "parallel_tool_calls": false,
                "tool_call_parser": "hermes"
            }),
            json!({
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "strict": false,
                        "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}
                    }
                }],
                "parallel_tool_calls": false,
                "tool_call_parser": "hermes"
            }),
        ] {
            let cfg = validate_guided_request(&payload).unwrap().unwrap();
            let mut sess = GuidedSession::new(&factory, &cfg, vocab_size, true, specials).unwrap();
            assert_eq!(sess.state, GuidedSectionState::GuidedContent);
            for b in br#"Ok <tool_call>{"name":"ping","arguments":{"host":"a"}}</tool_call>"# {
                sess.compute_mask_u32(&mut mask).unwrap();
                assert!(is_bit_set(&mask, *b as u32));
                sess.commit_token(*b as u32).unwrap();
            }
            assert!(sess.is_accepting());
            for b in b" <tool_call" {
                sess.compute_mask_u32(&mut mask).unwrap();
                assert!(is_bit_set(&mask, *b as u32));
                sess.commit_token(*b as u32).unwrap();
            }
            sess.compute_mask_u32(&mut mask).unwrap();
            assert!(
                !is_bit_set(&mask, b'>' as u32),
                "2nd <tool_call> must be blocked for non-strict Hermes Auto when parallel_tool_calls=false"
            );
            sess.rollback(11).unwrap();
            assert!(sess.is_accepting());
        }
    }
}
