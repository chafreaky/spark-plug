use crate::error::ApiError;
use minijinja::value::Kwargs;
use minijinja::{AutoEscape, Environment, Error as MjError, ErrorKind, UndefinedBehavior, Value as MjValue};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct TokenizerTemplateMetadata {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub unk_token: Option<String>,
    pub pad_token: Option<String>,
    pub add_bos_token: bool,
    pub clean_up_tokenization_spaces: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub add_generation_prompt: bool,
    pub continue_final_message: bool,
    pub add_generation_prompt_explicit: Option<bool>,
    pub chat_template_name: Option<String>,
    pub chat_template_kwargs: Map<String, Value>,
    pub reasoning_effort: Option<Value>,
    pub thinking: Option<Value>,
    pub max_thinking_tokens: Option<usize>,
    pub documents: Option<Vec<Value>>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            continue_final_message: false,
            add_generation_prompt_explicit: None,
            chat_template_name: None,
            chat_template_kwargs: Map::new(),
            reasoning_effort: None,
            thinking: None,
            max_thinking_tokens: None,
            documents: None,
        }
    }
}

impl RenderOptions {
    pub fn from_payload(payload: &Value) -> Result<Self, ApiError> {
        let mut opts = Self::default();
        let agp_opt = payload.get("add_generation_prompt").and_then(|v| v.as_bool());
        let cfm = payload
            .get("continue_final_message")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if agp_opt == Some(true) && cfm {
            return Err(ApiError::bad_request(
                "add_generation_prompt and continue_final_message cannot both be true",
            )
            .with_param("continue_final_message"));
        }

        opts.add_generation_prompt_explicit = agp_opt;
        opts.continue_final_message = cfm;
        opts.add_generation_prompt = if cfm { false } else { agp_opt.unwrap_or(true) };
        opts.chat_template_name = payload
            .get("chat_template")
            .and_then(|v| v.as_str())
            .map(ToString::to_string);

        if let Some(obj) = payload.get("chat_template_kwargs").and_then(|v| v.as_object()) {
            opts.chat_template_kwargs = obj.clone();
        }

        opts.reasoning_effort = payload
            .get("reasoning_effort")
            .cloned()
            .or_else(|| {
                payload
                    .get("reasoning")
                    .and_then(|r| r.get("effort"))
                    .cloned()
            });
        opts.thinking = payload.get("thinking").cloned();
        opts.max_thinking_tokens = payload
            .get("max_thinking_tokens")
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        opts.documents = payload
            .get("documents")
            .and_then(|v| v.as_array())
            .cloned();

        Ok(opts)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    pub text: String,
    pub image_marker_spans: Vec<(usize, usize)>,
    pub resolved_reasoning_effort: Option<String>,
    pub resolved_thinking_budget: Option<usize>,
    pub enable_thinking: bool,
}

#[derive(Debug, Clone)]
pub struct ChatTemplateEngine {
    templates: HashMap<String, String>,
    default_template: Option<String>,
    pub metadata: TokenizerTemplateMetadata,
    pub is_inkling_fallback: bool,
}

#[derive(Debug, Clone)]
struct ResolvedReasoning {
    inkling_effort: String,
    template_effort: Option<String>,
    budget_tokens: Option<usize>,
    enable_thinking: bool,
}

fn extract_token_string(val: Option<&Value>) -> Option<String> {
    match val {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Object(map)) => map
            .get("content")
            .and_then(|v| v.as_str())
            .map(ToString::to_string),
        _ => None,
    }
}

/// Preprocess Hugging Face trainer tags (`{%- generation %}` / `{%- endgeneration %}`)
/// into valid MiniJinja block tags (`{%- if true %}` / `{%- endif %}`) while preserving
/// exact Jinja whitespace trim controls (`-`).
fn preprocess_hf_template(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(open_idx) = rest.find("{%") {
        out.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + 2..];
        if let Some(close_idx) = after_open.find("%}") {
            let tag_inner = &after_open[..close_idx];
            let left_trim = if tag_inner.starts_with('-') { "-" } else { "" };
            let right_trim = if tag_inner.ends_with('-') { "-" } else { "" };
            let core = tag_inner
                .trim_start_matches('-')
                .trim_end_matches('-')
                .trim();
            if core == "generation" {
                out.push_str("{%");
                out.push_str(left_trim);
                out.push_str(" if true ");
                out.push_str(right_trim);
                out.push_str("%}");
            } else if core == "endgeneration" {
                out.push_str("{%");
                out.push_str(left_trim);
                out.push_str(" endif ");
                out.push_str(right_trim);
                out.push_str("%}");
            } else {
                out.push_str("{%");
                out.push_str(tag_inner);
                out.push_str("%}");
            }
            rest = &after_open[close_idx + 2..];
        } else {
            out.push_str(&rest[open_idx..]);
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

fn mj_raise_exception(msg: String) -> Result<String, MjError> {
    Err(MjError::new(ErrorKind::InvalidOperation, msg))
}

fn mj_strftime_now(fmt: String) -> String {
    chrono::Utc::now().format(&fmt).to_string()
}

fn sort_json_value(val: Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = map
                .into_iter()
                .map(|(k, v)| (k, sort_json_value(v)))
                .collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = Map::new();
            for (k, v) in entries {
                sorted.insert(k, v);
            }
            Value::Object(sorted)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(sort_json_value).collect()),
        other => other,
    }
}

fn write_json_with_separators(
    val: &Value,
    item_sep: &str,
    key_sep: &str,
    out: &mut String,
) -> Result<(), serde_json::Error> {
    match val {
        Value::Array(arr) => {
            out.push('[');
            for (i, elem) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                write_json_with_separators(elem, item_sep, key_sep, out)?;
            }
            out.push(']');
            Ok(())
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                out.push_str(&serde_json::to_string(k)?);
                out.push_str(key_sep);
                write_json_with_separators(v, item_sep, key_sep, out)?;
            }
            out.push('}');
            Ok(())
        }
        other => {
            out.push_str(&serde_json::to_string(other)?);
            Ok(())
        }
    }
}

fn mj_tojson(val: MjValue, kwargs: Kwargs) -> Result<String, MjError> {
    let indent: Option<usize> = kwargs.get("indent").ok().flatten();
    let sort_keys: bool = kwargs.get("sort_keys").ok().flatten().unwrap_or(false);
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii").ok().flatten();
    let separators: Option<(String, String)> = kwargs
        .get::<Option<MjValue>>("separators")
        .ok()
        .flatten()
        .and_then(|seq| {
            let mut it = seq.try_iter().ok()?;
            let item_sep = it.next()?.as_str()?.to_string();
            let key_sep = it.next()?.as_str()?.to_string();
            Some((item_sep, key_sep))
        });

    let mut json_val = serde_json::to_value(&val).map_err(|e| {
        MjError::new(
            ErrorKind::InvalidOperation,
            format!("tojson serialization error: {}", e),
        )
    })?;
    if sort_keys {
        json_val = sort_json_value(json_val);
    }
    match indent {
        Some(n) if n > 0 => {
            let indent_bytes = " ".repeat(n).into_bytes();
            let formatter = serde_json::ser::PrettyFormatter::with_indent(&indent_bytes);
            let mut buf = Vec::new();
            let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
            serde::Serialize::serialize(&json_val, &mut ser).map_err(|e| {
                MjError::new(ErrorKind::InvalidOperation, format!("tojson error: {}", e))
            })?;
            String::from_utf8(buf).map_err(|e| {
                MjError::new(ErrorKind::InvalidOperation, format!("tojson utf8 error: {}", e))
            })
        }
        _ => {
            if let Some((item_sep, key_sep)) = separators {
                let mut out = String::new();
                write_json_with_separators(&json_val, &item_sep, &key_sep, &mut out).map_err(
                    |e| MjError::new(ErrorKind::InvalidOperation, format!("tojson error: {}", e)),
                )?;
                Ok(out)
            } else {
                serde_json::to_string(&json_val).map_err(|e| {
                    MjError::new(ErrorKind::InvalidOperation, format!("tojson error: {}", e))
                })
            }
        }
    }
}

fn mj_string(val: MjValue) -> String {
    val.to_string()
}

fn build_minijinja_env(template_src: &str) -> Result<Environment<'static>, ApiError> {
    let mut env = Environment::new();
    env.set_auto_escape_callback(|_| AutoEscape::None);
    env.set_undefined_behavior(UndefinedBehavior::Chainable);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", mj_raise_exception);
    env.add_function("strftime_now", mj_strftime_now);
    env.add_filter("tojson", mj_tojson);
    env.add_filter("string", mj_string);

    let processed = preprocess_hf_template(template_src);
    env.add_template_owned("chat".to_string(), processed)
        .map_err(|e| ApiError::bad_request(format!("Invalid Jinja chat_template: {}", e)))?;
    Ok(env)
}

impl ChatTemplateEngine {
    /// Load chat template using vLLM/HF precedence:
    /// 1. Explicit `--chat-template` (file path or inline Jinja string)
    /// 2. `<model_dir>/chat_template.jinja`
    /// 3. `<model_dir>/tokenizer_config.json` (`chat_template` string or named list)
    /// 4. Built-in `Inkling-2-Mini` fallback
    pub fn load(explicit: Option<&str>, model_dir: Option<&Path>) -> Result<Self, ApiError> {
        let mut metadata = TokenizerTemplateMetadata::default();
        if let Some(dir) = model_dir {
            let tok_cfg_path = dir.join("tokenizer_config.json");
            if tok_cfg_path.is_file() {
                if let Ok(raw) = fs::read_to_string(&tok_cfg_path) {
                    if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                        metadata.bos_token = extract_token_string(val.get("bos_token"));
                        metadata.eos_token = extract_token_string(val.get("eos_token"));
                        metadata.unk_token = extract_token_string(val.get("unk_token"));
                        metadata.pad_token = extract_token_string(val.get("pad_token"));
                        metadata.add_bos_token = val
                            .get("add_bos_token")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        metadata.clean_up_tokenization_spaces = val
                            .get("clean_up_tokenization_spaces")
                            .and_then(|v| v.as_bool());
                    }
                }
            }
        }

        if let Some(exp) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
            let p = Path::new(exp);
            let template_str = if p.is_file() {
                fs::read_to_string(p).map_err(|e| {
                    ApiError::bad_request(format!("Failed to read chat_template file {}: {}", exp, e))
                })?
            } else if exp.contains("{{") || exp.contains("{%") {
                exp.to_string()
            } else {
                return Err(ApiError::bad_request(format!(
                    "chat_template file not found and not inline Jinja: {}",
                    exp
                ))
                .with_param("chat_template"));
            };
            // Validate syntax immediately
            let _ = build_minijinja_env(&template_str)?;
            let mut templates = HashMap::new();
            templates.insert("default".to_string(), template_str.clone());
            return Ok(Self {
                templates,
                default_template: Some(template_str),
                metadata,
                is_inkling_fallback: false,
            });
        }

        if let Some(dir) = model_dir {
            let jinja_path = dir.join("chat_template.jinja");
            if jinja_path.is_file() {
                let template_str = fs::read_to_string(&jinja_path).map_err(|e| {
                    ApiError::internal(format!(
                        "Failed to read {}: {}",
                        jinja_path.display(),
                        e
                    ))
                })?;
                let _ = build_minijinja_env(&template_str)?;
                let mut templates = HashMap::new();
                templates.insert("default".to_string(), template_str.clone());
                return Ok(Self {
                    templates,
                    default_template: Some(template_str),
                    metadata,
                    is_inkling_fallback: false,
                });
            }

            let tok_cfg_path = dir.join("tokenizer_config.json");
            if tok_cfg_path.is_file() {
                let raw = fs::read_to_string(&tok_cfg_path).map_err(|e| {
                    ApiError::internal(format!("Failed to read {}: {}", tok_cfg_path.display(), e))
                })?;
                if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                    match val.get("chat_template") {
                        Some(Value::String(s)) if !s.trim().is_empty() => {
                            let _ = build_minijinja_env(s)?;
                            let mut templates = HashMap::new();
                            templates.insert("default".to_string(), s.clone());
                            return Ok(Self {
                                templates,
                                default_template: Some(s.clone()),
                                metadata,
                                is_inkling_fallback: false,
                            });
                        }
                        Some(Value::Array(items)) if !items.is_empty() => {
                            let mut templates = HashMap::new();
                            let mut default_template = None;
                            for item in items {
                                if let (Some(name), Some(tmpl)) = (
                                    item.get("name").and_then(|v| v.as_str()),
                                    item.get("template").and_then(|v| v.as_str()),
                                ) {
                                    let _ = build_minijinja_env(tmpl)?;
                                    if name == "default" || default_template.is_none() {
                                        default_template = Some(tmpl.to_string());
                                    }
                                    templates.insert(name.to_string(), tmpl.to_string());
                                }
                            }
                            if let Some(def) = default_template {
                                return Ok(Self {
                                    templates,
                                    default_template: Some(def),
                                    metadata,
                                    is_inkling_fallback: false,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        Ok(Self::inkling_fallback_with_metadata(metadata))
    }

    pub fn inkling_fallback() -> Self {
        Self::inkling_fallback_with_metadata(TokenizerTemplateMetadata::default())
    }

    fn inkling_fallback_with_metadata(metadata: TokenizerTemplateMetadata) -> Self {
        Self {
            templates: HashMap::new(),
            default_template: None,
            metadata,
            is_inkling_fallback: true,
        }
    }

    /// Render an OpenAI / Anthropic request payload (`prompt`, `messages`, `tools`, etc.).
    pub fn render_payload(&self, payload: &Value) -> Result<RenderedPrompt, ApiError> {
        if let Some(raw_prompt) = payload.get("prompt").and_then(|v| v.as_str()) {
            return Ok(RenderedPrompt {
                text: raw_prompt.to_string(),
                image_marker_spans: Vec::new(),
                resolved_reasoning_effort: None,
                resolved_thinking_budget: None,
                enable_thinking: true,
            });
        }
        let messages = payload
            .get("messages")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                ApiError::bad_request("Request must include 'messages' array or 'prompt' string")
                    .with_param("messages")
            })?;
        let tools = payload
            .get("tools")
            .and_then(|v| v.as_array())
            .filter(|a| !a.is_empty())
            .map(|v| v.as_slice());
        let opts = RenderOptions::from_payload(payload)?;
        self.render_chat(messages, tools, &opts)
    }

    pub fn render_chat(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: &RenderOptions,
    ) -> Result<RenderedPrompt, ApiError> {
        if opts.add_generation_prompt_explicit == Some(true) && opts.continue_final_message {
            return Err(ApiError::bad_request(
                "add_generation_prompt and continue_final_message cannot both be true",
            )
            .with_param("continue_final_message"));
        }

        let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);
        let reasoning = resolve_reasoning(opts, has_tools);

        if self.is_inkling_fallback {
            let (text, image_marker_spans) =
                render_inkling_fallback(messages, tools, opts, &reasoning);
            return Ok(RenderedPrompt {
                text,
                image_marker_spans,
                resolved_reasoning_effort: Some(reasoning.inkling_effort),
                resolved_thinking_budget: reasoning.budget_tokens,
                enable_thinking: reasoning.enable_thinking,
            });
        }

        let template_src = self.select_template(has_tools, opts.chat_template_name.as_deref())?;
        let supports_developer = template_src.contains("developer");
        let requires_initial_system =
            template_src.contains("loop.first") || template_src.contains("messages[0].role");
        let supports_image = template_supports_image(template_src);
        let sentinel_opt = if !supports_image && messages_have_image_parts(messages) {
            Some(choose_image_sentinel(messages, template_src, tools, opts))
        } else {
            None
        };
        let norm_messages = normalize_messages_for_jinja(
            messages,
            supports_developer,
            requires_initial_system,
            supports_image,
            sentinel_opt.as_deref(),
        );
        let add_gen_prompt = if opts.continue_final_message {
            false
        } else {
            opts.add_generation_prompt
        };

        let mut ctx = Map::new();
        ctx.insert("messages".to_string(), Value::Array(norm_messages));
        ctx.insert(
            "add_generation_prompt".to_string(),
            Value::Bool(add_gen_prompt),
        );
        ctx.insert(
            "continue_final_message".to_string(),
            Value::Bool(opts.continue_final_message),
        );
        if let Some(t) = tools.filter(|a| !a.is_empty()) {
            ctx.insert("tools".to_string(), Value::Array(t.to_vec()));
        }
        if let Some(docs) = &opts.documents {
            ctx.insert("documents".to_string(), Value::Array(docs.clone()));
        }
        if let Some(bos) = &self.metadata.bos_token {
            ctx.insert("bos_token".to_string(), Value::String(bos.clone()));
        }
        if let Some(eos) = &self.metadata.eos_token {
            ctx.insert("eos_token".to_string(), Value::String(eos.clone()));
        }
        if let Some(unk) = &self.metadata.unk_token {
            ctx.insert("unk_token".to_string(), Value::String(unk.clone()));
        }
        if let Some(pad) = &self.metadata.pad_token {
            ctx.insert("pad_token".to_string(), Value::String(pad.clone()));
        }

        let raw_effort = opts
            .reasoning_effort
            .as_ref()
            .or_else(|| opts.chat_template_kwargs.get("reasoning_effort"));
        let adapted_effort = adapt_reasoning_for_template(template_src, &reasoning, raw_effort);
        let resolved_effort_str = adapted_effort.as_ref().map(|v| match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        });
        if let Some(eff_val) = adapted_effort {
            ctx.insert("reasoning_effort".to_string(), eff_val);
        }
        if !reasoning.enable_thinking {
            ctx.insert("enable_thinking".to_string(), Value::Bool(false));
        } else if opts
            .chat_template_kwargs
            .get("enable_thinking")
            .and_then(|v| v.as_bool())
            == Some(true)
        {
            ctx.insert("enable_thinking".to_string(), Value::Bool(true));
        }

        // #21: Pass arbitrary chat_template_kwargs through while protecting engine-owned context keys.
        const PROTECTED_TEMPLATE_KWARGS: &[&str] = &[
            "messages",
            "tools",
            "documents",
            "add_generation_prompt",
            "continue_final_message",
            "bos_token",
            "eos_token",
            "unk_token",
            "pad_token",
            "reasoning_effort",
            "enable_thinking",
        ];
        for (k, v) in &opts.chat_template_kwargs {
            if PROTECTED_TEMPLATE_KWARGS.contains(&k.as_str()) {
                continue;
            }
            ctx.insert(k.clone(), v.clone());
        }

        let env = build_minijinja_env(template_src)?;
        let tmpl = env
            .get_template("chat")
            .map_err(|e| ApiError::internal(format!("Template lookup failed: {}", e)))?;
        let mut rendered = tmpl
            .render(minijinja::value::Serde(Value::Object(ctx)))
            .map_err(|e| {
                ApiError::bad_request(format!("Chat template rendering error: {}", e))
            })?;

        if opts.continue_final_message {
            rendered = strip_trailing_continuation_eos(&rendered, self.metadata.eos_token.as_deref());
        }

        let (final_text, image_marker_spans) = match sentinel_opt {
            Some(ref sentinel) => {
                replace_sentinel_with_spans(&rendered, sentinel, "<|content_image|>")
            }
            None => (rendered, Vec::new()),
        };

        Ok(RenderedPrompt {
            text: final_text,
            image_marker_spans,
            resolved_reasoning_effort: resolved_effort_str
                .or(reasoning.template_effort)
                .or(Some(reasoning.inkling_effort)),
            resolved_thinking_budget: reasoning.budget_tokens,
            enable_thinking: reasoning.enable_thinking,
        })
    }

    fn select_template(
        &self,
        has_tools: bool,
        requested_name: Option<&str>,
    ) -> Result<&str, ApiError> {
        if let Some(name) = requested_name {
            if let Some(t) = self.templates.get(name) {
                return Ok(t.as_str());
            }
            return Err(ApiError::bad_request(format!(
                "Requested chat_template '{}' not found",
                name
            ))
            .with_param("chat_template"));
        }
        if has_tools {
            if let Some(t) = self.templates.get("tool_use") {
                return Ok(t.as_str());
            }
        }
        self.templates
            .get("default")
            .map(|s| s.as_str())
            .or(self.default_template.as_deref())
            .ok_or_else(|| ApiError::internal("No chat template available"))
    }
}

fn resolve_reasoning(opts: &RenderOptions, has_tools: bool) -> ResolvedReasoning {
    let kw_effort = opts.chat_template_kwargs.get("reasoning_effort");
    let kw_enable = opts
        .chat_template_kwargs
        .get("enable_thinking")
        .and_then(|v| v.as_bool());

    let raw_effort = opts.reasoning_effort.as_ref().or(kw_effort);
    if let Some(eff_val) = raw_effort {
        return match eff_val {
            Value::String(s) => {
                let norm = s.trim();
                let (inkling, tmpl, enable) = match norm {
                    "none" | "0" => ("0".to_string(), Some("none".to_string()), false),
                    "minimal" => ("0.1".to_string(), Some("low".to_string()), true),
                    "low" => ("0.2".to_string(), Some("low".to_string()), true),
                    "medium" => ("0.7".to_string(), Some("medium".to_string()), true),
                    "high" => ("0.9".to_string(), Some("high".to_string()), true),
                    "xhigh" | "max" => ("0.99".to_string(), Some("xhigh".to_string()), true),
                    other => ("0.7".to_string(), Some(other.to_string()), true),
                };
                ResolvedReasoning {
                    inkling_effort: inkling,
                    template_effort: tmpl,
                    budget_tokens: None,
                    enable_thinking: enable,
                }
            }
            Value::Number(n) => {
                let f = n.as_f64().unwrap_or(0.0).clamp(0.0, 0.99);
                let inkling = if f == 0.0 {
                    "0".to_string()
                } else {
                    format!("{}", f)
                };
                let tmpl = if f == 0.0 {
                    None
                } else if f <= 0.3 {
                    Some("low".to_string())
                } else if f <= 0.75 {
                    Some("medium".to_string())
                } else if f <= 0.92 {
                    Some("high".to_string())
                } else {
                    Some("xhigh".to_string())
                };
                ResolvedReasoning {
                    inkling_effort: inkling,
                    template_effort: tmpl,
                    budget_tokens: None,
                    enable_thinking: f > 0.0,
                }
            }
            _ => ResolvedReasoning {
                inkling_effort: if has_tools { "0.7" } else { "0" }.to_string(),
                template_effort: None,
                budget_tokens: None,
                enable_thinking: has_tools,
            },
        };
    }

    if let Some(thinking) = &opts.thinking {
        let t_type = thinking.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if t_type == "disabled" {
            return ResolvedReasoning {
                inkling_effort: "0".to_string(),
                template_effort: None,
                budget_tokens: Some(0),
                enable_thinking: false,
            };
        }
        if let Some(budget) = thinking
            .get("budget_tokens")
            .and_then(|v| v.as_u64())
            .map(|b| b as usize)
        {
            let (inkling, tmpl) = match budget {
                0 => ("0".to_string(), None),
                1..=1024 => ("0.1".to_string(), Some("low".to_string())),
                1025..=4096 => ("0.2".to_string(), Some("low".to_string())),
                4097..=16384 => ("0.7".to_string(), Some("medium".to_string())),
                16385..=32768 => ("0.9".to_string(), Some("high".to_string())),
                _ => ("0.99".to_string(), Some("xhigh".to_string())),
            };
            return ResolvedReasoning {
                inkling_effort: inkling,
                template_effort: tmpl,
                budget_tokens: Some(budget),
                enable_thinking: budget > 0,
            };
        }
        if t_type == "enabled" {
            return ResolvedReasoning {
                inkling_effort: "0.7".to_string(),
                template_effort: Some("medium".to_string()),
                budget_tokens: None,
                enable_thinking: true,
            };
        }
    }

    if let Some(enable) = kw_enable {
        return ResolvedReasoning {
            inkling_effort: if enable { "0.7" } else { "0" }.to_string(),
            template_effort: if enable {
                Some("medium".to_string())
            } else {
                None
            },
            budget_tokens: None,
            enable_thinking: enable,
        };
    }

    if let Some(budget) = opts.max_thinking_tokens {
        if budget == 0 {
            return ResolvedReasoning {
                inkling_effort: "0".to_string(),
                template_effort: Some("none".to_string()),
                budget_tokens: Some(0),
                enable_thinking: false,
            };
        }
        let (inkling, tmpl) = match budget {
            1..=1024 => ("0.1".to_string(), Some("low".to_string())),
            1025..=4096 => ("0.2".to_string(), Some("low".to_string())),
            4097..=16384 => ("0.7".to_string(), Some("medium".to_string())),
            _ => ("0.9".to_string(), Some("high".to_string())),
        };
        return ResolvedReasoning {
            inkling_effort: inkling,
            template_effort: tmpl,
            budget_tokens: Some(budget),
            enable_thinking: true,
        };
    }

    // Match official thinkingmachines/Inkling-2-Mini chat_template.jinja default (0.9 / high)
    // unless overridden via SPARK_PLUG_DEFAULT_REASONING_EFFORT (e.g. "0" for legacy non-thinking).
    let def_eff = std::env::var("SPARK_PLUG_DEFAULT_REASONING_EFFORT").unwrap_or_else(|_| "0.9".to_string());
    if def_eff == "0" || def_eff == "none" {
        if has_tools {
            ResolvedReasoning {
                inkling_effort: "0.7".to_string(),
                template_effort: Some("medium".to_string()),
                budget_tokens: None,
                enable_thinking: true,
            }
        } else {
            ResolvedReasoning {
                inkling_effort: "0".to_string(),
                template_effort: Some("none".to_string()),
                budget_tokens: None,
                enable_thinking: false,
            }
        }
    } else if has_tools {
        ResolvedReasoning {
            inkling_effort: "0.7".to_string(),
            template_effort: Some("medium".to_string()),
            budget_tokens: None,
            enable_thinking: true,
        }
    } else {
        ResolvedReasoning {
            inkling_effort: def_eff,
            template_effort: Some("high".to_string()),
            budget_tokens: None,
            enable_thinking: true,
        }
    }
}

fn strip_trailing_continuation_eos(rendered: &str, eos_token: Option<&str>) -> String {
    let mut s = rendered.to_string();
    let mut candidates: Vec<&str> = vec![
        "<|content_model_end_sampling|>",
        "<|end_message|>",
        "<|im_end|>",
        "<|eot_id|>",
        "</s>",
    ];
    if let Some(eos) = eos_token.filter(|e| !e.is_empty()) {
        if !candidates.contains(&eos) {
            candidates.insert(0, eos);
        }
    }
    loop {
        let trimmed = s.trim_end_matches(['\n', '\r']);
        let mut matched = false;
        for cand in &candidates {
            if let Some(prefix) = trimmed.strip_suffix(cand) {
                s = prefix.to_string();
                matched = true;
                break;
            }
        }
        if !matched {
            break;
        }
    }
    s
}

fn extract_quoted_literals(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let q = bytes[i];
        if q == b'\'' || q == b'"' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != q {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    let esc_len = s[i + 1..].chars().next().map_or(1, char::len_utf8);
                    i += 1 + esc_len;
                } else {
                    i += 1;
                }
            }
            if i <= bytes.len() {
                out.push(s[start..i].to_string());
            }
            if i < bytes.len() {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

fn extract_allowed_efforts(template_src: &str) -> Vec<String> {
    let mut search_from = 0usize;
    while let Some(rel_pos) = template_src[search_from..].find("not in (") {
        let pos = search_from + rel_pos;
        let mut prefix_start = pos.saturating_sub(64);
        while prefix_start > 0 && !template_src.is_char_boundary(prefix_start) {
            prefix_start -= 1;
        }
        let prefix = &template_src[prefix_start..pos];
        if prefix.contains("effort") {
            let after = &template_src[pos + "not in (".len()..];
            if let Some(close) = after.find(')') {
                let vals = extract_quoted_literals(&after[..close]);
                if !vals.is_empty() {
                    return vals;
                }
            }
        }
        search_from = pos + "not in (".len();
    }

    if let Some(pos) = template_src.find("effort_map") {
        let after = &template_src[pos..];
        if let Some(brace_open) = after.find('{') {
            if brace_open < 32 {
                let body = &after[brace_open + 1..];
                if let Some(brace_close) = body.find('}') {
                    let vals = extract_quoted_literals(&body[..brace_close]);
                    if !vals.is_empty() {
                        return vals;
                    }
                }
            }
        }
    }

    Vec::new()
}

fn pick_first_allowed(allowed: &[String], candidates: &[&str]) -> Option<String> {
    for &c in candidates {
        if allowed.iter().any(|a| a == c) {
            return Some(c.to_string());
        }
    }
    None
}

fn adapt_reasoning_for_template(
    template_src: &str,
    reasoning: &ResolvedReasoning,
    raw_effort: Option<&Value>,
) -> Option<Value> {
    let supports_float = template_src.contains("eff | float")
        || template_src.contains("eff|float")
        || template_src.contains("reasoning_effort | float")
        || template_src.contains("reasoning_effort|float");
    if supports_float {
        if let Some(Value::Number(n)) = raw_effort {
            return Some(Value::Number(n.clone()));
        }
    }

    let allowed = extract_allowed_efforts(template_src);
    let has_enable_thinking = template_src.contains("enable_thinking");

    if !reasoning.enable_thinking {
        if !has_enable_thinking {
            if supports_float && allowed.is_empty() {
                return Some(Value::from(0.0));
            }
            if allowed.is_empty() || allowed.iter().any(|a| a == "none") {
                return Some(Value::String("none".to_string()));
            }
            if let Some(fallback) = pick_first_allowed(&allowed, &["low", "minimal", "medium"]) {
                return Some(Value::String(fallback));
            }
            return allowed.first().cloned().map(Value::String);
        }
        return None;
    }

    let eff_str = reasoning.template_effort.as_deref()?;
    if supports_float && allowed.is_empty() {
        if matches!(
            eff_str,
            "none" | "0" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"
        ) {
            if let Ok(f) = reasoning.inkling_effort.parse::<f64>() {
                return Some(Value::from(f));
            }
        }
    }
    if allowed.is_empty() || allowed.iter().any(|a| a == eff_str) {
        return Some(Value::String(eff_str.to_string()));
    }

    let mapped = match eff_str {
        "high" => pick_first_allowed(&allowed, &["xhigh", "max", "medium", "low"]),
        "xhigh" | "max" => pick_first_allowed(&allowed, &["xhigh", "max", "high", "medium", "low"]),
        "minimal" => pick_first_allowed(&allowed, &["minimal", "low", "medium"]),
        "none" | "0" => {
            if has_enable_thinking {
                return None;
            }
            pick_first_allowed(&allowed, &["none", "minimal", "low", "medium"])
        }
        "medium" => pick_first_allowed(&allowed, &["medium", "high", "xhigh", "low"]),
        "low" => pick_first_allowed(&allowed, &["low", "minimal", "medium"]),
        // Unknown custom strings must pass through unchanged so template validation still rejects them
        _ => None,
    };

    Some(Value::String(mapped.unwrap_or_else(|| eff_str.to_string())))
}

fn extract_content_text(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut texts = Vec::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    if !s.is_empty() {
                        texts.push(s);
                    }
                } else if let Some(s) = p.get("text").and_then(|v| v.as_str()) {
                    if !s.is_empty() {
                        texts.push(s);
                    }
                }
            }
            texts.join("\n")
        }
        _ => String::new(),
    }
}

fn is_image_content_part(part: &Value) -> bool {
    matches!(
        part.get("type").and_then(|v| v.as_str()),
        Some("image_url" | "image" | "input_image")
    )
}

fn messages_have_image_parts(messages: &[Value]) -> bool {
    messages.iter().any(|m| {
        m.get("content")
            .and_then(|v| v.as_array())
            .is_some_and(|parts| parts.iter().any(is_image_content_part))
    })
}

fn has_image_attr_access(code: &str) -> bool {
    let bytes = code.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            i += 1;
            while i < bytes.len() && bytes[i] != b {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i < bytes.len() {
                i += 1;
            }
            continue;
        }
        if b == b'.' {
            let after = &code[i + 1..];
            for attr in ["image_url", "input_image", "images", "image"] {
                if let Some(rest) = after.strip_prefix(attr) {
                    let boundary = rest
                        .as_bytes()
                        .first()
                        .map(|c| !(c.is_ascii_alphanumeric() || *c == b'_'))
                        .unwrap_or(true);
                    if boundary {
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    false
}

/// Detect whether a Jinja template handles image parts explicitly, ignoring `{# ... #}` comments
/// and plain text outside `{% ... %}` / `{{ ... }}` tags (#244).
fn template_supports_image(template_src: &str) -> bool {
    let bytes = template_src.as_bytes();
    let mut i = 0usize;
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' && bytes[i + 1] == b'#' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'#' && bytes[i + 1] == b'}') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'{' && (bytes[i + 1] == b'%' || bytes[i + 1] == b'{') {
            let close_first = if bytes[i + 1] == b'%' { b'%' } else { b'}' };
            i += 2;
            let tag_start = i;
            let mut tag_end = bytes.len();
            while i + 1 < bytes.len() {
                let b = bytes[i];
                if b == b'\'' || b == b'"' {
                    i += 1;
                    while i < bytes.len() && bytes[i] != b {
                        if bytes[i] == b'\\' && i + 1 < bytes.len() {
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                    if i < bytes.len() {
                        i += 1;
                    }
                    continue;
                }
                if b == close_first && bytes[i + 1] == b'}' {
                    tag_end = i;
                    i += 2;
                    break;
                }
                i += 1;
            }
            let tag_inner = &template_src[tag_start..tag_end];
            if extract_quoted_literals(tag_inner)
                .iter()
                .any(|lit| matches!(lit.as_str(), "image" | "image_url" | "input_image"))
            {
                return true;
            }
            if has_image_attr_access(tag_inner) {
                return true;
            }
            continue;
        }
        i += 1;
    }
    false
}

fn choose_image_sentinel(
    messages: &[Value],
    template_src: &str,
    tools: Option<&[Value]>,
    opts: &RenderOptions,
) -> String {
    let msg_json = serde_json::to_string(messages).unwrap_or_default();
    let tools_json = tools
        .and_then(|t| serde_json::to_string(t).ok())
        .unwrap_or_default();
    let docs_json = opts
        .documents
        .as_ref()
        .and_then(|d| serde_json::to_string(d).ok())
        .unwrap_or_default();
    let kwargs_json = serde_json::to_string(&opts.chat_template_kwargs).unwrap_or_default();
    let mut idx = 0u64;
    loop {
        let cand = format!("__SPARK_PLUG_MM_IMG_SENTINEL_{}__", idx);
        if !msg_json.contains(&cand)
            && !template_src.contains(&cand)
            && !tools_json.contains(&cand)
            && !docs_json.contains(&cand)
            && !kwargs_json.contains(&cand)
        {
            return cand;
        }
        idx += 1;
    }
}

fn replace_sentinel_with_spans(
    rendered: &str,
    sentinel: &str,
    replacement: &str,
) -> (String, Vec<(usize, usize)>) {
    let mut out = String::with_capacity(rendered.len());
    let mut spans = Vec::new();
    let mut rest = rendered;
    while let Some(pos) = rest.find(sentinel) {
        out.push_str(&rest[..pos]);
        let start = out.len();
        out.push_str(replacement);
        let end = out.len();
        spans.push((start, end));
        rest = &rest[pos + sentinel.len()..];
    }
    out.push_str(rest);
    (out, spans)
}

fn normalize_messages_for_jinja(
    messages: &[Value],
    supports_developer: bool,
    requires_initial_system: bool,
    template_supports_image: bool,
    image_placeholder: Option<&str>,
) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len());
    for (idx, msg) in messages.iter().enumerate() {
        let mut obj = msg.as_object().cloned().unwrap_or_default();
        let role = obj
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();

        if role == "developer" && !supports_developer {
            let mut merged_into_first = false;
            if let Some(first) = out.first_mut().and_then(|v: &mut Value| v.as_object_mut()) {
                if first.get("role").and_then(|r| r.as_str()) == Some("system") {
                    let dev_text = extract_content_text(obj.get("content"));
                    if !dev_text.is_empty() {
                        match first.get_mut("content") {
                            Some(Value::String(s)) => {
                                if s.is_empty() {
                                    *s = dev_text;
                                } else {
                                    s.push_str("\n\n");
                                    s.push_str(&dev_text);
                                }
                            }
                            Some(Value::Array(arr)) => {
                                let text_part = if arr.is_empty() {
                                    dev_text
                                } else {
                                    format!("\n\n{}", dev_text)
                                };
                                arr.push(json!({"type": "text", "text": text_part}));
                            }
                            _ => {
                                first.insert("content".to_string(), Value::String(dev_text));
                            }
                        }
                    }
                    merged_into_first = true;
                }
            }
            if merged_into_first {
                continue;
            }
            obj.insert("role".to_string(), Value::String("system".to_string()));
            if !out.is_empty() && requires_initial_system {
                out.insert(0, Value::Object(obj));
                continue;
            }
        }

        if role == "tool" && obj.get("name").and_then(|v| v.as_str()).unwrap_or("").is_empty() {
            if let Some(tcid) = obj.get("tool_call_id").and_then(|v| v.as_str()) {
                if let Some(found_name) = lookup_tool_name(&messages[..idx], tcid) {
                    obj.insert("name".to_string(), Value::String(found_name));
                }
            }
        }

        if role == "assistant" {
            if let Some(Value::Array(tcs)) = obj.get_mut("tool_calls") {
                for tc in tcs.iter_mut() {
                    if let Some(func) = tc.get_mut("function").and_then(|f| f.as_object_mut()) {
                        if let Some(Value::String(arg_str)) = func.get("arguments") {
                            if arg_str.trim().is_empty() {
                                func.insert("arguments".to_string(), Value::Object(Map::new()));
                            } else if let Ok(Value::Object(parsed_map)) =
                                serde_json::from_str::<Value>(arg_str)
                            {
                                func.insert(
                                    "arguments".to_string(),
                                    Value::Object(parsed_map),
                                );
                            }
                        }
                    }
                }
            }
        }

        if !template_supports_image {
            let ph = image_placeholder.unwrap_or("<|content_image|>");
            if let Some(Value::Array(parts)) = obj.get_mut("content") {
                for part in parts.iter_mut() {
                    if is_image_content_part(part) && part.get("text").is_none() {
                        if let Some(pobj) = part.as_object_mut() {
                            pobj.insert("text".to_string(), Value::String(ph.to_string()));
                        }
                    }
                }
            }
        }

        out.push(Value::Object(obj));
    }
    out
}

fn lookup_tool_name(prior_messages: &[Value], tool_call_id: &str) -> Option<String> {
    for prev in prior_messages.iter().rev() {
        if prev.get("role").and_then(|r| r.as_str()) == Some("assistant") {
            if let Some(tcs) = prev.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if tc.get("id").and_then(|v| v.as_str()) == Some(tool_call_id) {
                        if let Some(n) = tc
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                        {
                            return Some(n.to_string());
                        }
                    }
                }
            }
        }
    }
    None
}

/// Built-in Inkling-2-Mini renderer preserving exact parity with `server.rs::build_inkling_prompt`,
/// extended with `#19` (`role: "developer"`), `#20` (`add_generation_prompt`, `continue_final_message`),
/// `#21` (`chat_template_kwargs.enable_thinking`), and `#27` (`thinking.budget_tokens`).
fn render_inkling_fallback(
    messages: &[Value],
    tools: Option<&[Value]>,
    opts: &RenderOptions,
    reasoning: &ResolvedReasoning,
) -> (String, Vec<(usize, usize)>) {
    let effort_str = &reasoning.inkling_effort;
    let mut out = String::new();
    let mut image_marker_spans = Vec::new();

    if let Some(tool_arr) = tools.filter(|a| !a.is_empty()) {
        let mut specs = Vec::with_capacity(tool_arr.len());
        for t in tool_arr {
            let fn_obj = t.get("function").unwrap_or(t);
            let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let desc = fn_obj
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let params = fn_obj
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({}));
            let ttype = t.get("type").and_then(|v| v.as_str()).unwrap_or("function");
            specs.push(json!({
                "description": desc,
                "name": name,
                "parameters": params,
                "type": ttype,
            }));
        }
        out.push_str("<|message_system|>tool_declare<|content_xml|>");
        if let Ok(s) = serde_json::to_string(&specs) {
            out.push_str(&s);
        }
        out.push_str("<|end_message|>");
    }

    let mut effort_emitted = false;
    let total_msgs = messages.len();
    for (idx, m) in messages.iter().enumerate() {
        let is_last = idx + 1 == total_msgs;
        let continue_this_msg = is_last && opts.continue_final_message;
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");

        if !effort_emitted && role != "system" && role != "developer" {
            out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            out.push_str(effort_str);
            out.push_str("<|end_message|>");
            effort_emitted = true;
        }

        let mut rtok = match role {
            "system" | "developer" => "<|message_system|>".to_string(),
            "assistant" => "<|message_model|>".to_string(),
            "tool" => "<|message_tool|>".to_string(),
            _ => "<|message_user|>".to_string(),
        };

        if role == "tool" {
            if let Some(n) = m
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                rtok.push_str(n);
            } else if let Some(tcid) = m.get("tool_call_id").and_then(|v| v.as_str()) {
                if let Some(found) = lookup_tool_name(messages, tcid) {
                    rtok.push_str(&found);
                }
            }
        } else if role == "assistant" {
            if let Some(n) = m
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                rtok.push_str(n);
            }
        }

        let has_tcs = role == "assistant"
            && m.get("tool_calls")
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false);

        let has_nonempty_content = match m.get("content") {
            Some(Value::String(s)) => !s.is_empty(),
            Some(Value::Array(parts)) => !parts.is_empty(),
            _ => false,
        };

        if role == "assistant" {
            if let Some(rc) = m
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
            {
                out.push_str(&rtok);
                out.push_str("<|content_thinking|>");
                out.push_str(rc);
                if !(continue_this_msg && !has_nonempty_content && !has_tcs) {
                    out.push_str("<|end_message|>");
                }
            }
        }

        match m.get("content") {
            Some(Value::String(s)) => {
                let has_tc_or_rc = role == "assistant"
                    && (has_tcs
                        || m.get("reasoning_content")
                            .and_then(|v| v.as_str())
                            .map(|r| !r.is_empty())
                            .unwrap_or(false));
                if !s.is_empty() || !has_tc_or_rc {
                    out.push_str(&rtok);
                    out.push_str("<|content_text|>");
                    out.push_str(s);
                    if !(continue_this_msg && !has_tcs) {
                        out.push_str("<|end_message|>");
                    }
                }
            }
            Some(Value::Array(parts)) => {
                let nparts = parts.len();
                for (pidx, part) in parts.iter().enumerate() {
                    let is_last_part = pidx + 1 == nparts;
                    let text_opt = part
                        .as_str()
                        .or_else(|| part.get("text").and_then(|v| v.as_str()));
                    if let Some(txt) = text_opt {
                        out.push_str(&rtok);
                        out.push_str("<|content_text|>");
                        out.push_str(txt);
                        if !(continue_this_msg && is_last_part && !has_tcs) {
                            out.push_str("<|end_message|>");
                        }
                    } else if is_image_content_part(part) {
                        out.push_str(&rtok);
                        let start = out.len();
                        out.push_str("<|content_image|>");
                        let end = out.len();
                        image_marker_spans.push((start, end));
                        if !(continue_this_msg && is_last_part && !has_tcs) {
                            out.push_str("<|end_message|>");
                        }
                    }
                }
            }
            _ => {}
        }

        if role == "assistant" {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    if let Some(func) = tc.get("function") {
                        let name = func.get("name").and_then(|n| n.as_str()).unwrap_or("");
                        let args_val = match func.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}))
                            }
                            Some(v) => v.clone(),
                            None => json!({}),
                        };
                        let name_json =
                            serde_json::to_string(name).unwrap_or_else(|_| "\"\"".into());
                        let args_json =
                            crate::tool_parser::canonicalize_tool_args_json(Some(name), &args_val);
                        out.push_str("<|message_model|>");
                        out.push_str(name);
                        out.push_str("<|content_invoke_tool_json|>");
                        out.push_str(&format!("{{\"name\":{},\"args\":{}}}", name_json, args_json));
                        out.push_str("<|end_message|>");
                    }
                }
            }
            if !continue_this_msg {
                out.push_str("<|content_model_end_sampling|>");
            }
        }
    }

    if !effort_emitted {
        out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
        out.push_str(effort_str);
        out.push_str("<|end_message|>");
    }

    if opts.add_generation_prompt
        && !opts.continue_final_message
        && tools.is_none()
        && effort_str == "0"
    {
        out.push_str("<|message_model|><|content_text|>");
    }

    (out, image_marker_spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    struct TempDirGuard(std::path::PathBuf);
    impl TempDirGuard {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!("spark_plug-ct-test-{}", Uuid::new_v4()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_inkling_fallback_parity_and_extensions() {
        let engine = ChatTemplateEngine::inkling_fallback();

        // Standard user/system/tools + tool_call_id lookup parity
        let payload = json!({
            "reasoning_effort": "high",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run shell",
                    "parameters": {"type": "object"}
                }
            }],
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "developer", "content": "Follow security policy."},
                {"role": "user", "content": "check pwd"},
                {
                    "role": "assistant",
                    "reasoning_content": "I will run pwd.",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": "{\"cmd\":\"pwd\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "/tmp"}
            ]
        });

        let rendered = engine.render_payload(&payload).unwrap();
        assert!(rendered.text.contains("<|message_system|>tool_declare<|content_xml|>"));
        assert!(rendered.text.contains("<|message_system|><|content_text|>Be concise.<|end_message|>"));
        assert!(rendered.text.contains("<|message_system|><|content_text|>Follow security policy.<|end_message|>"));
        assert!(rendered.text.contains("<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"));
        assert!(rendered.text.contains("<|message_model|><|content_thinking|>I will run pwd.<|end_message|>"));
        assert!(rendered.text.contains("<|message_model|>bash<|content_invoke_tool_json|>{\"name\":\"bash\",\"args\":{\"cmd\":\"pwd\"}}<|end_message|><|content_model_end_sampling|>"));
        assert!(rendered.text.contains("<|message_tool|>bash<|content_text|>/tmp<|end_message|>"));

        // #20: add_generation_prompt: false
        let no_gen = engine
            .render_payload(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "add_generation_prompt": false
            }))
            .unwrap();
        assert!(!no_gen.text.ends_with("<|message_model|><|content_text|>"));

        // #20: continue_final_message: true strips trailing end markers
        let cont = engine
            .render_payload(&json!({
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "Sure, here is "}
                ],
                "continue_final_message": true
            }))
            .unwrap();
        assert!(cont.text.ends_with("<|message_model|><|content_text|>Sure, here is "));

        // #20: conflict error if both explicitly true
        let err = engine.render_payload(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "add_generation_prompt": true,
            "continue_final_message": true
        }));
        assert!(err.is_err());

        // #27: Anthropic thinking.budget_tokens mapping
        let anth = engine
            .render_payload(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled", "budget_tokens": 12000}
            }))
            .unwrap();
        assert_eq!(anth.resolved_reasoning_effort.as_deref(), Some("0.7"));
        assert_eq!(anth.resolved_thinking_budget, Some(12000));
        assert!(anth.text.contains("Thinking effort level: 0.7"));

        let anth_off = engine
            .render_payload(&json!({
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"}
            }))
            .unwrap();
        assert_eq!(anth_off.resolved_reasoning_effort.as_deref(), Some("0"));
        assert!(!anth_off.enable_thinking);
    }

    #[test]
    fn test_qwen35_real_jinja_constructs_and_loading_precedence() {
        let dir = TempDirGuard::new();
        // Exercise real Qwen3.5 Jinja constructs: namespace, messages[::-1], raise_exception,
        // |tojson, |items, |string, loop.previtem, {% generation %}, .startswith(), .endswith().
        let qwen_template = r#"{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) -%}
{%- for message in messages[::-1] -%}
    {%- if ns.multi_step_tool and message.role == "user" -%}
        {%- if not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) -%}
            {%- set ns.multi_step_tool = false -%}
            {%- set ns.last_query_index = (messages|length - 1) - loop.index0 -%}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if tools -%}
<|im_start|>system
{{ tools | tojson(ensure_ascii=False) }}
{%- if messages[0].role == 'system' %}
{{ messages[0].content }}
{%- endif %}<|im_end|>
{%- endif -%}
{%- for message in messages -%}
{%- if message.role == 'system' -%}
{%- if not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif -%}
{%- if not tools %}<|im_start|>system
{{ message.content }}<|im_end|>
{% endif -%}
{%- elif message.role == 'user' -%}
<|im_start|>user
{{ message.content }}<|im_end|>
{%- elif message.role == 'assistant' -%}
<|im_start|>assistant
{%- generation -%}
{{ message.content }}
{%- if message.tool_calls -%}
{%- for tc in message.tool_calls -%}
<tool_call>
<function={{ tc.function.name }}>
{%- for k, v in tc.function.arguments|items -%}
<parameter={{ k }}>{{ v | string }}</parameter>
{%- endfor -%}
</function>
</tool_call>
{%- endfor -%}
{%- endif -%}
<|im_end|>
{%- endgeneration -%}
{%- elif message.role == 'tool' -%}
{%- if loop.previtem and loop.previtem.role != 'tool' %}<|im_start|>user
{% endif -%}
<tool_response>{{ message.content }}</tool_response>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<|im_start|>assistant
{%- if enable_thinking is defined and enable_thinking is false %}<think>

</think>
{%- endif -%}
{%- endif -%}"#;

        fs::write(dir.0.join("chat_template.jinja"), qwen_template).unwrap();
        fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"eos_token": "<|im_end|>", "bos_token": null, "clean_up_tokenization_spaces": false}"#,
        )
        .unwrap();

        let engine = ChatTemplateEngine::load(None, Some(&dir.0)).unwrap();
        assert!(!engine.is_inkling_fallback);
        assert_eq!(engine.metadata.eos_token.as_deref(), Some("<|im_end|>"));
        assert_eq!(engine.metadata.clean_up_tokenization_spaces, Some(false));

        let payload = json!({
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {}}}],
            "chat_template_kwargs": {"enable_thinking": false, "messages": "ignored_overwrite"},
            "messages": [
                {"role": "system", "content": "Sys."},
                {"role": "developer", "content": "Dev."},
                {"role": "user", "content": "Read foo.rs"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_r",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\":\"foo.rs\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_r", "content": "fn main() {}"}
            ]
        });

        let rendered = engine.render_payload(&payload).unwrap();
        // Developer message merged into system so loop.first check passes!
        assert!(rendered.text.contains("Sys.\n\nDev."));
        // |items iterated JSON arguments string converted to object
        assert!(rendered.text.contains("<function=read_file><parameter=path>foo.rs</parameter></function>"));
        // chat_template_kwargs enable_thinking=false worked, and messages wasn't overwritten
        assert!(rendered.text.contains("<think>\n\n</think>"));

        // continue_final_message strips trailing <|im_end|>
        let cont = engine
            .render_payload(&json!({
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "Hello "}
                ],
                "continue_final_message": true
            }))
            .unwrap();
        assert!(cont.text.ends_with("Hello "));

        // Priority 1: inline explicit --chat-template overrides directory
        let inline_eng = ChatTemplateEngine::load(
            Some("{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"),
            Some(&dir.0),
        )
        .unwrap();
        let r2 = inline_eng
            .render_payload(&json!({"messages": [{"role": "user", "content": "ping"}]}))
            .unwrap();
        assert_eq!(r2.text, "[user]ping");
    }

    #[test]
    fn test_tokenizer_config_named_templates_array() {
        let dir = TempDirGuard::new();
        fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{
                "eos_token": {"content": "</s>"},
                "chat_template": [
                    {"name": "default", "template": "{% for m in messages %}D:{{ m.content }}{% endfor %}"},
                    {"name": "tool_use", "template": "{% for m in messages %}T:{{ m.content }}{% endfor %}"}
                ]
            }"#,
        )
        .unwrap();

        let eng = ChatTemplateEngine::load(None, Some(&dir.0)).unwrap();
        assert_eq!(eng.metadata.eos_token.as_deref(), Some("</s>"));

        let no_tools = eng
            .render_payload(&json!({"messages": [{"role": "user", "content": "hi"}]}))
            .unwrap();
        assert_eq!(no_tools.text, "D:hi");

        let with_tools = eng
            .render_payload(&json!({
                "tools": [{"type": "function", "function": {"name": "x"}}],
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
        assert_eq!(with_tools.text, "T:hi");
    }

    #[test]
    fn test_upstream_inkling2_mini_jinja_constructs_and_reasoning_adaptation() {
        // Exercises upstream Inkling-2-Mini chat_template.jinja constructs:
        // macro, effort_map, |float, dictsort(case_sensitive=true), endset, generation, tojson
        let inkling_jinja = r#"{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- macro emit_thinking_effort() -%}
    {%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
    {%- if eff is string -%}
        {%- set val = effort_map.get(eff | trim | lower, 0.9) -%}
    {%- else -%}
        {%- set val = eff | float -%}
    {%- endif -%}
<|message_system|><|content_text|>Thinking effort level: {{ 0 if val == 0 else val }}<|end_message|>
{%- endmacro -%}
{%- if tools -%}
<|message_system|>tool_declare<|content_xml|>{{ tools | tojson(sort_keys=true, separators=(",", ":")) }}<|end_message|>
{%- endif -%}
{%- set ns = namespace(emitted_effort=false) -%}
{%- for message in messages -%}
    {%- if not ns.emitted_effort and message.role != "system" -%}
        {{- emit_thinking_effort() -}}
        {%- set ns.emitted_effort = true -%}
    {%- endif -%}
    {%- set rendered -%}
        {%- if message.content is string -%}
            {{- role_token[message.role] -}}<|content_text|>{{- message.content -}}<|end_message|>
        {%- elif message.content is iterable -%}
            {%- for p in message.content -%}
                {{- role_token[message.role] -}}<|content_text|>{{- p.text -}}<|end_message|>
            {%- endfor -%}
        {%- endif -%}
        {%- if message.role == "assistant" and message.tool_calls -%}
            {%- for tc in message.tool_calls -%}
                {%- if tc.function.arguments is not mapping -%}
                    {{- raise_exception("tool call arguments must be a parsed object") -}}
                {%- endif -%}
                <|message_model|>{{- tc.function.name -}}<|content_invoke_tool_json|>{"name":{{- tc.function.name | tojson -}},"args":{
                {%- for k, v in tc.function.arguments | dictsort(case_sensitive=true) -%}
                    {%- if not loop.first %},{% endif -%}{{- k | tojson -}}:{{- v | tojson(sort_keys=true, separators=(",", ":")) -}}
                {%- endfor -%}
                }}<|end_message|>
            {%- endfor -%}
        {%- endif -%}
    {%- endset -%}
    {%- if message.role == "assistant" -%}
        {%- generation -%}{{- rendered -}}{%- endgeneration -%}
    {%- else -%}
        {{- rendered -}}
    {%- endif -%}
{%- endfor -%}"#;

        let eng = ChatTemplateEngine::load(Some(inkling_jinja), None).unwrap();

        // 1. Numeric float 0.5 preserved (not quantized to 0.7), whitespace tool_calls.arguments -> {},
        //    dictsort(case_sensitive=true) orders uppercase 'B' before lowercase 'a'
        let r_float = eng
            .render_payload(&json!({
                "reasoning_effort": 0.5,
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "SYS_ARR"}]},
                    {"role": "developer", "content": "DEV_TXT"},
                    {"role": "user", "content": "go"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "1", "type": "function", "function": {"name": "ping", "arguments": "   "}},
                            {"id": "2", "type": "function", "function": {"name": "sort_check", "arguments": "{\"a\":1,\"B\":2}"}}
                        ]
                    }
                ]
            }))
            .unwrap();
        assert!(r_float.text.contains("Thinking effort level: 0.5<|end_message|>"));
        assert!(r_float.text.contains("SYS_ARR"));
        assert!(r_float.text.contains("DEV_TXT"));
        assert!(r_float.text.contains("<|message_model|>ping<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{}}<|end_message|>"));
        assert!(r_float.text.contains("\"args\":{\"B\":2,\"a\":1}"));

        // 2. thinking: disabled -> maps to "none" -> Thinking effort level: 0 (not 0.9)
        let r_off = eng
            .render_payload(&json!({
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
        assert!(r_off.text.contains("Thinking effort level: 0<|end_message|>"));
    }

    #[test]
    fn test_qwen35_reasoning_kwargs_protection_and_developer_hoisting() {
        let qwen_effort_tmpl = r#"{%- if enable_thinking is undefined or enable_thinking is true -%}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}
    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') -%}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') -}}
    {%- endif -%}
{%- endif -%}
{%- if tools -%}T:{{ tools | tojson }}|{%- endif -%}
{%- for message in messages -%}
    {%- if message.role == 'system' -%}
        {%- if not loop.first -%}{{- raise_exception('System message must be at the beginning.') -}}{%- endif -%}
        [SYS:{%- if message.content is string -%}{{ message.content }}{%- else -%}{%- for p in message.content -%}{{ p.text }}{%- endfor -%}{%- endif -%}]
    {%- elif message.role == 'user' -%}
        [USR:{{ message.content }}]
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    [GEN:{{ resolved_reasoning_effort|default('off') }}]
{%- endif -%}"#;

        let eng = ChatTemplateEngine::load(Some(qwen_effort_tmpl), None).unwrap();

        // 1. reasoning_effort: "high" -> adapted to "xhigh"
        let r_high = eng
            .render_payload(&json!({
                "reasoning_effort": "high",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
        assert!(r_high.text.contains("[GEN:xhigh]"));

        // 2. thinking.budget_tokens: 25000 -> adapted to "xhigh"
        let r_budget = eng
            .render_payload(&json!({
                "thinking": {"type": "enabled", "budget_tokens": 25000},
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
        assert!(r_budget.text.contains("[GEN:xhigh]"));

        // 3. Unknown invalid reasoning_effort still fails template validation (400)
        let r_bad = eng.render_payload(&json!({
            "reasoning_effort": "bogus_effort",
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert!(r_bad.is_err());

        // 4. chat_template_kwargs cannot overwrite tools or add_generation_prompt
        let r_prot = eng
            .render_payload(&json!({
                "tools": [{"type": "function", "function": {"name": "real_tool"}}],
                "add_generation_prompt": true,
                "chat_template_kwargs": {
                    "tools": [{"type": "function", "function": {"name": "evil_tool"}}],
                    "add_generation_prompt": false,
                    "documents": ["evil_doc"]
                },
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
        assert!(r_prot.text.contains("real_tool"));
        assert!(!r_prot.text.contains("evil_tool"));
        assert!(r_prot.text.contains("[GEN:"));

        // 5. Array system.content + developer preserves CRITICAL_SYS_RULE and appends DEV_RULE
        let r_arr = eng
            .render_payload(&json!({
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": "CRITICAL_SYS_RULE"}]},
                    {"role": "developer", "content": "DEV_RULE"},
                    {"role": "user", "content": "hi"}
                ]
            }))
            .unwrap();
        assert!(r_arr.text.contains("CRITICAL_SYS_RULE"));
        assert!(r_arr.text.contains("DEV_RULE"));

        // 6. Post-user developer message hoisted to index 0 when template requires loop.first
        let r_hoist = eng
            .render_payload(&json!({
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "developer", "content": "Be strict"}
                ]
            }))
            .unwrap();
        assert!(r_hoist.text.starts_with("[SYS:Be strict][USR:Hello]"));
    }

    #[test]
    fn test_extract_allowed_efforts_utf8_boundary_and_float_passthrough() {
        // 1. Exact Reviewer reproducer: multi-byte '—' straddling pos - 64 before `not in (`
        let pad_em = "—".repeat(25);
        let tmpl_em = format!(
            "{{# {} #}}{{% if reasoning_effort not in ('low', 'high') %}}{{% endif %}}{{{{ messages[0].content }}}}",
            pad_em
        );
        let eng_em = ChatTemplateEngine::load(Some(&tmpl_em), None).unwrap();
        let res_em = eng_em
            .render_payload(&json!({
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "ok"}]
            }))
            .unwrap();
        assert_eq!(res_em.text, "ok");

        // 2. Emoji '🦀' (4 bytes) and CJK (3 bytes) straddling pos - 64 right inside `effort` context
        for pad in ["🦀".repeat(20), "日本語テスト".repeat(10)] {
            for offset in 0..4usize {
                let prefix_pad = "a".repeat(offset);
                let tmpl = format!(
                    "{{# {}{} #}}{{% set r = reasoning_effort|default('xhigh') %}}{{% if r not in ('xhigh', 'low') %}}{{{{ raise_exception('bad effort') }}}}{{% endif %}}{{{{ r }}}}",
                    prefix_pad, pad
                );
                let eng = ChatTemplateEngine::load(Some(&tmpl), None).unwrap();
                // "high" adapts to "xhigh" -> extracted allowed efforts cleanly without panic
                let r = eng
                    .render_payload(&json!({
                        "reasoning_effort": "high",
                        "messages": [{"role": "user", "content": "hi"}]
                    }))
                    .unwrap();
                assert_eq!(r.text, "xhigh");
            }
        }

        // 3. Numeric reasoning_effort on float-supporting template passes through without clamping 1.5 -> 0.99
        let float_tmpl = r#"{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}
{%- set val = eff | float -%}
{%- if val < 0 or val > 0.99 -%}{{- raise_exception('reasoning_effort out of range') -}}{%- endif -%}
Effort:{{ val }}|{{ messages[0].content }}"#;
        let float_eng = ChatTemplateEngine::load(Some(float_tmpl), None).unwrap();

        let r_ok = float_eng
            .render_payload(&json!({
                "reasoning_effort": 0.5,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
        assert_eq!(r_ok.text, "Effort:0.5|hi");

        let r_oob = float_eng.render_payload(&json!({
            "reasoning_effort": 1.5,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert!(r_oob.is_err(), "1.5 should not be silently clamped to 0.99");
    }

    #[test]
    fn test_float_only_template_without_enable_thinking_or_effort_map() {
        let tmpl = r#"{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}{%- set val = eff | float -%}{{ val }}"#;
        let eng = ChatTemplateEngine::load(Some(tmpl), None).unwrap();

        let r_omitted = eng
            .render_payload(&json!({
                "messages": [{"role": "user", "content": "Hi"}]
            }))
            .unwrap();
        assert_eq!(r_omitted.text, "0.0");
        assert!(!r_omitted.enable_thinking);

        let r_zero = eng
            .render_payload(&json!({
                "max_thinking_tokens": 0,
                "messages": [{"role": "user", "content": "Hi"}]
            }))
            .unwrap();
        assert_eq!(r_zero.text, "0.0");
        assert!(!r_zero.enable_thinking);

        let r_none = eng
            .render_payload(&json!({
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "Hi"}]
            }))
            .unwrap();
        assert_eq!(r_none.text, "0.0");
        assert!(!r_none.enable_thinking);

        let r_tools = eng
            .render_payload(&json!({
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
            }))
            .unwrap();
        assert_eq!(r_tools.text, "0.7");
        assert!(r_tools.enable_thinking);

        let r_tools_disabled = eng
            .render_payload(&json!({
                "max_thinking_tokens": 0,
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
            }))
            .unwrap();
        assert_eq!(r_tools_disabled.text, "0.0");
        assert!(!r_tools_disabled.enable_thinking);
    }

    #[test]
    fn test_inkling_template_has_tools_reasoning_default_vs_explicit_disable() {
        let eng = ChatTemplateEngine::inkling_fallback();
        let tool_def = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]);

        let r_no_tools = eng
            .render_payload(&json!({
                "messages": [{"role": "user", "content": "Hi"}]
            }))
            .unwrap();
        assert!(r_no_tools.text.contains("Thinking effort level: 0<|end_message|>"));
        assert!(!r_no_tools.enable_thinking);

        let r_with_tools = eng
            .render_payload(&json!({
                "messages": [{"role": "user", "content": "Call get_weather"}],
                "tools": tool_def
            }))
            .unwrap();
        assert!(r_with_tools.text.contains("Thinking effort level: 0.7<|end_message|>"));
        assert!(r_with_tools.enable_thinking);

        let r_tools_explicit = eng
            .render_payload(&json!({
                "reasoning_effort": "medium",
                "messages": [{"role": "user", "content": "Call get_weather"}],
                "tools": tool_def
            }))
            .unwrap();
        assert!(r_tools_explicit.text.contains("Thinking effort level: 0.7<|end_message|>"));
        assert!(r_tools_explicit.enable_thinking);

        let r_tools_disable = eng
            .render_payload(&json!({
                "max_thinking_tokens": 0,
                "messages": [{"role": "user", "content": "Call get_weather"}],
                "tools": tool_def
            }))
            .unwrap();
        assert!(r_tools_disable.text.contains("Thinking effort level: 0<|end_message|>"));
        assert!(!r_tools_disable.enable_thinking);
    }

    #[test]
    fn test_template_supports_image_comment_and_literal_marker_collision_safety() {
        // 1. Jinja comment containing "image", "image_url", and .image must NOT trigger template_supports_image
        let comment_only_tmpl = r#"{# TODO: support image, "image_url", and p.image later #}{% for m in messages %}{% for p in m.content %}[{{ p.text }}]{% endfor %}{% endfor %}"#;
        assert!(!template_supports_image(comment_only_tmpl));

        let plain_text_tmpl = r#"image {% for m in messages %}{{ m.image_id }}{% endfor %}"#;
        assert!(!template_supports_image(plain_text_tmpl));

        assert!(template_supports_image(
            r#"{% for p in m.content %}{% if p.type == 'image_url' %}<|image|>{% endif %}{% endfor %}"#
        ));
        assert!(template_supports_image(
            r#"{% for p in m.content %}{% if p.type == "input_image" %}<|image|>{% endif %}{% endfor %}"#
        ));
        assert!(template_supports_image(
            r#"{% for p in m.content %}{% if p.image is defined %}{{ p.image }}{% endif %}{% endfor %}"#
        ));
        assert!(template_supports_image(
            r#"{% for img in m.images %}<|image|>{% endfor %}"#
        ));

        // 2. Literal "<|content_image|>" in user text alongside a real image (Jinja path + sentinel collision)
        let jinja_eng = ChatTemplateEngine::load(Some(comment_only_tmpl), None).unwrap();
        let rendered_jinja = jinja_eng
            .render_payload(&json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "echo <|content_image|> and __SPARK_PLUG_MM_IMG_SENTINEL_0__"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
                    ]
                }]
            }))
            .unwrap();
        assert_eq!(rendered_jinja.image_marker_spans.len(), 1);
        let (s0, e0) = rendered_jinja.image_marker_spans[0];
        assert_eq!(&rendered_jinja.text[s0..e0], "<|content_image|>");
        // First literal "<|content_image|>" in user text must precede the actual image span!
        let lit_pos = rendered_jinja.text.find("<|content_image|>").unwrap();
        assert!(lit_pos < s0);
        assert!(rendered_jinja.text.contains("__SPARK_PLUG_MM_IMG_SENTINEL_0__"));

        // 3. Literal "<|content_image|>" in user text alongside a real image (Inkling fallback path)
        let fb_eng = ChatTemplateEngine::inkling_fallback();
        let rendered_fb = fb_eng
            .render_payload(&json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "literal <|content_image|> here"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
                    ]
                }]
            }))
            .unwrap();
        assert_eq!(rendered_fb.image_marker_spans.len(), 1);
        let (fs0, fe0) = rendered_fb.image_marker_spans[0];
        assert_eq!(&rendered_fb.text[fs0..fe0], "<|content_image|>");
        assert!(rendered_fb.text.find("<|content_image|>").unwrap() < fs0);
    }
}
