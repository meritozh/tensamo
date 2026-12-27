//! Wire formats shared by the OpenAI and Anthropic endpoints.
use anyhow::{Context, Result, ensure};
use axum::response::sse::Event;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
use tensa::guidance::ResponseFormat;
use tensa_server::ShutdownSignal;
use tokio::sync::mpsc::Sender;

pub struct Request {
    pub format: ResponseFormat,
    forced_tool: Option<String>,
    pub messages: Vec<Value>,
    pub tools: Vec<Value>,
    pub model: String,
    pub stream: bool,
    pub max: usize,
    pub context: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub thinking: bool,
    pub stop: Vec<String>,
}

// With a fixed function the model only needs to generate its arguments. Native
// tool channels and the JSON grammar are mutually exclusive in Tensa.
fn forced_function<'a>(choice: &Value, tools: &'a [Value]) -> Result<Option<&'a Value>> {
    let tool = match choice {
        Value::Null => return Ok(None),
        Value::String(s) if s == "auto" => return Ok(None),
        Value::String(s) if s == "required" => {
            ensure!(
                tools.len() == 1,
                "tool_choice required needs exactly one function or an explicit function name"
            );
            &tools[0]
        }
        Value::Object(_) if choice["type"] == "function" => {
            let name = choice["function"]["name"]
                .as_str()
                .context("Missing tool_choice function name")?;
            let mut matches = tools.iter().filter(|t| t["function"]["name"] == name);
            let tool = matches.next().context("Unknown tool_choice function")?;
            ensure!(matches.next().is_none(), "Ambiguous tool_choice function");
            tool
        }
        _ => anyhow::bail!("Unsupported tool_choice"),
    };
    ensure!(tool["type"] == "function", "Expected a function tool");
    Ok(Some(&tool["function"]))
}

fn function_format(name: &str, function: &Value) -> Result<ResponseFormat> {
    ensure!(
        !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')),
        "Invalid function name"
    );
    let mut schema = function
        .get("parameters")
        .cloned()
        .unwrap_or_else(|| json!({"type":"object","additionalProperties":false}));
    let params = schema
        .as_object_mut()
        .context("Expected a function parameters schema")?;
    ensure!(
        params.entry("type").or_insert(json!("object")) == "object",
        "Function parameters must describe an object"
    );
    let format = ResponseFormat::JsonSchema {
        name: name.into(),
        description: function["description"].as_str().map(str::to_owned),
        schema,
        strict: true,
    };
    format.validate_bounds()?;
    Ok(format)
}

fn text(content: &Value) -> String {
    if let Some(s) = content.as_str() {
        return s.into();
    }
    content
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| p["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

impl Request {
    pub fn parse(body: Value, anthropic: bool, context: usize) -> Result<Self> {
        let mut messages = Vec::new();
        if let Some(system) = body.get("system") {
            messages.push(json!({"role":"system","content":text(system)}));
        }
        let input = body["messages"]
            .as_array()
            .context("Expected messages array")?;
        ensure!(!input.is_empty(), "Empty messages");
        for msg in input {
            ensure!(msg["role"].is_string(), "Missing message role");
            let mut msg = msg.clone();
            let mut calls = msg["tool_calls"].as_array().cloned().unwrap_or_default();
            if let Some(parts) = msg["content"].as_array() {
                let mut content = vec![];
                for part in parts {
                    match part["type"].as_str() {
                        Some("tool_use") => calls.push(json!({
                            "id": part["id"], "type": "function",
                            "function": {"name": part["name"], "arguments": part["input"]}
                        })),
                        Some("tool_result") => messages.push(json!({
                            "role": "tool", "tool_call_id": part["tool_use_id"],
                            "content": text(&part["content"])
                        })),
                        Some("image") => {
                            let source = &part["source"];
                            match source["type"].as_str() {
                                Some("base64") => {
                                    let media_type = source["media_type"]
                                        .as_str()
                                        .filter(|s| !s.trim().is_empty())
                                        .context("Missing image source media_type")?;
                                    let data = source["data"]
                                        .as_str()
                                        .filter(|s| !s.trim().is_empty())
                                        .context("Missing image source data")?;
                                    content.push(json!({
                                        "type": "image_url",
                                        "image_url": {"url": format!("data:{media_type};base64,{data}")}
                                    }));
                                }
                                Some("url") => {
                                    anyhow::bail!(
                                        "Remote image URLs are not supported; pass base64 image data"
                                    )
                                }
                                _ => anyhow::bail!("Unsupported Anthropic image source"),
                            }
                        }
                        Some("text" | "image_url") => content.push(part.clone()),
                        Some("thinking" | "redacted_thinking") => {}
                        _ => anyhow::bail!("Unsupported message part"),
                    }
                }
                if content.is_empty() && calls.is_empty() {
                    continue;
                }
                msg["content"] = if content.iter().all(|p| p["type"] == "text") {
                    json!(text(&Value::Array(content)))
                } else {
                    Value::Array(content)
                };
            }
            if msg["content"].is_null() {
                msg["content"] = json!("");
            }
            for call in &mut calls {
                if let Some(s) = call["function"]["arguments"].as_str() {
                    call["function"]["arguments"] = if s.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(s)?
                    };
                }
            }
            msg["tool_calls"] = Value::Array(calls);
            messages.push(msg);
        }
        ensure!(!messages.is_empty(), "Missing message content");
        let mut tools: Vec<Value> = body["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| {
                if anthropic {
                    json!({"type": "function", "function": {
                        "name": t["name"],
                        "description": t["description"].as_str().unwrap_or(""),
                        "parameters": t["input_schema"]
                    }})
                } else {
                    t.clone()
                }
            })
            .collect();
        let stop = match &body[if anthropic { "stop_sequences" } else { "stop" }] {
            Value::Null => vec![],
            Value::String(s) => vec![s.clone()],
            v => serde_json::from_value(v.clone())?,
        };
        let model = body["model"].as_str().unwrap_or_default().to_owned();
        let thinking = body["enable_thinking"]
            .as_bool()
            .or(body["chat_template_kwargs"]["enable_thinking"].as_bool())
            .unwrap_or_else(|| {
                body["thinking"]["type"] == "enabled"
                    || model.ends_with("qwen4-reasoner")
                    || matches!(
                        body["reasoning_effort"].as_str(),
                        Some("low" | "medium" | "high" | "xhigh")
                    )
            });
        let max_val = body
            .get("max_tokens")
            .filter(|v| !v.is_null())
            .or_else(|| body.get("max_completion_tokens").filter(|v| !v.is_null()));
        let max = match max_val {
            None => 1024usize,
            Some(v) => v
                .as_u64()
                .context("Invalid max_tokens: expected positive integer")?
                as usize,
        };
        let context = if context == 0 { 131072 } else { context };
        ensure!(max > 0 && max <= context, "Invalid generation length");
        let temperature = body["temperature"].as_f64().unwrap_or(0.7) as f32;
        let top_p = body["top_p"].as_f64().unwrap_or(1.) as f32;
        ensure!(
            (0.0..=2.).contains(&temperature) && top_p > 0. && top_p <= 1.,
            "Invalid sampling parameters"
        );
        let mut format = match body.get("response_format").filter(|v| !v.is_null()) {
            Some(v) => {
                ensure!(!anthropic, "response_format requires /v1/chat/completions");
                let f: ResponseFormat = serde_json::from_value(v.clone())
                    .map_err(|e| anyhow::anyhow!("Invalid response_format: {e}"))?;
                f.validate_bounds()
                    .map_err(|e| anyhow::anyhow!("Invalid response_format: {e}"))?;
                if let ResponseFormat::JsonSchema { name, schema, .. } = &f {
                    ensure!(
                        !name.trim().is_empty(),
                        "Invalid response_format: schema name must not be empty"
                    );
                    ensure!(
                        schema.is_object() || schema.is_boolean(),
                        "Invalid response_format: schema must be an object or boolean"
                    );
                }
                f
            }
            None => ResponseFormat::Text,
        };
        let mut forced_tool = None;
        if !anthropic && body["tool_choice"] == "none" {
            tools.clear();
        } else if !anthropic && let Some(f) = forced_function(&body["tool_choice"], &tools)? {
            ensure!(
                format == ResponseFormat::Text,
                "Cannot combine response_format with forced tools"
            );
            let name = f["name"].as_str().context("Missing function name")?;
            format = function_format(name, f)?;
            // The grammar restricts syntax. Keep field descriptions in the prompt
            // without opening a native tool channel or adding a second system turn.
            let instruction = format!("Return only the JSON arguments for this function: {f}");
            if let Some(first) = messages.first_mut()
                && first["role"] == "system"
                && let Value::String(content) = &mut first["content"]
            {
                content.push_str("\n\n");
                content.push_str(&instruction);
            } else {
                messages.insert(
                    0,
                    json!({"role":"system","content":instruction,"tool_calls":[]}),
                );
            }
            forced_tool = Some(name.to_owned());
            tools.clear();
        }
        let structured = format != ResponseFormat::Text;
        if structured {
            ensure!(
                tools.is_empty() && stop.is_empty(),
                "Structured response_format cannot be combined with tools or stop"
            );
        }
        let thinking = thinking && !structured;
        Ok(Self {
            format,
            forced_tool,
            messages,
            tools,
            model,
            stream: body["stream"] == true,
            max,
            context,
            temperature,
            top_p,
            top_k: body["top_k"].as_u64().unwrap_or(0).try_into()?,
            seed: body["seed"].as_u64(),
            thinking,
            stop,
        })
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub prompt: usize,
    pub cached: usize,
    pub generated: usize,
    pub ttft: f64,
    pub decode: f64,
    pub mtp: Option<f64>,
    pub length: bool,
}
impl Stats {
    pub fn tps(self) -> f64 {
        if self.decode > 0. {
            self.generated.saturating_sub(1) as f64 / self.decode
        } else {
            0.
        }
    }
    pub fn prefill(self) -> f64 {
        if self.ttft > 0. {
            self.prompt.saturating_sub(self.cached) as f64 / self.ttft
        } else {
            0.
        }
    }
}

pub enum Delta {
    Text(String),
    Thinking(String),
    Tool(String, Value),
}

pub struct Output<'a> {
    req: &'a Request,
    anthropic: bool,
    id: String,
    created: u64,
    tx: Sender<Result<Event, Infallible>>,
    shutdown: ShutdownSignal,
    live: &'a AtomicU64,
    text: String,
    thinking: String,
    calls: Vec<Value>,
    blocks: Vec<Value>,
}

impl<'a> Output<'a> {
    pub fn new(
        req: &'a Request,
        anthropic: bool,
        tx: Sender<Result<Event, Infallible>>,
        shutdown: ShutdownSignal,
        live: &'a AtomicU64,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let id = format!(
            "{}-{created}-{}",
            if anthropic { "msg" } else { "chatcmpl" },
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        Self {
            req,
            anthropic,
            id,
            created,
            tx,
            shutdown,
            live,
            text: String::new(),
            thinking: String::new(),
            calls: vec![],
            blocks: vec![],
        }
    }
    pub fn cancelled(&self) -> bool {
        self.shutdown.is_triggered() || (self.req.stream && self.tx.is_closed())
    }
    #[allow(dead_code)]
    pub fn live_atomic(&self) -> &'a AtomicU64 {
        self.live
    }
    pub fn store_live(live: &AtomicU64, tps: f64) {
        let clamped = if tps.is_finite() && tps > 0.0 {
            tps
        } else {
            0.0
        };
        live.store(clamped.to_bits(), Ordering::Relaxed);
    }
    #[allow(dead_code)]
    pub fn set_live(&self, tps: f64) {
        Self::store_live(self.live, tps);
    }
    #[allow(dead_code)]
    pub fn watch_cancel(
        &self,
        cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> tokio::task::JoinHandle<()> {
        let shutdown = self.shutdown.clone();
        let tx = self.tx.clone();
        let stream = self.req.stream;
        tokio::runtime::Handle::current().spawn(async move {
            if stream {
                tokio::select! {
                    () = shutdown.wait() => {}
                    () = tx.closed() => {}
                }
            } else {
                shutdown.wait().await;
            }
            cancel.store(true, Ordering::Release);
        })
    }
    fn send(&self, event: Event) {
        // Bound producer memory even when a client stops reading. Shutdown
        // must also interrupt a worker waiting for channel capacity.
        if self.req.stream {
            tokio::runtime::Handle::current().block_on(async {
                tokio::select! {_=self.shutdown.wait()=>{},_=self.tx.send(Ok(event))=>{}}
            });
        }
    }
    fn event(&self, kind: &str, mut value: Value) {
        if !self.req.stream {
            return;
        }
        value["type"] = json!(kind);
        self.send(Event::default().event(kind).data(value.to_string()))
    }
    fn chunk(&self, delta: Value, reason: Value) -> Value {
        json!({
            "id":self.id, "created":self.created, "object":"chat.completion.chunk",
            "model":self.req.model, "choices":[{"index":0,"delta":delta,"finish_reason":reason}]
        })
    }
    pub fn start(&self, prompt: usize) {
        if !self.req.stream {
            return;
        }
        if self.anthropic {
            self.event("message_start", json!({"message":{
                "id":self.id, "type":"message", "role":"assistant", "model":self.req.model,
                "content":[], "stop_reason":null, "usage":{"input_tokens":prompt,"output_tokens":0}
            }}));
        } else {
            self.send(
                Event::default().data(
                    self.chunk(json!({"role":"assistant"}), Value::Null)
                        .to_string(),
                ),
            );
        }
    }
    pub fn push(&mut self, delta: Delta) {
        let (openai, block, partial) = match (delta, self.req.forced_tool.as_deref()) {
            // Both structured decoders emit exactly one validated JSON delta.
            (Delta::Text(args), Some(name)) => self.tool_delta(name, args),
            (Delta::Text(t), None) => {
                self.text.push_str(&t);
                (
                    json!({"content":t}),
                    json!({"type":"text","text":""}),
                    json!({"type":"text_delta","text":t}),
                )
            }
            (Delta::Thinking(t), _) => {
                self.thinking.push_str(&t);
                (
                    json!({"reasoning_content":t}),
                    json!({"type":"thinking","thinking":""}),
                    json!({"type":"thinking_delta","thinking":t}),
                )
            }
            (Delta::Tool(name, args), _) => self.tool_delta(&name, args.to_string()),
        };
        if !self.anthropic {
            if self.req.stream {
                self.send(Event::default().data(self.chunk(openai, Value::Null).to_string()));
            }
            return;
        }
        if block["type"] == "tool_use"
            || self
                .blocks
                .last()
                .is_none_or(|b| b["type"] != block["type"])
        {
            self.close_block();
            self.event(
                "content_block_start",
                json!({"index":self.blocks.len(),"content_block":block}),
            );
            self.blocks.push(block);
        }
        let i = self.blocks.len() - 1;
        self.event("content_block_delta", json!({"index":i,"delta":partial}));
        if !self.req.stream {
            let b = &mut self.blocks[i];
            if let Some(s) = partial["partial_json"].as_str() {
                b["input"] = serde_json::from_str(s).unwrap_or_default();
            } else {
                let key = if b["type"] == "text" {
                    "text"
                } else {
                    "thinking"
                };
                if let Value::String(s) = &mut b[key] {
                    s.push_str(partial[key].as_str().unwrap_or_default());
                }
            }
        }
    }
    fn tool_delta(&mut self, name: &str, arguments: String) -> (Value, Value, Value) {
        let i = self.calls.len();
        let id = format!("call_{}_{i}", self.id);
        let mut call =
            json!({"id":id,"type":"function","function":{"name":name,"arguments":arguments}});
        self.calls.push(call.clone());
        call["index"] = json!(i);
        (
            json!({"tool_calls":[call]}),
            json!({"type":"tool_use","id":id,"name":name,"input":{}}),
            json!({"type":"input_json_delta","partial_json":arguments}),
        )
    }
    fn close_block(&self) {
        if !self.blocks.is_empty() {
            self.event("content_block_stop", json!({"index":self.blocks.len()-1}));
        }
    }
    pub fn error(&self, e: &anyhow::Error) {
        let error = json!({"error":{"type":"api_error","message":e.to_string()}});
        if self.anthropic {
            self.event("error", error)
        } else {
            self.send(Event::default().data(error.to_string()));
        }
    }
    pub fn finish(self, s: Stats) -> Value {
        if self.anthropic {
            let reason = if !self.calls.is_empty() {
                "tool_use"
            } else if s.length {
                "max_tokens"
            } else {
                "end_turn"
            };
            let usage = json!({"input_tokens":s.prompt,"output_tokens":s.generated});
            self.close_block();
            self.event(
                "message_delta",
                json!({"delta":{"stop_reason":reason,"stop_sequence":null},"usage":usage}),
            );
            self.event("message_stop", json!({}));
            return json!({
                "id":self.id, "type":"message", "role":"assistant", "model":self.req.model,
                "content":self.blocks, "stop_reason":reason, "stop_sequence":null, "usage":usage
            });
        }
        let reason = if !self.calls.is_empty() {
            "tool_calls"
        } else if s.length {
            "length"
        } else {
            "stop"
        };
        let mut value = self.chunk(json!({}), json!(reason));
        value["usage"] = json!({"prompt_tokens":s.prompt,"completion_tokens":s.generated,"total_tokens":s.prompt+s.generated});
        value["timings"] = json!({
            "predicted_n":s.generated, "predicted_per_second":s.tps(),
            "prompt_per_second":s.prefill(), "ttft_ms":s.ttft*1000., "prompt_ms":s.ttft*1000.
        });
        value["x_tensa_generation_tps"] = json!(s.tps());
        value["x_tensa_ttft_secs"] = json!(s.ttft);
        if self.req.stream {
            self.send(Event::default().data(value.to_string()));
            self.send(Event::default().data("[DONE]"));
        } else {
            let mut msg = json!({"role":"assistant","content":self.text});
            if !self.thinking.is_empty() {
                msg["reasoning_content"] = json!(self.thinking);
            }
            if !self.calls.is_empty() {
                msg["tool_calls"] = Value::Array(self.calls);
            }
            value["object"] = json!("chat.completion");
            value["choices"] = json!([{"index":0,"message":msg,"finish_reason":reason}]);
        }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(format: Value) -> Value {
        json!({"messages":[{"role":"user","content":"test"}],"response_format":format})
    }

    #[test]
    fn required_function_uses_its_schema_and_returns_a_tool_call() -> Result<()> {
        let schema = json!({"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"}}},"required":["tags"]});
        let mut body = request(Value::Null);
        body["enable_thinking"] = json!(true);
        body["tools"] =
            json!([{"type":"function","function":{"name":"submit","parameters":schema}}]);
        body["tool_choice"] = json!("required");
        let req = Request::parse(body.clone(), false, 0)?;
        assert!(
            matches!(&req.format, ResponseFormat::JsonSchema { schema: s, .. } if s == &schema)
        );
        assert!(!req.thinking && req.tools.is_empty());
        let live = AtomicU64::new(0);
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let mut output = Output::new(&req, false, tx, ShutdownSignal::new(), &live);
        let args = r#"{"tags":["都市"]}"#;
        output.push(Delta::Text(args.into()));
        let value = output.finish(Stats::default());
        let choice = &value["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], "");
        let function = &choice["message"]["tool_calls"][0]["function"];
        assert_eq!(function["name"], "submit");
        assert_eq!(function["arguments"], args);

        body["stream"] = json!(true);
        assert_eq!(Request::parse(body.clone(), false, 0)?.format, req.format);
        body["tools"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"function","function":{"name":"other"}}));
        assert!(Request::parse(body.clone(), false, 0).is_err());
        body["tool_choice"] = json!({"type":"function","function":{"name":"submit"}});
        assert_eq!(Request::parse(body.clone(), false, 0)?.format, req.format);
        body["tool_choice"]["function"]["name"] = json!("unknown");
        assert!(Request::parse(body.clone(), false, 0).is_err());
        body["tool_choice"] = json!("auto");
        let auto = Request::parse(body.clone(), false, 0)?;
        assert_eq!(auto.format, ResponseFormat::Text);
        assert_eq!(auto.tools.len(), 2);
        body["tool_choice"] = json!("none");
        assert!(Request::parse(body, false, 0)?.tools.is_empty());
        Ok(())
    }

    #[test]
    fn forced_function_rejects_invalid_or_conflicting_constraints() {
        let body = json!({
            "messages":[{"role":"user","content":"test"}],
            "tools":[{"type":"function","function":{"name":"submit","parameters":{"type":"object"}}}],
            "tool_choice":"required"
        });
        for (field, value) in [
            ("tools", json!([])),
            (
                "tools",
                json!([{"type":"function","function":{"name":"x","parameters":{"type":"string"}}}]),
            ),
            ("response_format", json!({"type":"json_object"})),
            ("stop", json!("}")),
        ] {
            let mut invalid = body.clone();
            invalid[field] = value;
            assert!(Request::parse(invalid, false, 0).is_err(), "{field}");
        }
    }

    #[test]
    fn admission_and_thinking_policy() -> Result<()> {
        let mut body = request(json!({"type":"text"}));
        body["stream"] = json!(true);
        body["model"] = json!("tensamo/qwen4-reasoner");
        assert!(Request::parse(body.clone(), false, 0)?.thinking);
        body.as_object_mut().unwrap().remove("response_format");
        assert_eq!(
            Request::parse(body.clone(), false, 0)?.format,
            ResponseFormat::Text
        );
        body["response_format"] = json!({"type":"json_object"});
        let req = Request::parse(body.clone(), false, 0)?;
        assert!(req.stream && !req.thinking);
        body["stream"] = json!(false);
        assert!(!Request::parse(body.clone(), false, 0)?.thinking);
        assert!(Request::parse(body.clone(), true, 0).is_err());
        body["stop"] = json!("}");
        assert!(Request::parse(body.clone(), false, 0).is_err());
        body["stop"] = Value::Null;
        body["tools"] = json!([{"type":"function"}]);
        assert!(Request::parse(body, false, 0).is_err());
        Ok(())
    }

    #[test]
    fn malformed_formats_are_request_errors() {
        for bad in [
            json!(1),
            json!({}),
            json!({"type":"regex"}),
            json!({"type":"json_schema"}),
            json!({"type":"json_schema","json_schema":{"schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"","schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"   ","schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":[]}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":123}}),
            json!({"type":"json_schema","json_schema":{"name":"x".repeat(129),"schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"bad\nname","schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":{},"strict":"yes"}}),
        ] {
            let err = Request::parse(request(bad.clone()), false, 0)
                .err()
                .expect("invalid format");
            assert!(err.to_string().contains("response_format"), "{bad}");
        }
    }

    #[test]
    fn nullable_response_format_fields() -> Result<()> {
        for format in [Value::Null, json!({"type":"text"})] {
            assert_eq!(
                Request::parse(request(format), false, 0)?.format,
                ResponseFormat::Text
            );
        }
        let format = json!({"type":"json_schema","json_schema":{"name":"sum","schema":{},"description":null,"strict":null}});
        assert!(matches!(
            Request::parse(request(format), false, 0)?.format,
            ResponseFormat::JsonSchema {
                description: None,
                strict: false,
                ..
            }
        ));
        let bool_schema = json!({"type":"json_schema","json_schema":{"name":"any","schema":true}});
        assert!(matches!(
            Request::parse(request(bool_schema), false, 0)?.format,
            ResponseFormat::JsonSchema {
                schema: Value::Bool(true),
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn tool_history_and_results_survive_both_wire_formats() -> Result<()> {
        let req = Request::parse(
            json!({
                "system":[{"type":"text","text":"Use tools"}],
                "tools":[{"name":"weather","input_schema":{"type":"object"}}],
                "messages":[
                    {"role":"assistant","content":[{"type":"tool_use","id":"a","name":"weather","input":{"city":"Paris"}}]},
                    {"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"sunny"}]}
                ]
            }),
            true,
            0,
        )?;
        assert_eq!(req.messages[0]["content"], "Use tools");
        assert_eq!(
            req.messages[1]["tool_calls"][0]["function"]["arguments"]["city"],
            "Paris"
        );
        assert_eq!(req.messages[2]["tool_call_id"], "a");
        assert_eq!(req.tools[0]["function"]["parameters"]["type"], "object");
        let live = AtomicU64::new(0);
        for anthropic in [true, false] {
            let (tx, _rx) = tokio::sync::mpsc::channel(1);
            let mut output = Output::new(&req, anthropic, tx, ShutdownSignal::new(), &live);
            output.push(Delta::Tool("weather".into(), json!({"city":"Paris"})));
            let value = output.finish(Stats::default());
            if anthropic {
                assert_eq!(value["stop_reason"], "tool_use");
                assert_eq!(value["content"][0]["input"]["city"], "Paris");
            } else {
                let choice = &value["choices"][0];
                assert_eq!(choice["finish_reason"], "tool_calls");
                let args = choice["message"]["tool_calls"][0]["function"]["arguments"]
                    .as_str()
                    .unwrap();
                assert_eq!(serde_json::from_str::<Value>(args)?["city"], "Paris");
            }
        }
        Ok(())
    }

    #[test]
    fn anthropic_base64_image_and_empty_tool_args_and_invalid_max_tokens() -> Result<()> {
        let req = Request::parse(
            json!({
                "messages":[
                    {"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]},
                    {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"ping","arguments":""}}]}
                ]
            }),
            true,
            0,
        )?;
        assert_eq!(
            req.messages[0]["content"][0]["image_url"]["url"],
            "data:image/png;base64,AAAA"
        );
        assert_eq!(
            req.messages[1]["tool_calls"][0]["function"]["arguments"],
            json!({})
        );

        assert!(
            Request::parse(
                json!({"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]}]}),
                true,
                0,
            )
            .is_err()
        );
        assert!(
            Request::parse(
                json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":-5}),
                false,
                0,
            )
            .is_err()
        );
        Ok(())
    }
}
