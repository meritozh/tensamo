use super::{
    chat::{self, Generate},
    protocol::{Delta, Output, Request, Stats},
    *,
};
use anyhow::{Context, ensure};
use std::collections::HashMap;
use tensa_gemma4::{
    ChatContent, ChatMessage,
    ContentPart::{Control, Image, Text},
    Gemma4ChatModel, GenerationOptions, LoadOptions, StreamDelta, is_valid_tool_name,
    push_native_value,
};

pub const FAMILY: Family = Family {
    name: "gemma4",
    group: CapabilityGroup::GEMMA4,
    capability: ModelCapability::Chat,
    aliases: &[],
    matches: |arch, id| {
        arch.contains("gemma4")
            || (arch == "unknown" && (id.contains("gemma-4") || id.contains("gemma4")))
    },
    load: |a, device| {
        let mut options = LoadOptions::default();
        options.load_vision = !a.model_config.no_vision;
        let model = Gemma4ChatModel::load(device, &a.files.model_dir, options)?;
        Ok(Box::new(chat::Chat {
            bytes: model.memory_bytes() as u64,
            engine: Box::new(model),
            capability: ModelCapability::Chat,
        }))
    },
    routes: chat::register,
};

fn messages(req: &Request) -> anyhow::Result<Vec<ChatMessage>> {
    let mut names = HashMap::new();
    let mut messages = vec![];
    for msg in &req.messages {
        let role = msg["role"].as_str().context("Missing role")?;
        let mut parts = vec![];
        if role == "tool" {
            let name = msg["name"]
                .as_str()
                .or_else(|| names.get(msg["tool_call_id"].as_str()?).copied())
                .context("Unknown tool call")?;
            ensure!(is_valid_tool_name(name), "Invalid tool name");
            parts.extend([
                Control("<|tool_response>".into()),
                Text(format!("response:{name}{{result:")),
            ]);
            push_native_value(&mut parts, &msg["content"]);
            parts.extend([Text("}".into()), Control("<tool_response|>".into())]);
        } else if let Some(content) = msg["content"].as_str() {
            parts.push(Text(content.into()));
        } else {
            for part in msg["content"].as_array().context("Invalid content")? {
                if let Some(text) = part["text"].as_str() {
                    parts.push(Text(text.into()));
                } else {
                    parts.push(Image(
                        part["image_url"]["url"]
                            .as_str()
                            .context("Missing inline image")?
                            .into(),
                    ));
                }
            }
        }
        for call in msg["tool_calls"].as_array().into_iter().flatten() {
            let f = &call["function"];
            let name = f["name"].as_str().context("Missing tool name")?;
            ensure!(
                role == "assistant" && is_valid_tool_name(name),
                "Invalid tool call"
            );
            if let Some(id) = call["id"].as_str() {
                names.insert(id, name);
            }
            parts.extend([Control("<|tool_call>".into()), Text(format!("call:{name}"))]);
            push_native_value(&mut parts, &f["arguments"]);
            parts.push(Control("<tool_call|>".into()));
        }
        messages.push(ChatMessage {
            role: role.into(),
            content: ChatContent::Parts(parts),
        });
    }
    Ok(messages)
}

impl Generate for Gemma4ChatModel<tensa::DefaultBackend> {
    fn generate(&self, req: &Request, out: &mut Output) -> anyhow::Result<Stats> {
        let tools = req
            .tools
            .iter()
            .map(|t| serde_json::from_value(t["function"].clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let prompt = self.prepare_chat(&messages(req)?, &tools, req.thinking)?;
        ensure!(
            prompt.token_count() + req.max <= req.context,
            "Context limit exceeded"
        );
        out.start(prompt.token_count());
        let options = GenerationOptions {
            max_tokens: req.max,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k as usize,
            stop_sequences: req.stop.clone(),
        }
        .with_response_format(req.format.clone());
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watcher = out.watch_cancel(cancel.clone());
        let live = out.live_atomic();
        let result = self.generate_formatted(
            prompt.with_controls(cancel.clone(), req.seed),
            &options,
            |delta| {
                if out.cancelled() {
                    cancel.store(true, std::sync::atomic::Ordering::Release);
                    return Err(tensa_gemma4::Error::Cancelled);
                }
                out.push(match delta {
                    StreamDelta::Text(t) => Delta::Text(t),
                    StreamDelta::Thinking(t) => Delta::Thinking(t),
                    StreamDelta::ToolCall { name, arguments } => Delta::Tool(name, arguments),
                });
                Ok(())
            },
            |p| Output::store_live(live, p.live_decode_tps),
        );
        watcher.abort();
        let structured = req.format != tensa::guidance::ResponseFormat::Text;
        let result = result.map_err(|e| match e {
            tensa_gemma4::Error::Guidance(g) => anyhow::Error::from(g),
            tensa_gemma4::Error::Length { .. } => tensa::guidance::GuidanceError::Incomplete.into(),
            tensa_gemma4::Error::Tokenizer(msg) if structured => {
                tensa::guidance::GuidanceError::Tokenizer(msg).into()
            }
            e => e.into(),
        })?;
        Ok(Stats {
            prompt: result.prompt_tokens,
            cached: result.cached_prefix_tokens,
            generated: result.generated_tokens,
            ttft: result.ttft_secs,
            decode: result.decode_secs,
            mtp: None,
            length: result.finish_reason == "length",
        })
    }
}
