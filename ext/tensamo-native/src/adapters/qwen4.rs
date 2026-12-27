use super::{
    chat::{self, Generate},
    protocol::{Delta, Output, Request, Stats},
    *,
};
use anyhow::{Context, ensure};
use std::{ops::ControlFlow, time::Instant};
use tensa_qwen4::{
    core::{ReasoningEffort, RuntimeProfile, VisionLoadPolicy},
    engine::{ModelLoadOptions, Qwen4Model, SamplingConfig},
    tokenizer::{
        IncrementalDecoder, ParseStep, Qwen4Tokenizer, StreamDelta, StreamEventParser,
        extract_tool_param_types,
    },
};

pub const FAMILY: Family = Family {
    name: "qwen4",
    group: CapabilityGroup::QWEN4,
    capability: ModelCapability::Chat,
    aliases: &[
        "qwen4",
        "tensamo/qwen4",
        "tensamo/qwen4-35b-a3b",
        "tensamo/qwen4-instant",
        "tensamo/qwen4-reasoner",
    ],
    matches: |arch, id| arch.contains("qwen4") || id.contains("qwen4"),
    load: |a, device| {
        let tokenizer_path = a
            .files
            .tokenizer_path
            .as_deref()
            .context("Missing Qwen tokenizer")?;
        let tokenizer =
            Qwen4Tokenizer::from_files(tokenizer_path, a.files.chat_template_path.as_deref())?;
        let (mut options, depth) = settings(&a.config)?;
        options.tokenizer_path = Some(tokenizer_path.to_owned());
        let model = Qwen4Model::from_dir_on(device, &a.files.model_dir, &options)?;
        let bytes = model.wired_bytes();
        Ok(Box::new(chat::Chat {
            engine: Box::new(Qwen {
                model,
                tokenizer,
                depth,
            }),
            bytes: if bytes == 0 { a.bytes } else { bytes },
            capability: ModelCapability::Chat,
        }))
    },
    routes: chat::register,
};

fn settings(cfg: &EngineStartConfig) -> anyhow::Result<(ModelLoadOptions, usize)> {
    let profile = if cfg.tensa_profile.is_empty() {
        RuntimeProfile::Native
    } else {
        cfg.tensa_profile.parse()?
    };
    // 5th element is the profile's default ple_resident; Tensamo passes an explicit boolean toggle.
    let (dense, vocab_filter, lm_head_bits, ple_bits, _profile_ple_resident) =
        profile.resolved_settings();
    let options = ModelLoadOptions {
        dense_bits: if cfg.tensa_dense_bits.is_empty() {
            dense
        } else {
            cfg.tensa_dense_bits.parse()?
        },
        vocab_filter,
        lm_head_bits,
        ple_bits,
        ple_resident: cfg.tensa_ple_resident,
        include_mtp: cfg.tensa_mtp,
        vision_policy: if cfg.no_vision {
            VisionLoadPolicy::Off
        } else {
            VisionLoadPolicy::Lazy
        },
        ..Default::default()
    };
    let depth = if cfg.tensa_mtp {
        cfg.tensa_mtp_depth.clamp(1, 3) as usize
    } else {
        0
    };
    Ok((options, depth))
}

struct Qwen {
    model: Qwen4Model<tensa::DefaultBackend>,
    tokenizer: Qwen4Tokenizer,
    depth: usize,
}

fn emit(out: &mut Output, step: ParseStep) {
    for d in step.deltas {
        out.push(match d {
            StreamDelta::Text(s) => Delta::Text(s),
            StreamDelta::Thinking(s) => Delta::Thinking(s),
            StreamDelta::ToolCall(call) => Delta::Tool(call.name, call.arguments),
        });
    }
}

impl Generate for Qwen {
    fn generate(&self, req: &Request, out: &mut Output) -> anyhow::Result<Stats> {
        let messages = req
            .messages
            .iter()
            .cloned()
            .map(serde_json::from_value)
            .collect::<Result<Vec<_>, _>>()?;
        let tools = req
            .tools
            .iter()
            .cloned()
            .map(serde_json::from_value)
            .collect::<Result<Vec<_>, _>>()?;
        let effort = if req.thinking {
            ReasoningEffort::High
        } else {
            ReasoningEffort::Off
        };
        let prompt = self
            .tokenizer
            .encode_chat(&messages, &tools, effort, true)?;
        let length = prompt.len() + req.max;
        ensure!(length <= req.context, "Context limit exceeded");
        let mut cache = self.model.new_cache(length.try_into()?)?;
        let mut decoder = IncrementalDecoder::new(self.tokenizer.clone());
        let mut parser = StreamEventParser::new(req.thinking, req.stop.clone())
            .with_tool_schemas(extract_tool_param_types(&tools));
        let sampling = SamplingConfig {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            seed: req.seed.unwrap_or_default(),
            ..Default::default()
        };
        out.start(prompt.len());
        let mut first = None;
        let mut count = 0;
        let mut error = None;
        let report = self.model.generate_streaming_with_cache(
            &mut cache,
            &prompt,
            req.max,
            &self.model.config().all_eos_token_ids(),
            self.depth,
            sampling,
            None,
            |token| {
                if out.cancelled() {
                    return ControlFlow::Break(());
                }
                let start = first.get_or_insert_with(Instant::now);
                if count > 0 {
                    let elapsed = start.elapsed().as_secs_f64();
                    if elapsed > 0.0 {
                        out.set_live(count as f64 / elapsed);
                    }
                }
                count += 1;
                let text = match decoder.push(token) {
                    Ok(t) => t,
                    Err(e) => {
                        error = Some(e);
                        return ControlFlow::Break(());
                    }
                };
                let step = parser.push(&text);
                let stop = step.hit_stop_sequence;
                emit(out, step);
                if stop {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        )?;
        if let Some(e) = error {
            return Err(e.into());
        }
        ensure!(!out.cancelled(), "Request cancelled");
        emit(out, parser.push(&decoder.finish()?));
        emit(out, parser.finish());
        Ok(Stats {
            prompt: report.prompt_tokens,
            cached: 0,
            generated: report.token_ids.len(),
            ttft: report.ttft_secs,
            decode: report.decode_secs,
            mtp: (self.depth > 0).then(|| report.acceptance_rate()),
            length: report.token_ids.len() >= req.max,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profile_and_explicit_overrides() {
        let mut cfg = EngineStartConfig {
            tensa_profile: "compact".into(),
            tensa_dense_bits: "6".into(),
            tensa_ple_resident: true,
            tensa_mtp: true,
            tensa_mtp_depth: 3,
            ..Default::default()
        };
        let (opts, k) = settings(&cfg).unwrap();
        assert_eq!(opts.dense_bits.target_bits(), Some(6));
        assert_eq!(opts.ple_bits.target_bits(), Some(3));
        assert!(opts.ple_resident && opts.include_mtp);
        assert_eq!(k, 3);
        cfg.tensa_mtp = false;
        assert_eq!(settings(&cfg).unwrap().1, 0);
        cfg.tensa_dense_bits = "native".into();
        assert_eq!(settings(&cfg).unwrap().0.dense_bits.target_bits(), None);
        cfg.tensa_profile = "unsupported".into();
        assert!(settings(&cfg).is_err());
    }
}
