use super::{
    chat::{self, Generate},
    protocol::{Delta, Output, Request, Stats},
    *,
};
use anyhow::{Context, ensure};
use std::{
    ops::ControlFlow,
    path::PathBuf,
    sync::{OnceLock, atomic::AtomicBool},
    time::Instant,
};
use tensa::guidance::{
    GrammarDriver, GuidanceError, GuidanceFactory as _, HfTokenizer, LlgFactory, Mask, MaskAction,
    ResponseFormat, TokenConstraint,
};
use tensa_qwen4::{
    core::{FinishReason, ReasoningEffort, RuntimeProfile, SamplingParams, VisionLoadPolicy},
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
        let (mut options, depth) = settings(&a.model_config)?;
        options.tokenizer_path = Some(tokenizer_path.to_owned());
        let model = Qwen4Model::from_dir_on(device, &a.files.model_dir, &options)?;
        let bytes = model.wired_bytes();
        Ok(Box::new(chat::Chat {
            engine: Box::new(Qwen {
                model,
                tokenizer,
                depth,
                tokenizer_path: tokenizer_path.to_owned(),
                guidance: OnceLock::new(),
            }),
            bytes: if bytes == 0 { a.bytes } else { bytes },
            capability: ModelCapability::Chat,
        }))
    },
    routes: chat::register,
};

fn settings(cfg: &ModelRuntimeConfig) -> anyhow::Result<(ModelLoadOptions, usize)> {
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
    tokenizer_path: PathBuf,
    guidance: OnceLock<Result<LlgFactory, GuidanceError>>,
}

fn load_guidance(path: &std::path::Path, eos: &[u32]) -> Result<LlgFactory, GuidanceError> {
    let bytes = std::fs::read(path)
        .map_err(|e| GuidanceError::Tokenizer(format!("Failed to read tokenizer: {e}")))?;
    let tokenizer = HfTokenizer::new(&bytes, eos, None)?;
    LlgFactory::new(&tokenizer)
}

struct ConstraintDriver {
    constraint: Box<dyn TokenConstraint>,
    error: Option<GuidanceError>,
}

impl GrammarDriver for ConstraintDriver {
    fn next_mask(&mut self) -> Result<MaskAction, String> {
        match self.constraint.next_mask() {
            Ok(Mask::Allow(words)) => Ok(MaskAction::Bitmask(words.to_vec())),
            Ok(Mask::Free) => Ok(MaskAction::Unconstrained),
            Ok(Mask::Stop) => Ok(MaskAction::Stop),
            Err(e) => {
                let msg = e.to_string();
                self.error = Some(e);
                Err(msg)
            }
        }
    }

    fn commit_token(&mut self, token: u32) -> Result<(), String> {
        self.constraint.commit(token).map_err(|e| {
            let msg = e.to_string();
            self.error = Some(e);
            msg
        })
    }
}

impl Qwen {
    fn structured(&self, req: &Request, out: &mut Output, prompt: &[u32]) -> anyhow::Result<Stats> {
        let eos = self.model.config().all_eos_token_ids();
        let factory = self
            .guidance
            .get_or_init(|| load_guidance(&self.tokenizer_path, &eos))
            .as_ref()
            .map_err(Clone::clone)?;
        let grammar = factory.compile(&req.format)?;
        let mut driver = ConstraintDriver {
            constraint: grammar.start()?,
            error: None,
        };
        let mut params = SamplingParams::default();
        params.temperature = req.temperature;
        params.top_p = req.top_p;
        params.top_k = req.top_k as usize;
        params.max_tokens = req.max;
        params.seed = req.seed;
        let mut cache = self.model.new_cache((prompt.len() + req.max).try_into()?)?;
        let cancel = Arc::new(AtomicBool::new(false));
        let watcher = out.watch_cancel(cancel.clone());
        let mut first = None;
        let mut count = 0usize;
        // The server session masks the final prefill chunk and commits the first
        // token. Its fallible driver distinguishes stop from unconstrained decode.
        let result = self.model.generate_server_stream(
            prompt,
            0,
            &mut cache,
            &params,
            &eos,
            false,
            0,
            &cancel,
            &[],
            |_, _| {},
            Some(&mut driver),
            |_| {
                if out.cancelled() {
                    return false;
                }
                let start = first.get_or_insert_with(Instant::now);
                if count > 0 {
                    let elapsed = start.elapsed().as_secs_f64();
                    if elapsed > 0.0 {
                        out.set_live(count as f64 / elapsed);
                    }
                }
                count += 1;
                true
            },
        );
        watcher.abort();
        let report = match result {
            Ok(report) => report,
            Err(e) => {
                if let Some(ge) = driver.error.take() {
                    return Err(ge.into());
                }
                return Err(e.into());
            }
        };
        ensure!(!out.cancelled(), "Request cancelled");
        let length = if matches!(report.finish_reason, FinishReason::Length) {
            if !driver.constraint.accepting()? {
                return Err(GuidanceError::Incomplete.into());
            }
            match driver.constraint.next_mask()? {
                Mask::Stop => false,
                Mask::Free => true,
                Mask::Allow(words) => words.iter().enumerate().any(|(wi, &w)| {
                    let mut bits = w;
                    while bits != 0 {
                        let tok = (wi as u32) * 32 + bits.trailing_zeros();
                        if !eos.contains(&tok) {
                            return true;
                        }
                        bits &= bits - 1;
                    }
                    false
                }),
            }
        } else {
            false
        };
        // JSON string literals may themselves contain tool or reasoning delimiters.
        let text = self
            .tokenizer
            .decode(&report.generated_ids, false)
            .map_err(|e| GuidanceError::Tokenizer(e.to_string()))?;
        grammar.validate(&text)?;
        out.start(report.prompt_tokens);
        out.push(Delta::Text(text));
        Ok(Stats {
            prompt: report.prompt_tokens,
            cached: report.cached_prefix_tokens,
            generated: report.generated_tokens,
            ttft: report.ttft_secs,
            decode: report.decode_secs,
            mtp: None,
            length,
        })
    }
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
        if req.format != ResponseFormat::Text {
            return self.structured(req, out, &prompt);
        }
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
        let mut cfg = ModelRuntimeConfig {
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

    #[test]
    fn grammar_masks_first_token_multi_eos_and_preserves_errors() -> anyhow::Result<()> {
        use serde_json::json;
        let file = tempfile::NamedTempFile::new()?;
        let mut vocab = serde_json::Map::new();
        for id in 0u32..256 {
            vocab.insert(format!("<0x{id:02X}>"), json!(id));
        }
        vocab.insert("<eos>".into(), json!(256));
        vocab.insert("<im_end>".into(), json!(257));
        serde_json::to_writer(
            file.as_file(),
            &json!({
                "decoder":{"type":"ByteFallback"},
                "model":{"type":"BPE","byte_fallback":true,"vocab":vocab,"merges":[]},
                "added_tokens":[
                    {"id":256,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                    {"id":257,"content":"<im_end>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
                ]
            }),
        )?;
        let factory = load_guidance(file.path(), &[256, 257])?;
        let fmt = ResponseFormat::JsonSchema {
            description: None,
            strict: true,
            name: "test".into(),
            schema: json!({"type":"object","additionalProperties":false}),
        };
        let grammar = factory.compile(&fmt)?;
        grammar.validate("{}")?;
        assert!(grammar.validate("{").is_err());
        let mut driver = ConstraintDriver {
            constraint: grammar.start()?,
            error: None,
        };
        for (allowed, denied) in [(b'{', b'`'), (b'}', b'{')] {
            let MaskAction::Bitmask(words) = driver.next_mask().unwrap() else {
                panic!()
            };
            let accepts = |id: u32| words[id as usize / 32] & (1 << (id % 32)) != 0;
            assert!(accepts(allowed.into()) && !accepts(denied.into()));
            assert!(!accepts(256) && !accepts(257));
            driver.commit_token(allowed.into()).unwrap();
        }
        match driver.next_mask().unwrap() {
            MaskAction::Stop => (),
            MaskAction::Bitmask(words) => {
                assert_ne!(words[8] & 1, 0);
                assert_ne!(words[8] & 2, 0);
            }
            MaskAction::Unconstrained => panic!(),
        }
        let mut bad_driver = ConstraintDriver {
            constraint: grammar.start()?,
            error: None,
        };
        assert!(bad_driver.commit_token(b'`'.into()).is_err());
        assert!(matches!(
            bad_driver.error.take(),
            Some(GuidanceError::IllegalCommit(96))
        ));
        Ok(())
    }
}
