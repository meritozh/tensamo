use super::*;
use axum::{
    Extension, Json, Router,
    extract::{Multipart, State},
    http::StatusCode,
    routing::post,
};
use serde_json::{Value, json};
use std::sync::Mutex;
use tensa_cohere_asr::{EngineConfig, TranscribeEngine, TranscribeOptions};
use tensa_server::{TensaServerState, chat_catalog::Catalog};

pub const FAMILY: Family = Family {
    name: "cohere-asr",
    group: CapabilityGroup::ASR,
    capability: ModelCapability::Asr,
    aliases: &[],
    matches: |arch, id| {
        arch.contains("cohere_asr")
            || arch.contains("cohere-asr")
            || arch.contains("cohere_transcribe")
            || id.contains("cohere-transcribe")
    },
    load: |a, device| {
        let engine = TranscribeEngine::from_local_on(
            device,
            &a.files.model_dir,
            EngineConfig::default()
                .with_model(&a.id)
                .with_progress(false),
        )?;
        Ok(Box::new(Resident {
            bytes: engine.residency_bytes(),
            engine: Mutex::new(engine),
            capability: ModelCapability::Asr,
        }))
    },
    routes: |a, ctx, reg| {
        if ctx.mode != RegistrationMode::Additional {
            reg.v1_router = Some(
                Router::new()
                    .route("/audio/transcriptions", post(transcribe))
                    .layer(Extension(a.live_ttls.clone()))
                    .with_state(ctx.server_state.clone()),
            );
        }
    },
};

const MAX_AUDIO_BYTES: usize = 64 * 1024 * 1024;

type Error = (StatusCode, Json<Value>);
fn err_response(status: StatusCode, err_type: &str, e: impl ToString) -> Error {
    (
        status,
        Json(json!({"type":"error","error":{"type":err_type,"message":e.to_string()}})),
    )
}
fn invalid(e: impl ToString) -> Error {
    err_response(StatusCode::BAD_REQUEST, "invalid_request_error", e)
}

fn infer_audio_ext(file_name: Option<&str>, content_type: Option<&str>) -> Option<String> {
    if let Some(ext) = file_name
        .and_then(|name| Path::new(name).extension())
        .and_then(|e| e.to_str())
        .map(str::trim)
        .filter(|e| !e.is_empty() && e.len() <= 16 && e.bytes().all(|b| b.is_ascii_alphanumeric()))
    {
        return Some(ext.to_ascii_lowercase());
    }
    match content_type
        .map(|ct| {
            ct.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
        })
        .as_deref()
    {
        Some("audio/wav" | "audio/x-wav" | "audio/wave") => Some("wav".into()),
        Some("audio/mpeg" | "audio/mp3") => Some("mp3".into()),
        Some("audio/flac" | "audio/x-flac") => Some("flac".into()),
        Some("audio/ogg" | "audio/opus") => Some("ogg".into()),
        Some("audio/mp4" | "audio/m4a" | "audio/aac") => Some("m4a".into()),
        _ => None,
    }
}

fn resolve_asr_model_id(
    requested: &str,
    catalog: &Catalog,
    models: &tensa_runtime::ModelManager,
) -> Option<String> {
    let asr_models: Vec<String> = models
        .list_models()
        .into_iter()
        .filter(|m| m.descriptor.capabilities.contains(&ModelCapability::Asr))
        .map(|m| m.descriptor.id)
        .collect();
    if let Some(c) = catalog.as_ref() {
        let canonical = c.canonical(requested);
        if asr_models.iter().any(|id| id == canonical) {
            return Some(canonical.to_owned());
        }
    }
    let normalized = requested.trim();
    let stripped = normalized
        .strip_prefix("tensamo/")
        .or_else(|| normalized.strip_prefix("TENSAMO/"))
        .unwrap_or(normalized);
    asr_models.into_iter().find(|id| {
        id.eq_ignore_ascii_case(normalized)
            || id.eq_ignore_ascii_case(stripped)
            || id
                .rsplit_once('/')
                .is_some_and(|(_, short)| short.eq_ignore_ascii_case(stripped))
    })
}

async fn transcribe(
    State(state): State<TensaServerState>,
    Extension(live_ttls): Extension<LiveTtls>,
    catalog: Catalog,
    mut form: Multipart,
) -> Result<Json<Value>, Error> {
    let mut file = None;
    let mut ext_hint = None;
    let mut model = None;
    let mut opts = TranscribeOptions::default();
    while let Some(field) = form.next_field().await.map_err(invalid)? {
        match field.name() {
            Some("file") => {
                ext_hint = infer_audio_ext(field.file_name(), field.content_type());
                let bytes = field.bytes().await.map_err(invalid)?;
                if bytes.len() > MAX_AUDIO_BYTES {
                    return Err(err_response(
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "invalid_request_error",
                        format!("Audio file exceeds {} MiB limit", MAX_AUDIO_BYTES >> 20),
                    ));
                }
                file = Some(bytes);
            }
            Some("model") => model = Some(field.text().await.map_err(invalid)?),
            Some("language") => {
                opts.language = field
                    .text()
                    .await
                    .map_err(invalid)?
                    .parse()
                    .map_err(invalid)?
            }
            Some("response_format") => {
                if field.text().await.map_err(invalid)? != "json" {
                    return Err(invalid("Only JSON transcription is supported"));
                }
            }
            _ => {}
        }
    }
    let file = file.ok_or_else(|| invalid("Missing audio file"))?;
    let model = model.ok_or_else(|| invalid("Missing model"))?;
    let id = resolve_asr_model_id(&model, &catalog, &state.models)
        .ok_or_else(|| invalid("Unknown transcription model"))?;
    let work = state.work_tracker().track();
    if state.shutdown.is_triggered() {
        return Err(err_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "Host shutting down",
        ));
    }
    let lease = state
        .models
        .acquire(&id, acquire_options(&live_ttls, &id))
        .await
        .map_err(|e| err_response(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", e))?;
    let result = tokio::task::spawn_blocking(move || {
        let _work = work;
        let model = lease
            .downcast_ref::<Resident<Mutex<TranscribeEngine>>>()
            .ok_or_else(|| {
                err_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    "Invalid transcription model",
                )
            })?;
        let mut engine = model.engine.lock().map_err(|_| {
            err_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "Transcription engine unavailable",
            )
        })?;
        engine
            .transcribe_bytes(&file, ext_hint.as_deref().or(Some("wav")), &opts)
            .map_err(invalid)
    })
    .await
    .map_err(|e| err_response(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e))??;
    Ok(Json(json!({"text":result.text})))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request};
    use tower::ServiceExt;

    #[tokio::test]
    async fn transcribe_route_extracts_live_ttls_extension() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let ttls = LiveTtls::default();
        let adapter = Adapter {
            id: "CohereLabs/cohere-transcribe-2.0-nano".into(),
            aliases: vec![],
            family: &FAMILY,
            bytes: 1,
            files: crate::hub::ResolvedModel {
                model_dir: dir.path().into(),
                #[cfg(feature = "qwen4")]
                tokenizer_path: None,
                #[cfg(feature = "qwen4")]
                chat_template_path: None,
            },
            native_context: 4096,
            model_config: crate::supervisor::ModelRuntimeConfig {
                model_id: "CohereLabs/cohere-transcribe-2.0-nano".into(),
                idle_release_s: 3600,
                ..Default::default()
            },
            live_ttls: ttls,
            models_sink: None,
        };
        let host = TensaHost::builder()
            .data_dir(dir.path())
            .register_adapter(adapter)
            .build()
            .await?;
        let req = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", "multipart/form-data; boundary=BOUND")
            .body(Body::from("--BOUND--\r\n"))
            .unwrap();
        let resp = host.router().oneshot(req).await?;
        // 400 proves Extension<LiveTtls> extracted cleanly (missing extension yields 500).
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        host.shutdown().await?;
        Ok(())
    }
}
