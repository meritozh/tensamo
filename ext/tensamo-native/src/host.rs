//! One loopback listener and one model manager for the lifetime of a session.
use crate::{
    EngineStartConfig,
    adapters::{self, Adapter},
    hub, models, supervisor,
};
use anyhow::{Context, Result, bail};
use axum::{
    Router,
    http::header,
    middleware::{self, Next},
    routing::get,
};
use std::{collections::HashSet, path::Path, sync::Arc, time::Duration};
use tensa_server::host::{
    HostAuthPolicy, ModelAdapter, Preload, RequestGuard, ShutdownSignal, TensaHost,
};

fn with_auth(router: Router, key: String) -> Router {
    let auth = HostAuthPolicy::new(key.into());
    router.layer(middleware::from_fn(
        move |req: axum::extract::Request, next: Next| {
            let auth = auth.clone();
            async move {
                if req.uri().path() != "/health"
                    && let Err(response) = auth.check(req.headers())
                {
                    return response;
                }
                next.run(req).await
            }
        },
    ))
}

// Reserve canonical IDs first. If two repos have the same suffix, the first
// registered model owns the short name, as in the original Tensamo dispatcher.
fn chat_aliases(id: &str, names: &mut HashSet<String>) -> Vec<String> {
    let mut aliases = Vec::new();
    let short = id.rsplit_once('/').map(|(_, short)| short);
    for name in std::iter::once(id).chain(short) {
        for base in [name.to_owned(), name.to_ascii_lowercase()] {
            for alias in [format!("tensamo/{base}"), base] {
                if !alias.is_empty() && alias.len() <= 256 && names.insert(alias.clone()) {
                    aliases.push(alias);
                }
            }
        }
    }
    aliases
}

async fn checkpoints(
    cfg: &Arc<EngineStartConfig>,
    hub: &hub::HubConfig,
    data: &Path,
) -> Result<(Vec<Adapter>, Vec<tempfile::TempDir>)> {
    let primary = cfg.model_id.trim();
    let mut local = tokio::task::spawn_blocking(models::scan_local_models)
        .await
        .context("scanning local models")?;
    local.retain(|m| !m.supported_engines.is_empty());
    let mut entries = Vec::new();
    let mut views = Vec::new();
    if !primary.is_empty() {
        let path = cfg
            .model_path
            .as_deref()
            .map(Path::new)
            .filter(|p| p.is_dir())
            .or_else(|| {
                local
                    .iter()
                    .find(|m| m.id == primary)
                    .map(|m| Path::new(&m.path))
            });
        let dir = hub::resolve_or_download(path, primary, hub).await?;
        let dir_str = dir.to_string_lossy().into_owned();
        let mut info = tokio::task::spawn_blocking(move || models::inspect_model_path(&dir_str))
            .await
            .context("inspecting model path")?
            .map_err(anyhow::Error::msg)?;
        info.id = primary.into();
        local.retain(|m| m.id != primary && m.path != info.path);
        local.insert(0, info);
    }
    for info in local {
        let id = info.id;
        let Some(family) =
            adapters::detect(&info.architecture, &id).filter(|_| info.format == "mlx")
        else {
            bail!("No compiled Tensa adapter for {id} ({})", info.architecture)
        };
        let resolve = async {
            let mut files = hub::checkpoint_files(info.path.into(), family.name, hub).await?;
            let model_dir = files.model_dir.clone();
            let data_dir = data.to_path_buf();
            if let Some(view) = tokio::task::spawn_blocking(move || {
                hub::indexed_snapshot_view(&model_dir, &data_dir)
            })
            .await
            .context("preparing snapshot view")??
            {
                files.model_dir = view.path().to_owned();
                views.push(view);
            }
            anyhow::Ok(files)
        }
        .await;
        match resolve {
            Ok(files) => entries.push(Adapter {
                id,
                files,
                family,
                bytes: info.size_bytes as u64,
                #[cfg(any(feature = "gemma4", feature = "qwen4"))]
                config: cfg.clone(),
                aliases: vec![],
            }),
            Err(e) if id != primary => tracing::warn!("Skipping {id}: {e:#}"),
            Err(e) => return Err(e),
        }
    }
    assign_aliases(&mut entries);
    Ok((entries, views))
}

fn assign_aliases(entries: &mut [Adapter]) {
    let mut names = entries.iter().map(|m| m.id.clone()).collect();
    let mut counts = std::collections::HashMap::new();
    for m in entries.iter() {
        *counts.entry(m.family.name).or_insert(0) += 1;
    }
    for m in entries {
        m.aliases = chat_aliases(&m.id, &mut names);
        if counts[m.family.name] == 1 {
            for &alias in m.family.aliases {
                if names.insert(alias.into()) {
                    m.aliases.push(alias.into());
                }
            }
        }
    }
}

// Tensa prefixes family totals but leaves labelled observations unprefixed
// in multi-chat mode. Keep the same rate names as a single-model session.
async fn multi_metrics(req: axum::extract::Request, next: Next) -> axum::response::Response {
    use axum::response::IntoResponse;
    let metrics = req.uri().path() == "/metrics" && req.method() == axum::http::Method::GET;
    let response = next.run(req).await;
    if !metrics || !response.status().is_success() {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, 16 << 20).await else {
        return axum::http::StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let mut output = String::with_capacity(bytes.len());
    for line in String::from_utf8_lossy(&bytes).lines() {
        let (prefix, sample) = if let Some(s) = line.strip_prefix("# TYPE ") {
            ("# TYPE ", s)
        } else if let Some(s) = line.strip_prefix("# HELP ") {
            ("# HELP ", s)
        } else {
            ("", line)
        };
        let key = sample.split([' ', '{']).next().unwrap_or_default();
        output.push_str(prefix);
        if !key.starts_with("tensa_")
            && (key.ends_with("_tok_per_sec")
                || key.ends_with("_last_ttft_seconds")
                || key.ends_with("_mtp_acceptance_ratio"))
        {
            output.push_str("tensa_");
        }
        output.push_str(sample);
        output.push('\n');
    }
    parts.headers.remove(header::CONTENT_LENGTH);
    axum::response::Response::from_parts(parts, output.into())
}

fn app_router(host: &TensaHost, token: String) -> Router {
    let mut router = host.router();
    let chats = host
        .control()
        .models()
        .iter()
        .filter(|m| {
            m.descriptor
                .capabilities
                .contains(&tensa_runtime::ModelCapability::Chat)
        })
        .count();
    if chats > 1 {
        router = router.layer(middleware::from_fn(multi_metrics));
    } else if chats == 0 {
        router = router.route(
            "/metrics",
            get(|| async {
                (
                    [(
                        header::CONTENT_TYPE,
                        "text/plain; version=0.0.4; charset=utf-8",
                    )],
                    "",
                )
            }),
        );
    }
    with_auth(router, token)
}

pub async fn run(
    cfg: EngineStartConfig,
    hub: hub::HubConfig,
    listener: std::net::TcpListener,
    token: String,
    shutdown: ShutdownSignal,
    gen_id: u64,
) -> Result<()> {
    let listener = tokio::net::TcpListener::from_std(listener)?;
    let data = supervisor::tensamo_data_dir().join("tensa");
    let data_init = data.clone();
    tokio::task::spawn_blocking(move || -> Result<()> {
        std::fs::create_dir_all(&data_init)?;
        hub::cleanup_orphaned_snapshot_views(&data_init);
        Ok(())
    })
    .await
    .context("initializing Tensa data dir")??;
    let cfg = Arc::new(cfg);
    let (entries, _views) = tokio::select! {
        _=shutdown.wait()=>return Ok(()),
        result=checkpoints(&cfg,&hub,&data)=>result?,
    };
    let ttl = if cfg.idle_release_s == 0 {
        Duration::MAX
    } else {
        Duration::from_secs(cfg.idle_release_s.into())
    };
    let mut builder = TensaHost::builder()
        .data_dir(data)
        .shutdown_signal(shutdown.clone())
        .keep_alive(ttl);
    if cfg.memory_budget_gib > 0 {
        builder = builder.memory_budget_bytes(u64::from(cfg.memory_budget_gib) << 30);
    }
    let default = entries.iter().find(|m| m.is_chat());
    if let Some(m) = default {
        builder = builder.default_chat_model(&m.id);
    }
    if !cfg.lazy_load && !cfg.model_id.trim().is_empty() {
        builder = builder.preload(Preload::Models(vec![cfg.model_id.trim().into()]));
    }
    let ids: Vec<_> = entries.iter().map(|m| m.id.clone()).collect();
    for entry in entries {
        builder = builder.register_adapter(entry);
    }
    let host = builder.build().await.context("Starting embedded Tensa")?;
    let router = app_router(&host, token);
    let summary = ids.join(", ");
    supervisor::ready(gen_id, ids);
    let result = tensa_server::serve_listener_with_shutdown(
        listener,
        router,
        None,
        host.capabilities().to_vec(),
        summary,
        shutdown.clone(),
    )
    .await;
    shutdown.trigger();
    // The HTTP server bounds its drain. A detached blocking load or decode can
    // outlive that deadline. Keep the session until all leases have returned.
    let control = host.control();
    while control.models().iter().any(|m| {
        m.active_leases > 0
            || matches!(
                m.state,
                tensa_runtime::ModelState::Loading | tensa_runtime::ModelState::Unloading
            )
    }) {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let closed = host.shutdown().await;
    if closed.is_err() {
        while control
            .models()
            .iter()
            .any(|m| m.state == tensa_runtime::ModelState::Unloading)
        {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }
    closed?;
    result?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, http::Request, routing::post};
    use tower::ServiceExt;
    #[test]
    fn aliases_preserve_canonical_ids_and_first_short_name() {
        let mut names = HashSet::from(["a/Gemma4".into(), "b/Gemma4".into(), "gemma4".into()]);
        let a = chat_aliases("a/Gemma4", &mut names);
        assert!(a.contains(&"tensamo/a/Gemma4".into()));
        assert!(a.contains(&"tensamo/gemma4".into()));
        assert!(a.contains(&"Gemma4".into()));
        assert!(!a.contains(&"gemma4".into()));
        assert!(!chat_aliases("b/Gemma4", &mut names).contains(&"Gemma4".into()));
    }

    #[tokio::test]
    async fn auth_exempts_only_health_and_accepts_both_key_headers() {
        let app = with_auth(
            Router::new()
                .route("/health", get(|| async {}))
                .route("/metrics", get(|| async {}))
                .route("/v1/chat/completions", post(|| async {})),
            "secret".into(),
        );
        for (path, header, value, expected) in [
            ("/health", "authorization", "", 200),
            ("/metrics", "authorization", "", 401),
            ("/metrics", "authorization", "Bearer secret", 200),
            ("/v1/chat/completions", "authorization", "Bearer wrong", 401),
            ("/v1/chat/completions", "x-api-key", "secret", 200),
        ] {
            let req = Request::builder()
                .uri(path)
                .method(if path.starts_with("/v1") {
                    "POST"
                } else {
                    "GET"
                })
                .header(header, value)
                .body(Body::empty())
                .unwrap();
            assert_eq!(app.clone().oneshot(req).await.unwrap().status(), expected);
        }
    }

    #[tokio::test]
    async fn registers_enabled_adapters_and_serves_metrics_without_chat() -> Result<()> {
        for with_chat in [false, true] {
            let data = tempfile::tempdir()?;
            let mut entries = Vec::new();
            for family in adapters::enabled_adapters() {
                let adapter = Adapter {
                    id: format!("owner/{}-test", family.name),
                    aliases: vec![],
                    family,
                    bytes: 1,
                    files: hub::ResolvedModel {
                        model_dir: data.path().into(),
                        #[cfg(feature = "qwen4")]
                        tokenizer_path: None,
                        #[cfg(feature = "qwen4")]
                        chat_template_path: None,
                    },
                    #[cfg(any(feature = "gemma4", feature = "qwen4"))]
                    config: Arc::new(EngineStartConfig::default()),
                };
                if with_chat || !adapter.is_chat() {
                    entries.push(adapter);
                }
            }
            assign_aliases(&mut entries);
            let mut builder = TensaHost::builder().data_dir(data.path());
            let default = entries.iter().find(|m| m.is_chat());
            if let Some(m) = default {
                builder = builder.default_chat_model(&m.id);
            }
            let count = entries.len();
            for entry in entries {
                builder = builder.register_adapter(entry);
            }
            let host = builder.build().await?;
            assert_eq!(host.control().models().len(), count);
            let app = app_router(&host, "test".into());
            let request = |path: &str| {
                Request::builder()
                    .uri(path)
                    .header("x-api-key", "test")
                    .body(Body::empty())
                    .unwrap()
            };
            let response = app.clone().oneshot(request("/metrics")).await?;
            assert_eq!(response.status(), 200);
            assert_eq!(
                response.headers()[header::CONTENT_TYPE],
                "text/plain; version=0.0.4; charset=utf-8"
            );
            let bytes = axum::body::to_bytes(response.into_body(), 65536).await?;
            let samples = std::str::from_utf8(&bytes)?;
            for m in host.control().models() {
                if m.descriptor
                    .capabilities
                    .contains(&tensa_runtime::ModelCapability::Chat)
                {
                    for key in [
                        "requests_total",
                        "in_flight_requests",
                        "decode_tok_per_sec",
                        "last_ttft_seconds",
                        "active_gpu_bytes",
                    ] {
                        assert!(
                            samples.contains(&format!("tensa_{}_{key}", m.descriptor.family)),
                            "{samples}"
                        );
                    }
                }
            }
            let health = app.oneshot(request("/health")).await?;
            let body = axum::body::to_bytes(health.into_body(), 65536).await?;
            let json: serde_json::Value = serde_json::from_slice(&body)?;
            if with_chat && cfg!(feature = "qwen4") {
                let names = json["models"].as_array().unwrap();
                for alias in [
                    "qwen4",
                    "tensamo/qwen4",
                    "tensamo/qwen4-35b-a3b",
                    "tensamo/qwen4-instant",
                    "tensamo/qwen4-reasoner",
                ] {
                    assert!(names.iter().any(|name| name == alias), "{alias}");
                }
            }
            host.shutdown().await?;
        }
        Ok(())
    }
}
