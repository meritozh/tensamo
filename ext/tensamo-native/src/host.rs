//! One loopback listener and one model manager for the lifetime of a session.
use crate::{
    EngineStartConfig, ModelRuntimeConfig,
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

pub(crate) fn resolve_model_config(cfg: &EngineStartConfig, id: &str) -> ModelRuntimeConfig {
    if let Some(mc) = cfg.model_configs.iter().find(|mc| mc.model_id == id) {
        return mc.clone();
    }
    if id != cfg.model_id.trim() {
        return ModelRuntimeConfig {
            model_id: id.into(),
            idle_release_s: cfg.idle_release_s,
            max_concurrency: 1,
            ..Default::default()
        };
    }
    ModelRuntimeConfig {
        model_id: id.into(),
        max_context: cfg.max_context,
        effective_context: cfg.effective_context,
        idle_release_s: cfg.idle_release_s,
        no_vision: cfg.no_vision,
        max_concurrency: cfg.max_concurrency,
        tensa_profile: cfg.tensa_profile.clone(),
        tensa_mtp: cfg.tensa_mtp,
        tensa_mtp_depth: cfg.tensa_mtp_depth,
        tensa_dense_bits: cfg.tensa_dense_bits.clone(),
        tensa_ple_resident: cfg.tensa_ple_resident,
    }
}

async fn checkpoints(
    cfg: &EngineStartConfig,
    live_ttls: &supervisor::LiveTtls,
    models_sink: &Arc<std::sync::OnceLock<tensa_runtime::ModelManager>>,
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
                model_config: resolve_model_config(cfg, &id),
                native_context: info.native_context,
                live_ttls: live_ttls.clone(),
                models_sink: Some(models_sink.clone()),
                id,
                files,
                family,
                bytes: info.size_bytes as u64,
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
    if chats >= 1 {
        router = router.layer(middleware::from_fn(multi_metrics));
    } else {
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
    let live_ttls = supervisor::LiveTtls::default();
    let models_sink = Arc::new(std::sync::OnceLock::new());
    let (entries, _views) = tokio::select! {
        _=shutdown.wait()=>return Ok(()),
        result=checkpoints(&cfg,&live_ttls,&models_sink,&hub,&data)=>result?,
    };
    let ttl = supervisor::idle_duration(cfg.idle_release_s);
    {
        let mut ttls = live_ttls.write().unwrap();
        for entry in &entries {
            ttls.insert(
                entry.id.clone(),
                supervisor::idle_duration(entry.model_config.idle_release_s),
            );
        }
    }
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
    let models_mgr = models_sink.get().cloned();
    let ttl_sync = supervisor::spawn_ttl_sync_task(
        host.control(),
        models_mgr.clone(),
        live_ttls.clone(),
        shutdown.clone(),
    );
    let router = app_router(&host, token);
    let summary = ids.join(", ");
    supervisor::ready(gen_id, ids, host.control(), models_mgr, live_ttls);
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
    let _ = ttl_sync.await;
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

    #[test]
    fn model_config_isolated_from_legacy_primary_and_other_entries() {
        let explicit = ModelRuntimeConfig {
            model_id: "second".into(),
            max_context: 4096,
            ..Default::default()
        };
        let mut cfg = EngineStartConfig {
            model_id: " first ".into(),
            max_context: 8192,
            effective_context: 7900,
            idle_release_s: 5_000_000_000,
            no_vision: true,
            max_concurrency: 4,
            tensa_profile: "compact".into(),
            tensa_dense_bits: "6".into(),
            tensa_mtp: true,
            tensa_mtp_depth: 2,
            tensa_ple_resident: true,
            model_configs: vec![explicit.clone()],
            ..Default::default()
        };
        let legacy = resolve_model_config(&cfg, "first");
        assert_eq!(legacy.max_context, 8192);
        assert!(legacy.tensa_mtp && legacy.no_vision);
        assert_eq!(resolve_model_config(&cfg, "second"), explicit);
        assert_eq!(
            resolve_model_config(&cfg, "third"),
            ModelRuntimeConfig {
                model_id: "third".into(),
                idle_release_s: 5_000_000_000,
                max_concurrency: 1,
                ..Default::default()
            }
        );
        cfg.model_configs.push(ModelRuntimeConfig {
            model_id: "first".into(),
            ..Default::default()
        });
        assert_eq!(resolve_model_config(&cfg, "first"), cfg.model_configs[1]);
    }

    #[tokio::test]
    async fn registers_adapters_and_serves_zero_single_and_multi_chat_metrics() -> Result<()> {
        for chat_limit in [0, 1, usize::MAX] {
            let mut chats = 0;
            let live_ttls = supervisor::LiveTtls::default();
            let ttl = if chat_limit == 1 { 604_800 } else { 0 };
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
                    native_context: 8192,
                    live_ttls: live_ttls.clone(),
                    models_sink: None,
                    model_config: ModelRuntimeConfig {
                        idle_release_s: ttl,
                        ..Default::default()
                    },
                };
                if adapter.is_chat() {
                    if chats == chat_limit {
                        continue;
                    }
                    chats += 1;
                }
                entries.push(adapter);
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
                assert_eq!(
                    m.descriptor.default_keep_alive_s,
                    Some(if ttl == 0 { u64::MAX } else { 604_800 })
                );
                if m.descriptor
                    .capabilities
                    .contains(&tensa_runtime::ModelCapability::Chat)
                {
                    let family = &m.descriptor.family;
                    let labels = format!(r#"{{model="{}",family="{family}"}}"#, m.descriptor.id);
                    for key in ["requests_total", "in_flight_requests", "active_gpu_bytes"] {
                        assert!(
                            samples.contains(&format!("{family}_{key}{labels} ")),
                            "{samples}"
                        );
                        assert!(
                            samples.contains(&format!("tensa_{family}_{key} ")),
                            "{samples}"
                        );
                    }
                    for key in [
                        "decode_tok_per_sec",
                        "live_decode_tok_per_sec",
                        "last_ttft_seconds",
                    ] {
                        assert!(
                            samples.contains(&format!("tensa_{family}_{key}{labels} ")),
                            "{samples}"
                        );
                    }
                }
            }
            let health = app.oneshot(request("/health")).await?;
            let body = axum::body::to_bytes(health.into_body(), 65536).await?;
            let json: serde_json::Value = serde_json::from_slice(&body)?;
            if chat_limit == usize::MAX && cfg!(feature = "qwen4") {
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
