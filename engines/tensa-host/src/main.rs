//! Tensamo's multi-model tensa engine host.
//!
//! Links upstream Tensa as a Rust library with no external
//! `tensa` CLI involved, and serves ALL locally installed Tensa-compatible checkpoints through
//! one resident process backed by a single shared [`TensaHost`]:
//! - Simultaneous multi-model GPU residency within the shared Metal working-set budget
//! - On-demand singleflight auto-load on first request (0 GB standby when `--preload` is omitted)
//! - Per-model idle TTL auto-unload + memory-budget LRU eviction
//! - Multi-model chat routing across any number of Qwen4 and Gemma 4 checkpoints
//! - Native ASR, TTS, Music, Video, Image, SVG, Decide, and Realtime routing
//! - Uniform loopback Bearer token authentication (`TENSAMO_API_KEY`)
//!
//! Protocol with Tensamo: every line on stdout is one JSON event
//! (`{"event":"downloading"|"listening"|"loading"|"ready"|"error"|"stopped", ...}`); logs go to stderr.
#![forbid(unsafe_code)]

mod hub;

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
};
use clap::{Args, Parser, Subcommand};
use objc2_metal::MTLDevice;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    io::Write,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use tempfile::NamedTempFile;
use tensa_server::host::{
    AceMusic, AcquireOptions, Backend, CohereAsr, Family, FishAtd, FishThinker, FluxSchnell,
    Gemma4, HostError, IndexTts, Ltx, ModelSpec, Qwen4, Realtime, ShutdownSignal, StrandsDecider,
    TensaHost, UnlimitedSvg, VoxCpm, Wan, WanVariant,
};

const GIB: u64 = 1024 * 1024 * 1024;
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Parser)]
#[command(name = "tensamo-tensa-host", version = VERSION)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Prints this Mac's GPU as tensa sees it, as one JSON object.
    Hardware,
    /// Serves all locally registered Tensa checkpoints through one multi-model runtime daemon.
    Serve(Box<ServeArgs>),
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Load Gemma 4 without its vision tower.
    #[arg(long)]
    no_vision: bool,
    /// Address to bind; port 0 picks a free one (reported in the `listening` event).
    #[arg(long, default_value = "127.0.0.1:0")]
    bind: SocketAddr,
    /// Protect all endpoints except /health. Prefer the environment to avoid exposing keys in argv.
    #[arg(long, env = "TENSAMO_API_KEY", hide_env_values = true)]
    api_key: Option<SecretString>,
    /// Optional JSON manifest listing locally installed checkpoints to register into the shared runtime.
    #[arg(long)]
    models_manifest: Option<PathBuf>,
    /// Optional local checkpoint directory for `--model-id`.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Optional primary/requested model ID (resolved/downloaded via HF_ENDPOINT if not in `--models-manifest`).
    #[arg(long)]
    model_id: Option<String>,
    /// Optional Hugging Face Hub endpoint URL (defaults to `HF_ENDPOINT` or `https://huggingface.co`).
    #[arg(long, env = "HF_ENDPOINT")]
    hf_endpoint: Option<String>,
    /// Offline mode: fail instead of contacting the remote hub if weights are missing.
    #[arg(long)]
    offline: bool,
    /// GPU memory budget in GiB (default: tensa's, 78% of the recommended working set).
    #[arg(long)]
    memory_budget_gib: Option<u64>,
    /// Idle seconds before weights are unloaded; 0 keeps them loaded.
    #[arg(long, default_value_t = 0)]
    keep_alive_s: u64,
    /// Load the primary model's weights at start instead of waiting for the first request.
    #[arg(long)]
    preload: bool,
    /// Directory for tensa's conversation and artifact stores.
    #[arg(long)]
    data_dir: PathBuf,
    /// Lightning MTP speculative decoding (`on` or `off`; only used by Qwen4).
    #[arg(long)]
    mtp: Option<OnOff>,
    /// MTP draft depth K per verify pass.
    #[arg(long)]
    mtp_depth: Option<usize>,
    /// Runtime profile: `native`, `balanced`, `fast` or `compact`.
    #[arg(long)]
    profile: Option<String>,
    /// Dense weight bits at load: `native`, `6` or `4`.
    #[arg(long)]
    dense_bits: Option<String>,
    /// Keep the PLE table wired in GPU memory (`on` or `off`).
    #[arg(long)]
    ple_resident: Option<OnOff>,
    /// Concurrent requests admitted ahead of the GPU actor.
    #[arg(long)]
    max_concurrency: Option<usize>,
    /// Longest context (prompt + output) accepted per request.
    #[arg(long)]
    max_context: Option<usize>,
    /// Exit when this process (Tensamo) exits.
    #[arg(long)]
    parent_pid: Option<u32>,
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
enum OnOff {
    On,
    Off,
}

impl OnOff {
    fn get(self) -> bool {
        matches!(self, Self::On)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ManifestModelEntry {
    id: String,
    dir: PathBuf,
    #[serde(default)]
    no_vision: Option<bool>,
}

#[derive(Debug, Clone)]
struct ResolvedModelEntry {
    id: String,
    model_dir: PathBuf,
    tokenizer_path: Option<PathBuf>,
    chat_template_path: Option<PathBuf>,
    no_vision: bool,
}

/// Writes one JSON event line to stdout.
fn emit(event: &str, mut fields: Value) {
    if let Value::Object(map) = &mut fields {
        map.insert("event".to_owned(), Value::from(event));
    }
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{fields}");
    let _ = out.flush();
}

fn main() {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let cli = Cli::parse();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    let result = runtime.block_on(async move {
        match cli.command {
            Command::Hardware => hardware(),
            Command::Serve(args) => serve(*args).await,
        }
    });
    if let Err(err) = result {
        emit("error", json!({ "message": format!("{err:#}") }));
        std::process::exit(1);
    }
}

// Backend exposes round-trip conversions for the platform context but does not
// re-export the backend trait or device capabilities in Tensa 0.12.
fn platform_context<T>(backend: Backend) -> Arc<T>
where
    Backend: From<Arc<T>> + Into<Arc<T>>,
{
    backend.into()
}

fn hardware() -> Result<()> {
    let metal = platform_context(Backend::open().context("no usable GPU")?);
    let profile = metal.gpu_profile();
    let device = metal.device();
    let out = json!({
        "device": device.name().to_string(),
        "metalTier": profile.tier.as_str(),
        "matrixUnits": profile.has_nax,
        "nativeBf16": profile.has_native_bf16,
        "wideGpu": profile.is_wide_gpu,
        "computeUnits": 0, // Tensa's Metal backend does not report a compute unit count.
        "recommendedMaxWorkingSetBytes": device.recommendedMaxWorkingSetSize(),
        "engineVersion": VERSION,
    });
    println!("{out}");
    Ok(())
}

fn load_manifest_entries(path: &Path) -> Result<Vec<ManifestModelEntry>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read models manifest {}", path.display()))?;
    let entries: Vec<ManifestModelEntry> = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON in models manifest {}", path.display()))?;
    Ok(entries)
}

fn resolve_local_metadata(dir: &Path) -> (Option<PathBuf>, Option<PathBuf>) {
    let tok = dir.join("tokenizer.json");
    let tokenizer_path = tok.is_file().then_some(tok);
    let tpl = dir.join("chat_template.jinja");
    let chat_template_path = tpl.is_file().then_some(tpl);
    (tokenizer_path, chat_template_path)
}

async fn serve(args: ServeArgs) -> Result<()> {
    let shutdown = ShutdownSignal::new();
    if let Some(pid) = args.parent_pid {
        watch_parent(pid, shutdown.clone());
    }
    let signal = shutdown.clone();
    use tokio::signal::unix::{SignalKind, signal as listen};
    let mut sigterm = listen(SignalKind::terminate()).context("installing SIGTERM handler")?;
    tokio::spawn(async move {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
        signal.trigger();
    });

    let mut entries: Vec<ResolvedModelEntry> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();

    // 1. Load all locally installed checkpoints from `--models-manifest` (if provided).
    if let Some(manifest_path) = args.models_manifest.as_deref() {
        let manifest = load_manifest_entries(manifest_path)?;
        for item in manifest {
            let id = item.id.trim().to_owned();
            if id.is_empty() || seen_ids.contains(&id) {
                continue;
            }
            if !item.dir.is_dir() {
                tracing::warn!(model_id = %id, dir = %item.dir.display(), "skipping missing local model directory");
                continue;
            }
            seen_ids.insert(id.clone());
            let (tokenizer_path, chat_template_path) = resolve_local_metadata(&item.dir);
            entries.push(ResolvedModelEntry {
                id,
                model_dir: item.dir,
                tokenizer_path,
                chat_template_path,
                no_vision: item.no_vision.unwrap_or(args.no_vision),
            });
        }
    }

    // 2. If an explicit `--model-id` was requested and isn't already in the manifest,
    //    resolve/download it via Hub (supports "Download & Start" for remote models).
    let primary_model_id = args
        .model_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    if let Some(ref req_id) = primary_model_id
        && !seen_ids.contains(req_id)
    {
        let mut hub_cfg = hub::HubConfig::from_env(args.hf_endpoint.clone(), args.offline);
        let model_id_for_progress = req_id.clone();
        hub_cfg.progress = Some(Arc::new(move |p| {
            emit(
                "downloading",
                json!({
                    "model": model_id_for_progress,
                    "repo": p.repo_id,
                    "file": p.file,
                    "fileIndex": p.file_index,
                    "totalFiles": p.total_files,
                    "downloadedBytes": p.batch_bytes,
                    "totalBytes": p.batch_total_bytes,
                }),
            );
        }));

        let resolved = tokio::select! {
            res = hub::resolve_or_download(args.model_dir.as_deref(), req_id, &hub_cfg) => {
                res.with_context(|| format!("cannot resolve model `{req_id}`"))?
            }
            () = shutdown.wait() => {
                tracing::info!("cancelled during model resolve/download; exiting");
                emit("stopped", json!({}));
                return Ok(());
            }
        };

        entries.push(ResolvedModelEntry {
            id: req_id.clone(),
            model_dir: resolved.model_dir,
            tokenizer_path: resolved.tokenizer_path,
            chat_template_path: resolved.chat_template_path,
            no_vision: args.no_vision,
        });
    }

    let listener = tokio::net::TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("cannot bind {}", args.bind))?;
    let addr = listener.local_addr()?;
    let keep_alive = if args.keep_alive_s == 0 {
        Duration::MAX
    } else {
        Duration::from_secs(args.keep_alive_s)
    };
    let primary = primary_model_id.as_deref();
    // Keep the views alive for lazy loads and subsequent reloads until shutdown.
    std::fs::create_dir_all(&args.data_dir)?;
    let mut views = Vec::new();
    let mut prepared = Vec::new();
    for mut entry in entries {
        match hub::indexed_snapshot_view(&entry.model_dir, &args.data_dir) {
            Ok(Some(view)) => {
                entry.model_dir = view.path().to_owned();
                views.push(view);
            }
            Ok(None) => {}
            Err(err) if primary != Some(&entry.id) => {
                tracing::warn!(model_id = %entry.id, error = %err, "skipping invalid snapshot");
                continue;
            }
            Err(err) => return Err(err),
        }
        prepared.push(entry);
    }
    let built = build_host(&args, prepared, addr, keep_alive, shutdown.clone()).await;
    if shutdown.is_triggered() {
        if let Ok((host, _)) = built {
            host.shutdown().await?;
        }
        emit("stopped", json!({}));
        return Ok(());
    }
    let (host, registered_ids) = built?;
    let control = host.control();
    let capabilities = host.capabilities().to_vec();
    let advertised_primary = primary
        .filter(|id| registered_ids.iter().any(|i| i == id))
        .or_else(|| registered_ids.first().map(String::as_str))
        .unwrap_or_default()
        .to_owned();
    let mut router = host.router();
    // Upstream only mounts /metrics when a Gemma or Qwen checkpoint is present.
    if !capabilities.iter().any(|c| c == "chat") {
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
    let router = with_auth(router, args.api_key);
    emit(
        "listening",
        json!({
            "addr": addr.to_string(),
            "port": addr.port(),
            "model": advertised_primary,
            "models": registered_ids,
            "capabilities": capabilities,
        }),
    );

    let server = tokio::spawn(tensa_server::serve_listener_with_shutdown(
        listener,
        router,
        None,
        capabilities,
        advertised_primary.clone(),
        shutdown.clone(),
    ));

    if args.preload && !registered_ids.is_empty() {
        let target_id = &advertised_primary;
        emit("loading", json!({ "model": target_id }));
        let started = Instant::now();
        let opts = AcquireOptions {
            keep_alive: Some(keep_alive),
            pin: args.keep_alive_s == 0,
        };
        let preload_outcome = tokio::select! {
            res = control.preload(target_id, opts) => Some(res),
            () = shutdown.wait() => None,
        };
        match preload_outcome {
            Some(Ok(_)) => emit(
                "ready",
                json!({
                    "model": target_id,
                    "models": registered_ids,
                    "loadSeconds": started.elapsed().as_secs_f64(),
                }),
            ),
            Some(Err(err)) => {
                emit(
                    "error",
                    json!({ "message": format!("cannot load {target_id}: {err}") }),
                );
                shutdown.trigger();
            }
            None => {
                tracing::info!("shutdown requested during preload; cancelling");
                shutdown.trigger();
            }
        }
    } else {
        emit(
            "ready",
            json!({
                "model": advertised_primary,
                "models": registered_ids,
                "lazy": true,
            }),
        );
    }

    let served = server.await;
    let cleanup = host.shutdown().await;
    emit("stopped", json!({}));
    served.context("server task")?.context("server")?;
    cleanup.context("host shutdown")
}

// Qwen4::config accepts a YAML file. Use its JSON subset so the upstream
// loader expands profiles and applies explicit overrides. Never persist keys.
fn qwen_config(args: &ServeArgs) -> Result<Option<NamedTempFile>> {
    let mut settings = json!({});
    if let Some(raw) = &args.profile {
        let profile = match raw.trim().to_ascii_lowercase().as_str() {
            "native" | "lossless" | "default" => "native",
            "balanced" | "daily" | "quality" => "balanced",
            "fast" | "speed" | "turbo" => "fast",
            "compact" | "low-mem" | "lowmem" | "36gb" => "compact",
            _ => anyhow::bail!("invalid --profile {raw}"),
        };
        settings["profile"] = json!(profile);
    }
    if let Some(v) = args.mtp {
        settings["mtpEnabled"] = json!(v.get());
    }
    if let Some(v) = args.mtp_depth {
        settings["mtpDraftDepth"] = json!(v);
    }
    if let Some(v) = args.ple_resident {
        settings["pleResident"] = json!(v.get());
    }
    if let Some(v) = args.max_context {
        settings["maxContextTokens"] = json!(v);
    }
    if settings == json!({}) {
        return Ok(None);
    }
    let mut file = NamedTempFile::new_in(&args.data_dir)?;
    serde_json::to_writer(&mut file, &settings)?;
    Ok(Some(file))
}

// Reserve canonical IDs first. If two repos have the same suffix, the first
// manifest entry owns the short name, as in the original Tensamo dispatcher.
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

fn model_spec(
    entry: &ResolvedModelEntry,
    family: Family,
    args: &ServeArgs,
    addr: SocketAddr,
    config: Option<&NamedTempFile>,
    names: &mut HashSet<String>,
    only_qwen: bool,
) -> Result<ModelSpec> {
    let id = &entry.id;
    let dir = &entry.model_dir;
    Ok(match family {
        Family::Gemma4 => chat_aliases(id, names)
            .into_iter()
            .fold(Gemma4::new(id, dir).vision(!entry.no_vision), Gemma4::alias)
            .into(),
        Family::Qwen4 => {
            let mut model = Qwen4::new(id, dir).bind(addr);
            if let Some(path) = &entry.tokenizer_path {
                model = model.tokenizer(path);
            }
            if let Some(path) = &entry.chat_template_path {
                model = model.chat_template(path);
            }
            if let Some(file) = config {
                model = model.config(file.path());
            }
            if let Some(bits) = &args.dense_bits {
                model = model.dense_bits(bits.parse().map_err(anyhow::Error::msg)?);
            }
            if let Some(n) = args.max_concurrency {
                model = model.max_concurrency(n.max(1));
            }
            let mut aliases = chat_aliases(id, names);
            if only_qwen {
                for alias in [
                    "qwen4",
                    "tensamo/qwen4",
                    "tensamo/qwen4-35b-a3b",
                    "tensamo/qwen4-instant",
                    "tensamo/qwen4-reasoner",
                ] {
                    if names.insert(alias.to_owned()) {
                        aliases.push(alias.to_owned());
                    }
                }
            }
            aliases.into_iter().fold(model, Qwen4::alias).into()
        }
        Family::CohereAsr => CohereAsr::new(id, dir).into(),
        Family::VoxCpm => VoxCpm::new(id, dir).into(),
        Family::IndexTts => IndexTts::new(id, dir).into(),
        Family::AceMusic => AceMusic::new(id, dir).into(),
        Family::Ltx => Ltx::new(id, dir).into(),
        Family::Wan => {
            let lower = id.to_ascii_lowercase();
            let variant = if lower.contains("fp8") || lower.contains("14b") {
                WanVariant::I2vA14b
            } else {
                WanVariant::Ti2v5b
            };
            let mut model = Wan::new(id, dir).variant(variant);
            if let Some(tok) = &entry.tokenizer_path {
                model = model.tokenizer_fallback(tok);
            }
            model.into()
        }
        Family::FluxSchnell => FluxSchnell::new(id, dir).into(),
        Family::UnlimitedSvg => UnlimitedSvg::new(id, dir).into(),
        Family::StrandsDecider => StrandsDecider::new(id, dir).into(),
        Family::FishAtd => FishAtd::new(id, dir).into(),
        Family::FishThinker => FishThinker::new(id, dir).into(),
        _ => anyhow::bail!("unsupported family {family:?}"),
    })
}

async fn build_host(
    args: &ServeArgs,
    entries: Vec<ResolvedModelEntry>,
    addr: SocketAddr,
    keep_alive: Duration,
    shutdown: ShutdownSignal,
) -> Result<(TensaHost, Vec<String>)> {
    let primary = args.model_id.as_deref().map(str::trim);
    let mut models = Vec::new();
    for entry in &entries {
        match detect_model_family(&entry.model_dir, &entry.id) {
            Ok(family) => models.push((entry, family)),
            Err(err) if entries.len() == 1 && primary == Some(&entry.id) => return Err(err),
            Err(err) => {
                tracing::warn!(model_id = %entry.id, error = %err, "skipping unsupported checkpoint")
            }
        }
    }
    let config = if models.iter().any(|(_, f)| *f == Family::Qwen4) {
        qwen_config(args)?
    } else {
        None
    };
    // An invalid secondary tokenizer or checkpoint must not prevent startup
    // of the other local models. Rebuild the alias and default tables on retry.
    loop {
        let mut names = models.iter().map(|(e, _)| e.id.clone()).collect();
        let mut builder = TensaHost::builder()
            .data_dir(&args.data_dir)
            .keep_alive(keep_alive)
            .shutdown_signal(shutdown.clone());
        if let Some(gib) = args.memory_budget_gib {
            builder = builder.memory_budget_bytes(gib.saturating_mul(GIB));
        }
        let first = |family| models.iter().find(|(_, f)| *f == family).map(|(e, _)| *e);
        let atd = first(Family::FishAtd);
        let thinker = first(Family::FishThinker);
        let tts = first(Family::VoxCpm);
        let realtime = atd.zip(thinker).zip(tts);
        let mut ids = Vec::new();
        let mut chats = Vec::new();
        let only_qwen = models.iter().filter(|(_, f)| *f == Family::Qwen4).count() == 1;
        for &(entry, family) in &models {
            if realtime.is_none()
                && (Some(&entry.id) == atd.map(|e| &e.id)
                    || Some(&entry.id) == thinker.map(|e| &e.id))
            {
                continue;
            }
            let spec = model_spec(
                entry,
                family,
                args,
                addr,
                config.as_ref(),
                &mut names,
                only_qwen,
            )?;
            builder = builder.register(spec);
            ids.push(entry.id.clone());
            if matches!(family, Family::Gemma4 | Family::Qwen4) {
                chats.push(entry.id.as_str());
            }
            if family == Family::Qwen4 && primary == Some(&entry.id) {
                builder = builder.primary_qwen(&entry.id);
            }
        }
        if let Some(default) = primary
            .filter(|id| chats.contains(id))
            .or_else(|| chats.first().copied())
        {
            builder = builder.default_chat_model(default);
        }
        if let Some(((atd, thinker), tts)) = realtime {
            builder = builder.register(Realtime::new(&atd.id, &thinker.id, &tts.id));
        } else if atd.is_some() || thinker.is_some() {
            // Realtime::new requires all three models even for standalone ATD
            // or thinker routes. Keep those routes via the server's own plugin.
            let backend = Backend::open()?;
            let plugin = tensa_server::realtime::FishRealtimePlugin::new(
                backend.clone().into(),
                atd.map(|e| e.model_dir.clone()),
                thinker.map(|e| e.model_dir.clone()),
                tts.map_or_else(|| "voxcpm2".to_owned(), |e| e.id.clone()),
            );
            builder = builder.backend(backend).plugin(Box::new(plugin));
        }
        match builder.build().await {
            Ok(host) => {
                for model in host.control().models() {
                    if !ids.contains(&model.descriptor.id) {
                        ids.push(model.descriptor.id);
                    }
                }
                return Ok((host, ids));
            }
            Err(err) => {
                if let HostError::InvalidCheckpoint { model, .. } = &err
                    && (models.len() > 1 || primary != Some(model))
                    && let Some(index) = models.iter().position(|(e, _)| &e.id == model)
                {
                    tracing::warn!(error = %err, "skipping invalid checkpoint");
                    models.remove(index);
                    continue;
                }
                return Err(err.into());
            }
        }
    }
}

fn with_auth(router: Router, key: Option<SecretString>) -> Router {
    match key.filter(|k| !k.expose_secret().trim().is_empty()) {
        Some(key) => router.layer(middleware::from_fn_with_state(
            Arc::new(key),
            auth_middleware,
        )),
        None => router,
    }
}

async fn auth_middleware(
    State(expected): State<Arc<SecretString>>,
    request: Request,
    next: Next,
) -> Response {
    if request.uri().path() == "/health" {
        return next.run(request).await;
    }
    let expected = expected.expose_secret().trim();
    let headers = request.headers();
    let bearer_ok = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| {
            raw.strip_prefix("Bearer ")
                .or_else(|| raw.strip_prefix("bearer "))
        })
        .is_some_and(|tok| constant_time_eq(tok.trim().as_bytes(), expected.as_bytes()));
    let x_api_ok = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|tok| constant_time_eq(tok.trim().as_bytes(), expected.as_bytes()));

    if bearer_ok || x_api_ok {
        return next.run(request).await;
    }

    (
        StatusCode::UNAUTHORIZED,
        Json(json!({
            "error": {
                "message": "Unauthorized: invalid or missing Tensamo Bearer token",
                "type": "authentication_error",
                "code": "unauthorized"
            }
        })),
    )
        .into_response()
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Detects the model family from local checkpoint files, `config.json`, and model ID.
fn detect_model_family(model_dir: &Path, model_id: &str) -> Result<Family> {
    let lower_id = model_id.to_ascii_lowercase();
    let lower_dir = model_dir.to_string_lossy().to_ascii_lowercase();

    // Directory layout checks for checkpoints without standard top-level model_type.
    if model_dir.join("decision_config.json").is_file() || lower_id.contains("strands-decider") {
        return Ok(Family::StrandsDecider);
    }
    if model_dir.join("cfm_estimator.safetensors").is_file()
        || model_dir.join("gpt_int8.safetensors").is_file()
        || lower_id.contains("indextts")
    {
        return Ok(Family::IndexTts);
    }
    if model_dir.join("flux1-schnell.safetensors").is_file()
        || lower_id.contains("flux.1-schnell")
        || lower_id.contains("flux-schnell")
    {
        return Ok(Family::FluxSchnell);
    }
    if model_dir.join("diffusion_models").is_dir()
        || lower_id.contains("ltx-2")
        || lower_dir.contains("ltx-2")
    {
        return Ok(Family::Ltx);
    }
    if model_dir.join("split_files").is_dir()
        || lower_id.contains("wan_2.2")
        || lower_id.contains("wan-2.2")
        || lower_id.contains("wan2.2")
    {
        return Ok(Family::Wan);
    }
    if (model_dir.join("dit").is_dir() && model_dir.join("lm").is_dir())
        || lower_id.contains("ace-music")
    {
        return Ok(Family::AceMusic);
    }
    if lower_id.contains("voxcpm") {
        return Ok(Family::VoxCpm);
    }
    if lower_id.contains("unlimited-svg") {
        return Ok(Family::UnlimitedSvg);
    }
    if lower_id.contains("realtime1-mini") || lower_id.contains("fish-realtime") {
        return Ok(if lower_id.contains("atd") {
            Family::FishAtd
        } else {
            Family::FishThinker
        });
    }

    let cfg: Option<Value> = std::fs::read_to_string(model_dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok());

    if let Some(ref cfg) = cfg {
        let model_type = cfg
            .get("model_type")
            .and_then(Value::as_str)
            .or_else(|| {
                cfg.get("text_config")
                    .and_then(|v| v.get("model_type"))
                    .and_then(Value::as_str)
            })
            .unwrap_or_default()
            .to_ascii_lowercase();
        let archs = cfg
            .get("architectures")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        if model_type.contains("cohere_asr")
            || model_type.contains("cohere_transcribe")
            || cfg.get("alignment_head_config").is_some()
            || archs.iter().any(|a| a.contains("cohereasr"))
            || lower_id.contains("cohere-transcribe")
        {
            return Ok(Family::CohereAsr);
        }
        if model_type.contains("voxcpm") || archs.iter().any(|a| a.contains("voxcpm")) {
            return Ok(Family::VoxCpm);
        }
        if model_type.contains("unlimited_svg") || archs.iter().any(|a| a.contains("unlimitedsvg"))
        {
            return Ok(Family::UnlimitedSvg);
        }
        if model_type.contains("gemma4") {
            return Ok(Family::Gemma4);
        }
        if model_type.contains("qwen4") {
            return Ok(Family::Qwen4);
        }
        anyhow::bail!(
            "unsupported model architecture `{model_type}` in {}",
            model_dir.display()
        );
    }

    if lower_id.contains("cohere-transcribe") {
        return Ok(Family::CohereAsr);
    }
    if lower_id.contains("gemma-4") || lower_id.contains("gemma4") {
        return Ok(Family::Gemma4);
    }
    if lower_id.contains("qwen4") {
        return Ok(Family::Qwen4);
    }
    anyhow::bail!(
        "cannot detect Tensa model family for `{model_id}` in {}",
        model_dir.display()
    )
}

fn watch_parent(pid: u32, shutdown: ShutdownSignal) {
    tokio::spawn(async move {
        while std::os::unix::process::parent_id() == pid {
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        tracing::info!("Tensamo exited; stopping");
        shutdown.trigger();
        tokio::time::sleep(Duration::from_secs(3)).await;
        std::process::exit(0);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::Body, routing::post};
    use tower::ServiceExt;

    #[test]
    fn snapshot_view_keeps_shards_local_and_rejects_foreign_blobs() -> Result<()> {
        use std::fs;
        use std::os::unix::fs::{MetadataExt, symlink};
        let tmp = tempfile::tempdir()?;
        let repo = tmp.path().join("models--owner--model");
        let snapshot = repo.join("snapshots/revision");
        let blobs = repo.join("blobs");
        fs::create_dir_all(&snapshot)?;
        fs::create_dir(&blobs)?;
        fs::write(snapshot.join("model.safetensors.index.json"), "{}")?;
        let blob = blobs.join("a".repeat(64));
        fs::write(&blob, "test")?;
        let shard = snapshot.join("shard.safetensors");
        symlink(&blob, &shard)?;
        let view = hub::indexed_snapshot_view(&snapshot, tmp.path())?.unwrap();
        let linked = view.path().join("shard.safetensors");
        assert!(!linked.is_symlink());
        assert_eq!(linked.metadata()?.ino(), blob.metadata()?.ino());
        drop(view);
        assert!(!linked.exists());
        assert!(shard.is_symlink());
        let foreign = tmp.path().join("b".repeat(64));
        fs::write(&foreign, "outside")?;
        symlink(foreign, snapshot.join("other.safetensors"))?;
        assert!(hub::indexed_snapshot_view(&snapshot, tmp.path()).is_err());
        Ok(())
    }

    // Inspect the settings actually installed by Tensa, including profile
    // expansion and CLI overrides. No model weights or network are needed.
    #[tokio::test]
    async fn qwen_cli_reaches_the_host_loader() -> Result<()> {
        use tensa_server::host::{CapabilityPlugin, PluginContext, PluginRegistration};
        #[derive(Debug)]
        struct Inspect;
        impl CapabilityPlugin for Inspect {
            fn name(&self) -> &'static str {
                "inspect"
            }
            fn register(
                &self,
                ctx: &mut PluginContext<'_>,
            ) -> Result<Option<PluginRegistration>, String> {
                let cfg = ctx.server_state.chat.as_ref().unwrap().config.load();
                assert_eq!(cfg.profile.unwrap().to_string(), "compact");
                assert_eq!(cfg.ple_bits.target_bits(), Some(3));
                assert_eq!(cfg.lm_head_bits.target_bits(), Some(4));
                assert_eq!(cfg.dense_bits.target_bits(), Some(6));
                assert!(cfg.ple_resident);
                assert!(!cfg.mtp_enabled);
                assert_eq!(cfg.mtp_draft_depth, 3);
                assert_eq!(cfg.max_context_tokens, 8192);
                assert_eq!(cfg.max_concurrency, 7);
                for alias in ["org/Qwen4", "tensamo/org/Qwen4", "qwen4", "qwen4-35b-a3b"] {
                    assert!(cfg.resolve_alias(alias).is_some());
                }
                Ok(None)
            }
        }
        let dir = tempfile::tempdir()?;
        let path = dir.path();
        std::fs::write(path.join("config.json"), r#"{"model_type":"qwen4"}"#)?;
        std::fs::write(path.join("model.safetensors"), [])?;
        std::fs::write(
            path.join("tokenizer.json"),
            r#"{"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
        )?;
        let Command::Serve(args) = Cli::try_parse_from([
            "host",
            "serve",
            "--data-dir",
            path.to_str().unwrap(),
            "--profile",
            "compact",
            "--mtp",
            "off",
            "--mtp-depth",
            "3",
            "--dense-bits",
            "6",
            "--ple-resident",
            "on",
            "--max-context",
            "8192",
            "--max-concurrency",
            "7",
        ])?
        .command
        else {
            unreachable!()
        };
        let file = qwen_config(&args)?;
        let entry = ResolvedModelEntry {
            id: "org/Qwen4".into(),
            model_dir: path.to_owned(),
            tokenizer_path: None,
            chat_template_path: None,
            no_vision: false,
        };
        let spec = model_spec(
            &entry,
            Family::Qwen4,
            &args,
            args.bind,
            file.as_ref(),
            &mut HashSet::from([entry.id.clone()]),
            true,
        )?;
        spec.validate()?;
        let Ok(backend) = Backend::open() else {
            return Ok(());
        };
        let host = TensaHost::builder()
            .backend(backend)
            .data_dir(path)
            .register(spec)
            .plugin(Box::new(Inspect))
            .build()
            .await?;
        host.shutdown().await?;
        Ok(())
    }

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
            Some("secret".into()),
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
    fn detect_model_family_recognizes_cohere_asr_gemma4_and_qwen4() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path();

        let asr_dir = base.join("asr");
        std::fs::create_dir_all(&asr_dir).unwrap();
        std::fs::write(
            asr_dir.join("config.json"),
            r#"{"architectures":["CohereAsrV2ForConditionalGeneration"],"alignment_head_config":{"vocab_size":14965}}"#,
        )
        .unwrap();
        assert_eq!(
            detect_model_family(&asr_dir, "CohereLabs/cohere-transcribe-2.0-nano").unwrap(),
            Family::CohereAsr
        );

        let gemma_dir = base.join("gemma");
        std::fs::create_dir_all(&gemma_dir).unwrap();
        std::fs::write(
            gemma_dir.join("config.json"),
            r#"{"text_config":{"model_type":"gemma4_text"}}"#,
        )
        .unwrap();
        assert_eq!(
            detect_model_family(&gemma_dir, "unsloth/gemma-4-E4B-it-UD-MLX-4bit").unwrap(),
            Family::Gemma4
        );

        let qwen_dir = base.join("qwen");
        std::fs::create_dir_all(&qwen_dir).unwrap();
        std::fs::write(
            qwen_dir.join("config.json"),
            r#"{"model_type":"qwen4_moe"}"#,
        )
        .unwrap();
        assert_eq!(
            detect_model_family(&qwen_dir, "mlx-community/Qwen4-35B-A3B-oQ4e-mtp").unwrap(),
            Family::Qwen4
        );

        let decider_dir = base.join("decider");
        std::fs::create_dir_all(&decider_dir).unwrap();
        std::fs::write(decider_dir.join("decision_config.json"), "{}").unwrap();
        assert_eq!(
            detect_model_family(
                &decider_dir,
                "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"
            )
            .unwrap(),
            Family::StrandsDecider
        );

        let indextts_dir = base.join("indextts");
        std::fs::create_dir_all(&indextts_dir).unwrap();
        std::fs::write(indextts_dir.join("cfm_estimator.safetensors"), "x").unwrap();
        assert_eq!(
            detect_model_family(&indextts_dir, "yunfengwang/IndexTTS-2.5-mlx").unwrap(),
            Family::IndexTts
        );

        let flux_dir = base.join("flux");
        std::fs::create_dir_all(&flux_dir).unwrap();
        std::fs::write(flux_dir.join("flux1-schnell.safetensors"), "x").unwrap();
        assert_eq!(
            detect_model_family(&flux_dir, "black-forest-labs/FLUX.1-schnell").unwrap(),
            Family::FluxSchnell
        );

        let music_dir = base.join("music");
        std::fs::create_dir_all(music_dir.join("dit")).unwrap();
        std::fs::create_dir_all(music_dir.join("lm")).unwrap();
        assert_eq!(
            detect_model_family(&music_dir, "ACE-Music/ACE-Music-V1-Flash").unwrap(),
            Family::AceMusic
        );

        let vox_dir = base.join("vox");
        std::fs::create_dir_all(&vox_dir).unwrap();
        assert_eq!(
            detect_model_family(&vox_dir, "mlx-community/VoxCPM2-8bit").unwrap(),
            Family::VoxCpm
        );

        let svg_dir = base.join("svg");
        std::fs::create_dir_all(&svg_dir).unwrap();
        assert_eq!(
            detect_model_family(&svg_dir, "baidu/Unlimited-SVG").unwrap(),
            Family::UnlimitedSvg
        );

        let fish_dir = base.join("fish");
        std::fs::create_dir_all(&fish_dir).unwrap();
        assert_eq!(
            detect_model_family(&fish_dir, "fishaudio/realtime1-mini-atd").unwrap(),
            Family::FishAtd
        );
    }
}
