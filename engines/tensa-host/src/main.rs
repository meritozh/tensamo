//! Tensamo's multi-model tensa engine host.
//!
//! Links upstream Tensa as a Rust library with no external
//! `tensa` CLI involved, and serves ALL locally installed Tensa-compatible checkpoints through
//! one resident process backed by a single shared [`tensa_runtime::ModelManager`]:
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

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    io::Write,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Request, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::{Args, Parser, Subcommand};
use serde::Deserialize;
use serde_json::{Value, json};
use tensa_core::Backend;
use tensa_runtime::{ArtifactStore, BackendMemoryDriver, JobManager, ModelManager, RuntimeConfig};
use tensa_server::{ShutdownSignal, TensaServerState};
use tower::ServiceExt;

const GIB: u64 = 1024 * 1024 * 1024;
const DEFAULT_MAX_BODY_BYTES: usize = 128 * 1024 * 1024;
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

#[derive(Clone)]
struct ChatRouteEntry {
    canonical_id: String,
    canonical_lower: String,
    short_lower: Option<String>,
    router: Router,
}

#[derive(Clone)]
struct ChatDispatcher {
    entries: Arc<Vec<ChatRouteEntry>>,
    default_index: Option<usize>,
    max_body_bytes: usize,
}

impl ChatDispatcher {
    fn resolve(&self, requested: Option<&str>) -> Option<&ChatRouteEntry> {
        let raw = requested.map(str::trim).filter(|s| !s.is_empty());
        let Some(raw) = raw else {
            return self.default_index.and_then(|idx| self.entries.get(idx));
        };
        let stripped = strip_tensamo_prefix(raw);
        let lower = stripped.to_ascii_lowercase();

        // 1. Exact canonical match
        if let Some(found) = self.entries.iter().find(|e| e.canonical_id == stripped) {
            return Some(found);
        }
        // 2. Case-insensitive canonical match
        if let Some(found) = self.entries.iter().find(|e| e.canonical_lower == lower) {
            return Some(found);
        }
        // 3. Short repo suffix match (e.g. "gemma-4-E4B-it-UD-MLX-4bit")
        if let Some(found) = self
            .entries
            .iter()
            .find(|e| e.short_lower.as_deref() == Some(lower.as_str()))
        {
            return Some(found);
        }
        // 4. Qwen4 legacy alias fallback if only one qwen4 model matches
        if lower.contains("qwen4") {
            let mut qwen_matches = self
                .entries
                .iter()
                .filter(|e| e.canonical_lower.contains("qwen4"));
            if let Some(first) = qwen_matches.next()
                && qwen_matches.next().is_none()
            {
                return Some(first);
            }
        }
        None
    }

    fn available_ids(&self) -> Vec<&str> {
        self.entries
            .iter()
            .map(|e| e.canonical_id.as_str())
            .collect()
    }
}

#[derive(Clone)]
struct CombinedMetricsState {
    qwen4: Arc<Vec<Arc<tensa_server::qwen4::metrics::ServerMetrics>>>,
    gemma4: Arc<Vec<Arc<tensa_server::gemma4::Gemma4Metrics>>>,
}

fn strip_tensamo_prefix(raw: &str) -> &str {
    if raw.len() > 8 && raw[..8].eq_ignore_ascii_case("tensamo/") {
        &raw[8..]
    } else {
        raw
    }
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

fn hardware() -> Result<()> {
    let backend = tensa::DefaultBackend::open().context("no usable GPU")?;
    let caps = backend.caps();
    let tier = caps.metal_tier.map(|t| t.as_str());
    let out = json!({
        "device": backend.device_name(),
        "metalTier": tier,
        "matrixUnits": caps.has_matrix_units,
        "nativeBf16": caps.has_native_bf16,
        "wideGpu": caps.is_wide_gpu,
        "computeUnits": caps.compute_units,
        "recommendedMaxWorkingSetBytes": backend.recommended_max_working_set_bytes(),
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
    let shutdown_slot: Arc<Mutex<Option<ShutdownSignal>>> = Arc::new(Mutex::new(None));
    let early_cancel = Arc::new(tokio::sync::Notify::new());
    let early_cancelled = Arc::new(AtomicBool::new(false));
    if let Some(pid) = args.parent_pid {
        watch_parent(
            pid,
            Arc::clone(&shutdown_slot),
            Arc::clone(&early_cancel),
            Arc::clone(&early_cancelled),
        );
    }
    let sig_cancel = Arc::clone(&early_cancel);
    let sig_flag = Arc::clone(&early_cancelled);
    let early_signal_task = tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let mut sigterm = signal(SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        let _ = s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {}
            }
        }
        #[cfg(not(unix))]
        let _ = tokio::signal::ctrl_c().await;
        sig_flag.store(true, Ordering::SeqCst);
        sig_cancel.notify_waiters();
    });

    let mut entries: Vec<ResolvedModelEntry> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();

    // 1. Load all locally installed checkpoints from `--models-manifest` (if provided).
    if let Some(manifest_path) = args.models_manifest.as_deref() {
        let manifest = load_manifest_entries(manifest_path)?;
        for item in manifest {
            let id = item.id.trim().to_owned();
            if id.is_empty() || !seen_ids.insert(id.clone()) {
                continue;
            }
            if !item.dir.is_dir() {
                tracing::warn!(model_id = %id, dir = %item.dir.display(), "skipping missing local model directory");
                continue;
            }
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
            () = async {
                if early_cancelled.load(Ordering::SeqCst) {
                    return;
                }
                early_cancel.notified().await;
            } => {
                early_signal_task.abort();
                tracing::info!("cancelled during model resolve/download; exiting");
                emit("stopped", json!({}));
                return Ok(());
            }
        };
        seen_ids.insert(req_id.clone());
        entries.push(ResolvedModelEntry {
            id: req_id.clone(),
            model_dir: resolved.model_dir,
            tokenizer_path: resolved.tokenizer_path,
            chat_template_path: resolved.chat_template_path,
            no_vision: args.no_vision,
        });
    }

    let backend = Arc::new(tensa::DefaultBackend::open().context("no usable GPU")?);
    let driver = Arc::new(BackendMemoryDriver::new(Arc::clone(&backend)));
    // A keep-alive of 0 means "never unload": tensa's own default unloads after 300 s idle.
    let keep_alive = if args.keep_alive_s == 0 {
        Duration::MAX
    } else {
        Duration::from_secs(args.keep_alive_s)
    };
    let models = ModelManager::new(
        driver,
        RuntimeConfig {
            memory_budget_bytes: args.memory_budget_gib.map(|g| g.saturating_mul(GIB)),
            default_keep_alive: keep_alive,
            ..RuntimeConfig::default()
        },
    );
    std::fs::create_dir_all(&args.data_dir)
        .with_context(|| format!("cannot create {}", args.data_dir.display()))?;
    let artifacts = ArtifactStore::open(&args.data_dir)
        .with_context(|| format!("cannot open the artifact store in {}", args.data_dir.display()))?;
    let mut state = TensaServerState::new(models.clone(), JobManager::new(), artifacts, VERSION);

    let listener = tokio::net::TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("cannot bind {}", args.bind))?;
    let addr = listener.local_addr()?;

    let mut chat_entries: Vec<ChatRouteEntry> = Vec::new();
    let mut qwen4_metrics: Vec<Arc<tensa_server::qwen4::metrics::ServerMetrics>> = Vec::new();
    let mut gemma4_metrics: Vec<Arc<tensa_server::gemma4::Gemma4Metrics>> = Vec::new();
    let mut capabilities_set: BTreeSet<String> = BTreeSet::new();
    let mut registered_ids: Vec<String> = Vec::new();
    let mut plugin_reg = tensa_server::PluginRegistry::new();
    let mut decider_registered = false;
    let mut fish_atd_dir: Option<PathBuf> = None;
    let mut fish_thinker_dir: Option<PathBuf> = None;
    let mut max_body_bytes = DEFAULT_MAX_BODY_BYTES;
    let mut primary_preload_id: Option<String> = None;

    for entry in &entries {
        let is_primary = primary_model_id.as_deref() == Some(entry.id.as_str());
        let family = match detect_model_family(&entry.model_dir, &entry.id) {
            Ok(f) => f,
            Err(err) => {
                if is_primary && entries.len() == 1 {
                    return Err(err);
                }
                tracing::warn!(model_id = %entry.id, error = %err, "skipping unsupported local checkpoint");
                continue;
            }
        };

        match family.as_str() {
            "gemma4" => {
                let app_state = register_gemma4(
                    Arc::clone(&backend),
                    &state,
                    &entry.id,
                    &entry.model_dir,
                    entry.no_vision,
                );
                max_body_bytes = max_body_bytes.max(app_state.max_body_bytes);
                gemma4_metrics.push(Arc::clone(&app_state.metrics));
                chat_entries.push(build_chat_route_entry(
                    &entry.id,
                    tensa_server::chat_dispatch::build_unified_chat_v1_router(
                        state.clone().with_gemma_chat(app_state),
                    ),
                ));
                capabilities_set.insert("chat".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "qwen4" => {
                let Some(tok) = entry.tokenizer_path.as_deref() else {
                    if is_primary && entries.len() == 1 {
                        anyhow::bail!(
                            "Qwen4 model missing tokenizer.json in {}",
                            entry.model_dir.display()
                        );
                    }
                    tracing::warn!(
                        model_id = %entry.id,
                        dir = %entry.model_dir.display(),
                        "skipping Qwen4 checkpoint without tokenizer.json"
                    );
                    continue;
                };
                let config = match qwen4_config(
                    &args,
                    &entry.id,
                    &entry.model_dir,
                    tok,
                    entry.chat_template_path.clone(),
                    addr,
                ) {
                    Ok(c) => c,
                    Err(err) => {
                        if is_primary && entries.len() == 1 {
                            return Err(err);
                        }
                        tracing::warn!(model_id = %entry.id, error = %err, "skipping invalid Qwen4 config");
                        continue;
                    }
                };
                match register_qwen4(
                    Arc::clone(&backend),
                    &models,
                    config,
                    &args,
                    &entry.id,
                    &entry.model_dir,
                    tok,
                ) {
                    Ok(app_state) => {
                        max_body_bytes =
                            max_body_bytes.max(app_state.config.load().max_body_bytes);
                        qwen4_metrics.push(Arc::clone(&app_state.metrics));
                        chat_entries.push(build_chat_route_entry(
                            &entry.id,
                            tensa_server::qwen4::build_chat_v1_router(app_state),
                        ));
                        capabilities_set.insert("chat".to_owned());
                        registered_ids.push(entry.id.clone());
                        if is_primary {
                            primary_preload_id = Some(entry.id.clone());
                        }
                    }
                    Err(err) => {
                        if is_primary && entries.len() == 1 {
                            return Err(err);
                        }
                        tracing::warn!(model_id = %entry.id, error = %err, "skipping Qwen4 registration failure");
                    }
                }
            }
            "cohere-asr" => {
                register_cohere_asr(Arc::clone(&backend), &models, &entry.id, &entry.model_dir);
                capabilities_set.insert("asr".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "voxcpm" => {
                register_voxcpm(Arc::clone(&backend), &models, &entry.id, &entry.model_dir);
                capabilities_set.insert("tts".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "index-tts" => {
                register_indextts(Arc::clone(&backend), &models, &entry.id, &entry.model_dir);
                capabilities_set.insert("tts".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "ace-music" => {
                register_ace_music(Arc::clone(&backend), &models, &entry.id, &entry.model_dir);
                capabilities_set.insert("music".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "ltx" => {
                register_ltx(Arc::clone(&backend), &models, &entry.id, &entry.model_dir);
                capabilities_set.insert("video".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "wan" => {
                register_wan(
                    Arc::clone(&backend),
                    &models,
                    &entry.id,
                    &entry.model_dir,
                    entry.tokenizer_path.clone(),
                );
                capabilities_set.insert("video".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "flux-schnell" => {
                register_flux(Arc::clone(&backend), &models, &entry.id, &entry.model_dir);
                capabilities_set.insert("image".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "unlimited-svg" => {
                register_unlimited_svg(Arc::clone(&backend), &models, &entry.id, &entry.model_dir);
                capabilities_set.insert("svg".to_owned());
                registered_ids.push(entry.id.clone());
                if is_primary {
                    primary_preload_id = Some(entry.id.clone());
                }
            }
            "strands-decider" => {
                if !decider_registered {
                    plugin_reg.push(Box::new(tensa_server::decide::StrandsDeciderPlugin::new(
                        Arc::clone(&backend),
                        Some(entry.model_dir.clone()),
                        entry.id.clone(),
                    )));
                    decider_registered = true;
                    capabilities_set.insert("decide".to_owned());
                } else {
                    tracing::warn!(model_id = %entry.id, "multiple strands-decider checkpoints found; keeping first route");
                }
            }
            "fish-realtime" => {
                let lower_id = entry.id.to_ascii_lowercase();
                if lower_id.contains("atd") {
                    if fish_atd_dir.is_none() {
                        fish_atd_dir = Some(entry.model_dir.clone());
                    }
                } else if fish_thinker_dir.is_none() {
                    fish_thinker_dir = Some(entry.model_dir.clone());
                }
                capabilities_set.insert("realtime".to_owned());
            }
            other => {
                tracing::warn!(model_id = %entry.id, family = %other, "skipping unrecognized family");
            }
        }
    }

    if fish_atd_dir.is_some() || fish_thinker_dir.is_some() {
        plugin_reg.push(Box::new(tensa_server::realtime::FishRealtimePlugin::new(
            Arc::clone(&backend),
            fish_atd_dir,
            fish_thinker_dir,
            "voxcpm2".to_owned(),
        )));
    }

    let mut ctx = tensa_server::PluginContext {
        models: &models,
        server_state: &mut state,
        data_dir: &args.data_dir,
        default_keep_alive_s: args.keep_alive_s,
    };
    let applied = plugin_reg.register_all(&mut ctx).map_err(anyhow::Error::msg)?;
    for id in applied.registered_models {
        if !registered_ids.contains(&id) {
            registered_ids.push(id.clone());
        }
        if primary_preload_id.is_none() {
            primary_preload_id = Some(id);
        }
    }
    for cap in applied.advertised_capabilities {
        capabilities_set.insert(cap);
    }
    let mut extensions = applied.extensions;
    if let Some(ext_max) = extensions.max_body_bytes {
        max_body_bytes = max_body_bytes.max(ext_max);
    }
    extensions.max_body_bytes = Some(max_body_bytes);

    // Mount unified multi-model chat dispatcher if at least one chat model is registered.
    if !chat_entries.is_empty() {
        let default_index = primary_model_id
            .as_deref()
            .and_then(|pid| chat_entries.iter().position(|e| e.canonical_id == pid))
            .or(Some(0));
        let dispatcher = ChatDispatcher {
            entries: Arc::new(chat_entries),
            default_index,
            max_body_bytes,
        };
        extensions
            .v1_routers
            .push(build_multi_chat_v1_router(dispatcher));
    }

    // Mount aggregated Prometheus `/metrics` across all registered chat instances.
    let metrics_state = CombinedMetricsState {
        qwen4: Arc::new(qwen4_metrics),
        gemma4: Arc::new(gemma4_metrics),
    };
    extensions.root_routers.push(
        Router::new()
            .route("/metrics", get(combined_metrics_handler))
            .with_state(metrics_state),
    );

    let shutdown = state.shutdown_signal();
    if let Ok(mut slot) = shutdown_slot.lock() {
        *slot = Some(shutdown.clone());
    }
    early_signal_task.abort();
    if early_cancelled.load(Ordering::SeqCst)
        || args
            .parent_pid
            .is_some_and(|p| std::os::unix::process::parent_id() != p)
    {
        tracing::info!("cancelled before server startup; exiting");
        emit("stopped", json!({}));
        return Ok(());
    }

    let watchdog = models.spawn_watchdog();
    let api_key = std::env::var("TENSAMO_API_KEY")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    let mut router = tensa_server::build_unified_router_with_extensions(state, extensions, None);
    if let Some(expected_key) = api_key {
        let expected = Arc::new(expected_key);
        router = router.layer(middleware::from_fn_with_state(expected, auth_middleware));
    }

    let capabilities: Vec<String> = capabilities_set.into_iter().collect();
    let advertised_primary = primary_model_id
        .clone()
        .or_else(|| registered_ids.first().cloned())
        .unwrap_or_default();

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

    let preload_target = primary_preload_id.or_else(|| registered_ids.first().cloned());
    if args.preload
        && let Some(target_id) = preload_target
    {
        emit("loading", json!({ "model": target_id }));
        let started = Instant::now();
        let opts = tensa_runtime::AcquireOptions {
            keep_alive: Some(keep_alive),
            pin: args.keep_alive_s == 0,
        };
        let preload_outcome = tokio::select! {
            res = models.preload(&target_id, opts) => Some(res),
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

    let served = server.await.context("server task")?;
    let _ = tokio::time::timeout(Duration::from_secs(2), watchdog.stop()).await;
    let _ = tokio::time::timeout(Duration::from_secs(3), models.unload_all_idle()).await;
    emit("stopped", json!({}));
    served.context("server")
}

fn build_chat_route_entry(model_id: &str, router: Router) -> ChatRouteEntry {
    let canonical_id = model_id.trim().to_owned();
    let canonical_lower = canonical_id.to_ascii_lowercase();
    let short_lower = canonical_id
        .rsplit_once('/')
        .map(|(_, repo)| repo.to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    ChatRouteEntry {
        canonical_id,
        canonical_lower,
        short_lower,
        router,
    }
}

fn build_multi_chat_v1_router(dispatcher: ChatDispatcher) -> Router {
    let max_body = dispatcher.max_body_bytes;
    Router::new()
        .route("/chat/completions", post(dispatch_chat_request))
        .route("/completions", post(dispatch_chat_request))
        .route("/responses", post(dispatch_chat_request))
        .route("/messages", post(dispatch_chat_request))
        .route("/messages/count_tokens", post(dispatch_chat_request))
        .layer(DefaultBodyLimit::max(max_body))
        .with_state(dispatcher)
}

async fn dispatch_chat_request(
    State(dispatcher): State<ChatDispatcher>,
    request: Request,
) -> Response {
    #[derive(Deserialize)]
    struct ModelPeek {
        model: Option<String>,
    }

    let (mut parts, body) = request.into_parts();
    let bytes = match axum::body::to_bytes(body, dispatcher.max_body_bytes).await {
        Ok(b) => b,
        Err(_) => {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({
                    "error": {
                        "message": "Request body exceeds maximum allowed size",
                        "type": "invalid_request_error",
                        "code": "payload_too_large"
                    }
                })),
            )
                .into_response();
        }
    };

    let requested_model = serde_json::from_slice::<ModelPeek>(&bytes)
        .ok()
        .and_then(|p| p.model);

    let Some(target) = dispatcher.resolve(requested_model.as_deref()) else {
        let req_label = requested_model.unwrap_or_else(|| "<none>".to_owned());
        let available = dispatcher.available_ids().join(", ");
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!("Model `{req_label}` is not registered. Available chat models: {available}"),
                    "type": "invalid_request_error",
                    "code": "model_not_found"
                }
            })),
        )
            .into_response();
    };

    // Upstream validates the registered ID again after Tensamo resolves aliases.
    let body = if requested_model
        .as_ref()
        .is_some_and(|id| id != &target.canonical_id)
    {
        let Ok(mut payload @ Value::Object(_)) = serde_json::from_slice(&bytes) else {
            return StatusCode::BAD_REQUEST.into_response();
        };
        payload["model"] = Value::String(target.canonical_id.clone());
        parts.headers.remove(header::CONTENT_LENGTH);
        Body::from(payload.to_string())
    } else {
        Body::from(bytes)
    };
    let forwarded = Request::from_parts(parts, body);
    match target.router.clone().oneshot(forwarded).await {
        Ok(resp) => resp,
        Err(infallible) => match infallible {},
    }
}

async fn auth_middleware(
    State(expected): State<Arc<String>>,
    request: Request,
    next: Next,
) -> Response {
    if request.uri().path() == "/health" {
        return next.run(request).await;
    }
    let headers = request.headers();
    let bearer_ok = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| raw.strip_prefix("Bearer ").or_else(|| raw.strip_prefix("bearer ")))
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

async fn combined_metrics_handler(State(state): State<CombinedMetricsState>) -> impl IntoResponse {
    let mut chunks = Vec::new();
    for m in state.qwen4.iter() {
        chunks.push(m.render_prometheus());
    }
    for m in state.gemma4.iter() {
        chunks.push(m.render_prometheus());
    }
    let body = aggregate_prometheus_chunks(&chunks);
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
}

/// Merges multiple per-model Prometheus text snapshots cleanly so flat metric readers see
/// accurate totals for counters/in-flight/bytes and live peak values for rate/latency gauges.
fn aggregate_prometheus_chunks(chunks: &[String]) -> String {
    if chunks.is_empty() {
        return String::new();
    }
    if chunks.len() == 1 {
        return chunks[0].clone();
    }
    let mut values: BTreeMap<String, f64> = BTreeMap::new();
    for chunk in chunks {
        for raw in chunk.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(name) = parts.next() else {
                continue;
            };
            let Some(val_str) = parts.next() else {
                continue;
            };
            let Ok(val) = val_str.parse::<f64>() else {
                continue;
            };
            if !val.is_finite() {
                continue;
            }
            let is_sum_metric = name.ends_with("_total")
                || name.ends_with("_in_flight_requests")
                || name.ends_with("_active_gpu_bytes")
                || name.ends_with("_count")
                || name.ends_with("_sum");
            values
                .entry(name.to_owned())
                .and_modify(|cur| {
                    if is_sum_metric {
                        *cur += val;
                    } else if val > *cur {
                        *cur = val;
                    }
                })
                .or_insert(val);
        }
    }
    let mut out = String::new();
    for (name, val) in values {
        use std::fmt::Write as _;
        let _ = writeln!(&mut out, "{name} {val}");
    }
    out
}

fn qwen4_config(
    args: &ServeArgs,
    model_id: &str,
    model_dir: &Path,
    tokenizer: &Path,
    template: Option<PathBuf>,
    addr: SocketAddr,
) -> Result<qwen4_rs_core::ServerConfig> {
    let mut cfg = qwen4_rs_core::ServerConfig::default();
    cfg.model_dir = model_dir.to_path_buf();
    cfg.tokenizer_path = Some(tokenizer.to_path_buf());
    cfg.chat_template_path = template.or(cfg.chat_template_path);
    cfg.listen_addr = addr;
    if let Some(mtp) = args.mtp {
        cfg.mtp_enabled = mtp.get();
    }
    if let Some(depth) = args.mtp_depth {
        cfg.mtp_draft_depth = depth;
    }
    if let Some(profile) = &args.profile {
        let parsed = profile
            .parse()
            .map_err(|e| anyhow::anyhow!("--profile {profile}: {e}"))?;
        cfg.apply_profile(parsed);
    }
    if let Some(bits) = &args.dense_bits {
        cfg.dense_bits = bits
            .parse()
            .map_err(|e| anyhow::anyhow!("--dense-bits {bits}: {e}"))?;
    }
    if let Some(resident) = args.ple_resident {
        cfg.ple_resident = resident.get();
    }
    register_model_aliases(&mut cfg, model_id);
    if let Some(n) = args.max_concurrency {
        cfg.max_concurrency = n.max(1);
    }
    if let Some(n) = args.max_context {
        cfg.max_context_tokens = n;
    }
    // Outer auth_middleware enforces TENSAMO_API_KEY uniformly across all routes.
    cfg.api_key = None;
    Ok(cfg)
}

/// Registers the served Hub repo ID (and common variants) in `cfg.aliases` so callers using
/// the raw model ID or `tensamo/<model_id>` slug resolve cleanly instead of hitting HTTP 404.
fn register_model_aliases(cfg: &mut qwen4_rs_core::ServerConfig, model_id: &str) {
    let Some(base_alias) = cfg
        .aliases
        .get("qwen4-35b-a3b")
        .or_else(|| cfg.aliases.values().next())
        .cloned()
    else {
        return;
    };
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return;
    }
    let mut keys = vec![
        trimmed.to_owned(),
        trimmed.to_ascii_lowercase(),
        format!("tensamo/{trimmed}"),
        format!("tensamo/{}", trimmed.to_ascii_lowercase()),
    ];
    if let Some((_, repo)) = trimmed.rsplit_once('/')
        && !repo.is_empty()
    {
        keys.push(repo.to_owned());
        keys.push(repo.to_ascii_lowercase());
    }
    for key in keys {
        cfg.aliases.entry(key).or_insert_with(|| base_alias.clone());
    }
}

/// Detects the model family from local checkpoint files, `config.json`, and model ID.
fn detect_model_family(model_dir: &Path, model_id: &str) -> Result<String> {
    let lower_id = model_id.to_ascii_lowercase();
    let lower_dir = model_dir.to_string_lossy().to_ascii_lowercase();

    // Directory layout checks for checkpoints without standard top-level model_type.
    if model_dir.join("decision_config.json").is_file() || lower_id.contains("strands-decider") {
        return Ok("strands-decider".to_owned());
    }
    if model_dir.join("cfm_estimator.safetensors").is_file()
        || model_dir.join("gpt_int8.safetensors").is_file()
        || lower_id.contains("indextts")
    {
        return Ok("index-tts".to_owned());
    }
    if model_dir.join("flux1-schnell.safetensors").is_file()
        || lower_id.contains("flux.1-schnell")
        || lower_id.contains("flux-schnell")
    {
        return Ok("flux-schnell".to_owned());
    }
    if model_dir.join("diffusion_models").is_dir()
        || lower_id.contains("ltx-2")
        || lower_dir.contains("ltx-2")
    {
        return Ok("ltx".to_owned());
    }
    if model_dir.join("split_files").is_dir()
        || lower_id.contains("wan_2.2")
        || lower_id.contains("wan-2.2")
        || lower_id.contains("wan2.2")
    {
        return Ok("wan".to_owned());
    }
    if (model_dir.join("dit").is_dir() && model_dir.join("lm").is_dir())
        || lower_id.contains("ace-music")
    {
        return Ok("ace-music".to_owned());
    }
    if lower_id.contains("voxcpm") {
        return Ok("voxcpm".to_owned());
    }
    if lower_id.contains("unlimited-svg") {
        return Ok("unlimited-svg".to_owned());
    }
    if lower_id.contains("realtime1-mini") || lower_id.contains("fish-realtime") {
        return Ok("fish-realtime".to_owned());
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
            return Ok("cohere-asr".to_owned());
        }
        if model_type.contains("voxcpm") || archs.iter().any(|a| a.contains("voxcpm")) {
            return Ok("voxcpm".to_owned());
        }
        if model_type.contains("unlimited_svg") || archs.iter().any(|a| a.contains("unlimitedsvg")) {
            return Ok("unlimited-svg".to_owned());
        }
        if model_type.contains("gemma4") {
            return Ok("gemma4".to_owned());
        }
        if model_type.contains("qwen4") {
            return Ok("qwen4".to_owned());
        }
        anyhow::bail!(
            "unsupported model architecture `{model_type}` in {}",
            model_dir.display()
        );
    }

    if lower_id.contains("cohere-transcribe") {
        return Ok("cohere-asr".to_owned());
    }
    if lower_id.contains("gemma-4") || lower_id.contains("gemma4") {
        return Ok("gemma4".to_owned());
    }
    if lower_id.contains("qwen4") {
        return Ok("qwen4".to_owned());
    }
    anyhow::bail!(
        "cannot detect Tensa model family for `{model_id}` in {}",
        model_dir.display()
    )
}

/// Registers a VoxCPM2 TTS checkpoint with tensa's runtime manager.
fn register_voxcpm(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    model_id: &str,
    model_dir: &Path,
) {
    let lower = model_id.to_ascii_lowercase();
    let estimated_bytes = if lower.contains("4bit") {
        900 * 1024 * 1024
    } else if lower.contains("bf16") {
        2_400 * 1024 * 1024
    } else {
        1_400 * 1024 * 1024
    };
    let loader = Arc::new(tensa_server::tts::VoxCpmLoader::new(
        backend,
        model_dir.display().to_string(),
        None,
    ));
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "voxcpm".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Tts],
            estimated_bytes,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
}

/// Registers an IndexTTS-2.5 expressive TTS checkpoint with tensa's runtime manager.
fn register_indextts(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    model_id: &str,
    model_dir: &Path,
) {
    let loader = Arc::new(tensa_server::indextts::IndexTtsLoader::new(
        backend,
        model_dir.to_path_buf(),
        None,
    ));
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "index-tts".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Tts],
            estimated_bytes: 2_200 * 1024 * 1024,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
}

/// Registers an ACE-Music-V1-Flash checkpoint with tensa's runtime manager.
fn register_ace_music(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    model_id: &str,
    model_dir: &Path,
) {
    let loader = Arc::new(tensa_server::music::AceMusicLoader::new(
        backend,
        model_dir.to_path_buf(),
        ace_music_rs_core::WeightPrecision::Int4,
        ace_music_rs_core::LoopDepth::Two,
    ));
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "ace-music".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Music],
            estimated_bytes: 7_200 * 1024 * 1024,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
}

/// Registers an LTX-2.5 joint audio-video checkpoint with tensa's runtime manager.
fn register_ltx(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    model_id: &str,
    model_dir: &Path,
) {
    let loader = Arc::new(tensa_server::video::LtxLoader::new(
        backend,
        model_dir.to_path_buf(),
        ltx_pipeline::ResidencyPolicy::Auto,
    ));
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "ltx".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Video],
            estimated_bytes: 22 * GIB,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
}

/// Registers a Wan 2.2 video checkpoint with tensa's runtime manager.
fn register_wan(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    model_id: &str,
    model_dir: &Path,
    tokenizer_path: Option<PathBuf>,
) {
    let lower = model_id.to_ascii_lowercase();
    let (variant, estimated_bytes) = if lower.contains("fp8") || lower.contains("14b") {
        (Some(wan_core::WanVariant::I2vA14b), 22 * GIB)
    } else if lower.contains("5b") || lower.contains("ti2v") {
        (Some(wan_core::WanVariant::Ti2v5b), 12 * GIB)
    } else {
        (None, 16 * GIB)
    };
    let loader = Arc::new(tensa_server::video::WanLoader::new(
        backend,
        model_dir.to_path_buf(),
        variant,
        tokenizer_path,
    ));
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "wan".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Video],
            estimated_bytes,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
}

/// Registers a FLUX.1-schnell text-to-image checkpoint with tensa's runtime manager.
fn register_flux(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    model_id: &str,
    model_dir: &Path,
) {
    let loader = Arc::new(tensa_server::image::FluxLoader::new(
        backend,
        model_dir.to_path_buf(),
    ));
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "flux-schnell".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Image],
            estimated_bytes: 24 * GIB,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
}

/// Registers an Unlimited-SVG image-to-SVG checkpoint with tensa's runtime manager.
fn register_unlimited_svg(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    model_id: &str,
    model_dir: &Path,
) {
    let loader = Arc::new(tensa_server::svg::UnlimitedSvgLoader::new(
        backend,
        model_dir.to_path_buf(),
        unlimited_svg_core::Precision::Q8,
        18_432,
    ));
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "unlimited-svg".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Svg],
            estimated_bytes: 4_000 * 1024 * 1024,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
}

/// Registers a Cohere Transcribe 2 ASR checkpoint with tensa's shared runtime lifecycle manager.
fn register_cohere_asr(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    model_id: &str,
    model_dir: &Path,
) {
    let lower_id = model_id.to_ascii_lowercase();
    let lower_dir = model_dir.to_string_lossy().to_ascii_lowercase();
    let estimated_bytes = if lower_id.contains("nano") || lower_dir.contains("nano") {
        1_200 * 1024 * 1024
    } else {
        4_200 * 1024 * 1024
    };
    let loader = Arc::new(tensa_server::asr::CohereAsrLoader::new(
        backend,
        cohere_transcribe::Precision::Bf16,
    ));
    tracing::info!(
        model_id = %model_id,
        dir = %model_dir.display(),
        estimated_mib = estimated_bytes / (1024 * 1024),
        "registered Cohere Transcribe 2 ASR model"
    );
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "cohere-asr".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Asr],
            estimated_bytes,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
}

/// Registers a Gemma4 MLX chat model with tensa's shared runtime lifecycle manager.
fn register_gemma4(
    backend: Arc<tensa::DefaultBackend>,
    state: &TensaServerState,
    model_id: &str,
    model_dir: &Path,
    no_vision: bool,
) -> tensa_server::gemma4::Gemma4AppState {
    use tensa_server::gemma4::{Gemma4AppState, Gemma4Metrics, Gemma4ModelLoader};

    let metrics = Arc::new(Gemma4Metrics::new());
    let loader = Gemma4ModelLoader::new(
        backend,
        model_dir.to_owned(),
        gemma4_rs::LoadOptions::default().quant_mode,
        !no_vision,
        Arc::clone(&metrics),
    );
    // Follow HF snapshot symlinks to estimate weight size before the first load.
    let estimated_bytes = std::fs::read_dir(model_dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .filter_map(|path| path.metadata().ok())
        .map(|metadata| metadata.len())
        .sum::<u64>()
        .max(2 * GIB);
    state.models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "gemma4".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Chat],
            estimated_bytes,
            source_path: Some(model_dir.to_owned()),
            default_keep_alive_s: None,
        },
        Arc::new(loader),
    );
    Gemma4AppState::on_demand(
        state.models.clone(),
        model_id,
        metrics,
        DEFAULT_MAX_BODY_BYTES,
        state.shutdown_signal(),
    )
}

/// Registers a Qwen4 chat model with tensa's shared runtime lifecycle manager.
fn register_qwen4(
    backend: Arc<tensa::DefaultBackend>,
    models: &ModelManager,
    cfg: qwen4_rs_core::ServerConfig,
    args: &ServeArgs,
    model_id: &str,
    model_dir: &Path,
    tokenizer_path: &Path,
) -> Result<tensa_server::qwen4::AppState> {
    let tokenizer =
        qwen4_rs_tokenizer::Qwen4Tokenizer::from_files(tokenizer_path, cfg.chat_template_path.as_deref())
            .map_err(|e| anyhow::anyhow!("cannot load {}: {e}", tokenizer_path.display()))?;
    let guidance = qwen4_rs_tokenizer::GuidanceFactory::from_tokenizer_file(tokenizer_path, None)
        .map_err(|e| tracing::warn!(error = %e, "structured output unavailable"))
        .ok();
    let message_end = tokenizer
        .encode("<|im_end|>\n")
        .unwrap_or_else(|_| vec![248_046]);
    let metrics = Arc::new(tensa_server::qwen4::metrics::ServerMetrics::new());
    let working_set_gib = backend.recommended_max_working_set_bytes() as f64 / GIB as f64;
    tracing::info!(
        model_id = %model_id,
        profile = ?cfg.profile,
        dense_bits = %cfg.dense_bits,
        ple_bits = %cfg.ple_bits,
        ple_resident = cfg.ple_resident,
        vocab_filter = %cfg.vocab_filter,
        lm_head_bits = %cfg.lm_head_bits,
        mtp_enabled = cfg.mtp_enabled,
        mtp_draft_depth = cfg.mtp_draft_depth,
        working_set_gib = format_args!("{working_set_gib:.1}"),
        "registered Qwen4 model"
    );
    let loader = Arc::new(tensa_server::qwen4::actor::Qwen4EngineLoader::new(
        backend,
        cfg.clone(),
        Arc::clone(&metrics),
        message_end,
    ));
    models.register_model(
        tensa_runtime::ModelDescriptor {
            id: model_id.to_owned(),
            family: "qwen4".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Chat],
            estimated_bytes: 20 * GIB,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
    let store =
        tensa_server::qwen4::store::ConversationStore::open(&args.data_dir.join("conversations.sqlite3"))
            .map_err(|e| tracing::warn!(error = %e, "conversation store unavailable"))
            .ok();
    let rate_limiter = tensa_server::qwen4::middleware::build_rate_limiter(&cfg);
    let max_concurrency = cfg.max_concurrency.max(1);
    Ok(tensa_server::qwen4::AppState {
        config: Arc::new(arc_swap::ArcSwap::from_pointee(cfg)),
        backend: tensa_server::qwen4::ChatBackend::OnDemand {
            manager: models.clone(),
            model_id: model_id.to_owned(),
        },
        tokenizer,
        guidance,
        metrics,
        concurrency: Arc::new(tokio::sync::Semaphore::new(max_concurrency)),
        rate_limiter: Arc::new(arc_swap::ArcSwap::from_pointee(rate_limiter)),
        store,
    })
}

/// Stops the server once Tensamo, our parent, has gone (the child is then reparented).
fn watch_parent(
    pid: u32,
    shutdown_slot: Arc<Mutex<Option<ShutdownSignal>>>,
    early_cancel: Arc<tokio::sync::Notify>,
    early_cancelled: Arc<AtomicBool>,
) {
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            if std::os::unix::process::parent_id() != pid {
                tracing::info!("Tensamo exited; stopping");
                early_cancelled.store(true, Ordering::SeqCst);
                early_cancel.notify_waiters();
                let maybe_shutdown = shutdown_slot.lock().ok().and_then(|g| g.clone());
                if let Some(shutdown) = maybe_shutdown {
                    shutdown.trigger();
                    tokio::time::sleep(Duration::from_secs(3)).await;
                }
                std::process::exit(0);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_args(profile: Option<&str>, dense_bits: Option<&str>, ple_resident: Option<OnOff>) -> ServeArgs {
        ServeArgs {
            no_vision: false,
            bind: "127.0.0.1:0".parse().unwrap(),
            models_manifest: None,
            model_dir: None,
            model_id: None,
            hf_endpoint: None,
            offline: true,
            memory_budget_gib: None,
            keep_alive_s: 0,
            preload: false,
            data_dir: PathBuf::from("/tmp/tensamo-test"),
            mtp: None,
            mtp_depth: None,
            profile: profile.map(str::to_owned),
            dense_bits: dense_bits.map(str::to_owned),
            ple_resident,
            max_concurrency: None,
            max_context: None,
            parent_pid: None,
        }
    }

    #[test]
    fn qwen4_config_registers_model_id_aliases() {
        let model_id = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp";
        let args = test_args(Some("fast"), Some("4"), Some(OnOff::Off));
        let addr: SocketAddr = "127.0.0.1:8080".parse().unwrap();
        let cfg = qwen4_config(
            &args,
            model_id,
            Path::new("/tmp/model"),
            Path::new("/tmp/model/tokenizer.json"),
            None,
            addr,
        )
        .expect("qwen4_config");
        assert!(cfg.resolve_alias(model_id).is_some());
        assert!(cfg.resolve_alias(&format!("tensamo/{model_id}")).is_some());
        assert!(cfg.resolve_alias("Qwen4-35B-A3B-oQ4e-mtp").is_some());
        assert!(cfg.resolve_alias("qwen4-35b-a3b").is_some());
        assert!(!cfg.ple_resident);
    }

    #[test]
    fn qwen4_compact_profile_enables_3bit_ple_and_unwired_residency() {
        let model_id = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp";
        let args = test_args(Some("compact"), None, None);
        let addr: SocketAddr = "127.0.0.1:8080".parse().unwrap();
        let cfg = qwen4_config(
            &args,
            model_id,
            Path::new("/tmp/model"),
            Path::new("/tmp/model/tokenizer.json"),
            None,
            addr,
        )
        .expect("qwen4_config");
        assert_eq!(cfg.ple_bits, qwen4_rs_core::PleBits::Bits3);
        assert_eq!(cfg.dense_bits, qwen4_rs_core::DenseBits::Bits4);
        assert_eq!(cfg.vocab_filter, qwen4_rs_core::VocabFilter::ZhEn);
        assert_eq!(cfg.lm_head_bits, qwen4_rs_core::LmHeadBits::Bits4);
        assert!(!cfg.ple_resident);
    }

    #[tokio::test]
    async fn multi_chat_dispatcher_routes_multiple_models_and_enforces_auth() {
        let r1 = Router::new().route(
            "/chat/completions",
            post(|Json(body): Json<Value>| async move {
                Json(json!({ "served_by": "gemma4", "model": body["model"] }))
            }),
        );
        let r2 = Router::new().route(
            "/chat/completions",
            post(|| async { Json(json!({ "served_by": "qwen4" })) }),
        );
        let dispatcher = ChatDispatcher {
            entries: Arc::new(vec![
                build_chat_route_entry("unsloth/gemma-4-E4B-it-UD-MLX-4bit", r1),
                build_chat_route_entry("mlx-community/Qwen4-35B-A3B-oQ4e-mtp", r2),
            ]),
            default_index: Some(0),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        };

        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .nest("/v1", build_multi_chat_v1_router(dispatcher))
            .layer(middleware::from_fn_with_state(
                Arc::new("sk-secret".to_owned()),
                auth_middleware,
            ));

        // 1. /health works without auth
        let res = app
            .clone()
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);

        // 2. /v1/chat/completions rejects missing auth
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model":"unsloth/gemma-4-E4B-it-UD-MLX-4bit"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::UNAUTHORIZED);

        // 3. Routes to gemma4 with tensamo/ prefix
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer sk-secret")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"tensamo/unsloth/gemma-4-E4B-it-UD-MLX-4bit"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body = axum::body::to_bytes(res.into_body(), 1024).await.unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["served_by"], "gemma4");
        assert_eq!(val["model"], "unsloth/gemma-4-E4B-it-UD-MLX-4bit");

        // 4. Routes to qwen4 by exact ID
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer sk-secret")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"model":"mlx-community/Qwen4-35B-A3B-oQ4e-mtp"}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK);
        let body = axum::body::to_bytes(res.into_body(), 1024).await.unwrap();
        let val: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["served_by"], "qwen4");

        // 5. Unknown model returns 404
        let res = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer sk-secret")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"model":"unknown/model"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn aggregate_prometheus_sums_counters_and_takes_peak_gauges() {
        let a = "gemma4_requests_total 3\ngemma4_in_flight_requests 1\ngemma4_live_decode_tok_per_sec 42.5\n";
        let b = "gemma4_requests_total 5\ngemma4_in_flight_requests 0\ngemma4_live_decode_tok_per_sec 0\n";
        let merged = aggregate_prometheus_chunks(&[a.to_owned(), b.to_owned()]);
        assert!(merged.contains("gemma4_requests_total 8"));
        assert!(merged.contains("gemma4_in_flight_requests 1"));
        assert!(merged.contains("gemma4_live_decode_tok_per_sec 42.5"));
    }

    #[test]
    fn detect_model_family_recognizes_cohere_asr_gemma4_and_qwen4() {
        let base = std::env::temp_dir().join(format!("tensamo-family-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let asr_dir = base.join("asr");
        std::fs::create_dir_all(&asr_dir).unwrap();
        std::fs::write(
            asr_dir.join("config.json"),
            r#"{"architectures":["CohereAsrV2ForConditionalGeneration"],"alignment_head_config":{"vocab_size":14965}}"#,
        )
        .unwrap();
        assert_eq!(
            detect_model_family(&asr_dir, "CohereLabs/cohere-transcribe-2.0-nano").unwrap(),
            "cohere-asr"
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
            "gemma4"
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
            "qwen4"
        );

        let decider_dir = base.join("decider");
        std::fs::create_dir_all(&decider_dir).unwrap();
        std::fs::write(decider_dir.join("decision_config.json"), "{}").unwrap();
        assert_eq!(
            detect_model_family(&decider_dir, "StrandsAgents/strands-decider-E2B-gemma4-v2-2611")
                .unwrap(),
            "strands-decider"
        );

        let indextts_dir = base.join("indextts");
        std::fs::create_dir_all(&indextts_dir).unwrap();
        std::fs::write(indextts_dir.join("cfm_estimator.safetensors"), "x").unwrap();
        assert_eq!(
            detect_model_family(&indextts_dir, "yunfengwang/IndexTTS-2.5-mlx").unwrap(),
            "index-tts"
        );

        let flux_dir = base.join("flux");
        std::fs::create_dir_all(&flux_dir).unwrap();
        std::fs::write(flux_dir.join("flux1-schnell.safetensors"), "x").unwrap();
        assert_eq!(
            detect_model_family(&flux_dir, "black-forest-labs/FLUX.1-schnell").unwrap(),
            "flux-schnell"
        );

        let music_dir = base.join("music");
        std::fs::create_dir_all(music_dir.join("dit")).unwrap();
        std::fs::create_dir_all(music_dir.join("lm")).unwrap();
        assert_eq!(
            detect_model_family(&music_dir, "ACE-Music/ACE-Music-V1-Flash").unwrap(),
            "ace-music"
        );

        let vox_dir = base.join("vox");
        std::fs::create_dir_all(&vox_dir).unwrap();
        assert_eq!(
            detect_model_family(&vox_dir, "mlx-community/VoxCPM2-8bit").unwrap(),
            "voxcpm"
        );

        let svg_dir = base.join("svg");
        std::fs::create_dir_all(&svg_dir).unwrap();
        assert_eq!(
            detect_model_family(&svg_dir, "baidu/Unlimited-SVG").unwrap(),
            "unlimited-svg"
        );

        let fish_dir = base.join("fish");
        std::fs::create_dir_all(&fish_dir).unwrap();
        assert_eq!(
            detect_model_family(&fish_dir, "fishaudio/realtime1-mini-atd").unwrap(),
            "fish-realtime"
        );

        let _ = std::fs::remove_dir_all(&base);
    }
}
