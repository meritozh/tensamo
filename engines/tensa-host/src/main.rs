//! Tensamo's tensa engine host.
//!
//! It links tensa (github.com/meritozh/tensa, branch `dev`) as a library, with no `tensa` CLI
//! involved, and serves one Qwen4 or Gemma 4 checkpoint through tensa's own OpenAI- and
//! Anthropic-compatible router. Tensamo starts it as a child process. That keeps an engine crash
//! away from the menu-bar app and lets the engine run as an optimized build even while the app runs
//! as a debug build.
//!
//! Protocol with Tensamo: every line on stdout is one JSON event
//! (`{"event":"downloading"|"listening"|"loading"|"ready"|"error"|"stopped", ...}`); logs go to stderr.
#![forbid(unsafe_code)]

mod hub;

use std::{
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
use clap::{Args, Parser, Subcommand};
use secrecy::SecretString;
use serde_json::{Value, json};
use tensa_core::Backend;
use tensa_runtime::{ArtifactStore, BackendMemoryDriver, JobManager, ModelManager, RuntimeConfig};
use tensa_server::{ShutdownSignal, TensaServerState};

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
    /// Serves one Qwen4 or Gemma 4 checkpoint.
    Serve(Box<ServeArgs>),
}

#[derive(Debug, Args)]
struct ServeArgs {
    /// Address to bind; port 0 picks a free one (reported in the `listening` event).
    #[arg(long, default_value = "127.0.0.1:0")]
    bind: SocketAddr,
    /// Local Qwen4 or Gemma 4 MLX checkpoint directory (optional; auto-resolved/downloaded via HF_ENDPOINT when omitted).
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Model id the API reports and accepts (also used as Hub repo ID when `--model-dir` is omitted).
    #[arg(long, default_value = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")]
    model_id: String,
    /// Optional Hugging Face Hub endpoint URL (defaults to `HF_ENDPOINT` or `https://huggingface.co`).
    #[arg(long, env = "HF_ENDPOINT")]
    hf_endpoint: Option<String>,
    /// Offline mode: fail instead of contacting the remote hub if weights are missing.
    #[arg(long)]
    offline: bool,
    /// GPU memory budget in GiB (default: tensa's, 78% of the recommended working set).
    #[arg(long)]
    memory_budget_gib: Option<u64>,
    /// Idle seconds before the weights are unloaded; 0 keeps them loaded.
    #[arg(long, default_value_t = 0)]
    keep_alive_s: u64,
    /// Load the weights at start instead of at the first request.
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

    let mut hub_cfg = hub::HubConfig::from_env(args.hf_endpoint.clone(), args.offline);
    let model_id_for_progress = args.model_id.clone();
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
        res = hub::resolve_or_download(args.model_dir.as_deref(), &args.model_id, &hub_cfg) => {
            res.with_context(|| format!("cannot resolve model `{}`", args.model_id))?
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
    let model_dir = resolved.model_dir;
    let tokenizer = resolved.tokenizer_path;
    let template = resolved.chat_template_path;

    let backend = Arc::new(tensa::DefaultBackend::open().context("no usable GPU")?);
    let driver = Arc::new(BackendMemoryDriver::new(Arc::clone(&backend)));
    // A keep-alive of 0 means "never unload": tensa's own default unloads after 300 s idle.
    let keep_alive = if args.keep_alive_s == 0 { Duration::MAX } else { Duration::from_secs(args.keep_alive_s) };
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

    let family = detect_model_family(&model_dir)?;
    match family.as_str() {
        "gemma4" => register_gemma4(
            Arc::clone(&backend),
            &models,
            &mut state,
            &args,
            &model_dir,
        )?,
        _ => {
            let config = qwen4_config(&args, &model_dir, &tokenizer, template, addr)?;
            register_qwen4(Arc::clone(&backend), &models, &mut state, config, &args, &model_dir, &tokenizer)?;
        }
    }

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
    let router = tensa_server::build_unified_router(state, None);
    emit(
        "listening",
        json!({ "addr": addr.to_string(), "port": addr.port(), "model": args.model_id }),
    );

    let server = tokio::spawn(tensa_server::serve_listener_with_shutdown(
        listener,
        router,
        None,
        vec!["chat".to_owned()],
        args.model_id.clone(),
        shutdown.clone(),
    ));

    if args.preload {
        emit("loading", json!({ "model": args.model_id }));
        let started = Instant::now();
        let opts = tensa_runtime::AcquireOptions { keep_alive: Some(keep_alive), pin: args.keep_alive_s == 0 };
        let preload_outcome = tokio::select! {
            res = models.preload(&args.model_id, opts) => Some(res),
            () = shutdown.wait() => None,
        };
        match preload_outcome {
            Some(Ok(_)) => emit(
                "ready",
                json!({ "model": args.model_id, "loadSeconds": started.elapsed().as_secs_f64() }),
            ),
            Some(Err(err)) => {
                emit("error", json!({ "message": format!("cannot load {}: {err}", args.model_id) }));
                shutdown.trigger();
            }
            None => {
                tracing::info!("shutdown requested during preload; cancelling");
                shutdown.trigger();
            }
        }
    } else {
        emit("ready", json!({ "model": args.model_id, "lazy": true }));
    }

    let served = server.await.context("server task")?;
    let _ = tokio::time::timeout(Duration::from_secs(2), watchdog.stop()).await;
    let _ = tokio::time::timeout(Duration::from_secs(3), models.unload_all_idle()).await;
    emit("stopped", json!({}));
    served.context("server")
}

fn qwen4_config(
    args: &ServeArgs,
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
        cfg.dense_bits = bits.parse().map_err(|e| anyhow::anyhow!("--dense-bits {bits}: {e}"))?;
    }
    if let Some(resident) = args.ple_resident {
        cfg.ple_resident = resident.get();
    }
    register_model_aliases(&mut cfg, &args.model_id);
    if let Some(n) = args.max_concurrency {
        cfg.max_concurrency = n.max(1);
    }
    if let Some(n) = args.max_context {
        cfg.max_context_tokens = n;
    }
    if let Ok(key) = std::env::var("TENSAMO_API_KEY") {
        if !key.is_empty() {
            cfg.api_key = Some(SecretString::from(key));
        }
    }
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

/// Detects the text model family from the local Hugging Face config.
fn detect_model_family(model_dir: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(model_dir.join("config.json"))
        .with_context(|| format!("cannot read {}", model_dir.join("config.json").display()))?;
    let cfg: Value = serde_json::from_str(&raw).context("invalid model config.json")?;
    let model_type = cfg
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| cfg.get("text_config").and_then(|v| v.get("model_type")).and_then(Value::as_str))
        .unwrap_or_default()
        .to_ascii_lowercase();
    if model_type.contains("gemma4") {
        Ok("gemma4".to_owned())
    } else if model_type.contains("qwen4") {
        Ok("qwen4".to_owned())
    } else {
        anyhow::bail!("unsupported model architecture `{model_type}` in {}", model_dir.display())
    }
}

/// Registers a Gemma4 MLX chat model with tensa's shared runtime lifecycle manager.
fn register_gemma4(
    backend: Arc<tensa::DefaultBackend>,
    models: &tensa_runtime::ModelManager,
    state: &mut TensaServerState,
    args: &ServeArgs,
    model_dir: &Path,
) -> Result<()> {
    let config = tensa_server::gemma4::Config {
        model_id: args.model_id.clone(),
        model_dir: model_dir.to_path_buf(),
        max_body_bytes: 128 * 1024 * 1024,
    };
    state.gemma_chat = Some(tensa_server::gemma4::AppState::register(
        models.clone(),
        config,
        backend,
    ));
    Ok(())
}

/// Registers the Qwen4 chat capability, as tensa's own `tensa serve` does.
fn register_qwen4(
    backend: Arc<tensa::DefaultBackend>,
    models: &ModelManager,
    state: &mut TensaServerState,
    cfg: qwen4_rs_core::ServerConfig,
    args: &ServeArgs,
    model_dir: &Path,
    tokenizer_path: &Path,
) -> Result<()> {
    let tokenizer = qwen4_rs_tokenizer::Qwen4Tokenizer::from_files(tokenizer_path, cfg.chat_template_path.as_deref())
        .map_err(|e| anyhow::anyhow!("cannot load {}: {e}", tokenizer_path.display()))?;
    let guidance = qwen4_rs_tokenizer::GuidanceFactory::from_tokenizer_file(tokenizer_path, None)
        .map_err(|e| tracing::warn!(error = %e, "structured output unavailable"))
        .ok();
    let message_end = tokenizer.encode("<|im_end|>\n").unwrap_or_else(|_| vec![248_046]);
    let metrics = Arc::new(tensa_server::qwen4::metrics::ServerMetrics::new());
    let working_set_gib = backend.recommended_max_working_set_bytes() as f64 / GIB as f64;
    tracing::info!(
        model_id = %args.model_id,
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
            id: args.model_id.clone(),
            family: "qwen4".to_owned(),
            capabilities: vec![tensa_runtime::ModelCapability::Chat],
            estimated_bytes: 20 * GIB,
            source_path: Some(model_dir.to_path_buf()),
            default_keep_alive_s: None,
        },
        loader,
    );
    let store = tensa_server::qwen4::store::ConversationStore::open(&args.data_dir.join("conversations.sqlite3"))
        .map_err(|e| tracing::warn!(error = %e, "conversation store unavailable"))
        .ok();
    let rate_limiter = tensa_server::qwen4::middleware::build_rate_limiter(&cfg);
    let max_concurrency = cfg.max_concurrency.max(1);
    state.chat = Some(tensa_server::qwen4::AppState {
        config: Arc::new(arc_swap::ArcSwap::from_pointee(cfg)),
        backend: tensa_server::qwen4::ChatBackend::OnDemand { manager: models.clone(), model_id: args.model_id.clone() },
        tokenizer,
        guidance,
        metrics,
        concurrency: Arc::new(tokio::sync::Semaphore::new(max_concurrency)),
        rate_limiter: Arc::new(arc_swap::ArcSwap::from_pointee(rate_limiter)),
        store,
    });
    Ok(())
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

    #[test]
    fn qwen4_config_registers_model_id_aliases() {
        let model_id = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp";
        let args = ServeArgs {
            bind: "127.0.0.1:0".parse().unwrap(),
            model_dir: None,
            model_id: model_id.to_owned(),
            hf_endpoint: None,
            offline: true,
            memory_budget_gib: None,
            keep_alive_s: 0,
            preload: false,
            data_dir: PathBuf::from("/tmp/tensamo-test"),
            mtp: None,
            mtp_depth: None,
            profile: Some("fast".to_owned()),
            dense_bits: Some("4".to_owned()),
            ple_resident: Some(OnOff::Off),
            max_concurrency: None,
            max_context: None,
            parent_pid: None,
        };
        let addr: SocketAddr = "127.0.0.1:8080".parse().unwrap();
        let cfg = qwen4_config(
            &args,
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
        let args = ServeArgs {
            bind: "127.0.0.1:0".parse().unwrap(),
            model_dir: None,
            model_id: model_id.to_owned(),
            hf_endpoint: None,
            offline: true,
            memory_budget_gib: None,
            keep_alive_s: 0,
            preload: false,
            data_dir: PathBuf::from("/tmp/tensamo-test"),
            mtp: None,
            mtp_depth: None,
            profile: Some("compact".to_owned()),
            dense_bits: None,
            ple_resident: None,
            max_concurrency: None,
            max_context: None,
            parent_pid: None,
        };
        let addr: SocketAddr = "127.0.0.1:8080".parse().unwrap();
        let cfg = qwen4_config(
            &args,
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
}
