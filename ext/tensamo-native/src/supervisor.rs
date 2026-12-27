//! Process-global embedded Tensa session, surviving TSX hot reloads.
use crate::{adapters, host, hub, magpie, models, modelscope_proxy};
use nsh_core::prelude::*;
use std::{
    collections::{HashSet, VecDeque},
    fs::File,
    io::Read,
    net::TcpListener,
    path::PathBuf,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tensa_server::ShutdownSignal;
use tokio::sync::Notify;
use tracing_subscriber::prelude::*;

const MAX_LOGS: usize = 400;

/// Availability status of the embedded Tensa engine.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct EngineAvailability {
    pub tensa_ready: bool,
    pub tensa_path: String,
    pub tensa_version: String,
    pub tensa_note: String,
}

/// Unified launch configuration passed from TSX to the Rust supervisor.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct EngineStartConfig {
    /// When `true`, automatically registers/updates the `tensamo` provider in Magpie.
    pub sync_magpie: bool,
    /// Optional primary/requested model ID (empty = register all local runnable models).
    pub model_id: String,
    /// Display name of the primary model.
    pub model_name: String,
    /// Variant / quantization label of the primary model.
    pub model_variant: String,
    /// Whether the primary model supports vision/image inputs.
    pub has_vision: bool,
    /// Optional local snapshot/checkpoint path for the primary model.
    pub model_path: Option<String>,
    /// Max context tokens (`0` = engine auto).
    pub max_context: u32,
    /// Effective context tokens advertised to Magpie.
    pub effective_context: u32,
    /// Idle unload TTL in seconds (`0` = keep loaded / disable auto-unload).
    pub idle_release_s: u32,
    /// When `true`, start in standby (0 GB GPU memory) and auto-load weights on request.
    pub lazy_load: bool,
    /// Disable vision projector when true.
    pub no_vision: bool,
    /// Start in offline mode (no remote Hub requests on start).
    pub offline: bool,
    /// Model download source: `"modelscope"`, `"huggingface"`, or `"custom"`.
    pub download_source: String,
    /// Optional custom Hugging Face mirror URL (used when `download_source == "custom"`).
    pub custom_mirror_url: String,
    /// Max concurrent request lanes.
    pub max_concurrency: u32,
    /// Optional GPU memory budget in GiB (`0` = auto).
    pub memory_budget_gib: u32,

    // --- Tensa performance knobs ---
    pub tensa_profile: String,
    pub tensa_mtp: bool,
    pub tensa_mtp_depth: u32,
    pub tensa_dense_bits: String,
    pub tensa_ple_resident: bool,
}

/// Snapshot of the supervised Tensa daemon state.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct SupervisorSnapshot {
    /// `"stopped" | "loading" | "ready" | "stopping" | "error"`.
    pub phase: String,
    pub engine: String,
    pub model_id: String,
    /// All model IDs registered in the running Tensa daemon.
    pub registered_models: Vec<String>,
    /// Ephemeral loopback port used strictly for internal IPC & Magpie upstream.
    pub internal_port: u32,
    pub pid: u32,
    pub load_stage: String,
    pub load_progress: f64,
    pub started_at_ms: f64,
    pub last_error: String,
    pub log_count: u32,
    /// Whether the active endpoint has been synced into Magpie.
    pub magpie_synced: bool,
    pub magpie_model_slug: String,
    pub magpie_error: String,
}

enum ActiveBackend {
    None,
    InProcess {
        shutdown: ShutdownSignal,
        done: Arc<Notify>,
        finished: Arc<AtomicBool>,
    },
}

struct SupervisorState {
    phase: String,
    model_id: String,
    model_name: String,
    model_variant: String,
    has_vision: bool,
    registered_models: Vec<String>,
    sync_magpie: bool,
    internal_port: u32,
    internal_token: String,
    effective_context: u32,
    load_stage: String,
    load_progress: f64,
    started_at_ms: f64,
    last_error: String,
    magpie_synced: bool,
    magpie_model_slug: String,
    magpie_error: String,
    stop_requested: bool,
    generation: u64,
    backend: ActiveBackend,
}

impl Default for SupervisorState {
    fn default() -> Self {
        Self {
            phase: "stopped".to_owned(),
            model_id: String::new(),
            model_name: String::new(),
            model_variant: String::new(),
            has_vision: false,
            registered_models: Vec::new(),
            sync_magpie: true,
            internal_port: 0,
            internal_token: String::new(),
            effective_context: 131_072,
            load_stage: String::new(),
            load_progress: 0.0,
            started_at_ms: 0.0,
            last_error: String::new(),
            magpie_synced: false,
            magpie_model_slug: String::new(),
            magpie_error: String::new(),
            stop_requested: false,
            generation: 0,
            backend: ActiveBackend::None,
        }
    }
}

static SUPERVISOR: OnceLock<Mutex<SupervisorState>> = OnceLock::new();
static LOGS_BUF: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();

static LIFECYCLE: Mutex<()> = Mutex::new(());
const STOP_TIMEOUT: Duration = Duration::from_secs(30);

struct EngineLogs;
impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for EngineLogs {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let meta = event.metadata();
        if !meta.target().starts_with("tensa") || *meta.level() > tracing::Level::INFO {
            return;
        }
        let mut line = format!("{} {}", meta.level(), meta.target());
        event.record(
            &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                use std::fmt::Write;
                let _ = write!(&mut line, " {}={value:?}", field.name());
            },
        );
        push_log(&line);
    }
}
fn state() -> &'static Mutex<SupervisorState> {
    SUPERVISOR.get_or_init(|| Mutex::new(SupervisorState::default()))
}

fn logs_buf() -> &'static Mutex<VecDeque<String>> {
    LOGS_BUF.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_LOGS)))
}

fn runtime() -> &'static tokio::runtime::Runtime {
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .expect("tensamo supervisor tokio runtime")
    })
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as f64)
        .unwrap_or(0.0)
}

fn push_log(line: &str) {
    let Ok(mut guard) = logs_buf().lock() else {
        return;
    };
    if guard.len() >= MAX_LOGS {
        guard.pop_front();
    }
    guard.push_back(line.to_owned());
}

fn generate_ephemeral_token() -> Result<String, String> {
    let mut bytes = [0u8; 16];
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|e| e.to_string())?;
    let mut out = String::with_capacity(43);
    out.push_str("sk-tensamo-");
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }

    Ok(out)
}

pub fn check_availability() -> EngineAvailability {
    let names = adapters::enabled_adapters()
        .iter()
        .map(|f| f.name)
        .collect::<Vec<_>>();
    EngineAvailability {
        tensa_ready: !names.is_empty(),
        tensa_path: "embedded".into(),
        tensa_version: "0.14.0 (embedded)".into(),
        tensa_note: format!(
            "Compiled Tensa adapters: {}",
            if names.is_empty() {
                "none".into()
            } else {
                names.join(", ")
            }
        ),
    }
}
pub fn get_snapshot() -> SupervisorSnapshot {
    let guard = state().lock().unwrap();
    let pid = backend_pid(&guard);
    let log_count = logs_buf().lock().map(|l| l.len() as u32).unwrap_or(0);
    SupervisorSnapshot {
        phase: guard.phase.clone(),
        engine: "tensa".to_owned(),
        model_id: guard.model_id.clone(),
        registered_models: guard.registered_models.clone(),
        internal_port: guard.internal_port,
        pid,
        load_stage: guard.load_stage.clone(),
        load_progress: guard.load_progress,
        started_at_ms: guard.started_at_ms,
        last_error: guard.last_error.clone(),
        log_count,
        magpie_synced: guard.magpie_synced,
        magpie_model_slug: guard.magpie_model_slug.clone(),
        magpie_error: guard.magpie_error.clone(),
    }
}

/// Returns the per-session internal loopback Bearer token (for local metrics/benchmark polling only).
pub fn get_internal_token() -> String {
    state().lock().unwrap().internal_token.clone()
}

pub fn get_logs(limit: u32) -> Vec<String> {
    let Ok(guard) = logs_buf().lock() else {
        return Vec::new();
    };
    let take = (limit as usize).min(guard.len());
    guard
        .iter()
        .skip(guard.len().saturating_sub(take))
        .cloned()
        .collect()
}

pub fn clear_logs() {
    if let Ok(mut guard) = logs_buf().lock() {
        guard.clear();
    }
}

fn backend_pid(guard: &SupervisorState) -> u32 {
    match &guard.backend {
        ActiveBackend::InProcess { .. } => std::process::id(),
        ActiveBackend::None => 0,
    }
}

fn build_runtime_models_list(
    registered_ids: &[String],
    primary_id: &str,
    primary_name: &str,
    primary_variant: &str,
    primary_ctx: u32,
    primary_has_vision: bool,
) -> Vec<magpie::RuntimeModelInfo> {
    let scanned = models::scan_local_models();
    let runnable_local: Vec<models::LocalModelInfo> = scanned
        .into_iter()
        .filter(|m| m.supported_engines.iter().any(|e| e == "tensa"))
        .collect();

    let filter_set: HashSet<&str> = registered_ids.iter().map(String::as_str).collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for lm in &runnable_local {
        if !filter_set.contains(lm.id.as_str()) {
            continue;
        }
        if !seen.insert(lm.id.clone()) {
            continue;
        }
        let cap = models::model_capability(&lm.architecture, &lm.id);
        let lower_id = lm.id.to_ascii_lowercase();
        let reasoning =
            cap == "chat" && (lower_id.contains("qwen4") || lower_id.contains("thinking"));
        let context = if lm.id == primary_id && primary_ctx > 0 {
            primary_ctx
        } else if lm.native_context > 0 {
            lm.native_context
        } else {
            131_072
        };
        out.push(magpie::RuntimeModelInfo {
            id: lm.id.clone(),
            name: lm.name.clone(),
            variant: lm.variant.clone(),
            architecture: lm.architecture.clone(),
            capability: cap.to_owned(),
            context,
            has_vision: lm.has_vision,
            reasoning,
        });
    }

    // Include any registered model that was resolved via an explicit model path outside HF cache.
    for reg_id in registered_ids {
        if !seen.insert(reg_id.clone()) {
            continue;
        }
        let cap = models::model_capability("", reg_id);
        let lower_id = reg_id.to_ascii_lowercase();
        let is_primary = reg_id == primary_id;
        out.push(magpie::RuntimeModelInfo {
            id: reg_id.clone(),
            name: if is_primary && !primary_name.is_empty() {
                primary_name.to_owned()
            } else {
                reg_id
                    .rsplit_once('/')
                    .map(|(_, repo)| repo.to_owned())
                    .unwrap_or_else(|| reg_id.clone())
            },
            variant: if is_primary {
                primary_variant.to_owned()
            } else {
                String::new()
            },
            architecture: String::new(),
            capability: cap.to_owned(),
            context: if is_primary && primary_ctx > 0 {
                primary_ctx
            } else {
                131_072
            },
            has_vision: is_primary && primary_has_vision,
            reasoning: cap == "chat"
                && (lower_id.contains("qwen4") || lower_id.contains("thinking")),
        });
    }

    out
}

/// Triggers a manual re-sync of the running Tensa daemon & all local models into Magpie via `runtime.json`.
pub fn resync_magpie_now() -> Result<String, String> {
    let (
        gen_id,
        ready,
        port,
        engine_pid,
        token,
        reg_ids,
        primary_id,
        primary_name,
        primary_variant,
        primary_ctx,
        primary_vision,
    ) = {
        let guard = state().lock().unwrap();
        (
            guard.generation,
            guard.phase == "ready",
            guard.internal_port,
            backend_pid(&guard),
            guard.internal_token.clone(),
            guard.registered_models.clone(),
            guard.model_id.clone(),
            guard.model_name.clone(),
            guard.model_variant.clone(),
            guard.effective_context,
            guard.has_vision,
        )
    };
    if !ready || port == 0 {
        return Err("Tensa daemon is not ready yet".to_owned());
    }
    let runtime_models = build_runtime_models_list(
        &reg_ids,
        &primary_id,
        &primary_name,
        &primary_variant,
        primary_ctx,
        primary_vision,
    );
    let primary_opt = (!primary_id.is_empty()).then_some(primary_id.as_str());
    {
        let guard = state().lock().unwrap();
        if guard.generation != gen_id || guard.phase != "ready" {
            return Err("Tensa daemon state changed during sync".to_owned());
        }
        magpie::write_runtime_ready(port, engine_pid, &token, &runtime_models, primary_opt)?;
    }
    let slug_model = primary_opt
        .or_else(|| runtime_models.first().map(|m| m.id.as_str()))
        .unwrap_or("");
    let st = magpie::probe_status(slug_model, true);
    if !st.plugin_installed || !st.plugin_connected {
        let mut guard = state().lock().unwrap();
        if guard.generation == gen_id && guard.phase == "ready" {
            guard.magpie_synced = false;
            guard.magpie_model_slug.clear();
            guard.magpie_error = "Install the Magpie plugin first".to_owned();
        }
        return Err("Install the Magpie plugin first".to_owned());
    }
    match magpie::trigger_sync() {
        Ok(()) => {
            let slug = if slug_model.is_empty() {
                format!(
                    "{}/* ({} models)",
                    magpie::PROVIDER_ID,
                    runtime_models.len()
                )
            } else {
                format!("{}/{}", magpie::PROVIDER_ID, slug_model)
            };
            let mut guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.phase != "ready" {
                return Err("Tensa daemon state changed during sync".to_owned());
            }
            guard.magpie_synced = true;
            guard.magpie_model_slug = slug.clone();
            guard.magpie_error.clear();
            drop(guard);
            push_log(&format!(
                "Magpie · plugin synced ({} local models available)",
                runtime_models.len()
            ));
            Ok(slug)
        }
        Err(err) => {
            let mut guard = state().lock().unwrap();
            if guard.generation == gen_id && guard.phase == "ready" {
                guard.magpie_synced = false;
                guard.magpie_error = err.clone();
            }
            drop(guard);
            push_log(&format!("Magpie · sync failed: {err}"));
            Err(err)
        }
    }
}

/// Writes `runtime.json` and marks Magpie synced right after one-click plugin install.
pub fn refresh_runtime_after_plugin_install() {
    let (
        gen_id,
        ready,
        should_sync,
        port,
        engine_pid,
        token,
        reg_ids,
        primary_id,
        primary_name,
        primary_variant,
        primary_ctx,
        primary_vision,
    ) = {
        let guard = state().lock().unwrap();
        (
            guard.generation,
            guard.phase == "ready",
            guard.sync_magpie,
            guard.internal_port,
            backend_pid(&guard),
            guard.internal_token.clone(),
            guard.registered_models.clone(),
            guard.model_id.clone(),
            guard.model_name.clone(),
            guard.model_variant.clone(),
            guard.effective_context,
            guard.has_vision,
        )
    };
    if !ready || !should_sync || port == 0 {
        return;
    }
    let runtime_models = build_runtime_models_list(
        &reg_ids,
        &primary_id,
        &primary_name,
        &primary_variant,
        primary_ctx,
        primary_vision,
    );
    let primary_opt = (!primary_id.is_empty()).then_some(primary_id.as_str());
    let wrote = {
        let guard = state().lock().unwrap();
        if guard.generation != gen_id || guard.phase != "ready" {
            return;
        }
        magpie::write_runtime_ready(port, engine_pid, &token, &runtime_models, primary_opt)
    };
    if let Err(err) = wrote {
        let mut guard = state().lock().unwrap();
        if guard.generation == gen_id && guard.phase == "ready" {
            guard.magpie_synced = false;
            guard.magpie_error = err;
        }
        return;
    }
    let slug_model = primary_opt
        .or_else(|| runtime_models.first().map(|m| m.id.as_str()))
        .unwrap_or("");
    let slug = if slug_model.is_empty() {
        format!("{}/*", magpie::PROVIDER_ID)
    } else {
        format!("{}/{}", magpie::PROVIDER_ID, slug_model)
    };
    match magpie::trigger_sync() {
        Ok(()) => {
            let mut guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.phase != "ready" {
                return;
            }
            guard.magpie_synced = true;
            guard.magpie_model_slug = slug;
            guard.magpie_error.clear();
        }
        Err(err) => {
            let mut guard = state().lock().unwrap();
            if guard.generation == gen_id && guard.phase == "ready" {
                guard.magpie_synced = false;
                guard.magpie_model_slug.clear();
                guard.magpie_error = err;
            }
        }
    }
}

/// Clears Magpie synced flag when the plugin is uninstalled.
pub fn clear_magpie_synced() {
    if let Ok(mut guard) = state().lock() {
        guard.magpie_synced = false;
        guard.magpie_model_slug.clear();
        guard.magpie_error.clear();
    }
}

fn spawn_magpie_sync_on_ready(gen_id: u64) {
    std::thread::spawn(move || {
        let (
            should_write,
            port,
            engine_pid,
            token,
            reg_ids,
            primary_id,
            primary_name,
            primary_variant,
            primary_ctx,
            primary_vision,
        ) = {
            let guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.phase != "ready" {
                return;
            }
            (
                guard.sync_magpie || magpie::has_explicit_state_dir(),
                guard.internal_port,
                backend_pid(&guard),
                guard.internal_token.clone(),
                guard.registered_models.clone(),
                guard.model_id.clone(),
                guard.model_name.clone(),
                guard.model_variant.clone(),
                guard.effective_context,
                guard.has_vision,
            )
        };
        if !should_write || port == 0 {
            return;
        }
        let runtime_models = build_runtime_models_list(
            &reg_ids,
            &primary_id,
            &primary_name,
            &primary_variant,
            primary_ctx,
            primary_vision,
        );
        let primary_opt = (!primary_id.is_empty()).then_some(primary_id.as_str());
        let write = {
            let guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.phase != "ready" {
                return;
            }
            magpie::write_runtime_ready(port, engine_pid, &token, &runtime_models, primary_opt)
        };
        if let Err(err) = write {
            let mut guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.phase != "ready" {
                return;
            }
            guard.magpie_synced = false;
            guard.magpie_error = err.clone();
            drop(guard);
            push_log(&format!("Magpie · failed to write runtime.json: {err}"));
            return;
        }
        let slug_model = primary_opt
            .or_else(|| runtime_models.first().map(|m| m.id.as_str()))
            .unwrap_or("");
        let st = magpie::probe_status(slug_model, true);
        if !st.plugin_installed || !st.plugin_connected {
            let mut guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.phase != "ready" {
                return;
            }
            guard.magpie_synced = false;
            guard.magpie_model_slug.clear();
            guard.magpie_error.clear();
            drop(guard);
            push_log(&format!(
                "Magpie · runtime.json updated with {} local models (install Magpie plugin to expose tensamo/*)",
                runtime_models.len()
            ));
            return;
        }
        match magpie::trigger_sync() {
            Ok(()) => {
                let slug = if slug_model.is_empty() {
                    format!("{}/*", magpie::PROVIDER_ID)
                } else {
                    format!("{}/{}", magpie::PROVIDER_ID, slug_model)
                };
                let mut guard = state().lock().unwrap();
                if guard.generation != gen_id || guard.phase != "ready" {
                    return;
                }
                guard.magpie_synced = true;
                guard.magpie_model_slug = slug.clone();
                guard.magpie_error.clear();
                drop(guard);
                push_log(&format!(
                    "Magpie · plugin synced ({} local models available)",
                    runtime_models.len()
                ));
            }
            Err(err) => {
                let mut guard = state().lock().unwrap();
                if guard.generation != gen_id || guard.phase != "ready" {
                    return;
                }
                guard.magpie_synced = false;
                guard.magpie_error = err.clone();
                drop(guard);
                push_log(&format!("Magpie · sync skipped/failed: {err}"));
            }
        }
    });
}

pub fn start_engine(cfg: EngineStartConfig) -> Result<SupervisorSnapshot, String> {
    let _transition = LIFECYCLE.lock().unwrap();
    stop_locked(STOP_TIMEOUT, false)?;
    if adapters::enabled_adapters().is_empty() {
        return Err("No Tensa model adapters were compiled".into());
    }
    static LOGS: OnceLock<()> = OnceLock::new();
    LOGS.get_or_init(|| {
        let _ = tracing_subscriber::registry().with(EngineLogs).try_init();
    });
    let listener = TcpListener::bind(("127.0.0.1", 0)).map_err(|e| e.to_string())?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let token = generate_ephemeral_token()?;
    let shutdown = ShutdownSignal::new();
    let done = Arc::new(Notify::new());
    let finished = Arc::new(AtomicBool::new(false));
    let effective_ctx = if cfg.effective_context > 0 {
        cfg.effective_context
    } else if cfg.max_context > 0 {
        cfg.max_context
    } else {
        131_072
    };

    let next_gen = state().lock().unwrap().generation + 1;
    let hub = hub_config(&cfg, next_gen)?;
    clear_logs();

    let gen_id = {
        let mut guard = state().lock().unwrap();
        guard.generation = next_gen;
        guard.phase = "loading".to_owned();
        guard.model_id = cfg.model_id.clone();
        guard.model_name = cfg.model_name.clone();
        guard.model_variant = cfg.model_variant.clone();
        guard.has_vision = cfg.has_vision;
        guard.registered_models.clear();
        guard.sync_magpie = cfg.sync_magpie;
        guard.internal_port = port as u32;
        guard.internal_token = token.clone();
        guard.effective_context = effective_ctx;
        guard.load_stage = "Starting Tensa runtime…".to_owned();
        guard.load_progress = 0.1;
        guard.started_at_ms = now_ms();
        guard.last_error.clear();
        guard.magpie_synced = false;
        guard.magpie_model_slug.clear();
        guard.magpie_error.clear();
        guard.stop_requested = false;

        guard.backend = ActiveBackend::InProcess {
            shutdown: shutdown.clone(),
            done: done.clone(),
            finished: finished.clone(),
        };
        guard.generation
    };
    let task = runtime().spawn(host::run(cfg, hub, listener, token, shutdown, gen_id));
    runtime().spawn(async move {
        let result = task.await.map_err(anyhow::Error::from).and_then(|r| r);
        let should_write_stopped = {
            let mut g = state().lock().unwrap();
            let write_stopped = g.generation == gen_id
                && (g.sync_magpie || magpie::has_explicit_state_dir());
            if g.generation == gen_id {
                if let Err(err) = result {
                    let msg = format!("{err:#}");
                    push_log(&format!("Error · {msg}"));
                    g.last_error = msg;
                    g.phase = "error".into();
                } else {
                    g.phase = "stopped".into();
                }
                g.registered_models.clear();
                g.load_stage.clear();
                g.load_progress = 0.0;
                g.magpie_model_slug.clear();
                g.magpie_error.clear();
                g.magpie_synced = false;
                g.internal_port = 0;
                g.internal_token.clear();
                g.backend = ActiveBackend::None;
            }
            write_stopped
        };
        if should_write_stopped {
            let _ = tokio::task::spawn_blocking(magpie::write_runtime_stopped).await;
        }
        finished.store(true, Ordering::Release);
        done.notify_one();
    });
    Ok(get_snapshot())
}

pub fn ready(gen_id: u64, ids: Vec<String>) {
    let mut g = state().lock().unwrap();
    if g.generation != gen_id || g.stop_requested {
        return;
    }
    g.registered_models = ids;
    g.phase = "ready".into();
    g.load_stage = "Ready".into();
    g.load_progress = 1.0;
    drop(g);
    spawn_magpie_sync_on_ready(gen_id);
}

fn hub_config(cfg: &EngineStartConfig, gen_id: u64) -> Result<hub::HubConfig, String> {
    let endpoint = if cfg.offline {
        hub::DEFAULT_HF_ENDPOINT.into()
    } else {
        match cfg.download_source.as_str() {
            "huggingface" | "hf" => hub::DEFAULT_HF_ENDPOINT.into(),
            "custom" if !is_modelscope_url(&cfg.custom_mirror_url) => {
                validate_mirror_url(&cfg.custom_mirror_url)?
            }
            _ => modelscope_proxy::ensure_started(runtime().handle())?,
        }
    };
    let token = if !cfg.offline && endpoint == hub::DEFAULT_HF_ENDPOINT {
        std::env::var("HF_TOKEN")
            .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(Into::into)
    } else {
        None
    };
    Ok(hub::HubConfig {
        endpoint,
        token,
        offline: cfg.offline,
        progress: Some(Arc::new(move |p| {
            let mut g = state().lock().unwrap();
            if g.generation != gen_id || g.phase != "loading" {
                return;
            }
            let fraction = (p.batch_bytes as f64 / p.batch_total_bytes.max(1) as f64).min(1.);
            g.load_progress = 0.1 + fraction * 0.4;
            g.load_stage = format!(
                "Downloading {}/{} ({}/{} · {:.0}%)",
                p.repo_id,
                p.file,
                p.file_index,
                p.total_files,
                fraction * 100.
            );
        })),
    })
}
fn is_modelscope_url(raw: &str) -> bool {
    url::Url::parse(raw.trim()).ok().is_some_and(|u| {
        let host = u.host_str().unwrap_or_default().to_ascii_lowercase();
        host == "modelscope.cn" || host.ends_with(".modelscope.cn")
    })
}

fn validate_mirror_url(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Custom mirror URL cannot be empty.".to_owned());
    }
    let parsed = url::Url::parse(trimmed)
        .map_err(|e| format!("Invalid custom mirror URL `{trimmed}`: {e}"))?;
    match parsed.scheme() {
        "https" => Ok(trimmed.trim_end_matches('/').to_owned()),
        "http" => {
            let host = parsed.host_str().unwrap_or_default();
            if host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]" {
                Ok(trimmed.trim_end_matches('/').to_owned())
            } else {
                Err(format!(
                    "Custom mirror URL must use https:// (got `{trimmed}`)"
                ))
            }
        }
        other => Err(format!("Unsupported custom mirror scheme `{other}`")),
    }
}

fn stop_locked(timeout: Duration, notify_magpie: bool) -> Result<(), String> {
    let (done, finished, sync) = {
        let mut g = state().lock().unwrap();
        let ActiveBackend::InProcess {
            shutdown,
            done,
            finished,
        } = &g.backend
        else {
            g.phase = "stopped".into();
            return Ok(());
        };
        shutdown.trigger();
        let pair = (done.clone(), finished.clone(), g.sync_magpie);
        g.stop_requested = true;
        g.phase = "stopping".into();
        pair
    };
    // This bridge is synchronous. Wait off the caller's possible Tokio runtime.
    let drained = std::thread::spawn(move || {
        runtime().block_on(async move {
            finished.load(Ordering::Acquire)
                || tokio::time::timeout(timeout, done.notified()).await.is_ok()
        })
    })
    .join()
    .unwrap_or(false);
    if !drained {
        return Err(
            "Tensa is still draining. Restart blocked until Metal resources are released.".into(),
        );
    }
    if notify_magpie && sync {
        magpie::spawn_detached_sync();
    }
    Ok(())
}

pub fn stop_engine(_force: bool) -> Result<SupervisorSnapshot, String> {
    let _transition = LIFECYCLE.lock().unwrap();
    stop_locked(STOP_TIMEOUT, true)?;
    Ok(get_snapshot())
}

pub fn shutdown_blocking(timeout_ms: u32) -> SupervisorSnapshot {
    let _transition = LIFECYCLE.lock().unwrap();
    if let Err(err) = stop_locked(Duration::from_millis(timeout_ms.into()), true) {
        state().lock().unwrap().last_error = err;
    }
    get_snapshot()
}

pub fn tensamo_data_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join("Library/Application Support/dev.tensamo.app")
    } else {
        PathBuf::from("/tmp/tensamo")
    }
}
