//! Process-global supervisor for Tensamo's single-process multi-model Tensa daemon.
//!
//! `tensamo-tensa-host` binds strictly to `127.0.0.1:<ephemeral>` with a fresh per-session
//! internal Bearer token, registers ALL locally installed Tensa-compatible checkpoints into
//! one shared `ModelManager`, and publishes the full local model list to Magpie via `runtime.json`.

use std::{
    collections::{HashSet, VecDeque},
    fs::File,
    io::{BufRead, BufReader, Read},
    net::TcpListener,
    os::unix::process::{CommandExt, ExitStatusExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        Mutex, Once, OnceLock,
        atomic::{AtomicI32, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use nsh_core::prelude::*;
use serde_json::json;

use crate::{magpie, models, modelscope_proxy};

const MAX_LOGS: usize = 400;

/// Availability status of the linked Tensa host binary on disk.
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
    ChildProcess { pid: u32 },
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
    logs: VecDeque<String>,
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
            logs: VecDeque::with_capacity(MAX_LOGS),
            backend: ActiveBackend::None,
        }
    }
}

static SUPERVISOR: OnceLock<Mutex<SupervisorState>> = OnceLock::new();
static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
static ACTIVE_PGID: AtomicI32 = AtomicI32::new(0);
static LIVE_PGIDS: OnceLock<Mutex<Vec<i32>>> = OnceLock::new();
static ATEXIT_ONCE: Once = Once::new();

fn live_pgids() -> &'static Mutex<Vec<i32>> {
    LIVE_PGIDS.get_or_init(|| Mutex::new(Vec::new()))
}

fn track_pgid(pgid: i32) {
    if pgid <= 0 {
        return;
    }
    if let Ok(mut guard) = live_pgids().lock() {
        if !guard.contains(&pgid) {
            guard.push(pgid);
        }
    }
}

fn untrack_pgid(pgid: i32) {
    if let Ok(mut guard) = live_pgids().lock() {
        guard.retain(|id| *id != pgid);
    }
}

fn is_pgid_alive(pgid: i32) -> bool {
    if pgid <= 0 {
        return false;
    }
    let rc = unsafe { libc::killpg(pgid, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

fn terminate_pgid_blocking(pgid: i32, graceful_sig: i32, grace_timeout: Duration) {
    if pgid <= 0 {
        return;
    }
    unsafe {
        libc::killpg(pgid, graceful_sig);
    }
    if graceful_sig != libc::SIGKILL && !grace_timeout.is_zero() {
        let deadline = Instant::now() + grace_timeout;
        loop {
            unsafe {
                while libc::waitpid(-pgid, std::ptr::null_mut(), libc::WNOHANG) > 0 {}
            }
            if !is_pgid_alive(pgid) {
                return;
            }
            if Instant::now() >= deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }
    unsafe {
        libc::killpg(pgid, libc::SIGKILL);
    }
    let kill_deadline = Instant::now() + Duration::from_millis(400);
    loop {
        unsafe {
            while libc::waitpid(-pgid, std::ptr::null_mut(), libc::WNOHANG) > 0 {}
        }
        if !is_pgid_alive(pgid) || Instant::now() >= kill_deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

extern "C" fn cleanup_on_process_exit() {
    let mut had_any = false;
    let active = ACTIVE_PGID.swap(0, Ordering::SeqCst);
    if active > 0 {
        had_any = true;
        terminate_pgid_blocking(active, libc::SIGTERM, Duration::from_millis(600));
    }
    if let Some(mutex) = LIVE_PGIDS.get() {
        if let Ok(mut guard) = mutex.try_lock() {
            let remaining: Vec<i32> = guard.drain(..).collect();
            drop(guard);
            for pgid in remaining {
                if pgid > 0 && pgid != active {
                    had_any = true;
                    terminate_pgid_blocking(pgid, libc::SIGKILL, Duration::ZERO);
                }
            }
        }
    }
    if had_any {
        let _ = magpie::write_runtime_stopped();
    }
}

fn state() -> &'static Mutex<SupervisorState> {
    SUPERVISOR.get_or_init(|| Mutex::new(SupervisorState::default()))
}

fn runtime() -> &'static tokio::runtime::Runtime {
    RUNTIME.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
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
    let Ok(mut guard) = state().lock() else {
        return;
    };
    if guard.logs.len() >= MAX_LOGS {
        guard.logs.pop_front();
    }
    guard.logs.push_back(line.to_owned());
}

fn allocate_ephemeral_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("Failed to allocate ephemeral loopback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| e.to_string())?
        .port();
    drop(listener);
    Ok(port)
}

fn generate_ephemeral_token() -> String {
    let mut bytes = [0u8; 16];
    if let Ok(mut f) = File::open("/dev/urandom") {
        let _ = f.read_exact(&mut bytes);
    } else {
        let seed = now_ms() as u64;
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = ((seed >> ((i % 8) * 8)) ^ (i as u64 * 37)) as u8;
        }
    }
    let mut out = String::with_capacity(43);
    out.push_str("sk-tensamo-");
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn check_availability() -> EngineAvailability {
    let tensa_bin = find_tensa_host_binary();

    let (tensa_ready, tensa_path, tensa_version, tensa_note) = match tensa_bin {
        Some(p) => {
            let note = if is_tensa_host_stale(&p) {
                "Binary is older than the Tensa host build inputs — run ./scripts/build-engines.sh to rebuild.".to_owned()
            } else {
                "Linked directly against tyrchen/tensa crates (single-process multi-model runtime).".to_owned()
            };
            (
                true,
                p.display().to_string(),
                "0.1.0 (library host)".to_owned(),
                note,
            )
        }
        None => (
            false,
            String::new(),
            "0.1.0".to_owned(),
            "Not compiled yet — install Xcode MetalToolchain (`xcodebuild -downloadComponent MetalToolchain`) then run `scripts/build-engines.sh`.".to_owned(),
        ),
    };

    EngineAvailability {
        tensa_ready,
        tensa_path,
        tensa_version,
        tensa_note,
    }
}

pub fn get_snapshot() -> SupervisorSnapshot {
    let guard = state().lock().unwrap();
    let pid = match &guard.backend {
        ActiveBackend::ChildProcess { pid } => *pid,
        ActiveBackend::None => 0,
    };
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
        log_count: guard.logs.len() as u32,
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
    let guard = state().lock().unwrap();
    let take = (limit as usize).min(guard.logs.len());
    guard
        .logs
        .iter()
        .skip(guard.logs.len().saturating_sub(take))
        .cloned()
        .collect()
}

pub fn clear_logs() {
    if let Ok(mut guard) = state().lock() {
        guard.logs.clear();
    }
}

fn backend_pid(guard: &SupervisorState) -> u32 {
    match &guard.backend {
        ActiveBackend::ChildProcess { pid } => *pid,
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
        if !filter_set.is_empty() && !filter_set.contains(lm.id.as_str()) {
            continue;
        }
        if !seen.insert(lm.id.clone()) {
            continue;
        }
        let cap = models::model_capability(&lm.architecture, &lm.id);
        let lower_id = lm.id.to_ascii_lowercase();
        let reasoning = cap == "chat" && (lower_id.contains("qwen4") || lower_id.contains("thinking"));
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

    // Include any registered model that was resolved via an explicit `--model-dir` outside HF cache.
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
            reasoning: cap == "chat" && (lower_id.contains("qwen4") || lower_id.contains("thinking")),
        });
    }

    out
}

/// Triggers a manual re-sync of the running Tensa daemon & all local models into Magpie via `runtime.json`.
pub fn resync_magpie_now() -> Result<String, String> {
    let (ready, port, engine_pid, token, reg_ids, primary_id, primary_name, primary_variant, primary_ctx, primary_vision) = {
        let guard = state().lock().unwrap();
        (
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
    magpie::write_runtime_ready(port, engine_pid, &token, &runtime_models, primary_opt)?;
    let slug_model = primary_opt
        .or_else(|| runtime_models.first().map(|m| m.id.as_str()))
        .unwrap_or("");
    let st = magpie::probe_status(slug_model, true);
    if !st.plugin_installed || !st.plugin_connected {
        let mut guard = state().lock().unwrap();
        guard.magpie_synced = false;
        guard.magpie_model_slug.clear();
        guard.magpie_error = "Install the Magpie plugin first".to_owned();
        return Err(guard.magpie_error.clone());
    }
    match magpie::trigger_sync() {
        Ok(()) => {
            let slug = if slug_model.is_empty() {
                format!("{}/* ({} models)", magpie::PROVIDER_ID, runtime_models.len())
            } else {
                format!("{}/{}", magpie::PROVIDER_ID, slug_model)
            };
            let mut guard = state().lock().unwrap();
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
            guard.magpie_synced = false;
            guard.magpie_error = err.clone();
            drop(guard);
            push_log(&format!("Magpie · sync failed: {err}"));
            Err(err)
        }
    }
}

/// Writes `runtime.json` and marks Magpie synced right after one-click plugin install.
pub fn refresh_runtime_after_plugin_install() {
    let (ready, should_sync, port, engine_pid, token, reg_ids, primary_id, primary_name, primary_variant, primary_ctx, primary_vision) = {
        let guard = state().lock().unwrap();
        (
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
    if magpie::write_runtime_ready(port, engine_pid, &token, &runtime_models, primary_opt).is_ok() {
        let _ = magpie::trigger_sync();
        let slug_model = primary_opt
            .or_else(|| runtime_models.first().map(|m| m.id.as_str()))
            .unwrap_or("");
        let slug = if slug_model.is_empty() {
            format!("{}/*", magpie::PROVIDER_ID)
        } else {
            format!("{}/{}", magpie::PROVIDER_ID, slug_model)
        };
        let mut guard = state().lock().unwrap();
        guard.magpie_synced = true;
        guard.magpie_model_slug = slug;
        guard.magpie_error.clear();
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
        let (should_write, port, engine_pid, token, reg_ids, primary_id, primary_name, primary_variant, primary_ctx, primary_vision) = {
            let guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.stop_requested {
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
        if let Err(err) =
            magpie::write_runtime_ready(port, engine_pid, &token, &runtime_models, primary_opt)
        {
            let mut guard = state().lock().unwrap();
            if guard.generation != gen_id {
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
            if guard.generation != gen_id {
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
                if guard.generation != gen_id {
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
                if guard.generation != gen_id {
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
    let _ = stop_engine(false);

    let port = allocate_ephemeral_loopback_port()?;
    let token = generate_ephemeral_token();
    let effective_ctx = if cfg.effective_context > 0 {
        cfg.effective_context
    } else if cfg.max_context > 0 {
        cfg.max_context
    } else {
        131_072
    };

    let gen_id = {
        let mut guard = state().lock().unwrap();
        guard.generation += 1;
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
        guard.logs.clear();
        guard.generation
    };

    start_real_tensa(cfg, port, token, gen_id)?;

    Ok(get_snapshot())
}

fn write_local_models_manifest(data_dir: &Path, no_vision: bool) -> Result<(PathBuf, usize), String> {
    let local_runnable: Vec<models::LocalModelInfo> = models::scan_local_models()
        .into_iter()
        .filter(|m| m.supported_engines.iter().any(|e| e == "tensa"))
        .collect();
    let entries: Vec<serde_json::Value> = local_runnable
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "dir": m.path,
                "noVision": no_vision,
            })
        })
        .collect();
    let manifest_path = data_dir.join("models-manifest.json");
    let bytes = serde_json::to_vec_pretty(&entries)
        .map_err(|e| format!("Failed to serialize models-manifest.json: {e}"))?;
    std::fs::write(&manifest_path, &bytes)
        .map_err(|e| format!("Failed to write {}: {e}", manifest_path.display()))?;
    Ok((manifest_path, entries.len()))
}

fn start_real_tensa(
    cfg: EngineStartConfig,
    port: u16,
    token: String,
    gen_id: u64,
) -> Result<(), String> {
    let Some(bin) = find_tensa_host_binary() else {
        return Err(
            "tensamo-tensa-host binary not found. Install MetalToolchain (`xcodebuild -downloadComponent MetalToolchain`) and run `scripts/build-engines.sh`."
                .to_owned(),
        );
    };

    if is_tensa_host_stale(&bin) {
        push_log(
            "Warning · tensamo-tensa-host binary is older than the Tensa host build inputs — run ./scripts/build-engines.sh to apply latest fixes.",
        );
    }

    let data_dir = tensamo_data_dir().join("tensa");
    std::fs::create_dir_all(&data_dir)
        .map_err(|e| format!("Failed to create {}: {e}", data_dir.display()))?;
    let (manifest_path, local_count) = write_local_models_manifest(&data_dir, cfg.no_vision)?;
    push_log(&format!(
        "Tensa · discovered {local_count} local runnable model(s) for multi-model daemon"
    ));

    let mut args = vec![
        "serve".to_owned(),
        "--bind".to_owned(),
        format!("127.0.0.1:{port}"),
        "--models-manifest".to_owned(),
        manifest_path.display().to_string(),
        "--data-dir".to_owned(),
        data_dir.display().to_string(),
        "--keep-alive-s".to_owned(),
        cfg.idle_release_s.to_string(),
        "--parent-pid".to_owned(),
        std::process::id().to_string(),
        "--mtp".to_owned(),
        if cfg.tensa_mtp { "on" } else { "off" }.to_owned(),
        "--mtp-depth".to_owned(),
        cfg.tensa_mtp_depth.clamp(1, 3).to_string(),
        "--ple-resident".to_owned(),
        if cfg.tensa_ple_resident { "on" } else { "off" }.to_owned(),
    ];
    if !cfg.model_id.trim().is_empty() {
        args.push("--model-id".to_owned());
        args.push(cfg.model_id.trim().to_owned());
    }
    if let Some(model_dir) = cfg.model_path.clone().filter(|s| !s.is_empty()) {
        if Path::new(&model_dir).exists() {
            args.push("--model-dir".to_owned());
            args.push(model_dir);
        }
    }
    if cfg.no_vision {
        args.push("--no-vision".to_owned());
    }
    if cfg.offline {
        args.push("--offline".to_owned());
    }
    if !cfg.lazy_load {
        args.push("--preload".to_owned());
    }
    if !cfg.tensa_profile.is_empty() {
        args.push("--profile".to_owned());
        args.push(cfg.tensa_profile.clone());
    }
    if !cfg.tensa_dense_bits.is_empty() {
        args.push("--dense-bits".to_owned());
        args.push(cfg.tensa_dense_bits.clone());
    }
    if cfg.max_concurrency > 0 {
        args.push("--max-concurrency".to_owned());
        args.push(cfg.max_concurrency.to_string());
    }
    if cfg.max_context > 0 {
        args.push("--max-context".to_owned());
        args.push(cfg.max_context.to_string());
    }
    if cfg.memory_budget_gib > 0 {
        args.push("--memory-budget-gib".to_owned());
        args.push(cfg.memory_budget_gib.to_string());
    }

    let mut cmd = Command::new(&bin);
    cmd.args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("TENSAMO_API_KEY", token)
        .process_group(0);

    apply_hub_env(&mut cmd, "Tensa", &cfg.download_source, &cfg.custom_mirror_url)?;

    spawn_child_process(cmd, gen_id)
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
            if host == "127.0.0.1" || host == "localhost" || host == "::1" {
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

/// Injects unified `HF_ENDPOINT` environment variables for Tensa.
/// When ModelScope is selected, routes traffic through Tensamo's local loopback
/// HF-to-ModelScope adapter so Tensa needs no ModelScope-specific patches.
fn apply_hub_env(
    cmd: &mut Command,
    engine_label: &str,
    source: &str,
    custom_mirror: &str,
) -> Result<(), String> {
    let mode = source.trim().to_ascii_lowercase();
    match mode.as_str() {
        "huggingface" | "hf" => {
            cmd.env("HF_ENDPOINT", "https://huggingface.co");
            push_log(&format!(
                "Hub · {engine_label} using Hugging Face (https://huggingface.co)"
            ));
            Ok(())
        }
        "custom" => {
            let url = validate_mirror_url(custom_mirror)?;
            if is_modelscope_url(&url) {
                let adapter = modelscope_proxy::ensure_started(runtime().handle())?;
                inject_loopback_hf_env(cmd, &adapter);
                push_log(&format!(
                    "Hub · {engine_label} using ModelScope mirror via local HF adapter ({adapter})"
                ));
            } else {
                cmd.env("HF_ENDPOINT", &url).env("HF_HUB_DISABLE_XET", "1");
                push_log(&format!(
                    "Hub · {engine_label} using custom HF mirror ({url})"
                ));
            }
            Ok(())
        }
        _ => {
            let adapter = modelscope_proxy::ensure_started(runtime().handle())?;
            inject_loopback_hf_env(cmd, &adapter);
            push_log(&format!(
                "Hub · {engine_label} using ModelScope mirror via local HF adapter ({adapter})"
            ));
            Ok(())
        }
    }
}

fn inject_loopback_hf_env(cmd: &mut Command, adapter_url: &str) {
    let merged = merged_no_proxy(&["127.0.0.1", "localhost", "::1"]);
    cmd.env("HF_ENDPOINT", adapter_url)
        .env("HF_HUB_DISABLE_XET", "1")
        .env("NO_PROXY", &merged)
        .env("no_proxy", &merged)
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN");
}

fn merged_no_proxy(required: &[&str]) -> String {
    let existing = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .unwrap_or_default();
    let mut entries: Vec<String> = existing
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    for host in required {
        if !entries.iter().any(|e| e.eq_ignore_ascii_case(host)) {
            entries.push((*host).to_owned());
        }
    }
    entries.join(",")
}

fn spawn_child_process(mut cmd: Command, gen_id: u64) -> Result<(), String> {
    ATEXIT_ONCE.call_once(|| {
        unsafe {
            libc::atexit(cleanup_on_process_exit);
        }
    });

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn tensa process: {e}"))?;
    let pid = child.id();

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    if let Some(out) = stdout {
        spawn_log_reader(Box::new(out), gen_id);
    }
    if let Some(err) = stderr {
        spawn_log_reader(Box::new(err), gen_id);
    }

    {
        let mut guard = state().lock().unwrap();
        if guard.generation != gen_id {
            unsafe {
                libc::killpg(pid as i32, libc::SIGKILL);
            }
            return Ok(());
        }
        ACTIVE_PGID.store(pid as i32, Ordering::SeqCst);
        track_pgid(pid as i32);
        guard.backend = ActiveBackend::ChildProcess { pid };
    }

    std::thread::spawn(move || {
        let status = child.wait();
        let _ = ACTIVE_PGID.compare_exchange(pid as i32, 0, Ordering::SeqCst, Ordering::SeqCst);
        untrack_pgid(pid as i32);
        let (should_mark_offline, exit_err) = {
            let mut guard = state().lock().unwrap();
            if guard.generation != gen_id {
                return;
            }
            guard.backend = ActiveBackend::None;
            guard.registered_models.clear();
            guard.magpie_synced = false;
            guard.magpie_model_slug.clear();
            let mut exit_err = None;
            if guard.stop_requested {
                guard.phase = "stopped".to_owned();
                guard.load_stage.clear();
            } else {
                let exit_status = status.ok();
                let code = exit_status.and_then(|s| s.code());
                let sig = exit_status.and_then(|s| s.signal());
                let msg = if sig == Some(libc::SIGKILL) {
                    "Engine killed by macOS (SIGKILL — likely out of memory). Try Tensa compact profile or lower GPU memory budget.".to_owned()
                } else if let Some(sig) = sig {
                    format!("Engine terminated by signal {sig}")
                } else {
                    format!("Engine exited with code {}", code.unwrap_or(-1))
                };
                guard.phase = "error".to_owned();
                if guard.last_error.is_empty() {
                    guard.last_error = msg.clone();
                }
                exit_err = Some(msg);
            }
            (guard.sync_magpie, exit_err)
        };
        if let Some(msg) = exit_err {
            push_log(&format!("Error · {msg}"));
        }
        if should_mark_offline {
            let _ = magpie::write_runtime_stopped();
            let st = magpie::probe_status("", false);
            if st.plugin_installed && st.plugin_connected {
                let _ = magpie::trigger_sync();
            }
        }
    });

    Ok(())
}

fn spawn_log_reader(pipe: Box<dyn Read + Send>, gen_id: u64) {
    std::thread::spawn(move || {
        for line in BufReader::new(pipe).lines().map_while(Result::ok) {
            push_log(&line);
            handle_engine_line(&line, gen_id);
        }
    });
}

fn parse_models_array(v: &serde_json::Value) -> Option<Vec<String>> {
    let arr = v.get("models")?.as_array()?;
    let list: Vec<String> = arr
        .iter()
        .filter_map(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    Some(list)
}

fn handle_engine_line(line: &str, gen_id: u64) {
    let mut became_ready = false;
    {
        let Ok(mut guard) = state().lock() else {
            return;
        };
        if guard.generation != gen_id {
            return;
        }

        if line.starts_with('{') {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                match v.get("event").and_then(|e| e.as_str()) {
                    Some("downloading") => {
                        let file = v.get("file").and_then(|x| x.as_str()).unwrap_or("weights");
                        let idx = v.get("fileIndex").and_then(|x| x.as_u64()).unwrap_or(1);
                        let total = v.get("totalFiles").and_then(|x| x.as_u64()).unwrap_or(1).max(1);
                        let done = v.get("downloadedBytes").and_then(|x| x.as_u64()).unwrap_or(0);
                        let expected = v.get("totalBytes").and_then(|x| x.as_u64()).unwrap_or(0);
                        if expected > 0 {
                            let frac = (done as f64 / expected as f64).clamp(0.0, 1.0);
                            guard.load_stage = format!(
                                "Downloading {file} ({idx}/{total} · {}%)",
                                (frac * 100.0).round() as u32
                            );
                            guard.load_progress = 0.1 + frac * 0.35;
                        } else {
                            guard.load_stage = format!("Downloading {file} ({idx}/{total})…");
                            guard.load_progress = 0.25;
                        }
                    }
                    Some("listening") => {
                        if let Some(list) = parse_models_array(&v) {
                            guard.registered_models = list;
                        }
                        guard.load_progress = 0.4;
                    }
                    Some("loading") => {
                        guard.load_stage = "Loading model weights onto Metal…".to_owned();
                        guard.load_progress = 0.55;
                    }
                    Some("ready") => {
                        if let Some(list) = parse_models_array(&v) {
                            guard.registered_models = list;
                        }
                        guard.phase = "ready".to_owned();
                        guard.load_stage = "Ready".to_owned();
                        guard.load_progress = 1.0;
                        became_ready = true;
                    }
                    Some("error") => {
                        guard.phase = "error".to_owned();
                        if let Some(msg) = v.get("message").and_then(|m| m.as_str()) {
                            guard.last_error = msg.to_owned();
                        }
                    }
                    _ => {}
                }
            }
        } else if line.contains(" ERROR ") {
            guard.last_error = line.trim().to_owned();
        }
    }

    if became_ready {
        spawn_magpie_sync_on_ready(gen_id);
    }
}

pub fn stop_engine(force: bool) -> Result<SupervisorSnapshot, String> {
    let (backend, should_offline) = {
        let mut guard = state().lock().unwrap();
        let was_active = !matches!(guard.backend, ActiveBackend::None);
        let sync = guard.sync_magpie && (was_active || guard.magpie_synced);
        guard.stop_requested = true;
        guard.generation += 1;
        guard.phase = "stopped".to_owned();
        guard.registered_models.clear();
        guard.internal_port = 0;
        guard.internal_token.clear();
        guard.load_stage.clear();
        guard.load_progress = 0.0;
        guard.magpie_synced = false;
        guard.magpie_model_slug.clear();
        guard.magpie_error.clear();
        (std::mem::replace(&mut guard.backend, ActiveBackend::None), sync)
    };

    match backend {
        ActiveBackend::None => {}
        ActiveBackend::ChildProcess { pid } => {
            let pgid = pid as i32;
            let sig = if force { libc::SIGKILL } else { libc::SIGTERM };
            let grace = if force {
                Duration::ZERO
            } else {
                Duration::from_secs(3)
            };
            std::thread::spawn(move || {
                terminate_pgid_blocking(pgid, sig, grace);
                let _ = ACTIVE_PGID.compare_exchange(pgid, 0, Ordering::SeqCst, Ordering::SeqCst);
                untrack_pgid(pgid);
            });
        }
    }

    if should_offline {
        if let Err(err) = magpie::write_runtime_stopped() {
            push_log(&format!("Magpie · failed to mark runtime.json stopped: {err}"));
        } else {
            push_log("Magpie · runtime.json marked stopped");
        }
        std::thread::spawn(|| {
            let st = magpie::probe_status("", false);
            if st.plugin_installed && st.plugin_connected {
                let _ = magpie::trigger_sync();
            }
        });
    }

    Ok(get_snapshot())
}

/// Synchronously terminates the active Tensa daemon and any in-flight stopping process groups,
/// waiting up to `timeout_ms` for graceful shutdown before escalating to `SIGKILL`.
pub fn shutdown_blocking(timeout_ms: u32) -> SupervisorSnapshot {
    let (targets, should_offline) = {
        let mut guard = state().lock().unwrap();
        let was_active = !matches!(guard.backend, ActiveBackend::None);
        let sync = guard.sync_magpie && (was_active || guard.magpie_synced);
        guard.stop_requested = true;
        guard.generation += 1;
        guard.phase = "stopped".to_owned();
        guard.registered_models.clear();
        guard.internal_port = 0;
        guard.internal_token.clear();
        guard.load_stage.clear();
        guard.load_progress = 0.0;
        guard.magpie_synced = false;
        guard.magpie_model_slug.clear();
        guard.magpie_error.clear();

        let mut list: Vec<i32> = Vec::new();
        if let ActiveBackend::ChildProcess { pid } =
            std::mem::replace(&mut guard.backend, ActiveBackend::None)
        {
            list.push(pid as i32);
        }
        if let Ok(mut pgids) = live_pgids().lock() {
            for pgid in pgids.drain(..) {
                if pgid > 0 && !list.contains(&pgid) {
                    list.push(pgid);
                }
            }
        }
        ACTIVE_PGID.store(0, Ordering::SeqCst);
        (list, sync)
    };

    let grace = Duration::from_millis(u64::from(timeout_ms));
    for pgid in targets {
        terminate_pgid_blocking(pgid, libc::SIGTERM, grace);
    }

    if should_offline {
        let _ = magpie::write_runtime_stopped();
        let st = magpie::probe_status("", false);
        if st.plugin_installed && st.plugin_connected {
            magpie::spawn_detached_sync();
        }
    }

    get_snapshot()
}

fn is_tensa_host_stale(bin: &Path) -> bool {
    let Ok(bin_mtime) = std::fs::metadata(bin).and_then(|m| m.modified()) else {
        return false;
    };
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let sources = [
        manifest_root.join("engines/tensa-host/Cargo.toml"),
        manifest_root.join("engines/tensa-host/Cargo.lock"),
        manifest_root.join("engines/tensa-host/src/main.rs"),
        manifest_root.join("engines/tensa-host/src/hub.rs"),
    ];
    sources.iter().any(|src| {
        std::fs::metadata(src)
            .and_then(|m| m.modified())
            .is_ok_and(|src_mtime| src_mtime > bin_mtime)
    })
}

fn find_tensa_host_binary() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            candidates.push(macos_dir.join("../Resources/engines/tensamo-tensa-host"));
            candidates.push(macos_dir.join("tensamo-tensa-host"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("engines/bin/tensamo-tensa-host"));
        candidates.push(cwd.join("engines/tensa-host/target/release/tensamo-tensa-host"));
    }
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    candidates.push(manifest_root.join("engines/bin/tensamo-tensa-host"));
    candidates.push(manifest_root.join("engines/tensa-host/target/release/tensamo-tensa-host"));
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".cargo/targets/shared-deps/release/tensamo-tensa-host"),
        );
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn tensamo_data_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join("Library/Application Support/dev.tensamo.app")
    } else {
        PathBuf::from("/tmp/tensamo")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shutdown_blocking_terminates_stubborn_process_group() {
        let child = Command::new("/bin/sh")
            .args(["-c", "trap \"\" TERM; sleep 60 & wait"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()
            .expect("spawn stubborn shell");
        let pgid = child.id() as i32;
        std::thread::sleep(Duration::from_millis(80));
        assert!(is_pgid_alive(pgid));

        terminate_pgid_blocking(pgid, libc::SIGTERM, Duration::from_millis(200));
        assert!(!is_pgid_alive(pgid));
    }
}
