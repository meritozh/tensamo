//! Process-global supervisor for Tensa (library host) and Splash (bundled runtime).
//!
//! All engines bind strictly to `127.0.0.1:<ephemeral>` with a fresh per-session
//! internal Bearer token and auto-register with Magpie as the sole unified API.

use std::{
    collections::VecDeque,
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

use crate::{magpie, modelscope_proxy};

const MAX_LOGS: usize = 400;

/// Availability status of real bundled/linked engine runtimes on disk.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct EngineAvailability {
    pub tensa_ready: bool,
    pub tensa_path: String,
    pub tensa_version: String,
    pub tensa_note: String,
    pub splash_ready: bool,
    pub splash_path: String,
    pub splash_version: String,
    pub splash_note: String,
}

/// Unified launch configuration passed from TSX to the Rust supervisor.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct EngineStartConfig {
    /// `"tensa"` or `"splash"`.
    pub engine: String,
    /// When `true`, automatically registers/updates the `tensamo` provider in Magpie.
    pub sync_magpie: bool,
    /// Model ID (e.g. `"unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M"` or local ID).
    pub model_id: String,
    /// Display name of the model (recorded in `runtime.json` for Magpie).
    pub model_name: String,
    /// Variant / quantization label (recorded in `runtime.json` for Magpie).
    pub model_variant: String,
    /// Whether the model supports vision/image inputs.
    pub has_vision: bool,
    /// Optional local snapshot/checkpoint path.
    pub model_path: Option<String>,
    /// Max context tokens (`0` = engine auto).
    pub max_context: u32,
    /// Effective context tokens advertised to Magpie.
    pub effective_context: u32,
    /// Idle unload TTL in seconds (`0` = keep loaded / disable auto-unload).
    pub idle_release_s: u32,
    /// When `true`, start in standby (0 GB GPU memory) and auto-load weights on the first request.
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

    // --- Tensa-specific performance knobs ---
    pub tensa_profile: String,
    pub tensa_mtp: bool,
    pub tensa_mtp_depth: u32,
    pub tensa_dense_bits: String,
    pub tensa_ple_resident: bool,

    // --- Splash-specific performance knobs ---
    pub splash_kv_format: String,
    pub splash_state_format: String,
    pub splash_weights: String,
    pub splash_ple_memory: String,
    pub splash_ple_file_cache: String,
    pub splash_expert_memory: String,
    pub splash_disable_ane: bool,
    pub splash_persistent_cache: bool,
    pub splash_gpu_share: u32,
}

/// Snapshot of the supervised engine state.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct SupervisorSnapshot {
    /// `"stopped" | "loading" | "ready" | "stopping" | "error"`.
    pub phase: String,
    pub engine: String,
    pub model_id: String,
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
    ChildProcess { pid: u32, engine: String },
}

struct SupervisorState {
    phase: String,
    engine: String,
    model_id: String,
    model_name: String,
    model_variant: String,
    has_vision: bool,
    sync_magpie: bool,
    internal_port: u32,
    internal_token: String,
    effective_context: u32,
    lazy_load: bool,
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
            engine: "splash".to_owned(),
            model_id: String::new(),
            model_name: String::new(),
            model_variant: String::new(),
            has_vision: false,
            sync_magpie: true,
            internal_port: 0,
            internal_token: String::new(),
            effective_context: 131_072,
            lazy_load: true,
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
static LIVE_PGIDS: OnceLock<Mutex<Vec<(i32, String)>>> = OnceLock::new();
static ATEXIT_ONCE: Once = Once::new();

fn live_pgids() -> &'static Mutex<Vec<(i32, String)>> {
    LIVE_PGIDS.get_or_init(|| Mutex::new(Vec::new()))
}

fn track_pgid(pgid: i32, engine: &str) {
    if pgid <= 0 {
        return;
    }
    if let Ok(mut guard) = live_pgids().lock() {
        if !guard.iter().any(|(id, _)| *id == pgid) {
            guard.push((pgid, engine.to_owned()));
        }
    }
}

fn untrack_pgid(pgid: i32) {
    if let Ok(mut guard) = live_pgids().lock() {
        guard.retain(|(id, _)| *id != pgid);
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
            let remaining: Vec<(i32, String)> = guard.drain(..).collect();
            drop(guard);
            for (pgid, _eng) in remaining {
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
    let splash_dir = find_splash_bundle_dir();

    let (tensa_ready, tensa_path, tensa_version, tensa_note) = match tensa_bin {
        Some(p) => {
            let note = if is_tensa_host_stale(&p) {
                "Binary is older than engines/tensa-host/src — run ./scripts/build-engines.sh to rebuild.".to_owned()
            } else {
                "Linked directly against meritozh/tensa (dev) crates.".to_owned()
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

    let (splash_ready, splash_path, splash_version, splash_note) = match splash_dir {
        Some((p, ver, kind)) => (
            true,
            p.display().to_string(),
            ver,
            format!("Using {kind} Splash runtime (zero external CLI required)."),
        ),
        None => (
            false,
            String::new(),
            "1.8.2".to_owned(),
            "Not bundled yet — run `scripts/bundle-splash.sh` to embed Splash into the app bundle.".to_owned(),
        ),
    };

    EngineAvailability {
        tensa_ready,
        tensa_path,
        tensa_version,
        tensa_note,
        splash_ready,
        splash_path,
        splash_version,
        splash_note,
    }
}

pub fn get_snapshot() -> SupervisorSnapshot {
    let guard = state().lock().unwrap();
    let pid = match &guard.backend {
        ActiveBackend::ChildProcess { pid, .. } => *pid,
        ActiveBackend::None => 0,
    };
    SupervisorSnapshot {
        phase: guard.phase.clone(),
        engine: guard.engine.clone(),
        model_id: guard.model_id.clone(),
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

fn current_model_info(guard: &SupervisorState) -> magpie::RuntimeModelInfo {
    magpie::RuntimeModelInfo {
        id: guard.model_id.clone(),
        name: guard.model_name.clone(),
        variant: guard.model_variant.clone(),
        context: guard.effective_context,
        has_vision: guard.has_vision,
        reasoning: false,
    }
}

fn backend_pid(guard: &SupervisorState) -> u32 {
    match &guard.backend {
        ActiveBackend::ChildProcess { pid, .. } => *pid,
        ActiveBackend::None => 0,
    }
}

/// Triggers a manual re-sync of the running engine into Magpie via `runtime.json`.
pub fn resync_magpie_now() -> Result<String, String> {
    let (ready, port, engine, engine_pid, token, model) = {
        let guard = state().lock().unwrap();
        (
            guard.phase == "ready",
            guard.internal_port,
            guard.engine.clone(),
            backend_pid(&guard),
            guard.internal_token.clone(),
            current_model_info(&guard),
        )
    };
    if !ready || port == 0 {
        return Err("Engine is not ready yet".to_owned());
    }
    magpie::write_runtime_ready(port, &engine, engine_pid, &token, &model)?;
    let st = magpie::probe_status(&model.id, true);
    if !st.plugin_installed || !st.plugin_connected {
        let mut guard = state().lock().unwrap();
        guard.magpie_synced = false;
        guard.magpie_model_slug.clear();
        guard.magpie_error = "Install the Magpie plugin first".to_owned();
        return Err(guard.magpie_error.clone());
    }
    match magpie::trigger_sync() {
        Ok(()) => {
            let slug = format!("{}/{}", magpie::PROVIDER_ID, model.id);
            let mut guard = state().lock().unwrap();
            guard.magpie_synced = true;
            guard.magpie_model_slug = slug.clone();
            guard.magpie_error.clear();
            drop(guard);
            push_log(&format!("Magpie · plugin synced as {slug}"));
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
    let (ready, should_sync, port, engine, engine_pid, token, model) = {
        let guard = state().lock().unwrap();
        (
            guard.phase == "ready",
            guard.sync_magpie,
            guard.internal_port,
            guard.engine.clone(),
            backend_pid(&guard),
            guard.internal_token.clone(),
            current_model_info(&guard),
        )
    };
    if !ready || !should_sync || port == 0 {
        return;
    }
    if magpie::write_runtime_ready(port, &engine, engine_pid, &token, &model).is_ok() {
        let _ = magpie::trigger_sync();
        let slug = format!("{}/{}", magpie::PROVIDER_ID, model.id);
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
        let (should_write, port, engine, engine_pid, token, model) = {
            let guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.stop_requested {
                return;
            }
            (
                guard.sync_magpie || magpie::has_explicit_state_dir(),
                guard.internal_port,
                guard.engine.clone(),
                backend_pid(&guard),
                guard.internal_token.clone(),
                current_model_info(&guard),
            )
        };
        if !should_write || port == 0 {
            return;
        }
        if let Err(err) = magpie::write_runtime_ready(port, &engine, engine_pid, &token, &model) {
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
        let st = magpie::probe_status(&model.id, true);
        if !st.plugin_installed || !st.plugin_connected {
            let mut guard = state().lock().unwrap();
            if guard.generation != gen_id {
                return;
            }
            guard.magpie_synced = false;
            guard.magpie_model_slug.clear();
            guard.magpie_error.clear();
            drop(guard);
            push_log("Magpie · runtime.json updated (install Magpie plugin to expose tensamo/*)");
            return;
        }
        match magpie::trigger_sync() {
            Ok(()) => {
                let slug = format!("{}/{}", magpie::PROVIDER_ID, model.id);
                let mut guard = state().lock().unwrap();
                if guard.generation != gen_id {
                    return;
                }
                guard.magpie_synced = true;
                guard.magpie_model_slug = slug.clone();
                guard.magpie_error.clear();
                drop(guard);
                push_log(&format!("Magpie · plugin synced as {slug}"));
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
        guard.engine = cfg.engine.clone();
        guard.model_id = cfg.model_id.clone();
        guard.model_name = cfg.model_name.clone();
        guard.model_variant = cfg.model_variant.clone();
        guard.has_vision = cfg.has_vision;
        guard.sync_magpie = cfg.sync_magpie;
        guard.internal_port = port as u32;
        guard.internal_token = token.clone();
        guard.effective_context = effective_ctx;
        guard.lazy_load = cfg.lazy_load;
        guard.load_stage = "Initializing engine…".to_owned();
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

    if cfg.engine == "tensa" {
        start_real_tensa(cfg, port, token, gen_id)?;
    } else {
        start_real_splash(cfg, port, token, gen_id)?;
    }

    Ok(get_snapshot())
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
            "Warning · tensamo-tensa-host binary is older than engines/tensa-host/src — run ./scripts/build-engines.sh to apply latest fixes.",
        );
    }

    let data_dir = tensamo_data_dir().join("tensa");
    let _ = std::fs::create_dir_all(&data_dir);

    let mut args = vec![
        "serve".to_owned(),
        "--bind".to_owned(),
        format!("127.0.0.1:{port}"),
        "--model-id".to_owned(),
        cfg.model_id.clone(),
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

    spawn_child_process(cmd, "tensa", gen_id)
}

fn start_real_splash(
    cfg: EngineStartConfig,
    port: u16,
    token: String,
    gen_id: u64,
) -> Result<(), String> {
    let Some((libexec, _, _)) = find_splash_bundle_dir() else {
        return Err(
            "Bundled Splash runtime not found. Run `scripts/bundle-splash.sh` to embed Splash into Tensamo."
                .to_owned(),
        );
    };

    let python = libexec.join("python/bin/python3");
    let launcher = libexec.join("install/launcher.py");
    let mut args = vec![
        "-s".to_owned(),
        "-u".to_owned(),
        launcher.display().to_string(),
        "serve".to_owned(),
        "--model".to_owned(),
        cfg.model_id.clone(),
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        port.to_string(),
    ];

    if let Some(dir) = cfg.model_path.clone().filter(|s| !s.is_empty()) {
        if Path::new(&dir).exists() {
            args.push("--model-dir".to_owned());
            args.push(dir);
        }
    }
    if cfg.offline {
        args.push("--offline".to_owned());
    }
    if cfg.no_vision {
        args.push("--language-only".to_owned());
    }
    args.push("--idle-release".to_owned());
    if cfg.idle_release_s == 0 {
        args.push("off".to_owned());
    } else {
        args.push(format!("{}s", cfg.idle_release_s));
    }
    args.push("--shutdown-timeout".to_owned());
    args.push("2".to_owned());
    if cfg.max_context > 0 {
        args.push("--max-context".to_owned());
        if cfg.max_context % 1024 == 0 {
            args.push(format!("{}K", cfg.max_context / 1024));
        } else {
            args.push(cfg.max_context.to_string());
        }
    }
    if cfg.memory_budget_gib > 0 {
        args.push("--max-memory".to_owned());
        args.push(format!("{}G", cfg.memory_budget_gib));
    }
    if !cfg.splash_kv_format.is_empty() {
        args.push("--kv-format".to_owned());
        args.push(cfg.splash_kv_format.clone());
    }
    if !cfg.splash_state_format.is_empty() {
        args.push("--state-format".to_owned());
        args.push(cfg.splash_state_format.clone());
    }
    if !cfg.splash_weights.is_empty() {
        args.push("--weights".to_owned());
        args.push(cfg.splash_weights.clone());
    }
    if !cfg.splash_ple_memory.is_empty() {
        args.push("--ple-memory".to_owned());
        args.push(cfg.splash_ple_memory.clone());
    }
    if !cfg.splash_ple_file_cache.is_empty() {
        args.push("--ple-file-cache".to_owned());
        args.push(cfg.splash_ple_file_cache.clone());
    }
    if !cfg.splash_expert_memory.is_empty() {
        args.push("--expert-memory".to_owned());
        args.push(cfg.splash_expert_memory.clone());
    }
    if cfg.splash_disable_ane {
        args.push("--disable-ane".to_owned());
    }
    if cfg.splash_persistent_cache {
        args.push("--persistent-cache".to_owned());
    }
    if cfg.max_concurrency > 0 {
        args.push("--max-concurrent-requests".to_owned());
        args.push(cfg.max_concurrency.clamp(1, 8).to_string());
    }
    if cfg.splash_gpu_share >= 50 && cfg.splash_gpu_share <= 100 {
        args.push("--gpu-share".to_owned());
        args.push(cfg.splash_gpu_share.to_string());
    }

    let mut cmd = Command::new(&python);
    cmd.args(&args)
        .current_dir(&libexec)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("SPLASH_APP_PID", std::process::id().to_string())
        .env("SPLASH_API_KEY", token)
        .env_remove("SPLASH_PORT")
        .process_group(0);

    apply_hub_env(&mut cmd, "Splash", &cfg.download_source, &cfg.custom_mirror_url)?;

    spawn_child_process(cmd, "splash", gen_id)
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

/// Injects unified `HF_ENDPOINT` environment variables for both Splash and Tensa.
/// When ModelScope is selected, routes traffic through Tensamo's local loopback
/// HF-to-ModelScope adapter so neither engine needs ModelScope-specific patches.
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

fn spawn_child_process(mut cmd: Command, engine: &str, gen_id: u64) -> Result<(), String> {
    ATEXIT_ONCE.call_once(|| {
        unsafe {
            libc::atexit(cleanup_on_process_exit);
        }
    });

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn {engine} process: {e}"))?;
    let pid = child.id();

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let eng_out = engine.to_owned();
    let eng_err = engine.to_owned();

    if let Some(out) = stdout {
        spawn_log_reader(Box::new(out), eng_out, gen_id);
    }
    if let Some(err) = stderr {
        spawn_log_reader(Box::new(err), eng_err, gen_id);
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
        track_pgid(pid as i32, engine);
        guard.backend = ActiveBackend::ChildProcess {
            pid,
            engine: engine.to_owned(),
        };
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
                    "Engine killed by macOS (SIGKILL — likely out of memory). Try Tensa compact profile or switch engine to Splash.".to_owned()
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

fn spawn_log_reader(pipe: Box<dyn Read + Send>, engine: String, gen_id: u64) {
    std::thread::spawn(move || {
        for line in BufReader::new(pipe).lines().map_while(Result::ok) {
            push_log(&line);
            handle_engine_line(&engine, &line, gen_id);
        }
    });
}

fn handle_engine_line(engine: &str, line: &str, gen_id: u64) {
    let mut became_ready = false;
    {
        let Ok(mut guard) = state().lock() else {
            return;
        };
        if guard.generation != gen_id {
            return;
        }

        if engine == "tensa" && line.starts_with('{') {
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
                    Some("loading") => {
                        guard.load_stage = "Loading model weights onto Metal…".to_owned();
                        guard.load_progress = 0.45;
                    }
                    Some("ready") => {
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
        } else if line.contains("Ready ·") {
            guard.phase = "ready".to_owned();
            guard.load_stage = "Ready".to_owned();
            guard.load_progress = 1.0;
            became_ready = true;
        } else if line.starts_with("Downloading ") || line.starts_with("Fetching ") {
            guard.load_stage = line.to_owned();
            guard.load_progress = 0.30;
        } else if line.contains("Weights loaded") {
            guard.load_stage = line.to_owned();
            guard.load_progress = 0.55;
        } else if line.contains("Warming up ·") {
            guard.load_stage = line.to_owned();
            guard.load_progress = 0.80;
        } else if line.contains("Error ·") || line.starts_with("error:") {
            guard.last_error = line.to_owned();
        } else if engine == "tensa" && line.contains(" ERROR ") {
            guard.last_error = line.trim().to_owned();
        }
    }

    if became_ready {
        spawn_magpie_sync_on_ready(gen_id);
        // If Splash started with lazy_load enabled, release warmed weights right after Ready
        // so it sits at 0 GB GPU memory until the first incoming request restores them.
        let splash_lazy = {
            let guard = state().lock().unwrap();
            guard.generation == gen_id
                && guard.engine == "splash"
                && guard.lazy_load
                && guard.internal_port > 0
        };
        if splash_lazy {
            let (port, token) = {
                let guard = state().lock().unwrap();
                (guard.internal_port, guard.internal_token.clone())
            };
            runtime().spawn(async move {
                let _ = release_splash_weights(port, &token).await;
            });
        }
    }
}

async fn release_splash_weights(port: u32, token: &str) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt;
    let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port as u16)).await?;
    let req = format!(
        "POST /v1/memory/release HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
    );
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}

pub fn stop_engine(force: bool) -> Result<SupervisorSnapshot, String> {
    let (backend, should_offline) = {
        let mut guard = state().lock().unwrap();
        let was_active = !matches!(guard.backend, ActiveBackend::None);
        let sync = guard.sync_magpie && (was_active || guard.magpie_synced);
        guard.stop_requested = true;
        guard.generation += 1;
        guard.phase = "stopped".to_owned();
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
        ActiveBackend::ChildProcess { pid, engine } => {
            let pgid = pid as i32;
            let sig = if force {
                libc::SIGKILL
            } else if engine == "splash" {
                libc::SIGINT
            } else {
                libc::SIGTERM
            };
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

/// Synchronously terminates the active engine and any in-flight stopping process groups,
/// waiting up to `timeout_ms` for graceful shutdown before escalating to `SIGKILL`.
pub fn shutdown_blocking(timeout_ms: u32) -> SupervisorSnapshot {
    let (targets, should_offline) = {
        let mut guard = state().lock().unwrap();
        let was_active = !matches!(guard.backend, ActiveBackend::None);
        let sync = guard.sync_magpie && (was_active || guard.magpie_synced);
        guard.stop_requested = true;
        guard.generation += 1;
        guard.phase = "stopped".to_owned();
        guard.internal_port = 0;
        guard.internal_token.clear();
        guard.load_stage.clear();
        guard.load_progress = 0.0;
        guard.magpie_synced = false;
        guard.magpie_model_slug.clear();
        guard.magpie_error.clear();

        let mut list: Vec<(i32, String)> = Vec::new();
        if let ActiveBackend::ChildProcess { pid, engine } =
            std::mem::replace(&mut guard.backend, ActiveBackend::None)
        {
            list.push((pid as i32, engine));
        }
        if let Ok(mut pgids) = live_pgids().lock() {
            for (pgid, engine) in pgids.drain(..) {
                if pgid > 0 && !list.iter().any(|(existing, _)| *existing == pgid) {
                    list.push((pgid, engine));
                }
            }
        }
        ACTIVE_PGID.store(0, Ordering::SeqCst);
        (list, sync)
    };

    let grace = Duration::from_millis(u64::from(timeout_ms));
    for (pgid, engine) in targets {
        let sig = if engine == "splash" {
            libc::SIGINT
        } else {
            libc::SIGTERM
        };
        terminate_pgid_blocking(pgid, sig, grace);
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

fn find_splash_bundle_dir() -> Option<(PathBuf, String, &'static str)> {
    let mut candidates: Vec<(PathBuf, &'static str)> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            candidates.push((macos_dir.join("../Resources/engines/splash"), "bundled"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push((cwd.join("engines/splash-bundle"), "bundled"));
    }
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    candidates.push((manifest_root.join("engines/splash-bundle"), "bundled"));
    for (dir, kind) in candidates {
        if dir.join("python/bin/python3").is_file() && dir.join("install/launcher.py").is_file() {
            let ver = read_splash_version(&dir).unwrap_or_else(|| "1.8.2".to_owned());
            return Some((dir, ver, kind));
        }
    }
    None
}

fn read_splash_version(dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(dir.join("release.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    v.get("version").and_then(|x| x.as_str()).map(|s| s.to_owned())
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
