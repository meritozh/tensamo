//! Process-global supervisor for Tensa (library host), Splash (bundled runtime),
//! and the built-in simulated engine server.

use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, Read},
    net::TcpListener,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use nsh_core::prelude::*;

use crate::{
    hardware::probe_profile,
    mock_server::{RunningMockServer, SimTuningParams, build_sim_config, spawn_mock_server},
};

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
    /// When `true`, runs the built-in local HTTP simulator for this engine.
    pub simulated: bool,
    /// Model ID (e.g. `"unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M"` or local ID).
    pub model_id: String,
    /// Optional local snapshot/checkpoint path.
    pub model_path: Option<String>,
    /// Bind host (`"127.0.0.1"` or `"0.0.0.0"`).
    pub host: String,
    /// TCP port.
    pub port: u32,
    /// Max context tokens (`0` = engine auto).
    pub max_context: u32,
    /// Idle unload seconds (`0` = never unload).
    pub idle_release_s: u32,
    /// Disable vision projector when true.
    pub no_vision: bool,
    /// Start in offline mode (no Hugging Face requests on start).
    pub offline: bool,
    /// Optional API key (passed via env only, never argv).
    pub api_key: Option<String>,
    /// Allowed Host headers (Splash tunnel support).
    pub allowed_hosts: Vec<String>,
    /// Max concurrent request lanes.
    pub max_concurrency: u32,
    /// Optional GPU memory budget in GiB (`0` = auto).
    pub memory_budget_gib: u32,

    // --- Tensa-specific performance knobs ---
    /// Tensa profile: `"native" | "balanced" | "fast" | "compact"`.
    pub tensa_profile: String,
    /// Enable Lightning MTP speculative decoding.
    pub tensa_mtp: bool,
    /// MTP draft depth K (1..3).
    pub tensa_mtp_depth: u32,
    /// Dense weight bits: `"native" | "6" | "4"`.
    pub tensa_dense_bits: String,
    /// Keep PLE table resident in GPU memory.
    pub tensa_ple_resident: bool,

    // --- Splash-specific performance knobs ---
    /// KV cache format: `"int8" | "nvfp4" | "bf16"`.
    pub splash_kv_format: String,
    /// Recurrent state format: `"bf16" | "fp32"`.
    pub splash_state_format: String,
    /// Weight precision policy: `"original" | "auto"`.
    pub splash_weights: String,
    /// PLE memory policy: `"auto" | "off"`.
    pub splash_ple_memory: String,
    /// PLE file cache: `"auto" | "on" | "off"`.
    pub splash_ple_file_cache: String,
    /// Expert memory policy: `"auto" | "off"`.
    pub splash_expert_memory: String,
    /// Disable Apple Neural Engine prefill split.
    pub splash_disable_ane: bool,
    /// Keep SSD prefix cache across restarts.
    pub splash_persistent_cache: bool,
    /// GPU duty cycle share (50..100).
    pub splash_gpu_share: u32,
}

/// Snapshot of the supervised engine state.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct SupervisorSnapshot {
    /// `"stopped" | "loading" | "ready" | "stopping" | "error"`.
    pub phase: String,
    pub engine: String,
    pub model_id: String,
    pub simulated: bool,
    pub host: String,
    pub port: u32,
    pub pid: u32,
    pub load_stage: String,
    pub load_progress: f64,
    pub started_at_ms: f64,
    pub last_error: String,
    pub log_count: u32,
}

/// Result of checking port availability.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct PortCheckResult {
    pub port: u32,
    pub available: bool,
    pub suggested_port: u32,
}

enum ActiveBackend {
    None,
    ChildProcess { pid: u32, engine: String },
    Mock(Arc<RunningMockServer>),
}

struct SupervisorState {
    phase: String,
    engine: String,
    model_id: String,
    simulated: bool,
    host: String,
    port: u32,
    load_stage: String,
    load_progress: f64,
    started_at_ms: f64,
    last_error: String,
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
            simulated: true,
            host: "127.0.0.1".to_owned(),
            port: 8000,
            load_stage: String::new(),
            load_progress: 0.0,
            started_at_ms: 0.0,
            last_error: String::new(),
            stop_requested: false,
            generation: 0,
            logs: VecDeque::with_capacity(MAX_LOGS),
            backend: ActiveBackend::None,
        }
    }
}

static SUPERVISOR: OnceLock<Mutex<SupervisorState>> = OnceLock::new();
static RUNTIME: OnceLock<tokio::runtime::Runtime> = OnceLock::new();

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

pub fn check_availability() -> EngineAvailability {
    let tensa_bin = find_tensa_host_binary();
    let splash_dir = find_splash_bundle_dir();

    let (tensa_ready, tensa_path, tensa_version, tensa_note) = match tensa_bin {
        Some(p) => (
            true,
            p.display().to_string(),
            "0.1.0 (library host)".to_owned(),
            "Linked directly against tyrchen/tensa crates.".to_owned(),
        ),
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

pub fn probe_port(port: u32) -> PortCheckResult {
    let p = port.clamp(1024, 65535) as u16;
    if is_port_free(p) {
        return PortCheckResult {
            port: p as u32,
            available: true,
            suggested_port: p as u32,
        };
    }
    let mut suggested = p;
    for candidate in (p.saturating_add(1))..=(p.saturating_add(200)) {
        if is_port_free(candidate) {
            suggested = candidate;
            break;
        }
    }
    PortCheckResult {
        port: p as u32,
        available: false,
        suggested_port: suggested as u32,
    }
}

fn is_port_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

pub fn get_snapshot() -> SupervisorSnapshot {
    let guard = state().lock().unwrap();
    let pid = match &guard.backend {
        ActiveBackend::ChildProcess { pid, .. } => *pid,
        ActiveBackend::Mock(_) => std::process::id(),
        ActiveBackend::None => 0,
    };
    SupervisorSnapshot {
        phase: guard.phase.clone(),
        engine: guard.engine.clone(),
        model_id: guard.model_id.clone(),
        simulated: guard.simulated,
        host: guard.host.clone(),
        port: guard.port,
        pid,
        load_stage: guard.load_stage.clone(),
        load_progress: guard.load_progress,
        started_at_ms: guard.started_at_ms,
        last_error: guard.last_error.clone(),
        log_count: guard.logs.len() as u32,
    }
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

pub fn start_engine(cfg: EngineStartConfig) -> Result<SupervisorSnapshot, String> {
    // Stop any previous backend cleanly before starting a new one.
    let _ = stop_engine(false);

    let host = if cfg.host.is_empty() {
        "127.0.0.1".to_owned()
    } else {
        cfg.host.clone()
    };
    let port = if cfg.port == 0 {
        if cfg.engine == "tensa" { 8420 } else { 8000 }
    } else {
        cfg.port
    };
    let port_u16 = port.clamp(1024, 65535) as u16;
    if !is_port_free(port_u16) {
        return Err(format!("Port {port_u16} is already in use by another process"));
    }

    let gen_id = {
        let mut guard = state().lock().unwrap();
        guard.generation += 1;
        guard.phase = "loading".to_owned();
        guard.engine = cfg.engine.clone();
        guard.model_id = cfg.model_id.clone();
        guard.simulated = cfg.simulated;
        guard.host = host.clone();
        guard.port = port;
        guard.load_stage = "Initializing engine…".to_owned();
        guard.load_progress = 0.1;
        guard.started_at_ms = now_ms();
        guard.last_error.clear();
        guard.stop_requested = false;
        guard.logs.clear();
        guard.generation
    };

    if cfg.simulated {
        start_simulated(cfg, host, port_u16, gen_id)?;
    } else if cfg.engine == "tensa" {
        start_real_tensa(cfg, host, port_u16, gen_id)?;
    } else {
        start_real_splash(cfg, host, port_u16, gen_id)?;
    }

    Ok(get_snapshot())
}

fn start_simulated(
    cfg: EngineStartConfig,
    host: String,
    port: u16,
    gen_id: u64,
) -> Result<(), String> {
    let hw = probe_profile();
    let context_tokens = if cfg.max_context > 0 {
        cfg.max_context
    } else {
        131_072
    };
    let tuning = SimTuningParams {
        mtp: cfg.tensa_mtp,
        mtp_depth: cfg.tensa_mtp_depth,
        dense_bits: cfg.tensa_dense_bits.clone(),
        ple_resident: cfg.tensa_ple_resident,
        profile: cfg.tensa_profile.clone(),
        kv_format: cfg.splash_kv_format.clone(),
        state_format: cfg.splash_state_format.clone(),
        ple_memory: cfg.splash_ple_memory.clone(),
        ple_file_cache: cfg.splash_ple_file_cache.clone(),
        weights: cfg.splash_weights.clone(),
        disable_ane: cfg.splash_disable_ane,
    };

    let sim_cfg = build_sim_config(
        &hw,
        &cfg.engine,
        &cfg.model_id,
        &host,
        port,
        context_tokens,
        cfg.idle_release_s as u64,
        cfg.max_concurrency.max(1),
        cfg.api_key.clone().filter(|k| !k.is_empty()),
        &tuning,
    );

    let log_fn: Arc<dyn Fn(&str) + Send + Sync> = Arc::new(|line: &str| {
        push_log(line);
    });

    push_log(&format!(
        "Loading · {} on {} ({}, {} GB/s, {} GPU cores) [Simulated]",
        cfg.model_id, hw.chip_name, hw.metal_version, hw.bandwidth_gbps as u32, hw.gpu_cores
    ));

    let running = spawn_mock_server(runtime().handle(), sim_cfg, log_fn)?;
    {
        let mut guard = state().lock().unwrap();
        if guard.generation != gen_id {
            return Ok(());
        }
        guard.backend = ActiveBackend::Mock(running);
        guard.load_stage = "Loading model weights…".to_owned();
        guard.load_progress = 0.35;
    }

    // Brief staged warmup progression so the Syntha-style loading bar & captions play smoothly.
    let engine_name = cfg.engine.clone();
    runtime().spawn(async move {
        tokio::time::sleep(Duration::from_millis(220)).await;
        {
            let mut guard = state().lock().unwrap();
            if guard.generation != gen_id || guard.stop_requested {
                return;
            }
            guard.load_stage = if engine_name == "tensa" {
                "Compiling Metal 4 NAX kernels…".to_owned()
            } else {
                "Warming up DFlash2 + Metal pipelines · 2 of 4 steps".to_owned()
            };
            guard.load_progress = 0.72;
        }
        push_log("Weights loaded in 0.22 s (simulated).");

        tokio::time::sleep(Duration::from_millis(220)).await;
        let mut guard = state().lock().unwrap();
        if guard.generation != gen_id || guard.stop_requested {
            return;
        }
        guard.phase = "ready".to_owned();
        guard.load_stage = "Ready".to_owned();
        guard.load_progress = 1.0;
    });

    Ok(())
}

fn start_real_tensa(
    cfg: EngineStartConfig,
    host: String,
    port: u16,
    gen_id: u64,
) -> Result<(), String> {
    let Some(bin) = find_tensa_host_binary() else {
        return Err(
            "tensamo-tensa-host binary not found. Install MetalToolchain (`xcodebuild -downloadComponent MetalToolchain`) and run `scripts/build-engines.sh`, or enable Simulated Mode."
                .to_owned(),
        );
    };
    let Some(model_dir) = cfg.model_path.clone().filter(|s| !s.is_empty()) else {
        return Err("Tensa requires a local Qwen4 MLX checkpoint directory.".to_owned());
    };

    let data_dir = tensamo_data_dir().join("tensa");
    let _ = std::fs::create_dir_all(&data_dir);

    let mut args = vec![
        "serve".to_owned(),
        "--bind".to_owned(),
        format!("{host}:{port}"),
        "--model-dir".to_owned(),
        model_dir,
        "--model-id".to_owned(),
        cfg.model_id.clone(),
        "--data-dir".to_owned(),
        data_dir.display().to_string(),
        "--keep-alive-s".to_owned(),
        cfg.idle_release_s.to_string(),
        "--preload".to_owned(),
        "--parent-pid".to_owned(),
        std::process::id().to_string(),
        "--mtp".to_owned(),
        if cfg.tensa_mtp { "on" } else { "off" }.to_owned(),
        "--mtp-depth".to_owned(),
        cfg.tensa_mtp_depth.clamp(1, 3).to_string(),
        "--ple-resident".to_owned(),
        if cfg.tensa_ple_resident { "on" } else { "off" }.to_owned(),
    ];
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
        .process_group(0);

    if let Some(key) = &cfg.api_key {
        if !key.is_empty() {
            cmd.env("TENSAMO_API_KEY", key);
        }
    }

    spawn_child_process(cmd, "tensa", gen_id)
}

fn start_real_splash(
    cfg: EngineStartConfig,
    host: String,
    port: u16,
    gen_id: u64,
) -> Result<(), String> {
    let Some((libexec, _, _)) = find_splash_bundle_dir() else {
        return Err(
            "Bundled Splash runtime not found. Run `scripts/bundle-splash.sh` to embed Splash into Tensamo, or enable Simulated Mode."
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
        host,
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
    for h in &cfg.allowed_hosts {
        if !h.is_empty() {
            args.push("--allowed-host".to_owned());
            args.push(h.clone());
        }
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
        .env_remove("SPLASH_API_KEY")
        .env_remove("SPLASH_PORT")
        .process_group(0);

    if let Some(key) = &cfg.api_key {
        if !key.is_empty() {
            cmd.env("SPLASH_API_KEY", key);
        }
    }

    spawn_child_process(cmd, "splash", gen_id)
}

fn spawn_child_process(mut cmd: Command, engine: &str, gen_id: u64) -> Result<(), String> {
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
        guard.backend = ActiveBackend::ChildProcess {
            pid,
            engine: engine.to_owned(),
        };
    }

    std::thread::spawn(move || {
        let status = child.wait();
        let mut guard = state().lock().unwrap();
        if guard.generation != gen_id {
            return;
        }
        guard.backend = ActiveBackend::None;
        if guard.stop_requested {
            guard.phase = "stopped".to_owned();
            guard.load_stage.clear();
        } else {
            let code = status.ok().and_then(|s| s.code()).unwrap_or(-1);
            guard.phase = "error".to_owned();
            if guard.last_error.is_empty() {
                guard.last_error = format!("Engine exited with code {code}");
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
    let Ok(mut guard) = state().lock() else {
        return;
    };
    if guard.generation != gen_id {
        return;
    }

    // Tensa JSON stdout protocol
    if engine == "tensa" && line.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            match v.get("event").and_then(|e| e.as_str()) {
                Some("loading") => {
                    guard.load_stage = "Loading Qwen4 weights onto Metal…".to_owned();
                    guard.load_progress = 0.45;
                }
                Some("ready") => {
                    guard.phase = "ready".to_owned();
                    guard.load_stage = "Ready".to_owned();
                    guard.load_progress = 1.0;
                }
                Some("error") => {
                    guard.phase = "error".to_owned();
                    if let Some(msg) = v.get("message").and_then(|m| m.as_str()) {
                        guard.last_error = msg.to_owned();
                    }
                }
                _ => {}
            }
            return;
        }
    }

    // Splash console lines
    if line.contains("Ready ·") {
        guard.phase = "ready".to_owned();
        guard.load_stage = "Ready".to_owned();
        guard.load_progress = 1.0;
    } else if line.contains("Weights loaded") {
        guard.load_stage = line.to_owned();
        guard.load_progress = 0.55;
    } else if line.contains("Warming up ·") {
        guard.load_stage = line.to_owned();
        guard.load_progress = 0.80;
    } else if line.contains("Error ·") || line.starts_with("error:") {
        guard.last_error = line.to_owned();
    }
}

pub fn stop_engine(force: bool) -> Result<SupervisorSnapshot, String> {
    let backend = {
        let mut guard = state().lock().unwrap();
        guard.stop_requested = true;
        guard.generation += 1;
        guard.phase = "stopped".to_owned();
        guard.load_stage.clear();
        guard.load_progress = 0.0;
        std::mem::replace(&mut guard.backend, ActiveBackend::None)
    };

    match backend {
        ActiveBackend::None => {}
        ActiveBackend::Mock(server) => {
            if let Ok(mut tx) = server.shutdown_tx.try_lock() {
                if let Some(sender) = tx.take() {
                    let _ = sender.send(());
                }
            }
        }
        ActiveBackend::ChildProcess { pid, engine } => {
            let sig = if force {
                libc::SIGKILL
            } else if engine == "splash" {
                libc::SIGINT
            } else {
                libc::SIGTERM
            };
            unsafe {
                libc::killpg(pid as i32, sig);
            }
            if !force {
                // Ensure cleanup if graceful signal hangs
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_secs(4));
                    unsafe {
                        libc::killpg(pid as i32, libc::SIGKILL);
                    }
                });
            }
        }
    }

    Ok(get_snapshot())
}

pub fn unload_mock_if_active() -> bool {
    let guard = state().lock().unwrap();
    if let ActiveBackend::Mock(server) = &guard.backend {
        server.unload();
        return true;
    }
    false
}

pub fn load_mock_if_active() -> bool {
    let guard = state().lock().unwrap();
    if let ActiveBackend::Mock(server) = &guard.backend {
        server.load();
        return true;
    }
    false
}

fn find_tensa_host_binary() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            // Packaged .app/Contents/Resources/engines/tensamo-tensa-host
            candidates.push(macos_dir.join("../Resources/engines/tensamo-tensa-host"));
            candidates.push(macos_dir.join("tensamo-tensa-host"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("engines/bin/tensamo-tensa-host"));
        candidates.push(cwd.join("engines/tensa-host/target/release/tensamo-tensa-host"));
    }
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
