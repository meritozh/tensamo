//! Built-in local HTTP/1.1 + SSE simulated engine server for Tensa & Splash.
//!
//! Serves real OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`),
//! Anthropic (`/v1/messages`), Tensa (`/v1/runtime/status`, `/v1/runtime/models/unload`,
//! `/v1/runtime/models/load`), and Splash (`/status`, `/metrics`, `/v1/memory/release`,
//! `/v1/gpu-share`, `/health`, `/ready`) endpoints on localhost.

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{Mutex, oneshot},
};

use crate::hardware::HardwareProfile;

/// Physics parameters derived from (hardware, engine, model, tuning flags).
#[derive(Debug, Clone)]
pub struct SimConfig {
    pub engine: String, // "tensa" | "splash"
    pub model_id: String,
    pub host: String,
    pub port: u16,
    pub context_tokens: u32,
    pub memory_budget_bytes: u64,
    pub base_memory_bytes: u64,
    pub disk_cache_bytes: u64,
    pub disk_cache_limit_bytes: u64,
    pub base_decode_tps: f64,
    pub base_prefill_tps: f64,
    pub base_ttft_ms: f64,
    pub draft_acceptance: f64,
    pub idle_release_s: u64,
    pub lazy_load: bool,
    pub max_concurrency: u32,
    pub api_key: Option<String>,
    pub hw: HardwareProfile,
}

#[derive(Debug)]
struct SimMetrics {
    started_at: Instant,
    released: AtomicBool,
    restoring: AtomicBool,
    idle_ttl_s: AtomicU64,
    last_activity_ms: AtomicU64,
    gpu_share: AtomicU64,
    active_requests: AtomicUsize,
    queued_requests: AtomicUsize,
    completed_requests: AtomicU64,
    prompt_tokens_total: AtomicU64,
    output_tokens_total: AtomicU64,
    prefill_wall_ms_total: AtomicU64,
    decode_wall_ms_total: AtomicU64,
    ttft_ms_sum: AtomicU64,
    ttft_samples: AtomicU64,
    last_decode_tps_x10: AtomicU64,
    last_prefill_tps_x10: AtomicU64,
    disk_used_bytes: AtomicU64,
}

pub struct RunningMockServer {
    #[allow(dead_code)]
    pub addr: SocketAddr,
    pub shutdown_tx: Mutex<Option<oneshot::Sender<()>>>,
    metrics: Arc<SimMetrics>,
}

impl SimMetrics {
    fn touch_activity(&self) {
        let now = epoch_ms();
        self.last_activity_ms.store(now, Ordering::Relaxed);
    }

    fn ttl_remaining_seconds(&self) -> Option<u64> {
        let ttl = self.idle_ttl_s.load(Ordering::Relaxed);
        if ttl == 0 || self.released.load(Ordering::Relaxed) {
            return None;
        }
        if self.active_requests.load(Ordering::Relaxed) > 0 {
            return Some(ttl);
        }
        let last = self.last_activity_ms.load(Ordering::Relaxed);
        let elapsed_s = epoch_ms().saturating_sub(last) / 1000;
        Some(ttl.saturating_sub(elapsed_s))
    }
}

fn epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl RunningMockServer {
    pub fn unload(&self) {
        self.metrics.released.store(true, Ordering::SeqCst);
        self.metrics.restoring.store(false, Ordering::SeqCst);
    }

    pub fn load(&self) {
        self.metrics.released.store(false, Ordering::SeqCst);
        self.metrics.restoring.store(false, Ordering::SeqCst);
        self.metrics.touch_activity();
    }

    pub fn set_ttl(&self, ttl_s: u64) {
        self.metrics.idle_ttl_s.store(ttl_s, Ordering::SeqCst);
        if !self.metrics.released.load(Ordering::Relaxed) {
            self.metrics.touch_activity();
        }
    }
}

/// Computes realistic simulated hardware performance for a given engine + model + tuning config.
pub fn build_sim_config(
    hw: &HardwareProfile,
    engine: &str,
    model_id: &str,
    host: &str,
    port: u16,
    context_tokens: u32,
    idle_release_s: u64,
    lazy_load: bool,
    max_concurrency: u32,
    api_key: Option<String>,
    tuning: &SimTuningParams,
) -> SimConfig {
    let lower = model_id.to_ascii_lowercase();
    // Estimate active weight bytes per token step & total resident footprint
    let (total_weight_gb, active_weight_gb, is_moe, has_ple): (f64, f64, bool, bool) = if lower.contains("qwen4") {
        (21.8, 3.2, true, true)
    } else if lower.contains("35b-a3b") || lower.contains("qwen3.6") {
        (22.4, 2.7, true, false)
    } else if lower.contains("27b") || lower.contains("qwen3.8") {
        (17.4, 15.8, false, false)
    } else if lower.contains("flint") {
        (24.2, 19.5, false, false)
    } else if lower.contains("inkling") {
        (16.8, 12.6, false, false)
    } else if lower.contains("gemma-4-e4b") || lower.contains("gemma4") {
        (5.4, 4.1, false, false)
    } else {
        (14.0, 9.5, false, false)
    };

    // Bandwidth utilization factor (Apple Silicon Metal 3/4 achieves ~65-78% effective bandwidth)
    let bw = hw.bandwidth_gbps.max(100.0);
    let gpu_scale = (hw.gpu_cores as f64 / 40.0).clamp(0.25, 2.0);
    let raw_tps = (bw * 0.72) / active_weight_gb.max(1.2);

    let (decode_mult, prefill_mult, ttft_base, mem_delta_gb, draft_acc) = if engine == "tensa" {
        let mtp_mult = if tuning.mtp {
            match tuning.mtp_depth {
                0 => 1.0,
                1 => 1.38,
                2 => 1.56,
                _ => 1.66,
            }
        } else {
            1.0
        };
        let dense_mult = match tuning.dense_bits.as_str() {
            "4" => 1.09,
            "6" => 1.04,
            _ => 1.0,
        };
        let dense_mem_save = match tuning.dense_bits.as_str() {
            "4" => -2.4,
            "6" => -1.1,
            _ => 0.0,
        };
        let ple_mult = if has_ple && tuning.ple_resident { 1.08 } else { 0.96 };
        let ple_mem = if has_ple && tuning.ple_resident { 8.4 } else { 0.7 };
        let profile_mult = match tuning.profile.as_str() {
            "fast" => 1.07,
            "compact" => 0.94,
            "native" => 0.98,
            _ => 1.02,
        };
        let acc = if tuning.mtp {
            match tuning.mtp_depth {
                1 => 0.82,
                2 => 0.78,
                _ => 0.74,
            }
        } else {
            0.0
        };
        (
            1.06 * mtp_mult * dense_mult * ple_mult * profile_mult,
            1.05 * gpu_scale,
            185.0 / gpu_scale.sqrt(),
            dense_mem_save + ple_mem,
            acc,
        )
    } else {
        // Splash: always-on DFlash2 speculative decoding + ANE prefill split
        let dflash_mult = if is_moe { 1.72 } else { 1.58 };
        let kv_mult = match tuning.kv_format.as_str() {
            "nvfp4" => 1.05,
            "bf16" => 0.92,
            _ => 1.0,
        };
        let state_mult = if tuning.state_format == "bf16" { 1.04 } else { 1.0 };
        let weights_mult = if tuning.weights == "auto" { 1.06 } else { 1.0 };
        let ple_mult = if has_ple {
            if tuning.ple_memory == "off" {
                1.09
            } else if tuning.ple_file_cache == "on" {
                1.03
            } else {
                0.97
            }
        } else {
            1.0
        };
        let ple_mem = if has_ple {
            if tuning.ple_memory == "off" { 11.2 } else { 0.65 }
        } else {
            0.0
        };
        let ane_prefill = if !is_moe && !tuning.disable_ane && hw.has_ane {
            1.28
        } else {
            1.0
        };
        let acc = if is_moe { 0.81 } else { 0.75 };
        (
            1.08 * dflash_mult * kv_mult * state_mult * weights_mult * ple_mult,
            1.12 * gpu_scale * ane_prefill,
            155.0 / gpu_scale.sqrt(),
            ple_mem + 1.3, // DFlash2 draft in memory
            acc,
        )
    };

    let ctx_k = (context_tokens as f64) / 1024.0;
    let kv_bytes_per_k = match tuning.kv_format.as_str() {
        "nvfp4" => 0.008,
        "bf16" => 0.030,
        _ => 0.015,
    };
    let kv_gb = (ctx_k * kv_bytes_per_k).min(6.5);
    let reserve_gb = if engine == "splash" { 2.1 } else { 1.4 };
    let used_gb = (total_weight_gb + mem_delta_gb + kv_gb + reserve_gb).max(2.8);
    let budget_bytes = (hw.recommended_working_set_bytes as u64).max(8 * 1024 * 1024 * 1024);

    let decode_tps = (raw_tps * decode_mult).clamp(24.0, 290.0);
    let prefill_tps = (decode_tps * if is_moe { 11.5 } else { 4.2 } * prefill_mult).clamp(180.0, 4200.0);

    SimConfig {
        engine: engine.to_owned(),
        model_id: model_id.to_owned(),
        host: host.to_owned(),
        port,
        context_tokens,
        memory_budget_bytes: budget_bytes,
        base_memory_bytes: (used_gb * 1e9) as u64,
        disk_cache_bytes: if engine == "splash" { (2.4e9) as u64 } else { 0 },
        disk_cache_limit_bytes: if engine == "splash" { (32.0e9) as u64 } else { 0 },
        base_decode_tps: decode_tps,
        base_prefill_tps: prefill_tps,
        base_ttft_ms: ttft_base,
        draft_acceptance: draft_acc,
        idle_release_s,
        lazy_load,
        max_concurrency: max_concurrency.max(1),
        api_key,
        hw: hw.clone(),
    }
}

#[derive(Debug, Clone, Default)]
pub struct SimTuningParams {
    pub mtp: bool,
    pub mtp_depth: u32,
    pub dense_bits: String,
    pub ple_resident: bool,
    pub profile: String,
    pub kv_format: String,
    pub state_format: String,
    pub ple_memory: String,
    pub ple_file_cache: String,
    pub weights: String,
    pub disable_ane: bool,
}

pub fn spawn_mock_server(
    rt: &tokio::runtime::Handle,
    cfg: SimConfig,
    log_tx: Arc<dyn Fn(&str) + Send + Sync>,
) -> Result<Arc<RunningMockServer>, String> {
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let std_listener = std::net::TcpListener::bind(&bind_addr)
        .map_err(|e| format!("Failed to bind {bind_addr}: {e}"))?;
    std_listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed to configure listener: {e}"))?;
    let local_addr = std_listener.local_addr().map_err(|e| e.to_string())?;

    let metrics = Arc::new(SimMetrics {
        started_at: Instant::now(),
        released: AtomicBool::new(cfg.lazy_load),
        restoring: AtomicBool::new(false),
        idle_ttl_s: AtomicU64::new(cfg.idle_release_s),
        last_activity_ms: AtomicU64::new(epoch_ms()),
        gpu_share: AtomicU64::new(100),
        active_requests: AtomicUsize::new(0),
        queued_requests: AtomicUsize::new(0),
        completed_requests: AtomicU64::new(0),
        prompt_tokens_total: AtomicU64::new(0),
        output_tokens_total: AtomicU64::new(0),
        prefill_wall_ms_total: AtomicU64::new(0),
        decode_wall_ms_total: AtomicU64::new(0),
        ttft_ms_sum: AtomicU64::new(0),
        ttft_samples: AtomicU64::new(0),
        last_decode_tps_x10: AtomicU64::new(0),
        last_prefill_tps_x10: AtomicU64::new(0),
        disk_used_bytes: AtomicU64::new(cfg.disk_cache_bytes),
    });

    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    let running = Arc::new(RunningMockServer {
        addr: local_addr,
        shutdown_tx: Mutex::new(Some(shutdown_tx)),
        metrics: Arc::clone(&metrics),
    });

    let cfg_arc = Arc::new(cfg);
    let metrics_loop = Arc::clone(&metrics);
    let log_cb = Arc::clone(&log_tx);

    rt.spawn(async move {
        let listener = match TcpListener::from_std(std_listener) {
            Ok(l) => l,
            Err(e) => {
                log_cb(&format!("Error · listener setup failed: {e}"));
                return;
            }
        };
        log_cb(&format!(
            "Ready · {} (simulated {}{}) · context {}K · TTL {} · http://{}",
            cfg_arc.model_id,
            cfg_arc.engine,
            if cfg_arc.lazy_load { ", lazy auto-load" } else { "" },
            cfg_arc.context_tokens / 1024,
            if cfg_arc.idle_release_s == 0 {
                "off".to_owned()
            } else {
                format!("{}s", cfg_arc.idle_release_s)
            },
            local_addr
        ));

        let mut watchdog = tokio::time::interval(Duration::from_millis(500));
        watchdog.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    log_cb("Stopping · releasing simulated engine resources");
                    break;
                }
                _ = watchdog.tick() => {
                    let ttl = metrics_loop.idle_ttl_s.load(Ordering::Relaxed);
                    if ttl > 0
                        && !metrics_loop.released.load(Ordering::Relaxed)
                        && !metrics_loop.restoring.load(Ordering::Relaxed)
                        && metrics_loop.active_requests.load(Ordering::Relaxed) == 0
                    {
                        let last = metrics_loop.last_activity_ms.load(Ordering::Relaxed);
                        let elapsed_ms = epoch_ms().saturating_sub(last);
                        if elapsed_ms >= ttl.saturating_mul(1000) {
                            metrics_loop.released.store(true, Ordering::SeqCst);
                            log_cb(&format!(
                                "Auto-unloaded · idle TTL ({ttl}s) reached; GPU memory freed to 0 GB"
                            ));
                        }
                    }
                }
                accepted = listener.accept() => {
                    if let Ok((stream, _)) = accepted {
                        let c = Arc::clone(&cfg_arc);
                        let m = Arc::clone(&metrics_loop);
                        let l = Arc::clone(&log_cb);
                        tokio::spawn(async move {
                            let _ = handle_connection(stream, c, m, l).await;
                        });
                    }
                }
            }
        }
    });

    Ok(running)
}

async fn handle_connection(
    mut stream: TcpStream,
    cfg: Arc<SimConfig>,
    metrics: Arc<SimMetrics>,
    log_cb: Arc<dyn Fn(&str) + Send + Sync>,
) -> std::io::Result<()> {
    let mut buf = vec![0u8; 65536];
    let n = stream.read(&mut buf).await?;
    if n == 0 {
        return Ok(());
    }
    let raw = String::from_utf8_lossy(&buf[..n]).into_owned();
    let (head, body_part) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let mut lines = head.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/").split('?').next().unwrap_or("/");

    let mut content_len = 0usize;
    let mut auth_header = String::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vv = v.trim();
            if kl == "content-length" {
                content_len = vv.parse::<usize>().unwrap_or(0);
            } else if kl == "authorization" || kl == "x-api-key" {
                auth_header = vv.to_owned();
            }
        }
    }

    let mut body_bytes = body_part.as_bytes().to_vec();
    while body_bytes.len() < content_len && body_bytes.len() < 4 * 1024 * 1024 {
        let mut chunk = vec![0u8; (content_len - body_bytes.len()).min(32768)];
        let r = stream.read(&mut chunk).await?;
        if r == 0 {
            break;
        }
        body_bytes.extend_from_slice(&chunk[..r]);
    }
    let body_str = String::from_utf8_lossy(&body_bytes).into_owned();

    // CORS preflight
    if method == "OPTIONS" {
        return write_response(&mut stream, 204, "text/plain", "").await;
    }

    // API key check for protected endpoints when configured
    let is_public = matches!(path, "/" | "/health" | "/ready");
    if !is_public {
        if let Some(expected) = &cfg.api_key {
            let bearer = format!("Bearer {expected}");
            if auth_header != *expected && auth_header != bearer {
                let err = json!({"error":{"message":"Unauthorized","type":"auth_error"}}).to_string();
                return write_response(&mut stream, 401, "application/json", &err).await;
            }
        }
    }

    match (method, path) {
        ("GET", "/health") => {
            write_response(&mut stream, 200, "application/json", r#"{"status":"ok"}"#).await
        }
        ("GET", "/ready") => {
            write_response(&mut stream, 200, "application/json", r#"{"status":"ready"}"#).await
        }
        ("GET", "/v1/models") => {
            let body = json!({
                "object": "list",
                "data": [{
                    "id": cfg.model_id,
                    "object": "model",
                    "owned_by": cfg.engine,
                }]
            })
            .to_string();
            write_response(&mut stream, 200, "application/json", &body).await
        }
        ("GET", "/status") => {
            let body = render_splash_status(&cfg, &metrics).to_string();
            write_response(&mut stream, 200, "application/json", &body).await
        }
        ("GET", "/v1/runtime/status") => {
            let released = metrics.released.load(Ordering::Relaxed);
            let restoring = metrics.restoring.load(Ordering::Relaxed);
            let alloc = if released { 0 } else { cfg.base_memory_bytes };
            let ttl = metrics.idle_ttl_s.load(Ordering::Relaxed);
            let remaining = metrics.ttl_remaining_seconds();
            let body = json!({
                "device_name": cfg.hw.chip_name,
                "backend": "metal",
                "metal_tier": cfg.hw.metal_version.to_ascii_lowercase().replace(' ', ""),
                "recommended_max_working_set_bytes": cfg.memory_budget_bytes,
                "memory_budget_bytes": cfg.memory_budget_bytes,
                "device_allocated_bytes": alloc,
                "tracked_model_bytes": alloc,
                "loaded_models": if released { 0 } else { 1 },
                "restoring": restoring,
                "idle_ttl_seconds": if ttl == 0 { Value::Null } else { json!(ttl) },
                "ttl_remaining_seconds": remaining,
                "registered_models": 1
            })
            .to_string();
            write_response(&mut stream, 200, "application/json", &body).await
        }
        ("GET", "/metrics") => {
            let text = render_prometheus(&cfg, &metrics);
            write_response(&mut stream, 200, "text/plain; version=0.0.4", &text).await
        }
        ("POST", "/v1/memory/release") | ("POST", "/v1/runtime/models/unload") => {
            if metrics.active_requests.load(Ordering::Relaxed) > 0 {
                return write_response(
                    &mut stream,
                    409,
                    "application/json",
                    r#"{"error":"engine_busy"}"#,
                )
                .await;
            }
            metrics.released.store(true, Ordering::SeqCst);
            log_cb("Unloaded · model weights released from GPU memory");
            write_response(&mut stream, 200, "application/json", r#"{"released":true}"#).await
        }
        ("POST", "/v1/runtime/models/load") => {
            metrics.restoring.store(true, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(240)).await;
            metrics.released.store(false, Ordering::SeqCst);
            metrics.restoring.store(false, Ordering::SeqCst);
            metrics.touch_activity();
            log_cb("Weights loaded in 0.24 s.");
            write_response(&mut stream, 200, "application/json", r#"{"loaded":true}"#).await
        }
        ("POST", "/v1/gpu-share") => {
            if let Ok(v) = serde_json::from_str::<Value>(&body_str) {
                if let Some(p) = v.get("percent").and_then(|x| x.as_u64()) {
                    metrics.gpu_share.store(p.clamp(50, 100), Ordering::SeqCst);
                }
            }
            let p = metrics.gpu_share.load(Ordering::Relaxed);
            let resp = json!({"percent": p}).to_string();
            write_response(&mut stream, 200, "application/json", &resp).await
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") | ("POST", "/v1/messages") => {
            handle_inference(&mut stream, path, &body_str, &cfg, &metrics, &log_cb).await
        }
        _ => {
            write_response(
                &mut stream,
                404,
                "application/json",
                r#"{"error":"not_found"}"#,
            )
            .await
        }
    }
}

async fn handle_inference(
    stream: &mut TcpStream,
    path: &str,
    body_str: &str,
    cfg: &SimConfig,
    metrics: &SimMetrics,
    log_cb: &Arc<dyn Fn(&str) + Send + Sync>,
) -> std::io::Result<()> {
    let req: Value = serde_json::from_str(body_str).unwrap_or_else(|_| json!({}));
    let is_stream = req.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let max_tokens = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(64)
        .clamp(1, 256) as usize;

    // Estimate prompt token count from message length
    let prompt_chars = extract_prompt_chars(&req);
    let prompt_tokens = ((prompt_chars as f64) / 3.8).ceil().max(12.0) as u64;

    // Auto-load / auto-restore weights on demand if currently unloaded
    metrics.touch_activity();
    if metrics.released.load(Ordering::Relaxed) {
        metrics.restoring.store(true, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(240)).await;
        metrics.released.store(false, Ordering::SeqCst);
        metrics.restoring.store(false, Ordering::SeqCst);
        metrics.touch_activity();
        log_cb("Auto-loaded · weights loaded on demand in 0.24 s.");
    }

    let in_flight = metrics.active_requests.fetch_add(1, Ordering::SeqCst) + 1;
    let concurrency_factor = if in_flight <= 1 {
        1.0
    } else {
        // Batched throughput scales sublinearly per lane (realistic Apple Silicon memory-bound curve)
        let eff = in_flight.min(cfg.max_concurrency as usize) as f64;
        (1.0 + 0.58 * (eff - 1.0)) / eff
    };
    let share_scale = (metrics.gpu_share.load(Ordering::Relaxed) as f64) / 100.0;

    // Slight deterministic jitter so repeated requests show natural micro-variance on chart
    let seq = metrics.completed_requests.load(Ordering::Relaxed);
    let jitter = 0.96 + ((seq % 9) as f64) * 0.01;

    let effective_prefill_tps = (cfg.base_prefill_tps * share_scale * jitter).max(60.0);
    let effective_decode_tps = (cfg.base_decode_tps * concurrency_factor * share_scale * jitter).max(12.0);

    let prefill_ms = ((prompt_tokens as f64 / effective_prefill_tps) * 1000.0).max(18.0);
    let ttft_ms = (cfg.base_ttft_ms * 0.35 + prefill_ms).min(4500.0);

    // Wait realistic TTFT (clamped so dev UI stays snappy while measurements stay accurate!)
    let sleep_ttft_ms = ttft_ms.min(650.0) as u64;
    tokio::time::sleep(Duration::from_millis(sleep_ttft_ms)).await;

    let sample_words = [
        "Apple", "Silicon", "unified", "memory", "enables", "high-bandwidth", "local",
        "inference", "with", "speculative", "decoding,", "quantized", "KV", "caches,",
        "and", "minimal", "time-to-first-token.", "On", "this", "hardware", "profile,",
        "batching", "multiple", "lanes", "improves", "aggregate", "throughput", "while",
        "keeping", "tail", "latency", "tight", "and", "predictable.",
    ];

    let mut generated = 0usize;
    let decode_start = Instant::now();
    // Simulate wall time accurately; for streaming emit chunks paced by effective_decode_tps
    let step_ms = (1000.0 / effective_decode_tps).clamp(3.0, 45.0);

    if is_stream && path == "/v1/chat/completions" {
        let headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
        stream.write_all(headers.as_bytes()).await?;

        let chunk_tokens = 2usize;
        while generated < max_tokens {
            let take = chunk_tokens.min(max_tokens - generated);
            let mut text = String::new();
            for i in 0..take {
                if generated + i > 0 {
                    text.push(' ');
                }
                text.push_str(sample_words[(generated + i) % sample_words.len()]);
            }
            generated += take;
            let chunk = json!({
                "id": format!("chatcmpl-sim-{seq}"),
                "object": "chat.completion.chunk",
                "model": cfg.model_id,
                "choices": [{
                    "index": 0,
                    "delta": { "content": text },
                    "finish_reason": Value::Null
                }]
            });
            let line = format!("data: {chunk}\n\n");
            if stream.write_all(line.as_bytes()).await.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis((step_ms * take as f64) as u64)).await;
        }

        let sim_decode_ms = (generated as f64 / effective_decode_tps) * 1000.0;
        let final_chunk = json!({
            "id": format!("chatcmpl-sim-{seq}"),
            "object": "chat.completion.chunk",
            "model": cfg.model_id,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": generated,
                "total_tokens": prompt_tokens + generated as u64
            },
            "timings": {
                "prompt_n": prompt_tokens,
                "predicted_n": generated,
                "prompt_ms": prefill_ms,
                "predicted_ms": sim_decode_ms,
                "prompt_per_second": effective_prefill_tps,
                "predicted_per_second": effective_decode_tps,
                "ttft_ms": ttft_ms,
                "draft_acceptance_rate": cfg.draft_acceptance
            }
        });
        let _ = stream
            .write_all(format!("data: {final_chunk}\n\ndata: [DONE]\n\n").as_bytes())
            .await;
        let _ = stream.flush().await;
    } else {
        let mut content = String::new();
        for i in 0..max_tokens {
            if i > 0 {
                content.push(' ');
            }
            content.push_str(sample_words[i % sample_words.len()]);
        }
        generated = max_tokens;
        let wait_ms = ((generated as f64 * step_ms) as u64).min(900);
        tokio::time::sleep(Duration::from_millis(wait_ms)).await;
        let sim_decode_ms = (generated as f64 / effective_decode_tps) * 1000.0;

        let resp_json = if path == "/v1/messages" {
            json!({
                "id": format!("msg_sim_{seq}"),
                "type": "message",
                "role": "assistant",
                "model": cfg.model_id,
                "content": [{ "type": "text", "text": content }],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": prompt_tokens,
                    "output_tokens": generated
                }
            })
        } else if path == "/v1/completions" {
            json!({
                "id": format!("cmpl-sim-{seq}"),
                "object": "text_completion",
                "model": cfg.model_id,
                "choices": [{ "index": 0, "text": content, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": generated, "total_tokens": prompt_tokens + generated as u64 }
            })
        } else {
            json!({
                "id": format!("chatcmpl-sim-{seq}"),
                "object": "chat.completion",
                "model": cfg.model_id,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": content },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": generated,
                    "total_tokens": prompt_tokens + generated as u64
                },
                "timings": {
                    "prompt_n": prompt_tokens,
                    "predicted_n": generated,
                    "prompt_ms": prefill_ms,
                    "predicted_ms": sim_decode_ms,
                    "prompt_per_second": effective_prefill_tps,
                    "predicted_per_second": effective_decode_tps,
                    "ttft_ms": ttft_ms,
                    "draft_acceptance_rate": cfg.draft_acceptance
                }
            })
        };
        write_response(stream, 200, "application/json", &resp_json.to_string()).await?;
    }

    let _actual_wall = decode_start.elapsed();
    let recorded_decode_ms = ((generated as f64 / effective_decode_tps) * 1000.0).max(1.0) as u64;
    metrics.active_requests.fetch_sub(1, Ordering::SeqCst);
    metrics.touch_activity();
    metrics.completed_requests.fetch_add(1, Ordering::Relaxed);
    metrics.prompt_tokens_total.fetch_add(prompt_tokens, Ordering::Relaxed);
    metrics.output_tokens_total.fetch_add(generated as u64, Ordering::Relaxed);
    metrics.prefill_wall_ms_total.fetch_add(prefill_ms as u64, Ordering::Relaxed);
    metrics.decode_wall_ms_total.fetch_add(recorded_decode_ms, Ordering::Relaxed);
    metrics.ttft_ms_sum.fetch_add(ttft_ms as u64, Ordering::Relaxed);
    metrics.ttft_samples.fetch_add(1, Ordering::Relaxed);
    metrics
        .last_decode_tps_x10
        .store((effective_decode_tps * 10.0) as u64, Ordering::Relaxed);
    metrics
        .last_prefill_tps_x10
        .store((effective_prefill_tps * 10.0) as u64, Ordering::Relaxed);

    if cfg.engine == "splash" {
        let cur = metrics.disk_used_bytes.load(Ordering::Relaxed);
        let next = (cur + prompt_tokens * 24_576).min(cfg.disk_cache_limit_bytes);
        metrics.disk_used_bytes.store(next, Ordering::Relaxed);
    }

    log_cb(&format!(
        "Done · req-{seq} · in {prompt_tokens} · out {generated} · TTFT {:.2}s · {:.1} tok/s",
        ttft_ms / 1000.0,
        effective_decode_tps
    ));
    Ok(())
}

fn extract_prompt_chars(req: &Value) -> usize {
    if let Some(msgs) = req.get("messages").and_then(|x| x.as_array()) {
        return msgs
            .iter()
            .map(|m| m.get("content").and_then(|c| c.as_str()).map(|s| s.len()).unwrap_or(16))
            .sum::<usize>()
            .max(16);
    }
    if let Some(p) = req.get("prompt").and_then(|x| x.as_str()) {
        return p.len().max(8);
    }
    48
}

fn render_splash_status(cfg: &SimConfig, m: &SimMetrics) -> Value {
    let released = m.released.load(Ordering::Relaxed);
    let restoring = m.restoring.load(Ordering::Relaxed);
    let used = if released { 0 } else { cfg.base_memory_bytes };
    let ttft_samples = m.ttft_samples.load(Ordering::Relaxed);
    let ttft_p50 = if ttft_samples > 0 {
        m.ttft_ms_sum.load(Ordering::Relaxed) as f64 / ttft_samples as f64
    } else {
        0.0
    };
    let live_decode = m.last_decode_tps_x10.load(Ordering::Relaxed) as f64 / 10.0;
    let live_prefill = m.last_prefill_tps_x10.load(Ordering::Relaxed) as f64 / 10.0;
    let idle_ttl = m.idle_ttl_s.load(Ordering::Relaxed);
    let idle_ttl_val = if idle_ttl == 0 { Value::Null } else { json!(idle_ttl) };

    json!({
        "schema_version": 1,
        "ready": true,
        "simulated": true,
        "maximum_context_tokens": cfg.context_tokens,
        "memory_pressure": "normal",
        "thermal_state": "nominal",
        "admission": { "waiting": m.queued_requests.load(Ordering::Relaxed) },
        "gpu_share": { "percent": m.gpu_share.load(Ordering::Relaxed) },
        "weights": {
            "idle_release_seconds": idle_ttl_val,
            "ttl_remaining_seconds": m.ttl_remaining_seconds(),
            "released": released,
            "restoring": restoring
        },
        "memory_actual": {
            "current_bytes": used,
            "peak_bytes": cfg.base_memory_bytes
        },
        "memory_plan": {
            "device": {
                "device_name": cfg.hw.chip_name,
                "gpu_core_count": cfg.hw.gpu_cores,
                "physical_memory_bytes": cfg.hw.total_memory_bytes as u64,
                "recommended_max_working_set_bytes": cfg.memory_budget_bytes
            },
            "budget": {
                "hard_budget_bytes": cfg.memory_budget_bytes,
                "maximum_batch_width": cfg.max_concurrency
            }
        },
        "disk": {
            "used_bytes": m.disk_used_bytes.load(Ordering::Relaxed),
            "limit_bytes": cfg.disk_cache_limit_bytes
        },
        "requests": {
            "completed": m.completed_requests.load(Ordering::Relaxed)
        },
        "metrics": {
            "ttft_ms": { "p50": ttft_p50, "samples": ttft_samples },
            "decode_tokens_per_second": live_decode,
            "prefill_tokens_per_second": live_prefill,
            "decode_output_tokens": m.output_tokens_total.load(Ordering::Relaxed),
            "prefill_input_tokens": m.prompt_tokens_total.load(Ordering::Relaxed),
            "draft_acceptance_rate": cfg.draft_acceptance
        },
        "transport": { "ready": true, "stopped": false, "recovering": false },
        "instance": {
            "model": cfg.model_id,
            "port": cfg.port,
            "uptime_seconds": m.started_at.elapsed().as_secs()
        }
    })
}

fn render_prometheus(cfg: &SimConfig, m: &SimMetrics) -> String {
    let released = m.released.load(Ordering::Relaxed);
    let used = if released { 0 } else { cfg.base_memory_bytes };
    let active = m.active_requests.load(Ordering::Relaxed);
    let queued = m.queued_requests.load(Ordering::Relaxed);
    let completed = m.completed_requests.load(Ordering::Relaxed);
    let out_toks = m.output_tokens_total.load(Ordering::Relaxed);
    let in_toks = m.prompt_tokens_total.load(Ordering::Relaxed);
    let decode_ms = m.decode_wall_ms_total.load(Ordering::Relaxed);
    let prefill_ms = m.prefill_wall_ms_total.load(Ordering::Relaxed);
    let ttft_samples = m.ttft_samples.load(Ordering::Relaxed);
    let ttft_p50 = if ttft_samples > 0 {
        m.ttft_ms_sum.load(Ordering::Relaxed) as f64 / ttft_samples as f64
    } else {
        0.0
    };
    let live_decode = m.last_decode_tps_x10.load(Ordering::Relaxed) as f64 / 10.0;
    let live_prefill = m.last_prefill_tps_x10.load(Ordering::Relaxed) as f64 / 10.0;
    let disk_used = m.disk_used_bytes.load(Ordering::Relaxed);

    if cfg.engine == "tensa" {
        let ttft_s = m.ttft_ms_sum.load(Ordering::Relaxed) as f64 / 1000.0;
        let dec_s = decode_ms as f64 / 1000.0;
        format!(
            "qwen4_requests_total {completed}\n\
             qwen4_in_flight_requests {active}\n\
             qwen4_prompt_tokens_total {in_toks}\n\
             qwen4_tokens_generated_total {out_toks}\n\
             qwen4_ttft_seconds_total {ttft_s:.6}\n\
             qwen4_decode_seconds_total {dec_s:.6}\n\
             qwen4_decode_tok_per_sec {live_decode:.2}\n\
             qwen4_prefill_tok_per_sec {live_prefill:.2}\n\
             qwen4_mtp_acceptance_ratio {:.4}\n\
             qwen4_gpu_memory_bytes {used}\n\
             qwen4_gpu_budget_bytes {}\n",
            cfg.draft_acceptance, cfg.memory_budget_bytes
        )
    } else {
        format!(
            "splash_ready 1\n\
             splash_memory_current_bytes {used}\n\
             splash_memory_limit_bytes {}\n\
             splash_disk_used_bytes {disk_used}\n\
             splash_disk_limit_bytes {}\n\
             splash_scheduler_decoding {active}\n\
             splash_scheduler_prefilling 0\n\
             splash_scheduler_queued {queued}\n\
             splash_requests_completed_total {completed}\n\
             splash_decode_output_tokens_total {out_toks}\n\
             splash_decode_wall_milliseconds_total {decode_ms}\n\
             splash_prefill_input_tokens_total {in_toks}\n\
             splash_prefill_wall_milliseconds_total {prefill_ms}\n\
             splash_ttft_p50_milliseconds {ttft_p50:.2}\n\
             splash_decode_tokens_per_second {live_decode:.2}\n\
             splash_prefill_tokens_per_second {live_prefill:.2}\n\
             splash_draft_acceptance_ratio {:.4}\n",
            cfg.memory_budget_bytes, cfg.disk_cache_limit_bytes, cfg.draft_acceptance
        )
    }
}

async fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        401 => "Unauthorized",
        404 => "Not Found",
        409 => "Conflict",
        _ => "Error",
    };
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes()).await?;
    stream.flush().await
}
