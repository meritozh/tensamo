//! Tensamo native bridge (`tensamo-native` nshm).
//!
//! Exposes hardware telemetry, local model discovery, process-global engine
//! supervision (private ephemeral loopback IPC), and automatic Magpie gateway
//! registration to the TSX layer.

mod hardware;
mod magpie;
mod mock_server;
mod models;
mod modelscope_proxy;
mod supervisor;

use nsh_core::prelude::*;

pub use hardware::{HardwareProfile, LiveHardwareStatus};
pub use magpie::MagpieStatus;
pub use models::LocalModelInfo;
pub use supervisor::{EngineAvailability, EngineStartConfig, SupervisorSnapshot};

#[native_module("tensamo-native")]
fn native(registry: &mut Registry) {
    registry
        .module::<Hardware>()
        .module::<Models>()
        .module::<Engines>()
        .module::<Magpie>();
}

/// Apple Silicon hardware and live thermal / memory telemetry.
#[module]
pub struct Hardware;

#[module]
impl Hardware {
    /// Returns this Mac's static hardware profile (cached after first call).
    pub fn probe() -> HardwareProfile {
        hardware::probe_profile()
    }

    /// Returns live thermal state and memory pressure.
    pub fn live_status() -> LiveHardwareStatus {
        hardware::probe_live()
    }
}

/// Local Hugging Face model discovery.
#[module]
pub struct Models;

#[module]
impl Models {
    /// Scans local Hugging Face hub caches for downloaded checkpoints.
    pub fn scan_local() -> Vec<LocalModelInfo> {
        models::scan_local_models()
    }

    /// Inspects a specific model directory or GGUF file path.
    pub fn inspect_path(path: String) -> Result<LocalModelInfo, String> {
        models::inspect_model_path(&path)
    }
}

/// Process-global engine supervisor (survives TSX hot reloads).
#[module]
pub struct Engines;

#[module]
impl Engines {
    /// Checks whether the linked Tensa host and bundled Splash runtime are present.
    pub fn availability() -> EngineAvailability {
        supervisor::check_availability()
    }

    /// Starts the selected engine on an ephemeral loopback port with a fresh per-session token.
    pub fn start(config: EngineStartConfig) -> Result<SupervisorSnapshot, String> {
        supervisor::start_engine(config)
    }

    /// Stops the active engine (`force = true` sends SIGKILL) and marks Magpie provider offline.
    pub fn stop(force: bool) -> Result<SupervisorSnapshot, String> {
        supervisor::stop_engine(force)
    }

    /// Returns the current supervisor snapshot.
    pub fn status() -> SupervisorSnapshot {
        supervisor::get_snapshot()
    }

    /// Returns the per-session internal loopback Bearer token (memory-only, for metrics & benchmarks).
    pub fn internal_token() -> String {
        supervisor::get_internal_token()
    }

    /// Returns the most recent `limit` log lines from the engine.
    pub fn logs(limit: u32) -> Vec<String> {
        supervisor::get_logs(limit)
    }

    /// Clears the in-memory engine log buffer.
    pub fn clear_logs() {
        supervisor::clear_logs();
    }

    /// Unloads weights directly when running the built-in simulated server.
    pub fn unload_simulated() -> bool {
        supervisor::unload_mock_if_active()
    }

    /// Restores weights directly when running the built-in simulated server.
    pub fn load_simulated() -> bool {
        supervisor::load_mock_if_active()
    }

    /// Live-updates idle auto-unload TTL (seconds; 0 disables) when simulated server is active.
    pub fn set_ttl_simulated(ttl_seconds: u32) -> bool {
        supervisor::set_ttl_if_simulated(ttl_seconds)
    }
}

/// Magpie unified gateway integration.
#[module]
pub struct Magpie;

#[module]
impl Magpie {
    /// Probes local Magpie installation, gateway URL, and `tensamo` provider status.
    pub fn status() -> MagpieStatus {
        let sup = supervisor::get_snapshot();
        magpie::probe_status(&sup.model_id, sup.phase == "ready")
    }

    /// Re-syncs the currently running engine into Magpie immediately.
    pub fn sync_now() -> Result<String, String> {
        supervisor::resync_magpie_now()
    }

    /// Assigns an agent in Magpie (`claude`, `codex`, `opencode`, `pi`, etc.) to `tensamo/<modelId>`.
    pub fn assign_agent(agent: String, model_id: String) -> Result<String, String> {
        magpie::assign_agent(&agent, &model_id)
    }

    /// Launches or focuses `/Applications/magpie.app`.
    pub fn open_app() -> Result<(), String> {
        magpie::open_app()
    }
}
