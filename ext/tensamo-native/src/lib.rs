//! Tensamo native bridge (`tensamo-native` nshm).
//!
//! Exposes hardware telemetry, local model discovery, process-global engine
//! supervision (private ephemeral loopback IPC), and automatic Magpie gateway
//! registration to the TSX layer.

mod adapters;
mod hardware;
mod host;
mod hub;
mod magpie;
mod models;
mod modelscope_proxy;
mod supervisor;

use nsh_core::prelude::*;

pub use hardware::{HardwareProfile, LiveHardwareStatus};
pub use magpie::MagpieStatus;
pub use models::LocalModelInfo;
pub use supervisor::{
    EngineAvailability, EngineStartConfig, ModelRuntimeConfig, SupervisorSnapshot,
};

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

    /// Checks the embedded registry before offering a remote checkpoint.
    pub fn supports(architecture: String, id: String) -> bool {
        adapters::detect(&architecture, &id).is_some()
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
    /// Reports compiled Tensa adapters.
    pub fn availability() -> EngineAvailability {
        supervisor::check_availability()
    }

    /// Starts the selected engine on an ephemeral loopback port with a fresh per-session token.
    pub fn start(config: EngineStartConfig) -> Result<SupervisorSnapshot, String> {
        supervisor::start_engine(config)
    }

    /// Updates one model's idle TTL live (0 = never). False means unavailable or pinned.
    pub fn set_model_ttl(model_id: String, idle_release_s: u64) -> Result<bool, String> {
        supervisor::set_model_ttl(&model_id, idle_release_s)
    }

    /// Drains the active engine and marks Magpie provider offline.
    pub fn stop(force: bool) -> Result<SupervisorSnapshot, String> {
        supervisor::stop_engine(force)
    }

    /// Waits for the embedded host to release its models before Tensamo exits.
    pub fn shutdown(timeout_ms: u32) -> SupervisorSnapshot {
        supervisor::shutdown_blocking(timeout_ms)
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

    /// One-click offline install of the embedded `magpie-plugin-tensamo` plugin into Magpie.
    pub fn install_plugin() -> Result<MagpieStatus, String> {
        let _ = magpie::install_plugin()?;
        supervisor::refresh_runtime_after_plugin_install();
        let sup = supervisor::get_snapshot();
        Ok(magpie::probe_status(&sup.model_id, sup.phase == "ready"))
    }

    /// Removes the Tensamo plugin from Magpie.
    pub fn uninstall_plugin() -> Result<MagpieStatus, String> {
        let _ = magpie::uninstall_plugin()?;
        supervisor::clear_magpie_synced();
        let sup = supervisor::get_snapshot();
        Ok(magpie::probe_status(&sup.model_id, sup.phase == "ready"))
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
