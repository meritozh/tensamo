//! Tensamo native bridge (`tensamo-native` nshm).
//!
//! Exposes hardware telemetry, local model discovery, process-global engine
//! supervision (Tensa library host, bundled Splash runtime, and built-in
//! local HTTP simulator), macOS Keychain API-key storage, and coding agent
//! terminal launching to the TSX layer.

mod agents;
mod hardware;
mod keychain;
mod mock_server;
mod models;
mod supervisor;

use nsh_core::prelude::*;

pub use agents::{AgentLaunchRequest, TerminalApp};
pub use hardware::{HardwareProfile, LiveHardwareStatus};
pub use models::LocalModelInfo;
pub use supervisor::{
    EngineAvailability, EngineStartConfig, PortCheckResult, SupervisorSnapshot,
};

#[native_module("tensamo-native")]
fn native(registry: &mut Registry) {
    registry
        .module::<Hardware>()
        .module::<Models>()
        .module::<Engines>()
        .module::<Keychain>()
        .module::<Agents>();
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

    /// Returns live thermal state, memory pressure, and LAN IPv4 address.
    pub fn live_status() -> LiveHardwareStatus {
        hardware::probe_live()
    }
}

/// Local Hugging Face & Splash model discovery.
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

    /// Starts the selected engine (real or built-in local HTTP simulator).
    pub fn start(config: EngineStartConfig) -> Result<SupervisorSnapshot, String> {
        supervisor::start_engine(config)
    }

    /// Stops the active engine (`force = true` sends SIGKILL).
    pub fn stop(force: bool) -> Result<SupervisorSnapshot, String> {
        supervisor::stop_engine(force)
    }

    /// Returns the current supervisor snapshot.
    pub fn status() -> SupervisorSnapshot {
        supervisor::get_snapshot()
    }

    /// Returns the most recent `limit` log lines from the engine.
    pub fn logs(limit: u32) -> Vec<String> {
        supervisor::get_logs(limit)
    }

    /// Clears the in-memory engine log buffer.
    pub fn clear_logs() {
        supervisor::clear_logs();
    }

    /// Checks whether `port` is available and suggests the next free port if busy.
    pub fn probe_port(port: u32) -> PortCheckResult {
        supervisor::probe_port(port)
    }

    /// Unloads weights directly when running the built-in simulated server.
    pub fn unload_simulated() -> bool {
        supervisor::unload_mock_if_active()
    }

    /// Restores weights directly when running the built-in simulated server.
    pub fn load_simulated() -> bool {
        supervisor::load_mock_if_active()
    }
}

/// macOS Keychain API-key storage for Network serving.
#[module]
pub struct Keychain;

#[module]
impl Keychain {
    /// Reads the stored Network API key from macOS Keychain, if any.
    pub fn get_api_key() -> Option<String> {
        keychain::get_api_key()
    }

    /// Stores an API key in macOS Keychain.
    pub fn set_api_key(key: String) -> Result<(), String> {
        keychain::set_api_key(&key)
    }

    /// Removes the stored API key from macOS Keychain.
    pub fn delete_api_key() -> Result<(), String> {
        keychain::delete_api_key()
    }

    /// Generates a new `sk-` API key and stores it in macOS Keychain.
    pub fn generate_api_key() -> Result<String, String> {
        keychain::generate_api_key()
    }
}

/// Coding agent launcher (Claude Code, Codex, OpenCode, Pi).
#[module]
pub struct Agents;

#[module]
impl Agents {
    /// Lists installed macOS terminal emulators.
    pub fn list_terminals() -> Vec<TerminalApp> {
        agents::list_terminals()
    }

    /// Writes a `0700` launcher script and opens it in the selected terminal.
    pub fn launch(req: AgentLaunchRequest) -> Result<String, String> {
        agents::launch_agent(req)
    }
}
