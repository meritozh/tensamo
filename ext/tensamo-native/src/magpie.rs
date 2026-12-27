//! Magpie unified gateway integration via the embedded `magpie-plugin-tensamo` plugin.
//!
//! Instead of mutating `~/.config/magpie/providers.json` on every ephemeral port or token
//! rotation, Tensamo embeds `magpie-plugin/` at compile time, materializes it into
//! `~/.local/share/tensamo/magpie-plugin/` on one-click install (100% offline), and writes
//! dynamic runtime state to `~/.local/share/tensamo/runtime.json` (mode `0600`).

use std::{
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

use nsh_core::prelude::*;
use serde_json::{Value, json};

pub const PROVIDER_ID: &str = "tensamo";
const MAGPIE_APP_BIN: &str = "/Applications/magpie.app/Contents/MacOS/magpie";

const EMBEDDED_PLUGIN_PKG: &str = include_str!("../../../magpie-plugin/package.json");
const EMBEDDED_PLUGIN_INDEX: &str = include_str!("../../../magpie-plugin/index.mjs");

/// Current connection, gateway, and plugin status for local Magpie.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct MagpieStatus {
    pub installed: bool,
    pub running: bool,
    pub version: String,
    pub gateway_url: String,
    pub binary_path: String,
    pub plugin_installed: bool,
    pub plugin_connected: bool,
    pub plugin_spec: String,
    pub provider_registered: bool,
    pub active_model_slug: String,
    pub last_error: String,
}

/// Model metadata recorded in `runtime.json` for the Magpie plugin.
#[derive(Debug, Clone)]
pub struct RuntimeModelInfo {
    pub id: String,
    pub name: String,
    pub variant: String,
    pub architecture: String,
    pub capability: String,
    pub context: u32,
    pub has_vision: bool,
    pub reasoning: bool,
}

pub fn find_magpie_binary() -> Option<PathBuf> {
    let mut candidates = vec![
        PathBuf::from(MAGPIE_APP_BIN),
        PathBuf::from("/opt/homebrew/bin/magpie"),
        PathBuf::from("/usr/local/bin/magpie"),
    ];
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            candidates.push(PathBuf::from(home).join(".local/bin/magpie"));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

pub fn tensamo_state_dir() -> PathBuf {
    if let Ok(override_dir) = std::env::var("TENSAMO_STATE_DIR") {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local/share/tensamo");
    }
    PathBuf::from("/tmp/tensamo")
}

pub fn plugin_install_dir() -> PathBuf {
    tensamo_state_dir().join("magpie-plugin")
}

pub fn runtime_file_path() -> PathBuf {
    tensamo_state_dir().join("runtime.json")
}

pub fn has_explicit_state_dir() -> bool {
    std::env::var("TENSAMO_STATE_DIR")
        .ok()
        .is_some_and(|s| !s.trim().is_empty())
}

pub fn magpie_config_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("magpie");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".config/magpie");
    }
    PathBuf::from("/tmp/magpie")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn is_pid_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    let rc = unsafe { libc::kill(pid, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

fn atomic_write_file(path: &Path, content: &[u8], mode: Option<u32>) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    if let Some(m) = mode {
        opts.mode(m);
    }
    let mut file = opts
        .open(&tmp_path)
        .map_err(|e| format!("Failed to open {}: {e}", tmp_path.display()))?;
    file.write_all(content)
        .and_then(|()| file.flush())
        .map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            format!("Failed to write {}: {e}", tmp_path.display())
        })?;
    drop(file);
    fs::rename(&tmp_path, path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!("Failed to rename {} to {}: {e}", tmp_path.display(), path.display())
    })
}

/// Writes the compile-time embedded `magpie-plugin` files into `dir` if missing or changed.
/// Returns `Ok(true)` when any file was created or updated.
pub fn materialize_plugin_files(dir: &Path) -> Result<bool, String> {
    fs::create_dir_all(dir)
        .map_err(|e| format!("Failed to create plugin directory {}: {e}", dir.display()))?;
    let mut changed = false;
    for (name, expected) in [
        ("package.json", EMBEDDED_PLUGIN_PKG),
        ("index.mjs", EMBEDDED_PLUGIN_INDEX),
    ] {
        let target = dir.join(name);
        let matches = fs::read_to_string(&target)
            .ok()
            .is_some_and(|existing| existing == expected);
        if !matches {
            atomic_write_file(&target, expected.as_bytes(), Some(0o644))?;
            changed = true;
        }
    }
    Ok(changed)
}

fn model_to_json(model: &RuntimeModelInfo) -> Value {
    json!({
        "id": model.id,
        "name": if model.name.is_empty() { &model.id } else { &model.name },
        "variant": model.variant,
        "architecture": model.architecture,
        "capability": if model.capability.is_empty() { "chat" } else { &model.capability },
        "context": model.context,
        "hasVision": model.has_vision,
        "reasoning": model.reasoning,
    })
}

/// Writes the live Tensa daemon endpoint, ephemeral token, and full local model list to `runtime.json` (mode `0600`).
pub fn write_runtime_ready(
    port: u32,
    engine_pid: u32,
    token: &str,
    models: &[RuntimeModelInfo],
    primary_model_id: Option<&str>,
) -> Result<(), String> {
    write_runtime_ready_at(
        &runtime_file_path(),
        port,
        engine_pid,
        token,
        models,
        primary_model_id,
    )
}

fn write_runtime_ready_at(
    path: &Path,
    port: u32,
    engine_pid: u32,
    token: &str,
    models: &[RuntimeModelInfo],
    primary_model_id: Option<&str>,
) -> Result<(), String> {
    let primary = primary_model_id
        .and_then(|pid| models.iter().find(|m| m.id == pid))
        .or_else(|| models.first());
    let models_json: Vec<Value> = models.iter().map(model_to_json).collect();
    let payload = json!({
        "version": 2,
        "status": "ready",
        "engine": "tensa",
        "enginePid": engine_pid,
        "appPid": std::process::id(),
        "baseUrl": format!("http://127.0.0.1:{port}"),
        "token": token,
        "model": primary.map(model_to_json).unwrap_or(Value::Null),
        "models": models_json,
        "updatedAtMs": now_ms(),
    });
    let bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| format!("Failed to serialize runtime.json: {e}"))?;
    atomic_write_file(path, &bytes, Some(0o600))
}

/// Marks `runtime.json` as stopped (mode `0600`), clearing port and token immediately.
pub fn write_runtime_stopped() -> Result<(), String> {
    write_runtime_stopped_at(&runtime_file_path())
}

fn write_runtime_stopped_at(path: &Path) -> Result<(), String> {
    let payload = json!({
        "version": 2,
        "status": "stopped",
        "enginePid": 0,
        "models": [],
        "updatedAtMs": now_ms(),
    });
    let bytes = serde_json::to_vec_pretty(&payload)
        .map_err(|e| format!("Failed to serialize runtime.json: {e}"))?;
    atomic_write_file(path, &bytes, Some(0o600))
}

fn read_json_file(path: &Path) -> Option<Value> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str::<Value>(&raw).ok()
}

fn is_tensamo_plugin_spec(spec: &str, install_dir: &Path) -> bool {
    let s = spec.trim();
    if s.is_empty() {
        return false;
    }
    let install_str = install_dir.to_string_lossy();
    s == install_str.as_ref()
        || s.contains("magpie-plugin-tensamo")
        || s.ends_with("/tensamo/magpie-plugin")
        || s.ends_with("/magpie-plugin")
}

fn is_plugin_entry_enabled(entry: &Value) -> bool {
    if entry.get("disabled").and_then(Value::as_bool).unwrap_or(false) {
        return false;
    }
    if entry.get("off").and_then(Value::as_bool).unwrap_or(false) {
        return false;
    }
    if let Some(enabled) = entry.get("enabled").and_then(Value::as_bool) {
        return enabled;
    }
    true
}

fn detect_plugin_state_from_config(
    config_dir: &Path,
    install_dir: &Path,
) -> (bool, bool, String) {
    let mut installed = false;
    let mut connected = false;
    let mut spec = String::new();

    if let Some(plugins_val) = read_json_file(&config_dir.join("plugins.json")) {
        if let Some(arr) = plugins_val.get("plugins").and_then(Value::as_array) {
            for entry in arr {
                let s = entry
                    .get("spec")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if is_tensamo_plugin_spec(s, install_dir) {
                    spec = s.to_owned();
                    if is_plugin_entry_enabled(entry) {
                        installed = true;
                    }
                    break;
                }
            }
        }
    }

    if let Some(providers_val) = read_json_file(&config_dir.join("plugin-providers.json")) {
        if let Some(arr) = providers_val.as_array() {
            for entry in arr {
                if entry.get("id").and_then(Value::as_str) == Some(PROVIDER_ID) {
                    installed = true;
                    if spec.is_empty() {
                        if let Some(s) = entry.get("spec").and_then(Value::as_str) {
                            spec = s.to_owned();
                        }
                    }
                    if entry.get("signedIn").and_then(Value::as_bool).unwrap_or(false) {
                        connected = true;
                    }
                    break;
                }
            }
        }
    }

    if !connected {
        if let Some(auth_val) = read_json_file(&config_dir.join("plugin-auth.json")) {
            if auth_val.as_object().is_some_and(|obj| obj.contains_key(PROVIDER_ID)) {
                connected = true;
            }
        }
    }

    (installed, connected, spec)
}

fn read_gateway_from_file(config_dir: &Path) -> Option<(bool, String, String)> {
    let gw = read_json_file(&config_dir.join("gateway.json"))?;
    let addr = gw.get("addr").and_then(Value::as_str).unwrap_or("127.0.0.1:3425");
    let pid = gw.get("pid").and_then(Value::as_i64).unwrap_or(0) as i32;
    let version = gw
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let running = pid > 0 && is_pid_alive(pid);
    let url = if addr.starts_with("http://") || addr.starts_with("https://") {
        addr.to_owned()
    } else {
        format!("http://{addr}")
    };
    Some((running, version, url))
}

/// Fast, non-blocking status probe reading Magpie's config files directly.
pub fn probe_status(active_model: &str, engine_ready: bool) -> MagpieStatus {
    let bin = find_magpie_binary();
    probe_status_at(
        bin.as_deref(),
        &tensamo_state_dir(),
        &magpie_config_dir(),
        active_model,
        engine_ready,
    )
}

fn probe_status_at(
    bin: Option<&Path>,
    state_dir: &Path,
    config_dir: &Path,
    active_model: &str,
    engine_ready: bool,
) -> MagpieStatus {
    let Some(bin) = bin else {
        return MagpieStatus {
            installed: false,
            running: false,
            last_error: "Magpie not found at /Applications/magpie.app".to_owned(),
            ..MagpieStatus::default()
        };
    };

    let mut st = MagpieStatus {
        installed: true,
        binary_path: bin.display().to_string(),
        gateway_url: "http://127.0.0.1:3425".to_owned(),
        ..MagpieStatus::default()
    };

    if let Some((running, version, url)) = read_gateway_from_file(config_dir) {
        st.running = running;
        st.version = version;
        st.gateway_url = url;
    } else if let Ok(out) = Command::new(bin)
        .args(["status", "--json"])
        .stdin(Stdio::null())
        .output()
    {
        if out.status.success() {
            if let Ok(v) = serde_json::from_slice::<Value>(&out.stdout) {
                st.running = v.get("running").and_then(Value::as_bool).unwrap_or(false);
                st.version = v
                    .get("version")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                st.gateway_url = v
                    .get("url")
                    .and_then(Value::as_str)
                    .unwrap_or("http://127.0.0.1:3425")
                    .to_owned();
            }
        }
    }

    let install_dir = state_dir.join("magpie-plugin");
    let (plugin_installed, plugin_connected, plugin_spec) =
        detect_plugin_state_from_config(config_dir, &install_dir);
    st.plugin_installed = plugin_installed;
    st.plugin_connected = plugin_connected;
    st.plugin_spec = plugin_spec;
    st.provider_registered = plugin_installed && plugin_connected;

    // Auto-refresh materialized plugin files when a newer Tensamo.app build is launched.
    if st.plugin_installed
        && st.plugin_spec == install_dir.to_string_lossy()
        && install_dir.is_dir()
    {
        let _ = materialize_plugin_files(&install_dir);
    }

    if st.provider_registered && engine_ready && !active_model.is_empty() {
        st.active_model_slug = format!("{PROVIDER_ID}/{active_model}");
    }

    st
}

fn has_legacy_custom_provider(config_dir: &Path) -> bool {
    let Some(val) = read_json_file(&config_dir.join("providers.json")) else {
        return false;
    };
    if let Some(arr) = val.get("providers").and_then(Value::as_array) {
        return arr
            .iter()
            .any(|p| p.get("id").and_then(Value::as_str) == Some(PROVIDER_ID));
    }
    if let Some(arr) = val.as_array() {
        return arr
            .iter()
            .any(|p| p.get("id").and_then(Value::as_str) == Some(PROVIDER_ID));
    }
    val.get("providers")
        .and_then(Value::as_object)
        .is_some_and(|obj| obj.contains_key(PROVIDER_ID))
}

fn parse_cli_json(stdout: &[u8]) -> Option<Value> {
    let text = String::from_utf8_lossy(stdout);
    let idx = text.find('{')?;
    serde_json::from_str::<Value>(&text[idx..]).ok()
}

fn run_magpie(bin: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("Failed to invoke magpie CLI: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
    if !out.status.success() {
        return Err(if !stderr.is_empty() { stderr } else { stdout });
    }
    Ok(stdout)
}

fn plugin_list_json(bin: &Path) -> Option<Value> {
    let out = Command::new(bin)
        .args(["plugin", "list", "--json"])
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_cli_json(&out.stdout)
}

/// One-click offline installation of the embedded `magpie-plugin-tensamo` plugin into Magpie.
pub fn install_plugin() -> Result<MagpieStatus, String> {
    let Some(bin) = find_magpie_binary() else {
        return Err("Magpie is not installed (/Applications/magpie.app)".to_owned());
    };

    let install_dir = plugin_install_dir();
    let install_dir_str = install_dir.to_string_lossy().to_string();
    materialize_plugin_files(&install_dir)?;

    let config_dir = magpie_config_dir();
    if has_legacy_custom_provider(&config_dir) {
        let _ = run_magpie(&bin, &["provider", "rm", PROVIDER_ID]);
    }

    let list = plugin_list_json(&bin);
    let mut existing_spec: Option<String> = None;
    let mut existing_enabled = true;
    let mut signed_in = false;

    if let Some(ref val) = list {
        if let Some(plugins) = val.get("plugins").and_then(Value::as_array) {
            for entry in plugins {
                let s = entry
                    .get("spec")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if is_tensamo_plugin_spec(s, &install_dir) {
                    existing_spec = Some(s.to_owned());
                    existing_enabled = is_plugin_entry_enabled(entry);
                    break;
                }
            }
        }
        if let Some(providers) = val.get("providers").and_then(Value::as_array) {
            for entry in providers {
                if entry.get("id").and_then(Value::as_str) == Some(PROVIDER_ID) {
                    signed_in = entry
                        .get("signedIn")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    break;
                }
            }
        }
    }

    if let Some(ref old_spec) = existing_spec {
        if old_spec != &install_dir_str && !Path::new(old_spec).exists() {
            let _ = run_magpie(&bin, &["plugin", "rm", old_spec]);
            existing_spec = None;
        }
    }

    match existing_spec {
        None => {
            run_magpie(&bin, &["plugin", "add", &install_dir_str])?;
        }
        Some(ref spec) if !existing_enabled => {
            run_magpie(&bin, &["plugin", "on", spec])?;
        }
        Some(_) => {}
    }

    if !signed_in {
        run_magpie(&bin, &["plugin", "login", PROVIDER_ID])?;
    }

    let _ = trigger_sync();

    let mut st = probe_status("", false);
    if !st.plugin_installed || !st.plugin_connected {
        if let Some(val) = plugin_list_json(&bin) {
            if let Some(plugins) = val.get("plugins").and_then(Value::as_array) {
                for entry in plugins {
                    let s = entry
                        .get("spec")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if is_tensamo_plugin_spec(s, &install_dir) && is_plugin_entry_enabled(entry) {
                        st.plugin_installed = true;
                        st.plugin_spec = s.to_owned();
                        break;
                    }
                }
            }
            if let Some(providers) = val.get("providers").and_then(Value::as_array) {
                for entry in providers {
                    if entry.get("id").and_then(Value::as_str) == Some(PROVIDER_ID)
                        && entry
                            .get("signedIn")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                    {
                        st.plugin_connected = true;
                        break;
                    }
                }
            }
            st.provider_registered = st.plugin_installed && st.plugin_connected;
        }
    }

    Ok(st)
}

/// Removes the Tensamo plugin from Magpie.
pub fn uninstall_plugin() -> Result<MagpieStatus, String> {
    let Some(bin) = find_magpie_binary() else {
        return Err("Magpie is not installed (/Applications/magpie.app)".to_owned());
    };

    let install_dir = plugin_install_dir();
    let (_, _, existing_spec) =
        detect_plugin_state_from_config(&magpie_config_dir(), &install_dir);
    let target_spec = if !existing_spec.is_empty() {
        existing_spec
    } else {
        install_dir.to_string_lossy().to_string()
    };

    let _ = run_magpie(&bin, &["plugin", "logout", PROVIDER_ID]);
    run_magpie(&bin, &["plugin", "rm", &target_spec])?;
    Ok(probe_status("", false))
}

/// Asks Magpie to refresh provider model lists immediately from `runtime.json`.
pub fn trigger_sync() -> Result<(), String> {
    let Some(bin) = find_magpie_binary() else {
        return Err("Magpie is not installed (/Applications/magpie.app)".to_owned());
    };
    run_magpie(&bin, &["sync"]).map(|_| ())
}

/// Spawns `magpie sync` detached so exiting Tensamo doesn't wait on the CLI.
pub fn spawn_detached_sync() {
    let Some(bin) = find_magpie_binary() else {
        return;
    };
    let _ = Command::new(bin)
        .args(["sync"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Assigns a coding agent in Magpie to use `tensamo/<model_id>`.
pub fn assign_agent(agent: &str, model_id: &str) -> Result<String, String> {
    let Some(bin) = find_magpie_binary() else {
        return Err("Magpie is not installed (/Applications/magpie.app)".to_owned());
    };
    let slug = format!("{PROVIDER_ID}/{model_id}");
    run_magpie(&bin, &[agent, &slug])?;
    Ok(slug)
}

/// Opens Magpie.app (bringing it up or starting its gateway).
pub fn open_app() -> Result<(), String> {
    let status = Command::new("/usr/bin/open")
        .args(["-a", "/Applications/magpie.app"])
        .status()
        .map_err(|e| format!("Failed to open Magpie.app: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err("Failed to launch /Applications/magpie.app".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn materialize_and_idempotency() {
        let tmp = make_temp_dir("tensamo-materialize");
        let dir = tmp.join("magpie-plugin");
        assert!(materialize_plugin_files(&dir).unwrap());
        assert_eq!(
            fs::read_to_string(dir.join("package.json")).unwrap(),
            EMBEDDED_PLUGIN_PKG
        );
        assert_eq!(
            fs::read_to_string(dir.join("index.mjs")).unwrap(),
            EMBEDDED_PLUGIN_INDEX
        );
        // Second call sees identical bytes and reports no change.
        assert!(!materialize_plugin_files(&dir).unwrap());
        // Overwriting triggers refresh.
        fs::write(dir.join("index.mjs"), "// outdated").unwrap();
        assert!(materialize_plugin_files(&dir).unwrap());
        assert_eq!(
            fs::read_to_string(dir.join("index.mjs")).unwrap(),
            EMBEDDED_PLUGIN_INDEX
        );
        let _ = fs::remove_dir_all(tmp);
    }

    #[test]
    fn runtime_json_written_atomically_with_0600_mode() {
        let tmp = make_temp_dir("tensamo-runtime");
        let path = tmp.join("runtime.json");
        let models = vec![
            RuntimeModelInfo {
                id: "unsloth/gemma-4-E4B-it-UD-MLX-4bit".to_owned(),
                name: "gemma-4-E4B-it".to_owned(),
                variant: "MLX-4BIT".to_owned(),
                architecture: "gemma4".to_owned(),
                capability: "chat".to_owned(),
                context: 131_072,
                has_vision: true,
                reasoning: false,
            },
            RuntimeModelInfo {
                id: "CohereLabs/cohere-transcribe-2.0-nano".to_owned(),
                name: "cohere-transcribe-2.0-nano".to_owned(),
                variant: "MLX".to_owned(),
                architecture: "cohere_asr".to_owned(),
                capability: "asr".to_owned(),
                context: 4_096,
                has_vision: false,
                reasoning: false,
            },
        ];
        write_runtime_ready_at(
            &path,
            54321,
            std::process::id(),
            "sk-secret",
            &models,
            Some("unsloth/gemma-4-E4B-it-UD-MLX-4bit"),
        )
        .unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let ready: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(ready["version"], 2);
        assert_eq!(ready["status"], "ready");
        assert_eq!(ready["enginePid"], std::process::id());
        assert_eq!(ready["baseUrl"], "http://127.0.0.1:54321");
        assert_eq!(ready["token"], "sk-secret");
        assert_eq!(ready["model"]["id"], "unsloth/gemma-4-E4B-it-UD-MLX-4bit");
        assert_eq!(ready["models"].as_array().unwrap().len(), 2);
        assert_eq!(ready["models"][1]["capability"], "asr");

        write_runtime_stopped_at(&path).unwrap();
        let mode2 = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode2, 0o600);
        let stopped: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(stopped["status"], "stopped");
        assert_eq!(stopped["enginePid"], 0);
        assert!(stopped.get("token").is_none());
        let _ = fs::remove_dir_all(tmp);
    }

    #[test]
    fn probe_status_reads_config_files_fast() {
        let tmp = make_temp_dir("tensamo-probe");
        let state_dir = tmp.join("state");
        let cfg_dir = tmp.join("cfg/magpie");
        let install_dir = state_dir.join("magpie-plugin");
        fs::create_dir_all(&install_dir).unwrap();
        fs::create_dir_all(&cfg_dir).unwrap();

        let fake_bin = tmp.join("magpie");
        fs::write(&fake_bin, "#!/bin/sh\nexit 0\n").unwrap();

        fs::write(
            cfg_dir.join("gateway.json"),
            serde_json::to_string(&json!({
                "addr": "127.0.0.1:3425",
                "pid": std::process::id(),
                "version": "0.1.6950",
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            cfg_dir.join("plugins.json"),
            serde_json::to_string(&json!({
                "plugins": [{ "spec": install_dir.to_string_lossy() }]
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            cfg_dir.join("plugin-providers.json"),
            serde_json::to_string(&json!([
                {
                    "id": "tensamo",
                    "spec": install_dir.to_string_lossy(),
                    "signedIn": true,
                }
            ]))
            .unwrap(),
        )
        .unwrap();

        let st = probe_status_at(
            Some(&fake_bin),
            &state_dir,
            &cfg_dir,
            "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
            true,
        );
        assert!(st.installed);
        assert!(st.running);
        assert_eq!(st.version, "0.1.6950");
        assert_eq!(st.gateway_url, "http://127.0.0.1:3425");
        assert!(st.plugin_installed);
        assert!(st.plugin_connected);
        assert!(st.provider_registered);
        assert_eq!(st.active_model_slug, "tensamo/unsloth/gemma-4-E4B-it-UD-MLX-4bit");
        // probe_status auto-materializes missing embedded files when plugin is registered at install_dir
        assert!(install_dir.join("index.mjs").is_file());
        let _ = fs::remove_dir_all(tmp);
    }
}
