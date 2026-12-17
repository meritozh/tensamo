//! Magpie gateway bridge (`magpie` CLI integration).
//!
//! Tensamo does not expose an external server API of its own. Instead, its
//! inference engine binds an ephemeral `127.0.0.1:<port>` loopback socket
//! protected by a per-session random Bearer token, and registers itself as the
//! `tensamo` provider inside Magpie. Magpie becomes the sole unified gateway
//! for coding agents, LAN sharing, HTTPS/mTLS, keys, routing groups, and quotas.

use std::{
    path::{Path, PathBuf},
    process::Command,
};

use nsh_core::prelude::*;

const PROVIDER_ID: &str = "tensamo";
const PROVIDER_NAME: &str = "Tensamo";
const MAGPIE_APP_BIN: &str = "/Applications/magpie.app/Contents/MacOS/magpie";

/// Current connection and registration status with the local Magpie gateway.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct MagpieStatus {
    pub installed: bool,
    pub running: bool,
    pub version: String,
    pub gateway_url: String,
    pub binary_path: String,
    pub provider_registered: bool,
    pub active_model_slug: String,
    pub last_error: String,
}

pub fn find_magpie_binary() -> Option<PathBuf> {
    let app_bin = PathBuf::from(MAGPIE_APP_BIN);
    if app_bin.is_file() {
        return Some(app_bin);
    }
    for candidate in ["/opt/homebrew/bin/magpie", "/usr/local/bin/magpie"] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

pub fn probe_status(active_model: &str, engine_ready: bool) -> MagpieStatus {
    let Some(bin) = find_magpie_binary() else {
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
        ..MagpieStatus::default()
    };

    if let Ok(out) = Command::new(&bin).args(["status", "--json"]).output() {
        if out.status.success() {
            if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                st.running = v.get("running").and_then(|x| x.as_bool()).unwrap_or(false);
                st.version = v
                    .get("version")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_owned();
                st.gateway_url = v
                    .get("url")
                    .and_then(|x| x.as_str())
                    .unwrap_or("http://127.0.0.1:3425")
                    .to_owned();
            }
        }
    }

    st.provider_registered = provider_exists(&bin);
    if st.provider_registered && engine_ready && !active_model.is_empty() {
        st.active_model_slug = format!("{PROVIDER_ID}/{active_model}");
    }

    st
}

fn provider_exists(bin: &Path) -> bool {
    Command::new(bin)
        .args(["provider", "show", PROVIDER_ID])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Registers or updates the `tensamo` provider in Magpie pointing at our
/// internal loopback endpoint with a per-session Bearer token.
pub fn sync_provider(
    port: u32,
    engine: &str,
    model_id: &str,
    context_tokens: u32,
    internal_token: &str,
) -> Result<String, String> {
    let Some(bin) = find_magpie_binary() else {
        return Err("Magpie is not installed (/Applications/magpie.app)".to_owned());
    };

    let base = format!("http://127.0.0.1:{port}");
    let openai_url = format!("{base}/v1");
    let ctx_k = (context_tokens.max(32_768) / 1024).max(32);

    let exists = provider_exists(&bin);
    let mut args: Vec<String> = if exists {
        vec!["provider".into(), "set".into(), PROVIDER_ID.into()]
    } else {
        vec![
            "provider".into(),
            "add".into(),
            PROVIDER_NAME.into(),
            format!("id={PROVIDER_ID}"),
        ]
    };

    args.push(format!("url={openai_url}"));
    args.push(format!("anthropic={base}"));
    if engine == "splash" {
        args.push(format!("responses={openai_url}"));
    }
    args.push(format!("key={internal_token}"));
    args.push(format!("context={ctx_k}k"));
    args.push("free=yes".into());
    if !exists {
        args.push(format!("models={model_id}"));
    }

    let out = Command::new(&bin)
        .args(&args)
        .output()
        .map_err(|e| format!("Failed to invoke magpie CLI: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        return Err(if !stderr.is_empty() { stderr } else { stdout });
    }

    // Explicitly expose only the currently served model in Magpie.
    let models_out = Command::new(&bin)
        .args(["provider", "models", PROVIDER_ID, model_id])
        .output()
        .map_err(|e| format!("Failed to set Magpie models: {e}"))?;
    if !models_out.status.success() {
        let stderr = String::from_utf8_lossy(&models_out.stderr).trim().to_owned();
        if !stderr.is_empty() {
            return Err(stderr);
        }
    }

    // Attach Tensamo's app icon on initial registration when available.
    if !exists {
        if let Some(icon_path) = find_icon_path() {
            let _ = Command::new(&bin)
                .args(["provider", "icon", PROVIDER_ID])
                .arg(&icon_path)
                .output();
        }
    }

    Ok(format!("{PROVIDER_ID}/{model_id}"))
}

/// Clears exposed models on the `tensamo` provider (`models none`) while keeping
/// the provider entry, routing groups, and fallback settings intact in Magpie.
pub fn mark_offline() -> Result<(), String> {
    let Some(bin) = find_magpie_binary() else {
        return Ok(());
    };
    if !provider_exists(&bin) {
        return Ok(());
    }
    let out = Command::new(&bin)
        .args(["provider", "models", PROVIDER_ID, "none"])
        .output()
        .map_err(|e| format!("Failed to mark Magpie provider offline: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        if !stderr.is_empty() {
            return Err(stderr);
        }
    }
    Ok(())
}

/// Assigns a coding agent in Magpie to use `tensamo/<model_id>`.
pub fn assign_agent(agent: &str, model_id: &str) -> Result<String, String> {
    let Some(bin) = find_magpie_binary() else {
        return Err("Magpie is not installed (/Applications/magpie.app)".to_owned());
    };
    let slug = format!("{PROVIDER_ID}/{model_id}");
    let out = Command::new(&bin)
        .args([agent, &slug])
        .output()
        .map_err(|e| format!("Failed to invoke magpie CLI: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        return Err(if !stderr.is_empty() { stderr } else { stdout });
    }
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

fn find_icon_path() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(macos_dir) = exe.parent() {
            candidates.push(macos_dir.join("../Resources/nsh/assets/app-icon.png"));
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("apple/build/app-icon.png"));
        candidates.push(cwd.join("assets/app-icon.png"));
    }
    candidates.into_iter().find(|p| p.is_file())
}
