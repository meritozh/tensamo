//! macOS Keychain storage for Tensamo's Network-mode API key.

use std::{fs::File, io::Read, process::Command};

const SERVICE: &str = "dev.tensamo.app";
const ACCOUNT: &str = "api-key";

pub fn get_api_key() -> Option<String> {
    let out = Command::new("/usr/bin/security")
        .args(["find-generic-password", "-s", SERVICE, "-a", ACCOUNT, "-w"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let key = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if key.is_empty() { None } else { Some(key) }
}

pub fn set_api_key(key: &str) -> Result<(), String> {
    let status = Command::new("/usr/bin/security")
        .args([
            "add-generic-password",
            "-U",
            "-s",
            SERVICE,
            "-a",
            ACCOUNT,
            "-w",
            key,
        ])
        .status()
        .map_err(|e| format!("Failed to invoke macOS security tool: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err("Failed to save API key to macOS Keychain".to_owned())
    }
}

pub fn delete_api_key() -> Result<(), String> {
    let _ = Command::new("/usr/bin/security")
        .args(["delete-generic-password", "-s", SERVICE, "-a", ACCOUNT])
        .status();
    Ok(())
}

pub fn generate_api_key() -> Result<String, String> {
    let mut bytes = [0u8; 16];
    let mut f = File::open("/dev/urandom").map_err(|e| e.to_string())?;
    f.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    let mut hex = String::with_capacity(35);
    hex.push_str("sk-");
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    set_api_key(&hex)?;
    Ok(hex)
}
