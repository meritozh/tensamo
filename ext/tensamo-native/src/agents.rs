//! Coding agent launcher (Claude Code, Codex, OpenCode, Pi) in the user's terminal.

use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

use nsh_core::prelude::*;

/// An installed macOS terminal emulator.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct TerminalApp {
    pub id: String,
    pub name: String,
    pub app_path: String,
}

/// Request to launch a coding agent wired to the running local model server.
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct AgentLaunchRequest {
    /// `"claude" | "codex" | "opencode" | "pi"`.
    pub agent: String,
    /// Server base URL, e.g. `"http://127.0.0.1:8000"`.
    pub base_url: String,
    /// Served model ID.
    pub model_id: String,
    /// Context window in tokens.
    pub context_tokens: u32,
    /// Whether Network-mode Keychain API key should be read by the script.
    pub use_keychain_key: bool,
    /// Preferred terminal bundle ID, e.g. `"com.apple.Terminal"`.
    pub terminal_id: String,
}

pub fn list_terminals() -> Vec<TerminalApp> {
    let candidates = [
        ("com.apple.Terminal", "Terminal", "/System/Applications/Utilities/Terminal.app"),
        ("com.mitchellh.ghostty", "Ghostty", "/Applications/Ghostty.app"),
        ("com.googlecode.iterm2", "iTerm2", "/Applications/iTerm.app"),
        ("dev.warp.Warp-Stable", "Warp", "/Applications/Warp.app"),
    ];
    let mut out = Vec::new();
    for (id, name, path) in candidates {
        if Path::new(path).exists() {
            out.push(TerminalApp {
                id: id.to_owned(),
                name: name.to_owned(),
                app_path: path.to_owned(),
            });
        }
    }
    if out.is_empty() {
        out.push(TerminalApp {
            id: "com.apple.Terminal".to_owned(),
            name: "Terminal".to_owned(),
            app_path: "/System/Applications/Utilities/Terminal.app".to_owned(),
        });
    }
    out
}

pub fn launch_agent(req: AgentLaunchRequest) -> Result<String, String> {
    let dir = cache_agents_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("Cannot create agents dir: {e}"))?;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let script_path = dir.join(format!("agent-{}-{stamp}.command", req.agent));

    let base = req.base_url.trim_end_matches('/');
    let model = shell_quote(&req.model_id);
    let ctx = req.context_tokens.max(32_768);
    let key_expr = if req.use_keychain_key {
        r#"TENSAMO_KEY="$(/usr/bin/security find-generic-password -s dev.tensamo.app -a api-key -w 2>/dev/null || echo local)""#
    } else {
        r#"TENSAMO_KEY="local""#
    };

    let body = match req.agent.as_str() {
        "claude" => format!(
            "#!/bin/zsh -l\n\
             rm -f \"$0\"\n\
             cd ~\n\
             {key_expr}\n\
             export ANTHROPIC_BASE_URL={}\n\
             export ANTHROPIC_AUTH_TOKEN=\"$TENSAMO_KEY\"\n\
             export ANTHROPIC_MODEL={model}\n\
             export ANTHROPIC_DEFAULT_OPUS_MODEL={model}\n\
             export ANTHROPIC_DEFAULT_SONNET_MODEL={model}\n\
             export ANTHROPIC_DEFAULT_HAIKU_MODEL={model}\n\
             export ANTHROPIC_SMALL_FAST_MODEL={model}\n\
             export CLAUDE_CODE_MAX_CONTEXT_TOKENS={ctx}\n\
             export CLAUDE_CODE_AUTO_COMPACT_WINDOW={ctx}\n\
             unset ANTHROPIC_API_KEY\n\
             export CLAUDE_CODE_USE_BEDROCK=0\n\
             export CLAUDE_CODE_USE_VERTEX=0\n\
             export CLAUDE_CODE_USE_FOUNDRY=0\n\
             exec claude --disallowedTools WebSearch --model {model} --permission-mode default\n",
            shell_quote(base)
        ),
        "codex" => {
            let compact = (ctx as u64 * 9 / 10).max(16_384);
            format!(
                "#!/bin/zsh -l\n\
                 rm -f \"$0\"\n\
                 cd ~\n\
                 {key_expr}\n\
                 export TENSAMO_API_KEY=\"$TENSAMO_KEY\"\n\
                 exec codex -c model={model} -c web_search=disabled -c model_provider=tensamo \\\n\
                   -c 'model_providers.tensamo={{name=\"Tensamo\",base_url=\"{base}/v1\",env_key=\"TENSAMO_API_KEY\",wire_api=\"responses\"}}' \\\n\
                   -c model_context_window={ctx} -c model_auto_compact_token_limit={compact}\n"
            )
        }
        "opencode" => {
            let max_out = (ctx / 4).min(32_768);
            let cfg = serde_json::json!({
                "provider": {
                    "tensamo": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Tensamo",
                        "options": { "baseURL": format!("{base}/v1"), "apiKey": "{env:TENSAMO_API_KEY}" },
                        "models": {
                            req.model_id.clone(): {
                                "name": req.model_id.clone(),
                                "limit": { "context": ctx, "output": max_out }
                            }
                        }
                    }
                }
            });
            format!(
                "#!/bin/zsh -l\n\
                 rm -f \"$0\"\n\
                 cd ~\n\
                 {key_expr}\n\
                 export TENSAMO_API_KEY=\"$TENSAMO_KEY\"\n\
                 export OPENCODE_CONFIG_CONTENT={}\n\
                 exec opencode\n",
                shell_quote(&cfg.to_string())
            )
        }
        "pi" => format!(
            "#!/bin/zsh -l\n\
             rm -f \"$0\"\n\
             cd ~\n\
             {key_expr}\n\
             export OPENAI_BASE_URL={}\n\
             export OPENAI_API_KEY=\"$TENSAMO_KEY\"\n\
             exec pi --model {model}\n",
            shell_quote(&format!("{base}/v1"))
        ),
        other => return Err(format!("Unsupported agent: {other}")),
    };

    fs::write(&script_path, body).map_err(|e| format!("Cannot write launcher script: {e}"))?;
    fs::set_permissions(&script_path, fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("Cannot chmod launcher script: {e}"))?;

    let terminals = list_terminals();
    let chosen = terminals
        .iter()
        .find(|t| t.id == req.terminal_id)
        .or_else(|| terminals.first())
        .ok_or_else(|| "No terminal emulator found".to_owned())?;

    let status = if chosen.id == "com.mitchellh.ghostty" {
        Command::new("/usr/bin/open")
            .args([
                "-n",
                "-a",
                &chosen.app_path,
                "--args",
                "--wait-after-command=true",
                "-e",
            ])
            .arg(&script_path)
            .status()
    } else {
        Command::new("/usr/bin/open")
            .args(["-a", &chosen.app_path])
            .arg(&script_path)
            .status()
    }
    .map_err(|e| format!("Failed to open {}: {e}", chosen.name))?;

    if !status.success() {
        return Err(format!("Terminal {} exited with error", chosen.name));
    }
    Ok(chosen.name.clone())
}

fn cache_agents_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join("Library/Caches/dev.tensamo.app/agents")
    } else {
        PathBuf::from("/tmp/tensamo-agents")
    }
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', r"'\''"))
}
