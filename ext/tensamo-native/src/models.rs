//! Local model discovery from Hugging Face cache for Tensa-compatible checkpoints.

use std::{
    fs,
    path::{Path, PathBuf},
};

use nsh_core::prelude::*;
use serde_json::Value;

/// A model discovered on this Mac (or inspected by path).
#[derive(Debug, Clone, Default, PartialEq, JsObject)]
pub struct LocalModelInfo {
    /// Canonical model ID, e.g. `"unsloth/gemma-4-E4B-it-UD-MLX-4bit"`.
    pub id: String,
    /// Friendly display name.
    pub name: String,
    /// Repository owner, e.g. `"unsloth"` or `"mlx-community"`.
    pub owner: String,
    /// Quant / variant tag, e.g. `"MLX-4bit"` or `"UD-Q4_K_M"`.
    pub variant: String,
    /// Format: `"mlx"`, `"gguf"`, or `"unknown"`.
    pub format: String,
    /// Architecture / model_type from config.json or GGUF, e.g. `"gemma4"`, `"qwen4"`, `"qwen3_5_moe"`.
    pub architecture: String,
    /// Absolute local snapshot directory or GGUF path.
    pub path: String,
    /// Total weight bytes on disk.
    pub size_bytes: f64,
    /// Bytes belonging to a streamed PLE/n-gram table (if detected).
    pub streamed_bytes: f64,
    /// Native context window in tokens.
    pub native_context: u32,
    /// Estimated KV elements per token (for memory fit projection).
    pub kv_elements_per_token: f64,
    /// Whether vision / multimodal tower is present.
    pub has_vision: bool,
    /// Whether MTP (multi-token prediction) weights are present.
    pub has_mtp: bool,
    /// Compatible engines (`["tensa"]` when supported by Tensa).
    pub supported_engines: Vec<String>,
    /// Compatibility note (empty when fully supported by real engines).
    pub compatibility_note: String,
}

pub fn scan_local_models() -> Vec<LocalModelInfo> {
    let mut results = Vec::new();
    let mut seen_ids = std::collections::HashSet::new();

    for hub_dir in candidate_hf_hub_dirs() {
        let Ok(entries) = fs::read_dir(&hub_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(dir_name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(repo_slug) = dir_name.strip_prefix("models--") else {
                continue;
            };
            let Some((owner, repo)) = repo_slug.split_once("--") else {
                continue;
            };
            // Skip draft-only helper repos.
            let lower = repo.to_ascii_lowercase();
            if lower.contains("dflash") {
                continue;
            }
            let Some(snapshot) = resolve_latest_snapshot(&path) else {
                continue;
            };
            let id = format!("{owner}/{repo}");
            if !seen_ids.insert(id.clone()) {
                continue;
            }
            if let Some(info) = inspect_snapshot(&id, owner, repo, &snapshot) {
                results.push(info);
            }
        }
    }

    results.sort_by(|a, b| a.id.cmp(&b.id));
    results
}

pub fn inspect_model_path(path_str: &str) -> Result<LocalModelInfo, String> {
    let path = PathBuf::from(path_str);
    if !path.exists() {
        return Err(format!("Path does not exist: {path_str}"));
    }
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("local-model")
        .to_owned();
    let dir = if path.is_file() {
        path.parent().unwrap_or(&path).to_path_buf()
    } else {
        path.clone()
    };
    inspect_snapshot(&name, "local", &name, &dir)
        .ok_or_else(|| format!("No recognizable model weights found in {path_str}"))
}

fn candidate_hf_hub_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(v) = std::env::var("HF_HUB_CACHE") {
        if !v.is_empty() {
            dirs.push(PathBuf::from(v));
        }
    }
    if let Ok(v) = std::env::var("HF_HOME") {
        if !v.is_empty() {
            dirs.push(PathBuf::from(v).join("hub"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let default_hub = PathBuf::from(home).join(".cache/huggingface/hub");
        if !dirs.contains(&default_hub) {
            dirs.push(default_hub);
        }
    }
    dirs
}

fn resolve_latest_snapshot(model_root: &Path) -> Option<PathBuf> {
    let snapshots = model_root.join("snapshots");
    if snapshots.is_dir() {
        let refs_main = model_root.join("refs/main");
        if let Ok(rev) = fs::read_to_string(&refs_main) {
            let rev = rev.trim();
            let candidate = snapshots.join(rev);
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
        if let Some(found) = fs::read_dir(&snapshots)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .find(|p| p.is_dir())
        {
            return Some(found);
        }
    }
    let local = model_root.join("local");
    if local.is_dir() {
        return Some(local);
    }
    None
}

fn inspect_snapshot(id: &str, owner: &str, repo: &str, snapshot: &Path) -> Option<LocalModelInfo> {
    let mut total_bytes: u64 = 0;
    let mut has_safetensors = false;
    let mut has_gguf = false;
    let mut has_mmproj = false;

    fn scan_weight_files(
        dir: &Path,
        depth: usize,
        total_bytes: &mut u64,
        has_safetensors: &mut bool,
        has_gguf: &mut bool,
        has_mmproj: &mut bool,
    ) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let fname = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let meta = fs::metadata(&path).ok(); // follows symlinks into blobs/
            if meta.as_ref().is_some_and(|m| m.is_dir()) {
                if depth < 2 && !fname.starts_with('.') {
                    scan_weight_files(&path, depth + 1, total_bytes, has_safetensors, has_gguf, has_mmproj);
                }
                continue;
            }
            let len = meta.map(|m| m.len()).unwrap_or(0);
            if fname.ends_with(".safetensors") {
                *has_safetensors = true;
                *total_bytes = total_bytes.saturating_add(len);
            } else if fname.ends_with(".gguf") {
                *has_gguf = true;
                if fname.contains("mmproj") {
                    *has_mmproj = true;
                }
                *total_bytes = total_bytes.saturating_add(len);
            }
        }
    }

    scan_weight_files(
        snapshot,
        0,
        &mut total_bytes,
        &mut has_safetensors,
        &mut has_gguf,
        &mut has_mmproj,
    );

    if !has_safetensors && !has_gguf {
        return None;
    }

    let format = if has_gguf && !has_safetensors {
        "gguf".to_owned()
    } else if has_safetensors {
        "mlx".to_owned()
    } else {
        "unknown".to_owned()
    };

    let config_val = fs::read_to_string(snapshot.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok());

    let architecture = extract_architecture(config_val.as_ref(), repo, snapshot);
    let native_context = extract_context(config_val.as_ref());
    let has_vision = has_mmproj || extract_has_vision(config_val.as_ref());
    let has_mtp = extract_has_mtp(config_val.as_ref(), repo);
    let kv_elements_per_token = estimate_kv_elements(config_val.as_ref());
    let variant = infer_variant(repo, &format, config_val.as_ref());
    let name = clean_model_name(repo);

    let (supported_engines, compatibility_note) =
        classify_engines(&architecture, &format, repo);

    Some(LocalModelInfo {
        id: id.to_owned(),
        name,
        owner: owner.to_owned(),
        variant,
        format,
        architecture,
        path: snapshot.display().to_string(),
        size_bytes: total_bytes as f64,
        streamed_bytes: 0.0,
        native_context,
        kv_elements_per_token,
        has_vision,
        has_mtp,
        supported_engines,
        compatibility_note,
    })
}

fn extract_architecture(cfg: Option<&Value>, repo: &str, snapshot: &Path) -> String {
    let lower = repo.to_ascii_lowercase();
    if snapshot.join("decision_config.json").is_file() || lower.contains("strands-decider") {
        return "strands_decider".to_owned();
    }
    if snapshot.join("cfm_estimator.safetensors").is_file() || lower.contains("indextts") {
        return "index_tts".to_owned();
    }
    if snapshot.join("flux1-schnell.safetensors").is_file()
        || lower.contains("flux.1-schnell")
        || lower.contains("flux-schnell")
    {
        return "flux_schnell".to_owned();
    }
    if snapshot.join("diffusion_models").is_dir() || lower.contains("ltx-2") {
        return "ltx".to_owned();
    }
    if snapshot.join("split_files").is_dir()
        || lower.contains("wan_2.2")
        || lower.contains("wan-2.2")
        || lower.contains("wan2.2")
    {
        return "wan".to_owned();
    }
    if (snapshot.join("dit").is_dir() && snapshot.join("lm").is_dir())
        || lower.contains("ace-music")
    {
        return "ace_music".to_owned();
    }
    if lower.contains("voxcpm") {
        return "voxcpm".to_owned();
    }
    if lower.contains("unlimited-svg") {
        return "unlimited_svg".to_owned();
    }
    if lower.contains("realtime1-mini") || lower.contains("fish-realtime") {
        return "fish_realtime".to_owned();
    }
    if let Some(v) = cfg {
        if v.get("alignment_head_config").is_some()
            || v.get("architectures")
                .and_then(|a| a.as_array())
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str())
                        .any(|s| s.to_ascii_lowercase().contains("cohereasr"))
                })
        {
            return "cohere_asr".to_owned();
        }
        if let Some(mt) = v.get("model_type").and_then(|x| x.as_str()) {
            return mt.to_owned();
        }
        if let Some(mt) = v
            .get("text_config")
            .and_then(|t| t.get("model_type"))
            .and_then(|x| x.as_str())
        {
            return mt.to_owned();
        }
    }
    if lower.contains("cohere-transcribe") || lower.contains("cohere_asr") {
        "cohere_asr".to_owned()
    } else if lower.contains("qwen4") {
        "qwen4".to_owned()
    } else if lower.contains("qwen3.8") || lower.contains("qwen3_8") {
        "qwen3_8".to_owned()
    } else if lower.contains("qwen3.6") || lower.contains("qwen3_6") {
        "qwen3_6_moe".to_owned()
    } else if lower.contains("gemma-4") || lower.contains("gemma4") {
        "gemma4".to_owned()
    } else if lower.contains("flint") {
        "flint".to_owned()
    } else if lower.contains("inkling") {
        "inkling2".to_owned()
    } else {
        "unknown".to_owned()
    }
}

fn extract_context(cfg: Option<&Value>) -> u32 {
    if let Some(v) = cfg {
        let tc = v.get("text_config").unwrap_or(v);
        for key in ["max_position_embeddings", "context_length", "max_seq_len"] {
            if let Some(n) = tc.get(key).and_then(|x| x.as_u64()) {
                return n.min(u32::MAX as u64) as u32;
            }
        }
    }
    131_072
}

fn extract_has_vision(cfg: Option<&Value>) -> bool {
    let Some(v) = cfg else { return false };
    v.get("vision_config").is_some()
        || v.get("visual").is_some()
        || v.get("image_token_id").is_some()
}

fn extract_has_mtp(cfg: Option<&Value>, repo: &str) -> bool {
    if repo.to_ascii_lowercase().contains("mtp") {
        return true;
    }
    let Some(v) = cfg else { return false };
    let tc = v.get("text_config").unwrap_or(v);
    tc.get("num_nextn_predict_layers")
        .and_then(|x| x.as_u64())
        .unwrap_or(0)
        > 0
}

fn estimate_kv_elements(cfg: Option<&Value>) -> f64 {
    let Some(v) = cfg else {
        return 65_536.0;
    };
    let tc = v.get("text_config").unwrap_or(v);
    let layers = tc
        .get("num_hidden_layers")
        .and_then(|x| x.as_u64())
        .unwrap_or(32) as f64;
    let kv_heads = tc
        .get("num_key_value_heads")
        .and_then(|x| x.as_u64())
        .unwrap_or(8) as f64;
    let head_dim = tc
        .get("head_dim")
        .and_then(|x| x.as_u64())
        .unwrap_or_else(|| {
            let hidden = tc.get("hidden_size").and_then(|x| x.as_u64()).unwrap_or(4096);
            let heads = tc
                .get("num_attention_heads")
                .and_then(|x| x.as_u64())
                .unwrap_or(32)
                .max(1);
            hidden / heads
        }) as f64;
    // Hybrid models (e.g. GDN + attention) have fewer full-attention layers.
    let full_interval = tc
        .get("full_attention_interval")
        .and_then(|x| x.as_u64())
        .unwrap_or(1)
        .max(1) as f64;
    let attn_layers = (layers / full_interval).max(1.0);
    attn_layers * kv_heads * head_dim * 2.0
}

fn infer_variant(repo: &str, format: &str, cfg: Option<&Value>) -> String {
    let upper = repo.to_ascii_uppercase();
    for tag in [
        "UD-Q4_K_XL",
        "UD-Q4_K_M",
        "UD-IQ3_XXS",
        "UD-Q2_K_XL",
        "OQ4E-MTP",
        "MLX-4BIT",
        "4BIT",
        "8BIT",
        "Q4_K_M",
        "Q8_0",
        "BF16",
    ] {
        if upper.contains(tag) {
            return tag.to_owned();
        }
    }
    if let Some(bits) = cfg
        .and_then(|v| v.get("quantization"))
        .and_then(|q| q.get("bits"))
        .and_then(|b| b.as_u64())
    {
        return format!("{}-{bits}bit", format.to_ascii_uppercase());
    }
    format.to_ascii_uppercase()
}

fn clean_model_name(repo: &str) -> String {
    let mut s = repo.to_owned();
    for suffix in [
        "-GGUF",
        "-UD-MLX-4bit",
        "-MLX-4bit",
        "-4bit",
        "-oQ4e-mtp",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.to_owned();
        }
    }
    s
}

pub fn model_capability(arch: &str, id: &str) -> &'static str {
    let a = arch.to_ascii_lowercase();
    let r = id.to_ascii_lowercase();
    if a.contains("cohere_asr")
        || a.contains("cohere-asr")
        || a.contains("cohere_transcribe")
        || r.contains("cohere-transcribe")
        || r.contains("cohere_asr")
    {
        return "asr";
    }
    if a.contains("voxcpm") || a.contains("index_tts") || r.contains("voxcpm") || r.contains("indextts") {
        return "tts";
    }
    if a.contains("ace_music") || r.contains("ace-music") {
        return "music";
    }
    if a.contains("ltx")
        || a.contains("wan")
        || r.contains("ltx-2")
        || r.contains("wan_2.2")
        || r.contains("wan-2.2")
        || r.contains("wan2.2")
    {
        return "video";
    }
    if a.contains("flux") || r.contains("flux.1-schnell") || r.contains("flux-schnell") {
        return "image";
    }
    if a.contains("unlimited_svg") || r.contains("unlimited-svg") {
        return "svg";
    }
    if a.contains("fish_realtime") || r.contains("realtime1-mini") || r.contains("fish-realtime") {
        return "realtime";
    }
    if a.contains("strands_decider") || r.contains("strands-decider") {
        return "decide";
    }
    "chat"
}

fn classify_engines(arch: &str, format: &str, repo: &str) -> (Vec<String>, String) {
    let a = arch.to_ascii_lowercase();
    let r = repo.to_ascii_lowercase();
    let mut engines = Vec::new();

    // Tensa's Metal host compiles all default Tensa model families unconditionally so users
    // choose which models to download and load at runtime.
    let is_tensa_family = a.contains("qwen4")
        || a.contains("gemma4")
        || a.contains("cohere_asr")
        || a.contains("cohere_transcribe")
        || a.contains("voxcpm")
        || a.contains("index_tts")
        || a.contains("ace_music")
        || a.contains("ltx")
        || a.contains("wan")
        || a.contains("flux_schnell")
        || a.contains("unlimited_svg")
        || a.contains("fish_realtime")
        || a.contains("strands_decider")
        || r.contains("qwen4")
        || r.contains("gemma-4")
        || r.contains("gemma4")
        || r.contains("cohere-transcribe")
        || r.contains("voxcpm")
        || r.contains("indextts")
        || r.contains("ace-music")
        || r.contains("ltx-2")
        || r.contains("wan_2.2")
        || r.contains("wan-2.2")
        || r.contains("flux.1-schnell")
        || r.contains("unlimited-svg")
        || r.contains("realtime1-mini")
        || r.contains("strands-decider");
    let tensa_ok = is_tensa_family && format == "mlx";

    if tensa_ok {
        engines.push("tensa".to_owned());
    }

    let note = if !tensa_ok {
        format!("Architecture '{arch}' ({format}) is not supported by Tensa (requires MLX/safetensors Tensa checkpoint).")
    } else {
        String::new()
    };

    (engines, note)
}
