//! Minimal standard Hugging Face Hub downloader for `tensamo-tensa-host`.
//!
//! Speaks only the standard Hugging Face Hub read-only HTTP protocol (`HF_ENDPOINT`),
//! so it works uniformly with official `https://huggingface.co`, HF mirrors like
//! `https://hf-mirror.com`, and Tensamo's local loopback ModelScope-to-HF adapter
//! (`http://127.0.0.1:<port>`). Writes into the standard `~/.cache/huggingface/hub` layout.

use std::{
    collections::BTreeSet,
    fs,
    path::{Component, Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use reqwest::{
    Client, StatusCode,
    header::{AUTHORIZATION, CONTENT_RANGE, HeaderValue, RANGE},
    redirect,
};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use tokio::io::AsyncWriteExt;
use url::Url;

pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
pub const DEFAULT_TOKENIZER_REPO: &str = "mlx-community/Qwen4-35B-A3B-4bit-text";

#[derive(Debug, Clone)]
pub struct DownloadProgress {
    pub repo_id: String,
    pub file: String,
    pub file_index: usize,
    pub total_files: usize,
    pub batch_bytes: u64,
    pub batch_total_bytes: u64,
}

pub type ProgressCallback = Arc<dyn Fn(DownloadProgress) + Send + Sync>;

#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub model_dir: PathBuf,
    pub tokenizer_path: PathBuf,
    pub chat_template_path: Option<PathBuf>,
}

pub struct HubConfig {
    pub endpoint: String,
    pub token: Option<SecretString>,
    pub offline: bool,
    pub progress: Option<ProgressCallback>,
}

impl HubConfig {
    pub fn from_env(endpoint_override: Option<String>, offline: bool) -> Self {
        let endpoint = endpoint_override
            .or_else(|| std::env::var("HF_ENDPOINT").ok())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_owned());
        let token = std::env::var("HF_TOKEN")
            .or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .map(SecretString::from);
        Self {
            endpoint,
            token,
            offline,
            progress: None,
        }
    }
}

pub async fn resolve_or_download(
    model_dir: Option<&Path>,
    model_id: &str,
    cfg: &HubConfig,
) -> Result<ResolvedModel> {
    let cache_dir = hf_cache_dir();

    let resolved_dir = if let Some(dir) = model_dir.filter(|p| p.is_dir()) {
        dir.to_path_buf()
    } else {
        let repo_id = model_id.trim();
        validate_repo_id(repo_id)?;
        if let Some(cached) = find_cached_snapshot(&cache_dir, repo_id, false) {
            cached
        } else if cfg.offline {
            bail!(
                "model `{repo_id}` is not cached in {} and --offline is set",
                cache_dir.display()
            );
        } else {
            download_repo(repo_id, &cache_dir, cfg, false).await?
        }
    };

    let tokenizer_path = if resolved_dir.join("tokenizer.json").is_file() {
        resolved_dir.join("tokenizer.json")
    } else if let Some(cached_tok) = find_cached_snapshot(&cache_dir, DEFAULT_TOKENIZER_REPO, true) {
        cached_tok.join("tokenizer.json")
    } else if cfg.offline {
        bail!(
            "{} has no tokenizer.json and companion `{DEFAULT_TOKENIZER_REPO}` is not cached (--offline is set)",
            resolved_dir.display()
        );
    } else {
        let tok_dir = download_repo(DEFAULT_TOKENIZER_REPO, &cache_dir, cfg, true).await?;
        let tok = tok_dir.join("tokenizer.json");
        if !tok.is_file() {
            bail!("companion repo `{DEFAULT_TOKENIZER_REPO}` did not provide tokenizer.json");
        }
        tok
    };

    let chat_template_path = tokenizer_path
        .parent()
        .map(|p| p.join("chat_template.jinja"))
        .filter(|p| p.is_file())
        .or_else(|| {
            let in_model = resolved_dir.join("chat_template.jinja");
            in_model.is_file().then_some(in_model)
        });

    Ok(ResolvedModel {
        model_dir: resolved_dir,
        tokenizer_path,
        chat_template_path,
    })
}

fn hf_cache_dir() -> PathBuf {
    if let Ok(v) = std::env::var("HF_HUB_CACHE")
        && !v.trim().is_empty()
    {
        return PathBuf::from(v);
    }
    if let Ok(v) = std::env::var("HF_HOME")
        && !v.trim().is_empty()
    {
        return PathBuf::from(v).join("hub");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_owned());
    PathBuf::from(home).join(".cache/huggingface/hub")
}

fn repo_dirname(repo_id: &str) -> String {
    format!("models--{}", repo_id.replace('/', "--"))
}

fn find_cached_snapshot(cache_dir: &Path, repo_id: &str, tokenizer_only: bool) -> Option<PathBuf> {
    let repo_dir = cache_dir.join(repo_dirname(repo_id));
    let snapshots = repo_dir.join("snapshots");
    if !snapshots.is_dir() {
        return None;
    }
    let ready = |dir: &Path| {
        if tokenizer_only {
            dir.join("tokenizer.json").is_file()
        } else {
            is_complete_model_snapshot(dir)
        }
    };
    if let Ok(rev) = fs::read_to_string(repo_dir.join("refs/main")) {
        let cand = snapshots.join(rev.trim());
        if ready(&cand) {
            return Some(cand);
        }
    }
    fs::read_dir(&snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| ready(p))
}

fn is_complete_model_snapshot(dir: &Path) -> bool {
    if !dir.join("config.json").is_file() {
        return false;
    }
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let Ok(raw) = fs::read_to_string(&index) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return false;
        };
        let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) else {
            return false;
        };
        let shards: BTreeSet<&str> = wm.values().filter_map(|v| v.as_str()).collect();
        return !shards.is_empty()
            && shards.into_iter().all(|s| {
                validate_rel_path(s).is_ok()
                    && fs::metadata(dir.join(s)).is_ok_and(|m| m.is_file() && m.len() > 0)
            });
    }
    fs::metadata(dir.join("model.safetensors")).is_ok_and(|m| m.is_file() && m.len() > 0)
}

#[derive(Deserialize)]
struct RepoInfo {
    sha: String,
    #[serde(default)]
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct LfsInfo {
    sha256: String,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(rename = "blobId", default)]
    blob_id: Option<String>,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<LfsInfo>,
}

impl Sibling {
    fn blob_key_and_size(&self) -> Option<(&str, Option<u64>)> {
        if let Some(ref lfs) = self.lfs
            && is_hex_blob(&lfs.sha256)
        {
            return Some((lfs.sha256.as_str(), lfs.size.or(self.size)));
        }
        if let Some(ref id) = self.blob_id
            && is_hex_blob(id)
        {
            return Some((id.as_str(), self.size));
        }
        None
    }
}

async fn download_repo(
    repo_id: &str,
    cache_dir: &Path,
    cfg: &HubConfig,
    tokenizer_only: bool,
) -> Result<PathBuf> {
    let base = validate_endpoint(&cfg.endpoint)?;
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(180))
        .redirect(no_downgrade_redirect())
        .user_agent(format!("tensamo-tensa-host/{}", env!("CARGO_PKG_VERSION")))
        .build()
        .context("failed to build HTTP client")?;

    let api_url = build_api_url(&base, repo_id)?;
    let mut req = client.get(api_url.clone());
    if let Some(ref tok) = cfg.token {
        req = req.header(AUTHORIZATION, bearer(tok)?);
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed querying hub metadata at {api_url}"))?;
    if !resp.status().is_success() {
        bail!("hub returned HTTP {} for `{repo_id}`", resp.status());
    }
    let info: RepoInfo = resp.json().await.context("invalid hub metadata JSON")?;
    if info.sha.is_empty()
        || !info
            .sha
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        bail!("invalid commit SHA `{}` from hub", info.sha);
    }

    let files: Vec<Sibling> = info
        .siblings
        .into_iter()
        .filter(|s| want_file(&s.rfilename, tokenizer_only))
        .collect();
    if files.is_empty() {
        bail!("no matching files found in `{repo_id}`");
    }

    let repo_dir = cache_dir.join(repo_dirname(repo_id));
    let snapshot_dir = repo_dir.join("snapshots").join(&info.sha);
    let blobs_dir = repo_dir.join("blobs");
    tokio::fs::create_dir_all(&snapshot_dir).await?;

    let mut reused_bytes = 0_u64;
    let mut pending = Vec::new();
    for sib in &files {
        validate_rel_path(&sib.rfilename)?;
        let dest = snapshot_dir.join(&sib.rfilename);
        if let Some((blob, expected_sz)) = sib.blob_key_and_size() {
            let blob_path = blobs_dir.join(blob);
            if let Ok(meta) = tokio::fs::metadata(&blob_path).await
                && meta.is_file()
                && meta.len() > 0
                && expected_sz.is_none_or(|sz| meta.len() == sz)
            {
                link_blob(&dest, &sib.rfilename, blob).await?;
                reused_bytes = reused_bytes.saturating_add(meta.len());
                continue;
            }
        } else if tokio::fs::metadata(&dest)
            .await
            .is_ok_and(|m| m.is_file() && m.len() > 0)
        {
            continue;
        }
        pending.push(sib);
    }

    let total_files = pending.len();
    let batch_total: u64 = reused_bytes.saturating_add(
        pending
            .iter()
            .map(|s| s.blob_key_and_size().and_then(|(_, sz)| sz).or(s.size).unwrap_or(0))
            .sum::<u64>(),
    );
    let mut completed_bytes = reused_bytes;

    for (idx, sib) in pending.iter().enumerate() {
        let rel = &sib.rfilename;
        let dest = snapshot_dir.join(rel);
        let url = build_resolve_url(&base, repo_id, &info.sha, rel)?;
        let target = if let Some((blob, _)) = sib.blob_key_and_size() {
            tokio::fs::create_dir_all(&blobs_dir).await?;
            blobs_dir.join(blob)
        } else {
            if let Some(p) = dest.parent() {
                tokio::fs::create_dir_all(p).await?;
            }
            dest.clone()
        };

        let size = download_file(
            &client,
            &url,
            &target,
            cfg.token.as_ref(),
            cfg.progress.as_ref(),
            repo_id,
            rel,
            idx + 1,
            total_files,
            completed_bytes,
            batch_total,
        )
        .await
        .with_context(|| format!("failed downloading `{rel}` from `{repo_id}`"))?;

        if let Some((blob, _)) = sib.blob_key_and_size() {
            link_blob(&dest, rel, blob).await?;
        }
        completed_bytes = completed_bytes.saturating_add(size);
    }

    let refs_dir = repo_dir.join("refs");
    let _ = tokio::fs::create_dir_all(&refs_dir).await;
    let _ = tokio::fs::write(refs_dir.join("main"), &info.sha).await;
    Ok(snapshot_dir)
}

#[allow(clippy::too_many_arguments)]
async fn download_file(
    client: &Client,
    url: &Url,
    dest: &Path,
    token: Option<&SecretString>,
    progress: Option<&ProgressCallback>,
    repo_id: &str,
    rel_name: &str,
    file_index: usize,
    total_files: usize,
    batch_before: u64,
    batch_total: u64,
) -> Result<u64> {
    let mut part_os = dest.as_os_str().to_os_string();
    part_os.push(".part");
    let part_path = PathBuf::from(part_os);
    let existing = tokio::fs::metadata(&part_path)
        .await
        .map(|m| m.len())
        .unwrap_or(0);

    let mut req = client.get(url.clone());
    if let Some(tok) = token {
        req = req.header(AUTHORIZATION, bearer(tok)?);
    }
    if existing > 0 {
        req = req.header(RANGE, format!("bytes={existing}-"));
    }

    let mut resp = req.send().await?;
    let initial = match resp.status() {
        StatusCode::PARTIAL_CONTENT if existing > 0 => {
            let valid_start = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.strip_prefix("bytes "))
                .and_then(|s| s.split('-').next())
                .and_then(|s| s.trim().parse::<u64>().ok())
                == Some(existing);
            if valid_start {
                existing
            } else {
                drop(resp);
                let _ = tokio::fs::remove_file(&part_path).await;
                let mut retry = client.get(url.clone());
                if let Some(tok) = token {
                    retry = retry.header(AUTHORIZATION, bearer(tok)?);
                }
                resp = retry.send().await?;
                if resp.status() != StatusCode::OK {
                    bail!("HTTP {} downloading {rel_name}", resp.status());
                }
                0
            }
        }
        StatusCode::OK => 0,
        StatusCode::RANGE_NOT_SATISFIABLE if existing > 0 => {
            tokio::fs::rename(&part_path, dest).await?;
            return Ok(existing);
        }
        other => bail!("HTTP {other} downloading {rel_name}"),
    };

    let mut file = if initial > 0 {
        tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .await?
    } else {
        tokio::fs::File::create(&part_path).await?
    };

    let expected_chunk = resp.content_length();
    let mut received = 0_u64;
    let mut last_emit = Instant::now();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        file.write_all(&bytes).await?;
        received = received.saturating_add(bytes.len() as u64);
        if let Some(cb) = progress
            && last_emit.elapsed() >= Duration::from_millis(250)
        {
            cb(DownloadProgress {
                repo_id: repo_id.to_owned(),
                file: rel_name.to_owned(),
                file_index,
                total_files,
                batch_bytes: batch_before.saturating_add(initial).saturating_add(received),
                batch_total_bytes: batch_total,
            });
            last_emit = Instant::now();
        }
    }
    file.flush().await?;
    drop(file);

    if let Some(exp) = expected_chunk
        && received != exp
    {
        bail!("incomplete download for {rel_name}: received {received} of {exp} bytes");
    }
    let final_size = initial.saturating_add(received);
    if final_size == 0 {
        let _ = tokio::fs::remove_file(&part_path).await;
        bail!("downloaded file {rel_name} is empty");
    }
    tokio::fs::rename(&part_path, dest).await?;
    if let Some(cb) = progress {
        cb(DownloadProgress {
            repo_id: repo_id.to_owned(),
            file: rel_name.to_owned(),
            file_index,
            total_files,
            batch_bytes: batch_before.saturating_add(final_size),
            batch_total_bytes: batch_total,
        });
    }
    Ok(final_size)
}

async fn link_blob(dest: &Path, rel_name: &str, blob: &str) -> Result<()> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let mut rel_target = PathBuf::new();
    for _ in 0..rel_name.matches('/').count().saturating_add(2) {
        rel_target.push("..");
    }
    rel_target.push("blobs");
    rel_target.push(blob);
    if tokio::fs::symlink_metadata(dest).await.is_ok() {
        let _ = tokio::fs::remove_file(dest).await;
    }
    tokio::fs::symlink(&rel_target, dest).await?;
    Ok(())
}

fn want_file(name: &str, tokenizer_only: bool) -> bool {
    if tokenizer_only {
        return matches!(
            name,
            "tokenizer.json" | "tokenizer_config.json" | "chat_template.jinja"
        );
    }
    let base = name.rsplit('/').next().unwrap_or(name);
    name.ends_with(".safetensors")
        || matches!(
            base,
            "config.json"
                | "model.safetensors.index.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "special_tokens_map.json"
                | "processor_config.json"
                | "chat_template.jinja"
                | "generation_config.json"
        )
}

fn build_api_url(base: &Url, repo_id: &str) -> Result<Url> {
    let (owner, name) = repo_id.split_once('/').context("invalid repo_id")?;
    let mut url = base.clone();
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("invalid HF_ENDPOINT"))?;
        segs.pop_if_empty();
        segs.push("api")
            .push("models")
            .push(owner)
            .push(name)
            .push("revision")
            .push("main");
    }
    url.set_query(Some("blobs=true"));
    Ok(url)
}

fn build_resolve_url(base: &Url, repo_id: &str, sha: &str, rel_name: &str) -> Result<Url> {
    let (owner, name) = repo_id.split_once('/').context("invalid repo_id")?;
    let mut url = base.clone();
    {
        let mut segs = url
            .path_segments_mut()
            .map_err(|()| anyhow::anyhow!("invalid HF_ENDPOINT"))?;
        segs.pop_if_empty();
        segs.push(owner).push(name).push("resolve").push(sha);
        for part in rel_name.split('/') {
            segs.push(part);
        }
    }
    Ok(url)
}

fn validate_repo_id(repo_id: &str) -> Result<()> {
    let Some((owner, name)) = repo_id.split_once('/') else {
        bail!("invalid repo ID `{repo_id}` (expected owner/name)");
    };
    if name.contains('/') {
        bail!("invalid repo ID `{repo_id}`");
    }
    for seg in [owner, name] {
        if seg.is_empty()
            || seg.len() > 128
            || seg == "."
            || seg == ".."
            || !seg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            bail!("invalid repo segment `{seg}`");
        }
    }
    Ok(())
}

fn validate_rel_path(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 256 || name.contains('\0') || name.contains('\\') {
        bail!("invalid remote filename `{name}`");
    }
    for comp in Path::new(name).components() {
        if !matches!(comp, Component::Normal(_)) {
            bail!("disallowed path component in `{name}`");
        }
    }
    Ok(())
}

fn validate_endpoint(raw: &str) -> Result<Url> {
    let url = Url::parse(raw.trim()).with_context(|| format!("invalid HF_ENDPOINT `{raw}`"))?;
    match url.scheme() {
        "https" => Ok(url),
        "http" => {
            let host = url.host_str().unwrap_or_default();
            if host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "[::1]" {
                Ok(url)
            } else {
                bail!("HF_ENDPOINT must use https:// (got `{raw}`)")
            }
        }
        other => bail!("unsupported HF_ENDPOINT scheme `{other}`"),
    }
}

fn is_hex_blob(s: &str) -> bool {
    (40..=64).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn bearer(token: &SecretString) -> Result<HeaderValue> {
    let mut val = HeaderValue::from_str(&format!("Bearer {}", token.expose_secret()))?;
    val.set_sensitive(true);
    Ok(val)
}

fn no_downgrade_redirect() -> redirect::Policy {
    redirect::Policy::custom(|attempt| {
        if attempt.previous().len() >= 10 {
            return attempt.error("too many redirects");
        }
        let was_https = attempt.previous().iter().any(|u| u.scheme() == "https");
        if was_https && attempt.url().scheme() != "https" {
            return attempt.error("refusing insecure redirect downgrade from https to http");
        }
        attempt.follow()
    })
}
