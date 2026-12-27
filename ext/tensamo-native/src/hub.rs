//! Minimal standard Hugging Face Hub downloader for `tensamo`.
//!
//! Speaks only the standard Hugging Face Hub read-only HTTP protocol (`HF_ENDPOINT`),
//! so it works uniformly with official `https://huggingface.co`, HF mirrors like
//! `https://hf-mirror.com`, and Tensamo's local loopback ModelScope-to-HF adapter
//! (`http://127.0.0.1:<port>`). Writes into the standard `~/.cache/huggingface/hub` layout.

use std::{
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
#[cfg(feature = "qwen4")]
const DEFAULT_TOKENIZER_REPO: &str = "mlx-community/Qwen4-35B-A3B-4bit-text";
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
    #[cfg(feature = "qwen4")]
    pub tokenizer_path: Option<PathBuf>,
    #[cfg(feature = "qwen4")]
    pub chat_template_path: Option<PathBuf>,
}

pub struct HubConfig {
    pub endpoint: String,
    pub token: Option<SecretString>,
    pub offline: bool,
    pub progress: Option<ProgressCallback>,
}

pub async fn resolve_or_download(
    model_dir: Option<&Path>,
    model_id: &str,
    cfg: &HubConfig,
) -> Result<PathBuf> {
    let cache_dir = hf_cache_dir();
    let model_id = model_id.trim();

    let resolved_dir = if let Some(dir) = model_dir.filter(|p| p.is_dir()) {
        dir.to_path_buf()
    } else {
        validate_repo_id(model_id)?;
        if let Some(cached) = find_cached_snapshot(&cache_dir, model_id, false) {
            cached
        } else if cfg.offline {
            bail!(
                "model `{}` is not cached in {} in offline mode",
                model_id,
                cache_dir.display()
            );
        } else {
            download_repo(model_id, &cache_dir, cfg, false).await?
        }
    };

    Ok(resolved_dir)
}

pub async fn checkpoint_files(
    resolved_dir: PathBuf,
    family: &str,
    cfg: &HubConfig,
) -> Result<ResolvedModel> {
    #[cfg(not(feature = "qwen4"))]
    let _ = (family, cfg);
    #[cfg(feature = "qwen4")]
    let tokenizer_path = if resolved_dir.join("tokenizer.json").is_file() {
        Some(resolved_dir.join("tokenizer.json"))
    } else if family == "qwen4" {
        let cache_dir = hf_cache_dir();
        let companion = DEFAULT_TOKENIZER_REPO;
        if let Some(cached_tok) = find_cached_snapshot(&cache_dir, companion, true) {
            Some(cached_tok.join("tokenizer.json"))
        } else if cfg.offline {
            bail!(
                "{} has no tokenizer.json and companion `{companion}` is not cached (offline mode)",
                resolved_dir.display()
            );
        } else {
            let tok_dir = download_repo(companion, &cache_dir, cfg, true).await?;
            let tok = tok_dir.join("tokenizer.json");
            if !tok.is_file() {
                bail!("companion repo `{companion}` did not provide tokenizer.json");
            }
            Some(tok)
        }
    } else {
        None
    };

    #[cfg(feature = "qwen4")]
    let chat_template_path = tokenizer_path
        .as_deref()
        .and_then(Path::parent)
        .map(|p| p.join("chat_template.jinja"))
        .filter(|p| p.is_file())
        .or_else(|| {
            let in_model = resolved_dir.join("chat_template.jinja");
            in_model.is_file().then_some(in_model)
        });

    Ok(ResolvedModel {
        model_dir: resolved_dir,
        #[cfg(feature = "qwen4")]
        tokenizer_path,
        #[cfg(feature = "qwen4")]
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

fn is_safe_ref_component(rev: &str) -> bool {
    !rev.is_empty()
        && rev.len() <= 128
        && rev != "."
        && rev != ".."
        && !rev.contains('/')
        && !rev.contains('\\')
        && !rev.contains('\0')
}

fn find_cached_snapshot(cache_dir: &Path, repo_id: &str, tokenizer_only: bool) -> Option<PathBuf> {
    let repo_dir = cache_dir.join(repo_dirname(repo_id));
    let ready = |dir: &Path| {
        if tokenizer_only {
            dir.join("tokenizer.json").is_file()
        } else {
            is_complete_model_snapshot(dir)
        }
    };
    let snapshots = repo_dir.join("snapshots");
    if snapshots.is_dir() {
        if let Ok(rev) = fs::read_to_string(repo_dir.join("refs/main")) {
            let rev = rev.trim();
            if is_safe_ref_component(rev) {
                let cand = snapshots.join(rev);
                if ready(&cand) {
                    return Some(cand);
                }
            }
        }
        if let Some(found) = fs::read_dir(&snapshots)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .find(|p| ready(p))
        {
            return Some(found);
        }
    }
    let local = repo_dir.join("local");
    if local.is_dir() && ready(&local) {
        return Some(local);
    }
    None
}

fn is_complete_model_snapshot(dir: &Path) -> bool {
    let config_path = dir.join("config.json");
    if !config_path.is_file() {
        return false;
    }
    if let Ok(raw) = fs::read_to_string(&config_path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
        && is_cohere_asr_config(&val)
    {
        for req in [
            "processor_config.json",
            "tokenizer.json",
            "alignment_tokenizer/tokenizer.json",
        ] {
            if !dir.join(req).is_file() {
                return false;
            }
        }
    }
    tensa_server::host::has_complete_safetensors(dir)
}

fn is_cohere_asr_config(cfg: &serde_json::Value) -> bool {
    if cfg.get("alignment_head_config").is_some() {
        return true;
    }
    if let Some(mt) = cfg.get("model_type").and_then(|v| v.as_str())
        && (mt.to_ascii_lowercase().contains("cohere_asr")
            || mt.to_ascii_lowercase().contains("cohere_transcribe"))
    {
        return true;
    }
    cfg.get("architectures")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str())
                .any(|a| a.to_ascii_lowercase().contains("cohereasr"))
        })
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
    let builder = Client::builder();
    let builder = match base.host_str() {
        Some("127.0.0.1" | "localhost" | "[::1]") => builder.no_proxy(),
        _ => builder,
    };
    let client = builder
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(180))
        .redirect(no_downgrade_redirect())
        .user_agent(format!("tensamo/{}", env!("CARGO_PKG_VERSION")))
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
            .map(|s| {
                s.blob_key_and_size()
                    .and_then(|(_, sz)| sz)
                    .or(s.size)
                    .unwrap_or(0)
            })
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

        let expected_size = sib
            .blob_key_and_size()
            .and_then(|(_, sz)| sz)
            .or(sib.size);

        let size = download_file(
            &client,
            &url,
            &target,
            expected_size,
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
    expected_size: Option<u64>,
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
            let remote_total = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.strip_prefix("bytes */"))
                .and_then(|s| s.trim().parse::<u64>().ok());
            let exact_match = remote_total.map_or_else(
                || expected_size == Some(existing),
                |total| total == existing && expected_size.is_none_or(|exp| exp == total),
            );
            if exact_match {
                tokio::fs::rename(&part_path, dest).await?;
                return Ok(existing);
            }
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
                batch_bytes: batch_before
                    .saturating_add(initial)
                    .saturating_add(received),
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
    if let Some(exp) = expected_size
        && final_size != exp
    {
        let _ = tokio::fs::remove_file(&part_path).await;
        bail!("size mismatch for {rel_name}: got {final_size} bytes, expected {exp}");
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
        || name.ends_with(".tiktoken")
        || matches!(
            base,
            "config.json"
                | "model.safetensors.index.json"
                | "tokenizer.json"
                | "tokenizer_config.json"
                | "special_tokens_map.json"
                | "processor_config.json"
                | "preprocessor_config.json"
                | "chat_template.jinja"
                | "generation_config.json"
                | "vocab.json"
                | "merges.txt"
                | "spiece.model"
                | "tokenizer.model"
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
    if name.is_empty()
        || name.len() > 256
        || name.contains('\0')
        || name.contains('\\')
        || name.contains("//")
        || name.starts_with('/')
        || name.ends_with('/')
    {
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

/// Sweeps orphaned `hf-snapshot-*` temporary directories left behind by a prior crash.
pub fn cleanup_orphaned_snapshot_views(data_dir: &Path) {
    let Ok(entries) = fs::read_dir(data_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir()
            && entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("hf-snapshot-"))
        {
            let _ = fs::remove_dir_all(&path);
        }
    }
}

fn populate_snapshot_view(
    src_dir: &Path,
    dst_dir: &Path,
    snapshot_root: &Path,
    blobs_dir: Option<&Path>,
    data_dir: &Path,
    depth: usize,
) -> Result<()> {
    if depth > 8 {
        bail!("snapshot directory nesting too deep: {}", src_dir.display());
    }
    for entry in fs::read_dir(src_dir)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::metadata(&path)?;
        if meta.is_dir() {
            let canonical_dir = path.canonicalize()?;
            if !canonical_dir.starts_with(snapshot_root) {
                bail!("unexpected Hugging Face snapshot directory link: {}", path.display());
            }
            let child_dst = dst_dir.join(entry.file_name());
            fs::create_dir(&child_dst)?;
            populate_snapshot_view(
                &canonical_dir,
                &child_dst,
                snapshot_root,
                blobs_dir,
                data_dir,
                depth + 1,
            )?;
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let source = path.canonicalize()?;
        let in_blobs = blobs_dir.is_some_and(|b| {
            source.parent() == Some(b)
                && source
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(is_hex_blob)
        });
        if !in_blobs && !source.starts_with(snapshot_root) {
            bail!("unexpected Hugging Face snapshot link: {}", path.display());
        }
        fs::hard_link(&source, dst_dir.join(entry.file_name())).with_context(|| {
            format!(
                "cannot hard-link {} into {}",
                path.display(),
                data_dir.display()
            )
        })?;
    }
    Ok(())
}

/// Tensa 0.15 requires all safetensors files to resolve inside the checkpoint directory.
/// Give it a private, same-volume view of a standard HF snapshot without changing
/// the cache. Never follow a shard link into a different repository or directory.
pub fn indexed_snapshot_view(dir: &Path, data_dir: &Path) -> Result<Option<tempfile::TempDir>> {
    use std::os::unix::fs::PermissionsExt;
    let dir = dir.canonicalize()?;
    let Some(snapshots) = dir.parent().filter(|p| p.ends_with("snapshots")) else {
        return Ok(None);
    };
    let Some(repo) = snapshots.parent().filter(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("models--"))
    }) else {
        return Ok(None);
    };
    let files = fs::read_dir(&dir)?.collect::<std::io::Result<Vec<_>>>()?;
    if !files.iter().any(|f| {
        let path = f.path();
        path.extension().is_some_and(|e| e == "safetensors") && path.is_symlink()
    }) {
        return Ok(None);
    }
    let blobs = repo.join("blobs").canonicalize().ok();
    let view = tempfile::Builder::new()
        .prefix("hf-snapshot-")
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in(data_dir)?;
    populate_snapshot_view(&dir, view.path(), &dir, blobs.as_deref(), data_dir, 0)?;
    Ok(Some(view))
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn snapshot_view_keeps_shards_local_and_rejects_foreign_blobs() -> Result<()> {
        use std::fs;
        use std::os::unix::fs::{MetadataExt, symlink};
        let tmp = tempfile::tempdir()?;
        let repo = tmp.path().join("models--owner--model");
        let snapshot = repo.join("snapshots/revision");
        let blobs = repo.join("blobs");
        fs::create_dir_all(&snapshot)?;
        fs::create_dir(&blobs)?;
        fs::write(snapshot.join("model.safetensors.index.json"), "{}")?;
        let blob = blobs.join("a".repeat(64));
        fs::write(&blob, "test")?;
        let shard = snapshot.join("shard.safetensors");
        symlink(&blob, &shard)?;
        let view = indexed_snapshot_view(&snapshot, tmp.path())?.unwrap();
        let linked = view.path().join("shard.safetensors");
        assert!(!linked.is_symlink());
        assert_eq!(linked.metadata()?.ino(), blob.metadata()?.ino());
        drop(view);
        assert!(!linked.exists());
        assert!(shard.is_symlink());
        fs::remove_file(snapshot.join("model.safetensors.index.json"))?;
        fs::rename(&shard, snapshot.join("model.safetensors"))?;
        let single = indexed_snapshot_view(&snapshot, tmp.path())?.unwrap();
        assert_eq!(
            single.path().join("model.safetensors").metadata()?.ino(),
            blob.metadata()?.ino()
        );
        let foreign = tmp.path().join("b".repeat(64));
        fs::write(&foreign, "outside")?;
        symlink(foreign, snapshot.join("other.safetensors"))?;
        assert!(indexed_snapshot_view(&snapshot, tmp.path()).is_err());
        Ok(())
    }
}
