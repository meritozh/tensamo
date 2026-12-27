//! Local loopback Hugging Face Hub read-only adapter backed by ModelScope
//! (`https://www.modelscope.cn`), inspired by Unsloth Desktop's ModelScope adapter.
//!
//! ModelScope's REST API does not match Hugging Face Hub's `/api/models/...` and
//! `/{owner}/{repo}/resolve/...` protocol. Running this lightweight loopback adapter
//! on `127.0.0.1:<ephemeral>` and injecting `HF_ENDPOINT=http://127.0.0.1:<port>`
//! allows unmodified Hugging Face Hub clients (such as Tensa's hub client) to download
//! any HF-compatible tool to download checkpoints directly from ModelScope's CDN
//! (with full HTTP Range / 206 support) into the standard `~/.cache/huggingface/hub`
//! cache directory.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    net::SocketAddr,
    sync::{Arc, Mutex, OnceLock},
    time::{Duration, Instant},
};

use reqwest::{Client, header::USER_AGENT};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};
use url::Url;

pub const DEFAULT_MODELSCOPE_BASE: &str = "https://www.modelscope.cn";

const REFS_TTL: Duration = Duration::from_secs(60);
const FILES_TTL: Duration = Duration::from_secs(300);

static ADAPTER_URL: OnceLock<Mutex<Option<String>>> = OnceLock::new();

#[derive(Debug, Clone)]
struct FileEntry {
    size: u64,
    sha256: String,
    lfs: bool,
}

#[derive(Debug)]
enum ProxyError {
    NotFound { code: &'static str, message: String },
    BadRequest(String),
    Upstream(String),
}

type TimedCache<K, V> = Mutex<HashMap<K, (Instant, BTreeMap<String, V>)>>;

struct AdapterState {
    upstream_base: String,
    client: Client,
    refs_cache: TimedCache<String, String>,
    files_cache: TimedCache<(String, String), FileEntry>,
}

impl AdapterState {
    fn new(upstream_base: String) -> Result<Self, String> {
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(30))
            .user_agent("tensamo/0.1")
            .build()
            .map_err(|e| format!("Failed to build ModelScope HTTP client: {e}"))?;
        Ok(Self {
            upstream_base: upstream_base.trim_end_matches('/').to_owned(),
            client,
            refs_cache: Mutex::new(HashMap::new()),
            files_cache: Mutex::new(HashMap::new()),
        })
    }

    async fn get_refs(&self, repo: &str) -> Result<BTreeMap<String, String>, ProxyError> {
        let upstream = modelscope_upstream_repo_id(repo);
        if let Ok(guard) = self.refs_cache.lock()
            && let Some((exp, refs)) = guard.get(&upstream)
            && *exp > Instant::now()
        {
            return Ok(refs.clone());
        }

        let url = format!(
            "{}/{}.git/info/refs?service=git-upload-pack",
            self.upstream_base, upstream
        );
        let resp = self
            .client
            .get(&url)
            .header(USER_AGENT, "git/2.45.0")
            .send()
            .await
            .map_err(|e| ProxyError::Upstream(format!("ModelScope refs request failed: {e}")))?;
        let status = resp.status().as_u16();
        if matches!(status, 401 | 403 | 404) {
            return Err(ProxyError::NotFound {
                code: "RepoNotFound",
                message: format!("Repository `{repo}` was not found on ModelScope."),
            });
        }
        if status != 200 {
            return Err(ProxyError::Upstream(format!(
                "ModelScope refs returned HTTP {status} for `{repo}`"
            )));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| ProxyError::Upstream(format!("Failed reading ModelScope refs: {e}")))?;
        let refs = parse_git_ref_advertisement(&bytes);
        if refs.is_empty() {
            return Err(ProxyError::Upstream(format!(
                "ModelScope advertised no git refs for `{repo}`"
            )));
        }
        if let Ok(mut guard) = self.refs_cache.lock() {
            if guard.len() > 256 {
                guard.clear();
            }
            guard.insert(upstream, (Instant::now() + REFS_TTL, refs.clone()));
        }
        Ok(refs)
    }

    async fn resolve_revision(&self, repo: &str, revision: &str) -> Result<String, ProxyError> {
        let rev = revision.trim();
        if is_40_hex(rev) {
            return Ok(rev.to_ascii_lowercase());
        }
        let refs = self.get_refs(repo).await?;
        let is_default = matches!(
            rev,
            "" | "main" | "master" | "HEAD" | "refs/heads/main" | "refs/heads/master"
        );
        let found = if is_default {
            refs.get("HEAD")
                .or_else(|| refs.get("refs/heads/master"))
                .or_else(|| refs.get("refs/heads/main"))
                .cloned()
        } else {
            let stripped = rev
                .strip_prefix("refs/heads/")
                .or_else(|| rev.strip_prefix("refs/tags/"))
                .unwrap_or(rev);
            refs.get(&format!("refs/heads/{stripped}"))
                .or_else(|| refs.get(&format!("refs/tags/{stripped}")))
                .cloned()
        };
        found.ok_or_else(|| ProxyError::NotFound {
            code: "RevisionNotFound",
            message: format!("Revision `{revision}` not found on ModelScope for `{repo}`."),
        })
    }

    async fn get_files(
        &self,
        repo: &str,
        sha: &str,
    ) -> Result<BTreeMap<String, FileEntry>, ProxyError> {
        let upstream = modelscope_upstream_repo_id(repo);
        let cache_key = (upstream.clone(), sha.to_owned());
        if let Ok(guard) = self.files_cache.lock()
            && let Some((exp, files)) = guard.get(&cache_key)
            && *exp > Instant::now()
        {
            return Ok(files.clone());
        }

        let url = format!(
            "{}/api/v1/models/{}/repo/files?Revision={}&Recursive=true",
            self.upstream_base, upstream, sha
        );
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| ProxyError::Upstream(format!("ModelScope files request failed: {e}")))?;
        let status = resp.status().as_u16();
        if status == 404 {
            // Confirm whether the repository exists to distinguish RepoNotFound vs RevisionNotFound.
            let _ = self.get_refs(repo).await?;
            return Err(ProxyError::NotFound {
                code: "RevisionNotFound",
                message: format!("Commit `{sha}` not found on ModelScope for `{repo}`."),
            });
        }
        if status != 200 {
            return Err(ProxyError::Upstream(format!(
                "ModelScope file listing returned HTTP {status} for `{repo}`"
            )));
        }

        #[derive(Deserialize)]
        struct MsResp {
            #[serde(rename = "Data", default)]
            data: Option<MsData>,
        }
        #[derive(Deserialize)]
        struct MsData {
            #[serde(rename = "Files", default)]
            files: Vec<MsEntry>,
        }
        #[derive(Deserialize)]
        struct MsEntry {
            #[serde(rename = "Path", default)]
            path: String,
            #[serde(rename = "Type", default)]
            kind: String,
            #[serde(rename = "Size", default)]
            size: u64,
            #[serde(rename = "Sha256", default)]
            sha256: String,
            #[serde(rename = "IsLFS", default)]
            is_lfs: bool,
        }

        let parsed: MsResp = resp.json().await.map_err(|e| {
            ProxyError::Upstream(format!("Invalid ModelScope file listing JSON: {e}"))
        })?;
        let mut map = BTreeMap::new();
        for entry in parsed.data.map(|d| d.files).unwrap_or_default() {
            if entry.kind == "tree" || entry.path.is_empty() {
                continue;
            }
            map.insert(
                entry.path,
                FileEntry {
                    size: entry.size,
                    sha256: entry.sha256,
                    lfs: entry.is_lfs,
                },
            );
        }

        if let Ok(mut guard) = self.files_cache.lock() {
            if guard.len() > 256 {
                guard.clear();
            }
            guard.insert(cache_key, (Instant::now() + FILES_TTL, map.clone()));
        }
        Ok(map)
    }

    async fn listing(
        &self,
        repo: &str,
        revision: &str,
    ) -> Result<(String, BTreeMap<String, FileEntry>), ProxyError> {
        let sha = self.resolve_revision(repo, revision).await?;
        let files = self.get_files(repo, &sha).await?;
        Ok((sha, files))
    }

    fn resolve_file_url(&self, repo: &str, sha: &str, file_path: &str) -> Result<String, ProxyError> {
        let upstream = modelscope_upstream_repo_id(repo);
        let (owner, name) = upstream
            .split_once('/')
            .ok_or_else(|| ProxyError::BadRequest("Invalid repository id.".to_owned()))?;
        let mut url = Url::parse(&self.upstream_base)
            .map_err(|e| ProxyError::Upstream(format!("Invalid ModelScope base URL: {e}")))?;
        {
            let mut segs = url
                .path_segments_mut()
                .map_err(|()| ProxyError::Upstream("ModelScope base URL cannot be a base".to_owned()))?;
            segs.pop_if_empty();
            segs.push("models")
                .push(owner)
                .push(name)
                .push("resolve")
                .push(sha);
            for part in file_path.split('/') {
                segs.push(part);
            }
        }
        Ok(url.to_string())
    }
}

/// Ensures the process-global loopback ModelScope-to-HF adapter is running and returns
/// its base URL (`http://127.0.0.1:<port>`).
pub fn ensure_started(rt: &tokio::runtime::Handle) -> Result<String, String> {
    let cell = ADAPTER_URL.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().map_err(|_| "ModelScope adapter lock poisoned".to_owned())?;
    if let Some(ref url) = *guard {
        return Ok(url.clone());
    }
    let url = start_for_upstream(rt, DEFAULT_MODELSCOPE_BASE.to_owned())?;
    *guard = Some(url.clone());
    Ok(url)
}

/// Spawns a loopback HF-to-ModelScope adapter targeting `upstream_base`.
pub fn start_for_upstream(
    rt: &tokio::runtime::Handle,
    upstream_base: String,
) -> Result<String, String> {
    let state = Arc::new(AdapterState::new(upstream_base)?);
    let std_listener = std::net::TcpListener::bind(("127.0.0.1", 0))
        .map_err(|e| format!("Failed to bind ModelScope loopback adapter: {e}"))?;
    std_listener
        .set_nonblocking(true)
        .map_err(|e| format!("Failed setting nonblocking on ModelScope adapter: {e}"))?;
    let addr: SocketAddr = std_listener
        .local_addr()
        .map_err(|e| format!("Failed reading ModelScope adapter address: {e}"))?;

    rt.spawn(async move {
        let Ok(listener) = TcpListener::from_std(std_listener) else {
            return;
        };
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                continue;
            };
            let st = Arc::clone(&state);
            tokio::spawn(async move {
                let _ = handle_connection(stream, st).await;
            });
        }
    });

    Ok(format!("http://127.0.0.1:{}", addr.port()))
}

struct HttpRequest {
    method: String,
    path: String,
    query: String,
    body: Vec<u8>,
}

async fn handle_connection(mut stream: TcpStream, state: Arc<AdapterState>) -> std::io::Result<()> {
    let Some(req) = read_http_request(&mut stream).await? else {
        return Ok(());
    };
    let is_head = req.method.eq_ignore_ascii_case("HEAD");
    let response = dispatch_request(&req, &state).await;
    write_http_response(&mut stream, response, is_head).await
}

async fn read_http_request(stream: &mut TcpStream) -> std::io::Result<Option<HttpRequest>> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return Ok(None);
        }
    };

    let header_text = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = header_text.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_owned();
    let target = parts.next().unwrap_or("/");
    if method.is_empty() {
        return Ok(None);
    }

    let mut content_length = 0_usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
            && let Ok(len) = v.trim().parse::<usize>()
        {
            content_length = len.min(4 * 1024 * 1024);
        }
    }

    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);

    let (raw_path, query) = target
        .split_once('?')
        .map(|(p, q)| (p, q.to_owned()))
        .unwrap_or((target, String::new()));

    Ok(Some(HttpRequest {
        method,
        path: raw_path.to_owned(),
        query,
        body,
    }))
}

struct HttpResponse {
    status: u16,
    reason: &'static str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn json(status: u16, reason: &'static str, val: Value, extra_headers: Vec<(String, String)>) -> Self {
        let body = serde_json::to_vec(&val).unwrap_or_else(|_| b"{}".to_vec());
        let mut headers = vec![("Content-Type".to_owned(), "application/json".to_owned())];
        headers.extend(extra_headers);
        Self {
            status,
            reason,
            headers,
            body,
        }
    }

    fn from_error(err: ProxyError) -> Self {
        match err {
            ProxyError::NotFound { code, message } => Self::json(
                404,
                "Not Found",
                json!({ "error": message }),
                vec![
                    ("X-Error-Code".to_owned(), code.to_owned()),
                    ("X-Error-Message".to_owned(), message),
                ],
            ),
            ProxyError::BadRequest(msg) => Self::json(
                400,
                "Bad Request",
                json!({ "error": msg }),
                vec![("X-Error-Message".to_owned(), msg)],
            ),
            ProxyError::Upstream(msg) => Self::json(
                502,
                "Bad Gateway",
                json!({ "error": msg }),
                vec![("X-Error-Message".to_owned(), msg)],
            ),
        }
    }
}

async fn write_http_response(
    stream: &mut TcpStream,
    resp: HttpResponse,
    is_head: bool,
) -> std::io::Result<()> {
    let content_len = if is_head { 0 } else { resp.body.len() };
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n",
        resp.status, resp.reason, content_len
    );
    for (k, v) in &resp.headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes()).await?;
    if !is_head && !resp.body.is_empty() {
        stream.write_all(&resp.body).await?;
    }
    stream.flush().await
}

async fn dispatch_request(req: &HttpRequest, state: &AdapterState) -> HttpResponse {
    let path = req.path.as_str();
    if path == "/" || path.is_empty() {
        return HttpResponse {
            status: 200,
            reason: "OK",
            headers: vec![],
            body: Vec::new(),
        };
    }

    let segs: Vec<String> = path
        .trim_start_matches('/')
        .split('/')
        .map(percent_decode)
        .collect();

    // 1. `/api/models/{owner}/{name}...`
    if segs.len() >= 4 && segs[0] == "api" && segs[1] == "models" {
        let owner = &segs[2];
        let name = &segs[3];
        let repo = match validate_repo(owner, name) {
            Ok(r) => r,
            Err(e) => return HttpResponse::from_error(e),
        };

        // GET /api/models/{owner}/{name}
        if segs.len() == 4 && (req.method == "GET" || req.method == "HEAD") {
            return handle_model_info(state, &repo, "main").await;
        }
        // GET /api/models/{owner}/{name}/auth-check
        if segs.len() == 5 && segs[4] == "auth-check" {
            return match state.get_refs(&repo).await {
                Ok(_) => HttpResponse::json(200, "OK", json!({}), vec![]),
                Err(e) => HttpResponse::from_error(e),
            };
        }
        // GET /api/models/{owner}/{name}/revision/{revision...}
        if segs.len() >= 6 && segs[4] == "revision" {
            let revision = segs[5..].join("/");
            return handle_model_info(state, &repo, &revision).await;
        }
        // GET /api/models/{owner}/{name}/tree/{revision}[/{prefix...}]
        if segs.len() >= 6 && segs[4] == "tree" {
            let revision = &segs[5];
            let prefix = if segs.len() > 6 {
                segs[6..].join("/")
            } else {
                String::new()
            };
            let recursive = query_param(&req.query, "recursive")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            return handle_tree(state, &repo, revision, &prefix, recursive).await;
        }
        // POST /api/models/{owner}/{name}/paths-info/{revision}
        if segs.len() >= 6 && segs[4] == "paths-info" && req.method == "POST" {
            let revision = segs[5..].join("/");
            return handle_paths_info(state, &repo, &revision, &req.body).await;
        }
    }

    // 2. `/{owner}/{name}/resolve/{revision}/{file_path...}`
    if segs.len() >= 5 && segs[2] == "resolve" && (req.method == "GET" || req.method == "HEAD") {
        let repo = match validate_repo(&segs[0], &segs[1]) {
            Ok(r) => r,
            Err(e) => return HttpResponse::from_error(e),
        };
        let revision = &segs[3];
        let file_path = segs[4..].join("/");
        return handle_resolve(state, &repo, revision, &file_path).await;
    }

    HttpResponse::from_error(ProxyError::NotFound {
        code: "NotFound",
        message: format!("Unsupported ModelScope adapter route: {} {}", req.method, req.path),
    })
}

async fn handle_model_info(state: &AdapterState, repo: &str, revision: &str) -> HttpResponse {
    match state.listing(repo, revision).await {
        Ok((sha, files)) => {
            let commit = answered_commit(revision, &sha);
            let author = repo.split('/').next().unwrap_or("");
            let siblings: Vec<Value> = files
                .iter()
                .map(|(path, meta)| {
                    let mut obj = json!({
                        "rfilename": path,
                        "size": meta.size,
                        "blobId": meta.sha256,
                    });
                    if meta.lfs {
                        obj["lfs"] = json!({
                            "sha256": meta.sha256,
                            "size": meta.size,
                            "pointerSize": 134,
                        });
                    }
                    obj
                })
                .collect();
            HttpResponse::json(
                200,
                "OK",
                json!({
                    "_id": repo,
                    "id": repo,
                    "modelId": repo,
                    "author": author,
                    "sha": commit,
                    "private": false,
                    "gated": false,
                    "siblings": siblings,
                }),
                vec![],
            )
        }
        Err(e) => HttpResponse::from_error(e),
    }
}

async fn handle_tree(
    state: &AdapterState,
    repo: &str,
    revision: &str,
    prefix: &str,
    recursive: bool,
) -> HttpResponse {
    match state.listing(repo, revision).await {
        Ok((_, files)) => {
            let dirs = collect_directories(&files);
            let clean_prefix = prefix.trim_matches('/');
            if !clean_prefix.is_empty() && !dirs.contains(clean_prefix) {
                return HttpResponse::from_error(ProxyError::NotFound {
                    code: "EntryNotFound",
                    message: format!("`{clean_prefix}` not found in `{repo}`."),
                });
            }
            let base = if clean_prefix.is_empty() {
                String::new()
            } else {
                format!("{clean_prefix}/")
            };
            let mut candidates: BTreeSet<&str> = BTreeSet::new();
            for d in &dirs {
                candidates.insert(d.as_str());
            }
            for f in files.keys() {
                candidates.insert(f.as_str());
            }
            let entries: Vec<Value> = candidates
                .into_iter()
                .filter(|c| {
                    c.starts_with(&base)
                        && *c != clean_prefix
                        && (recursive || !c[base.len()..].contains('/'))
                })
                .map(|c| make_tree_entry(c, files.get(c)))
                .collect();
            HttpResponse::json(200, "OK", Value::Array(entries), vec![])
        }
        Err(e) => HttpResponse::from_error(e),
    }
}

async fn handle_paths_info(
    state: &AdapterState,
    repo: &str,
    revision: &str,
    body: &[u8],
) -> HttpResponse {
    let wanted = parse_paths_body(body);
    match state.listing(repo, revision).await {
        Ok((_, files)) => {
            let dirs = collect_directories(&files);
            let mut seen = BTreeSet::new();
            let mut entries = Vec::new();
            for raw in wanted {
                let clean = raw.trim_matches('/').to_owned();
                if clean.is_empty() || !seen.insert(clean.clone()) {
                    continue;
                }
                if let Some(meta) = files.get(&clean) {
                    entries.push(make_tree_entry(&clean, Some(meta)));
                } else if dirs.contains(&clean) {
                    entries.push(make_tree_entry(&clean, None));
                }
            }
            HttpResponse::json(200, "OK", Value::Array(entries), vec![])
        }
        Err(e) => HttpResponse::from_error(e),
    }
}

async fn handle_resolve(
    state: &AdapterState,
    repo: &str,
    revision: &str,
    file_path: &str,
) -> HttpResponse {
    if let Err(e) = validate_file_path(file_path) {
        return HttpResponse::from_error(e);
    }
    let (sha, files) = match state.listing(repo, revision).await {
        Ok(v) => v,
        Err(e) => return HttpResponse::from_error(e),
    };
    let Some(meta) = files.get(file_path) else {
        return HttpResponse::from_error(ProxyError::NotFound {
            code: "EntryNotFound",
            message: format!("`{file_path}` not found in `{repo}`."),
        });
    };
    let location = match state.resolve_file_url(repo, &sha, file_path) {
        Ok(u) => u,
        Err(e) => return HttpResponse::from_error(e),
    };
    let commit = answered_commit(revision, &sha);
    let mut headers = vec![
        ("Location".to_owned(), location),
        ("X-Repo-Commit".to_owned(), commit),
        ("X-Linked-Size".to_owned(), meta.size.to_string()),
        ("Accept-Ranges".to_owned(), "bytes".to_owned()),
    ];
    if !meta.sha256.is_empty() {
        let etag = format!("\"{}\"", meta.sha256);
        headers.push(("ETag".to_owned(), etag.clone()));
        headers.push(("X-Linked-Etag".to_owned(), etag));
    }
    HttpResponse {
        status: 302,
        reason: "Found",
        headers,
        body: Vec::new(),
    }
}

fn collect_directories(files: &BTreeMap<String, FileEntry>) -> BTreeSet<String> {
    let mut dirs = BTreeSet::new();
    for path in files.keys() {
        let mut cur = path.as_str();
        while let Some((parent, _)) = cur.rsplit_once('/') {
            if !parent.is_empty() {
                dirs.insert(parent.to_owned());
            }
            cur = parent;
        }
    }
    dirs
}

fn make_tree_entry(path: &str, meta: Option<&FileEntry>) -> Value {
    match meta {
        None => json!({ "type": "directory", "path": path }),
        Some(m) => {
            let mut obj = json!({
                "type": "file",
                "path": path,
                "size": m.size,
                "oid": m.sha256,
            });
            if m.lfs {
                obj["lfs"] = json!({
                    "oid": m.sha256,
                    "size": m.size,
                    "pointerSize": 134,
                });
            }
            obj
        }
    }
}

fn answered_commit(revision: &str, sha: &str) -> String {
    if is_40_hex(revision) {
        revision.to_ascii_lowercase()
    } else {
        sha.to_owned()
    }
}

fn is_40_hex(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn validate_repo(owner: &str, name: &str) -> Result<String, ProxyError> {
    let valid_seg = |s: &str| {
        !s.is_empty()
            && s.len() <= 128
            && s != "."
            && s != ".."
            && !s.contains("..")
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    };
    if !valid_seg(owner) || !valid_seg(name) {
        return Err(ProxyError::BadRequest("Invalid repository id.".to_owned()));
    }
    Ok(format!("{owner}/{name}"))
}

fn validate_file_path(path: &str) -> Result<(), ProxyError> {
    if path.is_empty()
        || path.len() > 1024
        || path.contains('\\')
        || path.bytes().any(|b| b < 0x20)
        || path.split('/').any(|p| p.is_empty() || p == "." || p == "..")
    {
        return Err(ProxyError::BadRequest("Invalid file path.".to_owned()));
    }
    Ok(())
}

pub fn modelscope_upstream_repo_id(repo_id: &str) -> String {
    let Some((owner, name)) = repo_id.split_once('/') else {
        return repo_id.to_owned();
    };
    let mapped = match owner.to_ascii_lowercase().as_str() {
        "minimaxai" => Some("MiniMax"),
        "openmoss-team" => Some("openmoss"),
        "zai-org" => Some("ZhipuAI"),
        "01-ai" => Some("01ai"),
        "tencent" => Some("tencent-community"),
        "openai" => Some("openai-mirror"),
        "nvidia" => Some("nv-community"),
        "alibaba-nlp" => Some("iic"),
        _ => None,
    };
    match mapped {
        Some(org) => format!("{org}/{name}"),
        None => repo_id.to_owned(),
    }
}

pub fn parse_git_ref_advertisement(body: &[u8]) -> BTreeMap<String, String> {
    let mut refs = BTreeMap::new();
    let mut pos = 0_usize;
    while pos.saturating_add(4) <= body.len() {
        let len_hex = std::str::from_utf8(&body[pos..pos + 4]).unwrap_or("");
        let Ok(pkt_len) = usize::from_str_radix(len_hex, 16) else {
            break;
        };
        if pkt_len < 4 {
            pos = pos.saturating_add(4);
            continue;
        }
        let end = pos.saturating_add(pkt_len).min(body.len());
        let payload = &body[pos + 4..end];
        pos = end;
        let line_bytes = payload.split(|&b| b == 0).next().unwrap_or(payload);
        let line = String::from_utf8_lossy(line_bytes);
        let trimmed = line.trim();
        if let Some((sha, ref_name)) = trimmed.split_once(' ')
            && is_40_hex(sha)
            && !ref_name.is_empty()
        {
            refs.insert(ref_name.to_owned(), sha.to_ascii_lowercase());
        }
    }
    refs
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

fn parse_paths_body(body: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(body);
    let trimmed = text.trim();
    if trimmed.starts_with('{')
        && let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && let Some(arr) = val.get("paths").and_then(|v| v.as_array())
    {
        return arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
    }
    let mut out = Vec::new();
    for pair in trimmed.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && (k == "paths" || k == "paths[]")
        {
            out.push(percent_decode(&v.replace('+', " ")));
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((h << 4) | l);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn adapter_translates_model_info_paths_info_and_resolve_redirect() {
        let sha = "d6647b0360bad97eaa40c0cd30c5161f57307281";
        let sha256_gguf = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let l1 = format!("{sha} HEAD\0symref=HEAD:refs/heads/master\n");
        let l2 = format!("{sha} refs/heads/master\n");
        let refs_body = format!(
            "001e# service=git-upload-pack\n0000{:04x}{l1}{:04x}{l2}0000",
            l1.len() + 4,
            l2.len() + 4
        );
        let files_json = json!({
            "Code": 200,
            "Data": {
                "Files": [
                    { "Path": "BF16", "Type": "tree", "Size": 0, "Sha256": "", "IsLFS": false },
                    { "Path": "Qwen3.6-UD-Q4_K_M.gguf", "Type": "blob", "Size": 22100000000_u64, "Sha256": sha256_gguf, "IsLFS": true },
                    { "Path": "BF16/part1.gguf", "Type": "blob", "Size": 100, "Sha256": sha256_gguf, "IsLFS": true }
                ]
            }
        })
        .to_string();

        // Spawn a tiny mock ModelScope upstream server.
        let mock_listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut s, _)) = mock_listener.accept().await else {
                    break;
                };
                let rb = refs_body.clone();
                let fj = files_json.clone();
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let Ok(n) = s.read(&mut buf).await else {
                        return;
                    };
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");
                    let (status, ctype, body) = if first_line.contains(".git/info/refs") {
                        ("200 OK", "application/x-git-upload-pack-advertisement", rb)
                    } else if first_line.contains("/api/v1/models/unsloth/Qwen3.6/repo/files") {
                        ("200 OK", "application/json", fj)
                    } else {
                        ("404 Not Found", "text/plain", "not found".to_owned())
                    };
                    let resp = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = s.write_all(resp.as_bytes()).await;
                });
            }
        });

        let adapter_url = start_for_upstream(
            &tokio::runtime::Handle::current(),
            format!("http://{mock_addr}"),
        )
        .unwrap();

        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();

        // 1. model_info
        let info: Value = client
            .get(format!("{adapter_url}/api/models/unsloth/Qwen3.6/revision/main"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(info["sha"].as_str(), Some(sha));
        assert_eq!(info["siblings"].as_array().unwrap().len(), 2);

        // 2. paths-info (used by HfFileSystem)
        let paths_info: Value = client
            .post(format!("{adapter_url}/api/models/unsloth/Qwen3.6/paths-info/main"))
            .body("paths=Qwen3.6-UD-Q4_K_M.gguf&paths=BF16")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let arr = paths_info.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["type"].as_str(), Some("file"));
        assert_eq!(arr[1]["type"].as_str(), Some("directory"));

        // 3. HEAD /resolve -> 302 with X-Repo-Commit, X-Linked-Etag, X-Linked-Size, Location
        let head_resp = client
            .head(format!(
                "{adapter_url}/unsloth/Qwen3.6/resolve/main/Qwen3.6-UD-Q4_K_M.gguf"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(head_resp.status().as_u16(), 302);
        assert_eq!(
            head_resp.headers().get("x-repo-commit").unwrap().to_str().unwrap(),
            sha
        );
        assert_eq!(
            head_resp.headers().get("x-linked-size").unwrap().to_str().unwrap(),
            "22100000000"
        );
        let loc = head_resp.headers().get("location").unwrap().to_str().unwrap();
        assert!(loc.ends_with(&format!(
            "/models/unsloth/Qwen3.6/resolve/{sha}/Qwen3.6-UD-Q4_K_M.gguf"
        )));
    }
}
