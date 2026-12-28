//! Shared request admission, lease lifetime and telemetry for chat checkpoints.
use super::protocol::{Output, Request, Stats};
use super::*;
use async_trait::async_trait;
use axum::{
    Json,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response, Sse, sse::KeepAlive as SseKeepAlive},
};
use serde_json::{Value, json};
use std::{
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tensa_runtime::ModelManager;
use tensa_server::chat_metrics::{self, ChatCounters, Sample, Samples};
use tokio::sync::{Semaphore, mpsc};

pub trait Generate: Send + Sync {
    fn generate(&self, req: &Request, out: &mut Output) -> anyhow::Result<Stats>;
}
pub type Chat = Resident<Box<dyn Generate>>;

#[derive(Debug, Default)]
struct Metrics {
    id: String,
    family: &'static str,
    counters: ChatCounters,
    last: Mutex<Stats>,
    live_bits: AtomicU64,
}
impl Metrics {
    fn live_tps(&self) -> f64 {
        let v = f64::from_bits(self.live_bits.load(Ordering::Relaxed));
        if v.is_finite() && v > 0.0 { v } else { 0.0 }
    }
    fn clear_live(&self) {
        self.live_bits.store(0.0f64.to_bits(), Ordering::Relaxed);
    }
}

struct InFlightGuard<'a>(&'a Metrics);
impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.counters.dec_in_flight();
        self.0.clear_live();
    }
}
impl MetricsSource for Metrics {
    fn checkpoint_id(&self) -> &str {
        &self.id
    }
    fn family(&self) -> &str {
        self.family
    }
    fn chat_metrics(&self) -> Option<ChatMetrics> {
        Some(self.counters.snapshot())
    }
}

#[derive(Debug)]
struct Backend {
    metrics: Arc<Metrics>,
    models: ModelManager,
    live_ttls: LiveTtls,
    lanes: Arc<Semaphore>,
    work: BackgroundWorkTracker,
    shutdown: ShutdownSignal,
    max_context: usize,
}

pub fn register(a: &Adapter, ctx: &HostRegistrationContext, reg: &mut AdapterRegistration) {
    let metrics = Arc::new(Metrics {
        id: a.id.clone(),
        family: a.family.name,
        ..Default::default()
    });
    reg.metrics_source = Some(metrics.clone());
    let backend = Backend {
        metrics,
        models: ctx.models.clone(),
        lanes: Arc::new(Semaphore::new(
            a.model_config.max_concurrency.max(1) as usize
        )),
        work: ctx.work_tracker.clone(),
        shutdown: ctx.shutdown.clone(),
        live_ttls: a.live_ttls.clone(),
        max_context: match (a.model_config.max_context, a.native_context) {
            (0, 0) => 131_072,
            (0, native) => native as usize,
            (limit, _) => limit as usize,
        },
    };
    reg.chat_backend = Some(ChatBackendRegistration {
        canonical_id: a.id.clone(),
        is_primary: ctx.is_primary,
        backend: Arc::new(backend),
    });
}

fn error(status: StatusCode, err_type: &str, e: impl ToString) -> Response {
    (
        status,
        Json(json!({"type":"error","error":{"type":err_type,"message":e.to_string()}})),
    )
        .into_response()
}

fn failure_status(e: &anyhow::Error) -> (StatusCode, &'static str) {
    use tensa::guidance::GuidanceError as G;
    match e.downcast_ref::<G>() {
        None | Some(G::InvalidSchema(_) | G::Unsupported(_) | G::Limit(_)) => {
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        }
        Some(_) => (StatusCode::INTERNAL_SERVER_ERROR, "invalid_model_output"),
    }
}

impl Backend {
    async fn respond(&self, body: Value, anthropic: bool) -> Response {
        let req = match Request::parse(body, anthropic, self.max_context) {
            Ok(r) => r,
            Err(e) => return error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
        };
        let work = self.work.track();
        let lane = tokio::select! {
            _=self.shutdown.wait()=>return error(StatusCode::SERVICE_UNAVAILABLE,"service_unavailable","Host shutting down"),
            permit=self.lanes.clone().acquire_owned()=>match permit {
                Ok(p) => p,
                Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", "Inference lanes closed"),
            },
        };
        if self.shutdown.is_triggered() {
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "service_unavailable",
                "Host shutting down",
            );
        }
        let lease = match self
            .models
            .acquire(
                &self.metrics.id,
                acquire_options(&self.live_ttls, &self.metrics.id),
            )
            .await
        {
            Ok(l) => l,
            Err(e) => return error(StatusCode::SERVICE_UNAVAILABLE, "service_unavailable", e),
        };
        let stream = req.stream;
        let structured = req.format != tensa::guidance::ResponseFormat::Text;
        let (tx, rx) = mpsc::channel(32);
        let metrics = self.metrics.clone();
        let shutdown = self.shutdown.clone();
        let task = tokio::task::spawn_blocking(move || {
            let (_work, _lane) = (work, lane);
            let model = lease.downcast_ref::<Chat>().expect("chat loader");
            let mut output = Output::new(&req, anthropic, tx, shutdown, &metrics.live_bits);
            metrics.counters.inc_in_flight();
            let _guard = InFlightGuard(&metrics);
            let result = model.engine.generate(&req, &mut output);
            drop(_guard);
            match result {
                Ok(stats) => {
                    metrics.counters.record_generation(
                        stats.prompt,
                        stats.cached,
                        stats.generated,
                        stats.ttft,
                        stats.decode,
                        false,
                    );
                    if let Ok(mut last) = metrics.last.lock() {
                        *last = stats;
                    }
                    Ok(output.finish(stats))
                }
                Err(e) => {
                    let cancelled = output.cancelled();
                    if cancelled {
                        metrics.counters.record_cancelled()
                    } else {
                        metrics.counters.record_failure()
                    }
                    output.error(&e);
                    Err((e, cancelled))
                }
            }
        });
        let sse = move || {
            Sse::new(futures_util::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|event| (event, rx))
            }))
            .keep_alive(SseKeepAlive::new().interval(Duration::from_secs(15)))
            .into_response()
        };
        // A structured stream has at most role, validated payload, usage and
        // [DONE]. Hold headers until success so failures retain their HTTP status.
        if stream && !structured {
            return sse();
        }
        match task.await {
            Ok(Ok(_)) if stream => sse(),
            Ok(Ok(value)) => Json(value).into_response(),
            Ok(Err((e, true))) => error(StatusCode::SERVICE_UNAVAILABLE, "cancelled", e),
            Ok(Err((e, false))) => {
                let (status, kind) = failure_status(&e);
                error(status, kind, e)
            }
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
        }
    }
}

#[async_trait]
impl ChatBackend for Backend {
    fn family(&self) -> &'static str {
        self.metrics.family
    }
    fn supported_endpoints(&self) -> ChatEndpoints {
        let mut endpoints = ChatEndpoints::chat_completions_only();
        endpoints.anthropic_messages = true;
        endpoints
    }
    fn rewrite_model_field(&self, id: &str, requested: Option<&str>) -> String {
        requested.unwrap_or(id).into()
    }
    async fn chat_completions(&self, _: HeaderMap, body: Value) -> Response {
        self.respond(body, false).await
    }
    async fn anthropic_messages(&self, _: HeaderMap, body: Value) -> Response {
        self.respond(body, true).await
    }
    fn render_prometheus(&self) -> Option<String> {
        Some(chat_metrics::render(std::iter::once((
            self.metrics.id.as_str(),
            self.family(),
            self.prometheus_samples()?,
        ))))
    }
    fn prometheus_samples(&self) -> Option<Samples> {
        let m = &self.metrics;
        let mut samples = m.counters.samples();
        let last = m.last.lock().map(|g| *g).unwrap_or_default();
        let bytes = self
            .models
            .list_models()
            .into_iter()
            .find(|item| item.descriptor.id == m.id)
            .map_or(0, |item| item.allocated_bytes);
        samples.push(("active_gpu_bytes", Sample::Gauge(bytes)));
        for (key, value) in [
            ("live_decode_tok_per_sec", m.live_tps()),
            ("last_decode_tok_per_sec", last.tps()),
            ("prefill_tok_per_sec", last.prefill()),
            ("last_ttft_seconds", last.ttft),
        ] {
            samples.push((key, Sample::Observation(value.to_string())));
        }
        if let Some(ratio) = last.mtp {
            samples.push((
                "mtp_acceptance_ratio",
                Sample::Observation(ratio.to_string()),
            ));
        }
        Some(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guidance_failure_status() {
        use tensa::guidance::GuidanceError as G;
        let bad = (StatusCode::BAD_REQUEST, "invalid_request_error");
        assert_eq!(failure_status(&anyhow::anyhow!("bad request")), bad);
        for e in [
            G::InvalidSchema("schema".into()),
            G::Unsupported("grammar".into()),
            G::Limit("size".into()),
        ] {
            assert_eq!(failure_status(&e.into()), bad);
        }
        for e in [
            G::Incomplete,
            G::Validation("json".into()),
            G::EmptyMask,
            G::IllegalCommit(1),
            G::Execution("matcher".into()),
            G::Tokenizer("tokenizer".into()),
        ] {
            assert_eq!(
                failure_status(&e.into()),
                (StatusCode::INTERNAL_SERVER_ERROR, "invalid_model_output")
            );
        }
    }
}
