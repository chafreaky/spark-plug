use crate::config::Config;
use crate::inkling_engine::runner::{EngineLoadMetrics, EngineTimingSummary};
use crate::queue::PriorityQueue;
use prometheus_client::encoding::{
    EncodeLabelSet, EncodeLabelValue, EncodeMetric, LabelValueEncoder, MetricEncoder, NoLabelSet,
};
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::metrics::MetricType;
use prometheus_client::registry::Registry;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const TTFT_WINDOW_CAP: usize = 512;

static SHARD_SEQ: AtomicU64 = AtomicU64::new(1);

pub const TTFT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0,
];

pub const ITL_TPOT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.5, 5.0, 10.0,
];

pub const E2E_DECODE_INF_BUCKETS: &[f64] = &[
    0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0,
];

pub const QUEUE_PREFILL_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];

pub const PROMPT_TOKEN_BUCKETS: &[f64] = &[
    1.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0,
    32768.0, 65536.0,
];

pub const GEN_ITER_TOKEN_BUCKETS: &[f64] = &[
    1.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0,
];

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct OutcomeLabels {
    outcome: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct ResultLabels {
    result: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct KindLabels {
    kind: String,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct EscapedLabel(String);

impl EscapedLabel {
    fn new(s: impl Into<String>) -> Self {
        Self(s.into().replace('\r', ""))
    }
}

impl EncodeLabelValue for EscapedLabel {
    fn encode(&self, encoder: &mut LabelValueEncoder) -> Result<(), std::fmt::Error> {
        encoder.write_str(&crate::backend::escape_openmetrics_label(&self.0))
    }
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, EncodeLabelSet)]
struct ModelEngineLabels {
    model_name: EscapedLabel,
    engine: EscapedLabel,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, EncodeLabelSet)]
struct RequestSuccessLabels {
    model_name: EscapedLabel,
    engine: EscapedLabel,
    finished_reason: EscapedLabel,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, EncodeLabelSet)]
struct SpecPosLabels {
    model_name: EscapedLabel,
    engine: EscapedLabel,
    position: EscapedLabel,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, EncodeLabelSet)]
struct LoraInfoLabels {
    model_name: EscapedLabel,
    engine: EscapedLabel,
    running_lora_adapters: EscapedLabel,
    waiting_lora_adapters: EscapedLabel,
    max_lora: EscapedLabel,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct HistogramState {
    edges: Vec<f64>,
    /// Per-bucket (non-cumulative) counts of len `edges.len() + 1`; final slot is `+Inf` overflow.
    bucket_counts: Vec<u64>,
    sum: f64,
    count: u64,
}

impl HistogramState {
    fn new(edges: &[f64]) -> Self {
        Self {
            edges: edges.to_vec(),
            bucket_counts: vec![0; edges.len() + 1],
            sum: 0.0,
            count: 0,
        }
    }

    fn observe(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        let v = if value < 0.0 { 0.0 } else { value };
        let idx = self
            .edges
            .iter()
            .position(|&edge| v <= edge)
            .unwrap_or(self.edges.len());
        if self.bucket_counts.len() != self.edges.len() + 1 {
            self.bucket_counts.resize(self.edges.len() + 1, 0);
        }
        self.bucket_counts[idx] += 1;
        self.sum += v;
        self.count += 1;
    }

    fn merge_from(&mut self, other: &Self) {
        if self.edges == other.edges && self.bucket_counts.len() == other.bucket_counts.len() {
            for (dst, src) in self.bucket_counts.iter_mut().zip(&other.bucket_counts) {
                *dst += *src;
            }
            if other.sum.is_finite() {
                self.sum += other.sum;
            }
            self.count += other.count;
        }
    }
}

#[derive(Debug)]
struct LabeledHistogramSeries {
    entries: Vec<(ModelEngineLabels, HistogramState)>,
}

impl EncodeMetric for LabeledHistogramSeries {
    fn encode(&self, mut encoder: MetricEncoder) -> Result<(), std::fmt::Error> {
        for (labels, hist) in &self.entries {
            let mut buckets = Vec::with_capacity(hist.edges.len() + 1);
            for (i, &edge) in hist.edges.iter().enumerate() {
                let cnt = hist.bucket_counts.get(i).copied().unwrap_or(0);
                buckets.push((edge, cnt));
            }
            let inf_cnt = hist.bucket_counts.get(hist.edges.len()).copied().unwrap_or(0);
            buckets.push((f64::MAX, inf_cnt));
            let sum = if hist.sum.is_finite() { hist.sum } else { 0.0 };
            encoder
                .encode_family(labels)?
                .encode_histogram::<NoLabelSet>(sum, hist.count, &buckets, None)?;
        }
        Ok(())
    }

    fn metric_type(&self) -> MetricType {
        MetricType::Histogram
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LoraInfoState {
    running_lora_adapters: String,
    waiting_lora_adapters: String,
    max_lora: String,
    value: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct VllmMetricsState {
    model_name: String,
    engine_id: String,
    ttft_seconds: HistogramState,
    itl_seconds: HistogramState,
    tpot_seconds: HistogramState,
    e2e_latency_seconds: HistogramState,
    queue_time_seconds: HistogramState,
    prefill_time_seconds: HistogramState,
    decode_time_seconds: HistogramState,
    inference_time_seconds: HistogramState,
    request_prompt_tokens: HistogramState,
    request_generation_tokens: HistogramState,
    iteration_tokens_total: HistogramState,
    queue_synced: bool,
    queue_running: u64,
    queue_waiting: u64,
    engine_synced: bool,
    engine_active_requests: u64,
    engine_queued_requests: u64,
    kv_cache_usage_perc: f64,
    prefix_cache_queries: u64,
    prefix_cache_hits: u64,
    preemptions_total: u64,
    request_success: BTreeMap<String, u64>,
    spec_draft_tokens_total: u64,
    spec_accepted_tokens_total: u64,
    spec_accepted_per_pos: Vec<u64>,
    lora_info: Option<LoraInfoState>,
}

impl VllmMetricsState {
    fn new(model_name: String, engine_id: String) -> Self {
        let mut request_success = BTreeMap::new();
        request_success.insert("stop".to_string(), 0);
        request_success.insert("length".to_string(), 0);
        Self {
            model_name,
            engine_id,
            ttft_seconds: HistogramState::new(TTFT_BUCKETS),
            itl_seconds: HistogramState::new(ITL_TPOT_BUCKETS),
            tpot_seconds: HistogramState::new(ITL_TPOT_BUCKETS),
            e2e_latency_seconds: HistogramState::new(E2E_DECODE_INF_BUCKETS),
            queue_time_seconds: HistogramState::new(QUEUE_PREFILL_BUCKETS),
            prefill_time_seconds: HistogramState::new(QUEUE_PREFILL_BUCKETS),
            decode_time_seconds: HistogramState::new(E2E_DECODE_INF_BUCKETS),
            inference_time_seconds: HistogramState::new(E2E_DECODE_INF_BUCKETS),
            request_prompt_tokens: HistogramState::new(PROMPT_TOKEN_BUCKETS),
            request_generation_tokens: HistogramState::new(GEN_ITER_TOKEN_BUCKETS),
            iteration_tokens_total: HistogramState::new(GEN_ITER_TOKEN_BUCKETS),
            queue_synced: false,
            queue_running: 0,
            queue_waiting: 0,
            engine_synced: false,
            engine_active_requests: 0,
            engine_queued_requests: 0,
            kv_cache_usage_perc: 0.0,
            prefix_cache_queries: 0,
            prefix_cache_hits: 0,
            preemptions_total: 0,
            request_success,
            spec_draft_tokens_total: 0,
            spec_accepted_tokens_total: 0,
            spec_accepted_per_pos: Vec::new(),
            lora_info: None,
        }
    }

    fn effective_running_waiting(&self, fallback_running: i64, fallback_waiting: i64) -> (i64, i64) {
        let running = if self.queue_synced {
            self.queue_running as i64
        } else if self.engine_synced {
            (self.engine_active_requests as i64).max(fallback_running.max(0))
        } else {
            fallback_running.max(0)
        };
        let waiting = if self.queue_synced {
            self.queue_waiting as i64
        } else if self.engine_synced {
            (self.engine_queued_requests as i64).max(fallback_waiting.max(0))
        } else {
            fallback_waiting.max(0)
        };
        (running, waiting)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MetricShardSnapshot {
    requests_ok: u64,
    requests_err: u64,
    requests_rejected_queue: u64,
    requests_timeout_queue: u64,
    requests_in_flight: i64,
    queue_depth: i64,
    retries_total: u64,
    queue_wait_ms_sum: u64,
    queue_wait_ms_count: u64,
    ttft_ms_sum: u64,
    ttft_ms_count: u64,
    ttft_le_10: u64,
    ttft_le_25: u64,
    ttft_le_50: u64,
    ttft_le_100: u64,
    ttft_le_250: u64,
    ttft_le_500: u64,
    ttft_le_1000: u64,
    ttft_slo_met: u64,
    ttft_slo_missed: u64,
    latency_ms_sum: u64,
    latency_ms_count: u64,
    prompt_tokens_total: u64,
    completion_tokens_total: u64,
    vllm: VllmMetricsState,
}

#[derive(Clone, Debug)]
struct AggregatedVllmBucket {
    ttft_seconds: HistogramState,
    itl_seconds: HistogramState,
    tpot_seconds: HistogramState,
    e2e_latency_seconds: HistogramState,
    queue_time_seconds: HistogramState,
    prefill_time_seconds: HistogramState,
    decode_time_seconds: HistogramState,
    inference_time_seconds: HistogramState,
    request_prompt_tokens: HistogramState,
    request_generation_tokens: HistogramState,
    iteration_tokens_total: HistogramState,
    running: i64,
    waiting: i64,
    kv_cache_usage_perc: f64,
    prefix_cache_queries: u64,
    prefix_cache_hits: u64,
    preemptions_total: u64,
    request_success: BTreeMap<String, u64>,
    spec_draft_tokens_total: u64,
    spec_accepted_tokens_total: u64,
    spec_accepted_per_pos: Vec<u64>,
}

impl AggregatedVllmBucket {
    fn from_state(v: &VllmMetricsState, fallback_running: i64, fallback_waiting: i64) -> Self {
        let (running, waiting) = v.effective_running_waiting(fallback_running, fallback_waiting);
        Self {
            ttft_seconds: v.ttft_seconds.clone(),
            itl_seconds: v.itl_seconds.clone(),
            tpot_seconds: v.tpot_seconds.clone(),
            e2e_latency_seconds: v.e2e_latency_seconds.clone(),
            queue_time_seconds: v.queue_time_seconds.clone(),
            prefill_time_seconds: v.prefill_time_seconds.clone(),
            decode_time_seconds: v.decode_time_seconds.clone(),
            inference_time_seconds: v.inference_time_seconds.clone(),
            request_prompt_tokens: v.request_prompt_tokens.clone(),
            request_generation_tokens: v.request_generation_tokens.clone(),
            iteration_tokens_total: v.iteration_tokens_total.clone(),
            running,
            waiting,
            kv_cache_usage_perc: clamp_unit(v.kv_cache_usage_perc),
            prefix_cache_queries: v.prefix_cache_queries,
            prefix_cache_hits: v.prefix_cache_hits,
            preemptions_total: v.preemptions_total,
            request_success: v
                .request_success
                .iter()
                .fold(BTreeMap::new(), |mut acc, (k, &cnt)| {
                    *acc.entry(k.replace('\r', "")).or_insert(0) += cnt;
                    acc
                }),
            spec_draft_tokens_total: v.spec_draft_tokens_total,
            spec_accepted_tokens_total: v.spec_accepted_tokens_total,
            spec_accepted_per_pos: v.spec_accepted_per_pos.clone(),
        }
    }

    fn merge_from(&mut self, v: &VllmMetricsState, fallback_running: i64, fallback_waiting: i64) {
        self.ttft_seconds.merge_from(&v.ttft_seconds);
        self.itl_seconds.merge_from(&v.itl_seconds);
        self.tpot_seconds.merge_from(&v.tpot_seconds);
        self.e2e_latency_seconds.merge_from(&v.e2e_latency_seconds);
        self.queue_time_seconds.merge_from(&v.queue_time_seconds);
        self.prefill_time_seconds.merge_from(&v.prefill_time_seconds);
        self.decode_time_seconds.merge_from(&v.decode_time_seconds);
        self.inference_time_seconds
            .merge_from(&v.inference_time_seconds);
        self.request_prompt_tokens
            .merge_from(&v.request_prompt_tokens);
        self.request_generation_tokens
            .merge_from(&v.request_generation_tokens);
        self.iteration_tokens_total
            .merge_from(&v.iteration_tokens_total);
        let (r, w) = v.effective_running_waiting(fallback_running, fallback_waiting);
        self.running += r;
        self.waiting += w;
        self.kv_cache_usage_perc = self.kv_cache_usage_perc.max(clamp_unit(v.kv_cache_usage_perc));
        self.prefix_cache_queries += v.prefix_cache_queries;
        self.prefix_cache_hits += v.prefix_cache_hits;
        self.preemptions_total += v.preemptions_total;
        for (reason, cnt) in &v.request_success {
            *self
                .request_success
                .entry(reason.replace('\r', ""))
                .or_insert(0) += *cnt;
        }
        self.spec_draft_tokens_total += v.spec_draft_tokens_total;
        self.spec_accepted_tokens_total += v.spec_accepted_tokens_total;
        if v.spec_accepted_per_pos.len() > self.spec_accepted_per_pos.len() {
            self.spec_accepted_per_pos
                .resize(v.spec_accepted_per_pos.len(), 0);
        }
        for (i, val) in v.spec_accepted_per_pos.iter().enumerate() {
            self.spec_accepted_per_pos[i] += *val;
        }
    }
}

pub struct Metrics {
    pub requests_ok: AtomicU64,
    pub requests_err: AtomicU64,
    pub requests_rejected_queue: AtomicU64,
    pub requests_timeout_queue: AtomicU64,
    pub requests_in_flight: AtomicI64,
    pub queue_depth: AtomicI64,
    pub retries_total: AtomicU64,
    pub queue_wait_ms_sum: AtomicU64,
    pub queue_wait_ms_count: AtomicU64,
    pub ttft_ms_sum: AtomicU64,
    pub ttft_ms_count: AtomicU64,
    pub ttft_le_10: AtomicU64,
    pub ttft_le_25: AtomicU64,
    pub ttft_le_50: AtomicU64,
    pub ttft_le_100: AtomicU64,
    pub ttft_le_250: AtomicU64,
    pub ttft_le_500: AtomicU64,
    pub ttft_le_1000: AtomicU64,
    pub ttft_slo_met: AtomicU64,
    pub ttft_slo_missed: AtomicU64,
    pub latency_ms_sum: AtomicU64,
    pub latency_ms_count: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub completion_tokens_total: AtomicU64,
    ttft_window: Mutex<VecDeque<u64>>,
    vllm: Mutex<VllmMetricsState>,
    multiproc_dir: Option<PathBuf>,
    shard_id: u64,
    persist_lock: Mutex<()>,
    tmp_seq: AtomicU64,
}

impl Default for Metrics {
    fn default() -> Self {
        let model_name = std::env::var("SPARK_PLUG_SERVED_MODEL_NAME")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("SPARK_PLUG_MODEL_NAME")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "default".to_string());
        let engine_id = std::env::var("SPARK_PLUG_ENGINE_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "0".to_string());
        let multiproc_dir = env_multiproc_dir();
        Self::with_options(model_name, engine_id, multiproc_dir)
    }
}

impl Metrics {
    pub fn new(model_name: impl Into<String>, engine_id: impl Into<String>) -> Self {
        Self::with_options(model_name, engine_id, env_multiproc_dir())
    }

    pub fn from_config(cfg: &Config) -> Self {
        let model = cfg.effective_model_name();
        let model = if model.trim().is_empty() {
            "default"
        } else {
            model.trim()
        };
        let engine = if cfg.engine_id.trim().is_empty() {
            "0"
        } else {
            cfg.engine_id.trim()
        };
        Self::with_options(model, engine, env_multiproc_dir())
    }

    pub fn with_options(
        model_name: impl Into<String>,
        engine_id: impl Into<String>,
        multiproc_dir: Option<PathBuf>,
    ) -> Self {
        let model_raw = model_name.into();
        let model = if model_raw.trim().is_empty() {
            "default".to_string()
        } else {
            model_raw
        };
        let eng_raw = engine_id.into();
        let eng = if eng_raw.trim().is_empty() {
            "0".to_string()
        } else {
            eng_raw
        };
        let dir = multiproc_dir.filter(|p| !p.as_os_str().is_empty());
        if let Some(ref d) = dir {
            let _ = std::fs::create_dir_all(d);
        }
        let m = Self {
            requests_ok: AtomicU64::new(0),
            requests_err: AtomicU64::new(0),
            requests_rejected_queue: AtomicU64::new(0),
            requests_timeout_queue: AtomicU64::new(0),
            requests_in_flight: AtomicI64::new(0),
            queue_depth: AtomicI64::new(0),
            retries_total: AtomicU64::new(0),
            queue_wait_ms_sum: AtomicU64::new(0),
            queue_wait_ms_count: AtomicU64::new(0),
            ttft_ms_sum: AtomicU64::new(0),
            ttft_ms_count: AtomicU64::new(0),
            ttft_le_10: AtomicU64::new(0),
            ttft_le_25: AtomicU64::new(0),
            ttft_le_50: AtomicU64::new(0),
            ttft_le_100: AtomicU64::new(0),
            ttft_le_250: AtomicU64::new(0),
            ttft_le_500: AtomicU64::new(0),
            ttft_le_1000: AtomicU64::new(0),
            ttft_slo_met: AtomicU64::new(0),
            ttft_slo_missed: AtomicU64::new(0),
            latency_ms_sum: AtomicU64::new(0),
            latency_ms_count: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0),
            completion_tokens_total: AtomicU64::new(0),
            ttft_window: Mutex::new(VecDeque::with_capacity(TTFT_WINDOW_CAP)),
            vllm: Mutex::new(VllmMetricsState::new(model, eng)),
            multiproc_dir: dir,
            shard_id: SHARD_SEQ.fetch_add(1, Ordering::Relaxed),
            persist_lock: Mutex::new(()),
            tmp_seq: AtomicU64::new(1),
        };
        m.persist_shard();
        m
    }

    pub fn set_identity(&self, model_name: &str, engine_id: &str) {
        if let Ok(mut v) = self.vllm.lock() {
            if !model_name.trim().is_empty() {
                v.model_name = model_name.to_string();
            }
            if !engine_id.trim().is_empty() {
                v.engine_id = engine_id.to_string();
            }
        }
        self.persist_shard();
    }

    pub fn identity(&self) -> (String, String) {
        match self.vllm.lock() {
            Ok(v) => (v.model_name.clone(), v.engine_id.clone()),
            Err(_) => ("default".to_string(), "0".to_string()),
        }
    }

    pub fn record_queue_wait(&self, ms: u64) {
        self.queue_wait_ms_sum.fetch_add(ms, Ordering::Relaxed);
        self.queue_wait_ms_count.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut v) = self.vllm.lock() {
            v.queue_time_seconds.observe((ms as f64) / 1000.0);
        }
        self.persist_shard();
    }

    pub fn record_ttft(&self, ms: u64, slo_ms: u64) {
        self.record_ttft_inner(ms, (ms as f64) / 1000.0, slo_ms);
    }

    pub fn record_ttft_precise(&self, ms: f64, slo_ms: u64) {
        if !ms.is_finite() {
            return;
        }
        let clamped_ms = if ms > 0.0 { ms } else { 0.0 };
        let ms_u64 = clamped_ms.round() as u64;
        self.record_ttft_inner(ms_u64, clamped_ms / 1000.0, slo_ms);
    }

    fn record_ttft_inner(&self, ms: u64, secs: f64, slo_ms: u64) {
        self.ttft_ms_sum.fetch_add(ms, Ordering::Relaxed);
        self.ttft_ms_count.fetch_add(1, Ordering::Relaxed);
        if ms <= 10 {
            self.ttft_le_10.fetch_add(1, Ordering::Relaxed);
        }
        if ms <= 25 {
            self.ttft_le_25.fetch_add(1, Ordering::Relaxed);
        }
        if ms <= 50 {
            self.ttft_le_50.fetch_add(1, Ordering::Relaxed);
        }
        if ms <= 100 {
            self.ttft_le_100.fetch_add(1, Ordering::Relaxed);
        }
        if ms <= 250 {
            self.ttft_le_250.fetch_add(1, Ordering::Relaxed);
        }
        if ms <= 500 {
            self.ttft_le_500.fetch_add(1, Ordering::Relaxed);
        }
        if ms <= 1000 {
            self.ttft_le_1000.fetch_add(1, Ordering::Relaxed);
        }
        if ms <= slo_ms {
            self.ttft_slo_met.fetch_add(1, Ordering::Relaxed);
        } else {
            self.ttft_slo_missed.fetch_add(1, Ordering::Relaxed);
        }
        if let Ok(mut w) = self.ttft_window.lock() {
            if w.len() >= TTFT_WINDOW_CAP {
                w.pop_front();
            }
            w.push_back(ms);
        }
        if let Ok(mut v) = self.vllm.lock() {
            v.ttft_seconds.observe(secs);
        }
        self.persist_shard();
    }

    pub fn ttft_percentiles(&self) -> (u64, u64, u64) {
        let mut vals: Vec<u64> = match self.ttft_window.lock() {
            Ok(w) => w.iter().copied().collect(),
            Err(_) => return (0, 0, 0),
        };
        if vals.is_empty() {
            return (0, 0, 0);
        }
        vals.sort_unstable();
        let at = |p: f64| -> u64 {
            let idx = ((p / 100.0) * (vals.len() as f64)).ceil() as usize;
            vals[idx.saturating_sub(1).min(vals.len() - 1)]
        };
        (at(50.0), at(95.0), at(99.0))
    }

    pub fn record_latency(&self, ms: u64) {
        self.latency_ms_sum.fetch_add(ms, Ordering::Relaxed);
        self.latency_ms_count.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut v) = self.vllm.lock() {
            v.e2e_latency_seconds.observe((ms as f64) / 1000.0);
        }
        self.persist_shard();
    }

    pub fn record_tokens(&self, prompt: u64, completion: u64) {
        self.prompt_tokens_total.fetch_add(prompt, Ordering::Relaxed);
        self.completion_tokens_total
            .fetch_add(completion, Ordering::Relaxed);
        if let Ok(mut v) = self.vllm.lock() {
            v.request_prompt_tokens.observe(prompt as f64);
            v.request_generation_tokens.observe(completion as f64);
        }
        self.persist_shard();
    }

    pub fn record_itl_seconds(&self, secs: f64) {
        if !secs.is_finite() {
            return;
        }
        if let Ok(mut v) = self.vllm.lock() {
            v.itl_seconds.observe(secs);
        }
        self.persist_shard();
    }

    pub fn record_tpot_seconds(&self, secs: f64) {
        if !secs.is_finite() {
            return;
        }
        if let Ok(mut v) = self.vllm.lock() {
            v.tpot_seconds.observe(secs);
        }
        self.persist_shard();
    }

    pub fn record_prefill_time_seconds(&self, secs: f64) {
        if !secs.is_finite() {
            return;
        }
        if let Ok(mut v) = self.vllm.lock() {
            v.prefill_time_seconds.observe(secs);
        }
        self.persist_shard();
    }

    pub fn record_decode_time_seconds(&self, secs: f64) {
        if !secs.is_finite() {
            return;
        }
        if let Ok(mut v) = self.vllm.lock() {
            v.decode_time_seconds.observe(secs);
        }
        self.persist_shard();
    }

    pub fn record_inference_time_seconds(&self, secs: f64) {
        if !secs.is_finite() {
            return;
        }
        if let Ok(mut v) = self.vllm.lock() {
            v.inference_time_seconds.observe(secs);
        }
        self.persist_shard();
    }

    pub fn record_iteration_tokens(&self, tokens: usize) {
        if let Ok(mut v) = self.vllm.lock() {
            v.iteration_tokens_total.observe(tokens as f64);
        }
        self.persist_shard();
    }

    pub fn record_engine_timing(&self, timing: &EngineTimingSummary) {
        if let Ok(mut v) = self.vllm.lock() {
            if timing.prefill_ms.is_finite() {
                v.prefill_time_seconds
                    .observe(timing.prefill_ms.max(0.0) / 1000.0);
            }
            if timing.decode_ms.is_finite() {
                v.decode_time_seconds
                    .observe(timing.decode_ms.max(0.0) / 1000.0);
            }
            if timing.inference_ms.is_finite() {
                v.inference_time_seconds
                    .observe(timing.inference_ms.max(0.0) / 1000.0);
            }
            if timing.iteration_tokens > 0 {
                v.iteration_tokens_total
                    .observe(timing.iteration_tokens as f64);
            }
            if timing.spec_draft_tokens > 0 || !timing.spec_accepted_per_pos.is_empty() {
                v.spec_draft_tokens_total += timing.spec_draft_tokens;
                v.spec_accepted_tokens_total += timing.spec_accepted_tokens;
                if timing.spec_accepted_per_pos.len() > v.spec_accepted_per_pos.len() {
                    v.spec_accepted_per_pos
                        .resize(timing.spec_accepted_per_pos.len(), 0);
                }
                for (i, &cnt) in timing.spec_accepted_per_pos.iter().enumerate() {
                    v.spec_accepted_per_pos[i] += cnt;
                }
            }
        }
        self.persist_shard();
    }

    pub fn record_request_success(&self, finished_reason: &str) {
        let cleaned = finished_reason.replace('\r', "");
        let reason = if cleaned.trim().is_empty() {
            "stop".to_string()
        } else {
            cleaned.trim().to_string()
        };
        if let Ok(mut v) = self.vllm.lock() {
            *v.request_success.entry(reason).or_insert(0) += 1;
        }
        self.persist_shard();
    }

    pub fn sync_queue_state(&self, queue: &PriorityQueue) {
        let running = queue.running_count() as u64;
        let waiting = queue.waiting_count() as u64;
        self.queue_depth.store(waiting as i64, Ordering::Relaxed);
        if let Ok(mut v) = self.vllm.lock() {
            v.queue_synced = true;
            v.queue_running = running;
            v.queue_waiting = waiting;
        }
        self.persist_shard();
    }

    pub fn sync_engine_metrics(&self, lm: &EngineLoadMetrics) {
        if let Ok(mut v) = self.vllm.lock() {
            v.engine_synced = true;
            v.engine_active_requests = lm.active_requests as u64;
            v.engine_queued_requests = lm.queued_requests as u64;
            v.kv_cache_usage_perc = clamp_unit(lm.kv_cache_usage_ratio);
            v.prefix_cache_queries = v.prefix_cache_queries.max(lm.apc_cache_queries);
            v.prefix_cache_hits = v.prefix_cache_hits.max(lm.apc_cache_hits);
            v.preemptions_total = v.preemptions_total.max(lm.preemptions_total);
            v.spec_draft_tokens_total = v.spec_draft_tokens_total.max(lm.spec_draft_tokens_total);
            v.spec_accepted_tokens_total = v
                .spec_accepted_tokens_total
                .max(lm.spec_accepted_tokens_total);
            if lm.spec_accepted_per_pos.len() > v.spec_accepted_per_pos.len() {
                v.spec_accepted_per_pos
                    .resize(lm.spec_accepted_per_pos.len(), 0);
            }
            for (i, &cnt) in lm.spec_accepted_per_pos.iter().enumerate() {
                v.spec_accepted_per_pos[i] = v.spec_accepted_per_pos[i].max(cnt);
            }
        }
        self.persist_shard();
    }

    pub fn set_lora_requests_info(
        &self,
        running_adapters: &[String],
        waiting_adapters: &[String],
        max_lora: usize,
    ) {
        self.set_lora_requests_info_with_loaded(running_adapters, waiting_adapters, max_lora, false);
    }

    pub fn set_lora_requests_info_with_loaded(
        &self,
        running_adapters: &[String],
        waiting_adapters: &[String],
        max_lora: usize,
        has_loaded: bool,
    ) {
        if let Ok(mut v) = self.vllm.lock() {
            if running_adapters.is_empty() && waiting_adapters.is_empty() && !has_loaded {
                v.lora_info = None;
            } else {
                v.lora_info = Some(LoraInfoState {
                    running_lora_adapters: running_adapters.join(","),
                    waiting_lora_adapters: waiting_adapters.join(","),
                    max_lora: max_lora.to_string(),
                    value: running_adapters.len() as f64,
                });
            }
        }
        self.persist_shard();
    }

    pub fn track_in_flight(self: &Arc<Self>) -> MetricsInFlightGuard {
        MetricsInFlightGuard::new(self.clone())
    }

    fn snapshot(&self) -> MetricShardSnapshot {
        let vllm = match self.vllm.lock() {
            Ok(v) => v.clone(),
            Err(_) => VllmMetricsState::new("default".to_string(), "0".to_string()),
        };
        MetricShardSnapshot {
            requests_ok: self.requests_ok.load(Ordering::Relaxed),
            requests_err: self.requests_err.load(Ordering::Relaxed),
            requests_rejected_queue: self.requests_rejected_queue.load(Ordering::Relaxed),
            requests_timeout_queue: self.requests_timeout_queue.load(Ordering::Relaxed),
            requests_in_flight: self.requests_in_flight.load(Ordering::Relaxed),
            queue_depth: self.queue_depth.load(Ordering::Relaxed),
            retries_total: self.retries_total.load(Ordering::Relaxed),
            queue_wait_ms_sum: self.queue_wait_ms_sum.load(Ordering::Relaxed),
            queue_wait_ms_count: self.queue_wait_ms_count.load(Ordering::Relaxed),
            ttft_ms_sum: self.ttft_ms_sum.load(Ordering::Relaxed),
            ttft_ms_count: self.ttft_ms_count.load(Ordering::Relaxed),
            ttft_le_10: self.ttft_le_10.load(Ordering::Relaxed),
            ttft_le_25: self.ttft_le_25.load(Ordering::Relaxed),
            ttft_le_50: self.ttft_le_50.load(Ordering::Relaxed),
            ttft_le_100: self.ttft_le_100.load(Ordering::Relaxed),
            ttft_le_250: self.ttft_le_250.load(Ordering::Relaxed),
            ttft_le_500: self.ttft_le_500.load(Ordering::Relaxed),
            ttft_le_1000: self.ttft_le_1000.load(Ordering::Relaxed),
            ttft_slo_met: self.ttft_slo_met.load(Ordering::Relaxed),
            ttft_slo_missed: self.ttft_slo_missed.load(Ordering::Relaxed),
            latency_ms_sum: self.latency_ms_sum.load(Ordering::Relaxed),
            latency_ms_count: self.latency_ms_count.load(Ordering::Relaxed),
            prompt_tokens_total: self.prompt_tokens_total.load(Ordering::Relaxed),
            completion_tokens_total: self.completion_tokens_total.load(Ordering::Relaxed),
            vllm,
        }
    }

    fn persist_shard(&self) {
        let Some(ref dir) = self.multiproc_dir else {
            return;
        };
        let _guard = self.persist_lock.lock().unwrap_or_else(|e| e.into_inner());
        let pid = std::process::id();
        let seq = self.tmp_seq.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!("spark_plug_mp_{}_{}.{}.tmp", pid, self.shard_id, seq));
        let dst = dir.join(format!("spark_plug_mp_{}_{}.json", pid, self.shard_id));
        let snap = self.snapshot();
        if let Ok(json) = serde_json::to_vec(&snap) {
            if std::fs::write(&tmp, &json).is_ok() {
                if std::fs::rename(&tmp, &dst).is_err() {
                    let _ = std::fs::remove_file(&tmp);
                }
            } else {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }

    fn collect_shards(&self) -> Vec<MetricShardSnapshot> {
        self.persist_shard();
        let Some(ref dir) = self.multiproc_dir else {
            return vec![self.snapshot()];
        };
        let own_name = format!("spark_plug_mp_{}_{}.json", std::process::id(), self.shard_id);
        let mut shards = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if name == own_name {
                    continue;
                }
                if name.starts_with("spark_plug_mp_") && name.ends_with(".json") {
                    if let Ok(bytes) = std::fs::read(&path) {
                        if let Ok(snap) = serde_json::from_slice::<MetricShardSnapshot>(&bytes) {
                            shards.push(snap);
                        }
                    }
                }
            }
        }
        shards.push(self.snapshot());
        shards
    }

    pub fn render_prometheus(&self, backend_lines: &str) -> String {
        let shards = self.collect_shards();

        let mut req_ok = 0u64;
        let mut req_err = 0u64;
        let mut req_qfull = 0u64;
        let mut req_qtimeout = 0u64;
        let mut req_in_flight = 0i64;
        let mut queue_depth = 0i64;
        let mut retries = 0u64;
        let mut qw_sum = 0u64;
        let mut qw_count = 0u64;
        let mut ttft_sum = 0u64;
        let mut ttft_count = 0u64;
        let mut ttft_le_10 = 0u64;
        let mut ttft_le_25 = 0u64;
        let mut ttft_le_50 = 0u64;
        let mut ttft_le_100 = 0u64;
        let mut ttft_le_250 = 0u64;
        let mut ttft_le_500 = 0u64;
        let mut ttft_le_1000 = 0u64;
        let mut ttft_slo_met = 0u64;
        let mut ttft_slo_missed = 0u64;
        let mut lat_sum = 0u64;
        let mut lat_count = 0u64;
        let mut prompt_toks = 0u64;
        let mut comp_toks = 0u64;

        let mut by_identity: BTreeMap<ModelEngineLabels, AggregatedVllmBucket> = BTreeMap::new();
        let mut lora_entries: BTreeMap<LoraInfoLabels, f64> = BTreeMap::new();

        for s in &shards {
            req_ok += s.requests_ok;
            req_err += s.requests_err;
            req_qfull += s.requests_rejected_queue;
            req_qtimeout += s.requests_timeout_queue;
            req_in_flight += s.requests_in_flight;
            queue_depth += s.queue_depth;
            retries += s.retries_total;
            qw_sum += s.queue_wait_ms_sum;
            qw_count += s.queue_wait_ms_count;
            ttft_sum += s.ttft_ms_sum;
            ttft_count += s.ttft_ms_count;
            ttft_le_10 += s.ttft_le_10;
            ttft_le_25 += s.ttft_le_25;
            ttft_le_50 += s.ttft_le_50;
            ttft_le_100 += s.ttft_le_100;
            ttft_le_250 += s.ttft_le_250;
            ttft_le_500 += s.ttft_le_500;
            ttft_le_1000 += s.ttft_le_1000;
            ttft_slo_met += s.ttft_slo_met;
            ttft_slo_missed += s.ttft_slo_missed;
            lat_sum += s.latency_ms_sum;
            lat_count += s.latency_ms_count;
            prompt_toks += s.prompt_tokens_total;
            comp_toks += s.completion_tokens_total;

            let key = ModelEngineLabels {
                model_name: EscapedLabel::new(s.vllm.model_name.clone()),
                engine: EscapedLabel::new(s.vllm.engine_id.clone()),
            };
            by_identity
                .entry(key)
                .and_modify(|acc| acc.merge_from(&s.vllm, s.requests_in_flight, s.queue_depth))
                .or_insert_with(|| {
                    AggregatedVllmBucket::from_state(&s.vllm, s.requests_in_flight, s.queue_depth)
                });

            if let Some(ref li) = s.vllm.lora_info {
                let lkey = LoraInfoLabels {
                    model_name: EscapedLabel::new(s.vllm.model_name.clone()),
                    engine: EscapedLabel::new(s.vllm.engine_id.clone()),
                    running_lora_adapters: EscapedLabel::new(li.running_lora_adapters.clone()),
                    waiting_lora_adapters: EscapedLabel::new(li.waiting_lora_adapters.clone()),
                    max_lora: EscapedLabel::new(li.max_lora.clone()),
                };
                let val = if li.value.is_finite() && li.value >= 0.0 {
                    li.value
                } else {
                    0.0
                };
                lora_entries
                    .entry(lkey)
                    .and_modify(|cur| *cur = cur.max(val))
                    .or_insert(val);
            }
        }

        let mut registry = Registry::default();

        // 1. Legacy spark_plug_* counters & gauges via prometheus-client
        let spark_plug_requests = Family::<OutcomeLabels, Counter>::default();
        for (outcome, val) in [
            ("ok", req_ok),
            ("error", req_err),
            ("queue_full", req_qfull),
            ("queue_timeout", req_qtimeout),
        ] {
            spark_plug_requests
                .get_or_create(&OutcomeLabels {
                    outcome: outcome.to_string(),
                })
                .inc_by(val);
        }
        registry.register(
            "spark_plug_requests",
            "Total inference requests by outcome",
            spark_plug_requests,
        );

        let spark_plug_in_flight = Gauge::<i64, AtomicI64>::default();
        spark_plug_in_flight.set(req_in_flight);
        registry.register(
            "spark_plug_requests_in_flight",
            "Active in-flight inference requests",
            spark_plug_in_flight,
        );

        let spark_plug_queue_depth = Gauge::<i64, AtomicI64>::default();
        spark_plug_queue_depth.set(queue_depth);
        registry.register(
            "spark_plug_queue_depth",
            "Current queued requests waiting for slot",
            spark_plug_queue_depth,
        );

        let spark_plug_retries = Counter::<u64, AtomicU64>::default();
        spark_plug_retries.inc_by(retries);
        registry.register(
            "spark_plug_retries",
            "Total upstream backend retries",
            spark_plug_retries,
        );

        let spark_plug_ttft_slo = Family::<ResultLabels, Counter>::default();
        spark_plug_ttft_slo
            .get_or_create(&ResultLabels {
                result: "met".to_string(),
            })
            .inc_by(ttft_slo_met);
        spark_plug_ttft_slo
            .get_or_create(&ResultLabels {
                result: "missed".to_string(),
            })
            .inc_by(ttft_slo_missed);
        registry.register(
            "spark_plug_ttft_slo",
            "Requests meeting or missing the configured TTFT SLO",
            spark_plug_ttft_slo,
        );

        let spark_plug_tokens = Family::<KindLabels, Counter>::default();
        spark_plug_tokens
            .get_or_create(&KindLabels {
                kind: "prompt".to_string(),
            })
            .inc_by(prompt_toks);
        spark_plug_tokens
            .get_or_create(&KindLabels {
                kind: "completion".to_string(),
            })
            .inc_by(comp_toks);
        registry.register(
            "spark_plug_tokens",
            "Total prompt and completion tokens",
            spark_plug_tokens,
        );

        // 2. Core vllm:* histograms (#253-#257, #264)
        macro_rules! register_vllm_hist {
            ($name:expr, $help:expr, $field:ident) => {{
                let entries = by_identity
                    .iter()
                    .map(|(k, b)| (k.clone(), b.$field.clone()))
                    .collect();
                registry.register($name, $help, LabeledHistogramSeries { entries });
            }};
        }

        register_vllm_hist!(
            "vllm:time_to_first_token_seconds",
            "Histogram of time to first token in seconds",
            ttft_seconds
        );
        register_vllm_hist!(
            "vllm:inter_token_latency_seconds",
            "Histogram of inter-token latency in seconds",
            itl_seconds
        );
        register_vllm_hist!(
            "vllm:time_per_output_token_seconds",
            "Histogram of time per output token in seconds",
            tpot_seconds
        );
        register_vllm_hist!(
            "vllm:e2e_request_latency_seconds",
            "Histogram of end-to-end request latency in seconds",
            e2e_latency_seconds
        );
        register_vllm_hist!(
            "vllm:request_queue_time_seconds",
            "Histogram of time spent in request queue in seconds",
            queue_time_seconds
        );
        register_vllm_hist!(
            "vllm:request_prefill_time_seconds",
            "Histogram of time spent in prefill phase in seconds",
            prefill_time_seconds
        );
        register_vllm_hist!(
            "vllm:request_decode_time_seconds",
            "Histogram of time spent in decode phase in seconds",
            decode_time_seconds
        );
        register_vllm_hist!(
            "vllm:request_inference_time_seconds",
            "Histogram of request inference execution time in seconds",
            inference_time_seconds
        );
        register_vllm_hist!(
            "vllm:request_prompt_tokens",
            "Histogram of prompt token counts per request",
            request_prompt_tokens
        );
        register_vllm_hist!(
            "vllm:request_generation_tokens",
            "Histogram of generated token counts per request",
            request_generation_tokens
        );
        register_vllm_hist!(
            "vllm:iteration_tokens_total",
            "Histogram of tokens processed per engine iteration",
            iteration_tokens_total
        );

        // 3. Core vllm:* gauges & counters (#256, #258, #259, #261, #265)
        let running_fam = Family::<ModelEngineLabels, Gauge>::default();
        let waiting_fam = Family::<ModelEngineLabels, Gauge>::default();
        let kv_usage_fam = Family::<ModelEngineLabels, Gauge<f64, AtomicU64>>::default();
        let apc_queries_fam = Family::<ModelEngineLabels, Counter>::default();
        let apc_hits_fam = Family::<ModelEngineLabels, Counter>::default();
        let preemptions_fam = Family::<ModelEngineLabels, Counter>::default();
        let req_success_fam = Family::<RequestSuccessLabels, Counter>::default();

        for (lbl, b) in &by_identity {
            running_fam.get_or_create(lbl).set(b.running);
            waiting_fam.get_or_create(lbl).set(b.waiting);
            kv_usage_fam
                .get_or_create(lbl)
                .set(clamp_unit(b.kv_cache_usage_perc));
            apc_queries_fam
                .get_or_create(lbl)
                .inc_by(b.prefix_cache_queries);
            apc_hits_fam.get_or_create(lbl).inc_by(b.prefix_cache_hits);
            preemptions_fam
                .get_or_create(lbl)
                .inc_by(b.preemptions_total);

            for (reason, &cnt) in &b.request_success {
                req_success_fam
                    .get_or_create(&RequestSuccessLabels {
                        model_name: lbl.model_name.clone(),
                        engine: lbl.engine.clone(),
                        finished_reason: EscapedLabel::new(reason.clone()),
                    })
                    .inc_by(cnt);
            }
        }

        registry.register(
            "vllm:num_requests_running",
            "Number of requests currently running on GPU or in flight",
            running_fam,
        );
        registry.register(
            "vllm:num_requests_waiting",
            "Number of requests waiting to be processed",
            waiting_fam,
        );
        registry.register(
            "vllm:kv_cache_usage_perc",
            "KV-cache usage ratio in [0.0, 1.0]",
            kv_usage_fam,
        );
        registry.register(
            "vllm:prefix_cache_queries",
            "Prefix cache queries total",
            apc_queries_fam,
        );
        registry.register(
            "vllm:prefix_cache_hits",
            "Prefix cache hits total",
            apc_hits_fam,
        );
        registry.register(
            "vllm:num_preemptions",
            "Cumulative number of request preemptions",
            preemptions_fam,
        );
        registry.register(
            "vllm:request_success",
            "Count of successfully completed requests by finish reason",
            req_success_fam,
        );

        // 4. Optional speculative decoding metrics (#262) — NEVER emit orphan headers when inactive
        let any_spec = by_identity
            .values()
            .any(|b| b.spec_draft_tokens_total > 0 || !b.spec_accepted_per_pos.is_empty());
        if any_spec {
            let acc_rate_fam = Family::<ModelEngineLabels, Gauge<f64, AtomicU64>>::default();
            let draft_fam = Family::<ModelEngineLabels, Counter>::default();
            let acc_fam = Family::<ModelEngineLabels, Counter>::default();
            let pos_fam = Family::<SpecPosLabels, Counter>::default();
            let mut has_pos = false;

            for (lbl, b) in &by_identity {
                if b.spec_draft_tokens_total == 0 && b.spec_accepted_per_pos.is_empty() {
                    continue;
                }
                let rate = if b.spec_draft_tokens_total > 0 {
                    ((b.spec_accepted_tokens_total as f64) / (b.spec_draft_tokens_total as f64))
                        .clamp(0.0, 1.0)
                } else {
                    0.0
                };
                acc_rate_fam.get_or_create(lbl).set(rate);
                draft_fam
                    .get_or_create(lbl)
                    .inc_by(b.spec_draft_tokens_total);
                acc_fam
                    .get_or_create(lbl)
                    .inc_by(b.spec_accepted_tokens_total);
                for (pos_idx, &cnt) in b.spec_accepted_per_pos.iter().enumerate() {
                    has_pos = true;
                    pos_fam
                        .get_or_create(&SpecPosLabels {
                            model_name: lbl.model_name.clone(),
                            engine: lbl.engine.clone(),
                            position: EscapedLabel::new(pos_idx.to_string()),
                        })
                        .inc_by(cnt);
                }
            }

            registry.register(
                "vllm:spec_decode_draft_acceptance_rate",
                "Speculative decoding draft token acceptance rate",
                acc_rate_fam,
            );
            registry.register(
                "vllm:spec_decode_num_draft_tokens",
                "Total number of draft tokens proposed",
                draft_fam,
            );
            registry.register(
                "vllm:spec_decode_num_accepted_tokens",
                "Total number of draft tokens accepted",
                acc_fam,
            );
            if has_pos {
                registry.register(
                    "vllm:spec_decode_num_accepted_tokens_per_pos",
                    "Accepted speculative tokens by draft position",
                    pos_fam,
                );
            }
        }

        // 5. Optional LoRA info metric (#266) — NEVER emit orphan headers when inactive
        if !lora_entries.is_empty() {
            let lora_fam = Family::<LoraInfoLabels, Gauge<f64, AtomicU64>>::default();
            for (lbl, val) in lora_entries {
                lora_fam.get_or_create(&lbl).set(val);
            }
            registry.register(
                "vllm:lora_requests_info",
                "Active and waiting LoRA adapter requests info",
                lora_fam,
            );
        }

        let mut out = String::with_capacity(4096);
        let _ = prometheus_client::encoding::text::encode(&mut out, &registry);
        // Strip trailing `# EOF\n` emitted by prometheus-client so legacy + backend lines precede `# EOF\n`.
        if let Some(stripped) = out.strip_suffix("# EOF\n") {
            out.truncate(stripped.len());
        } else if let Some(stripped) = out.strip_suffix("# EOF") {
            out.truncate(stripped.len());
        }

        // 6. Legacy summary & integer-bucket TTFT histogram (preserving dashboard.js regexes + OpenMetrics 1.0)
        let _ = write!(
            out,
            "# HELP spark_plug_queue_wait_ms Queue wait duration sum/count\n\
             # TYPE spark_plug_queue_wait_ms summary\n\
             spark_plug_queue_wait_ms_sum {qw_sum}\n\
             spark_plug_queue_wait_ms_count {qw_count}\n\
             # HELP spark_plug_ttft_ms Time to first token histogram\n\
             # TYPE spark_plug_ttft_ms histogram\n\
             spark_plug_ttft_ms_bucket{{le=\"10\"}} {ttft_le_10}\n\
             spark_plug_ttft_ms_bucket{{le=\"25\"}} {ttft_le_25}\n\
             spark_plug_ttft_ms_bucket{{le=\"50\"}} {ttft_le_50}\n\
             spark_plug_ttft_ms_bucket{{le=\"100\"}} {ttft_le_100}\n\
             spark_plug_ttft_ms_bucket{{le=\"250\"}} {ttft_le_250}\n\
             spark_plug_ttft_ms_bucket{{le=\"500\"}} {ttft_le_500}\n\
             spark_plug_ttft_ms_bucket{{le=\"1000\"}} {ttft_le_1000}\n\
             spark_plug_ttft_ms_bucket{{le=\"+Inf\"}} {ttft_count}\n\
             spark_plug_ttft_ms_sum {ttft_sum}\n\
             spark_plug_ttft_ms_count {ttft_count}\n\
             # HELP spark_plug_latency_ms Total request latency sum/count\n\
             # TYPE spark_plug_latency_ms summary\n\
             spark_plug_latency_ms_sum {lat_sum}\n\
             spark_plug_latency_ms_count {lat_count}\n",
        );

        let normalized_backend = backend_lines.replace("\r\n", "\n");
        if !normalized_backend.is_empty() {
            out.push_str(&normalized_backend);
            if !normalized_backend.ends_with('\n') {
                out.push('\n');
            }
        }
        out.push_str("# EOF\n");
        out
    }
}

fn env_multiproc_dir() -> Option<PathBuf> {
    std::env::var("PROMETHEUS_MULTIPROC_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn clamp_unit(val: f64) -> f64 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// RAII guard that increments `Metrics::requests_in_flight` on creation and decrements
/// it unconditionally on `Drop` (#260).
pub struct MetricsInFlightGuard {
    metrics: Arc<Metrics>,
}

impl MetricsInFlightGuard {
    pub fn new(metrics: Arc<Metrics>) -> Self {
        metrics.requests_in_flight.fetch_add(1, Ordering::Relaxed);
        metrics.persist_shard();
        Self { metrics }
    }
}

impl Drop for MetricsInFlightGuard {
    fn drop(&mut self) {
        self.metrics
            .requests_in_flight
            .fetch_sub(1, Ordering::Relaxed);
        self.metrics.persist_shard();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendPool;
    use crate::kv_locality::KvLocalityIndex;
    use std::collections::{HashMap, HashSet};

    fn family_candidates(name: &str) -> Vec<String> {
        let mut out = vec![name.to_string()];
        for suffix in ["_bucket", "_count", "_sum", "_total", "_created", "_info"] {
            if let Some(stripped) = name.strip_suffix(suffix) {
                out.push(stripped.to_string());
            }
        }
        out
    }

    fn unescape_label_value(raw: &str) -> String {
        let mut out = String::with_capacity(raw.len());
        let mut chars = raw.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        out
    }

    fn parse_labels(raw: &str) -> Result<BTreeMap<String, String>, String> {
        let s = raw.trim();
        let mut out = BTreeMap::new();
        if s.is_empty() {
            return Ok(out);
        }
        if s.ends_with(',') {
            return Err(format!("Trailing comma in labels: {s:?}"));
        }
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let name_start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if i == name_start {
                return Err(format!("Missing label name near {:?}", &s[i..]));
            }
            let key = &s[name_start..i];
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] != b'=' {
                return Err(format!("Expected '=' after label {key:?}"));
            }
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= bytes.len() || bytes[i] != b'"' {
                return Err(format!("Expected opening quote for label {key:?}"));
            }
            i += 1;
            let val_start = i;
            let mut escaped = false;
            while i < bytes.len() {
                let b = bytes[i];
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    break;
                }
                i += 1;
            }
            if i >= bytes.len() || bytes[i] != b'"' {
                return Err(format!("Unterminated quote for label {key:?}"));
            }
            let val = unescape_label_value(&s[val_start..i]);
            i += 1;
            out.insert(key.to_string(), val);
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() {
                if bytes[i] != b',' {
                    return Err(format!("Expected ',' after label {key:?}"));
                }
                i += 1;
            }
        }
        Ok(out)
    }

    fn parse_sample_line(line: &str) -> Result<(String, BTreeMap<String, String>, f64), String> {
        let trimmed = line.trim();
        let (name_and_labels, val_str) = if let Some(brace_open) = trimmed.find('{') {
            // Find matching closing quote-aware brace
            let bytes = trimmed.as_bytes();
            let mut idx = brace_open + 1;
            let mut in_quotes = false;
            let mut escaped = false;
            let mut brace_close = None;
            while idx < bytes.len() {
                let b = bytes[idx];
                if in_quotes {
                    if escaped {
                        escaped = false;
                    } else if b == b'\\' {
                        escaped = true;
                    } else if b == b'"' {
                        in_quotes = false;
                    }
                } else if b == b'"' {
                    in_quotes = true;
                } else if b == b'}' {
                    brace_close = Some(idx);
                    break;
                }
                idx += 1;
            }
            let close = brace_close.ok_or_else(|| format!("Unclosed '{{' in {trimmed:?}"))?;
            let name = &trimmed[..brace_open];
            let labels = parse_labels(&trimmed[brace_open + 1..close])?;
            let rest = trimmed[close + 1..].trim();
            let val_tok = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| format!("Missing value in {trimmed:?}"))?;
            ((name, labels), val_tok)
        } else {
            let mut parts = trimmed.split_whitespace();
            let name = parts
                .next()
                .ok_or_else(|| format!("Missing metric name in {trimmed:?}"))?;
            let val_tok = parts
                .next()
                .ok_or_else(|| format!("Missing value in {trimmed:?}"))?;
            ((name, BTreeMap::new()), val_tok)
        };

        let (name, labels) = name_and_labels;
        if name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b':')
        {
            return Err(format!("Invalid metric name {name:?}"));
        }
        let val = match val_str {
            "NaN" => f64::NAN,
            "Inf" | "+Inf" => f64::INFINITY,
            "-Inf" => f64::NEG_INFINITY,
            other => {
                if other.eq_ignore_ascii_case("inf")
                    || other.eq_ignore_ascii_case("+inf")
                    || other.eq_ignore_ascii_case("-inf")
                    || other.eq_ignore_ascii_case("nan")
                {
                    return Err(format!(
                        "Non-canonical OpenMetrics float token {val_str:?} in {trimmed:?}"
                    ));
                }
                other
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid float value {val_str:?} in {trimmed:?}"))?
            }
        };
        Ok((name.to_string(), labels, val))
    }

    fn validate_openmetrics_strict(text: &str) -> Vec<String> {
        let mut errors = Vec::new();
        if text.starts_with('\u{feff}') {
            errors.push("UTF-8 BOM not allowed".to_string());
        }
        if text.contains("\r\n") {
            errors.push("CRLF not allowed".to_string());
        }
        if !text.ends_with("# EOF\n") {
            errors.push("Missing trailing '# EOF\\n'".to_string());
        }

        let valid_types: HashSet<&str> = [
            "counter",
            "gauge",
            "histogram",
            "summary",
            "info",
            "stateset",
            "gaugehistogram",
            "unknown",
        ]
        .into_iter()
        .collect();

        let mut helps: HashSet<String> = HashSet::new();
        let mut types: HashMap<String, String> = HashMap::new();
        let mut help_lines: HashMap<String, Vec<usize>> = HashMap::new();
        let mut type_lines: HashMap<String, Vec<usize>> = HashMap::new();
        let mut samples: Vec<(usize, String, BTreeMap<String, String>)> = Vec::new();

        let lines: Vec<&str> = text.split('\n').collect();
        for (zero_idx, &line) in lines.iter().enumerate() {
            let idx = zero_idx + 1;
            if line.is_empty() {
                continue;
            }
            if line == "# EOF" {
                if lines[idx..].iter().any(|l| !l.trim().is_empty()) {
                    errors.push(format!("Line {idx}: non-empty content after # EOF"));
                }
                break;
            }
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let mut parts = rest.splitn(2, ' ');
                let fam = parts.next().unwrap_or("");
                let doc = parts.next().unwrap_or("");
                if fam.is_empty() || doc.is_empty() {
                    errors.push(format!("Line {idx}: malformed # HELP line: {line:?}"));
                } else {
                    helps.insert(fam.to_string());
                    help_lines.entry(fam.to_string()).or_default().push(idx);
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let parts: Vec<&str> = rest.split(' ').collect();
                if parts.len() != 2 {
                    errors.push(format!("Line {idx}: malformed # TYPE line: {line:?}"));
                    continue;
                }
                let (fam, mtype) = (parts[0], parts[1]);
                if !valid_types.contains(mtype) {
                    errors.push(format!("Line {idx}: invalid type {mtype:?}"));
                }
                if mtype == "counter" && fam.ends_with("_total") {
                    errors.push(format!(
                        "Line {idx}: counter family {fam:?} must omit '_total' on # TYPE"
                    ));
                }
                types.insert(fam.to_string(), mtype.to_string());
                type_lines.entry(fam.to_string()).or_default().push(idx);
                continue;
            }
            if line.starts_with('#') {
                errors.push(format!("Line {idx}: unexpected comment {line:?}"));
                continue;
            }
            match parse_sample_line(line) {
                Ok((name, labels, _)) => samples.push((idx, name, labels)),
                Err(e) => errors.push(format!("Line {idx}: {e}")),
            }
        }

        let mut first_sample_line: HashMap<String, usize> = HashMap::new();
        let mut hist_buckets: HashMap<(String, BTreeMap<String, String>), HashSet<String>> =
            HashMap::new();
        let mut seen_series: HashSet<(String, BTreeMap<String, String>)> = HashSet::new();

        for (idx, name, labels) in samples {
            if !seen_series.insert((name.clone(), labels.clone())) {
                errors.push(format!(
                    "Line {idx}: duplicate OpenMetrics series {name:?} labels={labels:?}"
                ));
            }
            let matched = family_candidates(&name)
                .into_iter()
                .find(|c| types.contains_key(c));
            let Some(fam) = matched else {
                errors.push(format!("Line {idx}: sample {name:?} missing # TYPE"));
                continue;
            };
            first_sample_line.entry(fam.clone()).or_insert(idx);
            if !helps.contains(&fam) {
                errors.push(format!("Line {idx}: family {fam:?} missing # HELP"));
            }
            let mtype = types.get(&fam).map(String::as_str).unwrap_or("");
            if mtype == "counter"
                && name != format!("{fam}_total")
                && name != format!("{fam}_created")
            {
                errors.push(format!(
                    "Line {idx}: counter sample {name:?} must end with '_total'"
                ));
            }
            if mtype == "histogram" && name == format!("{fam}_bucket") {
                let Some(le) = labels.get("le") else {
                    errors.push(format!("Line {idx}: bucket {name:?} missing 'le'"));
                    continue;
                };
                let mut key_labels = labels.clone();
                key_labels.remove("le");
                hist_buckets
                    .entry((fam.clone(), key_labels))
                    .or_default()
                    .insert(le.clone());
            }
        }

        for (fam, first_line) in first_sample_line {
            if let Some(lines) = type_lines.get(&fam) {
                for &tl in lines {
                    if tl > first_line {
                        errors.push(format!(
                            "Line {tl}: # TYPE for {fam:?} after first sample at {first_line}"
                        ));
                    }
                }
            }
            if let Some(lines) = help_lines.get(&fam) {
                for &hl in lines {
                    if hl > first_line {
                        errors.push(format!(
                            "Line {hl}: # HELP for {fam:?} after first sample at {first_line}"
                        ));
                    }
                }
            }
        }

        for ((fam, _), les) in hist_buckets {
            if !les.contains("+Inf") {
                errors.push(format!("Histogram {fam:?} missing le=\"+Inf\""));
            }
        }

        errors
    }

    #[test]
    fn default_metrics_passes_strict_openmetrics_and_hides_optional_headers() {
        let m = Metrics::with_options("default", "0", None);
        let text = m.render_prometheus("");
        let errs = validate_openmetrics_strict(&text);
        assert!(errs.is_empty(), "OpenMetrics violations: {errs:?}\n{text}");

        // Legacy dashboard.js integer buckets must remain exact
        for b in ["10", "25", "50", "100", "250", "500", "1000", "+Inf"] {
            assert!(
                text.contains(&format!("spark_plug_ttft_ms_bucket{{le=\"{b}\"}} 0")),
                "Missing legacy bucket {b}"
            );
        }
        assert!(text.contains("# TYPE spark_plug_queue_wait_ms summary"));
        assert!(text.contains("# TYPE spark_plug_latency_ms summary"));

        // Optional spec_decode & lora headers must NOT be emitted when inactive
        assert!(!text.contains("vllm:spec_decode_"));
        assert!(!text.contains("vllm:lora_requests_info"));
    }

    #[tokio::test]
    async fn escaping_histograms_optional_metrics_and_backend_kv_validate_strictly() {
        let special_model = "inkling\"special\\model\nline2";
        let m = Metrics::with_options(special_model, "0", None);
        m.record_queue_wait(250);
        m.record_ttft_precise(1150.0, 2000);
        m.record_latency(1400);
        m.record_tokens(42, 16);
        m.record_itl_seconds(0.02);
        m.record_tpot_seconds(0.03);
        m.record_engine_timing(&EngineTimingSummary {
            prefill_ms: 120.0,
            decode_ms: 280.0,
            inference_ms: 400.0,
            spec_draft_tokens: 10,
            spec_accepted_tokens: 7,
            spec_accepted_per_pos: vec![5, 2],
            iteration_tokens: 8,
        });
        m.record_request_success("stop");
        m.record_request_success("length");
        m.set_lora_requests_info(&["adapter_a".to_string()], &[], 4);

        let pool = BackendPool::new(
            vec!["http://127.0.0.1:8000/\"bad\\url".to_string()],
            3,
            10,
        );
        let kv = KvLocalityIndex::new(256);
        let mut backend_lines = pool.prometheus_lines().await;
        backend_lines.push_str(&kv.prometheus_lines());

        let text = m.render_prometheus(&backend_lines);
        let errs = validate_openmetrics_strict(&text);
        assert!(errs.is_empty(), "OpenMetrics violations: {errs:?}\n{text}");

        // Verify 1.15s TTFT bucket placement: <=1.0 is 0, 2.5 is 1, +Inf is 1
        let mut found_le_1 = None;
        let mut found_le_2_5 = None;
        let mut found_le_inf = None;
        for line in text.lines() {
            if line.starts_with("vllm:time_to_first_token_seconds_bucket{") {
                let (_, labels, val) = parse_sample_line(line).unwrap();
                assert_eq!(labels.get("model_name").map(String::as_str), Some(special_model));
                match labels.get("le").map(String::as_str) {
                    Some("1") | Some("1.0") => found_le_1 = Some(val),
                    Some("2.5") => found_le_2_5 = Some(val),
                    Some("+Inf") => found_le_inf = Some(val),
                    _ => {}
                }
            }
        }
        assert_eq!(found_le_1, Some(0.0));
        assert_eq!(found_le_2_5, Some(1.0));
        assert_eq!(found_le_inf, Some(1.0));

        // Optional metrics now present & parseable
        assert!(text.contains("vllm:spec_decode_draft_acceptance_rate{"));
        assert!(text.contains("vllm:spec_decode_num_accepted_tokens_per_pos_total{"));
        assert!(text.contains("vllm:lora_requests_info{"));
    }

    #[test]
    fn sync_engine_metrics_is_idempotent_and_clamps_kv_usage() {
        let m = Metrics::with_options("inkling", "0", None);
        let lm = EngineLoadMetrics {
            active_requests: 2,
            queued_requests: 1,
            max_concurrent_slots: 8,
            kv_blocks_used: 3,
            kv_blocks_total: 4,
            kv_cache_usage_ratio: 1.5, // out-of-range -> clamped to 1.0
            apc_cache_queries: 100,
            apc_cache_hits: 75,
            apc_cache_misses: 25,
            apc_evictions: 2,
            apc_slots_active: 1,
            preemptions_total: 3,
            spec_draft_tokens_total: 20,
            spec_accepted_tokens_total: 15,
            spec_accepted_per_pos: vec![10, 5],
            iteration_tokens_last: 12,
        };
        m.sync_engine_metrics(&lm);
        m.sync_engine_metrics(&lm); // second sync must not double-count cumulative counters

        let text = m.render_prometheus("");
        for line in text.lines() {
            if line.starts_with("vllm:prefix_cache_queries_total{") {
                let (_, _, val) = parse_sample_line(line).unwrap();
                assert_eq!(val, 100.0);
            } else if line.starts_with("vllm:num_preemptions_total{") {
                let (_, _, val) = parse_sample_line(line).unwrap();
                assert_eq!(val, 3.0);
            } else if line.starts_with("vllm:kv_cache_usage_perc{") {
                let (_, _, val) = parse_sample_line(line).unwrap();
                assert_eq!(val, 1.0);
            }
        }
    }

    #[test]
    fn multiproc_dir_aggregates_across_shards() {
        let uniq = format!(
            "spark_plug_mp_test_{}_{}",
            std::process::id(),
            SHARD_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(uniq);
        let _ = std::fs::remove_dir_all(&dir);

        let m0 = Metrics::with_options("inkling", "0", Some(dir.clone()));
        let m1 = Metrics::with_options("inkling", "0", Some(dir.clone()));
        m0.requests_ok.fetch_add(2, Ordering::Relaxed);
        m1.requests_ok.fetch_add(3, Ordering::Relaxed);
        m0.record_ttft(200, 1000);
        m1.record_ttft(400, 1000);
        m0.record_request_success("stop");
        m1.record_request_success("stop");

        let rendered = m0.render_prometheus("");
        let errs = validate_openmetrics_strict(&rendered);
        assert!(errs.is_empty(), "OpenMetrics violations: {errs:?}");

        let mut ok_val = None;
        let mut ttft_cnt = None;
        let mut success_val = None;
        for line in rendered.lines() {
            if line.starts_with("spark_plug_requests_total{outcome=\"ok\"}") {
                ok_val = Some(parse_sample_line(line).unwrap().2);
            } else if line.starts_with("vllm:time_to_first_token_seconds_count{") {
                ttft_cnt = Some(parse_sample_line(line).unwrap().2);
            } else if line.starts_with("vllm:request_success_total{") {
                let (_, labels, val) = parse_sample_line(line).unwrap();
                if labels.get("finished_reason").map(String::as_str) == Some("stop") {
                    success_val = Some(val);
                }
            }
        }
        assert_eq!(ok_val, Some(5.0));
        assert_eq!(ttft_cnt, Some(2.0));
        assert_eq!(success_val, Some(2.0));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multiproc_dir_concurrent_writers_and_readers_never_corrupt_or_drop_own_shard() {
        let uniq = format!(
            "spark_plug_mp_race_test_{}_{}",
            std::process::id(),
            SHARD_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(uniq);
        let _ = std::fs::remove_dir_all(&dir);

        let m = Arc::new(Metrics::with_options("inkling", "0", Some(dir.clone())));
        let threads = 8usize;
        let iters = 80usize;
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let mc = m.clone();
            handles.push(std::thread::spawn(move || {
                for _ in 0..iters {
                    mc.record_queue_wait(1);
                    mc.record_ttft(5, 100);
                }
            }));
        }

        let mut reader_corrupt = 0usize;
        for _ in 0..200 {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name.starts_with("spark_plug_mp_") && name.ends_with(".json") {
                        let bytes = std::fs::read(&path).unwrap();
                        if serde_json::from_slice::<MetricShardSnapshot>(&bytes).is_err() {
                            reader_corrupt += 1;
                        }
                    }
                }
            }
        }

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(
            reader_corrupt, 0,
            "concurrent persist_shard produced corrupt JSON reads"
        );

        // Even if a corrupt foreign shard file exists alongside our shard, our active shard
        // must never be dropped and exact counts must be rendered.
        std::fs::write(dir.join("spark_plug_mp_999999_999999.json"), b"{corrupt").unwrap();
        let rendered = m.render_prometheus("");
        let errs = validate_openmetrics_strict(&rendered);
        assert!(errs.is_empty(), "OpenMetrics violations: {errs:?}");

        let expected = (threads * iters) as f64;
        let mut qw_cnt = None;
        let mut ttft_cnt = None;
        for line in rendered.lines() {
            if line.starts_with("vllm:request_queue_time_seconds_count{") {
                qw_cnt = Some(parse_sample_line(line).unwrap().2);
            } else if line.starts_with("vllm:time_to_first_token_seconds_count{") {
                ttft_cnt = Some(parse_sample_line(line).unwrap().2);
            }
        }
        assert_eq!(qw_cnt, Some(expected));
        assert_eq!(ttft_cnt, Some(expected));

        // Ensure no leftover .tmp files remain after clean persistence
        let leftover_tmp = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                e.path()
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.ends_with(".tmp"))
            })
            .count();
        assert_eq!(leftover_tmp, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_finite_timings_are_ignored_and_pass_strict_openmetrics() {
        let m = Metrics::with_options("inkling", "0", None);
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            m.record_ttft_precise(bad, 1000);
            m.record_itl_seconds(bad);
            m.record_tpot_seconds(bad);
            m.record_prefill_time_seconds(bad);
            m.record_decode_time_seconds(bad);
            m.record_inference_time_seconds(bad);
            m.record_engine_timing(&EngineTimingSummary {
                prefill_ms: bad,
                decode_ms: bad,
                inference_ms: bad,
                spec_draft_tokens: 0,
                spec_accepted_tokens: 0,
                spec_accepted_per_pos: vec![],
                iteration_tokens: 0,
            });
        }
        // Also record one valid decode sample alongside an Inf inference_ms
        m.record_engine_timing(&EngineTimingSummary {
            prefill_ms: 10.0,
            decode_ms: f64::INFINITY,
            inference_ms: f64::NAN,
            spec_draft_tokens: 0,
            spec_accepted_tokens: 0,
            spec_accepted_per_pos: vec![],
            iteration_tokens: 0,
        });

        let rendered = m.render_prometheus("");
        for line in rendered.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let val_tok = line.split_whitespace().last().unwrap_or("");
            assert!(
                !val_tok.eq_ignore_ascii_case("inf")
                    && !val_tok.eq_ignore_ascii_case("+inf")
                    && !val_tok.eq_ignore_ascii_case("-inf")
                    && !val_tok.eq_ignore_ascii_case("nan"),
                "found non-finite sample value in line: {line:?}"
            );
        }
        let errs = validate_openmetrics_strict(&rendered);
        assert!(errs.is_empty(), "OpenMetrics violations: {errs:?}\n{rendered}");
    }

    #[test]
    fn cr_colliding_shards_merge_into_single_openmetrics_series() {
        let uniq = format!(
            "spark_plug_mp_cr_test_{}_{}",
            std::process::id(),
            SHARD_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(uniq);
        let _ = std::fs::remove_dir_all(&dir);

        let m0 = Metrics::with_options("foo\rbar", "0", Some(dir.clone()));
        let m1 = Metrics::with_options("foobar", "0\r", Some(dir.clone()));
        m0.record_request_success("stop\r");
        m1.record_request_success("stop");
        m0.record_ttft(50, 1000);
        m1.record_ttft(100, 1000);
        m0.set_lora_requests_info(&["adp\r1".to_string()], &[], 2);
        m1.set_lora_requests_info(&["adp1".to_string()], &[], 2);

        let rendered = m0.render_prometheus("");
        let errs = validate_openmetrics_strict(&rendered);
        assert!(errs.is_empty(), "OpenMetrics violations: {errs:?}\n{rendered}");

        let stop_lines: Vec<&str> = rendered
            .lines()
            .filter(|l| {
                l.starts_with("vllm:request_success_total{") && l.contains("finished_reason=\"stop\"")
            })
            .collect();
        assert_eq!(stop_lines.len(), 1, "expected 1 merged stop series: {stop_lines:?}");
        assert_eq!(parse_sample_line(stop_lines[0]).unwrap().2, 2.0);

        let ttft_lines: Vec<&str> = rendered
            .lines()
            .filter(|l| l.starts_with("vllm:time_to_first_token_seconds_count{"))
            .collect();
        assert_eq!(ttft_lines.len(), 1, "expected 1 merged ttft_count series: {ttft_lines:?}");
        assert_eq!(parse_sample_line(ttft_lines[0]).unwrap().2, 2.0);

        let lora_lines: Vec<&str> = rendered
            .lines()
            .filter(|l| l.starts_with("vllm:lora_requests_info{"))
            .collect();
        assert_eq!(lora_lines.len(), 1, "expected 1 merged lora series: {lora_lines:?}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
