use serde::Serialize;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize)]
pub struct BackendStatus {
    pub url: String,
    pub healthy: bool,
    pub circuit_open: bool,
    pub in_flight: usize,
    pub consecutive_failures: u32,
    pub total_requests: u64,
    pub total_errors: u64,
    pub draining: bool,
    pub dp_rank: usize,
}

pub struct Backend {
    pub url: String,
    pub healthy: AtomicBool,
    pub draining: AtomicBool,
    pub dp_rank: AtomicUsize,
    pub in_flight: AtomicUsize,
    pub consecutive_failures: AtomicU32,
    pub total_requests: AtomicU64,
    pub total_errors: AtomicU64,
    circuit_open_until: RwLock<Option<Instant>>,
    cb_threshold: u32,
    cb_cooldown: Duration,
}

impl Backend {
    pub fn new(url: String, cb_threshold: u32, cb_cooldown: Duration) -> Self {
        Self {
            url: url.trim_end_matches('/').to_string(),
            healthy: AtomicBool::new(true),
            draining: AtomicBool::new(false),
            dp_rank: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            consecutive_failures: AtomicU32::new(0),
            total_requests: AtomicU64::new(0),
            total_errors: AtomicU64::new(0),
            circuit_open_until: RwLock::new(None),
            cb_threshold,
            cb_cooldown,
        }
    }

    pub fn set_draining(&self, draining: bool) {
        self.draining.store(draining, Ordering::Release);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub fn dp_rank(&self) -> usize {
        self.dp_rank.load(Ordering::Acquire)
    }

    pub fn set_dp_rank(&self, dp_rank: usize) {
        self.dp_rank.store(dp_rank, Ordering::Release);
    }

    pub async fn is_available(&self) -> bool {
        if self.draining.load(Ordering::Acquire) {
            return false;
        }
        if !self.healthy.load(Ordering::Relaxed) {
            return false;
        }
        let guard = self.circuit_open_until.read().await;
        match *guard {
            Some(until) => Instant::now() >= until,
            None => true,
        }
    }

    pub async fn is_circuit_open(&self) -> bool {
        let guard = self.circuit_open_until.read().await;
        match *guard {
            Some(until) => Instant::now() < until,
            None => false,
        }
    }

    pub async fn record_success(&self) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
        self.healthy.store(true, Ordering::Relaxed);
        let mut guard = self.circuit_open_until.write().await;
        *guard = None;
    }

    pub async fn record_failure(&self) {
        self.total_errors.fetch_add(1, Ordering::Relaxed);
        let fails = self.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
        if fails >= self.cb_threshold {
            let mut guard = self.circuit_open_until.write().await;
            *guard = Some(Instant::now() + self.cb_cooldown);
            warn!(backend = %self.url, consecutive_failures = fails, "Circuit breaker OPEN");
        }
    }

    pub fn track_in_flight(self: &Arc<Self>) -> BackendInFlightGuard {
        BackendInFlightGuard::new(self.clone())
    }

    pub async fn status(&self) -> BackendStatus {
        BackendStatus {
            url: self.url.clone(),
            healthy: self.healthy.load(Ordering::Relaxed),
            circuit_open: self.is_circuit_open().await,
            in_flight: self.in_flight.load(Ordering::Relaxed),
            consecutive_failures: self.consecutive_failures.load(Ordering::Relaxed),
            total_requests: self.total_requests.load(Ordering::Relaxed),
            total_errors: self.total_errors.load(Ordering::Relaxed),
            draining: self.is_draining(),
            dp_rank: self.dp_rank(),
        }
    }
}

/// RAII guard that increments `Backend::in_flight` on creation and decrements it
/// unconditionally on `Drop` (#260).
pub struct BackendInFlightGuard {
    backend: Arc<Backend>,
}

impl BackendInFlightGuard {
    pub fn new(backend: Arc<Backend>) -> Self {
        backend.in_flight.fetch_add(1, Ordering::Relaxed);
        Self { backend }
    }
}

impl Drop for BackendInFlightGuard {
    fn drop(&mut self) {
        self.backend.in_flight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DpRebalanceResult {
    pub new_dp_size: usize,
    pub total_workers: usize,
    pub active_workers: usize,
    pub draining_workers: usize,
    pub added: usize,
    pub removed: usize,
    pub membership_version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ElasticDpScaleReport {
    pub old_dp_size: usize,
    pub new_dp_size: usize,
    pub active_workers: usize,
    pub draining_workers: usize,
    pub membership_version: u64,
}

pub struct BackendPool {
    backends: RwLock<Vec<Arc<Backend>>>,
    cb_threshold: u32,
    cb_cooldown: Duration,
    elastic_dp_size: AtomicUsize,
    membership_version: AtomicU64,
}

impl BackendPool {
    pub fn new(urls: Vec<String>, cb_threshold: u32, cb_cooldown_secs: u64) -> Self {
        let cb_cooldown = Duration::from_secs(cb_cooldown_secs);
        let backends: Vec<Arc<Backend>> = urls
            .into_iter()
            .filter(|u| !u.trim().is_empty())
            .enumerate()
            .map(|(dp_rank, u)| {
                let b = Backend::new(u, cb_threshold, cb_cooldown);
                b.set_dp_rank(dp_rank);
                Arc::new(b)
            })
            .collect();
        let initial_dp = backends.len().max(1);
        Self {
            backends: RwLock::new(backends),
            cb_threshold,
            cb_cooldown,
            elastic_dp_size: AtomicUsize::new(initial_dp),
            membership_version: AtomicU64::new(1),
        }
    }

    /// Snapshot current backend list without holding the `RwLock` across `.await` points.
    pub async fn snapshot(&self) -> Vec<Arc<Backend>> {
        self.backends.read().await.clone()
    }

    pub async fn len(&self) -> usize {
        self.backends.read().await.len()
    }

    pub async fn is_empty(&self) -> bool {
        self.backends.read().await.is_empty()
    }

    pub fn elastic_dp_size(&self) -> usize {
        self.elastic_dp_size.load(Ordering::Acquire)
    }

    pub fn membership_version(&self) -> u64 {
        self.membership_version.load(Ordering::Acquire)
    }

    /// Add a worker URL atomically or reactivate an existing draining worker (#218).
    pub async fn add_worker(&self, url: String) -> Result<Arc<Backend>, String> {
        let normalized = url.trim().trim_end_matches('/').to_string();
        if normalized.is_empty() {
            return Err("worker url must not be empty".into());
        }
        let mut guard = self.backends.write().await;
        if let Some(existing) = guard.iter().find(|b| b.url == normalized) {
            if existing.is_draining() {
                existing.set_draining(false);
                existing.healthy.store(true, Ordering::Release);
                let active = guard.iter().filter(|b| !b.is_draining()).count().max(1);
                self.elastic_dp_size.store(active, Ordering::Release);
                self.membership_version.fetch_add(1, Ordering::AcqRel);
                return Ok(Arc::clone(existing));
            }
            return Err(format!("worker '{}' already registered", normalized));
        }
        let dp_rank = guard.len();
        let backend = Arc::new(Backend::new(normalized, self.cb_threshold, self.cb_cooldown));
        backend.set_dp_rank(dp_rank);
        guard.push(Arc::clone(&backend));
        self.elastic_dp_size
            .store(guard.iter().filter(|b| !b.is_draining()).count().max(1), Ordering::Release);
        self.membership_version.fetch_add(1, Ordering::AcqRel);
        Ok(backend)
    }

    /// Mark a worker draining so `pick_with_affinity` stops routing new requests to it (#218).
    pub async fn drain_worker(&self, url: &str) -> Result<bool, String> {
        let normalized = url.trim().trim_end_matches('/');
        if normalized.is_empty() {
            return Err("worker url must not be empty".into());
        }
        let guard = self.backends.write().await;
        if let Some(b) = guard.iter().find(|b| b.url == normalized) {
            b.set_draining(true);
            let active = guard.iter().filter(|b| !b.is_draining()).count().max(1);
            self.elastic_dp_size.store(active, Ordering::Release);
            self.membership_version.fetch_add(1, Ordering::AcqRel);
            return Ok(true);
        }
        Ok(false)
    }

    /// Atomically remove a worker; if `!force` and `in_flight > 0`, marks draining and returns `Err` (#218).
    pub async fn remove_worker(
        &self,
        url: &str,
        force: bool,
    ) -> Result<Option<Arc<Backend>>, String> {
        let normalized = url.trim().trim_end_matches('/');
        if normalized.is_empty() {
            return Err("worker url must not be empty".into());
        }
        let mut guard = self.backends.write().await;
        let Some(pos) = guard.iter().position(|b| b.url == normalized) else {
            return Ok(None);
        };
        let in_flight = guard[pos].in_flight.load(Ordering::Acquire);
        if !force && in_flight > 0 {
            guard[pos].set_draining(true);
            let active = guard.iter().filter(|b| !b.is_draining()).count().max(1);
            self.elastic_dp_size.store(active, Ordering::Release);
            self.membership_version.fetch_add(1, Ordering::AcqRel);
            return Err(format!(
                "worker '{}' has {} in-flight request(s); marked draining",
                normalized, in_flight
            ));
        }
        let removed = guard.remove(pos);
        for (idx, b) in guard.iter().enumerate() {
            b.set_dp_rank(idx);
        }
        let active = guard.iter().filter(|b| !b.is_draining()).count().max(1);
        self.elastic_dp_size.store(active, Ordering::Release);
        self.membership_version.fetch_add(1, Ordering::AcqRel);
        Ok(Some(removed))
    }

    /// Atomically rebalance worker membership and DP ranks to match `worker_urls` and `new_dp_size` (#211, #218).
    /// Duplicate normalized URLs are deduplicated preserving first-seen order, and `elastic_dp_size`
    /// is kept synchronized with the active (non-draining) worker count (`active_workers.max(1)`).
    pub async fn rebalance_dp(
        &self,
        worker_urls: Vec<String>,
        new_dp_size: usize,
    ) -> Result<DpRebalanceResult, String> {
        if new_dp_size == 0 {
            return Err("new_dp_size must be >= 1".into());
        }
        let mut seen = std::collections::HashSet::new();
        let mut normalized = Vec::with_capacity(worker_urls.len());
        for raw in worker_urls {
            let u = raw.trim().trim_end_matches('/').to_string();
            if !u.is_empty() && seen.insert(u.clone()) {
                normalized.push(u);
            }
        }
        let mut guard = self.backends.write().await;
        let existing: Vec<Arc<Backend>> = std::mem::take(&mut *guard);
        let mut by_url: std::collections::HashMap<String, Arc<Backend>> = existing
            .into_iter()
            .map(|b| (b.url.clone(), b))
            .collect();

        let mut next = Vec::with_capacity(normalized.len());
        let mut added = 0usize;
        for (idx, url) in normalized.into_iter().enumerate() {
            if let Some(b) = by_url.remove(&url) {
                b.set_draining(idx >= new_dp_size);
                b.set_dp_rank(idx);
                next.push(b);
            } else {
                let b = Arc::new(Backend::new(url, self.cb_threshold, self.cb_cooldown));
                b.set_draining(idx >= new_dp_size);
                b.set_dp_rank(idx);
                next.push(b);
                added += 1;
            }
        }

        let mut removed = 0usize;
        for (_url, old) in by_url {
            if old.in_flight.load(Ordering::Acquire) > 0 {
                old.set_draining(true);
                old.set_dp_rank(next.len());
                next.push(old);
            } else {
                removed += 1;
            }
        }

        let active_workers = next.iter().filter(|b| !b.is_draining()).count();
        let draining_workers = next.len().saturating_sub(active_workers);
        let total_workers = next.len();
        let effective_dp_size = active_workers.max(1);
        *guard = next;
        self.elastic_dp_size.store(effective_dp_size, Ordering::Release);
        let membership_version = self.membership_version.fetch_add(1, Ordering::AcqRel) + 1;
        Ok(DpRebalanceResult {
            new_dp_size: effective_dp_size,
            total_workers,
            active_workers,
            draining_workers,
            added,
            removed,
            membership_version,
        })
    }

    /// Scale active elastic DP membership across existing workers (`< new_dp_size` active,
    /// `>= new_dp_size` draining) (#218).
    pub async fn scale_elastic_dp(&self, new_dp_size: usize) -> Result<ElasticDpScaleReport, String> {
        if new_dp_size == 0 {
            return Err("new_data_parallel_size must be >= 1".into());
        }
        let guard = self.backends.write().await;
        let mut active_workers = 0usize;
        let mut draining_workers = 0usize;
        for (idx, b) in guard.iter().enumerate() {
            b.set_dp_rank(idx);
            if idx < new_dp_size {
                b.set_draining(false);
                active_workers += 1;
            } else {
                b.set_draining(true);
                draining_workers += 1;
            }
        }
        let effective_dp = if guard.is_empty() {
            new_dp_size
        } else {
            active_workers.max(1)
        };
        let old_dp_size = self.elastic_dp_size.swap(effective_dp, Ordering::AcqRel);
        let membership_version = self.membership_version.fetch_add(1, Ordering::AcqRel) + 1;
        Ok(ElasticDpScaleReport {
            old_dp_size,
            new_dp_size: effective_dp,
            active_workers,
            draining_workers,
            membership_version,
        })
    }

    /// Default prefix-affinity load skew limit, configurable via
    /// `SPARK_PLUG_PREFIX_AFFINITY_MAX_SKEW` (default: 2).
    pub fn prefix_affinity_max_skew() -> usize {
        std::env::var("SPARK_PLUG_PREFIX_AFFINITY_MAX_SKEW")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
    }

    /// Least-loaded available backend, with optional preferred backend (from KV locality directory)
    /// or prefix-affinity stickiness so multi-turn conversations reuse warm L1 HBM / L2 RAM / L3 NVMe
    /// KV prefix blocks whenever load skew <= max_skew.
    pub async fn pick_with_affinity(
        &self,
        exclude: &[String],
        preferred_url: Option<&str>,
        prefix_hash: Option<u64>,
        max_skew: usize,
    ) -> Option<Arc<Backend>> {
        let backends = self.snapshot().await;
        let mut avail: Vec<(usize, Arc<Backend>)> = Vec::with_capacity(backends.len());
        for b in backends {
            if exclude.iter().any(|e| e == &b.url) {
                continue;
            }
            if !b.is_available().await {
                continue;
            }
            avail.push((b.in_flight.load(Ordering::Relaxed), b));
        }
        if avail.is_empty() {
            return None;
        }
        let min_load = avail.iter().map(|(l, _)| *l).min().unwrap_or(0);
        if let Some(pref) = preferred_url {
            if let Some((pref_load, pref_b)) = avail.iter().find(|(_, b)| b.url == pref) {
                if *pref_load <= min_load.saturating_add(max_skew) {
                    return Some(pref_b.clone());
                }
            }
        }
        if let Some(h) = prefix_hash {
            let idx = (h as usize) % avail.len();
            let (aff_load, ref aff_backend) = avail[idx];
            if aff_load <= min_load.saturating_add(max_skew) {
                return Some(aff_backend.clone());
            }
        }
        avail
            .into_iter()
            .min_by_key(|(l, _)| *l)
            .map(|(_, b)| b)
    }

    pub async fn statuses(&self) -> Vec<BackendStatus> {
        let backends = self.snapshot().await;
        let mut out = Vec::with_capacity(backends.len());
        for b in backends {
            out.push(b.status().await);
        }
        out
    }

    pub async fn any_healthy(&self) -> bool {
        let backends = self.snapshot().await;
        for b in backends {
            if b.is_available().await {
                return true;
            }
        }
        false
    }

    pub async fn healthy_backends(&self) -> Vec<Arc<Backend>> {
        let backends = self.snapshot().await;
        let mut out = Vec::with_capacity(backends.len());
        for b in backends {
            if b.is_available().await {
                out.push(b);
            }
        }
        out
    }

    pub async fn healthy_urls(&self) -> Vec<String> {
        let backends = self.snapshot().await;
        let mut out = Vec::with_capacity(backends.len());
        for b in backends {
            if b.is_available().await {
                out.push(b.url.clone());
            }
        }
        out
    }

    pub async fn prometheus_lines(&self) -> String {
        let backends = self.snapshot().await;
        if backends.is_empty() {
            return String::new();
        }
        let mut grouped: std::collections::BTreeMap<String, (u8, u8, usize)> =
            std::collections::BTreeMap::new();
        for b in &backends {
            let escaped = escape_openmetrics_label(&b.url);
            let h = u8::from(b.healthy.load(Ordering::Relaxed));
            let cb = u8::from(b.is_circuit_open().await);
            let inf = b.in_flight.load(Ordering::Relaxed);
            grouped
                .entry(escaped)
                .and_modify(|(cur_h, cur_cb, cur_inf)| {
                    *cur_h = (*cur_h).max(h);
                    *cur_cb = (*cur_cb).max(cb);
                    *cur_inf += inf;
                })
                .or_insert((h, cb, inf));
        }

        let mut buf = String::new();
        buf.push_str(
            "# HELP spark_plug_backend_healthy Backend health probe status (1 = healthy, 0 = unhealthy)\n\
             # TYPE spark_plug_backend_healthy gauge\n",
        );
        for (url, (h, _, _)) in &grouped {
            buf.push_str(&format!("spark_plug_backend_healthy{{backend=\"{url}\"}} {h}\n"));
        }

        buf.push_str(
            "# HELP spark_plug_backend_circuit_open Backend circuit breaker state (1 = open, 0 = closed)\n\
             # TYPE spark_plug_backend_circuit_open gauge\n",
        );
        for (url, (_, cb, _)) in &grouped {
            buf.push_str(&format!(
                "spark_plug_backend_circuit_open{{backend=\"{url}\"}} {cb}\n"
            ));
        }

        buf.push_str(
            "# HELP spark_plug_backend_in_flight Current in-flight requests per backend\n\
             # TYPE spark_plug_backend_in_flight gauge\n",
        );
        for (url, (_, _, inf)) in &grouped {
            buf.push_str(&format!(
                "spark_plug_backend_in_flight{{backend=\"{url}\"}} {inf}\n"
            ));
        }
        buf
    }

    pub fn spawn_health_monitor(self: Arc<Self>, client: reqwest::Client, interval_secs: u64) {
        let _ = self.spawn_health_monitor_with_cancel(
            client,
            interval_secs,
            tokio_util::sync::CancellationToken::new(),
        );
    }

    pub fn spawn_health_monitor_with_cancel(
        self: Arc<Self>,
        client: reqwest::Client,
        interval_secs: u64,
        cancel: tokio_util::sync::CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(interval_secs.max(2)));
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = ticker.tick() => {}
                }
                let backends = self.snapshot().await;
                for b in &backends {
                    if cancel.is_cancelled() {
                        return;
                    }
                    let health_url = format!("{}/health", b.url);
                    let probe = client
                        .get(&health_url)
                        .timeout(Duration::from_secs(3))
                        .send();
                    let ok = tokio::select! {
                        _ = cancel.cancelled() => return,
                        res = probe => match res {
                            Ok(resp) => resp.status().is_success(),
                            Err(_) => false,
                        }
                    };
                    let prev = b.healthy.swap(ok, Ordering::Relaxed);
                    if ok && (!prev || b.is_circuit_open().await) {
                        b.record_success().await;
                        info!(backend = %b.url, "Backend recovered -> HEALTHY");
                    } else if prev && !ok {
                        warn!(backend = %b.url, "Backend health probe failed -> UNHEALTHY");
                    }
                }
            }
        })
    }
}

pub(crate) fn escape_openmetrics_label(val: &str) -> String {
    let mut out = String::with_capacity(val.len());
    for ch in val.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn prometheus_lines_groups_families_and_escapes_labels() {
        let empty = BackendPool::new(vec![], 3, 10);
        assert!(empty.prometheus_lines().await.is_empty());

        let pool = BackendPool::new(
            vec![
                "http://127.0.0.1:8000/\"bad\\url\nline2\r".to_string(),
                "http://127.0.0.1:8001".to_string(),
            ],
            3,
            10,
        );
        let out = pool.prometheus_lines().await;
        assert!(!out.contains('\r'));

        let h_hdr = out.find("# TYPE spark_plug_backend_healthy gauge").unwrap();
        let cb_hdr = out
            .find("# TYPE spark_plug_backend_circuit_open gauge")
            .unwrap();
        let inf_hdr = out.find("# TYPE spark_plug_backend_in_flight gauge").unwrap();
        assert!(h_hdr < cb_hdr && cb_hdr < inf_hdr);

        // Both healthy samples appear before circuit_open header
        let second_h = out
            .find("spark_plug_backend_healthy{backend=\"http://127.0.0.1:8001\"} 1")
            .unwrap();
        assert!(h_hdr < second_h && second_h < cb_hdr);

        // Escaped label value
        assert!(out.contains(
            "spark_plug_backend_healthy{backend=\"http://127.0.0.1:8000/\\\"bad\\\\url\\nline2\"} 1"
        ));
    }

    #[tokio::test]
    async fn prometheus_lines_deduplicates_cr_colliding_backend_labels() {
        let pool = BackendPool::new(
            vec![
                "http://127.0.0.1:8000/foo\rbar".to_string(),
                "http://127.0.0.1:8000/foobar".to_string(),
            ],
            3,
            10,
        );
        let backends = pool.snapshot().await;
        backends[0].in_flight.store(2, Ordering::Relaxed);
        backends[1].in_flight.store(3, Ordering::Relaxed);
        let out = pool.prometheus_lines().await;
        assert_eq!(
            out.matches("spark_plug_backend_healthy{backend=\"http://127.0.0.1:8000/foobar\"}")
                .count(),
            1
        );
        assert_eq!(
            out.matches("spark_plug_backend_circuit_open{backend=\"http://127.0.0.1:8000/foobar\"}")
                .count(),
            1
        );
        assert!(out.contains("spark_plug_backend_in_flight{backend=\"http://127.0.0.1:8000/foobar\"} 5"));
    }

    #[tokio::test]
    async fn spawn_health_monitor_with_cancel_shuts_down_promptly() {
        let pool = Arc::new(BackendPool::new(
            vec!["http://127.0.0.1:59999".to_string()],
            3,
            10,
        ));
        let cancel = tokio_util::sync::CancellationToken::new();
        let handle = pool.spawn_health_monitor_with_cancel(
            reqwest::Client::new(),
            60,
            cancel.clone(),
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("health monitor must exit on cancel")
            .expect("health monitor task should not panic");
    }

    #[tokio::test]
    async fn backend_pool_dynamic_add_drain_remove_rebalance_and_elastic_dp() {
        let pool = BackendPool::new(vec!["http://127.0.0.1:8000".to_string()], 3, 10);
        assert_eq!(pool.len().await, 1);
        assert_eq!(pool.elastic_dp_size(), 1);

        // Add worker
        let w1 = pool
            .add_worker("http://127.0.0.1:8001/".to_string())
            .await
            .unwrap();
        assert_eq!(w1.url, "http://127.0.0.1:8001");
        assert_eq!(w1.dp_rank(), 1);
        assert_eq!(pool.len().await, 2);
        assert!(pool.add_worker("http://127.0.0.1:8001".to_string()).await.is_err());

        // Drain worker while an in-flight request is active: pick_with_affinity skips it
        let guard = w1.track_in_flight();
        assert!(pool.drain_worker("http://127.0.0.1:8001").await.unwrap());
        assert!(w1.is_draining());
        assert!(!w1.is_available().await);
        let picked = pool
            .pick_with_affinity(&[], Some("http://127.0.0.1:8001"), None, 4)
            .await
            .unwrap();
        assert_eq!(picked.url, "http://127.0.0.1:8000");

        // Non-forced remove fails while in_flight > 0, succeeds once guard drops
        assert!(pool.remove_worker("http://127.0.0.1:8001", false).await.is_err());
        drop(guard);
        let removed = pool
            .remove_worker("http://127.0.0.1:8001", false)
            .await
            .unwrap();
        assert!(removed.is_some());
        assert_eq!(pool.len().await, 1);

        // Rebalance + elastic DP scaling
        let reb = pool
            .rebalance_dp(
                vec![
                    "http://127.0.0.1:8000".to_string(),
                    "http://127.0.0.1:8002".to_string(),
                    "http://127.0.0.1:8003".to_string(),
                ],
                3,
            )
            .await
            .unwrap();
        assert_eq!(reb.active_workers, 3);
        assert_eq!(reb.draining_workers, 0);
        assert_eq!(reb.added, 2);

        let scaled = pool.scale_elastic_dp(2).await.unwrap();
        assert_eq!(scaled.old_dp_size, 3);
        assert_eq!(scaled.new_dp_size, 2);
        assert_eq!(scaled.active_workers, 2);
        assert_eq!(scaled.draining_workers, 1);
        assert_eq!(pool.elastic_dp_size(), 2);
        assert_eq!(pool.healthy_urls().await.len(), 2);
        assert!(pool.scale_elastic_dp(0).await.is_err());
    }

    #[tokio::test]
    async fn backend_pool_elastic_dp_size_sync_and_rebalance_dedup() {
        let pool = BackendPool::new(
            vec![
                "http://127.0.0.1:8000".to_string(),
                "http://127.0.0.1:8001".to_string(),
            ],
            3,
            10,
        );
        assert_eq!(pool.elastic_dp_size(), 2);

        // Drain 1 worker -> elastic_dp_size stays synced with active workers (1)
        assert!(pool.drain_worker("http://127.0.0.1:8001").await.unwrap());
        assert_eq!(pool.elastic_dp_size(), 1);
        assert_eq!(pool.healthy_urls().await.len(), 1);

        // Reactivate draining worker via add_worker -> elastic_dp_size returns to 2
        let reactivated = pool
            .add_worker("http://127.0.0.1:8001/".to_string())
            .await
            .unwrap();
        assert!(!reactivated.is_draining());
        assert_eq!(pool.elastic_dp_size(), 2);
        assert_eq!(pool.healthy_urls().await.len(), 2);

        // rebalance_dp deduplicates normalized URLs and keeps elastic_dp_size == active_workers
        let reb = pool
            .rebalance_dp(
                vec![
                    "http://127.0.0.1:8001".to_string(),
                    "http://127.0.0.1:8001/".to_string(),
                ],
                2,
            )
            .await
            .unwrap();
        assert_eq!(reb.total_workers, 1);
        assert_eq!(reb.active_workers, 1);
        assert_eq!(reb.draining_workers, 0);
        assert_eq!(pool.len().await, 1);
        assert_eq!(pool.elastic_dp_size(), 1);

        // scale_elastic_dp clamps effective_dp to active_workers when requested > total
        let reb2 = pool
            .rebalance_dp(
                vec![
                    "http://127.0.0.1:8001".to_string(),
                    "http://127.0.0.1:8002".to_string(),
                    "http://127.0.0.1:8003".to_string(),
                ],
                3,
            )
            .await
            .unwrap();
        assert_eq!(reb2.active_workers, 3);
        assert_eq!(pool.elastic_dp_size(), 3);

        let down = pool.scale_elastic_dp(1).await.unwrap();
        assert_eq!(down.active_workers, 1);
        assert_eq!(pool.elastic_dp_size(), 1);

        let up = pool.scale_elastic_dp(5).await.unwrap();
        assert_eq!(up.active_workers, 3);
        assert_eq!(up.new_dp_size, 3);
        assert_eq!(pool.elastic_dp_size(), 3);
    }

    #[tokio::test]
    async fn spawn_health_monitor_recovers_open_circuit_breaker() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_task = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 512];
                    let _ = sock.read(&mut buf).await;
                    let _ = sock
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                        .await;
                });
            }
        });

        let pool = Arc::new(BackendPool::new(vec![format!("http://{}", addr)], 2, 30));
        let b = pool.snapshot().await.pop().unwrap();
        b.record_failure().await;
        b.record_failure().await;
        assert!(b.is_circuit_open().await);
        assert!(!pool.any_healthy().await);

        let cancel = tokio_util::sync::CancellationToken::new();
        let handle = pool.clone().spawn_health_monitor_with_cancel(
            reqwest::Client::new(),
            2,
            cancel.clone(),
        );

        let mut recovered = false;
        for _ in 0..30 {
            if pool.any_healthy().await && !b.is_circuit_open().await {
                recovered = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        cancel.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(2), handle).await;
        srv_task.abort();
        assert!(recovered, "health monitor must clear open circuit breaker when /health returns 200");
    }
}
