use serde::Serialize;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{broadcast, RwLock};

const EVENT_RING_CAP: usize = 2048;
const EVENT_BROADCAST_CAP: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheTier {
    Hbm,
    Ram,
    Nvme,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(tag = "event_type", rename_all = "snake_case")]
pub enum KVCacheEvent {
    BlockStored {
        block_hashes: Vec<u64>,
        parent_block_hash: Option<u64>,
        token_ids: Vec<u32>,
        block_size: usize,
        lora_id: Option<String>,
        backend: Option<String>,
    },
    BlockRemoved {
        block_hashes: Vec<u64>,
        backend: Option<String>,
    },
    AllBlocksCleared {
        cleared_entries: usize,
        backend: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct KvCacheEventRecord {
    pub seq: u64,
    pub timestamp_ms: u64,
    #[serde(flatten)]
    pub event: KVCacheEvent,
}

#[derive(Debug, Clone)]
struct PrefixEntry {
    backend_url: String,
    est_tokens: usize,
    last_touch: Instant,
}

#[derive(Debug, Clone, Serialize)]
pub struct CacheLocalityStats {
    pub tracked_prefixes: usize,
    pub tracked_est_tokens: usize,
    pub hbm_hits: u64,
    pub ram_hits: u64,
    pub nvme_hits: u64,
    pub misses: u64,
    pub hbm_ttl_secs: u64,
    pub ram_ttl_secs: u64,
}

/// Prefix-block locality directory modeling a 3-tier KV hierarchy (L1 HBM -> L2 Pinned RAM -> L3 NVMe).
/// Routes returning multi-turn sessions to the backend holding the warmest tier for their prefix hash,
/// enabling high-bandwidth DMA/GDS KV restore instead of cold prefill recomputation.
pub struct KvLocalityIndex {
    entries: RwLock<FxHashMap<u64, PrefixEntry>>,
    max_entries: usize,
    hbm_ttl: Duration,
    ram_ttl: Duration,
    nvme_ttl: Duration,
    pub hbm_hits: AtomicU64,
    pub ram_hits: AtomicU64,
    pub nvme_hits: AtomicU64,
    pub misses: AtomicU64,
    event_seq: AtomicU64,
    event_ring: Mutex<VecDeque<KvCacheEventRecord>>,
    event_tx: broadcast::Sender<KvCacheEventRecord>,
}

impl KvLocalityIndex {
    pub fn new(max_entries: usize) -> Self {
        let (event_tx, _) = broadcast::channel(EVENT_BROADCAST_CAP);
        Self {
            entries: RwLock::new(FxHashMap::with_capacity_and_hasher(max_entries.min(4096), Default::default())),
            max_entries: max_entries.max(256),
            hbm_ttl: Duration::from_secs(120),
            ram_ttl: Duration::from_secs(1800),
            nvme_ttl: Duration::from_secs(86400),
            hbm_hits: AtomicU64::new(0),
            ram_hits: AtomicU64::new(0),
            nvme_hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            event_seq: AtomicU64::new(0),
            event_ring: Mutex::new(VecDeque::with_capacity(256)),
            event_tx,
        }
    }

    pub fn emit_event(&self, event: KVCacheEvent) -> KvCacheEventRecord {
        let mut ring = self.event_ring.lock().unwrap_or_else(|e| e.into_inner());
        let seq = self.event_seq.fetch_add(1, Ordering::AcqRel) + 1;
        let timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let rec = KvCacheEventRecord {
            seq,
            timestamp_ms,
            event,
        };
        if ring.len() >= EVENT_RING_CAP {
            ring.pop_front();
        }
        ring.push_back(rec.clone());
        let _ = self.event_tx.send(rec.clone());
        rec
    }

    pub fn subscribe_events(&self) -> broadcast::Receiver<KvCacheEventRecord> {
        self.event_tx.subscribe()
    }

    pub fn latest_event_seq(&self) -> u64 {
        self.event_seq.load(Ordering::Acquire)
    }

    pub fn recent_events(&self, since_seq: Option<u64>, limit: usize) -> Vec<KvCacheEventRecord> {
        let ring = self.event_ring.lock().unwrap_or_else(|e| e.into_inner());
        let cap = limit.max(1).min(EVENT_RING_CAP);
        match since_seq {
            Some(after) => ring
                .iter()
                .filter(|r| r.seq > after)
                .take(cap)
                .cloned()
                .collect(),
            None => {
                let start = ring.len().saturating_sub(cap);
                ring.iter().skip(start).cloned().collect()
            }
        }
    }

    pub async fn clear(&self) -> usize {
        let cleared = {
            let mut guard = self.entries.write().await;
            let len = guard.len();
            guard.clear();
            len
        };
        self.emit_event(KVCacheEvent::AllBlocksCleared {
            cleared_entries: cleared,
            backend: None,
        });
        cleared
    }

    pub async fn lookup(&self, prefix_hash: u64) -> Option<(String, CacheTier)> {
        let guard = self.entries.read().await;
        if let Some(e) = guard.get(&prefix_hash) {
            let age = e.last_touch.elapsed();
            let tier = if age <= self.hbm_ttl {
                self.hbm_hits.fetch_add(1, Ordering::Relaxed);
                CacheTier::Hbm
            } else if age <= self.ram_ttl {
                self.ram_hits.fetch_add(1, Ordering::Relaxed);
                CacheTier::Ram
            } else if age <= self.nvme_ttl {
                self.nvme_hits.fetch_add(1, Ordering::Relaxed);
                CacheTier::Nvme
            } else {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            return Some((e.backend_url.clone(), tier));
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    pub async fn record(&self, prefix_hash: u64, backend_url: String, est_tokens: usize) {
        let evicted = {
            let mut guard = self.entries.write().await;
            let mut evicted_entry: Option<(u64, String)> = None;
            if guard.len() >= self.max_entries && !guard.contains_key(&prefix_hash) {
                // Evict the stalest entry to bound memory strictly
                if let Some((&oldest_k, _)) = guard.iter().min_by_key(|(_, v)| v.last_touch) {
                    if let Some(removed) = guard.remove(&oldest_k) {
                        evicted_entry = Some((oldest_k, removed.backend_url));
                    }
                }
            }
            guard.insert(
                prefix_hash,
                PrefixEntry {
                    backend_url: backend_url.clone(),
                    est_tokens,
                    last_touch: Instant::now(),
                },
            );
            evicted_entry
        };

        if let Some((evicted_hash, evicted_backend)) = evicted {
            self.emit_event(KVCacheEvent::BlockRemoved {
                block_hashes: vec![evicted_hash],
                backend: Some(evicted_backend),
            });
        }
        self.emit_event(KVCacheEvent::BlockStored {
            block_hashes: vec![prefix_hash],
            parent_block_hash: None,
            token_ids: Vec::new(),
            block_size: est_tokens,
            lora_id: None,
            backend: Some(backend_url),
        });
    }

    pub async fn stats(&self) -> CacheLocalityStats {
        let guard = self.entries.read().await;
        let tracked_est_tokens: usize = guard.values().map(|v| v.est_tokens).sum();
        CacheLocalityStats {
            tracked_prefixes: guard.len(),
            tracked_est_tokens,
            hbm_hits: self.hbm_hits.load(Ordering::Relaxed),
            ram_hits: self.ram_hits.load(Ordering::Relaxed),
            nvme_hits: self.nvme_hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            hbm_ttl_secs: self.hbm_ttl.as_secs(),
            ram_ttl_secs: self.ram_ttl.as_secs(),
        }
    }

    pub fn prometheus_lines(&self) -> String {
        format!(
            "# HELP spark_plug_kv_locality Prefix-cache locality lookups by predicted storage tier\n\
             # TYPE spark_plug_kv_locality counter\n\
             spark_plug_kv_locality_total{{tier=\"hbm\"}} {}\n\
             spark_plug_kv_locality_total{{tier=\"ram\"}} {}\n\
             spark_plug_kv_locality_total{{tier=\"nvme\"}} {}\n\
             spark_plug_kv_locality_total{{tier=\"miss\"}} {}\n",
            self.hbm_hits.load(Ordering::Relaxed),
            self.ram_hits.load(Ordering::Relaxed),
            self.nvme_hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn prometheus_lines_openmetrics_counter_format() {
        let idx = KvLocalityIndex::new(256);
        assert!(idx.lookup(42).await.is_none());
        idx.record(42, "http://127.0.0.1:8000".to_string(), 128).await;
        let hit = idx.lookup(42).await;
        assert_eq!(hit, Some(("http://127.0.0.1:8000".to_string(), CacheTier::Hbm)));

        let out = idx.prometheus_lines();
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(
            lines[0],
            "# HELP spark_plug_kv_locality Prefix-cache locality lookups by predicted storage tier"
        );
        assert_eq!(lines[1], "# TYPE spark_plug_kv_locality counter");
        assert!(lines.contains(&"spark_plug_kv_locality_total{tier=\"hbm\"} 1"));
        assert!(lines.contains(&"spark_plug_kv_locality_total{tier=\"ram\"} 0"));
        assert!(lines.contains(&"spark_plug_kv_locality_total{tier=\"nvme\"} 0"));
        assert!(lines.contains(&"spark_plug_kv_locality_total{tier=\"miss\"} 1"));
    }

    #[tokio::test]
    async fn clear_resets_tracked_prefixes_preserves_counters_and_emits_events() {
        let idx = KvLocalityIndex::new(256); // clamped min 256
        let mut rx = idx.subscribe_events();

        idx.record(101, "http://127.0.0.1:8000".to_string(), 64).await;
        assert_eq!(idx.lookup(101).await.unwrap().1, CacheTier::Hbm);
        assert_eq!(idx.stats().await.tracked_prefixes, 1);

        let ev1 = rx.recv().await.unwrap();
        assert_eq!(ev1.seq, 1);
        assert!(matches!(
            ev1.event,
            KVCacheEvent::BlockStored { ref block_hashes, .. } if block_hashes == &vec![101]
        ));

        // Fill to trigger capacity eviction (256 max) -> emits BlockRemoved
        for h in 200u64..456u64 {
            idx.record(h, "http://127.0.0.1:8001".to_string(), 16).await;
        }
        let all_events = idx.recent_events(None, 2048);
        assert!(all_events
            .iter()
            .any(|e| matches!(e.event, KVCacheEvent::BlockRemoved { .. })));

        // clear() resets entries, emits AllBlocksCleared, keeps monotonic Prometheus counters
        let cleared = idx.clear().await;
        assert_eq!(cleared, 256);
        let st = idx.stats().await;
        assert_eq!(st.tracked_prefixes, 0);
        assert_eq!(st.hbm_hits, 1);

        let after_clear = idx.recent_events(Some(idx.latest_event_seq() - 1), 10);
        assert_eq!(after_clear.len(), 1);
        assert!(matches!(
            after_clear[0].event,
            KVCacheEvent::AllBlocksCleared { cleared_entries: 256, .. }
        ));
    }
}
