//! Persistent kernel autotuner cache keyed by `(op_kind, m_bucket, n, k, dtype, sm_arch)` (#154).
//!
//! Safety contract:
//! - `get_or_tune` benchmarks candidates strictly **outside** CUDA graph capture
//!   (e.g., during `InklingBatchExecutor::new` warmup or before `cuda_graph_begin_capture`).
//! - `lookup_or_default` performs an `O(1)` read-lock lookup with zero GPU sync or I/O,
//!   making it safe inside CUDA graph capture and hot decode paths.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

pub const AUTOTUNE_CACHE_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    GemmBf16,
    GemmFp8,
    GemmFp8Blockwise,
    GemmMxfp8,
    GemmNvfp4,
    MoeGroupedNvfp4,
    MoeGroupedMxfp8,
    MoeGroupedFp8,
    AttentionPrefill,
    AttentionDecode,
    ShortConv1dPrefill,
    LmHeadGemm,
}

impl OpKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::GemmBf16 => "gemm_bf16",
            Self::GemmFp8 => "gemm_fp8",
            Self::GemmFp8Blockwise => "gemm_fp8_blockwise",
            Self::GemmMxfp8 => "gemm_mxfp8",
            Self::GemmNvfp4 => "gemm_nvfp4",
            Self::MoeGroupedNvfp4 => "moe_grouped_nvfp4",
            Self::MoeGroupedMxfp8 => "moe_grouped_mxfp8",
            Self::MoeGroupedFp8 => "moe_grouped_fp8",
            Self::AttentionPrefill => "attention_prefill",
            Self::AttentionDecode => "attention_decode",
            Self::ShortConv1dPrefill => "short_conv1d_prefill",
            Self::LmHeadGemm => "lm_head_gemm",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutotuneDtype {
    Bf16,
    Fp16,
    Fp8E4m3,
    Mxfp8,
    Nvfp4,
}

impl AutotuneDtype {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Mxfp8 => "mxfp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutotuneBackend {
    Cublas,
    CublasLt,
    Cutlass,
    CustomCuda,
    FlashInfer,
    Fa2,
    Fa3,
    Fa4Rel,
    SimtSplitK,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AutotuneKey {
    pub op_kind: OpKind,
    pub m_bucket: usize,
    pub n: usize,
    pub k: usize,
    pub dtype: AutotuneDtype,
    pub sm_arch: u32,
}

impl AutotuneKey {
    pub fn new(
        op_kind: OpKind,
        m: usize,
        n: usize,
        k: usize,
        dtype: AutotuneDtype,
        sm_arch: u32,
    ) -> Self {
        Self {
            op_kind,
            m_bucket: AutotunerCache::bucket_m(m),
            n,
            k,
            dtype,
            sm_arch,
        }
    }

    pub fn canonical_id(&self) -> String {
        format!(
            "{}:{}:{}:{}:{}:sm_{}",
            self.op_kind.as_str(),
            self.m_bucket,
            self.n,
            self.k,
            self.dtype.as_str(),
            self.sm_arch
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KernelSchedule {
    pub block_m: u32,
    pub block_n: u32,
    pub block_k: u32,
    pub stages: u32,
    pub split_k: u32,
    pub backend: AutotuneBackend,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutotuneEntry {
    pub schedule: KernelSchedule,
    pub median_us: f64,
    pub updated_at_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AutotuneRecord {
    key: AutotuneKey,
    schedule: KernelSchedule,
    median_us: f64,
    updated_at_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AutotuneFileV1 {
    version: u32,
    entries: BTreeMap<String, AutotuneRecord>,
}

impl Default for AutotuneFileV1 {
    fn default() -> Self {
        Self {
            version: AUTOTUNE_CACHE_VERSION,
            entries: BTreeMap::new(),
        }
    }
}

pub fn resolve_autotune_cache_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var("SPARK_PLUG_AUTOTUNE_CACHE") {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "off" | "none" | "0" | "false"
            )
        {
            return None;
        }
        return Some(PathBuf::from(trimmed));
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        let t = xdg.trim();
        if !t.is_empty() {
            return Some(PathBuf::from(t).join("spark_plug").join("autotune_v1.json"));
        }
    }
    let home = std::env::var("HOME")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    Some(home.join(".cache").join("spark_plug").join("autotune_v1.json"))
}

pub struct AutotunerCache {
    cache_path: Option<PathBuf>,
    entries: RwLock<HashMap<AutotuneKey, AutotuneEntry>>,
}

impl AutotunerCache {
    pub fn load_default() -> Self {
        Self::load_from_path(resolve_autotune_cache_path())
    }

    pub fn load_from_path(path: Option<PathBuf>) -> Self {
        let mut map = HashMap::new();
        if let Some(ref p) = path {
            if p.is_file() {
                match fs::read_to_string(p) {
                    Ok(raw) => match serde_json::from_str::<AutotuneFileV1>(&raw) {
                        Ok(file) if file.version == AUTOTUNE_CACHE_VERSION => {
                            for (_id, rec) in file.entries {
                                map.insert(
                                    rec.key,
                                    AutotuneEntry {
                                        schedule: rec.schedule,
                                        median_us: rec.median_us,
                                        updated_at_secs: rec.updated_at_secs,
                                    },
                                );
                            }
                        }
                        Ok(file) => {
                            tracing::warn!(
                                path = %p.display(),
                                version = file.version,
                                "Ignoring autotune cache with unsupported version"
                            );
                        }
                        Err(e) => {
                            tracing::warn!(
                                path = %p.display(),
                                error = %e,
                                "Corrupt autotune cache JSON; starting with empty cache"
                            );
                        }
                    },
                    Err(e) => {
                        tracing::warn!(
                            path = %p.display(),
                            error = %e,
                            "Failed to read autotune cache; starting with empty cache"
                        );
                    }
                }
            }
        }
        Self {
            cache_path: path,
            entries: RwLock::new(map),
        }
    }

    pub fn cache_path(&self) -> Option<&Path> {
        self.cache_path.as_deref()
    }

    pub fn len(&self) -> usize {
        self.entries.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bucket_m(m: usize) -> usize {
        if m <= 1 {
            1
        } else {
            m.next_power_of_two().min(16384)
        }
    }

    /// Deterministic architecture-aware fallback schedule (`O(1)`, zero sync).
    pub fn default_schedule_for_arch(key: &AutotuneKey) -> KernelSchedule {
        let is_blackwell_dc = key.sm_arch >= 100 && key.sm_arch < 120;
        let is_blackwell = key.sm_arch >= 100;
        let is_hopper = key.sm_arch >= 90 && key.sm_arch < 100;

        let backend = match key.op_kind {
            OpKind::GemmBf16 | OpKind::LmHeadGemm => {
                if key.m_bucket <= 1 {
                    AutotuneBackend::CustomCuda
                } else {
                    AutotuneBackend::CublasLt
                }
            }
            OpKind::GemmNvfp4 | OpKind::GemmMxfp8 | OpKind::MoeGroupedNvfp4 | OpKind::MoeGroupedMxfp8 => {
                if is_blackwell {
                    AutotuneBackend::Cutlass
                } else {
                    AutotuneBackend::CustomCuda
                }
            }
            OpKind::GemmFp8 | OpKind::GemmFp8Blockwise | OpKind::MoeGroupedFp8 => {
                if is_blackwell || is_hopper {
                    AutotuneBackend::CublasLt
                } else {
                    AutotuneBackend::CustomCuda
                }
            }
            OpKind::AttentionPrefill => {
                if is_blackwell_dc {
                    AutotuneBackend::Fa4Rel
                } else if is_hopper {
                    AutotuneBackend::Fa3
                } else {
                    AutotuneBackend::Fa2
                }
            }
            OpKind::AttentionDecode => {
                if is_blackwell || is_hopper {
                    AutotuneBackend::FlashInfer
                } else {
                    AutotuneBackend::CustomCuda
                }
            }
            OpKind::ShortConv1dPrefill => AutotuneBackend::CustomCuda,
        };

        let (block_m, block_n, block_k, stages) = if key.m_bucket <= 16 {
            if is_blackwell {
                (16, 64, 128, 3)
            } else {
                (16, 64, 64, 2)
            }
        } else if is_blackwell_dc {
            (128, 128, 128, 4)
        } else if is_blackwell {
            (64, 128, 64, 3)
        } else if is_hopper {
            (128, 128, 64, 4)
        } else {
            (64, 64, 32, 3)
        };

        let split_k = if key.m_bucket <= 4 && key.k >= 4096 && key.n <= 4096 {
            2
        } else {
            1
        };

        KernelSchedule {
            block_m,
            block_n,
            block_k,
            stages,
            split_k,
            backend,
        }
    }

    /// Lock-free / read-locked O(1) lookup safe inside CUDA graph capture and hot decode paths.
    pub fn lookup_or_default(&self, key: &AutotuneKey) -> KernelSchedule {
        if let Ok(guard) = self.entries.read() {
            if let Some(entry) = guard.get(key) {
                return entry.schedule;
            }
        }
        Self::default_schedule_for_arch(key)
    }

    /// Query cache or benchmark `candidates` strictly **outside** CUDA graph capture.
    /// Picks the candidate with lowest finite `median_us`, inserts into cache, and persists atomically.
    pub fn get_or_tune<F>(
        &self,
        key: AutotuneKey,
        candidates: &[KernelSchedule],
        mut bench_fn: F,
    ) -> KernelSchedule
    where
        F: FnMut(&KernelSchedule) -> Result<f64, String>,
    {
        if let Ok(guard) = self.entries.read() {
            if let Some(entry) = guard.get(&key) {
                return entry.schedule;
            }
        }

        let fallback = Self::default_schedule_for_arch(&key);
        let mut best: Option<(KernelSchedule, f64)> = None;
        for cand in candidates {
            if let Ok(us) = bench_fn(cand) {
                if us.is_finite() && us > 0.0 {
                    let take = match best {
                        None => true,
                        Some((_, best_us)) => us < best_us,
                    };
                    if take {
                        best = Some((*cand, us));
                    }
                }
            }
        }

        let (chosen, median_us) = match best {
            Some(pair) => pair,
            None => {
                // Benchmark default if candidate list yielded nothing
                if let Ok(us) = bench_fn(&fallback) {
                    if us.is_finite() && us > 0.0 {
                        (fallback, us)
                    } else {
                        return fallback;
                    }
                } else {
                    return fallback;
                }
            }
        };

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        if let Ok(mut guard) = self.entries.write() {
            guard.insert(
                key,
                AutotuneEntry {
                    schedule: chosen,
                    median_us,
                    updated_at_secs: now,
                },
            );
        }
        if let Err(e) = self.save_atomic() {
            tracing::warn!(error = %e, "Failed to persist autotuner cache");
        }
        chosen
    }

    /// Atomically write cache JSON to disk via temp file + fsync + rename.
    pub fn save_atomic(&self) -> Result<(), String> {
        let Some(ref path) = self.cache_path else {
            return Ok(());
        };
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|e| {
            format!("failed to create autotune cache dir '{}': {}", parent.display(), e)
        })?;

        let mut file_data = AutotuneFileV1::default();
        {
            let guard = self
                .entries
                .read()
                .map_err(|_| "autotune cache rwlock poisoned".to_string())?;
            for (k, v) in guard.iter() {
                file_data.entries.insert(
                    k.canonical_id(),
                    AutotuneRecord {
                        key: *k,
                        schedule: v.schedule,
                        median_us: v.median_us,
                        updated_at_secs: v.updated_at_secs,
                    },
                );
            }
        }

        let payload = serde_json::to_vec_pretty(&file_data)
            .map_err(|e| format!("failed to serialize autotune cache: {}", e))?;

        let tmp_path = parent.join(format!(".autotune_v1.tmp.{}", Uuid::new_v4().simple()));
        let write_res = (|| -> Result<(), String> {
            let mut f = File::create(&tmp_path).map_err(|e| {
                format!("failed to create temp autotune file '{}': {}", tmp_path.display(), e)
            })?;
            f.write_all(&payload)
                .map_err(|e| format!("failed to write temp autotune file: {}", e))?;
            f.flush()
                .map_err(|e| format!("failed to flush temp autotune file: {}", e))?;
            f.sync_all()
                .map_err(|e| format!("failed to fsync temp autotune file: {}", e))?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "failed to rename autotune cache '{}' -> '{}': {}",
                tmp_path.display(),
                path.display(),
                e
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bucket_m_and_arch_defaults() {
        assert_eq!(AutotunerCache::bucket_m(0), 1);
        assert_eq!(AutotunerCache::bucket_m(1), 1);
        assert_eq!(AutotunerCache::bucket_m(2), 2);
        assert_eq!(AutotunerCache::bucket_m(3), 4);
        assert_eq!(AutotunerCache::bucket_m(17), 32);
        assert_eq!(AutotunerCache::bucket_m(20000), 16384);

        let k_dc = AutotuneKey::new(OpKind::AttentionPrefill, 64, 4096, 128, AutotuneDtype::Bf16, 103);
        assert_eq!(AutotunerCache::default_schedule_for_arch(&k_dc).backend, AutotuneBackend::Fa4Rel);

        let k_sm120 = AutotuneKey::new(OpKind::AttentionPrefill, 64, 4096, 128, AutotuneDtype::Bf16, 120);
        assert_eq!(AutotunerCache::default_schedule_for_arch(&k_sm120).backend, AutotuneBackend::Fa2);

        let k_h200 = AutotuneKey::new(OpKind::AttentionPrefill, 64, 4096, 128, AutotuneDtype::Bf16, 90);
        assert_eq!(AutotunerCache::default_schedule_for_arch(&k_h200).backend, AutotuneBackend::Fa3);
    }

    #[test]
    fn test_autotuner_roundtrip_atomic_and_corrupt_fallback() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("autotune_unit_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let cache_file = dir.join("autotune_v1.json");

        let cache = AutotunerCache::load_from_path(Some(cache_file.clone()));
        assert!(cache.is_empty());

        let key = AutotuneKey::new(OpKind::GemmNvfp4, 15, 2048, 4096, AutotuneDtype::Nvfp4, 103);
        assert_eq!(key.m_bucket, 16);

        let c1 = KernelSchedule {
            block_m: 64,
            block_n: 64,
            block_k: 128,
            stages: 3,
            split_k: 1,
            backend: AutotuneBackend::Cutlass,
        };
        let c2 = KernelSchedule {
            block_m: 128,
            block_n: 128,
            block_k: 128,
            stages: 4,
            split_k: 1,
            backend: AutotuneBackend::Cutlass,
        };

        let mut bench_calls = 0usize;
        let chosen = cache.get_or_tune(key, &[c1, c2], |cand| {
            bench_calls += 1;
            if cand == &c1 {
                Ok(42.5)
            } else {
                Ok(19.2)
            }
        });
        assert_eq!(chosen, c2);
        assert_eq!(bench_calls, 2);

        // Cache hit must NOT re-run bench_fn
        let chosen2 = cache.get_or_tune(key, &[c1, c2], |_| {
            bench_calls += 1;
            Ok(1.0)
        });
        assert_eq!(chosen2, c2);
        assert_eq!(bench_calls, 2);
        assert_eq!(cache.lookup_or_default(&key), c2);

        // Reload from disk and verify persistence + zero leftover .tmp files
        let reloaded = AutotunerCache::load_from_path(Some(cache_file.clone()));
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded.lookup_or_default(&key), c2);
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp."), "leftover tmp file: {}", name);
        }

        // Corrupt JSON must fall back cleanly to empty cache
        fs::write(&cache_file, b"{corrupt json").unwrap();
        let corrupt = AutotunerCache::load_from_path(Some(cache_file));
        assert!(corrupt.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
