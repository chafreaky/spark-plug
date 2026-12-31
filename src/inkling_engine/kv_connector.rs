//! External `KVConnector` trait (`#94`), L2 CPU RAM Offload & Preemption Swap (`#92`, `#65`),
//! L3 NVMe Sector-Aligned Disk Offload (`#93`), and P/D Disaggregation (`#95`).
//!
//! Unconditional module (zero `#[cfg(feature = "native")]` gate, zero `unsafe`,
//! zero `std::sync::Mutex` held across `.await`).

use crate::config::Config;
use crate::inkling_engine::config::{KvCacheDtype, KvTransferConfig};
use crate::inkling_engine::paged_kv::{BlockHash, XxHash64};
use bytes::{BufMut, Bytes, BytesMut};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::future::Future;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Object-safe boxed future alias for `dyn KVConnector` (`#94`).
pub type KvFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T, KvConnectorError>> + Send + 'a>>;

/// Sector alignment (4 KiB) for L3 NVMe atomic writes (`#93`).
pub const NVME_SECTOR_ALIGN: usize = 4096;

const NVME_FILE_MAGIC: &[u8; 8] = b"DNVMKV01";
const PAYLOAD_WIRE_MAGIC: &[u8; 4] = b"DKVP";
const PAYLOAD_WIRE_VERSION: u16 = 1;
const PD_WIRE_MAGIC: &[u8; 4] = b"DKV1";
const PD_WIRE_VERSION: u16 = 1;
const DEFAULT_PD_MAX_FRAME_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_PD_TIMEOUT_MS: u64 = 5000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvRole {
    KvProducer,
    KvConsumer,
    KvBoth,
    KvNone,
}

impl KvRole {
    pub fn parse(raw: Option<&str>) -> Result<Self, KvConnectorError> {
        match raw.map(str::trim) {
            None | Some("kv_both") => Ok(Self::KvBoth),
            Some("kv_producer") => Ok(Self::KvProducer),
            Some("kv_consumer") => Ok(Self::KvConsumer),
            Some("kv_none") => Ok(Self::KvNone),
            Some(other) => Err(KvConnectorError::InvalidConfig(format!(
                "unsupported kv_role '{}'",
                other
            ))),
        }
    }

    pub fn can_read(&self) -> bool {
        matches!(self, Self::KvConsumer | Self::KvBoth)
    }

    pub fn can_write(&self) -> bool {
        matches!(self, Self::KvProducer | Self::KvBoth)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvTierSource {
    L2Ram,
    L3Nvme,
    RemotePd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvConnectorError {
    InvalidConfig(String),
    Disabled(String),
    RoleViolation { role: KvRole, op: &'static str },
    NotFound(String),
    CapacityExceeded { needed: usize, max: usize },
    InsufficientSwapSpace { needed: usize, available: usize },
    CorruptPayload(String),
    Io(String),
    Transport(String),
    Timeout(String),
    Unsupported(String),
}

impl fmt::Display for KvConnectorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid KV connector config: {}", m),
            Self::Disabled(m) => write!(f, "KV connector disabled: {}", m),
            Self::RoleViolation { role, op } => {
                write!(f, "role {:?} does not permit operation '{}'", role, op)
            }
            Self::NotFound(m) => write!(f, "KV payload not found: {}", m),
            Self::CapacityExceeded { needed, max } => {
                write!(f, "capacity exceeded: needed {} B > max {} B", needed, max)
            }
            Self::InsufficientSwapSpace { needed, available } => write!(
                f,
                "insufficient swap space: needed {} B > available {} B",
                needed, available
            ),
            Self::CorruptPayload(m) => write!(f, "corrupt KV payload: {}", m),
            Self::Io(m) => write!(f, "KV I/O error: {}", m),
            Self::Transport(m) => write!(f, "KV transport error: {}", m),
            Self::Timeout(m) => write!(f, "KV transfer timeout: {}", m),
            Self::Unsupported(m) => write!(f, "unsupported KV connector feature: {}", m),
        }
    }
}

impl std::error::Error for KvConnectorError {}

fn dtype_to_tag(dtype: KvCacheDtype) -> u8 {
    match dtype {
        KvCacheDtype::Auto => 0,
        KvCacheDtype::Bf16 => 1,
        KvCacheDtype::Fp16 => 2,
        KvCacheDtype::Fp8 => 3,
        KvCacheDtype::Fp8E4m3 => 4,
        KvCacheDtype::Fp8E5m2 => 5,
        KvCacheDtype::Int8 => 6,
        KvCacheDtype::Int4 => 7,
    }
}

fn tag_to_dtype(tag: u8) -> Result<KvCacheDtype, KvConnectorError> {
    match tag {
        0 => Ok(KvCacheDtype::Auto),
        1 => Ok(KvCacheDtype::Bf16),
        2 => Ok(KvCacheDtype::Fp16),
        3 => Ok(KvCacheDtype::Fp8),
        4 => Ok(KvCacheDtype::Fp8E4m3),
        5 => Ok(KvCacheDtype::Fp8E5m2),
        6 => Ok(KvCacheDtype::Int8),
        7 => Ok(KvCacheDtype::Int4),
        other => Err(KvConnectorError::CorruptPayload(format!(
            "invalid KvCacheDtype tag {}",
            other
        ))),
    }
}

mod serde_bytes_field {
    use bytes::Bytes;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &Bytes, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(val.as_ref())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Bytes, D::Error> {
        let v: Vec<u8> = Deserialize::deserialize(d)?;
        Ok(Bytes::from(v))
    }
}

mod serde_opt_bytes_field {
    use bytes::Bytes;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &Option<Bytes>, s: S) -> Result<S::Ok, S::Error> {
        match val {
            Some(b) => s.serialize_some(b.as_ref()),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Bytes>, D::Error> {
        let v: Option<Vec<u8>> = Deserialize::deserialize(d)?;
        Ok(v.map(Bytes::from))
    }
}

/// Canonical host-memory representation of a paged KV block + optional hybrid states (#92-#95).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvBlockPayload {
    pub hash: BlockHash,
    pub block_size: usize,
    pub dtype: KvCacheDtype,
    pub num_layers: usize,
    /// Packed K+V tensor bytes across layers for this block.
    #[serde(with = "serde_bytes_field")]
    pub kv_bytes: Bytes,
    /// Optional block-aligned ShortConv1D state snapshot bytes (#87).
    #[serde(with = "serde_opt_bytes_field")]
    pub conv_state: Option<Bytes>,
    /// Optional DSpark-7 draft KV block bytes (#76).
    #[serde(with = "serde_opt_bytes_field")]
    pub dspark_kv_bytes: Option<Bytes>,
    /// xxHash64 integrity checksum over metadata and tensor bytes.
    pub checksum: u64,
}

impl KvBlockPayload {
    pub fn compute_checksum(
        hash: BlockHash,
        block_size: usize,
        dtype: KvCacheDtype,
        num_layers: usize,
        kv_bytes: &[u8],
        conv_state: Option<&[u8]>,
        dspark_kv_bytes: Option<&[u8]>,
    ) -> u64 {
        let mut h = XxHash64::new(0x517C_C1B7_2722_0A95);
        match hash {
            BlockHash::Sha256(b) => {
                h.update(&[0u8]);
                h.update(&b);
            }
            BlockHash::Xxhash64(v) => {
                h.update(&[1u8]);
                h.update(&v.to_le_bytes());
            }
        }
        h.update(&(block_size as u32).to_le_bytes());
        h.update(&[dtype_to_tag(dtype)]);
        h.update(&(num_layers as u32).to_le_bytes());
        h.update(&(kv_bytes.len() as u64).to_le_bytes());
        h.update(kv_bytes);
        match conv_state {
            None => h.update(&[0u8]),
            Some(c) => {
                h.update(&[1u8]);
                h.update(&(c.len() as u64).to_le_bytes());
                h.update(c);
            }
        }
        match dspark_kv_bytes {
            None => h.update(&[0u8]),
            Some(d) => {
                h.update(&[1u8]);
                h.update(&(d.len() as u64).to_le_bytes());
                h.update(d);
            }
        }
        h.finish()
    }

    pub fn new(
        hash: BlockHash,
        block_size: usize,
        dtype: KvCacheDtype,
        num_layers: usize,
        kv_bytes: Bytes,
        conv_state: Option<Bytes>,
        dspark_kv_bytes: Option<Bytes>,
    ) -> Self {
        let checksum = Self::compute_checksum(
            hash,
            block_size,
            dtype,
            num_layers,
            &kv_bytes,
            conv_state.as_deref(),
            dspark_kv_bytes.as_deref(),
        );
        Self {
            hash,
            block_size,
            dtype,
            num_layers,
            kv_bytes,
            conv_state,
            dspark_kv_bytes,
            checksum,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.kv_bytes.len()
            + self.conv_state.as_ref().map_or(0, |b| b.len())
            + self.dspark_kv_bytes.as_ref().map_or(0, |b| b.len())
            + 64
    }

    pub fn verify_checksum(&self) -> bool {
        let expected = Self::compute_checksum(
            self.hash,
            self.block_size,
            self.dtype,
            self.num_layers,
            &self.kv_bytes,
            self.conv_state.as_deref(),
            self.dspark_kv_bytes.as_deref(),
        );
        self.checksum == expected
    }

    pub fn encode_wire(&self) -> Bytes {
        let hash_len = match self.hash {
            BlockHash::Sha256(_) => 33,
            BlockHash::Xxhash64(_) => 9,
        };
        let cap = 4 + 2 + hash_len + 4 + 1 + 4 + 4 + self.kv_bytes.len() + 10 + 8;
        let mut buf = BytesMut::with_capacity(cap);
        buf.put_slice(PAYLOAD_WIRE_MAGIC);
        buf.put_u16_le(PAYLOAD_WIRE_VERSION);
        match self.hash {
            BlockHash::Sha256(b) => {
                buf.put_u8(0);
                buf.put_slice(&b);
            }
            BlockHash::Xxhash64(v) => {
                buf.put_u8(1);
                buf.put_u64_le(v);
            }
        }
        buf.put_u32_le(self.block_size as u32);
        buf.put_u8(dtype_to_tag(self.dtype));
        buf.put_u32_le(self.num_layers as u32);
        buf.put_u32_le(self.kv_bytes.len() as u32);
        buf.put_slice(&self.kv_bytes);
        match &self.conv_state {
            None => buf.put_u8(0),
            Some(c) => {
                buf.put_u8(1);
                buf.put_u32_le(c.len() as u32);
                buf.put_slice(c);
            }
        }
        match &self.dspark_kv_bytes {
            None => buf.put_u8(0),
            Some(d) => {
                buf.put_u8(1);
                buf.put_u32_le(d.len() as u32);
                buf.put_slice(d);
            }
        }
        buf.put_u64_le(self.checksum);
        buf.freeze()
    }

    pub fn decode_wire(buf: &[u8]) -> Result<Self, KvConnectorError> {
        let mut cur = 0usize;
        let need = |cur: usize, n: usize, total: usize| -> Result<(), KvConnectorError> {
            if cur.checked_add(n).is_none_or(|end| end > total) {
                Err(KvConnectorError::CorruptPayload(
                    "truncated KvBlockPayload wire buffer".to_string(),
                ))
            } else {
                Ok(())
            }
        };

        need(cur, 6, buf.len())?;
        if &buf[0..4] != PAYLOAD_WIRE_MAGIC {
            return Err(KvConnectorError::CorruptPayload(
                "invalid KvBlockPayload magic".to_string(),
            ));
        }
        let ver = u16::from_le_bytes(buf[4..6].try_into().unwrap());
        if ver != PAYLOAD_WIRE_VERSION {
            return Err(KvConnectorError::CorruptPayload(format!(
                "unsupported KvBlockPayload wire version {}",
                ver
            )));
        }
        cur = 6;

        need(cur, 1, buf.len())?;
        let hash_kind = buf[cur];
        cur += 1;
        let hash = match hash_kind {
            0 => {
                need(cur, 32, buf.len())?;
                let b: [u8; 32] = buf[cur..cur + 32].try_into().unwrap();
                cur += 32;
                BlockHash::Sha256(b)
            }
            1 => {
                need(cur, 8, buf.len())?;
                let v = u64::from_le_bytes(buf[cur..cur + 8].try_into().unwrap());
                cur += 8;
                BlockHash::Xxhash64(v)
            }
            other => {
                return Err(KvConnectorError::CorruptPayload(format!(
                    "invalid BlockHash tag {}",
                    other
                )));
            }
        };

        need(cur, 4 + 1 + 4 + 4, buf.len())?;
        let block_size = u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()) as usize;
        cur += 4;
        let dtype = tag_to_dtype(buf[cur])?;
        cur += 1;
        let num_layers = u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()) as usize;
        cur += 4;
        let kv_len = u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()) as usize;
        cur += 4;
        need(cur, kv_len, buf.len())?;
        let kv_bytes = Bytes::copy_from_slice(&buf[cur..cur + kv_len]);
        cur += kv_len;

        need(cur, 1, buf.len())?;
        let has_conv = buf[cur];
        cur += 1;
        let conv_state = match has_conv {
            0 => None,
            1 => {
                need(cur, 4, buf.len())?;
                let len = u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()) as usize;
                cur += 4;
                need(cur, len, buf.len())?;
                let b = Bytes::copy_from_slice(&buf[cur..cur + len]);
                cur += len;
                Some(b)
            }
            other => {
                return Err(KvConnectorError::CorruptPayload(format!(
                    "invalid conv_state flag {}",
                    other
                )));
            }
        };

        need(cur, 1, buf.len())?;
        let has_ds = buf[cur];
        cur += 1;
        let dspark_kv_bytes = match has_ds {
            0 => None,
            1 => {
                need(cur, 4, buf.len())?;
                let len = u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()) as usize;
                cur += 4;
                need(cur, len, buf.len())?;
                let b = Bytes::copy_from_slice(&buf[cur..cur + len]);
                cur += len;
                Some(b)
            }
            other => {
                return Err(KvConnectorError::CorruptPayload(format!(
                    "invalid dspark_kv_bytes flag {}",
                    other
                )));
            }
        };

        need(cur, 8, buf.len())?;
        let checksum = u64::from_le_bytes(buf[cur..cur + 8].try_into().unwrap());
        let payload = Self {
            hash,
            block_size,
            dtype,
            num_layers,
            kv_bytes,
            conv_state,
            dspark_kv_bytes,
            checksum,
        };
        if !payload.verify_checksum() {
            return Err(KvConnectorError::CorruptPayload(
                "KvBlockPayload checksum mismatch".to_string(),
            ));
        }
        Ok(payload)
    }
}

// ---------------------------------------------------------------------------
// #94 KVConnector Async Trait & Handle Registry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct KvLoadRequest {
    pub req_id: String,
    pub blocks: Vec<(BlockHash, u32)>,
    pub cache_salt: Option<String>,
}

#[derive(Debug, Clone)]
pub struct KvSaveRequest {
    pub req_id: String,
    pub blocks: Vec<(u32, KvBlockPayload)>,
}

#[derive(Debug, Clone)]
pub struct KvTransferHandle {
    pub transfer_id: u64,
    pub connector_name: String,
    pub requested_blocks: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvTransferStatus {
    Pending,
    Completed,
    Partial { completed: usize, failed: usize },
    Failed,
}

#[derive(Debug, Clone)]
pub struct KvLoadResult {
    pub loaded: Vec<(u32, KvBlockPayload)>,
    pub missing: Vec<BlockHash>,
}

#[derive(Debug, Clone, Default)]
pub struct KvSaveResult {
    pub saved_hashes: Vec<BlockHash>,
    pub skipped_hashes: Vec<BlockHash>,
    pub bytes_written: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvConnectorStats {
    pub connector_name: String,
    pub role: Option<KvRole>,
    pub ram_used_bytes: usize,
    pub ram_capacity_bytes: usize,
    pub ram_hits: u64,
    pub ram_evictions: u64,
    pub nvme_used_bytes: usize,
    pub nvme_capacity_bytes: usize,
    pub nvme_hits: u64,
    pub nvme_evictions: u64,
    pub swap_used_bytes: usize,
    pub swap_capacity_bytes: usize,
    pub pd_bytes_sent: u64,
    pub pd_bytes_recv: u64,
    pub misses: u64,
}

/// Object-safe async `KVConnectorBase_V1`-style trait (#94).
pub trait KVConnector: Send + Sync {
    fn name(&self) -> &str;
    fn role(&self) -> KvRole;
    fn async_load_blocks<'a>(&'a self, req: KvLoadRequest) -> KvFuture<'a, KvTransferHandle>;
    fn async_save_blocks<'a>(&'a self, req: KvSaveRequest) -> KvFuture<'a, KvTransferHandle>;
    fn poll_completions(&self, handle: &KvTransferHandle) -> Result<KvTransferStatus, KvConnectorError>;
    fn wait_load<'a>(&'a self, handle: &KvTransferHandle) -> KvFuture<'a, KvLoadResult>;
    fn wait_save<'a>(&'a self, handle: &KvTransferHandle) -> KvFuture<'a, KvSaveResult>;
    fn contains_blocks<'a>(&'a self, hashes: Vec<BlockHash>) -> KvFuture<'a, Vec<bool>>;
    fn reset<'a>(&'a self) -> KvFuture<'a, ()>;
    fn stats(&self) -> KvConnectorStats;
}

const MAX_COMPLETED_STATUS_HISTORY: usize = 4096;

struct TransferSlot<T> {
    state: Mutex<(KvTransferStatus, Option<Result<T, KvConnectorError>>)>,
    tx: watch::Sender<bool>,
}

impl<T> TransferSlot<T> {
    fn new() -> Self {
        let (tx, _) = watch::channel(false);
        Self {
            state: Mutex::new((KvTransferStatus::Pending, None)),
            tx,
        }
    }

    fn complete(&self, status: KvTransferStatus, res: Result<T, KvConnectorError>) {
        {
            let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
            g.0 = status;
            g.1 = Some(res);
        }
        let _ = self.tx.send(true);
    }

    fn status(&self) -> KvTransferStatus {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).0
    }

    fn take_result(&self) -> Option<Result<T, KvConnectorError>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).1.take()
    }

    fn subscribe(&self) -> watch::Receiver<bool> {
        self.tx.subscribe()
    }
}

struct TransferRegistry {
    next_id: AtomicU64,
    loads: Mutex<HashMap<u64, Arc<TransferSlot<KvLoadResult>>>>,
    saves: Mutex<HashMap<u64, Arc<TransferSlot<KvSaveResult>>>>,
    completed_statuses: Mutex<(HashMap<u64, KvTransferStatus>, VecDeque<u64>)>,
}

impl TransferRegistry {
    fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            loads: Mutex::new(HashMap::new()),
            saves: Mutex::new(HashMap::new()),
            completed_statuses: Mutex::new((HashMap::new(), VecDeque::new())),
        }
    }

    fn register_load(&self) -> (u64, Arc<TransferSlot<KvLoadResult>>) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let slot = Arc::new(TransferSlot::new());
        self.loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, slot.clone());
        (id, slot)
    }

    fn register_save(&self) -> (u64, Arc<TransferSlot<KvSaveResult>>) {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let slot = Arc::new(TransferSlot::new());
        self.saves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, slot.clone());
        (id, slot)
    }

    fn record_completed(&self, id: u64, status: KvTransferStatus) {
        let mut g = self
            .completed_statuses
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if g.0.insert(id, status).is_none() {
            g.1.push_back(id);
            while g.1.len() > MAX_COMPLETED_STATUS_HISTORY {
                if let Some(old_id) = g.1.pop_front() {
                    g.0.remove(&old_id);
                }
            }
        }
    }

    fn clear(&self) {
        self.loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.saves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let mut g = self
            .completed_statuses
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        g.0.clear();
        g.1.clear();
    }

    #[cfg(test)]
    fn active_entry_counts(&self) -> (usize, usize, usize) {
        let l = self.loads.lock().unwrap_or_else(|e| e.into_inner()).len();
        let s = self.saves.lock().unwrap_or_else(|e| e.into_inner()).len();
        let c = self
            .completed_statuses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .len();
        (l, s, c)
    }

    fn poll(&self, id: u64) -> Result<KvTransferStatus, KvConnectorError> {
        if let Some(s) = self
            .loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()
        {
            return Ok(s.status());
        }
        if let Some(s) = self
            .saves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()
        {
            return Ok(s.status());
        }
        if let Some(&status) = self
            .completed_statuses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .get(&id)
        {
            return Ok(status);
        }
        Err(KvConnectorError::NotFound(format!(
            "unknown transfer_id {}",
            id
        )))
    }

    async fn wait_load(&self, id: u64) -> Result<KvLoadResult, KvConnectorError> {
        let slot = self
            .loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()
            .ok_or_else(|| KvConnectorError::NotFound(format!("unknown load transfer_id {}", id)))?;
        if let Some(res) = slot.take_result() {
            let status = slot.status();
            self.loads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
            self.record_completed(id, status);
            return res;
        }
        let mut rx = slot.subscribe();
        while !*rx.borrow() {
            if rx.changed().await.is_err() {
                break;
            }
        }
        let status = slot.status();
        let res = slot.take_result().unwrap_or_else(|| {
            Err(KvConnectorError::Transport(
                "load transfer channel closed prematurely".to_string(),
            ))
        });
        self.loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
        self.record_completed(id, status);
        res
    }

    async fn wait_save(&self, id: u64) -> Result<KvSaveResult, KvConnectorError> {
        let slot = self
            .saves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()
            .ok_or_else(|| KvConnectorError::NotFound(format!("unknown save transfer_id {}", id)))?;
        if let Some(res) = slot.take_result() {
            let status = slot.status();
            self.saves
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
            self.record_completed(id, status);
            return res;
        }
        let mut rx = slot.subscribe();
        while !*rx.borrow() {
            if rx.changed().await.is_err() {
                break;
            }
        }
        let status = slot.status();
        let res = slot.take_result().unwrap_or_else(|| {
            Err(KvConnectorError::Transport(
                "save transfer channel closed prematurely".to_string(),
            ))
        });
        self.saves
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&id);
        self.record_completed(id, status);
        res
    }
}

// ---------------------------------------------------------------------------
// #92 L2RamOffloadStore + #65 Preemption Swap Partition
// ---------------------------------------------------------------------------

/// Preempted active sequence block payload stored in non-LRU-evictable host RAM (#65).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwapBlockRecord {
    pub logical_block_idx: usize,
    pub prev_hbm_block_id: u32,
    pub kv_bytes: Bytes,
    pub conv_state: Option<Bytes>,
    pub dspark_kv_bytes: Option<Bytes>,
}

impl SwapBlockRecord {
    pub fn total_bytes(&self) -> usize {
        self.kv_bytes.len()
            + self.conv_state.as_ref().map_or(0, |b| b.len())
            + self.dspark_kv_bytes.as_ref().map_or(0, |b| b.len())
    }
}

struct OptLruNode<V> {
    hash: BlockHash,
    value: Option<V>,
    bytes: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

struct OptArenaLru<V> {
    nodes: Vec<OptLruNode<V>>,
    free_slots: Vec<usize>,
    index: HashMap<BlockHash, usize>,
    head: Option<usize>,
    tail: Option<usize>,
    used_bytes: usize,
}

impl<V> OptArenaLru<V> {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::new(),
            head: None,
            tail: None,
            used_bytes: 0,
        }
    }

    fn unlink(&mut self, slot: usize) {
        let prev = self.nodes[slot].prev.take();
        let next = self.nodes[slot].next.take();
        match prev {
            Some(p) => self.nodes[p].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n].prev = prev,
            None => self.tail = prev,
        }
    }

    fn link_tail(&mut self, slot: usize) {
        self.nodes[slot].prev = self.tail;
        self.nodes[slot].next = None;
        match self.tail {
            Some(t) => self.nodes[t].next = Some(slot),
            None => self.head = Some(slot),
        }
        self.tail = Some(slot);
    }

    fn touch(&mut self, slot: usize) {
        if self.tail == Some(slot) {
            return;
        }
        self.unlink(slot);
        self.link_tail(slot);
    }

    fn pop_lru(&mut self) -> Option<(BlockHash, V, usize)> {
        let slot = self.head?;
        self.unlink(slot);
        let hash = self.nodes[slot].hash;
        let bytes = self.nodes[slot].bytes;
        let val = self.nodes[slot].value.take()?;
        self.index.remove(&hash);
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
        self.free_slots.push(slot);
        Some((hash, val, bytes))
    }

    fn insert_mru(&mut self, hash: BlockHash, value: V, bytes: usize) {
        if let Some(&slot) = self.index.get(&hash) {
            self.used_bytes = self.used_bytes.saturating_sub(self.nodes[slot].bytes);
            self.nodes[slot].value = Some(value);
            self.nodes[slot].bytes = bytes;
            self.used_bytes += bytes;
            self.touch(slot);
            return;
        }
        let node = OptLruNode {
            hash,
            value: Some(value),
            bytes,
            prev: None,
            next: None,
        };
        let slot = if let Some(free) = self.free_slots.pop() {
            self.nodes[free] = node;
            free
        } else {
            let s = self.nodes.len();
            self.nodes.push(node);
            s
        };
        self.index.insert(hash, slot);
        self.link_tail(slot);
        self.used_bytes += bytes;
    }

    fn peek(&self, hash: &BlockHash) -> Option<&V> {
        let &slot = self.index.get(hash)?;
        self.nodes[slot].value.as_ref()
    }

    fn remove(&mut self, hash: &BlockHash) -> Option<(V, usize)> {
        let slot = self.index.remove(hash)?;
        self.unlink(slot);
        let bytes = self.nodes[slot].bytes;
        let val = self.nodes[slot].value.take()?;
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
        self.free_slots.push(slot);
        Some((val, bytes))
    }

    fn clear(&mut self) -> usize {
        let count = self.index.len();
        self.nodes.clear();
        self.free_slots.clear();
        self.index.clear();
        self.head = None;
        self.tail = None;
        self.used_bytes = 0;
        count
    }
}

struct L2RamInner {
    lru: OptArenaLru<KvBlockPayload>,
    hits: u64,
    misses: u64,
    evictions: u64,
    swap_seqs: HashMap<u64, Vec<SwapBlockRecord>>,
    swap_used_bytes: usize,
}

/// L2 CPU RAM offload store (`#92`) with an isolated non-LRU-evictable preemption swap partition (`#65`).
pub struct L2RamOffloadStore {
    max_bytes: usize,
    swap_max_bytes: usize,
    inner: Mutex<L2RamInner>,
}

impl L2RamOffloadStore {
    pub fn new(max_bytes: usize, swap_max_bytes: usize) -> Self {
        Self {
            max_bytes,
            swap_max_bytes,
            inner: Mutex::new(L2RamInner {
                lru: OptArenaLru::new(),
                hits: 0,
                misses: 0,
                evictions: 0,
                swap_seqs: HashMap::new(),
                swap_used_bytes: 0,
            }),
        }
    }

    pub fn from_config(cfg: &Config) -> Self {
        let max_bytes = cfg.kv_offloading_size.saturating_mul(1024 * 1024);
        let swap_max_bytes = (cfg.swap_space.max(0.0) * 1024.0 * 1024.0 * 1024.0) as usize;
        Self::new(max_bytes, swap_max_bytes)
    }

    pub fn capacity_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lru
            .used_bytes
    }

    pub fn swap_capacity_bytes(&self) -> usize {
        self.swap_max_bytes
    }

    pub fn swap_used_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .swap_used_bytes
    }

    pub fn contains(&self, hash: &BlockHash) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lru
            .index
            .contains_key(hash)
    }

    /// Insert a payload into the L2 prefix LRU partition, returning any evicted victims for L3 spill.
    pub fn put(&self, payload: KvBlockPayload) -> Result<Vec<KvBlockPayload>, KvConnectorError> {
        if self.max_bytes == 0 {
            return Ok(Vec::new());
        }
        if !payload.verify_checksum() {
            return Err(KvConnectorError::CorruptPayload(
                "payload checksum invalid on L2 put".to_string(),
            ));
        }
        let sz = payload.total_bytes();
        if sz > self.max_bytes {
            return Err(KvConnectorError::CapacityExceeded {
                needed: sz,
                max: self.max_bytes,
            });
        }
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let hash = payload.hash;
        // If updating an existing block, remove old size accounting cleanly before evicting.
        let _ = g.lru.remove(&hash);
        let mut evicted = Vec::new();
        while g.lru.used_bytes + sz > self.max_bytes {
            if let Some((_, victim, _)) = g.lru.pop_lru() {
                g.evictions += 1;
                evicted.push(victim);
            } else {
                break;
            }
        }
        g.lru.insert_mru(hash, payload, sz);
        Ok(evicted)
    }

    /// Lookup and promote `hash` to MRU in `O(1)`.
    pub fn get(&self, hash: &BlockHash) -> Option<KvBlockPayload> {
        if self.max_bytes == 0 {
            return None;
        }
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&slot) = g.lru.index.get(hash) {
            g.lru.touch(slot);
            g.hits += 1;
            return g.lru.nodes[slot].value.clone();
        }
        g.misses += 1;
        None
    }

    pub fn clear(&self) -> usize {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.lru.clear()
    }

    pub fn metrics(&self) -> (usize, usize, u64, u64, u64) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (
            g.lru.used_bytes,
            self.max_bytes,
            g.hits,
            g.misses,
            g.evictions,
        )
    }

    /// Atomically swap out a preempted active sequence into the non-LRU-evictable swap partition (#65).
    pub fn swap_out_sequence(
        &self,
        seq_id: u64,
        blocks: Vec<SwapBlockRecord>,
    ) -> Result<usize, KvConnectorError> {
        let needed: usize = blocks.iter().map(SwapBlockRecord::total_bytes).sum();
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let prev_bytes: usize = g
            .swap_seqs
            .get(&seq_id)
            .map_or(0, |v| v.iter().map(SwapBlockRecord::total_bytes).sum());
        let used_without_seq = g.swap_used_bytes.saturating_sub(prev_bytes);
        if used_without_seq + needed > self.swap_max_bytes {
            return Err(KvConnectorError::InsufficientSwapSpace {
                needed,
                available: self.swap_max_bytes.saturating_sub(used_without_seq),
            });
        }
        g.swap_used_bytes = used_without_seq + needed;
        g.swap_seqs.insert(seq_id, blocks);
        Ok(needed)
    }

    /// Restore all swapped blocks for `seq_id` sorted by `logical_block_idx` (#65).
    pub fn swap_in_sequence(&self, seq_id: u64) -> Result<Vec<SwapBlockRecord>, KvConnectorError> {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut blocks = g
            .swap_seqs
            .remove(&seq_id)
            .ok_or_else(|| KvConnectorError::NotFound(format!("swapped seq {}", seq_id)))?;
        let freed: usize = blocks.iter().map(SwapBlockRecord::total_bytes).sum();
        g.swap_used_bytes = g.swap_used_bytes.saturating_sub(freed);
        blocks.sort_by_key(|b| b.logical_block_idx);
        Ok(blocks)
    }

    /// Discard swapped blocks for an aborted/disconnected sequence (#55, #65).
    pub fn discard_swapped_sequence(&self, seq_id: u64) -> usize {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(blocks) = g.swap_seqs.remove(&seq_id) {
            let freed: usize = blocks.iter().map(SwapBlockRecord::total_bytes).sum();
            g.swap_used_bytes = g.swap_used_bytes.saturating_sub(freed);
            freed
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------------------
// #93 L3NvmeOffloadStore (4096-byte Sector-Aligned Atomic Disk Offload)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct NvmeEntryMeta {
    path: PathBuf,
}

struct L3NvmeInner {
    lru: OptArenaLru<NvmeEntryMeta>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

/// L3 NVMe/disk KV offload store (`#93`) with 4096-byte sector alignment and atomic temp+rename writes.
pub struct L3NvmeOffloadStore {
    dir: PathBuf,
    max_bytes: usize,
    next_gen: AtomicU64,
    inner: Mutex<L3NvmeInner>,
}

impl L3NvmeOffloadStore {
    pub fn new(dir: impl AsRef<Path>, max_bytes: usize) -> Result<Self, KvConnectorError> {
        let dir_path = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir_path)
            .map_err(|e| KvConnectorError::Io(format!("create NVMe dir {:?}: {}", dir_path, e)))?;

        // Sweep any stale temporary or orphaned block files left by a prior crash.
        if let Ok(entries) = std::fs::read_dir(&dir_path) {
            for ent in entries.flatten() {
                let p = ent.path();
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    if name.contains(".tmp.") || name.ends_with(".kv") {
                        let _ = std::fs::remove_file(&p);
                    }
                }
            }
        }

        Ok(Self {
            dir: dir_path,
            max_bytes,
            next_gen: AtomicU64::new(1),
            inner: Mutex::new(L3NvmeInner {
                lru: OptArenaLru::new(),
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn capacity_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn used_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lru
            .used_bytes
    }

    pub fn contains(&self, hash: &BlockHash) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .lru
            .index
            .contains_key(hash)
    }

    pub fn path_for(&self, hash: &BlockHash) -> Option<PathBuf> {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.lru
            .index
            .get(hash)
            .and_then(|&slot| g.lru.nodes[slot].value.as_ref().map(|m| m.path.clone()))
    }

    fn final_path(&self, hash: &BlockHash, gen: u64) -> PathBuf {
        self.dir.join(format!("{}_{}.kv", hash.to_hex(), gen))
    }

    pub async fn put(&self, payload: KvBlockPayload) -> Result<Vec<BlockHash>, KvConnectorError> {
        if self.max_bytes == 0 {
            return Ok(Vec::new());
        }
        if !payload.verify_checksum() {
            return Err(KvConnectorError::CorruptPayload(
                "payload checksum invalid on L3 put".to_string(),
            ));
        }

        let wire = payload.encode_wire();
        let raw_len = 16 + wire.len();
        let aligned_len = raw_len.div_ceil(NVME_SECTOR_ALIGN) * NVME_SECTOR_ALIGN;
        if aligned_len > self.max_bytes {
            return Err(KvConnectorError::CapacityExceeded {
                needed: aligned_len,
                max: self.max_bytes,
            });
        }

        let hash = payload.hash;
        let gen = self.next_gen.fetch_add(1, Ordering::Relaxed);
        let final_p = self.final_path(&hash, gen);
        let tmp_p = self
            .dir
            .join(format!("{}_{}.kv.tmp.{}", hash.to_hex(), gen, Uuid::new_v4()));

        let write_buf = {
            let mut b = Vec::with_capacity(aligned_len);
            b.extend_from_slice(NVME_FILE_MAGIC);
            b.extend_from_slice(&(wire.len() as u64).to_le_bytes());
            b.extend_from_slice(&wire);
            b.resize(aligned_len, 0u8);
            b
        };

        let tmp_clone = tmp_p.clone();
        let final_clone = final_p.clone();
        tokio::task::spawn_blocking(move || -> Result<(), KvConnectorError> {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp_clone)
                .map_err(|e| KvConnectorError::Io(format!("create {:?}: {}", tmp_clone, e)))?;
            f.write_all(&write_buf)
                .map_err(|e| KvConnectorError::Io(format!("write {:?}: {}", tmp_clone, e)))?;
            f.sync_data()
                .map_err(|e| KvConnectorError::Io(format!("sync {:?}: {}", tmp_clone, e)))?;
            drop(f);
            std::fs::rename(&tmp_clone, &final_clone).map_err(|e| {
                let _ = std::fs::remove_file(&tmp_clone);
                KvConnectorError::Io(format!(
                    "rename {:?} -> {:?}: {}",
                    tmp_clone, final_clone, e
                ))
            })?;
            Ok(())
        })
        .await
        .map_err(|e| KvConnectorError::Io(format!("L3 put join error: {}", e)))??;

        let (evicted_hashes, victim_paths) = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut ev_hashes = Vec::new();
            let mut ev_paths = Vec::new();
            if let Some((old_meta, _)) = g.lru.remove(&hash) {
                ev_paths.push(old_meta.path);
            }
            while g.lru.used_bytes + aligned_len > self.max_bytes {
                if let Some((vh, meta, _)) = g.lru.pop_lru() {
                    g.evictions += 1;
                    ev_hashes.push(vh);
                    ev_paths.push(meta.path);
                } else {
                    break;
                }
            }
            g.lru.insert_mru(
                hash,
                NvmeEntryMeta { path: final_p },
                aligned_len,
            );
            (ev_hashes, ev_paths)
        };

        if !victim_paths.is_empty() {
            let _ = tokio::task::spawn_blocking(move || {
                for vp in victim_paths {
                    let _ = std::fs::remove_file(vp);
                }
            })
            .await;
        }

        Ok(evicted_hashes)
    }

    pub async fn get(&self, hash: &BlockHash) -> Result<Option<KvBlockPayload>, KvConnectorError> {
        if self.max_bytes == 0 {
            return Ok(None);
        }
        const MAX_GET_RETRIES: usize = 32;
        let mut path = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(meta) = g.lru.peek(hash) {
                meta.path.clone()
            } else {
                g.misses += 1;
                return Ok(None);
            }
        };

        for _ in 0..=MAX_GET_RETRIES {
            let read_path = path.clone();
            let read_res = tokio::task::spawn_blocking(move || std::fs::read(&read_path))
                .await
                .map_err(|e| KvConnectorError::Io(format!("L3 read join error: {}", e)))?;

            let parsed = match read_res {
                Ok(raw) => {
                    if raw.len() < 16 || &raw[0..8] != NVME_FILE_MAGIC {
                        Err(KvConnectorError::CorruptPayload(
                            "invalid NVMe block header magic".to_string(),
                        ))
                    } else {
                        let len = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
                        if 16usize.checked_add(len).is_none_or(|end| end > raw.len()) {
                            Err(KvConnectorError::CorruptPayload(
                                "invalid NVMe payload length".to_string(),
                            ))
                        } else {
                            KvBlockPayload::decode_wire(&raw[16..16 + len])
                        }
                    }
                }
                Err(_) => Err(KvConnectorError::Io("L3 read failed".to_string())),
            };

            match parsed {
                Ok(payload) => {
                    let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(&slot) = g.lru.index.get(hash) {
                        g.lru.touch(slot);
                    }
                    g.hits += 1;
                    return Ok(Some(payload));
                }
                Err(err) => {
                    let is_corrupt = matches!(err, KvConnectorError::CorruptPayload(_));
                    let next_path = {
                        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                        match g.lru.peek(hash) {
                            Some(cur_meta) if cur_meta.path != path => Some(cur_meta.path.clone()),
                            Some(_) => {
                                // `g.lru` still points to the exact `path` that failed.
                                let _ = g.lru.remove(hash);
                                g.misses += 1;
                                None
                            }
                            None => {
                                // Entry was concurrently evicted or removed from `g.lru`.
                                g.misses += 1;
                                None
                            }
                        }
                    };
                    if let Some(newer_path) = next_path {
                        path = newer_path;
                        continue;
                    }
                    if is_corrupt {
                        let rm_path = path;
                        let _ = tokio::task::spawn_blocking(move || {
                            let _ = std::fs::remove_file(rm_path);
                        })
                        .await;
                    }
                    return Ok(None);
                }
            }
        }

        // Bounded retries exhausted under extreme concurrent overwrite churn:
        // preserve the live entry in `g.lru` without corrupting or unlinking it.
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.misses += 1;
        Ok(None)
    }

    pub async fn clear(&self) -> Result<usize, KvConnectorError> {
        let (count, paths) = {
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut paths = Vec::with_capacity(g.lru.index.len());
            for &slot in g.lru.index.values() {
                if let Some(meta) = &g.lru.nodes[slot].value {
                    paths.push(meta.path.clone());
                }
            }
            let c = g.lru.clear();
            (c, paths)
        };
        tokio::task::spawn_blocking(move || {
            for p in paths {
                let _ = std::fs::remove_file(p);
            }
        })
        .await
        .map_err(|e| KvConnectorError::Io(format!("L3 clear join error: {}", e)))?;
        Ok(count)
    }

    pub fn metrics(&self) -> (usize, usize, u64, u64, u64) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (
            g.lru.used_bytes,
            self.max_bytes,
            g.hits,
            g.misses,
            g.evictions,
        )
    }
}

// ---------------------------------------------------------------------------
// OffloadingConnector (L2 RAM + optional L3 NVMe spill/promote)
// ---------------------------------------------------------------------------

struct OffloadingInner {
    name: String,
    role: KvRole,
    l2: Arc<L2RamOffloadStore>,
    l3: Option<Arc<L3NvmeOffloadStore>>,
    registry: Arc<TransferRegistry>,
}

/// Hierarchical L2 RAM -> L3 NVMe offloading `KVConnector` (#92, #93, #94).
pub struct OffloadingConnector {
    inner: Arc<OffloadingInner>,
}

impl OffloadingConnector {
    pub fn new(
        role: KvRole,
        l2: Arc<L2RamOffloadStore>,
        l3: Option<Arc<L3NvmeOffloadStore>>,
    ) -> Self {
        Self {
            inner: Arc::new(OffloadingInner {
                name: "OffloadingConnector".to_string(),
                role,
                l2,
                l3,
                registry: Arc::new(TransferRegistry::new()),
            }),
        }
    }

    pub fn l2_store(&self) -> &Arc<L2RamOffloadStore> {
        &self.inner.l2
    }

    pub fn l3_store(&self) -> Option<&Arc<L3NvmeOffloadStore>> {
        self.inner.l3.as_ref()
    }
}

impl KVConnector for OffloadingConnector {
    fn name(&self) -> &str {
        &self.inner.name
    }

    fn role(&self) -> KvRole {
        self.inner.role
    }

    fn async_load_blocks<'a>(&'a self, req: KvLoadRequest) -> KvFuture<'a, KvTransferHandle> {
        Box::pin(async move {
            if !self.inner.role.can_read() {
                return Err(KvConnectorError::RoleViolation {
                    role: self.inner.role,
                    op: "async_load_blocks",
                });
            }
            let requested = req.blocks.len();
            let (id, slot) = self.inner.registry.register_load();
            let inner = self.inner.clone();
            tokio::spawn(async move {
                let mut loaded = Vec::with_capacity(req.blocks.len());
                let mut missing = Vec::new();
                for (hash, target_blk) in req.blocks {
                    if let Some(payload) = inner.l2.get(&hash) {
                        loaded.push((target_blk, payload));
                        continue;
                    }
                    if let Some(ref l3) = inner.l3 {
                        match l3.get(&hash).await {
                            Ok(Some(payload)) => {
                                // Promote hit back into L2 RAM; spill evicted L2 blocks if needed.
                                if inner.l2.capacity_bytes() > 0 {
                                    if let Ok(victims) = inner.l2.put(payload.clone()) {
                                        for v in victims {
                                            let _ = l3.put(v).await;
                                        }
                                    }
                                }
                                loaded.push((target_blk, payload));
                                continue;
                            }
                            Ok(None) => {}
                            Err(e) => {
                                slot.complete(KvTransferStatus::Failed, Err(e));
                                return;
                            }
                        }
                    }
                    missing.push(hash);
                }
                let status = if missing.is_empty() {
                    KvTransferStatus::Completed
                } else {
                    KvTransferStatus::Partial {
                        completed: loaded.len(),
                        failed: missing.len(),
                    }
                };
                slot.complete(status, Ok(KvLoadResult { loaded, missing }));
            });
            Ok(KvTransferHandle {
                transfer_id: id,
                connector_name: self.inner.name.clone(),
                requested_blocks: requested,
            })
        })
    }

    fn async_save_blocks<'a>(&'a self, req: KvSaveRequest) -> KvFuture<'a, KvTransferHandle> {
        Box::pin(async move {
            if !self.inner.role.can_write() {
                return Err(KvConnectorError::RoleViolation {
                    role: self.inner.role,
                    op: "async_save_blocks",
                });
            }
            let requested = req.blocks.len();
            let (id, slot) = self.inner.registry.register_save();
            let inner = self.inner.clone();
            tokio::spawn(async move {
                let mut saved_hashes = Vec::new();
                let mut skipped_hashes = Vec::new();
                let mut bytes_written = 0usize;

                for (_src_blk, payload) in req.blocks {
                    let h = payload.hash;
                    let sz = payload.total_bytes();
                    if inner.l2.capacity_bytes() > 0 {
                        match inner.l2.put(payload) {
                            Ok(victims) => {
                                saved_hashes.push(h);
                                bytes_written += sz;
                                if let Some(ref l3) = inner.l3 {
                                    for v in victims {
                                        if let Err(e) = l3.put(v).await {
                                            slot.complete(KvTransferStatus::Failed, Err(e));
                                            return;
                                        }
                                    }
                                }
                            }
                            Err(_) => skipped_hashes.push(h),
                        }
                    } else if let Some(ref l3) = inner.l3 {
                        match l3.put(payload).await {
                            Ok(_) => {
                                saved_hashes.push(h);
                                bytes_written += sz;
                            }
                            Err(_) => skipped_hashes.push(h),
                        }
                    } else {
                        skipped_hashes.push(h);
                    }
                }

                let status = if skipped_hashes.is_empty() {
                    KvTransferStatus::Completed
                } else {
                    KvTransferStatus::Partial {
                        completed: saved_hashes.len(),
                        failed: skipped_hashes.len(),
                    }
                };
                slot.complete(
                    status,
                    Ok(KvSaveResult {
                        saved_hashes,
                        skipped_hashes,
                        bytes_written,
                    }),
                );
            });
            Ok(KvTransferHandle {
                transfer_id: id,
                connector_name: self.inner.name.clone(),
                requested_blocks: requested,
            })
        })
    }

    fn poll_completions(
        &self,
        handle: &KvTransferHandle,
    ) -> Result<KvTransferStatus, KvConnectorError> {
        self.inner.registry.poll(handle.transfer_id)
    }

    fn wait_load<'a>(&'a self, handle: &KvTransferHandle) -> KvFuture<'a, KvLoadResult> {
        let id = handle.transfer_id;
        Box::pin(async move { self.inner.registry.wait_load(id).await })
    }

    fn wait_save<'a>(&'a self, handle: &KvTransferHandle) -> KvFuture<'a, KvSaveResult> {
        let id = handle.transfer_id;
        Box::pin(async move { self.inner.registry.wait_save(id).await })
    }

    fn contains_blocks<'a>(&'a self, hashes: Vec<BlockHash>) -> KvFuture<'a, Vec<bool>> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(hashes.len());
            for h in hashes {
                let present = self.inner.l2.contains(&h)
                    || self.inner.l3.as_ref().is_some_and(|l3| l3.contains(&h));
                out.push(present);
            }
            Ok(out)
        })
    }

    fn reset<'a>(&'a self) -> KvFuture<'a, ()> {
        Box::pin(async move {
            self.inner.l2.clear();
            if let Some(ref l3) = self.inner.l3 {
                l3.clear().await?;
            }
            self.inner.registry.clear();
            Ok(())
        })
    }

    fn stats(&self) -> KvConnectorStats {
        let (ram_used, ram_cap, ram_hits, ram_misses, ram_evictions) = self.inner.l2.metrics();
        let (nvme_used, nvme_cap, nvme_hits, nvme_misses, nvme_evictions) = self
            .inner
            .l3
            .as_ref()
            .map_or((0, 0, 0, 0, 0), |l3| l3.metrics());
        KvConnectorStats {
            connector_name: self.inner.name.clone(),
            role: Some(self.inner.role),
            ram_used_bytes: ram_used,
            ram_capacity_bytes: ram_cap,
            ram_hits,
            ram_evictions,
            nvme_used_bytes: nvme_used,
            nvme_capacity_bytes: nvme_cap,
            nvme_hits,
            nvme_evictions,
            swap_used_bytes: self.inner.l2.swap_used_bytes(),
            swap_capacity_bytes: self.inner.l2.swap_capacity_bytes(),
            pd_bytes_sent: 0,
            pd_bytes_recv: 0,
            misses: ram_misses + nvme_misses,
        }
    }
}

// ---------------------------------------------------------------------------
// #95 PDDisaggConnector (Loopback Hub + Framed TCP P2P Protocol `DKV1`)
// ---------------------------------------------------------------------------

/// Shared in-process P/D KV registry for zero-copy loopback disaggregation tests.
#[derive(Default)]
pub struct InProcessPdHub {
    blocks: Mutex<HashMap<BlockHash, KvBlockPayload>>,
}

impl InProcessPdHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn put(&self, payload: KvBlockPayload) -> usize {
        let len = payload.total_bytes();
        self.blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(payload.hash, payload);
        len
    }

    pub fn get(&self, hash: &BlockHash) -> Option<KvBlockPayload> {
        self.blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(hash)
            .cloned()
    }

    pub fn contains(&self, hash: &BlockHash) -> bool {
        self.blocks
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(hash)
    }

    pub fn clear(&self) {
        self.blocks.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
enum PdOp {
    Handshake = 1,
    GetBlocks = 2,
    PutBlocks = 3,
    Contains = 4,
    OkResp = 5,
    ErrResp = 6,
}

impl PdOp {
    fn from_u16(v: u16) -> Result<Self, KvConnectorError> {
        match v {
            1 => Ok(Self::Handshake),
            2 => Ok(Self::GetBlocks),
            3 => Ok(Self::PutBlocks),
            4 => Ok(Self::Contains),
            5 => Ok(Self::OkResp),
            6 => Ok(Self::ErrResp),
            other => Err(KvConnectorError::CorruptPayload(format!(
                "invalid PD frame op {}",
                other
            ))),
        }
    }
}

fn compute_pd_frame_hash(ver: u16, op: PdOp, payload: &[u8]) -> u64 {
    let mut h = XxHash64::new(0x444B_5631_5032_5021);
    h.update(&ver.to_le_bytes());
    h.update(&(op as u16).to_le_bytes());
    h.update(&(payload.len() as u32).to_le_bytes());
    h.update(payload);
    h.finish()
}

fn encode_pd_frame(op: PdOp, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + payload.len());
    out.extend_from_slice(PD_WIRE_MAGIC);
    out.extend_from_slice(&PD_WIRE_VERSION.to_le_bytes());
    out.extend_from_slice(&(op as u16).to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    let hash = compute_pd_frame_hash(PD_WIRE_VERSION, op, payload);
    out.extend_from_slice(&hash.to_le_bytes());
    out.extend_from_slice(payload);
    out
}

async fn read_pd_frame(
    stream: &mut TcpStream,
    max_frame_bytes: usize,
    timeout: Duration,
) -> Result<(PdOp, Vec<u8>), KvConnectorError> {
    let mut hdr = [0u8; 20];
    tokio::time::timeout(timeout, stream.read_exact(&mut hdr))
        .await
        .map_err(|_| KvConnectorError::Timeout("PD frame header read timed out".to_string()))?
        .map_err(|e| KvConnectorError::Transport(format!("PD header read: {}", e)))?;

    if &hdr[0..4] != PD_WIRE_MAGIC {
        return Err(KvConnectorError::CorruptPayload(
            "invalid DKV1 frame magic".to_string(),
        ));
    }
    let ver = u16::from_le_bytes(hdr[4..6].try_into().unwrap());
    if ver != PD_WIRE_VERSION {
        return Err(KvConnectorError::CorruptPayload(format!(
            "unsupported DKV1 version {}",
            ver
        )));
    }
    let op = PdOp::from_u16(u16::from_le_bytes(hdr[6..8].try_into().unwrap()))?;
    let frame_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let expected_hash = u64::from_le_bytes(hdr[12..20].try_into().unwrap());
    if frame_len > max_frame_bytes {
        return Err(KvConnectorError::CapacityExceeded {
            needed: frame_len,
            max: max_frame_bytes,
        });
    }
    let mut payload = vec![0u8; frame_len];
    if frame_len > 0 {
        tokio::time::timeout(timeout, stream.read_exact(&mut payload))
            .await
            .map_err(|_| KvConnectorError::Timeout("PD frame payload read timed out".to_string()))?
            .map_err(|e| KvConnectorError::Transport(format!("PD payload read: {}", e)))?;
    }
    let actual_hash = compute_pd_frame_hash(ver, op, &payload);
    if actual_hash != expected_hash {
        return Err(KvConnectorError::CorruptPayload(
            "DKV1 frame checksum mismatch".to_string(),
        ));
    }
    Ok((op, payload))
}

async fn write_pd_frame(
    stream: &mut TcpStream,
    op: PdOp,
    payload: &[u8],
    timeout: Duration,
) -> Result<(), KvConnectorError> {
    let frame = encode_pd_frame(op, payload);
    tokio::time::timeout(timeout, stream.write_all(&frame))
        .await
        .map_err(|_| KvConnectorError::Timeout("PD frame write timed out".to_string()))?
        .map_err(|e| KvConnectorError::Transport(format!("PD frame write: {}", e)))?;
    Ok(())
}

fn encode_hash_list(hashes: &[BlockHash]) -> Vec<u8> {
    let mut b = Vec::with_capacity(4 + hashes.len() * 33);
    b.extend_from_slice(&(hashes.len() as u32).to_le_bytes());
    for h in hashes {
        match *h {
            BlockHash::Sha256(bytes) => {
                b.push(0);
                b.extend_from_slice(&bytes);
            }
            BlockHash::Xxhash64(v) => {
                b.push(1);
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    b
}

fn decode_hash_list(buf: &[u8]) -> Result<Vec<BlockHash>, KvConnectorError> {
    if buf.len() < 4 {
        return Err(KvConnectorError::CorruptPayload(
            "truncated hash list".to_string(),
        ));
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let mut cur = 4usize;
    let mut out = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        if cur >= buf.len() {
            return Err(KvConnectorError::CorruptPayload(
                "truncated hash item".to_string(),
            ));
        }
        let kind = buf[cur];
        cur += 1;
        match kind {
            0 => {
                if cur + 32 > buf.len() {
                    return Err(KvConnectorError::CorruptPayload(
                        "truncated sha256 hash".to_string(),
                    ));
                }
                let arr: [u8; 32] = buf[cur..cur + 32].try_into().unwrap();
                cur += 32;
                out.push(BlockHash::Sha256(arr));
            }
            1 => {
                if cur + 8 > buf.len() {
                    return Err(KvConnectorError::CorruptPayload(
                        "truncated xxhash64".to_string(),
                    ));
                }
                let v = u64::from_le_bytes(buf[cur..cur + 8].try_into().unwrap());
                cur += 8;
                out.push(BlockHash::Xxhash64(v));
            }
            other => {
                return Err(KvConnectorError::CorruptPayload(format!(
                    "invalid hash tag {}",
                    other
                )));
            }
        }
    }
    Ok(out)
}

fn encode_payload_list(payloads: &[KvBlockPayload]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&(payloads.len() as u32).to_le_bytes());
    for p in payloads {
        let w = p.encode_wire();
        b.extend_from_slice(&(w.len() as u32).to_le_bytes());
        b.extend_from_slice(&w);
    }
    b
}

fn decode_payload_list(buf: &[u8]) -> Result<Vec<KvBlockPayload>, KvConnectorError> {
    if buf.len() < 4 {
        return Err(KvConnectorError::CorruptPayload(
            "truncated payload list".to_string(),
        ));
    }
    let count = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
    let mut cur = 4usize;
    let mut out = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        if cur + 4 > buf.len() {
            return Err(KvConnectorError::CorruptPayload(
                "truncated payload len".to_string(),
            ));
        }
        let len = u32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap()) as usize;
        cur += 4;
        if cur.checked_add(len).is_none_or(|end| end > buf.len()) {
            return Err(KvConnectorError::CorruptPayload(
                "truncated payload body".to_string(),
            ));
        }
        out.push(KvBlockPayload::decode_wire(&buf[cur..cur + len])?);
        cur += len;
    }
    Ok(out)
}

#[derive(Clone)]
pub enum PdTransportMode {
    Loopback(Arc<InProcessPdHub>),
    TcpP2p,
}

struct PdInner {
    name: String,
    role: KvRole,
    rank: usize,
    parallel_size: usize,
    peer_endpoints: Vec<String>,
    local_store: Arc<InProcessPdHub>,
    mode: PdTransportMode,
    max_frame_bytes: usize,
    io_timeout: Duration,
    registry: Arc<TransferRegistry>,
    bytes_sent: AtomicU64,
    bytes_recv: AtomicU64,
    misses: AtomicU64,
    cancel: CancellationToken,
}

/// Prefill-Decode disaggregation `KVConnector` supporting `P2pConnector`, `NixlConnector`,
/// and `MooncakeConnector` over `Loopback` or framed `DKV1` `TcpP2p` (#94, #95).
pub struct PDDisaggConnector {
    inner: Arc<PdInner>,
}

impl Drop for PDDisaggConnector {
    fn drop(&mut self) {
        self.inner.cancel.cancel();
    }
}

impl PDDisaggConnector {
    pub fn from_transfer_config(
        cfg: &KvTransferConfig,
        loopback_hub: Option<Arc<InProcessPdHub>>,
    ) -> Result<Self, KvConnectorError> {
        let name = cfg
            .kv_connector
            .clone()
            .unwrap_or_else(|| "P2pConnector".to_string());
        if !matches!(
            name.as_str(),
            "P2pConnector" | "NixlConnector" | "MooncakeConnector"
        ) {
            return Err(KvConnectorError::InvalidConfig(format!(
                "unsupported P/D connector '{}'",
                name
            )));
        }
        let role = KvRole::parse(cfg.kv_role.as_deref())?;
        let rank = cfg.kv_rank.unwrap_or(0);
        let parallel_size = cfg.kv_parallel_size.unwrap_or(1);

        let mut peer_endpoints = Vec::new();
        let mut max_frame_bytes = DEFAULT_PD_MAX_FRAME_BYTES;
        let mut timeout_ms = DEFAULT_PD_TIMEOUT_MS;
        let mut force_loopback = loopback_hub.is_some();

        if let Some(extra) = &cfg.kv_connector_extra_config {
            if let Some(obj) = extra.as_object() {
                if let Some(pa) = obj.get("peer_addr").and_then(|v| v.as_str()) {
                    peer_endpoints.push(pa.to_string());
                }
                if let Some(arr) = obj.get("peer_endpoints").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            peer_endpoints.push(s.to_string());
                        }
                    }
                }
                if let Some(mf) = obj.get("max_frame_bytes").and_then(|v| v.as_u64()) {
                    max_frame_bytes = (mf as usize).max(1024);
                }
                if let Some(tm) = obj.get("timeout_ms").and_then(|v| v.as_u64()) {
                    timeout_ms = tm.max(50);
                }
                if let Some(tr) = obj.get("transport").and_then(|v| v.as_str()) {
                    if tr.eq_ignore_ascii_case("loopback") {
                        force_loopback = true;
                    } else if tr.eq_ignore_ascii_case("tcp") {
                        force_loopback = false;
                    }
                }
            }
        }
        if peer_endpoints.is_empty() {
            if let (Some(ip), Some(port)) = (&cfg.kv_ip, cfg.kv_port) {
                peer_endpoints.push(format!("{}:{}", ip, port));
            }
        }

        let hub = loopback_hub.unwrap_or_else(|| Arc::new(InProcessPdHub::new()));
        let mode = if force_loopback || peer_endpoints.is_empty() {
            PdTransportMode::Loopback(hub.clone())
        } else {
            PdTransportMode::TcpP2p
        };

        Ok(Self {
            inner: Arc::new(PdInner {
                name,
                role,
                rank,
                parallel_size,
                peer_endpoints,
                local_store: hub,
                mode,
                max_frame_bytes,
                io_timeout: Duration::from_millis(timeout_ms),
                registry: Arc::new(TransferRegistry::new()),
                bytes_sent: AtomicU64::new(0),
                bytes_recv: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                cancel: CancellationToken::new(),
            }),
        })
    }

    /// Start the framed `DKV1` TCP listener on `bind_addr` (supports `"127.0.0.1:0"`).
    pub async fn start_server(&self, bind_addr: &str) -> Result<SocketAddr, KvConnectorError> {
        let listener = TcpListener::bind(bind_addr)
            .await
            .map_err(|e| KvConnectorError::Transport(format!("bind {}: {}", bind_addr, e)))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| KvConnectorError::Transport(format!("local_addr: {}", e)))?;

        let inner = self.inner.clone();
        let cancel = self.inner.cancel.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    accept_res = listener.accept() => {
                        let Ok((mut stream, _)) = accept_res else {
                            break;
                        };
                        let inner_conn = inner.clone();
                        tokio::spawn(async move {
                            let _ = Self::handle_peer_connection(&inner_conn, &mut stream).await;
                        });
                    }
                }
            }
        });

        Ok(local_addr)
    }

    pub fn shutdown(&self) {
        self.inner.cancel.cancel();
    }

    async fn handle_peer_connection(
        inner: &Arc<PdInner>,
        stream: &mut TcpStream,
    ) -> Result<(), KvConnectorError> {
        loop {
            let (op, payload) =
                match read_pd_frame(stream, inner.max_frame_bytes, inner.io_timeout).await {
                    Ok(v) => v,
                    Err(KvConnectorError::Transport(_)) => return Ok(()),
                    Err(e) => {
                        let _ = write_pd_frame(
                            stream,
                            PdOp::ErrResp,
                            e.to_string().as_bytes(),
                            inner.io_timeout,
                        )
                        .await;
                        return Err(e);
                    }
                };
            match op {
                PdOp::Handshake => {
                    let mut ack = Vec::with_capacity(8);
                    ack.extend_from_slice(&(inner.rank as u32).to_le_bytes());
                    ack.extend_from_slice(&(inner.parallel_size as u32).to_le_bytes());
                    write_pd_frame(stream, PdOp::OkResp, &ack, inner.io_timeout).await?;
                }
                PdOp::GetBlocks => {
                    let hashes = decode_hash_list(&payload)?;
                    let mut found = Vec::new();
                    for h in hashes {
                        if let Some(p) = inner.local_store.get(&h) {
                            inner
                                .bytes_sent
                                .fetch_add(p.total_bytes() as u64, Ordering::Relaxed);
                            found.push(p);
                        }
                    }
                    let encoded = encode_payload_list(&found);
                    write_pd_frame(stream, PdOp::OkResp, &encoded, inner.io_timeout).await?;
                }
                PdOp::PutBlocks => {
                    let payloads = decode_payload_list(&payload)?;
                    for p in payloads {
                        let sz = inner.local_store.put(p);
                        inner.bytes_recv.fetch_add(sz as u64, Ordering::Relaxed);
                    }
                    write_pd_frame(stream, PdOp::OkResp, &[], inner.io_timeout).await?;
                }
                PdOp::Contains => {
                    let hashes = decode_hash_list(&payload)?;
                    let flags: Vec<u8> = hashes
                        .iter()
                        .map(|h| if inner.local_store.contains(h) { 1 } else { 0 })
                        .collect();
                    write_pd_frame(stream, PdOp::OkResp, &flags, inner.io_timeout).await?;
                }
                PdOp::OkResp | PdOp::ErrResp => {
                    return Err(KvConnectorError::Transport(
                        "unexpected response frame on server".to_string(),
                    ));
                }
            }
        }
    }

    async fn tcp_rpc(
        inner: &PdInner,
        peer: &str,
        op: PdOp,
        req_payload: &[u8],
    ) -> Result<Vec<u8>, KvConnectorError> {
        let mut stream = tokio::time::timeout(inner.io_timeout, TcpStream::connect(peer))
            .await
            .map_err(|_| KvConnectorError::Timeout(format!("connect {} timed out", peer)))?
            .map_err(|e| KvConnectorError::Transport(format!("connect {}: {}", peer, e)))?;

        // Handshake
        let mut hs = Vec::with_capacity(8);
        hs.extend_from_slice(&(inner.rank as u32).to_le_bytes());
        hs.extend_from_slice(&(inner.parallel_size as u32).to_le_bytes());
        write_pd_frame(&mut stream, PdOp::Handshake, &hs, inner.io_timeout).await?;
        let (hs_op, _) = read_pd_frame(&mut stream, inner.max_frame_bytes, inner.io_timeout).await?;
        if hs_op != PdOp::OkResp {
            return Err(KvConnectorError::Transport(
                "PD handshake rejected by peer".to_string(),
            ));
        }

        // Request
        write_pd_frame(&mut stream, op, req_payload, inner.io_timeout).await?;
        let (resp_op, resp_body) =
            read_pd_frame(&mut stream, inner.max_frame_bytes, inner.io_timeout).await?;
        match resp_op {
            PdOp::OkResp => Ok(resp_body),
            PdOp::ErrResp => Err(KvConnectorError::Transport(
                String::from_utf8_lossy(&resp_body).into_owned(),
            )),
            _ => Err(KvConnectorError::CorruptPayload(
                "unexpected DKV1 response opcode".to_string(),
            )),
        }
    }
}

impl KVConnector for PDDisaggConnector {
    fn name(&self) -> &str {
        &self.inner.name
    }

    fn role(&self) -> KvRole {
        self.inner.role
    }

    fn async_load_blocks<'a>(&'a self, req: KvLoadRequest) -> KvFuture<'a, KvTransferHandle> {
        Box::pin(async move {
            if self.inner.role == KvRole::KvProducer {
                return Err(KvConnectorError::RoleViolation {
                    role: self.inner.role,
                    op: "async_load_blocks",
                });
            }
            let requested = req.blocks.len();
            let (id, slot) = self.inner.registry.register_load();
            if self.inner.role == KvRole::KvNone {
                let missing = req.blocks.into_iter().map(|(h, _)| h).collect();
                slot.complete(
                    KvTransferStatus::Completed,
                    Ok(KvLoadResult {
                        loaded: Vec::new(),
                        missing,
                    }),
                );
                return Ok(KvTransferHandle {
                    transfer_id: id,
                    connector_name: self.inner.name.clone(),
                    requested_blocks: requested,
                });
            }

            let inner = self.inner.clone();
            tokio::spawn(async move {
                let mut loaded = Vec::new();
                let mut remaining: Vec<(BlockHash, u32)> = Vec::new();
                for (h, target) in req.blocks {
                    if let Some(p) = inner.local_store.get(&h) {
                        inner
                            .bytes_recv
                            .fetch_add(p.total_bytes() as u64, Ordering::Relaxed);
                        loaded.push((target, p));
                    } else {
                        remaining.push((h, target));
                    }
                }

                if !remaining.is_empty() {
                    if let PdTransportMode::TcpP2p = &inner.mode {
                        for peer in &inner.peer_endpoints {
                            if remaining.is_empty() {
                                break;
                            }
                            let mut seen = HashSet::new();
                            let ask_hashes: Vec<BlockHash> = remaining
                                .iter()
                                .map(|(h, _)| *h)
                                .filter(|h| seen.insert(*h))
                                .collect();
                            let req_buf = encode_hash_list(&ask_hashes);
                            match Self::tcp_rpc(&inner, peer, PdOp::GetBlocks, &req_buf).await {
                                Ok(resp) => match decode_payload_list(&resp) {
                                    Ok(got) => {
                                        let got_map: HashMap<BlockHash, KvBlockPayload> =
                                            got.into_iter().map(|p| (p.hash, p)).collect();
                                        let mut still_missing = Vec::new();
                                        for (h, target) in remaining {
                                            if let Some(p) = got_map.get(&h).cloned() {
                                                inner.bytes_recv.fetch_add(
                                                    p.total_bytes() as u64,
                                                    Ordering::Relaxed,
                                                );
                                                loaded.push((target, p));
                                            } else {
                                                still_missing.push((h, target));
                                            }
                                        }
                                        remaining = still_missing;
                                    }
                                    Err(e) => {
                                        slot.complete(KvTransferStatus::Failed, Err(e));
                                        return;
                                    }
                                },
                                Err(e) => {
                                    slot.complete(KvTransferStatus::Failed, Err(e));
                                    return;
                                }
                            }
                        }
                    }
                }

                let missing: Vec<BlockHash> = remaining.into_iter().map(|(h, _)| h).collect();
                inner
                    .misses
                    .fetch_add(missing.len() as u64, Ordering::Relaxed);
                let status = if missing.is_empty() {
                    KvTransferStatus::Completed
                } else {
                    KvTransferStatus::Partial {
                        completed: loaded.len(),
                        failed: missing.len(),
                    }
                };
                slot.complete(status, Ok(KvLoadResult { loaded, missing }));
            });

            Ok(KvTransferHandle {
                transfer_id: id,
                connector_name: self.inner.name.clone(),
                requested_blocks: requested,
            })
        })
    }

    fn async_save_blocks<'a>(&'a self, req: KvSaveRequest) -> KvFuture<'a, KvTransferHandle> {
        Box::pin(async move {
            if self.inner.role == KvRole::KvConsumer {
                return Err(KvConnectorError::RoleViolation {
                    role: self.inner.role,
                    op: "async_save_blocks",
                });
            }
            let requested = req.blocks.len();
            let (id, slot) = self.inner.registry.register_save();
            if self.inner.role == KvRole::KvNone {
                let skipped_hashes = req.blocks.into_iter().map(|(_, p)| p.hash).collect();
                slot.complete(
                    KvTransferStatus::Completed,
                    Ok(KvSaveResult {
                        saved_hashes: Vec::new(),
                        skipped_hashes,
                        bytes_written: 0,
                    }),
                );
                return Ok(KvTransferHandle {
                    transfer_id: id,
                    connector_name: self.inner.name.clone(),
                    requested_blocks: requested,
                });
            }

            let inner = self.inner.clone();
            tokio::spawn(async move {
                let mut saved_hashes = Vec::with_capacity(req.blocks.len());
                let mut payloads = Vec::with_capacity(req.blocks.len());
                let mut bytes_written = 0usize;
                for (_, p) in req.blocks {
                    if !p.verify_checksum() {
                        slot.complete(
                            KvTransferStatus::Failed,
                            Err(KvConnectorError::CorruptPayload(
                                "invalid payload checksum on PD save".to_string(),
                            )),
                        );
                        return;
                    }
                    saved_hashes.push(p.hash);
                    bytes_written += inner.local_store.put(p.clone());
                    payloads.push(p);
                }
                inner
                    .bytes_sent
                    .fetch_add(bytes_written as u64, Ordering::Relaxed);

                // In TcpP2p mode with configured peer endpoints on a producer/both, optionally push if requested;
                // consumer pull via GetBlocks is always supported from local_store.
                let _ = payloads;
                slot.complete(
                    KvTransferStatus::Completed,
                    Ok(KvSaveResult {
                        saved_hashes,
                        skipped_hashes: Vec::new(),
                        bytes_written,
                    }),
                );
            });

            Ok(KvTransferHandle {
                transfer_id: id,
                connector_name: self.inner.name.clone(),
                requested_blocks: requested,
            })
        })
    }

    fn poll_completions(
        &self,
        handle: &KvTransferHandle,
    ) -> Result<KvTransferStatus, KvConnectorError> {
        self.inner.registry.poll(handle.transfer_id)
    }

    fn wait_load<'a>(&'a self, handle: &KvTransferHandle) -> KvFuture<'a, KvLoadResult> {
        let id = handle.transfer_id;
        Box::pin(async move { self.inner.registry.wait_load(id).await })
    }

    fn wait_save<'a>(&'a self, handle: &KvTransferHandle) -> KvFuture<'a, KvSaveResult> {
        let id = handle.transfer_id;
        Box::pin(async move { self.inner.registry.wait_save(id).await })
    }

    fn contains_blocks<'a>(&'a self, hashes: Vec<BlockHash>) -> KvFuture<'a, Vec<bool>> {
        Box::pin(async move {
            let mut present: Vec<bool> = hashes
                .iter()
                .map(|h| self.inner.local_store.contains(h))
                .collect();
            if let PdTransportMode::TcpP2p = &self.inner.mode {
                let missing_indices: Vec<usize> = present
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| !**p)
                    .map(|(i, _)| i)
                    .collect();
                if !missing_indices.is_empty() {
                    let query: Vec<BlockHash> = missing_indices.iter().map(|&i| hashes[i]).collect();
                    let buf = encode_hash_list(&query);
                    for peer in &self.inner.peer_endpoints {
                        if let Ok(resp) =
                            Self::tcp_rpc(&self.inner, peer, PdOp::Contains, &buf).await
                        {
                            for (pos, &idx) in missing_indices.iter().enumerate() {
                                if resp.get(pos).copied() == Some(1) {
                                    present[idx] = true;
                                }
                            }
                        }
                    }
                }
            }
            Ok(present)
        })
    }

    fn reset<'a>(&'a self) -> KvFuture<'a, ()> {
        Box::pin(async move {
            self.inner.local_store.clear();
            self.inner.registry.clear();
            Ok(())
        })
    }

    fn stats(&self) -> KvConnectorStats {
        KvConnectorStats {
            connector_name: self.inner.name.clone(),
            role: Some(self.inner.role),
            pd_bytes_sent: self.inner.bytes_sent.load(Ordering::Relaxed),
            pd_bytes_recv: self.inner.bytes_recv.load(Ordering::Relaxed),
            misses: self.inner.misses.load(Ordering::Relaxed),
            ..Default::default()
        }
    }
}

// ---------------------------------------------------------------------------
// CompositeKVConnector & Factory
// ---------------------------------------------------------------------------

struct CompositeInner {
    name: String,
    role: KvRole,
    children: Vec<Arc<dyn KVConnector>>,
    registry: Arc<TransferRegistry>,
}

/// Composes multiple `KVConnector` backends (e.g., `PDDisaggConnector` + `OffloadingConnector`) (#94, #95).
pub struct CompositeKVConnector {
    inner: Arc<CompositeInner>,
}

impl CompositeKVConnector {
    pub fn new(children: Vec<Arc<dyn KVConnector>>) -> Result<Self, KvConnectorError> {
        if children.is_empty() {
            return Err(KvConnectorError::InvalidConfig(
                "CompositeKVConnector requires at least one child connector".to_string(),
            ));
        }
        let can_read = children.iter().any(|c| c.role().can_read());
        let can_write = children.iter().any(|c| c.role().can_write());
        let role = match (can_read, can_write) {
            (true, true) => KvRole::KvBoth,
            (true, false) => KvRole::KvConsumer,
            (false, true) => KvRole::KvProducer,
            (false, false) => KvRole::KvNone,
        };
        Ok(Self {
            inner: Arc::new(CompositeInner {
                name: "CompositeConnector".to_string(),
                role,
                children,
                registry: Arc::new(TransferRegistry::new()),
            }),
        })
    }
}

impl KVConnector for CompositeKVConnector {
    fn name(&self) -> &str {
        &self.inner.name
    }

    fn role(&self) -> KvRole {
        self.inner.role
    }

    fn async_load_blocks<'a>(&'a self, req: KvLoadRequest) -> KvFuture<'a, KvTransferHandle> {
        Box::pin(async move {
            let requested = req.blocks.len();
            let (id, slot) = self.inner.registry.register_load();
            let inner = self.inner.clone();
            tokio::spawn(async move {
                let mut loaded = Vec::new();
                let mut pending = req.blocks;
                for child in &inner.children {
                    if pending.is_empty() {
                        break;
                    }
                    if !child.role().can_read() {
                        continue;
                    }
                    let sub_req = KvLoadRequest {
                        req_id: req.req_id.clone(),
                        blocks: pending.clone(),
                        cache_salt: req.cache_salt.clone(),
                    };
                    let handle = match child.async_load_blocks(sub_req).await {
                        Ok(h) => h,
                        Err(e) => {
                            slot.complete(KvTransferStatus::Failed, Err(e));
                            return;
                        }
                    };
                    let res = match child.wait_load(&handle).await {
                        Ok(r) => r,
                        Err(e) => {
                            slot.complete(KvTransferStatus::Failed, Err(e));
                            return;
                        }
                    };
                    let mut loaded_hashes = std::collections::HashSet::new();
                    for (tgt, p) in res.loaded {
                        loaded_hashes.insert(p.hash);
                        loaded.push((tgt, p));
                    }
                    pending.retain(|(h, _)| !loaded_hashes.contains(h));
                }
                let missing: Vec<BlockHash> = pending.into_iter().map(|(h, _)| h).collect();
                let status = if missing.is_empty() {
                    KvTransferStatus::Completed
                } else {
                    KvTransferStatus::Partial {
                        completed: loaded.len(),
                        failed: missing.len(),
                    }
                };
                slot.complete(status, Ok(KvLoadResult { loaded, missing }));
            });
            Ok(KvTransferHandle {
                transfer_id: id,
                connector_name: self.inner.name.clone(),
                requested_blocks: requested,
            })
        })
    }

    fn async_save_blocks<'a>(&'a self, req: KvSaveRequest) -> KvFuture<'a, KvTransferHandle> {
        Box::pin(async move {
            let requested = req.blocks.len();
            let (id, slot) = self.inner.registry.register_save();
            let inner = self.inner.clone();
            tokio::spawn(async move {
                let mut saved_set = HashSet::new();
                let mut saved_any = Vec::new();
                let mut raw_skipped = Vec::new();
                let mut bytes_written = 0usize;
                let mut had_writable_child = false;
                for child in &inner.children {
                    if !child.role().can_write() {
                        continue;
                    }
                    had_writable_child = true;
                    let handle = match child.async_save_blocks(req.clone()).await {
                        Ok(h) => h,
                        Err(e) => {
                            slot.complete(KvTransferStatus::Failed, Err(e));
                            return;
                        }
                    };
                    match child.wait_save(&handle).await {
                        Ok(r) => {
                            for h in r.saved_hashes {
                                if saved_set.insert(h) {
                                    saved_any.push(h);
                                }
                            }
                            raw_skipped.extend(r.skipped_hashes);
                            bytes_written = bytes_written.max(r.bytes_written);
                        }
                        Err(e) => {
                            slot.complete(KvTransferStatus::Failed, Err(e));
                            return;
                        }
                    }
                }
                let mut skipped_seen = HashSet::new();
                let mut skipped_any = Vec::new();
                if had_writable_child {
                    for h in raw_skipped {
                        if !saved_set.contains(&h) && skipped_seen.insert(h) {
                            skipped_any.push(h);
                        }
                    }
                } else {
                    for (_, p) in &req.blocks {
                        if skipped_seen.insert(p.hash) {
                            skipped_any.push(p.hash);
                        }
                    }
                }
                let all_req_saved = req.blocks.iter().all(|(_, p)| saved_set.contains(&p.hash));
                let status = if skipped_any.is_empty() && all_req_saved {
                    KvTransferStatus::Completed
                } else {
                    KvTransferStatus::Partial {
                        completed: saved_any.len(),
                        failed: skipped_any.len(),
                    }
                };
                slot.complete(
                    status,
                    Ok(KvSaveResult {
                        saved_hashes: saved_any,
                        skipped_hashes: skipped_any,
                        bytes_written,
                    }),
                );
            });
            Ok(KvTransferHandle {
                transfer_id: id,
                connector_name: self.inner.name.clone(),
                requested_blocks: requested,
            })
        })
    }

    fn poll_completions(
        &self,
        handle: &KvTransferHandle,
    ) -> Result<KvTransferStatus, KvConnectorError> {
        self.inner.registry.poll(handle.transfer_id)
    }

    fn wait_load<'a>(&'a self, handle: &KvTransferHandle) -> KvFuture<'a, KvLoadResult> {
        let id = handle.transfer_id;
        Box::pin(async move { self.inner.registry.wait_load(id).await })
    }

    fn wait_save<'a>(&'a self, handle: &KvTransferHandle) -> KvFuture<'a, KvSaveResult> {
        let id = handle.transfer_id;
        Box::pin(async move { self.inner.registry.wait_save(id).await })
    }

    fn contains_blocks<'a>(&'a self, hashes: Vec<BlockHash>) -> KvFuture<'a, Vec<bool>> {
        Box::pin(async move {
            let mut acc = vec![false; hashes.len()];
            for child in &self.inner.children {
                let res = child.contains_blocks(hashes.clone()).await?;
                for (i, b) in res.into_iter().enumerate() {
                    acc[i] |= b;
                }
            }
            Ok(acc)
        })
    }

    fn reset<'a>(&'a self) -> KvFuture<'a, ()> {
        Box::pin(async move {
            for child in &self.inner.children {
                child.reset().await?;
            }
            self.inner.registry.clear();
            Ok(())
        })
    }

    fn stats(&self) -> KvConnectorStats {
        let mut agg = KvConnectorStats {
            connector_name: self.inner.name.clone(),
            role: Some(self.inner.role),
            ..Default::default()
        };
        for c in &self.inner.children {
            let s = c.stats();
            agg.ram_used_bytes += s.ram_used_bytes;
            agg.ram_capacity_bytes += s.ram_capacity_bytes;
            agg.ram_hits += s.ram_hits;
            agg.ram_evictions += s.ram_evictions;
            agg.nvme_used_bytes += s.nvme_used_bytes;
            agg.nvme_capacity_bytes += s.nvme_capacity_bytes;
            agg.nvme_hits += s.nvme_hits;
            agg.nvme_evictions += s.nvme_evictions;
            agg.swap_used_bytes += s.swap_used_bytes;
            agg.swap_capacity_bytes += s.swap_capacity_bytes;
            agg.pd_bytes_sent += s.pd_bytes_sent;
            agg.pd_bytes_recv += s.pd_bytes_recv;
            agg.misses += s.misses;
        }
        agg
    }
}

/// Build an active `KVConnector` from startup `Config` (#92-#95).
pub async fn build_kv_connector(
    cfg: &Config,
) -> Result<Option<Arc<dyn KVConnector>>, KvConnectorError> {
    let l2_enabled = cfg.kv_offloading_size > 0;
    let l3_enabled = cfg.kv_offloading_nvme_size > 0;

    if !l2_enabled && !l3_enabled && cfg.kv_transfer_config.is_none() {
        return Ok(None);
    }

    let l2 = Arc::new(L2RamOffloadStore::from_config(cfg));
    let l3 = if l3_enabled {
        let dir = cfg
            .kv_offloading_dir
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                KvConnectorError::InvalidConfig(
                    "--kv-offloading-nvme-size > 0 requires --kv-offloading-dir".to_string(),
                )
            })?;
        Some(Arc::new(L3NvmeOffloadStore::new(
            dir,
            cfg.kv_offloading_nvme_size.saturating_mul(1024 * 1024),
        )?))
    } else {
        None
    };

    let offload: Option<Arc<dyn KVConnector>> = if l2_enabled || l3.is_some() {
        Some(Arc::new(OffloadingConnector::new(
            KvRole::KvBoth,
            l2.clone(),
            l3.clone(),
        )))
    } else {
        None
    };

    let Some(raw_tc) = cfg.kv_transfer_config.as_deref() else {
        return Ok(offload);
    };

    let tc = KvTransferConfig::parse_and_validate(raw_tc)
        .map_err(KvConnectorError::InvalidConfig)?;
    let role = KvRole::parse(tc.kv_role.as_deref())?;
    let conn_name = tc
        .kv_connector
        .as_deref()
        .unwrap_or("OffloadingConnector");

    match conn_name {
        "OffloadingConnector" => Ok(Some(Arc::new(OffloadingConnector::new(role, l2, l3)))),
        "P2pConnector" | "NixlConnector" | "MooncakeConnector" => {
            let pd: Arc<dyn KVConnector> =
                Arc::new(PDDisaggConnector::from_transfer_config(&tc, None)?);
            if let Some(off) = offload {
                Ok(Some(Arc::new(CompositeKVConnector::new(vec![pd, off])?)))
            } else {
                Ok(Some(pd))
            }
        }
        "CompositeConnector" => {
            let mut children: Vec<Arc<dyn KVConnector>> = Vec::new();
            let mut pd_tc = tc.clone();
            pd_tc.kv_connector = Some("P2pConnector".to_string());
            children.push(Arc::new(PDDisaggConnector::from_transfer_config(
                &pd_tc, None,
            )?));
            if let Some(off) = offload {
                children.push(off);
            }
            Ok(Some(Arc::new(CompositeKVConnector::new(children)?)))
        }
        other => Err(KvConnectorError::InvalidConfig(format!(
            "unsupported kv_connector '{}'",
            other
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling_engine::paged_kv::sha256_bytes;

    fn make_payload(seed: u8, len: usize) -> KvBlockPayload {
        let hash = BlockHash::Sha256(sha256_bytes(&[seed; 16]));
        let kv = Bytes::from(vec![seed; len]);
        KvBlockPayload::new(hash, 16, KvCacheDtype::Bf16, 48, kv, None, None)
    }

    #[test]
    fn test_l2_ram_lru_eviction_and_isolated_swap_partition() {
        // 300 bytes capacity -> fits ~2 payloads of ~164 bytes? Make exact sizes: 64 + 36 = 100 bytes each.
        let p1 = make_payload(1, 36); // total_bytes = 100
        let p2 = make_payload(2, 36); // total_bytes = 100
        let p3 = make_payload(3, 36); // total_bytes = 100
        let store = L2RamOffloadStore::new(220, 200);

        assert!(store.put(p1.clone()).unwrap().is_empty());
        assert!(store.put(p2.clone()).unwrap().is_empty());
        // Touch p1 so p2 becomes LRU!
        assert_eq!(store.get(&p1.hash).unwrap().hash, p1.hash);

        // Preempt a sequence into isolated swap partition (#65)
        let swapped = store
            .swap_out_sequence(
                42,
                vec![
                    SwapBlockRecord {
                        logical_block_idx: 1,
                        prev_hbm_block_id: 9,
                        kv_bytes: Bytes::from(vec![7u8; 64]),
                        conv_state: Some(Bytes::from(vec![8u8; 16])),
                        dspark_kv_bytes: None,
                    },
                    SwapBlockRecord {
                        logical_block_idx: 0,
                        prev_hbm_block_id: 4,
                        kv_bytes: Bytes::from(vec![6u8; 64]),
                        conv_state: None,
                        dspark_kv_bytes: None,
                    },
                ],
            )
            .unwrap();
        assert_eq!(swapped, 144);
        assert_eq!(store.swap_used_bytes(), 144);

        // Exceeding swap quota fails atomically
        let err = store.swap_out_sequence(
            99,
            vec![SwapBlockRecord {
                logical_block_idx: 0,
                prev_hbm_block_id: 1,
                kv_bytes: Bytes::from(vec![1u8; 100]),
                conv_state: None,
                dspark_kv_bytes: None,
            }],
        );
        assert!(matches!(err, Err(KvConnectorError::InsufficientSwapSpace { .. })));

        // Churn L2 prefix LRU -> evicts p2 (not p1!), and MUST NEVER touch swapped seq 42!
        let evicted = store.put(p3.clone()).unwrap();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].hash, p2.hash);
        assert!(store.get(&p1.hash).is_some());
        assert!(store.get(&p2.hash).is_none());

        // Swap in restores sorted by logical_block_idx
        let restored = store.swap_in_sequence(42).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[0].logical_block_idx, 0);
        assert_eq!(restored[1].logical_block_idx, 1);
        assert_eq!(store.swap_used_bytes(), 0);

        // Disabled mode (max_bytes = 0) and oversized block error
        let disabled = L2RamOffloadStore::new(0, 0);
        assert!(disabled.put(p1.clone()).unwrap().is_empty());
        assert!(disabled.get(&p1.hash).is_none());
        let tiny = L2RamOffloadStore::new(50, 0);
        assert!(matches!(
            tiny.put(p1),
            Err(KvConnectorError::CapacityExceeded { .. })
        ));
    }

    #[tokio::test]
    async fn test_l3_nvme_sector_alignment_stale_tmp_and_corruption() {
        let tmp_dir = std::env::temp_dir().join(format!("spark_plug-l3-test-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        // Plant stale .tmp. file from simulated crash
        let stale = tmp_dir.join("deadbeef.kv.tmp.12345");
        std::fs::write(&stale, b"stale").unwrap();

        let store = L3NvmeOffloadStore::new(&tmp_dir, 8192).unwrap();
        assert!(!stale.exists(), "stale tmp file must be swept on init");

        let p1 = make_payload(10, 512);
        let p2 = make_payload(11, 512);
        let p3 = make_payload(12, 512);
        assert!(store.put(p1.clone()).await.unwrap().is_empty());

        // Check 4096-byte sector alignment on disk
        let fpath = store.path_for(&p1.hash).expect("p1 path on disk");
        let meta = std::fs::metadata(&fpath).unwrap();
        assert_eq!(meta.len() % NVME_SECTOR_ALIGN as u64, 0);
        assert_eq!(meta.len(), 4096);

        assert!(store.put(p2.clone()).await.unwrap().is_empty());
        // Touch p1 -> p2 is LRU
        assert_eq!(store.get(&p1.hash).await.unwrap().unwrap().kv_bytes, p1.kv_bytes);

        // Inserting p3 evicts p2 to stay within 8192 B budget
        let evicted = store.put(p3.clone()).await.unwrap();
        assert_eq!(evicted, vec![p2.hash]);
        assert!(store.get(&p2.hash).await.unwrap().is_none());

        // Corrupt p1 on disk -> graceful Ok(None) & entry removed
        let mut raw = std::fs::read(&fpath).unwrap();
        raw[24] ^= 0xFF;
        std::fs::write(&fpath, &raw).unwrap();
        assert!(store.get(&p1.hash).await.unwrap().is_none());

        store.clear().await.unwrap();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn test_offloading_connector_l2_l3_spill_and_promote() {
        let tmp_dir = std::env::temp_dir().join(format!("spark_plug-offload-test-{}", Uuid::new_v4()));
        let l2 = Arc::new(L2RamOffloadStore::new(150, 1024));
        let l3 = Arc::new(L3NvmeOffloadStore::new(&tmp_dir, 16384).unwrap());
        let conn = OffloadingConnector::new(KvRole::KvBoth, l2.clone(), Some(l3.clone()));

        let p1 = make_payload(21, 40); // 104 bytes -> fits 1 in L2 (150B), second spills p1 to L3!
        let p2 = make_payload(22, 40);

        let h1 = conn
            .async_save_blocks(KvSaveRequest {
                req_id: "r1".into(),
                blocks: vec![(0, p1.clone()), (1, p2.clone())],
            })
            .await
            .unwrap();
        let sr1 = conn.wait_save(&h1).await.unwrap();
        assert_eq!(sr1.saved_hashes.len(), 2);
        assert_eq!(
            conn.poll_completions(&h1).unwrap(),
            KvTransferStatus::Completed
        );

        // p1 was spilled to L3, p2 is in L2
        assert!(!l2.contains(&p1.hash));
        assert!(l3.contains(&p1.hash));
        assert!(l2.contains(&p2.hash));

        // Load p1 -> hits L3 and promotes back to L2!
        let hl = conn
            .async_load_blocks(KvLoadRequest {
                req_id: "r2".into(),
                blocks: vec![(p1.hash, 7)],
                cache_salt: None,
            })
            .await
            .unwrap();
        let lr = conn.wait_load(&hl).await.unwrap();
        assert_eq!(lr.loaded.len(), 1);
        assert_eq!(lr.loaded[0].0, 7);
        assert_eq!(lr.loaded[0].1.kv_bytes, p1.kv_bytes);
        assert!(l2.contains(&p1.hash));

        let present = conn.contains_blocks(vec![p1.hash, p2.hash]).await.unwrap();
        assert_eq!(present, vec![true, true]);
        conn.reset().await.unwrap();
        assert_eq!(
            conn.contains_blocks(vec![p1.hash, p2.hash]).await.unwrap(),
            vec![false, false]
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn test_pd_disagg_roles_loopback_tcp_p2p_and_composite() {
        // Role enforcement
        let hub = Arc::new(InProcessPdHub::new());
        let prod_cfg = KvTransferConfig {
            kv_connector: Some("NixlConnector".to_string()),
            kv_role: Some("kv_producer".to_string()),
            ..Default::default()
        };
        let cons_cfg = KvTransferConfig {
            kv_connector: Some("MooncakeConnector".to_string()),
            kv_role: Some("kv_consumer".to_string()),
            ..Default::default()
        };
        let prod = PDDisaggConnector::from_transfer_config(&prod_cfg, Some(hub.clone())).unwrap();
        let cons = PDDisaggConnector::from_transfer_config(&cons_cfg, Some(hub)).unwrap();

        let err_load = prod
            .async_load_blocks(KvLoadRequest {
                req_id: "bad".into(),
                blocks: vec![],
                cache_salt: None,
            })
            .await;
        assert!(matches!(err_load, Err(KvConnectorError::RoleViolation { .. })));

        let err_save = cons
            .async_save_blocks(KvSaveRequest {
                req_id: "bad".into(),
                blocks: vec![],
            })
            .await;
        assert!(matches!(err_save, Err(KvConnectorError::RoleViolation { .. })));

        // Loopback transfer with ShortConv1D + DSpark blobs
        let p_hybrid = KvBlockPayload::new(
            BlockHash::Xxhash64(123456),
            16,
            KvCacheDtype::Fp8E4m3,
            48,
            Bytes::from_static(b"kv_data"),
            Some(Bytes::from_static(b"sconv_state")),
            Some(Bytes::from_static(b"dspark_kv")),
        );
        let sh = prod
            .async_save_blocks(KvSaveRequest {
                req_id: "p1".into(),
                blocks: vec![(0, p_hybrid.clone())],
            })
            .await
            .unwrap();
        assert_eq!(prod.wait_save(&sh).await.unwrap().saved_hashes.len(), 1);

        let lh = cons
            .async_load_blocks(KvLoadRequest {
                req_id: "c1".into(),
                blocks: vec![(p_hybrid.hash, 3)],
                cache_salt: None,
            })
            .await
            .unwrap();
        let lres = cons.wait_load(&lh).await.unwrap();
        assert_eq!(lres.loaded.len(), 1);
        assert_eq!(
            lres.loaded[0].1.conv_state.as_deref(),
            Some(&b"sconv_state"[..])
        );
        assert_eq!(
            lres.loaded[0].1.dspark_kv_bytes.as_deref(),
            Some(&b"dspark_kv"[..])
        );

        // Real TCP P2P framed DKV1 test over 127.0.0.1:0
        let srv_cfg = KvTransferConfig {
            kv_connector: Some("P2pConnector".to_string()),
            kv_role: Some("kv_producer".to_string()),
            kv_rank: Some(0),
            kv_parallel_size: Some(2),
            kv_connector_extra_config: Some(serde_json::json!({"max_frame_bytes": 65536})),
            ..Default::default()
        };
        let srv = PDDisaggConnector::from_transfer_config(&srv_cfg, None).unwrap();
        let addr = srv.start_server("127.0.0.1:0").await.unwrap();

        let p_tcp = make_payload(77, 128);
        let sh2 = srv
            .async_save_blocks(KvSaveRequest {
                req_id: "srv1".into(),
                blocks: vec![(0, p_tcp.clone())],
            })
            .await
            .unwrap();
        srv.wait_save(&sh2).await.unwrap();

        let cli_cfg = KvTransferConfig {
            kv_connector: Some("P2pConnector".to_string()),
            kv_role: Some("kv_consumer".to_string()),
            kv_rank: Some(1),
            kv_parallel_size: Some(2),
            kv_connector_extra_config: Some(serde_json::json!({
                "peer_addr": addr.to_string(),
                "transport": "tcp",
                "max_frame_bytes": 65536
            })),
            ..Default::default()
        };
        let cli = PDDisaggConnector::from_transfer_config(&cli_cfg, None).unwrap();
        assert_eq!(
            cli.contains_blocks(vec![p_tcp.hash]).await.unwrap(),
            vec![true]
        );
        let lh2 = cli
            .async_load_blocks(KvLoadRequest {
                req_id: "cli1".into(),
                blocks: vec![(p_tcp.hash, 5)],
                cache_salt: None,
            })
            .await
            .unwrap();
        let lr2 = cli.wait_load(&lh2).await.unwrap();
        assert_eq!(lr2.loaded.len(), 1);
        assert_eq!(lr2.loaded[0].1.kv_bytes, p_tcp.kv_bytes);

        // CompositeKVConnector chaining + factory routing
        let l2_extra = Arc::new(L2RamOffloadStore::new(4096, 4096));
        let off = Arc::new(OffloadingConnector::new(KvRole::KvBoth, l2_extra, None));
        let p_local = make_payload(88, 64);
        let sh_off = off
            .async_save_blocks(KvSaveRequest {
                req_id: "o1".into(),
                blocks: vec![(0, p_local.clone())],
            })
            .await
            .unwrap();
        off.wait_save(&sh_off).await.unwrap();

        let comp = CompositeKVConnector::new(vec![Arc::new(cli), off]).unwrap();
        let lh_comp = comp
            .async_load_blocks(KvLoadRequest {
                req_id: "comp1".into(),
                blocks: vec![(p_tcp.hash, 1), (p_local.hash, 2)],
                cache_salt: None,
            })
            .await
            .unwrap();
        let lr_comp = comp.wait_load(&lh_comp).await.unwrap();
        assert_eq!(lr_comp.loaded.len(), 2);
        assert!(lr_comp.missing.is_empty());

        srv.shutdown();

        // Factory routing check
        let mut cfg = Config::default();
        cfg.kv_offloading_size = 16;
        cfg.kv_transfer_config = Some(
            r#"{"kv_connector":"OffloadingConnector","kv_role":"kv_both"}"#.to_string(),
        );
        let built = build_kv_connector(&cfg).await.unwrap().unwrap();
        assert_eq!(built.name(), "OffloadingConnector");
    }

    #[tokio::test]
    async fn test_regression_transfer_registry_reclaims_completed_payloads() {
        // Reviewer #4: wait_load and wait_save must drop KvBlockPayload Bytes from TransferRegistry
        // while retaining bounded status history for poll_completions and clearing on reset().
        let l2 = Arc::new(L2RamOffloadStore::new(4096, 0));
        let conn = OffloadingConnector::new(KvRole::KvBoth, l2, None);
        let p = make_payload(91, 256);

        let sh = conn
            .async_save_blocks(KvSaveRequest {
                req_id: "s1".into(),
                blocks: vec![(0, p.clone())],
            })
            .await
            .unwrap();
        let sres = conn.wait_save(&sh).await.unwrap();
        assert_eq!(sres.saved_hashes, vec![p.hash]);
        assert_eq!(conn.poll_completions(&sh).unwrap(), KvTransferStatus::Completed);
        assert_eq!(conn.inner.registry.active_entry_counts(), (0, 0, 1));

        let lh = conn
            .async_load_blocks(KvLoadRequest {
                req_id: "l1".into(),
                blocks: vec![(p.hash, 4)],
                cache_salt: None,
            })
            .await
            .unwrap();
        let lres = conn.wait_load(&lh).await.unwrap();
        assert_eq!(lres.loaded.len(), 1);
        assert_eq!(conn.poll_completions(&lh).unwrap(), KvTransferStatus::Completed);
        assert_eq!(conn.inner.registry.active_entry_counts(), (0, 0, 2));

        conn.reset().await.unwrap();
        assert_eq!(conn.inner.registry.active_entry_counts(), (0, 0, 0));
    }

    #[tokio::test]
    async fn test_regression_l3_nvme_concurrent_put_unlink_no_race() {
        // Reviewer #5a: Rapid concurrent puts evicting and re-inserting the same BlockHashes
        // must never let a stale async unlink delete a newly written generation file.
        let tmp_dir = std::env::temp_dir().join(format!("spark_plug-l3-race-{}", Uuid::new_v4()));
        let store = Arc::new(L3NvmeOffloadStore::new(&tmp_dir, 8192).unwrap());

        let payloads: Vec<KvBlockPayload> = (0u8..4u8).map(|i| make_payload(120 + i, 512)).collect();
        let mut handles = Vec::new();
        for worker in 0..4usize {
            let st = store.clone();
            let ps = payloads.clone();
            handles.push(tokio::spawn(async move {
                for step in 0..16usize {
                    let p = ps[(worker + step) % ps.len()].clone();
                    st.put(p).await.unwrap();
                }
            }));
        }
        for h in handles {
            h.await.unwrap();
        }

        // Every entry still indexed in L3 MUST exist and decode cleanly on disk.
        let mut found_any = false;
        for p in &payloads {
            if store.contains(&p.hash) {
                found_any = true;
                let got = store.get(&p.hash).await.unwrap();
                assert!(
                    got.is_some(),
                    "indexed L3 entry {:?} was deleted by concurrent unlink race",
                    p.hash
                );
                assert_eq!(got.unwrap().kv_bytes, p.kv_bytes);
            }
        }
        assert!(found_any);
        store.clear().await.unwrap();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn test_regression_pd_disagg_duplicate_block_hash_targets() {
        // Challenger Bug 7: Duplicate BlockHash targeting multiple blocks in one KvLoadRequest
        // must populate every requested target over TcpP2p.
        let srv_cfg = KvTransferConfig {
            kv_connector: Some("P2pConnector".to_string()),
            kv_role: Some("kv_producer".to_string()),
            kv_connector_extra_config: Some(serde_json::json!({"max_frame_bytes": 65536})),
            ..Default::default()
        };
        let srv = PDDisaggConnector::from_transfer_config(&srv_cfg, None).unwrap();
        let addr = srv.start_server("127.0.0.1:0").await.unwrap();

        let p = KvBlockPayload::new(
            BlockHash::Xxhash64(555),
            16,
            KvCacheDtype::Bf16,
            4,
            Bytes::from_static(b"dup_target_kv_bytes"),
            None,
            None,
        );
        let sh = srv
            .async_save_blocks(KvSaveRequest {
                req_id: "srv_dup".into(),
                blocks: vec![(0, p.clone())],
            })
            .await
            .unwrap();
        srv.wait_save(&sh).await.unwrap();

        let cli_cfg = KvTransferConfig {
            kv_connector: Some("P2pConnector".to_string()),
            kv_role: Some("kv_consumer".to_string()),
            kv_connector_extra_config: Some(serde_json::json!({
                "peer_addr": addr.to_string(),
                "transport": "tcp",
                "max_frame_bytes": 65536
            })),
            ..Default::default()
        };
        let cli = PDDisaggConnector::from_transfer_config(&cli_cfg, None).unwrap();
        let lh = cli
            .async_load_blocks(KvLoadRequest {
                req_id: "cli_dup".into(),
                blocks: vec![(p.hash, 10), (p.hash, 20)],
                cache_salt: None,
            })
            .await
            .unwrap();
        let lr = cli.wait_load(&lh).await.unwrap();
        assert!(lr.missing.is_empty(), "missing={:?}", lr.missing);
        assert_eq!(lr.loaded.len(), 2);
        assert_eq!(lr.loaded[0].0, 10);
        assert_eq!(lr.loaded[1].0, 20);
        assert_eq!(lr.loaded[0].1.kv_bytes, p.kv_bytes);
        assert_eq!(lr.loaded[1].1.kv_bytes, p.kv_bytes);
        srv.shutdown();
    }

    #[tokio::test]
    async fn test_regression_composite_save_status_reconciliation() {
        // Challenger Bug 9: Child 0 (L2 cap=50B) skips 100B block, Child 1 (L2 cap=4096B) saves it ->
        // CompositeKVConnector must report Completed with empty skipped_hashes.
        let p = KvBlockPayload::new(
            BlockHash::Xxhash64(777),
            16,
            KvCacheDtype::Bf16,
            4,
            Bytes::from(vec![0xABu8; 36]), // total_bytes = 100
            None,
            None,
        );
        let c0 = Arc::new(OffloadingConnector::new(
            KvRole::KvBoth,
            Arc::new(L2RamOffloadStore::new(50, 0)),
            None,
        ));
        let c1 = Arc::new(OffloadingConnector::new(
            KvRole::KvBoth,
            Arc::new(L2RamOffloadStore::new(4096, 0)),
            None,
        ));
        let comp = CompositeKVConnector::new(vec![c0, c1]).unwrap();
        let sh = comp
            .async_save_blocks(KvSaveRequest {
                req_id: "comp_save".into(),
                blocks: vec![(0, p.clone())],
            })
            .await
            .unwrap();
        let sr = comp.wait_save(&sh).await.unwrap();
        assert_eq!(sr.saved_hashes, vec![p.hash]);
        assert!(sr.skipped_hashes.is_empty());
        assert_eq!(sr.bytes_written, 100);
        assert_eq!(comp.poll_completions(&sh).unwrap(), KvTransferStatus::Completed);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_regression_l3_nvme_concurrent_get_vs_overwrite_put() {
        // Challenger Iteration-2 Bug A (adv_6_stress):
        // 4 concurrent writers x 300 puts on the same BlockHash + 6 concurrent readers doing get
        // must never let a stale get remove a newer generation from g.lru or leak .kv files.
        let tmp_dir =
            std::env::temp_dir().join(format!("spark_plug-l3-overwrite-race-{}", Uuid::new_v4()));
        let store = Arc::new(L3NvmeOffloadStore::new(&tmp_dir, 64 * 1024).unwrap());
        let h = BlockHash::Xxhash64(4242);
        let init_payload = KvBlockPayload::new(
            h,
            16,
            KvCacheDtype::Bf16,
            4,
            Bytes::from(vec![0x11u8; 512]),
            None,
            None,
        );
        store.put(init_payload).await.unwrap();

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut writer_handles = Vec::new();
        for w in 0..4u8 {
            let st = store.clone();
            writer_handles.push(tokio::spawn(async move {
                for step in 0..300usize {
                    let byte = w.wrapping_mul(31).wrapping_add(step as u8);
                    let p = KvBlockPayload::new(
                        h,
                        16,
                        KvCacheDtype::Bf16,
                        4,
                        Bytes::from(vec![byte; 512]),
                        None,
                        None,
                    );
                    st.put(p).await.unwrap();
                }
            }));
        }

        let mut reader_handles = Vec::new();
        for _ in 0..6usize {
            let st = store.clone();
            let done_flag = done.clone();
            reader_handles.push(tokio::spawn(async move {
                let mut misses = 0usize;
                while !done_flag.load(Ordering::Relaxed) {
                    if st.get(&h).await.unwrap().is_none() {
                        misses += 1;
                    }
                }
                misses
            }));
        }

        for wh in writer_handles {
            wh.await.unwrap();
        }
        done.store(true, Ordering::Relaxed);
        let mut total_misses = 0usize;
        for rh in reader_handles {
            total_misses += rh.await.unwrap();
        }

        assert_eq!(
            total_misses, 0,
            "concurrent get must never miss while hash is continuously overwritten"
        );
        assert!(store.contains(&h));
        assert!(store.get(&h).await.unwrap().is_some());

        let kv_files: Vec<_> = std::fs::read_dir(&tmp_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("kv"))
            .collect();
        assert_eq!(
            kv_files.len(),
            1,
            "expected exactly 1 .kv file on disk, found {}",
            kv_files.len()
        );

        store.clear().await.unwrap();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
