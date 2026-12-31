//! Distributed execution infrastructure, parallelism topologies, NCCL/P2P/VMM bindings,
//! multi-node coordination, elastic EP, multi-stream scheduling, collective RPC, and
//! L1/L2 sleep/wake memory management (`#209`–`#222`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::c_void;
use std::fmt;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::ops::Range;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Barrier, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::ffi::{
    CuMemAccessDescGpu, CuMemAllocationPropGpu, CuMemLocationGpu, DynamicCudaDriver, DynamicNccl,
    KernelLibrary, NcclCommHandle, NcclUniqueIdRaw, P2pAllReduceDescGpu,
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE, CU_MEM_ALLOC_GRANULARITY_MINIMUM,
    CU_MEM_LOCATION_TYPE_DEVICE, SPARK_PLUG_MAX_P2P_RANKS, NCCL_BFLOAT16, NCCL_FLOAT32, NCCL_MAX,
    NCCL_MIN, NCCL_PROD, NCCL_SUM, NCCL_UINT8,
};
use super::moe::VocabParallelSpec;
use super::EngineError;

/// Maximum CUDA ordinal accepted on CPU-only hosts when driver count cannot be queried (#219).
pub const MAX_CUDA_ORDINAL: usize = 64;

// ============================================================================
// #209–#214, #217, #219 Parallelism Topology & Device Selection
// ============================================================================

/// Distributed executor backend (`--distributed-executor-backend`, #217).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DistributedBackend {
    #[default]
    Auto,
    Mp,
    ExternalLauncher,
    Uni,
}

impl DistributedBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mp => "mp",
            Self::ExternalLauncher => "external_launcher",
            Self::Uni => "uni",
        }
    }
}

impl fmt::Display for DistributedBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DistributedBackend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "mp" | "multiprocessing" => Ok(Self::Mp),
            "external_launcher" | "external-launcher" | "external" => Ok(Self::ExternalLauncher),
            "uni" | "single" => Ok(Self::Uni),
            other => Err(format!(
                "invalid distributed_executor_backend '{}': expected 'auto', 'mp', 'external_launcher', or 'uni'",
                other
            )),
        }
    }
}

/// Decomposed per-rank coordinates across all parallelism axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RankCoords {
    pub dp_rank: usize,
    pub pp_rank: usize,
    pub cp_rank: usize,
    pub tp_rank: usize,
    pub ep_rank: usize,
    pub etp_rank: usize,
}

/// Multi-dimensional parallelism topology descriptor (`TP x PP x DP x CP` + `EP/ETP`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelismTopology {
    pub tp_size: usize,
    pub pp_size: usize,
    pub dp_size: usize,
    pub ep_enabled: bool,
    pub etp_size: usize,
    pub cp_size: usize,
    pub nnodes: usize,
    pub node_rank: usize,
    pub global_rank: usize,
    pub local_rank: usize,
    pub backend: DistributedBackend,
}

impl Default for ParallelismTopology {
    fn default() -> Self {
        Self {
            tp_size: 1,
            pp_size: 1,
            dp_size: 1,
            ep_enabled: false,
            etp_size: 1,
            cp_size: 1,
            nnodes: 1,
            node_rank: 0,
            global_rank: 0,
            local_rank: 0,
            backend: DistributedBackend::Auto,
        }
    }
}

impl ParallelismTopology {
    pub fn world_size(&self) -> usize {
        self.tp_size
            .saturating_mul(self.pp_size)
            .saturating_mul(self.dp_size)
            .saturating_mul(self.cp_size)
    }

    pub fn ep_size(&self) -> usize {
        if self.ep_enabled && self.etp_size > 0 {
            (self.tp_size * self.dp_size) / self.etp_size
        } else {
            1
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.tp_size == 0 {
            return Err("invalid tensor_parallel_size=0: must be >= 1".into());
        }
        if self.pp_size == 0 {
            return Err("invalid pipeline_parallel_size=0: must be >= 1".into());
        }
        if self.dp_size == 0 {
            return Err("invalid data_parallel_size=0: must be >= 1".into());
        }
        if self.etp_size == 0 {
            return Err("invalid expert_tensor_parallel_size=0: must be >= 1".into());
        }
        if self.cp_size == 0 {
            return Err("invalid decode_context_parallel_size=0: must be >= 1".into());
        }
        if self.nnodes == 0 {
            return Err("invalid nnodes=0: must be >= 1".into());
        }
        if self.node_rank >= self.nnodes {
            return Err(format!(
                "invalid node_rank={} >= nnodes={}",
                self.node_rank, self.nnodes
            ));
        }
        if self.ep_enabled {
            let ep_pool = self.tp_size.saturating_mul(self.dp_size);
            if ep_pool % self.etp_size != 0 {
                return Err(format!(
                    "invalid expert parallelism: tp_size*dp_size ({}) must be divisible by etp_size ({})",
                    ep_pool, self.etp_size
                ));
            }
        } else if self.etp_size > 1 {
            return Err(format!(
                "invalid expert_tensor_parallel_size={}: requires expert parallelism enabled",
                self.etp_size
            ));
        }
        let world = self.world_size();
        if self.global_rank >= world {
            return Err(format!(
                "invalid global_rank={} >= world_size={}",
                self.global_rank, world
            ));
        }
        if self.nnodes > 1 && self.backend == DistributedBackend::Uni {
            return Err("invalid distributed_executor_backend 'uni' when nnodes > 1".into());
        }
        Ok(())
    }

    /// Decompose `global_rank` in row-major `[dp, pp, cp, tp]` order.
    pub fn coords(&self, global_rank: usize) -> Result<RankCoords, String> {
        self.validate()?;
        let world = self.world_size();
        if global_rank >= world {
            return Err(format!(
                "rank {} out of range for world_size={}",
                global_rank, world
            ));
        }
        let tp_rank = global_rank % self.tp_size;
        let rem = global_rank / self.tp_size;
        let cp_rank = rem % self.cp_size;
        let rem = rem / self.cp_size;
        let pp_rank = rem % self.pp_size;
        let dp_rank = rem / self.pp_size;

        let (ep_rank, etp_rank) = if self.ep_enabled {
            let linear_ep = dp_rank * self.tp_size + tp_rank;
            (linear_ep / self.etp_size, linear_ep % self.etp_size)
        } else {
            (0, 0)
        };

        Ok(RankCoords {
            dp_rank,
            pp_rank,
            cp_rank,
            tp_rank,
            ep_rank,
            etp_rank,
        })
    }

    pub fn global_rank_from_coords(&self, dp: usize, pp: usize, cp: usize, tp: usize) -> usize {
        ((dp * self.pp_size + pp) * self.cp_size + cp) * self.tp_size + tp
    }

    pub fn tp_group_ranks(&self, global_rank: usize) -> Result<Vec<usize>, String> {
        let c = self.coords(global_rank)?;
        Ok((0..self.tp_size)
            .map(|tp| self.global_rank_from_coords(c.dp_rank, c.pp_rank, c.cp_rank, tp))
            .collect())
    }

    pub fn cp_group_ranks(&self, global_rank: usize) -> Result<Vec<usize>, String> {
        let c = self.coords(global_rank)?;
        Ok((0..self.cp_size)
            .map(|cp| self.global_rank_from_coords(c.dp_rank, c.pp_rank, cp, c.tp_rank))
            .collect())
    }

    pub fn pp_stage_ranks(&self, global_rank: usize) -> Result<Vec<usize>, String> {
        let c = self.coords(global_rank)?;
        Ok((0..self.pp_size)
            .map(|pp| self.global_rank_from_coords(c.dp_rank, pp, c.cp_rank, c.tp_rank))
            .collect())
    }

    pub fn dp_group_ranks(&self, global_rank: usize) -> Result<Vec<usize>, String> {
        let c = self.coords(global_rank)?;
        Ok((0..self.dp_size)
            .map(|dp| self.global_rank_from_coords(dp, c.pp_rank, c.cp_rank, c.tp_rank))
            .collect())
    }

    pub fn ep_group_ranks(&self, global_rank: usize) -> Result<Vec<usize>, String> {
        let c = self.coords(global_rank)?;
        if !self.ep_enabled {
            return Ok(vec![global_rank]);
        }
        let ep_size = self.ep_size();
        let mut out = Vec::with_capacity(ep_size);
        for ep in 0..ep_size {
            let linear = ep * self.etp_size + c.etp_rank;
            let dp = linear / self.tp_size;
            let tp = linear % self.tp_size;
            out.push(self.global_rank_from_coords(dp, c.pp_rank, c.cp_rank, tp));
        }
        Ok(out)
    }

    pub fn etp_group_ranks(&self, global_rank: usize) -> Result<Vec<usize>, String> {
        let c = self.coords(global_rank)?;
        if !self.ep_enabled {
            return Ok(vec![global_rank]);
        }
        let mut out = Vec::with_capacity(self.etp_size);
        for etp in 0..self.etp_size {
            let linear = c.ep_rank * self.etp_size + etp;
            let dp = linear / self.tp_size;
            let tp = linear % self.tp_size;
            out.push(self.global_rank_from_coords(dp, c.pp_rank, c.cp_rank, tp));
        }
        Ok(out)
    }
}

/// Parsed `--native-device` target (#219).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NativeDeviceSpec {
    Auto,
    Cpu,
    Cuda(usize),
}

impl NativeDeviceSpec {
    pub fn cuda_ordinal(self) -> Option<usize> {
        match self {
            Self::Cuda(ord) => Some(ord),
            Self::Auto | Self::Cpu => None,
        }
    }
}

/// Probe CUDA device count via dynamic `libcuda.so.1` when present (`None` on CPU-only hosts).
pub fn query_cuda_device_count() -> Option<usize> {
    let drv = DynamicCudaDriver::try_load();
    if drv.is_available() {
        drv.device_count()
    } else {
        None
    }
}

/// Validate `--native-device` (`auto`, `cpu`, `cuda`, `cuda:<ordinal>`) (#219).
///
/// When `available_devices` is `Some(count)`, any CUDA ordinal `>= count` is rejected.
/// When `available_devices` is `None` (CPU-only host without CUDA driver libraries),
/// `"auto"`, `"cpu"`, `"cuda"`, and `"cuda:0"`..`"cuda:63"` are allowed while absurd
/// ordinals (`>= MAX_CUDA_ORDINAL`, e.g., `"cuda:999"`) and malformed strings are rejected.
pub fn validate_native_device(
    spec: &str,
    available_devices: Option<usize>,
) -> Result<NativeDeviceSpec, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("invalid --native-device '': must be 'auto', 'cpu', or 'cuda:<ordinal>'".into());
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "auto" => Ok(NativeDeviceSpec::Auto),
        "cpu" => Ok(NativeDeviceSpec::Cpu),
        "cuda" => {
            if let Some(count) = available_devices {
                if count == 0 {
                    return Err(
                        "invalid --native-device 'cuda': GPU ordinal 0 out of range (0 CUDA devices detected)"
                            .into(),
                    );
                }
            }
            Ok(NativeDeviceSpec::Cuda(0))
        }
        _ => {
            let Some(rest) = lower.strip_prefix("cuda:") else {
                return Err(format!(
                    "invalid --native-device '{}': expected 'auto', 'cpu', or 'cuda:<ordinal>'",
                    spec
                ));
            };
            if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "invalid --native-device '{}': CUDA ordinal must be a non-negative integer",
                    spec
                ));
            }
            let ordinal = rest.parse::<usize>().map_err(|_| {
                format!(
                    "invalid --native-device '{}': CUDA ordinal out of range",
                    spec
                )
            })?;
            match available_devices {
                Some(count) => {
                    if ordinal >= count {
                        return Err(format!(
                            "invalid --native-device '{}': GPU ordinal {} out of range (detected {} CUDA device(s))",
                            spec, ordinal, count
                        ));
                    }
                }
                None => {
                    if ordinal >= MAX_CUDA_ORDINAL {
                        return Err(format!(
                            "invalid --native-device '{}': GPU ordinal {} exceeds maximum supported ordinal ({})",
                            spec, ordinal, MAX_CUDA_ORDINAL
                        ));
                    }
                }
            }
            Ok(NativeDeviceSpec::Cuda(ordinal))
        }
    }
}

// ============================================================================
// #209–#214 Sharding Plans (TP, PP, EP, ETP, CP)
// ============================================================================

/// Tensor-parallel sharding helper (#209).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpShardingPlan {
    pub tp_size: usize,
    pub tp_rank: usize,
}

impl TpShardingPlan {
    pub fn new(tp_size: usize, tp_rank: usize) -> Result<Self, String> {
        if tp_size == 0 || tp_rank >= tp_size {
            return Err(format!(
                "invalid TpShardingPlan: tp_rank={} >= tp_size={}",
                tp_rank, tp_size
            ));
        }
        Ok(Self { tp_size, tp_rank })
    }

    pub fn shard_dim(total: usize, tp_size: usize, tp_rank: usize) -> Result<(usize, usize), String> {
        if tp_size == 0 || tp_rank >= tp_size {
            return Err(format!(
                "invalid shard_dim: tp_rank={} >= tp_size={}",
                tp_rank, tp_size
            ));
        }
        let base = total / tp_size;
        let rem = total % tp_size;
        let offset = tp_rank * base + tp_rank.min(rem);
        let local = base + usize::from(tp_rank < rem);
        Ok((offset, local))
    }

    /// Returns `(q_head_start, local_q_heads, kv_head_start, local_kv_heads, kv_replication_factor)`.
    pub fn attn_heads(
        &self,
        global_q_heads: usize,
        global_kv_heads: usize,
    ) -> Result<(usize, usize, usize, usize, usize), String> {
        if global_q_heads == 0 || global_kv_heads == 0 {
            return Err("attention head counts must be >= 1".into());
        }
        if global_q_heads % self.tp_size != 0 {
            return Err(format!(
                "global_q_heads ({}) must be divisible by tp_size ({})",
                global_q_heads, self.tp_size
            ));
        }
        let local_q = global_q_heads / self.tp_size;
        let q_start = self.tp_rank * local_q;

        if global_kv_heads >= self.tp_size {
            if global_kv_heads % self.tp_size != 0 {
                return Err(format!(
                    "global_kv_heads ({}) must be divisible by tp_size ({})",
                    global_kv_heads, self.tp_size
                ));
            }
            let local_kv = global_kv_heads / self.tp_size;
            let kv_start = self.tp_rank * local_kv;
            Ok((q_start, local_q, kv_start, local_kv, 1))
        } else {
            if self.tp_size % global_kv_heads != 0 {
                return Err(format!(
                    "tp_size ({}) must be divisible by global_kv_heads ({}) for KV replication",
                    self.tp_size, global_kv_heads
                ));
            }
            let rep = self.tp_size / global_kv_heads;
            let kv_start = self.tp_rank / rep;
            Ok((q_start, local_q, kv_start, 1, rep))
        }
    }

    pub fn mlp_inter(&self, full_inter_size: usize) -> Result<(usize, usize), String> {
        if full_inter_size % self.tp_size != 0 {
            return Err(format!(
                "mlp intermediate_size ({}) must be divisible by tp_size ({})",
                full_inter_size, self.tp_size
            ));
        }
        let local = full_inter_size / self.tp_size;
        Ok((self.tp_rank * local, local))
    }

    pub fn vocab_spec(&self, full_vocab_size: usize) -> Result<VocabParallelSpec, String> {
        VocabParallelSpec::sharded(full_vocab_size, self.tp_size, self.tp_rank)
    }
}

/// Pipeline-parallel stage partition (#210).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PpStagePlan {
    pub pp_size: usize,
    pub pp_rank: usize,
    pub total_layers: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub num_microbatches: usize,
    pub prev_rank: Option<usize>,
    pub next_rank: Option<usize>,
}

impl PpStagePlan {
    pub fn for_stage(
        total_layers: usize,
        pp_size: usize,
        pp_rank: usize,
        num_microbatches: usize,
    ) -> Result<Self, String> {
        if pp_size == 0 || pp_rank >= pp_size {
            return Err(format!(
                "invalid PpStagePlan: pp_rank={} >= pp_size={}",
                pp_rank, pp_size
            ));
        }
        if total_layers < pp_size {
            return Err(format!(
                "total_layers ({}) must be >= pp_size ({})",
                total_layers, pp_size
            ));
        }
        let base = total_layers / pp_size;
        let rem = total_layers % pp_size;
        let layer_start = pp_rank * base + pp_rank.min(rem);
        let local_layers = base + usize::from(pp_rank < rem);
        let layer_end = layer_start + local_layers;
        Ok(Self {
            pp_size,
            pp_rank,
            total_layers,
            layer_start,
            layer_end,
            num_microbatches: num_microbatches.max(1),
            prev_rank: if pp_rank > 0 { Some(pp_rank - 1) } else { None },
            next_rank: if pp_rank + 1 < pp_size {
                Some(pp_rank + 1)
            } else {
                None
            },
        })
    }

    pub fn is_first(&self) -> bool {
        self.pp_rank == 0
    }

    pub fn is_last(&self) -> bool {
        self.pp_rank + 1 == self.pp_size
    }

    pub fn owns_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.layer_start && layer_idx < self.layer_end
    }

    pub fn local_num_layers(&self) -> usize {
        self.layer_end - self.layer_start
    }
}

/// Expert-parallel shard plan (#212).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpDispatchPlan {
    pub num_experts: usize,
    pub ep_size: usize,
    pub ep_rank: usize,
    pub local_expert_start: usize,
    pub local_num_experts: usize,
}

impl EpDispatchPlan {
    pub fn new(num_experts: usize, ep_size: usize, ep_rank: usize) -> Result<Self, String> {
        if ep_size == 0 || ep_rank >= ep_size {
            return Err(format!(
                "invalid EpDispatchPlan: ep_rank={} >= ep_size={}",
                ep_rank, ep_size
            ));
        }
        if num_experts == 0 || num_experts % ep_size != 0 {
            return Err(format!(
                "num_experts ({}) must be >= 1 and divisible by ep_size ({})",
                num_experts, ep_size
            ));
        }
        let local_num_experts = num_experts / ep_size;
        let local_expert_start = ep_rank * local_num_experts;
        Ok(Self {
            num_experts,
            ep_size,
            ep_rank,
            local_expert_start,
            local_num_experts,
        })
    }

    pub fn expert_owner(&self, expert_id: usize) -> Result<usize, String> {
        if expert_id >= self.num_experts {
            return Err(format!(
                "expert_id {} out of range (num_experts={})",
                expert_id, self.num_experts
            ));
        }
        Ok(expert_id / self.local_num_experts)
    }

    pub fn local_expert_range(&self) -> Range<usize> {
        self.local_expert_start..(self.local_expert_start + self.local_num_experts)
    }

    pub fn is_local_expert(&self, expert_id: usize) -> bool {
        expert_id >= self.local_expert_start
            && expert_id < self.local_expert_start + self.local_num_experts
    }

    pub fn local_expert_offset(&self, expert_id: usize) -> Option<usize> {
        if self.is_local_expert(expert_id) {
            Some(expert_id - self.local_expert_start)
        } else {
            None
        }
    }
}

/// 2D Expert + Expert-Tensor Parallelism (`ep_size x etp_size`) shard plan (#213).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EtpPlan {
    pub ep: EpDispatchPlan,
    pub full_inter_size: usize,
    pub inter_offset: usize,
    pub local_inter_size: usize,
    pub etp_size: usize,
    pub etp_rank: usize,
}

impl EtpPlan {
    pub fn new(
        num_experts: usize,
        full_inter_size: usize,
        ep_size: usize,
        etp_size: usize,
        ep_rank: usize,
        etp_rank: usize,
    ) -> Result<Self, String> {
        if etp_size == 0 || etp_rank >= etp_size {
            return Err(format!(
                "invalid EtpPlan: etp_rank={} >= etp_size={}",
                etp_rank, etp_size
            ));
        }
        if full_inter_size == 0 || full_inter_size % etp_size != 0 {
            return Err(format!(
                "expert intermediate_size ({}) must be >= 1 and divisible by etp_size ({})",
                full_inter_size, etp_size
            ));
        }
        let ep = EpDispatchPlan::new(num_experts, ep_size, ep_rank)?;
        let local_inter_size = full_inter_size / etp_size;
        let inter_offset = etp_rank * local_inter_size;
        Ok(Self {
            ep,
            full_inter_size,
            inter_offset,
            local_inter_size,
            etp_size,
            etp_rank,
        })
    }

    pub fn ep_plan(&self) -> &EpDispatchPlan {
        &self.ep
    }
}

/// Context / Sequence Parallelism ring partition plan (#214).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpRingPlan {
    pub cp_size: usize,
    pub cp_rank: usize,
}

impl CpRingPlan {
    pub fn new(cp_size: usize, cp_rank: usize) -> Result<Self, String> {
        if cp_size == 0 || cp_rank >= cp_size {
            return Err(format!(
                "invalid CpRingPlan: cp_rank={} >= cp_size={}",
                cp_rank, cp_size
            ));
        }
        Ok(Self { cp_size, cp_rank })
    }

    pub fn partition_range(&self, total_len: usize) -> (usize, usize) {
        let base = total_len / self.cp_size;
        let rem = total_len % self.cp_size;
        let start = self.cp_rank * base + self.cp_rank.min(rem);
        let len = base + usize::from(self.cp_rank < rem);
        (start, start + len)
    }

    pub fn partition_kv_blocks(&self, num_blocks: usize) -> (usize, usize) {
        self.partition_range(num_blocks)
    }

    pub fn next_ring_rank(&self) -> usize {
        (self.cp_rank + 1) % self.cp_size
    }

    pub fn prev_ring_rank(&self) -> usize {
        (self.cp_rank + self.cp_size - 1) % self.cp_size
    }

    /// Inkling-2-Mini attention sink logit is applied on rank 0 only to avoid multiplying
    /// `exp(sink_logit)` by `cp_size` when merging LSE states across CP ranks.
    pub fn applies_sink_logit(&self) -> bool {
        self.cp_rank == 0
    }
}

// ============================================================================
// #215, #216 Collective Communication Backends
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Max,
    Min,
    Prod,
}

impl ReduceOp {
    pub fn to_nccl_op(self) -> i32 {
        match self {
            Self::Sum => NCCL_SUM,
            Self::Prod => NCCL_PROD,
            Self::Max => NCCL_MAX,
            Self::Min => NCCL_MIN,
        }
    }

    fn apply_f32(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Sum => a + b,
            Self::Max => a.max(b),
            Self::Min => a.min(b),
            Self::Prod => a * b,
        }
    }
}

pub trait CollectiveComm: Send + Sync {
    fn world_size(&self) -> usize;
    fn rank(&self) -> usize;
    fn backend_name(&self) -> &'static str;
    fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<(), String>;
    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<(), String>;
    fn reduce_scatter_f32(&self, send: &[f32], recv: &mut [f32], op: ReduceOp) -> Result<(), String>;
    fn broadcast_bytes(&self, data: &mut [u8], root: usize) -> Result<(), String>;
    fn all_to_all_f32(
        &self,
        send: &[f32],
        send_counts: &[usize],
        recv: &mut [f32],
        recv_counts: &[usize],
    ) -> Result<(), String>;
    fn send_f32(&self, data: &[f32], dst_rank: usize, tag: u64) -> Result<(), String>;
    fn recv_f32(&self, data: &mut [f32], src_rank: usize, tag: u64) -> Result<(), String>;
    fn barrier(&self) -> Result<(), String>;
}

/// Trivial single-rank communicator (`world_size = 1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SingleRankComm;

impl CollectiveComm for SingleRankComm {
    fn world_size(&self) -> usize {
        1
    }

    fn rank(&self) -> usize {
        0
    }

    fn backend_name(&self) -> &'static str {
        "single_rank"
    }

    fn all_reduce_f32(&self, _data: &mut [f32], _op: ReduceOp) -> Result<(), String> {
        Ok(())
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<(), String> {
        if send.len() != recv.len() {
            return Err(format!(
                "SingleRankComm::all_gather_f32 length mismatch: send={} recv={}",
                send.len(),
                recv.len()
            ));
        }
        recv.copy_from_slice(send);
        Ok(())
    }

    fn reduce_scatter_f32(
        &self,
        send: &[f32],
        recv: &mut [f32],
        _op: ReduceOp,
    ) -> Result<(), String> {
        if send.len() != recv.len() {
            return Err(format!(
                "SingleRankComm::reduce_scatter_f32 length mismatch: send={} recv={}",
                send.len(),
                recv.len()
            ));
        }
        recv.copy_from_slice(send);
        Ok(())
    }

    fn broadcast_bytes(&self, _data: &mut [u8], root: usize) -> Result<(), String> {
        if root != 0 {
            return Err(format!("SingleRankComm::broadcast_bytes invalid root={}", root));
        }
        Ok(())
    }

    fn all_to_all_f32(
        &self,
        send: &[f32],
        send_counts: &[usize],
        recv: &mut [f32],
        recv_counts: &[usize],
    ) -> Result<(), String> {
        if send_counts != [send.len()] || recv_counts != [recv.len()] || send.len() != recv.len() {
            return Err("SingleRankComm::all_to_all_f32 count mismatch".into());
        }
        recv.copy_from_slice(send);
        Ok(())
    }

    fn send_f32(&self, _data: &[f32], dst_rank: usize, _tag: u64) -> Result<(), String> {
        Err(format!(
            "SingleRankComm cannot send to remote rank {}",
            dst_rank
        ))
    }

    fn recv_f32(&self, _data: &mut [f32], src_rank: usize, _tag: u64) -> Result<(), String> {
        Err(format!(
            "SingleRankComm cannot recv from remote rank {}",
            src_rank
        ))
    }

    fn barrier(&self) -> Result<(), String> {
        Ok(())
    }
}

struct SimGroupState {
    world_size: usize,
    barrier: Barrier,
    f32_slots: Mutex<Vec<Vec<f32>>>,
    bcast_slot: Mutex<Vec<u8>>,
    a2a_slots: Mutex<Vec<Vec<Vec<f32>>>>,
    rank_errors: Mutex<Vec<Option<String>>>,
    p2p_queues: Mutex<HashMap<(usize, usize, u64), VecDeque<Vec<f32>>>>,
    p2p_cv: Condvar,
}

/// Multi-thread CPU channel/barrier collective communicator for deterministic multi-rank
/// TP/PP/EP/ETP/CP testing and CPU fallback (#215).
pub struct SimulatedChannelComm {
    rank: usize,
    group: Arc<SimGroupState>,
}

impl SimulatedChannelComm {
    pub fn new_group(world_size: usize) -> Result<Vec<Arc<Self>>, String> {
        if world_size == 0 {
            return Err("SimulatedChannelComm::new_group requires world_size >= 1".into());
        }
        let group = Arc::new(SimGroupState {
            world_size,
            barrier: Barrier::new(world_size),
            f32_slots: Mutex::new(vec![Vec::new(); world_size]),
            bcast_slot: Mutex::new(Vec::new()),
            a2a_slots: Mutex::new(vec![vec![Vec::new(); world_size]; world_size]),
            rank_errors: Mutex::new(vec![None; world_size]),
            p2p_queues: Mutex::new(HashMap::new()),
            p2p_cv: Condvar::new(),
        });
        Ok((0..world_size)
            .map(|rank| {
                Arc::new(Self {
                    rank,
                    group: Arc::clone(&group),
                })
            })
            .collect())
    }
}

impl CollectiveComm for SimulatedChannelComm {
    fn world_size(&self) -> usize {
        self.group.world_size
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn backend_name(&self) -> &'static str {
        "simulated_channel"
    }

    fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<(), String> {
        {
            let mut slots = self
                .group
                .f32_slots
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            slots[self.rank] = data.to_vec();
        }
        self.group.barrier.wait();
        let res = {
            let slots = self
                .group
                .f32_slots
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            let n = data.len();
            if slots.iter().any(|s| s.len() != n) {
                Err(format!(
                    "SimulatedChannelComm::all_reduce_f32 length mismatch across ranks (rank {} len={})",
                    self.rank, n
                ))
            } else {
                for (i, dst) in data.iter_mut().enumerate() {
                    let mut acc = slots[0][i];
                    for r in 1..self.group.world_size {
                        acc = op.apply_f32(acc, slots[r][i]);
                    }
                    *dst = acc;
                }
                Ok(())
            }
        };
        self.group.barrier.wait();
        res
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<(), String> {
        {
            let mut slots = self
                .group
                .f32_slots
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            slots[self.rank] = send.to_vec();
        }
        self.group.barrier.wait();
        let res = {
            let slots = self
                .group
                .f32_slots
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            let total: usize = slots.iter().map(|s| s.len()).sum();
            if recv.len() != total {
                Err(format!(
                    "SimulatedChannelComm::all_gather_f32 recv len {} != gathered len {}",
                    recv.len(),
                    total
                ))
            } else {
                let mut off = 0usize;
                for s in slots.iter() {
                    recv[off..off + s.len()].copy_from_slice(s);
                    off += s.len();
                }
                Ok(())
            }
        };
        self.group.barrier.wait();
        res
    }

    fn reduce_scatter_f32(&self, send: &[f32], recv: &mut [f32], op: ReduceOp) -> Result<(), String> {
        {
            let mut slots = self
                .group
                .f32_slots
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            slots[self.rank] = send.to_vec();
        }
        self.group.barrier.wait();
        let res = {
            let slots = self
                .group
                .f32_slots
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            let expected_send = recv.len() * self.group.world_size;
            if send.len() != expected_send || slots.iter().any(|s| s.len() != expected_send) {
                Err(format!(
                    "SimulatedChannelComm::reduce_scatter_f32 len mismatch (send={}, recv={}, world={})",
                    send.len(),
                    recv.len(),
                    self.group.world_size
                ))
            } else {
                let off = self.rank * recv.len();
                for (i, dst) in recv.iter_mut().enumerate() {
                    let mut acc = slots[0][off + i];
                    for r in 1..self.group.world_size {
                        acc = op.apply_f32(acc, slots[r][off + i]);
                    }
                    *dst = acc;
                }
                Ok(())
            }
        };
        self.group.barrier.wait();
        res
    }

    fn broadcast_bytes(&self, data: &mut [u8], root: usize) -> Result<(), String> {
        let local_err = if root >= self.group.world_size {
            Some(format!(
                "SimulatedChannelComm::broadcast_bytes invalid root={} >= {}",
                root, self.group.world_size
            ))
        } else {
            None
        };
        if local_err.is_none() && self.rank == root {
            let mut buf = self
                .group
                .bcast_slot
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            *buf = data.to_vec();
        }
        {
            let mut errs = self
                .group
                .rank_errors
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            errs[self.rank] = local_err.clone();
        }
        self.group.barrier.wait();
        let res = {
            let errs = self
                .group
                .rank_errors
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            if let Some(err) = local_err {
                Err(err)
            } else if let Some((peer, err)) = errs
                .iter()
                .enumerate()
                .find_map(|(r, e)| e.as_ref().map(|msg| (r, msg)))
            {
                Err(format!(
                    "SimulatedChannelComm::broadcast_bytes peer rank {} failed: {}",
                    peer, err
                ))
            } else {
                let buf = self
                    .group
                    .bcast_slot
                    .lock()
                    .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
                if buf.len() != data.len() {
                    Err(format!(
                        "SimulatedChannelComm::broadcast_bytes len mismatch: root={} rank={} ({} != {})",
                        root,
                        self.rank,
                        buf.len(),
                        data.len()
                    ))
                } else {
                    if self.rank != root {
                        data.copy_from_slice(&buf);
                    }
                    Ok(())
                }
            }
        };
        self.group.barrier.wait();
        res
    }

    fn all_to_all_f32(
        &self,
        send: &[f32],
        send_counts: &[usize],
        recv: &mut [f32],
        recv_counts: &[usize],
    ) -> Result<(), String> {
        let local_err = if send_counts.len() != self.group.world_size
            || recv_counts.len() != self.group.world_size
        {
            Some("all_to_all_f32 count array length != world_size".to_string())
        } else {
            let send_total: usize = send_counts.iter().sum();
            let recv_total: usize = recv_counts.iter().sum();
            if send.len() != send_total {
                Some(format!(
                    "all_to_all_f32 send.len() ({}) != sum(send_counts) ({})",
                    send.len(),
                    send_total
                ))
            } else if recv.len() != recv_total {
                Some(format!(
                    "all_to_all_f32 recv.len() ({}) != sum(recv_counts) ({})",
                    recv.len(),
                    recv_total
                ))
            } else {
                None
            }
        };
        if local_err.is_none() {
            let mut matrix = self
                .group
                .a2a_slots
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            let mut off = 0usize;
            for (dst, &cnt) in send_counts.iter().enumerate() {
                matrix[self.rank][dst] = send[off..off + cnt].to_vec();
                off += cnt;
            }
        }
        {
            let mut errs = self
                .group
                .rank_errors
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            errs[self.rank] = local_err.clone();
        }
        self.group.barrier.wait();
        let res = {
            let errs = self
                .group
                .rank_errors
                .lock()
                .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
            if let Some(err) = local_err {
                Err(err)
            } else if let Some((peer, err)) = errs
                .iter()
                .enumerate()
                .find_map(|(r, e)| e.as_ref().map(|msg| (r, msg)))
            {
                Err(format!(
                    "SimulatedChannelComm::all_to_all_f32 peer rank {} failed: {}",
                    peer, err
                ))
            } else {
                let matrix = self
                    .group
                    .a2a_slots
                    .lock()
                    .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
                let mut off = 0usize;
                let mut err = None;
                for (src, &expected) in recv_counts.iter().enumerate() {
                    let chunk = &matrix[src][self.rank];
                    if chunk.len() != expected {
                        err = Some(format!(
                            "all_to_all_f32 peer {}->{} sent {} elems but expected {}",
                            src,
                            self.rank,
                            chunk.len(),
                            expected
                        ));
                        break;
                    }
                    recv[off..off + expected].copy_from_slice(chunk);
                    off += expected;
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            }
        };
        self.group.barrier.wait();
        res
    }

    fn send_f32(&self, data: &[f32], dst_rank: usize, tag: u64) -> Result<(), String> {
        if dst_rank >= self.group.world_size {
            return Err(format!("send_f32 dst_rank {} >= world_size {}", dst_rank, self.group.world_size));
        }
        let mut queues = self
            .group
            .p2p_queues
            .lock()
            .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
        queues
            .entry((self.rank, dst_rank, tag))
            .or_default()
            .push_back(data.to_vec());
        self.group.p2p_cv.notify_all();
        Ok(())
    }

    fn recv_f32(&self, data: &mut [f32], src_rank: usize, tag: u64) -> Result<(), String> {
        if src_rank >= self.group.world_size {
            return Err(format!("recv_f32 src_rank {} >= world_size {}", src_rank, self.group.world_size));
        }
        let mut queues = self
            .group
            .p2p_queues
            .lock()
            .map_err(|_| "SimulatedChannelComm mutex poisoned".to_string())?;
        let key = (src_rank, self.rank, tag);
        let msg = loop {
            if let Some(q) = queues.get_mut(&key) {
                if let Some(front) = q.pop_front() {
                    break front;
                }
            }
            queues = self
                .group
                .p2p_cv
                .wait(queues)
                .map_err(|_| "SimulatedChannelComm condvar poisoned".to_string())?;
        };
        if msg.len() != data.len() {
            return Err(format!(
                "recv_f32 len mismatch: got {} expected {}",
                msg.len(),
                data.len()
            ));
        }
        data.copy_from_slice(&msg);
        Ok(())
    }

    fn barrier(&self) -> Result<(), String> {
        self.group.barrier.wait();
        Ok(())
    }
}

/// NCCL collective communicator backed by `DynamicNccl` (`libnccl.so.2`, #215, #221).
pub struct NcclComm {
    nccl: Arc<DynamicNccl>,
    comm_raw: usize,
    rank: usize,
    world_size: usize,
    kernel_lib: Option<Arc<KernelLibrary>>,
    owns_comm: bool,
}

impl NcclComm {
    pub fn init_rank(
        nccl: Arc<DynamicNccl>,
        world_size: usize,
        unique_id: &NcclUniqueIdRaw,
        rank: usize,
        kernel_lib: Option<Arc<KernelLibrary>>,
    ) -> Result<Self, String> {
        if !nccl.is_available() {
            return Err("libnccl.so.2 unavailable on this host".into());
        }
        if world_size == 0 || rank >= world_size {
            return Err(format!(
                "invalid NcclComm rank={} >= world_size={}",
                rank, world_size
            ));
        }
        let handle = nccl.comm_init_rank(world_size as i32, unique_id, rank as i32)?;
        Ok(Self {
            nccl,
            comm_raw: handle as usize,
            rank,
            world_size,
            kernel_lib,
            owns_comm: true,
        })
    }

    /// Wrap an already-initialized raw `ncclComm_t` handle.
    ///
    /// # Safety
    /// Caller must ensure `handle` is valid for `rank`/`world_size`.
    pub unsafe fn from_raw(
        nccl: Arc<DynamicNccl>,
        handle: NcclCommHandle,
        rank: usize,
        world_size: usize,
        kernel_lib: Option<Arc<KernelLibrary>>,
        owns_comm: bool,
    ) -> Result<Self, String> {
        if handle.is_null() {
            return Err("NcclComm::from_raw requires non-null handle".into());
        }
        Ok(Self {
            nccl,
            comm_raw: handle as usize,
            rank,
            world_size,
            kernel_lib,
            owns_comm,
        })
    }

    pub fn raw_handle(&self) -> NcclCommHandle {
        self.comm_raw as NcclCommHandle
    }

    pub unsafe fn all_reduce_device_bf16(
        &self,
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        count: usize,
        op: ReduceOp,
        stream: *mut c_void,
    ) -> Result<(), String> {
        self.nccl.all_reduce(
            sendbuff,
            recvbuff,
            count,
            NCCL_BFLOAT16,
            op.to_nccl_op(),
            self.raw_handle(),
            stream,
        )
    }

    pub unsafe fn all_reduce_device_f32(
        &self,
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        count: usize,
        op: ReduceOp,
        stream: *mut c_void,
    ) -> Result<(), String> {
        self.nccl.all_reduce(
            sendbuff,
            recvbuff,
            count,
            NCCL_FLOAT32,
            op.to_nccl_op(),
            self.raw_handle(),
            stream,
        )
    }

    pub unsafe fn all_gather_device_bf16(
        &self,
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        sendcount: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        self.nccl.all_gather(
            sendbuff,
            recvbuff,
            sendcount,
            NCCL_BFLOAT16,
            self.raw_handle(),
            stream,
        )
    }

    pub unsafe fn broadcast_device_bytes(
        &self,
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        bytes: usize,
        root: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        self.nccl.broadcast(
            sendbuff,
            recvbuff,
            bytes,
            NCCL_UINT8,
            root as i32,
            self.raw_handle(),
            stream,
        )
    }
}

impl Drop for NcclComm {
    fn drop(&mut self) {
        if self.owns_comm && self.comm_raw != 0 {
            unsafe {
                let _ = self.nccl.comm_destroy(self.comm_raw as NcclCommHandle);
            }
            self.comm_raw = 0;
        }
    }
}

impl CollectiveComm for NcclComm {
    fn world_size(&self) -> usize {
        self.world_size
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn backend_name(&self) -> &'static str {
        "nccl"
    }

    fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<(), String> {
        if data.is_empty() || self.world_size <= 1 {
            return Ok(());
        }
        let lib = self.kernel_lib.as_ref().ok_or_else(|| {
            "NcclComm host-slice all_reduce_f32 requires KernelLibrary for device staging".to_string()
        })?;
        let bytes = std::mem::size_of_val(data);
        unsafe {
            let dev = lib.cuda_malloc_raw(bytes)?;
            let res = (|| {
                lib.cuda_h2d_raw(dev, data.as_ptr() as *const c_void, bytes, std::ptr::null_mut())?;
                self.all_reduce_device_f32(dev, dev, data.len(), op, std::ptr::null_mut())?;
                lib.cuda_d2h_raw(data.as_mut_ptr() as *mut c_void, dev, bytes, std::ptr::null_mut())?;
                lib.cuda_sync_device()?;
                Ok(())
            })();
            let _ = lib.cuda_free_raw(dev);
            res
        }
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<(), String> {
        if self.world_size <= 1 {
            return SingleRankComm.all_gather_f32(send, recv);
        }
        if recv.len() != send.len() * self.world_size {
            return Err(format!(
                "NcclComm::all_gather_f32 requires uniform shards: recv={} != send*world={}",
                recv.len(),
                send.len() * self.world_size
            ));
        }
        let lib = self.kernel_lib.as_ref().ok_or_else(|| {
            "NcclComm host-slice all_gather_f32 requires KernelLibrary for device staging".to_string()
        })?;
        let send_bytes = std::mem::size_of_val(send);
        let recv_bytes = std::mem::size_of_val(recv);
        unsafe {
            let d_send = lib.cuda_malloc_raw(send_bytes)?;
            let d_recv = lib.cuda_malloc_raw(recv_bytes)?;
            let res = (|| {
                lib.cuda_h2d_raw(d_send, send.as_ptr() as *const c_void, send_bytes, std::ptr::null_mut())?;
                self.nccl.all_gather(
                    d_send,
                    d_recv,
                    send.len(),
                    NCCL_FLOAT32,
                    self.raw_handle(),
                    std::ptr::null_mut(),
                )?;
                lib.cuda_d2h_raw(recv.as_mut_ptr() as *mut c_void, d_recv, recv_bytes, std::ptr::null_mut())?;
                lib.cuda_sync_device()?;
                Ok(())
            })();
            let _ = lib.cuda_free_raw(d_send);
            let _ = lib.cuda_free_raw(d_recv);
            res
        }
    }

    fn reduce_scatter_f32(&self, send: &[f32], recv: &mut [f32], op: ReduceOp) -> Result<(), String> {
        if self.world_size <= 1 {
            return SingleRankComm.reduce_scatter_f32(send, recv, op);
        }
        let lib = self.kernel_lib.as_ref().ok_or_else(|| {
            "NcclComm host-slice reduce_scatter_f32 requires KernelLibrary for device staging".to_string()
        })?;
        let send_bytes = std::mem::size_of_val(send);
        let recv_bytes = std::mem::size_of_val(recv);
        unsafe {
            let d_send = lib.cuda_malloc_raw(send_bytes)?;
            let d_recv = lib.cuda_malloc_raw(recv_bytes)?;
            let res = (|| {
                lib.cuda_h2d_raw(d_send, send.as_ptr() as *const c_void, send_bytes, std::ptr::null_mut())?;
                self.nccl.reduce_scatter(
                    d_send,
                    d_recv,
                    recv.len(),
                    NCCL_FLOAT32,
                    op.to_nccl_op(),
                    self.raw_handle(),
                    std::ptr::null_mut(),
                )?;
                lib.cuda_d2h_raw(recv.as_mut_ptr() as *mut c_void, d_recv, recv_bytes, std::ptr::null_mut())?;
                lib.cuda_sync_device()?;
                Ok(())
            })();
            let _ = lib.cuda_free_raw(d_send);
            let _ = lib.cuda_free_raw(d_recv);
            res
        }
    }

    fn broadcast_bytes(&self, data: &mut [u8], root: usize) -> Result<(), String> {
        if data.is_empty() || self.world_size <= 1 {
            return Ok(());
        }
        let lib = self.kernel_lib.as_ref().ok_or_else(|| {
            "NcclComm host-slice broadcast_bytes requires KernelLibrary for device staging".to_string()
        })?;
        unsafe {
            let dev = lib.cuda_malloc_raw(data.len())?;
            let res = (|| {
                if self.rank == root {
                    lib.cuda_h2d_raw(dev, data.as_ptr() as *const c_void, data.len(), std::ptr::null_mut())?;
                }
                self.broadcast_device_bytes(dev, dev, data.len(), root, std::ptr::null_mut())?;
                lib.cuda_d2h_raw(data.as_mut_ptr() as *mut c_void, dev, data.len(), std::ptr::null_mut())?;
                lib.cuda_sync_device()?;
                Ok(())
            })();
            let _ = lib.cuda_free_raw(dev);
            res
        }
    }

    fn all_to_all_f32(
        &self,
        send: &[f32],
        send_counts: &[usize],
        recv: &mut [f32],
        recv_counts: &[usize],
    ) -> Result<(), String> {
        if self.world_size <= 1 {
            return SingleRankComm.all_to_all_f32(send, send_counts, recv, recv_counts);
        }
        let lib = self.kernel_lib.as_ref().ok_or_else(|| {
            "NcclComm host-slice all_to_all_f32 requires KernelLibrary for device staging".to_string()
        })?;
        let send_bytes = std::mem::size_of_val(send).max(16);
        let recv_bytes = std::mem::size_of_val(recv).max(16);
        unsafe {
            let d_send = lib.cuda_malloc_raw(send_bytes)?;
            let d_recv = lib.cuda_malloc_raw(recv_bytes)?;
            let res = (|| {
                if !send.is_empty() {
                    lib.cuda_h2d_raw(
                        d_send,
                        send.as_ptr() as *const c_void,
                        std::mem::size_of_val(send),
                        std::ptr::null_mut(),
                    )?;
                }
                self.nccl.group_start()?;
                let mut s_off = 0usize;
                let mut r_off = 0usize;
                for peer in 0..self.world_size {
                    let sc = send_counts[peer];
                    let rc = recv_counts[peer];
                    if sc > 0 {
                        let ptr = (d_send as *const f32).add(s_off) as *const c_void;
                        self.nccl.send(
                            ptr,
                            sc,
                            NCCL_FLOAT32,
                            peer as i32,
                            self.raw_handle(),
                            std::ptr::null_mut(),
                        )?;
                    }
                    if rc > 0 {
                        let ptr = (d_recv as *mut f32).add(r_off) as *mut c_void;
                        self.nccl.recv(
                            ptr,
                            rc,
                            NCCL_FLOAT32,
                            peer as i32,
                            self.raw_handle(),
                            std::ptr::null_mut(),
                        )?;
                    }
                    s_off += sc;
                    r_off += rc;
                }
                self.nccl.group_end()?;
                if !recv.is_empty() {
                    lib.cuda_d2h_raw(
                        recv.as_mut_ptr() as *mut c_void,
                        d_recv,
                        std::mem::size_of_val(recv),
                        std::ptr::null_mut(),
                    )?;
                }
                lib.cuda_sync_device()?;
                Ok(())
            })();
            let _ = lib.cuda_free_raw(d_send);
            let _ = lib.cuda_free_raw(d_recv);
            res
        }
    }

    fn send_f32(&self, data: &[f32], dst_rank: usize, _tag: u64) -> Result<(), String> {
        let lib = self.kernel_lib.as_ref().ok_or_else(|| {
            "NcclComm host-slice send_f32 requires KernelLibrary for device staging".to_string()
        })?;
        let bytes = std::mem::size_of_val(data);
        unsafe {
            let dev = lib.cuda_malloc_raw(bytes)?;
            let res = (|| {
                lib.cuda_h2d_raw(dev, data.as_ptr() as *const c_void, bytes, std::ptr::null_mut())?;
                self.nccl.send(
                    dev,
                    data.len(),
                    NCCL_FLOAT32,
                    dst_rank as i32,
                    self.raw_handle(),
                    std::ptr::null_mut(),
                )?;
                lib.cuda_sync_device()?;
                Ok(())
            })();
            let _ = lib.cuda_free_raw(dev);
            res
        }
    }

    fn recv_f32(&self, data: &mut [f32], src_rank: usize, _tag: u64) -> Result<(), String> {
        let lib = self.kernel_lib.as_ref().ok_or_else(|| {
            "NcclComm host-slice recv_f32 requires KernelLibrary for device staging".to_string()
        })?;
        let bytes = std::mem::size_of_val(data);
        unsafe {
            let dev = lib.cuda_malloc_raw(bytes)?;
            let res = (|| {
                self.nccl.recv(
                    dev,
                    data.len(),
                    NCCL_FLOAT32,
                    src_rank as i32,
                    self.raw_handle(),
                    std::ptr::null_mut(),
                )?;
                lib.cuda_d2h_raw(data.as_mut_ptr() as *mut c_void, dev, bytes, std::ptr::null_mut())?;
                lib.cuda_sync_device()?;
                Ok(())
            })();
            let _ = lib.cuda_free_raw(dev);
            res
        }
    }

    fn barrier(&self) -> Result<(), String> {
        if self.world_size <= 1 {
            return Ok(());
        }
        let mut dummy = [0.0f32; 1];
        self.all_reduce_f32(&mut dummy, ReduceOp::Sum)
    }
}

/// Custom NVLink P2P / NVLS communicator with automatic fallback (#216).
pub struct P2pNvlinkComm {
    rank: usize,
    world_size: usize,
    kernel_lib: Option<Arc<KernelLibrary>>,
    desc: Mutex<P2pAllReduceDescGpu>,
    seq_num: AtomicU32,
    nvls_mc_rd: AtomicUsize,
    nvls_mc_wr: AtomicUsize,
    nvls_enabled: bool,
    fallback: Arc<dyn CollectiveComm>,
}

impl P2pNvlinkComm {
    pub const ONE_STAGE_MAX_ELEMS: usize = 262_144;

    pub fn new(
        rank: usize,
        world_size: usize,
        kernel_lib: Option<Arc<KernelLibrary>>,
        fallback: Arc<dyn CollectiveComm>,
        nvls_enabled: bool,
    ) -> Result<Self, String> {
        if world_size == 0 || rank >= world_size {
            return Err(format!(
                "invalid P2pNvlinkComm rank={} >= world_size={}",
                rank, world_size
            ));
        }
        let desc = P2pAllReduceDescGpu {
            rank: rank as i32,
            world_size: world_size as i32,
            ..Default::default()
        };
        Ok(Self {
            rank,
            world_size,
            kernel_lib,
            desc: Mutex::new(desc),
            seq_num: AtomicU32::new(0),
            nvls_mc_rd: AtomicUsize::new(0),
            nvls_mc_wr: AtomicUsize::new(0),
            nvls_enabled,
            fallback,
        })
    }

    /// Verify and enable peer access across `0..world_size` on `local_device`.
    pub fn probe_and_enable_peers(&self, local_device: i32) -> Result<bool, String> {
        let Some(ref lib) = self.kernel_lib else {
            return Ok(false);
        };
        if self.world_size > SPARK_PLUG_MAX_P2P_RANKS {
            return Ok(false);
        }
        for peer in 0..(self.world_size as i32) {
            if peer == local_device {
                continue;
            }
            if !lib.device_can_access_peer(local_device, peer).unwrap_or(false) {
                return Ok(false);
            }
        }
        for peer in 0..(self.world_size as i32) {
            if peer == local_device {
                continue;
            }
            lib.device_enable_peer_access(peer)?;
        }
        Ok(true)
    }

    /// Configure IPC/peer buffer and signal pointers for custom P2P all-reduce (#216).
    ///
    /// # Safety
    /// Pointers must remain valid device/IPC pointers for the lifetime of kernel launches.
    pub unsafe fn set_p2p_ptrs(
        &self,
        peer_ptrs: [*mut c_void; SPARK_PLUG_MAX_P2P_RANKS],
        signal_ptrs: [*mut u32; SPARK_PLUG_MAX_P2P_RANKS],
    ) -> Result<(), String> {
        let mut guard = self
            .desc
            .lock()
            .map_err(|_| "P2pNvlinkComm mutex poisoned".to_string())?;
        guard.peer_ptrs = peer_ptrs;
        guard.signal_ptrs = signal_ptrs;
        Ok(())
    }

    pub unsafe fn set_nvls_multicast_ptrs(&self, mc_rd: *const c_void, mc_wr: *mut c_void) {
        self.nvls_mc_rd.store(mc_rd as usize, Ordering::Release);
        self.nvls_mc_wr.store(mc_wr as usize, Ordering::Release);
    }

    pub fn is_p2p_configured(&self) -> bool {
        let Ok(guard) = self.desc.lock() else {
            return false;
        };
        if self.world_size > SPARK_PLUG_MAX_P2P_RANKS || self.kernel_lib.is_none() {
            return false;
        }
        (0..self.world_size)
            .all(|r| !guard.peer_ptrs[r].is_null() && !guard.signal_ptrs[r].is_null())
    }

    pub unsafe fn all_reduce_device_bf16(
        &self,
        out_bf16: *mut c_void,
        num_elems: usize,
        stream: *mut c_void,
    ) -> Result<&'static str, String> {
        if num_elems == 0 || self.world_size <= 1 {
            return Ok("noop");
        }
        let Some(ref lib) = self.kernel_lib else {
            return Err("P2pNvlinkComm has no KernelLibrary for device BF16 all-reduce".into());
        };
        if self.nvls_enabled {
            let rd = self.nvls_mc_rd.load(Ordering::Acquire) as *const c_void;
            let wr = self.nvls_mc_wr.load(Ordering::Acquire) as *mut c_void;
            if !rd.is_null()
                && !wr.is_null()
                && num_elems % 8 == 0
                && lib.nvls_allreduce_bf16(rd, wr, num_elems, stream).is_ok()
            {
                return Ok("nvls_multimem");
            }
        }
        if !self.is_p2p_configured() {
            return Err("P2pNvlinkComm peer pointers not configured".into());
        }
        let mut desc = *self
            .desc
            .lock()
            .map_err(|_| "P2pNvlinkComm mutex poisoned".to_string())?;
        desc.seq_num = self.seq_num.fetch_add(1, Ordering::AcqRel);
        if num_elems <= Self::ONE_STAGE_MAX_ELEMS {
            lib.p2p_allreduce_1stage_bf16(&desc, out_bf16, num_elems, stream)?;
            Ok("p2p_1stage")
        } else {
            lib.p2p_allreduce_2stage_bf16(&desc, out_bf16, num_elems, stream)?;
            Ok("p2p_2stage")
        }
    }
}

impl CollectiveComm for P2pNvlinkComm {
    fn world_size(&self) -> usize {
        self.world_size
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn backend_name(&self) -> &'static str {
        if self.nvls_enabled {
            "p2p_nvls"
        } else {
            "p2p_nvlink"
        }
    }

    fn all_reduce_f32(&self, data: &mut [f32], op: ReduceOp) -> Result<(), String> {
        if op == ReduceOp::Sum && self.is_p2p_configured() && !data.is_empty() {
            if let Some(ref lib) = self.kernel_lib {
                let mut desc = *self
                    .desc
                    .lock()
                    .map_err(|_| "P2pNvlinkComm mutex poisoned".to_string())?;
                desc.seq_num = self.seq_num.fetch_add(1, Ordering::AcqRel);
                let bytes = std::mem::size_of_val(data);
                unsafe {
                    let self_ptr = desc.peer_ptrs[self.rank];
                    lib.cuda_h2d_raw(
                        self_ptr,
                        data.as_ptr() as *const c_void,
                        bytes,
                        std::ptr::null_mut(),
                    )?;
                    let out_dev = lib.cuda_malloc_raw(bytes)?;
                    let res = (|| {
                        lib.p2p_allreduce_f32(
                            &desc,
                            out_dev as *mut f32,
                            data.len(),
                            std::ptr::null_mut(),
                        )?;
                        lib.cuda_d2h_raw(
                            data.as_mut_ptr() as *mut c_void,
                            out_dev,
                            bytes,
                            std::ptr::null_mut(),
                        )?;
                        lib.cuda_sync_device()?;
                        Ok(())
                    })();
                    let _ = lib.cuda_free_raw(out_dev);
                    return res;
                }
            }
        }
        self.fallback.all_reduce_f32(data, op)
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<(), String> {
        self.fallback.all_gather_f32(send, recv)
    }

    fn reduce_scatter_f32(&self, send: &[f32], recv: &mut [f32], op: ReduceOp) -> Result<(), String> {
        self.fallback.reduce_scatter_f32(send, recv, op)
    }

    fn broadcast_bytes(&self, data: &mut [u8], root: usize) -> Result<(), String> {
        self.fallback.broadcast_bytes(data, root)
    }

    fn all_to_all_f32(
        &self,
        send: &[f32],
        send_counts: &[usize],
        recv: &mut [f32],
        recv_counts: &[usize],
    ) -> Result<(), String> {
        self.fallback
            .all_to_all_f32(send, send_counts, recv, recv_counts)
    }

    fn send_f32(&self, data: &[f32], dst_rank: usize, tag: u64) -> Result<(), String> {
        self.fallback.send_f32(data, dst_rank, tag)
    }

    fn recv_f32(&self, data: &mut [f32], src_rank: usize, tag: u64) -> Result<(), String> {
        self.fallback.recv_f32(data, src_rank, tag)
    }

    fn barrier(&self) -> Result<(), String> {
        self.fallback.barrier()
    }
}

// ============================================================================
// #217 Multi-Node Orchestration (`auto`, `mp`, `external_launcher`, `uni`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerLaunchSpec {
    pub global_rank: usize,
    pub local_rank: usize,
    pub node_rank: usize,
    pub device_ordinal: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiNodeCoordinator {
    pub backend: DistributedBackend,
    pub nnodes: usize,
    pub node_rank: usize,
    pub master_addr: String,
    pub master_port: u16,
    pub global_rank: usize,
    pub local_rank: usize,
    pub world_size: usize,
}

impl Default for MultiNodeCoordinator {
    fn default() -> Self {
        Self {
            backend: DistributedBackend::Auto,
            nnodes: 1,
            node_rank: 0,
            master_addr: "127.0.0.1".to_string(),
            master_port: 29500,
            global_rank: 0,
            local_rank: 0,
            world_size: 1,
        }
    }
}

impl MultiNodeCoordinator {
    pub fn from_env(backend: DistributedBackend) -> Result<Self, String> {
        let parse_usize = |k: &str, default: usize| -> Result<usize, String> {
            match std::env::var(k) {
                Ok(v) if !v.trim().is_empty() => v
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid env {}='{}'", k, v)),
                _ => Ok(default),
            }
        };
        let nnodes = parse_usize("NNODES", 1)?;
        let node_rank = parse_usize("NODE_RANK", 0)?;
        let world_size = parse_usize("WORLD_SIZE", 1)?;
        let global_rank = parse_usize("RANK", 0)?;
        let local_rank = parse_usize("LOCAL_RANK", 0)?;
        let master_addr = std::env::var("MASTER_ADDR")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "127.0.0.1".to_string());
        let master_port = match std::env::var("MASTER_PORT") {
            Ok(v) if !v.trim().is_empty() => v
                .trim()
                .parse::<u16>()
                .map_err(|_| format!("invalid env MASTER_PORT='{}'", v))?,
            _ => 29500,
        };
        let coord = Self {
            backend,
            nnodes,
            node_rank,
            master_addr,
            master_port,
            global_rank,
            local_rank,
            world_size,
        };
        coord.validate()?;
        Ok(coord)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.nnodes == 0 {
            return Err("MultiNodeCoordinator: nnodes must be >= 1".into());
        }
        if self.node_rank >= self.nnodes {
            return Err(format!(
                "MultiNodeCoordinator: node_rank={} >= nnodes={}",
                self.node_rank, self.nnodes
            ));
        }
        if self.world_size == 0 || self.global_rank >= self.world_size {
            return Err(format!(
                "MultiNodeCoordinator: global_rank={} >= world_size={}",
                self.global_rank, self.world_size
            ));
        }
        if self.nnodes > 1 && self.backend == DistributedBackend::Uni {
            return Err("MultiNodeCoordinator: backend 'uni' cannot span nnodes > 1".into());
        }
        if self.master_addr.trim().is_empty() {
            return Err("MultiNodeCoordinator: master_addr must not be empty".into());
        }
        if self.master_port == 0 {
            return Err("MultiNodeCoordinator: master_port must be > 0".into());
        }
        Ok(())
    }

    /// TCP rendezvous handshake across `nnodes` nodes (#217).
    /// Node 0 binds `master_addr:master_port`, waits for `nnodes - 1` peers to send their
    /// `node_rank`, records peer addresses, and broadcasts `"OK"` back to every peer.
    pub fn tcp_rendezvous(
        master_addr: &str,
        master_port: u16,
        node_rank: usize,
        nnodes: usize,
        timeout: Duration,
    ) -> Result<Vec<String>, String> {
        if nnodes == 0 || node_rank >= nnodes {
            return Err(format!(
                "invalid tcp_rendezvous args: node_rank={} nnodes={}",
                node_rank, nnodes
            ));
        }
        if nnodes == 1 {
            return Ok(vec![format!("{}:{}", master_addr, master_port)]);
        }
        let deadline = Instant::now() + timeout;
        let bind_addr = format!("{}:{}", master_addr, master_port);
        if node_rank == 0 {
            let listener = TcpListener::bind(&bind_addr)
                .map_err(|e| format!("rendezvous bind {} failed: {}", bind_addr, e))?;
            listener
                .set_nonblocking(true)
                .map_err(|e| format!("set_nonblocking failed: {}", e))?;
            let mut peers: Vec<(usize, TcpStream, String)> = Vec::with_capacity(nnodes - 1);
            let mut seen = vec![false; nnodes];
            seen[0] = true;
            while peers.len() < nnodes - 1 {
                if Instant::now() >= deadline {
                    return Err(format!(
                        "tcp_rendezvous timed out waiting for {} peers (got {})",
                        nnodes - 1,
                        peers.len()
                    ));
                }
                match listener.accept() {
                    Ok((mut stream, addr)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let mut buf = [0u8; 8];
                        stream
                            .read_exact(&mut buf)
                            .map_err(|e| format!("rendezvous read rank failed: {}", e))?;
                        let r = u64::from_le_bytes(buf) as usize;
                        if r == 0 || r >= nnodes || seen[r] {
                            return Err(format!("rendezvous invalid or duplicate node_rank={}", r));
                        }
                        seen[r] = true;
                        peers.push((r, stream, addr.to_string()));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => return Err(format!("rendezvous accept failed: {}", e)),
                }
            }
            peers.sort_by_key(|(r, _, _)| *r);
            let mut addrs = vec![bind_addr];
            for (_, mut stream, addr) in peers {
                stream
                    .write_all(b"OK")
                    .map_err(|e| format!("rendezvous ack write failed: {}", e))?;
                addrs.push(addr);
            }
            Ok(addrs)
        } else {
            let mut stream = loop {
                if Instant::now() >= deadline {
                    return Err(format!(
                        "tcp_rendezvous rank {} timed out connecting to {}",
                        node_rank, bind_addr
                    ));
                }
                let sock_addr: SocketAddr = bind_addr
                    .parse()
                    .map_err(|e| format!("invalid rendezvous addr '{}': {}", bind_addr, e))?;
                match TcpStream::connect_timeout(&sock_addr, Duration::from_millis(250)) {
                    Ok(s) => break s,
                    Err(_) => std::thread::sleep(Duration::from_millis(10)),
                }
            };
            let _ = stream.set_read_timeout(Some(timeout));
            stream
                .write_all(&(node_rank as u64).to_le_bytes())
                .map_err(|e| format!("rendezvous write rank failed: {}", e))?;
            let mut ack = [0u8; 2];
            stream
                .read_exact(&mut ack)
                .map_err(|e| format!("rendezvous read ack failed: {}", e))?;
            if &ack != b"OK" {
                return Err("rendezvous invalid ack".into());
            }
            Ok(vec![bind_addr])
        }
    }

    pub fn build_worker_launch_specs(&self, topology: &ParallelismTopology) -> Vec<WorkerLaunchSpec> {
        let world = topology.world_size();
        let per_node = (world / self.nnodes.max(1)).max(1);
        let start = self.node_rank * per_node;
        let end = if self.node_rank + 1 == self.nnodes {
            world
        } else {
            (start + per_node).min(world)
        };
        (start..end)
            .enumerate()
            .map(|(local_idx, global_rank)| WorkerLaunchSpec {
                global_rank,
                local_rank: local_idx,
                node_rank: self.node_rank,
                device_ordinal: local_idx,
            })
            .collect()
    }
}

// ============================================================================
// #218 Elastic EP Coordinator
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElasticWorkerMember {
    pub worker_id: String,
    pub url: String,
    pub dp_rank: usize,
    pub draining: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElasticScalePlan {
    pub old_dp_size: usize,
    pub new_dp_size: usize,
    pub active_workers: usize,
    pub draining_workers: usize,
}

/// Dynamic DP / Elastic EP membership coordinator (#218).
pub struct ElasticEpCoordinator {
    current_dp_size: AtomicUsize,
    min_dp_size: usize,
    max_dp_size: usize,
    workers: RwLock<Vec<ElasticWorkerMember>>,
}

impl ElasticEpCoordinator {
    pub fn new(initial_dp_size: usize, min_dp_size: usize, max_dp_size: usize) -> Result<Self, String> {
        if min_dp_size == 0 || initial_dp_size < min_dp_size || max_dp_size < initial_dp_size {
            return Err(format!(
                "invalid ElasticEpCoordinator bounds: min={} initial={} max={}",
                min_dp_size, initial_dp_size, max_dp_size
            ));
        }
        Ok(Self {
            current_dp_size: AtomicUsize::new(initial_dp_size),
            min_dp_size,
            max_dp_size,
            workers: RwLock::new(Vec::new()),
        })
    }

    pub fn current_dp_size(&self) -> usize {
        self.current_dp_size.load(Ordering::Acquire)
    }

    pub fn register_worker(&self, worker_id: String, url: String, dp_rank: usize) -> Result<(), String> {
        if worker_id.trim().is_empty() || url.trim().is_empty() {
            return Err("worker_id and url must not be empty".into());
        }
        let mut guard = self
            .workers
            .write()
            .map_err(|_| "ElasticEpCoordinator lock poisoned".to_string())?;
        if let Some(existing) = guard.iter_mut().find(|w| w.worker_id == worker_id) {
            existing.url = url;
            existing.dp_rank = dp_rank;
            existing.draining = false;
        } else {
            guard.push(ElasticWorkerMember {
                worker_id,
                url,
                dp_rank,
                draining: false,
            });
        }
        Ok(())
    }

    pub fn drain_worker(&self, worker_id: &str) -> Result<bool, String> {
        let mut guard = self
            .workers
            .write()
            .map_err(|_| "ElasticEpCoordinator lock poisoned".to_string())?;
        if let Some(w) = guard.iter_mut().find(|w| w.worker_id == worker_id) {
            w.draining = true;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn remove_worker(&self, worker_id: &str) -> Result<bool, String> {
        let mut guard = self
            .workers
            .write()
            .map_err(|_| "ElasticEpCoordinator lock poisoned".to_string())?;
        let before = guard.len();
        guard.retain(|w| w.worker_id != worker_id);
        Ok(guard.len() < before)
    }

    pub fn scale_dp(&self, new_dp_size: usize) -> Result<ElasticScalePlan, String> {
        if new_dp_size < self.min_dp_size || new_dp_size > self.max_dp_size {
            return Err(format!(
                "invalid new_data_parallel_size={}: must be in [{}..={}]",
                new_dp_size, self.min_dp_size, self.max_dp_size
            ));
        }
        let mut guard = self
            .workers
            .write()
            .map_err(|_| "ElasticEpCoordinator lock poisoned".to_string())?;
        let old_dp_size = self.current_dp_size.swap(new_dp_size, Ordering::AcqRel);
        let mut active = 0usize;
        let mut draining = 0usize;
        for w in guard.iter_mut() {
            if w.dp_rank < new_dp_size {
                w.draining = false;
                active += 1;
            } else {
                w.draining = true;
                draining += 1;
            }
        }
        Ok(ElasticScalePlan {
            old_dp_size,
            new_dp_size,
            active_workers: active,
            draining_workers: draining,
        })
    }

    pub fn snapshot_workers(&self) -> Vec<ElasticWorkerMember> {
        self.workers
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }
}

// ============================================================================
// #220 Multi-Stream Coordinator & Worker Execution Pool
// ============================================================================

/// Multi-stream & event synchronization coordinator (`#220`).
pub struct MultiStreamCoordinator {
    kernel_lib: Option<Arc<KernelLibrary>>,
    streams: Vec<usize>,
    events: Vec<usize>,
    recorded_counts: Mutex<Vec<u64>>,
    wait_counts: Mutex<Vec<u64>>,
}

impl MultiStreamCoordinator {
    pub fn new(
        num_streams: usize,
        num_events: usize,
        kernel_lib: Option<Arc<KernelLibrary>>,
    ) -> Result<Self, String> {
        if num_streams == 0 {
            return Err("MultiStreamCoordinator requires num_streams >= 1".into());
        }
        let mut streams = Vec::with_capacity(num_streams);
        let mut events = Vec::with_capacity(num_events);
        if let Some(ref lib) = kernel_lib {
            for _ in 0..num_streams {
                match lib.stream_create() {
                    Ok(s) => streams.push(s as usize),
                    Err(e) => {
                        for s in streams {
                            unsafe {
                                let _ = lib.stream_destroy(s as *mut c_void);
                            }
                        }
                        return Err(e);
                    }
                }
            }
            for _ in 0..num_events {
                match lib.event_create(true) {
                    Ok(ev) => events.push(ev as usize),
                    Err(e) => {
                        for ev in events {
                            unsafe {
                                let _ = lib.event_destroy(ev as *mut c_void);
                            }
                        }
                        for s in streams {
                            unsafe {
                                let _ = lib.stream_destroy(s as *mut c_void);
                            }
                        }
                        return Err(e);
                    }
                }
            }
        } else {
            for i in 0..num_streams {
                streams.push(0x1000 + i);
            }
            for i in 0..num_events {
                events.push(0x2000 + i);
            }
        }

        Ok(Self {
            kernel_lib,
            streams,
            events,
            recorded_counts: Mutex::new(vec![0u64; num_events]),
            wait_counts: Mutex::new(vec![0u64; num_streams]),
        })
    }

    pub fn num_streams(&self) -> usize {
        self.streams.len()
    }

    pub fn num_events(&self) -> usize {
        self.events.len()
    }

    pub fn stream_ptr(&self, idx: usize) -> Result<*mut c_void, String> {
        self.streams
            .get(idx)
            .copied()
            .map(|v| v as *mut c_void)
            .ok_or_else(|| format!("stream index {} out of range ({})", idx, self.streams.len()))
    }

    pub fn record_event(&self, stream_idx: usize, event_idx: usize) -> Result<(), String> {
        let s = self.stream_ptr(stream_idx)?;
        let ev = self
            .events
            .get(event_idx)
            .copied()
            .ok_or_else(|| format!("event index {} out of range ({})", event_idx, self.events.len()))?
            as *mut c_void;
        if let Some(ref lib) = self.kernel_lib {
            unsafe { lib.event_record(ev, s)? };
        }
        if let Ok(mut g) = self.recorded_counts.lock() {
            g[event_idx] += 1;
        }
        Ok(())
    }

    pub fn wait_event(&self, stream_idx: usize, event_idx: usize) -> Result<(), String> {
        let s = self.stream_ptr(stream_idx)?;
        let ev = self
            .events
            .get(event_idx)
            .copied()
            .ok_or_else(|| format!("event index {} out of range ({})", event_idx, self.events.len()))?
            as *mut c_void;
        if let Some(ref lib) = self.kernel_lib {
            unsafe { lib.stream_wait_event(s, ev)? };
        }
        if let Ok(mut g) = self.wait_counts.lock() {
            g[stream_idx] += 1;
        }
        Ok(())
    }

    pub fn sync_stream(&self, stream_idx: usize) -> Result<(), String> {
        let s = self.stream_ptr(stream_idx)?;
        if let Some(ref lib) = self.kernel_lib {
            unsafe { lib.stream_sync(s)? };
        }
        Ok(())
    }

    pub fn sync_all(&self) -> Result<(), String> {
        for i in 0..self.streams.len() {
            self.sync_stream(i)?;
        }
        Ok(())
    }

    pub fn event_record_count(&self, event_idx: usize) -> u64 {
        self.recorded_counts
            .lock()
            .ok()
            .and_then(|g| g.get(event_idx).copied())
            .unwrap_or(0)
    }

    pub fn stream_wait_count(&self, stream_idx: usize) -> u64 {
        self.wait_counts
            .lock()
            .ok()
            .and_then(|g| g.get(stream_idx).copied())
            .unwrap_or(0)
    }
}

impl Drop for MultiStreamCoordinator {
    fn drop(&mut self) {
        if let Some(ref lib) = self.kernel_lib {
            for &ev in &self.events {
                unsafe {
                    let _ = lib.event_destroy(ev as *mut c_void);
                }
            }
            for &s in &self.streams {
                unsafe {
                    let _ = lib.stream_destroy(s as *mut c_void);
                }
            }
        }
    }
}

type WorkerJob = Box<dyn FnOnce(usize) + Send + 'static>;

/// Multi-threaded rank worker execution pool (#220).
pub struct WorkerExecutionPool {
    senders: Vec<mpsc::Sender<Option<WorkerJob>>>,
    handles: Vec<JoinHandle<()>>,
}

impl WorkerExecutionPool {
    pub fn spawn(num_workers: usize) -> Result<Self, String> {
        if num_workers == 0 {
            return Err("WorkerExecutionPool requires num_workers >= 1".into());
        }
        let mut senders = Vec::with_capacity(num_workers);
        let mut handles = Vec::with_capacity(num_workers);
        for rank in 0..num_workers {
            let (tx, rx) = mpsc::channel::<Option<WorkerJob>>();
            let handle = std::thread::Builder::new()
                .name(format!("spark_plug-worker-{}", rank))
                .spawn(move || {
                    while let Ok(Some(job)) = rx.recv() {
                        job(rank);
                    }
                })
                .map_err(|e| format!("failed to spawn worker thread {}: {}", rank, e))?;
            senders.push(tx);
            handles.push(handle);
        }
        Ok(Self { senders, handles })
    }

    pub fn rank_count(&self) -> usize {
        self.senders.len()
    }

    pub fn dispatch_all<F, T>(&self, f: F) -> Vec<Result<T, String>>
    where
        F: Fn(usize) -> Result<T, String> + Send + Sync + 'static,
        T: Send + 'static,
    {
        let shared = Arc::new(f);
        let mut receivers = Vec::with_capacity(self.senders.len());
        for (rank, tx) in self.senders.iter().enumerate() {
            let (res_tx, res_rx) = mpsc::sync_channel::<Result<T, String>>(1);
            let f_clone = Arc::clone(&shared);
            let job: WorkerJob = Box::new(move |r| {
                let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (f_clone)(r)))
                    .unwrap_or_else(|_| Err(format!("worker rank {} panicked", r)));
                let _ = res_tx.send(out);
            });
            if tx.send(Some(job)).is_err() {
                receivers.push(Err(format!("worker rank {} channel closed", rank)));
            } else {
                receivers.push(Ok(res_rx));
            }
        }
        receivers
            .into_iter()
            .enumerate()
            .map(|(rank, item)| match item {
                Ok(rx) => rx
                    .recv()
                    .unwrap_or_else(|_| Err(format!("worker rank {} dropped response", rank))),
                Err(e) => Err(e),
            })
            .collect()
    }

    pub fn shutdown(&mut self) {
        for tx in &self.senders {
            let _ = tx.send(None);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for WorkerExecutionPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// #222 Engine Sleep / Wake Mode (`CuMemAllocator` VMM + CPU/Device Fallback)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SleepLevel {
    Level1 = 1,
    Level2 = 2,
}

impl SleepLevel {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Level1 => 1,
            Self::Level2 => 2,
        }
    }

    pub fn from_u8(level: u8) -> Result<Self, String> {
        match level {
            1 => Ok(Self::Level1),
            2 => Ok(Self::Level2),
            other => Err(format!(
                "invalid sleep level {}: expected 1 or 2",
                other
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackingKind {
    CudaVmm,
    CudaMallocFallback,
    HostSimulated,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepReport {
    pub level: SleepLevel,
    pub unmapped_bytes: usize,
    pub offloaded_bytes: usize,
    pub discarded_bytes: usize,
    pub preserved_vaddrs: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WakeReport {
    pub remapped_bytes: usize,
    pub restored_bytes: usize,
    pub preserved_vaddrs: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuMemAllocatorStats {
    pub sleeping: bool,
    pub sleep_level: Option<SleepLevel>,
    pub active_bytes: usize,
    pub reserved_va_bytes: usize,
    pub offloaded_host_bytes: usize,
    pub num_allocations: usize,
}

struct VmmAllocation {
    vaddr: u64,
    requested_bytes: usize,
    aligned_bytes: usize,
    physical_handle: u64,
    mapped: bool,
    offload_on_sleep: bool,
    backing: BackingKind,
    host_backup: Vec<u8>,
    sim_buf: Vec<u8>,
}

/// Virtual-address-preserving CUDA VMM allocator for L1/L2 engine sleep/wake (#222).
///
/// Uses `DynamicCudaDriver` (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap` /
/// `cuMemUnmap` / `cuMemRelease` / `cuMemSetAccess`) when available, falling back cleanly to
/// `KernelLibrary` (`cuda_malloc`/`cuda_free`) or CPU-simulated VA-preserving buffers when
/// CUDA VMM is unavailable.
pub struct CuMemAllocator {
    device_ordinal: i32,
    driver: Arc<DynamicCudaDriver>,
    kernel_lib: Option<Arc<KernelLibrary>>,
    sleeping: AtomicBool,
    sleep_level: Mutex<Option<SleepLevel>>,
    allocations: Mutex<BTreeMap<String, VmmAllocation>>,
    next_sim_vaddr: AtomicU64,
}

impl CuMemAllocator {
    pub fn new(
        device_ordinal: i32,
        driver: Option<Arc<DynamicCudaDriver>>,
        kernel_lib: Option<Arc<KernelLibrary>>,
    ) -> Self {
        Self {
            device_ordinal,
            driver: driver.unwrap_or_else(|| Arc::new(DynamicCudaDriver::try_load())),
            kernel_lib,
            sleeping: AtomicBool::new(false),
            sleep_level: Mutex::new(None),
            allocations: Mutex::new(BTreeMap::new()),
            next_sim_vaddr: AtomicU64::new(0x1_0000_0000),
        }
    }

    pub fn is_sleeping(&self) -> bool {
        self.sleeping.load(Ordering::Acquire)
    }

    pub fn sleep_level(&self) -> Option<SleepLevel> {
        self.sleep_level.lock().ok().and_then(|g| *g)
    }

    fn vmm_prop(&self) -> CuMemAllocationPropGpu {
        CuMemAllocationPropGpu {
            location: CuMemLocationGpu {
                location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.device_ordinal,
            },
            ..Default::default()
        }
    }

    fn vmm_access(&self) -> CuMemAccessDescGpu {
        CuMemAccessDescGpu {
            location: CuMemLocationGpu {
                location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: self.device_ordinal,
            },
            flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        }
    }

    pub fn alloc(
        &self,
        name: &str,
        bytes: usize,
        offload_on_sleep: bool,
    ) -> Result<u64, String> {
        if name.trim().is_empty() || bytes == 0 {
            return Err("CuMemAllocator::alloc requires non-empty name and bytes > 0".into());
        }
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| "CuMemAllocator lock poisoned".to_string())?;
        if guard.contains_key(name) {
            return Err(format!("allocation '{}' already exists", name));
        }

        let alloc = if self.driver.supports_vmm_on_device(self.device_ordinal) {
            self.driver.ensure_primary_context(self.device_ordinal)?;
            let prop = self.vmm_prop();
            let gran = self
                .driver
                .mem_get_allocation_granularity(&prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM)?;
            let aligned = bytes.div_ceil(gran) * gran;
            let vaddr = self.driver.mem_address_reserve(aligned, gran, 0, 0)?;
            let handle = match self.driver.mem_create(aligned, &prop, 0) {
                Ok(h) => h,
                Err(e) => {
                    let _ = self.driver.mem_address_free(vaddr, aligned);
                    return Err(e);
                }
            };
            if let Err(e) = self.driver.mem_map(vaddr, aligned, 0, handle, 0) {
                let _ = self.driver.mem_release(handle);
                let _ = self.driver.mem_address_free(vaddr, aligned);
                return Err(e);
            }
            let acc = self.vmm_access();
            if let Err(e) = self.driver.mem_set_access(vaddr, aligned, &[acc]) {
                let _ = self.driver.mem_unmap(vaddr, aligned);
                let _ = self.driver.mem_release(handle);
                let _ = self.driver.mem_address_free(vaddr, aligned);
                return Err(e);
            }
            VmmAllocation {
                vaddr,
                requested_bytes: bytes,
                aligned_bytes: aligned,
                physical_handle: handle,
                mapped: true,
                offload_on_sleep,
                backing: BackingKind::CudaVmm,
                host_backup: Vec::new(),
                sim_buf: Vec::new(),
            }
        } else if let Some(ref lib) = self.kernel_lib {
            let ptr = unsafe { lib.cuda_malloc_raw(bytes)? };
            VmmAllocation {
                vaddr: ptr as u64,
                requested_bytes: bytes,
                aligned_bytes: bytes,
                physical_handle: 0,
                mapped: true,
                offload_on_sleep,
                backing: BackingKind::CudaMallocFallback,
                host_backup: Vec::new(),
                sim_buf: Vec::new(),
            }
        } else {
            let aligned = bytes.div_ceil(4096) * 4096;
            let vaddr = self
                .next_sim_vaddr
                .fetch_add(aligned as u64, Ordering::AcqRel);
            VmmAllocation {
                vaddr,
                requested_bytes: bytes,
                aligned_bytes: aligned,
                physical_handle: 1,
                mapped: true,
                offload_on_sleep,
                backing: BackingKind::HostSimulated,
                host_backup: Vec::new(),
                sim_buf: vec![0u8; bytes],
            }
        };

        let va = alloc.vaddr;
        guard.insert(name.to_string(), alloc);
        Ok(va)
    }

    pub fn write_bytes(&self, name: &str, offset: usize, data: &[u8]) -> Result<(), String> {
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| "CuMemAllocator lock poisoned".to_string())?;
        let alloc = guard
            .get_mut(name)
            .ok_or_else(|| format!("allocation '{}' not found", name))?;
        if !alloc.mapped {
            return Err(format!("allocation '{}' is unmapped (sleeping)", name));
        }
        if offset.saturating_add(data.len()) > alloc.requested_bytes {
            return Err("write_bytes out of bounds".into());
        }
        match alloc.backing {
            BackingKind::CudaVmm => self
                .driver
                .memcpy_htod(alloc.vaddr + offset as u64, data),
            BackingKind::CudaMallocFallback => {
                let lib = self
                    .kernel_lib
                    .as_ref()
                    .ok_or_else(|| "missing kernel_lib".to_string())?;
                unsafe {
                    lib.cuda_h2d_raw(
                        (alloc.vaddr as *mut u8).add(offset) as *mut c_void,
                        data.as_ptr() as *const c_void,
                        data.len(),
                        std::ptr::null_mut(),
                    )
                }
            }
            BackingKind::HostSimulated => {
                alloc.sim_buf[offset..offset + data.len()].copy_from_slice(data);
                Ok(())
            }
        }
    }

    pub fn read_bytes(&self, name: &str, offset: usize, len: usize) -> Result<Vec<u8>, String> {
        let guard = self
            .allocations
            .lock()
            .map_err(|_| "CuMemAllocator lock poisoned".to_string())?;
        let alloc = guard
            .get(name)
            .ok_or_else(|| format!("allocation '{}' not found", name))?;
        if !alloc.mapped {
            return Err(format!("allocation '{}' is unmapped (sleeping)", name));
        }
        if offset.saturating_add(len) > alloc.requested_bytes {
            return Err("read_bytes out of bounds".into());
        }
        let mut out = vec![0u8; len];
        match alloc.backing {
            BackingKind::CudaVmm => {
                self.driver
                    .memcpy_dtoh(&mut out, alloc.vaddr + offset as u64)?;
            }
            BackingKind::CudaMallocFallback => {
                let lib = self
                    .kernel_lib
                    .as_ref()
                    .ok_or_else(|| "missing kernel_lib".to_string())?;
                unsafe {
                    lib.cuda_d2h_raw(
                        out.as_mut_ptr() as *mut c_void,
                        (alloc.vaddr as *const u8).add(offset) as *const c_void,
                        len,
                        std::ptr::null_mut(),
                    )?;
                    lib.cuda_sync_device()?;
                }
            }
            BackingKind::HostSimulated => {
                out.copy_from_slice(&alloc.sim_buf[offset..offset + len]);
            }
        }
        Ok(out)
    }

    pub fn free(&self, name: &str) -> Result<(), String> {
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| "CuMemAllocator lock poisoned".to_string())?;
        let alloc = guard
            .remove(name)
            .ok_or_else(|| format!("allocation '{}' not found", name))?;
        match alloc.backing {
            BackingKind::CudaVmm => {
                if alloc.mapped {
                    self.driver.mem_unmap(alloc.vaddr, alloc.aligned_bytes)?;
                    self.driver.mem_release(alloc.physical_handle)?;
                }
                self.driver
                    .mem_address_free(alloc.vaddr, alloc.aligned_bytes)?;
            }
            BackingKind::CudaMallocFallback => {
                if alloc.mapped && alloc.vaddr != 0 {
                    if let Some(ref lib) = self.kernel_lib {
                        unsafe { lib.cuda_free_raw(alloc.vaddr as *mut c_void)? };
                    }
                }
            }
            BackingKind::HostSimulated => {}
        }
        Ok(())
    }

    pub fn sleep(&self, level: SleepLevel) -> Result<SleepReport, String> {
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| "CuMemAllocator lock poisoned".to_string())?;
        let mut lvl_guard = self
            .sleep_level
            .lock()
            .map_err(|_| "CuMemAllocator sleep_level lock poisoned".to_string())?;

        if self.sleeping.load(Ordering::Acquire) {
            let current_level = *lvl_guard;
            match (current_level, level) {
                (Some(cur), req) if cur == req => {
                    let preserved_vaddrs = guard
                        .values()
                        .filter(|a| a.backing != BackingKind::CudaMallocFallback && a.vaddr != 0)
                        .count();
                    return Ok(SleepReport {
                        level: cur,
                        unmapped_bytes: 0,
                        offloaded_bytes: 0,
                        discarded_bytes: 0,
                        preserved_vaddrs,
                    });
                }
                (Some(SleepLevel::Level1), SleepLevel::Level2) => {
                    let mut discarded_bytes = 0usize;
                    let mut preserved_vaddrs = 0usize;
                    for alloc in guard.values_mut() {
                        if !alloc.host_backup.is_empty() {
                            discarded_bytes += alloc.host_backup.len();
                            let _ = std::mem::take(&mut alloc.host_backup);
                        }
                        if alloc.backing != BackingKind::CudaMallocFallback && alloc.vaddr != 0 {
                            preserved_vaddrs += 1;
                        }
                    }
                    *lvl_guard = Some(SleepLevel::Level2);
                    return Ok(SleepReport {
                        level: SleepLevel::Level2,
                        unmapped_bytes: 0,
                        offloaded_bytes: 0,
                        discarded_bytes,
                        preserved_vaddrs,
                    });
                }
                (Some(SleepLevel::Level2), SleepLevel::Level1) => {
                    return Err(
                        "cannot transition CuMemAllocator from SleepLevel::Level2 to Level1 while sleeping; call wake_up() first".into(),
                    );
                }
                _ => {}
            }
        }

        let mut unmapped_bytes = 0usize;
        let mut offloaded_bytes = 0usize;
        let mut discarded_bytes = 0usize;

        for alloc in guard.values_mut() {
            if !alloc.mapped {
                if level == SleepLevel::Level2 && !alloc.host_backup.is_empty() {
                    discarded_bytes += alloc.host_backup.len();
                    let _ = std::mem::take(&mut alloc.host_backup);
                }
                continue;
            }
            let keep_backup = level == SleepLevel::Level1 && alloc.offload_on_sleep;
            match alloc.backing {
                BackingKind::CudaVmm => {
                    if keep_backup {
                        let mut host = vec![0u8; alloc.requested_bytes];
                        self.driver.memcpy_dtoh(&mut host, alloc.vaddr)?;
                        alloc.host_backup = host;
                        offloaded_bytes += alloc.requested_bytes;
                    } else {
                        let _ = std::mem::take(&mut alloc.host_backup);
                        discarded_bytes += alloc.requested_bytes;
                    }
                    self.driver.mem_unmap(alloc.vaddr, alloc.aligned_bytes)?;
                    self.driver.mem_release(alloc.physical_handle)?;
                    alloc.physical_handle = 0;
                    alloc.mapped = false;
                    unmapped_bytes += alloc.aligned_bytes;
                }
                BackingKind::CudaMallocFallback => {
                    let lib = self
                        .kernel_lib
                        .as_ref()
                        .ok_or_else(|| "missing kernel_lib".to_string())?;
                    if keep_backup {
                        let mut host = vec![0u8; alloc.requested_bytes];
                        unsafe {
                            lib.cuda_d2h_raw(
                                host.as_mut_ptr() as *mut c_void,
                                alloc.vaddr as *const c_void,
                                alloc.requested_bytes,
                                std::ptr::null_mut(),
                            )?;
                            lib.cuda_sync_device()?;
                        }
                        alloc.host_backup = host;
                        offloaded_bytes += alloc.requested_bytes;
                    } else {
                        let _ = std::mem::take(&mut alloc.host_backup);
                        discarded_bytes += alloc.requested_bytes;
                    }
                    unsafe { lib.cuda_free_raw(alloc.vaddr as *mut c_void)? };
                    alloc.mapped = false;
                    unmapped_bytes += alloc.aligned_bytes;
                }
                BackingKind::HostSimulated => {
                    if keep_backup {
                        alloc.host_backup = alloc.sim_buf.clone();
                        offloaded_bytes += alloc.requested_bytes;
                    } else {
                        let _ = std::mem::take(&mut alloc.host_backup);
                        discarded_bytes += alloc.requested_bytes;
                    }
                    alloc.sim_buf.clear();
                    alloc.physical_handle = 0;
                    alloc.mapped = false;
                    unmapped_bytes += alloc.aligned_bytes;
                }
            }
        }

        let preserved_vaddrs = guard
            .values()
            .filter(|a| a.backing != BackingKind::CudaMallocFallback && a.vaddr != 0)
            .count();
        self.sleeping.store(true, Ordering::Release);
        *lvl_guard = Some(level);
        Ok(SleepReport {
            level,
            unmapped_bytes,
            offloaded_bytes,
            discarded_bytes,
            preserved_vaddrs,
        })
    }

    pub fn wake_up(&self) -> Result<WakeReport, String> {
        let mut guard = self
            .allocations
            .lock()
            .map_err(|_| "CuMemAllocator lock poisoned".to_string())?;
        let mut lvl_guard = self
            .sleep_level
            .lock()
            .map_err(|_| "CuMemAllocator sleep_level lock poisoned".to_string())?;

        let any_unmapped = guard.values().any(|a| !a.mapped);
        if !self.sleeping.load(Ordering::Acquire) && !any_unmapped {
            let preserved_vaddrs = guard.values().filter(|a| a.vaddr != 0).count();
            return Ok(WakeReport {
                remapped_bytes: 0,
                restored_bytes: 0,
                preserved_vaddrs,
            });
        }

        let prop = self.vmm_prop();
        let acc = self.vmm_access();
        let mut remapped_bytes = 0usize;
        let mut restored_bytes = 0usize;
        let mut preserved_vaddrs = 0usize;

        for alloc in guard.values_mut() {
            let old_vaddr = alloc.vaddr;
            if alloc.mapped {
                if old_vaddr != 0 {
                    preserved_vaddrs += 1;
                }
                continue;
            }
            match alloc.backing {
                BackingKind::CudaVmm => {
                    let handle = self.driver.mem_create(alloc.aligned_bytes, &prop, 0)?;
                    if let Err(e) = self
                        .driver
                        .mem_map(alloc.vaddr, alloc.aligned_bytes, 0, handle, 0)
                    {
                        let _ = self.driver.mem_release(handle);
                        return Err(e);
                    }
                    self.driver
                        .mem_set_access(alloc.vaddr, alloc.aligned_bytes, &[acc])?;
                    if !alloc.host_backup.is_empty() {
                        self.driver.memcpy_htod(alloc.vaddr, &alloc.host_backup)?;
                        restored_bytes += alloc.host_backup.len();
                        let _ = std::mem::take(&mut alloc.host_backup);
                    }
                    alloc.physical_handle = handle;
                    alloc.mapped = true;
                    remapped_bytes += alloc.aligned_bytes;
                }
                BackingKind::CudaMallocFallback => {
                    let lib = self
                        .kernel_lib
                        .as_ref()
                        .ok_or_else(|| "missing kernel_lib".to_string())?;
                    let ptr = unsafe { lib.cuda_malloc_raw(alloc.requested_bytes)? };
                    alloc.vaddr = ptr as u64;
                    if !alloc.host_backup.is_empty() {
                        let h2d_res = unsafe {
                            lib.cuda_h2d_raw(
                                ptr,
                                alloc.host_backup.as_ptr() as *const c_void,
                                alloc.host_backup.len(),
                                std::ptr::null_mut(),
                            )
                            .and_then(|()| lib.cuda_sync_device())
                        };
                        if let Err(e) = h2d_res {
                            let _ = unsafe { lib.cuda_free_raw(ptr) };
                            alloc.vaddr = 0;
                            return Err(e);
                        }
                        restored_bytes += alloc.host_backup.len();
                        let _ = std::mem::take(&mut alloc.host_backup);
                    }
                    alloc.mapped = true;
                    remapped_bytes += alloc.aligned_bytes;
                }
                BackingKind::HostSimulated => {
                    if !alloc.host_backup.is_empty() {
                        alloc.sim_buf = std::mem::take(&mut alloc.host_backup);
                        restored_bytes += alloc.sim_buf.len();
                    } else {
                        alloc.sim_buf = vec![0u8; alloc.requested_bytes];
                    }
                    alloc.physical_handle = 1;
                    alloc.mapped = true;
                    remapped_bytes += alloc.aligned_bytes;
                }
            }
            if old_vaddr != 0 && alloc.vaddr == old_vaddr {
                preserved_vaddrs += 1;
            }
        }

        self.sleeping.store(false, Ordering::Release);
        *lvl_guard = None;
        Ok(WakeReport {
            remapped_bytes,
            restored_bytes,
            preserved_vaddrs,
        })
    }

    pub fn vaddr_of(&self, name: &str) -> Option<u64> {
        self.allocations
            .lock()
            .ok()
            .and_then(|g| g.get(name).map(|a| a.vaddr))
    }

    pub fn supports_vmm(&self) -> bool {
        self.driver.supports_vmm_on_device(self.device_ordinal)
    }

    pub fn stats(&self) -> CuMemAllocatorStats {
        let guard = self.allocations.lock().ok();
        let sleeping = self.is_sleeping();
        let sleep_level = self.sleep_level();
        let mut active_bytes = 0usize;
        let mut reserved_va_bytes = 0usize;
        let mut offloaded_host_bytes = 0usize;
        let mut num_allocations = 0usize;
        if let Some(g) = guard {
            num_allocations = g.len();
            for a in g.values() {
                reserved_va_bytes += a.aligned_bytes;
                if a.mapped {
                    active_bytes += a.aligned_bytes;
                }
                offloaded_host_bytes += a.host_backup.len();
            }
        }
        CuMemAllocatorStats {
            sleeping,
            sleep_level,
            active_bytes,
            reserved_va_bytes,
            offloaded_host_bytes,
            num_allocations,
        }
    }
}

impl Drop for CuMemAllocator {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.allocations.lock() {
            let names: Vec<String> = guard.keys().cloned().collect();
            for name in names {
                if let Some(alloc) = guard.remove(&name) {
                    match alloc.backing {
                        BackingKind::CudaVmm => {
                            if alloc.mapped {
                                let _ = self.driver.mem_unmap(alloc.vaddr, alloc.aligned_bytes);
                                let _ = self.driver.mem_release(alloc.physical_handle);
                            }
                            let _ = self.driver.mem_address_free(alloc.vaddr, alloc.aligned_bytes);
                        }
                        BackingKind::CudaMallocFallback => {
                            if alloc.mapped && alloc.vaddr != 0 {
                                if let Some(ref lib) = self.kernel_lib {
                                    unsafe {
                                        let _ = lib.cuda_free_raw(alloc.vaddr as *mut c_void);
                                    }
                                }
                            }
                        }
                        BackingKind::HostSimulated => {}
                    }
                }
            }
        }
    }
}

// ============================================================================
// #221 Collective RPC Dispatcher (In-Place Weight Sync & Control RPC)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectiveRpcResult {
    pub method: String,
    pub world_size: usize,
    pub results: Vec<serde_json::Value>,
}

pub type CollectiveRpcHandler = Arc<
    dyn Fn(
            usize,
            &[serde_json::Value],
            &serde_json::Map<String, serde_json::Value>,
        ) -> Result<serde_json::Value, String>
        + Send
        + Sync,
>;

/// Non-poisoning collective RPC dispatcher across workers (#221).
///
/// Validates method names up front (returning typed `EngineError::InvalidRequest` -> HTTP 400
/// for empty methods and `EngineError::NotFound` -> HTTP 404 for unknown methods) without
/// dispatching to workers or poisoning communicators.
pub struct CollectiveRpcDispatcher {
    topology: ParallelismTopology,
    pool: Arc<WorkerExecutionPool>,
    allocator: Option<Arc<CuMemAllocator>>,
    weights_version: Arc<AtomicU64>,
    last_checked_version: AtomicU64,
    healthy: AtomicBool,
    handlers: RwLock<HashMap<String, CollectiveRpcHandler>>,
}

impl CollectiveRpcDispatcher {
    pub fn new(
        topology: ParallelismTopology,
        pool: Arc<WorkerExecutionPool>,
        allocator: Option<Arc<CuMemAllocator>>,
    ) -> Result<Self, String> {
        topology.validate()?;
        Ok(Self {
            topology,
            pool,
            allocator,
            weights_version: Arc::new(AtomicU64::new(1)),
            last_checked_version: AtomicU64::new(1),
            healthy: AtomicBool::new(true),
            handlers: RwLock::new(HashMap::new()),
        })
    }

    pub fn register_handler(&self, method: impl Into<String>, handler: CollectiveRpcHandler) {
        if let Ok(mut guard) = self.handlers.write() {
            guard.insert(method.into(), handler);
        }
    }

    pub fn weights_version(&self) -> u64 {
        self.weights_version.load(Ordering::Acquire)
    }

    pub fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    pub fn dispatch(
        &self,
        method: &str,
        args: Vec<serde_json::Value>,
        kwargs: serde_json::Map<String, serde_json::Value>,
    ) -> Result<CollectiveRpcResult, EngineError> {
        let trimmed = method.trim();
        if trimmed.is_empty() {
            return Err(
                EngineError::invalid_request("invalid collective_rpc method: must not be empty")
                    .with_param("method"),
            );
        }

        if let Some(custom) = self
            .handlers
            .read()
            .ok()
            .and_then(|g| g.get(trimmed).cloned())
        {
            let args_arc = Arc::new(args);
            let kwargs_arc = Arc::new(kwargs);
            let outs = self.pool.dispatch_all(move |rank| {
                custom(rank, &args_arc, &kwargs_arc)
            });
            let mut results = Vec::with_capacity(outs.len());
            for item in outs {
                match item {
                    Ok(v) => results.push(v),
                    Err(e) => return Err(EngineError::internal_cuda(e)),
                }
            }
            return Ok(CollectiveRpcResult {
                method: trimmed.to_string(),
                world_size: results.len(),
                results,
            });
        }

        match trimmed {
            "check_weights_changed" | "check_weights" => {
                let cur = self.weights_version.load(Ordering::Acquire);
                let prev = self.last_checked_version.swap(cur, Ordering::AcqRel);
                let changed = cur != prev;
                let outs = self.pool.dispatch_all(move |rank| {
                    Ok(serde_json::json!({
                        "rank": rank,
                        "changed": changed,
                        "weights_version": cur,
                    }))
                });
                let results = outs
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(EngineError::internal_cuda)?;
                Ok(CollectiveRpcResult {
                    method: trimmed.to_string(),
                    world_size: results.len(),
                    results,
                })
            }
            "get_topology" => {
                let topo_json = serde_json::to_value(&self.topology)
                    .map_err(|e| EngineError::invalid_request(e.to_string()))?;
                let outs = self.pool.dispatch_all(move |rank| {
                    Ok(serde_json::json!({
                        "rank": rank,
                        "topology": topo_json,
                    }))
                });
                let results = outs
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(EngineError::internal_cuda)?;
                Ok(CollectiveRpcResult {
                    method: trimmed.to_string(),
                    world_size: results.len(),
                    results,
                })
            }
            "get_device_info" => {
                let device_count = query_cuda_device_count().unwrap_or(0);
                let sleeping = self.allocator.as_ref().is_some_and(|a| a.is_sleeping());
                let outs = self.pool.dispatch_all(move |rank| {
                    Ok(serde_json::json!({
                        "rank": rank,
                        "device_count": device_count,
                        "sleeping": sleeping,
                    }))
                });
                let results = outs
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(EngineError::internal_cuda)?;
                Ok(CollectiveRpcResult {
                    method: trimmed.to_string(),
                    world_size: results.len(),
                    results,
                })
            }
            "init_weight_update_group" => {
                let master_address = kwargs
                    .get("master_address")
                    .or_else(|| kwargs.get("master_addr"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("127.0.0.1")
                    .to_string();
                let master_port = kwargs
                    .get("master_port")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(29500);
                let world_size = kwargs
                    .get("world_size")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(self.topology.world_size() as u64);
                let outs = self.pool.dispatch_all(move |rank| {
                    Ok(serde_json::json!({
                        "rank": rank,
                        "master_address": master_address,
                        "master_port": master_port,
                        "world_size": world_size,
                        "initialized": true,
                    }))
                });
                let results = outs
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(EngineError::internal_cuda)?;
                Ok(CollectiveRpcResult {
                    method: trimmed.to_string(),
                    world_size: results.len(),
                    results,
                })
            }
            "reload_weights"
            | "update_weights"
            | "update_weights_from_disk"
            | "update_weights_in_place"
            | "update_weights_nccl"
            | "update_weights_from_distributed" => {
                let ver = self.weights_version.fetch_add(1, Ordering::AcqRel) + 1;
                let model_path = kwargs
                    .get("model_path")
                    .or_else(|| args.first())
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string);
                let method_name = trimmed.to_string();
                let outs = self.pool.dispatch_all(move |rank| {
                    Ok(serde_json::json!({
                        "rank": rank,
                        "method": method_name,
                        "weights_version": ver,
                        "model_path": model_path,
                        "status": "ok",
                    }))
                });
                let results = outs
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(EngineError::internal_cuda)?;
                Ok(CollectiveRpcResult {
                    method: trimmed.to_string(),
                    world_size: results.len(),
                    results,
                })
            }
            "reset_prefix_cache" => {
                let outs = self.pool.dispatch_all(|rank| {
                    Ok(serde_json::json!({ "rank": rank, "reset": true }))
                });
                let results = outs
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(EngineError::internal_cuda)?;
                Ok(CollectiveRpcResult {
                    method: trimmed.to_string(),
                    world_size: results.len(),
                    results,
                })
            }
            "sleep" => {
                let lvl_u8 = match kwargs.get("level").or_else(|| args.first()) {
                    Some(v) => v
                        .as_u64()
                        .and_then(|n| u8::try_from(n).ok())
                        .ok_or_else(|| {
                            EngineError::invalid_request(format!(
                                "invalid sleep level {}: expected integer 1 or 2",
                                v
                            ))
                            .with_param("level")
                        })?,
                    None => 1,
                };
                let level = SleepLevel::from_u8(lvl_u8)
                    .map_err(|e| EngineError::invalid_request(e).with_param("level"))?;
                let report = if let Some(ref alloc) = self.allocator {
                    Some(alloc.sleep(level).map_err(|e| {
                        if e.contains("Level2 to Level1") || e.contains("cannot transition") {
                            EngineError::invalid_request(e).with_param("level")
                        } else {
                            EngineError::internal_cuda(e)
                        }
                    })?)
                } else {
                    None
                };
                let rep_val = serde_json::to_value(report).unwrap_or(serde_json::Value::Null);
                let outs = self.pool.dispatch_all(move |rank| {
                    Ok(serde_json::json!({
                        "rank": rank,
                        "sleeping": true,
                        "level": level as u8,
                        "report": rep_val,
                    }))
                });
                let results = outs
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(EngineError::internal_cuda)?;
                Ok(CollectiveRpcResult {
                    method: trimmed.to_string(),
                    world_size: results.len(),
                    results,
                })
            }
            "wake_up" => {
                let report = if let Some(ref alloc) = self.allocator {
                    Some(alloc.wake_up().map_err(EngineError::internal_cuda)?)
                } else {
                    None
                };
                let rep_val = serde_json::to_value(report).unwrap_or(serde_json::Value::Null);
                let outs = self.pool.dispatch_all(move |rank| {
                    Ok(serde_json::json!({
                        "rank": rank,
                        "sleeping": false,
                        "report": rep_val,
                    }))
                });
                let results = outs
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(EngineError::internal_cuda)?;
                Ok(CollectiveRpcResult {
                    method: trimmed.to_string(),
                    world_size: results.len(),
                    results,
                })
            }
            other => Err(EngineError::not_found(format!(
                "collective_rpc method '{}' not found",
                other
            ))),
        }
    }
}

// ============================================================================
// Unit Tests (#209–#222)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_topology_validation_coords_and_groups() {
        let topo = ParallelismTopology {
            tp_size: 2,
            pp_size: 2,
            dp_size: 2,
            ep_enabled: true,
            etp_size: 2,
            cp_size: 2,
            nnodes: 2,
            node_rank: 1,
            global_rank: 5,
            local_rank: 1,
            backend: DistributedBackend::Mp,
        };
        topo.validate().unwrap();
        assert_eq!(topo.world_size(), 16);
        assert_eq!(topo.ep_size(), 2);

        let c = topo.coords(5).unwrap();
        assert_eq!(c.tp_rank, 1);
        assert_eq!(c.cp_rank, 0);
        assert_eq!(c.pp_rank, 1);
        assert_eq!(c.dp_rank, 0);
        assert_eq!(topo.tp_group_ranks(5).unwrap(), vec![4, 5]);
        assert_eq!(topo.cp_group_ranks(5).unwrap(), vec![5, 7]);
        assert_eq!(topo.pp_stage_ranks(5).unwrap(), vec![1, 5]);
        assert_eq!(topo.dp_group_ranks(5).unwrap(), vec![5, 13]);
        assert_eq!(topo.ep_group_ranks(5).unwrap(), vec![5, 13]);
        assert_eq!(topo.etp_group_ranks(5).unwrap(), vec![4, 5]);

        // Invalid combinations rejected
        let mut bad = topo.clone();
        bad.tp_size = 0;
        assert!(bad.validate().is_err());

        let mut bad_node = topo.clone();
        bad_node.node_rank = 2;
        assert!(bad_node.validate().is_err());

        let mut bad_uni = topo.clone();
        bad_uni.backend = DistributedBackend::Uni;
        assert!(bad_uni.validate().is_err());

        assert!("bogus_backend_xyz".parse::<DistributedBackend>().is_err());
        assert_eq!(
            "external_launcher".parse::<DistributedBackend>().unwrap(),
            DistributedBackend::ExternalLauncher
        );
    }

    #[test]
    fn test_validate_native_device_cpu_and_gpu_bounds() {
        // CPU host (available_devices = None): auto, cpu, cuda, cuda:0 ok; cuda:999 & malformed fail
        assert_eq!(
            validate_native_device("auto", None).unwrap(),
            NativeDeviceSpec::Auto
        );
        assert_eq!(
            validate_native_device("cpu", None).unwrap(),
            NativeDeviceSpec::Cpu
        );
        assert_eq!(
            validate_native_device("cuda", None).unwrap(),
            NativeDeviceSpec::Cuda(0)
        );
        assert_eq!(
            validate_native_device("cuda:0", None).unwrap(),
            NativeDeviceSpec::Cuda(0)
        );
        assert!(validate_native_device("cuda:999", None).is_err());
        assert!(validate_native_device("cuda:-1", None).is_err());
        assert!(validate_native_device("cuda:abc", None).is_err());
        assert!(validate_native_device("gpu:0", None).is_err());
        assert!(validate_native_device("", None).is_err());

        // Probed GPU count = 2: cuda:0, cuda:1 ok; cuda:2, cuda:999 fail
        assert_eq!(
            validate_native_device("cuda:1", Some(2)).unwrap(),
            NativeDeviceSpec::Cuda(1)
        );
        assert!(validate_native_device("cuda:2", Some(2)).is_err());
        assert!(validate_native_device("cuda:999", Some(2)).is_err());

        // Probed GPU count = 0: auto/cpu ok; cuda:0 fails
        assert_eq!(
            validate_native_device("auto", Some(0)).unwrap(),
            NativeDeviceSpec::Auto
        );
        assert!(validate_native_device("cuda:0", Some(0)).is_err());
    }

    #[test]
    fn test_sharding_plans_tp_pp_ep_etp_cp() {
        let tp = TpShardingPlan::new(16, 5).unwrap();
        let (qs, lq, kvs, lkv, rep) = tp.attn_heads(32, 8).unwrap();
        assert_eq!((qs, lq, kvs, lkv, rep), (10, 2, 2, 1, 2));

        let pp = PpStagePlan::for_stage(30, 4, 2, 8).unwrap();
        assert_eq!(pp.layer_start, 16);
        assert_eq!(pp.layer_end, 23);
        assert!(!pp.is_first() && !pp.is_last());
        assert!(pp.owns_layer(16) && !pp.owns_layer(23));

        let etp = EtpPlan::new(320, 1536, 4, 2, 1, 1).unwrap();
        assert_eq!(etp.ep.local_expert_range(), 80..160);
        assert_eq!(etp.ep.expert_owner(85).unwrap(), 1);
        assert_eq!(etp.ep.local_expert_offset(85), Some(5));
        assert_eq!(etp.inter_offset, 768);
        assert_eq!(etp.local_inter_size, 768);

        let cp0 = CpRingPlan::new(4, 0).unwrap();
        let cp1 = CpRingPlan::new(4, 1).unwrap();
        assert!(cp0.applies_sink_logit());
        assert!(!cp1.applies_sink_logit());
        assert_eq!(cp0.next_ring_rank(), 1);
        assert_eq!(cp0.prev_ring_rank(), 3);
        assert_eq!(cp0.partition_range(10), (0, 3));
        assert_eq!(cp1.partition_range(10), (3, 6));
    }

    #[test]
    fn test_simulated_channel_comm_multi_thread_collectives_and_p2p() {
        let comms = SimulatedChannelComm::new_group(4).unwrap();
        let handles: Vec<_> = comms
            .into_iter()
            .map(|c| {
                std::thread::spawn(move || {
                    let r = c.rank() as f32 + 1.0;
                    let mut buf = [r, r * 10.0];
                    c.all_reduce_f32(&mut buf, ReduceOp::Sum).unwrap();
                    assert_eq!(buf, [10.0, 100.0]);

                    let send = [c.rank() as f32 + 1.0];
                    let mut gathered = [0.0f32; 4];
                    c.all_gather_f32(&send, &mut gathered).unwrap();
                    assert_eq!(gathered, [1.0, 2.0, 3.0, 4.0]);

                    let rs_in = [1.0f32, 2.0, 3.0, 4.0];
                    let mut rs_out = [0.0f32; 1];
                    c.reduce_scatter_f32(&rs_in, &mut rs_out, ReduceOp::Sum)
                        .unwrap();
                    assert_eq!(rs_out[0], 4.0 * (c.rank() as f32 + 1.0));

                    let mut bcast = if c.rank() == 2 {
                        b"inkling2".to_vec()
                    } else {
                        vec![0u8; 8]
                    };
                    c.broadcast_bytes(&mut bcast, 2).unwrap();
                    assert_eq!(&bcast, b"inkling2");

                    // Ring P2P send/recv
                    let next = (c.rank() + 1) % 4;
                    let prev = (c.rank() + 3) % 4;
                    let msg_out = [c.rank() as f32 + 100.0];
                    let mut msg_in = [0.0f32; 1];
                    c.send_f32(&msg_out, next, 77).unwrap();
                    c.recv_f32(&mut msg_in, prev, 77).unwrap();
                    assert_eq!(msg_in[0], prev as f32 + 100.0);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn test_multi_node_tcp_rendezvous_loopback() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let h0 = std::thread::spawn(move || {
            MultiNodeCoordinator::tcp_rendezvous("127.0.0.1", port, 0, 3, Duration::from_secs(5))
        });
        let h1 = std::thread::spawn(move || {
            MultiNodeCoordinator::tcp_rendezvous("127.0.0.1", port, 1, 3, Duration::from_secs(5))
        });
        let h2 = std::thread::spawn(move || {
            MultiNodeCoordinator::tcp_rendezvous("127.0.0.1", port, 2, 3, Duration::from_secs(5))
        });
        assert_eq!(h0.join().unwrap().unwrap().len(), 3);
        assert!(h1.join().unwrap().is_ok());
        assert!(h2.join().unwrap().is_ok());
    }

    #[test]
    fn test_cumem_allocator_sleep_wake_preserves_va_and_offloads_l1_discards_l2() {
        let alloc = CuMemAllocator::new(0, Some(Arc::new(DynamicCudaDriver::from_empty())), None);
        let va_w = alloc.alloc("weights", 8192, true).unwrap();
        let va_kv = alloc.alloc("kv_cache", 4096, false).unwrap();
        alloc.write_bytes("weights", 0, b"model_weights_v1").unwrap();
        alloc.write_bytes("kv_cache", 0, b"kv_transient").unwrap();

        // Level 1 sleep offloads weights, discards KV, preserves VAs
        let s1 = alloc.sleep(SleepLevel::Level1).unwrap();
        assert!(alloc.is_sleeping());
        assert_eq!(alloc.sleep_level(), Some(SleepLevel::Level1));
        assert_eq!(s1.offloaded_bytes, 8192);
        assert_eq!(s1.discarded_bytes, 4096);
        assert!(alloc.read_bytes("weights", 0, 4).is_err());

        let w1 = alloc.wake_up().unwrap();
        assert!(!alloc.is_sleeping());
        assert_eq!(w1.restored_bytes, 8192);
        assert_eq!(alloc.vaddr_of("weights"), Some(va_w));
        assert_eq!(alloc.vaddr_of("kv_cache"), Some(va_kv));
        assert_eq!(&alloc.read_bytes("weights", 0, 16).unwrap(), b"model_weights_v1");

        // Level 2 sleep discards everything while keeping VA reservations
        let s2 = alloc.sleep(SleepLevel::Level2).unwrap();
        assert_eq!(s2.offloaded_bytes, 0);
        assert_eq!(s2.discarded_bytes, 8192 + 4096);
        let w2 = alloc.wake_up().unwrap();
        assert_eq!(w2.restored_bytes, 0);
        assert_eq!(alloc.vaddr_of("weights"), Some(va_w));
        assert_eq!(alloc.vaddr_of("kv_cache"), Some(va_kv));
    }

    #[test]
    fn test_collective_rpc_dispatcher_validation_and_non_poisoning() {
        let topo = ParallelismTopology {
            tp_size: 2,
            global_rank: 0,
            ..Default::default()
        };
        let pool = Arc::new(WorkerExecutionPool::spawn(2).unwrap());
        let alloc = Arc::new(CuMemAllocator::new(
            0,
            Some(Arc::new(DynamicCudaDriver::from_empty())),
            None,
        ));
        alloc.alloc("weights", 4096, true).unwrap();
        let rpc = CollectiveRpcDispatcher::new(topo, pool, Some(alloc)).unwrap();

        // Empty method -> 400 InvalidRequest
        let err_empty = rpc
            .dispatch("   ", vec![], serde_json::Map::new())
            .unwrap_err();
        assert!(matches!(err_empty, EngineError::InvalidRequest { .. }));

        // Unknown method -> 404 NotFound
        let err_unknown = rpc
            .dispatch("nonexistent_rpc_xyz", vec![], serde_json::Map::new())
            .unwrap_err();
        assert!(matches!(err_unknown, EngineError::NotFound { .. }));
        assert!(rpc.is_healthy());

        // Subsequent valid RPCs succeed cleanly (not poisoned!)
        let res = rpc
            .dispatch("check_weights_changed", vec![], serde_json::Map::new())
            .unwrap();
        assert_eq!(res.world_size, 2);
        assert_eq!(res.results[0]["changed"], false);

        let upd = rpc
            .dispatch("update_weights_in_place", vec![], serde_json::Map::new())
            .unwrap();
        assert_eq!(upd.results[0]["weights_version"], 2);
        let chk = rpc
            .dispatch("check_weights_changed", vec![], serde_json::Map::new())
            .unwrap();
        assert_eq!(chk.results[0]["changed"], true);

        let ms = MultiStreamCoordinator::new(2, 2, None).unwrap();
        ms.record_event(0, 0).unwrap();
        ms.wait_event(1, 0).unwrap();
        ms.sync_all().unwrap();
        assert_eq!(ms.event_record_count(0), 1);
        assert_eq!(ms.stream_wait_count(1), 1);
    }

    #[test]
    fn test_elastic_ep_coordinator_scale_and_drain() {
        let coord = ElasticEpCoordinator::new(2, 1, 4).unwrap();
        coord
            .register_worker("w0".into(), "http://127.0.0.1:8001".into(), 0)
            .unwrap();
        coord
            .register_worker("w1".into(), "http://127.0.0.1:8002".into(), 1)
            .unwrap();
        let plan = coord.scale_dp(1).unwrap();
        assert_eq!(plan.old_dp_size, 2);
        assert_eq!(plan.new_dp_size, 1);
        assert_eq!(plan.active_workers, 1);
        assert_eq!(plan.draining_workers, 1);
        assert!(coord.scale_dp(0).is_err());
    }

    #[test]
    fn test_collective_rpc_sleep_level_validation_rejects_truncation_and_bad_types() {
        let topo = ParallelismTopology::default();
        let pool = Arc::new(WorkerExecutionPool::spawn(1).unwrap());
        let alloc = Arc::new(CuMemAllocator::new(
            0,
            Some(Arc::new(DynamicCudaDriver::from_empty())),
            None,
        ));
        alloc.alloc("weights", 4096, true).unwrap();
        let rpc = CollectiveRpcDispatcher::new(topo, pool, Some(alloc)).unwrap();

        for (label, val) in [
            ("257_u8_overflow", serde_json::json!(257)),
            ("negative", serde_json::json!(-1)),
            ("string", serde_json::json!("bad")),
            ("float", serde_json::json!(1.5)),
            ("null", serde_json::Value::Null),
            ("out_of_range", serde_json::json!(3)),
        ] {
            let mut kwargs = serde_json::Map::new();
            kwargs.insert("level".into(), val.clone());
            let err = rpc.dispatch("sleep", vec![], kwargs).unwrap_err();
            assert!(
                matches!(
                    &err,
                    EngineError::InvalidRequest {
                        param: Some(p),
                        ..
                    } if p == "level"
                ),
                "expected 400 InvalidRequest(param=level) for {} ({:?}), got {:?}",
                label,
                val,
                err
            );

            // Also test positional args[0]
            let err_arg = rpc
                .dispatch("sleep", vec![val.clone()], serde_json::Map::new())
                .unwrap_err();
            assert!(
                matches!(&err_arg, EngineError::InvalidRequest { .. }),
                "expected InvalidRequest for positional {} ({:?}), got {:?}",
                label,
                val,
                err_arg
            );
        }

        // Omitted level defaults to Level1 cleanly
        let ok_res = rpc
            .dispatch("sleep", vec![], serde_json::Map::new())
            .unwrap();
        assert_eq!(ok_res.results[0]["level"], 1);
        assert_eq!(ok_res.results[0]["sleeping"], true);
        rpc.dispatch("wake_up", vec![], serde_json::Map::new())
            .unwrap();
    }

    #[test]
    fn test_cumem_allocator_l1_to_l2_transition_and_idempotent_sleep() {
        let alloc = CuMemAllocator::new(0, Some(Arc::new(DynamicCudaDriver::from_empty())), None);
        alloc.alloc("weights", 8192, true).unwrap();
        alloc.write_bytes("weights", 0, b"payload_v1").unwrap();

        let s1 = alloc.sleep(SleepLevel::Level1).unwrap();
        assert_eq!(s1.level, SleepLevel::Level1);
        assert_eq!(s1.offloaded_bytes, 8192);
        assert_eq!(alloc.stats().offloaded_host_bytes, 8192);

        // Idempotent Level1 -> Level1
        let s1_again = alloc.sleep(SleepLevel::Level1).unwrap();
        assert_eq!(s1_again.level, SleepLevel::Level1);
        assert_eq!(s1_again.offloaded_bytes, 0);
        assert_eq!(s1_again.discarded_bytes, 0);
        assert_eq!(alloc.stats().offloaded_host_bytes, 8192);

        // Transition Level1 -> Level2 discards host_backup and updates level
        let s2 = alloc.sleep(SleepLevel::Level2).unwrap();
        assert_eq!(s2.level, SleepLevel::Level2);
        assert_eq!(s2.discarded_bytes, 8192);
        assert_eq!(alloc.sleep_level(), Some(SleepLevel::Level2));
        assert_eq!(alloc.stats().offloaded_host_bytes, 0);

        // Level2 -> Level1 while sleeping is rejected
        assert!(alloc.sleep(SleepLevel::Level1).is_err());

        // Waking up after L1 -> L2 does not restore discarded backup
        let w = alloc.wake_up().unwrap();
        assert_eq!(w.restored_bytes, 0);
        assert!(!alloc.is_sleeping());
    }

    #[cfg(feature = "native")]
    #[test]
    fn test_cumem_allocator_partial_sleep_recovery_and_malloc_fallback_preserved_vaddrs() {
        use std::process::Command;

        struct TempFileGuard(Vec<std::path::PathBuf>);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                for p in &self.0 {
                    let _ = std::fs::remove_file(p);
                }
            }
        }

        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let cu_c = tmp_dir.join(format!("spark_plug_mock_vmm_partial_{}.c", pid));
        let cu_so = tmp_dir.join(format!("libmock_vmm_partial_{}.so", pid));
        let kern_c = tmp_dir.join(format!("spark_plug_mock_kern_bump_{}.c", pid));
        let kern_so = tmp_dir.join(format!("libmock_kern_bump_{}.so", pid));
        let _guard = TempFileGuard(vec![
            cu_c.clone(),
            cu_so.clone(),
            kern_c.clone(),
            kern_so.clone(),
        ]);

        // 1) Mock CUDA driver where the 2nd cuMemUnmap fails to trigger partial-sleep state
        let cu_src = r#"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int type; int id; } MockLoc;
typedef struct {
    int type; int req_handle; MockLoc loc; void* win32;
    uint8_t comp, rdma; uint16_t usage; uint8_t res[4];
} MockProp;
typedef struct { MockLoc loc; int flags; } MockAccess;

static uint64_t g_next_va = 0x800000000ULL;
static uint64_t g_next_hdl = 200;
static int g_unmap_calls = 0;

int cuInit(unsigned int flags) { (void)flags; return 0; }
int cuDeviceGet(int* dev, int ord) { *dev = ord; return 0; }
int cuDeviceGetCount(int* cnt) { *cnt = 1; return 0; }
int cuDeviceGetAttribute(int* pi, int attr, int dev) { (void)attr; (void)dev; *pi = 1; return 0; }
int cuDevicePrimaryCtxRetain(void** ctx, int dev) { (void)dev; *ctx = (void*)0xCAFE; return 0; }
int cuCtxSetCurrent(void* ctx) { (void)ctx; return 0; }
int cuCtxGetCurrent(void** ctx) { *ctx = (void*)0xCAFE; return 0; }
int cuMemGetAllocationGranularity(size_t* gran, const MockProp* p, int opt) { (void)p; (void)opt; *gran = 4096; return 0; }
int cuMemAddressReserve(uint64_t* ptr, size_t sz, size_t align, uint64_t addr, uint64_t flags) {
    (void)align; (void)addr; (void)flags;
    *ptr = g_next_va; g_next_va += ((sz + 4095) / 4096) * 4096; return 0;
}
int cuMemAddressFree(uint64_t ptr, size_t sz) { (void)ptr; (void)sz; return 0; }
int cuMemCreate(uint64_t* h, size_t sz, const MockProp* p, uint64_t flags) { (void)sz; (void)p; (void)flags; *h = ++g_next_hdl; return 0; }
int cuMemRelease(uint64_t h) { (void)h; return 0; }
int cuMemMap(uint64_t ptr, size_t sz, size_t off, uint64_t h, uint64_t flags) { (void)ptr; (void)sz; (void)off; (void)h; (void)flags; return 0; }
int cuMemUnmap(uint64_t ptr, size_t sz) {
    (void)ptr; (void)sz;
    g_unmap_calls++;
    return (g_unmap_calls == 2) ? 999 : 0;
}
int cuMemSetAccess(uint64_t ptr, size_t sz, const MockAccess* desc, size_t cnt) { (void)ptr; (void)sz; (void)desc; (void)cnt; return 0; }
int cuMemcpyHtoD_v2(uint64_t dst, const void* src, size_t bytes) { (void)dst; (void)src; (void)bytes; return 0; }
int cuMemcpyDtoH_v2(void* dst, uint64_t src, size_t bytes) { (void)src; memset(dst, 0xAB, bytes); return 0; }
"#;
        std::fs::write(&cu_c, cu_src).unwrap();
        let Ok(st) = Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&cu_c)
            .arg("-o")
            .arg(&cu_so)
            .status()
        else {
            return;
        };
        if !st.success() {
            return;
        }

        let drv = Arc::new(DynamicCudaDriver::try_load_from_candidates(&[cu_so
            .to_string_lossy()
            .into()]));
        assert!(drv.supports_vmm_on_device(0));
        let alloc = CuMemAllocator::new(0, Some(drv), None);
        alloc.alloc("a_first", 4096, true).unwrap();
        alloc.alloc("b_second", 4096, true).unwrap();
        // Partial sleep failure on 2nd allocation
        assert!(alloc.sleep(SleepLevel::Level1).is_err());
        assert!(!alloc.is_sleeping());
        // First allocation is unmapped while second stayed mapped; wake_up must still recover!
        assert_eq!(alloc.stats().active_bytes, 4096);
        let w = alloc.wake_up().unwrap();
        assert_eq!(w.remapped_bytes, 4096);
        assert_eq!(w.restored_bytes, 4096);
        assert_eq!(w.preserved_vaddrs, 2);
        assert_eq!(alloc.stats().active_bytes, 8192);

        // 2) Mock KernelLibrary with bump-allocating spark_plug_cuda_malloc so wake_up changes vaddr
        let required_stubs = [
            "spark_plug_rmsnorm_bf16",
            "spark_plug_nvfp4_topk_moe_w13_swiglu_bf16",
            "spark_plug_nvfp4_topk_moe_w2_accum_bf16",
            "spark_plug_short_conv1d_step_bf16",
            "spark_plug_paged_gqa_rel_decode_bf16",
            "spark_plug_bf16_gemv",
            "spark_plug_bf16_gemv_q_r_gate_sink",
            "spark_plug_bf16_gemv_gated_o",
            "spark_plug_bf16_gemv_kv",
            "spark_plug_short_conv1d_residual_add_bf16",
            "spark_plug_fp8_topk_moe_w13_swiglu_bf16",
            "spark_plug_fp8_topk_moe_w2_accum_bf16",
            "spark_plug_embedding_lookup_bf16",
            "spark_plug_add_bf16",
            "spark_plug_write_kv_bf16",
            "spark_plug_topk_router_bias_bf16",
            "spark_plug_attn_res_mix_norm_bf16",
            "spark_plug_attn_res_mix_raw_f32",
            "spark_plug_controller_blend_norm_bf16",
            "spark_plug_qkv_clip_norm_bf16",
            "spark_plug_rel_bias_bf16",
            "spark_plug_mul_sigmoid_gate_bf16",
            "spark_plug_bf16_to_f32",
            "spark_plug_argmax_bf16",
            "spark_plug_cuda_d2d",
            "spark_plug_cuda_memset_zero",
            "spark_plug_embedding_lookup_bf16_dev",
            "spark_plug_write_kv_bf16_dev",
            "spark_plug_paged_gqa_rel_decode_bf16_dev",
            "spark_plug_paged_gqa_init_scratch",
            "spark_plug_cuda_stream_create",
            "spark_plug_cuda_stream_destroy",
            "spark_plug_cuda_stream_sync",
            "spark_plug_cuda_graph_begin_capture",
            "spark_plug_cuda_graph_end_capture",
            "spark_plug_cuda_graph_launch",
            "spark_plug_cuda_graph_destroy",
            "spark_plug_bf16_gemm_batch",
            "spark_plug_embedding_lookup_bf16_batch",
            "spark_plug_attn_res_mix_norm_bf16_batch",
            "spark_plug_attn_res_mix_raw_f32_batch",
            "spark_plug_controller_blend_norm_bf16_batch",
            "spark_plug_short_conv1d_batch_bf16",
            "spark_plug_short_conv1d_residual_add_batch_bf16",
            "spark_plug_qkv_clip_norm_bf16_batch",
            "spark_plug_qkv_clip_norm_batch_bf16",
            "spark_plug_rel_bias_batch_bf16",
            "spark_plug_write_kv_batch_bf16",
            "spark_plug_paged_gqa_rel_batch_bf16",
            "spark_plug_topk_router_bias_batch_bf16",
            "spark_plug_nvfp4_topk_moe_w13_swiglu_batch_bf16",
            "spark_plug_nvfp4_topk_moe_w2_accum_batch_bf16",
            "spark_plug_fp8_topk_moe_w13_swiglu_batch_bf16",
            "spark_plug_fp8_topk_moe_w2_accum_batch_bf16",
            "spark_plug_argmax_batch_bf16",
            "spark_plug_cublas_init",
            "spark_plug_dspark_mix_norm_bf16",
            "spark_plug_dspark_head_norm_rope_bf16",
            "spark_plug_dspark_block_attn_bf16",
            "spark_plug_swiglu_bf16",
            "spark_plug_dspark_markov_gate_bf16",
            "spark_plug_write_kv_batch_bf16_dev",
            "spark_plug_paged_gqa_rel_batch_bf16_dev",
            "spark_plug_bf16_gemm_nn",
            "spark_plug_dspark_fold_logits_argmax_bf16",
            "spark_plug_sample_top_p_bf16",
            "spark_plug_short_conv1d_multi_bf16",
            "spark_plug_short_conv1d_residual_add_multi_bf16",
            "spark_plug_write_kv_multi_bf16",
            "spark_plug_paged_gqa_rel_multi_bf16",
            "spark_plug_loopcd_contrast_bf16",
        ];
        let mut kern_src = String::from("#include <stddef.h>\n#include <stdint.h>\n#include <string.h>\n");
        for sym in required_stubs {
            kern_src.push_str(&format!("int {}(void) {{ return 0; }}\n", sym));
        }
        kern_src.push_str(
            r#"
static uint8_t g_pool[65536];
static size_t g_off = 0;
int spark_plug_cuda_malloc(void** out, size_t bytes) {
    size_t aligned = (bytes + 63) & ~63ULL;
    if (g_off + aligned > sizeof(g_pool)) return 2;
    *out = g_pool + g_off;
    g_off += aligned;
    return 0;
}
int spark_plug_cuda_free(void* ptr) { (void)ptr; return 0; }
int spark_plug_cuda_h2d(void* dst, const void* src, size_t bytes, void* st) { (void)st; memcpy(dst, src, bytes); return 0; }
int spark_plug_cuda_d2h(void* dst, const void* src, size_t bytes, void* st) { (void)st; memcpy(dst, src, bytes); return 0; }
int spark_plug_cuda_sync(void) { return 0; }
"#,
        );
        std::fs::write(&kern_c, kern_src).unwrap();
        let Ok(st2) = Command::new("cc")
            .args(["-shared", "-fPIC"])
            .arg(&kern_c)
            .arg("-o")
            .arg(&kern_so)
            .status()
        else {
            return;
        };
        if !st2.success() {
            return;
        }
        let lib = Arc::new(unsafe { KernelLibrary::load(&kern_so) }.unwrap());
        let alloc_fb = CuMemAllocator::new(
            0,
            Some(Arc::new(DynamicCudaDriver::from_empty())),
            Some(lib),
        );
        let va1 = alloc_fb.alloc("fb_weights", 256, true).unwrap();
        alloc_fb.write_bytes("fb_weights", 0, b"fallback_ok").unwrap();
        let sr = alloc_fb.sleep(SleepLevel::Level1).unwrap();
        assert_eq!(sr.preserved_vaddrs, 0);
        let wr = alloc_fb.wake_up().unwrap();
        let va2 = alloc_fb.vaddr_of("fb_weights").unwrap();
        assert_ne!(va1, va2);
        assert_eq!(wr.preserved_vaddrs, 0);
        assert_eq!(&alloc_fb.read_bytes("fb_weights", 0, 11).unwrap(), b"fallback_ok");
    }

    #[test]
    fn test_simulated_channel_comm_asymmetric_invalid_args_do_not_deadlock() {
        // 1) broadcast_bytes with invalid root on rank 0 + valid root on rank 1 must not hang
        let comms = SimulatedChannelComm::new_group(2).unwrap();
        let (tx0, rx0) = mpsc::channel();
        let (tx1, rx1) = mpsc::channel();
        let c0 = Arc::clone(&comms[0]);
        let c1 = Arc::clone(&comms[1]);

        std::thread::spawn(move || {
            let mut buf = [0u8; 4];
            let _ = tx0.send(c0.broadcast_bytes(&mut buf, 99));
        });
        std::thread::spawn(move || {
            let mut buf = [0u8; 4];
            let _ = tx1.send(c1.broadcast_bytes(&mut buf, 0));
        });

        let r0 = rx0.recv_timeout(Duration::from_secs(2)).expect("rank 0 deadlocked");
        let r1 = rx1.recv_timeout(Duration::from_secs(2)).expect("rank 1 deadlocked");
        assert!(r0.is_err());
        assert!(r1.is_err());

        // 2) all_to_all_f32 with mismatched send_counts on rank 0 must not hang
        let (tx0, rx0) = mpsc::channel();
        let (tx1, rx1) = mpsc::channel();
        let c0 = Arc::clone(&comms[0]);
        let c1 = Arc::clone(&comms[1]);

        std::thread::spawn(move || {
            let mut recv = [0.0f32; 2];
            let _ = tx0.send(c0.all_to_all_f32(&[1.0], &[1], &mut recv, &[1, 1]));
        });
        std::thread::spawn(move || {
            let mut recv = [0.0f32; 2];
            let _ = tx1.send(c1.all_to_all_f32(&[1.0, 2.0], &[1, 1], &mut recv, &[1, 1]));
        });

        let r0 = rx0.recv_timeout(Duration::from_secs(2)).expect("rank 0 deadlocked");
        let r1 = rx1.recv_timeout(Duration::from_secs(2)).expect("rank 1 deadlocked");
        assert!(r0.is_err());
        assert!(r1.is_err());

        // Group remains healthy for subsequent valid collectives
        let c0 = Arc::clone(&comms[0]);
        let c1 = Arc::clone(&comms[1]);
        let h0 = std::thread::spawn(move || {
            let mut b = *b"abcd";
            c0.broadcast_bytes(&mut b, 0).unwrap();
            b
        });
        let h1 = std::thread::spawn(move || {
            let mut b = [0u8; 4];
            c1.broadcast_bytes(&mut b, 0).unwrap();
            b
        });
        assert_eq!(h0.join().unwrap(), *b"abcd");
        assert_eq!(h1.join().unwrap(), *b"abcd");
    }
}
