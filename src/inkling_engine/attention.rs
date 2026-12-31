//! Pure-Rust Attention Backend Dispatch, Dynamic FlashInfer Loader,
//! Multi-Scheme RoPE Config & CPU Reference Parity Helpers (`#105–#109`, `#143`).
//!
//! Compiles unconditionally under both `--features native` and default (`cpu-gateway`)
//! with zero compile-time CUDA or FlashInfer dependencies.

use crate::inkling_engine::autotuner::{
    AutotuneBackend, AutotuneDtype, AutotuneKey, AutotunerCache, OpKind,
};
use crate::inkling_engine::config::{KvCacheDtype, MtpConfig, TextConfig};
use crate::inkling_engine::distributed::{CollectiveComm, CpRingPlan, TpShardingPlan};
use crate::inkling_engine::ffi::GpuArchInfo;
#[cfg(feature = "native")]
use crate::inkling_engine::ffi::KernelLibrary;
use std::f64::consts::PI;
use std::str::FromStr;
#[cfg(feature = "native")]
use std::sync::Arc;

/// User-selectable attention backend (`--attention-backend` / `SPARK_PLUG_ATTENTION_BACKEND`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum AttentionBackend {
    #[default]
    Auto = 0,
    Fa2 = 1,
    Fa3 = 2,
    Fa4Rel = 3,
    FlashInfer = 4,
    SimtSplitK = 5,
}

impl AttentionBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fa2 => "fa2",
            Self::Fa3 => "fa3",
            Self::Fa4Rel => "fa4_rel",
            Self::FlashInfer => "flashinfer",
            Self::SimtSplitK => "simt_splitk",
        }
    }

    pub fn to_gpu_kind(&self) -> i32 {
        *self as i32
    }

    pub fn from_autotune_backend(b: AutotuneBackend) -> Option<Self> {
        match b {
            AutotuneBackend::Fa2 => Some(Self::Fa2),
            AutotuneBackend::Fa3 => Some(Self::Fa3),
            AutotuneBackend::Fa4Rel => Some(Self::Fa4Rel),
            AutotuneBackend::FlashInfer => Some(Self::FlashInfer),
            AutotuneBackend::SimtSplitK => Some(Self::SimtSplitK),
            _ => None,
        }
    }
}

impl FromStr for AttentionBackend {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "auto" => Ok(Self::Auto),
            "fa2" | "flash_attn" | "flash_attn_2" | "flashattention2" => Ok(Self::Fa2),
            "fa3" | "flash_attn_3" | "flashattention3" => Ok(Self::Fa3),
            "fa4" | "fa4_rel" | "flash_attn_4" | "flashattention4" => Ok(Self::Fa4Rel),
            "flashinfer" | "flash_infer" => Ok(Self::FlashInfer),
            "simt" | "simt_splitk" | "splitk" | "paged_splitk" => Ok(Self::SimtSplitK),
            "" => Err("attention backend must not be empty".to_string()),
            other => Err(format!(
                "unknown attention backend '{}' (expected one of: auto, fa2, fa3, fa4_rel, flashinfer, simt_splitk)",
                other
            )),
        }
    }
}

/// C ABI descriptor matching `SparkPlugAttnParamsGpu` in `spark_plug_inkling_kernels.cu` (`#105–#109`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnParamsGpu {
    pub num_seqs: i32,
    pub max_q_len: i32,
    pub max_blocks_per_seq: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub block_size: i32,
    pub swa_window: i32,
    pub d_rel: i32,
    pub rel_extent: i32,
    pub log_scaling_n_floor: i32,
    pub kv_quant_kind: i32,
    pub backend_kind: i32,
    pub num_splits: i32,
    pub scale: f32,
    pub log_scaling_alpha: f32,
}

impl Default for AttnParamsGpu {
    fn default() -> Self {
        Self {
            num_seqs: 0,
            max_q_len: 0,
            max_blocks_per_seq: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 128,
            block_size: 16,
            swa_window: 0,
            d_rel: 0,
            rel_extent: 0,
            log_scaling_n_floor: 8192,
            kv_quant_kind: 0,
            backend_kind: AttentionBackend::Auto.to_gpu_kind(),
            num_splits: 0,
            scale: 1.0 / 128.0f32.sqrt(),
            log_scaling_alpha: 0.1,
        }
    }
}

/// KV cache quantization kind matching `SparkPlugKvQuantKind` in `spark_plug_inkling_kernels.cu`.
pub fn kv_dtype_to_gpu_kind(dt: KvCacheDtype) -> i32 {
    match dt {
        KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 => 1,
        KvCacheDtype::Fp8E5m2 => 2,
        KvCacheDtype::Int8 => 3,
        _ => 0,
    }
}

/// Capabilities probed at runtime from `KernelLibrary` and optional `DynamicFlashInfer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionKernelCaps {
    pub has_tc_prefill: bool,
    pub has_fa4_rel: bool,
    pub has_builtin_flashinfer_prefill: bool,
    pub has_builtin_flashinfer_decode: bool,
    pub has_external_flashinfer: bool,
    pub external_flashinfer_supports_rel_bias: bool,
    pub has_varlen_simt: bool,
    pub has_multi_simt: bool,
}

impl AttentionKernelCaps {
    #[cfg(feature = "native")]
    pub fn from_kernel_library(lib: &KernelLibrary, fi: &DynamicFlashInfer) -> Self {
        Self {
            has_tc_prefill: lib.paged_gqa_rel_prefill_tc_bf16.is_some(),
            has_fa4_rel: lib.fa4_rel_varlen.is_some(),
            has_builtin_flashinfer_prefill: lib.flashinfer_paged_prefill_bf16.is_some(),
            has_builtin_flashinfer_decode: lib.flashinfer_paged_decode_bf16.is_some(),
            has_external_flashinfer: fi.is_external_loaded(),
            external_flashinfer_supports_rel_bias: fi.supports_rel_bias(),
            has_varlen_simt: lib.paged_gqa_rel_varlen_bf16.is_some(),
            has_multi_simt: true,
        }
    }

    /// Construct capability descriptor explicitly (used in CPU unit tests & non-native mode).
    pub fn all_builtin() -> Self {
        Self {
            has_tc_prefill: true,
            has_fa4_rel: true,
            has_builtin_flashinfer_prefill: true,
            has_builtin_flashinfer_decode: true,
            has_external_flashinfer: false,
            external_flashinfer_supports_rel_bias: false,
            has_varlen_simt: true,
            has_multi_simt: true,
        }
    }

    pub fn legacy_simt_only() -> Self {
        Self {
            has_tc_prefill: false,
            has_fa4_rel: false,
            has_builtin_flashinfer_prefill: false,
            has_builtin_flashinfer_decode: false,
            has_external_flashinfer: false,
            external_flashinfer_supports_rel_bias: false,
            has_varlen_simt: true,
            has_multi_simt: true,
        }
    }
}

/// Resolved prefill and decode execution plan for a layer group (Global or SWA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionDispatchPlan {
    pub requested: AttentionBackend,
    pub prefill_backend: AttentionBackend,
    pub decode_backend: AttentionBackend,
    pub supports_inline_rel_bias: bool,
    pub use_external_flashinfer: bool,
    pub arch_tier: i32,
}

impl AttentionDispatchPlan {
    /// Resolve deterministic prefill and decode attention backends given CLI preference,
    /// SM architecture, optional autotuner cache, kernel capabilities, and layer features.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        requested: AttentionBackend,
        arch: &GpuArchInfo,
        autotuner: Option<&AutotunerCache>,
        caps: &AttentionKernelCaps,
        head_dim: usize,
        has_rel_bias: bool,
        has_sinks: bool,
        kv_dtype: KvCacheDtype,
    ) -> Self {
        let arch_tier = if arch.is_blackwell_datacenter() {
            3
        } else if arch.is_hopper() {
            2
        } else if arch.sm_arch >= 80 {
            1
        } else {
            0
        };

        let tune_dtype = match kv_dtype {
            KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 => {
                AutotuneDtype::Fp8E4m3
            }
            _ => AutotuneDtype::Bf16,
        };

        let tuned_prefill = autotuner.and_then(|at| {
            let sched = at.lookup_or_default(&AutotuneKey::new(
                OpKind::AttentionPrefill,
                128,
                head_dim,
                head_dim,
                tune_dtype,
                arch.sm_arch,
            ));
            AttentionBackend::from_autotune_backend(sched.backend)
        });
        let tuned_decode = autotuner.and_then(|at| {
            let sched = at.lookup_or_default(&AutotuneKey::new(
                OpKind::AttentionDecode,
                1,
                head_dim,
                head_dim,
                tune_dtype,
                arch.sm_arch,
            ));
            AttentionBackend::from_autotune_backend(sched.backend)
        });

        // External libflashinfer.so lacks custom Inkling-2 rel_bias + sink_logits inputs unless
        // a custom SparkPlug-extended FlashInfer .so exports spark_plug_flashinfer_supports_rel_bias.
        let external_fi_compatible = caps.has_external_flashinfer
            && ((!has_rel_bias && !has_sinks) || caps.external_flashinfer_supports_rel_bias);

        let best_tc_prefill = |prefer: Option<AttentionBackend>| -> AttentionBackend {
            let arch_default = if arch.is_blackwell_datacenter() {
                AttentionBackend::Fa4Rel
            } else if arch.is_hopper() {
                AttentionBackend::Fa3
            } else if arch.sm_arch >= 80 {
                AttentionBackend::Fa2
            } else {
                AttentionBackend::SimtSplitK
            };
            let target = prefer.unwrap_or(arch_default);
            match target {
                AttentionBackend::Fa4Rel => {
                    if caps.has_fa4_rel && arch.is_blackwell_datacenter() {
                        AttentionBackend::Fa4Rel
                    } else if caps.has_tc_prefill && arch.is_hopper() {
                        AttentionBackend::Fa3
                    } else if caps.has_tc_prefill && arch.sm_arch >= 80 {
                        AttentionBackend::Fa2
                    } else {
                        AttentionBackend::SimtSplitK
                    }
                }
                AttentionBackend::Fa3 => {
                    if caps.has_tc_prefill && arch.sm_arch >= 90 {
                        AttentionBackend::Fa3
                    } else if caps.has_tc_prefill && arch.sm_arch >= 80 {
                        AttentionBackend::Fa2
                    } else {
                        AttentionBackend::SimtSplitK
                    }
                }
                AttentionBackend::Fa2 => {
                    if caps.has_tc_prefill && arch.sm_arch >= 80 {
                        AttentionBackend::Fa2
                    } else {
                        AttentionBackend::SimtSplitK
                    }
                }
                AttentionBackend::FlashInfer => {
                    if caps.has_builtin_flashinfer_prefill || external_fi_compatible {
                        AttentionBackend::FlashInfer
                    } else if caps.has_tc_prefill && arch.sm_arch >= 80 {
                        arch_default
                    } else {
                        AttentionBackend::SimtSplitK
                    }
                }
                AttentionBackend::SimtSplitK | AttentionBackend::Auto => {
                    if target == AttentionBackend::SimtSplitK {
                        AttentionBackend::SimtSplitK
                    } else if caps.has_fa4_rel && arch.is_blackwell_datacenter() {
                        AttentionBackend::Fa4Rel
                    } else if caps.has_tc_prefill && arch.is_hopper() {
                        AttentionBackend::Fa3
                    } else if caps.has_tc_prefill && arch.sm_arch >= 80 {
                        AttentionBackend::Fa2
                    } else {
                        AttentionBackend::SimtSplitK
                    }
                }
            }
        };

        let prefill_backend = match requested {
            AttentionBackend::Auto => best_tc_prefill(tuned_prefill),
            AttentionBackend::Fa4Rel => {
                if caps.has_fa4_rel {
                    if arch.is_blackwell_datacenter() {
                        AttentionBackend::Fa4Rel
                    } else if caps.has_tc_prefill {
                        // On non-DC Blackwell / Hopper / Ampere, fall back cleanly if user forced FA4
                        tracing::warn!(
                            sm_arch = arch.sm_arch,
                            "FA4-Rel tcgen05 requested on non-datacenter-Blackwell SM; falling back to supported TC backend"
                        );
                        best_tc_prefill(None)
                    } else {
                        AttentionBackend::SimtSplitK
                    }
                } else {
                    tracing::warn!("spark_plug_fa4_rel_varlen missing in .so; falling back");
                    best_tc_prefill(None)
                }
            }
            AttentionBackend::Fa3 => {
                if caps.has_tc_prefill && arch.sm_arch >= 90 {
                    AttentionBackend::Fa3
                } else {
                    tracing::warn!(
                        sm_arch = arch.sm_arch,
                        "FA3 requested on unsupported SM or missing kernel; falling back"
                    );
                    best_tc_prefill(None)
                }
            }
            AttentionBackend::Fa2 => {
                if caps.has_tc_prefill && arch.sm_arch >= 80 {
                    AttentionBackend::Fa2
                } else {
                    tracing::warn!("FA2 requested without TC prefill kernel; falling back to SIMT");
                    AttentionBackend::SimtSplitK
                }
            }
            AttentionBackend::FlashInfer => {
                if caps.has_builtin_flashinfer_prefill || external_fi_compatible {
                    AttentionBackend::FlashInfer
                } else {
                    tracing::warn!("FlashInfer prefill unavailable; falling back to TC/SIMT");
                    best_tc_prefill(None)
                }
            }
            AttentionBackend::SimtSplitK => AttentionBackend::SimtSplitK,
        };

        let decode_backend = match requested {
            AttentionBackend::SimtSplitK => AttentionBackend::SimtSplitK,
            AttentionBackend::FlashInfer => {
                if caps.has_builtin_flashinfer_decode || external_fi_compatible {
                    AttentionBackend::FlashInfer
                } else {
                    AttentionBackend::SimtSplitK
                }
            }
            AttentionBackend::Auto => {
                let want_fi = matches!(tuned_decode, Some(AttentionBackend::FlashInfer))
                    || arch.sm_arch >= 90;
                if want_fi && (caps.has_builtin_flashinfer_decode || external_fi_compatible) {
                    AttentionBackend::FlashInfer
                } else {
                    AttentionBackend::SimtSplitK
                }
            }
            // FA2/FA3/FA4Rel are prefill backends; decode uses FlashInfer (if capable) or SimtSplitK.
            AttentionBackend::Fa2 | AttentionBackend::Fa3 | AttentionBackend::Fa4Rel => {
                if arch.sm_arch >= 90
                    && (caps.has_builtin_flashinfer_decode || external_fi_compatible)
                {
                    AttentionBackend::FlashInfer
                } else {
                    AttentionBackend::SimtSplitK
                }
            }
        };

        let supports_inline_rel_bias = matches!(
            prefill_backend,
            AttentionBackend::Fa4Rel | AttentionBackend::Fa3 | AttentionBackend::Fa2
        ) && ((prefill_backend == AttentionBackend::Fa4Rel && caps.has_fa4_rel)
            || caps.has_tc_prefill);

        let use_external_flashinfer = external_fi_compatible
            && (decode_backend == AttentionBackend::FlashInfer
                || prefill_backend == AttentionBackend::FlashInfer);

        Self {
            requested,
            prefill_backend,
            decode_backend,
            supports_inline_rel_bias,
            use_external_flashinfer,
            arch_tier,
        }
    }
}

/// Tensor-parallel attention head sharding helper (supports GQA KV replication when
/// `tp_size > global_kv_heads`) (#209).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpAttentionSharding {
    pub tp_size: usize,
    pub tp_rank: usize,
    pub global_q_heads: usize,
    pub global_kv_heads: usize,
    pub local_q_heads: usize,
    pub local_kv_heads: usize,
    pub q_head_start: usize,
    pub kv_head_start: usize,
    pub kv_replication_factor: usize,
    pub head_dim: usize,
}

impl TpAttentionSharding {
    pub fn new(
        global_q_heads: usize,
        global_kv_heads: usize,
        head_dim: usize,
        tp_size: usize,
        tp_rank: usize,
    ) -> Result<Self, String> {
        if head_dim == 0 {
            return Err("TpAttentionSharding requires head_dim >= 1".into());
        }
        let plan = TpShardingPlan::new(tp_size, tp_rank)?;
        let (q_head_start, local_q_heads, kv_head_start, local_kv_heads, kv_replication_factor) =
            plan.attn_heads(global_q_heads, global_kv_heads)?;
        Ok(Self {
            tp_size,
            tp_rank,
            global_q_heads,
            global_kv_heads,
            local_q_heads,
            local_kv_heads,
            q_head_start,
            kv_head_start,
            kv_replication_factor,
            head_dim,
        })
    }

    pub fn gqa_group_size(&self) -> usize {
        self.local_q_heads / self.local_kv_heads.max(1)
    }

    pub fn to_local_attn_params(&self, mut base: AttnParamsGpu) -> AttnParamsGpu {
        base.num_q_heads = self.local_q_heads as i32;
        base.num_kv_heads = self.local_kv_heads as i32;
        base
    }

    pub fn shard_q_slice(&self, global_q: &[f32], num_tokens: usize) -> Result<Vec<f32>, String> {
        let global_stride = self.global_q_heads * self.head_dim;
        if global_q.len() != num_tokens * global_stride {
            return Err(format!(
                "shard_q_slice len {} != {} * {}",
                global_q.len(),
                num_tokens,
                global_stride
            ));
        }
        let local_stride = self.local_q_heads * self.head_dim;
        let q_off = self.q_head_start * self.head_dim;
        let mut out = Vec::with_capacity(num_tokens * local_stride);
        for tok in 0..num_tokens {
            let row_start = tok * global_stride + q_off;
            out.extend_from_slice(&global_q[row_start..row_start + local_stride]);
        }
        Ok(out)
    }

    pub fn shard_kv_slice(&self, global_kv: &[f32], num_tokens: usize) -> Result<Vec<f32>, String> {
        let global_stride = self.global_kv_heads * self.head_dim;
        if global_kv.len() != num_tokens * global_stride {
            return Err(format!(
                "shard_kv_slice len {} != {} * {}",
                global_kv.len(),
                num_tokens,
                global_stride
            ));
        }
        let local_stride = self.local_kv_heads * self.head_dim;
        let kv_off = self.kv_head_start * self.head_dim;
        let mut out = Vec::with_capacity(num_tokens * local_stride);
        for tok in 0..num_tokens {
            let row_start = tok * global_stride + kv_off;
            out.extend_from_slice(&global_kv[row_start..row_start + local_stride]);
        }
        Ok(out)
    }
}

/// Context / Sequence Parallelism KV sequence partition descriptor (#214).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpAttentionPartition {
    pub cp_size: usize,
    pub cp_rank: usize,
    pub global_seq_len: usize,
    pub kv_start: usize,
    pub kv_end: usize,
    pub applies_sink_logit: bool,
}

impl CpAttentionPartition {
    pub fn from_ring_plan(plan: &CpRingPlan, global_seq_len: usize) -> Self {
        let (kv_start, kv_end) = plan.partition_range(global_seq_len);
        Self {
            cp_size: plan.cp_size,
            cp_rank: plan.cp_rank,
            global_seq_len,
            kv_start,
            kv_end,
            applies_sink_logit: plan.applies_sink_logit(),
        }
    }

    pub fn local_len(&self) -> usize {
        self.kv_end.saturating_sub(self.kv_start)
    }
}

/// Optional runtime `libflashinfer*.so` probe via `libloading` (`#106`).
/// Zero compile-time CUDA or FlashInfer dependency.
#[cfg(feature = "native")]
pub struct DynamicFlashInfer {
    _lib: Option<Arc<libloading::Library>>,
    loaded_path: Option<String>,
    supports_rel_bias_flag: bool,
    pub paged_prefill_fn: Option<
        unsafe extern "C" fn(
            *const std::ffi::c_void,
            *const std::ffi::c_void,
            *const std::ffi::c_void,
            *const i32,
            *const i32,
            *const i32,
            *const i32,
            *const f32,
            *mut std::ffi::c_void,
            *mut f32,
            *const f32,
            *const f32,
            *const AttnParamsGpu,
            *mut std::ffi::c_void,
        ) -> i32,
    >,
    pub paged_decode_fn: Option<
        unsafe extern "C" fn(
            *const std::ffi::c_void,
            *const std::ffi::c_void,
            *const std::ffi::c_void,
            *const i32,
            *const i32,
            *const i32,
            *const f32,
            *mut std::ffi::c_void,
            *mut f32,
            *const f32,
            *const f32,
            *const AttnParamsGpu,
            *mut std::ffi::c_void,
        ) -> i32,
    >,
}

#[cfg(feature = "native")]
impl std::fmt::Debug for DynamicFlashInfer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicFlashInfer")
            .field("loaded_path", &self.loaded_path)
            .field("supports_rel_bias_flag", &self.supports_rel_bias_flag)
            .finish()
    }
}

#[cfg(feature = "native")]
impl DynamicFlashInfer {
    /// Probe `FLASHINFER_LIB_PATH`, `libflashinfer.so`, and `libflashinfer_kernels.so`.
    /// Never fails when absent — returns a clean inactive handle.
    pub fn try_load() -> Self {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(env_path) = std::env::var("FLASHINFER_LIB_PATH") {
            let t = env_path.trim();
            if !t.is_empty() {
                candidates.push(t.to_string());
            }
        }
        candidates.push("libflashinfer.so".to_string());
        candidates.push("libflashinfer_kernels.so".to_string());
        Self::try_load_from_candidates(&candidates)
    }

    pub fn try_load_from_candidates(candidates: &[String]) -> Self {
        for cand in candidates {
            if let Ok(lib) = unsafe { libloading::Library::new(cand) } {
                let has_prefill_sym = unsafe {
                    lib.get::<*const std::ffi::c_void>(b"BatchPrefillWithPagedKVCacheRun\0")
                        .is_ok()
                        || lib
                            .get::<*const std::ffi::c_void>(b"spark_plug_flashinfer_paged_prefill_bf16\0")
                            .is_ok()
                        || lib
                            .get::<*const std::ffi::c_void>(b"flashinfer_version\0")
                            .is_ok()
                };
                if !has_prefill_sym {
                    // Check at least decode symbol before accepting an unrelated .so
                    let has_decode_sym = unsafe {
                        lib.get::<*const std::ffi::c_void>(b"BatchDecodeWithPagedKVCacheRun\0")
                            .is_ok()
                            || lib
                                .get::<*const std::ffi::c_void>(b"spark_plug_flashinfer_paged_decode_bf16\0")
                                .is_ok()
                    };
                    if !has_decode_sym {
                        continue;
                    }
                }
                let paged_prefill_fn = unsafe {
                    lib.get(b"spark_plug_flashinfer_paged_prefill_bf16\0")
                        .ok()
                        .map(|s| *s)
                };
                let paged_decode_fn = unsafe {
                    lib.get(b"spark_plug_flashinfer_paged_decode_bf16\0")
                        .ok()
                        .map(|s| *s)
                };
                let supports_rel_bias_flag = unsafe {
                    lib.get::<unsafe extern "C" fn() -> i32>(b"spark_plug_flashinfer_supports_rel_bias\0")
                        .ok()
                        .map(|f| f() != 0)
                        .unwrap_or(false)
                };
                tracing::info!(path = %cand, supports_rel_bias = supports_rel_bias_flag, "Loaded optional external FlashInfer library");
                return Self {
                    _lib: Some(Arc::new(lib)),
                    loaded_path: Some(cand.clone()),
                    supports_rel_bias_flag,
                    paged_prefill_fn,
                    paged_decode_fn,
                };
            }
        }
        Self::empty()
    }

    pub fn empty() -> Self {
        Self {
            _lib: None,
            loaded_path: None,
            supports_rel_bias_flag: false,
            paged_prefill_fn: None,
            paged_decode_fn: None,
        }
    }

    pub fn is_external_loaded(&self) -> bool {
        self._lib.is_some()
    }

    pub fn loaded_path(&self) -> Option<&str> {
        self.loaded_path.as_deref()
    }

    pub fn supports_rel_bias(&self) -> bool {
        self.supports_rel_bias_flag
    }
}

#[cfg(not(feature = "native"))]
#[derive(Debug, Clone, Default)]
pub struct DynamicFlashInfer;

#[cfg(not(feature = "native"))]
impl DynamicFlashInfer {
    pub fn try_load() -> Self {
        Self
    }

    pub fn try_load_from_candidates(_candidates: &[String]) -> Self {
        Self
    }

    pub fn empty() -> Self {
        Self
    }

    pub fn is_external_loaded(&self) -> bool {
        false
    }

    pub fn loaded_path(&self) -> Option<&str> {
        None
    }

    pub fn supports_rel_bias(&self) -> bool {
        false
    }
}

// ============================================================================
// Multi-Scheme RoPE Config, C ABI Struct & CPU Reference (#143)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(i32)]
pub enum RopeScheme {
    #[default]
    NeoX = 0,
    GptJ = 1,
    Partial = 2,
    Ntk = 3,
    Yarn = 4,
    LongRope = 5,
    MRope2D = 6,
}

/// C ABI struct matching `SparkPlugRopeConfigGpu` in `spark_plug_inkling_kernels.cu` byte-for-byte.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeConfigGpu {
    pub scheme: i32,
    pub rotary_dim: i32,
    pub is_neox: i32,
    pub mrope_sections: [i32; 3],
    pub orig_max_pos: i32,
    pub rope_theta: f32,
    pub scale_factor: f32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_mscale: f32,
    pub attn_factor: f32,
    pub _pad: i32,
    pub ext_factors: *const f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    pub scheme: RopeScheme,
    pub rope_theta: f64,
    pub head_dim: usize,
    /// Rotary dimension (`<= head_dim`); equals `head_dim` for full rotation.
    pub rotary_dim: usize,
    pub is_neox: bool,
    pub scale_factor: f32,
    pub orig_max_pos: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_mscale: f32,
    pub attn_factor: f32,
    pub short_factor: Vec<f32>,
    pub long_factor: Vec<f32>,
    pub mrope_sections: [i32; 3],
    pub mrope_interleaved: bool,
}

impl Default for RopeConfig {
    fn default() -> Self {
        Self {
            scheme: RopeScheme::NeoX,
            rope_theta: 1_000_000.0,
            head_dim: 128,
            rotary_dim: 128,
            is_neox: true,
            scale_factor: 1.0,
            orig_max_pos: 8192,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_mscale: 1.0,
            attn_factor: 1.0,
            short_factor: Vec::new(),
            long_factor: Vec::new(),
            mrope_sections: [0, 0, 0],
            mrope_interleaved: false,
        }
    }
}

fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

impl RopeConfig {
    pub fn from_text_config(tc: &TextConfig) -> Self {
        Self::from_parts(
            tc.head_dim,
            tc.rope_theta.unwrap_or(1_000_000.0),
            tc.partial_rotary_factor,
            tc.rope_scaling.as_ref(),
            tc.max_position_embeddings,
        )
    }

    pub fn from_mtp_config(mtp: &MtpConfig) -> Self {
        Self::from_parts(
            mtp.head_dim,
            mtp.rope_theta,
            mtp.partial_rotary_factor,
            mtp.rope_scaling.as_ref(),
            mtp.max_position_embeddings,
        )
    }

    pub fn from_parts(
        head_dim: usize,
        rope_theta: f64,
        partial_rotary_factor: Option<f32>,
        rope_scaling: Option<&serde_json::Value>,
        max_pos: usize,
    ) -> Self {
        let mut cfg = Self {
            rope_theta,
            head_dim,
            rotary_dim: head_dim,
            orig_max_pos: max_pos.max(1),
            ..Self::default()
        };

        if let Some(prf) = partial_rotary_factor {
            if prf > 0.0 && prf < 1.0 {
                let r = (((head_dim as f32) * prf).round() as usize) & !1usize;
                cfg.rotary_dim = r.max(2).min(head_dim);
                cfg.scheme = RopeScheme::Partial;
            }
        }

        if let Some(val) = rope_scaling.and_then(|v| v.as_object()) {
            let kind = val
                .get("rope_type")
                .or_else(|| val.get("type"))
                .and_then(|v| v.as_str())
                .unwrap_or("default")
                .trim()
                .to_ascii_lowercase();

            if let Some(f) = val.get("factor").and_then(|v| v.as_f64()) {
                cfg.scale_factor = (f as f32).max(1e-4);
            }
            if let Some(orig) = val
                .get("original_max_position_embeddings")
                .and_then(|v| v.as_u64())
            {
                cfg.orig_max_pos = (orig as usize).max(1);
            }
            if let Some(neox) = val.get("is_neox").and_then(|v| v.as_bool()) {
                cfg.is_neox = neox;
            }
            if let Some(bf) = val.get("beta_fast").and_then(|v| v.as_f64()) {
                cfg.yarn_beta_fast = bf as f32;
            }
            if let Some(bs) = val.get("beta_slow").and_then(|v| v.as_f64()) {
                cfg.yarn_beta_slow = bs as f32;
            }
            if let Some(af) = val.get("attention_factor").and_then(|v| v.as_f64()) {
                cfg.attn_factor = af as f32;
            }
            if let Some(arr) = val.get("short_factor").and_then(|v| v.as_array()) {
                cfg.short_factor = arr
                    .iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect();
            }
            if let Some(arr) = val.get("long_factor").and_then(|v| v.as_array()) {
                cfg.long_factor = arr
                    .iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect();
            }
            if let Some(arr) = val.get("mrope_section").and_then(|v| v.as_array()) {
                for (idx, item) in arr.iter().take(3).enumerate() {
                    if let Some(n) = item.as_i64() {
                        cfg.mrope_sections[idx] = n.max(0) as i32;
                    }
                }
            }
            if let Some(inter) = val.get("mrope_interleaved").and_then(|v| v.as_bool()) {
                cfg.mrope_interleaved = inter;
            }

            match kind.as_str() {
                "gptj" | "gpt_j" => {
                    cfg.scheme = RopeScheme::GptJ;
                    cfg.is_neox = false;
                }
                "partial" => {
                    cfg.scheme = RopeScheme::Partial;
                }
                "dynamic" | "ntk" | "ntk_aware" => {
                    cfg.scheme = RopeScheme::Ntk;
                }
                "yarn" => {
                    cfg.scheme = RopeScheme::Yarn;
                    let mscale = val.get("mscale").and_then(|v| v.as_f64()).map(|v| v as f32);
                    let mscale_all = val
                        .get("mscale_all_dim")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32);
                    cfg.yarn_mscale = match (mscale, mscale_all) {
                        (Some(m), Some(ma)) if ma != 0.0 => {
                            yarn_get_mscale(cfg.scale_factor, m)
                                / yarn_get_mscale(cfg.scale_factor, ma)
                        }
                        (Some(m), _) => yarn_get_mscale(cfg.scale_factor, m),
                        _ => yarn_get_mscale(cfg.scale_factor, 1.0),
                    };
                    if let Some(af) = val.get("attention_factor").and_then(|v| v.as_f64()) {
                        cfg.yarn_mscale = af as f32;
                    }
                }
                "longrope" | "su" => {
                    cfg.scheme = RopeScheme::LongRope;
                    let ratio = (max_pos as f32) / (cfg.orig_max_pos.max(1) as f32);
                    if cfg.scale_factor <= 1.0 && ratio > 1.0 {
                        cfg.scale_factor = ratio;
                    }
                    if cfg.yarn_mscale == 1.0 && cfg.scale_factor > 1.0 {
                        let denom = (cfg.orig_max_pos.max(2) as f32).ln();
                        if denom > 0.0 {
                            cfg.yarn_mscale = (1.0 + cfg.scale_factor.ln() / denom).sqrt();
                        }
                    }
                }
                "mrope" | "mrope_2d" | "mrope2d" => {
                    cfg.scheme = RopeScheme::MRope2D;
                    if cfg.mrope_sections == [0, 0, 0] {
                        let half = (cfg.rotary_dim / 2) as i32;
                        let t_sec = half / 3;
                        let h_sec = (half - t_sec) / 2;
                        let w_sec = half - t_sec - h_sec;
                        cfg.mrope_sections = [t_sec, h_sec, w_sec];
                    }
                }
                _ => {
                    if cfg.mrope_sections != [0, 0, 0] {
                        cfg.scheme = RopeScheme::MRope2D;
                    } else if cfg.rotary_dim < cfg.head_dim {
                        cfg.scheme = RopeScheme::Partial;
                    } else if !cfg.is_neox {
                        cfg.scheme = RopeScheme::GptJ;
                    }
                }
            }
        }
        cfg
    }

    pub fn to_gpu_abi(&self, ext_factors_dev: *const f32) -> RopeConfigGpu {
        RopeConfigGpu {
            scheme: self.scheme as i32,
            rotary_dim: self.rotary_dim as i32,
            is_neox: if self.is_neox && self.scheme != RopeScheme::GptJ {
                1
            } else {
                0
            },
            mrope_sections: self.mrope_sections,
            orig_max_pos: self.orig_max_pos as i32,
            rope_theta: self.rope_theta as f32,
            scale_factor: self.scale_factor,
            yarn_beta_fast: self.yarn_beta_fast,
            yarn_beta_slow: self.yarn_beta_slow,
            yarn_mscale: self.yarn_mscale,
            attn_factor: self.attn_factor,
            _pad: 0,
            ext_factors: ext_factors_dev,
        }
    }

    /// Compute YaRN correction dimension matching HF/vLLM & `spark_plug_inkling_kernels.cu`.
    fn yarn_find_correction_dim(
        num_rotations: f64,
        dim: usize,
        base: f64,
        max_pos_embeds: usize,
    ) -> f64 {
        (dim as f64) * (max_pos_embeds as f64 / (num_rotations * 2.0 * PI)).ln()
            / (2.0 * base.ln())
    }

    /// Compute `(inv_freq, mag_scale)` for rotary pair `pair_idx in 0..(rotary_dim / 2)`.
    pub fn pair_freq_and_scale(&self, pair_idx: usize, seq_len_hint: Option<usize>) -> (f64, f64) {
        let rdim = self.rotary_dim.max(2);
        let theta = match self.scheme {
            RopeScheme::Ntk => {
                let sf = (self.scale_factor as f64).max(1.0);
                if rdim > 2 {
                    self.rope_theta * sf.powf((rdim as f64) / ((rdim - 2) as f64))
                } else {
                    self.rope_theta * sf
                }
            }
            _ => self.rope_theta,
        };
        let base_inv_freq = theta.powf(-2.0 * (pair_idx as f64) / (rdim as f64));
        let mag = (self.attn_factor as f64)
            * match self.scheme {
                RopeScheme::Yarn | RopeScheme::LongRope => self.yarn_mscale as f64,
                _ => 1.0,
            };

        let inv_freq = match self.scheme {
            RopeScheme::Yarn => {
                let low = Self::yarn_find_correction_dim(
                    self.yarn_beta_fast as f64,
                    rdim,
                    theta,
                    self.orig_max_pos.max(1),
                )
                .floor();
                let high = Self::yarn_find_correction_dim(
                    self.yarn_beta_slow as f64,
                    rdim,
                    theta,
                    self.orig_max_pos.max(1),
                )
                .ceil();
                let high_adj = if (low - high).abs() < 1e-6 {
                    high + 0.001
                } else {
                    high
                };
                let ramp = (((pair_idx as f64) - low) / (high_adj - low)).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                let inv_interp = base_inv_freq / (self.scale_factor as f64).max(1e-6);
                inv_interp * (1.0 - smooth) + base_inv_freq * smooth
            }
            RopeScheme::LongRope => {
                let use_long = seq_len_hint.unwrap_or(self.orig_max_pos + 1) > self.orig_max_pos;
                let factors = if use_long && !self.long_factor.is_empty() {
                    &self.long_factor
                } else {
                    &self.short_factor
                };
                let f = factors
                    .get(pair_idx)
                    .copied()
                    .unwrap_or(self.scale_factor.max(1e-6)) as f64;
                base_inv_freq / f.max(1e-6)
            }
            _ => base_inv_freq,
        };
        (inv_freq, mag)
    }

    /// Pure-Rust CPU reference RoPE over `[T, num_heads, head_dim]` (`f32`), matching
    /// `spark_plug_rope_multi_bf16` / `spark_plug_qk_norm_rope_multi_bf16` across all 7 schemes.
    pub fn apply_rope_cpu_f32(
        &self,
        x: &mut [f32],
        positions: &[i32],
        mrope_positions: Option<&[[i32; 3]]>,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        let t_len = positions.len();
        if x.len() != t_len * num_heads * head_dim {
            return Err(format!(
                "RoPE buffer size mismatch: got {}, expected {}",
                x.len(),
                t_len * num_heads * head_dim
            ));
        }
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err(format!("head_dim={} must be even and > 0", head_dim));
        }
        let rdim = if self.rotary_dim == 0 {
            head_dim
        } else {
            self.rotary_dim.min(head_dim)
        };
        let r_half = rdim / 2;
        let neox = self.is_neox && self.scheme != RopeScheme::GptJ;
        let seq_hint = positions.iter().copied().max().map(|p| (p + 1).max(0) as usize);

        for t in 0..t_len {
            let pos1d = positions[t] as f64;
            let pos3d = mrope_positions.and_then(|m| m.get(t).copied());
            for h in 0..num_heads {
                let row_off = (t * num_heads + h) * head_dim;
                for i in 0..r_half {
                    let pos = if self.scheme == RopeScheme::MRope2D {
                        if let Some(p3) = pos3d {
                            let s0 = self.mrope_sections[0].max(0) as usize;
                            let s1 = self.mrope_sections[1].max(0) as usize;
                            if i < s0 {
                                p3[0] as f64
                            } else if i < s0 + s1 {
                                p3[1] as f64
                            } else {
                                p3[2] as f64
                            }
                        } else {
                            pos1d
                        }
                    } else {
                        pos1d
                    };
                    let (inv_freq, mag) = self.pair_freq_and_scale(i, seq_hint);
                    let angle = pos * inv_freq;
                    let c = angle.cos() * mag;
                    let s = angle.sin() * mag;
                    let (idx0, idx1) = if neox {
                        (row_off + i, row_off + i + r_half)
                    } else {
                        (row_off + 2 * i, row_off + 2 * i + 1)
                    };
                    let x0 = x[idx0] as f64;
                    let x1 = x[idx1] as f64;
                    x[idx0] = (x0 * c - x1 * s) as f32;
                    x[idx1] = (x0 * s + x1 * c) as f32;
                }
            }
        }
        Ok(())
    }
}

/// Pure-Rust Inkling-2 single-head attention reference (with optional `rel_bias`, `sink_logit`,
/// SWA window, and global log-scaling) for parity verification in unit tests.
#[allow(clippy::too_many_arguments)]
pub fn attention_token_cpu_reference_f32(
    q: &[f32],
    k_seq: &[&[f32]],
    v_seq: &[&[f32]],
    rel_bias: Option<&[f32]>,
    sink_logit: Option<f32>,
    swa_window: usize,
    log_n_floor: usize,
    log_alpha: f32,
) -> (Vec<f32>, f32) {
    let seq_len = k_seq.len();
    let head_dim = q.len();
    let base_scale = 1.0f32 / (head_dim as f32).sqrt();
    let eff_scale = if swa_window == 0 && log_n_floor > 0 && seq_len > log_n_floor {
        base_scale * (1.0f32 + log_alpha * ((seq_len as f32) / (log_n_floor as f32)).ln())
    } else {
        base_scale
    };
    let p_beg = if swa_window > 0 && seq_len > swa_window {
        seq_len - swa_window
    } else {
        0
    };

    let mut m_max = sink_logit.unwrap_or(-1e30f32);
    let mut l_sum = if sink_logit.is_some() { 1.0f32 } else { 0.0f32 };
    let mut out = vec![0.0f32; head_dim];

    for pos in p_beg..seq_len {
        let k = k_seq[pos];
        let v = v_seq[pos];
        let mut dot = 0.0f32;
        for d in 0..head_dim {
            dot += q[d] * k[d];
        }
        let rb = if let Some(rb_slice) = rel_bias {
            if rb_slice.is_empty() {
                0.0
            } else {
                let dist = (seq_len - 1 - pos).min(rb_slice.len() - 1);
                rb_slice[dist]
            }
        } else {
            0.0
        };
        let logit = dot * eff_scale + rb;
        let m_new = m_max.max(logit);
        let exp_old = (m_max - m_new).exp();
        let exp_cur = (logit - m_new).exp();
        for d in 0..head_dim {
            out[d] = out[d] * exp_old + exp_cur * v[d];
        }
        l_sum = l_sum * exp_old + exp_cur;
        m_max = m_new;
    }

    let inv_l = 1.0f32 / l_sum.max(1e-12);
    for x in &mut out {
        *x *= inv_l;
    }
    let lse = m_max + l_sum.max(1e-12).ln();
    (out, lse)
}

/// Pure-Rust FlashInfer cascade state merge (`o1, lse1` + `o2, lse2`) reference (`#106`).
pub fn cascade_merge_states_cpu_f32(states: &[(&[f32], f32)]) -> (Vec<f32>, f32) {
    assert!(!states.is_empty());
    let head_dim = states[0].0.len();
    let m_new = states
        .iter()
        .map(|(_, lse)| *lse)
        .fold(-1e30f32, f32::max);
    let mut out = vec![0.0f32; head_dim];
    let mut denom = 0.0f32;
    for &(o, lse) in states {
        let w = (lse - m_new).exp();
        denom += w;
        for d in 0..head_dim {
            out[d] += o[d] * w;
        }
    }
    let inv = 1.0f32 / denom.max(1e-12);
    for x in &mut out {
        *x *= inv;
    }
    (out, m_new + denom.max(1e-12).ln())
}

/// Distributed Context/Sequence-Parallel single-head attention with LSE cascade merge (#214).
///
/// Applies `sink_logit` on CP rank 0 only (`partition.applies_sink_logit`), uses global
/// `partition.global_seq_len` for log-scaling, SWA cutoff, and `rel_bias` distances, then
/// merges partial `(out, lse)` states across `comm` via `cascade_merge_states_cpu_f32`.
#[allow(clippy::too_many_arguments)]
pub fn cp_attention_token_cpu_f32(
    q: &[f32],
    k_local: &[&[f32]],
    v_local: &[&[f32]],
    partition: &CpAttentionPartition,
    rel_bias: Option<&[f32]>,
    sink_logit: Option<f32>,
    swa_window: usize,
    log_n_floor: usize,
    log_alpha: f32,
    comm: &dyn CollectiveComm,
) -> Result<(Vec<f32>, f32), String> {
    if comm.world_size() != partition.cp_size {
        return Err(format!(
            "cp_attention_token_cpu_f32 comm world_size ({}) != cp_size ({})",
            comm.world_size(),
            partition.cp_size
        ));
    }
    if k_local.len() != partition.local_len() || v_local.len() != partition.local_len() {
        return Err(format!(
            "k_local/v_local len ({}/{}) != partition.local_len() ({})",
            k_local.len(),
            v_local.len(),
            partition.local_len()
        ));
    }
    let head_dim = q.len();
    let seq_len = partition.global_seq_len;
    let base_scale = 1.0f32 / (head_dim as f32).sqrt();
    let eff_scale = if swa_window == 0 && log_n_floor > 0 && seq_len > log_n_floor {
        base_scale * (1.0f32 + log_alpha * ((seq_len as f32) / (log_n_floor as f32)).ln())
    } else {
        base_scale
    };
    let p_beg = if swa_window > 0 && seq_len > swa_window {
        seq_len - swa_window
    } else {
        0
    };

    let apply_sink = partition.applies_sink_logit && sink_logit.is_some();
    let mut m_max = if apply_sink {
        sink_logit.unwrap_or(-1e30f32)
    } else {
        -1e30f32
    };
    let mut l_sum = if apply_sink { 1.0f32 } else { 0.0f32 };
    let mut out = vec![0.0f32; head_dim];
    let mut has_any = apply_sink;

    for local_idx in 0..partition.local_len() {
        let global_pos = partition.kv_start + local_idx;
        if global_pos < p_beg {
            continue;
        }
        has_any = true;
        let k = k_local[local_idx];
        let v = v_local[local_idx];
        let mut dot = 0.0f32;
        for d in 0..head_dim {
            dot += q[d] * k[d];
        }
        let rb = if let Some(rb_slice) = rel_bias {
            if rb_slice.is_empty() {
                0.0
            } else {
                let dist = (seq_len - 1 - global_pos).min(rb_slice.len() - 1);
                rb_slice[dist]
            }
        } else {
            0.0
        };
        let logit = dot * eff_scale + rb;
        let m_new = m_max.max(logit);
        let exp_old = (m_max - m_new).exp();
        let exp_cur = (logit - m_new).exp();
        for d in 0..head_dim {
            out[d] = out[d] * exp_old + exp_cur * v[d];
        }
        l_sum = l_sum * exp_old + exp_cur;
        m_max = m_new;
    }

    let lse = if has_any {
        let inv_l = 1.0f32 / l_sum.max(1e-12);
        for x in &mut out {
            *x *= inv_l;
        }
        m_max + l_sum.max(1e-12).ln()
    } else {
        -1e30f32
    };

    if partition.cp_size <= 1 {
        return Ok((out, lse));
    }

    let stride = head_dim + 2;
    let mut send_buf = Vec::with_capacity(stride);
    send_buf.extend_from_slice(&out);
    send_buf.push(lse);
    send_buf.push(if has_any { 1.0f32 } else { 0.0f32 });
    let mut gathered = vec![0.0f32; partition.cp_size * stride];
    comm.all_gather_f32(&send_buf, &mut gathered)?;

    let mut states: Vec<(&[f32], f32)> = Vec::with_capacity(partition.cp_size);
    for r in 0..partition.cp_size {
        let off = r * stride;
        let active = gathered[off + head_dim + 1] > 0.5;
        if active {
            states.push((&gathered[off..off + head_dim], gathered[off + head_dim]));
        }
    }
    if states.is_empty() {
        return Ok((vec![0.0f32; head_dim], -1e30f32));
    }
    Ok(cascade_merge_states_cpu_f32(&states))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn test_attention_backend_parsing_and_rejection() {
        assert_eq!(AttentionBackend::from_str("auto").unwrap(), AttentionBackend::Auto);
        assert_eq!(AttentionBackend::from_str("fa2").unwrap(), AttentionBackend::Fa2);
        assert_eq!(
            AttentionBackend::from_str("flash_attn_2").unwrap(),
            AttentionBackend::Fa2
        );
        assert_eq!(AttentionBackend::from_str("FA3").unwrap(), AttentionBackend::Fa3);
        assert_eq!(AttentionBackend::from_str("fa4").unwrap(), AttentionBackend::Fa4Rel);
        assert_eq!(
            AttentionBackend::from_str("fa4-rel").unwrap(),
            AttentionBackend::Fa4Rel
        );
        assert_eq!(
            AttentionBackend::from_str("flashinfer").unwrap(),
            AttentionBackend::FlashInfer
        );
        assert_eq!(
            AttentionBackend::from_str("simt_splitk").unwrap(),
            AttentionBackend::SimtSplitK
        );
        assert!(AttentionBackend::from_str("").is_err());
        assert!(AttentionBackend::from_str("bogus_attn_xyz").is_err());
    }

    #[test]
    fn test_c_abi_struct_layouts() {
        assert_eq!(size_of::<AttnParamsGpu>(), 64);
        assert_eq!(align_of::<AttnParamsGpu>(), 4);
        assert_eq!(size_of::<RopeConfigGpu>(), 64);
        assert_eq!(align_of::<RopeConfigGpu>(), 8);
    }

    #[test]
    fn test_attention_dispatch_plan_arch_matrix_and_fallbacks() {
        let caps_full = AttentionKernelCaps::all_builtin();
        let caps_legacy = AttentionKernelCaps::legacy_simt_only();

        let b300 = GpuArchInfo::from_sm(10, 3, 160, 232448);
        let plan_b300 = AttentionDispatchPlan::resolve(
            AttentionBackend::Auto,
            &b300,
            None,
            &caps_full,
            128,
            true,
            true,
            KvCacheDtype::Bf16,
        );
        assert_eq!(plan_b300.prefill_backend, AttentionBackend::Fa4Rel);
        assert_eq!(plan_b300.decode_backend, AttentionBackend::FlashInfer);
        assert!(plan_b300.supports_inline_rel_bias);
        assert!(!plan_b300.use_external_flashinfer);

        let h200 = GpuArchInfo::from_sm(9, 0, 132, 232448);
        let plan_h200 = AttentionDispatchPlan::resolve(
            AttentionBackend::Auto,
            &h200,
            None,
            &caps_full,
            128,
            true,
            true,
            KvCacheDtype::Fp8E4m3,
        );
        assert_eq!(plan_h200.prefill_backend, AttentionBackend::Fa3);
        assert_eq!(plan_h200.decode_backend, AttentionBackend::FlashInfer);
        assert!(plan_h200.supports_inline_rel_bias);

        let sm89 = GpuArchInfo::from_sm(8, 9, 128, 101376);
        let plan_89 = AttentionDispatchPlan::resolve(
            AttentionBackend::Auto,
            &sm89,
            None,
            &caps_full,
            192,
            true,
            false,
            KvCacheDtype::Bf16,
        );
        assert_eq!(plan_89.prefill_backend, AttentionBackend::Fa2);
        assert_eq!(plan_89.decode_backend, AttentionBackend::SimtSplitK);

        let sm120 = GpuArchInfo::from_sm(12, 0, 170, 101376);
        let plan_120 = AttentionDispatchPlan::resolve(
            AttentionBackend::Auto,
            &sm120,
            None,
            &caps_full,
            128,
            true,
            true,
            KvCacheDtype::Bf16,
        );
        assert_eq!(plan_120.prefill_backend, AttentionBackend::Fa2);
        assert_eq!(plan_120.decode_backend, AttentionBackend::FlashInfer);

        // Legacy .so fallback without M5.2 symbols
        let plan_leg = AttentionDispatchPlan::resolve(
            AttentionBackend::Auto,
            &b300,
            None,
            &caps_legacy,
            128,
            true,
            true,
            KvCacheDtype::Bf16,
        );
        assert_eq!(plan_leg.prefill_backend, AttentionBackend::SimtSplitK);
        assert_eq!(plan_leg.decode_backend, AttentionBackend::SimtSplitK);
        assert!(!plan_leg.supports_inline_rel_bias);
    }

    #[test]
    fn test_rope_all_7_schemes_cpu_parity() {
        let head_dim = 16usize;
        let positions = [0i32, 5, 17];
        let base_vec: Vec<f32> = (0..positions.len() * 2 * head_dim)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.25)
            .collect();

        // 1. NeoX norm preservation
        let mut x = base_vec.clone();
        let cfg = RopeConfig {
            scheme: RopeScheme::NeoX,
            head_dim,
            rotary_dim: head_dim,
            ..RopeConfig::default()
        };
        cfg.apply_rope_cpu_f32(&mut x, &positions, None, 2, head_dim)
            .unwrap();
        let norm_in: f32 = base_vec.iter().map(|v| v * v).sum();
        let norm_out: f32 = x.iter().map(|v| v * v).sum();
        assert!((norm_in - norm_out).abs() < 1e-4);

        // 2. GptJ interleaved norm preservation & differs from NeoX at pos>0
        let mut x_gptj = base_vec.clone();
        let cfg_gptj = RopeConfig {
            scheme: RopeScheme::GptJ,
            is_neox: false,
            head_dim,
            rotary_dim: head_dim,
            ..RopeConfig::default()
        };
        cfg_gptj
            .apply_rope_cpu_f32(&mut x_gptj, &positions, None, 2, head_dim)
            .unwrap();
        let norm_gptj: f32 = x_gptj.iter().map(|v| v * v).sum();
        assert!((norm_in - norm_gptj).abs() < 1e-4);
        assert_ne!(&x[head_dim * 2..], &x_gptj[head_dim * 2..]);

        // 3. Partial rotary preserves unrotated tail [rotary_dim..head_dim]
        let mut x_part = base_vec.clone();
        let cfg_part = RopeConfig {
            scheme: RopeScheme::Partial,
            head_dim,
            rotary_dim: 8,
            ..RopeConfig::default()
        };
        cfg_part
            .apply_rope_cpu_f32(&mut x_part, &positions, None, 2, head_dim)
            .unwrap();
        for t in 0..positions.len() {
            for h in 0..2 {
                let off = (t * 2 + h) * head_dim;
                assert_eq!(&x_part[off + 8..off + 16], &base_vec[off + 8..off + 16]);
            }
        }

        // 4. NTK, 5. YaRN, 6. LongRoPE, 7. MRope2D
        let ntk_cfg = RopeConfig::from_parts(
            head_dim,
            10000.0,
            None,
            Some(&serde_json::json!({"rope_type": "ntk", "factor": 4.0})),
            32768,
        );
        assert_eq!(ntk_cfg.scheme, RopeScheme::Ntk);
        let mut x_ntk = base_vec.clone();
        ntk_cfg
            .apply_rope_cpu_f32(&mut x_ntk, &positions, None, 2, head_dim)
            .unwrap();

        let yarn_cfg = RopeConfig::from_parts(
            head_dim,
            10000.0,
            None,
            Some(&serde_json::json!({
                "rope_type": "yarn",
                "factor": 8.0,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0
            })),
            32768,
        );
        assert_eq!(yarn_cfg.scheme, RopeScheme::Yarn);
        assert!(yarn_cfg.yarn_mscale > 1.0);
        let mut x_yarn = base_vec.clone();
        yarn_cfg
            .apply_rope_cpu_f32(&mut x_yarn, &positions, None, 2, head_dim)
            .unwrap();

        let long_cfg = RopeConfig::from_parts(
            head_dim,
            10000.0,
            None,
            Some(&serde_json::json!({
                "rope_type": "longrope",
                "original_max_position_embeddings": 4096,
                "short_factor": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                "long_factor": [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
            })),
            32768,
        );
        assert_eq!(long_cfg.scheme, RopeScheme::LongRope);
        let mut x_long = base_vec.clone();
        long_cfg
            .apply_rope_cpu_f32(&mut x_long, &positions, None, 2, head_dim)
            .unwrap();

        let mrope_cfg = RopeConfig::from_parts(
            head_dim,
            10000.0,
            None,
            Some(&serde_json::json!({
                "rope_type": "mrope",
                "mrope_section": [2, 3, 3]
            })),
            32768,
        );
        assert_eq!(mrope_cfg.scheme, RopeScheme::MRope2D);
        let mpos = [[0, 0, 0], [1, 2, 3], [2, 4, 6]];
        let mut x_mrope = base_vec.clone();
        mrope_cfg
            .apply_rope_cpu_f32(&mut x_mrope, &positions, Some(&mpos), 2, head_dim)
            .unwrap();
        let norm_m: f32 = x_mrope.iter().map(|v| v * v).sum();
        assert!((norm_in - norm_m).abs() < 1e-4);
    }

    #[test]
    fn test_cascade_merge_matches_monolithic_attention_cpu_reference() {
        let q = [0.5f32, -0.3, 0.8, 0.1];
        let k0 = [0.2f32, 0.4, -0.1, 0.7];
        let k1 = [-0.5f32, 0.1, 0.6, 0.2];
        let k2 = [0.9f32, -0.2, 0.3, -0.4];
        let k3 = [0.1f32, 0.8, -0.5, 0.6];
        let v0 = [1.0f32, 0.0, 0.5, -0.5];
        let v1 = [0.0f32, 1.0, -0.5, 0.5];
        let v2 = [0.5f32, 0.5, 1.0, 0.0];
        let v3 = [-0.5f32, 0.2, 0.3, 1.0];

        let (mono_o, mono_lse) = attention_token_cpu_reference_f32(
            &q,
            &[&k0, &k1, &k2, &k3],
            &[&v0, &v1, &v2, &v3],
            None,
            None,
            0,
            8192,
            0.1,
        );
        let (p_o, p_lse) = attention_token_cpu_reference_f32(
            &q,
            &[&k0, &k1],
            &[&v0, &v1],
            None,
            None,
            0,
            8192,
            0.1,
        );
        let (s_o, s_lse) = attention_token_cpu_reference_f32(
            &q,
            &[&k2, &k3],
            &[&v2, &v3],
            None,
            None,
            0,
            8192,
            0.1,
        );
        let (merged_o, merged_lse) = cascade_merge_states_cpu_f32(&[(&p_o, p_lse), (&s_o, s_lse)]);
        assert!((mono_lse - merged_lse).abs() < 1e-5);
        for d in 0..4 {
            assert!((mono_o[d] - merged_o[d]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_dynamic_flashinfer_inactive_when_absent() {
        let fi = DynamicFlashInfer::try_load_from_candidates(&[
            "/nonexistent/path/libflashinfer_nope.so".to_string(),
        ]);
        assert!(!fi.is_external_loaded());
        assert!(fi.loaded_path().is_none());
        assert!(!fi.supports_rel_bias());
    }

    #[test]
    fn test_external_flashinfer_incompatible_with_rel_bias_falls_back_to_simt() {
        let h200 = GpuArchInfo::from_sm(9, 0, 132, 232448);
        let caps_incompat = AttentionKernelCaps {
            has_tc_prefill: true,
            has_fa4_rel: false,
            has_varlen_simt: true,
            has_multi_simt: true,
            has_builtin_flashinfer_prefill: false,
            has_builtin_flashinfer_decode: false,
            has_external_flashinfer: true,
            external_flashinfer_supports_rel_bias: false,
        };
        // With rel_bias/sinks and no builtin FlashInfer, incompatible external .so must NOT select FlashInfer
        let plan_rel = AttentionDispatchPlan::resolve(
            AttentionBackend::Auto,
            &h200,
            None,
            &caps_incompat,
            128,
            true,
            true,
            KvCacheDtype::Bf16,
        );
        assert_eq!(plan_rel.prefill_backend, AttentionBackend::Fa3);
        assert_eq!(plan_rel.decode_backend, AttentionBackend::SimtSplitK);
        assert!(!plan_rel.use_external_flashinfer);

        let plan_forced = AttentionDispatchPlan::resolve(
            AttentionBackend::FlashInfer,
            &h200,
            None,
            &caps_incompat,
            128,
            true,
            false,
            KvCacheDtype::Bf16,
        );
        assert_eq!(plan_forced.prefill_backend, AttentionBackend::Fa3);
        assert_eq!(plan_forced.decode_backend, AttentionBackend::SimtSplitK);
        assert!(!plan_forced.use_external_flashinfer);

        // Without rel_bias and without sinks, external FlashInfer IS compatible
        let plan_plain = AttentionDispatchPlan::resolve(
            AttentionBackend::Auto,
            &h200,
            None,
            &caps_incompat,
            128,
            false,
            false,
            KvCacheDtype::Bf16,
        );
        assert_eq!(plan_plain.decode_backend, AttentionBackend::FlashInfer);
        assert!(plan_plain.use_external_flashinfer);

        // With external_flashinfer_supports_rel_bias=true, it IS compatible even with rel_bias+sinks
        let caps_compat = AttentionKernelCaps {
            external_flashinfer_supports_rel_bias: true,
            ..caps_incompat
        };
        let plan_ext_rel = AttentionDispatchPlan::resolve(
            AttentionBackend::FlashInfer,
            &h200,
            None,
            &caps_compat,
            128,
            true,
            true,
            KvCacheDtype::Bf16,
        );
        assert_eq!(plan_ext_rel.prefill_backend, AttentionBackend::FlashInfer);
        assert_eq!(plan_ext_rel.decode_backend, AttentionBackend::FlashInfer);
        assert!(plan_ext_rel.use_external_flashinfer);
    }

    #[test]
    fn test_tp_attention_sharding_and_gqa_kv_replication() {
        // Case 1: global_kv_heads >= tp_size (Inkling-2-Mini: 24 Q heads, 8 KV heads, tp=4)
        let s = TpAttentionSharding::new(24, 8, 128, 4, 2).unwrap();
        assert_eq!(s.local_q_heads, 6);
        assert_eq!(s.local_kv_heads, 2);
        assert_eq!(s.q_head_start, 12);
        assert_eq!(s.kv_head_start, 4);
        assert_eq!(s.kv_replication_factor, 1);
        assert_eq!(s.gqa_group_size(), 3);

        // Case 2: tp_size > global_kv_heads -> KV replication (32 Q heads, 8 KV heads, tp=16)
        let r0 = TpAttentionSharding::new(32, 8, 4, 16, 0).unwrap();
        let r1 = TpAttentionSharding::new(32, 8, 4, 16, 1).unwrap();
        let r2 = TpAttentionSharding::new(32, 8, 4, 16, 2).unwrap();
        assert_eq!(r0.local_q_heads, 2);
        assert_eq!(r0.local_kv_heads, 1);
        assert_eq!(r0.kv_replication_factor, 2);
        assert_eq!(r0.kv_head_start, 0);
        assert_eq!(r1.kv_head_start, 0); // replicated across rank 0 and rank 1
        assert_eq!(r2.kv_head_start, 1);

        let params = r1.to_local_attn_params(AttnParamsGpu::default());
        assert_eq!(params.num_q_heads, 2);
        assert_eq!(params.num_kv_heads, 1);

        let global_q: Vec<f32> = (0..(2 * 32 * 4)).map(|i| i as f32).collect();
        let global_kv: Vec<f32> = (0..(2 * 8 * 4)).map(|i| i as f32).collect();
        let q1 = r1.shard_q_slice(&global_q, 2).unwrap();
        let kv0 = r0.shard_kv_slice(&global_kv, 2).unwrap();
        let kv1 = r1.shard_kv_slice(&global_kv, 2).unwrap();
        assert_eq!(q1.len(), 2 * 2 * 4);
        assert_eq!(kv0, kv1);
        assert_eq!(&kv1[..4], &[0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_cp_attention_matches_monolithic_with_sink_rel_bias_and_swa() {
        use crate::inkling_engine::distributed::SimulatedChannelComm;

        let head_dim = 4usize;
        let seq_len = 10usize;
        let q = vec![0.4f32, -0.2, 0.7, 0.1];
        let k_vecs: Vec<Vec<f32>> = (0..seq_len)
            .map(|p| vec![((p + 1) as f32 * 0.13).sin(), ((p + 2) as f32 * 0.21).cos(), 0.3, -0.4])
            .collect();
        let v_vecs: Vec<Vec<f32>> = (0..seq_len)
            .map(|p| vec![(p as f32) * 0.1, 1.0 - (p as f32) * 0.05, 0.25, -0.3])
            .collect();
        let rel_bias = vec![0.2f32, 0.15, 0.1, 0.05, 0.0, -0.05, -0.1, -0.15];
        let sink = Some(0.35f32);

        let k_refs: Vec<&[f32]> = k_vecs.iter().map(|v| v.as_slice()).collect();
        let v_refs: Vec<&[f32]> = v_vecs.iter().map(|v| v.as_slice()).collect();

        // Case A: Full global attention with rel_bias + sink_logit + log-scaling active (seq_len=10 > log_n_floor=4)
        let (mono_o, mono_lse) = attention_token_cpu_reference_f32(
            &q,
            &k_refs,
            &v_refs,
            Some(&rel_bias),
            sink,
            0,
            4,
            0.15,
        );

        let comms = SimulatedChannelComm::new_group(4).unwrap();
        let handles: Vec<_> = comms
            .into_iter()
            .map(|c| {
                let q_c = q.clone();
                let k_c = k_vecs.clone();
                let v_c = v_vecs.clone();
                let rb_c = rel_bias.clone();
                std::thread::spawn(move || {
                    let ring = CpRingPlan::new(4, c.rank()).unwrap();
                    let part = CpAttentionPartition::from_ring_plan(&ring, seq_len);
                    let kl: Vec<&[f32]> = k_c[part.kv_start..part.kv_end]
                        .iter()
                        .map(|x| x.as_slice())
                        .collect();
                    let vl: Vec<&[f32]> = v_c[part.kv_start..part.kv_end]
                        .iter()
                        .map(|x| x.as_slice())
                        .collect();
                    cp_attention_token_cpu_f32(
                        &q_c,
                        &kl,
                        &vl,
                        &part,
                        Some(&rb_c),
                        sink,
                        0,
                        4,
                        0.15,
                        c.as_ref(),
                    )
                    .unwrap()
                })
            })
            .collect();
        for h in handles {
            let (cp_o, cp_lse) = h.join().unwrap();
            assert!((cp_lse - mono_lse).abs() < 1e-5, "lse {} vs {}", cp_lse, mono_lse);
            for d in 0..head_dim {
                assert!((cp_o[d] - mono_o[d]).abs() < 1e-5, "d={} {} vs {}", d, cp_o[d], mono_o[d]);
            }
        }

        // Case B: SWA window = 4 (ranks 0..1 partially/completely outside SWA, rank 0 still applies sink!)
        let (swa_o, swa_lse) = attention_token_cpu_reference_f32(
            &q,
            &k_refs,
            &v_refs,
            Some(&rel_bias),
            sink,
            4,
            4,
            0.15,
        );
        let comms2 = SimulatedChannelComm::new_group(4).unwrap();
        let handles2: Vec<_> = comms2
            .into_iter()
            .map(|c| {
                let q_c = q.clone();
                let k_c = k_vecs.clone();
                let v_c = v_vecs.clone();
                let rb_c = rel_bias.clone();
                std::thread::spawn(move || {
                    let ring = CpRingPlan::new(4, c.rank()).unwrap();
                    let part = CpAttentionPartition::from_ring_plan(&ring, seq_len);
                    let kl: Vec<&[f32]> = k_c[part.kv_start..part.kv_end]
                        .iter()
                        .map(|x| x.as_slice())
                        .collect();
                    let vl: Vec<&[f32]> = v_c[part.kv_start..part.kv_end]
                        .iter()
                        .map(|x| x.as_slice())
                        .collect();
                    cp_attention_token_cpu_f32(
                        &q_c,
                        &kl,
                        &vl,
                        &part,
                        Some(&rb_c),
                        sink,
                        4,
                        4,
                        0.15,
                        c.as_ref(),
                    )
                    .unwrap()
                })
            })
            .collect();
        for h in handles2 {
            let (cp_o, cp_lse) = h.join().unwrap();
            assert!((cp_lse - swa_lse).abs() < 1e-5, "swa lse {} vs {}", cp_lse, swa_lse);
            for d in 0..head_dim {
                assert!((cp_o[d] - swa_o[d]).abs() < 1e-5);
            }
        }
    }
}
