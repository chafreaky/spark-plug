//! Dynamic FFI loader for SparkPlug's complete native Blackwell CUDA runtime (`libspark_plug_kernels.so`).
//! Provides all 10 Blackwell `sm_103a` kernels + pure C ABI GPU memory management directly from Rust.

pub use crate::inkling_engine::attention::{AttnParamsGpu, RopeConfigGpu};

#[cfg(feature = "native")]
use std::ffi::CString;
use std::ffi::c_void;
use std::os::raw::c_char;
use std::path::Path;
#[cfg(feature = "native")]
use std::sync::Arc;

pub type NvtxRangePushAFn = unsafe extern "C" fn(*const c_char) -> i32;
pub type NvtxRangePopFn = unsafe extern "C" fn() -> i32;
pub type NvtxMarkAFn = unsafe extern "C" fn(*const c_char);
pub type CudaProfilerStartFn = unsafe extern "C" fn() -> i32;
pub type CudaProfilerStopFn = unsafe extern "C" fn() -> i32;

pub type RmsNormFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, f32, *mut c_void) -> i32;
pub type Bf16GemvFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
pub type EmbeddingLookupFn = unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
pub type AddBf16Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, *mut c_void) -> i32;
pub type MulSigmoidGateFn = unsafe extern "C" fn(*mut c_void, *const c_void, i32, *mut c_void) -> i32;
pub type Bf16ToF32Fn = unsafe extern "C" fn(*const c_void, *mut f32, i32, *mut c_void) -> i32;
pub type ArgmaxBf16Fn = unsafe extern "C" fn(*const c_void, *mut i32, i32, *mut c_void) -> i32;
pub type CudaMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
pub type CudaFreeFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type CudaH2dFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> i32;
pub type CudaD2hFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> i32;
pub type CudaD2dFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> i32;
pub type CudaMemsetZeroFn = unsafe extern "C" fn(*mut c_void, usize, *mut c_void) -> i32;
pub type CudaSyncFn = unsafe extern "C" fn() -> i32;
pub type PagedGqaInitScratchFn = unsafe extern "C" fn(i32, i32) -> i32;
pub type CudaStreamCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
pub type CudaStreamDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type CudaStreamSyncFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type CudaGraphBeginFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type CudaGraphEndFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
pub type CudaGraphLaunchFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
pub type CudaGraphDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type Bf16GemmBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
pub type EmbeddingLookupBatchFn = unsafe extern "C" fn(*const c_void, *mut c_void, *const i32, i32, i32, *mut c_void) -> i32;
pub type AttnResMixNormBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const f32, *const c_void, *mut c_void, i32, i32, i32, f32, *mut c_void) -> i32;
pub type AttnResMixRawF32BatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const f32, *mut f32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type ControllerBlendNormBatchFn = unsafe extern "C" fn(*const f32, *const f32, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, f32, *mut c_void) -> i32;
pub type QkvClipNormBatchFn = unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, *const c_void, i32, i32, i32, i32, i32, f32, f32, *mut c_void) -> i32;
pub type RelBiasBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut f32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type WriteKvBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, *const i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type TopkRouterBiasBatchFn = unsafe extern "C" fn(*const c_void, *const f32, *const c_void, *mut i32, *mut f32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type Nvfp4TopkMoeW13BatchFn = unsafe extern "C" fn(*const u8, *const c_void, *const f32, f32, *const c_void, *const i32, *mut c_void, i32, i32, i32, i32, *mut c_void) -> i32;
pub type Nvfp4TopkMoeW2BatchFn = unsafe extern "C" fn(*const u8, *const c_void, *const f32, f32, *const c_void, *const i32, *const f32, *mut c_void, i32, i32, i32, i32, *mut c_void) -> i32;
pub type Fp8TopkMoeW13BatchFn = unsafe extern "C" fn(*const c_void, *const u8, *const c_void, *const i32, *mut c_void, i32, i32, i32, i32, *mut c_void) -> i32;
pub type Fp8TopkMoeW2BatchFn = unsafe extern "C" fn(*const c_void, *const u8, *const c_void, *const i32, *const f32, *mut c_void, i32, i32, i32, i32, *mut c_void) -> i32;
pub type CublasInitFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type DsparkMixNormFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, f32, f32, f32, f32, *const c_void, *mut c_void, i32, i32, f32, *mut c_void) -> i32;
pub type DsparkHeadNormRopeFn = unsafe extern "C" fn(*mut c_void, *const c_void, i32, i32, i32, i32, f32, f32, *mut c_void) -> i32;
pub type DsparkBlockAttnFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const i32, *mut c_void, i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type SwigluBf16Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, *mut c_void) -> i32;
pub type DsparkMarkovGateFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, i32, *mut c_void) -> i32;
pub type Bf16GemmNnFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
pub type DsparkFoldLogitsArgmaxFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut i32, i32, *mut c_void) -> i32;
pub type ShortConv1dMultiFn = unsafe extern "C" fn(*mut c_void, *const i32, *const c_void, *const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
pub type ShortConv1dResidualAddMultiFn = unsafe extern "C" fn(*mut c_void, *const i32, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, i32, i32, *mut c_void) -> i32;

/// C ABI struct matching `struct SparkPlugBlockTableDeltaEntry` in `spark_plug_inkling_kernels.cu` (#54).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BlockTableDeltaGpu {
    pub slot_id: i32,
    pub block_idx: i32,
    pub phys_block_id: i32,
}

/// C ABI struct matching `struct SparkPlugSampleParamsGpu` in `spark_plug_inkling_kernels.cu` (#177, #180-#189).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SampleParamsGpu {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub typical_p: f32,
    pub top_a: f32,
    pub epsilon_cutoff: f32,
    pub eta_cutoff: f32,
    pub top_k: i32,
}

impl Default for SampleParamsGpu {
    fn default() -> Self {
        Self {
            seed: 42,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 1.0,
            top_a: 0.0,
            epsilon_cutoff: 0.0,
            eta_cutoff: 0.0,
            top_k: -1,
        }
    }
}

// M3.4 optional C ABI types (loaded as `Option<Fn>` for backward compatibility with older `.so` files)
pub type CudaMemGetInfoFn = unsafe extern "C" fn(*mut usize, *mut usize) -> i32;
pub type CudaHostAllocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> i32;
pub type CudaHostFreeFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type CudaH2dAsyncFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> i32;
pub type CudaD2hAsyncFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, *mut c_void) -> i32;
pub type PagedGqaEnsureScratchFn = unsafe extern "C" fn(i32, i32, i32) -> i32;
pub type RouterEnsureScratchFn = unsafe extern "C" fn(i32, i32) -> i32;
pub type UpdateBlockTableDeltaFn = unsafe extern "C" fn(*mut i32, *const BlockTableDeltaGpu, i32, i32, i32, *mut c_void) -> i32;
pub type CopyKvBlockLayersFn = unsafe extern "C" fn(*const *mut c_void, *const *mut c_void, i32, i32, i32, usize, usize, *mut c_void) -> i32;
pub type ShortConv1dMultiKFn = unsafe extern "C" fn(*mut c_void, *const i32, *const c_void, *const c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
pub type ShortConv1dMultiKKvPairFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *const i32, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
pub type ShortConv1dResidualAddMultiKFn = unsafe extern "C" fn(*mut c_void, *const i32, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
pub type WriteKvMultiSlottedBf16Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, *const i32, *const i32, *const i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type PagedGqaRelMultiSlottedBf16Fn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *const f32, *const f32, *mut c_void, i32, i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type ShortConv1dVarlenFn = unsafe extern "C" fn(*mut c_void, *const i32, *const i32, *const c_void, *const c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
pub type ShortConv1dResidualAddVarlenFn = unsafe extern "C" fn(*mut c_void, *const i32, *const i32, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
pub type WriteKvVarlenBf16Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, *const i32, *const i32, *const i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type PagedGqaRelVarlenBf16Fn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *const i32, *const f32, *const f32, *mut c_void, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type WriteKvMultiFp8Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, *const i32, *const i32, *const i32, *const f32, *const f32, i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type PagedGqaRelMultiFp8Fn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *const f32, *const f32, *mut c_void, *const f32, *const f32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type WriteKvVarlenFp8Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, *const i32, *const i32, *const i32, *const f32, *const f32, i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type PagedGqaRelVarlenFp8Fn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *const i32, *const f32, *const f32, *mut c_void, *const f32, *const f32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type WriteKvMultiInt8Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, *const i32, *const i32, *const i32, *const f32, *const f32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type PagedGqaRelMultiInt8Fn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *const f32, *const f32, *mut c_void, *const f32, *const f32, i32, i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type WriteKvVarlenInt8Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, *const i32, *const i32, *const i32, *const f32, *const f32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type PagedGqaRelVarlenInt8Fn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *const i32, *const f32, *const f32, *mut c_void, *const f32, *const f32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type UpdateKvAmaxBf16Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut f32, *mut f32, i32, i32, i32, *mut c_void) -> i32;
pub type CaptureConvBoundariesBf16Fn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *const i32, *const i32, *const i32, *const i32, i32, i32, i32, *mut c_void) -> i32;

// M4.2 optional C ABI sampling, penalty, mask, logit_bias & logprobs kernel types
pub type ApplyPenaltiesBatchBf16Fn = unsafe extern "C" fn(*mut c_void, *const i32, *const i32, *const i32, *const f32, *const f32, *const f32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type ApplyLogitBiasBatchBf16Fn = unsafe extern "C" fn(*mut c_void, *const i32, *const i32, *const f32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type ApplyBitmaskClampBatchBf16Fn = unsafe extern "C" fn(*mut c_void, *const u32, *const i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type ApplyBannedTokensBatchBf16Fn = unsafe extern "C" fn(*mut c_void, *const i32, *const i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type SampleBatchBf16Fn = unsafe extern "C" fn(*const c_void, *const SampleParamsGpu, *mut i32, i32, i32, i32, *mut c_void) -> i32;
pub type LogSoftmaxTopkBf16Fn = unsafe extern "C" fn(*const c_void, *const i32, *const i32, *mut f32, *mut i32, *mut f32, i32, i32, i32, i32, *mut c_void) -> i32;

/// C ABI struct matching `struct SparkPlugSpecVerifySeqGpu` in `spark_plug_inkling_kernels.cu` (#169, #187).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SpecVerifySeqGpu {
    pub req_seed: u64,
    pub ctx_pos: i32,
    pub verify_row_start: i32,
    pub draft_len: i32,
    pub is_ngram: i32,
}

// M4.3 optional C ABI batched/graphed DSpark-7, LoopCD, warp & speculative rejection kernel types
pub type DsparkFoldLogitsArgmaxBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut f32, *mut i32, *mut i32, *mut i32, i32, i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type DsparkFoldLogitsBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type DsparkCaptureVarlenAuxFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const i32, *const i32, *mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
pub type DsparkMixNormSlottedFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const i32, f32, f32, f32, f32, *const c_void, *mut c_void, i32, i32, f32, *mut c_void) -> i32;
pub type DsparkBuildBlockEmbedFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const i32, *mut c_void, i32, i32, i32, f32, *mut c_void) -> i32;
pub type DsparkHeadNormRopeBlockDevFn = unsafe extern "C" fn(*mut c_void, *const c_void, *const i32, i32, i32, i32, i32, f32, f32, *mut c_void) -> i32;
pub type DsparkHeadNormRopeVarlenFn = unsafe extern "C" fn(*mut c_void, *const c_void, *const i32, i32, i32, i32, f32, f32, *mut c_void) -> i32;
pub type DsparkBlockAttnBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *mut c_void, *mut f32, *mut f32, *mut f32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type DsparkPackDraftHFn = unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;
pub type DsparkPrepRnnInBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *const i32, *const c_void, *const c_void, *mut c_void, i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type DsparkMarkovGateBatchFn = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, *mut c_void) -> i32;
pub type LoopcdContrastBatchBf16Fn = unsafe extern "C" fn(*mut c_void, *const c_void, *const i32, *const f32, i32, i32, i32, i32, f32, *mut c_void) -> i32;
pub type SampleWarpBatchBf16Fn = unsafe extern "C" fn(*mut c_void, *const SampleParamsGpu, *mut i32, *mut f32, *mut f32, *mut i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type SpecRejectVerifyBatchBf16Fn = unsafe extern "C" fn(*const c_void, *const SampleParamsGpu, *const f32, *const f32, *const i32, *const c_void, *const SampleParamsGpu, *const f32, *const f32, *const i32, *const SpecVerifySeqGpu, *mut i32, *mut i32, i32, i32, i32, i32, i32, *mut c_void) -> i32;
pub type PackVerifyTokensBatchFn = unsafe extern "C" fn(*const i32, *const i32, *const i32, *const i32, *mut i32, i32, i32, *mut c_void) -> i32;
pub type SnapshotSlotsConvBf16Fn = unsafe extern "C" fn(*const c_void, *mut c_void, *const i32, i32, usize, *mut c_void) -> i32;
pub type RestoreSlotsConvBf16Fn = unsafe extern "C" fn(*mut c_void, *const c_void, *const i32, i32, usize, *mut c_void) -> i32;

// M5.1 optional C ABI multi-arch device info (#155) & scale swizzling (#160)
pub type CudaDeviceInfoFn = unsafe extern "C" fn(*mut i32, *mut i32, *mut i32, *mut usize) -> i32;
pub type SwizzleScalesFn = unsafe extern "C" fn(*const c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32;

// M5.2 optional C ABI Attention Backends & Kernel Fusions (#105-#109, #140-#149)
pub type PagedGqaEnsureVarlenScratchFn = unsafe extern "C" fn(i32, i32, i32, i32, i32) -> i32;
pub type PagedGqaRelPrefillTcFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *const i32,
    *const c_void, *const c_void, *const f32, *const f32, *mut c_void, *const f32, *const f32,
    *const AttnParamsGpu, *mut c_void,
) -> i32;
pub type FlashInferPagedPrefillFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32, *const i32,
    *const f32, *mut c_void, *mut f32, *const f32, *const f32, *const AttnParamsGpu, *mut c_void,
) -> i32;
pub type FlashInferPagedDecodeFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32,
    *const f32, *mut c_void, *mut f32, *const f32, *const f32, *const AttnParamsGpu, *mut c_void,
) -> i32;
pub type FlashInferPagedDecodeSlottedFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const i32, *const i32, *const i32,
    *const f32, *const f32, *mut c_void, *const f32, *const f32, *const AttnParamsGpu, *mut c_void,
) -> i32;
pub type FlashInferCascadeMergeStatesFn = unsafe extern "C" fn(
    *const c_void, *const f32, *mut c_void, *mut f32, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type NormQuantFp8Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *mut c_void, *mut f32, *mut c_void, i32, i32, f32, *mut c_void,
) -> i32;
pub type NormQuantNvfp4Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *mut u8, *mut c_void, *mut f32, f32, i32, i32, f32, *mut c_void,
) -> i32;
pub type ActQuantFp8Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *mut c_void, *mut f32, i32, i32, i32, i32, f32, f32, *mut c_void,
) -> i32;
pub type ActQuantNvfp4Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *mut u8, *mut c_void, *mut f32, f32, i32, i32, i32, i32, f32, f32, *mut c_void,
) -> i32;
pub type FusedAddRmsNormBf16Fn = unsafe extern "C" fn(
    *mut c_void, *const c_void, *const c_void, *mut c_void, i32, i32, f32, *mut c_void,
) -> i32;
pub type RopeMultiBf16Fn = unsafe extern "C" fn(
    *mut c_void, *const i32, i32, i32, i32, i32, *const RopeConfigGpu, *mut c_void,
) -> i32;
pub type QkNormRopeMultiBf16Fn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *const c_void, *const c_void, *const i32, i32, i32, i32, i32, i32, f32,
    *const RopeConfigGpu, *mut c_void,
) -> i32;
pub type Bf16GemmQRGateSinkKvBatchFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void,
    *const c_void, *mut c_void, *mut c_void, *mut c_void, *mut f32, *mut c_void, *mut c_void,
    i32, i32, i32, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type Bf16GemmQkvBatchFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void,
    *mut c_void, *mut c_void, *mut c_void, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type Bf16GemmGatedOBatchFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *mut c_void, i32, i32, i32, *mut c_void,
) -> i32;
pub type QkvClipNormFusedBatchBf16Fn = unsafe extern "C" fn(
    *mut c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, *const c_void,
    i32, i32, i32, i32, i32, f32, f32, f32, *mut c_void,
) -> i32;
pub type QkvClipNormRelWriteKvFp8MultiBf16Fn = unsafe extern "C" fn(
    *mut c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void,
    *const c_void, *mut f32, *mut c_void, *mut c_void,
    *const i32, *const i32, *const i32, *const f32, *const f32,
    i32, i32, i32, i32, i32, i32, i32, i32, f32, f32, f32, *mut c_void,
) -> i32;
pub type AttnResMixRawF32QkvBatchFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const f32,
    *mut f32, *mut f32, *mut f32,
    i32, i32, i32, f32, *mut c_void,
) -> i32;
pub type AttnResMixNormBf16QkvBatchFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const f32,
    *const c_void, *const c_void, *const c_void,
    *mut c_void, *mut c_void, *mut c_void,
    i32, i32, i32, f32, *mut c_void,
) -> i32;
pub type ShortConv1dTiledVarlenBf16Fn = unsafe extern "C" fn(
    *mut c_void, *const i32, *const i32, *const c_void, *const c_void, *mut c_void, *mut c_void,
    i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type ShortConv1dResidualAddTiledVarlenBf16Fn = unsafe extern "C" fn(
    *mut c_void, *const i32, *const i32, *const c_void, *const c_void, *const c_void, *const c_void,
    *mut c_void, i32, i32, i32, i32, *mut c_void,
) -> i32;

/// C ABI struct matching `struct SparkPlugMoeGroupedParams` in `spark_plug_inkling_kernels.cu` (#132, #133, #138).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoeGroupedParamsGpu {
    pub t: i32,
    pub e: i32,
    pub top_k: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
    pub max_padded: i32,
    pub block_m: i32,
    pub quant_kind: i32,
    pub w_sc_swizzled: i32,
    pub act_mode: i32,
    pub w13_layout: i32,
    pub w13_denom: f32,
    pub w2_denom: f32,
    pub gate_cap: f32,
    pub up_cap: f32,
    pub _reserved: i32,
}

impl Default for MoeGroupedParamsGpu {
    fn default() -> Self {
        Self {
            t: 0,
            e: 0,
            top_k: 0,
            hidden_size: 0,
            inter_size: 0,
            max_padded: 0,
            block_m: 16,
            quant_kind: 1,
            w_sc_swizzled: 0,
            act_mode: 1,
            w13_layout: 2,
            w13_denom: 2688.0,
            w2_denom: 2688.0,
            gate_cap: 4.0,
            up_cap: 25.0,
            _reserved: 0,
        }
    }
}

// M5.3 optional C ABI Quantized GEMMs, cuBLASLt, Grouped MoE & ParallelLMHead (#117-#121, #130, #132-#135, #138, #153)
pub type TopkRouterBf16Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *mut i32, *mut f32, i32, i32, i32, *mut c_void,
) -> i32;
pub type Nvfp4ExpertGemvBf16Fn = unsafe extern "C" fn(
    *const u8, *const c_void, *const f32, f32, *const c_void, *mut c_void, i32, i32, i32, *mut c_void,
) -> i32;
pub type HasCublasLtFn = unsafe extern "C" fn() -> i32;
pub type CublasLtEnsureWorkspaceFn = unsafe extern "C" fn(usize) -> i32;
pub type Bf16GemmEpilogueFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *mut c_void, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type ScaledFp8QuantFn = unsafe extern "C" fn(
    *const c_void, *mut c_void, *mut f32, *const f32, i32, i32, i32, *mut c_void,
) -> i32;
pub type ScaledFp4QuantFn = unsafe extern "C" fn(
    *const c_void, *mut u8, *mut c_void, *mut f32, f32, i32, i32, i32, *mut c_void,
) -> i32;
pub type ScaledMxfp8QuantFn = unsafe extern "C" fn(
    *const c_void, *mut c_void, *mut u8, i32, i32, i32, *mut c_void,
) -> i32;
pub type Nvfp4GemmBf16Fn = unsafe extern "C" fn(
    *const u8, *const c_void, *const f32, *const c_void,
    *const u8, *const c_void, *const f32, f32,
    *const c_void, *mut c_void, i32, i32, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type Mxfp8GemmBf16Fn = unsafe extern "C" fn(
    *const c_void, *const u8, *const c_void,
    *const c_void, *const u8, *const c_void,
    *mut c_void, i32, i32, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type Fp8BlockwiseGemmBf16Fn = unsafe extern "C" fn(
    *const c_void, *const f32, *const c_void, *const f32,
    *const c_void, *mut c_void, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type Fp8BlockwiseQuant128Fn = unsafe extern "C" fn(
    *const c_void, *mut c_void, *mut f32, i32, i32, *mut c_void,
) -> i32;
pub type Fp8BlockwiseDequant128Fn = unsafe extern "C" fn(
    *const c_void, *const f32, *mut c_void, i32, i32, *mut c_void,
) -> i32;
pub type Fp8ScaledMmBf16Fn = unsafe extern "C" fn(
    *const c_void, *const f32, *const c_void, *const f32,
    *const c_void, *mut c_void, i32, i32, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type TopkSoftmaxBatchBf16Fn = unsafe extern "C" fn(
    *const c_void, *mut i32, *mut f32, i32, i32, i32, i32, f32, i32, *mut c_void,
) -> i32;
pub type TopkSigmoidBatchBf16Fn = unsafe extern "C" fn(
    *const c_void, *const f32, *mut i32, *mut f32, i32, i32, i32, f32, i32, *mut c_void,
) -> i32;
pub type TopkRouterParallelBf16Fn = unsafe extern "C" fn(
    *const c_void, *const f32, *const c_void, *mut f32,
    *mut i32, *mut f32, i32, i32, i32, i32, i32, i32, f32, *mut c_void,
) -> i32;
pub type MoeAlignBlockSizeFn = unsafe extern "C" fn(
    *const i32, i32, i32, i32, i32,
    *mut i32, *mut i32, *mut i32, *mut i32, *mut i32, *mut c_void,
) -> i32;
pub type MoePermuteBf16Fn = unsafe extern "C" fn(
    *const c_void, *const i32, *const i32, *mut c_void, i32, i32, i32, *mut c_void,
) -> i32;
pub type MoePermuteQuantFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const f32, *const i32, *const i32,
    *mut c_void, *mut c_void, *mut f32, i32, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type MoeUnpermuteBf16Fn = unsafe extern "C" fn(
    *const c_void, *const i32, *const f32, *mut c_void, i32, i32, i32, *mut c_void,
) -> i32;
pub type MoeGroupedW13ActFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const f32,
    *const c_void, *const c_void, *const f32, *const c_void,
    *const i32, *const i32, *const i32, *mut c_void,
    *const MoeGroupedParamsGpu, *mut c_void,
) -> i32;
pub type MoeGroupedW2Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const f32,
    *const c_void, *const c_void, *const f32, *const c_void,
    *const i32, *const i32, *const i32, *mut c_void,
    *const MoeGroupedParamsGpu, *mut c_void,
) -> i32;
pub type MoeLowLatencyGemvFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const f32,
    *const c_void, *const c_void, *const f32,
    *const c_void, *const i32, *const f32,
    *mut c_void, *mut c_void, *const MoeGroupedParamsGpu, *mut c_void,
) -> i32;
pub type AffQ4InitBf16Fn = unsafe extern "C" fn(*const std::ffi::c_void, i32, i32, *mut std::ffi::c_void) -> i32;
pub type AffQ4GreedyArgmaxBf16Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *mut i32,
    i32, i32, i32, f32, *mut c_void,
) -> i32;
pub type AffQ4GreedyLogitsBf16Fn = unsafe extern "C" fn(
    *const std::ffi::c_void, *const std::ffi::c_void, *mut std::ffi::c_void,
    i32, i32, i32, i32, f32, *mut std::ffi::c_void,
) -> i32;
pub type ShortConv1dUpdateStatesOnlyFn = unsafe extern "C" fn(
    *mut std::ffi::c_void, *const std::ffi::c_void, i32, i32, i32, i32, *mut std::ffi::c_void,
) -> i32;
pub type ParallelLmHeadGemmFn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const f32, f32,
    *const c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void,
    i32, i32, i32, i32, i32, i32, i32, f32, *mut c_void,
) -> i32;
pub type DequantRowsToBf16Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const f32, f32, *mut c_void,
    i32, i32, i32, i32, i32, *mut c_void,
) -> i32;

// M5.5 optional C ABI Multimodal Vision, 2D M-RoPE & inputs_embeds Scatter (#239, #241, #244)
pub type VisionPatchEmbedBf16Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void,
    i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type VisionLayerNormBf16Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *mut c_void,
    i32, i32, f32, i32, *mut c_void,
) -> i32;
pub type VisionRope2dGptjBf16Fn = unsafe extern "C" fn(
    *mut c_void, *mut c_void,
    i32, i32, i32, i32, i32, i32, f32, *mut c_void,
) -> i32;
pub type VisionMhaBf16Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const i32, *mut c_void,
    i32, i32, i32, i32, f32, *mut c_void,
) -> i32;
pub type VisionMlpProjectorBf16Fn = unsafe extern "C" fn(
    *const c_void, *const c_void, *const c_void, *const c_void, *const c_void,
    *mut c_void, *mut c_void, *mut c_void,
    i32, i32, i32, i32, i32, i32, i32, i32, *mut c_void,
) -> i32;
pub type RopeMRope2dBf16Fn = unsafe extern "C" fn(
    *mut c_void, *mut c_void, *const i32, *const i32,
    i32, i32, i32, i32, i32, i32, *const RopeConfigGpu, *mut c_void,
) -> i32;
pub type ScatterInputsEmbedsBf16Fn = unsafe extern "C" fn(
    *mut c_void, *const c_void, *const i32, *const i32, i32, i32, *mut c_void,
) -> i32;

// M6.1 Distributed, Device Selection, Events & P2P/NVLS FFI types (#216, #219, #220)
pub const SPARK_PLUG_MAX_P2P_RANKS: usize = 8;

pub type CudaSetDeviceFn = unsafe extern "C" fn(i32) -> i32;
pub type CudaGetDeviceCountFn = unsafe extern "C" fn(*mut i32) -> i32;
pub type CudaGetDeviceFn = unsafe extern "C" fn(*mut i32) -> i32;
pub type CudaEventCreateFn = unsafe extern "C" fn(*mut *mut c_void, i32) -> i32;
pub type CudaEventRecordFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
pub type CudaEventSyncFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type CudaStreamWaitEventFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
pub type CudaEventDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type CudaDeviceCanAccessPeerFn = unsafe extern "C" fn(i32, i32, *mut i32) -> i32;
pub type CudaDeviceEnablePeerAccessFn = unsafe extern "C" fn(i32) -> i32;
pub type CudaIpcGetMemHandleFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
pub type CudaIpcOpenMemHandleFn = unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> i32;
pub type CudaIpcCloseMemHandleFn = unsafe extern "C" fn(*mut c_void) -> i32;
pub type P2pAllReduceBf16Fn =
    unsafe extern "C" fn(*const P2pAllReduceDescGpu, *mut c_void, usize, *mut c_void) -> i32;
pub type P2pAllReduceF32Fn =
    unsafe extern "C" fn(*const P2pAllReduceDescGpu, *mut f32, usize, *mut c_void) -> i32;
pub type NvlsAllReduceBf16Fn =
    unsafe extern "C" fn(*const c_void, *mut c_void, usize, *mut c_void) -> i32;

// M6.2 Dynamic Multi-LoRA, Punica/SGMV/BGMV, MoE-LoRA, Embed & DoRA FFI types (#224, #227, #228, #231)
pub const SPARK_PLUG_LORA_DTYPE_BF16: i32 = 0;
pub const SPARK_PLUG_LORA_DTYPE_FP16: i32 = 1;
pub const SPARK_PLUG_LORA_DTYPE_FP32: i32 = 2;

/// C ABI descriptor matching `struct SparkPlugPunicaBatchDesc` in `spark_plug_inkling_kernels.cu` (#224).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PunicaBatchDescGpu {
    pub num_tokens: i32,
    pub num_segs: i32,
    pub in_dim: i32,
    pub out_dim: i32,
    pub max_rank: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub lora_dtype: i32,
    pub add_to_output: i32,
    pub x_is_per_topk_slot: i32,
    pub vocab_size: i32,
    pub _pad: i32,
    pub lora_ranks: *const i32,
    pub lora_scales: *const f32,
    pub token_lora_slots: *const i32,
    pub seg_indptr: *const i32,
    pub seg_lora_slots: *const i32,
    pub topk_ids: *const i32,
    pub topk_weights: *const f32,
    pub dora_scale_ptrs: *const *const f32,
}

impl Default for PunicaBatchDescGpu {
    fn default() -> Self {
        Self {
            num_tokens: 0,
            num_segs: 0,
            in_dim: 0,
            out_dim: 0,
            max_rank: 0,
            num_experts: 0,
            top_k: 0,
            lora_dtype: SPARK_PLUG_LORA_DTYPE_BF16,
            add_to_output: 1,
            x_is_per_topk_slot: 0,
            vocab_size: 0,
            _pad: 0,
            lora_ranks: std::ptr::null(),
            lora_scales: std::ptr::null(),
            token_lora_slots: std::ptr::null(),
            seg_indptr: std::ptr::null(),
            seg_lora_slots: std::ptr::null(),
            topk_ids: std::ptr::null(),
            topk_weights: std::ptr::null(),
            dora_scale_ptrs: std::ptr::null(),
        }
    }
}

unsafe impl Send for PunicaBatchDescGpu {}
unsafe impl Sync for PunicaBatchDescGpu {}

pub type LoraEnsureScratchFn = unsafe extern "C" fn(i32, i32, i32, *mut c_void) -> i32;
pub type PunicaShrinkBf16Fn = unsafe extern "C" fn(
    *const c_void,
    *const *const c_void,
    *const PunicaBatchDescGpu,
    *mut f32,
    *mut c_void,
) -> i32;
pub type PunicaExpandBf16Fn = unsafe extern "C" fn(
    *const f32,
    *const *const c_void,
    *const PunicaBatchDescGpu,
    *mut c_void,
    *mut c_void,
) -> i32;
pub type LoraEmbedAddBf16Fn = unsafe extern "C" fn(
    *const i32,
    *const *const c_void,
    *const *const c_void,
    *const PunicaBatchDescGpu,
    *mut c_void,
    *mut c_void,
) -> i32;
pub type DoraScaleOutBf16Fn = unsafe extern "C" fn(
    *mut c_void,
    *const *const f32,
    *const i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
pub type MoeW13RawBf16Fn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const f32,
    *const c_void,
    *const i32,
    *mut c_void,
    *const MoeGroupedParamsGpu,
    *mut c_void,
) -> i32;
pub type MoeActBf16Fn = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    *const MoeGroupedParamsGpu,
    *mut c_void,
) -> i32;
pub type MoeW2AccumBf16Fn = unsafe extern "C" fn(
    *const c_void,
    *const c_void,
    *const f32,
    *const c_void,
    *const i32,
    *const f32,
    *mut c_void,
    *const MoeGroupedParamsGpu,
    *mut c_void,
) -> i32;
pub type MoeWeightedReduceBf16Fn = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *mut c_void,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
pub type ControllerPairNormBf16BatchFn = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *mut c_void,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;
pub type ControllerApplyGatesNormBf16BatchFn = unsafe extern "C" fn(
    *const f32,
    *const f32,
    *const c_void,
    *const c_void,
    *const c_void,
    *mut c_void,
    *mut c_void,
    i32,
    i32,
    f32,
    *mut c_void,
) -> i32;

/// C ABI descriptor matching `struct SparkPlugP2pAllReduceDesc` in `spark_plug_inkling_kernels.cu` (#216).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct P2pAllReduceDescGpu {
    pub peer_ptrs: [*mut c_void; SPARK_PLUG_MAX_P2P_RANKS],
    pub signal_ptrs: [*mut u32; SPARK_PLUG_MAX_P2P_RANKS],
    pub rank: i32,
    pub world_size: i32,
    pub seq_num: u32,
    pub _pad: u32,
}

impl Default for P2pAllReduceDescGpu {
    fn default() -> Self {
        Self {
            peer_ptrs: [std::ptr::null_mut(); SPARK_PLUG_MAX_P2P_RANKS],
            signal_ptrs: [std::ptr::null_mut(); SPARK_PLUG_MAX_P2P_RANKS],
            rank: 0,
            world_size: 1,
            seq_num: 0,
            _pad: 0,
        }
    }
}

unsafe impl Send for P2pAllReduceDescGpu {}
unsafe impl Sync for P2pAllReduceDescGpu {}

/// C ABI matching `CUmemLocation` in CUDA Driver API (`cuda.h`) (#222).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CuMemLocationGpu {
    pub location_type: i32,
    pub id: i32,
}

/// C ABI matching `CUmemAllocationProp` (`CUmemAllocationProp_v1`, 32 bytes LP64) in `cuda.h` (#222).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemAllocationPropGpu {
    pub alloc_type: i32,
    pub requested_handle_types: i32,
    pub location: CuMemLocationGpu,
    pub win32_handle_metadata: *mut c_void,
    pub compression_type: u8,
    pub gpu_direct_rdma_capable: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

impl Default for CuMemAllocationPropGpu {
    fn default() -> Self {
        Self {
            alloc_type: CU_MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_types: CU_MEM_HANDLE_TYPE_NONE,
            location: CuMemLocationGpu {
                location_type: CU_MEM_LOCATION_TYPE_DEVICE,
                id: 0,
            },
            win32_handle_metadata: std::ptr::null_mut(),
            compression_type: 0,
            gpu_direct_rdma_capable: 0,
            usage: 0,
            reserved: [0; 4],
        }
    }
}

unsafe impl Send for CuMemAllocationPropGpu {}
unsafe impl Sync for CuMemAllocationPropGpu {}

/// C ABI matching `CUmemAccessDesc` (`CUmemAccessDesc_v1`, 12 bytes LP64) in `cuda.h` (#222).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CuMemAccessDescGpu {
    pub location: CuMemLocationGpu,
    pub flags: i32,
}

pub const CU_MEM_ALLOCATION_TYPE_PINNED: i32 = 1;
pub const CU_MEM_HANDLE_TYPE_NONE: i32 = 0;
pub const CU_MEM_LOCATION_TYPE_DEVICE: i32 = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_NONE: i32 = 0;
pub const CU_MEM_ACCESS_FLAGS_PROT_READ: i32 = 1;
pub const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: i32 = 3;
pub const CU_MEM_ALLOC_GRANULARITY_MINIMUM: i32 = 0;
pub const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: i32 = 1;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: i32 = 102;
pub const CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED: i32 = 132;

/// Opaque 128-byte NCCL unique ID matching `ncclUniqueId` in `nccl.h` (#215).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NcclUniqueIdRaw {
    pub internal: [u8; 128],
}

impl Default for NcclUniqueIdRaw {
    fn default() -> Self {
        Self { internal: [0u8; 128] }
    }
}

pub type NcclCommHandle = *mut c_void;

pub const NCCL_INT8: i32 = 0;
pub const NCCL_UINT8: i32 = 1;
pub const NCCL_INT32: i32 = 2;
pub const NCCL_UINT32: i32 = 3;
pub const NCCL_INT64: i32 = 4;
pub const NCCL_UINT64: i32 = 5;
pub const NCCL_FLOAT16: i32 = 6;
pub const NCCL_FLOAT32: i32 = 7;
pub const NCCL_FLOAT64: i32 = 8;
pub const NCCL_BFLOAT16: i32 = 9;

pub const NCCL_SUM: i32 = 0;
pub const NCCL_PROD: i32 = 1;
pub const NCCL_MAX: i32 = 2;
pub const NCCL_MIN: i32 = 3;
pub const NCCL_AVG: i32 = 4;

/// CUDA compute capability and SM architecture metadata (#155).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct GpuArchInfo {
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_arch: u32,
    pub num_sms: i32,
    pub shared_mem_per_block: usize,
}

impl GpuArchInfo {
    pub fn from_sm(
        sm_major: i32,
        sm_minor: i32,
        num_sms: i32,
        shared_mem_per_block: usize,
    ) -> Self {
        let sm_arch = (sm_major.max(0) as u32) * 10 + (sm_minor.max(0) as u32);
        Self {
            sm_major,
            sm_minor,
            sm_arch,
            num_sms,
            shared_mem_per_block,
        }
    }

    pub fn sm_arch_name(&self) -> String {
        format!("sm_{}", self.sm_arch)
    }

    pub fn is_blackwell(&self) -> bool {
        self.sm_arch >= 100
    }

    pub fn is_blackwell_datacenter(&self) -> bool {
        self.sm_arch >= 100 && self.sm_arch < 120
    }

    pub fn is_hopper(&self) -> bool {
        self.sm_arch >= 90 && self.sm_arch < 100
    }

    pub fn is_ada_or_ampere(&self) -> bool {
        self.sm_arch >= 80 && self.sm_arch < 90
    }
}

#[cfg(feature = "native")]
pub struct KernelLibrary {
    _lib: libloading::Library,
    pub rmsnorm_bf16: RmsNormFn,
    pub bf16_gemv: Bf16GemvFn,
    pub embedding_lookup_bf16: EmbeddingLookupFn,
    pub add_bf16: AddBf16Fn,
    pub mul_sigmoid_gate_bf16: MulSigmoidGateFn,
    pub bf16_to_f32: Bf16ToF32Fn,
    pub argmax_bf16: ArgmaxBf16Fn,
    pub cuda_malloc: CudaMallocFn,
    pub cuda_free: CudaFreeFn,
    pub cuda_h2d: CudaH2dFn,
    pub cuda_d2h: CudaD2hFn,
    pub cuda_d2d: CudaD2dFn,
    pub cuda_memset_zero: CudaMemsetZeroFn,
    pub cuda_sync: CudaSyncFn,
    pub paged_gqa_init_scratch: PagedGqaInitScratchFn,
    pub cuda_stream_create: CudaStreamCreateFn,
    pub cuda_stream_destroy: CudaStreamDestroyFn,
    pub cuda_stream_sync: CudaStreamSyncFn,
    pub cuda_graph_begin_capture: CudaGraphBeginFn,
    pub cuda_graph_end_capture: CudaGraphEndFn,
    pub cuda_graph_launch: CudaGraphLaunchFn,
    pub cuda_graph_destroy: CudaGraphDestroyFn,
    pub bf16_gemm_batch: Bf16GemmBatchFn,
    pub embedding_lookup_bf16_batch: EmbeddingLookupBatchFn,
    pub attn_res_mix_norm_bf16_batch: AttnResMixNormBatchFn,
    pub attn_res_mix_raw_f32_batch: AttnResMixRawF32BatchFn,
    pub controller_blend_norm_bf16_batch: ControllerBlendNormBatchFn,
    pub qkv_clip_norm_batch_bf16: QkvClipNormBatchFn,
    pub rel_bias_batch_bf16: RelBiasBatchFn,
    pub write_kv_batch_bf16: WriteKvBatchFn,
    pub topk_router_bias_batch_bf16: TopkRouterBiasBatchFn,
    pub nvfp4_topk_moe_w13_swiglu_batch_bf16: Nvfp4TopkMoeW13BatchFn,
    pub nvfp4_topk_moe_w2_accum_batch_bf16: Nvfp4TopkMoeW2BatchFn,
    pub fp8_topk_moe_w13_swiglu_batch_bf16: Fp8TopkMoeW13BatchFn,
    pub fp8_topk_moe_w2_accum_batch_bf16: Fp8TopkMoeW2BatchFn,
    pub cublas_init: CublasInitFn,
    pub dspark_mix_norm_bf16: DsparkMixNormFn,
    pub dspark_head_norm_rope_bf16: DsparkHeadNormRopeFn,
    pub dspark_block_attn_bf16: DsparkBlockAttnFn,
    pub swiglu_bf16: SwigluBf16Fn,
    pub dspark_markov_gate_bf16: DsparkMarkovGateFn,
    pub bf16_gemm_nn: Bf16GemmNnFn,
    pub dspark_fold_logits_argmax_bf16: DsparkFoldLogitsArgmaxFn,
    pub short_conv1d_multi_bf16: ShortConv1dMultiFn,
    pub short_conv1d_residual_add_multi_bf16: ShortConv1dResidualAddMultiFn,
    pub cuda_mem_get_info: Option<CudaMemGetInfoFn>,
    pub cuda_host_alloc: Option<CudaHostAllocFn>,
    pub cuda_host_free: Option<CudaHostFreeFn>,
    pub cuda_h2d_async: Option<CudaH2dAsyncFn>,
    pub cuda_d2h_async: Option<CudaD2hAsyncFn>,
    pub paged_gqa_ensure_scratch: Option<PagedGqaEnsureScratchFn>,
    pub router_ensure_scratch: Option<RouterEnsureScratchFn>,
    pub update_block_table_delta: Option<UpdateBlockTableDeltaFn>,
    pub copy_kv_block_layers: Option<CopyKvBlockLayersFn>,
    pub short_conv1d_multi_k_bf16: Option<ShortConv1dMultiKFn>,
    pub short_conv1d_multi_k_kv_pair_bf16: Option<ShortConv1dMultiKKvPairFn>,
    pub short_conv1d_residual_add_multi_k_bf16: Option<ShortConv1dResidualAddMultiKFn>,
    pub write_kv_multi_slotted_bf16: Option<WriteKvMultiSlottedBf16Fn>,
    pub paged_gqa_rel_multi_slotted_bf16: Option<PagedGqaRelMultiSlottedBf16Fn>,
    pub short_conv1d_varlen_bf16: Option<ShortConv1dVarlenFn>,
    pub short_conv1d_residual_add_varlen_bf16: Option<ShortConv1dResidualAddVarlenFn>,
    pub write_kv_varlen_bf16: Option<WriteKvVarlenBf16Fn>,
    pub paged_gqa_rel_varlen_bf16: Option<PagedGqaRelVarlenBf16Fn>,
    pub write_kv_multi_fp8: Option<WriteKvMultiFp8Fn>,
    pub paged_gqa_rel_multi_fp8: Option<PagedGqaRelMultiFp8Fn>,
    pub write_kv_varlen_fp8: Option<WriteKvVarlenFp8Fn>,
    pub paged_gqa_rel_varlen_fp8: Option<PagedGqaRelVarlenFp8Fn>,
    pub write_kv_multi_int8: Option<WriteKvMultiInt8Fn>,
    pub paged_gqa_rel_multi_int8: Option<PagedGqaRelMultiInt8Fn>,
    pub write_kv_varlen_int8: Option<WriteKvVarlenInt8Fn>,
    pub paged_gqa_rel_varlen_int8: Option<PagedGqaRelVarlenInt8Fn>,
    pub update_kv_amax_bf16: Option<UpdateKvAmaxBf16Fn>,
    pub capture_conv_boundaries_bf16: Option<CaptureConvBoundariesBf16Fn>,
    pub capture_conv_boundaries_f32in_bf16: Option<CaptureConvBoundariesBf16Fn>,
    pub apply_penalties_batch_bf16: Option<ApplyPenaltiesBatchBf16Fn>,
    pub apply_logit_bias_batch_bf16: Option<ApplyLogitBiasBatchBf16Fn>,
    pub apply_bitmask_clamp_batch_bf16: Option<ApplyBitmaskClampBatchBf16Fn>,
    pub apply_banned_tokens_batch_bf16: Option<ApplyBannedTokensBatchBf16Fn>,
    pub sample_batch_bf16: Option<SampleBatchBf16Fn>,
    pub log_softmax_topk_bf16: Option<LogSoftmaxTopkBf16Fn>,
    pub dspark_fold_logits_argmax_batch_bf16: Option<DsparkFoldLogitsArgmaxBatchFn>,
    pub dspark_fold_logits_batch_bf16: Option<DsparkFoldLogitsBatchFn>,
    pub dspark_capture_varlen_aux_bf16: Option<DsparkCaptureVarlenAuxFn>,
    pub dspark_mix_norm_slotted_bf16: Option<DsparkMixNormSlottedFn>,
    pub dspark_build_block_embed_bf16: Option<DsparkBuildBlockEmbedFn>,
    pub dspark_head_norm_rope_block_dev_bf16: Option<DsparkHeadNormRopeBlockDevFn>,
    pub dspark_head_norm_rope_varlen_bf16: Option<DsparkHeadNormRopeVarlenFn>,
    pub dspark_block_attn_batch_bf16: Option<DsparkBlockAttnBatchFn>,
    pub dspark_pack_draft_h_bf16: Option<DsparkPackDraftHFn>,
    pub dspark_prep_rnn_in_batch_bf16: Option<DsparkPrepRnnInBatchFn>,
    pub dspark_markov_gate_batch_bf16: Option<DsparkMarkovGateBatchFn>,
    pub loopcd_contrast_batch_bf16: Option<LoopcdContrastBatchBf16Fn>,
    pub sample_warp_batch_bf16: Option<SampleWarpBatchBf16Fn>,
    pub spec_reject_verify_batch_bf16: Option<SpecRejectVerifyBatchBf16Fn>,
    pub pack_verify_tokens_batch: Option<PackVerifyTokensBatchFn>,
    pub snapshot_slots_conv_bf16: Option<SnapshotSlotsConvBf16Fn>,
    pub restore_slots_conv_bf16: Option<RestoreSlotsConvBf16Fn>,
    pub cuda_device_info: Option<CudaDeviceInfoFn>,
    pub swizzle_scales_nvfp4: Option<SwizzleScalesFn>,
    pub swizzle_scales_mxfp8: Option<SwizzleScalesFn>,
    // M5.2 optional C ABI symbols (#105-#109, #140-#149)
    pub paged_gqa_ensure_varlen_scratch: Option<PagedGqaEnsureVarlenScratchFn>,
    pub paged_gqa_rel_prefill_tc_bf16: Option<PagedGqaRelPrefillTcFn>,
    pub fa4_rel_varlen: Option<PagedGqaRelPrefillTcFn>,
    pub flashinfer_paged_prefill_bf16: Option<FlashInferPagedPrefillFn>,
    pub flashinfer_paged_decode_bf16: Option<FlashInferPagedDecodeFn>,
    pub flashinfer_paged_decode_slotted_bf16: Option<FlashInferPagedDecodeSlottedFn>,
    pub flashinfer_cascade_merge_states_bf16: Option<FlashInferCascadeMergeStatesFn>,
    pub norm_quant_fp8: Option<NormQuantFp8Fn>,
    pub norm_quant_nvfp4: Option<NormQuantNvfp4Fn>,
    pub act_quant_fp8: Option<ActQuantFp8Fn>,
    pub act_quant_nvfp4: Option<ActQuantNvfp4Fn>,
    pub fused_add_rms_norm_bf16: Option<FusedAddRmsNormBf16Fn>,
    pub rope_multi_bf16: Option<RopeMultiBf16Fn>,
    pub qk_norm_rope_multi_bf16: Option<QkNormRopeMultiBf16Fn>,
    pub bf16_gemm_q_r_gate_sink_kv_batch: Option<Bf16GemmQRGateSinkKvBatchFn>,
    pub bf16_gemm_qkv_batch: Option<Bf16GemmQkvBatchFn>,
    pub bf16_gemm_gated_o_batch: Option<Bf16GemmGatedOBatchFn>,
    pub qkv_clip_norm_fused_batch_bf16: Option<QkvClipNormFusedBatchBf16Fn>,
    pub qkv_clip_norm_rel_write_kv_fp8_multi_bf16: Option<QkvClipNormRelWriteKvFp8MultiBf16Fn>,
    pub attn_res_mix_raw_f32_qkv_batch: Option<AttnResMixRawF32QkvBatchFn>,
    pub attn_res_mix_norm_bf16_qkv_batch: Option<AttnResMixNormBf16QkvBatchFn>,
    pub short_conv1d_tiled_varlen_bf16: Option<ShortConv1dTiledVarlenBf16Fn>,
    pub short_conv1d_residual_add_tiled_varlen_bf16: Option<ShortConv1dResidualAddTiledVarlenBf16Fn>,
    pub short_conv1d_residual_add_tiled_varlen_f32in_bf16: Option<ShortConv1dResidualAddTiledVarlenBf16Fn>,
    // M5.3 optional C ABI symbols (#117-#121, #130, #132-#135, #138, #153)
    pub topk_router_bf16: Option<TopkRouterBf16Fn>,
    pub nvfp4_expert_gemv_bf16: Option<Nvfp4ExpertGemvBf16Fn>,
    pub has_cublaslt: Option<HasCublasLtFn>,
    pub cublaslt_ensure_workspace: Option<CublasLtEnsureWorkspaceFn>,
    pub bf16_gemm_epilogue: Option<Bf16GemmEpilogueFn>,
    pub scaled_fp8_quant: Option<ScaledFp8QuantFn>,
    pub scaled_fp4_quant: Option<ScaledFp4QuantFn>,
    pub scaled_mxfp8_quant: Option<ScaledMxfp8QuantFn>,
    pub nvfp4_gemm_bf16: Option<Nvfp4GemmBf16Fn>,
    pub mxfp8_gemm_bf16: Option<Mxfp8GemmBf16Fn>,
    pub fp8_blockwise_gemm_bf16: Option<Fp8BlockwiseGemmBf16Fn>,
    pub fp8_blockwise_quant_128x128: Option<Fp8BlockwiseQuant128Fn>,
    pub fp8_blockwise_dequant_128x128: Option<Fp8BlockwiseDequant128Fn>,
    pub fp8_scaled_mm_bf16: Option<Fp8ScaledMmBf16Fn>,
    pub topk_softmax_batch_bf16: Option<TopkSoftmaxBatchBf16Fn>,
    pub topk_sigmoid_batch_bf16: Option<TopkSigmoidBatchBf16Fn>,
    pub topk_router_parallel_bf16: Option<TopkRouterParallelBf16Fn>,
    pub moe_align_block_size: Option<MoeAlignBlockSizeFn>,
    pub moe_permute_bf16: Option<MoePermuteBf16Fn>,
    pub moe_permute_quant: Option<MoePermuteQuantFn>,
    pub moe_unpermute_bf16: Option<MoeUnpermuteBf16Fn>,
    pub moe_grouped_w13_act: Option<MoeGroupedW13ActFn>,
    pub moe_grouped_w2: Option<MoeGroupedW2Fn>,
    pub moe_low_latency_gemv: Option<MoeLowLatencyGemvFn>,
    pub parallel_lm_head_gemm: Option<ParallelLmHeadGemmFn>,
    pub affq4_init_bf16: Option<AffQ4InitBf16Fn>,
    pub affq4_greedy_logits_bf16: Option<AffQ4GreedyLogitsBf16Fn>,
    pub affq4_greedy_argmax_bf16: Option<AffQ4GreedyArgmaxBf16Fn>,
    pub short_conv1d_update_states_only_bf16: Option<ShortConv1dUpdateStatesOnlyFn>,
    pub dequant_rows_to_bf16: Option<DequantRowsToBf16Fn>,
    // M5.5 optional C ABI symbols (#239, #241, #244)
    pub vision_patch_embed_bf16: Option<VisionPatchEmbedBf16Fn>,
    pub vision_layernorm_bf16: Option<VisionLayerNormBf16Fn>,
    pub vision_rope_2d_gptj_bf16: Option<VisionRope2dGptjBf16Fn>,
    pub vision_mha_bf16: Option<VisionMhaBf16Fn>,
    pub vision_mlp_projector_bf16: Option<VisionMlpProjectorBf16Fn>,
    pub rope_mrope_2d_bf16: Option<RopeMRope2dBf16Fn>,
    pub scatter_inputs_embeds_bf16: Option<ScatterInputsEmbedsBf16Fn>,
    // M6.1 optional C ABI symbols (#216, #219, #220)
    pub cuda_set_device: Option<CudaSetDeviceFn>,
    pub cuda_get_device_count: Option<CudaGetDeviceCountFn>,
    pub cuda_get_device: Option<CudaGetDeviceFn>,
    pub cuda_event_create: Option<CudaEventCreateFn>,
    pub cuda_event_record: Option<CudaEventRecordFn>,
    pub cuda_event_sync: Option<CudaEventSyncFn>,
    pub cuda_stream_wait_event: Option<CudaStreamWaitEventFn>,
    pub cuda_event_destroy: Option<CudaEventDestroyFn>,
    pub cuda_device_can_access_peer: Option<CudaDeviceCanAccessPeerFn>,
    pub cuda_device_enable_peer_access: Option<CudaDeviceEnablePeerAccessFn>,
    pub cuda_ipc_get_mem_handle: Option<CudaIpcGetMemHandleFn>,
    pub cuda_ipc_open_mem_handle: Option<CudaIpcOpenMemHandleFn>,
    pub cuda_ipc_close_mem_handle: Option<CudaIpcCloseMemHandleFn>,
    pub p2p_allreduce_1stage_bf16: Option<P2pAllReduceBf16Fn>,
    pub p2p_allreduce_2stage_bf16: Option<P2pAllReduceBf16Fn>,
    pub p2p_allreduce_f32: Option<P2pAllReduceF32Fn>,
    pub nvls_allreduce_bf16: Option<NvlsAllReduceBf16Fn>,
    // M6.2 optional C ABI symbols (#224, #227, #228, #231)
    pub lora_ensure_scratch: Option<LoraEnsureScratchFn>,
    pub punica_bgmv_shrink_bf16: Option<PunicaShrinkBf16Fn>,
    pub punica_bgmv_expand_bf16: Option<PunicaExpandBf16Fn>,
    pub punica_sgmv_shrink_bf16: Option<PunicaShrinkBf16Fn>,
    pub punica_sgmv_expand_bf16: Option<PunicaExpandBf16Fn>,
    pub moe_lora_shrink_bf16: Option<PunicaShrinkBf16Fn>,
    pub moe_lora_expand_bf16: Option<PunicaExpandBf16Fn>,
    pub lora_embed_add_bf16: Option<LoraEmbedAddBf16Fn>,
    pub dora_scale_out_bf16: Option<DoraScaleOutBf16Fn>,
    // M6.3 optional unfused MoE & Controller C ABI symbols (#227, #228)
    pub moe_w13_raw_bf16: Option<MoeW13RawBf16Fn>,
    pub moe_act_bf16: Option<MoeActBf16Fn>,
    pub moe_w2_accum_bf16: Option<MoeW2AccumBf16Fn>,
    pub moe_weighted_reduce_bf16: Option<MoeWeightedReduceBf16Fn>,
    pub controller_pair_norm_bf16_batch: Option<ControllerPairNormBf16BatchFn>,
    pub controller_apply_gates_norm_bf16_batch: Option<ControllerApplyGatesNormBf16BatchFn>,
    pub nvtx: DynamicNvtx,
}

#[cfg(feature = "native")]
impl KernelLibrary {
    pub unsafe fn load(path: &Path) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let lib = libloading::Library::new(path)?;
        let nvtx = DynamicNvtx::load_with_fallback(&lib);
        Ok(Self {
            rmsnorm_bf16: *lib.get(b"spark_plug_rmsnorm_bf16\0")?,
            bf16_gemv: *lib.get(b"spark_plug_bf16_gemv\0")?,
            embedding_lookup_bf16: *lib.get(b"spark_plug_embedding_lookup_bf16\0")?,
            add_bf16: *lib.get(b"spark_plug_add_bf16\0")?,
            mul_sigmoid_gate_bf16: *lib.get(b"spark_plug_mul_sigmoid_gate_bf16\0")?,
            bf16_to_f32: *lib.get(b"spark_plug_bf16_to_f32\0")?,
            argmax_bf16: *lib.get(b"spark_plug_argmax_bf16\0")?,
            cuda_malloc: *lib.get(b"spark_plug_cuda_malloc\0")?,
            cuda_free: *lib.get(b"spark_plug_cuda_free\0")?,
            cuda_h2d: *lib.get(b"spark_plug_cuda_h2d\0")?,
            cuda_d2h: *lib.get(b"spark_plug_cuda_d2h\0")?,
            cuda_d2d: *lib.get(b"spark_plug_cuda_d2d\0")?,
            cuda_memset_zero: *lib.get(b"spark_plug_cuda_memset_zero\0")?,
            cuda_sync: *lib.get(b"spark_plug_cuda_sync\0")?,
            paged_gqa_init_scratch: *lib.get(b"spark_plug_paged_gqa_init_scratch\0")?,
            cuda_stream_create: *lib.get(b"spark_plug_cuda_stream_create\0")?,
            cuda_stream_destroy: *lib.get(b"spark_plug_cuda_stream_destroy\0")?,
            cuda_stream_sync: *lib.get(b"spark_plug_cuda_stream_sync\0")?,
            cuda_graph_begin_capture: *lib.get(b"spark_plug_cuda_graph_begin_capture\0")?,
            cuda_graph_end_capture: *lib.get(b"spark_plug_cuda_graph_end_capture\0")?,
            cuda_graph_launch: *lib.get(b"spark_plug_cuda_graph_launch\0")?,
            cuda_graph_destroy: *lib.get(b"spark_plug_cuda_graph_destroy\0")?,
            bf16_gemm_batch: *lib.get(b"spark_plug_bf16_gemm_batch\0")?,
            embedding_lookup_bf16_batch: *lib.get(b"spark_plug_embedding_lookup_bf16_batch\0")?,
            attn_res_mix_norm_bf16_batch: *lib.get(b"spark_plug_attn_res_mix_norm_bf16_batch\0")?,
            attn_res_mix_raw_f32_batch: *lib.get(b"spark_plug_attn_res_mix_raw_f32_batch\0")?,
            controller_blend_norm_bf16_batch: *lib.get(b"spark_plug_controller_blend_norm_bf16_batch\0")?,
            qkv_clip_norm_batch_bf16: *lib.get(b"spark_plug_qkv_clip_norm_batch_bf16\0")?,
            rel_bias_batch_bf16: *lib.get(b"spark_plug_rel_bias_batch_bf16\0")?,
            write_kv_batch_bf16: *lib.get(b"spark_plug_write_kv_batch_bf16\0")?,
            topk_router_bias_batch_bf16: *lib.get(b"spark_plug_topk_router_bias_batch_bf16\0")?,
            nvfp4_topk_moe_w13_swiglu_batch_bf16: *lib.get(b"spark_plug_nvfp4_topk_moe_w13_swiglu_batch_bf16\0")?,
            nvfp4_topk_moe_w2_accum_batch_bf16: *lib.get(b"spark_plug_nvfp4_topk_moe_w2_accum_batch_bf16\0")?,
            fp8_topk_moe_w13_swiglu_batch_bf16: *lib.get(b"spark_plug_fp8_topk_moe_w13_swiglu_batch_bf16\0")?,
            fp8_topk_moe_w2_accum_batch_bf16: *lib.get(b"spark_plug_fp8_topk_moe_w2_accum_batch_bf16\0")?,
            cublas_init: *lib.get(b"spark_plug_cublas_init\0")?,
            dspark_mix_norm_bf16: *lib.get(b"spark_plug_dspark_mix_norm_bf16\0")?,
            dspark_head_norm_rope_bf16: *lib.get(b"spark_plug_dspark_head_norm_rope_bf16\0")?,
            dspark_block_attn_bf16: *lib.get(b"spark_plug_dspark_block_attn_bf16\0")?,
            swiglu_bf16: *lib.get(b"spark_plug_swiglu_bf16\0")?,
            dspark_markov_gate_bf16: *lib.get(b"spark_plug_dspark_markov_gate_bf16\0")?,
            bf16_gemm_nn: *lib.get(b"spark_plug_bf16_gemm_nn\0")?,
            dspark_fold_logits_argmax_bf16: *lib.get(b"spark_plug_dspark_fold_logits_argmax_bf16\0")?,
            short_conv1d_multi_bf16: *lib.get(b"spark_plug_short_conv1d_multi_bf16\0")?,
            short_conv1d_residual_add_multi_bf16: *lib.get(b"spark_plug_short_conv1d_residual_add_multi_bf16\0")?,
            cuda_mem_get_info: lib.get(b"spark_plug_cuda_mem_get_info\0").ok().map(|s| *s),
            cuda_host_alloc: lib.get(b"spark_plug_cuda_host_alloc\0").ok().map(|s| *s),
            cuda_host_free: lib.get(b"spark_plug_cuda_host_free\0").ok().map(|s| *s),
            cuda_h2d_async: lib.get(b"spark_plug_cuda_h2d_async\0").ok().map(|s| *s),
            cuda_d2h_async: lib.get(b"spark_plug_cuda_d2h_async\0").ok().map(|s| *s),
            paged_gqa_ensure_scratch: lib.get(b"spark_plug_paged_gqa_ensure_scratch\0").ok().map(|s| *s),
            router_ensure_scratch: lib.get(b"spark_plug_router_ensure_scratch\0").ok().map(|s| *s),
            update_block_table_delta: lib.get(b"spark_plug_update_block_table_delta\0").ok().map(|s| *s),
            copy_kv_block_layers: lib.get(b"spark_plug_copy_kv_block_layers\0").ok().map(|s| *s),
            short_conv1d_multi_k_bf16: lib.get(b"spark_plug_short_conv1d_multi_k_bf16\0").ok().map(|s| *s),
            short_conv1d_multi_k_kv_pair_bf16: lib.get(b"spark_plug_short_conv1d_multi_k_kv_pair_bf16\0").ok().map(|s| *s),
            short_conv1d_residual_add_multi_k_bf16: lib.get(b"spark_plug_short_conv1d_residual_add_multi_k_bf16\0").ok().map(|s| *s),
            write_kv_multi_slotted_bf16: lib.get(b"spark_plug_write_kv_multi_slotted_bf16\0").ok().map(|s| *s),
            paged_gqa_rel_multi_slotted_bf16: lib.get(b"spark_plug_paged_gqa_rel_multi_slotted_bf16\0").ok().map(|s| *s),
            short_conv1d_varlen_bf16: lib.get(b"spark_plug_short_conv1d_varlen_bf16\0").ok().map(|s| *s),
            short_conv1d_residual_add_varlen_bf16: lib.get(b"spark_plug_short_conv1d_residual_add_varlen_bf16\0").ok().map(|s| *s),
            write_kv_varlen_bf16: lib.get(b"spark_plug_write_kv_varlen_bf16\0").ok().map(|s| *s),
            paged_gqa_rel_varlen_bf16: lib.get(b"spark_plug_paged_gqa_rel_varlen_bf16\0").ok().map(|s| *s),
            write_kv_multi_fp8: lib.get(b"spark_plug_write_kv_multi_fp8\0").ok().map(|s| *s),
            paged_gqa_rel_multi_fp8: lib.get(b"spark_plug_paged_gqa_rel_multi_fp8\0").ok().map(|s| *s),
            write_kv_varlen_fp8: lib.get(b"spark_plug_write_kv_varlen_fp8\0").ok().map(|s| *s),
            paged_gqa_rel_varlen_fp8: lib.get(b"spark_plug_paged_gqa_rel_varlen_fp8\0").ok().map(|s| *s),
            write_kv_multi_int8: lib.get(b"spark_plug_write_kv_multi_int8\0").ok().map(|s| *s),
            paged_gqa_rel_multi_int8: lib.get(b"spark_plug_paged_gqa_rel_multi_int8\0").ok().map(|s| *s),
            write_kv_varlen_int8: lib.get(b"spark_plug_write_kv_varlen_int8\0").ok().map(|s| *s),
            paged_gqa_rel_varlen_int8: lib.get(b"spark_plug_paged_gqa_rel_varlen_int8\0").ok().map(|s| *s),
            update_kv_amax_bf16: lib.get(b"spark_plug_update_kv_amax_bf16\0").ok().map(|s| *s),
            capture_conv_boundaries_bf16: lib.get(b"spark_plug_capture_conv_boundaries_bf16\0").ok().map(|s| *s),
            capture_conv_boundaries_f32in_bf16: lib.get(b"spark_plug_capture_conv_boundaries_f32in_bf16\0").ok().map(|s| *s),
            apply_penalties_batch_bf16: lib.get(b"spark_plug_apply_penalties_batch_bf16\0").ok().map(|s| *s),
            apply_logit_bias_batch_bf16: lib.get(b"spark_plug_apply_logit_bias_batch_bf16\0").ok().map(|s| *s),
            apply_bitmask_clamp_batch_bf16: lib.get(b"spark_plug_apply_bitmask_clamp_batch_bf16\0").ok().map(|s| *s),
            apply_banned_tokens_batch_bf16: lib.get(b"spark_plug_apply_banned_tokens_batch_bf16\0").ok().map(|s| *s),
            sample_batch_bf16: lib.get(b"spark_plug_sample_batch_bf16\0").ok().map(|s| *s),
            log_softmax_topk_bf16: lib.get(b"spark_plug_log_softmax_topk_bf16\0").ok().map(|s| *s),
            dspark_fold_logits_argmax_batch_bf16: lib.get(b"spark_plug_dspark_fold_logits_argmax_batch_bf16\0").ok().map(|s| *s),
            dspark_fold_logits_batch_bf16: lib.get(b"spark_plug_dspark_fold_logits_batch_bf16\0").ok().map(|s| *s),
            dspark_capture_varlen_aux_bf16: lib.get(b"spark_plug_dspark_capture_varlen_aux_bf16\0").ok().map(|s| *s),
            dspark_mix_norm_slotted_bf16: lib.get(b"spark_plug_dspark_mix_norm_slotted_bf16\0").ok().map(|s| *s),
            dspark_build_block_embed_bf16: lib.get(b"spark_plug_dspark_build_block_embed_bf16\0").ok().map(|s| *s),
            dspark_head_norm_rope_block_dev_bf16: lib.get(b"spark_plug_dspark_head_norm_rope_block_dev_bf16\0").ok().map(|s| *s),
            dspark_head_norm_rope_varlen_bf16: lib.get(b"spark_plug_dspark_head_norm_rope_varlen_bf16\0").ok().map(|s| *s),
            dspark_block_attn_batch_bf16: lib.get(b"spark_plug_dspark_block_attn_batch_bf16\0").ok().map(|s| *s),
            dspark_pack_draft_h_bf16: lib.get(b"spark_plug_dspark_pack_draft_h_bf16\0").ok().map(|s| *s),
            dspark_prep_rnn_in_batch_bf16: lib.get(b"spark_plug_dspark_prep_rnn_in_batch_bf16\0").ok().map(|s| *s),
            dspark_markov_gate_batch_bf16: lib.get(b"spark_plug_dspark_markov_gate_batch_bf16\0").ok().map(|s| *s),
            loopcd_contrast_batch_bf16: lib.get(b"spark_plug_loopcd_contrast_batch_bf16\0").ok().map(|s| *s),
            sample_warp_batch_bf16: lib.get(b"spark_plug_sample_warp_batch_bf16\0").ok().map(|s| *s),
            spec_reject_verify_batch_bf16: lib.get(b"spark_plug_spec_reject_verify_batch_bf16\0").ok().map(|s| *s),
            pack_verify_tokens_batch: lib.get(b"spark_plug_pack_verify_tokens_batch\0").ok().map(|s| *s),
            snapshot_slots_conv_bf16: lib.get(b"spark_plug_snapshot_slots_conv_bf16\0").ok().map(|s| *s),
            restore_slots_conv_bf16: lib.get(b"spark_plug_restore_slots_conv_bf16\0").ok().map(|s| *s),
            cuda_device_info: lib.get(b"spark_plug_cuda_device_info\0").ok().map(|s| *s),
            swizzle_scales_nvfp4: lib.get(b"spark_plug_swizzle_scales_nvfp4\0").ok().map(|s| *s),
            swizzle_scales_mxfp8: lib.get(b"spark_plug_swizzle_scales_mxfp8\0").ok().map(|s| *s),
            paged_gqa_ensure_varlen_scratch: lib.get(b"spark_plug_paged_gqa_ensure_varlen_scratch\0").ok().map(|s| *s),
            paged_gqa_rel_prefill_tc_bf16: lib.get(b"spark_plug_paged_gqa_rel_prefill_tc_bf16\0").ok().map(|s| *s),
            fa4_rel_varlen: lib.get(b"spark_plug_fa4_rel_varlen\0").ok().map(|s| *s),
            flashinfer_paged_prefill_bf16: lib.get(b"spark_plug_flashinfer_paged_prefill_bf16\0").ok().map(|s| *s),
            flashinfer_paged_decode_bf16: lib.get(b"spark_plug_flashinfer_paged_decode_bf16\0").ok().map(|s| *s),
            flashinfer_paged_decode_slotted_bf16: lib.get(b"spark_plug_flashinfer_paged_decode_slotted_bf16\0").ok().map(|s| *s),
            flashinfer_cascade_merge_states_bf16: lib.get(b"spark_plug_flashinfer_cascade_merge_states_bf16\0").ok().map(|s| *s),
            norm_quant_fp8: lib.get(b"spark_plug_norm_quant_fp8\0").ok().map(|s| *s),
            norm_quant_nvfp4: lib.get(b"spark_plug_norm_quant_nvfp4\0").ok().map(|s| *s),
            act_quant_fp8: lib.get(b"spark_plug_act_quant_fp8\0").ok().map(|s| *s),
            act_quant_nvfp4: lib.get(b"spark_plug_act_quant_nvfp4\0").ok().map(|s| *s),
            fused_add_rms_norm_bf16: lib.get(b"spark_plug_fused_add_rms_norm_bf16\0").ok().map(|s| *s),
            rope_multi_bf16: lib.get(b"spark_plug_rope_multi_bf16\0").ok().map(|s| *s),
            qk_norm_rope_multi_bf16: lib.get(b"spark_plug_qk_norm_rope_multi_bf16\0").ok().map(|s| *s),
            bf16_gemm_q_r_gate_sink_kv_batch: lib.get(b"spark_plug_bf16_gemm_q_r_gate_sink_kv_batch\0").ok().map(|s| *s),
            bf16_gemm_qkv_batch: lib.get(b"spark_plug_bf16_gemm_qkv_batch\0").ok().map(|s| *s),
            bf16_gemm_gated_o_batch: lib.get(b"spark_plug_bf16_gemm_gated_o_batch\0").ok().map(|s| *s),
            qkv_clip_norm_fused_batch_bf16: lib.get(b"spark_plug_qkv_clip_norm_fused_batch_bf16\0").ok().map(|s| *s),
            qkv_clip_norm_rel_write_kv_fp8_multi_bf16: lib.get(b"spark_plug_qkv_clip_norm_rel_write_kv_fp8_multi_bf16\0").ok().map(|s| *s),
            attn_res_mix_raw_f32_qkv_batch: lib.get(b"spark_plug_attn_res_mix_raw_f32_qkv_batch\0").ok().map(|s| *s),
            attn_res_mix_norm_bf16_qkv_batch: lib.get(b"spark_plug_attn_res_mix_norm_bf16_qkv_batch\0").ok().map(|s| *s),
            short_conv1d_tiled_varlen_bf16: lib.get(b"spark_plug_short_conv1d_tiled_varlen_bf16\0").ok().map(|s| *s),
            short_conv1d_residual_add_tiled_varlen_bf16: lib.get(b"spark_plug_short_conv1d_residual_add_tiled_varlen_bf16\0").ok().map(|s| *s),
            short_conv1d_residual_add_tiled_varlen_f32in_bf16: lib.get(b"spark_plug_short_conv1d_residual_add_tiled_varlen_f32in_bf16\0").ok().map(|s| *s),
            topk_router_bf16: lib.get(b"spark_plug_topk_router_bf16\0").ok().map(|s| *s),
            nvfp4_expert_gemv_bf16: lib.get(b"spark_plug_nvfp4_expert_gemv_bf16\0").ok().map(|s| *s),
            has_cublaslt: lib.get(b"spark_plug_has_cublaslt\0").ok().map(|s| *s),
            cublaslt_ensure_workspace: lib.get(b"spark_plug_cublaslt_ensure_workspace\0").ok().map(|s| *s),
            bf16_gemm_epilogue: lib.get(b"spark_plug_bf16_gemm_epilogue\0").ok().map(|s| *s),
            scaled_fp8_quant: lib.get(b"spark_plug_scaled_fp8_quant\0").ok().map(|s| *s),
            scaled_fp4_quant: lib.get(b"spark_plug_scaled_fp4_quant\0").ok().map(|s| *s),
            scaled_mxfp8_quant: lib.get(b"spark_plug_scaled_mxfp8_quant\0").ok().map(|s| *s),
            nvfp4_gemm_bf16: lib.get(b"spark_plug_nvfp4_gemm_bf16\0").ok().map(|s| *s),
            mxfp8_gemm_bf16: lib.get(b"spark_plug_mxfp8_gemm_bf16\0").ok().map(|s| *s),
            fp8_blockwise_gemm_bf16: lib.get(b"spark_plug_fp8_blockwise_gemm_bf16\0").ok().map(|s| *s),
            fp8_blockwise_quant_128x128: lib.get(b"spark_plug_fp8_blockwise_quant_128x128\0").ok().map(|s| *s),
            fp8_blockwise_dequant_128x128: lib.get(b"spark_plug_fp8_blockwise_dequant_128x128\0").ok().map(|s| *s),
            fp8_scaled_mm_bf16: lib.get(b"spark_plug_fp8_scaled_mm_bf16\0").ok().map(|s| *s),
            topk_softmax_batch_bf16: lib.get(b"spark_plug_topk_softmax_batch_bf16\0").ok().map(|s| *s),
            topk_sigmoid_batch_bf16: lib.get(b"spark_plug_topk_sigmoid_batch_bf16\0").ok().map(|s| *s),
            topk_router_parallel_bf16: lib.get(b"spark_plug_topk_router_parallel_bf16\0").ok().map(|s| *s),
            moe_align_block_size: lib.get(b"spark_plug_moe_align_block_size\0").ok().map(|s| *s),
            moe_permute_bf16: lib.get(b"spark_plug_moe_permute_bf16\0").ok().map(|s| *s),
            moe_permute_quant: lib.get(b"spark_plug_moe_permute_quant\0").ok().map(|s| *s),
            moe_unpermute_bf16: lib.get(b"spark_plug_moe_unpermute_bf16\0").ok().map(|s| *s),
            moe_grouped_w13_act: lib.get(b"spark_plug_moe_grouped_w13_act\0").ok().map(|s| *s),
            moe_grouped_w2: lib.get(b"spark_plug_moe_grouped_w2\0").ok().map(|s| *s),
            moe_low_latency_gemv: lib.get(b"spark_plug_moe_low_latency_gemv\0").ok().map(|s| *s),
            parallel_lm_head_gemm: lib.get(b"spark_plug_parallel_lm_head_gemm\0").ok().map(|s| *s),
            affq4_init_bf16: lib.get(b"spark_plug_affq4_init_bf16\0").ok().map(|s| *s),
            affq4_greedy_logits_bf16: lib.get(b"spark_plug_affq4_greedy_logits_bf16\0").ok().map(|s| *s),
            affq4_greedy_argmax_bf16: lib.get(b"spark_plug_affq4_greedy_argmax_bf16\0").ok().map(|s| *s),
            short_conv1d_update_states_only_bf16: lib.get(b"spark_plug_short_conv1d_update_states_only_bf16\0").ok().map(|s| *s),
            dequant_rows_to_bf16: lib.get(b"spark_plug_dequant_rows_to_bf16\0").ok().map(|s| *s),
            vision_patch_embed_bf16: lib.get(b"spark_plug_vision_patch_embed_bf16\0").ok().map(|s| *s),
            vision_layernorm_bf16: lib.get(b"spark_plug_vision_layernorm_bf16\0").ok().map(|s| *s),
            vision_rope_2d_gptj_bf16: lib.get(b"spark_plug_vision_rope_2d_gptj_bf16\0").ok().map(|s| *s),
            vision_mha_bf16: lib.get(b"spark_plug_vision_mha_bf16\0").ok().map(|s| *s),
            vision_mlp_projector_bf16: lib.get(b"spark_plug_vision_mlp_projector_bf16\0").ok().map(|s| *s),
            rope_mrope_2d_bf16: lib.get(b"spark_plug_rope_mrope_2d_bf16\0").ok().map(|s| *s),
            scatter_inputs_embeds_bf16: lib.get(b"spark_plug_scatter_inputs_embeds_bf16\0").ok().map(|s| *s),
            cuda_set_device: lib.get(b"spark_plug_cuda_set_device\0").ok().map(|s| *s),
            cuda_get_device_count: lib.get(b"spark_plug_cuda_get_device_count\0").ok().map(|s| *s),
            cuda_get_device: lib.get(b"spark_plug_cuda_get_device\0").ok().map(|s| *s),
            cuda_event_create: lib.get(b"spark_plug_cuda_event_create\0").ok().map(|s| *s),
            cuda_event_record: lib.get(b"spark_plug_cuda_event_record\0").ok().map(|s| *s),
            cuda_event_sync: lib.get(b"spark_plug_cuda_event_sync\0").ok().map(|s| *s),
            cuda_stream_wait_event: lib.get(b"spark_plug_cuda_stream_wait_event\0").ok().map(|s| *s),
            cuda_event_destroy: lib.get(b"spark_plug_cuda_event_destroy\0").ok().map(|s| *s),
            cuda_device_can_access_peer: lib.get(b"spark_plug_cuda_device_can_access_peer\0").ok().map(|s| *s),
            cuda_device_enable_peer_access: lib.get(b"spark_plug_cuda_device_enable_peer_access\0").ok().map(|s| *s),
            cuda_ipc_get_mem_handle: lib.get(b"spark_plug_cuda_ipc_get_mem_handle\0").ok().map(|s| *s),
            cuda_ipc_open_mem_handle: lib.get(b"spark_plug_cuda_ipc_open_mem_handle\0").ok().map(|s| *s),
            cuda_ipc_close_mem_handle: lib.get(b"spark_plug_cuda_ipc_close_mem_handle\0").ok().map(|s| *s),
            p2p_allreduce_1stage_bf16: lib.get(b"spark_plug_p2p_allreduce_1stage_bf16\0").ok().map(|s| *s),
            p2p_allreduce_2stage_bf16: lib.get(b"spark_plug_p2p_allreduce_2stage_bf16\0").ok().map(|s| *s),
            p2p_allreduce_f32: lib.get(b"spark_plug_p2p_allreduce_f32\0").ok().map(|s| *s),
            nvls_allreduce_bf16: lib.get(b"spark_plug_nvls_allreduce_bf16\0").ok().map(|s| *s),
            lora_ensure_scratch: lib.get(b"spark_plug_lora_ensure_scratch\0").ok().map(|s| *s),
            punica_bgmv_shrink_bf16: lib.get(b"spark_plug_punica_bgmv_shrink_bf16\0").ok().map(|s| *s),
            punica_bgmv_expand_bf16: lib.get(b"spark_plug_punica_bgmv_expand_bf16\0").ok().map(|s| *s),
            punica_sgmv_shrink_bf16: lib.get(b"spark_plug_punica_sgmv_shrink_bf16\0").ok().map(|s| *s),
            punica_sgmv_expand_bf16: lib.get(b"spark_plug_punica_sgmv_expand_bf16\0").ok().map(|s| *s),
            moe_lora_shrink_bf16: lib.get(b"spark_plug_moe_lora_shrink_bf16\0").ok().map(|s| *s),
            moe_lora_expand_bf16: lib.get(b"spark_plug_moe_lora_expand_bf16\0").ok().map(|s| *s),
            lora_embed_add_bf16: lib.get(b"spark_plug_lora_embed_add_bf16\0").ok().map(|s| *s),
            dora_scale_out_bf16: lib.get(b"spark_plug_dora_scale_out_bf16\0").ok().map(|s| *s),
            moe_w13_raw_bf16: lib.get(b"spark_plug_moe_w13_raw_bf16\0").ok().map(|s| *s),
            moe_act_bf16: lib.get(b"spark_plug_moe_act_bf16\0").ok().map(|s| *s),
            moe_w2_accum_bf16: lib.get(b"spark_plug_moe_w2_accum_bf16\0").ok().map(|s| *s),
            moe_weighted_reduce_bf16: lib.get(b"spark_plug_moe_weighted_reduce_bf16\0").ok().map(|s| *s),
            controller_pair_norm_bf16_batch: lib.get(b"spark_plug_controller_pair_norm_bf16_batch\0").ok().map(|s| *s),
            controller_apply_gates_norm_bf16_batch: lib.get(b"spark_plug_controller_apply_gates_norm_bf16_batch\0").ok().map(|s| *s),
            nvtx,
            _lib: lib,
        })
    }

    /// Query free and total CUDA device memory in bytes (#97).
    pub fn mem_get_info(&self) -> Result<(usize, usize), String> {
        let Some(f) = self.cuda_mem_get_info else {
            return Err("spark_plug_cuda_mem_get_info symbol not present in kernel library".into());
        };
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        let rc = unsafe { f(&mut free_bytes, &mut total_bytes) };
        if rc != 0 {
            return Err(format!("spark_plug_cuda_mem_get_info failed rc={}", rc));
        }
        Ok((free_bytes, total_bytes))
    }

    /// Allocate pinned page-locked host memory (#65, #92).
    pub unsafe fn host_alloc(&self, bytes: usize) -> Result<*mut c_void, String> {
        let Some(f) = self.cuda_host_alloc else {
            return Err("spark_plug_cuda_host_alloc symbol not present in kernel library".into());
        };
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = f(&mut ptr, bytes.max(16));
        if rc != 0 || ptr.is_null() {
            return Err(format!("spark_plug_cuda_host_alloc({}) failed rc={}", bytes, rc));
        }
        Ok(ptr)
    }

    /// Free pinned host memory (#65, #92).
    pub unsafe fn host_free(&self, ptr: *mut c_void) -> Result<(), String> {
        if ptr.is_null() {
            return Ok(());
        }
        let Some(f) = self.cuda_host_free else {
            return Err("spark_plug_cuda_host_free symbol not present in kernel library".into());
        };
        let rc = f(ptr);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_host_free failed rc={}", rc));
        }
        Ok(())
    }

    /// Async H2D copy with fallback to `cuda_h2d` (#65, #92).
    pub unsafe fn h2d_async(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = if let Some(f) = self.cuda_h2d_async {
            f(dst, src, bytes, stream)
        } else {
            (self.cuda_h2d)(dst, src, bytes, stream)
        };
        if rc != 0 {
            return Err(format!("h2d_async({}) failed rc={}", bytes, rc));
        }
        Ok(())
    }

    /// Async D2H copy with fallback to `cuda_d2h` (#65, #92).
    pub unsafe fn d2h_async(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = if let Some(f) = self.cuda_d2h_async {
            f(dst, src, bytes, stream)
        } else {
            (self.cuda_d2h)(dst, src, bytes, stream)
        };
        if rc != 0 {
            return Err(format!("d2h_async({}) failed rc={}", bytes, rc));
        }
        Ok(())
    }

    /// Ensure Split-K scratch capacity for `max_batch`, `num_q_heads`, `head_dim` (#51).
    pub fn ensure_paged_gqa_scratch(
        &self,
        max_batch: usize,
        num_q_heads: usize,
        head_dim: usize,
    ) -> Result<(), String> {
        if let Some(f) = self.paged_gqa_ensure_scratch {
            let rc = unsafe { f(max_batch as i32, num_q_heads as i32, head_dim as i32) };
            if rc != 0 {
                return Err(format!(
                    "spark_plug_paged_gqa_ensure_scratch({}, {}, {}) failed rc={}",
                    max_batch, num_q_heads, head_dim, rc
                ));
            }
            Ok(())
        } else if max_batch <= 16 {
            let rc = unsafe { (self.paged_gqa_init_scratch)(num_q_heads as i32, head_dim as i32) };
            if rc != 0 {
                return Err(format!(
                    "spark_plug_paged_gqa_init_scratch({}, {}) failed rc={}",
                    num_q_heads, head_dim, rc
                ));
            }
            Ok(())
        } else {
            Err(format!(
                "spark_plug_paged_gqa_ensure_scratch missing in kernel .so for max_batch={} > 16",
                max_batch
            ))
        }
    }

    /// Pre-allocate MoE router scratch prior to CUDA graph capture (#51, #100, #101).
    pub fn ensure_router_scratch(
        &self,
        max_tokens: usize,
        num_experts: usize,
    ) -> Result<(), String> {
        if let Some(f) = self.router_ensure_scratch {
            let rc = unsafe { f(max_tokens as i32, num_experts as i32) };
            if rc != 0 {
                return Err(format!(
                    "spark_plug_router_ensure_scratch({}, {}) failed rc={}",
                    max_tokens, num_experts, rc
                ));
            }
        }
        Ok(())
    }

    /// Scatter GPU block-table delta entries (`#54`).
    pub unsafe fn update_block_table_delta(
        &self,
        block_tables: *mut i32,
        d_deltas: *const BlockTableDeltaGpu,
        num_deltas: usize,
        max_blocks_per_seq: usize,
        max_slots: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if num_deltas == 0 {
            return Ok(());
        }
        let Some(f) = self.update_block_table_delta else {
            return Err("spark_plug_update_block_table_delta symbol not present".into());
        };
        let rc = f(
            block_tables,
            d_deltas,
            num_deltas as i32,
            max_blocks_per_seq as i32,
            max_slots as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_update_block_table_delta failed rc={}", rc));
        }
        Ok(())
    }

    /// Apply per-row CSR penalties (`repetition_penalty`, `frequency_penalty`, `presence_penalty`) on GPU (#184-#186).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_penalties_batch_bf16(
        &self,
        logits: *mut c_void,
        row_offsets: *const i32,
        token_ids: *const i32,
        output_counts: *const i32,
        presence_penalties: *const f32,
        frequency_penalties: *const f32,
        repetition_penalties: *const f32,
        batch_size: usize,
        unpadded_vocab: usize,
        vocab_stride: usize,
        max_entries_per_row: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || max_entries_per_row == 0 {
            return Ok(());
        }
        let Some(f) = self.apply_penalties_batch_bf16 else {
            return Err("spark_plug_apply_penalties_batch_bf16 symbol not present in kernel library".into());
        };
        let rc = f(
            logits,
            row_offsets,
            token_ids,
            output_counts,
            presence_penalties,
            frequency_penalties,
            repetition_penalties,
            batch_size as i32,
            unpadded_vocab as i32,
            vocab_stride as i32,
            max_entries_per_row as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_apply_penalties_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    /// Apply per-row sparse CSR `logit_bias` additions on GPU (#190).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_logit_bias_batch_bf16(
        &self,
        logits: *mut c_void,
        row_offsets: *const i32,
        bias_token_ids: *const i32,
        bias_values: *const f32,
        batch_size: usize,
        unpadded_vocab: usize,
        vocab_stride: usize,
        max_entries_per_row: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || max_entries_per_row == 0 {
            return Ok(());
        }
        let Some(f) = self.apply_logit_bias_batch_bf16 else {
            return Err("spark_plug_apply_logit_bias_batch_bf16 symbol not present in kernel library".into());
        };
        let rc = f(
            logits,
            row_offsets,
            bias_token_ids,
            bias_values,
            batch_size as i32,
            unpadded_vocab as i32,
            vocab_stride as i32,
            max_entries_per_row as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_apply_logit_bias_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    /// Apply packed LSB-first `u32` bitmasks (`allowed_token_ids` / `llguidance`) and clamp `[unpadded_vocab..vocab_stride)` (#192, #195, #33).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_bitmask_clamp_batch_bf16(
        &self,
        logits: *mut c_void,
        bitmasks: *const u32,
        mask_row_indices: *const i32,
        batch_size: usize,
        unpadded_vocab: usize,
        vocab_stride: usize,
        mask_words: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 {
            return Ok(());
        }
        let Some(f) = self.apply_bitmask_clamp_batch_bf16 else {
            return Err("spark_plug_apply_bitmask_clamp_batch_bf16 symbol not present in kernel library".into());
        };
        let rc = f(
            logits,
            bitmasks,
            mask_row_indices,
            batch_size as i32,
            unpadded_vocab as i32,
            vocab_stride as i32,
            mask_words as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_apply_bitmask_clamp_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    /// Apply per-row sparse CSR banned token masking (`bad_words`, `min_tokens`, `max_thinking_tokens`, control tokens) (#191, #195).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_banned_tokens_batch_bf16(
        &self,
        logits: *mut c_void,
        row_offsets: *const i32,
        banned_token_ids: *const i32,
        batch_size: usize,
        unpadded_vocab: usize,
        vocab_stride: usize,
        max_entries_per_row: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || max_entries_per_row == 0 {
            return Ok(());
        }
        let Some(f) = self.apply_banned_tokens_batch_bf16 else {
            return Err("spark_plug_apply_banned_tokens_batch_bf16 symbol not present in kernel library".into());
        };
        let rc = f(
            logits,
            row_offsets,
            banned_token_ids,
            batch_size as i32,
            unpadded_vocab as i32,
            vocab_stride as i32,
            max_entries_per_row as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_apply_banned_tokens_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    /// Run exact full-vocab heterogeneous batched GPU sampling (#177, #180-#183, #187, #189).
    pub unsafe fn sample_batch_bf16(
        &self,
        logits: *const c_void,
        params: *const SampleParamsGpu,
        out_tokens: *mut i32,
        batch_size: usize,
        unpadded_vocab: usize,
        vocab_stride: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 {
            return Ok(());
        }
        let Some(f) = self.sample_batch_bf16 else {
            return Err("spark_plug_sample_batch_bf16 symbol not present in kernel library".into());
        };
        let rc = f(
            logits,
            params,
            out_tokens,
            batch_size as i32,
            unpadded_vocab as i32,
            vocab_stride as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_sample_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    /// Run exact FP32 log-softmax + top-K on arbitrary logit rows (decode `logprobs` and prefill `prompt_logprobs`) (#188).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn log_softmax_topk_bf16(
        &self,
        logits: *const c_void,
        row_indices: *const i32,
        chosen_tokens: *const i32,
        out_chosen_lp: *mut f32,
        out_top_ids: *mut i32,
        out_top_lps: *mut f32,
        num_rows: usize,
        unpadded_vocab: usize,
        vocab_stride: usize,
        top_k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if num_rows == 0 {
            return Ok(());
        }
        let Some(f) = self.log_softmax_topk_bf16 else {
            return Err("spark_plug_log_softmax_topk_bf16 symbol not present in kernel library".into());
        };
        let rc = f(
            logits,
            row_indices,
            chosen_tokens,
            out_chosen_lp,
            out_top_ids,
            out_top_lps,
            num_rows as i32,
            unpadded_vocab as i32,
            vocab_stride as i32,
            top_k as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_log_softmax_topk_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    // M4.3 checked speculative / batched DSpark-7 / LoopCD / warp / rejection wrappers
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_fold_logits_argmax_batch_bf16(
        &self,
        fold_weight: *const c_void,
        fold_bias: *const c_void,
        base_logits: *const c_void,
        latent: *const c_void,
        scratch_vals: *mut f32,
        scratch_ids: *mut i32,
        out_cur_tokens: *mut i32,
        out_draft_tokens: *mut i32,
        batch_size: usize,
        vocab: usize,
        rank: usize,
        base_stride: usize,
        base_step_offset: usize,
        out_stride: usize,
        out_step_offset: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || vocab == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_fold_logits_argmax_batch_bf16 else {
            return Err("spark_plug_dspark_fold_logits_argmax_batch_bf16 symbol not present".into());
        };
        let rc = f(
            fold_weight,
            fold_bias,
            base_logits,
            latent,
            scratch_vals,
            scratch_ids,
            out_cur_tokens,
            out_draft_tokens,
            batch_size as i32,
            vocab as i32,
            rank as i32,
            base_stride as i32,
            base_step_offset as i32,
            out_stride as i32,
            out_step_offset as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_fold_logits_argmax_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_fold_logits_batch_bf16(
        &self,
        fold_weight: *const c_void,
        fold_bias: *const c_void,
        base_logits: *const c_void,
        latent: *const c_void,
        out_logits: *mut c_void,
        batch_size: usize,
        vocab: usize,
        rank: usize,
        base_stride: usize,
        base_step_offset: usize,
        out_vocab_stride: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || vocab == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_fold_logits_batch_bf16 else {
            return Err("spark_plug_dspark_fold_logits_batch_bf16 symbol not present".into());
        };
        let rc = f(
            fold_weight,
            fold_bias,
            base_logits,
            latent,
            out_logits,
            batch_size as i32,
            vocab as i32,
            rank as i32,
            base_stride as i32,
            base_step_offset as i32,
            out_vocab_stride as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_fold_logits_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_capture_varlen_aux_bf16(
        &self,
        aux0_varlen: *const c_void,
        aux1_varlen: *const c_void,
        aux2_varlen: *const c_void,
        aux3_varlen: *const c_void,
        seq_starts: *const i32,
        seq_slot_ids: *const i32,
        aux0_slots: *mut c_void,
        aux1_slots: *mut c_void,
        aux2_slots: *mut c_void,
        aux3_slots: *mut c_void,
        num_seqs: usize,
        hidden_size: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if num_seqs == 0 || hidden_size == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_capture_varlen_aux_bf16 else {
            return Err("spark_plug_dspark_capture_varlen_aux_bf16 symbol not present".into());
        };
        let rc = f(
            aux0_varlen,
            aux1_varlen,
            aux2_varlen,
            aux3_varlen,
            seq_starts,
            seq_slot_ids,
            aux0_slots,
            aux1_slots,
            aux2_slots,
            aux3_slots,
            num_seqs as i32,
            hidden_size as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_capture_varlen_aux_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_mix_norm_slotted_bf16(
        &self,
        aux0_slots: *const c_void,
        aux1_slots: *const c_void,
        aux2_slots: *const c_void,
        aux3_slots: *const c_void,
        slot_ids: *const i32,
        w0: f32,
        w1: f32,
        w2: f32,
        w3: f32,
        norm_w: *const c_void,
        out: *mut c_void,
        batch_size: usize,
        hidden_size: usize,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || hidden_size == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_mix_norm_slotted_bf16 else {
            return Err("spark_plug_dspark_mix_norm_slotted_bf16 symbol not present".into());
        };
        let rc = f(
            aux0_slots,
            aux1_slots,
            aux2_slots,
            aux3_slots,
            slot_ids,
            w0,
            w1,
            w2,
            w3,
            norm_w,
            out,
            batch_size as i32,
            hidden_size as i32,
            eps,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_mix_norm_slotted_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_build_block_embed_bf16(
        &self,
        embed_table: *const c_void,
        embed_norm_w: *const c_void,
        mask_embed: *const c_void,
        d_last_tokens: *const i32,
        out_x: *mut c_void,
        batch_size: usize,
        block_size: usize,
        hidden_size: usize,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || block_size == 0 || hidden_size == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_build_block_embed_bf16 else {
            return Err("spark_plug_dspark_build_block_embed_bf16 symbol not present".into());
        };
        let rc = f(
            embed_table,
            embed_norm_w,
            mask_embed,
            d_last_tokens,
            out_x,
            batch_size as i32,
            block_size as i32,
            hidden_size as i32,
            eps,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_build_block_embed_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_head_norm_rope_block_dev_bf16(
        &self,
        x: *mut c_void,
        w: *const c_void,
        d_ctx_pos: *const i32,
        batch_size: usize,
        block_size: usize,
        num_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || block_size == 0 || num_heads == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_head_norm_rope_block_dev_bf16 else {
            return Err("spark_plug_dspark_head_norm_rope_block_dev_bf16 symbol not present".into());
        };
        let rc = f(
            x,
            w,
            d_ctx_pos,
            batch_size as i32,
            block_size as i32,
            num_heads as i32,
            head_dim as i32,
            rope_theta,
            eps,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_head_norm_rope_block_dev_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_head_norm_rope_varlen_bf16(
        &self,
        x: *mut c_void,
        w: *const c_void,
        d_token_pos: *const i32,
        t_total: usize,
        num_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if t_total == 0 || num_heads == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_head_norm_rope_varlen_bf16 else {
            return Err("spark_plug_dspark_head_norm_rope_varlen_bf16 symbol not present".into());
        };
        let rc = f(
            x,
            w,
            d_token_pos,
            t_total as i32,
            num_heads as i32,
            head_dim as i32,
            rope_theta,
            eps,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_head_norm_rope_varlen_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_block_attn_batch_bf16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        k_blk: *const c_void,
        v_blk: *const c_void,
        block_tables: *const i32,
        d_ctx_lens: *const i32,
        d_slot_ids: *const i32,
        out: *mut c_void,
        splitk_o: *mut f32,
        splitk_m: *mut f32,
        splitk_l: *mut f32,
        batch_size: usize,
        max_blocks_per_seq: usize,
        blk_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_block_tokens: usize,
        swa_window: usize,
        num_splits: usize,
        scale: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || blk_len == 0 || num_q_heads == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_block_attn_batch_bf16 else {
            return Err("spark_plug_dspark_block_attn_batch_bf16 symbol not present".into());
        };
        let rc = f(
            q,
            k_cache,
            v_cache,
            k_blk,
            v_blk,
            block_tables,
            d_ctx_lens,
            d_slot_ids,
            out,
            splitk_o,
            splitk_m,
            splitk_l,
            batch_size as i32,
            max_blocks_per_seq as i32,
            blk_len as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            kv_block_tokens as i32,
            swa_window as i32,
            num_splits as i32,
            scale,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_block_attn_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn dspark_pack_draft_h_bf16(
        &self,
        draft_h: *const c_void,
        draft_h_packed: *mut c_void,
        batch_size: usize,
        block_size: usize,
        hidden_size: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || block_size <= 1 || hidden_size == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_pack_draft_h_bf16 else {
            return Err("spark_plug_dspark_pack_draft_h_bf16 symbol not present".into());
        };
        let rc = f(
            draft_h,
            draft_h_packed,
            batch_size as i32,
            block_size as i32,
            hidden_size as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_pack_draft_h_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_prep_rnn_in_batch_bf16(
        &self,
        rnn_state: *const c_void,
        markov_w1: *const c_void,
        d_cur_tokens: *const i32,
        draft_h_packed: *const c_void,
        f_rnn: *const c_void,
        rnn_in: *mut c_void,
        batch_size: usize,
        draft_k: usize,
        step: usize,
        tok_stride: usize,
        rank: usize,
        hidden_size: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || rank == 0 || hidden_size == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_prep_rnn_in_batch_bf16 else {
            return Err("spark_plug_dspark_prep_rnn_in_batch_bf16 symbol not present".into());
        };
        let rc = f(
            rnn_state,
            markov_w1,
            d_cur_tokens,
            draft_h_packed,
            f_rnn,
            rnn_in,
            batch_size as i32,
            draft_k as i32,
            step as i32,
            tok_stride as i32,
            rank as i32,
            hidden_size as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dspark_prep_rnn_in_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn dspark_markov_gate_batch_bf16(
        &self,
        raw: *const c_void,
        bias: *const c_void,
        state: *mut c_void,
        latent: *mut c_void,
        batch_size: usize,
        rank: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || rank == 0 {
            return Ok(());
        }
        let Some(f) = self.dspark_markov_gate_batch_bf16 else {
            return Err("spark_plug_dspark_markov_gate_batch_bf16 symbol not present".into());
        };
        let rc = f(raw, bias, state, latent, batch_size as i32, rank as i32, stream);
        if rc != 0 {
            return Err(format!("spark_plug_dspark_markov_gate_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn loopcd_contrast_batch_bf16(
        &self,
        logits_p3: *mut c_void,
        logits_p1: *const c_void,
        apply_flags: *const i32,
        omega_max_rows: *const f32,
        num_rows: usize,
        unpadded_vocab: usize,
        vocab_stride: usize,
        protect_from_id: usize,
        omega_max: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if num_rows == 0 || unpadded_vocab == 0 {
            return Ok(());
        }
        let Some(f) = self.loopcd_contrast_batch_bf16 else {
            return Err("spark_plug_loopcd_contrast_batch_bf16 symbol not present".into());
        };
        let rc = f(
            logits_p3,
            logits_p1,
            apply_flags,
            omega_max_rows,
            num_rows as i32,
            unpadded_vocab as i32,
            vocab_stride as i32,
            protect_from_id as i32,
            omega_max,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_loopcd_contrast_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sample_warp_batch_bf16(
        &self,
        logits: *mut c_void,
        params: *const SampleParamsGpu,
        out_tokens: *mut i32,
        out_z_max: *mut f32,
        out_log_z: *mut f32,
        out_best_idx: *mut i32,
        num_rows: usize,
        unpadded_vocab: usize,
        vocab_stride: usize,
        out_stride: usize,
        out_offset: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if num_rows == 0 || unpadded_vocab == 0 {
            return Ok(());
        }
        let Some(f) = self.sample_warp_batch_bf16 else {
            return Err("spark_plug_sample_warp_batch_bf16 symbol not present".into());
        };
        let rc = f(
            logits,
            params,
            out_tokens,
            out_z_max,
            out_log_z,
            out_best_idx,
            num_rows as i32,
            unpadded_vocab as i32,
            vocab_stride as i32,
            out_stride as i32,
            out_offset as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_sample_warp_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn spec_reject_verify_batch_bf16(
        &self,
        target_logits: *const c_void,
        target_params: *const SampleParamsGpu,
        target_z_max: *const f32,
        target_log_z: *const f32,
        target_best_idx: *const i32,
        draft_logits: *const c_void,
        draft_params: *const SampleParamsGpu,
        draft_z_max: *const f32,
        draft_log_z: *const f32,
        draft_tokens: *const i32,
        seqs: *const SpecVerifySeqGpu,
        out_accepted_counts: *mut i32,
        out_committed_tokens: *mut i32,
        batch_size: usize,
        max_draft_k: usize,
        unpadded_vocab: usize,
        target_vocab_stride: usize,
        draft_vocab_stride: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || unpadded_vocab == 0 {
            return Ok(());
        }
        let Some(f) = self.spec_reject_verify_batch_bf16 else {
            return Err("spark_plug_spec_reject_verify_batch_bf16 symbol not present".into());
        };
        let rc = f(
            target_logits,
            target_params,
            target_z_max,
            target_log_z,
            target_best_idx,
            draft_logits,
            draft_params,
            draft_z_max,
            draft_log_z,
            draft_tokens,
            seqs,
            out_accepted_counts,
            out_committed_tokens,
            batch_size as i32,
            max_draft_k as i32,
            unpadded_vocab as i32,
            target_vocab_stride as i32,
            draft_vocab_stride as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_spec_reject_verify_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pack_verify_tokens_batch(
        &self,
        input_tokens: *const i32,
        draft_tokens: *const i32,
        draft_lens: *const i32,
        verify_row_starts: *const i32,
        out_verify_tokens: *mut i32,
        batch_size: usize,
        max_draft_k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 {
            return Ok(());
        }
        let Some(f) = self.pack_verify_tokens_batch else {
            return Err("spark_plug_pack_verify_tokens_batch symbol not present".into());
        };
        let rc = f(
            input_tokens,
            draft_tokens,
            draft_lens,
            verify_row_starts,
            out_verify_tokens,
            batch_size as i32,
            max_draft_k as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_pack_verify_tokens_batch failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn snapshot_slots_conv_bf16(
        &self,
        src_multi_conv: *const c_void,
        dst_snap_conv: *mut c_void,
        slot_ids: *const i32,
        batch_size: usize,
        bytes_per_slot: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || bytes_per_slot == 0 {
            return Ok(());
        }
        let Some(f) = self.snapshot_slots_conv_bf16 else {
            return Err("spark_plug_snapshot_slots_conv_bf16 symbol not present".into());
        };
        let rc = f(src_multi_conv, dst_snap_conv, slot_ids, batch_size as i32, bytes_per_slot, stream);
        if rc != 0 {
            return Err(format!("spark_plug_snapshot_slots_conv_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn restore_slots_conv_bf16(
        &self,
        dst_multi_conv: *mut c_void,
        src_snap_conv: *const c_void,
        slot_ids: *const i32,
        batch_size: usize,
        bytes_per_slot: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if batch_size == 0 || bytes_per_slot == 0 {
            return Ok(());
        }
        let Some(f) = self.restore_slots_conv_bf16 else {
            return Err("spark_plug_restore_slots_conv_bf16 symbol not present".into());
        };
        let rc = f(dst_multi_conv, src_snap_conv, slot_ids, batch_size as i32, bytes_per_slot, stream);
        if rc != 0 {
            return Err(format!("spark_plug_restore_slots_conv_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    /// Query GPU compute capability and SM architecture via `spark_plug_cuda_device_info` (#155).
    pub fn device_info(&self) -> Result<GpuArchInfo, String> {
        let Some(f) = self.cuda_device_info else {
            return Err("spark_plug_cuda_device_info symbol not present in kernel library".into());
        };
        let mut sm_major: i32 = 0;
        let mut sm_minor: i32 = 0;
        let mut num_sms: i32 = 0;
        let mut smem_per_block: usize = 0;
        let rc = unsafe { f(&mut sm_major, &mut sm_minor, &mut num_sms, &mut smem_per_block) };
        if rc != 0 {
            return Err(format!("spark_plug_cuda_device_info failed rc={}", rc));
        }
        Ok(GpuArchInfo::from_sm(sm_major, sm_minor, num_sms, smem_per_block))
    }

    /// Query GPU compute capability, falling back cleanly to `sm_80` when absent in older `.so` files (#155).
    pub fn device_info_or_default(&self) -> GpuArchInfo {
        match self.device_info() {
            Ok(info) => info,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "spark_plug_cuda_device_info unavailable; defaulting to sm_80"
                );
                GpuArchInfo::from_sm(8, 0, 0, 49152)
            }
        }
    }

    /// Swizzle NVFP4 scale factors into CUTLASS SfAtom 128x4 layout on GPU (#160).
    pub unsafe fn swizzle_scales_nvfp4(
        &self,
        src_linear: *const c_void,
        dst_swizzled: *mut c_void,
        num_experts: usize,
        rows: usize,
        k_blocks: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.swizzle_scales_nvfp4 else {
            return Err("spark_plug_swizzle_scales_nvfp4 symbol not present in kernel library".into());
        };
        let rc = f(
            src_linear,
            dst_swizzled,
            num_experts as i32,
            rows as i32,
            k_blocks as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_swizzle_scales_nvfp4 failed rc={}", rc));
        }
        Ok(())
    }

    /// Swizzle MXFP8 scale factors into CUTLASS SfAtom 128x4 layout on GPU (#160).
    pub unsafe fn swizzle_scales_mxfp8(
        &self,
        src_linear: *const c_void,
        dst_swizzled: *mut c_void,
        num_experts: usize,
        rows: usize,
        k_blocks: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.swizzle_scales_mxfp8 else {
            return Err("spark_plug_swizzle_scales_mxfp8 symbol not present in kernel library".into());
        };
        let rc = f(
            src_linear,
            dst_swizzled,
            num_experts as i32,
            rows as i32,
            k_blocks as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_swizzle_scales_mxfp8 failed rc={}", rc));
        }
        Ok(())
    }

    /// Pre-allocate unified Split-K decode + varlen prefill scratch BEFORE CUDA graph capture (#108, #109).
    /// Falls back cleanly to `ensure_paged_gqa_scratch` on older `.so` files.
    pub fn ensure_paged_gqa_varlen_scratch(
        &self,
        max_seqs: usize,
        max_batched_tokens: usize,
        num_q_heads: usize,
        head_dim: usize,
        max_splits: usize,
    ) -> Result<(), String> {
        if let Some(f) = self.paged_gqa_ensure_varlen_scratch {
            let rc = unsafe {
                f(
                    max_seqs as i32,
                    max_batched_tokens as i32,
                    num_q_heads as i32,
                    head_dim as i32,
                    max_splits as i32,
                )
            };
            if rc != 0 {
                return Err(format!(
                    "spark_plug_paged_gqa_ensure_varlen_scratch({}, {}, {}, {}, {}) failed rc={}",
                    max_seqs, max_batched_tokens, num_q_heads, head_dim, max_splits, rc
                ));
            }
            Ok(())
        } else {
            self.ensure_paged_gqa_scratch(max_seqs.max(16), num_q_heads, head_dim)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn paged_gqa_rel_prefill_tc_bf16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_tables: *const i32,
        seq_starts: *const i32,
        kv_lens: *const i32,
        slot_ids: *const i32,
        r: *const c_void,
        rel_proj: *const c_void,
        rel_bias: *const f32,
        sink_logits: *const f32,
        out: *mut c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        params: &AttnParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.paged_gqa_rel_prefill_tc_bf16 else {
            return Err("spark_plug_paged_gqa_rel_prefill_tc_bf16 missing in kernel library".into());
        };
        let rc = f(
            q, k_cache, v_cache, block_tables, seq_starts, kv_lens, slot_ids, r, rel_proj,
            rel_bias, sink_logits, out, k_scales, v_scales, params as *const AttnParamsGpu, stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_paged_gqa_rel_prefill_tc_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa4_rel_varlen(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_tables: *const i32,
        seq_starts: *const i32,
        kv_lens: *const i32,
        slot_ids: *const i32,
        r: *const c_void,
        rel_proj: *const c_void,
        rel_bias: *const f32,
        sink_logits: *const f32,
        out: *mut c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        params: &AttnParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.fa4_rel_varlen else {
            return Err("spark_plug_fa4_rel_varlen missing in kernel library".into());
        };
        let rc = f(
            q, k_cache, v_cache, block_tables, seq_starts, kv_lens, slot_ids, r, rel_proj,
            rel_bias, sink_logits, out, k_scales, v_scales, params as *const AttnParamsGpu, stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_fa4_rel_varlen failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flashinfer_paged_prefill_bf16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        qo_indptr: *const i32,
        kv_indptr: *const i32,
        kv_indices: *const i32,
        kv_last_page_len: *const i32,
        sink_logits: *const f32,
        out: *mut c_void,
        out_lse: *mut f32,
        k_scales: *const f32,
        v_scales: *const f32,
        params: &AttnParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.flashinfer_paged_prefill_bf16 else {
            return Err("spark_plug_flashinfer_paged_prefill_bf16 missing in kernel library".into());
        };
        let rc = f(
            q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, sink_logits,
            out, out_lse, k_scales, v_scales, params as *const AttnParamsGpu, stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_flashinfer_paged_prefill_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flashinfer_paged_decode_bf16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        kv_indptr: *const i32,
        kv_indices: *const i32,
        kv_last_page_len: *const i32,
        sink_logits: *const f32,
        out: *mut c_void,
        out_lse: *mut f32,
        k_scales: *const f32,
        v_scales: *const f32,
        params: &AttnParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.flashinfer_paged_decode_bf16 else {
            return Err("spark_plug_flashinfer_paged_decode_bf16 missing in kernel library".into());
        };
        let rc = f(
            q, k_cache, v_cache, kv_indptr, kv_indices, kv_last_page_len, sink_logits, out,
            out_lse, k_scales, v_scales, params as *const AttnParamsGpu, stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_flashinfer_paged_decode_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flashinfer_paged_decode_slotted_bf16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_tables: *const i32,
        positions: *const i32,
        slot_ids: *const i32,
        rel_bias: *const f32,
        sink_logits: *const f32,
        out: *mut c_void,
        k_scales: *const f32,
        v_scales: *const f32,
        params: &AttnParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.flashinfer_paged_decode_slotted_bf16 else {
            return Err("spark_plug_flashinfer_paged_decode_slotted_bf16 missing in kernel library".into());
        };
        let rc = f(
            q, k_cache, v_cache, block_tables, positions, slot_ids, rel_bias, sink_logits, out,
            k_scales, v_scales, params as *const AttnParamsGpu, stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_flashinfer_paged_decode_slotted_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flashinfer_cascade_merge_states_bf16(
        &self,
        o_states: *const c_void,
        lse_states: *const f32,
        out: *mut c_void,
        out_lse: *mut f32,
        num_levels: usize,
        t: usize,
        num_q_heads: usize,
        head_dim: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.flashinfer_cascade_merge_states_bf16 else {
            return Err("spark_plug_flashinfer_cascade_merge_states_bf16 missing in kernel library".into());
        };
        let rc = f(
            o_states,
            lse_states,
            out,
            out_lse,
            num_levels as i32,
            t as i32,
            num_q_heads as i32,
            head_dim as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!(
                "spark_plug_flashinfer_cascade_merge_states_bf16 failed rc={}",
                rc
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn norm_quant_fp8(
        &self,
        x: *const c_void,
        weight: *const c_void,
        out_fp8: *mut c_void,
        out_scales: *mut f32,
        out_bf16_opt: *mut c_void,
        t: usize,
        h: usize,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.norm_quant_fp8 else {
            return Err("spark_plug_norm_quant_fp8 missing in kernel library".into());
        };
        let rc = f(x, weight, out_fp8, out_scales, out_bf16_opt, t as i32, h as i32, eps, stream);
        if rc != 0 {
            return Err(format!("spark_plug_norm_quant_fp8 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn norm_quant_nvfp4(
        &self,
        x: *const c_void,
        weight: *const c_void,
        out_u8: *mut u8,
        out_block_scales: *mut c_void,
        out_global_scales: *mut f32,
        in_global_scale: f32,
        t: usize,
        h: usize,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.norm_quant_nvfp4 else {
            return Err("spark_plug_norm_quant_nvfp4 missing in kernel library".into());
        };
        let rc = f(
            x,
            weight,
            out_u8,
            out_block_scales,
            out_global_scales,
            in_global_scale,
            t as i32,
            h as i32,
            eps,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_norm_quant_nvfp4 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn act_quant_fp8(
        &self,
        gate: *const c_void,
        up: *const c_void,
        out_fp8: *mut c_void,
        out_scales: *mut f32,
        t: usize,
        inter_size: usize,
        act_mode: i32,
        layout: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.act_quant_fp8 else {
            return Err("spark_plug_act_quant_fp8 missing in kernel library".into());
        };
        let rc = f(
            gate,
            up,
            out_fp8,
            out_scales,
            t as i32,
            inter_size as i32,
            act_mode,
            layout,
            gate_cap,
            up_cap,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_act_quant_fp8 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn act_quant_nvfp4(
        &self,
        gate: *const c_void,
        up: *const c_void,
        out_u8: *mut u8,
        out_block_scales: *mut c_void,
        out_global_scales: *mut f32,
        in_global_scale: f32,
        t: usize,
        inter_size: usize,
        act_mode: i32,
        layout: i32,
        gate_cap: f32,
        up_cap: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.act_quant_nvfp4 else {
            return Err("spark_plug_act_quant_nvfp4 missing in kernel library".into());
        };
        let rc = f(
            gate,
            up,
            out_u8,
            out_block_scales,
            out_global_scales,
            in_global_scale,
            t as i32,
            inter_size as i32,
            act_mode,
            layout,
            gate_cap,
            up_cap,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_act_quant_nvfp4 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_add_rms_norm_bf16(
        &self,
        residual: *mut c_void,
        addend: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        t: usize,
        h: usize,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if let Some(f) = self.fused_add_rms_norm_bf16 {
            let rc = f(residual, addend, weight, out, t as i32, h as i32, eps, stream);
            if rc != 0 {
                return Err(format!("spark_plug_fused_add_rms_norm_bf16 failed rc={}", rc));
            }
            Ok(())
        } else {
            let rc1 = (self.add_bf16)(residual, addend, residual, (t * h) as i32, stream);
            if rc1 != 0 {
                return Err(format!("spark_plug_add_bf16 fallback failed rc={}", rc1));
            }
            let rc2 = (self.rmsnorm_bf16)(residual, weight, out, t as i32, h as i32, eps, stream);
            if rc2 != 0 {
                return Err(format!("spark_plug_rmsnorm_bf16 fallback failed rc={}", rc2));
            }
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_multi_bf16(
        &self,
        x: *mut c_void,
        positions: *const i32,
        start_pos: i32,
        t: usize,
        num_heads: usize,
        head_dim: usize,
        cfg: &RopeConfigGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.rope_multi_bf16 else {
            return Err("spark_plug_rope_multi_bf16 missing in kernel library".into());
        };
        let rc = f(
            x,
            positions,
            start_pos,
            t as i32,
            num_heads as i32,
            head_dim as i32,
            cfg as *const RopeConfigGpu,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_rope_multi_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_norm_rope_multi_bf16(
        &self,
        q: *mut c_void,
        k: *mut c_void,
        q_norm_w: *const c_void,
        k_norm_w: *const c_void,
        positions: *const i32,
        start_pos: i32,
        t: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        eps: f32,
        cfg: &RopeConfigGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.qk_norm_rope_multi_bf16 else {
            return Err("spark_plug_qk_norm_rope_multi_bf16 missing in kernel library".into());
        };
        let rc = f(
            q,
            k,
            q_norm_w,
            k_norm_w,
            positions,
            start_pos,
            t as i32,
            num_q_heads as i32,
            num_kv_heads as i32,
            head_dim as i32,
            eps,
            cfg as *const RopeConfigGpu,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_qk_norm_rope_multi_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    // M5.3 checked wrappers (#117-#121, #130, #132-#135, #138, #153)
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_router_bf16(
        &self,
        w_router: *const c_void,
        x: *const c_void,
        topk_ids: *mut i32,
        topk_weights: *mut f32,
        num_experts: usize,
        hidden: usize,
        top_k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.topk_router_bf16 else {
            return Err("spark_plug_topk_router_bf16 missing in kernel library".into());
        };
        let rc = f(w_router, x, topk_ids, topk_weights, num_experts as i32, hidden as i32, top_k as i32, stream);
        if rc != 0 {
            return Err(format!("spark_plug_topk_router_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_expert_gemv_bf16(
        &self,
        w_u8: *const u8,
        w_scale_fp8: *const c_void,
        w_amax: *const f32,
        outer_denom: f32,
        x_bf16: *const c_void,
        out_bf16: *mut c_void,
        expert_id: usize,
        n: usize,
        k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.nvfp4_expert_gemv_bf16 else {
            return Err("spark_plug_nvfp4_expert_gemv_bf16 missing in kernel library".into());
        };
        let rc = f(
            w_u8,
            w_scale_fp8,
            w_amax,
            outer_denom,
            x_bf16,
            out_bf16,
            expert_id as i32,
            n as i32,
            k as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_nvfp4_expert_gemv_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub fn has_cublaslt_runtime(&self) -> bool {
        if let Some(f) = self.has_cublaslt {
            unsafe { f() != 0 }
        } else {
            false
        }
    }

    pub fn ensure_cublaslt_workspace(&self, bytes: usize) -> Result<(), String> {
        let Some(f) = self.cublaslt_ensure_workspace else {
            return Ok(());
        };
        let rc = unsafe { f(bytes) };
        if rc != 0 {
            return Err(format!("spark_plug_cublaslt_ensure_workspace({}) failed rc={}", bytes, rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bf16_gemm_epilogue(
        &self,
        a: *const c_void,
        b: *const c_void,
        bias_or_res: *const c_void,
        d: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        epilogue_kind: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if let Some(f) = self.bf16_gemm_epilogue {
            let rc = f(a, b, bias_or_res, d, m as i32, n as i32, k as i32, epilogue_kind, stream);
            if rc != 0 {
                return Err(format!("spark_plug_bf16_gemm_epilogue failed rc={}", rc));
            }
            return Ok(());
        }
        if epilogue_kind == 0 {
            let rc = (self.bf16_gemm_batch)(b, a, d, m as i32, n as i32, k as i32, stream);
            if rc != 0 {
                return Err(format!("spark_plug_bf16_gemm_batch fallback failed rc={}", rc));
            }
            return Ok(());
        }
        Err("spark_plug_bf16_gemm_epilogue missing in kernel library".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scaled_fp8_quant(
        &self,
        x_bf16: *const c_void,
        out_fp8: *mut c_void,
        out_scales: *mut f32,
        in_scale_opt: *const f32,
        t: usize,
        k: usize,
        quant_mode: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.scaled_fp8_quant else {
            return Err("spark_plug_scaled_fp8_quant missing in kernel library".into());
        };
        let rc = f(x_bf16, out_fp8, out_scales, in_scale_opt, t as i32, k as i32, quant_mode, stream);
        if rc != 0 {
            return Err(format!("spark_plug_scaled_fp8_quant failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scaled_fp4_quant(
        &self,
        x_bf16: *const c_void,
        out_u8: *mut u8,
        out_block_scales: *mut c_void,
        out_global_scales: *mut f32,
        in_global_scale: f32,
        t: usize,
        k: usize,
        swizzle_sf_atom: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.scaled_fp4_quant else {
            return Err("spark_plug_scaled_fp4_quant missing in kernel library".into());
        };
        let rc = f(
            x_bf16,
            out_u8,
            out_block_scales,
            out_global_scales,
            in_global_scale,
            t as i32,
            k as i32,
            swizzle_sf_atom,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_scaled_fp4_quant failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scaled_mxfp8_quant(
        &self,
        x_bf16: *const c_void,
        out_fp8: *mut c_void,
        out_block_scales: *mut u8,
        t: usize,
        k: usize,
        swizzle_sf_atom: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.scaled_mxfp8_quant else {
            return Err("spark_plug_scaled_mxfp8_quant missing in kernel library".into());
        };
        let rc = f(x_bf16, out_fp8, out_block_scales, t as i32, k as i32, swizzle_sf_atom, stream);
        if rc != 0 {
            return Err(format!("spark_plug_scaled_mxfp8_quant failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_gemm_bf16(
        &self,
        a_u8: *const u8,
        a_sc: *const c_void,
        a_global_sc: *const f32,
        a_bf16: *const c_void,
        b_u8: *const u8,
        b_sc: *const c_void,
        b_amax: *const f32,
        b_denom: f32,
        bias_opt: *const c_void,
        d: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        b_sc_swizzled: i32,
        a_sc_mode: i32,
        epilogue_kind: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.nvfp4_gemm_bf16 else {
            return Err("spark_plug_nvfp4_gemm_bf16 missing in kernel library".into());
        };
        let rc = f(
            a_u8,
            a_sc,
            a_global_sc,
            a_bf16,
            b_u8,
            b_sc,
            b_amax,
            b_denom,
            bias_opt,
            d,
            m as i32,
            n as i32,
            k as i32,
            b_sc_swizzled,
            a_sc_mode,
            epilogue_kind,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_nvfp4_gemm_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mxfp8_gemm_bf16(
        &self,
        a_fp8: *const c_void,
        a_sc: *const u8,
        a_bf16: *const c_void,
        b_fp8: *const c_void,
        b_sc: *const u8,
        bias_opt: *const c_void,
        d: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        b_sc_swizzled: i32,
        a_sc_swizzled: i32,
        epilogue_kind: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.mxfp8_gemm_bf16 else {
            return Err("spark_plug_mxfp8_gemm_bf16 missing in kernel library".into());
        };
        let rc = f(
            a_fp8,
            a_sc,
            a_bf16,
            b_fp8,
            b_sc,
            bias_opt,
            d,
            m as i32,
            n as i32,
            k as i32,
            b_sc_swizzled,
            a_sc_swizzled,
            epilogue_kind,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_mxfp8_gemm_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_blockwise_gemm_bf16(
        &self,
        a_fp8: *const c_void,
        a_sc: *const f32,
        b_fp8: *const c_void,
        b_sc: *const f32,
        bias_opt: *const c_void,
        d: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        epilogue_kind: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.fp8_blockwise_gemm_bf16 else {
            return Err("spark_plug_fp8_blockwise_gemm_bf16 missing in kernel library".into());
        };
        let rc = f(a_fp8, a_sc, b_fp8, b_sc, bias_opt, d, m as i32, n as i32, k as i32, epilogue_kind, stream);
        if rc != 0 {
            return Err(format!("spark_plug_fp8_blockwise_gemm_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn fp8_blockwise_quant_128x128(
        &self,
        w_bf16: *const c_void,
        w_fp8: *mut c_void,
        w_sc: *mut f32,
        n: usize,
        k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.fp8_blockwise_quant_128x128 else {
            return Err("spark_plug_fp8_blockwise_quant_128x128 missing in kernel library".into());
        };
        let rc = f(w_bf16, w_fp8, w_sc, n as i32, k as i32, stream);
        if rc != 0 {
            return Err(format!("spark_plug_fp8_blockwise_quant_128x128 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn fp8_blockwise_dequant_128x128(
        &self,
        w_fp8: *const c_void,
        w_sc: *const f32,
        w_bf16: *mut c_void,
        n: usize,
        k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.fp8_blockwise_dequant_128x128 else {
            return Err("spark_plug_fp8_blockwise_dequant_128x128 missing in kernel library".into());
        };
        let rc = f(w_fp8, w_sc, w_bf16, n as i32, k as i32, stream);
        if rc != 0 {
            return Err(format!("spark_plug_fp8_blockwise_dequant_128x128 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_scaled_mm_bf16(
        &self,
        a_fp8: *const c_void,
        a_sc: *const f32,
        b_fp8: *const c_void,
        b_sc: *const f32,
        bias_opt: *const c_void,
        d: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        a_scale_mode: i32,
        b_scale_mode: i32,
        epilogue_kind: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.fp8_scaled_mm_bf16 else {
            return Err("spark_plug_fp8_scaled_mm_bf16 missing in kernel library".into());
        };
        let rc = f(
            a_fp8,
            a_sc,
            b_fp8,
            b_sc,
            bias_opt,
            d,
            m as i32,
            n as i32,
            k as i32,
            a_scale_mode,
            b_scale_mode,
            epilogue_kind,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_fp8_scaled_mm_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_softmax_batch_bf16(
        &self,
        gating_logits: *const c_void,
        topk_ids: *mut i32,
        topk_weights: *mut f32,
        t: usize,
        e: usize,
        top_k: usize,
        renorm_topk: bool,
        route_scale: f32,
        logits_is_f32: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.topk_softmax_batch_bf16 else {
            return Err("spark_plug_topk_softmax_batch_bf16 missing in kernel library".into());
        };
        let rc = f(
            gating_logits,
            topk_ids,
            topk_weights,
            t as i32,
            e as i32,
            top_k as i32,
            if renorm_topk { 1 } else { 0 },
            route_scale,
            if logits_is_f32 { 1 } else { 0 },
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_topk_softmax_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_sigmoid_batch_bf16(
        &self,
        gating_logits: *const c_void,
        bias: *const f32,
        topk_ids: *mut i32,
        topk_weights: *mut f32,
        t: usize,
        e: usize,
        top_k: usize,
        route_scale: f32,
        logits_is_f32: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.topk_sigmoid_batch_bf16 else {
            return Err("spark_plug_topk_sigmoid_batch_bf16 missing in kernel library".into());
        };
        let rc = f(
            gating_logits,
            bias,
            topk_ids,
            topk_weights,
            t as i32,
            e as i32,
            top_k as i32,
            route_scale,
            if logits_is_f32 { 1 } else { 0 },
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_topk_sigmoid_batch_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_router_parallel_bf16(
        &self,
        router_w: *const c_void,
        bias_opt: *const f32,
        hidden_in: *const c_void,
        logits_scratch: *mut f32,
        topk_ids_out: *mut i32,
        topk_weights_out: *mut f32,
        t: usize,
        e: usize,
        h: usize,
        top_k: usize,
        norm_kind: i32,
        renormalize: bool,
        route_scale: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if let Some(f) = self.topk_router_parallel_bf16 {
            let rc = f(
                router_w,
                bias_opt,
                hidden_in,
                logits_scratch,
                topk_ids_out,
                topk_weights_out,
                t as i32,
                e as i32,
                h as i32,
                top_k as i32,
                norm_kind,
                if renormalize { 1 } else { 0 },
                route_scale,
                stream,
            );
            if rc != 0 {
                return Err(format!("spark_plug_topk_router_parallel_bf16 failed rc={}", rc));
            }
            return Ok(());
        }
        if norm_kind == 1 {
            let rc = (self.topk_router_bias_batch_bf16)(
                router_w,
                bias_opt,
                hidden_in,
                topk_ids_out,
                topk_weights_out,
                t as i32,
                e as i32,
                h as i32,
                top_k as i32,
                route_scale,
                stream,
            );
            if rc != 0 {
                return Err(format!("spark_plug_topk_router_bias_batch_bf16 fallback failed rc={}", rc));
            }
            return Ok(());
        }
        Err("spark_plug_topk_router_parallel_bf16 missing in kernel library".into())
    }

    /// Align routed token assignments into `block_m`-padded expert blocks.
    /// `scratch` (`scratch_counts_offsets_cursor`) MUST contain at least
    /// `3 * e + 1` `int32_t` elements (`counts[e] + offsets[e + 1] + cursors[e]`);
    /// use `moe_align_workspace_i32s(e)` to size it.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_align_block_size(
        &self,
        topk_ids: *const i32,
        t: usize,
        top_k: usize,
        e: usize,
        block_m: usize,
        sorted_token_ids: *mut i32,
        inv_perm: *mut i32,
        expert_ids: *mut i32,
        num_tokens_post_pad: *mut i32,
        scratch: *mut i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_align_block_size else {
            return Err("spark_plug_moe_align_block_size missing in kernel library".into());
        };
        let rc = f(
            topk_ids,
            t as i32,
            top_k as i32,
            e as i32,
            block_m as i32,
            sorted_token_ids,
            inv_perm,
            expert_ids,
            num_tokens_post_pad,
            scratch,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_moe_align_block_size failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_permute_bf16(
        &self,
        x_bf16: *const c_void,
        sorted_token_ids: *const i32,
        num_tokens_post_pad: *const i32,
        permuted_x: *mut c_void,
        max_padded: usize,
        top_k: usize,
        k: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_permute_bf16 else {
            return Err("spark_plug_moe_permute_bf16 missing in kernel library".into());
        };
        let rc = f(
            x_bf16,
            sorted_token_ids,
            num_tokens_post_pad,
            permuted_x,
            max_padded as i32,
            top_k as i32,
            k as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_moe_permute_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_permute_quant(
        &self,
        x_q: *const c_void,
        x_sc: *const c_void,
        x_global_sc: *const f32,
        sorted_token_ids: *const i32,
        num_tokens_post_pad: *const i32,
        permuted_x_q: *mut c_void,
        permuted_x_sc: *mut c_void,
        permuted_x_global_sc: *mut f32,
        max_padded: usize,
        top_k: usize,
        row_bytes: usize,
        k_blocks: usize,
        sc_elem_bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_permute_quant else {
            return Err("spark_plug_moe_permute_quant missing in kernel library".into());
        };
        let rc = f(
            x_q,
            x_sc,
            x_global_sc,
            sorted_token_ids,
            num_tokens_post_pad,
            permuted_x_q,
            permuted_x_sc,
            permuted_x_global_sc,
            max_padded as i32,
            top_k as i32,
            row_bytes as i32,
            k_blocks as i32,
            sc_elem_bytes as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_moe_permute_quant failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_unpermute_bf16(
        &self,
        permuted_y: *const c_void,
        inv_perm: *const i32,
        topk_weights: *const f32,
        out_bf16: *mut c_void,
        t: usize,
        top_k: usize,
        h: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_unpermute_bf16 else {
            return Err("spark_plug_moe_unpermute_bf16 missing in kernel library".into());
        };
        let rc = f(permuted_y, inv_perm, topk_weights, out_bf16, t as i32, top_k as i32, h as i32, stream);
        if rc != 0 {
            return Err(format!("spark_plug_moe_unpermute_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_grouped_w13_act(
        &self,
        w13: *const c_void,
        w13_sc: *const c_void,
        w13_amax_opt: *const f32,
        a_perm_q: *const c_void,
        a_perm_sc: *const c_void,
        a_perm_global_sc: *const f32,
        a_perm_bf16: *const c_void,
        sorted_token_ids: *const i32,
        expert_ids: *const i32,
        num_tokens_post_pad: *const i32,
        inter_perm_out_bf16: *mut c_void,
        params: &MoeGroupedParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_grouped_w13_act else {
            return Err("spark_plug_moe_grouped_w13_act missing in kernel library".into());
        };
        let rc = f(
            w13,
            w13_sc,
            w13_amax_opt,
            a_perm_q,
            a_perm_sc,
            a_perm_global_sc,
            a_perm_bf16,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            inter_perm_out_bf16,
            params as *const MoeGroupedParamsGpu,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_moe_grouped_w13_act failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_grouped_w2(
        &self,
        w2: *const c_void,
        w2_sc: *const c_void,
        w2_amax_opt: *const f32,
        inter_perm_q: *const c_void,
        inter_perm_sc: *const c_void,
        inter_perm_global_sc: *const f32,
        inter_perm_bf16: *const c_void,
        sorted_token_ids: *const i32,
        expert_ids: *const i32,
        num_tokens_post_pad: *const i32,
        y_perm_out_bf16: *mut c_void,
        params: &MoeGroupedParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_grouped_w2 else {
            return Err("spark_plug_moe_grouped_w2 missing in kernel library".into());
        };
        let rc = f(
            w2,
            w2_sc,
            w2_amax_opt,
            inter_perm_q,
            inter_perm_sc,
            inter_perm_global_sc,
            inter_perm_bf16,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_pad,
            y_perm_out_bf16,
            params as *const MoeGroupedParamsGpu,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_moe_grouped_w2 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_low_latency_gemv(
        &self,
        w13: *const c_void,
        w13_sc: *const c_void,
        w13_amax_opt: *const f32,
        w2: *const c_void,
        w2_sc: *const c_void,
        w2_amax_opt: *const f32,
        x_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        inter_scratch_bf16: *mut c_void,
        out_bf16: *mut c_void,
        params: &MoeGroupedParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_low_latency_gemv else {
            return Err("spark_plug_moe_low_latency_gemv missing in kernel library".into());
        };
        let rc = f(
            w13,
            w13_sc,
            w13_amax_opt,
            w2,
            w2_sc,
            w2_amax_opt,
            x_bf16,
            topk_ids,
            topk_weights,
            inter_scratch_bf16,
            out_bf16,
            params as *const MoeGroupedParamsGpu,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_moe_low_latency_gemv failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn parallel_lm_head_gemm(
        &self,
        w_lm: *const c_void,
        w_sc: *const c_void,
        w_amax_opt: *const f32,
        w_denom: f32,
        x_bf16: *const c_void,
        bias_opt: *const c_void,
        logits_out: *mut c_void,
        act_q_scratch: *mut c_void,
        act_sc_scratch: *mut c_void,
        logits_staging: *mut c_void,
        t: usize,
        local_vocab: usize,
        out_vocab_stride: usize,
        vocab_offset: usize,
        k: usize,
        quant_kind: i32,
        w_sc_mode: i32,
        logit_softcap: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let direct_out = vocab_offset == 0 && out_vocab_stride == local_vocab;
        if t > 0 && local_vocab > 0 && !direct_out && t > 1
            && (logits_staging.is_null() || logits_staging == logits_out)
        {
            return Err(
                "spark_plug_parallel_lm_head_gemm requires non-null, non-aliasing logits_staging [T, local_vocab] BF16 buffer when !direct_out && T > 1"
                    .into(),
            );
        }
        if let Some(f) = self.parallel_lm_head_gemm {
            let rc = f(
                w_lm,
                w_sc,
                w_amax_opt,
                w_denom,
                x_bf16,
                bias_opt,
                logits_out,
                act_q_scratch,
                act_sc_scratch,
                logits_staging,
                t as i32,
                local_vocab as i32,
                out_vocab_stride as i32,
                vocab_offset as i32,
                k as i32,
                quant_kind,
                w_sc_mode,
                logit_softcap,
                stream,
            );
            if rc != 0 {
                return Err(format!("spark_plug_parallel_lm_head_gemm failed rc={}", rc));
            }
            return Ok(());
        }
        if quant_kind == 0 && vocab_offset == 0 && out_vocab_stride == local_vocab && logit_softcap <= 0.0 && bias_opt.is_null() {
            let rc = (self.bf16_gemm_batch)(
                w_lm,
                x_bf16,
                logits_out,
                t as i32,
                local_vocab as i32,
                k as i32,
                stream,
            );
            if rc != 0 {
                return Err(format!("spark_plug_bf16_gemm_batch fallback failed rc={}", rc));
            }
            return Ok(());
        }
        Err("spark_plug_parallel_lm_head_gemm missing in kernel library".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dequant_rows_to_bf16(
        &self,
        w_q: *const c_void,
        w_sc: *const c_void,
        w_amax_opt: *const f32,
        w_denom: f32,
        out_bf16: *mut c_void,
        row_start: usize,
        num_rows: usize,
        k: usize,
        quant_kind: i32,
        w_sc_mode: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.dequant_rows_to_bf16 else {
            return Err("spark_plug_dequant_rows_to_bf16 missing in kernel library".into());
        };
        let rc = f(
            w_q,
            w_sc,
            w_amax_opt,
            w_denom,
            out_bf16,
            row_start as i32,
            num_rows as i32,
            k as i32,
            quant_kind,
            w_sc_mode,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_dequant_rows_to_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_patch_embed_bf16(
        &self,
        pixel_values: *const c_void,
        patch_weight: *const c_void,
        patch_bias: *const c_void,
        pos_embed: *const c_void,
        out_bf16: *mut c_void,
        im2col_scratch_opt: *mut c_void,
        num_tiles: usize,
        num_channels: usize,
        img_h: usize,
        img_w: usize,
        patch_size: usize,
        vis_h: usize,
        base_gh: usize,
        base_gw: usize,
        interp_mode: i32,
        pixel_is_f32: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.vision_patch_embed_bf16 else {
            return Err("spark_plug_vision_patch_embed_bf16 missing in kernel library".into());
        };
        let rc = f(
            pixel_values,
            patch_weight,
            patch_bias,
            pos_embed,
            out_bf16,
            im2col_scratch_opt,
            num_tiles as i32,
            num_channels as i32,
            img_h as i32,
            img_w as i32,
            patch_size as i32,
            vis_h as i32,
            base_gh as i32,
            base_gw as i32,
            interp_mode,
            if pixel_is_f32 { 1 } else { 0 },
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_vision_patch_embed_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_patch_embed_bf16_ex(
        &self,
        pixel_values: *const c_void,
        patch_weight: *const c_void,
        patch_bias: *const c_void,
        pos_embed: *const c_void,
        out_bf16: *mut c_void,
        im2col_scratch_opt: *mut c_void,
        num_tiles: usize,
        num_channels: usize,
        img_h: usize,
        img_w: usize,
        patch_size: usize,
        vis_h: usize,
        base_gh: usize,
        base_gw: usize,
        interp_mode: i32,
        pixel_flags: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.vision_patch_embed_bf16 else {
            return Err("spark_plug_vision_patch_embed_bf16 missing in kernel library".into());
        };
        let rc = f(
            pixel_values,
            patch_weight,
            patch_bias,
            pos_embed,
            out_bf16,
            im2col_scratch_opt,
            num_tiles as i32,
            num_channels as i32,
            img_h as i32,
            img_w as i32,
            patch_size as i32,
            vis_h as i32,
            base_gh as i32,
            base_gw as i32,
            interp_mode,
            pixel_flags,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_vision_patch_embed_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_rope_2d_gptj_bf16(
        &self,
        q: *mut c_void,
        k: *mut c_void,
        num_tokens: usize,
        gh: usize,
        gw: usize,
        has_cls: bool,
        num_heads: usize,
        head_dim: usize,
        theta: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.vision_rope_2d_gptj_bf16 else {
            return Err("spark_plug_vision_rope_2d_gptj_bf16 missing in kernel library".into());
        };
        let rc = f(
            q,
            k,
            num_tokens as i32,
            gh as i32,
            gw as i32,
            if has_cls { 1 } else { 0 },
            num_heads as i32,
            head_dim as i32,
            theta,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_vision_rope_2d_gptj_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_layernorm_bf16(
        &self,
        x: *const c_void,
        weight: *const c_void,
        bias_opt: *const c_void,
        out: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        eps: f32,
        norm_kind: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.vision_layernorm_bf16 else {
            return Err("spark_plug_vision_layernorm_bf16 missing in kernel library".into());
        };
        let rc = f(
            x,
            weight,
            bias_opt,
            out,
            num_tokens as i32,
            hidden_size as i32,
            eps,
            norm_kind,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_vision_layernorm_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_mha_bf16(
        &self,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        cu_seqlens: *const i32,
        out: *mut c_void,
        n_vis: usize,
        num_seqs: usize,
        num_heads: usize,
        head_dim: usize,
        scale: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.vision_mha_bf16 else {
            return Err("spark_plug_vision_mha_bf16 missing in kernel library".into());
        };
        let rc = f(
            q,
            k,
            v,
            cu_seqlens,
            out,
            n_vis as i32,
            num_seqs as i32,
            num_heads as i32,
            head_dim as i32,
            scale,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_vision_mha_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_mlp_projector_bf16(
        &self,
        x: *const c_void,
        w1: *const c_void,
        b1_opt: *const c_void,
        w2_opt: *const c_void,
        b2_opt: *const c_void,
        out_bf16: *mut c_void,
        merged_scratch_opt: *mut c_void,
        inter_scratch: *mut c_void,
        num_tiles: usize,
        gh: usize,
        gw: usize,
        spatial_merge_size: usize,
        vis_h: usize,
        inter_h: usize,
        out_h: usize,
        act_kind: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.vision_mlp_projector_bf16 else {
            return Err("spark_plug_vision_mlp_projector_bf16 missing in kernel library".into());
        };
        let rc = f(
            x,
            w1,
            b1_opt,
            w2_opt,
            b2_opt,
            out_bf16,
            merged_scratch_opt,
            inter_scratch,
            num_tiles as i32,
            gh as i32,
            gw as i32,
            spatial_merge_size as i32,
            vis_h as i32,
            inter_h as i32,
            out_h as i32,
            act_kind,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_vision_mlp_projector_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_mrope_2d_bf16(
        &self,
        q: *mut c_void,
        k_opt: *mut c_void,
        positions: *const i32,
        pos_deltas: *const i32,
        t: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        layout_mode: i32,
        interleaved: i32,
        cfg: &RopeConfigGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if let Some(f) = self.rope_mrope_2d_bf16 {
            let rc = f(
                q,
                k_opt,
                positions,
                pos_deltas,
                t as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                layout_mode,
                interleaved,
                cfg,
                stream,
            );
            if rc != 0 {
                return Err(format!("spark_plug_rope_mrope_2d_bf16 failed rc={}", rc));
            }
            return Ok(());
        }
        // Legacy .so fallback for contiguous [T, 3] without deltas via spark_plug_rope_multi_bf16
        if layout_mode == 0 && interleaved == 0 && pos_deltas.is_null() {
            if let Some(f_multi) = self.rope_multi_bf16 {
                let rc_q = f_multi(
                    q,
                    positions,
                    0,
                    t as i32,
                    num_q_heads as i32,
                    head_dim as i32,
                    cfg,
                    stream,
                );
                if rc_q != 0 {
                    return Err(format!("spark_plug_rope_multi_bf16(q) fallback failed rc={}", rc_q));
                }
                if !k_opt.is_null() && num_kv_heads > 0 {
                    let rc_k = f_multi(
                        k_opt,
                        positions,
                        0,
                        t as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        cfg,
                        stream,
                    );
                    if rc_k != 0 {
                        return Err(format!("spark_plug_rope_multi_bf16(k) fallback failed rc={}", rc_k));
                    }
                }
                return Ok(());
            }
        }
        Err("spark_plug_rope_mrope_2d_bf16 missing in kernel library".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scatter_inputs_embeds_bf16(
        &self,
        dst_x: *mut c_void,
        src_mm_embeds: *const c_void,
        dst_indices: *const i32,
        src_indices: *const i32,
        count: usize,
        hidden_size: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.scatter_inputs_embeds_bf16 else {
            return Err("spark_plug_scatter_inputs_embeds_bf16 missing in kernel library".into());
        };
        let rc = f(
            dst_x,
            src_mm_embeds,
            dst_indices,
            src_indices,
            count as i32,
            hidden_size as i32,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_scatter_inputs_embeds_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    // M6.1 Checked wrappers for device selection, streams, events & P2P/NVLS (#216, #219, #220)

    pub fn set_device(&self, device_id: i32) -> Result<(), String> {
        let Some(f) = self.cuda_set_device else {
            return Err("spark_plug_cuda_set_device symbol not present in kernel library".into());
        };
        let rc = unsafe { f(device_id) };
        if rc != 0 {
            return Err(format!("spark_plug_cuda_set_device({}) failed rc={}", device_id, rc));
        }
        Ok(())
    }

    pub fn get_device_count(&self) -> Result<usize, String> {
        let Some(f) = self.cuda_get_device_count else {
            return Err("spark_plug_cuda_get_device_count symbol not present in kernel library".into());
        };
        let mut count: i32 = 0;
        let rc = unsafe { f(&mut count) };
        if rc != 0 {
            return Err(format!("spark_plug_cuda_get_device_count failed rc={}", rc));
        }
        Ok(count.max(0) as usize)
    }

    pub fn get_device(&self) -> Result<i32, String> {
        let Some(f) = self.cuda_get_device else {
            return Err("spark_plug_cuda_get_device symbol not present in kernel library".into());
        };
        let mut dev: i32 = 0;
        let rc = unsafe { f(&mut dev) };
        if rc != 0 {
            return Err(format!("spark_plug_cuda_get_device failed rc={}", rc));
        }
        Ok(dev)
    }

    pub fn stream_create(&self) -> Result<*mut c_void, String> {
        let mut stream: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.cuda_stream_create)(&mut stream) };
        if rc != 0 {
            return Err(format!("spark_plug_cuda_stream_create failed rc={}", rc));
        }
        Ok(stream)
    }

    pub unsafe fn stream_destroy(&self, stream: *mut c_void) -> Result<(), String> {
        if stream.is_null() {
            return Ok(());
        }
        let rc = (self.cuda_stream_destroy)(stream);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_stream_destroy failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn stream_sync(&self, stream: *mut c_void) -> Result<(), String> {
        let rc = (self.cuda_stream_sync)(stream);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_stream_sync failed rc={}", rc));
        }
        Ok(())
    }

    pub fn event_create(&self, disable_timing: bool) -> Result<*mut c_void, String> {
        let Some(f) = self.cuda_event_create else {
            return Err("spark_plug_cuda_event_create symbol not present in kernel library".into());
        };
        let mut ev: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { f(&mut ev, i32::from(disable_timing)) };
        if rc != 0 || ev.is_null() {
            return Err(format!("spark_plug_cuda_event_create failed rc={}", rc));
        }
        Ok(ev)
    }

    pub unsafe fn event_record(&self, event: *mut c_void, stream: *mut c_void) -> Result<(), String> {
        let Some(f) = self.cuda_event_record else {
            return Err("spark_plug_cuda_event_record symbol not present in kernel library".into());
        };
        let rc = f(event, stream);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_event_record failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn event_sync(&self, event: *mut c_void) -> Result<(), String> {
        let Some(f) = self.cuda_event_sync else {
            return Err("spark_plug_cuda_event_sync symbol not present in kernel library".into());
        };
        let rc = f(event);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_event_sync failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn stream_wait_event(&self, stream: *mut c_void, event: *mut c_void) -> Result<(), String> {
        let Some(f) = self.cuda_stream_wait_event else {
            return Err("spark_plug_cuda_stream_wait_event symbol not present in kernel library".into());
        };
        let rc = f(stream, event);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_stream_wait_event failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn event_destroy(&self, event: *mut c_void) -> Result<(), String> {
        if event.is_null() {
            return Ok(());
        }
        let Some(f) = self.cuda_event_destroy else {
            return Err("spark_plug_cuda_event_destroy symbol not present in kernel library".into());
        };
        let rc = f(event);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_event_destroy failed rc={}", rc));
        }
        Ok(())
    }

    pub fn device_can_access_peer(&self, device: i32, peer_device: i32) -> Result<bool, String> {
        let Some(f) = self.cuda_device_can_access_peer else {
            return Err("spark_plug_cuda_device_can_access_peer symbol not present in kernel library".into());
        };
        let mut can: i32 = 0;
        let rc = unsafe { f(device, peer_device, &mut can) };
        if rc != 0 {
            return Err(format!(
                "spark_plug_cuda_device_can_access_peer({}, {}) failed rc={}",
                device, peer_device, rc
            ));
        }
        Ok(can != 0)
    }

    pub fn device_enable_peer_access(&self, peer_device: i32) -> Result<(), String> {
        let Some(f) = self.cuda_device_enable_peer_access else {
            return Err("spark_plug_cuda_device_enable_peer_access symbol not present in kernel library".into());
        };
        let rc = unsafe { f(peer_device) };
        if rc != 0 {
            return Err(format!(
                "spark_plug_cuda_device_enable_peer_access({}) failed rc={}",
                peer_device, rc
            ));
        }
        Ok(())
    }

    pub unsafe fn ipc_get_mem_handle(&self, dev_ptr: *mut c_void) -> Result<[u8; 64], String> {
        let Some(f) = self.cuda_ipc_get_mem_handle else {
            return Err("spark_plug_cuda_ipc_get_mem_handle symbol not present in kernel library".into());
        };
        let mut handle = [0u8; 64];
        let rc = f(dev_ptr, handle.as_mut_ptr() as *mut c_void);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_ipc_get_mem_handle failed rc={}", rc));
        }
        Ok(handle)
    }

    pub unsafe fn ipc_open_mem_handle(&self, handle: &[u8; 64]) -> Result<*mut c_void, String> {
        let Some(f) = self.cuda_ipc_open_mem_handle else {
            return Err("spark_plug_cuda_ipc_open_mem_handle symbol not present in kernel library".into());
        };
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = f(handle.as_ptr() as *const c_void, &mut ptr);
        if rc != 0 || ptr.is_null() {
            return Err(format!("spark_plug_cuda_ipc_open_mem_handle failed rc={}", rc));
        }
        Ok(ptr)
    }

    pub unsafe fn ipc_close_mem_handle(&self, dev_ptr: *mut c_void) -> Result<(), String> {
        if dev_ptr.is_null() {
            return Ok(());
        }
        let Some(f) = self.cuda_ipc_close_mem_handle else {
            return Err("spark_plug_cuda_ipc_close_mem_handle symbol not present in kernel library".into());
        };
        let rc = f(dev_ptr);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_ipc_close_mem_handle failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn p2p_allreduce_1stage_bf16(
        &self,
        desc: &P2pAllReduceDescGpu,
        out_bf16: *mut c_void,
        num_elems: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.p2p_allreduce_1stage_bf16 else {
            return Err("spark_plug_p2p_allreduce_1stage_bf16 symbol not present in kernel library".into());
        };
        let rc = f(desc, out_bf16, num_elems, stream);
        if rc != 0 {
            return Err(format!("spark_plug_p2p_allreduce_1stage_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn p2p_allreduce_2stage_bf16(
        &self,
        desc: &P2pAllReduceDescGpu,
        out_bf16: *mut c_void,
        num_elems: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.p2p_allreduce_2stage_bf16 else {
            return Err("spark_plug_p2p_allreduce_2stage_bf16 symbol not present in kernel library".into());
        };
        let rc = f(desc, out_bf16, num_elems, stream);
        if rc != 0 {
            return Err(format!("spark_plug_p2p_allreduce_2stage_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn p2p_allreduce_f32(
        &self,
        desc: &P2pAllReduceDescGpu,
        out_f32: *mut f32,
        num_elems: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.p2p_allreduce_f32 else {
            return Err("spark_plug_p2p_allreduce_f32 symbol not present in kernel library".into());
        };
        let rc = f(desc, out_f32, num_elems, stream);
        if rc != 0 {
            return Err(format!("spark_plug_p2p_allreduce_f32 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn nvls_allreduce_bf16(
        &self,
        mc_rd_ptr: *const c_void,
        mc_wr_ptr: *mut c_void,
        num_elems: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.nvls_allreduce_bf16 else {
            return Err("spark_plug_nvls_allreduce_bf16 symbol not present in kernel library".into());
        };
        let rc = f(mc_rd_ptr, mc_wr_ptr, num_elems, stream);
        if rc != 0 {
            return Err(format!("spark_plug_nvls_allreduce_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn cuda_malloc_raw(&self, bytes: usize) -> Result<*mut c_void, String> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = (self.cuda_malloc)(&mut ptr, bytes.max(16));
        if rc != 0 || ptr.is_null() {
            return Err(format!("spark_plug_cuda_malloc({}) failed rc={}", bytes, rc));
        }
        Ok(ptr)
    }

    pub unsafe fn cuda_free_raw(&self, ptr: *mut c_void) -> Result<(), String> {
        if ptr.is_null() {
            return Ok(());
        }
        let rc = (self.cuda_free)(ptr);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_free failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn cuda_h2d_raw(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = (self.cuda_h2d)(dst, src, bytes, stream);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_h2d({}) failed rc={}", bytes, rc));
        }
        Ok(())
    }

    pub unsafe fn cuda_d2h_raw(
        &self,
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = (self.cuda_d2h)(dst, src, bytes, stream);
        if rc != 0 {
            return Err(format!("spark_plug_cuda_d2h({}) failed rc={}", bytes, rc));
        }
        Ok(())
    }

    pub fn cuda_sync_device(&self) -> Result<(), String> {
        let rc = unsafe { (self.cuda_sync)() };
        if rc != 0 {
            return Err(format!("spark_plug_cuda_sync failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn lora_ensure_scratch(
        &self,
        max_tokens: i32,
        max_rank: i32,
        top_k: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.lora_ensure_scratch else {
            return Err("spark_plug_lora_ensure_scratch symbol not present in kernel library".into());
        };
        let rc = f(max_tokens, max_rank, top_k, stream);
        if rc != 0 {
            return Err(format!("spark_plug_lora_ensure_scratch failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn punica_bgmv_shrink_bf16(
        &self,
        x_bf16: *const c_void,
        a_ptrs: *const *const c_void,
        desc: &PunicaBatchDescGpu,
        tmp_f32: *mut f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.punica_bgmv_shrink_bf16 else {
            return Err("spark_plug_punica_bgmv_shrink_bf16 symbol not present in kernel library".into());
        };
        let rc = f(x_bf16, a_ptrs, desc as *const PunicaBatchDescGpu, tmp_f32, stream);
        if rc != 0 {
            return Err(format!("spark_plug_punica_bgmv_shrink_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn punica_bgmv_expand_bf16(
        &self,
        tmp_f32: *const f32,
        b_ptrs: *const *const c_void,
        desc: &PunicaBatchDescGpu,
        y_inout_bf16: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.punica_bgmv_expand_bf16 else {
            return Err("spark_plug_punica_bgmv_expand_bf16 symbol not present in kernel library".into());
        };
        let rc = f(tmp_f32, b_ptrs, desc as *const PunicaBatchDescGpu, y_inout_bf16, stream);
        if rc != 0 {
            return Err(format!("spark_plug_punica_bgmv_expand_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn punica_sgmv_shrink_bf16(
        &self,
        x_bf16: *const c_void,
        a_ptrs: *const *const c_void,
        desc: &PunicaBatchDescGpu,
        tmp_f32: *mut f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.punica_sgmv_shrink_bf16 else {
            return Err("spark_plug_punica_sgmv_shrink_bf16 symbol not present in kernel library".into());
        };
        let rc = f(x_bf16, a_ptrs, desc as *const PunicaBatchDescGpu, tmp_f32, stream);
        if rc != 0 {
            return Err(format!("spark_plug_punica_sgmv_shrink_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn punica_sgmv_expand_bf16(
        &self,
        tmp_f32: *const f32,
        b_ptrs: *const *const c_void,
        desc: &PunicaBatchDescGpu,
        y_inout_bf16: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.punica_sgmv_expand_bf16 else {
            return Err("spark_plug_punica_sgmv_expand_bf16 symbol not present in kernel library".into());
        };
        let rc = f(tmp_f32, b_ptrs, desc as *const PunicaBatchDescGpu, y_inout_bf16, stream);
        if rc != 0 {
            return Err(format!("spark_plug_punica_sgmv_expand_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn moe_lora_shrink_bf16(
        &self,
        x_bf16: *const c_void,
        a_ptrs: *const *const c_void,
        desc: &PunicaBatchDescGpu,
        tmp_f32: *mut f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_lora_shrink_bf16 else {
            return Err("spark_plug_moe_lora_shrink_bf16 symbol not present in kernel library".into());
        };
        let rc = f(x_bf16, a_ptrs, desc as *const PunicaBatchDescGpu, tmp_f32, stream);
        if rc != 0 {
            return Err(format!("spark_plug_moe_lora_shrink_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn moe_lora_expand_bf16(
        &self,
        tmp_f32: *const f32,
        b_ptrs: *const *const c_void,
        desc: &PunicaBatchDescGpu,
        y_inout_bf16: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_lora_expand_bf16 else {
            return Err("spark_plug_moe_lora_expand_bf16 symbol not present in kernel library".into());
        };
        let rc = f(tmp_f32, b_ptrs, desc as *const PunicaBatchDescGpu, y_inout_bf16, stream);
        if rc != 0 {
            return Err(format!("spark_plug_moe_lora_expand_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn lora_embed_add_bf16(
        &self,
        token_ids: *const i32,
        embed_a_ptrs: *const *const c_void,
        embed_b_ptrs: *const *const c_void,
        desc: &PunicaBatchDescGpu,
        hidden_inout_bf16: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.lora_embed_add_bf16 else {
            return Err("spark_plug_lora_embed_add_bf16 symbol not present in kernel library".into());
        };
        let rc = f(
            token_ids,
            embed_a_ptrs,
            embed_b_ptrs,
            desc as *const PunicaBatchDescGpu,
            hidden_inout_bf16,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_lora_embed_add_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn dora_scale_out_bf16(
        &self,
        y_inout_bf16: *mut c_void,
        dora_scale_ptrs: *const *const f32,
        token_lora_slots: *const i32,
        num_tokens: i32,
        out_dim: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.dora_scale_out_bf16 else {
            return Err("spark_plug_dora_scale_out_bf16 symbol not present in kernel library".into());
        };
        let rc = f(y_inout_bf16, dora_scale_ptrs, token_lora_slots, num_tokens, out_dim, stream);
        if rc != 0 {
            return Err(format!("spark_plug_dora_scale_out_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_w13_raw_bf16(
        &self,
        w13: *const c_void,
        w13_sc: *const c_void,
        w13_amax_opt: *const f32,
        x_bf16: *const c_void,
        topk_ids: *const i32,
        inter_raw_bf16: *mut c_void,
        params: &MoeGroupedParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_w13_raw_bf16 else {
            return Err("spark_plug_moe_w13_raw_bf16 symbol not present in kernel library".into());
        };
        let rc = f(w13, w13_sc, w13_amax_opt, x_bf16, topk_ids, inter_raw_bf16, params, stream);
        if rc != 0 {
            return Err(format!("spark_plug_moe_w13_raw_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn moe_act_bf16(
        &self,
        inter_raw_bf16: *const c_void,
        inter_out_bf16: *mut c_void,
        params: &MoeGroupedParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_act_bf16 else {
            return Err("spark_plug_moe_act_bf16 symbol not present in kernel library".into());
        };
        let rc = f(inter_raw_bf16, inter_out_bf16, params, stream);
        if rc != 0 {
            return Err(format!("spark_plug_moe_act_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_w2_accum_bf16(
        &self,
        w2: *const c_void,
        w2_sc: *const c_void,
        w2_amax_opt: *const f32,
        inter_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const f32,
        out_bf16: *mut c_void,
        params: &MoeGroupedParamsGpu,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_w2_accum_bf16 else {
            return Err("spark_plug_moe_w2_accum_bf16 symbol not present in kernel library".into());
        };
        let rc = f(
            w2,
            w2_sc,
            w2_amax_opt,
            inter_bf16,
            topk_ids,
            topk_weights,
            out_bf16,
            params,
            stream,
        );
        if rc != 0 {
            return Err(format!("spark_plug_moe_w2_accum_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn moe_weighted_reduce_bf16(
        &self,
        unreduced_bf16: *const c_void,
        topk_weights: *const f32,
        out_bf16: *mut c_void,
        t: i32,
        top_k: i32,
        hidden_size: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.moe_weighted_reduce_bf16 else {
            return Err("spark_plug_moe_weighted_reduce_bf16 symbol not present in kernel library".into());
        };
        let rc = f(unreduced_bf16, topk_weights, out_bf16, t, top_k, hidden_size, stream);
        if rc != 0 {
            return Err(format!("spark_plug_moe_weighted_reduce_bf16 failed rc={}", rc));
        }
        Ok(())
    }

    pub unsafe fn controller_pair_norm_bf16_batch(
        &self,
        dest: *const f32,
        msg: *const f32,
        pair_scratch: *mut c_void,
        t: i32,
        h: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.controller_pair_norm_bf16_batch else {
            return Err(
                "spark_plug_controller_pair_norm_bf16_batch symbol not present in kernel library".into(),
            );
        };
        let rc = f(dest, msg, pair_scratch, t, h, eps, stream);
        if rc != 0 {
            return Err(format!("spark_plug_controller_pair_norm_bf16_batch failed rc={}", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn controller_apply_gates_norm_bf16_batch(
        &self,
        dest: *const f32,
        msg: *const f32,
        gain_bf16: *const c_void,
        forget_bf16: *const c_void,
        norm_w: *const c_void,
        pair_scratch: *mut c_void,
        out_bf16: *mut c_void,
        t: i32,
        h: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let Some(f) = self.controller_apply_gates_norm_bf16_batch else {
            return Err(
                "spark_plug_controller_apply_gates_norm_bf16_batch symbol not present in kernel library"
                    .into(),
            );
        };
        let rc = f(
            dest,
            msg,
            gain_bf16,
            forget_bf16,
            norm_w,
            pair_scratch,
            out_bf16,
            t,
            h,
            eps,
            stream,
        );
        if rc != 0 {
            return Err(format!(
                "spark_plug_controller_apply_gates_norm_bf16_batch failed rc={}",
                rc
            ));
        }
        Ok(())
    }
}

/// Page-locked pinned host buffer backed by `spark_plug_cuda_host_alloc` with automatic
/// pageable fallback when `cuda_host_alloc` is unavailable (#65, #92, #159).
#[cfg(feature = "native")]
pub struct PinnedHostBuf {
    lib: Arc<KernelLibrary>,
    ptr: *mut c_void,
    bytes: usize,
    is_pinned: bool,
    fallback: Vec<u8>,
}

#[cfg(feature = "native")]
unsafe impl Send for PinnedHostBuf {}

#[cfg(feature = "native")]
impl PinnedHostBuf {
    pub fn alloc(lib: Arc<KernelLibrary>, bytes: usize) -> Self {
        let cap = bytes.max(16);
        if lib.cuda_host_alloc.is_some() {
            if let Ok(ptr) = unsafe { lib.host_alloc(cap) } {
                return Self {
                    lib,
                    ptr,
                    bytes: cap,
                    is_pinned: true,
                    fallback: Vec::new(),
                };
            }
        }
        let mut fallback = vec![0u8; cap];
        let ptr = fallback.as_mut_ptr() as *mut c_void;
        Self {
            lib,
            ptr,
            bytes: cap,
            is_pinned: false,
            fallback,
        }
    }

    pub fn ensure_capacity(&mut self, bytes: usize) {
        if bytes <= self.bytes {
            return;
        }
        let new_cap = bytes.next_power_of_two().max(bytes);
        if self.is_pinned {
            unsafe {
                let _ = self.lib.host_free(self.ptr);
            }
            if let Ok(ptr) = unsafe { self.lib.host_alloc(new_cap) } {
                self.ptr = ptr;
                self.bytes = new_cap;
                return;
            }
            self.is_pinned = false;
        }
        self.fallback.resize(new_cap, 0);
        self.ptr = self.fallback.as_mut_ptr() as *mut c_void;
        self.bytes = new_cap;
    }

    pub fn capacity(&self) -> usize {
        self.bytes
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    pub unsafe fn as_slice(&self, len: usize) -> &[u8] {
        let n = len.min(self.bytes);
        std::slice::from_raw_parts(self.ptr as *const u8, n)
    }

    pub unsafe fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        let n = len.min(self.bytes);
        std::slice::from_raw_parts_mut(self.ptr as *mut u8, n)
    }

    pub fn copy_from_slice(&mut self, src: &[u8]) {
        self.ensure_capacity(src.len());
        if !src.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.ptr as *mut u8,
                    src.len(),
                );
            }
        }
    }
}

#[cfg(feature = "native")]
impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if self.is_pinned && !self.ptr.is_null() {
            unsafe {
                let _ = self.lib.host_free(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[cfg(feature = "native")]
pub struct DynamicNvtx {
    _nvtx_lib: Option<libloading::Library>,
    _cudart_lib: Option<libloading::Library>,
    pub range_push_a: Option<NvtxRangePushAFn>,
    pub range_pop: Option<NvtxRangePopFn>,
    pub mark_a: Option<NvtxMarkAFn>,
    pub cuda_profiler_start: Option<CudaProfilerStartFn>,
    pub cuda_profiler_stop: Option<CudaProfilerStopFn>,
}

#[cfg(feature = "native")]
unsafe impl Send for DynamicNvtx {}
#[cfg(feature = "native")]
unsafe impl Sync for DynamicNvtx {}

#[cfg(feature = "native")]
impl Default for DynamicNvtx {
    fn default() -> Self {
        Self::try_load()
    }
}

#[cfg(feature = "native")]
impl DynamicNvtx {
    pub fn from_empty() -> Self {
        Self {
            _nvtx_lib: None,
            _cudart_lib: None,
            range_push_a: None,
            range_pop: None,
            mark_a: None,
            cuda_profiler_start: None,
            cuda_profiler_stop: None,
        }
    }

    pub fn try_load() -> Self {
        let mut out = Self::from_empty();
        for cand in [
            "libnvToolsExt.so",
            "libnvToolsExt.so.1",
            "/usr/local/cuda/lib64/libnvToolsExt.so",
        ] {
            if let Ok(lib) = unsafe { libloading::Library::new(cand) } {
                unsafe {
                    out.range_push_a = lib
                        .get::<NvtxRangePushAFn>(b"nvtxRangePushA\0")
                        .ok()
                        .map(|s| *s);
                    out.range_pop = lib.get::<NvtxRangePopFn>(b"nvtxRangePop\0").ok().map(|s| *s);
                    out.mark_a = lib.get::<NvtxMarkAFn>(b"nvtxMarkA\0").ok().map(|s| *s);
                }
                if out.range_push_a.is_some() || out.range_pop.is_some() || out.mark_a.is_some() {
                    out._nvtx_lib = Some(lib);
                    break;
                }
            }
        }
        for cand in [
            "libcudart.so",
            "libcudart.so.12",
            "/usr/local/cuda/lib64/libcudart.so",
        ] {
            if let Ok(lib) = unsafe { libloading::Library::new(cand) } {
                unsafe {
                    out.cuda_profiler_start = lib
                        .get::<CudaProfilerStartFn>(b"cudaProfilerStart\0")
                        .ok()
                        .map(|s| *s);
                    out.cuda_profiler_stop = lib
                        .get::<CudaProfilerStopFn>(b"cudaProfilerStop\0")
                        .ok()
                        .map(|s| *s);
                }
                if out.cuda_profiler_start.is_some() || out.cuda_profiler_stop.is_some() {
                    out._cudart_lib = Some(lib);
                    break;
                }
            }
        }
        out
    }

    /// Probe an already-loaded kernel library for optional NVTX/CUDA profiler symbols,
    /// falling back to system `libnvToolsExt.so` / `libcudart.so` when missing.
    pub unsafe fn load_with_fallback(kernel_lib: &libloading::Library) -> Self {
        let mut out = Self::try_load();
        if out.range_push_a.is_none() {
            out.range_push_a = kernel_lib
                .get::<NvtxRangePushAFn>(b"spark_plug_nvtx_range_push\0")
                .ok()
                .or_else(|| kernel_lib.get::<NvtxRangePushAFn>(b"nvtxRangePushA\0").ok())
                .map(|s| *s);
        }
        if out.range_pop.is_none() {
            out.range_pop = kernel_lib
                .get::<NvtxRangePopFn>(b"spark_plug_nvtx_range_pop\0")
                .ok()
                .or_else(|| kernel_lib.get::<NvtxRangePopFn>(b"nvtxRangePop\0").ok())
                .map(|s| *s);
        }
        if out.mark_a.is_none() {
            out.mark_a = kernel_lib
                .get::<NvtxMarkAFn>(b"spark_plug_nvtx_mark\0")
                .ok()
                .or_else(|| kernel_lib.get::<NvtxMarkAFn>(b"nvtxMarkA\0").ok())
                .map(|s| *s);
        }
        if out.cuda_profiler_start.is_none() {
            out.cuda_profiler_start = kernel_lib
                .get::<CudaProfilerStartFn>(b"cudaProfilerStart\0")
                .ok()
                .map(|s| *s);
        }
        if out.cuda_profiler_stop.is_none() {
            out.cuda_profiler_stop = kernel_lib
                .get::<CudaProfilerStopFn>(b"cudaProfilerStop\0")
                .ok()
                .map(|s| *s);
        }
        out
    }

    pub fn has_nvtx(&self) -> bool {
        self.range_push_a.is_some() && self.range_pop.is_some()
    }

    pub fn has_cuda_profiler(&self) -> bool {
        self.cuda_profiler_start.is_some() && self.cuda_profiler_stop.is_some()
    }

    fn to_cstring_sanitized(name: &str) -> CString {
        if !name.as_bytes().contains(&0) {
            CString::new(name).unwrap_or_else(|_| CString::new("nvtx").unwrap())
        } else {
            let cleaned: String = name.chars().map(|c| if c == '\0' { '_' } else { c }).collect();
            CString::new(cleaned).unwrap_or_else(|_| CString::new("nvtx").unwrap())
        }
    }

    pub fn nvtx_range_push(&self, name: &str) {
        if let Some(f) = self.range_push_a {
            let cstr = Self::to_cstring_sanitized(name);
            unsafe {
                let _ = f(cstr.as_ptr());
            }
        }
    }

    pub fn nvtx_range_pop(&self) {
        if let Some(f) = self.range_pop {
            unsafe {
                let _ = f();
            }
        }
    }

    pub fn nvtx_mark(&self, name: &str) {
        if let Some(f) = self.mark_a {
            let cstr = Self::to_cstring_sanitized(name);
            unsafe {
                f(cstr.as_ptr());
            }
        }
    }

    pub fn cuda_profiler_start(&self) -> i32 {
        if let Some(f) = self.cuda_profiler_start {
            unsafe { f() }
        } else {
            0
        }
    }

    pub fn cuda_profiler_stop(&self) -> i32 {
        if let Some(f) = self.cuda_profiler_stop {
            unsafe { f() }
        } else {
            0
        }
    }
}

#[cfg(not(feature = "native"))]
pub struct KernelLibrary;

#[cfg(not(feature = "native"))]
impl KernelLibrary {
    pub unsafe fn load(_path: &Path) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Err("KernelLibrary requires `--features native` (or `--features cuda`)".into())
    }

    pub fn mem_get_info(&self) -> Result<(usize, usize), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn host_alloc(&self, _bytes: usize) -> Result<*mut c_void, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn host_free(&self, _ptr: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn h2d_async(
        &self,
        _dst: *mut c_void,
        _src: *const c_void,
        _bytes: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn d2h_async(
        &self,
        _dst: *mut c_void,
        _src: *const c_void,
        _bytes: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn ensure_paged_gqa_scratch(
        &self,
        _max_batch: usize,
        _num_q_heads: usize,
        _head_dim: usize,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn ensure_router_scratch(
        &self,
        _max_tokens: usize,
        _num_experts: usize,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_penalties_batch_bf16(
        &self,
        _logits: *mut c_void,
        _row_offsets: *const i32,
        _token_ids: *const i32,
        _output_counts: *const i32,
        _presence_penalties: *const f32,
        _frequency_penalties: *const f32,
        _repetition_penalties: *const f32,
        _batch_size: usize,
        _unpadded_vocab: usize,
        _vocab_stride: usize,
        _max_entries_per_row: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_logit_bias_batch_bf16(
        &self,
        _logits: *mut c_void,
        _row_offsets: *const i32,
        _bias_token_ids: *const i32,
        _bias_values: *const f32,
        _batch_size: usize,
        _unpadded_vocab: usize,
        _vocab_stride: usize,
        _max_entries_per_row: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_bitmask_clamp_batch_bf16(
        &self,
        _logits: *mut c_void,
        _bitmasks: *const u32,
        _mask_row_indices: *const i32,
        _batch_size: usize,
        _unpadded_vocab: usize,
        _vocab_stride: usize,
        _mask_words: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply_banned_tokens_batch_bf16(
        &self,
        _logits: *mut c_void,
        _row_offsets: *const i32,
        _banned_token_ids: *const i32,
        _batch_size: usize,
        _unpadded_vocab: usize,
        _vocab_stride: usize,
        _max_entries_per_row: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn sample_batch_bf16(
        &self,
        _logits: *const c_void,
        _params: *const SampleParamsGpu,
        _out_tokens: *mut i32,
        _batch_size: usize,
        _unpadded_vocab: usize,
        _vocab_stride: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn log_softmax_topk_bf16(
        &self,
        _logits: *const c_void,
        _row_indices: *const i32,
        _chosen_tokens: *const i32,
        _out_chosen_lp: *mut f32,
        _out_top_ids: *mut i32,
        _out_top_lps: *mut f32,
        _num_rows: usize,
        _unpadded_vocab: usize,
        _vocab_stride: usize,
        _top_k: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_fold_logits_argmax_batch_bf16(
        &self,
        _fold_weight: *const c_void,
        _fold_bias: *const c_void,
        _base_logits: *const c_void,
        _latent: *const c_void,
        _scratch_vals: *mut f32,
        _scratch_ids: *mut i32,
        _out_cur_tokens: *mut i32,
        _out_draft_tokens: *mut i32,
        _batch_size: usize,
        _vocab: usize,
        _rank: usize,
        _base_stride: usize,
        _base_step_offset: usize,
        _out_stride: usize,
        _out_step_offset: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_fold_logits_batch_bf16(
        &self,
        _fold_weight: *const c_void,
        _fold_bias: *const c_void,
        _base_logits: *const c_void,
        _latent: *const c_void,
        _out_logits: *mut c_void,
        _batch_size: usize,
        _vocab: usize,
        _rank: usize,
        _base_stride: usize,
        _base_step_offset: usize,
        _out_vocab_stride: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_capture_varlen_aux_bf16(
        &self,
        _aux0_varlen: *const c_void,
        _aux1_varlen: *const c_void,
        _aux2_varlen: *const c_void,
        _aux3_varlen: *const c_void,
        _seq_starts: *const i32,
        _seq_slot_ids: *const i32,
        _aux0_slots: *mut c_void,
        _aux1_slots: *mut c_void,
        _aux2_slots: *mut c_void,
        _aux3_slots: *mut c_void,
        _num_seqs: usize,
        _hidden_size: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_mix_norm_slotted_bf16(
        &self,
        _aux0_slots: *const c_void,
        _aux1_slots: *const c_void,
        _aux2_slots: *const c_void,
        _aux3_slots: *const c_void,
        _slot_ids: *const i32,
        _w0: f32,
        _w1: f32,
        _w2: f32,
        _w3: f32,
        _norm_w: *const c_void,
        _out: *mut c_void,
        _batch_size: usize,
        _hidden_size: usize,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_build_block_embed_bf16(
        &self,
        _embed_table: *const c_void,
        _embed_norm_w: *const c_void,
        _mask_embed: *const c_void,
        _d_last_tokens: *const i32,
        _out_x: *mut c_void,
        _batch_size: usize,
        _block_size: usize,
        _hidden_size: usize,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_head_norm_rope_block_dev_bf16(
        &self,
        _x: *mut c_void,
        _w: *const c_void,
        _d_ctx_pos: *const i32,
        _batch_size: usize,
        _block_size: usize,
        _num_heads: usize,
        _head_dim: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_head_norm_rope_varlen_bf16(
        &self,
        _x: *mut c_void,
        _w: *const c_void,
        _d_token_pos: *const i32,
        _t_total: usize,
        _num_heads: usize,
        _head_dim: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_block_attn_batch_bf16(
        &self,
        _q: *const c_void,
        _k_cache: *const c_void,
        _v_cache: *const c_void,
        _k_blk: *const c_void,
        _v_blk: *const c_void,
        _block_tables: *const i32,
        _d_ctx_lens: *const i32,
        _d_slot_ids: *const i32,
        _out: *mut c_void,
        _splitk_o: *mut f32,
        _splitk_m: *mut f32,
        _splitk_l: *mut f32,
        _batch_size: usize,
        _max_blocks_per_seq: usize,
        _blk_len: usize,
        _num_q_heads: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
        _kv_block_tokens: usize,
        _swa_window: usize,
        _num_splits: usize,
        _scale: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn dspark_pack_draft_h_bf16(
        &self,
        _draft_h: *const c_void,
        _draft_h_packed: *mut c_void,
        _batch_size: usize,
        _block_size: usize,
        _hidden_size: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dspark_prep_rnn_in_batch_bf16(
        &self,
        _rnn_state: *const c_void,
        _markov_w1: *const c_void,
        _d_cur_tokens: *const i32,
        _draft_h_packed: *const c_void,
        _f_rnn: *const c_void,
        _rnn_in: *mut c_void,
        _batch_size: usize,
        _draft_k: usize,
        _step: usize,
        _tok_stride: usize,
        _rank: usize,
        _hidden_size: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn dspark_markov_gate_batch_bf16(
        &self,
        _raw: *const c_void,
        _bias: *const c_void,
        _state: *mut c_void,
        _latent: *mut c_void,
        _batch_size: usize,
        _rank: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn loopcd_contrast_batch_bf16(
        &self,
        _logits_p3: *mut c_void,
        _logits_p1: *const c_void,
        _apply_flags: *const i32,
        _omega_max_rows: *const f32,
        _num_rows: usize,
        _unpadded_vocab: usize,
        _vocab_stride: usize,
        _protect_from_id: usize,
        _omega_max: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sample_warp_batch_bf16(
        &self,
        _logits: *mut c_void,
        _params: *const SampleParamsGpu,
        _out_tokens: *mut i32,
        _out_z_max: *mut f32,
        _out_log_z: *mut f32,
        _out_best_idx: *mut i32,
        _num_rows: usize,
        _unpadded_vocab: usize,
        _vocab_stride: usize,
        _out_stride: usize,
        _out_offset: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn spec_reject_verify_batch_bf16(
        &self,
        _target_logits: *const c_void,
        _target_params: *const SampleParamsGpu,
        _target_z_max: *const f32,
        _target_log_z: *const f32,
        _target_best_idx: *const i32,
        _draft_logits: *const c_void,
        _draft_params: *const SampleParamsGpu,
        _draft_z_max: *const f32,
        _draft_log_z: *const f32,
        _draft_tokens: *const i32,
        _seqs: *const SpecVerifySeqGpu,
        _out_accepted_counts: *mut i32,
        _out_committed_tokens: *mut i32,
        _batch_size: usize,
        _max_draft_k: usize,
        _unpadded_vocab: usize,
        _target_vocab_stride: usize,
        _draft_vocab_stride: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pack_verify_tokens_batch(
        &self,
        _input_tokens: *const i32,
        _draft_tokens: *const i32,
        _draft_lens: *const i32,
        _verify_row_starts: *const i32,
        _out_verify_tokens: *mut i32,
        _batch_size: usize,
        _max_draft_k: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn snapshot_slots_conv_bf16(
        &self,
        _src_multi_conv: *const c_void,
        _dst_snap_conv: *mut c_void,
        _slot_ids: *const i32,
        _batch_size: usize,
        _bytes_per_slot: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn restore_slots_conv_bf16(
        &self,
        _dst_multi_conv: *mut c_void,
        _src_snap_conv: *const c_void,
        _slot_ids: *const i32,
        _batch_size: usize,
        _bytes_per_slot: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn device_info(&self) -> Result<GpuArchInfo, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn device_info_or_default(&self) -> GpuArchInfo {
        GpuArchInfo::from_sm(8, 0, 0, 49152)
    }

    pub unsafe fn swizzle_scales_nvfp4(
        &self,
        _src_linear: *const c_void,
        _dst_swizzled: *mut c_void,
        _num_experts: usize,
        _rows: usize,
        _k_blocks: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn swizzle_scales_mxfp8(
        &self,
        _src_linear: *const c_void,
        _dst_swizzled: *mut c_void,
        _num_experts: usize,
        _rows: usize,
        _k_blocks: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn ensure_paged_gqa_varlen_scratch(
        &self,
        _max_seqs: usize,
        _max_batched_tokens: usize,
        _num_q_heads: usize,
        _head_dim: usize,
        _max_splits: usize,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn paged_gqa_rel_prefill_tc_bf16(
        &self,
        _q: *const c_void,
        _k_cache: *const c_void,
        _v_cache: *const c_void,
        _block_tables: *const i32,
        _seq_starts: *const i32,
        _kv_lens: *const i32,
        _slot_ids: *const i32,
        _r: *const c_void,
        _rel_proj: *const c_void,
        _rel_bias: *const f32,
        _sink_logits: *const f32,
        _out: *mut c_void,
        _k_scales: *const f32,
        _v_scales: *const f32,
        _params: &AttnParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fa4_rel_varlen(
        &self,
        _q: *const c_void,
        _k_cache: *const c_void,
        _v_cache: *const c_void,
        _block_tables: *const i32,
        _seq_starts: *const i32,
        _kv_lens: *const i32,
        _slot_ids: *const i32,
        _r: *const c_void,
        _rel_proj: *const c_void,
        _rel_bias: *const f32,
        _sink_logits: *const f32,
        _out: *mut c_void,
        _k_scales: *const f32,
        _v_scales: *const f32,
        _params: &AttnParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flashinfer_paged_prefill_bf16(
        &self,
        _q: *const c_void,
        _k_cache: *const c_void,
        _v_cache: *const c_void,
        _qo_indptr: *const i32,
        _kv_indptr: *const i32,
        _kv_indices: *const i32,
        _kv_last_page_len: *const i32,
        _sink_logits: *const f32,
        _out: *mut c_void,
        _out_lse: *mut f32,
        _k_scales: *const f32,
        _v_scales: *const f32,
        _params: &AttnParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flashinfer_paged_decode_bf16(
        &self,
        _q: *const c_void,
        _k_cache: *const c_void,
        _v_cache: *const c_void,
        _kv_indptr: *const i32,
        _kv_indices: *const i32,
        _kv_last_page_len: *const i32,
        _sink_logits: *const f32,
        _out: *mut c_void,
        _out_lse: *mut f32,
        _k_scales: *const f32,
        _v_scales: *const f32,
        _params: &AttnParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flashinfer_paged_decode_slotted_bf16(
        &self,
        _q: *const c_void,
        _k_cache: *const c_void,
        _v_cache: *const c_void,
        _block_tables: *const i32,
        _positions: *const i32,
        _slot_ids: *const i32,
        _rel_bias: *const f32,
        _sink_logits: *const f32,
        _out: *mut c_void,
        _k_scales: *const f32,
        _v_scales: *const f32,
        _params: &AttnParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flashinfer_cascade_merge_states_bf16(
        &self,
        _o_states: *const c_void,
        _lse_states: *const f32,
        _out: *mut c_void,
        _out_lse: *mut f32,
        _num_levels: usize,
        _t: usize,
        _num_q_heads: usize,
        _head_dim: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn norm_quant_fp8(
        &self,
        _x: *const c_void,
        _weight: *const c_void,
        _out_fp8: *mut c_void,
        _out_scales: *mut f32,
        _out_bf16_opt: *mut c_void,
        _t: usize,
        _h: usize,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn norm_quant_nvfp4(
        &self,
        _x: *const c_void,
        _weight: *const c_void,
        _out_u8: *mut u8,
        _out_block_scales: *mut c_void,
        _out_global_scales: *mut f32,
        _in_global_scale: f32,
        _t: usize,
        _h: usize,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn act_quant_fp8(
        &self,
        _gate: *const c_void,
        _up: *const c_void,
        _out_fp8: *mut c_void,
        _out_scales: *mut f32,
        _t: usize,
        _inter_size: usize,
        _act_mode: i32,
        _layout: i32,
        _gate_cap: f32,
        _up_cap: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn act_quant_nvfp4(
        &self,
        _gate: *const c_void,
        _up: *const c_void,
        _out_u8: *mut u8,
        _out_block_scales: *mut c_void,
        _out_global_scales: *mut f32,
        _in_global_scale: f32,
        _t: usize,
        _inter_size: usize,
        _act_mode: i32,
        _layout: i32,
        _gate_cap: f32,
        _up_cap: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_add_rms_norm_bf16(
        &self,
        _residual: *mut c_void,
        _addend: *const c_void,
        _weight: *const c_void,
        _out: *mut c_void,
        _t: usize,
        _h: usize,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_multi_bf16(
        &self,
        _x: *mut c_void,
        _positions: *const i32,
        _start_pos: i32,
        _t: usize,
        _num_heads: usize,
        _head_dim: usize,
        _cfg: &RopeConfigGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qk_norm_rope_multi_bf16(
        &self,
        _q: *mut c_void,
        _k: *mut c_void,
        _q_norm_w: *const c_void,
        _k_norm_w: *const c_void,
        _positions: *const i32,
        _start_pos: i32,
        _t: usize,
        _num_q_heads: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
        _eps: f32,
        _cfg: &RopeConfigGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_router_bf16(
        &self,
        _w_router: *const c_void,
        _x: *const c_void,
        _topk_ids: *mut i32,
        _topk_weights: *mut f32,
        _num_experts: usize,
        _hidden: usize,
        _top_k: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_expert_gemv_bf16(
        &self,
        _w_u8: *const u8,
        _w_scale_fp8: *const c_void,
        _w_amax: *const f32,
        _outer_denom: f32,
        _x_bf16: *const c_void,
        _out_bf16: *mut c_void,
        _expert_id: usize,
        _n: usize,
        _k: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn has_cublaslt_runtime(&self) -> bool {
        false
    }

    pub fn ensure_cublaslt_workspace(&self, _bytes: usize) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bf16_gemm_epilogue(
        &self,
        _a: *const c_void,
        _b: *const c_void,
        _bias_or_res: *const c_void,
        _d: *mut c_void,
        _m: usize,
        _n: usize,
        _k: usize,
        _epilogue_kind: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scaled_fp8_quant(
        &self,
        _x_bf16: *const c_void,
        _out_fp8: *mut c_void,
        _out_scales: *mut f32,
        _in_scale_opt: *const f32,
        _t: usize,
        _k: usize,
        _quant_mode: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scaled_fp4_quant(
        &self,
        _x_bf16: *const c_void,
        _out_u8: *mut u8,
        _out_block_scales: *mut c_void,
        _out_global_scales: *mut f32,
        _in_global_scale: f32,
        _t: usize,
        _k: usize,
        _swizzle_sf_atom: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scaled_mxfp8_quant(
        &self,
        _x_bf16: *const c_void,
        _out_fp8: *mut c_void,
        _out_block_scales: *mut u8,
        _t: usize,
        _k: usize,
        _swizzle_sf_atom: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn nvfp4_gemm_bf16(
        &self,
        _a_u8: *const u8,
        _a_sc: *const c_void,
        _a_global_sc: *const f32,
        _a_bf16: *const c_void,
        _b_u8: *const u8,
        _b_sc: *const c_void,
        _b_amax: *const f32,
        _b_denom: f32,
        _bias_opt: *const c_void,
        _d: *mut c_void,
        _m: usize,
        _n: usize,
        _k: usize,
        _b_sc_swizzled: i32,
        _a_sc_mode: i32,
        _epilogue_kind: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mxfp8_gemm_bf16(
        &self,
        _a_fp8: *const c_void,
        _a_sc: *const u8,
        _a_bf16: *const c_void,
        _b_fp8: *const c_void,
        _b_sc: *const u8,
        _bias_opt: *const c_void,
        _d: *mut c_void,
        _m: usize,
        _n: usize,
        _k: usize,
        _b_sc_swizzled: i32,
        _a_sc_swizzled: i32,
        _epilogue_kind: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_blockwise_gemm_bf16(
        &self,
        _a_fp8: *const c_void,
        _a_sc: *const f32,
        _b_fp8: *const c_void,
        _b_sc: *const f32,
        _bias_opt: *const c_void,
        _d: *mut c_void,
        _m: usize,
        _n: usize,
        _k: usize,
        _epilogue_kind: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn fp8_blockwise_quant_128x128(
        &self,
        _w_bf16: *const c_void,
        _w_fp8: *mut c_void,
        _w_sc: *mut f32,
        _n: usize,
        _k: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn fp8_blockwise_dequant_128x128(
        &self,
        _w_fp8: *const c_void,
        _w_sc: *const f32,
        _w_bf16: *mut c_void,
        _n: usize,
        _k: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fp8_scaled_mm_bf16(
        &self,
        _a_fp8: *const c_void,
        _a_sc: *const f32,
        _b_fp8: *const c_void,
        _b_sc: *const f32,
        _bias_opt: *const c_void,
        _d: *mut c_void,
        _m: usize,
        _n: usize,
        _k: usize,
        _a_scale_mode: i32,
        _b_scale_mode: i32,
        _epilogue_kind: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_softmax_batch_bf16(
        &self,
        _gating_logits: *const c_void,
        _topk_ids: *mut i32,
        _topk_weights: *mut f32,
        _t: usize,
        _e: usize,
        _top_k: usize,
        _renorm_topk: bool,
        _route_scale: f32,
        _logits_is_f32: bool,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_sigmoid_batch_bf16(
        &self,
        _gating_logits: *const c_void,
        _bias: *const f32,
        _topk_ids: *mut i32,
        _topk_weights: *mut f32,
        _t: usize,
        _e: usize,
        _top_k: usize,
        _route_scale: f32,
        _logits_is_f32: bool,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn topk_router_parallel_bf16(
        &self,
        _router_w: *const c_void,
        _bias_opt: *const f32,
        _hidden_in: *const c_void,
        _logits_scratch: *mut f32,
        _topk_ids_out: *mut i32,
        _topk_weights_out: *mut f32,
        _t: usize,
        _e: usize,
        _h: usize,
        _top_k: usize,
        _norm_kind: i32,
        _renormalize: bool,
        _route_scale: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    /// Align routed token assignments into `block_m`-padded expert blocks.
    /// `scratch` (`scratch_counts_offsets_cursor`) MUST contain at least
    /// `3 * e + 1` `int32_t` elements (`counts[e] + offsets[e + 1] + cursors[e]`);
    /// use `moe_align_workspace_i32s(e)` to size it.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_align_block_size(
        &self,
        _topk_ids: *const i32,
        _t: usize,
        _top_k: usize,
        _e: usize,
        _block_m: usize,
        _sorted_token_ids: *mut i32,
        _inv_perm: *mut i32,
        _expert_ids: *mut i32,
        _num_tokens_post_pad: *mut i32,
        _scratch: *mut i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_permute_bf16(
        &self,
        _x_bf16: *const c_void,
        _sorted_token_ids: *const i32,
        _num_tokens_post_pad: *const i32,
        _permuted_x: *mut c_void,
        _max_padded: usize,
        _top_k: usize,
        _k: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_permute_quant(
        &self,
        _x_q: *const c_void,
        _x_sc: *const c_void,
        _x_global_sc: *const f32,
        _sorted_token_ids: *const i32,
        _num_tokens_post_pad: *const i32,
        _permuted_x_q: *mut c_void,
        _permuted_x_sc: *mut c_void,
        _permuted_x_global_sc: *mut f32,
        _max_padded: usize,
        _top_k: usize,
        _row_bytes: usize,
        _k_blocks: usize,
        _sc_elem_bytes: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_unpermute_bf16(
        &self,
        _permuted_y: *const c_void,
        _inv_perm: *const i32,
        _topk_weights: *const f32,
        _out_bf16: *mut c_void,
        _t: usize,
        _top_k: usize,
        _h: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_grouped_w13_act(
        &self,
        _w13: *const c_void,
        _w13_sc: *const c_void,
        _w13_amax_opt: *const f32,
        _a_perm_q: *const c_void,
        _a_perm_sc: *const c_void,
        _a_perm_global_sc: *const f32,
        _a_perm_bf16: *const c_void,
        _sorted_token_ids: *const i32,
        _expert_ids: *const i32,
        _num_tokens_post_pad: *const i32,
        _inter_perm_out_bf16: *mut c_void,
        _params: &MoeGroupedParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_grouped_w2(
        &self,
        _w2: *const c_void,
        _w2_sc: *const c_void,
        _w2_amax_opt: *const f32,
        _inter_perm_q: *const c_void,
        _inter_perm_sc: *const c_void,
        _inter_perm_global_sc: *const f32,
        _inter_perm_bf16: *const c_void,
        _sorted_token_ids: *const i32,
        _expert_ids: *const i32,
        _num_tokens_post_pad: *const i32,
        _y_perm_out_bf16: *mut c_void,
        _params: &MoeGroupedParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_low_latency_gemv(
        &self,
        _w13: *const c_void,
        _w13_sc: *const c_void,
        _w13_amax_opt: *const f32,
        _w2: *const c_void,
        _w2_sc: *const c_void,
        _w2_amax_opt: *const f32,
        _x_bf16: *const c_void,
        _topk_ids: *const i32,
        _topk_weights: *const f32,
        _inter_scratch_bf16: *mut c_void,
        _out_bf16: *mut c_void,
        _params: &MoeGroupedParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn parallel_lm_head_gemm(
        &self,
        _w_lm: *const c_void,
        _w_sc: *const c_void,
        _w_amax_opt: *const f32,
        _w_denom: f32,
        _x_bf16: *const c_void,
        _bias_opt: *const c_void,
        _logits_out: *mut c_void,
        _act_q_scratch: *mut c_void,
        _act_sc_scratch: *mut c_void,
        _logits_staging: *mut c_void,
        _t: usize,
        _local_vocab: usize,
        _out_vocab_stride: usize,
        _vocab_offset: usize,
        _k: usize,
        _quant_kind: i32,
        _w_sc_mode: i32,
        _logit_softcap: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dequant_rows_to_bf16(
        &self,
        _w_q: *const c_void,
        _w_sc: *const c_void,
        _w_amax_opt: *const f32,
        _w_denom: f32,
        _out_bf16: *mut c_void,
        _row_start: usize,
        _num_rows: usize,
        _k: usize,
        _quant_kind: i32,
        _w_sc_mode: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_patch_embed_bf16(
        &self,
        _pixel_values: *const c_void,
        _patch_weight: *const c_void,
        _patch_bias: *const c_void,
        _pos_embed: *const c_void,
        _out_bf16: *mut c_void,
        _im2col_scratch_opt: *mut c_void,
        _num_tiles: usize,
        _num_channels: usize,
        _img_h: usize,
        _img_w: usize,
        _patch_size: usize,
        _vis_h: usize,
        _base_gh: usize,
        _base_gw: usize,
        _interp_mode: i32,
        _pixel_is_f32: bool,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_patch_embed_bf16_ex(
        &self,
        _pixel_values: *const c_void,
        _patch_weight: *const c_void,
        _patch_bias: *const c_void,
        _pos_embed: *const c_void,
        _out_bf16: *mut c_void,
        _im2col_scratch_opt: *mut c_void,
        _num_tiles: usize,
        _num_channels: usize,
        _img_h: usize,
        _img_w: usize,
        _patch_size: usize,
        _vis_h: usize,
        _base_gh: usize,
        _base_gw: usize,
        _interp_mode: i32,
        _pixel_flags: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_rope_2d_gptj_bf16(
        &self,
        _q: *mut c_void,
        _k: *mut c_void,
        _num_tokens: usize,
        _gh: usize,
        _gw: usize,
        _has_cls: bool,
        _num_heads: usize,
        _head_dim: usize,
        _theta: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_layernorm_bf16(
        &self,
        _x: *const c_void,
        _weight: *const c_void,
        _bias_opt: *const c_void,
        _out: *mut c_void,
        _num_tokens: usize,
        _hidden_size: usize,
        _eps: f32,
        _norm_kind: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_mha_bf16(
        &self,
        _q: *const c_void,
        _k: *const c_void,
        _v: *const c_void,
        _cu_seqlens: *const i32,
        _out: *mut c_void,
        _n_vis: usize,
        _num_seqs: usize,
        _num_heads: usize,
        _head_dim: usize,
        _scale: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn vision_mlp_projector_bf16(
        &self,
        _x: *const c_void,
        _w1: *const c_void,
        _b1_opt: *const c_void,
        _w2_opt: *const c_void,
        _b2_opt: *const c_void,
        _out_bf16: *mut c_void,
        _merged_scratch_opt: *mut c_void,
        _inter_scratch: *mut c_void,
        _num_tiles: usize,
        _gh: usize,
        _gw: usize,
        _spatial_merge_size: usize,
        _vis_h: usize,
        _inter_h: usize,
        _out_h: usize,
        _act_kind: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rope_mrope_2d_bf16(
        &self,
        _q: *mut c_void,
        _k_opt: *mut c_void,
        _positions: *const i32,
        _pos_deltas: *const i32,
        _t: usize,
        _num_q_heads: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
        _layout_mode: i32,
        _interleaved: i32,
        _cfg: &RopeConfigGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scatter_inputs_embeds_bf16(
        &self,
        _dst_x: *mut c_void,
        _src_mm_embeds: *const c_void,
        _dst_indices: *const i32,
        _src_indices: *const i32,
        _count: usize,
        _hidden_size: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn set_device(&self, _device_id: i32) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn get_device_count(&self) -> Result<usize, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn get_device(&self) -> Result<i32, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn stream_create(&self) -> Result<*mut c_void, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn stream_destroy(&self, _stream: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn stream_sync(&self, _stream: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn event_create(&self, _disable_timing: bool) -> Result<*mut c_void, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn event_record(&self, _event: *mut c_void, _stream: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn event_sync(&self, _event: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn stream_wait_event(&self, _stream: *mut c_void, _event: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn event_destroy(&self, _event: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn device_can_access_peer(&self, _device: i32, _peer_device: i32) -> Result<bool, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn device_enable_peer_access(&self, _peer_device: i32) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn ipc_get_mem_handle(&self, _dev_ptr: *mut c_void) -> Result<[u8; 64], String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn ipc_open_mem_handle(&self, _handle: &[u8; 64]) -> Result<*mut c_void, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn ipc_close_mem_handle(&self, _dev_ptr: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn p2p_allreduce_1stage_bf16(
        &self,
        _desc: &P2pAllReduceDescGpu,
        _out_bf16: *mut c_void,
        _num_elems: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn p2p_allreduce_2stage_bf16(
        &self,
        _desc: &P2pAllReduceDescGpu,
        _out_bf16: *mut c_void,
        _num_elems: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn p2p_allreduce_f32(
        &self,
        _desc: &P2pAllReduceDescGpu,
        _out_f32: *mut f32,
        _num_elems: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn nvls_allreduce_bf16(
        &self,
        _mc_rd_ptr: *const c_void,
        _mc_wr_ptr: *mut c_void,
        _num_elems: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn cuda_malloc_raw(&self, _bytes: usize) -> Result<*mut c_void, String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn cuda_free_raw(&self, _ptr: *mut c_void) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn cuda_h2d_raw(
        &self,
        _dst: *mut c_void,
        _src: *const c_void,
        _bytes: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn cuda_d2h_raw(
        &self,
        _dst: *mut c_void,
        _src: *const c_void,
        _bytes: usize,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub fn cuda_sync_device(&self) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn lora_ensure_scratch(
        &self,
        _max_tokens: i32,
        _max_rank: i32,
        _top_k: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn punica_bgmv_shrink_bf16(
        &self,
        _x_bf16: *const c_void,
        _a_ptrs: *const *const c_void,
        _desc: &PunicaBatchDescGpu,
        _tmp_f32: *mut f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn punica_bgmv_expand_bf16(
        &self,
        _tmp_f32: *const f32,
        _b_ptrs: *const *const c_void,
        _desc: &PunicaBatchDescGpu,
        _y_inout_bf16: *mut c_void,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn punica_sgmv_shrink_bf16(
        &self,
        _x_bf16: *const c_void,
        _a_ptrs: *const *const c_void,
        _desc: &PunicaBatchDescGpu,
        _tmp_f32: *mut f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn punica_sgmv_expand_bf16(
        &self,
        _tmp_f32: *const f32,
        _b_ptrs: *const *const c_void,
        _desc: &PunicaBatchDescGpu,
        _y_inout_bf16: *mut c_void,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn moe_lora_shrink_bf16(
        &self,
        _x_bf16: *const c_void,
        _a_ptrs: *const *const c_void,
        _desc: &PunicaBatchDescGpu,
        _tmp_f32: *mut f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn moe_lora_expand_bf16(
        &self,
        _tmp_f32: *const f32,
        _b_ptrs: *const *const c_void,
        _desc: &PunicaBatchDescGpu,
        _y_inout_bf16: *mut c_void,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn lora_embed_add_bf16(
        &self,
        _token_ids: *const i32,
        _embed_a_ptrs: *const *const c_void,
        _embed_b_ptrs: *const *const c_void,
        _desc: &PunicaBatchDescGpu,
        _hidden_inout_bf16: *mut c_void,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn dora_scale_out_bf16(
        &self,
        _y_inout_bf16: *mut c_void,
        _dora_scale_ptrs: *const *const f32,
        _token_lora_slots: *const i32,
        _num_tokens: i32,
        _out_dim: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_w13_raw_bf16(
        &self,
        _w13: *const c_void,
        _w13_sc: *const c_void,
        _w13_amax_opt: *const f32,
        _x_bf16: *const c_void,
        _topk_ids: *const i32,
        _inter_raw_bf16: *mut c_void,
        _params: &MoeGroupedParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn moe_act_bf16(
        &self,
        _inter_raw_bf16: *const c_void,
        _inter_out_bf16: *mut c_void,
        _params: &MoeGroupedParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_w2_accum_bf16(
        &self,
        _w2: *const c_void,
        _w2_sc: *const c_void,
        _w2_amax_opt: *const f32,
        _inter_bf16: *const c_void,
        _topk_ids: *const i32,
        _topk_weights: *const f32,
        _out_bf16: *mut c_void,
        _params: &MoeGroupedParamsGpu,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn moe_weighted_reduce_bf16(
        &self,
        _unreduced_bf16: *const c_void,
        _topk_weights: *const f32,
        _out_bf16: *mut c_void,
        _t: i32,
        _top_k: i32,
        _hidden_size: i32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    pub unsafe fn controller_pair_norm_bf16_batch(
        &self,
        _dest: *const f32,
        _msg: *const f32,
        _pair_scratch: *mut c_void,
        _t: i32,
        _h: i32,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn controller_apply_gates_norm_bf16_batch(
        &self,
        _dest: *const f32,
        _msg: *const f32,
        _gain_bf16: *const c_void,
        _forget_bf16: *const c_void,
        _norm_w: *const c_void,
        _pair_scratch: *mut c_void,
        _out_bf16: *mut c_void,
        _t: i32,
        _h: i32,
        _eps: f32,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("KernelLibrary requires `--features native`".into())
    }
}

#[cfg(not(feature = "native"))]
#[derive(Clone, Debug, Default)]
pub struct DynamicNvtx;

#[cfg(not(feature = "native"))]
impl DynamicNvtx {
    pub fn from_empty() -> Self {
        Self
    }

    pub fn try_load() -> Self {
        Self
    }

    pub fn has_nvtx(&self) -> bool {
        false
    }

    pub fn has_cuda_profiler(&self) -> bool {
        false
    }

    pub fn nvtx_range_push(&self, _name: &str) {}

    pub fn nvtx_range_pop(&self) {}

    pub fn nvtx_mark(&self, _name: &str) {}

    pub fn cuda_profiler_start(&self) -> i32 {
        0
    }

    pub fn cuda_profiler_stop(&self) -> i32 {
        0
    }
}

/// RAII guard for NVTX ranges (#305) — safely degrades to no-op when NVTX is absent or disabled.
pub struct NvtxRangeGuard<'a> {
    nvtx: Option<&'a DynamicNvtx>,
}

impl<'a> NvtxRangeGuard<'a> {
    pub fn enter(nvtx: Option<&'a DynamicNvtx>, name: &str) -> Self {
        if let Some(n) = nvtx {
            n.nvtx_range_push(name);
        }
        Self { nvtx }
    }
}

impl Drop for NvtxRangeGuard<'_> {
    fn drop(&mut self) {
        if let Some(n) = self.nvtx {
            n.nvtx_range_pop();
        }
    }
}

// ============================================================================
// Dynamic CUDA Driver (`libcuda.so.1`) for VMM Sleep/Wake & Device Query (#219, #222)
// ============================================================================

#[cfg(feature = "native")]
pub type CuInitFn = unsafe extern "C" fn(u32) -> i32;
#[cfg(feature = "native")]
pub type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
#[cfg(feature = "native")]
pub type CuDeviceGetCountFn = unsafe extern "C" fn(*mut i32) -> i32;
#[cfg(feature = "native")]
pub type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
#[cfg(feature = "native")]
pub type CuDevicePrimaryCtxRetainFn = unsafe extern "C" fn(*mut *mut c_void, i32) -> i32;
#[cfg(feature = "native")]
pub type CuCtxSetCurrentFn = unsafe extern "C" fn(*mut c_void) -> i32;
#[cfg(feature = "native")]
pub type CuCtxGetCurrentFn = unsafe extern "C" fn(*mut *mut c_void) -> i32;
#[cfg(feature = "native")]
pub type CuMemGetAllocGranularityFn =
    unsafe extern "C" fn(*mut usize, *const CuMemAllocationPropGpu, i32) -> i32;
#[cfg(feature = "native")]
pub type CuMemAddressReserveFn = unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> i32;
#[cfg(feature = "native")]
pub type CuMemAddressFreeFn = unsafe extern "C" fn(u64, usize) -> i32;
#[cfg(feature = "native")]
pub type CuMemCreateFn =
    unsafe extern "C" fn(*mut u64, usize, *const CuMemAllocationPropGpu, u64) -> i32;
#[cfg(feature = "native")]
pub type CuMemReleaseFn = unsafe extern "C" fn(u64) -> i32;
#[cfg(feature = "native")]
pub type CuMemMapFn = unsafe extern "C" fn(u64, usize, usize, u64, u64) -> i32;
#[cfg(feature = "native")]
pub type CuMemUnmapFn = unsafe extern "C" fn(u64, usize) -> i32;
#[cfg(feature = "native")]
pub type CuMemSetAccessFn =
    unsafe extern "C" fn(u64, usize, *const CuMemAccessDescGpu, usize) -> i32;
#[cfg(feature = "native")]
pub type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
#[cfg(feature = "native")]
pub type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;

#[cfg(feature = "native")]
pub struct DynamicCudaDriver {
    _lib: Option<libloading::Library>,
    loaded_path: Option<String>,
    pub cu_init: Option<CuInitFn>,
    pub cu_device_get: Option<CuDeviceGetFn>,
    pub cu_device_get_count: Option<CuDeviceGetCountFn>,
    pub cu_device_get_attribute: Option<CuDeviceGetAttributeFn>,
    pub cu_device_primary_ctx_retain: Option<CuDevicePrimaryCtxRetainFn>,
    pub cu_ctx_set_current: Option<CuCtxSetCurrentFn>,
    pub cu_ctx_get_current: Option<CuCtxGetCurrentFn>,
    pub cu_mem_get_allocation_granularity: Option<CuMemGetAllocGranularityFn>,
    pub cu_mem_address_reserve: Option<CuMemAddressReserveFn>,
    pub cu_mem_address_free: Option<CuMemAddressFreeFn>,
    pub cu_mem_create: Option<CuMemCreateFn>,
    pub cu_mem_release: Option<CuMemReleaseFn>,
    pub cu_mem_map: Option<CuMemMapFn>,
    pub cu_mem_unmap: Option<CuMemUnmapFn>,
    pub cu_mem_set_access: Option<CuMemSetAccessFn>,
    pub cu_memcpy_dtoh: Option<CuMemcpyDtoHFn>,
    pub cu_memcpy_htod: Option<CuMemcpyHtoDFn>,
}

#[cfg(feature = "native")]
unsafe impl Send for DynamicCudaDriver {}
#[cfg(feature = "native")]
unsafe impl Sync for DynamicCudaDriver {}

#[cfg(feature = "native")]
impl Default for DynamicCudaDriver {
    fn default() -> Self {
        Self::try_load()
    }
}

#[cfg(feature = "native")]
impl DynamicCudaDriver {
    pub fn from_empty() -> Self {
        Self {
            _lib: None,
            loaded_path: None,
            cu_init: None,
            cu_device_get: None,
            cu_device_get_count: None,
            cu_device_get_attribute: None,
            cu_device_primary_ctx_retain: None,
            cu_ctx_set_current: None,
            cu_ctx_get_current: None,
            cu_mem_get_allocation_granularity: None,
            cu_mem_address_reserve: None,
            cu_mem_address_free: None,
            cu_mem_create: None,
            cu_mem_release: None,
            cu_mem_map: None,
            cu_mem_unmap: None,
            cu_mem_set_access: None,
            cu_memcpy_dtoh: None,
            cu_memcpy_htod: None,
        }
    }

    pub fn try_load() -> Self {
        let mut candidates = Vec::new();
        if let Ok(path) = std::env::var("SPARK_PLUG_CUDA_DRIVER_PATH") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                candidates.push(trimmed.to_string());
            }
        }
        for c in [
            "libcuda.so.1",
            "libcuda.so",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
        ] {
            candidates.push(c.to_string());
        }
        Self::try_load_from_candidates(&candidates)
    }

    pub fn try_load_from_candidates(candidates: &[String]) -> Self {
        for cand in candidates {
            if let Ok(lib) = unsafe { libloading::Library::new(cand) } {
                let mut out = Self::from_empty();
                unsafe {
                    out.cu_init = lib.get::<CuInitFn>(b"cuInit\0").ok().map(|s| *s);
                    out.cu_device_get = lib.get::<CuDeviceGetFn>(b"cuDeviceGet\0").ok().map(|s| *s);
                    out.cu_device_get_count = lib
                        .get::<CuDeviceGetCountFn>(b"cuDeviceGetCount\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_device_get_attribute = lib
                        .get::<CuDeviceGetAttributeFn>(b"cuDeviceGetAttribute\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_device_primary_ctx_retain = lib
                        .get::<CuDevicePrimaryCtxRetainFn>(b"cuDevicePrimaryCtxRetain\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_ctx_set_current = lib
                        .get::<CuCtxSetCurrentFn>(b"cuCtxSetCurrent\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_ctx_get_current = lib
                        .get::<CuCtxGetCurrentFn>(b"cuCtxGetCurrent\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_mem_get_allocation_granularity = lib
                        .get::<CuMemGetAllocGranularityFn>(b"cuMemGetAllocationGranularity\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_mem_address_reserve = lib
                        .get::<CuMemAddressReserveFn>(b"cuMemAddressReserve\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_mem_address_free = lib
                        .get::<CuMemAddressFreeFn>(b"cuMemAddressFree\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_mem_create = lib
                        .get::<CuMemCreateFn>(b"cuMemCreate\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_mem_release = lib
                        .get::<CuMemReleaseFn>(b"cuMemRelease\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_mem_map = lib.get::<CuMemMapFn>(b"cuMemMap\0").ok().map(|s| *s);
                    out.cu_mem_unmap = lib.get::<CuMemUnmapFn>(b"cuMemUnmap\0").ok().map(|s| *s);
                    out.cu_mem_set_access = lib
                        .get::<CuMemSetAccessFn>(b"cuMemSetAccess\0")
                        .ok()
                        .map(|s| *s);
                    out.cu_memcpy_dtoh = lib
                        .get::<CuMemcpyDtoHFn>(b"cuMemcpyDtoH_v2\0")
                        .ok()
                        .or_else(|| lib.get::<CuMemcpyDtoHFn>(b"cuMemcpyDtoH\0").ok())
                        .map(|s| *s);
                    out.cu_memcpy_htod = lib
                        .get::<CuMemcpyHtoDFn>(b"cuMemcpyHtoD_v2\0")
                        .ok()
                        .or_else(|| lib.get::<CuMemcpyHtoDFn>(b"cuMemcpyHtoD\0").ok())
                        .map(|s| *s);
                }
                if out.cu_init.is_some() && out.cu_device_get_count.is_some() {
                    out.loaded_path = Some(cand.clone());
                    out._lib = Some(lib);
                    return out;
                }
            }
        }
        Self::from_empty()
    }

    pub fn is_available(&self) -> bool {
        self._lib.is_some() && self.cu_init.is_some()
    }

    pub fn loaded_path(&self) -> Option<&str> {
        self.loaded_path.as_deref()
    }

    pub fn supports_vmm(&self) -> bool {
        self.is_available()
            && self.cu_mem_get_allocation_granularity.is_some()
            && self.cu_mem_address_reserve.is_some()
            && self.cu_mem_address_free.is_some()
            && self.cu_mem_create.is_some()
            && self.cu_mem_release.is_some()
            && self.cu_mem_map.is_some()
            && self.cu_mem_unmap.is_some()
            && self.cu_mem_set_access.is_some()
    }

    pub fn supports_vmm_on_device(&self, device_ordinal: i32) -> bool {
        if !self.supports_vmm() {
            return false;
        }
        let (Some(get_dev), Some(get_attr)) = (self.cu_device_get, self.cu_device_get_attribute)
        else {
            return true;
        };
        if let Some(init) = self.cu_init {
            if unsafe { init(0) } != 0 {
                return false;
            }
        }
        let mut dev: i32 = 0;
        if unsafe { get_dev(&mut dev, device_ordinal) } != 0 {
            return false;
        }
        let mut val: i32 = 0;
        let rc = unsafe {
            get_attr(
                &mut val,
                CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                dev,
            )
        };
        rc == 0 && val != 0
    }

    pub fn device_count(&self) -> Option<usize> {
        let init = self.cu_init?;
        let get_cnt = self.cu_device_get_count?;
        if unsafe { init(0) } != 0 {
            return None;
        }
        let mut count: i32 = 0;
        if unsafe { get_cnt(&mut count) } != 0 || count < 0 {
            return None;
        }
        Some(count as usize)
    }

    pub fn ensure_primary_context(&self, device_ordinal: i32) -> Result<(), String> {
        let init = self
            .cu_init
            .ok_or_else(|| "CUDA driver cuInit unavailable".to_string())?;
        let rc = unsafe { init(0) };
        if rc != 0 {
            return Err(format!("cuInit(0) failed rc={}", rc));
        }
        if let Some(get_cur) = self.cu_ctx_get_current {
            let mut cur: *mut c_void = std::ptr::null_mut();
            if unsafe { get_cur(&mut cur) } == 0 && !cur.is_null() {
                return Ok(());
            }
        }
        let Some(get_dev) = self.cu_device_get else {
            return Ok(());
        };
        let Some(retain) = self.cu_device_primary_ctx_retain else {
            return Ok(());
        };
        let Some(set_cur) = self.cu_ctx_set_current else {
            return Ok(());
        };
        let mut dev: i32 = 0;
        let rc = unsafe { get_dev(&mut dev, device_ordinal) };
        if rc != 0 {
            return Err(format!("cuDeviceGet({}) failed rc={}", device_ordinal, rc));
        }
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { retain(&mut ctx, dev) };
        if rc != 0 {
            return Err(format!("cuDevicePrimaryCtxRetain({}) failed rc={}", dev, rc));
        }
        let rc = unsafe { set_cur(ctx) };
        if rc != 0 {
            return Err(format!("cuCtxSetCurrent failed rc={}", rc));
        }
        Ok(())
    }

    pub fn mem_get_allocation_granularity(
        &self,
        prop: &CuMemAllocationPropGpu,
        option: i32,
    ) -> Result<usize, String> {
        let f = self
            .cu_mem_get_allocation_granularity
            .ok_or_else(|| "cuMemGetAllocationGranularity unavailable".to_string())?;
        let mut gran: usize = 0;
        let rc = unsafe { f(&mut gran, prop as *const CuMemAllocationPropGpu, option) };
        if rc != 0 || gran == 0 {
            return Err(format!(
                "cuMemGetAllocationGranularity failed rc={} gran={}",
                rc, gran
            ));
        }
        Ok(gran)
    }

    pub fn mem_address_reserve(
        &self,
        size: usize,
        alignment: usize,
        addr: u64,
        flags: u64,
    ) -> Result<u64, String> {
        let f = self
            .cu_mem_address_reserve
            .ok_or_else(|| "cuMemAddressReserve unavailable".to_string())?;
        let mut ptr: u64 = 0;
        let rc = unsafe { f(&mut ptr, size, alignment, addr, flags) };
        if rc != 0 || ptr == 0 {
            return Err(format!("cuMemAddressReserve({}) failed rc={}", size, rc));
        }
        Ok(ptr)
    }

    pub fn mem_address_free(&self, ptr: u64, size: usize) -> Result<(), String> {
        let f = self
            .cu_mem_address_free
            .ok_or_else(|| "cuMemAddressFree unavailable".to_string())?;
        let rc = unsafe { f(ptr, size) };
        if rc != 0 {
            return Err(format!("cuMemAddressFree failed rc={}", rc));
        }
        Ok(())
    }

    pub fn mem_create(
        &self,
        size: usize,
        prop: &CuMemAllocationPropGpu,
        flags: u64,
    ) -> Result<u64, String> {
        let f = self
            .cu_mem_create
            .ok_or_else(|| "cuMemCreate unavailable".to_string())?;
        let mut handle: u64 = 0;
        let rc = unsafe { f(&mut handle, size, prop as *const CuMemAllocationPropGpu, flags) };
        if rc != 0 || handle == 0 {
            return Err(format!("cuMemCreate({}) failed rc={}", size, rc));
        }
        Ok(handle)
    }

    pub fn mem_release(&self, handle: u64) -> Result<(), String> {
        let f = self
            .cu_mem_release
            .ok_or_else(|| "cuMemRelease unavailable".to_string())?;
        let rc = unsafe { f(handle) };
        if rc != 0 {
            return Err(format!("cuMemRelease failed rc={}", rc));
        }
        Ok(())
    }

    pub fn mem_map(
        &self,
        ptr: u64,
        size: usize,
        offset: usize,
        handle: u64,
        flags: u64,
    ) -> Result<(), String> {
        let f = self
            .cu_mem_map
            .ok_or_else(|| "cuMemMap unavailable".to_string())?;
        let rc = unsafe { f(ptr, size, offset, handle, flags) };
        if rc != 0 {
            return Err(format!("cuMemMap failed rc={}", rc));
        }
        Ok(())
    }

    pub fn mem_unmap(&self, ptr: u64, size: usize) -> Result<(), String> {
        let f = self
            .cu_mem_unmap
            .ok_or_else(|| "cuMemUnmap unavailable".to_string())?;
        let rc = unsafe { f(ptr, size) };
        if rc != 0 {
            return Err(format!("cuMemUnmap failed rc={}", rc));
        }
        Ok(())
    }

    pub fn mem_set_access(
        &self,
        ptr: u64,
        size: usize,
        descs: &[CuMemAccessDescGpu],
    ) -> Result<(), String> {
        let f = self
            .cu_mem_set_access
            .ok_or_else(|| "cuMemSetAccess unavailable".to_string())?;
        let rc = unsafe { f(ptr, size, descs.as_ptr(), descs.len()) };
        if rc != 0 {
            return Err(format!("cuMemSetAccess failed rc={}", rc));
        }
        Ok(())
    }

    pub fn memcpy_dtoh(&self, dst: &mut [u8], src_dev: u64) -> Result<(), String> {
        let f = self
            .cu_memcpy_dtoh
            .ok_or_else(|| "cuMemcpyDtoH_v2 unavailable".to_string())?;
        if dst.is_empty() {
            return Ok(());
        }
        let rc = unsafe { f(dst.as_mut_ptr() as *mut c_void, src_dev, dst.len()) };
        if rc != 0 {
            return Err(format!("cuMemcpyDtoH_v2({}) failed rc={}", dst.len(), rc));
        }
        Ok(())
    }

    pub fn memcpy_htod(&self, dst_dev: u64, src: &[u8]) -> Result<(), String> {
        let f = self
            .cu_memcpy_htod
            .ok_or_else(|| "cuMemcpyHtoD_v2 unavailable".to_string())?;
        if src.is_empty() {
            return Ok(());
        }
        let rc = unsafe { f(dst_dev, src.as_ptr() as *const c_void, src.len()) };
        if rc != 0 {
            return Err(format!("cuMemcpyHtoD_v2({}) failed rc={}", src.len(), rc));
        }
        Ok(())
    }
}

#[cfg(not(feature = "native"))]
#[derive(Clone, Debug, Default)]
pub struct DynamicCudaDriver;

#[cfg(not(feature = "native"))]
impl DynamicCudaDriver {
    pub fn from_empty() -> Self {
        Self
    }

    pub fn try_load() -> Self {
        Self
    }

    pub fn try_load_from_candidates(_candidates: &[String]) -> Self {
        Self
    }

    pub fn is_available(&self) -> bool {
        false
    }

    pub fn loaded_path(&self) -> Option<&str> {
        None
    }

    pub fn supports_vmm(&self) -> bool {
        false
    }

    pub fn supports_vmm_on_device(&self, _device_ordinal: i32) -> bool {
        false
    }

    pub fn device_count(&self) -> Option<usize> {
        None
    }

    pub fn ensure_primary_context(&self, _device_ordinal: i32) -> Result<(), String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn mem_get_allocation_granularity(
        &self,
        _prop: &CuMemAllocationPropGpu,
        _option: i32,
    ) -> Result<usize, String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn mem_address_reserve(
        &self,
        _size: usize,
        _alignment: usize,
        _addr: u64,
        _flags: u64,
    ) -> Result<u64, String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn mem_address_free(&self, _ptr: u64, _size: usize) -> Result<(), String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn mem_create(
        &self,
        _size: usize,
        _prop: &CuMemAllocationPropGpu,
        _flags: u64,
    ) -> Result<u64, String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn mem_release(&self, _handle: u64) -> Result<(), String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn mem_map(
        &self,
        _ptr: u64,
        _size: usize,
        _offset: usize,
        _handle: u64,
        _flags: u64,
    ) -> Result<(), String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn mem_unmap(&self, _ptr: u64, _size: usize) -> Result<(), String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn mem_set_access(
        &self,
        _ptr: u64,
        _size: usize,
        _descs: &[CuMemAccessDescGpu],
    ) -> Result<(), String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn memcpy_dtoh(&self, _dst: &mut [u8], _src_dev: u64) -> Result<(), String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }

    pub fn memcpy_htod(&self, _dst_dev: u64, _src: &[u8]) -> Result<(), String> {
        Err("DynamicCudaDriver requires `--features native`".into())
    }
}

// ============================================================================
// Dynamic NCCL (`libnccl.so.2`) for Collective Communication (#215, #221)
// ============================================================================

#[cfg(feature = "native")]
pub type NcclGetVersionFn = unsafe extern "C" fn(*mut i32) -> i32;
#[cfg(feature = "native")]
pub type NcclGetUniqueIdFn = unsafe extern "C" fn(*mut NcclUniqueIdRaw) -> i32;
#[cfg(feature = "native")]
pub type NcclCommInitRankFn =
    unsafe extern "C" fn(*mut NcclCommHandle, i32, NcclUniqueIdRaw, i32) -> i32;
#[cfg(feature = "native")]
pub type NcclCommDestroyFn = unsafe extern "C" fn(NcclCommHandle) -> i32;
#[cfg(feature = "native")]
pub type NcclCommAbortFn = unsafe extern "C" fn(NcclCommHandle) -> i32;
#[cfg(feature = "native")]
pub type NcclCommGetAsyncErrorFn = unsafe extern "C" fn(NcclCommHandle, *mut i32) -> i32;
#[cfg(feature = "native")]
pub type NcclAllReduceFn = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    NcclCommHandle,
    *mut c_void,
) -> i32;
#[cfg(feature = "native")]
pub type NcclAllGatherFn = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    i32,
    NcclCommHandle,
    *mut c_void,
) -> i32;
#[cfg(feature = "native")]
pub type NcclReduceScatterFn = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    NcclCommHandle,
    *mut c_void,
) -> i32;
#[cfg(feature = "native")]
pub type NcclBroadcastFn = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    i32,
    i32,
    NcclCommHandle,
    *mut c_void,
) -> i32;
#[cfg(feature = "native")]
pub type NcclSendFn =
    unsafe extern "C" fn(*const c_void, usize, i32, i32, NcclCommHandle, *mut c_void) -> i32;
#[cfg(feature = "native")]
pub type NcclRecvFn =
    unsafe extern "C" fn(*mut c_void, usize, i32, i32, NcclCommHandle, *mut c_void) -> i32;
#[cfg(feature = "native")]
pub type NcclGroupFn = unsafe extern "C" fn() -> i32;
#[cfg(feature = "native")]
pub type NcclGetErrorStringFn = unsafe extern "C" fn(i32) -> *const c_char;

#[cfg(feature = "native")]
pub struct DynamicNccl {
    _lib: Option<libloading::Library>,
    loaded_path: Option<String>,
    pub nccl_get_version: Option<NcclGetVersionFn>,
    pub nccl_get_unique_id: Option<NcclGetUniqueIdFn>,
    pub nccl_comm_init_rank: Option<NcclCommInitRankFn>,
    pub nccl_comm_destroy: Option<NcclCommDestroyFn>,
    pub nccl_comm_abort: Option<NcclCommAbortFn>,
    pub nccl_comm_get_async_error: Option<NcclCommGetAsyncErrorFn>,
    pub nccl_all_reduce: Option<NcclAllReduceFn>,
    pub nccl_all_gather: Option<NcclAllGatherFn>,
    pub nccl_reduce_scatter: Option<NcclReduceScatterFn>,
    pub nccl_broadcast: Option<NcclBroadcastFn>,
    pub nccl_send: Option<NcclSendFn>,
    pub nccl_recv: Option<NcclRecvFn>,
    pub nccl_group_start: Option<NcclGroupFn>,
    pub nccl_group_end: Option<NcclGroupFn>,
    pub nccl_get_error_string: Option<NcclGetErrorStringFn>,
}

#[cfg(feature = "native")]
unsafe impl Send for DynamicNccl {}
#[cfg(feature = "native")]
unsafe impl Sync for DynamicNccl {}

#[cfg(feature = "native")]
impl Default for DynamicNccl {
    fn default() -> Self {
        Self::try_load()
    }
}

#[cfg(feature = "native")]
impl DynamicNccl {
    pub fn from_empty() -> Self {
        Self {
            _lib: None,
            loaded_path: None,
            nccl_get_version: None,
            nccl_get_unique_id: None,
            nccl_comm_init_rank: None,
            nccl_comm_destroy: None,
            nccl_comm_abort: None,
            nccl_comm_get_async_error: None,
            nccl_all_reduce: None,
            nccl_all_gather: None,
            nccl_reduce_scatter: None,
            nccl_broadcast: None,
            nccl_send: None,
            nccl_recv: None,
            nccl_group_start: None,
            nccl_group_end: None,
            nccl_get_error_string: None,
        }
    }

    pub fn try_load() -> Self {
        let mut candidates = Vec::new();
        if let Ok(path) = std::env::var("SPARK_PLUG_NCCL_PATH") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                candidates.push(trimmed.to_string());
            }
        }
        for c in [
            "libnccl.so.2",
            "libnccl.so",
            "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
            "/usr/local/cuda/lib64/libnccl.so.2",
        ] {
            candidates.push(c.to_string());
        }
        Self::try_load_from_candidates(&candidates)
    }

    pub fn try_load_from_candidates(candidates: &[String]) -> Self {
        for cand in candidates {
            if let Ok(lib) = unsafe { libloading::Library::new(cand) } {
                let mut out = Self::from_empty();
                unsafe {
                    out.nccl_get_version = lib
                        .get::<NcclGetVersionFn>(b"ncclGetVersion\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_get_unique_id = lib
                        .get::<NcclGetUniqueIdFn>(b"ncclGetUniqueId\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_comm_init_rank = lib
                        .get::<NcclCommInitRankFn>(b"ncclCommInitRank\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_comm_destroy = lib
                        .get::<NcclCommDestroyFn>(b"ncclCommDestroy\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_comm_abort = lib
                        .get::<NcclCommAbortFn>(b"ncclCommAbort\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_comm_get_async_error = lib
                        .get::<NcclCommGetAsyncErrorFn>(b"ncclCommGetAsyncError\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_all_reduce = lib
                        .get::<NcclAllReduceFn>(b"ncclAllReduce\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_all_gather = lib
                        .get::<NcclAllGatherFn>(b"ncclAllGather\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_reduce_scatter = lib
                        .get::<NcclReduceScatterFn>(b"ncclReduceScatter\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_broadcast = lib
                        .get::<NcclBroadcastFn>(b"ncclBroadcast\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_send = lib.get::<NcclSendFn>(b"ncclSend\0").ok().map(|s| *s);
                    out.nccl_recv = lib.get::<NcclRecvFn>(b"ncclRecv\0").ok().map(|s| *s);
                    out.nccl_group_start = lib
                        .get::<NcclGroupFn>(b"ncclGroupStart\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_group_end = lib
                        .get::<NcclGroupFn>(b"ncclGroupEnd\0")
                        .ok()
                        .map(|s| *s);
                    out.nccl_get_error_string = lib
                        .get::<NcclGetErrorStringFn>(b"ncclGetErrorString\0")
                        .ok()
                        .map(|s| *s);
                }
                if out.nccl_comm_init_rank.is_some() && out.nccl_all_reduce.is_some() {
                    out.loaded_path = Some(cand.clone());
                    out._lib = Some(lib);
                    return out;
                }
            }
        }
        Self::from_empty()
    }

    pub fn is_available(&self) -> bool {
        self._lib.is_some() && self.nccl_comm_init_rank.is_some() && self.nccl_all_reduce.is_some()
    }

    pub fn loaded_path(&self) -> Option<&str> {
        self.loaded_path.as_deref()
    }

    fn format_err(&self, op: &str, rc: i32) -> String {
        if let Some(f) = self.nccl_get_error_string {
            let ptr = unsafe { f(rc) };
            if !ptr.is_null() {
                if let Ok(s) = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_str() {
                    return format!("{} failed rc={}: {}", op, rc, s);
                }
            }
        }
        format!("{} failed rc={}", op, rc)
    }

    pub fn get_version(&self) -> Result<i32, String> {
        let f = self
            .nccl_get_version
            .ok_or_else(|| "ncclGetVersion unavailable".to_string())?;
        let mut ver: i32 = 0;
        let rc = unsafe { f(&mut ver) };
        if rc != 0 {
            return Err(self.format_err("ncclGetVersion", rc));
        }
        Ok(ver)
    }

    pub fn get_unique_id(&self) -> Result<NcclUniqueIdRaw, String> {
        let f = self
            .nccl_get_unique_id
            .ok_or_else(|| "ncclGetUniqueId unavailable".to_string())?;
        let mut id = NcclUniqueIdRaw::default();
        let rc = unsafe { f(&mut id) };
        if rc != 0 {
            return Err(self.format_err("ncclGetUniqueId", rc));
        }
        Ok(id)
    }

    pub fn comm_init_rank(
        &self,
        nranks: i32,
        comm_id: &NcclUniqueIdRaw,
        rank: i32,
    ) -> Result<NcclCommHandle, String> {
        let f = self
            .nccl_comm_init_rank
            .ok_or_else(|| "ncclCommInitRank unavailable".to_string())?;
        let mut comm: NcclCommHandle = std::ptr::null_mut();
        let rc = unsafe { f(&mut comm, nranks, *comm_id, rank) };
        if rc != 0 || comm.is_null() {
            return Err(self.format_err("ncclCommInitRank", rc));
        }
        Ok(comm)
    }

    pub unsafe fn comm_destroy(&self, comm: NcclCommHandle) -> Result<(), String> {
        if comm.is_null() {
            return Ok(());
        }
        let f = self
            .nccl_comm_destroy
            .ok_or_else(|| "ncclCommDestroy unavailable".to_string())?;
        let rc = f(comm);
        if rc != 0 {
            return Err(self.format_err("ncclCommDestroy", rc));
        }
        Ok(())
    }

    pub unsafe fn comm_abort(&self, comm: NcclCommHandle) -> Result<(), String> {
        if comm.is_null() {
            return Ok(());
        }
        let f = self
            .nccl_comm_abort
            .ok_or_else(|| "ncclCommAbort unavailable".to_string())?;
        let rc = f(comm);
        if rc != 0 {
            return Err(self.format_err("ncclCommAbort", rc));
        }
        Ok(())
    }

    pub unsafe fn comm_get_async_error(&self, comm: NcclCommHandle) -> Result<i32, String> {
        let f = self
            .nccl_comm_get_async_error
            .ok_or_else(|| "ncclCommGetAsyncError unavailable".to_string())?;
        let mut err: i32 = 0;
        let rc = f(comm, &mut err);
        if rc != 0 {
            return Err(self.format_err("ncclCommGetAsyncError", rc));
        }
        Ok(err)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn all_reduce(
        &self,
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        count: usize,
        datatype: i32,
        op: i32,
        comm: NcclCommHandle,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let f = self
            .nccl_all_reduce
            .ok_or_else(|| "ncclAllReduce unavailable".to_string())?;
        let rc = f(sendbuff, recvbuff, count, datatype, op, comm, stream);
        if rc != 0 {
            return Err(self.format_err("ncclAllReduce", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn all_gather(
        &self,
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        sendcount: usize,
        datatype: i32,
        comm: NcclCommHandle,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let f = self
            .nccl_all_gather
            .ok_or_else(|| "ncclAllGather unavailable".to_string())?;
        let rc = f(sendbuff, recvbuff, sendcount, datatype, comm, stream);
        if rc != 0 {
            return Err(self.format_err("ncclAllGather", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_scatter(
        &self,
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        recvcount: usize,
        datatype: i32,
        op: i32,
        comm: NcclCommHandle,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let f = self
            .nccl_reduce_scatter
            .ok_or_else(|| "ncclReduceScatter unavailable".to_string())?;
        let rc = f(sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
        if rc != 0 {
            return Err(self.format_err("ncclReduceScatter", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn broadcast(
        &self,
        sendbuff: *const c_void,
        recvbuff: *mut c_void,
        count: usize,
        datatype: i32,
        root: i32,
        comm: NcclCommHandle,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let f = self
            .nccl_broadcast
            .ok_or_else(|| "ncclBroadcast unavailable".to_string())?;
        let rc = f(sendbuff, recvbuff, count, datatype, root, comm, stream);
        if rc != 0 {
            return Err(self.format_err("ncclBroadcast", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn send(
        &self,
        sendbuff: *const c_void,
        count: usize,
        datatype: i32,
        peer: i32,
        comm: NcclCommHandle,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let f = self
            .nccl_send
            .ok_or_else(|| "ncclSend unavailable".to_string())?;
        let rc = f(sendbuff, count, datatype, peer, comm, stream);
        if rc != 0 {
            return Err(self.format_err("ncclSend", rc));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recv(
        &self,
        recvbuff: *mut c_void,
        count: usize,
        datatype: i32,
        peer: i32,
        comm: NcclCommHandle,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let f = self
            .nccl_recv
            .ok_or_else(|| "ncclRecv unavailable".to_string())?;
        let rc = f(recvbuff, count, datatype, peer, comm, stream);
        if rc != 0 {
            return Err(self.format_err("ncclRecv", rc));
        }
        Ok(())
    }

    pub fn group_start(&self) -> Result<(), String> {
        let f = self
            .nccl_group_start
            .ok_or_else(|| "ncclGroupStart unavailable".to_string())?;
        let rc = unsafe { f() };
        if rc != 0 {
            return Err(self.format_err("ncclGroupStart", rc));
        }
        Ok(())
    }

    pub fn group_end(&self) -> Result<(), String> {
        let f = self
            .nccl_group_end
            .ok_or_else(|| "ncclGroupEnd unavailable".to_string())?;
        let rc = unsafe { f() };
        if rc != 0 {
            return Err(self.format_err("ncclGroupEnd", rc));
        }
        Ok(())
    }
}

#[cfg(not(feature = "native"))]
#[derive(Clone, Debug, Default)]
pub struct DynamicNccl;

#[cfg(not(feature = "native"))]
impl DynamicNccl {
    pub fn from_empty() -> Self {
        Self
    }

    pub fn try_load() -> Self {
        Self
    }

    pub fn try_load_from_candidates(_candidates: &[String]) -> Self {
        Self
    }

    pub fn is_available(&self) -> bool {
        false
    }

    pub fn loaded_path(&self) -> Option<&str> {
        None
    }

    pub fn get_version(&self) -> Result<i32, String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    pub fn get_unique_id(&self) -> Result<NcclUniqueIdRaw, String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    pub fn comm_init_rank(
        &self,
        _nranks: i32,
        _comm_id: &NcclUniqueIdRaw,
        _rank: i32,
    ) -> Result<NcclCommHandle, String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    pub unsafe fn comm_destroy(&self, _comm: NcclCommHandle) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    pub unsafe fn comm_abort(&self, _comm: NcclCommHandle) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    pub unsafe fn comm_get_async_error(&self, _comm: NcclCommHandle) -> Result<i32, String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn all_reduce(
        &self,
        _sendbuff: *const c_void,
        _recvbuff: *mut c_void,
        _count: usize,
        _datatype: i32,
        _op: i32,
        _comm: NcclCommHandle,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn all_gather(
        &self,
        _sendbuff: *const c_void,
        _recvbuff: *mut c_void,
        _sendcount: usize,
        _datatype: i32,
        _comm: NcclCommHandle,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_scatter(
        &self,
        _sendbuff: *const c_void,
        _recvbuff: *mut c_void,
        _recvcount: usize,
        _datatype: i32,
        _op: i32,
        _comm: NcclCommHandle,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn broadcast(
        &self,
        _sendbuff: *const c_void,
        _recvbuff: *mut c_void,
        _count: usize,
        _datatype: i32,
        _root: i32,
        _comm: NcclCommHandle,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn send(
        &self,
        _sendbuff: *const c_void,
        _count: usize,
        _datatype: i32,
        _peer: i32,
        _comm: NcclCommHandle,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn recv(
        &self,
        _recvbuff: *mut c_void,
        _count: usize,
        _datatype: i32,
        _peer: i32,
        _comm: NcclCommHandle,
        _stream: *mut c_void,
    ) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    pub fn group_start(&self) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }

    pub fn group_end(&self) -> Result<(), String> {
        Err("DynamicNccl requires `--features native`".into())
    }
}



#[cfg(feature = "native")]
pub struct SparkFastExt {
    _lib: libloading::Library,
    pub has_pico12: bool,
    pub has_fast_moe: bool,
    pub w13_factors: Vec<*const f32>,
    pub w2_factors: Vec<*const f32>,
    f_fast_init: unsafe extern "C" fn(i32, i32, i32, i32, i32, i32, i32, *mut c_void) -> i32,
    f_pico12_pack_layer: unsafe extern "C" fn(
        i32, *const c_void, *const c_void, *const c_void, *const c_void,
        *const c_void, *const c_void, *const c_void, *const c_void,
        *const c_void, *mut c_void,
    ) -> i32,
    f_pico12_qkv: unsafe extern "C" fn(
        i32, *const c_void, *const c_void, *const c_void, i32,
        *mut c_void, *mut c_void, *mut c_void, *mut f32, *mut c_void, *mut c_void,
        *mut c_void, *mut c_void, *mut c_void,
    ) -> i32,
    f_dyn_conv_multi: unsafe extern "C" fn(
        *mut c_void, *const i32, *const c_void, *const c_void,
        *mut c_void, i32, i32, i32, i32, *mut c_void,
    ) -> i32,
    f_dyn_conv_varlen: unsafe extern "C" fn(
        *mut c_void, *const i32, *const i32, *const c_void, *const c_void,
        *const c_void, *mut c_void, i32, i32, i32, i32, *mut c_void,
    ) -> i32,
    f_pico12_wo: unsafe extern "C" fn(
        i32, *const c_void, *const c_void, *mut c_void, i32, *mut c_void,
    ) -> i32,
    f_make_factor: unsafe extern "C" fn(*const f32, f32, i32, *mut c_void) -> *mut c_void,
    f_moe_nvfp4: unsafe extern "C" fn(
        *const c_void, i32, *const i32, *const f32,
        *const c_void, *const c_void, *const f32,
        *const c_void, *const c_void, *const f32,
        *mut c_void, *mut c_void, i32, *mut c_void,
    ) -> i32,
    f_router: unsafe extern "C" fn(*const c_void, i32, *const c_void, *const f32, *mut i32, *mut f32, *mut c_void) -> i32,
    f_moe_mxfp8: unsafe extern "C" fn(
        *const c_void, i32, *const i32, *const f32,
        *const c_void, *const c_void,
        *const c_void, *const c_void,
        *mut c_void, *mut c_void, i32, *mut c_void,
    ) -> i32,
    f_conv_init_tables: unsafe extern "C" fn(
        i32, i32, i32, i32,
        *const *mut c_void, *const *mut c_void, *const *mut c_void, *mut c_void,
    ) -> i32,
    f_conv_snapshot_all: unsafe extern "C" fn(i32, *mut c_void) -> i32,
    f_conv_restore_replay_all: unsafe extern "C" fn(i32, i32, *mut c_void) -> i32,
    f_write_verify_meta_16: unsafe extern "C" fn(
        *const i32, i32, i32, i32,
        *mut i32, *mut i32, *mut i32, *mut i32, *mut i32, *mut i32, *mut c_void,
    ) -> i32,
    f_gates_pack_layer: unsafe extern "C" fn(
        i32,
        *const c_void, *const c_void, *const c_void, *const c_void,
        *const c_void, *const c_void, *const c_void, *const c_void,
        *const c_void, *const c_void, *const c_void, *const c_void,
        *const c_void, *const c_void, *const c_void, *const c_void,
        *mut c_void,
    ) -> i32,
    f_gates_msg_qkv_ptr: unsafe extern "C" fn(i32, i32) -> *mut f32,
    f_gates_xin3_ptr: unsafe extern "C" fn(i32, i32) -> *const c_void,
    f_gates_qkv_bf16: unsafe extern "C" fn(i32, *const f32, *const f32, *const f32, i32, *mut c_void) -> i32,
    f_gates_mlp_bf16: unsafe extern "C" fn(i32, *const f32, *const f32, i32, *mut c_void, *mut c_void) -> i32,
    f_pf_gates_qkv_bf16: unsafe extern "C" fn(
        i32, *const c_void, *const c_void, *const f32, i32, i32,
        *const c_void, *const c_void, *const f32, *const f32, *const f32,
        i32, f32, *mut c_void,
    ) -> i32,
    f_pf_gates_mlp_bf16: unsafe extern "C" fn(
        i32, *const c_void, *const c_void, *const c_void, *const f32, i32,
        *const c_void, *const c_void, *const f32,
        i32, f32, *mut c_void, *mut c_void,
    ) -> i32,
    f_attn_init: unsafe extern "C" fn(i32) -> i32,
    f_attn_pack_rel_proj: unsafe extern "C" fn(i32, *const c_void, *mut c_void) -> i32,
    f_paged_gqa3_attn_d128: unsafe extern "C" fn(
        i32,
        *const c_void, *const c_void, *const c_void,
        *const i32, *const i32, *const i32,
        *const c_void, *const f32, *const c_void, *mut c_void,
        i32, i32, i32, i32, f32, f32, *mut c_void,
    ) -> i32,
    f_tree_tables_init: unsafe extern "C" fn(
        i32, i32, i32, i32,
        *const *mut c_void, *const *mut c_void, *const *const i32,
        *const *mut c_void, *const *mut c_void,
    ) -> i32,
    f_set_tree_meta: unsafe extern "C" fn(i32, i32, i32, *const i8, *const u16, *const i8, *mut c_void) -> i32,
    f_tree_conv1d_static_bf16: unsafe extern "C" fn(
        *mut c_void, *const i32, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, *mut c_void,
    ) -> i32,
    f_tree_conv1d_dyn_bf16: unsafe extern "C" fn(
        *mut c_void, *const i32, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, i32, *mut c_void,
    ) -> i32,
    f_tree_conv1d_residual_add_bf16: unsafe extern "C" fn(
        *mut c_void, *const i32, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, *mut c_void,
    ) -> i32,
    f_kv_compact_path: unsafe extern "C" fn(i32, i32, *const i32, i32, *mut c_void) -> i32,
    f_aux_compact_path: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, i32, *const i32, i32, *mut c_void) -> i32,
    f_conv_replay_path: unsafe extern "C" fn(i32, *const i32, i32, *mut c_void) -> i32,
    f_batch_conv_init: unsafe extern "C" fn(i32, i32, i32, i32, i32, *const *mut c_void) -> i32,
    f_batch_conv_verify_ptr: unsafe extern "C" fn(i32, i32) -> *mut c_void,
    f_batch_conv_snapshot: unsafe extern "C" fn(*const i32, i32, *mut c_void) -> i32,
    f_batch_conv_restore_replay: unsafe extern "C" fn(*const i32, *const i32, *const i32, i32, *mut c_void) -> i32,
    f_batch_conv_restore_replay_paths: Option<unsafe extern "C" fn(*const i32, *const i32, *const i32, *const i32, i32, *mut c_void) -> i32>,
    f_set_batch_tree_meta: Option<unsafe extern "C" fn(i32, i32, *const i32, *const i32, *const i8, *const u16, *const i8, *mut c_void) -> i32>,
    f_batch_tree_conv1d_static_bf16: Option<unsafe extern "C" fn(*mut c_void, *const i32, *const i32, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, *mut c_void) -> i32>,
    f_batch_tree_conv1d_dyn_bf16: Option<unsafe extern "C" fn(*mut c_void, *const i32, *const i32, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, i32, *mut c_void) -> i32>,
    f_batch_tree_conv1d_residual_add_bf16: Option<unsafe extern "C" fn(*mut c_void, *const i32, *const i32, *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, i32, i32, *mut c_void) -> i32>,
    f_moe_batch_bf16: unsafe extern "C" fn(
        *const c_void, i32, *const i32, *const f32, i32,
        *const c_void, *const c_void, *const f32,
        *const c_void, *const c_void, *const f32,
        *mut c_void, i32, *mut c_void,
    ) -> i32,
    f_paged_gqa3_varlen_d128: unsafe extern "C" fn(
        i32, *const c_void, *const c_void, *const c_void,
        *const i32, *const i32, *const i32, *const i32,
        *const c_void, *const f32, *mut c_void,
        i32, i32, i32, i32, i32, f32, f32, *mut c_void,
    ) -> i32,
    f_moe_set_active_t: Option<unsafe extern "C" fn(i32, *mut c_void)>,
    f_bmoe_acc_ptr: Option<unsafe extern "C" fn() -> *mut c_void>,
    f_prefill_attn_seq_bf16: Option<unsafe extern "C" fn(
        *const c_void, *const c_void, *const c_void, *const i32,
        i32, i32, i32,
        *const c_void, *const c_void, *const f32, *mut c_void,
        i32, i32, i32, f32, *const c_void, *mut c_void,
    ) -> i32>,
    f_pf_attn_prep_bf16: Option<unsafe extern "C" fn(
        *mut c_void, *const c_void,
        *mut c_void, *const c_void,
        *const c_void, *const c_void,
        *const c_void, *const c_void,
        *const c_void, *const c_void,
        *mut c_void, *mut c_void,
        *mut c_void, *mut c_void,
        *const i32,
        i32, i32, i32, i32, i32,
        f32, f32, f32, i32, f32,
        *mut c_void,
    ) -> i32>,
    pub global_kv12s: bool,
    f_write_kv12s_varlen: Option<unsafe extern "C" fn(
        *const c_void, *const c_void,
        *mut c_void, *mut c_void,
        *const i32, *const i32, *const i32,
        i32, i32, *mut c_void,
    ) -> i32>,
    f_write_kv12s_multi: Option<unsafe extern "C" fn(
        *const c_void, *const c_void,
        *mut c_void, *mut c_void,
        *const i32, *const i32, *const i32,
        i32, i32, *mut c_void,
    ) -> i32>,
    f_paged_gqa3_multi_d128: Option<unsafe extern "C" fn(
        i32, *const c_void, *const c_void, *const c_void,
        *const i32, *const i32, *const i32,
        *const c_void, *const f32, *mut c_void,
        i32, i32, i32, i32, f32, f32, *mut c_void,
    ) -> i32>,
    f_set_batched_fp8_mode: Option<unsafe extern "C" fn(i32)>,
}

#[cfg(feature = "native")]
unsafe impl Send for SparkFastExt {}

#[cfg(feature = "native")]
impl SparkFastExt {
    pub fn try_load() -> Option<Self> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("SPARK_PLUG_DFLASH2_LIB") {
            if !p.trim().is_empty() {
                candidates.push(p);
            }
        }
        candidates.push("./libspark_plug_dflash2.so".to_string());
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p) = exe.parent() {
                candidates.push(p.join("libspark_plug_dflash2.so").to_string_lossy().to_string());
                if let Some(pp) = p.parent().and_then(|x| x.parent()) {
                    candidates.push(pp.join("libspark_plug_dflash2.so").to_string_lossy().to_string());
                }
            }
        }

        let mut loaded = None;
        for c in &candidates {
            if Path::new(c).exists() {
                if let Ok(lib) = unsafe { libloading::Library::new(c) } {
                    loaded = Some(lib);
                    break;
                }
            }
        }
        let lib = loaded?;
        unsafe {
            let f_fast_init = *lib.get(b"spark_plug_fast_init\0").ok()?;
            let f_pico12_pack_layer = *lib.get(b"spark_plug_pico12_pack_layer\0").ok()?;
            let f_pico12_qkv = *lib.get(b"spark_plug_pico12_qkv_bf16\0").ok()?;
            let f_pico12_wo = *lib.get(b"spark_plug_pico12_wo_bf16\0").ok()?;
            let f_dyn_conv_multi = *lib.get(b"spark_plug_short_conv1d_dyn_multi_bf16\0").ok()?;
            let f_dyn_conv_varlen = *lib.get(b"spark_plug_short_conv1d_dyn_varlen_bf16\0").ok()?;
            let f_make_factor = *lib.get(b"spark_plug_make_nvfp4_factor\0").ok()?;
            let f_moe_nvfp4 = *lib.get(b"spark_plug_moe_nvfp4_bf16\0").ok()?;
            let f_router = *lib.get(b"spark_plug_router_bf16\0").ok()?;
            let f_moe_mxfp8 = *lib.get(b"spark_plug_moe_mxfp8_bf16\0").ok()?;
            let f_conv_init_tables = *lib.get(b"spark_plug_conv_init_tables\0").ok()?;
            let f_conv_snapshot_all = *lib.get(b"spark_plug_conv_snapshot_all\0").ok()?;
            let f_conv_restore_replay_all = *lib.get(b"spark_plug_conv_restore_replay_all\0").ok()?;
            let f_write_verify_meta_16 = *lib.get(b"spark_plug_write_verify_meta_16\0").ok()?;
            let f_gates_pack_layer = *lib.get(b"spark_plug_gates_pack_layer\0").ok()?;
            let f_gates_msg_qkv_ptr = *lib.get(b"spark_plug_gates_msg_qkv_ptr\0").ok()?;
            let f_gates_xin3_ptr = *lib.get(b"spark_plug_gates_xin3_ptr\0").ok()?;
            let f_gates_qkv_bf16 = *lib.get(b"spark_plug_gates_qkv_bf16\0").ok()?;
            let f_gates_mlp_bf16 = *lib.get(b"spark_plug_gates_mlp_bf16\0").ok()?;
            let f_pf_gates_qkv_bf16 = *lib.get(b"spark_plug_pf_gates_qkv_bf16\0").ok()?;
            let f_pf_gates_mlp_bf16 = *lib.get(b"spark_plug_pf_gates_mlp_bf16\0").ok()?;
            let f_attn_init = *lib.get(b"spark_plug_attn_init\0").ok()?;
            let f_attn_pack_rel_proj = *lib.get(b"spark_plug_attn_pack_rel_proj\0").ok()?;
            let f_paged_gqa3_attn_d128 = *lib.get(b"spark_plug_paged_gqa3_attn_d128\0").ok()?;
            let f_tree_tables_init = *lib.get(b"spark_plug_tree_tables_init\0").ok()?;
            let f_set_tree_meta = *lib.get(b"spark_plug_set_tree_meta\0").ok()?;
            let f_tree_conv1d_static_bf16 = *lib.get(b"spark_plug_tree_conv1d_static_bf16\0").ok()?;
            let f_tree_conv1d_dyn_bf16 = *lib.get(b"spark_plug_tree_conv1d_dyn_bf16\0").ok()?;
            let f_tree_conv1d_residual_add_bf16 = *lib.get(b"spark_plug_tree_conv1d_residual_add_bf16\0").ok()?;
            let f_kv_compact_path = *lib.get(b"spark_plug_kv_compact_path\0").ok()?;
            let f_aux_compact_path = *lib.get(b"spark_plug_aux_compact_path\0").ok()?;
            let f_conv_replay_path = *lib.get(b"spark_plug_conv_replay_path\0").ok()?;
            let f_batch_conv_init = *lib.get(b"spark_plug_batch_conv_init\0").ok()?;
            let f_batch_conv_verify_ptr = *lib.get(b"spark_plug_batch_conv_verify_ptr\0").ok()?;
            let f_batch_conv_snapshot = *lib.get(b"spark_plug_batch_conv_snapshot\0").ok()?;
            let f_batch_conv_restore_replay = *lib.get(b"spark_plug_batch_conv_restore_replay\0").ok()?;
            let f_batch_conv_restore_replay_paths = lib.get(b"spark_plug_batch_conv_restore_replay_paths\0").ok().map(|s| *s);
            let f_set_batch_tree_meta = lib.get(b"spark_plug_set_batch_tree_meta\0").ok().map(|s| *s);
            let f_batch_tree_conv1d_static_bf16 = lib.get(b"spark_plug_batch_tree_conv1d_static_bf16\0").ok().map(|s| *s);
            let f_batch_tree_conv1d_dyn_bf16 = lib.get(b"spark_plug_batch_tree_conv1d_dyn_bf16\0").ok().map(|s| *s);
            let f_batch_tree_conv1d_residual_add_bf16 = lib.get(b"spark_plug_batch_tree_conv1d_residual_add_bf16\0").ok().map(|s| *s);
            let f_moe_batch_bf16 = *lib.get(b"spark_plug_moe_batch_bf16\0").ok()?;
            let f_paged_gqa3_varlen_d128 = *lib.get(b"spark_plug_paged_gqa3_varlen_d128\0").ok()?;
            let f_moe_set_active_t = lib.get(b"spark_plug_moe_set_active_t\0").ok().map(|s| *s);
            let f_bmoe_acc_ptr = lib.get(b"spark_plug_bmoe_acc_ptr\0").ok().map(|s| *s);
            let f_prefill_attn_seq_bf16 = lib.get(b"spark_plug_prefill_attn_seq_bf16\0").ok().map(|s| *s);
            let f_pf_attn_prep_bf16 = lib.get(b"spark_plug_pf_attn_prep_bf16\0").ok().map(|s| *s);
            let f_write_kv12s_varlen = lib.get(b"spark_plug_write_kv12s_varlen\0").ok().map(|s| *s);
            let f_write_kv12s_multi = lib.get(b"spark_plug_write_kv12s_multi\0").ok().map(|s| *s);
            let f_paged_gqa3_multi_d128 = lib.get(b"spark_plug_paged_gqa3_multi_d128\0").ok().map(|s| *s);
            let f_set_batched_fp8_mode = lib.get(b"spark_plug_set_batched_fp8_mode\0").ok().map(|s| *s);
            let global_kv12s = std::env::var("SPARK_PLUG_GLOBAL_KV12S").ok().as_deref() != Some("0")
                && f_write_kv12s_varlen.is_some()
                && f_write_kv12s_multi.is_some()
                && f_paged_gqa3_multi_d128.is_some();
            let no_pico = std::env::var("SPARK_PLUG_NO_PICO12").ok().as_deref() == Some("1");
            let no_moe = std::env::var("SPARK_PLUG_NO_FAST_MOE").ok().as_deref() == Some("1");
            Some(Self {
                _lib: lib,
                has_pico12: !no_pico,
                has_fast_moe: !no_moe,
                w13_factors: Vec::new(),
                w2_factors: Vec::new(),
                f_fast_init,
                f_pico12_pack_layer,
                f_pico12_qkv,
                f_pico12_wo,
                f_dyn_conv_multi,
                f_dyn_conv_varlen,
                f_make_factor,
                f_moe_nvfp4,
                f_router,
                f_moe_mxfp8,
                f_conv_init_tables,
                f_conv_snapshot_all,
                f_conv_restore_replay_all,
                f_write_verify_meta_16,
                f_gates_pack_layer,
                f_gates_msg_qkv_ptr,
                f_gates_xin3_ptr,
                f_gates_qkv_bf16,
                f_gates_mlp_bf16,
                f_pf_gates_qkv_bf16,
                f_pf_gates_mlp_bf16,
                f_attn_init,
                f_attn_pack_rel_proj,
                f_paged_gqa3_attn_d128,
                f_tree_tables_init,
                f_set_tree_meta,
                f_tree_conv1d_static_bf16,
                f_tree_conv1d_dyn_bf16,
                f_tree_conv1d_residual_add_bf16,
                f_kv_compact_path,
                f_aux_compact_path,
                f_conv_replay_path,
                f_batch_conv_init,
                f_batch_conv_verify_ptr,
                f_batch_conv_snapshot,
                f_batch_conv_restore_replay,
                f_batch_conv_restore_replay_paths,
                f_set_batch_tree_meta,
                f_batch_tree_conv1d_static_bf16,
                f_batch_tree_conv1d_dyn_bf16,
                f_batch_tree_conv1d_residual_add_bf16,
                f_moe_batch_bf16,
                f_paged_gqa3_varlen_d128,
                f_moe_set_active_t,
                f_bmoe_acc_ptr,
                f_prefill_attn_seq_bf16,
                f_pf_attn_prep_bf16,
                global_kv12s,
                f_write_kv12s_varlen,
                f_write_kv12s_multi,
                f_paged_gqa3_multi_d128,
                f_set_batched_fp8_mode,
            })
        }
    }

    pub fn bmoe_acc_ptr(&self) -> *mut c_void {
        if let Some(f) = self.f_bmoe_acc_ptr { unsafe { f() } } else { std::ptr::null_mut() }
    }

    pub fn init_pico12_state(
        &self, num_layers: i32, n_q: i32, n_r: i32, n_gate: i32, n_sink: i32, n_kv: i32, h: i32, stream: *mut c_void,
    ) -> i32 {
        unsafe { (self.f_fast_init)(num_layers, n_q, n_r, n_gate, n_sink, n_kv, h, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_pico12_layer(
        &self, layer_idx: i32,
        wq: *const c_void, wr: *const c_void, wgate: *const c_void, wsink: *const c_void,
        wk: *const c_void, wv: *const c_void, wk_dyn: *const c_void, wv_dyn: *const c_void,
        wo: *const c_void, stream: *mut c_void,
    ) -> i32 {
        unsafe { (self.f_pico12_pack_layer)(layer_idx, wq, wr, wgate, wsink, wk, wv, wk_dyn, wv_dyn, wo, stream) }
    }

    pub fn make_nvfp4_factor(&self, amax: *const f32, denom: f32, n_experts: i32, stream: *mut c_void) -> *const f32 {
        unsafe { (self.f_make_factor)(amax, denom, n_experts, stream) as *const f32 }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pico12_qkv_bf16(
        &self, layer_idx: i32,
        x_q: *const c_void, x_k: *const c_void, x_v: *const c_void, m: i32,
        out_q: *mut c_void, out_r: *mut c_void, out_gate: *mut c_void, out_sink_f32: *mut f32,
        out_k: *mut c_void, out_v: *mut c_void, out_k_dyn: *mut c_void, out_v_dyn: *mut c_void,
        stream: *mut c_void,
    ) -> i32 {
        (self.f_pico12_qkv)(layer_idx, x_q, x_k, x_v, m, out_q, out_r, out_gate, out_sink_f32, out_k, out_v, out_k_dyn, out_v_dyn, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn short_conv1d_dyn_multi_bf16(
        &self, states: *mut c_void, slot_ids: *const i32, static_w: *const c_void, dyn_w: *const c_void,
        io: *mut c_void, b: i32, h: i32, head_dim: i32, k_size: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_dyn_conv_multi)(states, slot_ids, static_w, dyn_w, io, b, h, head_dim, k_size, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn short_conv1d_dyn_varlen_bf16(
        &self, states: *mut c_void, seq_starts: *const i32, slot_ids: *const i32,
        static_w: *const c_void, dyn_w: *const c_void, x: *const c_void, out: *mut c_void,
        num_seqs: i32, h: i32, head_dim: i32, k_size: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_dyn_conv_varlen)(states, seq_starts, slot_ids, static_w, dyn_w, x, out, num_seqs, h, head_dim, k_size, stream)
    }

    pub fn conv_init_tables(
        &self, eff_layers: i32, kv_dim: i32, h_dim: i32, k_conv: i32,
        multi_4x: &[*mut c_void], single_4x: &[*mut c_void], verify_4x: &[*mut c_void],
        stream: *mut c_void,
    ) -> i32 {
        unsafe {
            (self.f_conv_init_tables)(
                eff_layers, kv_dim, h_dim, k_conv,
                multi_4x.as_ptr(), single_4x.as_ptr(), verify_4x.as_ptr(), stream,
            )
        }
    }

    pub unsafe fn conv_snapshot_all(&self, slot_id: i32, stream: *mut c_void) -> i32 {
        (self.f_conv_snapshot_all)(slot_id, stream)
    }

    pub unsafe fn conv_restore_replay_all(&self, slot_id: i32, q_len: i32, stream: *mut c_void) -> i32 {
        (self.f_conv_restore_replay_all)(slot_id, q_len, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn write_verify_meta_16(
        &self, h_toks: *const i32, t_len: i32, slot_id: i32, start_pos: i32,
        d_toks: *mut i32, d_tok_slots: *mut i32, d_tok_pos: *mut i32,
        d_seq_starts: *mut i32, d_kv_lens: *mut i32, d_seq_slots: *mut i32,
        stream: *mut c_void,
    ) -> i32 {
        (self.f_write_verify_meta_16)(
            h_toks, t_len, slot_id, start_pos,
            d_toks, d_tok_slots, d_tok_pos, d_seq_starts, d_kv_lens, d_seq_slots, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gates_pack_layer(
        &self, layer_idx: i32,
        q_down: *const c_void, q_forget: *const c_void, q_gain: *const c_void, q_norm: *const c_void,
        k_down: *const c_void, k_forget: *const c_void, k_gain: *const c_void, k_norm: *const c_void,
        v_down: *const c_void, v_forget: *const c_void, v_gain: *const c_void, v_norm: *const c_void,
        mlp_down: *const c_void, mlp_forget: *const c_void, mlp_gain: *const c_void, mlp_norm: *const c_void,
        stream: *mut c_void,
    ) -> i32 {
        unsafe {
            (self.f_gates_pack_layer)(
                layer_idx,
                q_down, q_forget, q_gain, q_norm,
                k_down, k_forget, k_gain, k_norm,
                v_down, v_forget, v_gain, v_norm,
                mlp_down, mlp_forget, mlp_gain, mlp_norm,
                stream,
            )
        }
    }

    pub unsafe fn gates_msg_qkv_ptr(&self, g: i32, m: i32) -> *mut f32 {
        (self.f_gates_msg_qkv_ptr)(g, m)
    }

    pub unsafe fn gates_xin3_ptr(&self, g: i32, m: i32) -> *const c_void {
        (self.f_gates_xin3_ptr)(g, m)
    }

    pub unsafe fn gates_qkv_bf16(
        &self, layer_idx: i32, h_q: *const f32, h_k: *const f32, h_v: *const f32, m: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_gates_qkv_bf16)(layer_idx, h_q, h_k, h_v, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pf_gates_qkv_bf16(
        &self,
        layer_idx: i32,
        stack: *const c_void,
        partial: *const c_void,
        q0_ptr: *const f32,
        has_kv_norms: i32,
        num_blocks: i32,
        bank0: *const c_void,
        bank1: *const c_void,
        mq_attn: *const f32,
        mq_k: *const f32,
        mq_v: *const f32,
        m: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32 {
        (self.f_pf_gates_qkv_bf16)(
            layer_idx, stack, partial, q0_ptr, has_kv_norms, num_blocks,
            bank0, bank1, mq_attn, mq_k, mq_v, m, eps, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pf_gates_mlp_bf16(
        &self,
        layer_idx: i32,
        stack: *const c_void,
        last: *const c_void,
        addend: *const c_void,
        mlp_q: *const f32,
        n_stack: i32,
        bank0: *const c_void,
        bank1: *const c_void,
        mq_mlp: *const f32,
        m: i32,
        eps: f32,
        out_mlp_bf16: *mut c_void,
        stream: *mut c_void,
    ) -> i32 {
        (self.f_pf_gates_mlp_bf16)(
            layer_idx, stack, last, addend, mlp_q, n_stack,
            bank0, bank1, mq_mlp, m, eps, out_mlp_bf16, stream,
        )
    }

    pub unsafe fn gates_mlp_bf16(
        &self, layer_idx: i32, h_mlp: *const f32, msg_mlp: *const f32, m: i32, out_mlp: *mut c_void, stream: *mut c_void,
    ) -> i32 {
        (self.f_gates_mlp_bf16)(layer_idx, h_mlp, msg_mlp, m, out_mlp, stream)
    }

    pub fn attn_init(&self, num_layers: i32) -> i32 {
        unsafe { (self.f_attn_init)(num_layers) }
    }

    pub fn attn_pack_rel_proj(&self, layer_idx: i32, rel_proj_bf16: *const c_void, stream: *mut c_void) -> i32 {
        unsafe { (self.f_attn_pack_rel_proj)(layer_idx, rel_proj_bf16, stream) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn tree_tables_init(
        &self, eff_layers: i32, max_bps: i32, kv_dim: i32, h_dim: i32,
        k_caches: &[*mut c_void], v_caches: &[*mut c_void], bts: &[*const i32],
        conv_multi: &[*mut c_void], conv_verify: &[*mut c_void],
    ) -> i32 {
        unsafe {
            (self.f_tree_tables_init)(
                eff_layers, max_bps, kv_dim, h_dim,
                k_caches.as_ptr(), v_caches.as_ptr(), bts.as_ptr(),
                conv_multi.as_ptr(), conv_verify.as_ptr(),
            )
        }
    }

    pub unsafe fn set_tree_meta(
        &self, is_tree: bool, skip_state_write: bool, m: i32,
        depth: *const i8, anc_mask: *const u16, conv_lags: *const i8, stream: *mut c_void,
    ) -> i32 {
        (self.f_set_tree_meta)(
            if is_tree { 1 } else { 0 },
            if skip_state_write { 1 } else { 0 },
            m, depth, anc_mask, conv_lags, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tree_conv1d_static_bf16(
        &self, states: *mut c_void, slot_ids: *const i32, weight: *const c_void,
        x: *const c_void, out: *mut c_void, save_x: *mut c_void, m: i32, h: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_tree_conv1d_static_bf16)(states, slot_ids, weight, x, out, save_x, m, h, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tree_conv1d_dyn_bf16(
        &self, states: *mut c_void, slot_ids: *const i32, weight: *const c_void, dyn_w: *const c_void,
        x: *const c_void, out: *mut c_void, save_x: *mut c_void, m: i32, h: i32, head_dim: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_tree_conv1d_dyn_bf16)(states, slot_ids, weight, dyn_w, x, out, save_x, m, h, head_dim, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tree_conv1d_residual_add_bf16(
        &self, states: *mut c_void, slot_ids: *const i32, weight: *const c_void,
        x: *const c_void, addend: *const c_void, partial: *const c_void, dst: *mut c_void, save_x: *mut c_void,
        m: i32, h: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_tree_conv1d_residual_add_bf16)(states, slot_ids, weight, x, addend, partial, dst, save_x, m, h, stream)
    }

    pub unsafe fn kv_compact_path(&self, slot_id: i32, start_pos: i32, path: &[i32], stream: *mut c_void) -> i32 {
        (self.f_kv_compact_path)(slot_id, start_pos, path.as_ptr(), path.len() as i32, stream)
    }

    pub unsafe fn aux_compact_path(
        &self, aux_ptrs: [*mut c_void; 4], h: i32, path: &[i32], stream: *mut c_void,
    ) -> i32 {
        (self.f_aux_compact_path)(aux_ptrs[0], aux_ptrs[1], aux_ptrs[2], aux_ptrs[3], h, path.as_ptr(), path.len() as i32, stream)
    }

    pub unsafe fn conv_replay_path(&self, slot_id: i32, path: &[i32], stream: *mut c_void) -> i32 {
        (self.f_conv_replay_path)(slot_id, path.as_ptr(), path.len() as i32, stream)
    }

    pub fn batch_conv_init(
        &self,
        eff_layers: i32,
        max_slots: i32,
        max_t: i32,
        kv_dim: i32,
        h_dim: i32,
        multi_ptrs: &[*mut c_void],
    ) -> i32 {
        unsafe {
            (self.f_batch_conv_init)(eff_layers, max_slots, max_t, kv_dim, h_dim, multi_ptrs.as_ptr())
        }
    }

    pub fn batch_conv_verify_ptr(&self, eff_idx: i32, kind: i32) -> *mut c_void {
        unsafe { (self.f_batch_conv_verify_ptr)(eff_idx, kind) }
    }

    pub unsafe fn batch_conv_snapshot(&self, slots: &[i32], stream: *mut c_void) -> i32 {
        (self.f_batch_conv_snapshot)(slots.as_ptr(), slots.len() as i32, stream)
    }

    pub unsafe fn batch_conv_restore_replay(
        &self,
        slots: &[i32],
        starts: &[i32],
        keeps: &[i32],
        stream: *mut c_void,
    ) -> i32 {
        (self.f_batch_conv_restore_replay)(
            slots.as_ptr(),
            starts.as_ptr(),
            keeps.as_ptr(),
            slots.len() as i32,
            stream,
        )
    }

    pub fn has_batch_tree_conv(&self) -> bool {
        self.f_set_batch_tree_meta.is_some()
            && self.f_batch_tree_conv1d_static_bf16.is_some()
            && self.f_batch_tree_conv1d_dyn_bf16.is_some()
            && self.f_batch_tree_conv1d_residual_add_bf16.is_some()
            && self.f_batch_conv_restore_replay_paths.is_some()
    }

    pub unsafe fn set_batch_tree_meta(
        &self, num_seqs: i32, skip_state_write: i32,
        is_tree: &[i32], ms: &[i32],
        depths_16x16: &[i8], anc_16x16: &[u16], lags_16x16x3: &[i8],
        stream: *mut c_void,
    ) -> i32 {
        if let Some(f) = self.f_set_batch_tree_meta {
            f(num_seqs, skip_state_write, is_tree.as_ptr(), ms.as_ptr(),
              depths_16x16.as_ptr(), anc_16x16.as_ptr(), lags_16x16x3.as_ptr(), stream)
        } else { -1 }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn batch_tree_conv1d_static_bf16(
        &self, states: *mut c_void, seq_starts: *const i32, slot_ids: *const i32, weight: *const c_void,
        x: *const c_void, out: *mut c_void, save_x: *mut c_void, num_seqs: i32, h: i32, stream: *mut c_void,
    ) -> i32 {
        if let Some(f) = self.f_batch_tree_conv1d_static_bf16 {
            f(states, seq_starts, slot_ids, weight, x, out, save_x, num_seqs, h, stream)
        } else { -1 }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn batch_tree_conv1d_dyn_bf16(
        &self, states: *mut c_void, seq_starts: *const i32, slot_ids: *const i32, weight: *const c_void, dyn_w: *const c_void,
        x: *const c_void, out: *mut c_void, save_x: *mut c_void, num_seqs: i32, h: i32, head_dim: i32, stream: *mut c_void,
    ) -> i32 {
        if let Some(f) = self.f_batch_tree_conv1d_dyn_bf16 {
            f(states, seq_starts, slot_ids, weight, dyn_w, x, out, save_x, num_seqs, h, head_dim, stream)
        } else { -1 }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn batch_tree_conv1d_residual_add_bf16(
        &self, states: *mut c_void, seq_starts: *const i32, slot_ids: *const i32, weight: *const c_void,
        x: *const c_void, addend: *const c_void, partial: *const c_void, dst: *mut c_void, save_x: *mut c_void,
        num_seqs: i32, h: i32, stream: *mut c_void,
    ) -> i32 {
        if let Some(f) = self.f_batch_tree_conv1d_residual_add_bf16 {
            f(states, seq_starts, slot_ids, weight, x, addend, partial, dst, save_x, num_seqs, h, stream)
        } else { -1 }
    }

    pub unsafe fn batch_conv_restore_replay_paths(
        &self, slots: &[i32], starts: &[i32], path_lens: &[i32], paths_16x16: &[i32], stream: *mut c_void,
    ) -> i32 {
        if let Some(f) = self.f_batch_conv_restore_replay_paths {
            f(slots.as_ptr(), starts.as_ptr(), path_lens.as_ptr(), paths_16x16.as_ptr(), slots.len() as i32, stream)
        } else { -1 }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn paged_gqa3_varlen_d128(
        &self,
        layer_idx: i32,
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        block_tables: *const i32, seq_starts: *const i32,
        kv_lens: *const i32, slot_ids: *const i32,
        r: *const c_void, sink_logits: *const f32, out: *mut c_void,
        num_seqs: i32, max_q_len: i32, max_blocks_per_seq: i32, swa_window: i32,
        log_n_floor: i32, log_alpha: f32, base_scale: f32,
        stream: *mut c_void,
    ) -> i32 {
        (self.f_paged_gqa3_varlen_d128)(
            layer_idx, q, k_cache, v_cache, block_tables, seq_starts, kv_lens, slot_ids,
            r, sink_logits, out, num_seqs, max_q_len, max_blocks_per_seq, swa_window,
            log_n_floor, log_alpha, base_scale, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prefill_attn_seq_bf16(
        &self,
        q: *const c_void,
        k_cache: *const c_void,
        v_cache: *const c_void,
        block_tables: *const i32,
        slot_id: i32,
        start_pos: i32,
        q_len: i32,
        r: *const c_void,
        rel_proj_bf16: *const c_void,
        sink_f32: *const f32,
        out: *mut c_void,
        max_bps: i32,
        swa_window: i32,
        log_n_floor: i32,
        log_alpha: f32,
        gate_opt: *const c_void,
        stream: *mut c_void,
    ) -> i32 {
        let Some(f) = self.f_prefill_attn_seq_bf16 else {
            return -99;
        };
        f(
            q, k_cache, v_cache, block_tables, slot_id, start_pos, q_len,
            r, rel_proj_bf16, sink_f32, out, max_bps, swa_window,
            log_n_floor, log_alpha, gate_opt, stream,
        )
    }

    pub unsafe fn moe_set_active_t(&self, active_t: i32, stream: *mut c_void) {
        if let Some(f) = self.f_moe_set_active_t {
            f(active_t, stream);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pf_attn_prep_bf16(
        &self,
        q: *mut c_void, q_scale: *const c_void,
        r: *mut c_void, r_scale: *const c_void,
        k_raw: *const c_void, v_raw: *const c_void,
        k_sconv: *const c_void, v_sconv: *const c_void,
        k_dyn: *const c_void, v_dyn: *const c_void,
        k_state: *mut c_void, v_state: *mut c_void,
        k_cache: *mut c_void, v_cache: *mut c_void,
        block_tables: *const i32,
        slot_id: i32, start_pos: i32, t: i32, max_bps: i32, swa_window: i32,
        qk_clip: f32, rel_clip: f32, v_eps: f32,
        log_n_floor: i32, log_alpha: f32,
        stream: *mut c_void,
    ) -> i32 {
        let Some(f) = self.f_pf_attn_prep_bf16 else {
            return -99;
        };
        f(
            q, q_scale, r, r_scale, k_raw, v_raw, k_sconv, v_sconv,
            k_dyn, v_dyn, k_state, v_state, k_cache, v_cache, block_tables,
            slot_id, start_pos, t, max_bps, swa_window,
            qk_clip, rel_clip, v_eps, log_n_floor, log_alpha, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn write_kv12s_varlen(
        &self,
        k_in: *const c_void, v_in: *const c_void,
        k_cache: *mut c_void, v_cache: *mut c_void,
        block_tables: *const i32,
        tok_slots: *const i32, tok_pos: *const i32,
        t: i32, max_bps: i32, stream: *mut c_void,
    ) -> i32 {
        let Some(f) = self.f_write_kv12s_varlen else { return -99; };
        f(k_in, v_in, k_cache, v_cache, block_tables, tok_slots, tok_pos, t, max_bps, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn write_kv12s_multi(
        &self,
        k_in: *const c_void, v_in: *const c_void,
        k_cache: *mut c_void, v_cache: *mut c_void,
        block_tables: *const i32,
        multi_pos: *const i32, slot_ids: *const i32,
        b: i32, max_bps: i32, stream: *mut c_void,
    ) -> i32 {
        let Some(f) = self.f_write_kv12s_multi else { return -99; };
        f(k_in, v_in, k_cache, v_cache, block_tables, multi_pos, slot_ids, b, max_bps, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn paged_gqa3_multi_d128(
        &self,
        layer_idx: i32,
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        block_tables: *const i32, multi_pos: *const i32, slot_ids: *const i32,
        r: *const c_void, sink_logits: *const f32, out: *mut c_void,
        num_seqs: i32, max_blocks_per_seq: i32, swa_window: i32,
        log_n_floor: i32, log_alpha: f32, base_scale: f32,
        stream: *mut c_void,
    ) -> i32 {
        let Some(f) = self.f_paged_gqa3_multi_d128 else { return -99; };
        f(layer_idx, q, k_cache, v_cache, block_tables, multi_pos, slot_ids,
          r, sink_logits, out, num_seqs, max_blocks_per_seq, swa_window,
          log_n_floor, log_alpha, base_scale, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_batch_bf16(
        &self,
        x_bf16: *const c_void,
        t: i32,
        topk_ids: *const i32,
        topk_weights: *const f32,
        fmt: i32,
        w13: *const c_void,
        w13_sc: *const c_void,
        w13_factor: *const f32,
        w2: *const c_void,
        w2_sc: *const c_void,
        w2_factor: *const f32,
        out_bf16: *mut c_void,
        inter_size: i32,
        stream: *mut c_void,
    ) -> i32 {
        (self.f_moe_batch_bf16)(
            x_bf16, t, topk_ids, topk_weights, fmt,
            w13, w13_sc, w13_factor, w2, w2_sc, w2_factor,
            out_bf16, inter_size, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn paged_gqa3_attn_d128(
        &self,
        layer_idx: i32,
        q: *const c_void, k_cache: *const c_void, v_cache: *const c_void,
        block_tables: *const i32, kv_lens: *const i32, slot_ids: *const i32,
        r: *const c_void, sink_logits: *const f32, gate: *const c_void, out: *mut c_void,
        m: i32, max_blocks_per_seq: i32, swa_window: i32,
        log_n_floor: i32, log_alpha: f32, base_scale: f32, stream: *mut c_void,
    ) -> i32 {
        (self.f_paged_gqa3_attn_d128)(
            layer_idx, q, k_cache, v_cache, block_tables, kv_lens, slot_ids,
            r, sink_logits, gate, out, m, max_blocks_per_seq, swa_window,
            log_n_floor, log_alpha, base_scale, stream,
        )
    }

    pub unsafe fn pico12_wo_bf16(
        &self, layer_idx: i32, attn_out: *const c_void, gate: *const c_void, out_bf16: *mut c_void, m: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_pico12_wo)(layer_idx, attn_out, gate, out_bf16, m, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_nvfp4_bf16(
        &self, x_bf16: *const c_void, m: i32, topk_ids: *const i32, topk_weights: *const f32,
        w13: *const c_void, w13_sc: *const c_void, w13_factor: *const f32,
        w2: *const c_void, w2_sc: *const c_void, w2_factor: *const f32,
        inter_bf16: *mut c_void, out_bf16: *mut c_void, inter_size: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_moe_nvfp4)(x_bf16, m, topk_ids, topk_weights, w13, w13_sc, w13_factor, w2, w2_sc, w2_factor, inter_bf16, out_bf16, inter_size, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn router_bf16(
        &self, x_bf16: *const c_void, m: i32, router_w: *const c_void, router_bias: *const f32,
        topk_ids: *mut i32, topk_weights: *mut f32, stream: *mut c_void,
    ) -> i32 {
        (self.f_router)(x_bf16, m, router_w, router_bias, topk_ids, topk_weights, stream)
    }

    pub unsafe fn moe_mxfp8_bf16(
        &self, x_bf16: *const c_void, m: i32, topk_ids: *const i32, topk_weights: *const f32,
        w13: *const c_void, w13_sc: *const c_void, w2: *const c_void, w2_sc: *const c_void,
        inter_bf16: *mut c_void, out_bf16: *mut c_void, inter_size: i32, stream: *mut c_void,
    ) -> i32 {
        (self.f_moe_mxfp8)(x_bf16, m, topk_ids, topk_weights, w13, w13_sc, w2, w2_sc, inter_bf16, out_bf16, inter_size, stream)
    }

    #[inline]
    pub unsafe fn set_batched_fp8_mode(&self, batched: bool) {
        if let Some(f) = self.f_set_batched_fp8_mode {
            f(if batched { 1 } else { 0 });
        }
    }

    #[inline]
    pub fn set_batched_fp8_mode_fn(&self) -> Option<unsafe extern "C" fn(i32)> {
        self.f_set_batched_fp8_mode
    }
}

#[cfg(feature = "native")]
pub struct DFlash2Bridge {
    _lib: libloading::Library,
    handle: *mut c_void,
    pub block_size: usize,
    pub keep_tail_default: usize,
    f_length: unsafe extern "C" fn(*mut c_void) -> i32,
    f_active_slot: unsafe extern "C" fn(*mut c_void) -> i32,
    f_reset: unsafe extern "C" fn(*mut c_void, i32),
    f_commit_aux: unsafe extern "C" fn(
        *mut c_void,
        i32,
        *const c_void,
        *const c_void,
        *const c_void,
        *const c_void,
        i32,
        i32,
        i32,
        *mut c_void,
    ) -> i32,
    f_propose_dp: unsafe extern "C" fn(
        *mut c_void,
        i32,
        f32,
        u64,
        i32,
        *mut i32,
        *mut i32,
        *mut c_void,
    ) -> i32,
    f_propose_tree: unsafe extern "C" fn(
        *mut c_void, i32, f32, u64, i32, *const i32, i32,
        *mut i32, *mut i32, *mut i8, *mut u16, *mut i8, *mut i32, *mut c_void,
    ) -> i32,
    f_has_batch: unsafe extern "C" fn(*mut c_void) -> i32,
    f_batch_slot_len: unsafe extern "C" fn(*mut c_void, i32) -> i32,
    f_batch_reset_slot: Option<unsafe extern "C" fn(*mut c_void, i32) -> i32>,
    f_batch_commit_varlen: unsafe extern "C" fn(
        *mut c_void, i32, *const i32, *const i32, *const i32, *const i32,
        *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void,
    ) -> i32,
    f_batch_propose: unsafe extern "C" fn(
        *mut c_void, i32, *const i32, *const i32, *const i32, *const i32,
        *mut i32, *mut i32, *mut c_void,
    ) -> i32,
    f_batch_propose_tree: Option<unsafe extern "C" fn(
        *mut c_void, i32, *const i32, *const i32, *const i32, *const i32,
        *mut i32, *mut i32, *mut i32, *mut i32, *mut i32, *mut c_void,
    ) -> i32>,
    f_is_8tap: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    f_commit_aux8: Option<unsafe extern "C" fn(
        *mut c_void, i32,
        *const c_void, *const c_void, *const c_void, *const c_void,
        *const c_void, *const c_void, *const c_void, *const c_void,
        i32, i32, i32, *mut c_void,
    ) -> i32>,
    f_ingest_tokens: Option<unsafe extern "C" fn(*mut c_void, i32, *const i32, i32, i32)>,
}

#[cfg(feature = "native")]
unsafe impl Send for DFlash2Bridge {}

#[cfg(feature = "native")]
impl DFlash2Bridge {
    pub fn try_load_from_env(
        lm_head_bf16: *const c_void,
        vocab: i32,
        h_dim: i32,
        embed_bf16: *const c_void,
        embed_norm_bf16: *const c_void,
        stream: *mut c_void,
    ) -> Option<Self> {
        let dir = std::env::var("SPARK_PLUG_DFLASH2_DIR").ok()?;
        let dir = dir.trim().to_string();
        if dir.is_empty() {
            return None;
        }
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("SPARK_PLUG_DFLASH2_LIB") {
            if !p.trim().is_empty() {
                candidates.push(p);
            }
        }
        candidates.push("./libspark_plug_dflash2.so".to_string());
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p) = exe.parent() {
                candidates.push(p.join("libspark_plug_dflash2.so").to_string_lossy().to_string());
                if let Some(pp) = p.parent().and_then(|x| x.parent()) {
                    candidates.push(pp.join("libspark_plug_dflash2.so").to_string_lossy().to_string());
                }
            }
        }

        let mut loaded = None;
        for c in &candidates {
            if Path::new(c).exists() {
                match unsafe { libloading::Library::new(c) } {
                    Ok(lib) => {
                        loaded = Some(lib);
                        break;
                    }
                    Err(e) => {
                        tracing::warn!(path = %c, err = %e, "Failed to dlopen libspark_plug_dflash2.so");
                    }
                }
            }
        }
        let lib = loaded?;
        unsafe {
            type CreateFn = unsafe extern "C" fn(
                *const c_char,
                *const c_void,
                i32,
                i32,
                *const c_void,
                *const c_void,
                *mut c_void,
            ) -> *mut c_void;
            type BlockSizeFn = unsafe extern "C" fn(*mut c_void) -> i32;
            type LenFn = unsafe extern "C" fn(*mut c_void) -> i32;
            type SlotFn = unsafe extern "C" fn(*mut c_void) -> i32;
            type ResetFn = unsafe extern "C" fn(*mut c_void, i32);
            type CommitFn = unsafe extern "C" fn(
                *mut c_void, i32,
                *const c_void, *const c_void, *const c_void, *const c_void,
                i32, i32, i32, *mut c_void,
            ) -> i32;
            type ProposeFn = unsafe extern "C" fn(
                *mut c_void, i32, f32, u64, i32, *mut i32, *mut i32, *mut c_void,
            ) -> i32;

            let f_create: CreateFn = *lib.get::<CreateFn>(b"spark_plug_dflash2_create\0").ok()?;
            let f_bs: BlockSizeFn = *lib.get::<BlockSizeFn>(b"spark_plug_dflash2_block_size\0").ok()?;
            let f_length: LenFn = *lib.get::<LenFn>(b"spark_plug_dflash2_length\0").ok()?;
            let f_active_slot: SlotFn = *lib.get::<SlotFn>(b"spark_plug_dflash2_active_slot\0").ok()?;
            let f_reset: ResetFn = *lib.get::<ResetFn>(b"spark_plug_dflash2_reset\0").ok()?;
            let f_commit_aux: CommitFn = *lib.get::<CommitFn>(b"spark_plug_dflash2_commit_aux\0").ok()?;
            let f_propose_dp: ProposeFn = *lib.get::<ProposeFn>(b"spark_plug_dflash2_propose_dp\0").ok()?;
            type ProposeTreeFn = unsafe extern "C" fn(
                *mut c_void, i32, f32, u64, i32, *const i32, i32,
                *mut i32, *mut i32, *mut i8, *mut u16, *mut i8, *mut i32, *mut c_void,
            ) -> i32;
            let f_propose_tree: ProposeTreeFn = *lib.get::<ProposeTreeFn>(b"spark_plug_dflash2_propose_tree\0").ok()?;
            type HasBatchFn = unsafe extern "C" fn(*mut c_void) -> i32;
            type BatchSlotLenFn = unsafe extern "C" fn(*mut c_void, i32) -> i32;
            type BatchCommitVarlenFn = unsafe extern "C" fn(
                *mut c_void, i32, *const i32, *const i32, *const i32, *const i32,
                *const c_void, *const c_void, *const c_void, *const c_void, *mut c_void,
            ) -> i32;
            type BatchProposeFn = unsafe extern "C" fn(
                *mut c_void, i32, *const i32, *const i32, *const i32, *const i32,
                *mut i32, *mut i32, *mut c_void,
            ) -> i32;
            let f_has_batch: HasBatchFn = *lib.get::<HasBatchFn>(b"spark_plug_batch_dflash2_has_batch\0").ok()?;
            let f_batch_slot_len: BatchSlotLenFn = *lib.get::<BatchSlotLenFn>(b"spark_plug_batch_dflash2_slot_len\0").ok()?;
            let f_batch_reset_slot = lib.get::<BatchSlotLenFn>(b"spark_plug_batch_dflash2_reset_slot\0").ok().map(|s| *s);
            let f_batch_commit_varlen: BatchCommitVarlenFn = *lib.get::<BatchCommitVarlenFn>(b"spark_plug_batch_dflash2_commit_varlen\0").ok()?;
            let f_batch_propose: BatchProposeFn = *lib.get::<BatchProposeFn>(b"spark_plug_batch_dflash2_propose\0").ok()?;
            type Is8TapFn = unsafe extern "C" fn(*mut c_void) -> i32;
            type Commit8Fn = unsafe extern "C" fn(
                *mut c_void, i32,
                *const c_void, *const c_void, *const c_void, *const c_void,
                *const c_void, *const c_void, *const c_void, *const c_void,
                i32, i32, i32, *mut c_void,
            ) -> i32;
            type BatchProposeTreeFn = unsafe extern "C" fn(
                *mut c_void, i32, *const i32, *const i32, *const i32, *const i32,
                *mut i32, *mut i32, *mut i32, *mut i32, *mut i32, *mut c_void,
            ) -> i32;
            let f_batch_propose_tree = lib.get::<BatchProposeTreeFn>(b"spark_plug_batch_dflash2_propose_tree\0").ok().map(|s| *s);
            let f_is_8tap = lib.get::<Is8TapFn>(b"spark_plug_dflash2_is_8tap\0").ok().map(|s| *s);
            let f_commit_aux8 = lib.get::<Commit8Fn>(b"spark_plug_dflash2_commit_aux8\0").ok().map(|s| *s);
            type IngestTokensFn = unsafe extern "C" fn(*mut c_void, i32, *const i32, i32, i32);
            let f_ingest_tokens = lib.get::<IngestTokensFn>(b"spark_plug_dflash2_ingest_tokens\0").ok().map(|s| *s);

            let dir_c = CString::new(dir.as_str()).ok()?;
            let handle = f_create(
                dir_c.as_ptr(),
                lm_head_bf16,
                vocab,
                h_dim,
                embed_bf16,
                embed_norm_bf16,
                stream,
            );
            if handle.is_null() {
                tracing::warn!(dir = %dir, "spark_plug_dflash2_create returned null");
                return None;
            }
            let bs = f_bs(handle).max(2) as usize;
            let mut has_global_layers = false;
            if let Ok(raw_cfg) = std::fs::read_to_string(Path::new(&dir).join("config.json")) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_cfg) {
                    if val
                        .get("dflash_global_config")
                        .and_then(|gc| gc.get("global_layers"))
                        .and_then(|gl| gl.as_array())
                        .is_some_and(|arr| !arr.is_empty())
                    {
                        has_global_layers = true;
                    } else if val
                        .get("layer_types")
                        .and_then(|lt| lt.as_array())
                        .is_some_and(|arr| arr.iter().any(|x| x.as_str() == Some("full_attention")))
                    {
                        has_global_layers = true;
                    }
                }
            }
            let keep_tail_default = if has_global_layers { 16384 } else { 2048 };
            tracing::info!(dir = %dir, block_size = bs, has_global_layers = has_global_layers, keep_tail_default = keep_tail_default, "Spark native DFlash2 bridge initialized");
            Some(Self {
                _lib: lib,
                handle,
                block_size: bs,
                keep_tail_default,
                f_length,
                f_active_slot,
                f_reset,
                f_commit_aux,
                f_propose_dp,
                f_propose_tree,
                f_has_batch,
                f_batch_slot_len,
                f_batch_reset_slot,
                f_batch_commit_varlen,
                f_batch_propose,
                f_batch_propose_tree,
                f_is_8tap,
                f_commit_aux8,
                f_ingest_tokens,
            })
        }
    }

    pub fn is_synced(&self, slot_id: usize, pos: usize) -> bool {
        unsafe {
            (self.f_active_slot)(self.handle) == slot_id as i32
                && (self.f_length)(self.handle) == pos as i32
        }
    }

    pub fn reset(&self, slot_id: usize) {
        unsafe { (self.f_reset)(self.handle, slot_id as i32) }
    }

    pub fn ingest_tokens(&self, slot_id: usize, tokens: &[i32], reset_first: bool) {
        if let Some(f) = self.f_ingest_tokens {
            let ptr = if tokens.is_empty() { std::ptr::null() } else { tokens.as_ptr() };
            unsafe {
                f(
                    self.handle,
                    slot_id as i32,
                    ptr,
                    tokens.len() as i32,
                    if reset_first { 1 } else { 0 },
                )
            }
        }
    }

    pub fn is_8tap(&self) -> bool {
        if let Some(f) = self.f_is_8tap {
            unsafe { f(self.handle) != 0 }
        } else {
            false
        }
    }

    pub fn commit_aux8(
        &self,
        slot_id: usize,
        aux8: [*const c_void; 8],
        n: usize,
        start: usize,
        is_decode: bool,
        stream: *mut c_void,
    ) -> i32 {
        if let Some(f) = self.f_commit_aux8 {
            unsafe {
                f(
                    self.handle,
                    slot_id as i32,
                    aux8[0], aux8[1], aux8[2], aux8[3],
                    aux8[4], aux8[5], aux8[6], aux8[7],
                    n as i32,
                    start as i32,
                    if is_decode { 1 } else { 0 },
                    stream,
                )
            }
        } else {
            self.commit_aux(slot_id, [aux8[0], aux8[3], aux8[6], aux8[7]], n, start, is_decode, stream)
        }
    }

    pub fn commit_aux(
        &self,
        slot_id: usize,
        aux: [*const c_void; 4],
        n: usize,
        start: usize,
        is_decode: bool,
        stream: *mut c_void,
    ) -> i32 {
        unsafe {
            (self.f_commit_aux)(
                self.handle,
                slot_id as i32,
                aux[0],
                aux[1],
                aux[2],
                aux[3],
                n as i32,
                start as i32,
                if is_decode { 1 } else { 0 },
                stream,
            )
        }
    }

    pub fn propose_tree(
        &self,
        anchor_tok: i32,
        temperature: f32,
        seed: u64,
        max_m: usize,
        history: &[i32],
        stream: *mut c_void,
    ) -> Result<(Vec<i32>, Vec<i32>, Vec<i8>, Vec<u16>, Vec<i8>), String> {
        let mut tokens = [0i32; 16];
        let mut parent = [-1i32; 16];
        let mut depth = [0i8; 16];
        let mut anc_mask = [0u16; 16];
        let mut conv_lags = [0i8; 48];
        let mut out_m: i32 = 0;
        let rc = unsafe {
            (self.f_propose_tree)(
                self.handle,
                anchor_tok,
                temperature,
                seed,
                max_m.clamp(2, 16) as i32,
                if history.is_empty() { std::ptr::null() } else { history.as_ptr() },
                history.len() as i32,
                tokens.as_mut_ptr(),
                parent.as_mut_ptr(),
                depth.as_mut_ptr(),
                anc_mask.as_mut_ptr(),
                conv_lags.as_mut_ptr(),
                &mut out_m,
                stream,
            )
        };
        if rc != 0 || out_m < 2 || out_m > 16 {
            return Err(format!("spark_plug_dflash2_propose_tree failed rc={} out_m={}", rc, out_m));
        }
        let m = out_m as usize;
        Ok((
            tokens[..m].to_vec(),
            parent[..m].to_vec(),
            depth[..m].to_vec(),
            anc_mask[..m].to_vec(),
            conv_lags[..m * 3].to_vec(),
        ))
    }

    pub fn propose_dp(
        &self,
        anchor_tok: i32,
        temperature: f32,
        seed: u64,
        max_draft_k: usize,
        stream: *mut c_void,
    ) -> Result<Vec<i32>, String> {
        let mut buf = [0i32; 16];
        let mut out_len: i32 = 0;
        let rc = unsafe {
            (self.f_propose_dp)(
                self.handle,
                anchor_tok,
                temperature,
                seed,
                max_draft_k.min(15) as i32,
                buf.as_mut_ptr(),
                &mut out_len,
                stream,
            )
        };
        if rc != 0 {
            return Err(format!("spark_plug_dflash2_propose_dp failed rc={}", rc));
        }
        let n = (out_len.max(0) as usize).min(15);
        Ok(buf[..n].to_vec())
    }

    pub fn has_batch(&self) -> bool {
        unsafe { (self.f_has_batch)(self.handle) != 0 }
    }

    pub fn batch_slot_len(&self, slot_id: usize) -> i32 {
        unsafe { (self.f_batch_slot_len)(self.handle, slot_id as i32) }
    }

    pub fn batch_reset_slot(&self, slot_id: usize) {
        if let Some(f) = self.f_batch_reset_slot {
            unsafe { let _ = f(self.handle, slot_id as i32); }
        }
    }

    pub fn batch_commit_varlen(
        &self,
        slots: &[i32],
        start_pos: &[i32],
        aux_row_start: &[i32],
        counts: &[i32],
        aux: [*const c_void; 4],
        stream: *mut c_void,
    ) -> i32 {
        if slots.is_empty() {
            return 0;
        }
        unsafe {
            (self.f_batch_commit_varlen)(
                self.handle,
                slots.len() as i32,
                slots.as_ptr(),
                start_pos.as_ptr(),
                aux_row_start.as_ptr(),
                counts.as_ptr(),
                aux[0],
                aux[1],
                aux[2],
                aux[3],
                stream,
            )
        }
    }

    pub fn has_batch_tree(&self) -> bool {
        self.has_batch() && self.f_batch_propose_tree.is_some()
    }

    pub fn batch_propose_tree(
        &self,
        slots: &[i32],
        anchors: &[i32],
        pos: &[i32],
        max_drafts: &[i32],
        stream: *mut c_void,
    ) -> Result<Vec<(Vec<u32>, Vec<i32>, Vec<i32>, bool)>, String> {
        let Some(f_tree) = self.f_batch_propose_tree else {
            return Err("spark_plug_batch_dflash2_propose_tree missing".into());
        };
        let n = slots.len();
        if n == 0 || n > 16 {
            return Err(format!("batch_propose_tree invalid n={}", n));
        }
        let mut out_toks = vec![0i32; n * 16];
        let mut out_pars = vec![-1i32; n * 16];
        let mut out_deps = vec![0i32; n * 16];
        let mut out_lens = vec![0i32; n];
        let mut out_is_tree = vec![0i32; n];
        let rc = unsafe {
            f_tree(
                self.handle, n as i32,
                slots.as_ptr(), anchors.as_ptr(), pos.as_ptr(), max_drafts.as_ptr(),
                out_toks.as_mut_ptr(), out_pars.as_mut_ptr(), out_deps.as_mut_ptr(),
                out_lens.as_mut_ptr(), out_is_tree.as_mut_ptr(), stream,
            )
        };
        if rc != 0 {
            return Err(format!("spark_plug_batch_dflash2_propose_tree failed rc={}", rc));
        }
        let mut res = Vec::with_capacity(n);
        for i in 0..n {
            let cnt = (out_lens[i].max(1) as usize).min(16);
            let toks: Vec<u32> = out_toks[i * 16..i * 16 + cnt].iter().map(|&t| t.max(0) as u32).collect();
            let pars: Vec<i32> = out_pars[i * 16..i * 16 + cnt].to_vec();
            let deps: Vec<i32> = out_deps[i * 16..i * 16 + cnt].to_vec();
            res.push((toks, pars, deps, out_is_tree[i] != 0));
        }
        Ok(res)
    }

    pub fn batch_propose(
        &self,
        slots: &[i32],
        anchors: &[i32],
        pos: &[i32],
        max_drafts: &[i32],
        stream: *mut c_void,
    ) -> Result<Vec<Vec<u32>>, String> {
        let n = slots.len();
        if n == 0 || n > 16 {
            return Err(format!("batch_propose invalid n={}", n));
        }
        let mut out_tokens = vec![0i32; n * 15];
        let mut out_lens = vec![0i32; n];
        let rc = unsafe {
            (self.f_batch_propose)(
                self.handle,
                n as i32,
                slots.as_ptr(),
                anchors.as_ptr(),
                pos.as_ptr(),
                max_drafts.as_ptr(),
                out_tokens.as_mut_ptr(),
                out_lens.as_mut_ptr(),
                stream,
            )
        };
        if rc != 0 {
            return Err(format!("spark_plug_batch_dflash2_propose failed rc={}", rc));
        }
        let mut res = Vec::with_capacity(n);
        for i in 0..n {
            let len = (out_lens[i].max(0) as usize).min(15);
            let mut v = Vec::with_capacity(len);
            for j in 0..len {
                v.push(out_tokens[i * 15 + j].max(0) as u32);
            }
            res.push(v);
        }
        Ok(res)
    }
}

