//! Unified Paged KV-Cache Manager, Hybrid SWA/ShortConv/DSpark Pool,
//! Pure-Rust Collision-Resistant Block Hashing, and FP8/INT8/INT4 KV Quantization.
//!
//! Covers M3.2 gaps `#71`–`#74`, `#76`–`#81`, `#84`–`#87`, `#89`–`#90`, `#97`,
//! plus `#91` (`reset_prefix_cache`) and `#96` (`KVCacheEvent`) hooks.

use crate::inkling_engine::config::{InklingConfig, KvCacheDtype, PrefixHashAlgo};
use crate::kv_locality::{CacheTier, KVCacheEvent, KvLocalityIndex};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use rustc_hash::FxHashMap;
use std::collections::HashSet;
use std::sync::Arc;

thread_local! {
    static PENDING_GROUP_CAPS: RefCell<Option<Vec<usize>>> = const { RefCell::new(None) };
}

/// RAII guard that clears any unconsumed thread-local per-group KV block caps on drop.
pub struct ScopedGroupBlockCapsGuard;

impl Drop for ScopedGroupBlockCapsGuard {
    fn drop(&mut self) {
        PENDING_GROUP_CAPS.with(|cell| {
            *cell.borrow_mut() = None;
        });
    }
}

/// Supply decoupled per-group block caps (`gid -> max_blocks`) for the next `KVCacheManager::new`
/// invoked on the current thread (used when `KVCacheConfig` crosses `EngineCore::spawn_with_lora`).
pub fn set_next_kv_manager_group_caps(caps: Vec<usize>) -> ScopedGroupBlockCapsGuard {
    PENDING_GROUP_CAPS.with(|cell| {
        *cell.borrow_mut() = Some(caps);
    });
    ScopedGroupBlockCapsGuard
}

/// Legacy fixed block size constant preserved for `runner.rs` compatibility.
pub const KV_BLOCK_TOKENS: usize = 16;

/// Sentinel block ID representing an out-of-window / unallocated SWA block slot (#81).
pub const NULL_BLOCK_ID: u32 = u32::MAX;

/// Supported configurable KV block sizes (#71).
pub const SUPPORTED_BLOCK_SIZES: [usize; 4] = [16, 32, 64, 128];

/// Minimum alignment (bytes) for physical KV pages in `UnifiedPagePool` (#84).
pub const UNIFIED_PAGE_ALIGNMENT: usize = 256;

/// Sequence identifier used by `KVCacheManager`.
pub type SeqId = u64;

/// Logical block identifier inside `KVCacheManager` (`Vec<BlockEntry>` index).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LogicalBlockId(pub u32);

/// Physical page identifier inside `UnifiedPagePool` (#84).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PhysicalPageId(pub u32);

// ---------------------------------------------------------------------------
// #77 Pure-Rust SHA-256 (FIPS 180-4) & xxHash64 + Chained Block Hashing
// ---------------------------------------------------------------------------

/// Hardware-accelerated FIPS 180-4 SHA-256 hasher backed by `ring::digest::SHA256`.
pub struct Sha256Hasher {
    ctx: ring::digest::Context,
}

impl Default for Sha256Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Hasher {
    pub fn new() -> Self {
        Self {
            ctx: ring::digest::Context::new(&ring::digest::SHA256),
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.ctx.update(data);
    }

    pub fn finalize(self) -> [u8; 32] {
        let digest = self.ctx.finish();
        let mut out = [0u8; 32];
        out.copy_from_slice(digest.as_ref());
        out
    }
}

/// Hardware-accelerated FIPS 180-4 SHA-256 digest (#77).
pub fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    let digest = ring::digest::digest(&ring::digest::SHA256, input);
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

const PRIME64_1: u64 = 0x9E37_79B1_85EB_CA87;
const PRIME64_2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const PRIME64_3: u64 = 0x1656_67B1_9E37_79F9;
const PRIME64_4: u64 = 0x85EB_CA77_C2B2_AE63;
const PRIME64_5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline]
fn xxh64_round(acc: u64, input: u64) -> u64 {
    acc.wrapping_add(input.wrapping_mul(PRIME64_2))
        .rotate_left(31)
        .wrapping_mul(PRIME64_1)
}

#[inline]
fn xxh64_merge_round(acc: u64, val: u64) -> u64 {
    let v = xxh64_round(0, val);
    (acc ^ v)
        .wrapping_mul(PRIME64_1)
        .wrapping_add(PRIME64_4)
}

#[inline]
fn xxh64_avalanche(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(PRIME64_2);
    h ^= h >> 29;
    h = h.wrapping_mul(PRIME64_3);
    h ^= h >> 32;
    h
}

/// Streaming pure-Rust xxHash64 hasher (#77, also reused by `kv_connector.rs`).
#[derive(Debug, Clone)]
pub struct XxHash64 {
    seed: u64,
    total_len: u64,
    v1: u64,
    v2: u64,
    v3: u64,
    v4: u64,
    mem: [u8; 32],
    mem_size: usize,
}

impl XxHash64 {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            total_len: 0,
            v1: seed.wrapping_add(PRIME64_1).wrapping_add(PRIME64_2),
            v2: seed.wrapping_add(PRIME64_2),
            v3: seed,
            v4: seed.wrapping_sub(PRIME64_1),
            mem: [0u8; 32],
            mem_size: 0,
        }
    }

    pub fn update(&mut self, mut input: &[u8]) {
        self.total_len = self.total_len.wrapping_add(input.len() as u64);
        if self.mem_size + input.len() < 32 {
            self.mem[self.mem_size..self.mem_size + input.len()].copy_from_slice(input);
            self.mem_size += input.len();
            return;
        }
        if self.mem_size > 0 {
            let fill = 32 - self.mem_size;
            self.mem[self.mem_size..32].copy_from_slice(&input[..fill]);
            let lane0 = u64::from_le_bytes(self.mem[0..8].try_into().unwrap());
            let lane1 = u64::from_le_bytes(self.mem[8..16].try_into().unwrap());
            let lane2 = u64::from_le_bytes(self.mem[16..24].try_into().unwrap());
            let lane3 = u64::from_le_bytes(self.mem[24..32].try_into().unwrap());
            self.v1 = xxh64_round(self.v1, lane0);
            self.v2 = xxh64_round(self.v2, lane1);
            self.v3 = xxh64_round(self.v3, lane2);
            self.v4 = xxh64_round(self.v4, lane3);
            self.mem_size = 0;
            input = &input[fill..];
        }
        while input.len() >= 32 {
            let lane0 = u64::from_le_bytes(input[0..8].try_into().unwrap());
            let lane1 = u64::from_le_bytes(input[8..16].try_into().unwrap());
            let lane2 = u64::from_le_bytes(input[16..24].try_into().unwrap());
            let lane3 = u64::from_le_bytes(input[24..32].try_into().unwrap());
            self.v1 = xxh64_round(self.v1, lane0);
            self.v2 = xxh64_round(self.v2, lane1);
            self.v3 = xxh64_round(self.v3, lane2);
            self.v4 = xxh64_round(self.v4, lane3);
            input = &input[32..];
        }
        if !input.is_empty() {
            self.mem[..input.len()].copy_from_slice(input);
            self.mem_size = input.len();
        }
    }

    pub fn finish(&self) -> u64 {
        let mut h = if self.total_len >= 32 {
            let mut acc = self
                .v1
                .rotate_left(1)
                .wrapping_add(self.v2.rotate_left(7))
                .wrapping_add(self.v3.rotate_left(12))
                .wrapping_add(self.v4.rotate_left(18));
            acc = xxh64_merge_round(acc, self.v1);
            acc = xxh64_merge_round(acc, self.v2);
            acc = xxh64_merge_round(acc, self.v3);
            acc = xxh64_merge_round(acc, self.v4);
            acc
        } else {
            self.seed.wrapping_add(PRIME64_5)
        };
        h = h.wrapping_add(self.total_len);

        let mut p = &self.mem[..self.mem_size];
        while p.len() >= 8 {
            let k1 = xxh64_round(0, u64::from_le_bytes(p[..8].try_into().unwrap()));
            h ^= k1;
            h = h
                .rotate_left(27)
                .wrapping_mul(PRIME64_1)
                .wrapping_add(PRIME64_4);
            p = &p[8..];
        }
        if p.len() >= 4 {
            let v = u32::from_le_bytes(p[..4].try_into().unwrap()) as u64;
            h ^= v.wrapping_mul(PRIME64_1);
            h = h
                .rotate_left(23)
                .wrapping_mul(PRIME64_2)
                .wrapping_add(PRIME64_3);
            p = &p[4..];
        }
        for &b in p {
            h ^= (b as u64).wrapping_mul(PRIME64_5);
            h = h.rotate_left(11).wrapping_mul(PRIME64_1);
        }
        xxh64_avalanche(h)
    }
}

/// Pure-Rust xxHash64 over `input` with `seed` (#77).
pub fn xxhash64_bytes(input: &[u8], seed: u64) -> u64 {
    let mut h = XxHash64::new(seed);
    h.update(input);
    h.finish()
}

/// Collision-resistant block hash supporting SHA-256 and xxHash64 (#77).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BlockHash {
    Sha256([u8; 32]),
    Xxhash64(u64),
}

impl BlockHash {
    /// Compact 64-bit representation for `KVCacheEvent` and locality indices (#96).
    pub fn as_u64(&self) -> u64 {
        match *self {
            Self::Sha256(b) => u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            Self::Xxhash64(v) => v,
        }
    }

    /// Filename-safe deterministic hex representation (distinct across SHA-256 & xxHash64).
    pub fn to_hex(&self) -> String {
        match self {
            Self::Sha256(bytes) => {
                let mut s = String::with_capacity(7 + 64);
                s.push_str("sha256_");
                for &b in bytes {
                    use std::fmt::Write;
                    let _ = write!(s, "{:02x}", b);
                }
                s
            }
            Self::Xxhash64(v) => format!("xxh64_{:016x}", v),
        }
    }
}

/// Extra isolation dimensions mixed into every block hash (#77).
///
/// `lora_int_id` (default `0`) and `mm_content_hash` (default `None`) act as
/// Wave 5/6 schema hooks with zero Wave 5/6 execution logic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct BlockHashExtra {
    pub lora_int_id: u32,
    pub mm_content_hash: Option<[u8; 32]>,
    pub cache_salt: Option<u64>,
}

/// Token-span descriptor for a multimodal item used during per-block prefix hashing (#245).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MmBlockHashSpan {
    pub offset: usize,
    pub len: usize,
    pub content_hash: [u8; 32],
}

/// Derive effective `BlockHashExtra` for block `[blk_start, blk_end)` by mixing any
/// overlapping `MmBlockHashSpan`s deterministically into `mm_content_hash` (#245).
///
/// Blocks strictly before or after all MM spans retain `base.mm_content_hash` unchanged.
pub fn effective_block_extra(
    mut base: BlockHashExtra,
    mm_spans: &[MmBlockHashSpan],
    blk_start: usize,
    blk_end: usize,
) -> BlockHashExtra {
    if mm_spans.is_empty() || blk_start >= blk_end {
        return base;
    }
    let mut overlapping: Vec<&MmBlockHashSpan> = mm_spans
        .iter()
        .filter(|sp| sp.len > 0 && sp.offset < blk_end && sp.offset.saturating_add(sp.len) > blk_start)
        .collect();
    if overlapping.is_empty() {
        return base;
    }
    overlapping.sort_by_key(|sp| sp.offset);
    let mut h = Sha256Hasher::new();
    h.update(b"SPARK_PLUG_MM_BLK_V1");
    if let Some(prev) = base.mm_content_hash {
        h.update(&[1u8]);
        h.update(&prev);
    } else {
        h.update(&[0u8]);
    }
    for sp in overlapping {
        let ov_start = blk_start.max(sp.offset);
        let ov_end = blk_end.min(sp.offset.saturating_add(sp.len));
        let local_rel_start = (ov_start - blk_start) as u32;
        let ov_len = (ov_end - ov_start) as u32;
        let span_rel_offset = (ov_start - sp.offset) as u32;
        h.update(&sp.content_hash);
        h.update(&local_rel_start.to_le_bytes());
        h.update(&ov_len.to_le_bytes());
        h.update(&span_rel_offset.to_le_bytes());
    }
    base.mm_content_hash = Some(h.finalize());
    base
}

/// Deterministic helper converting a string tenant/namespace salt into `u64`.
pub fn hash_cache_salt(salt: &str) -> u64 {
    xxhash64_bytes(salt.as_bytes(), 0x9E37_79B9_7F4A_7C15)
}

#[derive(Debug, Clone, Copy)]
pub struct BlockHashKey<'a> {
    pub parent_hash: Option<BlockHash>,
    pub token_ids: &'a [u32],
    pub block_size: usize,
    pub extra: BlockHashExtra,
}

fn feed_block_hash_key(key: &BlockHashKey<'_>, feed: &mut dyn FnMut(&[u8])) {
    feed(b"SPARK_PLUG_KV_BLK_V1");
    feed(&(key.block_size as u32).to_le_bytes());
    match key.parent_hash {
        None => feed(&[0u8]),
        Some(BlockHash::Sha256(b)) => {
            feed(&[1u8]);
            feed(&b);
        }
        Some(BlockHash::Xxhash64(v)) => {
            feed(&[2u8]);
            feed(&v.to_le_bytes());
        }
    }
    match key.extra.cache_salt {
        None => feed(&[0u8]),
        Some(s) => {
            feed(&[1u8]);
            feed(&s.to_le_bytes());
        }
    }
    feed(&key.extra.lora_int_id.to_le_bytes());
    match key.extra.mm_content_hash {
        None => feed(&[0u8]),
        Some(mm) => {
            feed(&[1u8]);
            feed(&mm);
        }
    }
    feed(&(key.token_ids.len() as u32).to_le_bytes());
    for &tok in key.token_ids {
        feed(&tok.to_le_bytes());
    }
}

/// Compute chained block hash for a single block (#77).
pub fn compute_block_hash(algo: PrefixHashAlgo, key: &BlockHashKey<'_>) -> BlockHash {
    match algo {
        PrefixHashAlgo::Sha256 => {
            let mut h = Sha256Hasher::new();
            feed_block_hash_key(key, &mut |bytes| h.update(bytes));
            BlockHash::Sha256(h.finalize())
        }
        PrefixHashAlgo::Xxhash64 => {
            let mut h = XxHash64::new(0);
            feed_block_hash_key(key, &mut |bytes| h.update(bytes));
            BlockHash::Xxhash64(h.finish())
        }
    }
}

/// Compute chained block hashes for all full `block_size`-token blocks in `tokens` (#77, #85).
/// Partial trailing tokens (`tokens.len() % block_size`) are intentionally unhashed until sealed.
pub fn compute_prompt_block_hashes(
    algo: PrefixHashAlgo,
    tokens: &[u32],
    block_size: usize,
    extra: BlockHashExtra,
) -> Vec<BlockHash> {
    compute_prompt_block_hashes_with_mm(algo, tokens, block_size, extra, &[])
}

/// Compute chained block hashes for all full `block_size`-token blocks in `tokens`,
/// mixing per-block `MmBlockHashSpan` content hashes on overlapping blocks (#77, #85, #245).
pub fn compute_prompt_block_hashes_with_mm(
    algo: PrefixHashAlgo,
    tokens: &[u32],
    block_size: usize,
    base_extra: BlockHashExtra,
    mm_spans: &[MmBlockHashSpan],
) -> Vec<BlockHash> {
    if block_size == 0 {
        return Vec::new();
    }
    let n_full = tokens.len() / block_size;
    let mut out = Vec::with_capacity(n_full);
    let mut parent = None;
    for b in 0..n_full {
        let blk_start = b * block_size;
        let blk_end = blk_start + block_size;
        let slice = &tokens[blk_start..blk_end];
        let eff_extra = effective_block_extra(base_extra, mm_spans, blk_start, blk_end);
        let h = compute_block_hash(
            algo,
            &BlockHashKey {
                parent_hash: parent,
                token_ids: slice,
                block_size,
                extra: eff_extra,
            },
        );
        out.push(h);
        parent = Some(h);
    }
    out
}

// ---------------------------------------------------------------------------
// #78, #79, #80 KV Cache Quantization (FP8 E4M3FN/E5M2, INT8, INT4) & Scales
// ---------------------------------------------------------------------------

/// Resolve `KvCacheDtype::Auto` to `model_default` and `Fp8` to `Fp8E4m3`.
pub fn resolve_kv_dtype(cfg_dtype: KvCacheDtype, model_default: KvCacheDtype) -> KvCacheDtype {
    let d = match cfg_dtype {
        KvCacheDtype::Auto => match model_default {
            KvCacheDtype::Auto => KvCacheDtype::Bf16,
            other => other,
        },
        other => other,
    };
    match d {
        KvCacheDtype::Fp8 => KvCacheDtype::Fp8E4m3,
        other => other,
    }
}

/// Bit width per stored KV element for `dtype` (#78, #79).
pub fn kv_dtype_bits(dtype: KvCacheDtype) -> usize {
    match dtype {
        KvCacheDtype::Auto | KvCacheDtype::Bf16 | KvCacheDtype::Fp16 => 16,
        KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 | KvCacheDtype::Fp8E5m2 | KvCacheDtype::Int8 => 8,
        KvCacheDtype::Int4 => 4,
    }
}

/// Exact packed byte size for `num_elems` KV elements in `dtype`.
pub fn kv_elements_byte_size(num_elems: usize, dtype: KvCacheDtype) -> usize {
    (num_elems.saturating_mul(kv_dtype_bits(dtype))).div_ceil(8)
}

/// Maximum representable finite magnitude for dynamic/static scale calibration (#80).
pub fn kv_dtype_max_abs(dtype: KvCacheDtype) -> f32 {
    match dtype {
        KvCacheDtype::Fp8 | KvCacheDtype::Fp8E4m3 => 448.0,
        KvCacheDtype::Fp8E5m2 => 57344.0,
        KvCacheDtype::Int8 => 127.0,
        KvCacheDtype::Int4 => 7.0,
        KvCacheDtype::Auto | KvCacheDtype::Bf16 | KvCacheDtype::Fp16 => 1.0,
    }
}

/// Convert IEEE `f32` to `bfloat16` (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Convert `bfloat16` bits to `f32`.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Convert IEEE `f32` to IEEE `f16` (round-to-nearest-even).
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E00 | (((bits >> 13) as u16) & 0x01FF).max(1);
    }
    if abs >= 0x4780_0000 {
        // Overflow (>= 65504 -> Inf, preserving round-to-Inf threshold 65520)
        return if abs >= 0x477F_F000 {
            sign | 0x7C00
        } else {
            sign | 0x7BFF
        };
    }
    if abs < 0x3880_0000 {
        // Subnormal or zero
        if abs < 0x3300_0000 {
            return sign;
        }
        let exp = (abs >> 23) as i32 - 127;
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = (-14 - exp) as u32; // >= 1
        let shifted = mant >> (13 + shift);
        let rem_shift = 13 + shift;
        let half = 1u32 << (rem_shift - 1);
        let rem = mant & ((1u32 << rem_shift) - 1);
        let rounded = if rem > half || (rem == half && (shifted & 1) == 1) {
            shifted + 1
        } else {
            shifted
        };
        return sign | (rounded as u16);
    }
    let exp = ((abs >> 23) as i32 - 127 + 15) as u16;
    let mant = (abs & 0x007F_FFFF) >> 13;
    let rem = abs & 0x1FFF;
    let mut res = sign | (exp << 10) | (mant as u16);
    if rem > 0x1000 || (rem == 0x1000 && (mant & 1) == 1) {
        res = res.wrapping_add(1);
    }
    res
}

/// Convert IEEE `f16` bits to `f32`.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | (((exp as u32 - 15 + 127) << 23) | (mant << 13))
    };
    f32::from_bits(bits)
}

/// Convert `f32` to FP8 E4M3FN (`1 sign, 4 exp bias 7, 3 mantissa, max 448.0, no Inf`) (#78).
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7F; // NaN
    }
    // Saturate >= 448.0 (including +Inf/-Inf in E4M3FN) to max finite 448.0 (0x7E).
    if abs >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    // Below half of smallest subnormal (2^-10) -> signed zero
    if abs < 0x3A80_0000 {
        return sign;
    }
    let exp_f32 = (abs >> 23) as i32 - 127;
    let mant_f32 = (abs & 0x007F_FFFF) | 0x0080_0000;
    if exp_f32 < -6 {
        // Subnormal in E4M3 (value = mant_3bit * 2^-9)
        let shift = (-6 - exp_f32) as u32; // >= 1
        let rshift = 20 + shift;
        if rshift >= 31 {
            return sign;
        }
        let q = mant_f32 >> rshift;
        let half = 1u32 << (rshift - 1);
        let rem = mant_f32 & ((1u32 << rshift) - 1);
        let rounded = if rem > half || (rem == half && (q & 1) == 1) {
            q + 1
        } else {
            q
        };
        return sign | (rounded as u8);
    }
    // Normal in E4M3: exp_e4m3 in [1..15]
    let exp_e4m3 = (exp_f32 + 7) as u32;
    let q = (abs & 0x007F_FFFF) >> 20;
    let rem = abs & 0x000F_FFFF;
    let mut raw = ((exp_e4m3 << 3) | q) as u8;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (q & 1) == 1) {
        raw = raw.saturating_add(1);
    }
    // Ensure finite max 0x7E (never accidentally emit 0x7F NaN from rounding)
    if raw >= 0x7F {
        raw = 0x7E;
    }
    sign | raw
}

/// Convert FP8 E4M3FN byte to `f32` (#78).
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        if mant == 0 {
            return if (b & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        return sign * (mant as f32) * (1.0 / 512.0);
    }
    let scale = 2.0f32.powi((exp as i32) - 7);
    sign * scale * (1.0 + (mant as f32) / 8.0)
}

/// Convert `f32` to FP8 E5M2 (`1 sign, 5 exp bias 15, 2 mantissa, max 57344.0`) (#78).
pub fn f32_to_fp8_e5m2(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs = bits & 0x7FFF_FFFF;
    if abs > 0x7F80_0000 {
        return sign | 0x7E; // NaN
    }
    if abs == 0x7F80_0000 {
        return sign | 0x7C; // Inf
    }
    // Clamp finite values >= 57344.0 to max finite 57344.0 (0x7B) to protect KV cache from Inf.
    if abs >= 0x4760_0000 {
        return sign | 0x7B;
    }
    // Below half of smallest subnormal (2^-17)
    if abs < 0x3700_0000 {
        return sign;
    }
    let exp_f32 = (abs >> 23) as i32 - 127;
    let mant_f32 = (abs & 0x007F_FFFF) | 0x0080_0000;
    if exp_f32 < -14 {
        let shift = (-14 - exp_f32) as u32;
        let rshift = 21 + shift;
        if rshift >= 31 {
            return sign;
        }
        let q = mant_f32 >> rshift;
        let half = 1u32 << (rshift - 1);
        let rem = mant_f32 & ((1u32 << rshift) - 1);
        let rounded = if rem > half || (rem == half && (q & 1) == 1) {
            q + 1
        } else {
            q
        };
        return sign | (rounded as u8);
    }
    let exp_e5m2 = (exp_f32 + 15) as u32;
    let q = (abs & 0x007F_FFFF) >> 21;
    let rem = abs & 0x001F_FFFF;
    let mut raw = ((exp_e5m2 << 2) | q) as u8;
    if rem > 0x0010_0000 || (rem == 0x0010_0000 && (q & 1) == 1) {
        raw = raw.saturating_add(1);
    }
    if raw > 0x7B {
        raw = 0x7B;
    }
    sign | raw
}

/// Convert FP8 E5M2 byte to `f32` (#78).
pub fn fp8_e5m2_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 2) & 0x1F;
    let mant = b & 0x03;
    if exp == 0x1F {
        return if mant == 0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        };
    }
    if exp == 0 {
        if mant == 0 {
            return if (b & 0x80) != 0 { -0.0 } else { 0.0 };
        }
        return sign * (mant as f32) * 2.0f32.powi(-16);
    }
    let scale = 2.0f32.powi((exp as i32) - 15);
    sign * scale * (1.0 + (mant as f32) / 4.0)
}

#[inline]
pub fn pack_4x_u8(bytes: [u8; 4]) -> u32 {
    u32::from_le_bytes(bytes)
}

#[inline]
pub fn unpack_4x_u8(word: u32) -> [u8; 4] {
    word.to_le_bytes()
}

/// Quantize `src` (`f32`) into FP8 (`Fp8`/`Fp8E4m3` or `Fp8E5m2`) scaled by `scale` (#78).
pub fn quantize_f32_to_fp8(src: &[f32], dtype: KvCacheDtype, scale: f32, dst: &mut [u8]) {
    let inv = 1.0f32 / scale.abs().max(1e-8);
    let len = src.len().min(dst.len());
    match dtype {
        KvCacheDtype::Fp8E5m2 => {
            for i in 0..len {
                dst[i] = f32_to_fp8_e5m2(src[i] * inv);
            }
        }
        _ => {
            for i in 0..len {
                dst[i] = f32_to_fp8_e4m3(src[i] * inv);
            }
        }
    }
}

/// Dequantize FP8 bytes back to `f32` multiplied by `scale` (#78).
pub fn dequantize_fp8_to_f32(src: &[u8], dtype: KvCacheDtype, scale: f32, dst: &mut [f32]) {
    let s = scale.abs().max(1e-8);
    let len = src.len().min(dst.len());
    match dtype {
        KvCacheDtype::Fp8E5m2 => {
            for i in 0..len {
                dst[i] = fp8_e5m2_to_f32(src[i]) * s;
            }
        }
        _ => {
            for i in 0..len {
                dst[i] = fp8_e4m3_to_f32(src[i]) * s;
            }
        }
    }
}

/// Quantize `bf16` slice into FP8 (#78).
pub fn quantize_bf16_to_fp8(src: &[u16], dtype: KvCacheDtype, scale: f32, dst: &mut [u8]) {
    let inv = 1.0f32 / scale.abs().max(1e-8);
    let len = src.len().min(dst.len());
    match dtype {
        KvCacheDtype::Fp8E5m2 => {
            for i in 0..len {
                dst[i] = f32_to_fp8_e5m2(bf16_to_f32(src[i]) * inv);
            }
        }
        _ => {
            for i in 0..len {
                dst[i] = f32_to_fp8_e4m3(bf16_to_f32(src[i]) * inv);
            }
        }
    }
}

/// Dequantize FP8 bytes into `bf16` (#78).
pub fn dequantize_fp8_to_bf16(src: &[u8], dtype: KvCacheDtype, scale: f32, dst: &mut [u16]) {
    let s = scale.abs().max(1e-8);
    let len = src.len().min(dst.len());
    match dtype {
        KvCacheDtype::Fp8E5m2 => {
            for i in 0..len {
                dst[i] = f32_to_bf16(fp8_e5m2_to_f32(src[i]) * s);
            }
        }
        _ => {
            for i in 0..len {
                dst[i] = f32_to_bf16(fp8_e4m3_to_f32(src[i]) * s);
            }
        }
    }
}

/// Symmetric INT8 quantization `[-127, 127]` (#79).
pub fn quantize_f32_to_int8(src: &[f32], scale: f32, dst: &mut [i8]) {
    let inv = 1.0f32 / scale.abs().max(1e-8);
    let len = src.len().min(dst.len());
    for i in 0..len {
        let q = (src[i] * inv).round().clamp(-127.0, 127.0) as i8;
        dst[i] = q;
    }
}

/// Symmetric INT8 dequantization (#79).
pub fn dequantize_int8_to_f32(src: &[i8], scale: f32, dst: &mut [f32]) {
    let s = scale.abs().max(1e-8);
    let len = src.len().min(dst.len());
    for i in 0..len {
        dst[i] = (src[i] as f32) * s;
    }
}

/// Pack two signed 4-bit values `[-8, 7]` into a single byte (`lo` in low nibble, `hi` in high nibble) (#79).
#[inline]
pub fn pack_int4_pair(lo: i8, hi: i8) -> u8 {
    let l = (lo.clamp(-8, 7) as u8) & 0x0F;
    let h = (hi.clamp(-8, 7) as u8) & 0x0F;
    l | (h << 4)
}

/// Unpack a byte into two sign-extended 4-bit integers `(lo, hi)` in `[-8, 7]` (#79).
#[inline]
pub fn unpack_int4_pair(byte: u8) -> (i8, i8) {
    let raw_lo = (byte & 0x0F) as i8;
    let raw_hi = ((byte >> 4) & 0x0F) as i8;
    let lo = if (raw_lo & 0x08) != 0 { raw_lo | !0x0F } else { raw_lo };
    let hi = if (raw_hi & 0x08) != 0 { raw_hi | !0x0F } else { raw_hi };
    (lo, hi)
}

/// Symmetric INT4 packed nibble quantization (`[-7, 7]`) (#79).
pub fn quantize_f32_to_int4_packed(src: &[f32], scale: f32, dst: &mut [u8]) {
    let inv = 1.0f32 / scale.abs().max(1e-8);
    let needed_bytes = src.len().div_ceil(2);
    let n_bytes = needed_bytes.min(dst.len());
    for (byte_idx, out) in dst[..n_bytes].iter_mut().enumerate() {
        let i0 = byte_idx * 2;
        let i1 = i0 + 1;
        let q0 = (src[i0] * inv).round().clamp(-7.0, 7.0) as i8;
        let q1 = if i1 < src.len() {
            (src[i1] * inv).round().clamp(-7.0, 7.0) as i8
        } else {
            0
        };
        *out = pack_int4_pair(q0, q1);
    }
}

/// Symmetric INT4 packed nibble dequantization (#79).
pub fn dequantize_int4_packed_to_f32(src: &[u8], num_elems: usize, scale: f32, dst: &mut [f32]) {
    let s = scale.abs().max(1e-8);
    let n = num_elems.min(dst.len()).min(src.len().saturating_mul(2));
    for i in 0..n {
        let (lo, hi) = unpack_int4_pair(src[i / 2]);
        let q = if (i & 1) == 0 { lo } else { hi };
        dst[i] = (q as f32) * s;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvScaleMode {
    Static,
    Dynamic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvScaleGranularity {
    PerTensor,
    PerLayer,
    PerLayerHead,
}

/// Static & dynamic `k_scale`/`v_scale` manager across layers and KV heads (#80).
#[derive(Debug, Clone)]
pub struct KvScaleManager {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub dtype: KvCacheDtype,
    pub mode: KvScaleMode,
    pub granularity: KvScaleGranularity,
    pub k_scales: Vec<f32>,
    pub v_scales: Vec<f32>,
    pub k_inv_scales: Vec<f32>,
    pub v_inv_scales: Vec<f32>,
    k_amax: Vec<f32>,
    v_amax: Vec<f32>,
}

impl KvScaleManager {
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        dtype: KvCacheDtype,
        mode: KvScaleMode,
        granularity: KvScaleGranularity,
    ) -> Self {
        let n = num_layers.max(1).saturating_mul(num_kv_heads.max(1));
        Self {
            num_layers: num_layers.max(1),
            num_kv_heads: num_kv_heads.max(1),
            dtype: resolve_kv_dtype(dtype, KvCacheDtype::Bf16),
            mode,
            granularity,
            k_scales: vec![1.0; n],
            v_scales: vec![1.0; n],
            k_inv_scales: vec![1.0; n],
            v_inv_scales: vec![1.0; n],
            k_amax: vec![0.0; n],
            v_amax: vec![0.0; n],
        }
    }

    #[inline]
    fn idx(&self, layer: usize, head: usize) -> usize {
        layer.min(self.num_layers - 1) * self.num_kv_heads + head.min(self.num_kv_heads - 1)
    }

    pub fn set_global_scales(&mut self, k_scale: f32, v_scale: f32) {
        let ks = k_scale.abs().max(1e-8);
        let vs = v_scale.abs().max(1e-8);
        self.k_scales.fill(ks);
        self.v_scales.fill(vs);
        self.k_inv_scales.fill(1.0 / ks);
        self.v_inv_scales.fill(1.0 / vs);
    }

    pub fn set_layer_scales(&mut self, layer: usize, k_scale: f32, v_scale: f32) {
        if layer >= self.num_layers {
            return;
        }
        let ks = k_scale.abs().max(1e-8);
        let vs = v_scale.abs().max(1e-8);
        for h in 0..self.num_kv_heads {
            let i = self.idx(layer, h);
            self.k_scales[i] = ks;
            self.v_scales[i] = vs;
            self.k_inv_scales[i] = 1.0 / ks;
            self.v_inv_scales[i] = 1.0 / vs;
        }
    }

    pub fn set_head_scale(&mut self, layer: usize, head: usize, k_scale: f32, v_scale: f32) {
        if layer >= self.num_layers || head >= self.num_kv_heads {
            return;
        }
        let ks = k_scale.abs().max(1e-8);
        let vs = v_scale.abs().max(1e-8);
        let i = self.idx(layer, head);
        self.k_scales[i] = ks;
        self.v_scales[i] = vs;
        self.k_inv_scales[i] = 1.0 / ks;
        self.v_inv_scales[i] = 1.0 / vs;
    }

    /// Load static `k_scale`/`v_scale` from JSON (`scalar`, `per-layer array`, or `{"layer": ...}` map) (#80).
    pub fn load_scales_json(&mut self, json: &str) -> Result<(), String> {
        let val: serde_json::Value =
            serde_json::from_str(json).map_err(|e| format!("invalid KV scales JSON: {}", e))?;
        let obj = val
            .as_object()
            .ok_or_else(|| "KV scales JSON must be an object".to_string())?;

        let parse_f32 = |v: &serde_json::Value| -> Result<f32, String> {
            v.as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| format!("invalid positive scale value: {}", v))
        };

        let mut new_k = self.k_scales.clone();
        let mut new_v = self.v_scales.clone();
        let mut new_k_inv = self.k_inv_scales.clone();
        let mut new_v_inv = self.v_inv_scales.clone();

        if let (Some(k_val), Some(v_val)) = (obj.get("k_scale"), obj.get("v_scale")) {
            if k_val.is_number() && v_val.is_number() {
                let ks = parse_f32(k_val)?.max(1e-8);
                let vs = parse_f32(v_val)?.max(1e-8);
                new_k.fill(ks);
                new_v.fill(vs);
                new_k_inv.fill(1.0 / ks);
                new_v_inv.fill(1.0 / vs);
                self.k_scales = new_k;
                self.v_scales = new_v;
                self.k_inv_scales = new_k_inv;
                self.v_inv_scales = new_v_inv;
                return Ok(());
            }
            if let (Some(ka), Some(va)) = (k_val.as_array(), v_val.as_array()) {
                if ka.len() != va.len() || ka.is_empty() || ka.len() > self.num_layers {
                    return Err(format!(
                        "invalid k_scale/v_scale array lengths ({}, {}) for {} layers",
                        ka.len(),
                        va.len(),
                        self.num_layers
                    ));
                }
                for l in 0..ka.len() {
                    if let (Some(kh), Some(vh)) = (ka[l].as_array(), va[l].as_array()) {
                        if kh.len() != vh.len() || kh.is_empty() || kh.len() > self.num_kv_heads {
                            return Err(format!(
                                "invalid per-head scale array lengths ({}, {}) at layer {} for {} kv_heads",
                                kh.len(),
                                vh.len(),
                                l,
                                self.num_kv_heads
                            ));
                        }
                        for h in 0..kh.len() {
                            let ks = parse_f32(&kh[h])?.max(1e-8);
                            let vs = parse_f32(&vh[h])?.max(1e-8);
                            let i = self.idx(l, h);
                            new_k[i] = ks;
                            new_v[i] = vs;
                            new_k_inv[i] = 1.0 / ks;
                            new_v_inv[i] = 1.0 / vs;
                        }
                    } else if !ka[l].is_array() && !va[l].is_array() {
                        let ks = parse_f32(&ka[l])?.max(1e-8);
                        let vs = parse_f32(&va[l])?.max(1e-8);
                        for h in 0..self.num_kv_heads {
                            let i = self.idx(l, h);
                            new_k[i] = ks;
                            new_v[i] = vs;
                            new_k_inv[i] = 1.0 / ks;
                            new_v_inv[i] = 1.0 / vs;
                        }
                    } else {
                        return Err(format!(
                            "mismatched k_scale/v_scale entry shape at layer {}",
                            l
                        ));
                    }
                }
                self.k_scales = new_k;
                self.v_scales = new_v;
                self.k_inv_scales = new_k_inv;
                self.v_inv_scales = new_v_inv;
                return Ok(());
            }
            return Err("k_scale and v_scale must both be numbers or arrays".to_string());
        }

        if let Some(layers) = obj.get("layers").and_then(|v| v.as_object()) {
            for (k, lv) in layers {
                let l: usize = k
                    .parse()
                    .map_err(|_| format!("invalid layer key '{}' in KV scales JSON", k))?;
                if l >= self.num_layers {
                    return Err(format!(
                        "layer key {} out of bounds for {} layers",
                        l, self.num_layers
                    ));
                }
                let lobj = lv
                    .as_object()
                    .ok_or_else(|| format!("layer '{}' scale entry must be an object", k))?;
                let ks = lobj
                    .get("k_scale")
                    .map(parse_f32)
                    .transpose()?
                    .unwrap_or(1.0)
                    .max(1e-8);
                let vs = lobj
                    .get("v_scale")
                    .map(parse_f32)
                    .transpose()?
                    .unwrap_or(1.0)
                    .max(1e-8);
                for h in 0..self.num_kv_heads {
                    let i = self.idx(l, h);
                    new_k[i] = ks;
                    new_v[i] = vs;
                    new_k_inv[i] = 1.0 / ks;
                    new_v_inv[i] = 1.0 / vs;
                }
            }
            self.k_scales = new_k;
            self.v_scales = new_v;
            self.k_inv_scales = new_k_inv;
            self.v_inv_scales = new_v_inv;
            return Ok(());
        }

        Err("KV scales JSON missing 'k_scale'/'v_scale' or 'layers'".to_string())
    }

    /// Calibrate `k_scale`/`v_scale` from observed `f32` activations with optional EMA smoothing (#80).
    pub fn calibrate_head_f32(
        &mut self,
        layer: usize,
        head: usize,
        k: &[f32],
        v: &[f32],
        ema_decay: Option<f32>,
    ) {
        if layer >= self.num_layers || head >= self.num_kv_heads {
            return;
        }
        let max_q = kv_dtype_max_abs(self.dtype).max(1.0);
        let obs_k = k.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let obs_v = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        let idx = self.idx(layer, head);
        let decay = ema_decay.map(|d| d.clamp(0.0, 0.9999));

        let new_k_amax = match decay {
            Some(d) if self.k_amax[idx] > 0.0 => d * self.k_amax[idx] + (1.0 - d) * obs_k,
            _ => self.k_amax[idx].max(obs_k),
        };
        let new_v_amax = match decay {
            Some(d) if self.v_amax[idx] > 0.0 => d * self.v_amax[idx] + (1.0 - d) * obs_v,
            _ => self.v_amax[idx].max(obs_v),
        };
        self.k_amax[idx] = new_k_amax;
        self.v_amax[idx] = new_v_amax;

        let ks = (new_k_amax / max_q).max(1e-8);
        let vs = (new_v_amax / max_q).max(1e-8);
        match self.granularity {
            KvScaleGranularity::PerLayerHead => self.set_head_scale(layer, head, ks, vs),
            KvScaleGranularity::PerLayer => {
                let l_start = layer * self.num_kv_heads;
                let l_end = l_start + self.num_kv_heads;
                let lk = self.k_amax[l_start..l_end]
                    .iter()
                    .fold(0.0f32, |m, &x| m.max(x));
                let lv = self.v_amax[l_start..l_end]
                    .iter()
                    .fold(0.0f32, |m, &x| m.max(x));
                self.set_layer_scales(layer, (lk / max_q).max(1e-8), (lv / max_q).max(1e-8));
            }
            KvScaleGranularity::PerTensor => {
                let gk = self.k_amax.iter().fold(0.0f32, |m, &x| m.max(x));
                let gv = self.v_amax.iter().fold(0.0f32, |m, &x| m.max(x));
                self.set_global_scales((gk / max_q).max(1e-8), (gv / max_q).max(1e-8));
            }
        }
    }

    /// Calibrate `k_scale`/`v_scale` from observed `bf16` activations (#80).
    pub fn calibrate_head_bf16(
        &mut self,
        layer: usize,
        head: usize,
        k: &[u16],
        v: &[u16],
        ema_decay: Option<f32>,
    ) {
        let kf: Vec<f32> = k.iter().map(|&x| bf16_to_f32(x)).collect();
        let vf: Vec<f32> = v.iter().map(|&x| bf16_to_f32(x)).collect();
        self.calibrate_head_f32(layer, head, &kf, &vf, ema_decay);
    }

    #[inline]
    pub fn k_scale(&self, layer: usize, head: usize) -> f32 {
        self.k_scales[self.idx(layer, head)]
    }

    #[inline]
    pub fn v_scale(&self, layer: usize, head: usize) -> f32 {
        self.v_scales[self.idx(layer, head)]
    }

    #[inline]
    pub fn k_inv_scale(&self, layer: usize, head: usize) -> f32 {
        self.k_inv_scales[self.idx(layer, head)]
    }

    #[inline]
    pub fn v_inv_scale(&self, layer: usize, head: usize) -> f32 {
        self.v_inv_scales[self.idx(layer, head)]
    }
}

// ---------------------------------------------------------------------------
// #71, #76, #81, #84, #97 Hybrid KV Groups, UnifiedPagePool & VRAM Profiling
// ---------------------------------------------------------------------------

/// Validate configurable KV block size (`16 | 32 | 64 | 128`) (#71).
pub fn validate_block_size(block_size: usize) -> Result<usize, String> {
    if SUPPORTED_BLOCK_SIZES.contains(&block_size) {
        Ok(block_size)
    } else {
        Err(format!(
            "unsupported block_size {}: expected one of {:?}",
            block_size, SUPPORTED_BLOCK_SIZES
        ))
    }
}

#[inline]
fn align_up(n: usize, align: usize) -> usize {
    if align == 0 {
        return n;
    }
    n.div_ceil(align) * align
}

/// Hybrid KV/state group types managed by `KVCacheManager` (#76, #81, #84, #87).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvGroupKind {
    FullAttention,
    SlidingWindowAttention {
        window_size: usize,
    },
    ShortConv1DState {
        kernel_size: usize,
        hidden_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        snapshot_stride_blocks: usize,
    },
    DSparkDraft {
        num_layers: usize,
        local_layer_ids: Vec<usize>,
        sliding_window_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
    },
}

/// Specification for one hybrid KV/state group inside `KVCacheManager` (#84).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheGroupSpec {
    pub group_id: usize,
    pub name: String,
    pub kind: KvGroupKind,
    pub layer_ids: Vec<usize>,
    pub block_size: usize,
    pub dtype: KvCacheDtype,
    pub raw_block_bytes: usize,
    pub aligned_block_bytes: usize,
    pub pages_per_block: usize,
}

/// Unified physical page pool backing all hybrid KV/state groups (#84).
#[derive(Debug, Clone)]
pub struct UnifiedPagePool {
    pub page_size_bytes: usize,
    pub total_pages: usize,
    free_pages: Vec<PhysicalPageId>,
}

impl UnifiedPagePool {
    pub fn new(total_pages: usize, page_size_bytes: usize) -> Self {
        let mut free_pages = Vec::with_capacity(total_pages);
        // Push in reverse so first pops yield PhysicalPageId(0), 1, 2, ...
        for i in (0..total_pages).rev() {
            free_pages.push(PhysicalPageId(i as u32));
        }
        Self {
            page_size_bytes: page_size_bytes.max(UNIFIED_PAGE_ALIGNMENT),
            total_pages,
            free_pages,
        }
    }

    pub fn alloc_pages(&mut self, count: usize) -> Option<Vec<PhysicalPageId>> {
        if count == 0 {
            return Some(Vec::new());
        }
        if self.free_pages.len() < count {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.free_pages.pop()?);
        }
        Some(out)
    }

    pub fn free_pages(&mut self, pages: &[PhysicalPageId]) {
        for &p in pages {
            self.free_pages.push(p);
        }
    }

    pub fn free_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn used_count(&self) -> usize {
        self.total_pages.saturating_sub(self.free_pages.len())
    }
}

/// Result of VRAM profiling for `UnifiedPagePool` (#97).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VramKvBudget {
    pub available_bytes: usize,
    pub page_size_bytes: usize,
    pub total_pages: usize,
}

/// Compute maximum KV cache blocks from live VRAM telemetry and utilization target (#97).
pub fn compute_kv_blocks_from_vram(
    free_vram: usize,
    total_vram: usize,
    gpu_mem_util: f64,
    activation_overhead: usize,
    bytes_per_block: usize,
) -> Result<usize, String> {
    if total_vram == 0 {
        return Err("total_vram must be > 0".to_string());
    }
    if !gpu_mem_util.is_finite() || gpu_mem_util <= 0.0 || gpu_mem_util > 1.0 {
        return Err(format!(
            "gpu_memory_utilization {:?} must be in (0.0, 1.0]",
            gpu_mem_util
        ));
    }
    if bytes_per_block == 0 {
        return Err("bytes_per_block must be > 0".to_string());
    }
    // On DGX Spark GB10 unified RAM, cuMemGetInfo reports MemFree (excluding reclaimable Linux page cache).
    // If /proc/meminfo reports higher MemAvailable on a >=64 GiB unified-memory host, use it safely.
    let eff_free_vram = {
        let mut f = free_vram;
        #[cfg(target_os = "linux")]
        if total_vram >= (64usize << 30) {
            if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
                for line in mi.lines() {
                    if let Some(rest) = line.strip_prefix("MemAvailable:") {
                        if let Some(kb_str) = rest.split_whitespace().next() {
                            if let Ok(kb) = kb_str.parse::<usize>() {
                                let avail_b = kb.saturating_mul(1024).min(total_vram);
                                if avail_b > f {
                                    f = avail_b;
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }
        f
    };
    let used_vram = total_vram.saturating_sub(eff_free_vram);
    let target_budget = (total_vram as f64 * gpu_mem_util).floor() as usize;
    let remaining_under_util = target_budget.saturating_sub(used_vram);
    let avail = remaining_under_util
        .min(eff_free_vram)
        .saturating_sub(activation_overhead);
    if avail < bytes_per_block {
        return Err(format!(
            "insufficient VRAM for KV cache: avail={} B < bytes_per_block={} B (free={} B, total={} B, util={:.2}, activation_overhead={} B)",
            avail, bytes_per_block, free_vram, total_vram, gpu_mem_util, activation_overhead
        ));
    }
    Ok(avail / bytes_per_block)
}

/// Compute unified physical page count from VRAM telemetry (#84, #97).
pub fn compute_unified_pages_from_vram(
    free_vram: usize,
    total_vram: usize,
    gpu_mem_util: f64,
    activation_overhead: usize,
    page_size_bytes: usize,
) -> Result<VramKvBudget, String> {
    let pages = compute_kv_blocks_from_vram(
        free_vram,
        total_vram,
        gpu_mem_util,
        activation_overhead,
        page_size_bytes,
    )?;
    Ok(VramKvBudget {
        available_bytes: pages.saturating_mul(page_size_bytes),
        page_size_bytes,
        total_pages: pages,
    })
}

/// Conservative estimate of runtime activation + workspace scratch bytes from `InklingConfig` (#97).
pub fn estimate_activation_overhead_bytes(
    cfg: &InklingConfig,
    max_num_batched_tokens: usize,
) -> usize {
    let tc = &cfg.text_config;
    let tokens = max_num_batched_tokens.max(1);
    let hidden_buf = tokens
        .saturating_mul(tc.hidden_size)
        .saturating_mul(2)
        .saturating_mul(4); // BF16 residual + QKV + norm scratch
    let mlp_buf = tokens
        .saturating_mul(tc.intermediate_size.max(tc.hidden_size))
        .saturating_mul(tc.num_experts_per_tok.max(1))
        .saturating_mul(2);
    let logits_buf = tokens.saturating_mul(tc.vocab_size).saturating_mul(4);
    hidden_buf.saturating_add(mlp_buf).saturating_add(logits_buf)
}

/// Unified `KVCacheManager` configuration (#71, #74, #76, #81, #84, #97).
#[derive(Debug, Clone)]
pub struct KVCacheConfig {
    pub block_size: usize,
    pub kv_cache_dtype: KvCacheDtype,
    pub enable_prefix_caching: bool,
    pub prefix_hash_algo: PrefixHashAlgo,
    pub enable_swa_prefix_caching: bool,
    pub backend_label: Option<String>,
    pub total_pages: usize,
    pub max_blocks_per_group: Option<usize>,
    pub page_size_bytes: usize,
    pub groups: Vec<KvCacheGroupSpec>,
}

impl KVCacheConfig {
    /// Construct hybrid `KVCacheConfig` dynamically from `InklingConfig` (#71, #76, #81, #84, #237).
    pub fn from_inkling_config(
        cfg: &InklingConfig,
        block_size: usize,
        dtype: KvCacheDtype,
        enable_dspark: bool,
        enable_prefix_caching: bool,
        hash_algo: PrefixHashAlgo,
        total_pages: usize,
    ) -> Result<Self, String> {
        let bs = validate_block_size(block_size)?;
        let resolved_dtype = resolve_kv_dtype(dtype, KvCacheDtype::Bf16);
        let tc = &cfg.text_config;
        let eff_layers = cfg.effective_layers();
        let local_set: HashSet<usize> = tc.local_layer_ids.iter().copied().collect();

        // Map each effective layer index to its physical layer index for local vs global split.
        let mut phys_for_eff = Vec::with_capacity(eff_layers);
        if let Some(lc) = &tc.loop_config {
            let core_start = lc.core_start.min(tc.num_hidden_layers);
            let core_end = lc.core_end.clamp(core_start, tc.num_hidden_layers);
            for p in 0..core_start {
                phys_for_eff.push(p);
            }
            for _pass in 0..lc.num_passes {
                for p in core_start..core_end {
                    phys_for_eff.push(p);
                }
            }
            for p in core_end..tc.num_hidden_layers {
                phys_for_eff.push(p);
            }
        } else {
            for p in 0..tc.num_hidden_layers {
                phys_for_eff.push(p);
            }
        }

        let mut global_layers = Vec::new();
        let mut swa_layers = Vec::new();
        for (eff_idx, phys_idx) in phys_for_eff.iter().copied().enumerate() {
            if local_set.contains(&phys_idx) {
                swa_layers.push(eff_idx);
            } else {
                global_layers.push(eff_idx);
            }
        }

        // Single-layer K+V block size determines the unified physical page granularity (#84).
        let per_layer_kv_elems = 2usize
            .saturating_mul(bs)
            .saturating_mul(tc.num_key_value_heads.max(1))
            .saturating_mul(tc.head_dim.max(1));
        let single_layer_raw = kv_elements_byte_size(per_layer_kv_elems, resolved_dtype);
        let page_size_bytes = align_up(single_layer_raw, UNIFIED_PAGE_ALIGNMENT);

        let mut groups = Vec::new();
        if !global_layers.is_empty() {
            let raw = single_layer_raw.saturating_mul(global_layers.len());
            let aligned = align_up(raw, UNIFIED_PAGE_ALIGNMENT);
            let pages = aligned.div_ceil(page_size_bytes).max(1);
            groups.push(KvCacheGroupSpec {
                group_id: groups.len(),
                name: "full_attention".to_string(),
                kind: KvGroupKind::FullAttention,
                layer_ids: global_layers,
                block_size: bs,
                dtype: resolved_dtype,
                raw_block_bytes: raw,
                aligned_block_bytes: aligned,
                pages_per_block: pages,
            });
        }

        if !swa_layers.is_empty() {
            let raw = single_layer_raw.saturating_mul(swa_layers.len());
            let aligned = align_up(raw, UNIFIED_PAGE_ALIGNMENT);
            let pages = aligned.div_ceil(page_size_bytes).max(1);
            groups.push(KvCacheGroupSpec {
                group_id: groups.len(),
                name: "sliding_window_attention".to_string(),
                kind: KvGroupKind::SlidingWindowAttention {
                    window_size: tc.sliding_window_size.max(1),
                },
                layer_ids: swa_layers,
                block_size: bs,
                dtype: resolved_dtype,
                raw_block_bytes: raw,
                aligned_block_bytes: aligned,
                pages_per_block: pages,
            });
        }

        if tc.sconv_kernel_size > 0 && eff_layers > 0 {
            // 4 ShortConv1D buffers per layer: k_conv, v_conv (kv_heads*head_dim*k_conv) + attn_conv, mlp_conv (hidden_size*k_conv) in BF16 (2B).
            let per_layer_conv_bytes = (2usize
                .saturating_mul(tc.num_key_value_heads)
                .saturating_mul(tc.head_dim)
                .saturating_add(2usize.saturating_mul(tc.hidden_size)))
            .saturating_mul(tc.sconv_kernel_size)
            .saturating_mul(2);
            let raw = per_layer_conv_bytes.saturating_mul(eff_layers);
            let aligned = align_up(raw, UNIFIED_PAGE_ALIGNMENT);
            let pages = aligned.div_ceil(page_size_bytes).max(1);
            groups.push(KvCacheGroupSpec {
                group_id: groups.len(),
                name: "short_conv1d_state".to_string(),
                kind: KvGroupKind::ShortConv1DState {
                    kernel_size: tc.sconv_kernel_size,
                    hidden_size: tc.hidden_size,
                    num_kv_heads: tc.num_key_value_heads,
                    head_dim: tc.head_dim,
                    snapshot_stride_blocks: 1,
                },
                layer_ids: (0..eff_layers).collect(),
                block_size: bs,
                dtype: KvCacheDtype::Bf16,
                raw_block_bytes: raw,
                aligned_block_bytes: aligned,
                pages_per_block: pages,
            });
        }

        if enable_dspark {
            let mtp = cfg.parsed_mtp_config();
            if mtp.num_hidden_layers > 0 {
                let dspark_elems = 2usize
                    .saturating_mul(bs)
                    .saturating_mul(mtp.num_key_value_heads.max(1))
                    .saturating_mul(mtp.head_dim.max(1));
                let raw = kv_elements_byte_size(dspark_elems, resolved_dtype)
                    .saturating_mul(mtp.num_hidden_layers);
                let aligned = align_up(raw, UNIFIED_PAGE_ALIGNMENT);
                let pages = aligned.div_ceil(page_size_bytes).max(1);
                groups.push(KvCacheGroupSpec {
                    group_id: groups.len(),
                    name: "dspark_draft".to_string(),
                    kind: KvGroupKind::DSparkDraft {
                        num_layers: mtp.num_hidden_layers,
                        local_layer_ids: mtp.local_layer_ids.clone(),
                        sliding_window_size: mtp.sliding_window_size,
                        num_kv_heads: mtp.num_key_value_heads,
                        head_dim: mtp.head_dim,
                    },
                    layer_ids: (0..mtp.num_hidden_layers).collect(),
                    block_size: bs,
                    dtype: resolved_dtype,
                    raw_block_bytes: raw,
                    aligned_block_bytes: aligned,
                    pages_per_block: pages,
                });
            }
        }

        Ok(Self {
            block_size: bs,
            kv_cache_dtype: resolved_dtype,
            enable_prefix_caching,
            prefix_hash_algo: hash_algo,
            enable_swa_prefix_caching: enable_prefix_caching,
            backend_label: None,
            total_pages,
            max_blocks_per_group: None,
            page_size_bytes,
            groups,
        })
    }

    /// Minimal single-`FullAttention` group config helper for tests and simple models.
    pub fn simple(
        block_size: usize,
        num_blocks: usize,
        bytes_per_block: usize,
        dtype: KvCacheDtype,
        enable_prefix_caching: bool,
        hash_algo: PrefixHashAlgo,
    ) -> Result<Self, String> {
        let bs = validate_block_size(block_size)?;
        let aligned = align_up(bytes_per_block.max(UNIFIED_PAGE_ALIGNMENT), UNIFIED_PAGE_ALIGNMENT);
        Ok(Self {
            block_size: bs,
            kv_cache_dtype: resolve_kv_dtype(dtype, KvCacheDtype::Bf16),
            enable_prefix_caching,
            prefix_hash_algo: hash_algo,
            enable_swa_prefix_caching: enable_prefix_caching,
            backend_label: None,
            total_pages: num_blocks,
            max_blocks_per_group: None,
            page_size_bytes: aligned,
            groups: vec![KvCacheGroupSpec {
                group_id: 0,
                name: "full_attention".to_string(),
                kind: KvGroupKind::FullAttention,
                layer_ids: vec![0],
                block_size: bs,
                dtype: resolve_kv_dtype(dtype, KvCacheDtype::Bf16),
                raw_block_bytes: bytes_per_block,
                aligned_block_bytes: aligned,
                pages_per_block: 1,
            }],
        })
    }
}

// ---------------------------------------------------------------------------
// #89 O(1) Leaf-First FreeKVCacheBlockQueue & KVCacheManager
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BlockEntry {
    pub group_id: usize,
    pub pages: Vec<PhysicalPageId>,
    pub block_hash: Option<BlockHash>,
    pub parent: Option<LogicalBlockId>,
    pub cached_children: u32,
    pub ref_count: u32,
    pub cow_src_pins: u32,
    pub is_sealed: bool,
    pub counted_as_child: bool,
    pub discard_when_leaf: bool,
    pub in_leaf_lru: bool,
    pub prev_free: Option<LogicalBlockId>,
    pub next_free: Option<LogicalBlockId>,
    pub offload_tier: Option<CacheTier>,
    pub offload_handle: Option<u64>,
    pub lora_int_id: u32,
    pub invalidated: bool,
    alive: bool,
}

/// Exact `O(1)` leaf-first LRU queue backed by an intrusive doubly-linked list (#89).
///
/// Membership invariant: a `LogicalBlockId` is in `FreeKVCacheBlockQueue` iff
/// `block_hash.is_some() && ref_count == 0 && cached_children == 0`.
/// Oldest LRU leaf sits at `head`; newest MRU leaf sits at `tail`.
#[derive(Debug, Clone, Default)]
pub struct FreeKVCacheBlockQueue {
    head: Option<LogicalBlockId>,
    tail: Option<LogicalBlockId>,
    len: usize,
}

impl FreeKVCacheBlockQueue {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn peek_head(&self) -> Option<LogicalBlockId> {
        self.head
    }

    #[inline]
    pub fn peek_tail(&self) -> Option<LogicalBlockId> {
        self.tail
    }

    /// Push a leaf block (`ref_count == 0`, `cached_children == 0`) to MRU tail in `O(1)`.
    pub fn push_leaf(&mut self, bid: LogicalBlockId, blocks: &mut [BlockEntry]) {
        let idx = bid.0 as usize;
        if blocks[idx].in_leaf_lru {
            return;
        }
        blocks[idx].prev_free = self.tail;
        blocks[idx].next_free = None;
        blocks[idx].in_leaf_lru = true;
        match self.tail {
            Some(old_tail) => blocks[old_tail.0 as usize].next_free = Some(bid),
            None => self.head = Some(bid),
        }
        self.tail = Some(bid);
        self.len += 1;
    }

    /// Unlink an arbitrary block from the LRU list in `O(1)`.
    pub fn remove(&mut self, bid: LogicalBlockId, blocks: &mut [BlockEntry]) {
        let idx = bid.0 as usize;
        if !blocks[idx].in_leaf_lru {
            return;
        }
        let prev = blocks[idx].prev_free.take();
        let next = blocks[idx].next_free.take();
        blocks[idx].in_leaf_lru = false;
        match prev {
            Some(p) => blocks[p.0 as usize].next_free = next,
            None => self.head = next,
        }
        match next {
            Some(n) => blocks[n.0 as usize].prev_free = prev,
            None => self.tail = prev,
        }
        self.len -= 1;
    }

    /// Pop the oldest LRU leaf (`head`) in `O(1)`.
    pub fn pop_lru_leaf(&mut self, blocks: &mut [BlockEntry]) -> Option<LogicalBlockId> {
        let bid = self.head?;
        self.remove(bid, blocks);
        Some(bid)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvCacheError {
    InvalidConfig(String),
    SequenceNotFound(SeqId),
    SequenceAlreadyExists(SeqId),
    OutOfMemory { needed_pages: usize, available_pages: usize },
    InvalidOperation(String),
}

impl std::fmt::Display for KvCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(m) => write!(f, "invalid KV cache config: {}", m),
            Self::SequenceNotFound(id) => write!(f, "sequence {} not found in KVCacheManager", id),
            Self::SequenceAlreadyExists(id) => write!(f, "sequence {} already exists", id),
            Self::OutOfMemory {
                needed_pages,
                available_pages,
            } => write!(
                f,
                "insufficient KV pages: needed {}, available {}",
                needed_pages, available_pages
            ),
            Self::InvalidOperation(m) => write!(f, "invalid KV cache operation: {}", m),
        }
    }
}

impl std::error::Error for KvCacheError {}

#[derive(Debug, Clone)]
pub struct PrefixMatchResult {
    pub matched_blocks: usize,
    pub aligned_prefix_tokens: usize,
    pub tail_recompute_offset: usize,
    pub full_attn_block_ids: Vec<LogicalBlockId>,
    pub swa_block_ids: Vec<Option<LogicalBlockId>>,
    pub dspark_block_ids: Vec<LogicalBlockId>,
    pub conv_restore_block: Option<LogicalBlockId>,
    pub block_hashes: Vec<BlockHash>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CowCopyOp {
    pub group_id: usize,
    pub src_block: LogicalBlockId,
    pub dst_block: LogicalBlockId,
    pub valid_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkDivergenceMeta {
    pub parent_seq_id: SeqId,
    pub child_seq_id: SeqId,
    pub shared_prefix_blocks: usize,
    pub shared_prefix_tokens: usize,
    pub partial_block_tokens: usize,
    pub cow_pending: bool,
}

#[derive(Debug, Clone)]
pub struct KvAllocationOutcome {
    pub seq_id: SeqId,
    pub aligned_prefix_tokens: usize,
    pub tail_recompute_offset: usize,
    pub num_total_tokens: usize,
    pub cow_ops: Vec<CowCopyOp>,
    pub conv_restore_pages: Option<Vec<PhysicalPageId>>,
    pub capture_conv_boundaries: Vec<(usize, BlockHash, Vec<PhysicalPageId>)>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct KvCacheManagerStats {
    pub block_size: usize,
    pub total_pages: usize,
    pub used_pages: usize,
    pub free_pages: usize,
    pub evictable_pages: usize,
    pub cached_blocks: usize,
    pub leaf_lru_len: usize,
    pub active_sequences: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub cow_copies: u64,
}

#[derive(Debug, Clone)]
struct SequenceRecord {
    tokens: Vec<u32>,
    extra: BlockHashExtra,
    mm_spans: Vec<MmBlockHashSpan>,
    /// Per group (`group_id` index): logical block IDs (`None` => `NULL_BLOCK_ID` for slid SWA).
    group_blocks: Vec<Vec<Option<LogicalBlockId>>>,
    /// Block hashes already sealed along this sequence's prefix.
    sealed_hashes: Vec<BlockHash>,
    /// Active `ShortConv1D` snapshot pinned by this sequence (if any).
    pinned_conv_blocks: Vec<(usize, LogicalBlockId)>,
    /// Pre-reserved unsealed `ShortConv1D` snapshot slots allocated during `allocate_decode_slots`.
    pending_conv_blocks: Vec<(usize, LogicalBlockId)>,
    fork_meta: Option<ForkDivergenceMeta>,
}

/// Unified `KVCacheManager` across `B=1` and `B>1` (#71–#74, #76, #81, #84–#87, #89–#91, #96).
pub struct KVCacheManager {
    config: KVCacheConfig,
    pool: UnifiedPagePool,
    blocks: Vec<BlockEntry>,
    free_logical_ids: Vec<LogicalBlockId>,
    leaf_lru: FreeKVCacheBlockQueue,
    /// Content-addressed index: `(group_id, BlockHash) -> LogicalBlockId`.
    prefix_index: FxHashMap<(usize, BlockHash), LogicalBlockId>,
    sequences: FxHashMap<SeqId, SequenceRecord>,
    group_pinned_blocks: Vec<usize>,
    max_blocks_per_group_by_id: Vec<usize>,
    unpinned_cached_pages: usize,
    full_attn_group: Option<usize>,
    swa_group: Option<usize>,
    conv_group: Option<usize>,
    dspark_group: Option<usize>,
    pending_events: Vec<KVCacheEvent>,
    locality_index: Option<Arc<KvLocalityIndex>>,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub evictions: u64,
    pub cow_copies: u64,
}

impl KVCacheManager {
    pub fn new(config: KVCacheConfig) -> Result<Self, String> {
        validate_block_size(config.block_size)?;
        if config.groups.is_empty() {
            return Err("KVCacheConfig must contain at least one group".to_string());
        }
        let mut full_attn_group = None;
        let mut swa_group = None;
        let mut conv_group = None;
        let mut dspark_group = None;
        for (i, g) in config.groups.iter().enumerate() {
            if g.group_id != i {
                return Err(format!(
                    "KVCacheGroupSpec group_id {} does not match index {}",
                    g.group_id, i
                ));
            }
            if g.block_size != config.block_size {
                return Err(format!(
                    "group '{}' block_size {} != config.block_size {}",
                    g.name, g.block_size, config.block_size
                ));
            }
            match g.kind {
                KvGroupKind::FullAttention => full_attn_group = Some(i),
                KvGroupKind::SlidingWindowAttention { .. } => swa_group = Some(i),
                KvGroupKind::ShortConv1DState { .. } => conv_group = Some(i),
                KvGroupKind::DSparkDraft { .. } => dspark_group = Some(i),
            }
        }
        if full_attn_group.is_none() && swa_group.is_none() && dspark_group.is_none() {
            return Err(
                "KVCacheConfig must contain at least one attention or DSpark draft group"
                    .to_string(),
            );
        }
        let num_groups = config.groups.len();
        let max_blocks_per_group_by_id = PENDING_GROUP_CAPS
            .with(|cell| cell.borrow_mut().take())
            .filter(|caps| caps.len() == num_groups)
            .unwrap_or_default();
        let pool = UnifiedPagePool::new(config.total_pages, config.page_size_bytes);
        Ok(Self {
            config,
            pool,
            blocks: Vec::new(),
            free_logical_ids: Vec::new(),
            leaf_lru: FreeKVCacheBlockQueue::new(),
            prefix_index: FxHashMap::default(),
            sequences: FxHashMap::default(),
            group_pinned_blocks: vec![0usize; num_groups],
            max_blocks_per_group_by_id,
            unpinned_cached_pages: 0,
            full_attn_group,
            swa_group,
            conv_group,
            dspark_group,
            pending_events: Vec::new(),
            locality_index: None,
            cache_hits: 0,
            cache_misses: 0,
            evictions: 0,
            cow_copies: 0,
        })
    }

    pub fn config(&self) -> &KVCacheConfig {
        &self.config
    }

    #[inline]
    fn group_max_blocks(&self, gid: usize) -> Option<usize> {
        self.max_blocks_per_group_by_id
            .get(gid)
            .copied()
            .filter(|&cap| cap > 0)
            .or(self.config.max_blocks_per_group)
    }

    pub fn set_max_blocks_per_group_by_id(&mut self, caps: Vec<usize>) {
        self.max_blocks_per_group_by_id = caps;
    }

    pub fn with_max_blocks_per_group_by_id(mut self, caps: Vec<usize>) -> Self {
        self.max_blocks_per_group_by_id = caps;
        self
    }

    pub fn max_blocks_per_group_for(&self, gid: usize) -> Option<usize> {
        self.group_max_blocks(gid)
    }

    pub fn attach_locality_index(&mut self, idx: Arc<KvLocalityIndex>) {
        self.locality_index = Some(idx);
    }

    pub fn drain_events(&mut self) -> Vec<KVCacheEvent> {
        std::mem::take(&mut self.pending_events)
    }

    fn emit_event(&mut self, ev: KVCacheEvent) {
        if let Some(ref idx) = self.locality_index {
            idx.emit_event(ev.clone());
        }
        self.pending_events.push(ev);
    }

    pub fn evictable_pages(&self) -> usize {
        self.pool.free_count() + self.unpinned_cached_pages
    }

    pub fn free_pages(&self) -> usize {
        self.pool.free_count()
    }

    pub fn total_pages(&self) -> usize {
        self.pool.total_pages
    }

    fn primary_attn_group(&self) -> Option<usize> {
        self.full_attn_group.or(self.swa_group)
    }

    fn alloc_logical_block(
        &mut self,
        group_id: usize,
        pages: Vec<PhysicalPageId>,
        parent: Option<LogicalBlockId>,
        lora_int_id: u32,
    ) -> LogicalBlockId {
        if group_id < self.group_pinned_blocks.len() {
            self.group_pinned_blocks[group_id] += 1;
        }
        let entry = BlockEntry {
            group_id,
            pages,
            block_hash: None,
            parent,
            cached_children: 0,
            ref_count: 1,
            cow_src_pins: 0,
            is_sealed: false,
            counted_as_child: false,
            discard_when_leaf: false,
            in_leaf_lru: false,
            prev_free: None,
            next_free: None,
            offload_tier: None,
            offload_handle: None,
            lora_int_id,
            invalidated: false,
            alive: true,
        };
        if let Some(bid) = self.free_logical_ids.pop() {
            self.blocks[bid.0 as usize] = entry;
            bid
        } else {
            let bid = LogicalBlockId(self.blocks.len() as u32);
            self.blocks.push(entry);
            bid
        }
    }

    fn remove_from_prefix_index_if_owner(
        &mut self,
        group_id: usize,
        hash: BlockHash,
        bid: LogicalBlockId,
    ) {
        if self.prefix_index.get(&(group_id, hash)) == Some(&bid) {
            self.prefix_index.remove(&(group_id, hash));
            let backend = self.config.backend_label.clone();
            self.emit_event(KVCacheEvent::BlockRemoved {
                block_hashes: vec![hash.as_u64()],
                backend,
            });
        }
    }

    /// Decrement `cached_children` along the parent chain, immediately reclaiming any
    /// unpinned interior node marked `discard_when_leaf` whose last child just vanished (#81, #89).
    fn decrement_parent_cached_children(&mut self, start_pid: LogicalBlockId) {
        let mut cur = Some(start_pid);
        while let Some(pid) = cur {
            cur = None;
            let p_idx = pid.0 as usize;
            if p_idx >= self.blocks.len() || !self.blocks[p_idx].alive {
                break;
            }
            self.blocks[p_idx].cached_children =
                self.blocks[p_idx].cached_children.saturating_sub(1);
            if self.blocks[p_idx].ref_count == 0
                && self.blocks[p_idx].cow_src_pins == 0
                && self.blocks[p_idx].cached_children == 0
            {
                if self.blocks[p_idx].discard_when_leaf || self.blocks[p_idx].invalidated {
                    if self.blocks[p_idx].in_leaf_lru {
                        self.leaf_lru.remove(pid, &mut self.blocks);
                    }
                    let pages = std::mem::take(&mut self.blocks[p_idx].pages);
                    let group_id = self.blocks[p_idx].group_id;
                    let old_hash = self.blocks[p_idx].block_hash.take();
                    if let Some(h) = old_hash {
                        self.unpinned_cached_pages =
                            self.unpinned_cached_pages.saturating_sub(pages.len());
                        self.remove_from_prefix_index_if_owner(group_id, h, pid);
                    }
                    let was_counted = self.blocks[p_idx].counted_as_child;
                    self.blocks[p_idx].counted_as_child = false;
                    let next_parent = self.blocks[p_idx].parent.take();
                    self.blocks[p_idx].alive = false;
                    self.blocks[p_idx].is_sealed = false;
                    self.blocks[p_idx].discard_when_leaf = false;
                    self.blocks[p_idx].lora_int_id = 0;
                    self.blocks[p_idx].invalidated = false;
                    self.pool.free_pages(&pages);
                    self.free_logical_ids.push(pid);
                    if was_counted {
                        cur = next_parent;
                    }
                } else if self.blocks[p_idx].block_hash.is_some() {
                    self.leaf_lru.push_leaf(pid, &mut self.blocks);
                }
            }
        }
    }

    fn evict_removed_leaf_inner(&mut self, bid: LogicalBlockId) -> Option<usize> {
        let idx = bid.0 as usize;
        let pages = std::mem::take(&mut self.blocks[idx].pages);
        let freed_pages = pages.len();
        self.unpinned_cached_pages = self.unpinned_cached_pages.saturating_sub(freed_pages);
        let group_id = self.blocks[idx].group_id;
        let old_hash = self.blocks[idx].block_hash.take();
        let was_counted = self.blocks[idx].counted_as_child;
        self.blocks[idx].counted_as_child = false;
        let parent = self.blocks[idx].parent.take();
        self.blocks[idx].alive = false;
        self.blocks[idx].is_sealed = false;
        self.blocks[idx].discard_when_leaf = false;
        self.blocks[idx].lora_int_id = 0;
        self.blocks[idx].invalidated = false;

        if let Some(h) = old_hash {
            self.remove_from_prefix_index_if_owner(group_id, h, bid);
        }
        self.pool.free_pages(&pages);

        if was_counted {
            if let Some(pid) = parent {
                self.decrement_parent_cached_children(pid);
            }
        }

        self.free_logical_ids.push(bid);
        self.evictions += 1;
        Some(freed_pages)
    }

    fn evict_specific_leaf(&mut self, bid: LogicalBlockId) -> Option<usize> {
        let idx = bid.0 as usize;
        if idx >= self.blocks.len() || !self.blocks[idx].alive || !self.blocks[idx].in_leaf_lru {
            return None;
        }
        self.leaf_lru.remove(bid, &mut self.blocks);
        self.evict_removed_leaf_inner(bid)
    }

    /// Evict the oldest unpinned leaf from `FreeKVCacheBlockQueue` in `O(1)` (#89).
    fn evict_one_leaf(&mut self) -> Option<usize> {
        let bid = self.leaf_lru.pop_lru_leaf(&mut self.blocks)?;
        self.evict_removed_leaf_inner(bid)
    }

    fn alloc_pages_with_eviction(&mut self, pages_needed: usize) -> Option<Vec<PhysicalPageId>> {
        if pages_needed == 0 {
            return Some(Vec::new());
        }
        if pages_needed > self.evictable_pages() {
            return None;
        }
        while self.pool.free_count() < pages_needed {
            if self.evict_one_leaf().is_none() {
                return None;
            }
        }
        self.pool.alloc_pages(pages_needed)
    }

    fn retain_block(&mut self, bid: LogicalBlockId) {
        let idx = bid.0 as usize;
        let was_unpinned =
            self.blocks[idx].ref_count == 0 && self.blocks[idx].cow_src_pins == 0;
        self.blocks[idx].ref_count += 1;
        if was_unpinned {
            let gid = self.blocks[idx].group_id;
            if gid < self.group_pinned_blocks.len() {
                self.group_pinned_blocks[gid] += 1;
            }
        }
        self.blocks[idx].discard_when_leaf = false;
        if was_unpinned && self.blocks[idx].block_hash.is_some() {
            self.unpinned_cached_pages = self
                .unpinned_cached_pages
                .saturating_sub(self.blocks[idx].pages.len());
            if self.blocks[idx].in_leaf_lru {
                self.leaf_lru.remove(bid, &mut self.blocks);
            }
        }
    }

    /// Pin `bid` as a source block for a pending/in-flight `CowCopyOp` without incrementing
    /// sequence-sharing `ref_count` (so live co-resident owners do not trigger spurious CoW copies)
    /// while preventing premature eviction or reclamation (#73).
    pub fn pin_cow_src(&mut self, bid: LogicalBlockId) {
        let idx = bid.0 as usize;
        if idx >= self.blocks.len() || !self.blocks[idx].alive {
            return;
        }
        let was_unpinned =
            self.blocks[idx].ref_count == 0 && self.blocks[idx].cow_src_pins == 0;
        self.blocks[idx].cow_src_pins += 1;
        if was_unpinned {
            let gid = self.blocks[idx].group_id;
            if gid < self.group_pinned_blocks.len() {
                self.group_pinned_blocks[gid] += 1;
            }
        }
        self.blocks[idx].discard_when_leaf = false;
        if was_unpinned && self.blocks[idx].block_hash.is_some() {
            self.unpinned_cached_pages = self
                .unpinned_cached_pages
                .saturating_sub(self.blocks[idx].pages.len());
            if self.blocks[idx].in_leaf_lru {
                self.leaf_lru.remove(bid, &mut self.blocks);
            }
        }
    }

    /// Release one CoW source pin on `bid` once the `CowCopyOp` has executed or been discarded.
    pub fn unpin_cow_src(&mut self, bid: LogicalBlockId) {
        let idx = bid.0 as usize;
        if idx >= self.blocks.len() || !self.blocks[idx].alive {
            return;
        }
        if self.blocks[idx].cow_src_pins > 0 {
            self.blocks[idx].cow_src_pins -= 1;
        } else {
            return;
        }
        if self.blocks[idx].ref_count == 0 && self.blocks[idx].cow_src_pins == 0 {
            let gid = self.blocks[idx].group_id;
            if gid < self.group_pinned_blocks.len() {
                self.group_pinned_blocks[gid] =
                    self.group_pinned_blocks[gid].saturating_sub(1);
            }
            self.reclaim_or_cache_unpinned_block(bid, false);
        }
    }

    fn reclaim_or_cache_unpinned_block(
        &mut self,
        bid: LogicalBlockId,
        force_discard_if_unpinned: bool,
    ) {
        let idx = bid.0 as usize;
        let should_discard = force_discard_if_unpinned
            || self.blocks[idx].discard_when_leaf
            || self.blocks[idx].invalidated;
        if self.blocks[idx].block_hash.is_some() && !should_discard {
            self.unpinned_cached_pages += self.blocks[idx].pages.len();
            if self.blocks[idx].cached_children == 0 {
                self.leaf_lru.push_leaf(bid, &mut self.blocks);
            }
        } else if self.blocks[idx].cached_children > 0 {
            // Interior radix node detached by SWA slide or invalidated LoRA: preserve until last cached child clears.
            self.blocks[idx].discard_when_leaf = true;
            if self.blocks[idx].in_leaf_lru {
                self.leaf_lru.remove(bid, &mut self.blocks);
            }
            if self.blocks[idx].block_hash.is_some() {
                self.unpinned_cached_pages += self.blocks[idx].pages.len();
            }
        } else {
            // Unsealed partial block, invalidated block, or leaf out-of-window SWA block: immediately reclaim!
            if self.blocks[idx].in_leaf_lru {
                self.leaf_lru.remove(bid, &mut self.blocks);
            }
            let group_id = self.blocks[idx].group_id;
            if let Some(h) = self.blocks[idx].block_hash.take() {
                self.remove_from_prefix_index_if_owner(group_id, h, bid);
            }
            let was_counted = self.blocks[idx].counted_as_child;
            self.blocks[idx].counted_as_child = false;
            let parent = self.blocks[idx].parent.take();
            let pages = std::mem::take(&mut self.blocks[idx].pages);
            self.pool.free_pages(&pages);
            self.blocks[idx].alive = false;
            self.blocks[idx].is_sealed = false;
            self.blocks[idx].discard_when_leaf = false;
            self.blocks[idx].cow_src_pins = 0;
            self.blocks[idx].lora_int_id = 0;
            self.blocks[idx].invalidated = false;
            self.free_logical_ids.push(bid);
            if was_counted {
                if let Some(pid) = parent {
                    self.decrement_parent_cached_children(pid);
                }
            }
        }
    }

    fn release_block(&mut self, bid: LogicalBlockId, force_discard_if_unpinned: bool) {
        let idx = bid.0 as usize;
        if idx >= self.blocks.len() || !self.blocks[idx].alive {
            return;
        }
        if self.blocks[idx].ref_count > 0 {
            self.blocks[idx].ref_count -= 1;
            if self.blocks[idx].ref_count == 0 && self.blocks[idx].cow_src_pins == 0 {
                let gid = self.blocks[idx].group_id;
                if gid < self.group_pinned_blocks.len() {
                    self.group_pinned_blocks[gid] =
                        self.group_pinned_blocks[gid].saturating_sub(1);
                }
            }
        }
        if self.blocks[idx].ref_count == 0 && self.blocks[idx].cow_src_pins == 0 {
            self.reclaim_or_cache_unpinned_block(bid, force_discard_if_unpinned);
        }
    }

    fn seal_block(
        &mut self,
        bid: LogicalBlockId,
        hash: BlockHash,
        parent: Option<LogicalBlockId>,
        token_ids: &[u32],
        extra: BlockHashExtra,
        emit_stored_event: bool,
    ) {
        let idx = bid.0 as usize;
        if self.blocks[idx].is_sealed {
            return;
        }
        let group_id = self.blocks[idx].group_id;
        self.blocks[idx].lora_int_id = extra.lora_int_id;
        self.blocks[idx].block_hash = Some(hash);
        self.blocks[idx].is_sealed = true;
        if let Some(pid) = parent {
            if self.blocks[pid.0 as usize].alive && pid != bid {
                self.blocks[idx].parent = Some(pid);
                self.blocks[idx].counted_as_child = true;
                self.blocks[pid.0 as usize].cached_children += 1;
                if self.blocks[pid.0 as usize].in_leaf_lru {
                    self.leaf_lru.remove(pid, &mut self.blocks);
                }
            } else {
                self.blocks[idx].parent = None;
                self.blocks[idx].counted_as_child = false;
            }
        } else {
            self.blocks[idx].parent = None;
            self.blocks[idx].counted_as_child = false;
        }

        if self.blocks[idx].invalidated {
            return;
        }

        let already_indexed = self
            .prefix_index
            .get(&(group_id, hash))
            .copied()
            .is_some_and(|existing| self.blocks[existing.0 as usize].alive);
        if !already_indexed {
            self.prefix_index.insert((group_id, hash), bid);
        }

        if emit_stored_event && !already_indexed {
            let parent_u64 =
                parent.and_then(|p| self.blocks[p.0 as usize].block_hash.map(|h| h.as_u64()));
            let backend = self.config.backend_label.clone();
            let lora_id = if extra.lora_int_id == 0 {
                None
            } else {
                Some(extra.lora_int_id.to_string())
            };
            self.emit_event(KVCacheEvent::BlockStored {
                block_hashes: vec![hash.as_u64()],
                parent_block_hash: parent_u64,
                token_ids: token_ids.to_vec(),
                block_size: self.config.block_size,
                lora_id,
                backend,
            });
        }
    }

    /// Lookup longest prefix match across active & cached blocks (`O(prompt_blocks)`) (#85, #86, #87, #90).
    ///
    /// Enforces sub-block prefix alignment (`floor(lcp / block_size) * block_size` leaving >= 1 tail token
    /// for logits) and converges SWA window validity, DSpark, and `ShortConv1D` snapshots in `O(prompt_blocks)`.
    pub fn get_computed_blocks(
        &mut self,
        prompt_tokens: &[u32],
        extra: BlockHashExtra,
    ) -> PrefixMatchResult {
        self.get_computed_blocks_with_mm(prompt_tokens, extra, &[])
    }

    /// Multimodal-aware prefix cache lookup (#85, #245).
    pub fn get_computed_blocks_with_mm(
        &mut self,
        prompt_tokens: &[u32],
        extra: BlockHashExtra,
        mm_spans: &[MmBlockHashSpan],
    ) -> PrefixMatchResult {
        let bs = self.config.block_size;
        if !self.config.enable_prefix_caching || prompt_tokens.len() <= bs {
            return PrefixMatchResult {
                matched_blocks: 0,
                aligned_prefix_tokens: 0,
                tail_recompute_offset: 0,
                full_attn_block_ids: Vec::new(),
                swa_block_ids: Vec::new(),
                dspark_block_ids: Vec::new(),
                conv_restore_block: None,
                block_hashes: Vec::new(),
            };
        }

        // Leave >= 1 tail token so the model always computes logits on the final token (#90).
        let max_match_blocks = (prompt_tokens.len().saturating_sub(1)) / bs;
        let hashes = compute_prompt_block_hashes_with_mm(
            self.config.prefix_hash_algo,
            &prompt_tokens[..max_match_blocks * bs],
            bs,
            extra,
            mm_spans,
        );

        let Some(primary_gid) = self.primary_attn_group().or(self.dspark_group) else {
            self.cache_misses += 1;
            return PrefixMatchResult {
                matched_blocks: 0,
                aligned_prefix_tokens: 0,
                tail_recompute_offset: 0,
                full_attn_block_ids: Vec::new(),
                swa_block_ids: Vec::new(),
                dspark_block_ids: Vec::new(),
                conv_restore_block: None,
                block_hashes: hashes,
            };
        };

        // Single forward pass on primary group: O(prompt_blocks).
        let mut matched_blocks = 0usize;
        for &h in &hashes {
            if self.prefix_index.contains_key(&(primary_gid, h)) {
                matched_blocks += 1;
            } else {
                break;
            }
        }

        // Single forward pass on DSparkDraft stopping at first miss: O(prompt_blocks).
        if let Some(ds_gid) = self.dspark_group {
            if ds_gid != primary_gid {
                let mut ds_match = 0usize;
                for &h in &hashes[..matched_blocks] {
                    if self.prefix_index.contains_key(&(ds_gid, h)) {
                        ds_match += 1;
                    } else {
                        break;
                    }
                }
                matched_blocks = ds_match;
            }
        }

        // Precompute SWA miss prefix table in O(prompt_blocks) so SWA validity for any
        // backed-off `m` is an O(1) check during ShortConv1D/SWA convergence.
        let mut swa_check: Option<(usize, Vec<Option<usize>>)> = None;
        if self.full_attn_group.is_some() {
            if let Some(swa_gid) = self.swa_group {
                if let KvGroupKind::SlidingWindowAttention { window_size } =
                    self.config.groups[swa_gid].kind
                {
                    if self.config.enable_swa_prefix_caching {
                        let mut last_miss: Option<usize> = None;
                        let mut last_miss_before = Vec::with_capacity(matched_blocks);
                        for (b, &h) in hashes[..matched_blocks].iter().enumerate() {
                            if !self.prefix_index.contains_key(&(swa_gid, h)) {
                                last_miss = Some(b);
                            }
                            last_miss_before.push(last_miss);
                        }
                        swa_check = Some((window_size, last_miss_before));
                    } else {
                        // Without SWA prefix caching, SWA must recompute from start.
                        matched_blocks = 0;
                    }
                }
            }
        }

        // Converge SWA window validity + ShortConv1D snapshot boundary in O(prompt_blocks) total.
        let mut conv_restore_block = None;
        while matched_blocks > 0 {
            let swa_ok = match &swa_check {
                None => true,
                Some((window_size, last_miss_before)) => {
                    let cutoff_blk = (matched_blocks * bs).saturating_sub(*window_size) / bs;
                    match last_miss_before[matched_blocks - 1] {
                        None => true,
                        Some(miss_idx) => miss_idx < cutoff_blk,
                    }
                }
            };
            let conv_ok = match self.conv_group {
                None => {
                    conv_restore_block = None;
                    true
                }
                Some(conv_gid) => {
                    if let Some(&cid) = self.prefix_index.get(&(conv_gid, hashes[matched_blocks - 1])) {
                        conv_restore_block = Some(cid);
                        true
                    } else {
                        conv_restore_block = None;
                        false
                    }
                }
            };
            if swa_ok && conv_ok {
                break;
            }
            conv_restore_block = None;
            matched_blocks -= 1;
        }

        if matched_blocks > 0 {
            self.cache_hits += matched_blocks as u64;
        } else {
            self.cache_misses += 1;
        }

        let mut full_attn_block_ids = Vec::new();
        if let Some(fgid) = self.full_attn_group {
            full_attn_block_ids.reserve(matched_blocks);
            for &h in &hashes[..matched_blocks] {
                if let Some(&bid) = self.prefix_index.get(&(fgid, h)) {
                    full_attn_block_ids.push(bid);
                }
            }
        }

        let mut swa_block_ids = Vec::new();
        if let Some(sgid) = self.swa_group {
            let aligned_toks = matched_blocks * bs;
            let window_size = match self.config.groups[sgid].kind {
                KvGroupKind::SlidingWindowAttention { window_size } => window_size,
                _ => usize::MAX,
            };
            let cutoff_blk = aligned_toks.saturating_sub(window_size) / bs;
            swa_block_ids.reserve(matched_blocks);
            for (b, &h) in hashes[..matched_blocks].iter().enumerate() {
                if b < cutoff_blk {
                    swa_block_ids.push(None);
                } else {
                    swa_block_ids.push(self.prefix_index.get(&(sgid, h)).copied());
                }
            }
        }

        let mut dspark_block_ids = Vec::new();
        if let Some(dgid) = self.dspark_group {
            dspark_block_ids.reserve(matched_blocks);
            for &h in &hashes[..matched_blocks] {
                if let Some(&bid) = self.prefix_index.get(&(dgid, h)) {
                    dspark_block_ids.push(bid);
                }
            }
        }

        let aligned_prefix_tokens = matched_blocks * bs;
        PrefixMatchResult {
            matched_blocks,
            aligned_prefix_tokens,
            tail_recompute_offset: aligned_prefix_tokens,
            full_attn_block_ids,
            swa_block_ids,
            dspark_block_ids,
            conv_restore_block,
            block_hashes: hashes,
        }
    }

    /// Detach and release SWA blocks whose token range lies strictly before `active_len - window_size` (#81).
    fn enforce_swa_window_for_len(&mut self, seq_id: SeqId, active_len: usize) {
        let Some(swa_gid) = self.swa_group else {
            return;
        };
        let window_size = match self.config.groups[swa_gid].kind {
            KvGroupKind::SlidingWindowAttention { window_size } => window_size,
            _ => return,
        };
        let bs = self.config.block_size;
        let to_release = {
            let Some(seq) = self.sequences.get_mut(&seq_id) else {
                return;
            };
            let effective_len = active_len.min(seq.tokens.len());
            let cutoff = effective_len.saturating_sub(window_size);
            let max_evict_blk = cutoff / bs;
            let table = &mut seq.group_blocks[swa_gid];
            let limit = max_evict_blk.min(table.len());
            let mut rel = Vec::new();
            for b in 0..limit {
                if let Some(bid) = table[b].take() {
                    let next_bid = if b + 1 < table.len() { table[b + 1] } else { None };
                    rel.push((bid, next_bid));
                }
            }
            rel
        };
        for (bid, next_opt) in to_release {
            if let Some(next_bid) = next_opt {
                let n_idx = next_bid.0 as usize;
                if n_idx < self.blocks.len()
                    && self.blocks[n_idx].alive
                    && self.blocks[n_idx].parent == Some(bid)
                {
                    self.blocks[n_idx].parent = None;
                    if self.blocks[n_idx].counted_as_child {
                        self.blocks[n_idx].counted_as_child = false;
                        let b_idx = bid.0 as usize;
                        if b_idx < self.blocks.len() && self.blocks[b_idx].alive {
                            self.blocks[b_idx].cached_children =
                                self.blocks[b_idx].cached_children.saturating_sub(1);
                        }
                    }
                }
            }
            let force_discard = !self.config.enable_swa_prefix_caching;
            self.release_block(bid, force_discard);
        }
    }

    fn enforce_swa_window(&mut self, seq_id: SeqId) {
        let seq_len = self.sequences.get(&seq_id).map_or(0, |s| s.tokens.len());
        self.enforce_swa_window_for_len(seq_id, seq_len);
    }

    /// Slide SWA window to full committed sequence length after a chunked prefill or multi-step batch (#81).
    pub fn enforce_swa_window_post_step(&mut self, seq_id: SeqId) {
        self.enforce_swa_window(seq_id);
    }

    fn rollback_cow_ops(&mut self, seq_id: SeqId, cow_ops: Vec<CowCopyOp>) {
        for op in cow_ops.into_iter().rev() {
            self.retain_block(op.src_block);
            if let Some(seq) = self.sequences.get_mut(&seq_id) {
                if let Some(last) = seq.group_blocks[op.group_id].last_mut() {
                    *last = Some(op.src_block);
                }
            }
            self.release_block(op.dst_block, false);
            self.cow_copies = self.cow_copies.saturating_sub(1);
        }
    }

    /// Allocate/append tokens for `seq_id` (both initial prompt prefill and decode turns) (#72-#74, #85-#87, #90).
    ///
    /// Returns `Ok(None)` cleanly (with zero leaked pages/ref_counts) if VRAM budget is exhausted.
    pub fn allocate_slots(
        &mut self,
        seq_id: SeqId,
        new_tokens: &[u32],
        extra: BlockHashExtra,
        matched: Option<&PrefixMatchResult>,
    ) -> Result<Option<KvAllocationOutcome>, KvCacheError> {
        self.allocate_slots_inner(seq_id, new_tokens, extra, &[], matched, false, false, false)
    }

    /// Allocate prefill chunk slots while retaining SWA blocks needed by the chunk's earliest query token (`prev_len + 1`).
    pub fn allocate_slots_deferred_swa(
        &mut self,
        seq_id: SeqId,
        new_tokens: &[u32],
        extra: BlockHashExtra,
        matched: Option<&PrefixMatchResult>,
    ) -> Result<Option<KvAllocationOutcome>, KvCacheError> {
        self.allocate_slots_inner(seq_id, new_tokens, extra, &[], matched, true, false, false)
    }

    /// Allocate slots for a scheduler step, deferring `prefix_index` sealing until the batch finishes computing (#85, #87).
    pub fn allocate_slots_for_step(
        &mut self,
        seq_id: SeqId,
        new_tokens: &[u32],
        extra: BlockHashExtra,
        matched: Option<&PrefixMatchResult>,
        defer_swa_to_active_start: bool,
    ) -> Result<Option<KvAllocationOutcome>, KvCacheError> {
        self.allocate_slots_inner(
            seq_id,
            new_tokens,
            extra,
            &[],
            matched,
            defer_swa_to_active_start,
            true,
            false,
        )
    }

    /// Same as `allocate_slots_for_step`, also capturing ShortConv1D snapshots at the final prompt tail boundary.
    pub fn allocate_slots_for_step_tail(
        &mut self,
        seq_id: SeqId,
        new_tokens: &[u32],
        extra: BlockHashExtra,
        matched: Option<&PrefixMatchResult>,
        defer_swa_to_active_start: bool,
        snapshot_tail_boundary: bool,
    ) -> Result<Option<KvAllocationOutcome>, KvCacheError> {
        self.allocate_slots_inner(
            seq_id,
            new_tokens,
            extra,
            &[],
            matched,
            defer_swa_to_active_start,
            true,
            snapshot_tail_boundary,
        )
    }

    /// Multimodal-aware slot allocation storing `mm_spans` on new sequences (#245).
    pub fn allocate_slots_for_step_with_mm(
        &mut self,
        seq_id: SeqId,
        new_tokens: &[u32],
        extra: BlockHashExtra,
        mm_spans: &[MmBlockHashSpan],
        matched: Option<&PrefixMatchResult>,
        defer_swa_to_active_start: bool,
    ) -> Result<Option<KvAllocationOutcome>, KvCacheError> {
        self.allocate_slots_inner(
            seq_id,
            new_tokens,
            extra,
            mm_spans,
            matched,
            defer_swa_to_active_start,
            true,
            false,
        )
    }

    /// Same as `allocate_slots_for_step_with_mm`, also capturing ShortConv1D snapshots at the final prompt tail boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn allocate_slots_for_step_with_mm_tail(
        &mut self,
        seq_id: SeqId,
        new_tokens: &[u32],
        extra: BlockHashExtra,
        mm_spans: &[MmBlockHashSpan],
        matched: Option<&PrefixMatchResult>,
        defer_swa_to_active_start: bool,
        snapshot_tail_boundary: bool,
    ) -> Result<Option<KvAllocationOutcome>, KvCacheError> {
        self.allocate_slots_inner(
            seq_id,
            new_tokens,
            extra,
            mm_spans,
            matched,
            defer_swa_to_active_start,
            true,
            snapshot_tail_boundary,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn allocate_slots_inner(
        &mut self,
        seq_id: SeqId,
        new_tokens: &[u32],
        extra: BlockHashExtra,
        mm_spans: &[MmBlockHashSpan],
        matched: Option<&PrefixMatchResult>,
        defer_swa_to_active_start: bool,
        defer_prefix_seal: bool,
        snapshot_tail_boundary: bool,
    ) -> Result<Option<KvAllocationOutcome>, KvCacheError> {
        let bs = self.config.block_size;
        let is_new_seq = !self.sequences.contains_key(&seq_id);
        let prefix_blocks = if is_new_seq {
            matched.map_or(0, |m| m.matched_blocks)
        } else {
            0
        };
        let aligned_prefix_tokens = prefix_blocks * bs;

        let (prev_tokens_len, target_tokens_len, total_blocks_needed, existing_blocks_count) =
            if is_new_seq {
                if new_tokens.len() < aligned_prefix_tokens {
                    return Err(KvCacheError::InvalidOperation(
                        "matched prefix exceeds prompt length".to_string(),
                    ));
                }
                let tgt = new_tokens.len();
                let blocks_needed = tgt.div_ceil(bs);
                (0, tgt, blocks_needed, prefix_blocks)
            } else {
                let seq = self.sequences.get(&seq_id).unwrap();
                let prev = seq.tokens.len();
                let tgt = prev + new_tokens.len();
                let blocks_needed = tgt.div_ceil(bs);
                let existing = self
                    .primary_attn_group()
                    .or(self.dspark_group)
                    .and_then(|gid| seq.group_blocks.get(gid))
                    .map_or(0, |v| v.len());
                (prev, tgt, blocks_needed, existing)
            };

        // Compute exact physical pages belonging to unpinned matched blocks that will be pinned.
        let mut unpinned_matched_pages = 0usize;
        let mut extra_pinned_for_group = vec![0usize; self.config.groups.len()];
        if is_new_seq && prefix_blocks > 0 {
            if let Some(m) = matched {
                let mut seen: HashSet<LogicalBlockId> = HashSet::new();
                let mut check_bid = |bid: LogicalBlockId| -> Result<(), KvCacheError> {
                    let idx = bid.0 as usize;
                    if idx >= self.blocks.len() || !self.blocks[idx].alive {
                        return Err(KvCacheError::InvalidOperation(format!(
                            "matched block {:?} is no longer alive",
                            bid
                        )));
                    }
                    if seen.insert(bid)
                        && self.blocks[idx].ref_count == 0
                        && self.blocks[idx].cow_src_pins == 0
                    {
                        let gid = self.blocks[idx].group_id;
                        if gid < extra_pinned_for_group.len() {
                            extra_pinned_for_group[gid] += 1;
                        }
                        if self.blocks[idx].block_hash.is_some() {
                            unpinned_matched_pages += self.blocks[idx].pages.len();
                        }
                    }
                    Ok(())
                };
                if self.full_attn_group.is_some() {
                    for &bid in &m.full_attn_block_ids {
                        check_bid(bid)?;
                    }
                }
                if self.swa_group.is_some() {
                    for &bid_opt in &m.swa_block_ids {
                        if let Some(bid) = bid_opt {
                            check_bid(bid)?;
                        }
                    }
                }
                if self.dspark_group.is_some() {
                    for &bid in &m.dspark_block_ids {
                        check_bid(bid)?;
                    }
                }
                if let Some(cid) = m.conv_restore_block {
                    check_bid(cid)?;
                }
            }
        }

        // Estimate worst-case new physical pages required (including CoW on partial tail + ShortConv1D snapshots).
        let mut worst_case_pages = 0usize;
        let delta_blocks = total_blocks_needed.saturating_sub(existing_blocks_count);
        for (gid, g) in self.config.groups.iter().enumerate() {
            match g.kind {
                KvGroupKind::ShortConv1DState {
                    snapshot_stride_blocks,
                    ..
                } => {
                    if self.config.enable_prefix_caching {
                        let prev_full = if is_new_seq {
                            prefix_blocks
                        } else {
                            self.sequences
                                .get(&seq_id)
                                .unwrap()
                                .sealed_hashes
                                .len()
                                .min(prev_tokens_len / bs)
                        };
                        let new_full = target_tokens_len / bs;
                        let stride = snapshot_stride_blocks.max(1);
                        let mut snaps = (new_full / stride).saturating_sub(prev_full / stride);
                        if snapshot_tail_boundary && stride > 1 && new_full > prev_full {
                            snaps += 2;
                        }
                        worst_case_pages += snaps * g.pages_per_block;
                        extra_pinned_for_group[gid] += snaps;
                    }
                }
                KvGroupKind::SlidingWindowAttention { .. } => {
                    worst_case_pages += delta_blocks * g.pages_per_block;
                    extra_pinned_for_group[gid] += delta_blocks;
                }
                _ => {
                    worst_case_pages += delta_blocks * g.pages_per_block;
                    extra_pinned_for_group[gid] += delta_blocks;
                }
            }
        }
        // CoW worst-case for shared partial tail on existing sequence
        let mut needs_cow = false;
        if !is_new_seq && prev_tokens_len % bs != 0 && !new_tokens.is_empty() {
            let seq = self.sequences.get(&seq_id).unwrap();
            for (gid, g) in self.config.groups.iter().enumerate() {
                if matches!(g.kind, KvGroupKind::ShortConv1DState { .. }) {
                    continue;
                }
                if let Some(Some(tail_bid)) = seq.group_blocks[gid].last().copied() {
                    if self.blocks[tail_bid.0 as usize].ref_count > 1 {
                        needs_cow = true;
                        worst_case_pages += g.pages_per_block;
                        extra_pinned_for_group[gid] += 1;
                    }
                }
            }
        }

        let available_for_new = self.evictable_pages().saturating_sub(unpinned_matched_pages);
        if worst_case_pages > available_for_new {
            return Ok(None);
        }
        for (gid, &extra) in extra_pinned_for_group.iter().enumerate() {
            if let Some(max_bpg) = self.group_max_blocks(gid) {
                if self.group_pinned_blocks[gid].saturating_add(extra) > max_bpg {
                    return Ok(None);
                }
            }
        }

        // Capture snapshot for transactional rollback on existing sequence.
        let existing_snapshot = if !is_new_seq {
            let seq = self.sequences.get(&seq_id).unwrap();
            Some((
                seq.tokens.len(),
                seq.sealed_hashes.len(),
                seq.group_blocks.iter().map(|v| v.len()).collect::<Vec<_>>(),
                seq.pinned_conv_blocks.len(),
                seq.pending_conv_blocks.len(),
                seq.fork_meta.clone(),
                self.cow_copies,
            ))
        } else {
            None
        };

        let mut cow_ops = Vec::new();
        if needs_cow {
            cow_ops = self.ensure_writable_tail(seq_id)?;
        }

        let mut conv_restore_pages = None;
        if is_new_seq {
            let num_groups = self.config.groups.len();
            let mut group_blocks = vec![Vec::with_capacity(total_blocks_needed); num_groups];
            let mut sealed_hashes = Vec::new();
            let mut pinned_conv_blocks = Vec::new();

            if let Some(m) = matched {
                if prefix_blocks > 0 {
                    sealed_hashes.extend_from_slice(&m.block_hashes[..prefix_blocks]);
                    if let Some(fgid) = self.full_attn_group {
                        for &bid in &m.full_attn_block_ids {
                            self.retain_block(bid);
                            group_blocks[fgid].push(Some(bid));
                        }
                    }
                    if let Some(sgid) = self.swa_group {
                        for &bid_opt in &m.swa_block_ids {
                            if let Some(bid) = bid_opt {
                                self.retain_block(bid);
                            }
                            group_blocks[sgid].push(bid_opt);
                        }
                    }
                    if let Some(dgid) = self.dspark_group {
                        for &bid in &m.dspark_block_ids {
                            self.retain_block(bid);
                            group_blocks[dgid].push(Some(bid));
                        }
                    }
                    if let Some(cid) = m.conv_restore_block {
                        self.retain_block(cid);
                        conv_restore_pages = Some(self.blocks[cid.0 as usize].pages.clone());
                        pinned_conv_blocks.push((aligned_prefix_tokens, cid));
                    }
                }
            }

            self.sequences.insert(
                seq_id,
                SequenceRecord {
                    tokens: new_tokens.to_vec(),
                    extra,
                    mm_spans: mm_spans.to_vec(),
                    group_blocks,
                    sealed_hashes,
                    pinned_conv_blocks,
                    pending_conv_blocks: Vec::new(),
                    fork_meta: None,
                },
            );
        } else {
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            seq.tokens.extend_from_slice(new_tokens);
        }

        // Allocate remaining blocks [existing_blocks_count .. total_blocks_needed) transactionally.
        // Note: prefill tokens in this batch still attend to prior blocks inside the chunk, and
        // APC requires sealed SWA blocks before enforce_swa_window slides/releases out-of-window blocks.
        let mut alloc_err: Option<KvCacheError> = None;
        'alloc_loop: for blk_idx in existing_blocks_count..total_blocks_needed {
            for gid in 0..self.config.groups.len() {
                if matches!(
                    self.config.groups[gid].kind,
                    KvGroupKind::ShortConv1DState { .. }
                ) {
                    continue;
                }
                let parent = if blk_idx > 0 {
                    self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                        .get(blk_idx - 1)
                        .copied()
                        .flatten()
                } else {
                    None
                };
                let pages_per_blk = self.config.groups[gid].pages_per_block;
                let Some(pages) = self.alloc_pages_with_eviction(pages_per_blk) else {
                    alloc_err = Some(KvCacheError::OutOfMemory {
                        needed_pages: pages_per_blk,
                        available_pages: self.evictable_pages(),
                    });
                    break 'alloc_loop;
                };
                let bid = self.alloc_logical_block(gid, pages, parent, extra.lora_int_id);
                self.sequences.get_mut(&seq_id).unwrap().group_blocks[gid].push(Some(bid));
            }
        }

        // Precompute new full block hashes and reserve/acquire ShortConv1D snapshots before sealing.
        struct PendingSeal {
            blk_idx: usize,
            hash: BlockHash,
            blk_tokens: Vec<u32>,
            conv_block: Option<(usize, LogicalBlockId, Vec<PhysicalPageId>, bool)>, // (boundary_toks, cid, pages, needs_seal)
        }
        let mut pending_seals = Vec::new();
        if alloc_err.is_none() {
            let full_blocks_total = target_tokens_len / bs;
            let seq_ro = self.sequences.get(&seq_id).unwrap();
            let already_sealed = seq_ro.sealed_hashes.len();
            let mut running_parent_hash = seq_ro.sealed_hashes.last().copied();
            let seq_extra = seq_ro.extra;

            for blk_idx in already_sealed..full_blocks_total {
                let seq_ref = self.sequences.get(&seq_id).unwrap();
                let blk_start = blk_idx * bs;
                let blk_end = blk_start + bs;
                let blk_tokens = seq_ref.tokens[blk_start..blk_end].to_vec();
                let eff_extra = effective_block_extra(seq_extra, &seq_ref.mm_spans, blk_start, blk_end);
                let hash = compute_block_hash(
                    self.config.prefix_hash_algo,
                    &BlockHashKey {
                        parent_hash: running_parent_hash,
                        token_ids: &blk_tokens,
                        block_size: bs,
                        extra: eff_extra,
                    },
                );
                running_parent_hash = Some(hash);

                let mut conv_block = None;
                if self.config.enable_prefix_caching {
                    if let Some(conv_gid) = self.conv_group {
                        let stride = match self.config.groups[conv_gid].kind {
                            KvGroupKind::ShortConv1DState {
                                snapshot_stride_blocks,
                                ..
                            } => snapshot_stride_blocks.max(1),
                            _ => 1,
                        };
                        let is_tail_snap = snapshot_tail_boundary
                            && stride > 1
                            && (blk_idx + 1 == full_blocks_total
                                || (target_tokens_len % bs == 0 && blk_idx + 2 == full_blocks_total));
                        if (blk_idx + 1) % stride == 0 || is_tail_snap {
                            let boundary_toks = (blk_idx + 1) * bs;
                            if let Some(&existing_cid) = self.prefix_index.get(&(conv_gid, hash)) {
                                self.retain_block(existing_cid);
                                let pages = self.blocks[existing_cid.0 as usize].pages.clone();
                                conv_block = Some((boundary_toks, existing_cid, pages, false));
                            } else {
                                let pages_per_blk = self.config.groups[conv_gid].pages_per_block;
                                if let Some(pages) = self.alloc_pages_with_eviction(pages_per_blk) {
                                    let cid =
                                        self.alloc_logical_block(conv_gid, pages.clone(), None, extra.lora_int_id);
                                    conv_block = Some((boundary_toks, cid, pages, true));
                                } else {
                                    alloc_err = Some(KvCacheError::OutOfMemory {
                                        needed_pages: pages_per_blk,
                                        available_pages: self.evictable_pages(),
                                    });
                                    break;
                                }
                            }
                        }
                    }
                }
                pending_seals.push(PendingSeal {
                    blk_idx,
                    hash,
                    blk_tokens,
                    conv_block,
                });
            }
        }

        if let Some(err) = alloc_err {
            for ps in pending_seals {
                if let Some((_, cid, _, _)) = ps.conv_block {
                    self.release_block(cid, false);
                }
            }
            if is_new_seq {
                self.free_sequence(seq_id);
            } else if let Some((
                prev_len,
                prev_sealed_len,
                prev_group_lens,
                prev_pinned_conv_len,
                prev_pending_conv_len,
                prev_fork_meta,
                prev_cow_copies,
            )) = existing_snapshot
            {
                let mut to_release = Vec::new();
                if let Some(seq) = self.sequences.get_mut(&seq_id) {
                    seq.tokens.truncate(prev_len);
                    seq.sealed_hashes.truncate(prev_sealed_len);
                    seq.pinned_conv_blocks.truncate(prev_pinned_conv_len);
                    while seq.pending_conv_blocks.len() > prev_pending_conv_len {
                        if let Some((_, cid)) = seq.pending_conv_blocks.pop() {
                            to_release.push(cid);
                        }
                    }
                    for (gid, table) in seq.group_blocks.iter_mut().enumerate() {
                        while table.len() > prev_group_lens[gid] {
                            if let Some(Some(bid)) = table.pop() {
                                to_release.push(bid);
                            }
                        }
                    }
                    seq.fork_meta = prev_fork_meta;
                }
                for bid in to_release.into_iter().rev() {
                    self.release_block(bid, false);
                }
                self.rollback_cow_ops(seq_id, cow_ops);
                self.cow_copies = prev_cow_copies;
            }
            return Err(err);
        }

        // All allocations succeeded: seal full blocks immediately unless deferred until step completion.
        let mut capture_conv_boundaries = Vec::new();
        let primary_gid = self.primary_attn_group().or(self.dspark_group);
        let seq_extra = self.sequences.get(&seq_id).unwrap().extra;
        for ps in pending_seals {
            if defer_prefix_seal {
                if self.config.enable_prefix_caching {
                    if let Some((boundary_toks, cid, pages, _needs_seal)) = ps.conv_block {
                        let already_tracked = {
                            let seq = self.sequences.get(&seq_id).unwrap();
                            seq.pending_conv_blocks
                                .iter()
                                .any(|&(p, _)| p == boundary_toks)
                                || seq
                                    .pinned_conv_blocks
                                    .iter()
                                    .any(|&(p, _)| p == boundary_toks)
                        };
                        if already_tracked {
                            self.release_block(cid, false);
                        } else {
                            self.sequences
                                .get_mut(&seq_id)
                                .unwrap()
                                .pending_conv_blocks
                                .push((boundary_toks, cid));
                            capture_conv_boundaries.push((boundary_toks, ps.hash, pages));
                        }
                    }
                }
                continue;
            }

            self.sequences
                .get_mut(&seq_id)
                .unwrap()
                .sealed_hashes
                .push(ps.hash);

            if self.config.enable_prefix_caching {
                for gid in 0..self.config.groups.len() {
                    if matches!(
                        self.config.groups[gid].kind,
                        KvGroupKind::ShortConv1DState { .. }
                    ) {
                        continue;
                    }
                    if Some(gid) == self.swa_group && !self.config.enable_swa_prefix_caching {
                        continue;
                    }
                    let bid_opt = self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                        .get(ps.blk_idx)
                        .copied()
                        .flatten();
                    if let Some(bid) = bid_opt {
                        let parent_bid = if ps.blk_idx > 0 {
                            self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                                .get(ps.blk_idx - 1)
                                .copied()
                                .flatten()
                        } else {
                            None
                        };
                        let emit = Some(gid) == primary_gid;
                        self.seal_block(
                            bid,
                            ps.hash,
                            parent_bid,
                            &ps.blk_tokens,
                            seq_extra,
                            emit,
                        );
                    }
                }

                if let Some((boundary_toks, cid, pages, needs_seal)) = ps.conv_block {
                    if needs_seal {
                        self.seal_block(cid, ps.hash, None, &ps.blk_tokens, seq_extra, false);
                    }
                    // Discard any redundant pre-reserved pending conv block at this boundary.
                    let redundant = {
                        let seq = self.sequences.get_mut(&seq_id).unwrap();
                        let mut rem = Vec::new();
                        seq.pending_conv_blocks.retain(|&(pos, pcid)| {
                            if pos == boundary_toks {
                                rem.push(pcid);
                                false
                            } else {
                                true
                            }
                        });
                        rem
                    };
                    for pcid in redundant {
                        self.release_block(pcid, false);
                    }
                    self.sequences
                        .get_mut(&seq_id)
                        .unwrap()
                        .pinned_conv_blocks
                        .push((boundary_toks, cid));
                    capture_conv_boundaries.push((boundary_toks, ps.hash, pages));
                }
            }
        }

        // Enforce SWA sliding window bounds (#81).
        if defer_swa_to_active_start {
            let active_start_len = if is_new_seq {
                aligned_prefix_tokens.saturating_add(1)
            } else {
                prev_tokens_len.saturating_add(1)
            };
            self.enforce_swa_window_for_len(seq_id, active_start_len);
        } else {
            self.enforce_swa_window(seq_id);
        }

        Ok(Some(KvAllocationOutcome {
            seq_id,
            aligned_prefix_tokens,
            tail_recompute_offset: aligned_prefix_tokens,
            num_total_tokens: target_tokens_len,
            cow_ops,
            conv_restore_pages,
            capture_conv_boundaries,
        }))
    }

    /// Lazy incremental decode slot reservation without requiring token IDs upfront (#66).
    /// Performs CoW (`ensure_writable_tail`) if writing into a shared partial block (#73),
    /// and pre-reserves `ShortConv1D` snapshot pages for block boundaries crossed during decode.
    pub fn allocate_decode_slots(
        &mut self,
        seq_id: SeqId,
        num_new_tokens: usize,
    ) -> Result<Option<Vec<CowCopyOp>>, KvCacheError> {
        let bs = self.config.block_size;
        let (prev_len, existing_blocks, existing_group_lens, prev_pending_len, prev_fork_meta) = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvCacheError::SequenceNotFound(seq_id))?;
            (
                seq.tokens.len(),
                self.primary_attn_group()
                    .or(self.dspark_group)
                    .and_then(|gid| seq.group_blocks.get(gid))
                    .map_or(0, |v| v.len()),
                seq.group_blocks.iter().map(|v| v.len()).collect::<Vec<_>>(),
                seq.pending_conv_blocks.len(),
                seq.fork_meta.clone(),
            )
        };
        if num_new_tokens == 0 {
            return Ok(Some(Vec::new()));
        }
        let target_len = prev_len + num_new_tokens;
        let total_blocks = target_len.div_ceil(bs);
        let delta_blocks = total_blocks.saturating_sub(existing_blocks);

        let mut needed_pages = 0usize;
        let mut extra_pinned_for_group = vec![0usize; self.config.groups.len()];
        let mut conv_boundaries_to_reserve = Vec::new();
        for (gid, g) in self.config.groups.iter().enumerate() {
            match g.kind {
                KvGroupKind::ShortConv1DState {
                    snapshot_stride_blocks,
                    ..
                } => {
                    if self.config.enable_prefix_caching {
                        let seq = self.sequences.get(&seq_id).unwrap();
                        let stride = snapshot_stride_blocks.max(1);
                        let prev_full = seq.sealed_hashes.len().min(prev_len / bs);
                        let new_full = target_len / bs;
                        for blk_idx in prev_full..new_full {
                            if (blk_idx + 1) % stride == 0 {
                                let boundary_toks = (blk_idx + 1) * bs;
                                let already_has = seq
                                    .pending_conv_blocks
                                    .iter()
                                    .any(|&(p, _)| p == boundary_toks)
                                    || seq
                                        .pinned_conv_blocks
                                        .iter()
                                        .any(|&(p, _)| p == boundary_toks);
                                if !already_has {
                                    conv_boundaries_to_reserve.push(boundary_toks);
                                    needed_pages += g.pages_per_block;
                                    extra_pinned_for_group[gid] += 1;
                                }
                            }
                        }
                    }
                }
                _ => {
                    needed_pages += delta_blocks * g.pages_per_block;
                    extra_pinned_for_group[gid] += delta_blocks;
                }
            }
        }
        let mut need_cow = false;
        if prev_len % bs != 0 {
            let seq = self.sequences.get(&seq_id).unwrap();
            for (gid, g) in self.config.groups.iter().enumerate() {
                if matches!(g.kind, KvGroupKind::ShortConv1DState { .. }) {
                    continue;
                }
                if let Some(Some(tail)) = seq.group_blocks[gid].last().copied() {
                    if self.blocks[tail.0 as usize].ref_count > 1 {
                        need_cow = true;
                        needed_pages += g.pages_per_block;
                        extra_pinned_for_group[gid] += 1;
                    }
                }
            }
        }
        if needed_pages > self.evictable_pages() {
            return Ok(None);
        }
        for (gid, &extra) in extra_pinned_for_group.iter().enumerate() {
            if let Some(max_bpg) = self.group_max_blocks(gid) {
                if self.group_pinned_blocks[gid].saturating_add(extra) > max_bpg {
                    return Ok(None);
                }
            }
        }

        let prev_cow_copies = self.cow_copies;
        let cow_ops = if need_cow {
            self.ensure_writable_tail(seq_id)?
        } else {
            Vec::new()
        };

        let seq_lora_id = self.sequences.get(&seq_id).unwrap().extra.lora_int_id;
        let mut alloc_err: Option<KvCacheError> = None;
        'decode_alloc: for blk_idx in existing_blocks..total_blocks {
            for gid in 0..self.config.groups.len() {
                if matches!(
                    self.config.groups[gid].kind,
                    KvGroupKind::ShortConv1DState { .. }
                ) {
                    continue;
                }
                let parent = if blk_idx > 0 {
                    self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                        .get(blk_idx - 1)
                        .copied()
                        .flatten()
                } else {
                    None
                };
                let pages_per_blk = self.config.groups[gid].pages_per_block;
                let Some(pages) = self.alloc_pages_with_eviction(pages_per_blk) else {
                    alloc_err = Some(KvCacheError::OutOfMemory {
                        needed_pages: pages_per_blk,
                        available_pages: self.evictable_pages(),
                    });
                    break 'decode_alloc;
                };
                let bid = self.alloc_logical_block(gid, pages, parent, seq_lora_id);
                self.sequences.get_mut(&seq_id).unwrap().group_blocks[gid].push(Some(bid));
            }
        }

        if alloc_err.is_none() && !conv_boundaries_to_reserve.is_empty() {
            if let Some(conv_gid) = self.conv_group {
                let pages_per_blk = self.config.groups[conv_gid].pages_per_block;
                for boundary_toks in conv_boundaries_to_reserve {
                    let Some(pages) = self.alloc_pages_with_eviction(pages_per_blk) else {
                        alloc_err = Some(KvCacheError::OutOfMemory {
                            needed_pages: pages_per_blk,
                            available_pages: self.evictable_pages(),
                        });
                        break;
                    };
                    let cid = self.alloc_logical_block(conv_gid, pages, None, seq_lora_id);
                    self.sequences
                        .get_mut(&seq_id)
                        .unwrap()
                        .pending_conv_blocks
                        .push((boundary_toks, cid));
                }
            }
        }

        if let Some(err) = alloc_err {
            let mut to_release = Vec::new();
            let mut conv_release = Vec::new();
            if let Some(seq) = self.sequences.get_mut(&seq_id) {
                while seq.pending_conv_blocks.len() > prev_pending_len {
                    if let Some((_, cid)) = seq.pending_conv_blocks.pop() {
                        conv_release.push(cid);
                    }
                }
                for (gid, table) in seq.group_blocks.iter_mut().enumerate() {
                    while table.len() > existing_group_lens[gid] {
                        if let Some(Some(bid)) = table.pop() {
                            to_release.push(bid);
                        }
                    }
                }
                seq.fork_meta = prev_fork_meta;
            }
            for cid in conv_release.into_iter().rev() {
                self.release_block(cid, false);
            }
            for bid in to_release.into_iter().rev() {
                self.release_block(bid, false);
            }
            self.rollback_cow_ops(seq_id, cow_ops);
            self.cow_copies = prev_cow_copies;
            return Err(err);
        }

        Ok(Some(cow_ops))
    }

    /// Commit computed prefill blocks up to `computed_tokens` into `prefix_index` after the GPU step finishes (#85, #87).
    pub fn commit_prefill_blocks(
        &mut self,
        seq_id: SeqId,
        computed_tokens: usize,
    ) -> Result<(), KvCacheError> {
        let clamped_len = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvCacheError::SequenceNotFound(seq_id))?;
            computed_tokens.min(seq.tokens.len())
        };
        self.seal_computed_blocks_up_to(seq_id, clamped_len, true);
        Ok(())
    }

    /// Commit decoded token IDs after a step and seal any newly completed full KV blocks (#66, #85, #87).
    /// NOTE: ShortConv1D snapshots are NOT sealed during decode because decode steps do not emit
    /// exact boundary `CapturePages` ops (especially across multi-token speculative steps); sealing an
    /// uncaptured conv block would cause subsequent APC hits to zero all ShortConv1D states!
    pub fn commit_decode_tokens(
        &mut self,
        seq_id: SeqId,
        tokens: &[u32],
    ) -> Result<(), KvCacheError> {
        {
            let seq = self
                .sequences
                .get_mut(&seq_id)
                .ok_or(KvCacheError::SequenceNotFound(seq_id))?;
            seq.tokens.extend_from_slice(tokens);
        }
        let target_len = self.sequences.get(&seq_id).unwrap().tokens.len();
        self.seal_computed_blocks_up_to(seq_id, target_len, false);
        self.enforce_swa_window(seq_id);
        Ok(())
    }

    fn seal_computed_blocks_up_to(&mut self, seq_id: SeqId, computed_tokens: usize, seal_conv: bool) {
        let bs = self.config.block_size;
        let full_blocks_total = computed_tokens / bs;
        let already_sealed = self.sequences.get(&seq_id).unwrap().sealed_hashes.len();
        let allocated_blocks = self
            .primary_attn_group()
            .or(self.dspark_group)
            .and_then(|gid| {
                self.sequences
                    .get(&seq_id)
                    .and_then(|seq| seq.group_blocks.get(gid))
            })
            .map_or(0, |v| v.len());
        let seal_upto = full_blocks_total.min(allocated_blocks);

        for blk_idx in already_sealed..seal_upto {
            let blk_start = blk_idx * bs;
            let blk_end = blk_start + bs;
            let (blk_tokens, parent_hash, eff_extra) = {
                let seq_ref = self.sequences.get(&seq_id).unwrap();
                (
                    seq_ref.tokens[blk_start..blk_end].to_vec(),
                    seq_ref.sealed_hashes.last().copied(),
                    effective_block_extra(seq_ref.extra, &seq_ref.mm_spans, blk_start, blk_end),
                )
            };
            let hash = compute_block_hash(
                self.config.prefix_hash_algo,
                &BlockHashKey {
                    parent_hash,
                    token_ids: &blk_tokens,
                    block_size: bs,
                    extra: eff_extra,
                },
            );
            self.sequences
                .get_mut(&seq_id)
                .unwrap()
                .sealed_hashes
                .push(hash);

            if self.config.enable_prefix_caching {
                let primary_gid = self.primary_attn_group().or(self.dspark_group);
                for gid in 0..self.config.groups.len() {
                    if matches!(
                        self.config.groups[gid].kind,
                        KvGroupKind::ShortConv1DState { .. }
                    ) {
                        continue;
                    }
                    if Some(gid) == self.swa_group && !self.config.enable_swa_prefix_caching {
                        continue;
                    }
                    let bid_opt = self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                        .get(blk_idx)
                        .copied()
                        .flatten();
                    if let Some(bid) = bid_opt {
                        let parent_bid = if blk_idx > 0 {
                            self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                                .get(blk_idx - 1)
                                .copied()
                                .flatten()
                        } else {
                            None
                        };
                        self.seal_block(
                            bid,
                            hash,
                            parent_bid,
                            &blk_tokens,
                            eff_extra,
                            Some(gid) == primary_gid,
                        );
                    }
                }

                if let Some(conv_gid) = self.conv_group {
                    let stride = match self.config.groups[conv_gid].kind {
                        KvGroupKind::ShortConv1DState {
                            snapshot_stride_blocks,
                            ..
                        } => snapshot_stride_blocks.max(1),
                        _ => 1,
                    };
                    let boundary_toks = (blk_idx + 1) * bs;
                    let pending_cid = {
                        let seq = self.sequences.get_mut(&seq_id).unwrap();
                        if let Some(pos) = seq
                            .pending_conv_blocks
                            .iter()
                            .position(|&(p, _)| p == boundary_toks)
                        {
                            Some(seq.pending_conv_blocks.remove(pos).1)
                        } else {
                            None
                        }
                    };
                    if pending_cid.is_some() || (blk_idx + 1) % stride == 0 {
                        if !seal_conv {
                            // Never seal uncaptured decode-time conv snapshots into prefix_index.
                            if let Some(pcid) = pending_cid {
                                self.release_block(pcid, false);
                            }
                        } else if let Some(&existing_cid) = self.prefix_index.get(&(conv_gid, hash)) {
                            if let Some(pcid) = pending_cid {
                                self.release_block(pcid, false);
                            }
                            self.retain_block(existing_cid);
                            self.sequences
                                .get_mut(&seq_id)
                                .unwrap()
                                .pinned_conv_blocks
                                .push((boundary_toks, existing_cid));
                        } else if let Some(pcid) = pending_cid {
                            self.seal_block(pcid, hash, None, &blk_tokens, eff_extra, false);
                            self.sequences
                                .get_mut(&seq_id)
                                .unwrap()
                                .pinned_conv_blocks
                                .push((boundary_toks, pcid));
                        }
                    }
                }
            }
        }
    }

    /// Fork `parent_seq_id` into `child_seq_id` with Copy-on-Write prefix sharing (#73).
    ///
    /// Full prefix blocks are shared read-only (`ref_count += 1`); any partial trailing block
    /// is also shared with `cow_pending = true` until either sequence mutates its tail.
    pub fn fork_sequence(
        &mut self,
        parent_seq_id: SeqId,
        child_seq_id: SeqId,
    ) -> Result<ForkDivergenceMeta, KvCacheError> {
        if self.sequences.contains_key(&child_seq_id) {
            return Err(KvCacheError::SequenceAlreadyExists(child_seq_id));
        }
        let parent = self
            .sequences
            .get(&parent_seq_id)
            .ok_or(KvCacheError::SequenceNotFound(parent_seq_id))?
            .clone();

        let bs = self.config.block_size;
        let full_blocks = parent.tokens.len() / bs;
        let partial_tokens = parent.tokens.len() % bs;

        for group_table in &parent.group_blocks {
            for &bid_opt in group_table {
                if let Some(bid) = bid_opt {
                    self.retain_block(bid);
                }
            }
        }
        for &(_, cid) in &parent.pinned_conv_blocks {
            self.retain_block(cid);
        }
        for &(_, cid) in &parent.pending_conv_blocks {
            self.retain_block(cid);
        }

        let meta = ForkDivergenceMeta {
            parent_seq_id,
            child_seq_id,
            shared_prefix_blocks: full_blocks,
            shared_prefix_tokens: full_blocks * bs,
            partial_block_tokens: partial_tokens,
            cow_pending: partial_tokens > 0,
        };

        let mut child = parent;
        child.fork_meta = Some(meta.clone());
        self.sequences.insert(child_seq_id, child);
        Ok(meta)
    }

    /// Trigger Copy-on-Write on `seq_id`'s trailing partial block if `ref_count > 1` (#73).
    pub fn ensure_writable_tail(&mut self, seq_id: SeqId) -> Result<Vec<CowCopyOp>, KvCacheError> {
        let bs = self.config.block_size;
        let num_tokens = self
            .sequences
            .get(&seq_id)
            .ok_or(KvCacheError::SequenceNotFound(seq_id))?
            .tokens
            .len();
        let valid_tokens = num_tokens % bs;
        if valid_tokens == 0 {
            return Ok(Vec::new());
        }

        let mut total_pages_needed = 0usize;
        {
            let seq = self.sequences.get(&seq_id).unwrap();
            for (gid, g) in self.config.groups.iter().enumerate() {
                if matches!(g.kind, KvGroupKind::ShortConv1DState { .. }) {
                    continue;
                }
                if let Some(Some(src_bid)) = seq.group_blocks[gid].last().copied() {
                    if self.blocks[src_bid.0 as usize].ref_count > 1 {
                        total_pages_needed += g.pages_per_block;
                    }
                }
            }
        }
        if total_pages_needed > self.evictable_pages() {
            return Err(KvCacheError::OutOfMemory {
                needed_pages: total_pages_needed,
                available_pages: self.evictable_pages(),
            });
        }

        let mut ops = Vec::new();
        for gid in 0..self.config.groups.len() {
            if matches!(
                self.config.groups[gid].kind,
                KvGroupKind::ShortConv1DState { .. }
            ) {
                continue;
            }
            let tail_opt = self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                .last()
                .copied()
                .flatten();
            let Some(src_bid) = tail_opt else {
                continue;
            };
            if self.blocks[src_bid.0 as usize].ref_count <= 1 {
                continue;
            }
            let pages_needed = self.config.groups[gid].pages_per_block;
            let Some(pages) = self.alloc_pages_with_eviction(pages_needed) else {
                let avail = self.evictable_pages();
                self.rollback_cow_ops(seq_id, ops);
                return Err(KvCacheError::OutOfMemory {
                    needed_pages: pages_needed,
                    available_pages: avail,
                });
            };
            let parent_bid = {
                let table = &self.sequences.get(&seq_id).unwrap().group_blocks[gid];
                if table.len() >= 2 {
                    table[table.len() - 2]
                } else {
                    None
                }
            };
            let seq_lora_id = self.sequences.get(&seq_id).unwrap().extra.lora_int_id;
            let dst_bid = self.alloc_logical_block(gid, pages, parent_bid, seq_lora_id);
            self.release_block(src_bid, false);
            let seq_mut = self.sequences.get_mut(&seq_id).unwrap();
            if let Some(last) = seq_mut.group_blocks[gid].last_mut() {
                *last = Some(dst_bid);
            }
            self.cow_copies += 1;
            ops.push(CowCopyOp {
                group_id: gid,
                src_block: src_bid,
                dst_block: dst_bid,
                valid_tokens,
            });
        }
        if let Some(seq_mut) = self.sequences.get_mut(&seq_id) {
            if let Some(ref mut fm) = seq_mut.fork_meta {
                fm.cow_pending = false;
            }
        }
        Ok(ops)
    }

    /// Truncate trailing blocks of `seq_id` back to `keep_tokens` (returns freed block count).
    ///
    /// If `keep_tokens` falls inside a previously sealed block (`keep_tokens % block_size != 0`),
    /// that partial block is unsealed (removing it from `prefix_index` and decrementing its
    /// parent's `cached_children`) or Copy-on-Written if shared (`ref_count > 1 || cached_children > 0`)
    /// so future appends cannot poison cached prefixes.
    pub fn truncate_sequence(
        &mut self,
        seq_id: SeqId,
        keep_tokens: usize,
    ) -> Result<usize, KvCacheError> {
        let bs = self.config.block_size;
        let (prev_len, keep_blocks, keep_full) = {
            let seq = self
                .sequences
                .get(&seq_id)
                .ok_or(KvCacheError::SequenceNotFound(seq_id))?;
            let kb = keep_tokens.div_ceil(bs);
            let kf = keep_tokens / bs;
            let excess_group = seq.group_blocks.iter().any(|t| t.len() > kb);
            let excess_conv = seq
                .pinned_conv_blocks
                .iter()
                .any(|&(tok_pos, _)| tok_pos > keep_tokens)
                || seq
                    .pending_conv_blocks
                    .iter()
                    .any(|&(tok_pos, _)| tok_pos > keep_tokens);
            if keep_tokens >= seq.tokens.len() && !excess_group && !excess_conv {
                return Ok(0);
            }
            (seq.tokens.len(), kb, kf)
        };
        let _ = prev_len;

        // Precheck CoW page feasibility for a kept partial block before mutating state.
        let mut cow_pages_needed = 0usize;
        if keep_tokens % bs != 0 {
            let seq = self.sequences.get(&seq_id).unwrap();
            let mut reclaimable_from_drop = 0usize;
            for table in &seq.group_blocks {
                for bid in table.iter().skip(keep_blocks).flatten() {
                    let b = &self.blocks[bid.0 as usize];
                    if b.alive && b.ref_count == 1 {
                        reclaimable_from_drop += b.pages.len();
                    }
                }
            }
            for &(tok_pos, cid) in &seq.pinned_conv_blocks {
                if tok_pos > keep_tokens {
                    let b = &self.blocks[cid.0 as usize];
                    if b.alive && b.ref_count == 1 {
                        reclaimable_from_drop += b.pages.len();
                    }
                }
            }
            for &(tok_pos, cid) in &seq.pending_conv_blocks {
                if tok_pos > keep_tokens {
                    let b = &self.blocks[cid.0 as usize];
                    if b.alive && b.ref_count == 1 {
                        reclaimable_from_drop += b.pages.len();
                    }
                }
            }
            for (gid, g) in self.config.groups.iter().enumerate() {
                if matches!(g.kind, KvGroupKind::ShortConv1DState { .. }) {
                    continue;
                }
                if let Some(Some(bid)) = seq.group_blocks[gid].get(keep_full).copied() {
                    let b = &self.blocks[bid.0 as usize];
                    if b.alive && (b.ref_count > 1 || b.cached_children > 0) {
                        cow_pages_needed += g.pages_per_block;
                    }
                }
            }
            if cow_pages_needed > self.evictable_pages() + reclaimable_from_drop {
                return Err(KvCacheError::OutOfMemory {
                    needed_pages: cow_pages_needed,
                    available_pages: self.evictable_pages() + reclaimable_from_drop,
                });
            }
        }

        let (to_release, conv_release, pending_conv_release) = {
            let seq = self.sequences.get_mut(&seq_id).unwrap();
            if keep_tokens < seq.tokens.len() {
                seq.tokens.truncate(keep_tokens);
                seq.sealed_hashes.truncate(keep_full);
            }

            let mut to_release = Vec::new();
            for table in &mut seq.group_blocks {
                while table.len() > keep_blocks {
                    if let Some(Some(bid)) = table.pop() {
                        to_release.push(bid);
                    }
                }
            }
            let mut conv_release = Vec::new();
            seq.pinned_conv_blocks.retain(|&(tok_pos, cid)| {
                if tok_pos > keep_tokens {
                    conv_release.push(cid);
                    false
                } else {
                    true
                }
            });
            let mut pending_conv_release = Vec::new();
            seq.pending_conv_blocks.retain(|&(tok_pos, cid)| {
                if tok_pos > keep_tokens {
                    pending_conv_release.push(cid);
                    false
                } else {
                    true
                }
            });
            (to_release, conv_release, pending_conv_release)
        };

        let count = to_release.len() + conv_release.len() + pending_conv_release.len();
        for bid in to_release {
            self.release_block(bid, false);
        }
        for cid in conv_release {
            self.release_block(cid, false);
        }
        for cid in pending_conv_release {
            self.release_block(cid, false);
        }

        // Unseal or CoW the trailing partial block if truncation landed inside a block.
        if keep_tokens % bs != 0 {
            for gid in 0..self.config.groups.len() {
                if matches!(
                    self.config.groups[gid].kind,
                    KvGroupKind::ShortConv1DState { .. }
                ) {
                    continue;
                }
                let bid_opt = self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                    .get(keep_full)
                    .copied()
                    .flatten();
                let Some(bid) = bid_opt else {
                    continue;
                };
                let idx = bid.0 as usize;
                if !self.blocks[idx].alive {
                    continue;
                }
                if self.blocks[idx].ref_count > 1 || self.blocks[idx].cached_children > 0 {
                    let pages_needed = self.config.groups[gid].pages_per_block;
                    let pages = self
                        .alloc_pages_with_eviction(pages_needed)
                        .ok_or_else(|| KvCacheError::OutOfMemory {
                            needed_pages: pages_needed,
                            available_pages: self.evictable_pages(),
                        })?;
                    let parent_bid = if keep_full > 0 {
                        self.sequences.get(&seq_id).unwrap().group_blocks[gid]
                            .get(keep_full - 1)
                            .copied()
                            .flatten()
                    } else {
                        None
                    };
                    let seq_lora_id = self.sequences.get(&seq_id).unwrap().extra.lora_int_id;
                    let dst_bid = self.alloc_logical_block(gid, pages, parent_bid, seq_lora_id);
                    self.release_block(bid, false);
                    if let Some(slot) = self
                        .sequences
                        .get_mut(&seq_id)
                        .unwrap()
                        .group_blocks[gid]
                        .get_mut(keep_full)
                    {
                        *slot = Some(dst_bid);
                    }
                    self.cow_copies += 1;
                } else if self.blocks[idx].is_sealed || self.blocks[idx].block_hash.is_some() {
                    if let Some(old_hash) = self.blocks[idx].block_hash.take() {
                        self.remove_from_prefix_index_if_owner(gid, old_hash, bid);
                    }
                    self.blocks[idx].is_sealed = false;
                    self.blocks[idx].discard_when_leaf = false;
                    if self.blocks[idx].counted_as_child {
                        self.blocks[idx].counted_as_child = false;
                        if let Some(pid) = self.blocks[idx].parent {
                            self.decrement_parent_cached_children(pid);
                        }
                    }
                }
            }
            if let Some(seq_mut) = self.sequences.get_mut(&seq_id) {
                if let Some(ref mut fm) = seq_mut.fork_meta {
                    fm.cow_pending = false;
                }
            }
        }
        Ok(count)
    }

    /// Free all block references held by `seq_id` (#72, #89).
    /// Sealed hashed blocks move to `FreeKVCacheBlockQueue` for APC reuse; unsealed partial
    /// blocks immediately return their physical pages to `UnifiedPagePool`.
    pub fn free_sequence(&mut self, seq_id: SeqId) {
        let Some(seq) = self.sequences.remove(&seq_id) else {
            return;
        };
        // Release in reverse block order (leaves first) so parent-child leaf transitions are immediate.
        for table in seq.group_blocks {
            for bid in table.into_iter().rev().flatten() {
                self.release_block(bid, false);
            }
        }
        for (_, cid) in seq.pinned_conv_blocks.into_iter().rev() {
            self.release_block(cid, false);
        }
        for (_, cid) in seq.pending_conv_blocks.into_iter().rev() {
            self.release_block(cid, false);
        }
    }

    /// Flush all unreferenced (`ref_count == 0`) cached prefix blocks (#91) and emit `AllBlocksCleared` (#96).
    /// Active blocks (`ref_count > 0`) remain untouched and safe for concurrent requests.
    pub fn reset_prefix_cache(&mut self) -> usize {
        let before_indexed = self.prefix_index.len();
        let mut evicted_leaves = 0usize;
        while !self.leaf_lru.is_empty() {
            if self.evict_one_leaf().is_some() {
                evicted_leaves += 1;
            } else {
                break;
            }
        }
        let cleared = before_indexed
            .saturating_sub(self.prefix_index.len())
            .max(evicted_leaves);
        let backend = self.config.backend_label.clone();
        self.emit_event(KVCacheEvent::AllBlocksCleared {
            cleared_entries: cleared,
            backend,
        });
        cleared
    }

    /// Invalidate all KV prefix cache entries & cached blocks for `lora_int_id` (#232).
    ///
    /// - `lora_int_id == 0` (base model) is a no-op; use `reset_prefix_cache()` to flush base blocks.
    /// - Immediately unindexes all matching blocks from `prefix_index` (emitting `BlockRemoved`) and
    ///   marks them `invalidated = true` so active pinned/forked blocks drain safely and reclaim
    ///   pages on final release without re-entering `leaf_lru`.
    /// - Immediately evicts all unpinned matching leaf/interior radix subtrees bottom-up without
    ///   drifting `unpinned_cached_pages` or `group_pinned_blocks`.
    pub fn invalidate_lora_prefix(&mut self, lora_int_id: u32) -> usize {
        if lora_int_id == 0 {
            return 0;
        }
        let mut invalidated_blocks = 0usize;
        for idx in 0..self.blocks.len() {
            if !self.blocks[idx].alive || self.blocks[idx].lora_int_id != lora_int_id {
                continue;
            }
            if !self.blocks[idx].invalidated {
                self.blocks[idx].invalidated = true;
                invalidated_blocks += 1;
            }
            let group_id = self.blocks[idx].group_id;
            if let Some(hash) = self.blocks[idx].block_hash {
                let bid = LogicalBlockId(idx as u32);
                self.remove_from_prefix_index_if_owner(group_id, hash, bid);
            }
        }

        let mut leaves_to_evict = Vec::new();
        let mut cursor = self.leaf_lru.peek_head();
        while let Some(bid) = cursor {
            let idx = bid.0 as usize;
            cursor = self.blocks[idx].next_free;
            if self.blocks[idx].alive && self.blocks[idx].lora_int_id == lora_int_id {
                leaves_to_evict.push(bid);
            }
        }
        for bid in leaves_to_evict {
            self.evict_specific_leaf(bid);
        }
        invalidated_blocks
    }

    /// Return logical/kernel block IDs (`NULL_BLOCK_ID` for slid SWA slots) for `(seq_id, group_id)`.
    pub fn block_table_for_seq(&self, seq_id: SeqId, group_id: usize) -> Option<Vec<u32>> {
        let seq = self.sequences.get(&seq_id)?;
        let table = seq.group_blocks.get(group_id)?;
        Some(
            table
                .iter()
                .map(|opt| opt.map_or(NULL_BLOCK_ID, |b| b.0))
                .collect(),
        )
    }

    /// Zero-allocation slice view of raw logical blocks for `(seq_id, group_id)`.
    #[inline]
    pub fn block_table_raw(&self, seq_id: SeqId, group_id: usize) -> Option<&[Option<LogicalBlockId>]> {
        let seq = self.sequences.get(&seq_id)?;
        seq.group_blocks.get(group_id).map(|v| v.as_slice())
    }

    /// Return physical page IDs backing `bid`.
    pub fn physical_pages_for_block(&self, bid: LogicalBlockId) -> Option<&[PhysicalPageId]> {
        self.blocks
            .get(bid.0 as usize)
            .filter(|e| e.alive)
            .map(|e| e.pages.as_slice())
    }

    pub fn block_entry(&self, bid: LogicalBlockId) -> Option<&BlockEntry> {
        self.blocks.get(bid.0 as usize).filter(|e| e.alive)
    }

    pub fn block_ref_count(&self, bid: LogicalBlockId) -> u32 {
        self.blocks
            .get(bid.0 as usize)
            .filter(|e| e.alive)
            .map_or(0, |e| e.ref_count.saturating_add(e.cow_src_pins))
    }

    pub fn block_hash_of(&self, bid: LogicalBlockId) -> Option<BlockHash> {
        self.blocks
            .get(bid.0 as usize)
            .filter(|e| e.alive)
            .and_then(|e| e.block_hash)
    }

    pub fn sequence_fork_meta(&self, seq_id: SeqId) -> Option<&ForkDivergenceMeta> {
        self.sequences.get(&seq_id).and_then(|s| s.fork_meta.as_ref())
    }

    pub fn sequence_token_len(&self, seq_id: SeqId) -> Option<usize> {
        self.sequences.get(&seq_id).map(|s| s.tokens.len())
    }

    pub fn sequence_mm_spans(&self, seq_id: SeqId) -> Option<&[MmBlockHashSpan]> {
        self.sequences.get(&seq_id).map(|s| s.mm_spans.as_slice())
    }

    pub fn leaf_lru_order(&self) -> Vec<LogicalBlockId> {
        let mut out = Vec::with_capacity(self.leaf_lru.len());
        let mut cur = self.leaf_lru.peek_head();
        while let Some(bid) = cur {
            out.push(bid);
            cur = self.blocks[bid.0 as usize].next_free;
        }
        out
    }

    pub fn stats(&self) -> KvCacheManagerStats {
        KvCacheManagerStats {
            block_size: self.config.block_size,
            total_pages: self.pool.total_pages,
            used_pages: self.pool.used_count(),
            free_pages: self.pool.free_count(),
            evictable_pages: self.evictable_pages(),
            cached_blocks: self.prefix_index.len(),
            leaf_lru_len: self.leaf_lru.len(),
            active_sequences: self.sequences.len(),
            cache_hits: self.cache_hits,
            cache_misses: self.cache_misses,
            evictions: self.evictions,
            cow_copies: self.cow_copies,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling_engine::config::InklingConfig;

    fn to_hex_slice(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write;
            let _ = write!(s, "{:02x}", b);
        }
        s
    }

    #[test]
    fn test_configurable_block_sizes_and_validation() {
        for &bs in &[16usize, 32, 64, 128] {
            let cfg = KVCacheConfig::simple(
                bs,
                16,
                4096,
                KvCacheDtype::Bf16,
                true,
                PrefixHashAlgo::Sha256,
            )
            .expect("valid block size");
            let mut mgr = KVCacheManager::new(cfg).expect("mgr");
            let prompt: Vec<u32> = (0..(bs * 2 + 5) as u32).collect();
            let out = mgr
                .allocate_slots(1, &prompt, BlockHashExtra::default(), None)
                .unwrap()
                .unwrap();
            assert_eq!(out.num_total_tokens, bs * 2 + 5);
            assert_eq!(mgr.block_table_for_seq(1, 0).unwrap().len(), 3);
            mgr.free_sequence(1);

            let prompt2: Vec<u32> = (0..(bs * 2 + 9) as u32).collect();
            let m = mgr.get_computed_blocks(&prompt2, BlockHashExtra::default());
            assert_eq!(m.matched_blocks, 2);
            assert_eq!(m.aligned_prefix_tokens, bs * 2);
        }

        for &bad in &[0usize, 8, 15, 24, 48, 256] {
            assert!(validate_block_size(bad).is_err());
            assert!(KVCacheConfig::simple(
                bad,
                8,
                4096,
                KvCacheDtype::Bf16,
                true,
                PrefixHashAlgo::Sha256,
            )
            .is_err());
        }
    }

    #[test]
    fn test_sha256_and_xxhash64_vectors_and_block_hash_isolation() {
        // FIPS 180-4 NIST test vectors
        assert_eq!(
            to_hex_slice(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            to_hex_slice(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            to_hex_slice(&sha256_bytes(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Canonical xxHash64 vectors (seed=0, seed=PRIME32_1=0x9e3779b1, and 45-byte multi-stripe)
        assert_eq!(xxhash64_bytes(b"", 0), 0xef46_db37_51d8_e999);
        assert_eq!(xxhash64_bytes(b"", 0x9e37_79b1), 0xac75_fda2_929b_17ef);
        let vec_45: Vec<u8> = (0..45u8).collect();
        assert_eq!(xxhash64_bytes(&vec_45, 0), 0x10fd_d84d_6409_abdf);
        assert_eq!(xxhash64_bytes(&vec_45, 1), 0x7fc6_6b1c_de5c_986e);

        // Parent chaining + extra isolation (cache_salt, lora_int_id, mm_content_hash)
        let tokens: Vec<u32> = (0..32).collect();
        let h_a = compute_prompt_block_hashes(
            PrefixHashAlgo::Sha256,
            &tokens,
            16,
            BlockHashExtra {
                lora_int_id: 0,
                mm_content_hash: None,
                cache_salt: Some(hash_cache_salt("tenant_alpha")),
            },
        );
        let h_b = compute_prompt_block_hashes(
            PrefixHashAlgo::Sha256,
            &tokens,
            16,
            BlockHashExtra {
                lora_int_id: 0,
                mm_content_hash: None,
                cache_salt: Some(hash_cache_salt("tenant_beta")),
            },
        );
        let h_lora = compute_prompt_block_hashes(
            PrefixHashAlgo::Sha256,
            &tokens,
            16,
            BlockHashExtra {
                lora_int_id: 7,
                mm_content_hash: None,
                cache_salt: Some(hash_cache_salt("tenant_alpha")),
            },
        );
        let h_mm = compute_prompt_block_hashes(
            PrefixHashAlgo::Sha256,
            &tokens,
            16,
            BlockHashExtra {
                lora_int_id: 0,
                mm_content_hash: Some([0x42; 32]),
                cache_salt: Some(hash_cache_salt("tenant_alpha")),
            },
        );
        assert_ne!(h_a, h_b);
        assert_ne!(h_a, h_lora);
        assert_ne!(h_a, h_mm);

        // Chaining: identical second block tokens with different first block tokens produce different hash[1]
        let mut tokens2 = tokens.clone();
        tokens2[0] = 999;
        let h_diff_parent = compute_prompt_block_hashes(
            PrefixHashAlgo::Xxhash64,
            &tokens2,
            16,
            BlockHashExtra::default(),
        );
        let h_orig_xx = compute_prompt_block_hashes(
            PrefixHashAlgo::Xxhash64,
            &tokens,
            16,
            BlockHashExtra::default(),
        );
        assert_ne!(h_orig_xx[1], h_diff_parent[1]);
    }

    #[test]
    fn test_fp8_int8_int4_quantization_and_kv_scale_manager() {
        // E4M3FN max finite = 448.0, NaN = 0x7F, subnormals, round-trip
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(448.0)), 448.0);
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(999.0)), 448.0);
        assert_eq!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(-999.0)), -448.0);
        assert!(fp8_e4m3_to_f32(f32_to_fp8_e4m3(f32::NAN)).is_nan());
        let small = 1.0 / 512.0;
        assert!((fp8_e4m3_to_f32(f32_to_fp8_e4m3(small)) - small).abs() < 1e-6);

        // E5M2 max finite = 57344.0, Inf, NaN
        assert_eq!(fp8_e5m2_to_f32(f32_to_fp8_e5m2(57344.0)), 57344.0);
        assert_eq!(fp8_e5m2_to_f32(f32_to_fp8_e5m2(1e6)), 57344.0);
        assert!(fp8_e5m2_to_f32(f32_to_fp8_e5m2(f32::INFINITY)).is_infinite());
        assert!(fp8_e5m2_to_f32(f32_to_fp8_e5m2(f32::NAN)).is_nan());

        // FP8 slice quant/dequant with scale
        let vals = vec![-12.5f32, -0.75, 0.0, 1.25, 42.0];
        let mut fp8 = vec![0u8; vals.len()];
        let mut rec = vec![0.0f32; vals.len()];
        quantize_f32_to_fp8(&vals, KvCacheDtype::Fp8E4m3, 0.25, &mut fp8);
        dequantize_fp8_to_f32(&fp8, KvCacheDtype::Fp8E4m3, 0.25, &mut rec);
        for (a, b) in vals.iter().zip(rec.iter()) {
            assert!((a - b).abs() <= a.abs() * 0.1 + 0.05);
        }

        // INT8 symmetric round-trip
        let mut q8 = vec![0i8; vals.len()];
        quantize_f32_to_int8(&vals, 0.5, &mut q8);
        dequantize_int8_to_f32(&q8, 0.5, &mut rec);
        for (a, b) in vals.iter().zip(rec.iter()) {
            assert!((a - b).abs() <= 0.25);
        }

        // INT4 packed nibble round-trip [-7, 7]
        for lo in -8i8..=7 {
            for hi in -8i8..=7 {
                let packed = pack_int4_pair(lo, hi);
                assert_eq!(unpack_int4_pair(packed), (lo, hi));
            }
        }
        let int4_vals = vec![-3.5f32, -1.0, 0.0, 2.0, 3.5];
        let mut q4 = vec![0u8; int4_vals.len().div_ceil(2)];
        let mut rec4 = vec![0.0f32; int4_vals.len()];
        quantize_f32_to_int4_packed(&int4_vals, 0.5, &mut q4);
        dequantize_int4_packed_to_f32(&q4, int4_vals.len(), 0.5, &mut rec4);
        assert_eq!(rec4, vec![-3.5, -1.0, 0.0, 2.0, 3.5]);

        // KvScaleManager static JSON + dynamic EMA
        let mut sm = KvScaleManager::new(
            2,
            4,
            KvCacheDtype::Fp8E4m3,
            KvScaleMode::Static,
            KvScaleGranularity::PerLayerHead,
        );
        sm.load_scales_json(r#"{"k_scale": [0.5, 0.25], "v_scale": [0.125, 1.5]}"#)
            .unwrap();
        assert!((sm.k_scale(0, 2) - 0.5).abs() < 1e-6);
        assert!((sm.v_scale(1, 3) - 1.5).abs() < 1e-6);
        assert!((sm.k_inv_scale(1, 0) - 4.0).abs() < 1e-6);

        let mut dyn_sm = KvScaleManager::new(
            1,
            2,
            KvCacheDtype::Fp8E4m3,
            KvScaleMode::Dynamic,
            KvScaleGranularity::PerLayerHead,
        );
        dyn_sm.calibrate_head_f32(0, 0, &[448.0], &[224.0], None);
        assert!((dyn_sm.k_scale(0, 0) - 1.0).abs() < 1e-6);
        assert!((dyn_sm.v_scale(0, 0) - 0.5).abs() < 1e-6);
        dyn_sm.calibrate_head_f32(0, 0, &[0.0], &[0.0], Some(0.5));
        assert!((dyn_sm.k_scale(0, 0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_inkling_hybrid_unified_pool_and_swa_window_detachment() {
        let mut cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        cfg.text_config.num_hidden_layers = 24;
        cfg.text_config.local_layer_ids = vec![
            0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
        ];
        cfg.text_config.sliding_window_size = 64; // Small window for unit test
        cfg.text_config.loop_config = Some(crate::inkling_engine::config::LoopConfig {
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
            is_varloop: false,
        });

        let kv_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            true,
            true,
            PrefixHashAlgo::Sha256,
            2048,
        )
        .unwrap();

        assert_eq!(kv_cfg.groups.len(), 4);
        assert_eq!(kv_cfg.groups[0].layer_ids.len(), 8); // FullAttention
        assert_eq!(kv_cfg.groups[1].layer_ids.len(), 40); // SWA
        assert_eq!(kv_cfg.groups[2].layer_ids.len(), 48); // ShortConv1D
        assert_eq!(kv_cfg.groups[3].layer_ids.len(), 3); // DSparkDraft

        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();
        // Allocate 128 tokens (> window_size=64): SWA blocks 0..4 must slide out and return pages!
        let prompt: Vec<u32> = (0..128).collect();
        mgr.allocate_slots(1, &prompt, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let swa_table = mgr.block_table_for_seq(1, 1).unwrap();
        assert_eq!(swa_table.len(), 8);
        assert_eq!(swa_table[0], NULL_BLOCK_ID);
        assert_eq!(swa_table[3], NULL_BLOCK_ID);
        assert_ne!(swa_table[4], NULL_BLOCK_ID);
        assert_ne!(swa_table[7], NULL_BLOCK_ID);

        let used_after_swa_slide = mgr.stats().used_pages;
        // 8 FullAttn * 8 + 4 SWA * 40 + 8 ShortConv * 39 + 8 DSpark * 3 < full 8 SWA blocks (which would add 160 pages)
        assert!(used_after_swa_slide < 2048);
        mgr.free_sequence(1);
    }

    #[test]
    fn test_concurrent_apc_subblock_alignment_and_shortconv_snapshots() {
        let mut cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        cfg.text_config.num_hidden_layers = 2;
        cfg.text_config.local_layer_ids = vec![];
        cfg.text_config.sconv_kernel_size = 4;

        let kv_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            4096,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();

        // Sequence 1 active with 37 tokens (2 full blocks + 5 partial). Keep it active!
        let p1: Vec<u32> = (0..37).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();

        // Sequence 2 shares 35 tokens + diverges -> LCP = 35, floor(35/16)*16 = 32 tokens, tail_offset = 32
        let mut p2: Vec<u32> = (0..35).collect();
        p2.extend(1000..1010);
        let m2 = mgr.get_computed_blocks(&p2, BlockHashExtra::default());
        assert_eq!(m2.matched_blocks, 2);
        assert_eq!(m2.aligned_prefix_tokens, 32);
        assert_eq!(m2.tail_recompute_offset, 32);
        assert!(m2.conv_restore_block.is_some());

        let out2 = mgr
            .allocate_slots(2, &p2, BlockHashExtra::default(), Some(&m2))
            .unwrap()
            .unwrap();
        assert!(out2.conv_restore_pages.is_some());

        // Concurrent active sharing: shared blocks 0 & 1 now have ref_count == 2!
        let t1 = mgr.block_table_for_seq(1, 0).unwrap();
        let t2 = mgr.block_table_for_seq(2, 0).unwrap();
        assert_eq!(t1[0], t2[0]);
        assert_eq!(t1[1], t2[1]);
        assert_eq!(mgr.block_ref_count(LogicalBlockId(t1[0])), 2);

        // Exact block-multiple prompt (32 tokens): must back off to 1 block (16 tokens) so >= 1 tail token remains!
        let p3: Vec<u32> = (0..32).collect();
        let m3 = mgr.get_computed_blocks(&p3, BlockHashExtra::default());
        assert_eq!(m3.matched_blocks, 1);
        assert_eq!(m3.aligned_prefix_tokens, 16);

        // If ShortConv1D snapshot at block 1 is missing/evicted, aligned_prefix_tokens walks back to block 0 (16)!
        mgr.free_sequence(1);
        mgr.free_sequence(2);
        let conv_gid = mgr.conv_group.unwrap();
        let hash_blk1 = m2.block_hashes[1];
        if let Some(&cid1) = mgr.prefix_index.get(&(conv_gid, hash_blk1)) {
            mgr.release_block(cid1, true); // simulate eviction of newer ShortConv1D snapshot only
        }
        let m4 = mgr.get_computed_blocks(&p2, BlockHashExtra::default());
        assert_eq!(m4.matched_blocks, 1);
        assert_eq!(m4.aligned_prefix_tokens, 16);
    }

    #[test]
    fn test_cow_fork_and_writable_tail() {
        let cfg = KVCacheConfig::simple(
            16,
            16,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(cfg).unwrap();

        // 20 tokens = 1 full block + 4 partial tail tokens
        let p1: Vec<u32> = (0..20).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();

        let fork = mgr.fork_sequence(1, 2).unwrap();
        assert_eq!(fork.shared_prefix_blocks, 1);
        assert_eq!(fork.shared_prefix_tokens, 16);
        assert_eq!(fork.partial_block_tokens, 4);
        assert!(fork.cow_pending);

        let t1_before = mgr.block_table_for_seq(1, 0).unwrap();
        let t2_before = mgr.block_table_for_seq(2, 0).unwrap();
        assert_eq!(t1_before, t2_before);
        assert_eq!(mgr.block_ref_count(LogicalBlockId(t1_before[1])), 2);

        // Child mutates tail -> CoW copy emitted for partial block only; full block 0 stays shared!
        let cow_ops = mgr.ensure_writable_tail(2).unwrap();
        assert_eq!(cow_ops.len(), 1);
        assert_eq!(cow_ops[0].valid_tokens, 4);
        assert_ne!(cow_ops[0].src_block, cow_ops[0].dst_block);

        let t1_after = mgr.block_table_for_seq(1, 0).unwrap();
        let t2_after = mgr.block_table_for_seq(2, 0).unwrap();
        assert_eq!(t1_after[0], t2_after[0]);
        assert_ne!(t1_after[1], t2_after[1]);
        assert_eq!(mgr.block_ref_count(LogicalBlockId(t1_after[0])), 2);
        assert_eq!(mgr.block_ref_count(LogicalBlockId(t1_after[1])), 1);
        assert_eq!(mgr.block_ref_count(LogicalBlockId(t2_after[1])), 1);

        // Calling ensure_writable_tail again is a no-op
        assert!(mgr.ensure_writable_tail(2).unwrap().is_empty());
    }

    #[test]
    fn test_o1_leaf_first_lru_eviction_and_branched_tree() {
        let cfg = KVCacheConfig::simple(
            16,
            6,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Xxhash64,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(cfg).unwrap();

        // Linear chain: seq 1 creates B0 -> B1 -> B2 (48 tokens)
        let p1: Vec<u32> = (0..48).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let t1 = mgr.block_table_for_seq(1, 0).unwrap();
        let (b0, b1, b2) = (
            LogicalBlockId(t1[0]),
            LogicalBlockId(t1[1]),
            LogicalBlockId(t1[2]),
        );
        let h_b2 = mgr.block_hash_of(b2).unwrap();

        // Branch from B0: seq 2 shares B0 + adds B1b -> B2b (48 tokens)
        let mut p2: Vec<u32> = (0..16).collect();
        p2.extend(100..132);
        let m2 = mgr.get_computed_blocks(&p2, BlockHashExtra::default());
        assert_eq!(m2.matched_blocks, 1);
        mgr.allocate_slots(2, &p2, BlockHashExtra::default(), Some(&m2))
            .unwrap()
            .unwrap();
        let t2 = mgr.block_table_for_seq(2, 0).unwrap();
        let (b1b, b2b) = (LogicalBlockId(t2[1]), LogicalBlockId(t2[2]));
        let h_b2b = mgr.block_hash_of(b2b).unwrap();

        // Release seq 1 then seq 2: only leaves B2 and B2b should be in leaf_lru!
        mgr.free_sequence(1);
        mgr.free_sequence(2);
        assert_eq!(mgr.evictable_pages(), 6);
        assert_eq!(mgr.leaf_lru_order(), vec![b2, b2b]);

        // Allocate 3 new blocks: uses 1 free page + evicts leaves B2 and B2b, exposing [B1, B1b] as leaves!
        let p3: Vec<u32> = (500..548).collect();
        mgr.allocate_slots(3, &p3, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        assert!(!mgr.prefix_index.contains_key(&(0, h_b2)));
        assert!(!mgr.prefix_index.contains_key(&(0, h_b2b)));
        assert_eq!(mgr.stats().evictions, 2);
        assert_eq!(mgr.leaf_lru_order(), vec![b1, b1b]);

        // Allocate 1 more block for seq 3 -> evicts B1 (oldest leaf), keeping B0 (shared root) and B1b!
        let h_b0 = mgr.block_hash_of(b0).unwrap();
        let h_b1 = mgr.block_hash_of(b1).unwrap();
        let h_b1b = mgr.block_hash_of(b1b).unwrap();
        let p3_more: Vec<u32> = (548..564).collect();
        mgr.allocate_slots(3, &p3_more, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        assert!(mgr.prefix_index.contains_key(&(0, h_b0)));
        assert!(!mgr.prefix_index.contains_key(&(0, h_b1)));
        assert!(mgr.prefix_index.contains_key(&(0, h_b1b)));
        assert_eq!(mgr.stats().evictions, 3);
        mgr.free_sequence(3);
    }

    #[test]
    fn test_vram_profiling_reset_prefix_cache_and_kv_events() {
        // #97 VRAM profiling
        let gib = 1024usize * 1024 * 1024;
        let blocks = compute_kv_blocks_from_vram(
            40 * gib,
            80 * gib,
            0.90,
            2 * gib,
            64 * 1024,
        )
        .unwrap();
        // target = 72 GiB, used = 40 GiB => rem_under_util = 32 GiB; avail = 30 GiB
        assert_eq!(blocks, (30 * gib) / (64 * 1024));
        assert!(compute_kv_blocks_from_vram(gib, 80 * gib, 0.50, 0, 64 * 1024).is_err());
        assert!(compute_kv_blocks_from_vram(40 * gib, 80 * gib, 1.5, 0, 64 * 1024).is_err());

        // #91 / #96 reset_prefix_cache + KVCacheEvent stream
        let mut cfg = KVCacheConfig::simple(
            16,
            8,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        cfg.backend_label = Some("http://127.0.0.1:8000".to_string());
        let mut mgr = KVCacheManager::new(cfg).unwrap();
        let loc = Arc::new(KvLocalityIndex::new(256));
        mgr.attach_locality_index(loc.clone());

        let p1: Vec<u32> = (0..32).collect();
        let p2: Vec<u32> = (100..132).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr.allocate_slots(2, &p2, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr.free_sequence(2); // p2 unreferenced, p1 still active

        let cleared = mgr.reset_prefix_cache();
        assert_eq!(cleared, 2);
        assert_eq!(mgr.stats().active_sequences, 1);

        let events = mgr.drain_events();
        assert!(events
            .iter()
            .any(|e| matches!(e, KVCacheEvent::BlockStored { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, KVCacheEvent::BlockRemoved { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, KVCacheEvent::AllBlocksCleared { cleared_entries: 2, .. })));
        assert!(loc.latest_event_seq() >= 4);
    }

    #[test]
    fn test_lazy_decode_commit_truncate_and_unified_vram_budget() {
        let cfg_model: InklingConfig = serde_json::from_str("{}").unwrap();
        let act_bytes = estimate_activation_overhead_bytes(&cfg_model, 128);
        assert!(act_bytes > 0);
        let budget = compute_unified_pages_from_vram(
            40 * 1024 * 1024 * 1024,
            80 * 1024 * 1024 * 1024,
            0.90,
            act_bytes,
            65536,
        )
        .unwrap();
        assert!(budget.total_pages > 1000);

        let kv_cfg = KVCacheConfig::simple(
            16,
            16,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();

        // Prefill 14 tokens, then lazily decode 4 tokens one at a time, committing token IDs
        let p: Vec<u32> = (0..14).collect();
        mgr.allocate_slots(1, &p, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        for tok in 14u32..18u32 {
            let cow = mgr.allocate_decode_slots(1, 1).unwrap().unwrap();
            assert!(cow.is_empty());
            mgr.commit_decode_tokens(1, &[tok]).unwrap();
        }
        assert_eq!(mgr.sequence_token_len(1), Some(18));
        assert_eq!(mgr.block_table_for_seq(1, 0).unwrap().len(), 2);

        // Block 0 (0..16) was sealed upon reaching 16 tokens!
        let b0 = LogicalBlockId(mgr.block_table_for_seq(1, 0).unwrap()[0]);
        assert!(mgr.block_hash_of(b0).is_some());

        // Truncate back to 10 tokens -> drops block 1
        let freed = mgr.truncate_sequence(1, 10).unwrap();
        assert_eq!(freed, 1);
        assert_eq!(mgr.block_table_for_seq(1, 0).unwrap().len(), 1);
        mgr.free_sequence(1);
    }

    #[test]
    fn test_regression_allocate_slots_oom_precheck_and_atomicity() {
        // Case A (Reviewer PROBE1): single-group total_pages=4, Seq 1 caches 3 blocks,
        // Seq 2 matches 3 unpinned blocks and needs 2 new blocks (total 5 > 4).
        let cfg = KVCacheConfig::simple(
            16,
            4,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(cfg).unwrap();
        let p1: Vec<u32> = (0..48).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr.free_sequence(1);
        assert_eq!(mgr.evictable_pages(), 4);

        let p2: Vec<u32> = (0..80).collect(); // 5 blocks needed (3 matched + 2 new)
        let m2 = mgr.get_computed_blocks(&p2, BlockHashExtra::default());
        assert_eq!(m2.matched_blocks, 3);
        let res = mgr
            .allocate_slots(2, &p2, BlockHashExtra::default(), Some(&m2))
            .unwrap();
        assert!(res.is_none(), "must return Ok(None) cleanly on OOM");
        let st = mgr.stats();
        assert_eq!(st.active_sequences, 0);
        assert_eq!(st.used_pages, 3);
        assert_eq!(st.free_pages, 1);
        assert_eq!(st.evictable_pages, 4);
        assert_eq!(st.leaf_lru_len, 1);

        // Case B (Challenger Bug 2): Hybrid FullAttn + SWA, total_pages=2, Seq 1 caches 16 tokens (2 pages).
        // Seq 2 matches 16 tokens (2 unpinned pages) and wants 32 tokens (+2 new pages > 0 remaining).
        let mut model_cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        model_cfg.text_config.num_hidden_layers = 2;
        model_cfg.text_config.local_layer_ids = vec![0];
        model_cfg.text_config.sliding_window_size = 64;
        model_cfg.text_config.sconv_kernel_size = 0;
        let hybrid_cfg = KVCacheConfig::from_inkling_config(
            &model_cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            2,
        )
        .unwrap();
        let mut hmgr = KVCacheManager::new(hybrid_cfg).unwrap();
        let hp1: Vec<u32> = (0..16).collect();
        hmgr.allocate_slots(1, &hp1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        hmgr.free_sequence(1);
        assert_eq!(hmgr.stats().evictable_pages, 2);

        let hp2: Vec<u32> = (0..32).collect();
        let hm2 = hmgr.get_computed_blocks(&hp2, BlockHashExtra::default());
        assert_eq!(hm2.matched_blocks, 1);
        let hres = hmgr
            .allocate_slots(2, &hp2, BlockHashExtra::default(), Some(&hm2))
            .unwrap();
        assert!(hres.is_none(), "hybrid OOM must return Ok(None) cleanly");
        let hst = hmgr.stats();
        assert_eq!(hst.active_sequences, 0);
        assert_eq!(hst.evictable_pages, 2);
        assert_eq!(hst.leaf_lru_len, 2);

        // Case C: Existing sequence with forked partial tail CoW + delta blocks returns Ok(None) atomically.
        let cfg3 = KVCacheConfig::simple(
            16,
            2,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        let mut mgr3 = KVCacheManager::new(cfg3).unwrap();
        let p_part: Vec<u32> = (0..20).collect(); // uses 2 pages (full + partial)
        mgr3.allocate_slots(1, &p_part, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr3.fork_sequence(1, 2).unwrap();
        assert_eq!(mgr3.stats().evictable_pages, 0);
        assert!(mgr3
            .allocate_decode_slots(2, 1)
            .unwrap()
            .is_none());
        assert!(mgr3
            .allocate_slots(2, &[99], BlockHashExtra::default(), None)
            .unwrap()
            .is_none());
        assert_eq!(mgr3.sequence_token_len(2), Some(20));
        assert_eq!(mgr3.stats().cow_copies, 0);
        mgr3.free_sequence(2);
        mgr3.free_sequence(1);
    }

    #[test]
    fn test_regression_unsealed_partial_block_cached_children_accounting() {
        // Challenger Bug 1 exact reproducer:
        // Seq 1 allocates B0 -> B1 -> B2 (48 tokens, bs=16, total_pages=4).
        // Seq 2 matches B0 and appends 5 unsealed tokens (B1_p with parent=Some(B0)),
        // then free_sequence(2) and free_sequence(1).
        let cfg = KVCacheConfig::simple(
            16,
            4,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(cfg).unwrap();
        let p1: Vec<u32> = (0..48).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let t1 = mgr.block_table_for_seq(1, 0).unwrap();
        let (b0, b1, b2) = (
            LogicalBlockId(t1[0]),
            LogicalBlockId(t1[1]),
            LogicalBlockId(t1[2]),
        );

        let mut p2: Vec<u32> = (0..16).collect();
        p2.extend(1000..1005);
        let m2 = mgr.get_computed_blocks(&p2, BlockHashExtra::default());
        assert_eq!(m2.matched_blocks, 1);
        mgr.allocate_slots(2, &p2, BlockHashExtra::default(), Some(&m2))
            .unwrap()
            .unwrap();

        mgr.free_sequence(2);
        mgr.free_sequence(1);

        // B0 must still have cached_children == 1 (B1), and ONLY B2 may be in leaf_lru!
        assert_eq!(mgr.block_entry(b0).unwrap().cached_children, 1);
        assert_eq!(mgr.leaf_lru_order(), vec![b2]);

        // Allocate 2 new blocks: uses 1 free page + evicts B2, exposing ONLY B1 in leaf_lru.
        let p3: Vec<u32> = (2000..2032).collect();
        mgr.allocate_slots(3, &p3, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        assert_eq!(mgr.leaf_lru_order(), vec![b1]);

        // Allocate 1 more block: evicts B1, keeping B0 alive in prefix_index!
        let p4: Vec<u32> = (3000..3016).collect();
        mgr.allocate_slots(4, &p4, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        assert!(mgr.block_entry(b0).is_some());
        let probe = mgr.get_computed_blocks(&p1[..33], BlockHashExtra::default());
        assert_eq!(probe.matched_blocks, 1);
        assert_eq!(probe.full_attn_block_ids, vec![b0]);
    }

    #[test]
    fn test_regression_preserve_interior_radix_nodes_on_swa_discard() {
        // Reviewer #2 (PROBE2) exact reproducer:
        // Hybrid FullAttn + SWA(window=32): Seq 1 [B0, B1], Seq 2 branches [B0, B1_alt] then freed.
        // Seq 1 slides SWA window past B0: B0 has cached_children=1 (B1_alt), so B0 must stay alive
        // (discard_when_leaf=true) until B1_alt is evicted, then immediately reclaim in O(1).
        let mut cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        cfg.text_config.num_hidden_layers = 2;
        cfg.text_config.local_layer_ids = vec![0]; // layer 0 SWA, layer 1 FullAttn
        cfg.text_config.sliding_window_size = 32;
        cfg.text_config.sconv_kernel_size = 0;

        let kv_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            64,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();
        let swa_gid = mgr.swa_group.unwrap();

        let p1: Vec<u32> = (0..32).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let b0_swa = LogicalBlockId(mgr.block_table_for_seq(1, swa_gid).unwrap()[0]);

        let mut p2: Vec<u32> = (0..16).collect();
        p2.extend(500..516);
        let m2 = mgr.get_computed_blocks(&p2, BlockHashExtra::default());
        assert_eq!(m2.matched_blocks, 1);
        mgr.allocate_slots(2, &p2, BlockHashExtra::default(), Some(&m2))
            .unwrap()
            .unwrap();
        let b1_alt_swa = LogicalBlockId(mgr.block_table_for_seq(2, swa_gid).unwrap()[1]);
        mgr.free_sequence(2);
        assert!(mgr.leaf_lru_order().contains(&b1_alt_swa));

        // Disable SWA prefix retention before sliding so enforce_swa_window force-discards B0_swa.
        mgr.config.enable_swa_prefix_caching = false;
        // Seq 1 appends 16 tokens (total 48 > window 32) -> SWA slides past B0_swa.
        let ext: Vec<u32> = (32..48).collect();
        mgr.allocate_slots(1, &ext, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();

        // B0_swa MUST still be alive with discard_when_leaf=true and cached_children=1!
        let b0_entry = mgr.block_entry(b0_swa).expect("B0_swa must stay alive while B1_alt exists");
        assert!(b0_entry.discard_when_leaf);
        assert_eq!(b0_entry.cached_children, 1);
        assert!(!b0_entry.in_leaf_lru);
        assert_eq!(
            mgr.block_entry(b1_alt_swa).unwrap().parent,
            Some(b0_swa)
        );

        // Now flush prefix cache (evicts B1_alt_swa) -> B0_swa must be reclaimed immediately in O(1)!
        let cleared = mgr.reset_prefix_cache();
        assert!(cleared >= 2);
        assert!(mgr.block_entry(b1_alt_swa).is_none());
        assert!(mgr.block_entry(b0_swa).is_none());
        // Only Seq 1's active blocks remain: 3 FullAttn + 2 SWA = 5 pages!
        assert_eq!(mgr.stats().used_pages, 5);
        mgr.free_sequence(1);
        assert_eq!(mgr.stats().evictable_pages, 64);
        mgr.reset_prefix_cache();
        assert_eq!(mgr.stats().used_pages, 0);
        assert_eq!(mgr.stats().free_pages, 64);
    }

    #[test]
    fn test_regression_get_computed_blocks_o_n_and_swa_shortconv_convergence() {
        // Case A (Challenger Bug 5): FullAttn + SWA(window=64) + ShortConv1D(stride=4), bs=16.
        // Seq 1 (160 tokens) freed; Seq 2 queries 161 tokens -> ZERO NULL_BLOCK_ID holes inside SWA window!
        let mut cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        cfg.text_config.num_hidden_layers = 2;
        cfg.text_config.local_layer_ids = vec![0];
        cfg.text_config.sliding_window_size = 64;
        cfg.text_config.sconv_kernel_size = 4;

        let mut kv_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            512,
        )
        .unwrap();
        let conv_gid = kv_cfg
            .groups
            .iter()
            .position(|g| matches!(g.kind, KvGroupKind::ShortConv1DState { .. }))
            .unwrap();
        if let KvGroupKind::ShortConv1DState {
            ref mut snapshot_stride_blocks,
            ..
        } = kv_cfg.groups[conv_gid].kind
        {
            *snapshot_stride_blocks = 4;
        }
        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();
        let swa_gid = mgr.swa_group.unwrap();

        let p1: Vec<u32> = (0..160).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr.free_sequence(1);
        // Simulate LRU eviction of oldest out-of-window SWA blocks (0..6) under pressure, leaving blk 5 missing.
        for _ in 0..6 {
            assert!(mgr.evict_one_leaf().is_some());
        }

        let p2: Vec<u32> = (0..161).collect();
        let m2 = mgr.get_computed_blocks(&p2, BlockHashExtra::default());
        let cutoff_blk = m2.aligned_prefix_tokens.saturating_sub(64) / 16;
        for (idx, b) in m2.swa_block_ids.iter().enumerate() {
            if idx >= cutoff_blk {
                assert!(
                    b.is_some(),
                    "SWA block {} inside [{}..{}) must not be NULL_BLOCK_ID",
                    idx,
                    cutoff_blk,
                    m2.matched_blocks
                );
            }
        }
        // In this setup (stride=4, 10 blocks -> last conv snapshot at blk 7 = 128 tokens, where SWA blk 5 slid out),
        // convergence must cleanly drop to 0 rather than returning an in-window SWA hole.
        assert_eq!(m2.matched_blocks, 0);

        // With stride=1 and 160 tokens, block 9 has ShortConv snapshot -> full match 10 blocks with 0 in-window holes!
        let kv_cfg_s1 = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            512,
        )
        .unwrap();
        let mut mgr_s1 = KVCacheManager::new(kv_cfg_s1).unwrap();
        mgr_s1
            .allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr_s1.free_sequence(1);
        let m_ok = mgr_s1.get_computed_blocks(&p2, BlockHashExtra::default());
        assert_eq!(m_ok.matched_blocks, 10);
        assert_eq!(m_ok.aligned_prefix_tokens, 160);
        assert!(m_ok.swa_block_ids[..6].iter().all(|b| b.is_none()));
        assert!(m_ok.swa_block_ids[6..10].iter().all(|b| b.is_some()));

        // Case B: O(prompt_blocks) scale test with DSpark block 0 evicted across 2000 blocks!
        let mut ds_cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        ds_cfg.text_config.num_hidden_layers = 2;
        ds_cfg.text_config.local_layer_ids = vec![0];
        ds_cfg.text_config.sliding_window_size = 64;
        ds_cfg.text_config.sconv_kernel_size = 0;
        let kv_ds = KVCacheConfig::from_inkling_config(
            &ds_cfg,
            16,
            KvCacheDtype::Bf16,
            true,
            true,
            PrefixHashAlgo::Xxhash64,
            12000,
        )
        .unwrap();
        let mut dsmgr = KVCacheManager::new(kv_ds).unwrap();
        let ds_gid = dsmgr.dspark_group.unwrap();
        let n_blocks = 2000usize;
        let big_prompt: Vec<u32> = (0..(n_blocks * 16 + 1) as u32).collect();
        dsmgr
            .allocate_slots(1, &big_prompt, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let ds_b0 = LogicalBlockId(dsmgr.block_table_for_seq(1, ds_gid).unwrap()[0]);
        let ds_h0 = dsmgr.block_hash_of(ds_b0).unwrap();
        dsmgr.free_sequence(1);
        // Simulate DSpark block 0 missing while all 2000 FullAttn blocks remain cached!
        dsmgr.prefix_index.remove(&(ds_gid, ds_h0));

        let t0 = std::time::Instant::now();
        let m_big = dsmgr.get_computed_blocks(&big_prompt, BlockHashExtra::default());
        let elapsed = t0.elapsed();
        assert_eq!(m_big.matched_blocks, 0);
        assert!(
            elapsed.as_millis() < 500,
            "get_computed_blocks must be O(prompt_blocks), took {:?}",
            elapsed
        );
        let _ = swa_gid;
    }

    #[test]
    fn test_regression_truncate_sequence_unseals_and_cows_partial_block() {
        // Case A1 (In-place unseal when cached_children == 0):
        // 32 tokens (B0, B1) -> truncate to 20 -> B1 unsealed in-place -> append 900..912 -> old prefix must NOT match B1!
        let cfg = KVCacheConfig::simple(
            16,
            16,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(cfg.clone()).unwrap();
        let p_32: Vec<u32> = (0..32).collect();
        mgr.allocate_slots(1, &p_32, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();

        let freed = mgr.truncate_sequence(1, 20).unwrap();
        assert_eq!(freed, 0);
        let b1 = LogicalBlockId(mgr.block_table_for_seq(1, 0).unwrap()[1]);
        assert!(mgr.block_hash_of(b1).is_none(), "truncated partial block must be unsealed");

        let append_toks: Vec<u32> = (900..912).collect();
        mgr.allocate_slots(1, &append_toks, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();

        let mut old_probe = p_32.clone();
        old_probe.push(999);
        let m_old = mgr.get_computed_blocks(&old_probe, BlockHashExtra::default());
        assert_eq!(m_old.matched_blocks, 1, "old tokens must NOT match overwritten block 1");

        let mut new_probe: Vec<u32> = (0..20).collect();
        new_probe.extend(900..912);
        new_probe.push(999);
        let m_new = mgr.get_computed_blocks(&new_probe, BlockHashExtra::default());
        assert_eq!(m_new.matched_blocks, 2);

        // Case A2 (Challenger Bug 4 with 48 tokens where B2 stays cached with B2.parent=B1):
        // Truncate to 20 CoWs B1 -> B1_new so B1_orig is never overwritten and B1_new gets the new hash!
        let mut mgr_cow = KVCacheManager::new(cfg.clone()).unwrap();
        let p_init: Vec<u32> = (0..48).collect();
        mgr_cow
            .allocate_slots(1, &p_init, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let b1_orig = LogicalBlockId(mgr_cow.block_table_for_seq(1, 0).unwrap()[1]);
        assert_eq!(mgr_cow.truncate_sequence(1, 20).unwrap(), 1);
        let b1_after_trunc = LogicalBlockId(mgr_cow.block_table_for_seq(1, 0).unwrap()[1]);
        assert_ne!(b1_after_trunc, b1_orig);
        assert!(mgr_cow.block_hash_of(b1_after_trunc).is_none());

        mgr_cow
            .allocate_slots(1, &append_toks, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let mut old_48 = p_init.clone();
        old_48.push(999);
        let m_old48 = mgr_cow.get_computed_blocks(&old_48, BlockHashExtra::default());
        let m_new32 = mgr_cow.get_computed_blocks(&new_probe, BlockHashExtra::default());
        assert_eq!(m_old48.matched_blocks, 3);
        assert_eq!(m_new32.matched_blocks, 2);
        assert_eq!(m_old48.full_attn_block_ids[1], b1_orig);
        assert_eq!(m_new32.full_attn_block_ids[1], b1_after_trunc);

        // Case B: Truncate inside a block shared with a forked sibling triggers CoW without poisoning sibling!
        let mut mgr2 = KVCacheManager::new(cfg).unwrap();
        let p32: Vec<u32> = (0..32).collect();
        mgr2.allocate_slots(1, &p32, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr2.fork_sequence(1, 2).unwrap();
        let b1_shared = mgr2.block_table_for_seq(2, 0).unwrap()[1];

        mgr2.truncate_sequence(1, 20).unwrap();
        let b1_seq1 = mgr2.block_table_for_seq(1, 0).unwrap()[1];
        let b1_seq2 = mgr2.block_table_for_seq(2, 0).unwrap()[1];
        assert_ne!(b1_seq1, b1_seq2);
        assert_eq!(b1_seq2, b1_shared);
        assert!(mgr2.block_hash_of(LogicalBlockId(b1_seq2)).is_some());
        assert!(mgr2.block_hash_of(LogicalBlockId(b1_seq1)).is_none());
    }

    #[test]
    fn test_regression_commit_decode_tokens_shortconv_snapshots_and_oom() {
        // Challenger Bug 6 exact reproducer:
        // Prefill 14 tokens, decode 14..32 via allocate_decode_slots + commit_decode_tokens.
        let mut cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        cfg.text_config.num_hidden_layers = 2;
        cfg.text_config.local_layer_ids = vec![];
        cfg.text_config.sconv_kernel_size = 4;

        let kv_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            64,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();
        let p_init: Vec<u32> = (0..14).collect();
        mgr.allocate_slots(1, &p_init, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        for tok in 14u32..32u32 {
            mgr.allocate_decode_slots(1, 1).unwrap().unwrap();
            mgr.commit_decode_tokens(1, &[tok]).unwrap();
        }
        mgr.free_sequence(1);

        let probe: Vec<u32> = (0..33).collect();
        let m = mgr.get_computed_blocks(&probe, BlockHashExtra::default());
        assert_eq!(m.matched_blocks, 2);
        assert_eq!(m.aligned_prefix_tokens, 32);
        assert!(m.conv_restore_block.is_some());

        // Tight page pool: allocate_decode_slots crossing block boundary must check ShortConv1D snapshot budget!
        let mut tiny_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            64,
        )
        .unwrap();
        let conv_pages = tiny_cfg
            .groups
            .iter()
            .find(|g| matches!(g.kind, KvGroupKind::ShortConv1DState { .. }))
            .unwrap()
            .pages_per_block;
        let attn_pages = tiny_cfg.groups[0].pages_per_block;
        // Exact budget for 1 attn block ONLY (not enough for 1 attn + 1 ShortConv1D snapshot!)
        tiny_cfg.total_pages = attn_pages + conv_pages - 1;
        let mut tiny_mgr = KVCacheManager::new(tiny_cfg).unwrap();
        let p15: Vec<u32> = (0..15).collect();
        tiny_mgr
            .allocate_slots(1, &p15, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let dec = tiny_mgr.allocate_decode_slots(1, 1).unwrap();
        assert!(
            dec.is_none(),
            "allocate_decode_slots must return Ok(None) when ShortConv1D snapshot page cannot fit"
        );
    }

    #[test]
    fn test_regression_kv_scale_manager_load_json_atomicity() {
        // Challenger Bug 8 exact reproducer:
        // Invalid entry in layer 1 must NOT leave layer 0 mutated.
        let mut sm = KvScaleManager::new(
            2,
            4,
            KvCacheDtype::Fp8E4m3,
            KvScaleMode::Static,
            KvScaleGranularity::PerLayerHead,
        );
        assert!(sm
            .load_scales_json(r#"{"k_scale": [0.5, 0.0], "v_scale": [1.0, 1.0]}"#)
            .is_err());
        assert!((sm.k_scale(0, 0) - 1.0).abs() < 1e-6);
        assert!((sm.k_inv_scale(0, 0) - 1.0).abs() < 1e-6);

        // Mismatched lengths or invalid layer key in "layers" map also leave scales unmutated
        assert!(sm
            .load_scales_json(r#"{"k_scale": [0.5], "v_scale": [1.0, 2.0]}"#)
            .is_err());
        assert!((sm.k_scale(0, 0) - 1.0).abs() < 1e-6);

        assert!(sm
            .load_scales_json(r#"{"layers": {"0": {"k_scale": 0.25, "v_scale": 0.5}, "99": {"k_scale": 1.0}}}"#)
            .is_err());
        assert!((sm.k_scale(0, 0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_regression_seal_block_no_duplicate_prefix_index_clobber() {
        // Reviewer #5b: Two concurrent sequences sealing identical uncached prefixes
        // must not overwrite the first alive entry in prefix_index or cause cross-clobber on eviction.
        let cfg = KVCacheConfig::simple(
            16,
            4,
            4096,
            KvCacheDtype::Bf16,
            true,
            PrefixHashAlgo::Sha256,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(cfg).unwrap();
        let p: Vec<u32> = (0..16).collect();
        mgr.allocate_slots(1, &p, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr.allocate_slots(2, &p, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();

        let b1 = LogicalBlockId(mgr.block_table_for_seq(1, 0).unwrap()[0]);
        let b2 = LogicalBlockId(mgr.block_table_for_seq(2, 0).unwrap()[0]);
        assert_ne!(b1, b2);
        let h0 = mgr.block_hash_of(b1).unwrap();
        assert_eq!(mgr.prefix_index.get(&(0, h0)), Some(&b1));

        // Free seq 2 and evict b2 via allocation pressure -> b1 MUST remain indexed!
        mgr.free_sequence(2);
        let other: Vec<u32> = (100..148).collect(); // needs 3 blocks (2 free + evicts b2)
        mgr.allocate_slots(3, &other, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        assert_eq!(mgr.prefix_index.get(&(0, h0)), Some(&b1));
        assert!(mgr.block_entry(b1).is_some());
        mgr.free_sequence(1);
        mgr.free_sequence(3);
    }

    #[test]
    fn test_regression_shortconv_first_group_id_allocation_and_decode_sealing() {
        // Challenger Iteration-2 Bug B (adv_9):
        // ShortConv1DState at group_id = 0 and FullAttention at group_id = 1 must not
        // confuse existing-block counting in allocate_slots / allocate_decode_slots / commit_decode_tokens.
        let conv_only_cfg = KVCacheConfig {
            block_size: 16,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            enable_swa_prefix_caching: true,
            backend_label: None,
            total_pages: 64,
            max_blocks_per_group: None,
            page_size_bytes: 4096,
            groups: vec![KvCacheGroupSpec {
                group_id: 0,
                name: "short_conv1d_state".to_string(),
                kind: KvGroupKind::ShortConv1DState {
                    kernel_size: 4,
                    hidden_size: 64,
                    num_kv_heads: 2,
                    head_dim: 32,
                    snapshot_stride_blocks: 1,
                },
                layer_ids: vec![0, 1],
                block_size: 16,
                dtype: KvCacheDtype::Bf16,
                raw_block_bytes: 4096,
                aligned_block_bytes: 4096,
                pages_per_block: 1,
            }],
        };
        assert!(
            KVCacheManager::new(conv_only_cfg).is_err(),
            "ShortConv1DState-only config must be rejected cleanly"
        );

        let cfg = KVCacheConfig {
            block_size: 16,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            enable_swa_prefix_caching: true,
            backend_label: None,
            total_pages: 64,
            max_blocks_per_group: None,
            page_size_bytes: 4096,
            groups: vec![
                KvCacheGroupSpec {
                    group_id: 0,
                    name: "short_conv1d_state".to_string(),
                    kind: KvGroupKind::ShortConv1DState {
                        kernel_size: 4,
                        hidden_size: 64,
                        num_kv_heads: 2,
                        head_dim: 32,
                        snapshot_stride_blocks: 1,
                    },
                    layer_ids: vec![0, 1],
                    block_size: 16,
                    dtype: KvCacheDtype::Bf16,
                    raw_block_bytes: 4096,
                    aligned_block_bytes: 4096,
                    pages_per_block: 1,
                },
                KvCacheGroupSpec {
                    group_id: 1,
                    name: "full_attention".to_string(),
                    kind: KvGroupKind::FullAttention,
                    layer_ids: vec![0, 1],
                    block_size: 16,
                    dtype: KvCacheDtype::Bf16,
                    raw_block_bytes: 4096,
                    aligned_block_bytes: 4096,
                    pages_per_block: 1,
                },
            ],
        };
        let mut mgr = KVCacheManager::new(cfg).unwrap();

        // 1. Prefill [0..16) then append [16..32) -> FullAttention(1) must have len == 2!
        let p0: Vec<u32> = (0..16).collect();
        mgr.allocate_slots(1, &p0, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let p1: Vec<u32> = (16..32).collect();
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let tbl = mgr.block_table_for_seq(1, 1).unwrap();
        assert_eq!(tbl.len(), 2, "expected 2 blocks in FullAttention(1), got {:?}", tbl);
        assert!(mgr.block_table_for_seq(1, 0).unwrap().is_empty());

        // 2. Decode [32..48) token-by-token via allocate_decode_slots + commit_decode_tokens -> len == 3, block 2 sealed!
        for tok in 32u32..48u32 {
            let cow = mgr.allocate_decode_slots(1, 1).unwrap().unwrap();
            assert!(cow.is_empty());
            mgr.commit_decode_tokens(1, &[tok]).unwrap();
        }
        let tbl_after_decode = mgr.block_table_for_seq(1, 1).unwrap();
        assert_eq!(
            tbl_after_decode.len(),
            3,
            "expected 3 blocks after decode, got {:?}",
            tbl_after_decode
        );
        let b2 = LogicalBlockId(tbl_after_decode[2]);
        assert!(mgr.block_hash_of(b2).is_some(), "decoded block 2 must be sealed");
        mgr.free_sequence(1);

        // 3. Prefix reuse across all 3 blocks (48 tokens + 1 tail token) with ShortConv1D snapshot restore
        let probe: Vec<u32> = (0..49).collect();
        let m = mgr.get_computed_blocks(&probe, BlockHashExtra::default());
        assert_eq!(m.matched_blocks, 3);
        assert_eq!(m.aligned_prefix_tokens, 48);
        assert!(m.conv_restore_block.is_some());
        let out2 = mgr
            .allocate_slots(2, &probe, BlockHashExtra::default(), Some(&m))
            .unwrap()
            .unwrap();
        assert_eq!(out2.aligned_prefix_tokens, 48);
        assert!(out2.conv_restore_pages.is_some());
        assert_eq!(mgr.block_table_for_seq(2, 1).unwrap().len(), 4);
        mgr.free_sequence(2);
    }

    #[test]
    fn test_regression_dspark_only_and_shortconv_dspark_prefix_matching() {
        // Challenger Iteration-3 Bug (adv_10 & adv_11):
        // KVCacheManager::get_computed_blocks must fall back to dspark_group when no
        // FullAttention/SWA group is present (both [DSparkDraft(0)] and [ShortConv1DState(0), DSparkDraft(1)]).

        // Case A: [DSparkDraft(0)] only
        let dspark_only_cfg = KVCacheConfig {
            block_size: 16,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            enable_swa_prefix_caching: true,
            backend_label: None,
            total_pages: 64,
            max_blocks_per_group: None,
            page_size_bytes: 4096,
            groups: vec![KvCacheGroupSpec {
                group_id: 0,
                name: "dspark_draft".to_string(),
                kind: KvGroupKind::DSparkDraft {
                    num_layers: 1,
                    local_layer_ids: Vec::new(),
                    sliding_window_size: 0,
                    num_kv_heads: 2,
                    head_dim: 32,
                },
                layer_ids: vec![0],
                block_size: 16,
                dtype: KvCacheDtype::Bf16,
                raw_block_bytes: 4096,
                aligned_block_bytes: 4096,
                pages_per_block: 1,
            }],
        };
        let mut mgr_ds = KVCacheManager::new(dspark_only_cfg).unwrap();
        let p33: Vec<u32> = (0..33).collect();
        let out1 = mgr_ds
            .allocate_slots(1, &p33, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        assert_eq!(out1.num_total_tokens, 33);
        assert_eq!(mgr_ds.block_table_for_seq(1, 0).unwrap().len(), 3);
        mgr_ds.free_sequence(1);
        assert_eq!(mgr_ds.stats().cached_blocks, 2);

        // Cache miss on disjoint prompt updates cache_misses cleanly.
        let disjoint: Vec<u32> = (1000..1033).collect();
        let miss = mgr_ds.get_computed_blocks(&disjoint, BlockHashExtra::default());
        assert_eq!(miss.matched_blocks, 0);
        assert!(miss.dspark_block_ids.is_empty());
        assert_eq!(mgr_ds.stats().cache_misses, 1);

        // Cache hit on 33-token prompt matches 2 full DSpark blocks.
        let hit = mgr_ds.get_computed_blocks(&p33, BlockHashExtra::default());
        assert_eq!(hit.matched_blocks, 2);
        assert_eq!(hit.aligned_prefix_tokens, 32);
        assert_eq!(hit.tail_recompute_offset, 32);
        assert_eq!(hit.dspark_block_ids.len(), 2);
        assert!(hit.full_attn_block_ids.is_empty());
        assert!(hit.swa_block_ids.is_empty());
        assert!(hit.conv_restore_block.is_none());
        assert_eq!(mgr_ds.stats().cache_hits, 2);

        // Prefix-reusing allocate_slots must retain each matched block exactly once and allocate only tail block.
        let out2 = mgr_ds
            .allocate_slots(2, &p33, BlockHashExtra::default(), Some(&hit))
            .unwrap()
            .unwrap();
        assert_eq!(out2.aligned_prefix_tokens, 32);
        assert_eq!(mgr_ds.block_table_for_seq(2, 0).unwrap().len(), 3);
        for &bid in &hit.dspark_block_ids {
            assert_eq!(mgr_ds.block_ref_count(bid), 1);
        }
        assert_eq!(mgr_ds.stats().used_pages, 3);
        mgr_ds.free_sequence(2);
        assert_eq!(mgr_ds.stats().evictable_pages, 64);
        mgr_ds.reset_prefix_cache();
        assert_eq!(mgr_ds.stats().used_pages, 0);
        assert_eq!(mgr_ds.stats().free_pages, 64);

        // Case B: [ShortConv1DState(0), DSparkDraft(1)]
        let conv_ds_cfg = KVCacheConfig {
            block_size: 16,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            enable_swa_prefix_caching: true,
            backend_label: None,
            total_pages: 64,
            max_blocks_per_group: None,
            page_size_bytes: 4096,
            groups: vec![
                KvCacheGroupSpec {
                    group_id: 0,
                    name: "short_conv1d_state".to_string(),
                    kind: KvGroupKind::ShortConv1DState {
                        kernel_size: 4,
                        hidden_size: 64,
                        num_kv_heads: 2,
                        head_dim: 32,
                        snapshot_stride_blocks: 1,
                    },
                    layer_ids: vec![0],
                    block_size: 16,
                    dtype: KvCacheDtype::Bf16,
                    raw_block_bytes: 4096,
                    aligned_block_bytes: 4096,
                    pages_per_block: 1,
                },
                KvCacheGroupSpec {
                    group_id: 1,
                    name: "dspark_draft".to_string(),
                    kind: KvGroupKind::DSparkDraft {
                        num_layers: 1,
                        local_layer_ids: Vec::new(),
                        sliding_window_size: 0,
                        num_kv_heads: 2,
                        head_dim: 32,
                    },
                    layer_ids: vec![1],
                    block_size: 16,
                    dtype: KvCacheDtype::Bf16,
                    raw_block_bytes: 4096,
                    aligned_block_bytes: 4096,
                    pages_per_block: 1,
                },
            ],
        };
        let mut mgr_cds = KVCacheManager::new(conv_ds_cfg).unwrap();
        let p32: Vec<u32> = (0..32).collect();
        let out_cds1 = mgr_cds
            .allocate_slots(1, &p32, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        assert_eq!(out_cds1.num_total_tokens, 32);
        assert_eq!(out_cds1.capture_conv_boundaries.len(), 2);
        mgr_cds.free_sequence(1);

        let hit_cds = mgr_cds.get_computed_blocks(&p33, BlockHashExtra::default());
        assert_eq!(hit_cds.matched_blocks, 2);
        assert_eq!(hit_cds.aligned_prefix_tokens, 32);
        assert!(hit_cds.conv_restore_block.is_some());
        assert_eq!(hit_cds.dspark_block_ids.len(), 2);
        assert_eq!(mgr_cds.stats().cache_hits, 2);

        let out_cds2 = mgr_cds
            .allocate_slots(2, &p33, BlockHashExtra::default(), Some(&hit_cds))
            .unwrap()
            .unwrap();
        assert_eq!(out_cds2.aligned_prefix_tokens, 32);
        assert!(out_cds2.conv_restore_pages.is_some());
        assert_eq!(mgr_cds.block_table_for_seq(2, 1).unwrap().len(), 3);
        for &bid in &hit_cds.dspark_block_ids {
            assert_eq!(mgr_cds.block_ref_count(bid), 1);
        }
        assert_eq!(
            mgr_cds.block_ref_count(hit_cds.conv_restore_block.unwrap()),
            1
        );

        mgr_cds.free_sequence(2);
        assert_eq!(mgr_cds.stats().evictable_pages, 64);
        mgr_cds.reset_prefix_cache();
        assert_eq!(mgr_cds.stats().used_pages, 0);
        assert_eq!(mgr_cds.stats().free_pages, 64);
    }

    #[test]
    fn test_swa_prefix_caching_survives_decode_and_branch_past_window() {
        let mut cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        cfg.text_config.num_hidden_layers = 2;
        cfg.text_config.local_layer_ids = vec![0];
        cfg.text_config.sliding_window_size = 64;
        cfg.text_config.sconv_kernel_size = 4;

        let kv_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            256,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();

        // Req 1: 96-token shared prefix (> window=64) + 32-token suffix/decode -> 128 tokens total.
        let mut p1: Vec<u32> = (0..96).collect();
        p1.extend(1000..1032);
        mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        mgr.free_sequence(1);

        // Req 2: same 96-token prefix + different suffix -> must hit all 6 prefix blocks (96 tokens)!
        let mut p2: Vec<u32> = (0..96).collect();
        p2.extend(2000..2032);
        let m2 = mgr.get_computed_blocks(&p2, BlockHashExtra::default());
        assert_eq!(m2.matched_blocks, 6);
        assert_eq!(m2.aligned_prefix_tokens, 96);
        assert!(m2.swa_block_ids[2..6].iter().all(|b| b.is_some()));
        mgr.allocate_slots(2, &p2, BlockHashExtra::default(), Some(&m2))
            .unwrap()
            .unwrap();
        mgr.free_sequence(2);
    }

    #[test]
    fn test_allocate_slots_deferred_swa_retains_chunk_context_until_post_step() {
        let mut cfg: InklingConfig = serde_json::from_str("{}").unwrap();
        cfg.text_config.num_hidden_layers = 2;
        cfg.text_config.local_layer_ids = vec![0];
        cfg.text_config.sliding_window_size = 32;
        cfg.text_config.sconv_kernel_size = 0;

        let kv_cfg = KVCacheConfig::from_inkling_config(
            &cfg,
            16,
            KvCacheDtype::Bf16,
            false,
            true,
            PrefixHashAlgo::Sha256,
            128,
        )
        .unwrap();
        let mut mgr = KVCacheManager::new(kv_cfg).unwrap();
        let swa_gid = mgr.swa_group.unwrap();

        // Chunk 0: 48 tokens (> window=32). Earliest query pos=0 needs block 0 intact during forward.
        let p0: Vec<u32> = (0..48).collect();
        mgr.allocate_slots_deferred_swa(1, &p0, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let bt0 = mgr.block_table_for_seq(1, swa_gid).unwrap();
        assert_eq!(bt0.len(), 3);
        assert!(bt0.iter().all(|&b| b != NULL_BLOCK_ID), "chunk 0 must retain all SWA blocks: {:?}", bt0);

        // Post-step slide evicts block 0 (pos 0..15 < 48 - 32 = 16) while keeping blocks 1..2.
        mgr.enforce_swa_window_post_step(1);
        let bt0_post = mgr.block_table_for_seq(1, swa_gid).unwrap();
        assert_eq!(bt0_post[0], NULL_BLOCK_ID);
        assert!(bt0_post[1] != NULL_BLOCK_ID && bt0_post[2] != NULL_BLOCK_ID);

        // Chunk 1: append 32 tokens (48..80). Query pos=48 needs [17..48], so block 1 MUST stay alive!
        let p1: Vec<u32> = (48..80).collect();
        mgr.allocate_slots_deferred_swa(1, &p1, BlockHashExtra::default(), None)
            .unwrap()
            .unwrap();
        let bt1 = mgr.block_table_for_seq(1, swa_gid).unwrap();
        assert_eq!(bt1.len(), 5);
        assert_eq!(bt1[0], NULL_BLOCK_ID);
        assert!(bt1[1..5].iter().all(|&b| b != NULL_BLOCK_ID), "chunk 1 must retain blocks 1..4 for pos=48: {:?}", bt1);

        mgr.enforce_swa_window_post_step(1);
        let bt1_post = mgr.block_table_for_seq(1, swa_gid).unwrap();
        assert_eq!(bt1_post[0], NULL_BLOCK_ID);
        assert_eq!(bt1_post[1], NULL_BLOCK_ID);
        assert_eq!(bt1_post[2], NULL_BLOCK_ID);
        assert!(bt1_post[3] != NULL_BLOCK_ID && bt1_post[4] != NULL_BLOCK_ID);
        mgr.free_sequence(1);
    }

    #[test]
    fn test_max_blocks_per_group_caps_full_attn_despite_spare_conv_pages() {
        let mut cfg = KVCacheConfig {
            block_size: 16,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            enable_swa_prefix_caching: true,
            backend_label: None,
            total_pages: 40,
            max_blocks_per_group: Some(4),
            page_size_bytes: 4096,
            groups: vec![
                KvCacheGroupSpec {
                    group_id: 0,
                    name: "full".to_string(),
                    kind: KvGroupKind::FullAttention,
                    layer_ids: vec![0],
                    block_size: 16,
                    dtype: KvCacheDtype::Bf16,
                    raw_block_bytes: 4096,
                    aligned_block_bytes: 4096,
                    pages_per_block: 1,
                },
                KvCacheGroupSpec {
                    group_id: 1,
                    name: "conv".to_string(),
                    kind: KvGroupKind::ShortConv1DState {
                        kernel_size: 4,
                        hidden_size: 64,
                        num_kv_heads: 2,
                        head_dim: 32,
                        snapshot_stride_blocks: 1,
                    },
                    layer_ids: vec![0],
                    block_size: 16,
                    dtype: KvCacheDtype::Bf16,
                    raw_block_bytes: 4096 * 9,
                    aligned_block_bytes: 4096 * 9,
                    pages_per_block: 9,
                },
            ],
        };
        assert_eq!(cfg.total_pages, 40);
        cfg.max_blocks_per_group = Some(4);
        let mut mgr = KVCacheManager::new(cfg).unwrap();

        let p1: Vec<u32> = (1..=17).collect();
        let p2: Vec<u32> = (101..=117).collect();
        assert!(mgr.allocate_slots(1, &p1, BlockHashExtra::default(), None).unwrap().is_some());
        assert!(mgr.allocate_slots(2, &p2, BlockHashExtra::default(), None).unwrap().is_some());
        assert!(mgr.free_pages() > 10, "unified pool still has spare Conv pages");

        let p3: Vec<u32> = (201..=210).collect();
        assert!(
            mgr.allocate_slots(3, &p3, BlockHashExtra::default(), None).unwrap().is_none(),
            "FullAttention block budget must reject 5th block even with spare unified Conv pages"
        );

        mgr.free_sequence(1);
        assert!(mgr.allocate_slots(3, &p3, BlockHashExtra::default(), None).unwrap().is_some());
        mgr.free_sequence(2);
        mgr.free_sequence(3);
    }

    #[test]
    fn test_lora_aware_apc_isolation_and_invalidate_lora_prefix() {
        let cfg = KVCacheConfig {
            block_size: 16,
            kv_cache_dtype: KvCacheDtype::Bf16,
            enable_prefix_caching: true,
            prefix_hash_algo: PrefixHashAlgo::Sha256,
            enable_swa_prefix_caching: true,
            backend_label: Some("local".to_string()),
            total_pages: 16,
            max_blocks_per_group: None,
            page_size_bytes: 4096,
            groups: vec![KvCacheGroupSpec {
                group_id: 0,
                name: "full".to_string(),
                kind: KvGroupKind::FullAttention,
                layer_ids: vec![0],
                block_size: 16,
                dtype: KvCacheDtype::Bf16,
                raw_block_bytes: 4096,
                aligned_block_bytes: 4096,
                pages_per_block: 1,
            }],
        };
        let mut mgr = KVCacheManager::new(cfg).unwrap();
        let prompt: Vec<u32> = (1..=35).collect(); // 2 full blocks + 3 tail tokens

        // 1. Base model (lora_int_id=0) and LoRA 7 (lora_int_id=7) do NOT share APC blocks.
        let extra_base = BlockHashExtra { lora_int_id: 0, ..Default::default() };
        let extra_l7 = BlockHashExtra { lora_int_id: 7, ..Default::default() };
        let extra_l8 = BlockHashExtra { lora_int_id: 8, ..Default::default() };

        mgr.allocate_slots(1, &prompt, extra_base, None).unwrap().unwrap();
        mgr.free_sequence(1);

        let m_l7_cold = mgr.get_computed_blocks(&prompt, extra_l7);
        assert_eq!(m_l7_cold.matched_blocks, 0);

        mgr.allocate_slots(2, &prompt, extra_l7, None).unwrap().unwrap();
        mgr.free_sequence(2);
        let m_l7_warm = mgr.get_computed_blocks(&prompt, extra_l7);
        assert_eq!(m_l7_warm.matched_blocks, 2);

        mgr.allocate_slots(3, &prompt, extra_l8, None).unwrap().unwrap();
        mgr.free_sequence(3);
        let _ = mgr.drain_events();

        // 2. invalidate_lora_prefix(0) is a no-op; invalidate_lora_prefix(7) collapses LoRA 7 subtree only.
        assert_eq!(mgr.invalidate_lora_prefix(0), 0);
        assert_eq!(mgr.invalidate_lora_prefix(7), 2);
        let events = mgr.drain_events();
        let removed_cnt = events
            .iter()
            .filter(|e| matches!(e, KVCacheEvent::BlockRemoved { .. }))
            .count();
        assert_eq!(removed_cnt, 2);
        assert_eq!(mgr.get_computed_blocks(&prompt, extra_l7).matched_blocks, 0);
        assert_eq!(mgr.get_computed_blocks(&prompt, extra_base).matched_blocks, 2);
        assert_eq!(mgr.get_computed_blocks(&prompt, extra_l8).matched_blocks, 2);

        // 3. Active/pinned blocks for LoRA 8 are unindexed immediately, survive fork/pin, and reclaim on release.
        let m8 = mgr.get_computed_blocks(&prompt, extra_l8);
        mgr.allocate_slots(4, &prompt, extra_l8, Some(&m8)).unwrap().unwrap();
        mgr.fork_sequence(4, 5).unwrap();
        assert!(mgr.invalidate_lora_prefix(8) >= 2);
        assert_eq!(mgr.get_computed_blocks(&prompt, extra_l8).matched_blocks, 0);
        let ev_after_pin = mgr.drain_events();
        assert!(ev_after_pin
            .iter()
            .any(|e| matches!(e, KVCacheEvent::BlockRemoved { .. })));

        // Still pinned by seq 4 & 5, then freed on release without entering leaf_lru.
        let free_before_release = mgr.free_pages();
        mgr.free_sequence(4);
        mgr.free_sequence(5);
        assert!(mgr.free_pages() > free_before_release);
        assert_eq!(mgr.evictable_pages(), 16);
        assert_eq!(mgr.stats().cached_blocks, 2); // Only base's 2 blocks remain!
    }
}
