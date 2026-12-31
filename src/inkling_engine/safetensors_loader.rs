//! Zero-copy mmap Safetensors loader (#157), multi-shard Safetensors (#158),
//! pure-Rust PyTorch (`.pt`/`.bin`) + `sharded_state` weight loaders (#161),
//! async pinned-memory parallel GPU weight upload (#159),
//! and pure-Rust Hugging Face Hub model resolution and download (#238).

#[cfg(feature = "native")]
use crate::inkling_engine::ffi::{KernelLibrary, PinnedHostBuf};
use crate::inkling_engine::config::InklingConfig;
use crate::inkling_engine::quantization::{QuantCliMode, QuantizationConfig};
use futures_util::StreamExt;
use memmap2::{Mmap, MmapOptions};
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::error::Error;
#[cfg(feature = "native")]
use std::ffi::c_void;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
#[cfg(feature = "native")]
use std::sync::Arc;
use std::sync::Mutex;
use tokio::io::AsyncWriteExt;
use uuid::Uuid;
use zip::ZipArchive;

const MAX_SAFETENSORS_HEADER_BYTES: u64 = 128 * 1024 * 1024;
const MAX_PYTORCH_PICKLE_BYTES: usize = 256 * 1024 * 1024;
#[cfg(feature = "native")]
const DEFAULT_UPLOAD_CHUNK_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LoadFormat {
    #[default]
    Auto,
    Safetensors,
    Pt,
    Bin,
    ShardedState,
}

impl LoadFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Safetensors => "safetensors",
            Self::Pt => "pt",
            Self::Bin => "bin",
            Self::ShardedState => "sharded_state",
        }
    }
}

impl fmt::Display for LoadFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LoadFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm = s.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "auto" => Ok(Self::Auto),
            "safetensors" => Ok(Self::Safetensors),
            "pt" => Ok(Self::Pt),
            "bin" | "pytorch" => Ok(Self::Bin),
            "sharded_state" | "sharded" => Ok(Self::ShardedState),
            _ => Err(format!(
                "unsupported load format '{}': expected auto|safetensors|pt|bin|sharded_state",
                s.trim()
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeightDtype {
    Bool,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

impl WeightDtype {
    pub fn from_safetensors_str(s: &str) -> Result<Self, String> {
        match s {
            "BOOL" => Ok(Self::Bool),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E5M2" => Ok(Self::F8E5M2),
            "I16" => Ok(Self::I16),
            "U16" => Ok(Self::U16),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I32" => Ok(Self::I32),
            "U32" => Ok(Self::U32),
            "F32" => Ok(Self::F32),
            "I64" => Ok(Self::I64),
            "U64" => Ok(Self::U64),
            "F64" => Ok(Self::F64),
            other => Err(format!("unsupported safetensors dtype '{}'", other)),
        }
    }

    pub fn as_safetensors_str(&self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::F8E4M3 => "F8_E4M3",
            Self::F8E5M2 => "F8_E5M2",
            Self::I16 => "I16",
            Self::U16 => "U16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I32 => "I32",
            Self::U32 => "U32",
            Self::F32 => "F32",
            Self::I64 => "I64",
            Self::U64 => "U64",
            Self::F64 => "F64",
        }
    }

    pub fn elem_bytes(&self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorDesc {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

/// Zero-copy memory-mapped Safetensors shard reader (#157).
pub struct LoadedShardHeader {
    pub path: PathBuf,
    file: File,
    mmap: Mmap,
    pub data_start: u64,
    pub tensors: HashMap<String, TensorDesc>,
}

impl LoadedShardHeader {
    pub fn open(path: &Path) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let f = File::open(path)?;
        let meta = f.metadata()?;
        if !meta.is_file() {
            return Err(format!("safetensors path {} is not a regular file", path.display()).into());
        }
        let file_len = meta.len();
        if file_len < 8 {
            return Err(format!(
                "safetensors file {} too small ({} < 8 bytes)",
                path.display(),
                file_len
            )
            .into());
        }

        // Safety: we verify file_len >= 8 before mapping and verify file.metadata().len() >= end
        // prior to every slice access to prevent SIGBUS on post-open truncation.
        let mmap = unsafe { MmapOptions::new().map(&f)? };
        if (mmap.len() as u64) != file_len {
            return Err(format!(
                "safetensors mmap length mismatch in {} ({} != {})",
                path.display(),
                mmap.len(),
                file_len
            )
            .into());
        }

        let mut len_buf = [0u8; 8];
        len_buf.copy_from_slice(&mmap[0..8]);
        let hdr_len = u64::from_le_bytes(len_buf);
        if hdr_len < 2 || hdr_len > MAX_SAFETENSORS_HEADER_BYTES {
            return Err(format!(
                "invalid safetensors header length {} in {} (max {})",
                hdr_len,
                path.display(),
                MAX_SAFETENSORS_HEADER_BYTES
            )
            .into());
        }
        let data_start = 8u64
            .checked_add(hdr_len)
            .ok_or_else(|| format!("safetensors header length overflow in {}", path.display()))?;
        if data_start > file_len {
            return Err(format!(
                "safetensors header length {} exceeds file length {} in {}",
                data_start,
                file_len,
                path.display()
            )
            .into());
        }
        let data_start_usize = usize::try_from(data_start)
            .map_err(|_| format!("safetensors header offset {} exceeds usize", data_start))?;
        let raw: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_start_usize])?;
        let mut tensors = HashMap::with_capacity(raw.len());
        for (k, v) in raw {
            if k == "__metadata__" {
                continue;
            }
            let desc: TensorDesc = serde_json::from_value(v)?;
            let wdtype = WeightDtype::from_safetensors_str(&desc.dtype)
                .map_err(|e| format!("tensor {} in {}: {}", k, path.display(), e))?;
            if desc.data_offsets[1] < desc.data_offsets[0] {
                return Err(format!(
                    "invalid reversed data_offsets {:?} for tensor {} in {}",
                    desc.data_offsets,
                    k,
                    path.display()
                )
                .into());
            }
            let span_u64 = desc.data_offsets[1] - desc.data_offsets[0];
            let span_usize = usize::try_from(span_u64).map_err(|_| {
                format!(
                    "tensor {} byte size exceeds usize in {}",
                    k,
                    path.display()
                )
            })?;
            let mut numel: usize = 1;
            for &dim in &desc.shape {
                numel = numel.checked_mul(dim).ok_or_else(|| {
                    format!("tensor {} shape overflow {:?} in {}", k, desc.shape, path.display())
                })?;
            }
            let expected_bytes = numel.checked_mul(wdtype.elem_bytes()).ok_or_else(|| {
                format!("tensor {} byte size overflow in {}", k, path.display())
            })?;
            if expected_bytes != span_usize {
                return Err(format!(
                    "tensor {} byte size mismatch in {}: shape {:?} ({}) expects {} bytes, offsets span {}",
                    k,
                    path.display(),
                    desc.shape,
                    desc.dtype,
                    expected_bytes,
                    span_usize
                )
                .into());
            }
            let end = data_start
                .checked_add(desc.data_offsets[1])
                .ok_or_else(|| format!("tensor {} data_offsets overflow in {}", k, path.display()))?;
            if end > file_len {
                return Err(format!(
                    "tensor {} data_offsets {:?} exceed file length {} in {}",
                    k,
                    desc.data_offsets,
                    file_len,
                    path.display()
                )
                .into());
            }
            tensors.insert(k, desc);
        }
        Ok(Self {
            path: path.to_path_buf(),
            file: f,
            mmap,
            data_start,
            tensors,
        })
    }

    /// Return a zero-copy borrowed byte slice into the memory-mapped safetensors shard (#157).
    /// Verifies live file length against `end` before slicing to prevent `SIGBUS` on truncation.
    pub fn tensor_slice(&self, name: &str) -> Result<&[u8], Box<dyn Error + Send + Sync>> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {}", name))?;
        let start = self
            .data_start
            .checked_add(desc.data_offsets[0])
            .ok_or_else(|| format!("tensor start offset overflow for {}", name))?;
        let end = self
            .data_start
            .checked_add(desc.data_offsets[1])
            .ok_or_else(|| format!("tensor end offset overflow for {}", name))?;
        let cur_len = self.file.metadata()?.len();
        if end > cur_len {
            return Err(format!(
                "tensor {} out of bounds ({} > {} bytes in {})",
                name,
                end,
                cur_len,
                self.path.display()
            )
            .into());
        }
        let start_usize = usize::try_from(start)
            .map_err(|_| format!("tensor {} start offset exceeds usize", name))?;
        let end_usize = usize::try_from(end)
            .map_err(|_| format!("tensor {} end offset exceeds usize", name))?;
        if end_usize > self.mmap.len() {
            return Err(format!(
                "tensor {} exceeds mmap length ({} > {}) in {}",
                name,
                end_usize,
                self.mmap.len(),
                self.path.display()
            )
            .into());
        }
        Ok(&self.mmap[start_usize..end_usize])
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        Ok(self.tensor_slice(name)?.to_vec())
    }
}

// ============================================================================
// Pure-Rust PyTorch (.pt/.bin) ZIP + Python Pickle VM (#161)
// ============================================================================

#[derive(Debug, Clone)]
struct PyTorchStorageRef {
    key: String,
    dtype: Option<WeightDtype>,
}

#[derive(Debug, Clone)]
pub struct PyTorchTensorRef {
    pub storage_key: String,
    pub dtype: WeightDtype,
    pub storage_offset_elems: usize,
    pub shape: Vec<usize>,
    pub stride: Vec<usize>,
    pub nbytes: usize,
}

#[derive(Debug, Clone)]
enum PickleVal {
    None,
    Int(i64),
    String(String),
    Global(String, String),
    Tuple(Vec<PickleVal>),
    List(Vec<PickleVal>),
    Dict(Vec<(PickleVal, PickleVal)>),
    Storage(PyTorchStorageRef),
    Tensor(PyTorchTensorRef),
    Mark,
}

impl PickleVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Int(v) if *v >= 0 => usize::try_from(*v).ok(),
            _ => None,
        }
    }
}

fn pytorch_storage_name_to_dtype(name: &str) -> Option<WeightDtype> {
    match name {
        "BFloat16Storage" | "bfloat16" => Some(WeightDtype::BF16),
        "HalfStorage" | "float16" | "half" => Some(WeightDtype::F16),
        "FloatStorage" | "float32" | "float" => Some(WeightDtype::F32),
        "DoubleStorage" | "float64" | "double" => Some(WeightDtype::F64),
        "ByteStorage" | "uint8" => Some(WeightDtype::U8),
        "CharStorage" | "int8" => Some(WeightDtype::I8),
        "ShortStorage" | "int16" | "short" => Some(WeightDtype::I16),
        "IntStorage" | "int32" | "int" => Some(WeightDtype::I32),
        "LongStorage" | "int64" | "long" => Some(WeightDtype::I64),
        "BoolStorage" | "bool" => Some(WeightDtype::Bool),
        "Float8_e4m3fnStorage" | "float8_e4m3fn" => Some(WeightDtype::F8E4M3),
        "Float8_e5m2Storage" | "float8_e5m2" => Some(WeightDtype::F8E5M2),
        "UntypedStorage" => None,
        _ => None,
    }
}

struct PickleVm<'a> {
    data: &'a [u8],
    pos: usize,
    stack: Vec<PickleVal>,
    memo: HashMap<u64, PickleVal>,
}

impl<'a> PickleVm<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            stack: Vec::with_capacity(64),
            memo: HashMap::new(),
        }
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.data.len() {
            return Err(format!("unexpected EOF in pickle stream at offset {}", self.pos));
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "pickle read_exact overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "truncated pickle payload: needed {} bytes at offset {} (len {})",
                n,
                self.pos,
                self.data.len()
            ));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_line(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.pos < self.data.len() && self.data[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos >= self.data.len() {
            return Err(format!("unterminated line in pickle stream at offset {}", start));
        }
        let raw = &self.data[start..self.pos];
        self.pos += 1; // consume '\n'
        Ok(String::from_utf8_lossy(raw).trim_end_matches('\r').to_string())
    }

    fn read_u16_le(&mut self) -> Result<u16, String> {
        let b = self.read_exact(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32_le(&mut self) -> Result<u32, String> {
        let b = self.read_exact(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32_le(&mut self) -> Result<i32, String> {
        let b = self.read_exact(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_le(&mut self) -> Result<u64, String> {
        let b = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn pop(&mut self) -> Result<PickleVal, String> {
        self.stack
            .pop()
            .ok_or_else(|| format!("pickle stack underflow near offset {}", self.pos))
    }

    fn pop_mark(&mut self) -> Result<Vec<PickleVal>, String> {
        let idx = self
            .stack
            .iter()
            .rposition(|v| matches!(v, PickleVal::Mark))
            .ok_or_else(|| format!("pickle MARK not found on stack near offset {}", self.pos))?;
        let items = self.stack.split_off(idx + 1);
        self.stack.pop(); // remove Mark
        Ok(items)
    }

    fn push(&mut self, val: PickleVal) -> Result<(), String> {
        if self.stack.len() >= 1_048_576 {
            return Err("pickle stack depth limit exceeded".to_string());
        }
        self.stack.push(val);
        Ok(())
    }

    fn memo_put(&mut self, idx: u64, val: PickleVal) -> Result<(), String> {
        if self.memo.len() >= 2_000_000 {
            return Err("pickle memo capacity exceeded".to_string());
        }
        self.memo.insert(idx, val);
        Ok(())
    }

    fn decode_long_le(bytes: &[u8]) -> Result<i64, String> {
        if bytes.is_empty() {
            return Ok(0);
        }
        if bytes.len() > 8 {
            // Check sign-extension consistency
            let sign = if bytes[bytes.len() - 1] & 0x80 != 0 { 0xFF } else { 0x00 };
            if bytes[8..].iter().any(|&b| b != sign) {
                return Err("pickle integer exceeds i64 range".to_string());
            }
        }
        let sign_fill = if bytes[bytes.len() - 1] & 0x80 != 0 {
            0xFFu8
        } else {
            0x00u8
        };
        let mut buf = [sign_fill; 8];
        let copy_len = bytes.len().min(8);
        buf[..copy_len].copy_from_slice(&bytes[..copy_len]);
        Ok(i64::from_le_bytes(buf))
    }

    fn handle_persid(&self, pid: PickleVal) -> Result<PickleVal, String> {
        let PickleVal::Tuple(items) = pid else {
            return Err("unsupported non-tuple BINPERSID in PyTorch pickle".to_string());
        };
        if items.len() < 3 {
            return Err(format!("invalid PyTorch storage tuple length {}", items.len()));
        }
        let tag = items[0].as_str().unwrap_or_default();
        if tag != "storage" {
            return Err(format!("unsupported PyTorch persistent id tag '{}'", tag));
        }
        let dtype = match &items[1] {
            PickleVal::Global(_mod_name, cls_name) => pytorch_storage_name_to_dtype(cls_name),
            PickleVal::String(cls_name) => pytorch_storage_name_to_dtype(cls_name),
            _ => None,
        };
        let key = items[2]
            .as_str()
            .map(ToString::to_string)
            .or_else(|| items[2].as_usize().map(|n| n.to_string()))
            .ok_or_else(|| "PyTorch storage tuple missing string/int key".to_string())?;
        let _num_elements = items.get(4).and_then(|v| v.as_usize()).unwrap_or(0);
        Ok(PickleVal::Storage(PyTorchStorageRef {
            key,
            dtype,
        }))
    }

    fn handle_reduce(&self, func: PickleVal, args: Vec<PickleVal>) -> Result<PickleVal, String> {
        let (mod_name, fn_name) = match func {
            PickleVal::Global(m, f) => (m, f),
            _ => return Ok(PickleVal::None),
        };
        if mod_name == "collections" && fn_name == "OrderedDict" {
            if let Some(PickleVal::List(pairs)) = args.into_iter().next() {
                let mut entries = Vec::with_capacity(pairs.len());
                for p in pairs {
                    if let PickleVal::Tuple(mut kv) = p {
                        if kv.len() == 2 {
                            let v = kv.pop().unwrap();
                            let k = kv.pop().unwrap();
                            entries.push((k, v));
                        }
                    }
                }
                return Ok(PickleVal::Dict(entries));
            }
            return Ok(PickleVal::Dict(Vec::new()));
        }

        if (mod_name == "torch._utils" && matches!(fn_name.as_str(), "_rebuild_tensor_v2" | "_rebuild_tensor" | "_rebuild_tensor_v3"))
            || (mod_name == "torch._tensor" && fn_name == "_rebuild_from_type_v2")
        {
            if fn_name == "_rebuild_from_type_v2" && args.len() >= 3 {
                // (_rebuild_from_type_v2(orig_rebuild_fn, new_type, args_tuple, state))
                if let (PickleVal::Global(_, _), PickleVal::Tuple(inner_args)) = (&args[0], &args[2]) {
                    return self.rebuild_tensor_from_args(inner_args);
                }
            }
            return self.rebuild_tensor_from_args(&args);
        }

        if mod_name == "torch._utils"
            && matches!(fn_name.as_str(), "_rebuild_parameter" | "_rebuild_parameter_with_state")
        {
            if let Some(first) = args.first().cloned() {
                return Ok(first);
            }
        }

        if (mod_name == "torch.storage" && matches!(fn_name.as_str(), "_TypedStorage" | "TypedStorage"))
            || (mod_name == "torch" && fn_name == "TypedStorage")
        {
            if let Some(PickleVal::Storage(mut st)) = args.first().cloned() {
                if let Some(PickleVal::Global(_, dt_name)) = args.get(1) {
                    if let Some(dt) = pytorch_storage_name_to_dtype(dt_name) {
                        st.dtype = Some(dt);
                    }
                }
                return Ok(PickleVal::Storage(st));
            }
        }

        if mod_name == "_codecs" && fn_name == "encode" {
            if let Some(PickleVal::String(s)) = args.first() {
                return Ok(PickleVal::String(s.clone()));
            }
        }

        // Preserve tuple of args if unknown helper wraps tensor/dict
        Ok(PickleVal::Tuple(args))
    }

    fn rebuild_tensor_from_args(&self, args: &[PickleVal]) -> Result<PickleVal, String> {
        if args.len() < 4 {
            return Err(format!(
                "torch._rebuild_tensor* expected >= 4 args, got {}",
                args.len()
            ));
        }
        let storage = match &args[0] {
            PickleVal::Storage(st) => st.clone(),
            other => {
                return Err(format!(
                    "expected PyTorch Storage as arg0 in _rebuild_tensor, got {:?}",
                    std::mem::discriminant(other)
                ))
            }
        };
        let storage_offset_elems = args[1]
            .as_usize()
            .ok_or_else(|| "invalid storage_offset in _rebuild_tensor".to_string())?;
        let shape = match &args[2] {
            PickleVal::Tuple(dims) | PickleVal::List(dims) => dims
                .iter()
                .map(|d| d.as_usize().ok_or_else(|| "invalid shape dim".to_string()))
                .collect::<Result<Vec<usize>, String>>()?,
            _ => return Err("invalid shape tuple in _rebuild_tensor".to_string()),
        };
        let stride = match &args[3] {
            PickleVal::Tuple(st) | PickleVal::List(st) => st
                .iter()
                .map(|d| d.as_usize().ok_or_else(|| "invalid stride dim".to_string()))
                .collect::<Result<Vec<usize>, String>>()?,
            _ => return Err("invalid stride tuple in _rebuild_tensor".to_string()),
        };

        // Optional explicit dtype in arg[6] (_rebuild_tensor_v3)
        let explicit_dtype = args.get(6).and_then(|v| match v {
            PickleVal::Global(_, dt_name) => pytorch_storage_name_to_dtype(dt_name),
            PickleVal::String(dt_name) => pytorch_storage_name_to_dtype(dt_name),
            _ => None,
        });
        let dtype = explicit_dtype
            .or(storage.dtype)
            .unwrap_or(WeightDtype::F32);

        let mut numel: usize = 1;
        for &d in &shape {
            numel = numel
                .checked_mul(d)
                .ok_or_else(|| "PyTorch tensor numel overflow".to_string())?;
        }
        let nbytes = numel
            .checked_mul(dtype.elem_bytes())
            .ok_or_else(|| "PyTorch tensor byte size overflow".to_string())?;

        Ok(PickleVal::Tensor(PyTorchTensorRef {
            storage_key: storage.key,
            dtype,
            storage_offset_elems,
            shape,
            stride,
            nbytes,
        }))
    }

    fn apply_build(target: PickleVal, state: PickleVal) -> PickleVal {
        match (target, state) {
            (PickleVal::Dict(mut entries), PickleVal::Dict(new_entries)) => {
                entries.extend(new_entries);
                PickleVal::Dict(entries)
            }
            (PickleVal::Dict(mut entries), PickleVal::List(pairs)) => {
                for p in pairs {
                    if let PickleVal::Tuple(mut kv) = p {
                        if kv.len() == 2 {
                            let v = kv.pop().unwrap();
                            let k = kv.pop().unwrap();
                            entries.push((k, v));
                        }
                    }
                }
                PickleVal::Dict(entries)
            }
            (PickleVal::Dict(entries), _) => PickleVal::Dict(entries),
            (other, _) => other,
        }
    }

    fn run(mut self) -> Result<PickleVal, String> {
        while self.pos < self.data.len() {
            let op = self.read_u8()?;
            match op {
                0x80 => {
                    // PROTO
                    let proto = self.read_u8()?;
                    if proto > 5 {
                        return Err(format!("unsupported pickle protocol {}", proto));
                    }
                }
                0x95 => {
                    // FRAME
                    let _frame_len = self.read_u64_le()?;
                }
                0x2e => {
                    // STOP
                    return self.pop();
                }
                0x28 => self.push(PickleVal::Mark)?, // MARK
                0x30 => {
                    // POP
                    let _ = self.pop()?;
                }
                0x31 => {
                    // POP_MARK
                    let _ = self.pop_mark()?;
                }
                0x32 => {
                    // DUP
                    let top = self
                        .stack
                        .last()
                        .cloned()
                        .ok_or_else(|| "pickle DUP on empty stack".to_string())?;
                    self.push(top)?;
                }
                0x70 => {
                    // PUT (text line)
                    let line = self.read_line()?;
                    let idx: u64 = line
                        .parse()
                        .map_err(|_| format!("invalid PUT index '{}'", line))?;
                    let top = self
                        .stack
                        .last()
                        .cloned()
                        .ok_or_else(|| "pickle PUT on empty stack".to_string())?;
                    self.memo_put(idx, top)?;
                }
                0x71 => {
                    // BINPUT
                    let idx = self.read_u8()? as u64;
                    let top = self
                        .stack
                        .last()
                        .cloned()
                        .ok_or_else(|| "pickle BINPUT on empty stack".to_string())?;
                    self.memo_put(idx, top)?;
                }
                0x72 => {
                    // LONG_BINPUT
                    let idx = self.read_u32_le()? as u64;
                    let top = self
                        .stack
                        .last()
                        .cloned()
                        .ok_or_else(|| "pickle LONG_BINPUT on empty stack".to_string())?;
                    self.memo_put(idx, top)?;
                }
                0x94 => {
                    // MEMOIZE
                    let idx = self.memo.len() as u64;
                    let top = self
                        .stack
                        .last()
                        .cloned()
                        .ok_or_else(|| "pickle MEMOIZE on empty stack".to_string())?;
                    self.memo_put(idx, top)?;
                }
                0x67 => {
                    // GET
                    let line = self.read_line()?;
                    let idx: u64 = line
                        .parse()
                        .map_err(|_| format!("invalid GET index '{}'", line))?;
                    let v = self
                        .memo
                        .get(&idx)
                        .cloned()
                        .ok_or_else(|| format!("pickle GET missing memo {}", idx))?;
                    self.push(v)?;
                }
                0x68 => {
                    // BINGET
                    let idx = self.read_u8()? as u64;
                    let v = self
                        .memo
                        .get(&idx)
                        .cloned()
                        .ok_or_else(|| format!("pickle BINGET missing memo {}", idx))?;
                    self.push(v)?;
                }
                0x6a => {
                    // LONG_BINGET
                    let idx = self.read_u32_le()? as u64;
                    let v = self
                        .memo
                        .get(&idx)
                        .cloned()
                        .ok_or_else(|| format!("pickle LONG_BINGET missing memo {}", idx))?;
                    self.push(v)?;
                }
                0x4e => self.push(PickleVal::None)?, // NONE
                0x88 => self.push(PickleVal::Int(1))?, // NEWTRUE
                0x89 => self.push(PickleVal::Int(0))?, // NEWFALSE
                0x49 => {
                    // INT
                    let line = self.read_line()?;
                    if line == "01" {
                        self.push(PickleVal::Int(1))?;
                    } else if line == "00" {
                        self.push(PickleVal::Int(0))?;
                    } else {
                        let v: i64 = line
                            .parse()
                            .map_err(|_| format!("invalid pickle INT '{}'", line))?;
                        self.push(PickleVal::Int(v))?;
                    }
                }
                0x4a => {
                    // BININT
                    let v = self.read_i32_le()? as i64;
                    self.push(PickleVal::Int(v))?;
                }
                0x4b => {
                    // BININT1
                    let v = self.read_u8()? as i64;
                    self.push(PickleVal::Int(v))?;
                }
                0x4d => {
                    // BININT2
                    let v = self.read_u16_le()? as i64;
                    self.push(PickleVal::Int(v))?;
                }
                0x4c => {
                    // LONG (text)
                    let line = self.read_line()?;
                    let trimmed = line.strip_suffix('L').unwrap_or(&line);
                    let v: i64 = trimmed
                        .parse()
                        .map_err(|_| format!("invalid pickle LONG '{}'", line))?;
                    self.push(PickleVal::Int(v))?;
                }
                0x8a => {
                    // LONG1
                    let n = self.read_u8()? as usize;
                    let b = self.read_exact(n)?;
                    let v = Self::decode_long_le(b)?;
                    self.push(PickleVal::Int(v))?;
                }
                0x8b => {
                    // LONG4
                    let n = self.read_i32_le()?;
                    if n < 0 {
                        return Err(format!("negative LONG4 length {}", n));
                    }
                    let b = self.read_exact(n as usize)?;
                    let v = Self::decode_long_le(b)?;
                    self.push(PickleVal::Int(v))?;
                }
                0x46 => {
                    // FLOAT (text)
                    let line = self.read_line()?;
                    let _v: f64 = line
                        .parse()
                        .map_err(|_| format!("invalid pickle FLOAT '{}'", line))?;
                    self.push(PickleVal::None)?;
                }
                0x47 => {
                    // BINFLOAT (IEEE 754 big-endian)
                    let _b = self.read_exact(8)?;
                    self.push(PickleVal::None)?;
                }
                0x8c => {
                    // SHORT_BINUNICODE
                    let n = self.read_u8()? as usize;
                    let b = self.read_exact(n)?;
                    let s = std::str::from_utf8(b)
                        .map_err(|e| format!("invalid UTF-8 in SHORT_BINUNICODE: {}", e))?;
                    self.push(PickleVal::String(s.to_string()))?;
                }
                0x58 => {
                    // BINUNICODE
                    let n = self.read_u32_le()? as usize;
                    let b = self.read_exact(n)?;
                    let s = std::str::from_utf8(b)
                        .map_err(|e| format!("invalid UTF-8 in BINUNICODE: {}", e))?;
                    self.push(PickleVal::String(s.to_string()))?;
                }
                0x8d => {
                    // BINUNICODE8
                    let n_u64 = self.read_u64_le()?;
                    let n = usize::try_from(n_u64)
                        .map_err(|_| "BINUNICODE8 length exceeds usize".to_string())?;
                    let b = self.read_exact(n)?;
                    let s = std::str::from_utf8(b)
                        .map_err(|e| format!("invalid UTF-8 in BINUNICODE8: {}", e))?;
                    self.push(PickleVal::String(s.to_string()))?;
                }
                0x56 | 0x53 => {
                    // UNICODE / STRING
                    let line = self.read_line()?;
                    let unquoted = line
                        .strip_prefix('\'')
                        .and_then(|s| s.strip_suffix('\''))
                        .or_else(|| line.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
                        .unwrap_or(&line);
                    self.push(PickleVal::String(unquoted.to_string()))?;
                }
                0x54 => {
                    // BINSTRING
                    let n = self.read_i32_le()?;
                    if n < 0 {
                        return Err(format!("negative BINSTRING length {}", n));
                    }
                    let b = self.read_exact(n as usize)?;
                    self.push(PickleVal::String(String::from_utf8_lossy(b).into_owned()))?;
                }
                0x55 => {
                    // SHORT_BINSTRING
                    let n = self.read_u8()? as usize;
                    let b = self.read_exact(n)?;
                    self.push(PickleVal::String(String::from_utf8_lossy(b).into_owned()))?;
                }
                0x43 => {
                    // SHORT_BINBYTES
                    let n = self.read_u8()? as usize;
                    let _b = self.read_exact(n)?;
                    self.push(PickleVal::None)?;
                }
                0x42 => {
                    // BINBYTES
                    let n = self.read_u32_le()? as usize;
                    let _b = self.read_exact(n)?;
                    self.push(PickleVal::None)?;
                }
                0x8e | 0x96 => {
                    // BINBYTES8 / BYTEARRAY8
                    let n_u64 = self.read_u64_le()?;
                    let n = usize::try_from(n_u64)
                        .map_err(|_| "BINBYTES8 length exceeds usize".to_string())?;
                    let _b = self.read_exact(n)?;
                    self.push(PickleVal::None)?;
                }
                0x29 => self.push(PickleVal::Tuple(Vec::new()))?, // EMPTY_TUPLE
                0x74 => {
                    // TUPLE
                    let items = self.pop_mark()?;
                    self.push(PickleVal::Tuple(items))?;
                }
                0x85 => {
                    // TUPLE1
                    let a = self.pop()?;
                    self.push(PickleVal::Tuple(vec![a]))?;
                }
                0x86 => {
                    // TUPLE2
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(PickleVal::Tuple(vec![a, b]))?;
                }
                0x87 => {
                    // TUPLE3
                    let c = self.pop()?;
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(PickleVal::Tuple(vec![a, b, c]))?;
                }
                0x5d => self.push(PickleVal::List(Vec::new()))?, // EMPTY_LIST
                0x6c => {
                    // LIST
                    let items = self.pop_mark()?;
                    self.push(PickleVal::List(items))?;
                }
                0x61 => {
                    // APPEND
                    let val = self.pop()?;
                    let list = self
                        .stack
                        .last_mut()
                        .ok_or_else(|| "pickle APPEND on empty stack".to_string())?;
                    if let PickleVal::List(vec) = list {
                        vec.push(val);
                    } else {
                        return Err("pickle APPEND target is not a list".to_string());
                    }
                }
                0x65 => {
                    // APPENDS
                    let items = self.pop_mark()?;
                    let list = self
                        .stack
                        .last_mut()
                        .ok_or_else(|| "pickle APPENDS on empty stack".to_string())?;
                    if let PickleVal::List(vec) = list {
                        vec.extend(items);
                    } else {
                        return Err("pickle APPENDS target is not a list".to_string());
                    }
                }
                0x7d => self.push(PickleVal::Dict(Vec::new()))?, // EMPTY_DICT
                0x64 => {
                    // DICT
                    let items = self.pop_mark()?;
                    if items.len() % 2 != 0 {
                        return Err("pickle DICT odd number of stack items".to_string());
                    }
                    let mut entries = Vec::with_capacity(items.len() / 2);
                    let mut it = items.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) {
                        entries.push((k, v));
                    }
                    self.push(PickleVal::Dict(entries))?;
                }
                0x73 => {
                    // SETITEM
                    let v = self.pop()?;
                    let k = self.pop()?;
                    let dict = self
                        .stack
                        .last_mut()
                        .ok_or_else(|| "pickle SETITEM on empty stack".to_string())?;
                    if let PickleVal::Dict(entries) = dict {
                        entries.push((k, v));
                    } else {
                        return Err("pickle SETITEM target is not a dict".to_string());
                    }
                }
                0x75 => {
                    // SETITEMS
                    let items = self.pop_mark()?;
                    if items.len() % 2 != 0 {
                        return Err("pickle SETITEMS odd number of stack items".to_string());
                    }
                    let dict = self
                        .stack
                        .last_mut()
                        .ok_or_else(|| "pickle SETITEMS on empty stack".to_string())?;
                    if let PickleVal::Dict(entries) = dict {
                        let mut it = items.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            entries.push((k, v));
                        }
                    } else {
                        return Err("pickle SETITEMS target is not a dict".to_string());
                    }
                }
                0x8f => self.push(PickleVal::List(Vec::new()))?, // EMPTY_SET
                0x90 => {
                    // ADDITEMS
                    let items = self.pop_mark()?;
                    if let Some(PickleVal::List(vec)) = self.stack.last_mut() {
                        vec.extend(items);
                    }
                }
                0x91 => {
                    // FROZENSET
                    let items = self.pop_mark()?;
                    self.push(PickleVal::List(items))?;
                }
                0x63 => {
                    // GLOBAL
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    self.push(PickleVal::Global(module, name))?;
                }
                0x93 => {
                    // STACK_GLOBAL
                    let name_v = self.pop()?;
                    let mod_v = self.pop()?;
                    let mod_name = mod_v
                        .as_str()
                        .ok_or_else(|| "STACK_GLOBAL module must be string".to_string())?
                        .to_string();
                    let fn_name = name_v
                        .as_str()
                        .ok_or_else(|| "STACK_GLOBAL name must be string".to_string())?
                        .to_string();
                    self.push(PickleVal::Global(mod_name, fn_name))?;
                }
                0x50 => {
                    // PERSID (text)
                    let line = self.read_line()?;
                    let v = self.handle_persid(PickleVal::String(line))?;
                    self.push(v)?;
                }
                0x51 => {
                    // BINPERSID
                    let pid = self.pop()?;
                    let v = self.handle_persid(pid)?;
                    self.push(v)?;
                }
                0x52 => {
                    // REDUCE
                    let args_v = self.pop()?;
                    let func = self.pop()?;
                    let args = match args_v {
                        PickleVal::Tuple(v) | PickleVal::List(v) => v,
                        other => vec![other],
                    };
                    let res = self.handle_reduce(func, args)?;
                    self.push(res)?;
                }
                0x62 => {
                    // BUILD
                    let state = self.pop()?;
                    let target = self.pop()?;
                    let updated = Self::apply_build(target, state);
                    self.push(updated)?;
                }
                0x81 => {
                    // NEWOBJ
                    let args_v = self.pop()?;
                    let cls = self.pop()?;
                    let args = match args_v {
                        PickleVal::Tuple(v) | PickleVal::List(v) => v,
                        other => vec![other],
                    };
                    let res = self.handle_reduce(cls, args)?;
                    self.push(res)?;
                }
                0x92 => {
                    // NEWOBJ_EX
                    let _kwargs = self.pop()?;
                    let args_v = self.pop()?;
                    let cls = self.pop()?;
                    let args = match args_v {
                        PickleVal::Tuple(v) | PickleVal::List(v) => v,
                        other => vec![other],
                    };
                    let res = self.handle_reduce(cls, args)?;
                    self.push(res)?;
                }
                0x69 => {
                    // INST
                    let module = self.read_line()?;
                    let name = self.read_line()?;
                    let args = self.pop_mark()?;
                    let res = self.handle_reduce(PickleVal::Global(module, name), args)?;
                    self.push(res)?;
                }
                0x6f => {
                    // OBJ
                    let mut items = self.pop_mark()?;
                    if items.is_empty() {
                        return Err("pickle OBJ with empty mark".to_string());
                    }
                    let cls = items.remove(0);
                    let res = self.handle_reduce(cls, items)?;
                    self.push(res)?;
                }
                other => {
                    return Err(format!(
                        "unsupported pickle opcode 0x{:02x} at offset {}",
                        other,
                        self.pos.saturating_sub(1)
                    ));
                }
            }
        }
        Err("pickle stream ended without STOP opcode".to_string())
    }
}

fn extract_state_dict_tensors(val: &PickleVal, out: &mut HashMap<String, PyTorchTensorRef>) {
    let PickleVal::Dict(entries) = val else {
        return;
    };
    for (k, v) in entries {
        if let Some(name) = k.as_str() {
            if let PickleVal::Tensor(tref) = v {
                out.insert(name.to_string(), tref.clone());
            }
        }
    }
    if out.is_empty() {
        for (k, v) in entries {
            if matches!(k.as_str(), Some("state_dict" | "model" | "module")) {
                extract_state_dict_tensors(v, out);
                if !out.is_empty() {
                    return;
                }
            }
        }
    }
}

fn is_row_major_contiguous(shape: &[usize], stride: &[usize]) -> bool {
    if shape.len() != stride.len() {
        return false;
    }
    if shape.is_empty() {
        return true;
    }
    let mut expected = 1usize;
    for i in (0..shape.len()).rev() {
        if shape[i] > 1 && stride[i] != expected {
            return false;
        }
        expected = expected.saturating_mul(shape[i]);
    }
    true
}

fn copy_strided_to_contiguous(
    src: &[u8],
    storage_offset_elems: usize,
    shape: &[usize],
    stride: &[usize],
    elem_bytes: usize,
) -> Result<Vec<u8>, String> {
    if shape.is_empty() {
        let start = storage_offset_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| "scalar offset overflow".to_string())?;
        let end = start
            .checked_add(elem_bytes)
            .ok_or_else(|| "scalar end overflow".to_string())?;
        if end > src.len() {
            return Err("scalar tensor exceeds storage size".to_string());
        }
        return Ok(src[start..end].to_vec());
    }
    let mut numel = 1usize;
    for &d in shape {
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| "strided tensor numel overflow".to_string())?;
    }
    let out_bytes = numel
        .checked_mul(elem_bytes)
        .ok_or_else(|| "strided tensor byte size overflow".to_string())?;
    let mut out = vec![0u8; out_bytes];
    let ndim = shape.len();
    let mut coords = vec![0usize; ndim];
    for linear in 0..numel {
        let mut src_elem = storage_offset_elems;
        for d in 0..ndim {
            src_elem = src_elem
                .checked_add(coords[d].checked_mul(stride[d]).ok_or_else(|| "stride mul overflow".to_string())?)
                .ok_or_else(|| "stride offset overflow".to_string())?;
        }
        let s_off = src_elem
            .checked_mul(elem_bytes)
            .ok_or_else(|| "strided src byte offset overflow".to_string())?;
        let s_end = s_off
            .checked_add(elem_bytes)
            .ok_or_else(|| "strided src byte end overflow".to_string())?;
        if s_end > src.len() {
            return Err(format!(
                "strided tensor read out of bounds ({} > {})",
                s_end,
                src.len()
            ));
        }
        let d_off = linear * elem_bytes;
        out[d_off..d_off + elem_bytes].copy_from_slice(&src[s_off..s_end]);

        for d in (0..ndim).rev() {
            coords[d] += 1;
            if coords[d] < shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    Ok(out)
}

/// Pure-Rust reader for a single PyTorch `.pt`/`.bin` ZIP archive (#161).
pub struct PyTorchZipShard {
    pub path: PathBuf,
    archive: Mutex<ZipArchive<BufReader<File>>>,
    storage_entries: HashMap<String, (usize, u64)>,
    pub tensors: HashMap<String, PyTorchTensorRef>,
}

impl PyTorchZipShard {
    pub fn open(path: &Path) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let f = File::open(path)?;
        let mut archive = ZipArchive::new(BufReader::new(f))
            .map_err(|e| format!("failed to open PyTorch ZIP '{}': {}", path.display(), e))?;

        let mut pkl_idx: Option<usize> = None;
        let mut prefix = String::new();
        let mut storage_entries: HashMap<String, (usize, u64)> = HashMap::new();

        for i in 0..archive.len() {
            let entry = archive.by_index(i)?;
            let name = entry.name().to_string();
            let size = entry.size();
            if name == "data.pkl" || name.ends_with("/data.pkl") {
                pkl_idx = Some(i);
                prefix = name.strip_suffix("data.pkl").unwrap_or("").to_string();
            }
            if let Some((_, key)) = name.rsplit_once("/data/") {
                storage_entries.insert(key.to_string(), (i, size));
            } else if let Some(key) = name.strip_prefix("data/") {
                storage_entries.insert(key.to_string(), (i, size));
            }
        }
        let pkl_i = pkl_idx.ok_or_else(|| {
            format!("PyTorch archive '{}' missing data.pkl", path.display())
        })?;
        // Narrow storage entries to matching archive prefix if present
        if !prefix.is_empty() {
            let expected_data_prefix = format!("{}data/", prefix);
            let mut filtered = HashMap::new();
            for i in 0..archive.len() {
                let entry = archive.by_index(i)?;
                if let Some(key) = entry.name().strip_prefix(&expected_data_prefix) {
                    filtered.insert(key.to_string(), (i, entry.size()));
                }
            }
            if !filtered.is_empty() {
                storage_entries = filtered;
            }
        }

        let mut pkl_bytes = Vec::new();
        {
            let pkl_entry = archive.by_index(pkl_i)?;
            if pkl_entry.size() > MAX_PYTORCH_PICKLE_BYTES as u64 {
                return Err(format!(
                    "data.pkl in '{}' exceeds {} bytes",
                    path.display(),
                    MAX_PYTORCH_PICKLE_BYTES
                )
                .into());
            }
            pkl_entry
                .take((MAX_PYTORCH_PICKLE_BYTES + 1) as u64)
                .read_to_end(&mut pkl_bytes)?;
            if pkl_bytes.len() > MAX_PYTORCH_PICKLE_BYTES {
                return Err(format!(
                    "data.pkl in '{}' exceeded read cap",
                    path.display()
                )
                .into());
            }
        }

        let root = PickleVm::new(&pkl_bytes)
            .run()
            .map_err(|e| format!("failed to parse pickle in '{}': {}", path.display(), e))?;

        let mut tensors = HashMap::new();
        extract_state_dict_tensors(&root, &mut tensors);
        if tensors.is_empty() {
            return Err(format!(
                "PyTorch archive '{}' contained zero tensors in data.pkl",
                path.display()
            )
            .into());
        }

        for (name, tref) in &tensors {
            let &(_idx, storage_bytes) = storage_entries.get(&tref.storage_key).ok_or_else(|| {
                format!(
                    "tensor '{}' in '{}' references missing storage key '{}'",
                    name,
                    path.display(),
                    tref.storage_key
                )
            })?;
            let elem_bytes = tref.dtype.elem_bytes();
            let byte_offset = (tref.storage_offset_elems as u64)
                .checked_mul(elem_bytes as u64)
                .ok_or_else(|| format!("tensor '{}' storage offset overflow", name))?;
            if is_row_major_contiguous(&tref.shape, &tref.stride) {
                let end = byte_offset
                    .checked_add(tref.nbytes as u64)
                    .ok_or_else(|| format!("tensor '{}' byte end overflow", name))?;
                if end > storage_bytes {
                    return Err(format!(
                        "tensor '{}' in '{}' out of bounds ({} > {} storage bytes)",
                        name,
                        path.display(),
                        end,
                        storage_bytes
                    )
                    .into());
                }
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            archive: Mutex::new(archive),
            storage_entries,
            tensors,
        })
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        let tref = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found in PyTorch shard: {}", name))?;
        let &(entry_idx, storage_bytes) =
            self.storage_entries.get(&tref.storage_key).ok_or_else(|| {
                format!("missing storage key '{}' for '{}'", tref.storage_key, name)
            })?;
        let elem_bytes = tref.dtype.elem_bytes();
        let contiguous = is_row_major_contiguous(&tref.shape, &tref.stride);
        let mut raw_storage = Vec::new();
        {
            let mut guard = self
                .archive
                .lock()
                .map_err(|_| "PyTorchZipShard archive mutex poisoned".to_string())?;
            let mut entry = guard.by_index(entry_idx)?;
            if contiguous {
                let byte_offset = (tref.storage_offset_elems as u64)
                    .checked_mul(elem_bytes as u64)
                    .ok_or_else(|| format!("tensor '{}' offset overflow", name))?;
                let end = byte_offset
                    .checked_add(tref.nbytes as u64)
                    .ok_or_else(|| format!("tensor '{}' end overflow", name))?;
                if end > storage_bytes {
                    return Err(format!(
                        "tensor '{}' out of bounds ({} > {})",
                        name, end, storage_bytes
                    )
                    .into());
                }
                // Seek/skip to byte_offset (ZIP_STORED entries support fast read; general Read skips cleanly)
                if byte_offset > 0 {
                    let mut remaining = byte_offset;
                    let mut scratch = [0u8; 8192];
                    while remaining > 0 {
                        let to_read = remaining.min(scratch.len() as u64) as usize;
                        let n = entry.read(&mut scratch[..to_read])?;
                        if n == 0 {
                            return Err(format!("unexpected EOF skipping storage for '{}'", name).into());
                        }
                        remaining -= n as u64;
                    }
                }
                let mut out = vec![0u8; tref.nbytes];
                entry.read_exact(&mut out)?;
                return Ok(out);
            } else {
                raw_storage.reserve(storage_bytes as usize);
                entry.read_to_end(&mut raw_storage)?;
            }
        }
        copy_strided_to_contiguous(
            &raw_storage,
            tref.storage_offset_elems,
            &tref.shape,
            &tref.stride,
            elem_bytes,
        )
        .map_err(|e| format!("tensor '{}': {}", name, e).into())
    }
}

/// Convert little-endian IEEE 754 `f16` byte buffer into `bf16` bytes using `half` (#161).
pub fn convert_f16_bytes_to_bf16(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() % 2 != 0 {
        return Err(format!("convert_f16_bytes_to_bf16 odd byte length {}", src.len()));
    }
    let mut out = Vec::with_capacity(src.len());
    for pair in src.chunks_exact(2) {
        let v = half::f16::from_le_bytes([pair[0], pair[1]]).to_f32();
        let b = half::bf16::from_f32(v).to_le_bytes();
        out.extend_from_slice(&b);
    }
    Ok(out)
}

// ============================================================================
// UnifiedWeightReader (#157, #158, #161) & Startup Preflight
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnifiedTensorMeta {
    pub dtype: WeightDtype,
    pub shape: Vec<usize>,
    pub nbytes: usize,
}

pub enum UnifiedTensorData<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> UnifiedTensorData<'a> {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

enum ShardBackend {
    Safetensors(Vec<LoadedShardHeader>),
    PyTorch(Vec<PyTorchZipShard>),
}

/// Unified multi-shard weight reader supporting zero-copy mmap Safetensors (#157/#158)
/// and pure-Rust PyTorch `.pt`/`.bin` & `sharded_state` checkpoints (#161).
pub struct UnifiedWeightReader {
    load_format: LoadFormat,
    backend: ShardBackend,
    tensor_index: HashMap<String, (usize, UnifiedTensorMeta)>,
}

#[derive(Debug, Deserialize)]
struct ShardIndexJson {
    #[serde(default)]
    weight_map: HashMap<String, String>,
}

fn collect_sorted_files_with_ext(dir: &Path, exts: &[&str], exclude_names: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(fname) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if exclude_names.contains(&fname) {
                continue;
            }
            let ext_match = p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| exts.iter().any(|x| ext.eq_ignore_ascii_case(x)));
            if ext_match {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn parse_index_shards(
    model_dir: &Path,
    index_name: &str,
) -> Result<(Vec<PathBuf>, HashMap<String, usize>), Box<dyn Error + Send + Sync>> {
    let index_path = model_dir.join(index_name);
    let raw = std::fs::read_to_string(&index_path)?;
    let idx: ShardIndexJson = serde_json::from_str(&raw)?;
    if idx.weight_map.is_empty() {
        return Err(format!("{} has empty weight_map", index_path.display()).into());
    }
    let mut shard_paths = Vec::new();
    let mut shard_id_by_rel: HashMap<String, usize> = HashMap::new();
    let unique_rels: BTreeSet<String> = idx.weight_map.values().cloned().collect();
    for rel_str in unique_rels {
        let safe_rel = sanitize_rel_path(&rel_str)?;
        let full = model_dir.join(&safe_rel);
        if !full.is_file() {
            return Err(format!(
                "shard '{}' referenced by {} does not exist on disk",
                rel_str,
                index_path.display()
            )
            .into());
        }
        let id = shard_paths.len();
        shard_paths.push(full);
        shard_id_by_rel.insert(rel_str, id);
    }
    let mut expected_shard_for_tensor = HashMap::with_capacity(idx.weight_map.len());
    for (tensor_name, rel_str) in idx.weight_map {
        if let Some(&id) = shard_id_by_rel.get(&rel_str) {
            expected_shard_for_tensor.insert(tensor_name, id);
        }
    }
    Ok((shard_paths, expected_shard_for_tensor))
}

impl UnifiedWeightReader {
    pub fn open_dir(
        model_dir: &Path,
        load_format: LoadFormat,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        if !model_dir.is_dir() {
            return Err(format!(
                "model directory '{}' does not exist or is not a directory",
                model_dir.display()
            )
            .into());
        }

        let st_index = model_dir.join("model.safetensors.index.json");
        let st_mono = model_dir.join("model.safetensors");
        let st_glob = collect_sorted_files_with_ext(model_dir, &["safetensors"], &["mtp.safetensors"]);

        let pt_index = model_dir.join("pytorch_model.bin.index.json");
        let pt_mono = model_dir.join("pytorch_model.bin");
        let pt_glob = collect_sorted_files_with_ext(model_dir, &["pt", "bin"], &[]);
        let pt_only_glob = collect_sorted_files_with_ext(model_dir, &["pt"], &[]);
        let bin_only_glob = collect_sorted_files_with_ext(model_dir, &["bin"], &[]);

        let eff_format = match load_format {
            LoadFormat::Auto => {
                if st_index.is_file() || st_mono.is_file() || !st_glob.is_empty() {
                    LoadFormat::Safetensors
                } else if pt_index.is_file() || pt_mono.is_file() || !pt_glob.is_empty() {
                    LoadFormat::Pt
                } else {
                    return Err(format!(
                        "no supported model weights (.safetensors, .pt, .bin) found in '{}'",
                        model_dir.display()
                    )
                    .into());
                }
            }
            explicit => explicit,
        };

        match eff_format {
            LoadFormat::Safetensors => Self::open_safetensors_dir(model_dir),
            LoadFormat::Pt => {
                if load_format == LoadFormat::Pt && !pt_index.is_file() && pt_only_glob.is_empty() && !pt_mono.is_file() && pt_glob.is_empty() {
                    return Err(format!(
                        "no .pt weight files found in '{}' for --load-format=pt",
                        model_dir.display()
                    )
                    .into());
                }
                Self::open_pytorch_dir(model_dir, false)
            }
            LoadFormat::Bin => {
                if !pt_index.is_file() && !pt_mono.is_file() && bin_only_glob.is_empty() {
                    return Err(format!(
                        "no .bin weight files found in '{}' for --load-format=bin",
                        model_dir.display()
                    )
                    .into());
                }
                Self::open_pytorch_dir(model_dir, true)
            }
            LoadFormat::ShardedState => Self::open_sharded_state_dir(model_dir),
            LoadFormat::Auto => unreachable!(),
        }
    }

    fn open_safetensors_dir(model_dir: &Path) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let (shard_paths, expected_map) = if index_path.is_file() {
            let (paths, map) = parse_index_shards(model_dir, "model.safetensors.index.json")?;
            (paths, Some(map))
        } else if model_dir.join("model.safetensors").is_file() {
            (vec![model_dir.join("model.safetensors")], None)
        } else {
            let glob = collect_sorted_files_with_ext(model_dir, &["safetensors"], &["mtp.safetensors"]);
            if glob.is_empty() {
                return Err(format!(
                    "no safetensors files found in '{}' for --load-format=safetensors",
                    model_dir.display()
                )
                .into());
            }
            (glob, None)
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensor_index = HashMap::new();
        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let shard = LoadedShardHeader::open(path)?;
            for (name, desc) in &shard.tensors {
                let dtype = WeightDtype::from_safetensors_str(&desc.dtype)?;
                let nbytes = (desc.data_offsets[1] - desc.data_offsets[0]) as usize;
                tensor_index.insert(
                    name.clone(),
                    (
                        shard_idx,
                        UnifiedTensorMeta {
                            dtype,
                            shape: desc.shape.clone(),
                            nbytes,
                        },
                    ),
                );
            }
            shards.push(shard);
        }

        if let Some(exp) = expected_map {
            for (tensor_name, expected_shard_idx) in exp {
                let Some((actual_shard_idx, _)) = tensor_index.get(&tensor_name) else {
                    return Err(format!(
                        "tensor '{}' listed in model.safetensors.index.json not found in shard {}",
                        tensor_name,
                        shard_paths[expected_shard_idx].display()
                    )
                    .into());
                };
                if *actual_shard_idx != expected_shard_idx {
                    return Err(format!(
                        "tensor '{}' found in wrong shard (expected {}, got {})",
                        tensor_name,
                        shard_paths[expected_shard_idx].display(),
                        shard_paths[*actual_shard_idx].display()
                    )
                    .into());
                }
            }
        }

        Ok(Self {
            load_format: LoadFormat::Safetensors,
            backend: ShardBackend::Safetensors(shards),
            tensor_index,
        })
    }

    fn open_pytorch_dir(
        model_dir: &Path,
        bin_only: bool,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let index_path = model_dir.join("pytorch_model.bin.index.json");
        let (shard_paths, expected_map) = if index_path.is_file() {
            let (paths, map) = parse_index_shards(model_dir, "pytorch_model.bin.index.json")?;
            (paths, Some(map))
        } else if model_dir.join("pytorch_model.bin").is_file() {
            (vec![model_dir.join("pytorch_model.bin")], None)
        } else {
            let exts: &[&str] = if bin_only { &["bin"] } else { &["pt", "bin"] };
            let glob = collect_sorted_files_with_ext(model_dir, exts, &[]);
            if glob.is_empty() {
                return Err(format!(
                    "no PyTorch weight files found in '{}'",
                    model_dir.display()
                )
                .into());
            }
            (glob, None)
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensor_index = HashMap::new();
        for (shard_idx, path) in shard_paths.iter().enumerate() {
            let shard = PyTorchZipShard::open(path)?;
            for (name, tref) in &shard.tensors {
                tensor_index.insert(
                    name.clone(),
                    (
                        shard_idx,
                        UnifiedTensorMeta {
                            dtype: tref.dtype,
                            shape: tref.shape.clone(),
                            nbytes: tref.nbytes,
                        },
                    ),
                );
            }
            shards.push(shard);
        }

        if let Some(exp) = expected_map {
            for (tensor_name, expected_shard_idx) in exp {
                let Some((actual_shard_idx, _)) = tensor_index.get(&tensor_name) else {
                    return Err(format!(
                        "tensor '{}' listed in pytorch_model.bin.index.json not found in shard {}",
                        tensor_name,
                        shard_paths[expected_shard_idx].display()
                    )
                    .into());
                };
                if *actual_shard_idx != expected_shard_idx {
                    return Err(format!(
                        "tensor '{}' found in wrong shard (expected {}, got {})",
                        tensor_name,
                        shard_paths[expected_shard_idx].display(),
                        shard_paths[*actual_shard_idx].display()
                    )
                    .into());
                }
            }
        }

        Ok(Self {
            load_format: if bin_only { LoadFormat::Bin } else { LoadFormat::Pt },
            backend: ShardBackend::PyTorch(shards),
            tensor_index,
        })
    }

    fn open_sharded_state_dir(model_dir: &Path) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let mut st_paths = collect_sorted_files_with_ext(model_dir, &["safetensors"], &["mtp.safetensors"]);
        if st_paths.is_empty() {
            // Check rank_*/*.safetensors subdirectories
            if let Ok(entries) = std::fs::read_dir(model_dir) {
                let mut rank_dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|s| s.starts_with("rank_"))
                    })
                    .collect();
                rank_dirs.sort();
                for rd in rank_dirs {
                    st_paths.extend(collect_sorted_files_with_ext(
                        &rd,
                        &["safetensors"],
                        &["mtp.safetensors"],
                    ));
                }
            }
        }
        if !st_paths.is_empty() {
            let mut shards = Vec::with_capacity(st_paths.len());
            let mut tensor_index = HashMap::new();
            for (shard_idx, path) in st_paths.iter().enumerate() {
                let shard = LoadedShardHeader::open(path)?;
                for (name, desc) in &shard.tensors {
                    let dtype = WeightDtype::from_safetensors_str(&desc.dtype)?;
                    let nbytes = (desc.data_offsets[1] - desc.data_offsets[0]) as usize;
                    tensor_index.insert(
                        name.clone(),
                        (
                            shard_idx,
                            UnifiedTensorMeta {
                                dtype,
                                shape: desc.shape.clone(),
                                nbytes,
                            },
                        ),
                    );
                }
                shards.push(shard);
            }
            return Ok(Self {
                load_format: LoadFormat::ShardedState,
                backend: ShardBackend::Safetensors(shards),
                tensor_index,
            });
        }

        let pt_paths = collect_sorted_files_with_ext(model_dir, &["pt", "bin"], &[]);
        if !pt_paths.is_empty() {
            let mut reader = Self::open_pytorch_dir(model_dir, false)?;
            reader.load_format = LoadFormat::ShardedState;
            return Ok(reader);
        }

        Err(format!(
            "no sharded_state weight files found in '{}'",
            model_dir.display()
        )
        .into())
    }

    pub fn load_format(&self) -> LoadFormat {
        self.load_format
    }

    pub fn shard_count(&self) -> usize {
        match &self.backend {
            ShardBackend::Safetensors(v) => v.len(),
            ShardBackend::PyTorch(v) => v.len(),
        }
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensor_index.contains_key(name)
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&UnifiedTensorMeta> {
        self.tensor_index.get(name).map(|(_, meta)| meta)
    }

    pub fn tensor_names(&self) -> Vec<String> {
        self.tensor_index.keys().cloned().collect()
    }

    pub fn tensor_bytes<'a>(
        &'a self,
        name: &str,
    ) -> Result<UnifiedTensorData<'a>, Box<dyn Error + Send + Sync>> {
        let &(shard_idx, _) = self
            .tensor_index
            .get(name)
            .ok_or_else(|| format!("tensor not found: {}", name))?;
        match &self.backend {
            ShardBackend::Safetensors(shards) => {
                let slice = shards[shard_idx].tensor_slice(name)?;
                Ok(UnifiedTensorData::Borrowed(slice))
            }
            ShardBackend::PyTorch(shards) => {
                let owned = shards[shard_idx].read_tensor_bytes(name)?;
                Ok(UnifiedTensorData::Owned(owned))
            }
        }
    }
}

/// Startup preflight validation for `--inkling-model`, `--load-format`, and `--quantization`
/// (#129, #157, #158, #161). Safe to run on CPU without `--inkling-kernels`.
pub fn preflight_inkling_model_dir(
    model_dir: &Path,
    load_format: LoadFormat,
    quant_mode: QuantCliMode,
) -> Result<(), String> {
    if !model_dir.is_dir() {
        return Err(format!(
            "model directory '{}' does not exist or is not a directory",
            model_dir.display()
        ));
    }
    let cfg_path = model_dir.join("config.json");
    if cfg_path.is_file() {
        let cfg = InklingConfig::from_dir(model_dir)
            .map_err(|e| format!("invalid config.json in '{}': {}", model_dir.display(), e))?;
        let _qcfg = QuantizationConfig::from_model_dir(model_dir, &cfg, quant_mode)?;
    } else {
        return Err(format!(
            "missing config.json in model directory '{}'",
            model_dir.display()
        ));
    }
    let _reader = UnifiedWeightReader::open_dir(model_dir, load_format)
        .map_err(|e| format!("weight validation failed in '{}': {}", model_dir.display(), e))?;
    Ok(())
}

// ============================================================================
// Async Pinned-Memory Parallel GPU Weight Uploader (#159)
// ============================================================================

#[cfg(feature = "native")]
pub struct AsyncUploadTask<'a> {
    pub name: &'a str,
    pub dst: *mut c_void,
    pub transform: Option<fn(&[u8]) -> Result<Vec<u8>, String>>,
}

#[cfg(feature = "native")]
unsafe impl<'a> Send for AsyncUploadTask<'a> {}
#[cfg(feature = "native")]
unsafe impl<'a> Sync for AsyncUploadTask<'a> {}

#[cfg(feature = "native")]
pub struct AsyncWeightUploader {
    lib: Arc<KernelLibrary>,
    streams: Vec<*mut c_void>,
    staging: Vec<PinnedHostBuf>,
    in_flight: Vec<bool>,
    next_slot: usize,
    chunk_bytes: usize,
    use_async: bool,
}

#[cfg(feature = "native")]
unsafe impl Send for AsyncWeightUploader {}

#[cfg(feature = "native")]
impl AsyncWeightUploader {
    pub fn new(lib: Arc<KernelLibrary>) -> Self {
        Self::with_chunk_bytes(lib, DEFAULT_UPLOAD_CHUNK_BYTES)
    }

    pub fn with_chunk_bytes(lib: Arc<KernelLibrary>, chunk_bytes: usize) -> Self {
        let chunk_cap = chunk_bytes.max(64);
        let can_async = lib.cuda_host_alloc.is_some() && lib.cuda_h2d_async.is_some();
        if !can_async {
            return Self {
                lib,
                streams: Vec::new(),
                staging: Vec::new(),
                in_flight: Vec::new(),
                next_slot: 0,
                chunk_bytes: chunk_cap,
                use_async: false,
            };
        }

        let mut streams = Vec::with_capacity(2);
        for _ in 0..2 {
            let mut s: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { (lib.cuda_stream_create)(&mut s) };
            if rc != 0 || s.is_null() {
                for existing in streams {
                    unsafe {
                        let _ = (lib.cuda_stream_destroy)(existing);
                    }
                }
                return Self {
                    lib,
                    streams: Vec::new(),
                    staging: Vec::new(),
                    in_flight: Vec::new(),
                    next_slot: 0,
                    chunk_bytes: chunk_cap,
                    use_async: false,
                };
            }
            streams.push(s);
        }

        let initial_stage = chunk_cap.min(64 * 1024);
        let staging = vec![
            PinnedHostBuf::alloc(lib.clone(), initial_stage),
            PinnedHostBuf::alloc(lib.clone(), initial_stage),
        ];
        let in_flight = vec![false, false];
        Self {
            lib,
            streams,
            staging,
            in_flight,
            next_slot: 0,
            chunk_bytes: chunk_cap,
            use_async: true,
        }
    }

    pub fn is_async(&self) -> bool {
        self.use_async
    }

    /// Synchronize any in-flight async H2D streams before issuing stream-0 or cross-stream
    /// GPU kernels (such as Blackwell scale swizzling) that read uploaded device buffers.
    pub fn sync_pending(&mut self) -> Result<(), String> {
        if !self.use_async {
            return Ok(());
        }
        for (i, s) in self.streams.iter().enumerate() {
            if self.in_flight.get(i).copied().unwrap_or(false) {
                let rc = unsafe { (self.lib.cuda_stream_sync)(*s) };
                if rc != 0 {
                    return Err(format!("spark_plug_cuda_stream_sync failed with rc={}", rc));
                }
                self.in_flight[i] = false;
            }
        }
        Ok(())
    }

    pub fn upload_slice(&mut self, dst: *mut c_void, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        if !self.use_async {
            let rc = unsafe {
                (self.lib.cuda_h2d)(
                    dst,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    std::ptr::null_mut(),
                )
            };
            if rc != 0 {
                return Err(format!("spark_plug_cuda_h2d({}) failed with rc={}", data.len(), rc));
            }
            return Ok(());
        }

        let mut offset = 0usize;
        for chunk in data.chunks(self.chunk_bytes) {
            let slot = self.next_slot;
            if self.in_flight[slot] {
                let rc = unsafe { (self.lib.cuda_stream_sync)(self.streams[slot]) };
                if rc != 0 {
                    return Err(format!("spark_plug_cuda_stream_sync failed with rc={}", rc));
                }
                self.in_flight[slot] = false;
            }
            self.staging[slot].copy_from_slice(chunk);
            let dst_off = unsafe { (dst as *mut u8).add(offset) as *mut c_void };
            unsafe {
                self.lib.h2d_async(
                    dst_off,
                    self.staging[slot].as_ptr(),
                    chunk.len(),
                    self.streams[slot],
                )?;
            }
            self.in_flight[slot] = true;
            self.next_slot = (slot + 1) % self.streams.len();
            offset += chunk.len();
        }
        Ok(())
    }

    /// Parallel multi-worker weight preparation and async pinned H2D upload across
    /// `std::thread::scope` workers (`<= 4` workers). Each worker owns its own bounded
    /// ping-pong `AsyncWeightUploader` and cleans up all staging buffers before returning.
    pub fn upload_batch_parallel(
        &mut self,
        reader: &UnifiedWeightReader,
        tasks: &[AsyncUploadTask<'_>],
    ) -> Result<(), String> {
        if tasks.is_empty() {
            return Ok(());
        }
        if !self.use_async || tasks.len() == 1 {
            for t in tasks {
                let data = reader
                    .tensor_bytes(t.name)
                    .map_err(|e| format!("read {}: {}", t.name, e))?;
                if let Some(tfn) = t.transform {
                    let transformed = tfn(data.as_slice())?;
                    self.upload_slice(t.dst, &transformed)?;
                } else {
                    self.upload_slice(t.dst, data.as_slice())?;
                }
            }
            return Ok(());
        }

        let n_workers = tasks.len().min(4);
        let chunk_len = tasks.len().div_ceil(n_workers);
        let lib = self.lib.clone();
        let chunk_bytes = self.chunk_bytes;

        let worker_results: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            for chunk in tasks.chunks(chunk_len) {
                let lib_w = lib.clone();
                handles.push(scope.spawn(move || {
                    let mut uploader = AsyncWeightUploader::with_chunk_bytes(lib_w, chunk_bytes);
                    for t in chunk {
                        let data = reader
                            .tensor_bytes(t.name)
                            .map_err(|e| format!("read {}: {}", t.name, e))?;
                        if let Some(tfn) = t.transform {
                            let transformed = tfn(data.as_slice())?;
                            uploader.upload_slice(t.dst, &transformed)?;
                        } else {
                            uploader.upload_slice(t.dst, data.as_slice())?;
                        }
                    }
                    uploader.finish()
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| "async weight upload worker panicked".to_string())?
                })
                .collect()
        });
        for res in worker_results {
            res?;
        }
        Ok(())
    }

    fn cleanup_internal(&mut self) -> Result<(), String> {
        let mut first_err: Option<String> = None;
        for (i, s) in self.streams.iter().enumerate() {
            if self.in_flight.get(i).copied().unwrap_or(false) {
                let rc = unsafe { (self.lib.cuda_stream_sync)(*s) };
                if rc != 0 && first_err.is_none() {
                    first_err = Some(format!("spark_plug_cuda_stream_sync failed with rc={}", rc));
                }
                self.in_flight[i] = false;
            }
            if !s.is_null() {
                let rc = unsafe { (self.lib.cuda_stream_destroy)(*s) };
                if rc != 0 && first_err.is_none() {
                    first_err = Some(format!("spark_plug_cuda_stream_destroy failed with rc={}", rc));
                }
            }
        }
        self.streams.clear();
        self.in_flight.clear();
        self.staging.clear();
        self.use_async = false;
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Synchronize all pending upload streams, destroy them, and free all `PinnedHostBuf`s
    /// strictly before `InklingBatchExecutor::new` invokes `mem_get_info()` (#159).
    pub fn finish(mut self) -> Result<(), String> {
        self.cleanup_internal()
    }
}

#[cfg(feature = "native")]
impl Drop for AsyncWeightUploader {
    fn drop(&mut self) {
        let _ = self.cleanup_internal();
    }
}

// ============================================================================
// Pure-Rust Hugging Face Hub resolution & atomic download (#238)
// ============================================================================

#[derive(Debug, Deserialize)]
struct HfModelSibling {
    rfilename: String,
}

#[derive(Debug, Deserialize)]
struct HfModelInfo {
    sha: String,
    #[serde(default)]
    siblings: Vec<HfModelSibling>,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    #[serde(default)]
    weight_map: HashMap<String, String>,
}

const HF_METADATA_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "hf_quant_config.json",
    "processor_config.json",
    "preprocessor_config.json",
];

fn default_hf_cache_dir() -> PathBuf {
    if let Ok(hub) = std::env::var("HF_HUB_CACHE") {
        if !hub.trim().is_empty() {
            return PathBuf::from(hub);
        }
    }
    if let Ok(home) = std::env::var("HF_HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join("hub");
        }
    }
    let home_dir = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    home_dir.join(".cache").join("huggingface").join("hub")
}

fn default_hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

fn is_hf_offline() -> bool {
    std::env::var("HF_HUB_OFFLINE")
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

fn is_explicit_local_path(s: &str) -> bool {
    s.starts_with('/')
        || s.starts_with("./")
        || s.starts_with("../")
        || s == "."
        || s == ".."
        || s.contains('\\')
        || s.matches('/').count() > 1
}

fn is_commit_sha(rev: &str) -> bool {
    rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit())
}

fn sanitize_rel_path(rel: &str) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    if rel.is_empty() || rel.contains('\\') || rel.starts_with('/') {
        return Err(format!("unsafe relative path in HF Hub manifest: {:?}", rel).into());
    }
    let mut out = PathBuf::new();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(p) => out.push(p),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("path traversal rejected in HF Hub filename: {:?}", rel).into());
            }
        }
    }
    if out.as_os_str().is_empty() {
        return Err("empty sanitized path".into());
    }
    Ok(out)
}

fn repo_cache_folder(cache_dir: &Path, model_id: &str) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let trimmed = model_id.trim().trim_matches('/');
    if trimmed.is_empty() || trimmed.contains("..") || trimmed.contains('\\') {
        return Err(format!("invalid Hugging Face repo id: {:?}", model_id).into());
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.is_empty() || parts.len() > 2 || parts.iter().any(|p| p.is_empty()) {
        return Err(format!("invalid Hugging Face repo id: {:?}", model_id).into());
    }
    Ok(cache_dir.join(format!("models--{}", parts.join("--"))))
}

fn is_snapshot_complete(snapshot_dir: &Path) -> bool {
    if !snapshot_dir.is_dir() {
        return false;
    }
    if !snapshot_dir.join("config.json").exists() || !snapshot_dir.join("tokenizer.json").exists() {
        return false;
    }
    let index_path = snapshot_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let Ok(raw) = std::fs::read_to_string(&index_path) else {
            return false;
        };
        let Ok(idx) = serde_json::from_str::<SafetensorsIndex>(&raw) else {
            return false;
        };
        if idx.weight_map.is_empty() {
            return false;
        }
        let shards: BTreeSet<&str> = idx.weight_map.values().map(|s| s.as_str()).collect();
        return shards
            .into_iter()
            .all(|s| sanitize_rel_path(s).map(|p| snapshot_dir.join(p).exists()).unwrap_or(false));
    }
    if snapshot_dir.join("model.safetensors").exists() {
        return true;
    }
    if let Ok(entries) = std::fs::read_dir(snapshot_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if s.ends_with(".safetensors") && s != "mtp.safetensors" && entry.path().exists() {
                return true;
            }
        }
    }
    false
}

fn validate_revision(revision: Option<&str>) -> Result<&str, Box<dyn Error + Send + Sync>> {
    match revision {
        None => Ok("main"),
        Some(raw) => {
            let rev = raw.trim();
            if rev.is_empty()
                || rev.contains('\0')
                || rev.contains("..")
                || rev.contains('\\')
                || rev.starts_with('/')
                || rev
                    .chars()
                    .any(|c| c.is_control() || c.is_whitespace() || c == '?' || c == '#')
            {
                return Err(format!("invalid Hugging Face revision: {:?}", raw).into());
            }
            sanitize_rel_path(rev)?;
            Ok(rev)
        }
    }
}

fn try_resolve_local_or_cached(
    model_id_or_path: &str,
    revision: Option<&str>,
    cache_dir: &Path,
) -> Result<Option<PathBuf>, Box<dyn Error + Send + Sync>> {
    let rev = validate_revision(revision)?;
    let local = Path::new(model_id_or_path);
    if local.is_dir() {
        return Ok(Some(local.to_path_buf()));
    }
    if is_explicit_local_path(model_id_or_path) {
        return Err(format!("local model directory does not exist: {}", model_id_or_path).into());
    }

    let repo_dir = repo_cache_folder(cache_dir, model_id_or_path)?;

    let sha_opt = if is_commit_sha(rev) {
        Some(rev.to_string())
    } else {
        let safe_rev = sanitize_rel_path(rev)?;
        let ref_path = repo_dir.join("refs").join(safe_rev);
        std::fs::read_to_string(ref_path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };

    if let Some(sha) = sha_opt {
        if let Ok(safe_sha) = sanitize_rel_path(&sha) {
            let snap = repo_dir.join("snapshots").join(safe_sha);
            if is_snapshot_complete(&snap) {
                return Ok(Some(snap));
            }
        }
    }

    Ok(None)
}

async fn download_file_atomic(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    hf_token: Option<&str>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    if dest.exists() {
        return Ok(());
    }
    let parent = dest
        .parent()
        .ok_or_else(|| format!("destination has no parent: {}", dest.display()))?;
    tokio::fs::create_dir_all(parent).await?;

    let mut req = client.get(url);
    if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        return Err(format!("HF Hub download failed ({}): {}", resp.status(), url).into());
    }
    let expected_len = resp.content_length();

    let tmp_path = parent.join(format!(".tmp_{}", Uuid::new_v4().simple()));
    let write_res: Result<(), Box<dyn Error + Send + Sync>> = async {
        let mut file = tokio::fs::File::create(&tmp_path).await?;
        let mut stream = resp.bytes_stream();
        let mut written: u64 = 0;
        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            written += bytes.len() as u64;
            file.write_all(&bytes).await?;
        }
        if let Some(exp) = expected_len {
            if written != exp {
                return Err(format!(
                    "truncated download for {}: expected {} bytes, got {}",
                    dest.display(),
                    exp,
                    written
                )
                .into());
            }
        }
        file.flush().await?;
        file.sync_all().await?;
        Ok(())
    }
    .await;

    if let Err(e) = write_res {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(e);
    }

    tokio::fs::rename(&tmp_path, dest).await?;
    Ok(())
}

/// Resolve a local directory or Hugging Face repo ID (cached or remote download) synchronously.
/// Safe to invoke both from sync code and from inside an active Tokio runtime.
pub fn resolve_model_dir(
    model_id_or_path: &str,
    revision: Option<&str>,
    hf_token: Option<&str>,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let cache_dir = default_hf_cache_dir();
    if let Some(found) = try_resolve_local_or_cached(model_id_or_path, revision, &cache_dir)? {
        return Ok(found);
    }
    let endpoint = default_hf_endpoint();
    let offline = is_hf_offline();
    let model = model_id_or_path.to_string();
    let rev = revision.map(ToString::to_string);
    let tok = hf_token.map(ToString::to_string);

    std::thread::spawn(move || -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let client = reqwest::Client::builder()
            .user_agent("spark-plug/0.1")
            .build()?;
        rt.block_on(resolve_model_dir_with_env_async(
            &model,
            rev.as_deref(),
            tok.as_deref(),
            &client,
            &endpoint,
            &cache_dir,
            offline,
        ))
    })
    .join()
    .map_err(|_| "HF Hub download worker thread panicked".to_string())?
}

/// Async version of `resolve_model_dir` using default HF Hub env vars.
pub async fn resolve_model_dir_async(
    model_id_or_path: &str,
    revision: Option<&str>,
    hf_token: Option<&str>,
    client: &reqwest::Client,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let cache_dir = default_hf_cache_dir();
    let endpoint = default_hf_endpoint();
    let offline = is_hf_offline();
    resolve_model_dir_with_env_async(
        model_id_or_path,
        revision,
        hf_token,
        client,
        &endpoint,
        &cache_dir,
        offline,
    )
    .await
}

/// Testable async HF Hub resolver with explicit endpoint, cache directory, and offline flag.
pub async fn resolve_model_dir_with_env_async(
    model_id_or_path: &str,
    revision: Option<&str>,
    hf_token: Option<&str>,
    client: &reqwest::Client,
    hf_endpoint: &str,
    cache_dir: &Path,
    offline: bool,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let rev = validate_revision(revision)?;
    if let Some(found) = try_resolve_local_or_cached(model_id_or_path, Some(rev), cache_dir)? {
        return Ok(found);
    }

    if offline {
        return Err(format!(
            "HF_HUB_OFFLINE is enabled and model '{}' (revision '{}') is not cached in {}",
            model_id_or_path,
            rev,
            cache_dir.display()
        )
        .into());
    }

    let repo_dir = repo_cache_folder(cache_dir, model_id_or_path)?;
    let endpoint = hf_endpoint.trim_end_matches('/');
    let api_url = format!(
        "{}/api/models/{}/revision/{}",
        endpoint, model_id_or_path, rev
    );

    let mut req = client.get(&api_url);
    if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        return Err(format!(
            "HF Hub model metadata lookup failed ({}): {}",
            resp.status(),
            api_url
        )
        .into());
    }
    let info: HfModelInfo = resp.json().await?;
    let safe_sha = sanitize_rel_path(&info.sha)?;
    let snapshot_dir = repo_dir.join("snapshots").join(safe_sha);
    tokio::fs::create_dir_all(&snapshot_dir).await?;

    if !is_commit_sha(rev) {
        if let Ok(safe_rev) = sanitize_rel_path(rev) {
            let ref_path = repo_dir.join("refs").join(safe_rev);
            if let Some(p) = ref_path.parent() {
                tokio::fs::create_dir_all(p).await?;
            }
            tokio::fs::write(&ref_path, info.sha.as_bytes()).await?;
        }
    }

    let sibling_set: BTreeSet<String> = info.siblings.iter().map(|s| s.rfilename.clone()).collect();
    let mut to_download: Vec<String> = Vec::new();
    for meta in HF_METADATA_FILES {
        if sibling_set.contains(*meta) {
            to_download.push((*meta).to_string());
        }
    }

    let has_index = sibling_set.contains("model.safetensors.index.json");
    if has_index {
        to_download.push("model.safetensors.index.json".to_string());
    } else if sibling_set.contains("model.safetensors") {
        to_download.push("model.safetensors".to_string());
    } else {
        for sib in &sibling_set {
            if sib.ends_with(".safetensors") && sib != "mtp.safetensors" {
                to_download.push(sib.clone());
            }
        }
    }
    if sibling_set.contains("mtp.safetensors") {
        to_download.push("mtp.safetensors".to_string());
    }

    for rfilename in &to_download {
        let rel = sanitize_rel_path(rfilename)?;
        let dest = snapshot_dir.join(rel);
        let url = format!(
            "{}/{}/resolve/{}/{}",
            endpoint, model_id_or_path, info.sha, rfilename
        );
        download_file_atomic(client, &url, &dest, hf_token).await?;
    }

    if has_index {
        let idx_raw = tokio::fs::read_to_string(snapshot_dir.join("model.safetensors.index.json")).await?;
        let idx: SafetensorsIndex = serde_json::from_str(&idx_raw)?;
        let shards: BTreeSet<String> = idx.weight_map.into_values().collect();
        for shard in shards {
            let rel = sanitize_rel_path(&shard)?;
            let dest = snapshot_dir.join(rel);
            let url = format!(
                "{}/{}/resolve/{}/{}",
                endpoint, model_id_or_path, info.sha, shard
            );
            download_file_atomic(client, &url, &dest, hf_token).await?;
        }
    }

    Ok(snapshot_dir)
}

/// Build a synthetic PyTorch `.pt`/`.bin` ZIP archive with protocol-4 pickle `data.pkl`
/// and `data/<key>` storage blobs (reused by unit & Wave 5 integration tests).
#[cfg(test)]
fn build_synthetic_pytorch_zip(
    path: &Path,
    tensors: &[(&str, &str, &[usize], &[u8])],
) -> Result<(), Box<dyn Error + Send + Sync>> {
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::CompressionMethod;

    let f = File::create(path)?;
    let mut zw = zip::ZipWriter::new(f);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);

    // Emit protocol-4 pickle stream:
    // PROTO 4, STACK_GLOBAL("collections","OrderedDict"), EMPTY_TUPLE, REDUCE, MARK,
    // [for each tensor: key, STACK_GLOBAL("torch._utils","_rebuild_tensor_v2"),
    //   (BINPERSID(("storage", STACK_GLOBAL("torch", Storage), key, "cpu", numel)), 0, shape_tuple, stride_tuple, NEWFALSE, EMPTY_TUPLE),
    //  REDUCE],
    // SETITEMS, STOP
    let mut pkl: Vec<u8> = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        let b = s.as_bytes();
        if b.len() < 256 {
            buf.push(0x8c); // SHORT_BINUNICODE
            buf.push(b.len() as u8);
        } else {
            buf.push(0x58); // BINUNICODE
            buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
        }
        buf.extend_from_slice(b);
    };
    let push_int = |buf: &mut Vec<u8>, v: usize| {
        if v < 256 {
            buf.push(0x4b); // BININT1
            buf.push(v as u8);
        } else if v <= i32::MAX as usize {
            buf.push(0x4a); // BININT
            buf.extend_from_slice(&(v as i32).to_le_bytes());
        } else {
            let le = (v as i64).to_le_bytes();
            buf.push(0x8a); // LONG1
            buf.push(8);
            buf.extend_from_slice(&le);
        }
    };
    let push_usize_tuple = |buf: &mut Vec<u8>, vals: &[usize]| {
        if vals.is_empty() {
            buf.push(0x29);
        } else {
            buf.push(0x28); // MARK
            for &v in vals {
                push_int(buf, v);
            }
            buf.push(0x74); // TUPLE
        }
    };

    pkl.push(0x80);
    pkl.push(4);
    push_str(&mut pkl, "collections");
    push_str(&mut pkl, "OrderedDict");
    pkl.push(0x93); // STACK_GLOBAL
    pkl.push(0x29); // EMPTY_TUPLE
    pkl.push(0x52); // REDUCE
    pkl.push(0x28); // MARK

    for (idx, (name, storage_cls, shape, raw_bytes)) in tensors.iter().enumerate() {
        let storage_key = idx.to_string();
        let wdtype = pytorch_storage_name_to_dtype(storage_cls).unwrap_or(WeightDtype::F32);
        let numel = raw_bytes.len() / wdtype.elem_bytes();
        let mut strides = vec![1usize; shape.len()];
        let mut acc = 1usize;
        for d in (0..shape.len()).rev() {
            strides[d] = acc;
            acc *= shape[d];
        }

        push_str(&mut pkl, name);
        push_str(&mut pkl, "torch._utils");
        push_str(&mut pkl, "_rebuild_tensor_v2");
        pkl.push(0x93); // STACK_GLOBAL
        pkl.push(0x28); // MARK args tuple
        // arg0: BINPERSID(("storage", Global("torch", storage_cls), key, "cpu", numel))
        pkl.push(0x28); // MARK
        push_str(&mut pkl, "storage");
        push_str(&mut pkl, "torch");
        push_str(&mut pkl, storage_cls);
        pkl.push(0x93); // STACK_GLOBAL
        push_str(&mut pkl, &storage_key);
        push_str(&mut pkl, "cpu");
        push_int(&mut pkl, numel);
        pkl.push(0x74); // TUPLE
        pkl.push(0x51); // BINPERSID
        push_int(&mut pkl, 0); // storage_offset
        push_usize_tuple(&mut pkl, shape);
        push_usize_tuple(&mut pkl, &strides);
        pkl.push(0x89); // NEWFALSE
        pkl.push(0x29); // EMPTY_TUPLE
        pkl.push(0x74); // TUPLE args
        pkl.push(0x52); // REDUCE
    }
    pkl.push(0x75); // SETITEMS
    pkl.push(0x2e); // STOP

    zw.start_file("archive/data.pkl", opts)?;
    zw.write_all(&pkl)?;
    for (idx, (_, _, _, raw_bytes)) in tensors.iter().enumerate() {
        zw.start_file(format!("archive/data/{}", idx), opts)?;
        zw.write_all(raw_bytes)?;
    }
    zw.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::Path as AxumPath;
    use axum::http::StatusCode;
    use axum::routing::get;
    use axum::{Json, Router};
    use serde_json::json;
    use tokio::net::TcpListener;

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new() -> Self {
            let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(format!("spark_plug-hf-test-{}", Uuid::new_v4()));
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[tokio::test]
    async fn test_local_dir_and_cached_snapshot_resolution() {
        let local_dir = TempDirGuard::new();
        let client = reqwest::Client::new();
        let resolved_local = resolve_model_dir_with_env_async(
            local_dir.0.to_str().unwrap(),
            None,
            None,
            &client,
            "http://127.0.0.1:1",
            &local_dir.0,
            true,
        )
        .await
        .unwrap();
        assert_eq!(resolved_local, local_dir.0);

        let missing = resolve_model_dir_with_env_async(
            "/nonexistent/spark_plug/model/path",
            None,
            None,
            &client,
            "http://127.0.0.1:1",
            &local_dir.0,
            true,
        )
        .await;
        assert!(missing.is_err());

        let cache = TempDirGuard::new();
        let sha = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2";
        let repo = cache.0.join("models--org--demo");
        let snap = repo.join("snapshots").join(sha);
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::write(repo.join("refs").join("v1.0"), sha).unwrap();
        std::fs::write(snap.join("config.json"), "{}").unwrap();
        std::fs::write(snap.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(snap.join("model.safetensors"), "stub").unwrap();

        let resolved_cache = resolve_model_dir_with_env_async(
            "org/demo",
            Some("v1.0"),
            None,
            &client,
            "http://127.0.0.1:1",
            &cache.0,
            true,
        )
        .await
        .unwrap();
        assert_eq!(resolved_cache, snap);

        let offline_err = resolve_model_dir_with_env_async(
            "org/demo",
            Some("other-branch"),
            None,
            &client,
            "http://127.0.0.1:1",
            &cache.0,
            true,
        )
        .await;
        assert!(offline_err.is_err());
    }

    #[tokio::test]
    async fn test_mock_hf_hub_download_with_sharded_index_and_traversal_guard() {
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let sha_cl = sha.to_string();
        let app = Router::new()
            .route(
                "/api/models/:org/:repo/revision/:rev",
                get(move |AxumPath((org, repo, rev)): AxumPath<(String, String, String)>| {
                    let s = sha_cl.clone();
                    async move {
                        assert_eq!(org, "thinkingmachines");
                        assert_eq!(repo, "Inkling-2-Mini");
                        assert_eq!(rev, "main");
                        Json(json!({
                            "sha": s,
                            "siblings": [
                                {"rfilename": "config.json"},
                                {"rfilename": "tokenizer.json"},
                                {"rfilename": "generation_config.json"},
                                {"rfilename": "model.safetensors.index.json"},
                                {"rfilename": "model-00001-of-00001.safetensors"}
                            ]
                        }))
                    }
                }),
            )
            .route(
                "/:org/:repo/resolve/:sha/:file",
                get(|AxumPath((_org, _repo, _sha, file)): AxumPath<(String, String, String, String)>| async move {
                    match file.as_str() {
                        "config.json" => (StatusCode::OK, r#"{"model_type":"inkling2_loop"}"#.to_string()),
                        "tokenizer.json" => (StatusCode::OK, r#"{"version":"1.0"}"#.to_string()),
                        "generation_config.json" => (StatusCode::OK, r#"{"temperature":1.0}"#.to_string()),
                        "model.safetensors.index.json" => (
                            StatusCode::OK,
                            r#"{"weight_map":{"model.embed.weight":"model-00001-of-00001.safetensors"}}"#.to_string(),
                        ),
                        "model-00001-of-00001.safetensors" => (StatusCode::OK, "SAFEWEIGHTS".to_string()),
                        _ => (StatusCode::NOT_FOUND, "not found".to_string()),
                    }
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let cache = TempDirGuard::new();
        let client = reqwest::Client::new();
        let snap = resolve_model_dir_with_env_async(
            "thinkingmachines/Inkling-2-Mini",
            Some("main"),
            Some("hf_test_token"),
            &client,
            &format!("http://{}", addr),
            &cache.0,
            false,
        )
        .await
        .unwrap();

        assert!(snap.join("config.json").is_file());
        assert!(snap.join("tokenizer.json").is_file());
        assert!(snap.join("generation_config.json").is_file());
        assert!(snap.join("model.safetensors.index.json").is_file());
        assert_eq!(
            std::fs::read_to_string(snap.join("model-00001-of-00001.safetensors")).unwrap(),
            "SAFEWEIGHTS"
        );
        assert_eq!(
            std::fs::read_to_string(cache.0.join("models--thinkingmachines--Inkling-2-Mini/refs/main")).unwrap(),
            sha
        );

        assert!(sanitize_rel_path("../etc/passwd").is_err());
        assert!(sanitize_rel_path("/abs/path").is_err());
        assert!(sanitize_rel_path("a\\b").is_err());
    }

    #[test]
    fn test_loaded_shard_header_bounds_and_valid_roundtrip() {
        let dir = TempDirGuard::new();

        // 1. File < 8 bytes
        let p_small = dir.0.join("small.safetensors");
        std::fs::write(&p_small, b"123").unwrap();
        assert!(LoadedShardHeader::open(&p_small).is_err());

        // 2. Oversized hdr_len (u64::MAX) must fail without OOM panic
        let p_max = dir.0.join("max_hdr.safetensors");
        std::fs::write(&p_max, u64::MAX.to_le_bytes()).unwrap();
        assert!(LoadedShardHeader::open(&p_max).is_err());

        // 3. hdr_len > file_len (within MAX_SAFETENSORS_HEADER_BYTES)
        let p_trunc_hdr = dir.0.join("trunc_hdr.safetensors");
        let mut bytes = 1024u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        std::fs::write(&p_trunc_hdr, &bytes).unwrap();
        assert!(LoadedShardHeader::open(&p_trunc_hdr).is_err());

        // 4. Reversed data_offsets [16, 8]
        let p_rev = dir.0.join("rev.safetensors");
        let hdr_rev = br#"{"w":{"dtype":"U8","shape":[8],"data_offsets":[16,8]}}"#;
        let mut buf_rev = (hdr_rev.len() as u64).to_le_bytes().to_vec();
        buf_rev.extend_from_slice(hdr_rev);
        buf_rev.extend_from_slice(&[0u8; 32]);
        std::fs::write(&p_rev, &buf_rev).unwrap();
        assert!(LoadedShardHeader::open(&p_rev).is_err());

        // 5. Out-of-bounds data_offsets [0, 9999]
        let p_oob = dir.0.join("oob.safetensors");
        let hdr_oob = br#"{"w":{"dtype":"U8","shape":[9999],"data_offsets":[0,9999]}}"#;
        let mut buf_oob = (hdr_oob.len() as u64).to_le_bytes().to_vec();
        buf_oob.extend_from_slice(hdr_oob);
        buf_oob.extend_from_slice(&[0u8; 16]);
        std::fs::write(&p_oob, &buf_oob).unwrap();
        assert!(LoadedShardHeader::open(&p_oob).is_err());

        // 6. Shape/byte-size mismatch (U8 shape [8] but offsets span 4)
        let p_shape = dir.0.join("shape_mismatch.safetensors");
        let hdr_shape = br#"{"w":{"dtype":"U8","shape":[8],"data_offsets":[0,4]}}"#;
        let mut buf_shape = (hdr_shape.len() as u64).to_le_bytes().to_vec();
        buf_shape.extend_from_slice(hdr_shape);
        buf_shape.extend_from_slice(&[0u8; 16]);
        std::fs::write(&p_shape, &buf_shape).unwrap();
        assert!(LoadedShardHeader::open(&p_shape).is_err());

        // 7. Valid roundtrip (zero-copy tensor_slice) + post-open truncation check
        let p_ok = dir.0.join("ok.safetensors");
        let hdr_ok = br#"{"__metadata__":{"fmt":"pt"},"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        let mut buf_ok = (hdr_ok.len() as u64).to_le_bytes().to_vec();
        buf_ok.extend_from_slice(hdr_ok);
        buf_ok.extend_from_slice(&[10, 20, 30, 40]);
        std::fs::write(&p_ok, &buf_ok).unwrap();
        let shard = LoadedShardHeader::open(&p_ok).unwrap();
        assert_eq!(shard.tensor_slice("w").unwrap(), &[10, 20, 30, 40]);
        assert_eq!(shard.read_tensor_bytes("w").unwrap(), vec![10, 20, 30, 40]);

        // Truncate after open -> read_tensor_bytes catches out-of-bounds without SIGBUS
        std::fs::OpenOptions::new()
            .write(true)
            .open(&p_ok)
            .unwrap()
            .set_len(8 + hdr_ok.len() as u64 + 2)
            .unwrap();
        assert!(shard.read_tensor_bytes("w").is_err());
    }

    #[test]
    fn test_pytorch_zip_pickle_and_unified_weight_reader() {
        let dir = TempDirGuard::new();
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();

        let bf16_bytes = [
            half::bf16::from_f32(1.0).to_le_bytes(),
            half::bf16::from_f32(-2.0).to_le_bytes(),
        ]
        .concat();
        let f16_bytes = [
            half::f16::from_f32(3.5).to_le_bytes(),
            half::f16::from_f32(0.25).to_le_bytes(),
        ]
        .concat();
        let fp8_bytes = vec![0x3cu8, 0x40u8, 0x44u8, 0x48u8];
        let pt_path = dir.0.join("pytorch_model.bin");
        build_synthetic_pytorch_zip(
            &pt_path,
            &[
                ("w_bf16", "BFloat16Storage", &[2], &bf16_bytes),
                ("w_f16", "HalfStorage", &[1, 2], &f16_bytes),
                ("w_fp8", "Float8_e4m3fnStorage", &[2, 2], &fp8_bytes),
            ],
        )
        .unwrap();

        let reader = UnifiedWeightReader::open_dir(&dir.0, LoadFormat::Bin).unwrap();
        assert_eq!(reader.load_format(), LoadFormat::Bin);
        assert_eq!(reader.shard_count(), 1);
        assert_eq!(reader.tensor_meta("w_bf16").unwrap().dtype, WeightDtype::BF16);
        assert_eq!(reader.tensor_meta("w_f16").unwrap().dtype, WeightDtype::F16);
        assert_eq!(reader.tensor_meta("w_fp8").unwrap().dtype, WeightDtype::F8E4M3);
        assert_eq!(reader.tensor_bytes("w_bf16").unwrap().as_slice(), bf16_bytes.as_slice());
        assert_eq!(reader.tensor_bytes("w_fp8").unwrap().as_slice(), fp8_bytes.as_slice());

        let converted = convert_f16_bytes_to_bf16(reader.tensor_bytes("w_f16").unwrap().as_slice()).unwrap();
        assert_eq!(converted.len(), 4);
        assert_eq!(half::bf16::from_le_bytes([converted[0], converted[1]]).to_f32(), 3.5);

        assert!(preflight_inkling_model_dir(&dir.0, LoadFormat::Bin, QuantCliMode::Auto).is_ok());
        assert!(preflight_inkling_model_dir(&dir.0, LoadFormat::Safetensors, QuantCliMode::Auto).is_err());
    }

    #[tokio::test]
    async fn test_revision_traversal_rejected_with_zero_http_requests() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cl = hits.clone();
        let app = Router::new().fallback(get(move || {
            let h = hits_cl.clone();
            async move {
                h.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, "{}")
            }
        }));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let cache = TempDirGuard::new();
        let client = reqwest::Client::new();
        for bad_rev in ["../../etc/passwd", "main?foo=1", "a\\b", "/abs", ""] {
            let res = resolve_model_dir_with_env_async(
                "org/trav",
                Some(bad_rev),
                None,
                &client,
                &format!("http://{}", addr),
                &cache.0,
                false,
            )
            .await;
            assert!(res.is_err(), "expected rejection for rev={:?}", bad_rev);
        }
        assert_eq!(hits.load(Ordering::SeqCst), 0);
    }
}
