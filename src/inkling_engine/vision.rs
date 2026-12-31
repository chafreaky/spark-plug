use std::any::Any;
use std::borrow::Borrow;
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::io::Cursor;
use std::net::{IpAddr, SocketAddr};
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageReader, Limits};
use reqwest::header::LOCATION;
use reqwest::redirect::Policy;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use url::Host;

use crate::inkling_engine::config::VisionConfig;
use crate::inkling_engine::paged_kv::{sha256_bytes, Sha256Hasher};
use crate::inkling_engine::EngineError;
use crate::security::{MediaUrlValidator, ValidatedMediaSource};

/// Per-prompt multimodal item count limits (`--limit-mm-per-prompt`) (#246).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MmLimitConfig {
    pub image: usize,
    pub video: usize,
    pub audio: usize,
}

impl Default for MmLimitConfig {
    fn default() -> Self {
        Self {
            image: 4,
            video: 0,
            audio: 0,
        }
    }
}

impl MmLimitConfig {
    /// Parse `--limit-mm-per-prompt` from `"image=4"` / `"image=2,video=0"` or JSON `'{"image": 4}'`.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("invalid --limit-mm-per-prompt '': must not be empty".to_string());
        }
        let mut out = Self::default();
        if trimmed.starts_with('{') {
            let val: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
                format!("invalid JSON for --limit-mm-per-prompt '{}': {}", raw, e)
            })?;
            let obj = val.as_object().ok_or_else(|| {
                format!(
                    "invalid --limit-mm-per-prompt '{}': expected JSON object",
                    raw
                )
            })?;
            if obj.is_empty() {
                return Err("invalid --limit-mm-per-prompt '{}': must not be empty".to_string());
            }
            for (k, v) in obj {
                let key = k.trim().to_ascii_lowercase();
                let n = v.as_i64().ok_or_else(|| {
                    format!(
                        "invalid --limit-mm-per-prompt limit for '{}': expected integer",
                        k
                    )
                })?;
                Self::assign_modality(&mut out, &key, n)?;
            }
            return Ok(out);
        }

        for part in trimmed.split(',') {
            let p = part.trim();
            if p.is_empty() {
                return Err(format!(
                    "invalid --limit-mm-per-prompt '{}': empty entry",
                    raw
                ));
            }
            let (k, v) = p.split_once('=').ok_or_else(|| {
                format!(
                    "invalid --limit-mm-per-prompt '{}': expected key=value",
                    p
                )
            })?;
            let key = k.trim().to_ascii_lowercase();
            let n: i64 = v.trim().parse().map_err(|_| {
                format!(
                    "invalid --limit-mm-per-prompt '{}' for '{}': expected integer",
                    v.trim(),
                    key
                )
            })?;
            Self::assign_modality(&mut out, &key, n)?;
        }
        Ok(out)
    }

    fn assign_modality(out: &mut Self, key: &str, n: i64) -> Result<(), String> {
        if n < 0 {
            return Err(format!(
                "invalid --limit-mm-per-prompt '{}={}': limit must be >= 0",
                key, n
            ));
        }
        let val = n as usize;
        match key {
            "image" => out.image = val,
            "video" => {
                if val > 0 {
                    return Err(format!(
                        "invalid --limit-mm-per-prompt 'video={}': video modality is unsupported (must be 0)",
                        val
                    ));
                }
                out.video = 0;
            }
            "audio" => {
                if val > 0 {
                    return Err(format!(
                        "invalid --limit-mm-per-prompt 'audio={}': audio modality is unsupported (must be 0)",
                        val
                    ));
                }
                out.audio = 0;
            }
            other => {
                return Err(format!(
                    "invalid --limit-mm-per-prompt modality '{}': expected 'image' (or video=0/audio=0)",
                    other
                ));
            }
        }
        Ok(())
    }
}

/// `--mm-encoder-tp-mode` startup enum (#246).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MmEncoderTpMode {
    #[default]
    Weights,
    Data,
}

impl FromStr for MmEncoderTpMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "weights" => Ok(Self::Weights),
            "data" => Ok(Self::Data),
            other => Err(format!(
                "invalid --mm-encoder-tp-mode '{}': expected 'weights' or 'data'",
                other
            )),
        }
    }
}

/// Validated `--mm-processor-kwargs` subset (#240, #246).
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct MmProcessorKwargs {
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    pub tile_size: Option<usize>,
    pub max_num_tiles: Option<usize>,
    pub do_resize: Option<bool>,
    pub do_normalize: Option<bool>,
    pub do_rescale: Option<bool>,
}

pub fn parse_and_validate_mm_processor_kwargs(raw: &str) -> Result<MmProcessorKwargs, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("invalid --mm-processor-kwargs: must not be empty".to_string());
    }
    let val: serde_json::Value = serde_json::from_str(trimmed)
        .map_err(|e| format!("invalid JSON for --mm-processor-kwargs: {}", e))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "invalid --mm-processor-kwargs: must be a JSON object".to_string())?;

    let check_pos_usize = |key: &str| -> Result<Option<usize>, String> {
        let Some(v) = obj.get(key) else {
            return Ok(None);
        };
        if v.is_null() {
            return Ok(None);
        }
        let n = v.as_u64().ok_or_else(|| {
            format!(
                "invalid --mm-processor-kwargs.{}: expected positive integer",
                key
            )
        })?;
        if n == 0 {
            return Err(format!(
                "invalid --mm-processor-kwargs.{}: must be > 0",
                key
            ));
        }
        Ok(Some(n as usize))
    };

    let min_pixels = check_pos_usize("min_pixels")?;
    let max_pixels = check_pos_usize("max_pixels")?;
    let tile_size = check_pos_usize("tile_size")?;
    let max_num_tiles = check_pos_usize("max_num_tiles")?;
    if let (Some(mn), Some(mx)) = (min_pixels, max_pixels) {
        if mn > mx {
            return Err(format!(
                "invalid --mm-processor-kwargs: min_pixels {} must be <= max_pixels {}",
                mn, mx
            ));
        }
    }

    let check_bool = |key: &str| -> Result<Option<bool>, String> {
        let Some(v) = obj.get(key) else {
            return Ok(None);
        };
        if v.is_null() {
            return Ok(None);
        }
        v.as_bool()
            .map(Some)
            .ok_or_else(|| format!("invalid --mm-processor-kwargs.{}: expected boolean", key))
    };
    let do_resize = check_bool("do_resize")?;
    let do_normalize = check_bool("do_normalize")?;
    let do_rescale = check_bool("do_rescale")?;

    Ok(MmProcessorKwargs {
        min_pixels,
        max_pixels,
        tile_size,
        max_num_tiles,
        do_resize,
        do_normalize,
        do_rescale,
    })
}

/// Resource bounds for SSRF-safe remote image fetch and decoding (#240).
#[derive(Debug, Clone)]
pub struct VisionFetchConfig {
    pub max_bytes: usize,
    pub timeout: Duration,
    pub max_redirects: usize,
    pub max_pixels: u64,
    pub max_alloc_bytes: u64,
    pub max_dim: u32,
}

impl Default for VisionFetchConfig {
    fn default() -> Self {
        Self {
            max_bytes: 20 * 1024 * 1024,
            timeout: Duration::from_secs(15),
            max_redirects: 5,
            max_pixels: 64_000_000,
            max_alloc_bytes: 256 * 1024 * 1024,
            max_dim: 16_384,
        }
    }
}

/// Decode and validate an inline `data:image/*;base64,...` URI (#240, #246).
pub fn decode_data_image_uri(uri: &str, max_bytes: usize) -> Result<Vec<u8>, EngineError> {
    let trimmed = uri.trim();
    if trimmed.len() < 5 || !trimmed[..5].eq_ignore_ascii_case("data:") {
        return Err(EngineError::invalid_request("expected data:image/*;base64,... URI")
            .with_param("messages")
            .with_code("invalid_image"));
    }
    let rest = &trimmed[5..];
    let (meta, payload) = rest.split_once(',').ok_or_else(|| {
        EngineError::invalid_request("malformed data: URI (missing comma separator)")
            .with_param("messages")
            .with_code("invalid_image")
    })?;
    let mut meta_parts = meta.split(';');
    let mime = meta_parts
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !mime.starts_with("image/") {
        return Err(EngineError::invalid_request(format!(
            "unsupported data: URI MIME type '{}': expected image/*",
            mime
        ))
        .with_param("messages")
        .with_code("invalid_image"));
    }
    let has_base64 = meta_parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !has_base64 {
        return Err(
            EngineError::invalid_request("data:image/* URI must be base64-encoded")
                .with_param("messages")
                .with_code("invalid_image"),
        );
    }

    let cleaned: String = payload
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if cleaned.is_empty() {
        return Err(
            EngineError::invalid_request("malformed data: URI (empty base64 payload)")
                .with_param("messages")
                .with_code("invalid_image"),
        );
    }
    // Upper bound on decoded size before allocation.
    let est_decoded = (cleaned.len() / 4).saturating_mul(3).saturating_add(3);
    if est_decoded > max_bytes.saturating_add(3) {
        return Err(EngineError::invalid_request(format!(
            "image payload exceeds maximum allowed size of {} bytes",
            max_bytes
        ))
        .with_param("messages")
        .with_code("invalid_image"));
    }

    let decoded = BASE64_STANDARD.decode(cleaned.as_bytes()).map_err(|e| {
        EngineError::invalid_request(format!("invalid base64 image payload: {}", e))
            .with_param("messages")
            .with_code("invalid_image")
    })?;
    if decoded.is_empty() || decoded.len() > max_bytes {
        return Err(EngineError::invalid_request(format!(
            "decoded image size {} out of bounds (1..={})",
            decoded.len(),
            max_bytes
        ))
        .with_param("messages")
        .with_code("invalid_image"));
    }
    Ok(decoded)
}

/// Shared internal HTTP/local/data fetch implementation with an explicit per-hop validator.
/// Production callers must use [`fetch_image_bytes_ssrf_safe`]; exposed hidden for wire-level
/// loopback redirect/streaming/timeout testing without weakening `MediaUrlValidator`.
#[doc(hidden)]
pub async fn fetch_image_bytes_ssrf_safe_with_hop_validator<F, Fut>(
    url_str: &str,
    allow_redirects: bool,
    cfg: &VisionFetchConfig,
    mut validate_hop: F,
) -> Result<Vec<u8>, EngineError>
where
    F: FnMut(usize, String) -> Fut,
    Fut: Future<Output = Result<(ValidatedMediaSource, Vec<SocketAddr>), String>>,
{
    let trimmed = url_str.trim();
    if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
        return decode_data_image_uri(trimmed, cfg.max_bytes);
    }

    let mut cur_url = trimmed.to_string();
    for hop in 0..=cfg.max_redirects {
        let (src, addrs) = validate_hop(hop, cur_url.clone())
            .await
            .map_err(|e| {
                EngineError::invalid_request(e)
                    .with_param("messages")
                    .with_code("invalid_media_url")
            })?;

        match src {
            ValidatedMediaSource::DataUri => {
                return decode_data_image_uri(&cur_url, cfg.max_bytes);
            }
            ValidatedMediaSource::LocalPath(path) => {
                let meta = tokio::fs::metadata(&path).await.map_err(|e| {
                    EngineError::invalid_request(format!(
                        "cannot stat local image '{}': {}",
                        path.display(),
                        e
                    ))
                    .with_param("messages")
                    .with_code("invalid_image")
                })?;
                if meta.len() > cfg.max_bytes as u64 {
                    return Err(EngineError::invalid_request(format!(
                        "local image '{}' ({} bytes) exceeds max {} bytes",
                        path.display(),
                        meta.len(),
                        cfg.max_bytes
                    ))
                    .with_param("messages")
                    .with_code("invalid_image"));
                }
                let bytes = tokio::fs::read(&path).await.map_err(|e| {
                    EngineError::invalid_request(format!(
                        "failed to read local image '{}': {}",
                        path.display(),
                        e
                    ))
                    .with_param("messages")
                    .with_code("invalid_image")
                })?;
                if bytes.len() > cfg.max_bytes {
                    return Err(EngineError::invalid_request(format!(
                        "local image exceeds max {} bytes",
                        cfg.max_bytes
                    ))
                    .with_param("messages")
                    .with_code("invalid_image"));
                }
                return Ok(bytes);
            }
            ValidatedMediaSource::HttpUrl(parsed) => {
                let mut builder = reqwest::Client::builder()
                    .redirect(Policy::none())
                    .timeout(cfg.timeout);
                if let Some(Host::Domain(dom)) = parsed.host() {
                    if !addrs.is_empty() {
                        builder = builder.resolve_to_addrs(dom, &addrs);
                    }
                } else if addrs.is_empty() {
                    return Err(EngineError::invalid_request("no resolved addresses")
                        .with_param("messages")
                        .with_code("invalid_media_url"));
                } else {
                    for addr in &addrs {
                        if MediaUrlValidator::is_blocked_ip(addr.ip()) {
                            return Err(EngineError::invalid_request(format!(
                                "SSRF blocked IP '{}'",
                                addr.ip()
                            ))
                            .with_param("messages")
                            .with_code("invalid_media_url"));
                        }
                    }
                }
                let client = builder.build().map_err(|e| {
                    EngineError::invalid_request(format!("failed to build image HTTP client: {}", e))
                        .with_code("invalid_image")
                })?;

                let mut resp = client
                    .get(parsed.clone())
                    .send()
                    .await
                    .map_err(|e| {
                        EngineError::invalid_request(format!(
                            "failed to fetch image URL '{}': {}",
                            parsed, e
                        ))
                        .with_param("messages")
                        .with_code("invalid_image")
                    })?;

                let status = resp.status();
                if matches!(
                    status,
                    StatusCode::MOVED_PERMANENTLY
                        | StatusCode::FOUND
                        | StatusCode::SEE_OTHER
                        | StatusCode::TEMPORARY_REDIRECT
                        | StatusCode::PERMANENT_REDIRECT
                ) {
                    if !allow_redirects {
                        return Err(EngineError::invalid_request(
                            "media URL redirect rejected by SSRF policy",
                        )
                        .with_param("messages")
                        .with_code("invalid_media_url"));
                    }
                    if hop >= cfg.max_redirects {
                        return Err(EngineError::invalid_request(format!(
                            "media URL exceeded maximum redirects ({})",
                            cfg.max_redirects
                        ))
                        .with_param("messages")
                        .with_code("invalid_media_url"));
                    }
                    let loc = resp
                        .headers()
                        .get(LOCATION)
                        .and_then(|v| v.to_str().ok())
                        .ok_or_else(|| {
                            EngineError::invalid_request("redirect response missing Location header")
                                .with_param("messages")
                                .with_code("invalid_image")
                        })?;
                    let next_url = parsed.join(loc).map_err(|e| {
                        EngineError::invalid_request(format!("invalid redirect URL '{}': {}", loc, e))
                            .with_param("messages")
                            .with_code("invalid_media_url")
                    })?;
                    if !matches!(next_url.scheme(), "http" | "https") {
                        return Err(EngineError::invalid_request(format!(
                            "disallowed redirect URL scheme '{}': only http/https redirects are allowed",
                            next_url.scheme()
                        ))
                        .with_param("messages")
                        .with_code("invalid_media_url"));
                    }
                    // Also check explicit IP literal safety immediately
                    match next_url.host() {
                        Some(Host::Ipv4(v4)) if MediaUrlValidator::is_blocked_ip(IpAddr::V4(v4)) => {
                            return Err(EngineError::invalid_request(format!(
                                "SSRF blocked redirect target IPv4 '{}'",
                                v4
                            ))
                            .with_param("messages")
                            .with_code("invalid_media_url"));
                        }
                        Some(Host::Ipv6(v6)) if MediaUrlValidator::is_blocked_ip(IpAddr::V6(v6)) => {
                            return Err(EngineError::invalid_request(format!(
                                "SSRF blocked redirect target IPv6 '{}'",
                                v6
                            ))
                            .with_param("messages")
                            .with_code("invalid_media_url"));
                        }
                        _ => {}
                    }
                    cur_url = next_url.to_string();
                    continue;
                }

                if !status.is_success() {
                    return Err(EngineError::invalid_request(format!(
                        "image URL returned HTTP status {}",
                        status.as_u16()
                    ))
                    .with_param("messages")
                    .with_code("invalid_image"));
                }

                if let Some(cl) = resp.content_length() {
                    if cl > cfg.max_bytes as u64 {
                        return Err(EngineError::invalid_request(format!(
                            "image Content-Length {} exceeds max {} bytes",
                            cl, cfg.max_bytes
                        ))
                        .with_param("messages")
                        .with_code("invalid_image"));
                    }
                }

                let mut buf = Vec::new();
                while let Some(chunk) = resp.chunk().await.map_err(|e| {
                    EngineError::invalid_request(format!("error streaming image body: {}", e))
                        .with_param("messages")
                        .with_code("invalid_image")
                })? {
                    if buf.len().saturating_add(chunk.len()) > cfg.max_bytes {
                        return Err(EngineError::invalid_request(format!(
                            "image response body exceeds max {} bytes",
                            cfg.max_bytes
                        ))
                        .with_param("messages")
                        .with_code("invalid_image"));
                    }
                    buf.extend_from_slice(&chunk);
                }
                if buf.is_empty() {
                    return Err(EngineError::invalid_request("empty image response body")
                        .with_param("messages")
                        .with_code("invalid_image"));
                }
                return Ok(buf);
            }
        }
    }

    Err(EngineError::invalid_request("exceeded maximum image redirects")
        .with_param("messages")
        .with_code("invalid_media_url"))
}

/// Fetch image bytes from `data:`, allowed local path, or HTTP/HTTPS with per-hop
/// async SSRF validation, DNS IP pinning (`resolve_to_addrs`), redirect policy,
/// timeout, and bounded download bytes (#240, #300).
pub async fn fetch_image_bytes_ssrf_safe(
    url_str: &str,
    validator: &MediaUrlValidator,
    cfg: &VisionFetchConfig,
) -> Result<Vec<u8>, EngineError> {
    fetch_image_bytes_ssrf_safe_with_hop_validator(
        url_str,
        validator.allow_redirects(),
        cfg,
        |_hop, cur_url| async move { validator.validate_media_url_async(&cur_url).await },
    )
    .await
}

/// Decode and validate raw image bytes (`PNG`, `JPEG`, `WebP`, `GIF`) with strict pixel
/// and allocation caps (#240, #246).
pub fn decode_and_validate_image(
    bytes: &[u8],
    cfg: &VisionFetchConfig,
) -> Result<DynamicImage, EngineError> {
    if bytes.is_empty() {
        return Err(EngineError::invalid_request("image payload is empty")
            .with_param("messages")
            .with_code("invalid_image"));
    }
    if bytes.len() > cfg.max_bytes {
        return Err(EngineError::invalid_request(format!(
            "image payload ({} bytes) exceeds max {} bytes",
            bytes.len(),
            cfg.max_bytes
        ))
        .with_param("messages")
        .with_code("invalid_image"));
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| {
            EngineError::invalid_request(format!("failed to inspect image header: {}", e))
                .with_param("messages")
                .with_code("invalid_image")
        })?;
    if reader.format().is_none() {
        return Err(
            EngineError::invalid_request("unrecognized or unsupported image format")
                .with_param("messages")
                .with_code("invalid_image"),
        );
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(cfg.max_dim);
    limits.max_image_height = Some(cfg.max_dim);
    limits.max_alloc = Some(cfg.max_alloc_bytes);
    reader.limits(limits);

    let img = reader.decode().map_err(|e| {
        EngineError::invalid_request(format!("corrupt or invalid image bytes: {}", e))
            .with_param("messages")
            .with_code("invalid_image")
    })?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return Err(EngineError::invalid_request("image has zero dimension")
            .with_param("messages")
            .with_code("invalid_image"));
    }
    if (w as u64).saturating_mul(h as u64) > cfg.max_pixels {
        return Err(EngineError::invalid_request(format!(
            "image dimensions {}x{} exceed max_pixels {}",
            w, h, cfg.max_pixels
        ))
        .with_param("messages")
        .with_code("invalid_image"));
    }
    Ok(img)
}

/// Select the best `[height, width]` resolution from AnyRes grid pinpoints (#241).
pub fn select_best_resolution(
    orig_w: u32,
    orig_h: u32,
    pinpoints: &[[usize; 2]],
    fallback: [usize; 2],
) -> Result<[usize; 2], EngineError> {
    if orig_w == 0 || orig_h == 0 {
        return Err(EngineError::invalid_request(
            "image width and height must be > 0",
        ));
    }
    if pinpoints.is_empty() {
        return Ok([fallback[0].max(1), fallback[1].max(1)]);
    }

    let orig_w_f = orig_w as f64;
    let orig_h_f = orig_h as f64;
    let orig_area = (orig_w as u128) * (orig_h as u128);

    let mut best = [fallback[0].max(1), fallback[1].max(1)];
    let mut max_effective: u128 = 0;
    let mut min_wasted: u128 = u128::MAX;

    for &[target_h, target_w] in pinpoints {
        if target_h == 0 || target_w == 0 {
            continue;
        }
        let scale = (target_w as f64 / orig_w_f).min(target_h as f64 / orig_h_f);
        let down_w = ((orig_w_f * scale).floor() as u128).min(target_w as u128);
        let down_h = ((orig_h_f * scale).floor() as u128).min(target_h as u128);
        let effective = (down_w * down_h).min(orig_area);
        let total = (target_w as u128) * (target_h as u128);
        let wasted = total.saturating_sub(effective);

        if effective > max_effective || (effective == max_effective && wasted < min_wasted) {
            max_effective = effective;
            min_wasted = wasted;
            best = [target_h, target_w];
        }
    }
    Ok(best)
}

/// Resize an image to `(target_w, target_h)` (optionally letterboxing to preserve aspect ratio)
/// and normalize into CHW `f32` `[3, target_h, target_w]` via `(px * rescale_factor - mean[c]) / std[c]` (#240).
pub fn resize_and_normalize_chw(
    img: &DynamicImage,
    target_w: u32,
    target_h: u32,
    pad_preserve_aspect: bool,
    cfg: &VisionConfig,
) -> Vec<f32> {
    let tw = target_w.max(1);
    let th = target_h.max(1);
    let rgb = img.to_rgb8();

    let resized = if cfg.do_resize {
        if pad_preserve_aspect {
            let (ow, oh) = rgb.dimensions();
            let scale = (tw as f64 / ow.max(1) as f64).min(th as f64 / oh.max(1) as f64);
            let nw = ((ow as f64 * scale).round() as u32).clamp(1, tw);
            let nh = ((oh as f64 * scale).round() as u32).clamp(1, th);
            let inner = image::imageops::resize(&rgb, nw, nh, FilterType::Triangle);
            let mut canvas = image::RgbImage::from_pixel(tw, th, image::Rgb([0, 0, 0]));
            let ox = (tw - nw) / 2;
            let oy = (th - nh) / 2;
            image::imageops::overlay(&mut canvas, &inner, ox as i64, oy as i64);
            canvas
        } else {
            image::imageops::resize(&rgb, tw, th, FilterType::Triangle)
        }
    } else {
        let (ow, oh) = rgb.dimensions();
        if ow == tw && oh == th {
            rgb
        } else {
            let mut canvas = image::RgbImage::from_pixel(tw, th, image::Rgb([0, 0, 0]));
            let cw = ow.min(tw);
            let ch = oh.min(th);
            let sx = (ow - cw) / 2;
            let sy = (oh - ch) / 2;
            let dx = if pad_preserve_aspect { (tw - cw) / 2 } else { 0 };
            let dy = if pad_preserve_aspect { (th - ch) / 2 } else { 0 };
            for y in 0..ch {
                for x in 0..cw {
                    canvas.put_pixel(dx + x, dy + y, *rgb.get_pixel(sx + x, sy + y));
                }
            }
            canvas
        }
    };

    let hw = (tw as usize) * (th as usize);
    let mut out = vec![0.0f32; 3 * hw];
    let raw = resized.as_raw();
    let rf = if cfg.do_rescale { cfg.rescale_factor } else { 1.0 };
    let m0 = if cfg.do_normalize { cfg.image_mean[0] } else { 0.0 };
    let m1 = if cfg.do_normalize { cfg.image_mean[1] } else { 0.0 };
    let m2 = if cfg.do_normalize { cfg.image_mean[2] } else { 0.0 };
    let s0 = if cfg.do_normalize { cfg.image_std[0] } else { 1.0 };
    let s1 = if cfg.do_normalize { cfg.image_std[1] } else { 1.0 };
    let s2 = if cfg.do_normalize { cfg.image_std[2] } else { 1.0 };

    for idx in 0..hw {
        let base = idx * 3;
        out[idx] = ((raw[base] as f32) * rf - m0) / s0;
        out[hw + idx] = ((raw[base + 1] as f32) * rf - m1) / s1;
        out[2 * hw + idx] = ((raw[base + 2] as f32) * rf - m2) / s2;
    }
    out
}

/// CPU-preprocessed AnyRes tile tensor & 2D M-RoPE local coordinates for one image (#240, #241).
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub raw_sha256: [u8; 32],
    pub preprocess_config_hash: [u8; 32],
    pub orig_size: (u32, u32),
    pub best_resolution: [usize; 2],
    pub grid_rows: usize,
    pub grid_cols: usize,
    pub num_tiles: usize,
    pub tile_size: usize,
    pub merged_h: usize,
    pub merged_w: usize,
    pub tokens_per_tile: usize,
    pub total_tokens: usize,
    /// Flat CHW tensor `[num_tiles, 3, tile_size, tile_size]`.
    pub pixel_values: Vec<f32>,
    /// Relative `(dt, dh, dw)` coordinates of length `total_tokens`.
    pub local_mrope_coords: Vec<[i32; 3]>,
    /// Strictly greater than max `(dt, dh, dw)` so subsequent text tokens never collide.
    pub mrope_pos_advance: i32,
}

impl PreprocessedImage {
    pub fn byte_size(&self) -> usize {
        self.pixel_values.len() * std::mem::size_of::<f32>()
            + self.local_mrope_coords.len() * std::mem::size_of::<[i32; 3]>()
            + std::mem::size_of::<Self>()
    }
}

/// Preprocess decoded image bytes into AnyRes tiles + CHW normalized `f32` + 2D M-RoPE coords (#240, #241).
pub fn preprocess_image(
    raw_bytes: &[u8],
    img: &DynamicImage,
    cfg: &VisionConfig,
) -> Result<PreprocessedImage, EngineError> {
    cfg.validate().map_err(EngineError::invalid_request)?;
    let raw_sha256 = sha256_bytes(raw_bytes);
    let preprocess_config_hash = cfg.preprocess_config_hash();
    let (orig_w, orig_h) = img.dimensions();

    if cfg.model_type == "inkling2_vision" {
        // Native Inkling2 40px-cell variable-grid preprocessing (Bug V4):
        // - Keep native H x W (no resize, no AnyRes, no thumbnail)
        // - Alpha-composite transparent images onto 8x8 checkerboard (204, 153)
        // - Pad bottom & right with raw -1.0f to (rows * cell, cols * cell)
        // - Normalize: (px * rescale_factor - mean) / std  (matching 2.0 * (px / 255.0) - 1.0)
        let merge = cfg.spatial_merge_size.max(1);
        let cell = cfg.patch_size.saturating_mul(merge).max(1);
        let ow = orig_w as usize;
        let oh = orig_h as usize;
        let rgb_bytes: Vec<u8> = if img.color().has_alpha() {
            let rgba = img.to_rgba8();
            let mut out = vec![0u8; ow * oh * 3];
            for y in 0..orig_h {
                let y_tile = y / 8;
                let row_off = (y as usize) * ow;
                for x in 0..orig_w {
                    let px = rgba.get_pixel(x, y).0;
                    let bg: u16 = if ((x / 8) + y_tile) % 2 == 0 { 204 } else { 153 };
                    let a = px[3] as u16;
                    let inv_a = 255u16 - a;
                    let dst = (row_off + x as usize) * 3;
                    out[dst] = ((px[0] as u16 * a + bg * inv_a + 127) / 255) as u8;
                    out[dst + 1] = ((px[1] as u16 * a + bg * inv_a + 127) / 255) as u8;
                    out[dst + 2] = ((px[2] as u16 * a + bg * inv_a + 127) / 255) as u8;
                }
            }
            out
        } else {
            img.to_rgb8().into_raw()
        };

        let rows = oh.div_ceil(cell).max(1);
        let cols = ow.div_ceil(cell).max(1);
        let padded_h = rows * cell;
        let padded_w = cols * cell;
        let hw = padded_h * padded_w;

        let mut pad_norm = [0.0f32; 3];
        let mut lut = [[0.0f32; 256]; 3];
        for c in 0..3 {
            let mut pv = if cfg.do_rescale {
                -1.0f32 * cfg.rescale_factor
            } else {
                -1.0f32
            };
            if cfg.do_normalize {
                pv = (pv - cfg.image_mean[c]) / cfg.image_std[c];
            }
            pad_norm[c] = pv;
            for p in 0..256usize {
                let mut v = if cfg.do_rescale {
                    (p as f32) * cfg.rescale_factor
                } else {
                    p as f32
                };
                if cfg.do_normalize {
                    v = (v - cfg.image_mean[c]) / cfg.image_std[c];
                }
                lut[c][p] = v;
            }
        }

        let mut pixel_values = vec![0.0f32; 3 * hw];
        for c in 0..3 {
            let ch_slice = &mut pixel_values[c * hw..(c + 1) * hw];
            ch_slice.fill(pad_norm[c]);
            for y in 0..oh {
                let src_row = y * ow * 3;
                let dst_row = y * padded_w;
                for x in 0..ow {
                    ch_slice[dst_row + x] = lut[c][rgb_bytes[src_row + x * 3 + c] as usize];
                }
            }
        }

        let total_tokens = rows * cols;
        let mut local_mrope_coords = Vec::with_capacity(total_tokens);
        for r in 0..rows {
            for c in 0..cols {
                local_mrope_coords.push([0, r as i32, c as i32]);
            }
        }
        let mrope_pos_advance = rows.max(cols).max(1) as i32;

        return Ok(PreprocessedImage {
            raw_sha256,
            preprocess_config_hash,
            orig_size: (orig_w, orig_h),
            best_resolution: [padded_h, padded_w],
            grid_rows: 1,
            grid_cols: 1,
            num_tiles: 1,
            tile_size: cell,
            merged_h: rows,
            merged_w: cols,
            tokens_per_tile: total_tokens,
            total_tokens,
            pixel_values,
            local_mrope_coords,
            mrope_pos_advance,
        });
    }

    let tile_size = cfg.image_size.max(cfg.patch_size).max(1);

    let emit_thumbnail = cfg.include_thumbnail && cfg.max_num_tiles > 1;
    let detail_cap = if emit_thumbnail {
        cfg.max_num_tiles.saturating_sub(1).max(1)
    } else {
        cfg.max_num_tiles.max(1)
    };
    let tile_pixels = tile_size.saturating_mul(tile_size).max(1);

    let (mut grid_rows, mut grid_cols) = if !cfg.do_resize {
        if cfg.anyres_enabled {
            (
                (orig_h as usize).div_ceil(tile_size).max(1),
                (orig_w as usize).div_ceil(tile_size).max(1),
            )
        } else {
            (1, 1)
        }
    } else if cfg.anyres_enabled {
        let filtered_pinpoints: Vec<[usize; 2]> = if cfg.min_pixels.is_some() || cfg.max_pixels.is_some() {
            let max_filtered: Vec<[usize; 2]> = if let Some(mx) = cfg.max_pixels {
                cfg.image_grid_pinpoints
                    .iter()
                    .copied()
                    .filter(|&[h, w]| h.saturating_mul(w) <= mx)
                    .collect()
            } else {
                cfg.image_grid_pinpoints.clone()
            };
            let min_max_filtered: Vec<[usize; 2]> = if let Some(mn) = cfg.min_pixels {
                max_filtered
                    .iter()
                    .copied()
                    .filter(|&[h, w]| h.saturating_mul(w) >= mn)
                    .collect()
            } else {
                max_filtered.clone()
            };
            if !min_max_filtered.is_empty() {
                min_max_filtered
            } else if !max_filtered.is_empty() {
                max_filtered
            } else {
                cfg.image_grid_pinpoints.clone()
            }
        } else {
            cfg.image_grid_pinpoints.clone()
        };
        let best_res = select_best_resolution(
            orig_w,
            orig_h,
            &filtered_pinpoints,
            [tile_size, tile_size],
        )?;
        (
            best_res[0].div_ceil(tile_size).max(1),
            best_res[1].div_ceil(tile_size).max(1),
        )
    } else {
        (1, 1)
    };

    while grid_rows.saturating_mul(grid_cols) > detail_cap
        || (cfg.do_resize
            && cfg
                .max_pixels
                .is_some_and(|mx| grid_rows.saturating_mul(grid_cols).saturating_mul(tile_pixels) > mx))
    {
        if grid_cols >= grid_rows && grid_cols > 1 {
            grid_cols -= 1;
        } else if grid_rows > 1 {
            grid_rows -= 1;
        } else {
            break;
        }
    }

    if cfg.do_resize && cfg.anyres_enabled {
        if let Some(mn) = cfg.min_pixels {
            while grid_rows.saturating_mul(grid_cols).saturating_mul(tile_pixels) < mn {
                let (next_r, next_c) = if grid_cols <= grid_rows {
                    (grid_rows, grid_cols + 1)
                } else {
                    (grid_rows + 1, grid_cols)
                };
                if next_r.saturating_mul(next_c) > detail_cap {
                    break;
                }
                if cfg
                    .max_pixels
                    .is_some_and(|mx| next_r.saturating_mul(next_c).saturating_mul(tile_pixels) > mx)
                {
                    break;
                }
                grid_rows = next_r;
                grid_cols = next_c;
            }
        }
    }

    let num_detail_tiles = grid_rows * grid_cols;
    let num_tiles = if emit_thumbnail {
        1 + num_detail_tiles
    } else {
        num_detail_tiles
    };

    let (merged_h, merged_w) = cfg.merged_grid_per_tile();
    let tokens_per_tile = merged_h * merged_w;
    let total_tokens = num_tiles * tokens_per_tile;
    let tile_floats = 3 * tile_size * tile_size;
    let mut pixel_values = Vec::with_capacity(num_tiles * tile_floats);
    let mut local_mrope_coords = Vec::with_capacity(total_tokens);

    if emit_thumbnail {
        let thumb = resize_and_normalize_chw(img, tile_size as u32, tile_size as u32, true, cfg);
        pixel_values.extend_from_slice(&thumb);
        for r in 0..merged_h {
            for c in 0..merged_w {
                local_mrope_coords.push([0, r as i32, c as i32]);
            }
        }
    }

    // Resize once to `(grid_cols * tile_size, grid_rows * tile_size)` and slice AnyRes patches.
    let full_w = (grid_cols * tile_size) as u32;
    let full_h = (grid_rows * tile_size) as u32;
    let full_chw = resize_and_normalize_chw(img, full_w, full_h, true, cfg);
    let full_w_us = full_w as usize;
    let full_hw = (full_w as usize) * (full_h as usize);

    for gr in 0..grid_rows {
        for gc in 0..grid_cols {
            let y0 = gr * tile_size;
            let x0 = gc * tile_size;
            for ch in 0..3 {
                let ch_off = ch * full_hw;
                for dy in 0..tile_size {
                    let row_start = ch_off + (y0 + dy) * full_w_us + x0;
                    pixel_values.extend_from_slice(&full_chw[row_start..row_start + tile_size]);
                }
            }
            let t_plane = if emit_thumbnail { 1 } else { 0 };
            for r in 0..merged_h {
                for c in 0..merged_w {
                    local_mrope_coords.push([
                        t_plane,
                        (gr * merged_h + r) as i32,
                        (gc * merged_w + c) as i32,
                    ]);
                }
            }
        }
    }

    let max_coord = local_mrope_coords
        .iter()
        .flat_map(|c| c.iter())
        .copied()
        .max()
        .unwrap_or(0);
    let mrope_pos_advance = max_coord.saturating_add(1).max(1);

    Ok(PreprocessedImage {
        raw_sha256,
        preprocess_config_hash,
        orig_size: (orig_w, orig_h),
        best_resolution: [grid_rows * tile_size, grid_cols * tile_size],
        grid_rows,
        grid_cols,
        num_tiles,
        tile_size,
        merged_h,
        merged_w,
        tokens_per_tile,
        total_tokens,
        pixel_values,
        local_mrope_coords,
        mrope_pos_advance,
    })
}

/// Multimodal item attached to `EngineInput::Multimodal` (#244, #245).
#[derive(Debug, Clone)]
pub struct MmItemSpec {
    pub item_index: usize,
    pub content_hash: [u8; 32],
    pub offset: usize,
    pub len: usize,
    pub preprocessed: Arc<PreprocessedImage>,
}

impl MmItemSpec {
    /// Compute canonical content hash binding both image bytes and preprocessing config.
    pub fn compute_content_hash(raw_sha256: &[u8; 32], preproc_hash: &[u8; 32]) -> [u8; 32] {
        let mut h = Sha256Hasher::new();
        h.update(b"SPARK_PLUG_MM_ITEM_V1");
        h.update(raw_sha256);
        h.update(preproc_hash);
        h.finalize()
    }

    pub fn from_preprocessed(
        item_index: usize,
        offset: usize,
        preprocessed: Arc<PreprocessedImage>,
    ) -> Self {
        let content_hash = Self::compute_content_hash(
            &preprocessed.raw_sha256,
            &preprocessed.preprocess_config_hash,
        );
        let len = preprocessed.total_tokens;
        Self {
            item_index,
            content_hash,
            offset,
            len,
            preprocessed,
        }
    }

    pub fn mrope_pos_advance(&self) -> i32 {
        self.preprocessed.mrope_pos_advance
    }
}

/// Prompt + multimodal token layout produced by multimodal prompt assembly (#241, #244).
#[derive(Debug, Clone)]
pub struct MmPromptLayout {
    pub token_ids: Vec<u32>,
    pub mm_inputs: Vec<Arc<MmItemSpec>>,
    pub mrope_positions: Vec<[i32; 3]>,
    pub mrope_position_delta: i32,
}

/// Build full-sequence 3D `(t, h, w)` M-RoPE positions for interleaved text and image spans,
/// returning `(positions_3d, mrope_position_delta)` compatible with `RopeConfig::apply_rope_cpu_f32` (#241).
pub fn build_interleaved_mrope_positions<T: Borrow<MmItemSpec>>(
    total_prompt_tokens: usize,
    mm_items: &[T],
) -> (Vec<[i32; 3]>, i32) {
    let mut positions = Vec::with_capacity(total_prompt_tokens);
    let mut sorted: Vec<&MmItemSpec> = mm_items.iter().map(Borrow::borrow).collect();
    sorted.sort_by_key(|m| m.offset);

    let mut tok_idx = 0usize;
    let mut cur_pos: i32 = 0;

    for item in sorted {
        let span_start = item.offset.min(total_prompt_tokens);
        while tok_idx < span_start {
            positions.push([cur_pos, cur_pos, cur_pos]);
            cur_pos += 1;
            tok_idx += 1;
        }
        let span_end = item.offset.saturating_add(item.len).min(total_prompt_tokens);
        let span_len = span_end.saturating_sub(tok_idx);
        for local_idx in 0..span_len {
            let [dt, dh, dw] = item
                .preprocessed
                .local_mrope_coords
                .get(local_idx)
                .copied()
                .unwrap_or([0, 0, local_idx as i32]);
            positions.push([cur_pos + dt, cur_pos + dh, cur_pos + dw]);
        }
        tok_idx = span_end;
        if span_len > 0 {
            cur_pos += item.mrope_pos_advance();
        }
    }

    while tok_idx < total_prompt_tokens {
        positions.push([cur_pos, cur_pos, cur_pos]);
        cur_pos += 1;
        tok_idx += 1;
    }

    let delta = cur_pos - (total_prompt_tokens as i32);
    (positions, delta)
}

/// Cache key for `MmEncoderCache` (#245).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MmCacheKey {
    pub image_sha256: [u8; 32],
    pub preprocess_config_hash: [u8; 32],
}

impl MmCacheKey {
    pub fn from_preprocessed(pre: &PreprocessedImage) -> Self {
        Self {
            image_sha256: pre.raw_sha256,
            preprocess_config_hash: pre.preprocess_config_hash,
        }
    }
}

/// Opaque encoded VisionTower artifact container for M5.5 GPU caching (#239, #245).
#[derive(Debug)]
pub struct MmEncodedArtifact {
    pub num_tokens: usize,
    pub hidden_size: usize,
    pub device_payload: Arc<dyn Any + Send + Sync>,
}

/// Cached multimodal entry storing preprocessed CPU tiles + optional encoded artifact (#245).
#[derive(Debug, Clone)]
pub struct MmCachedEntry {
    pub preprocessed: Arc<PreprocessedImage>,
    pub encoded: Option<Arc<MmEncodedArtifact>>,
    pub byte_size: usize,
}

/// Cache telemetry for `MmEncoderCache` (#245).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MmCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub bytes_used: usize,
}

/// SHA-256 keyed bounded LRU cache for preprocessed images and VisionTower embeddings (#245).
pub struct MmEncoderCache {
    max_entries: usize,
    max_bytes: usize,
    tick: u64,
    bytes_used: usize,
    entries: HashMap<MmCacheKey, (u64, Arc<MmCachedEntry>)>,
    lru_queue: VecDeque<(MmCacheKey, u64)>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl Default for MmEncoderCache {
    fn default() -> Self {
        Self::new(256, 512 * 1024 * 1024)
    }
}

impl MmEncoderCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
            tick: 0,
            bytes_used: 0,
            entries: HashMap::new(),
            lru_queue: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn stats(&self) -> MmCacheStats {
        MmCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.entries.len(),
            bytes_used: self.bytes_used,
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru_queue.clear();
        self.bytes_used = 0;
    }

    fn maybe_compact_queue(&mut self) {
        if self.lru_queue.len() <= self.entries.len().saturating_mul(4).max(64) {
            return;
        }
        let entries = &self.entries;
        self.lru_queue
            .retain(|(k, t)| entries.get(k).is_some_and(|(cur_t, _)| *cur_t == *t));
    }

    fn evict_one(&mut self) -> bool {
        while let Some((key, tick)) = self.lru_queue.pop_front() {
            let is_live = self
                .entries
                .get(&key)
                .is_some_and(|(cur_tick, _)| *cur_tick == tick);
            if is_live {
                if let Some((_, removed)) = self.entries.remove(&key) {
                    self.bytes_used = self.bytes_used.saturating_sub(removed.byte_size);
                    self.evictions += 1;
                    return true;
                }
            }
        }
        false
    }

    pub fn get(&mut self, key: &MmCacheKey) -> Option<Arc<MmCachedEntry>> {
        if let Some((cur_tick, entry)) = self.entries.get_mut(key) {
            self.tick += 1;
            *cur_tick = self.tick;
            let cloned = entry.clone();
            self.lru_queue.push_back((*key, self.tick));
            self.hits += 1;
            self.maybe_compact_queue();
            Some(cloned)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert_preprocessed(
        &mut self,
        preprocessed: Arc<PreprocessedImage>,
        encoded: Option<Arc<MmEncodedArtifact>>,
    ) -> Arc<MmCachedEntry> {
        let key = MmCacheKey::from_preprocessed(&preprocessed);
        let extra_bytes = encoded
            .as_ref()
            .map_or(0, |e| e.num_tokens * e.hidden_size * 2);
        let byte_size = preprocessed.byte_size().saturating_add(extra_bytes);
        let entry = Arc::new(MmCachedEntry {
            preprocessed,
            encoded,
            byte_size,
        });

        if byte_size > self.max_bytes {
            return entry;
        }

        if let Some((_, prev)) = self.entries.remove(&key) {
            self.bytes_used = self.bytes_used.saturating_sub(prev.byte_size);
        }

        while (self.entries.len() >= self.max_entries
            || self.bytes_used.saturating_add(byte_size) > self.max_bytes)
            && !self.entries.is_empty()
        {
            if !self.evict_one() {
                break;
            }
        }

        self.tick += 1;
        self.bytes_used = self.bytes_used.saturating_add(byte_size);
        self.entries.insert(key, (self.tick, entry.clone()));
        self.lru_queue.push_back((key, self.tick));
        self.maybe_compact_queue();
        entry
    }

    /// Configured byte budget for `MmEncoderCache` (#97, #245).
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Attach or update the GPU-encoded `MmEncodedArtifact` for an already-preprocessed entry (#245).
    pub fn attach_encoded(
        &mut self,
        key: &MmCacheKey,
        preprocessed: Arc<PreprocessedImage>,
        encoded: Arc<MmEncodedArtifact>,
    ) -> Arc<MmCachedEntry> {
        let pre_ref = if let Some((_, existing)) = self.entries.get(key) {
            existing.preprocessed.clone()
        } else {
            preprocessed
        };
        let extra_bytes = encoded.num_tokens.saturating_mul(encoded.hidden_size).saturating_mul(2);
        let byte_size = pre_ref.byte_size().saturating_add(extra_bytes);
        let entry = Arc::new(MmCachedEntry {
            preprocessed: pre_ref,
            encoded: Some(encoded),
            byte_size,
        });

        if byte_size > self.max_bytes {
            return entry;
        }

        if let Some((_, prev)) = self.entries.remove(key) {
            self.bytes_used = self.bytes_used.saturating_sub(prev.byte_size);
        }

        while (self.entries.len() >= self.max_entries
            || self.bytes_used.saturating_add(byte_size) > self.max_bytes)
            && !self.entries.is_empty()
        {
            if !self.evict_one() {
                break;
            }
        }

        self.tick += 1;
        self.bytes_used = self.bytes_used.saturating_add(byte_size);
        self.entries.insert(*key, (self.tick, entry.clone()));
        self.lru_queue.push_back((*key, self.tick));
        self.maybe_compact_queue();
        entry
    }

    /// Look up `(raw_sha256, cfg_hash)` in cache, preprocessing on miss and storing result (#245).
    pub fn get_or_preprocess(
        &mut self,
        raw_bytes: &[u8],
        img: &DynamicImage,
        cfg: &VisionConfig,
    ) -> Result<Arc<MmCachedEntry>, EngineError> {
        let key = MmCacheKey {
            image_sha256: sha256_bytes(raw_bytes),
            preprocess_config_hash: cfg.preprocess_config_hash(),
        };
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let pre = Arc::new(preprocess_image(raw_bytes, img, cfg)?);
        Ok(self.insert_preprocessed(pre, None))
    }
}

pub type SharedMmEncoderCache = Arc<Mutex<MmEncoderCache>>;

pub fn new_shared_mm_encoder_cache() -> SharedMmEncoderCache {
    Arc::new(Mutex::new(MmEncoderCache::default()))
}

pub fn new_shared_mm_encoder_cache_with_budget(
    max_entries: usize,
    max_bytes: usize,
) -> SharedMmEncoderCache {
    Arc::new(Mutex::new(MmEncoderCache::new(max_entries, max_bytes)))
}

// ============================================================================
// GPU VisionTower Weights, Scratch & Forward (#239, #241, #245)
// ============================================================================

#[cfg(feature = "native")]
pub use gpu_vision::{
    MultiModalProjectorWeights, VisionBlockWeights, VisionScratch, VisionTower, VisionTowerWeights,
};

#[cfg(feature = "native")]
mod gpu_vision {
    use super::*;
    use crate::inkling_engine::ffi::KernelLibrary;
    use crate::inkling_engine::runner::DeviceBuf;
    use crate::inkling_engine::safetensors_loader::{
        AsyncWeightUploader, UnifiedWeightReader, WeightDtype,
    };
    use std::ffi::c_void;

    const EPILOGUE_NONE: i32 = 0;
    const EPILOGUE_BIAS: i32 = 1;
    const ACT_NONE: i32 = 0;
    const ACT_GELU_TANH: i32 = 1;
    const ACT_GELU_EXACT: i32 = 2;
    const ACT_SILU: i32 = 3;

    fn vision_act_kind(act: &str) -> i32 {
        match act.trim().to_ascii_lowercase().as_str() {
            "" | "gelu_pytorch_tanh" | "gelu_tanh" | "gelu_new" | "gelu_fast" => ACT_GELU_TANH,
            "gelu" | "gelu_exact" => ACT_GELU_EXACT,
            "silu" | "swish" => ACT_SILU,
            "none" | "identity" | "linear" => ACT_NONE,
            _ => ACT_GELU_TANH,
        }
    }

    fn convert_to_bf16_bytes(dtype: WeightDtype, raw: &[u8]) -> Result<Vec<u8>, String> {
        match dtype {
            WeightDtype::BF16 => Ok(raw.to_vec()),
            WeightDtype::F32 => {
                if raw.len() % 4 != 0 {
                    return Err(format!("invalid F32 tensor byte length {}", raw.len()));
                }
                let mut out = Vec::with_capacity(raw.len() / 2);
                for chunk in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
                }
                Ok(out)
            }
            WeightDtype::F16 => {
                if raw.len() % 2 != 0 {
                    return Err(format!("invalid F16 tensor byte length {}", raw.len()));
                }
                let mut out = Vec::with_capacity(raw.len());
                for chunk in raw.chunks_exact(2) {
                    let h = half::f16::from_le_bytes([chunk[0], chunk[1]]);
                    out.extend_from_slice(&half::bf16::from_f32(h.to_f32()).to_le_bytes());
                }
                Ok(out)
            }
            other => Err(format!("unsupported vision weight dtype {:?}", other)),
        }
    }

    fn read_bf16_host_bytes(reader: &UnifiedWeightReader, name: &str) -> Result<Vec<u8>, String> {
        let meta = reader
            .tensor_meta(name)
            .ok_or_else(|| format!("vision tensor not found: {}", name))?;
        let data = reader
            .tensor_bytes(name)
            .map_err(|e| format!("read vision tensor {}: {}", name, e))?;
        convert_to_bf16_bytes(meta.dtype, data.as_slice())
    }

    fn upload_bf16_tensor(
        reader: &UnifiedWeightReader,
        lib: &Arc<KernelLibrary>,
        uploader: &mut AsyncWeightUploader,
        name: &str,
    ) -> Result<DeviceBuf, String> {
        let meta = reader
            .tensor_meta(name)
            .ok_or_else(|| format!("vision tensor not found: {}", name))?;
        if meta.dtype == WeightDtype::BF16 {
            let data = reader
                .tensor_bytes(name)
                .map_err(|e| format!("read vision tensor {}: {}", name, e))?;
            let mut buf = DeviceBuf::alloc(lib.clone(), data.len())?;
            uploader.upload_slice(buf.as_mut_ptr(), data.as_slice())?;
            return Ok(buf);
        }
        let bf16 = read_bf16_host_bytes(reader, name)?;
        let mut buf = DeviceBuf::alloc(lib.clone(), bf16.len())?;
        uploader.upload_slice(buf.as_mut_ptr(), &bf16)?;
        Ok(buf)
    }

    fn upload_bf16_bytes(
        lib: &Arc<KernelLibrary>,
        uploader: &mut AsyncWeightUploader,
        bf16: &[u8],
    ) -> Result<DeviceBuf, String> {
        let mut buf = DeviceBuf::alloc(lib.clone(), bf16.len())?;
        uploader.upload_slice(buf.as_mut_ptr(), bf16)?;
        Ok(buf)
    }

    fn find_first_tensor(reader: &UnifiedWeightReader, candidates: &[String]) -> Option<String> {
        candidates
            .iter()
            .find(|c| reader.contains_tensor(c))
            .cloned()
    }

    fn load_opt_pair(
        reader: &UnifiedWeightReader,
        lib: &Arc<KernelLibrary>,
        uploader: &mut AsyncWeightUploader,
        weight_candidates: &[String],
    ) -> Result<(Option<DeviceBuf>, Option<DeviceBuf>), String> {
        let Some(wk) = find_first_tensor(reader, weight_candidates) else {
            return Ok((None, None));
        };
        let w = upload_bf16_tensor(reader, lib, uploader, &wk)?;
        let bk = wk.strip_suffix(".weight").map(|p| format!("{}.bias", p));
        let b = match bk {
            Some(ref bname) if reader.contains_tensor(bname) => {
                Some(upload_bf16_tensor(reader, lib, uploader, bname)?)
            }
            _ => None,
        };
        Ok((Some(w), b))
    }

    fn scale_bf16_rows_by_gamma(
        weight_bf16: &[u8],
        gamma_bf16: &[u8],
        out_rows: usize,
        in_cols: usize,
    ) -> Result<Vec<u8>, String> {
        if gamma_bf16.len() != out_rows * 2 {
            return Err(format!(
                "layerscale gamma byte len {} != expected {} ({} * 2)",
                gamma_bf16.len(),
                out_rows * 2,
                out_rows
            ));
        }
        if weight_bf16.len() != out_rows * in_cols * 2 {
            return Err(format!(
                "weight byte len {} != expected {} ({} * {} * 2)",
                weight_bf16.len(),
                out_rows * in_cols * 2,
                out_rows,
                in_cols
            ));
        }
        let mut gammas = Vec::with_capacity(out_rows);
        for g_chunk in gamma_bf16.chunks_exact(2) {
            gammas.push(half::bf16::from_le_bytes([g_chunk[0], g_chunk[1]]).to_f32());
        }
        let mut out = Vec::with_capacity(weight_bf16.len());
        for (row_idx, row_bytes) in weight_bf16.chunks_exact(in_cols * 2).enumerate() {
            let g = gammas[row_idx];
            for w_chunk in row_bytes.chunks_exact(2) {
                let w = half::bf16::from_le_bytes([w_chunk[0], w_chunk[1]]).to_f32();
                out.extend_from_slice(&half::bf16::from_f32(w * g).to_le_bytes());
            }
        }
        Ok(out)
    }

    fn load_req_pair(
        reader: &UnifiedWeightReader,
        lib: &Arc<KernelLibrary>,
        uploader: &mut AsyncWeightUploader,
        weight_candidates: &[String],
        desc: &str,
    ) -> Result<(DeviceBuf, Option<DeviceBuf>, String), String> {
        load_req_pair_with_layerscale(reader, lib, uploader, weight_candidates, &[], desc)
    }

    fn load_req_pair_with_layerscale(
        reader: &UnifiedWeightReader,
        lib: &Arc<KernelLibrary>,
        uploader: &mut AsyncWeightUploader,
        weight_candidates: &[String],
        ls_gamma_candidates: &[String],
        desc: &str,
    ) -> Result<(DeviceBuf, Option<DeviceBuf>, String), String> {
        let wk = find_first_tensor(reader, weight_candidates).ok_or_else(|| {
            format!(
                "missing required vision tensor for {} (tried: {})",
                desc,
                weight_candidates.join(", ")
            )
        })?;
        let bk = wk.strip_suffix(".weight").map(|p| format!("{}.bias", p));
        let gk = find_first_tensor(reader, ls_gamma_candidates);
        if let Some(ref gamma_key) = gk {
            let meta = reader
                .tensor_meta(&wk)
                .ok_or_else(|| format!("missing tensor meta for {}", wk))?;
            let out_rows = meta.shape.first().copied().unwrap_or(0);
            let in_cols: usize = meta.shape.iter().skip(1).product::<usize>().max(1);
            let gamma_bf16 = read_bf16_host_bytes(reader, gamma_key)?;
            let w_bf16 = read_bf16_host_bytes(reader, &wk)?;
            let scaled_w = scale_bf16_rows_by_gamma(&w_bf16, &gamma_bf16, out_rows, in_cols)?;
            let w = upload_bf16_bytes(lib, uploader, &scaled_w)?;
            let b = match bk {
                Some(ref bname) if reader.contains_tensor(bname) => {
                    let b_bf16 = read_bf16_host_bytes(reader, bname)?;
                    let scaled_b = scale_bf16_rows_by_gamma(&b_bf16, &gamma_bf16, out_rows, 1)?;
                    Some(upload_bf16_bytes(lib, uploader, &scaled_b)?)
                }
                _ => None,
            };
            return Ok((w, b, wk));
        }

        let w = upload_bf16_tensor(reader, lib, uploader, &wk)?;
        let b = match bk {
            Some(ref bname) if reader.contains_tensor(bname) => {
                Some(upload_bf16_tensor(reader, lib, uploader, bname)?)
            }
            _ => None,
        };
        Ok((w, b, wk))
    }

    pub struct VisionBlockWeights {
        pub ln1_w: DeviceBuf,
        pub ln1_b: Option<DeviceBuf>,
        pub qkv_w: DeviceBuf,
        pub qkv_b: Option<DeviceBuf>,
        pub out_proj_w: DeviceBuf,
        pub out_proj_b: Option<DeviceBuf>,
        pub ln2_w: DeviceBuf,
        pub ln2_b: Option<DeviceBuf>,
        pub fc1_w: DeviceBuf,
        pub fc1_b: Option<DeviceBuf>,
        pub fc2_w: DeviceBuf,
        pub fc2_b: Option<DeviceBuf>,
    }

    impl VisionBlockWeights {
        pub fn total_bytes(&self) -> usize {
            self.ln1_w.bytes
                + self.ln1_b.as_ref().map_or(0, |b| b.bytes)
                + self.qkv_w.bytes
                + self.qkv_b.as_ref().map_or(0, |b| b.bytes)
                + self.out_proj_w.bytes
                + self.out_proj_b.as_ref().map_or(0, |b| b.bytes)
                + self.ln2_w.bytes
                + self.ln2_b.as_ref().map_or(0, |b| b.bytes)
                + self.fc1_w.bytes
                + self.fc1_b.as_ref().map_or(0, |b| b.bytes)
                + self.fc2_w.bytes
                + self.fc2_b.as_ref().map_or(0, |b| b.bytes)
        }
    }

    pub struct MultiModalProjectorWeights {
        pub pre_norm_w: Option<DeviceBuf>,
        pub pre_norm_b: Option<DeviceBuf>,
        pub linear_1_w: DeviceBuf,
        pub linear_1_b: Option<DeviceBuf>,
        pub linear_2_w: Option<DeviceBuf>,
        pub linear_2_b: Option<DeviceBuf>,
        pub in_features: usize,
        pub inter_features: usize,
        pub out_features: usize,
    }

    impl MultiModalProjectorWeights {
        pub fn total_bytes(&self) -> usize {
            self.pre_norm_w.as_ref().map_or(0, |b| b.bytes)
                + self.pre_norm_b.as_ref().map_or(0, |b| b.bytes)
                + self.linear_1_w.bytes
                + self.linear_1_b.as_ref().map_or(0, |b| b.bytes)
                + self.linear_2_w.as_ref().map_or(0, |b| b.bytes)
                + self.linear_2_b.as_ref().map_or(0, |b| b.bytes)
        }
    }

    pub struct VisionTowerWeights {
        pub cfg: VisionConfig,
        pub pos_grid_h: usize,
        pub pos_grid_w: usize,
        pub has_class_token: bool,
        pub patch_embed_w: DeviceBuf,
        pub patch_embed_b: Option<DeviceBuf>,
        pub pos_embed_w: Option<DeviceBuf>,
        pub cls_embed_plus_pos: Option<DeviceBuf>,
        pub pre_layernorm_w: Option<DeviceBuf>,
        pub pre_layernorm_b: Option<DeviceBuf>,
        pub post_layernorm_w: Option<DeviceBuf>,
        pub post_layernorm_b: Option<DeviceBuf>,
        pub layers: Vec<VisionBlockWeights>,
        pub projector: MultiModalProjectorWeights,
        pub total_weight_bytes: usize,
    }

    impl VisionTowerWeights {
        /// Optionally load `VisionTower` + `multi_modal_projector` weights from `UnifiedWeightReader`.
        /// Returns `Ok(None)` cleanly on text-only checkpoints without vision tensors; returns `Err`
        /// on partial/corrupt vision checkpoints (#239).
        pub fn load_opt(
            reader: &UnifiedWeightReader,
            lib: &Arc<KernelLibrary>,
            uploader: &mut AsyncWeightUploader,
            vis_cfg: &VisionConfig,
            llm_hidden_size: usize,
        ) -> Result<Option<Self>, String> {
            let names = reader.tensor_names();
            let vt_prefix = [
                "model.vision_tower",
                "vision_tower",
                "model.visual",
                "visual",
            ]
            .into_iter()
            .find(|pfx| {
                let dot = format!("{}.", pfx);
                names.iter().any(|n| n.starts_with(&dot))
            });
            let proj_prefix = [
                "model.multi_modal_projector",
                "multi_modal_projector",
                "model.mm_projector",
                "mm_projector",
            ]
            .into_iter()
            .find(|pfx| {
                let dot = format!("{}.", pfx);
                names.iter().any(|n| n.starts_with(&dot))
            })
            .or_else(|| {
                vt_prefix.filter(|vt| {
                    let p_in = format!("{}.proj_in.weight", vt);
                    let p_out = format!("{}.proj_out.weight", vt);
                    names.iter().any(|n| n == &p_in || n == &p_out)
                })
            });

            if vt_prefix.is_none() && proj_prefix.is_none() {
                return Ok(None);
            }
            let vt = vt_prefix.ok_or_else(|| {
                "corrupt multimodal checkpoint: found projector weights without vision_tower weights"
                    .to_string()
            })?;
            let proj = proj_prefix.ok_or_else(|| {
                "corrupt multimodal checkpoint: found vision_tower weights without multi_modal_projector weights"
                    .to_string()
            })?;
            let vt_backbone = if names
                .iter()
                .any(|n| n.starts_with(&format!("{}.backbone.", vt)))
            {
                format!("{}.backbone", vt)
            } else {
                vt.to_string()
            };

            let (patch_embed_w, patch_embed_b, patch_key) = load_req_pair(
                reader,
                lib,
                uploader,
                &[
                    format!("{}.embeddings.patch_embedding.weight", vt_backbone),
                    format!("{}.patch_embed.proj.weight", vt_backbone),
                    format!("{}.patch_embedding.weight", vt_backbone),
                    format!("{}.embeddings.patch_embed.weight", vt_backbone),
                    format!("{}.embeddings.patch_embedding.weight", vt),
                    format!("{}.patch_embed.proj.weight", vt),
                    format!("{}.patch_embedding.weight", vt),
                    format!("{}.embeddings.patch_embed.weight", vt),
                ],
                "vision_tower.patch_embedding",
            )?;
            let patch_meta = reader
                .tensor_meta(&patch_key)
                .ok_or_else(|| format!("missing tensor meta for {}", patch_key))?;
            let vis_h = patch_meta.shape.first().copied().unwrap_or(vis_cfg.hidden_size);
            if vis_h == 0 || (vis_cfg.hidden_size > 0 && vis_h != vis_cfg.hidden_size) {
                return Err(format!(
                    "vision patch_embedding out_channels {} != vision_config.hidden_size {}",
                    vis_h, vis_cfg.hidden_size
                ));
            }
            let patch_in: usize = patch_meta.shape.iter().skip(1).product();
            let expected_patch_in = vis_cfg.num_channels * vis_cfg.patch_size * vis_cfg.patch_size;
            if patch_in != expected_patch_in {
                return Err(format!(
                    "vision patch_embedding input dim {} != C*P*P ({})",
                    patch_in, expected_patch_in
                ));
            }

            let (base_gh, base_gw) = vis_cfg.patch_grid_per_tile();
            let mut pos_grid_h = base_gh;
            let mut pos_grid_w = base_gw;
            let mut has_class_token = false;
            let pos_key = find_first_tensor(
                reader,
                &[
                    format!("{}.embeddings.position_embedding.weight", vt_backbone),
                    format!("{}.embeddings.position_embedding", vt_backbone),
                    format!("{}.pos_embed", vt_backbone),
                    format!("{}.position_embedding.weight", vt_backbone),
                    format!("{}.position_embedding", vt_backbone),
                    format!("{}.embeddings.position_embedding.weight", vt),
                    format!("{}.embeddings.position_embedding", vt),
                    format!("{}.pos_embed", vt),
                    format!("{}.position_embedding.weight", vt),
                ],
            );
            let pos_embed_w = if let Some(ref pk) = pos_key {
                let meta = reader
                    .tensor_meta(pk)
                    .ok_or_else(|| format!("missing tensor meta for {}", pk))?;
                let raw_bf16 = read_bf16_host_bytes(reader, pk)?;
                let (n_pos, pos_h) = match meta.shape.as_slice() {
                    [n, h] => (*n, *h),
                    [1, n, h] => (*n, *h),
                    [b, _, _] => {
                        return Err(format!(
                            "vision position_embedding 3D shape {:?} must have leading singleton dim 1 (batch={})",
                            meta.shape, b
                        ));
                    }
                    _ => {
                        return Err(format!(
                            "vision position_embedding unsupported shape {:?}",
                            meta.shape
                        ));
                    }
                };
                if pos_h != vis_h {
                    return Err(format!(
                        "vision position_embedding hidden_size {} != {}",
                        pos_h, vis_h
                    ));
                }
                if n_pos == base_gh * base_gw {
                    Some(upload_bf16_bytes(lib, uploader, &raw_bf16)?)
                } else if n_pos == base_gh * base_gw + 1 {
                    has_class_token = true;
                    let row_bytes = vis_h * 2;
                    Some(upload_bf16_bytes(lib, uploader, &raw_bf16[row_bytes..])?)
                } else {
                    let g_exact = (n_pos as f64).sqrt().round() as usize;
                    let g_cls = (n_pos.saturating_sub(1) as f64).sqrt().round() as usize;
                    if g_exact > 0 && g_exact * g_exact == n_pos {
                        pos_grid_h = g_exact;
                        pos_grid_w = g_exact;
                        Some(upload_bf16_bytes(lib, uploader, &raw_bf16)?)
                    } else if g_cls > 0 && g_cls * g_cls + 1 == n_pos {
                        has_class_token = true;
                        pos_grid_h = g_cls;
                        pos_grid_w = g_cls;
                        let row_bytes = vis_h * 2;
                        Some(upload_bf16_bytes(lib, uploader, &raw_bf16[row_bytes..])?)
                    } else {
                        return Err(format!(
                            "vision position_embedding rows {} do not match square grid or base {}x{}",
                            n_pos, base_gh, base_gw
                        ));
                    }
                }
            } else {
                None
            };

            let cls_key = find_first_tensor(
                reader,
                &[
                    format!("{}.embeddings.class_embedding", vt_backbone),
                    format!("{}.embeddings.class_embedding.weight", vt_backbone),
                    format!("{}.class_embedding", vt_backbone),
                    format!("{}.embeddings.class_embedding", vt),
                    format!("{}.embeddings.class_embedding.weight", vt),
                ],
            );
            let cls_pos_key = find_first_tensor(
                reader,
                &[
                    format!("{}.embeddings.cls_position_embedding", vt_backbone),
                    format!("{}.embeddings.cls_position_embedding.weight", vt_backbone),
                    format!("{}.cls_position_embedding", vt_backbone),
                    format!("{}.embeddings.cls_position_embedding", vt),
                    format!("{}.embeddings.cls_position_embedding.weight", vt),
                ],
            );
            let cls_embed_plus_pos = if let Some(ref ck) = cls_key {
                let cls_raw = read_bf16_host_bytes(reader, ck)?;
                if cls_raw.len() != vis_h * 2 {
                    return Err(format!(
                        "vision class_embedding bytes {} != vis_H*2 ({})",
                        cls_raw.len(),
                        vis_h * 2
                    ));
                }
                let combined = if let Some(ref cpk) = cls_pos_key {
                    let pos_raw = read_bf16_host_bytes(reader, cpk)?;
                    if pos_raw.len() != vis_h * 2 {
                        return Err(format!(
                            "vision cls_position_embedding bytes {} != vis_H*2 ({})",
                            pos_raw.len(),
                            vis_h * 2
                        ));
                    }
                    let mut out = Vec::with_capacity(vis_h * 2);
                    for i in 0..vis_h {
                        let a = half::bf16::from_le_bytes([cls_raw[2 * i], cls_raw[2 * i + 1]]).to_f32();
                        let b = half::bf16::from_le_bytes([pos_raw[2 * i], pos_raw[2 * i + 1]]).to_f32();
                        out.extend_from_slice(&half::bf16::from_f32(a + b).to_le_bytes());
                    }
                    out
                } else {
                    cls_raw
                };
                has_class_token = true;
                Some(upload_bf16_bytes(lib, uploader, &combined)?)
            } else {
                None
            };

            let (pre_layernorm_w, pre_layernorm_b) = load_opt_pair(
                reader,
                lib,
                uploader,
                &[
                    format!("{}.pre_layrnorm.weight", vt_backbone),
                    format!("{}.pre_layernorm.weight", vt_backbone),
                    format!("{}.ln_pre.weight", vt_backbone),
                    format!("{}.pre_layrnorm.weight", vt),
                    format!("{}.pre_layernorm.weight", vt),
                    format!("{}.ln_pre.weight", vt),
                ],
            )?;
            let (post_layernorm_w, post_layernorm_b) = load_opt_pair(
                reader,
                lib,
                uploader,
                &[
                    format!("{}.post_layernorm.weight", vt_backbone),
                    format!("{}.layernorm.weight", vt_backbone),
                    format!("{}.norm.weight", vt_backbone),
                    format!("{}.ln_post.weight", vt_backbone),
                    format!("{}.post_layernorm.weight", vt),
                    format!("{}.layernorm.weight", vt),
                    format!("{}.norm.weight", vt),
                    format!("{}.ln_post.weight", vt),
                ],
            )?;

            let layer_container = if names
                .iter()
                .any(|n| n.starts_with(&format!("{}.encoder.layers.", vt_backbone)))
            {
                format!("{}.encoder.layers", vt_backbone)
            } else if names
                .iter()
                .any(|n| n.starts_with(&format!("{}.blocks.", vt_backbone)))
            {
                format!("{}.blocks", vt_backbone)
            } else if names
                .iter()
                .any(|n| n.starts_with(&format!("{}.layers.", vt_backbone)))
            {
                format!("{}.layers", vt_backbone)
            } else if names
                .iter()
                .any(|n| n.starts_with(&format!("{}.encoder.layers.", vt)))
            {
                format!("{}.encoder.layers", vt)
            } else if names.iter().any(|n| n.starts_with(&format!("{}.blocks.", vt))) {
                format!("{}.blocks", vt)
            } else {
                format!("{}.layers", vt)
            };

            let mut layers = Vec::with_capacity(vis_cfg.num_hidden_layers);
            for i in 0..vis_cfg.num_hidden_layers {
                let lp = format!("{}.{}", layer_container, i);
                let (ln1_w, ln1_b, _) = load_req_pair(
                    reader,
                    lib,
                    uploader,
                    &[
                        format!("{}.layer_norm1.weight", lp),
                        format!("{}.input_layernorm.weight", lp),
                        format!("{}.norm1.weight", lp),
                        format!("{}.ln_1.weight", lp),
                    ],
                    &format!("vision layer {} ln1", i),
                )?;

                let (qkv_w, qkv_b) = if let Some(qkv_wk) = find_first_tensor(
                    reader,
                    &[
                        format!("{}.self_attn.qkv.weight", lp),
                        format!("{}.self_attn.qkv_proj.weight", lp),
                        format!("{}.attn.qkv.weight", lp),
                        format!("{}.attn.qkv_proj.weight", lp),
                    ],
                ) {
                    let w = upload_bf16_tensor(reader, lib, uploader, &qkv_wk)?;
                    let bk = qkv_wk.strip_suffix(".weight").map(|p| format!("{}.bias", p));
                    let b = match bk {
                        Some(ref bname) if reader.contains_tensor(bname) => {
                            Some(upload_bf16_tensor(reader, lib, uploader, bname)?)
                        }
                        _ => None,
                    };
                    (w, b)
                } else {
                    let attn_pfx = if reader.contains_tensor(&format!("{}.self_attn.q_proj.weight", lp)) {
                        format!("{}.self_attn", lp)
                    } else {
                        format!("{}.attn", lp)
                    };
                    let qw = read_bf16_host_bytes(reader, &format!("{}.q_proj.weight", attn_pfx))?;
                    let kw = read_bf16_host_bytes(reader, &format!("{}.k_proj.weight", attn_pfx))?;
                    let vw = read_bf16_host_bytes(reader, &format!("{}.v_proj.weight", attn_pfx))?;
                    let mut cat_w = Vec::with_capacity(qw.len() + kw.len() + vw.len());
                    cat_w.extend_from_slice(&qw);
                    cat_w.extend_from_slice(&kw);
                    cat_w.extend_from_slice(&vw);
                    let w = upload_bf16_bytes(lib, uploader, &cat_w)?;

                    let qb_k = format!("{}.q_proj.bias", attn_pfx);
                    let kb_k = format!("{}.k_proj.bias", attn_pfx);
                    let vb_k = format!("{}.v_proj.bias", attn_pfx);
                    let has_any_b = reader.contains_tensor(&qb_k)
                        || reader.contains_tensor(&kb_k)
                        || reader.contains_tensor(&vb_k);
                    let b = if has_any_b {
                        let b_len = vis_h * 2;
                        let qb = if reader.contains_tensor(&qb_k) {
                            read_bf16_host_bytes(reader, &qb_k)?
                        } else {
                            vec![0u8; b_len]
                        };
                        let kb = if reader.contains_tensor(&kb_k) {
                            read_bf16_host_bytes(reader, &kb_k)?
                        } else {
                            vec![0u8; b_len]
                        };
                        let vb = if reader.contains_tensor(&vb_k) {
                            read_bf16_host_bytes(reader, &vb_k)?
                        } else {
                            vec![0u8; b_len]
                        };
                        let mut cat_b = Vec::with_capacity(b_len * 3);
                        cat_b.extend_from_slice(&qb);
                        cat_b.extend_from_slice(&kb);
                        cat_b.extend_from_slice(&vb);
                        Some(upload_bf16_bytes(lib, uploader, &cat_b)?)
                    } else {
                        None
                    };
                    (w, b)
                };

                let (out_proj_w, out_proj_b, _) = load_req_pair_with_layerscale(
                    reader,
                    lib,
                    uploader,
                    &[
                        format!("{}.self_attn.out_proj.weight", lp),
                        format!("{}.self_attn.o_proj.weight", lp),
                        format!("{}.attn.proj.weight", lp),
                    ],
                    &[
                        format!("{}.ls_1.gamma", lp),
                        format!("{}.ls1.gamma", lp),
                    ],
                    &format!("vision layer {} out_proj", i),
                )?;
                let (ln2_w, ln2_b, _) = load_req_pair(
                    reader,
                    lib,
                    uploader,
                    &[
                        format!("{}.layer_norm2.weight", lp),
                        format!("{}.post_attention_layernorm.weight", lp),
                        format!("{}.norm2.weight", lp),
                        format!("{}.ln_2.weight", lp),
                    ],
                    &format!("vision layer {} ln2", i),
                )?;
                let (fc1_w, fc1_b, fc1_key) = load_req_pair(
                    reader,
                    lib,
                    uploader,
                    &[
                        format!("{}.mlp.fc1.weight", lp),
                        format!("{}.mlp.up_proj.weight", lp),
                        format!("{}.mlp.c_fc.weight", lp),
                    ],
                    &format!("vision layer {} mlp.fc1", i),
                )?;
                if vis_cfg.intermediate_size > 0 {
                    if let Some(fc1_meta) = reader.tensor_meta(&fc1_key) {
                        let fc1_out = fc1_meta.shape.first().copied().unwrap_or(0);
                        if fc1_out != vis_cfg.intermediate_size {
                            return Err(format!(
                                "vision layer {} mlp.fc1 out_features {} != vision_config.intermediate_size {}",
                                i, fc1_out, vis_cfg.intermediate_size
                            ));
                        }
                    }
                }
                let (fc2_w, fc2_b, _) = load_req_pair_with_layerscale(
                    reader,
                    lib,
                    uploader,
                    &[
                        format!("{}.mlp.fc2.weight", lp),
                        format!("{}.mlp.down_proj.weight", lp),
                        format!("{}.mlp.c_proj.weight", lp),
                    ],
                    &[
                        format!("{}.ls_2.gamma", lp),
                        format!("{}.ls2.gamma", lp),
                    ],
                    &format!("vision layer {} mlp.fc2", i),
                )?;

                layers.push(VisionBlockWeights {
                    ln1_w,
                    ln1_b,
                    qkv_w,
                    qkv_b,
                    out_proj_w,
                    out_proj_b,
                    ln2_w,
                    ln2_b,
                    fc1_w,
                    fc1_b,
                    fc2_w,
                    fc2_b,
                });
            }

            let (pre_norm_w, pre_norm_b) = load_opt_pair(
                reader,
                lib,
                uploader,
                &[
                    format!("{}.pre_norm.weight", proj),
                    format!("{}.norm.weight", proj),
                ],
            )?;
            let (linear_1_w, linear_1_b, l1_key) = load_req_pair(
                reader,
                lib,
                uploader,
                &[
                    format!("{}.linear_1.weight", proj),
                    format!("{}.fc1.weight", proj),
                    format!("{}.mlp.0.weight", proj),
                    format!("{}.0.weight", proj),
                    format!("{}.proj_in.weight", proj),
                ],
                "multi_modal_projector.linear_1",
            )?;
            let l1_meta = reader
                .tensor_meta(&l1_key)
                .ok_or_else(|| format!("missing tensor meta for {}", l1_key))?;
            let inter_features = l1_meta.shape.first().copied().unwrap_or(llm_hidden_size);
            let in_features = l1_meta.shape.get(1).copied().unwrap_or(0);
            let m = vis_cfg.spatial_merge_size.max(1);
            let expected_in = vis_h * m * m;
            if in_features != expected_in {
                return Err(format!(
                    "multi_modal_projector linear_1 in_features {} != vis_H*merge^2 ({})",
                    in_features, expected_in
                ));
            }

            let (linear_2_w, linear_2_b) = load_opt_pair(
                reader,
                lib,
                uploader,
                &[
                    format!("{}.linear_2.weight", proj),
                    format!("{}.fc2.weight", proj),
                    format!("{}.mlp.2.weight", proj),
                    format!("{}.2.weight", proj),
                    format!("{}.proj_out.weight", proj),
                ],
            )?;
            let out_features = if linear_2_w.is_some() {
                let l2_key = find_first_tensor(
                    reader,
                    &[
                        format!("{}.linear_2.weight", proj),
                        format!("{}.fc2.weight", proj),
                        format!("{}.mlp.2.weight", proj),
                        format!("{}.2.weight", proj),
                        format!("{}.proj_out.weight", proj),
                    ],
                )
                .unwrap();
                let l2_meta = reader
                    .tensor_meta(&l2_key)
                    .ok_or_else(|| format!("missing tensor meta for {}", l2_key))?;
                let out_f = l2_meta.shape.first().copied().unwrap_or(0);
                let in2_f = l2_meta.shape.get(1).copied().unwrap_or(0);
                if in2_f != inter_features {
                    return Err(format!(
                        "multi_modal_projector linear_2 in_features {} != linear_1 out_features {}",
                        in2_f, inter_features
                    ));
                }
                out_f
            } else {
                inter_features
            };
            if llm_hidden_size > 0 && out_features != llm_hidden_size {
                return Err(format!(
                    "multi_modal_projector out_features {} != text_config.hidden_size {}",
                    out_features, llm_hidden_size
                ));
            }

            let projector = MultiModalProjectorWeights {
                pre_norm_w,
                pre_norm_b,
                linear_1_w,
                linear_1_b,
                linear_2_w,
                linear_2_b,
                in_features,
                inter_features,
                out_features,
            };

            let mut total_weight_bytes = patch_embed_w.bytes
                + patch_embed_b.as_ref().map_or(0, |b| b.bytes)
                + pos_embed_w.as_ref().map_or(0, |b| b.bytes)
                + cls_embed_plus_pos.as_ref().map_or(0, |b| b.bytes)
                + pre_layernorm_w.as_ref().map_or(0, |b| b.bytes)
                + pre_layernorm_b.as_ref().map_or(0, |b| b.bytes)
                + post_layernorm_w.as_ref().map_or(0, |b| b.bytes)
                + post_layernorm_b.as_ref().map_or(0, |b| b.bytes)
                + projector.total_bytes();
            for l in &layers {
                total_weight_bytes += l.total_bytes();
            }

            Ok(Some(Self {
                cfg: vis_cfg.clone(),
                pos_grid_h,
                pos_grid_w,
                has_class_token,
                patch_embed_w,
                patch_embed_b,
                pos_embed_w,
                cls_embed_plus_pos,
                pre_layernorm_w,
                pre_layernorm_b,
                post_layernorm_w,
                post_layernorm_b,
                layers,
                projector,
                total_weight_bytes,
            }))
        }
    }

    pub struct VisionScratch {
        pub max_tiles: usize,
        pub d_pixel_values_f32: DeviceBuf,
        pub d_im2col_bf16: DeviceBuf,
        pub d_vis_x: DeviceBuf,
        pub d_vis_norm: DeviceBuf,
        pub d_vis_q: DeviceBuf,
        pub d_vis_k: DeviceBuf,
        pub d_vis_v: DeviceBuf,
        pub d_vis_attn_out: DeviceBuf,
        pub d_vis_proj_out: DeviceBuf,
        pub d_vis_ffn: DeviceBuf,
        pub d_vis_merged: DeviceBuf,
        pub d_proj_inter: DeviceBuf,
    }

    impl VisionScratch {
        pub fn alloc(lib: Arc<KernelLibrary>, vt: &VisionTowerWeights) -> Result<Self, String> {
            let cfg = &vt.cfg;
            let max_tiles = if cfg.model_type == "inkling2_vision" {
                1
            } else {
                cfg.max_num_tiles.max(1)
            };
            let (gh, gw) = cfg.patch_grid_per_tile();
            let (mh, mw) = cfg.merged_grid_per_tile();
            let n_patches = max_tiles * gh * gw;
            let n_vis = n_patches + if vt.cls_embed_plus_pos.is_some() { 1 } else { 0 };
            let n_merged = max_tiles * mh * mw;
            let vis_h = cfg.hidden_size.max(1);
            let vis_inter = cfg.intermediate_size.max(1);
            let k_patch = cfg.num_channels * cfg.patch_size * cfg.patch_size;
            let merge = cfg.spatial_merge_size.max(1);
            let merged_in_h = vis_h * merge * merge;
            let proj_inter = vt.projector.inter_features.max(1);

            Ok(Self {
                max_tiles,
                d_pixel_values_f32: DeviceBuf::alloc(
                    lib.clone(),
                    max_tiles * cfg.num_channels * cfg.image_size * cfg.image_size * 4,
                )?,
                d_im2col_bf16: DeviceBuf::alloc(lib.clone(), n_patches * k_patch * 2)?,
                d_vis_x: DeviceBuf::alloc(lib.clone(), n_vis * vis_h * 2)?,
                d_vis_norm: DeviceBuf::alloc(lib.clone(), n_vis * vis_h * 2)?,
                d_vis_q: DeviceBuf::alloc(lib.clone(), n_vis * vis_h * 2)?,
                d_vis_k: DeviceBuf::alloc(lib.clone(), n_vis * vis_h * 2)?,
                d_vis_v: DeviceBuf::alloc(lib.clone(), n_vis * vis_h * 2)?,
                d_vis_attn_out: DeviceBuf::alloc(lib.clone(), n_vis * vis_h * 2)?,
                d_vis_proj_out: DeviceBuf::alloc(lib.clone(), n_vis * vis_h * 2)?,
                d_vis_ffn: DeviceBuf::alloc(lib.clone(), n_vis * vis_inter * 2)?,
                d_vis_merged: DeviceBuf::alloc(lib.clone(), n_merged * merged_in_h * 2)?,
                d_proj_inter: DeviceBuf::alloc(lib, n_merged * proj_inter * 2)?,
            })
        }

        pub fn ensure_capacity(
            &mut self,
            lib: &Arc<KernelLibrary>,
            vt: &VisionTowerWeights,
            px_floats: usize,
            n_patches: usize,
            n_vis: usize,
            n_merged: usize,
        ) -> Result<(), String> {
            let cfg = &vt.cfg;
            let vis_h = cfg.hidden_size.max(1);
            let vis_inter = cfg.intermediate_size.max(1);
            let k_patch = cfg.num_channels * cfg.patch_size * cfg.patch_size;
            let merge = cfg.spatial_merge_size.max(1);
            let merged_in_h = vis_h * merge * merge;
            let proj_inter = vt.projector.inter_features.max(1);

            let ensure = |buf: &mut DeviceBuf, need: usize| -> Result<(), String> {
                if buf.bytes < need {
                    *buf = DeviceBuf::alloc(lib.clone(), need)?;
                }
                Ok(())
            };
            ensure(&mut self.d_pixel_values_f32, px_floats * 4)?;
            ensure(&mut self.d_im2col_bf16, n_patches * k_patch * 2)?;
            ensure(&mut self.d_vis_x, n_vis * vis_h * 2)?;
            ensure(&mut self.d_vis_norm, n_vis * vis_h * 2)?;
            ensure(&mut self.d_vis_q, n_vis * vis_h * 2)?;
            ensure(&mut self.d_vis_k, n_vis * vis_h * 2)?;
            ensure(&mut self.d_vis_v, n_vis * vis_h * 2)?;
            ensure(&mut self.d_vis_attn_out, n_vis * vis_h * 2)?;
            ensure(&mut self.d_vis_proj_out, n_vis * vis_h * 2)?;
            ensure(&mut self.d_vis_ffn, n_vis * vis_inter * 2)?;
            ensure(&mut self.d_vis_merged, n_merged * merged_in_h * 2)?;
            ensure(&mut self.d_proj_inter, n_merged * proj_inter * 2)?;
            Ok(())
        }

        pub fn total_bytes(&self) -> usize {
            self.d_pixel_values_f32.bytes
                + self.d_im2col_bf16.bytes
                + self.d_vis_x.bytes
                + self.d_vis_norm.bytes
                + self.d_vis_q.bytes
                + self.d_vis_k.bytes
                + self.d_vis_v.bytes
                + self.d_vis_attn_out.bytes
                + self.d_vis_proj_out.bytes
                + self.d_vis_ffn.bytes
                + self.d_vis_merged.bytes
                + self.d_proj_inter.bytes
        }
    }

    pub struct VisionTower;

    impl VisionTower {
        /// Encode a `PreprocessedImage` on GPU into an `MmEncodedArtifact` holding `[total_tokens, llm_H]` BF16 (`#239`).
        pub fn forward(
            weights: &VisionTowerWeights,
            scratch: &mut VisionScratch,
            lib: &Arc<KernelLibrary>,
            pre: &PreprocessedImage,
            stream: *mut c_void,
        ) -> Result<MmEncodedArtifact, String> {
            if pre.num_tiles == 0 || pre.total_tokens == 0 {
                return Err("cannot encode empty preprocessed image".into());
            }
            let cfg = &weights.cfg;
            let is_inkling2 = cfg.model_type == "inkling2_vision";
            let c_in = cfg.num_channels;
            let patch_sz = cfg.patch_size;
            let (img_h, img_w, gh, gw, mh, mw) = if is_inkling2 {
                let ih = pre.best_resolution[0];
                let iw = pre.best_resolution[1];
                if ih == 0 || iw == 0 || ih % patch_sz != 0 || iw % patch_sz != 0 {
                    return Err(format!(
                        "inkling2_vision padded resolution {}x{} must be a nonzero multiple of patch_size {}",
                        ih, iw, patch_sz
                    ));
                }
                let pgh = ih / patch_sz;
                let pgw = iw / patch_sz;
                (ih, iw, pgh, pgw, pre.merged_h, pre.merged_w)
            } else {
                let (pgh, pgw) = cfg.patch_grid_per_tile();
                let (mmh, mmw) = cfg.merged_grid_per_tile();
                (cfg.image_size, cfg.image_size, pgh, pgw, mmh, mmw)
            };
            let vis_h = cfg.hidden_size;
            let vis_inter = cfg.intermediate_size;
            let n_heads = cfg.num_attention_heads.max(1);
            let head_dim = vis_h / n_heads;
            if head_dim == 0 || head_dim * n_heads != vis_h {
                return Err(format!(
                    "vision hidden_size {} not divisible by num_attention_heads {}",
                    vis_h, n_heads
                ));
            }
            let llm_h = weights.projector.out_features;
            let tokens_per_tile = mh * mw;
            let expected_tokens = pre.num_tiles * tokens_per_tile;
            if pre.total_tokens != expected_tokens {
                return Err(format!(
                    "preprocessed image total_tokens {} != num_tiles({}) * tokens_per_tile({})",
                    pre.total_tokens, pre.num_tiles, tokens_per_tile
                ));
            }
            let expected_px = pre.num_tiles * c_in * img_h * img_w;
            if pre.pixel_values.len() != expected_px {
                return Err(format!(
                    "preprocessed pixel_values len {} != expected {}",
                    pre.pixel_values.len(),
                    expected_px
                ));
            }

            let mut out_buf = DeviceBuf::alloc(lib.clone(), pre.total_tokens * llm_h * 2)?;
            let eps = cfg.layer_norm_eps as f32;
            let act_kind = vision_act_kind(&cfg.hidden_act);
            let scale = 1.0f32 / (head_dim as f32).sqrt();
            let qkv_w_stride_bytes = vis_h * vis_h * 2;
            let qkv_b_stride_bytes = vis_h * 2;
            let px_per_tile = c_in * img_h * img_w;
            let use_cls = is_inkling2 && weights.cls_embed_plus_pos.is_some();
            let interp_mode = if is_inkling2 { 1 } else { 2 };
            let pixel_flags = if is_inkling2 { 3 } else { 1 }; // bit0=f32, bit1=HWC [P,P,C]

            let mut tile_off = 0usize;
            while tile_off < pre.num_tiles {
                let ct = if use_cls {
                    1
                } else {
                    (pre.num_tiles - tile_off).min(scratch.max_tiles)
                };
                let n_patches = ct * gh * gw;
                let n_vis = n_patches + if use_cls { 1 } else { 0 };
                let n_merged = ct * mh * mw;
                let px_start = tile_off * px_per_tile;
                let px_end = px_start + ct * px_per_tile;
                let out_byte_off = tile_off * tokens_per_tile * llm_h * 2;

                scratch.ensure_capacity(lib, weights, px_end - px_start, n_patches, n_vis, n_merged)?;

                unsafe {
                    lib.h2d_async(
                        scratch.d_pixel_values_f32.as_mut_ptr(),
                        pre.pixel_values[px_start..px_end].as_ptr() as *const c_void,
                        (px_end - px_start) * 4,
                        stream,
                    )?;

                    let patch_out_ptr = if let Some(ref cls_buf) = weights.cls_embed_plus_pos {
                        if use_cls {
                            let rc_cls = (lib.cuda_d2d)(
                                scratch.d_vis_x.as_mut_ptr(),
                                cls_buf.as_ptr(),
                                vis_h * 2,
                                stream,
                            );
                            if rc_cls != 0 {
                                return Err(format!("vision CLS token d2d failed rc={}", rc_cls));
                            }
                            (scratch.d_vis_x.as_mut_ptr() as *mut u8).add(vis_h * 2) as *mut c_void
                        } else {
                            scratch.d_vis_x.as_mut_ptr()
                        }
                    } else {
                        scratch.d_vis_x.as_mut_ptr()
                    };

                    lib.vision_patch_embed_bf16_ex(
                        scratch.d_pixel_values_f32.as_ptr(),
                        weights.patch_embed_w.as_ptr(),
                        weights
                            .patch_embed_b
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr()),
                        weights
                            .pos_embed_w
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr()),
                        patch_out_ptr,
                        scratch.d_im2col_bf16.as_mut_ptr(),
                        ct,
                        c_in,
                        img_h,
                        img_w,
                        patch_sz,
                        vis_h,
                        weights.pos_grid_h,
                        weights.pos_grid_w,
                        interp_mode,
                        pixel_flags,
                        stream,
                    )?;

                    if cfg.use_pre_layernorm.unwrap_or(true) {
                        if let Some(ref pre_w) = weights.pre_layernorm_w {
                            lib.vision_layernorm_bf16(
                                scratch.d_vis_x.as_ptr(),
                                pre_w.as_ptr(),
                                weights
                                    .pre_layernorm_b
                                    .as_ref()
                                    .map_or(std::ptr::null(), |b| b.as_ptr()),
                                scratch.d_vis_x.as_mut_ptr(),
                                n_vis,
                                vis_h,
                                eps,
                                0,
                                stream,
                            )?;
                        }
                    }

                    for blk in &weights.layers {
                        lib.vision_layernorm_bf16(
                            scratch.d_vis_x.as_ptr(),
                            blk.ln1_w.as_ptr(),
                            blk.ln1_b
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            scratch.d_vis_norm.as_mut_ptr(),
                            n_vis,
                            vis_h,
                            eps,
                            0,
                            stream,
                        )?;

                        let q_w_ptr = blk.qkv_w.as_ptr();
                        let k_w_ptr = (q_w_ptr as *const u8).add(qkv_w_stride_bytes) as *const c_void;
                        let v_w_ptr =
                            (q_w_ptr as *const u8).add(2 * qkv_w_stride_bytes) as *const c_void;
                        let (q_b_ptr, k_b_ptr, v_b_ptr, ep_qkv) = match &blk.qkv_b {
                            Some(qb) => {
                                let base = qb.as_ptr();
                                (
                                    base,
                                    (base as *const u8).add(qkv_b_stride_bytes) as *const c_void,
                                    (base as *const u8).add(2 * qkv_b_stride_bytes)
                                        as *const c_void,
                                    EPILOGUE_BIAS,
                                )
                            }
                            None => (
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                EPILOGUE_NONE,
                            ),
                        };
                        lib.bf16_gemm_epilogue(
                            scratch.d_vis_norm.as_ptr(),
                            q_w_ptr,
                            q_b_ptr,
                            scratch.d_vis_q.as_mut_ptr(),
                            n_vis,
                            vis_h,
                            vis_h,
                            ep_qkv,
                            stream,
                        )?;
                        lib.bf16_gemm_epilogue(
                            scratch.d_vis_norm.as_ptr(),
                            k_w_ptr,
                            k_b_ptr,
                            scratch.d_vis_k.as_mut_ptr(),
                            n_vis,
                            vis_h,
                            vis_h,
                            ep_qkv,
                            stream,
                        )?;
                        lib.bf16_gemm_epilogue(
                            scratch.d_vis_norm.as_ptr(),
                            v_w_ptr,
                            v_b_ptr,
                            scratch.d_vis_v.as_mut_ptr(),
                            n_vis,
                            vis_h,
                            vis_h,
                            ep_qkv,
                            stream,
                        )?;

                        if is_inkling2 && head_dim >= 4 {
                            lib.vision_rope_2d_gptj_bf16(
                                scratch.d_vis_q.as_mut_ptr(),
                                scratch.d_vis_k.as_mut_ptr(),
                                n_vis,
                                gh,
                                gw,
                                use_cls,
                                n_heads,
                                head_dim,
                                10000.0f32,
                                stream,
                            )?;
                        }

                        lib.vision_mha_bf16(
                            scratch.d_vis_q.as_ptr(),
                            scratch.d_vis_k.as_ptr(),
                            scratch.d_vis_v.as_ptr(),
                            std::ptr::null(),
                            scratch.d_vis_attn_out.as_mut_ptr(),
                            n_vis,
                            ct,
                            n_heads,
                            head_dim,
                            scale,
                            stream,
                        )?;

                        let ep_o = if blk.out_proj_b.is_some() {
                            EPILOGUE_BIAS
                        } else {
                            EPILOGUE_NONE
                        };
                        lib.bf16_gemm_epilogue(
                            scratch.d_vis_attn_out.as_ptr(),
                            blk.out_proj_w.as_ptr(),
                            blk.out_proj_b
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            scratch.d_vis_proj_out.as_mut_ptr(),
                            n_vis,
                            vis_h,
                            vis_h,
                            ep_o,
                            stream,
                        )?;

                        let rc_add1 = (lib.add_bf16)(
                            scratch.d_vis_x.as_ptr(),
                            scratch.d_vis_proj_out.as_ptr(),
                            scratch.d_vis_x.as_mut_ptr(),
                            (n_vis * vis_h) as i32,
                            stream,
                        );
                        if rc_add1 != 0 {
                            return Err(format!("vision attn residual add failed rc={}", rc_add1));
                        }

                        lib.vision_layernorm_bf16(
                            scratch.d_vis_x.as_ptr(),
                            blk.ln2_w.as_ptr(),
                            blk.ln2_b
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            scratch.d_vis_norm.as_mut_ptr(),
                            n_vis,
                            vis_h,
                            eps,
                            0,
                            stream,
                        )?;

                        lib.vision_mlp_projector_bf16(
                            scratch.d_vis_norm.as_ptr(),
                            blk.fc1_w.as_ptr(),
                            blk.fc1_b
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            blk.fc2_w.as_ptr(),
                            blk.fc2_b
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            scratch.d_vis_proj_out.as_mut_ptr(),
                            std::ptr::null_mut(),
                            scratch.d_vis_ffn.as_mut_ptr(),
                            n_vis,
                            0,
                            0,
                            1,
                            vis_h,
                            vis_inter,
                            vis_h,
                            act_kind,
                            stream,
                        )?;

                        let rc_add2 = (lib.add_bf16)(
                            scratch.d_vis_x.as_ptr(),
                            scratch.d_vis_proj_out.as_ptr(),
                            scratch.d_vis_x.as_mut_ptr(),
                            (n_vis * vis_h) as i32,
                            stream,
                        );
                        if rc_add2 != 0 {
                            return Err(format!("vision mlp residual add failed rc={}", rc_add2));
                        }
                    }

                    if cfg.use_post_layernorm.unwrap_or(true) {
                        if let Some(ref post_w) = weights.post_layernorm_w {
                            lib.vision_layernorm_bf16(
                                scratch.d_vis_x.as_ptr(),
                                post_w.as_ptr(),
                                weights
                                    .post_layernorm_b
                                    .as_ref()
                                    .map_or(std::ptr::null(), |b| b.as_ptr()),
                                scratch.d_vis_x.as_mut_ptr(),
                                n_vis,
                                vis_h,
                                eps,
                                0,
                                stream,
                            )?;
                        }
                    }

                    if let Some(ref pnorm_w) = weights.projector.pre_norm_w {
                        lib.vision_layernorm_bf16(
                            scratch.d_vis_x.as_ptr(),
                            pnorm_w.as_ptr(),
                            weights
                                .projector
                                .pre_norm_b
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            scratch.d_vis_x.as_mut_ptr(),
                            n_vis,
                            vis_h,
                            eps,
                            0,
                            stream,
                        )?;
                    }

                    let chunk_out_ptr =
                        (out_buf.as_mut_ptr() as *mut u8).add(out_byte_off) as *mut c_void;
                    let proj_in_ptr = if use_cls {
                        (scratch.d_vis_x.as_ptr() as *const u8).add(vis_h * 2) as *const c_void
                    } else {
                        scratch.d_vis_x.as_ptr()
                    };
                    lib.vision_mlp_projector_bf16(
                        proj_in_ptr,
                        weights.projector.linear_1_w.as_ptr(),
                        weights
                            .projector
                            .linear_1_b
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr()),
                        weights
                            .projector
                            .linear_2_w
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr()),
                        weights
                            .projector
                            .linear_2_b
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr()),
                        chunk_out_ptr,
                        scratch.d_vis_merged.as_mut_ptr(),
                        scratch.d_proj_inter.as_mut_ptr(),
                        ct,
                        gh,
                        gw,
                        cfg.spatial_merge_size.max(1),
                        vis_h,
                        weights.projector.inter_features,
                        llm_h,
                        act_kind,
                        stream,
                    )?;
                }

                tile_off += ct;
            }

            Ok(MmEncodedArtifact {
                num_tokens: pre.total_tokens,
                hidden_size: llm_h,
                device_payload: Arc::new(out_buf),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling_engine::attention::{RopeConfig, RopeScheme};
    use axum::http::header::LOCATION;
    use axum::http::StatusCode;
    use axum::routing::get;
    use axum::Router;
    use image::{ImageFormat, Rgb, RgbImage};
    use tokio::net::TcpListener;

    fn encode_png(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, Rgb(rgb));
        let mut buf = Vec::new();
        DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
            .unwrap();
        buf
    }

    fn encode_jpeg(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let img = RgbImage::from_pixel(w, h, Rgb(rgb));
        let mut buf = Vec::new();
        DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut buf), ImageFormat::Jpeg)
            .unwrap();
        buf
    }

    #[test]
    fn test_mm_limit_and_cli_validators() {
        let d = MmLimitConfig::parse("image=4").unwrap();
        assert_eq!(d.image, 4);
        assert_eq!(MmLimitConfig::parse("image=0").unwrap().image, 0);
        assert_eq!(MmLimitConfig::parse("image=2,video=0,audio=0").unwrap().image, 2);
        assert_eq!(MmLimitConfig::parse(r#"{"image": 3}"#).unwrap().image, 3);

        for bad in [
            "",
            "image=-5",
            "bogus",
            "image=abc",
            "video=1",
            "audio=2",
            "unknown=1",
            "[]",
        ] {
            assert!(MmLimitConfig::parse(bad).is_err(), "expected err for {}", bad);
        }

        assert_eq!(MmEncoderTpMode::from_str("weights").unwrap(), MmEncoderTpMode::Weights);
        assert_eq!(MmEncoderTpMode::from_str("DATA").unwrap(), MmEncoderTpMode::Data);
        assert!(MmEncoderTpMode::from_str("invalid").is_err());

        assert!(parse_and_validate_mm_processor_kwargs(r#"{"min_pixels":1024,"max_pixels":4096}"#).is_ok());
        assert!(parse_and_validate_mm_processor_kwargs(r#"{"min_pixels":5000,"max_pixels":1000}"#).is_err());
        assert!(parse_and_validate_mm_processor_kwargs("not-json").is_err());
        assert!(parse_and_validate_mm_processor_kwargs("[1,2]").is_err());
    }

    #[test]
    fn test_data_uri_decode_and_corrupt_image_rejection() {
        let png = encode_png(1, 1, [255, 0, 0]);
        let uri = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&png));
        let decoded = decode_data_image_uri(&uri, 1024 * 1024).unwrap();
        assert_eq!(decoded, png);
        let img = decode_and_validate_image(&decoded, &VisionFetchConfig::default()).unwrap();
        assert_eq!(img.dimensions(), (1, 1));

        let jpg = encode_jpeg(4, 2, [0, 128, 255]);
        let img_j = decode_and_validate_image(&jpg, &VisionFetchConfig::default()).unwrap();
        assert_eq!(img_j.dimensions(), (4, 2));

        assert!(decode_data_image_uri("data:image/png;base64,!!!invalid!!!", 1024).is_err());
        assert!(decode_data_image_uri("data:text/plain;base64,SGVsbG8=", 1024).is_err());
        let corrupt = b"\x89PNG\r\n\x1a\ncorrupt_truncated_bytes";
        assert!(decode_and_validate_image(corrupt, &VisionFetchConfig::default()).is_err());
    }

    #[tokio::test]
    async fn test_fetch_image_ssrf_and_redirect_blocking() {
        let png = encode_png(2, 2, [10, 20, 30]);
        let png_cl = png.clone();
        let app = Router::new()
            .route(
                "/img.png",
                get(move || {
                    let body = png_cl.clone();
                    async move { (StatusCode::OK, body) }
                }),
            )
            .route(
                "/redir",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(LOCATION, "http://127.0.0.1:9/secret.png")],
                        "redirect",
                    )
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let validator = MediaUrlValidator::new(None, Vec::new(), false);
        let cfg = VisionFetchConfig::default();

        let err = fetch_image_bytes_ssrf_safe(
            &format!("http://{}/img.png", addr),
            &validator,
            &cfg,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, EngineError::InvalidRequest { .. }));

        // Even with allow_redirects=true, redirect to 127.0.0.1 is SSRF-blocked on hop 1.
        let validator_redir =
            MediaUrlValidator::new(None, vec!["example.com".into()], true);
        let err_redir = fetch_image_bytes_ssrf_safe(
            &format!("http://{}/redir", addr),
            &validator_redir,
            &cfg,
        )
        .await
        .unwrap_err();
        assert!(matches!(err_redir, EngineError::InvalidRequest { .. }));

        // file:// blocked without --allowed-local-media-path
        assert!(
            fetch_image_bytes_ssrf_safe("file:///etc/passwd", &validator, &cfg)
                .await
                .is_err()
        );
    }

    #[test]
    fn test_anyres_mrope_and_encoder_cache_lru() {
        let cfg = VisionConfig {
            image_size: 28,
            patch_size: 14,
            spatial_merge_size: 2,
            image_grid_pinpoints: vec![[28, 28], [28, 56], [56, 28], [56, 56]],
            max_num_tiles: 5,
            ..VisionConfig::default()
        };
        assert_eq!(cfg.patch_grid_per_tile(), (2, 2));
        assert_eq!(cfg.merged_grid_per_tile(), (1, 1));
        assert_eq!(cfg.tokens_per_tile(), 1);

        // Landscape 64x32 picks [28, 56] (1x2 tiles + thumbnail = 3 tiles)
        assert_eq!(
            select_best_resolution(64, 32, &cfg.image_grid_pinpoints, [28, 28]).unwrap(),
            [28, 56]
        );
        // Portrait 32x64 picks [56, 28]
        assert_eq!(
            select_best_resolution(32, 64, &cfg.image_grid_pinpoints, [28, 28]).unwrap(),
            [56, 28]
        );

        let png64 = encode_png(64, 32, [128, 64, 32]);
        let img64 = decode_and_validate_image(&png64, &VisionFetchConfig::default()).unwrap();
        let pre64 = Arc::new(preprocess_image(&png64, &img64, &cfg).unwrap());
        assert_eq!(pre64.grid_rows, 1);
        assert_eq!(pre64.grid_cols, 2);
        assert_eq!(pre64.num_tiles, 3);
        assert_eq!(pre64.total_tokens, 3);
        assert_eq!(pre64.pixel_values.len(), 3 * 3 * 28 * 28);

        let item = Arc::new(MmItemSpec::from_preprocessed(0, 2, pre64.clone()));
        let (pos3d, delta) = build_interleaved_mrope_positions(7, &[item.clone()]);
        assert_eq!(pos3d.len(), 7);
        assert_eq!(pos3d[0], [0, 0, 0]);
        assert_eq!(pos3d[1], [1, 1, 1]);
        // Image spans [2..5), advancing cur_pos from 2 by mrope_pos_advance (=2 -> max coord 1 + 1? wait: 2+1=3 -> next text at 2+3=5)
        assert_eq!(pos3d[2], [2, 2, 2]);
        assert_eq!(pos3d[3], [3, 2, 2]);
        assert_eq!(pos3d[4], [3, 2, 3]);
        assert_eq!(pos3d[5], [2 + item.mrope_pos_advance(), 2 + item.mrope_pos_advance(), 2 + item.mrope_pos_advance()]);
        assert_eq!(delta, pos3d[6][0] + 1 - 7);

        // Compatible with attention.rs RopeScheme::MRope2D
        let rope = RopeConfig {
            scheme: RopeScheme::MRope2D,
            head_dim: 128,
            rotary_dim: 128,
            mrope_sections: [16, 24, 24],
            ..RopeConfig::default()
        };
        let mut q = vec![1.0f32; 7 * 2 * 128];
        let pos1d: Vec<i32> = (0..7).collect();
        rope.apply_rope_cpu_f32(&mut q, &pos1d, Some(&pos3d), 2, 128)
            .unwrap();

        // MmEncoderCache LRU eviction by entry count
        let mut cache = MmEncoderCache::new(2, 64 * 1024 * 1024);
        let p1 = encode_png(16, 16, [1, 2, 3]);
        let p2 = encode_png(16, 16, [4, 5, 6]);
        let p3 = encode_png(16, 16, [7, 8, 9]);
        let i1 = decode_and_validate_image(&p1, &VisionFetchConfig::default()).unwrap();
        let i2 = decode_and_validate_image(&p2, &VisionFetchConfig::default()).unwrap();
        let i3 = decode_and_validate_image(&p3, &VisionFetchConfig::default()).unwrap();

        cache.get_or_preprocess(&p1, &i1, &cfg).unwrap();
        cache.get_or_preprocess(&p2, &i2, &cfg).unwrap();
        // Touch p1 so p2 becomes LRU
        cache.get_or_preprocess(&p1, &i1, &cfg).unwrap();
        assert_eq!(cache.stats().hits, 1);
        // Insert p3 -> evicts p2
        cache.get_or_preprocess(&p3, &i3, &cfg).unwrap();
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache
            .get(&MmCacheKey {
                image_sha256: sha256_bytes(&p1),
                preprocess_config_hash: cfg.preprocess_config_hash(),
            })
            .is_some());
        assert!(cache
            .get(&MmCacheKey {
                image_sha256: sha256_bytes(&p2),
                preprocess_config_hash: cfg.preprocess_config_hash(),
            })
            .is_none());
    }

    #[test]
    fn test_mm_processor_kwargs_apply_hash_preprocess_and_single_tile() {
        let base_cfg = VisionConfig {
            image_size: 28,
            patch_size: 14,
            spatial_merge_size: 2,
            image_grid_pinpoints: vec![[28, 28], [28, 56], [56, 28], [56, 56]],
            max_num_tiles: 5,
            include_thumbnail: true,
            ..VisionConfig::default()
        };
        let base_hash = base_cfg.preprocess_config_hash();

        let png = encode_png(28, 28, [100, 150, 200]);
        let img = decode_and_validate_image(&png, &VisionFetchConfig::default()).unwrap();

        // 1. max_num_tiles = 1 + include_thumbnail = true emits strictly 1 tile (no 2nd tile overflow)
        let mut single_cfg = base_cfg.clone();
        let kw_single =
            parse_and_validate_mm_processor_kwargs(r#"{"max_num_tiles": 1}"#).unwrap();
        single_cfg.apply_processor_kwargs(&kw_single).unwrap();
        assert_eq!(single_cfg.max_num_tiles, 1);
        assert_ne!(single_cfg.preprocess_config_hash(), base_hash);
        let pre_single = preprocess_image(&png, &img, &single_cfg).unwrap();
        assert_eq!(pre_single.num_tiles, 1);
        assert_eq!(pre_single.grid_rows, 1);
        assert_eq!(pre_single.grid_cols, 1);
        assert_eq!(pre_single.pixel_values.len(), 3 * 28 * 28);
        assert_eq!(pre_single.local_mrope_coords[0][0], 0);

        // 2. tile_size + max_num_tiles + do_normalize=false + do_rescale=false alter hash & output
        let mut raw_cfg = base_cfg.clone();
        let kw_raw = parse_and_validate_mm_processor_kwargs(
            r#"{"tile_size": 56, "max_num_tiles": 2, "do_normalize": false, "do_rescale": false}"#,
        )
        .unwrap();
        raw_cfg.apply_processor_kwargs(&kw_raw).unwrap();
        assert_eq!(raw_cfg.image_size, 56);
        assert_eq!(raw_cfg.max_num_tiles, 2);
        assert!(!raw_cfg.do_normalize);
        assert!(!raw_cfg.do_rescale);
        assert_ne!(raw_cfg.preprocess_config_hash(), base_hash);
        let pre_raw = preprocess_image(&png, &img, &raw_cfg).unwrap();
        assert_eq!(pre_raw.tile_size, 56);
        assert_eq!(pre_raw.num_tiles, 2);
        assert_eq!(pre_raw.pixel_values.len(), 2 * 3 * 56 * 56);
        // With do_normalize=false and do_rescale=false, RGB values stay unscaled in [0.0, 255.0].
        let chw_raw = resize_and_normalize_chw(&img, 28, 28, false, &raw_cfg);
        assert!((chw_raw[0] - 100.0).abs() < 1e-4);
        assert!((chw_raw[28 * 28] - 150.0).abs() < 1e-4);
        assert!((chw_raw[2 * 28 * 28] - 200.0).abs() < 1e-4);

        // 3. do_resize=false skips resampling and preserves exact pixel values
        let mut no_resize_cfg = base_cfg.clone();
        let kw_no_resize =
            parse_and_validate_mm_processor_kwargs(r#"{"do_resize": false, "do_normalize": false, "do_rescale": false}"#)
                .unwrap();
        no_resize_cfg.apply_processor_kwargs(&kw_no_resize).unwrap();
        assert!(!no_resize_cfg.do_resize);
        assert_ne!(no_resize_cfg.preprocess_config_hash(), base_hash);
        let small_png = encode_png(10, 10, [42, 84, 126]);
        let small_img = decode_and_validate_image(&small_png, &VisionFetchConfig::default()).unwrap();
        let chw_no_resize = resize_and_normalize_chw(&small_img, 28, 28, false, &no_resize_cfg);
        assert_eq!(chw_no_resize.len(), 3 * 28 * 28);
        assert!((chw_no_resize[0] - 42.0).abs() < 1e-4);
        assert!((chw_no_resize[28 * 28] - 84.0).abs() < 1e-4);
        assert!((chw_no_resize[2 * 28 * 28] - 126.0).abs() < 1e-4);
        // Outside unresized 10x10 region is zero-padded
        assert_eq!(chw_no_resize[10], 0.0);

        // 4. min_pixels / max_pixels validation and enforcement
        let mut px_cfg = base_cfg;
        px_cfg.min_pixels = Some(2000);
        assert!(px_cfg
            .apply_processor_kwargs(
                &parse_and_validate_mm_processor_kwargs(r#"{"max_pixels": 1000}"#).unwrap()
            )
            .is_err());
        let mut mx_cfg = VisionConfig {
            image_size: 28,
            patch_size: 14,
            spatial_merge_size: 2,
            image_grid_pinpoints: vec![[28, 28], [28, 56], [56, 28], [56, 56]],
            max_num_tiles: 9,
            include_thumbnail: false,
            ..VisionConfig::default()
        };
        let png64 = encode_png(64, 64, [10, 20, 30]);
        let img64 = decode_and_validate_image(&png64, &VisionFetchConfig::default()).unwrap();
        let pre_unbounded = preprocess_image(&png64, &img64, &mx_cfg).unwrap();
        assert_eq!(pre_unbounded.num_tiles, 4);
        mx_cfg
            .apply_processor_kwargs(
                &parse_and_validate_mm_processor_kwargs(r#"{"max_pixels": 1600}"#).unwrap(),
            )
            .unwrap();
        let pre_bounded = preprocess_image(&png64, &img64, &mx_cfg).unwrap();
        assert!(pre_bounded.num_tiles * 28 * 28 <= 1600);
    }

    #[tokio::test]
    async fn test_fetch_image_wire_redirects_scheme_stream_limit_and_timeout() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        struct LocalTempDir(std::path::PathBuf);
        impl LocalTempDir {
            fn new() -> Self {
                let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("target")
                    .join(format!("test_vis_wire_{}", uuid::Uuid::new_v4()));
                std::fs::create_dir_all(&p).unwrap();
                Self(p)
            }
        }
        impl Drop for LocalTempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let dir = LocalTempDir::new();
        let png = encode_png(2, 2, [10, 20, 30]);
        let secret_path = dir.0.join("secret.png");
        std::fs::write(&secret_path, &png).unwrap();
        let file_redir_url = format!("file://{}", secret_path.display());

        let png_ok = png.clone();
        let file_redir_url_cl = file_redir_url.clone();
        let app = Router::new()
            .route(
                "/ok.png",
                get(move || {
                    let body = png_ok.clone();
                    async move { (StatusCode::OK, body) }
                }),
            )
            .route(
                "/redir_meta",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(LOCATION, "http://169.254.169.254/latest")],
                        "",
                    )
                }),
            )
            .route(
                "/redir_loopback",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(LOCATION, "http://127.0.0.1:9/secret.png")],
                        "",
                    )
                }),
            )
            .route(
                "/redir_localhost",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(LOCATION, "http://localhost:9/secret.png")],
                        "",
                    )
                }),
            )
            .route(
                "/redir_file",
                get(move || {
                    let target = file_redir_url_cl.clone();
                    async move { (StatusCode::FOUND, [(LOCATION, target)], "") }
                }),
            )
            .route(
                "/redir_data",
                get(|| async {
                    (
                        StatusCode::FOUND,
                        [(LOCATION, "data:text/plain,hello")],
                        "",
                    )
                }),
            );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

        let validator = MediaUrlValidator::new(
            Some(dir.0.clone()),
            vec!["media.example.com".into()],
            true,
        );
        let cfg = VisionFetchConfig::default();

        let call_with_hop = |path: &str, allow_redirects: bool, c: VisionFetchConfig| {
            let url = format!("http://media.example.com:{}{}", addr.port(), path);
            let v = &validator;
            async move {
                fetch_image_bytes_ssrf_safe_with_hop_validator(
                    &url,
                    allow_redirects,
                    &c,
                    |hop, cur_url| {
                        async move {
                            if hop == 0 {
                                let src = v.validate_media_url(&cur_url)?;
                                return Ok((src, vec![addr]));
                            }
                            v.validate_media_url_async(&cur_url).await
                        }
                    },
                )
                .await
            }
        };

        // 1. Positive wire fetch
        let got = call_with_hop("/ok.png", true, cfg.clone()).await.unwrap();
        assert_eq!(got, png);

        // 2. 302 redirects to SSRF IP / domain (hop 1 real MediaUrlValidator)
        for path in ["/redir_meta", "/redir_loopback", "/redir_localhost"] {
            let err = call_with_hop(path, true, cfg.clone()).await.unwrap_err();
            assert!(
                matches!(err, EngineError::InvalidRequest { ref code, .. } if code.as_deref() == Some("invalid_media_url")),
                "expected invalid_media_url for {}, got {:?}",
                path,
                err
            );
        }

        // 3. allow_redirects = false and max_redirects = 0 reject 302
        let err_no_redir = call_with_hop("/redir_meta", false, cfg.clone()).await.unwrap_err();
        assert!(
            matches!(err_no_redir, EngineError::InvalidRequest { ref code, .. } if code.as_deref() == Some("invalid_media_url"))
        );
        let mut cfg_zero = cfg.clone();
        cfg_zero.max_redirects = 0;
        let err_zero = call_with_hop("/redir_meta", true, cfg_zero)
            .await
            .unwrap_err();
        assert!(
            matches!(err_zero, EngineError::InvalidRequest { ref code, .. } if code.as_deref() == Some("invalid_media_url"))
        );

        // 4. 302 redirects to file:// (even with allowed_local_media_path) and data: rejected
        for path in ["/redir_file", "/redir_data"] {
            let err = call_with_hop(path, true, cfg.clone()).await.unwrap_err();
            assert!(
                matches!(err, EngineError::InvalidRequest { ref code, ref message, .. } if code.as_deref() == Some("invalid_media_url") && message.contains("disallowed redirect URL scheme")),
                "expected disallowed redirect URL scheme for {}, got {:?}",
                path,
                err
            );
        }

        // 5. Chunked streaming max_bytes cutoff without Content-Length
        let chunk_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let chunk_addr = chunk_listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = chunk_listener.accept().await {
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                let _ = sock
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n\
                          c\r\n0123456789ab\r\n\
                          c\r\ncdef01234567\r\n\
                          0\r\n\r\n",
                    )
                    .await;
            }
        });
        let mut cfg_small = cfg.clone();
        cfg_small.max_bytes = 16;
        let err_chunk = fetch_image_bytes_ssrf_safe_with_hop_validator(
            &format!("http://media.example.com:{}/chunked.png", chunk_addr.port()),
            false,
            &cfg_small,
            |_hop, cur_url| {
                let v = &validator;
                async move {
                    let src = v.validate_media_url(&cur_url)?;
                    Ok((src, vec![chunk_addr]))
                }
            },
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err_chunk, EngineError::InvalidRequest { ref code, ref message, .. } if code.as_deref() == Some("invalid_image") && message.contains("exceeds max 16 bytes")),
            "got {:?}",
            err_chunk
        );

        // 6. Socket timeout enforcement
        let slow_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let slow_addr = slow_listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = slow_listener.accept().await {
                let mut req_buf = [0u8; 1024];
                let _ = sock.read(&mut req_buf).await;
                tokio::time::sleep(Duration::from_millis(450)).await;
            }
        });
        let mut cfg_timeout = cfg.clone();
        cfg_timeout.timeout = Duration::from_millis(60);
        let t0 = std::time::Instant::now();
        let err_timeout = fetch_image_bytes_ssrf_safe_with_hop_validator(
            &format!("http://media.example.com:{}/slow.png", slow_addr.port()),
            false,
            &cfg_timeout,
            |_hop, cur_url| {
                let v = &validator;
                async move {
                    let src = v.validate_media_url(&cur_url)?;
                    Ok((src, vec![slow_addr]))
                }
            },
        )
        .await
        .unwrap_err();
        let elapsed = t0.elapsed();
        assert!(
            matches!(err_timeout, EngineError::InvalidRequest { ref code, .. } if code.as_deref() == Some("invalid_image")),
            "got {:?}",
            err_timeout
        );
        assert!(elapsed < Duration::from_millis(400), "elapsed={:?}", elapsed);
    }

    #[cfg(feature = "native")]
    #[test]
    fn test_inkling2_vision_weights_load_and_layerscale_fold_mock_so() {
        use crate::inkling_engine::config::InklingConfig;
        use crate::inkling_engine::ffi::KernelLibrary;
        use crate::inkling_engine::safetensors_loader::{
            AsyncWeightUploader, LoadFormat, UnifiedWeightReader,
        };
        use std::process::Command;

        struct DirGuard(std::path::PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn make_bf16_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            out
        }

        fn write_safetensors(path: &std::path::Path, tensors: &[(&str, Vec<usize>, Vec<u8>)]) {
            let mut meta_parts = Vec::new();
            let mut data = Vec::new();
            for (name, shape, bytes) in tensors {
                let start = data.len();
                data.extend_from_slice(bytes);
                let end = data.len();
                meta_parts.push(format!(
                    r#""{}":{{"dtype":"BF16","shape":{:?},"data_offsets":[{},{}]}}"#,
                    name, shape, start, end
                ));
            }
            let hdr = format!("{{{}}}", meta_parts.join(","));
            let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
            buf.extend_from_slice(hdr.as_bytes());
            buf.extend_from_slice(&data);
            std::fs::write(path, buf).unwrap();
        }

        let tmp_dir = DirGuard(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(format!("test_inkling2_vis_{}", uuid::Uuid::new_v4())),
        );
        std::fs::create_dir_all(&tmp_dir.0).unwrap();

        let required_zero_stubs = [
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
            "spark_plug_cuda_sync",
            "spark_plug_embedding_lookup_bf16_dev",
            "spark_plug_write_kv_bf16_dev",
            "spark_plug_paged_gqa_rel_decode_bf16_dev",
            "spark_plug_paged_gqa_init_scratch",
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
            "spark_plug_apply_penalties_batch_bf16",
            "spark_plug_apply_logit_bias_batch_bf16",
            "spark_plug_apply_bitmask_clamp_batch_bf16",
            "spark_plug_apply_banned_tokens_batch_bf16",
            "spark_plug_bf16_gemm_epilogue",
        ];

        let mut c_src = String::from(
            "#include <stddef.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n",
        );
        for sym in required_zero_stubs {
            c_src.push_str(&format!("int {}(void) {{ return 0; }}\n", sym));
        }
        c_src.push_str(
            r#"
static int g_patch_calls = 0;
static int g_ln_calls = 0;
static int g_mha_calls = 0;
static int g_proj_calls = 0;
static int g_proj_last_act = -1;

int spark_plug_cuda_malloc(void** ptr, size_t bytes) {
    *ptr = calloc(1, bytes > 0 ? bytes : 16);
    return (*ptr != NULL) ? 0 : 1;
}
int spark_plug_cuda_free(void* ptr) { free(ptr); return 0; }
int spark_plug_cuda_host_alloc(void** ptr, size_t bytes) {
    *ptr = calloc(1, bytes > 0 ? bytes : 16);
    return (*ptr != NULL) ? 0 : 1;
}
int spark_plug_cuda_host_free(void* ptr) { free(ptr); return 0; }
int spark_plug_cuda_h2d(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0 && dst && src) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_d2h(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0 && dst && src) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_d2d(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0 && dst && src) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_h2d_async(void* dst, const void* src, size_t bytes, void* st) {
    return spark_plug_cuda_h2d(dst, src, bytes, st);
}
int spark_plug_cuda_d2h_async(void* dst, const void* src, size_t bytes, void* st) {
    return spark_plug_cuda_d2h(dst, src, bytes, st);
}
int spark_plug_cuda_memset_zero(void* ptr, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0 && ptr) memset(ptr, 0, bytes);
    return 0;
}
int spark_plug_cuda_stream_create(void** out) {
    *out = calloc(1, 8);
    return (*out != NULL) ? 0 : 1;
}
int spark_plug_cuda_stream_destroy(void* st) { free(st); return 0; }
int spark_plug_vision_patch_embed_bf16(
    const void* a, const void* b, const void* c, const void* d,
    void* e, void* f, int g, int h, int i, int j, int k, int l, int m, int n,
    int o, int p, void* s
) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
    (void)i; (void)j; (void)k; (void)l; (void)m; (void)n; (void)o; (void)p; (void)s;
    g_patch_calls += 1;
    return 0;
}
int spark_plug_vision_layernorm_bf16(
    const void* a, const void* b, const void* c, void* d,
    int e, int f, float g, int h, void* s
) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)s;
    g_ln_calls += 1;
    return 0;
}
int spark_plug_vision_mha_bf16(
    const void* a, const void* b, const void* c, const int32_t* d,
    void* e, int f, int g, int h, int i, float j, void* s
) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i; (void)j; (void)s;
    g_mha_calls += 1;
    return 0;
}
int spark_plug_vision_mlp_projector_bf16(
    const void* a, const void* b, const void* c, const void* d, const void* e,
    void* f, void* g, void* h, int i, int j, int k, int l, int m, int n, int o, int act, void* s
) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h;
    (void)i; (void)j; (void)k; (void)l; (void)m; (void)n; (void)o; (void)s;
    g_proj_calls += 1;
    g_proj_last_act = act;
    return 0;
}
int mock_patch_calls(void) { return g_patch_calls; }
int mock_ln_calls(void) { return g_ln_calls; }
int mock_mha_calls(void) { return g_mha_calls; }
int mock_proj_calls(void) { return g_proj_calls; }
int mock_proj_last_act(void) { return g_proj_last_act; }
"#,
        );

        let c_path = tmp_dir.0.join("mock_vis.c");
        let so_path = tmp_dir.0.join("libmock_vis.so");
        std::fs::write(&c_path, c_src).unwrap();
        let cc_out = Command::new("cc")
            .arg("-shared")
            .arg("-fPIC")
            .arg(&c_path)
            .arg("-o")
            .arg(&so_path)
            .output()
            .expect("cc failed");
        assert!(cc_out.status.success(), "{}", String::from_utf8_lossy(&cc_out.stderr));

        let lib = Arc::new(unsafe { KernelLibrary::load(&so_path) }.unwrap());

        let cfg_raw = r#"{
            "model_type": "inkling2_loop",
            "text_config": { "hidden_size": 8 },
            "vision_config": {
                "model_type": "inkling2_vision",
                "text_hidden_size": 8,
                "native_patch_size": 2,
                "adapter_merge_size": 2,
                "projection_hidden_dim": 6,
                "projector_bias": false,
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "mlp_ratio": 2.0,
                "posemb_grid_size": 2,
                "layer_norm_eps": 1e-05
            }
        }"#;
        let cfg: InklingConfig = serde_json::from_str(cfg_raw).unwrap();
        let vis_cfg = cfg.parsed_vision_config().unwrap().unwrap();
        assert_eq!(vis_cfg.image_size, 4);
        assert_eq!(vis_cfg.intermediate_size, 8);
        assert_eq!(vis_cfg.hidden_act, "gelu");

        // 1. Text-only checkpoint returns Ok(None)
        let text_dir = tmp_dir.0.join("text_only");
        std::fs::create_dir_all(&text_dir).unwrap();
        write_safetensors(
            &text_dir.join("model.safetensors"),
            &[("model.embed_tokens.weight", vec![4, 8], make_bf16_bytes(&[1.0; 32]))],
        );
        let text_reader = UnifiedWeightReader::open_dir(&text_dir, LoadFormat::Safetensors).unwrap();
        let mut up_text = AsyncWeightUploader::new(lib.clone());
        assert!(VisionTowerWeights::load_opt(&text_reader, &lib, &mut up_text, &vis_cfg, 8)
            .unwrap()
            .is_none());
        up_text.finish().unwrap();

        // 2. Corrupt vision checkpoint without proj_in/proj_out or multi_modal_projector errors
        let corrupt_dir = tmp_dir.0.join("corrupt");
        std::fs::create_dir_all(&corrupt_dir).unwrap();
        write_safetensors(
            &corrupt_dir.join("model.safetensors"),
            &[(
                "model.visual.backbone.embeddings.patch_embedding.weight",
                vec![4, 12],
                make_bf16_bytes(&[1.0; 48]),
            )],
        );
        let corrupt_reader =
            UnifiedWeightReader::open_dir(&corrupt_dir, LoadFormat::Safetensors).unwrap();
        let mut up_corrupt = AsyncWeightUploader::new(lib.clone());
        let err = VisionTowerWeights::load_opt(&corrupt_reader, &lib, &mut up_corrupt, &vis_cfg, 8)
            .err()
            .expect("expected corrupt vision error");
        assert!(err.contains("multi_modal_projector"));
        up_corrupt.finish().unwrap();

        // 3. Full Inkling-2-Mini model.visual.backbone.* + model.visual.proj_{in,out} + LayerScale
        let mm_dir = tmp_dir.0.join("inkling2_mm");
        std::fs::create_dir_all(&mm_dir).unwrap();
        let vis_h = 4usize;
        let vis_inter = 8usize;
        let llm_h = 8usize;
        let out_proj_w = vec![2.0f32; vis_h * vis_h];
        let out_proj_b = vec![4.0f32; vis_h];
        let ls1_gamma = vec![0.5f32, 0.25, 1.5, 2.0];
        let fc2_w = vec![3.0f32; vis_h * vis_inter];
        let fc2_b = vec![6.0f32; vis_h];
        let ls2_gamma = vec![0.25f32, 0.5, 1.0, 2.0];

        write_safetensors(
            &mm_dir.join("model.safetensors"),
            &[
                (
                    "model.visual.backbone.embeddings.patch_embedding.weight",
                    vec![vis_h, 3 * 2 * 2],
                    make_bf16_bytes(&vec![1.0f32; vis_h * 12]),
                ),
                (
                    "model.visual.backbone.embeddings.position_embedding",
                    vec![4, vis_h],
                    make_bf16_bytes(&vec![0.1f32; 4 * vis_h]),
                ),
                (
                    "model.visual.backbone.embeddings.class_embedding",
                    vec![vis_h],
                    make_bf16_bytes(&vec![0.2f32; vis_h]),
                ),
                (
                    "model.visual.backbone.embeddings.cls_position_embedding",
                    vec![vis_h],
                    make_bf16_bytes(&vec![0.3f32; vis_h]),
                ),
                (
                    "model.visual.backbone.ln_pre.weight",
                    vec![vis_h],
                    make_bf16_bytes(&vec![1.0f32; vis_h]),
                ),
                (
                    "model.visual.backbone.ln_pre.bias",
                    vec![vis_h],
                    make_bf16_bytes(&vec![0.0f32; vis_h]),
                ),
                (
                    "model.visual.backbone.layers.0.ln_1.weight",
                    vec![vis_h],
                    make_bf16_bytes(&vec![1.0f32; vis_h]),
                ),
                (
                    "model.visual.backbone.layers.0.ln_1.bias",
                    vec![vis_h],
                    make_bf16_bytes(&vec![0.0f32; vis_h]),
                ),
                (
                    "model.visual.backbone.layers.0.self_attn.qkv_proj.weight",
                    vec![3 * vis_h, vis_h],
                    make_bf16_bytes(&vec![0.5f32; 3 * vis_h * vis_h]),
                ),
                (
                    "model.visual.backbone.layers.0.self_attn.qkv_proj.bias",
                    vec![3 * vis_h],
                    make_bf16_bytes(&vec![0.0f32; 3 * vis_h]),
                ),
                (
                    "model.visual.backbone.layers.0.self_attn.out_proj.weight",
                    vec![vis_h, vis_h],
                    make_bf16_bytes(&out_proj_w),
                ),
                (
                    "model.visual.backbone.layers.0.self_attn.out_proj.bias",
                    vec![vis_h],
                    make_bf16_bytes(&out_proj_b),
                ),
                (
                    "model.visual.backbone.layers.0.ls_1.gamma",
                    vec![vis_h],
                    make_bf16_bytes(&ls1_gamma),
                ),
                (
                    "model.visual.backbone.layers.0.ln_2.weight",
                    vec![vis_h],
                    make_bf16_bytes(&vec![1.0f32; vis_h]),
                ),
                (
                    "model.visual.backbone.layers.0.ln_2.bias",
                    vec![vis_h],
                    make_bf16_bytes(&vec![0.0f32; vis_h]),
                ),
                (
                    "model.visual.backbone.layers.0.mlp.c_fc.weight",
                    vec![vis_inter, vis_h],
                    make_bf16_bytes(&vec![1.0f32; vis_inter * vis_h]),
                ),
                (
                    "model.visual.backbone.layers.0.mlp.c_fc.bias",
                    vec![vis_inter],
                    make_bf16_bytes(&vec![0.0f32; vis_inter]),
                ),
                (
                    "model.visual.backbone.layers.0.mlp.c_proj.weight",
                    vec![vis_h, vis_inter],
                    make_bf16_bytes(&fc2_w),
                ),
                (
                    "model.visual.backbone.layers.0.mlp.c_proj.bias",
                    vec![vis_h],
                    make_bf16_bytes(&fc2_b),
                ),
                (
                    "model.visual.backbone.layers.0.ls_2.gamma",
                    vec![vis_h],
                    make_bf16_bytes(&ls2_gamma),
                ),
                (
                    "model.visual.proj_in.weight",
                    vec![6, vis_h * 4],
                    make_bf16_bytes(&vec![1.0f32; 6 * vis_h * 4]),
                ),
                (
                    "model.visual.proj_out.weight",
                    vec![llm_h, 6],
                    make_bf16_bytes(&vec![1.0f32; llm_h * 6]),
                ),
            ],
        );

        let mm_reader = UnifiedWeightReader::open_dir(&mm_dir, LoadFormat::Safetensors).unwrap();
        let mut up_mm = AsyncWeightUploader::new(lib.clone());
        let weights = VisionTowerWeights::load_opt(&mm_reader, &lib, &mut up_mm, &vis_cfg, llm_h)
            .unwrap()
            .expect("expected vision weights");
        up_mm.finish().unwrap();

        assert_eq!(weights.layers.len(), 1);
        assert!(weights.pre_layernorm_w.is_some());
        assert_eq!(weights.projector.in_features, 16);
        assert_eq!(weights.projector.inter_features, 6);
        assert_eq!(weights.projector.out_features, 8);

        // Verify ls_1.gamma and ls_2.gamma row scaling was folded into out_proj & fc2
        let blk = &weights.layers[0];
        let out_w_slice = unsafe {
            std::slice::from_raw_parts(blk.out_proj_w.as_ptr() as *const u8, vis_h * vis_h * 2)
        };
        for r in 0..vis_h {
            let idx = r * vis_h * 2;
            let got = half::bf16::from_le_bytes([out_w_slice[idx], out_w_slice[idx + 1]]).to_f32();
            assert!((got - 2.0 * ls1_gamma[r]).abs() < 1e-2, "r={} got={}", r, got);
        }
        let out_b_slice = unsafe {
            std::slice::from_raw_parts(
                blk.out_proj_b.as_ref().unwrap().as_ptr() as *const u8,
                vis_h * 2,
            )
        };
        for r in 0..vis_h {
            let got =
                half::bf16::from_le_bytes([out_b_slice[r * 2], out_b_slice[r * 2 + 1]]).to_f32();
            assert!((got - 4.0 * ls1_gamma[r]).abs() < 1e-2);
        }

        let fc2_w_slice = unsafe {
            std::slice::from_raw_parts(blk.fc2_w.as_ptr() as *const u8, vis_h * vis_inter * 2)
        };
        for r in 0..vis_h {
            let idx = r * vis_inter * 2;
            let got = half::bf16::from_le_bytes([fc2_w_slice[idx], fc2_w_slice[idx + 1]]).to_f32();
            assert!((got - 3.0 * ls2_gamma[r]).abs() < 1e-2);
        }

        // Run VisionTower::forward through mock .so
        let mut scratch = VisionScratch::alloc(lib.clone(), &weights).unwrap();
        let png = encode_png(4, 4, [64, 128, 192]);
        let img = decode_and_validate_image(&png, &VisionFetchConfig::default()).unwrap();
        let pre = preprocess_image(&png, &img, &vis_cfg).unwrap();
        let art = VisionTower::forward(&weights, &mut scratch, &lib, &pre, std::ptr::null_mut())
            .unwrap();
        assert_eq!(art.num_tokens, pre.total_tokens);
        assert_eq!(art.hidden_size, llm_h);

        let inspect = unsafe { libloading::Library::new(&so_path) }.unwrap();
        let mock_patch_calls: unsafe extern "C" fn() -> i32 =
            unsafe { *inspect.get(b"mock_patch_calls\0").unwrap() };
        let mock_ln_calls: unsafe extern "C" fn() -> i32 =
            unsafe { *inspect.get(b"mock_ln_calls\0").unwrap() };
        let mock_mha_calls: unsafe extern "C" fn() -> i32 =
            unsafe { *inspect.get(b"mock_mha_calls\0").unwrap() };
        let mock_proj_calls: unsafe extern "C" fn() -> i32 =
            unsafe { *inspect.get(b"mock_proj_calls\0").unwrap() };
        let mock_proj_last_act: unsafe extern "C" fn() -> i32 =
            unsafe { *inspect.get(b"mock_proj_last_act\0").unwrap() };
        unsafe {
            assert_eq!(mock_patch_calls(), 1);
            // ln_pre + ln_1 + ln_2 = 3
            assert_eq!(mock_ln_calls(), 3);
            assert_eq!(mock_mha_calls(), 1);
            // layer MLP + final projector = 2
            assert_eq!(mock_proj_calls(), 2);
            // exact GELU = 2
            assert_eq!(mock_proj_last_act(), 2);
        }
    }

    #[cfg(feature = "native")]
    #[test]
    fn test_inkling2_vision_3d_position_embedding_shapes_mock_so() {
        use crate::inkling_engine::config::InklingConfig;
        use crate::inkling_engine::ffi::KernelLibrary;
        use crate::inkling_engine::safetensors_loader::{
            AsyncWeightUploader, LoadFormat, UnifiedWeightReader,
        };
        use std::process::Command;

        struct DirGuard(std::path::PathBuf);
        impl Drop for DirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn make_bf16_bytes(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            out
        }

        fn write_safetensors(path: &std::path::Path, tensors: &[(&str, Vec<usize>, Vec<u8>)]) {
            let mut meta_parts = Vec::new();
            let mut data = Vec::new();
            for (name, shape, bytes) in tensors {
                let start = data.len();
                data.extend_from_slice(bytes);
                let end = data.len();
                meta_parts.push(format!(
                    r#""{}":{{"dtype":"BF16","shape":{:?},"data_offsets":[{},{}]}}"#,
                    name, shape, start, end
                ));
            }
            let hdr = format!("{{{}}}", meta_parts.join(","));
            let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
            buf.extend_from_slice(hdr.as_bytes());
            buf.extend_from_slice(&data);
            std::fs::write(path, buf).unwrap();
        }

        let tmp_dir = DirGuard(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(format!("test_vis_3d_pos_{}", uuid::Uuid::new_v4())),
        );
        std::fs::create_dir_all(&tmp_dir.0).unwrap();

        let required_zero_stubs = [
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
            "spark_plug_cuda_sync",
            "spark_plug_embedding_lookup_bf16_dev",
            "spark_plug_write_kv_bf16_dev",
            "spark_plug_paged_gqa_rel_decode_bf16_dev",
            "spark_plug_paged_gqa_init_scratch",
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
            "spark_plug_apply_penalties_batch_bf16",
            "spark_plug_apply_logit_bias_batch_bf16",
            "spark_plug_apply_bitmask_clamp_batch_bf16",
            "spark_plug_apply_banned_tokens_batch_bf16",
            "spark_plug_bf16_gemm_epilogue",
        ];

        let mut c_src = String::from(
            "#include <stddef.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n",
        );
        for sym in required_zero_stubs {
            c_src.push_str(&format!("int {}(void) {{ return 0; }}\n", sym));
        }
        c_src.push_str(
            r#"
int spark_plug_cuda_malloc(void** ptr, size_t bytes) {
    *ptr = calloc(1, bytes > 0 ? bytes : 16);
    return (*ptr != NULL) ? 0 : 1;
}
int spark_plug_cuda_free(void* ptr) { free(ptr); return 0; }
int spark_plug_cuda_host_alloc(void** ptr, size_t bytes) {
    *ptr = calloc(1, bytes > 0 ? bytes : 16);
    return (*ptr != NULL) ? 0 : 1;
}
int spark_plug_cuda_host_free(void* ptr) { free(ptr); return 0; }
int spark_plug_cuda_h2d(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0 && dst && src) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_d2h(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0 && dst && src) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_d2d(void* dst, const void* src, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0 && dst && src) memcpy(dst, src, bytes);
    return 0;
}
int spark_plug_cuda_h2d_async(void* dst, const void* src, size_t bytes, void* st) {
    return spark_plug_cuda_h2d(dst, src, bytes, st);
}
int spark_plug_cuda_d2h_async(void* dst, const void* src, size_t bytes, void* st) {
    return spark_plug_cuda_d2h(dst, src, bytes, st);
}
int spark_plug_cuda_memset_zero(void* ptr, size_t bytes, void* st) {
    (void)st;
    if (bytes > 0 && ptr) memset(ptr, 0, bytes);
    return 0;
}
int spark_plug_cuda_stream_create(void** out) {
    *out = calloc(1, 8);
    return (*out != NULL) ? 0 : 1;
}
int spark_plug_cuda_stream_destroy(void* st) { free(st); return 0; }
"#,
        );

        let c_path = tmp_dir.0.join("mock_vis_3d.c");
        let so_path = tmp_dir.0.join("libmock_vis_3d.so");
        std::fs::write(&c_path, c_src).unwrap();
        let cc_out = Command::new("cc")
            .arg("-shared")
            .arg("-fPIC")
            .arg(&c_path)
            .arg("-o")
            .arg(&so_path)
            .output()
            .expect("cc failed");
        assert!(cc_out.status.success(), "{}", String::from_utf8_lossy(&cc_out.stderr));

        let lib = Arc::new(unsafe { KernelLibrary::load(&so_path) }.unwrap());
        let cfg_raw = r#"{
            "model_type": "inkling2_loop",
            "text_config": { "hidden_size": 8 },
            "vision_config": {
                "model_type": "inkling2_vision",
                "text_hidden_size": 8,
                "native_patch_size": 2,
                "adapter_merge_size": 2,
                "projection_hidden_dim": 6,
                "projector_bias": false,
                "hidden_size": 4,
                "num_hidden_layers": 0,
                "num_attention_heads": 2,
                "mlp_ratio": 2.0,
                "posemb_grid_size": 2,
                "layer_norm_eps": 1e-05
            }
        }"#;
        let cfg: InklingConfig = serde_json::from_str(cfg_raw).unwrap();
        let vis_cfg = cfg.parsed_vision_config().unwrap().unwrap();
        let vis_h = 4usize;
        let llm_h = 8usize;

        let base_tensors = |pos_shape: Vec<usize>, pos_vals: Vec<f32>| -> Vec<(&'static str, Vec<usize>, Vec<u8>)> {
            vec![
                (
                    "model.visual.backbone.embeddings.patch_embedding.weight",
                    vec![vis_h, 3 * 2 * 2],
                    make_bf16_bytes(&vec![1.0f32; vis_h * 12]),
                ),
                (
                    "model.visual.backbone.embeddings.position_embedding",
                    pos_shape,
                    make_bf16_bytes(&pos_vals),
                ),
                (
                    "model.visual.proj_in.weight",
                    vec![6, vis_h * 4],
                    make_bf16_bytes(&vec![1.0f32; 6 * vis_h * 4]),
                ),
                (
                    "model.visual.proj_out.weight",
                    vec![llm_h, 6],
                    make_bf16_bytes(&vec![1.0f32; llm_h * 6]),
                ),
            ]
        };

        // 1. Valid 3D [1, 4, vis_h] -> squeezes singleton batch dim and uploads exact bytes
        let d_3d = tmp_dir.0.join("pos_1_4_4");
        std::fs::create_dir_all(&d_3d).unwrap();
        let vals_4: Vec<f32> = (0..(4 * vis_h)).map(|i| (i as f32) * 0.25).collect();
        write_safetensors(
            &d_3d.join("model.safetensors"),
            &base_tensors(vec![1, 4, vis_h], vals_4.clone()),
        );
        let r_3d = UnifiedWeightReader::open_dir(&d_3d, LoadFormat::Safetensors).unwrap();
        let mut up_3d = AsyncWeightUploader::new(lib.clone());
        let w_3d = VisionTowerWeights::load_opt(&r_3d, &lib, &mut up_3d, &vis_cfg, llm_h)
            .unwrap()
            .expect("expected vision weights for [1, 4, 4]");
        up_3d.finish().unwrap();
        let pos_buf = w_3d.pos_embed_w.as_ref().expect("pos_embed_w must be loaded");
        assert_eq!(pos_buf.bytes, 4 * vis_h * 2);
        let got_bytes = unsafe { std::slice::from_raw_parts(pos_buf.as_ptr() as *const u8, pos_buf.bytes) };
        assert_eq!(got_bytes, make_bf16_bytes(&vals_4).as_slice());

        // 2. Valid 3D CLS [1, 5, vis_h] -> strips leading CLS row, keeps 4 patch rows
        let d_cls = tmp_dir.0.join("pos_1_5_4");
        std::fs::create_dir_all(&d_cls).unwrap();
        let mut vals_5 = vec![99.0f32; vis_h];
        vals_5.extend_from_slice(&vals_4);
        write_safetensors(
            &d_cls.join("model.safetensors"),
            &base_tensors(vec![1, 5, vis_h], vals_5),
        );
        let r_cls = UnifiedWeightReader::open_dir(&d_cls, LoadFormat::Safetensors).unwrap();
        let mut up_cls = AsyncWeightUploader::new(lib.clone());
        let w_cls = VisionTowerWeights::load_opt(&r_cls, &lib, &mut up_cls, &vis_cfg, llm_h)
            .unwrap()
            .expect("expected vision weights for [1, 5, 4]");
        up_cls.finish().unwrap();
        let cls_buf = w_cls.pos_embed_w.as_ref().expect("pos_embed_w must be loaded");
        assert_eq!(cls_buf.bytes, 4 * vis_h * 2);
        let got_cls = unsafe { std::slice::from_raw_parts(cls_buf.as_ptr() as *const u8, cls_buf.bytes) };
        assert_eq!(got_cls, make_bf16_bytes(&vals_4).as_slice());

        // 3. Invalid 3D batch [2, 4, vis_h] -> rejected
        let d_bad_b = tmp_dir.0.join("pos_2_4_4");
        std::fs::create_dir_all(&d_bad_b).unwrap();
        write_safetensors(
            &d_bad_b.join("model.safetensors"),
            &base_tensors(vec![2, 4, vis_h], vec![0.0f32; 2 * 4 * vis_h]),
        );
        let r_bad_b = UnifiedWeightReader::open_dir(&d_bad_b, LoadFormat::Safetensors).unwrap();
        let mut up_bad_b = AsyncWeightUploader::new(lib.clone());
        let err_b = VisionTowerWeights::load_opt(&r_bad_b, &lib, &mut up_bad_b, &vis_cfg, llm_h)
            .err()
            .expect("expected [2, 4, 4] rejection");
        assert!(err_b.contains("leading singleton dim 1"), "got: {}", err_b);
        up_bad_b.finish().unwrap();

        // 4. Mismatched hidden_size [1, 4, 2] -> rejected
        let d_bad_h = tmp_dir.0.join("pos_1_4_2");
        std::fs::create_dir_all(&d_bad_h).unwrap();
        write_safetensors(
            &d_bad_h.join("model.safetensors"),
            &base_tensors(vec![1, 4, 2], vec![0.0f32; 4 * 2]),
        );
        let r_bad_h = UnifiedWeightReader::open_dir(&d_bad_h, LoadFormat::Safetensors).unwrap();
        let mut up_bad_h = AsyncWeightUploader::new(lib.clone());
        let err_h = VisionTowerWeights::load_opt(&r_bad_h, &lib, &mut up_bad_h, &vis_cfg, llm_h)
            .err()
            .expect("expected [1, 4, 2] hidden_size rejection");
        assert!(err_h.contains("hidden_size 2 != 4"), "got: {}", err_h);
        up_bad_h.finish().unwrap();
    }
}
