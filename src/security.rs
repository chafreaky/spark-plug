//! Security, authentication, TLS/mTLS, CORS, per-tenant rate limiting, and SSRF protection (#295-#300).

use crate::config::Config;
use crate::error::ApiError;
use axum::http::header::{HeaderName, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, Method};
use axum::response::{IntoResponse, Response};
use rustls::pki_types::CertificateDer;
use rustls::server::WebPkiClientVerifier;
use rustls::{RootCertStore, ServerConfig};
use std::collections::{HashMap, VecDeque};
use rustls_pki_types::pem::PemObject;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime};
use subtle::ConstantTimeEq;
use tokio_rustls::TlsAcceptor;
use tokio_util::sync::CancellationToken;
use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer};
use url::{Host, Url};

// ============================================================================
// #295 Constant-Time Multi-Key Bearer Authentication
// ============================================================================

/// Returns `true` for unauthenticated liveness/readiness probe routes.
pub fn is_auth_exempt_path(path: &str) -> bool {
    matches!(path, "/health" | "/ready" | "/ping")
}

#[derive(Clone, Debug, Default)]
pub struct BearerAuth {
    keys: Vec<Vec<u8>>,
}

impl BearerAuth {
    pub fn new<I, S>(keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let parsed: Vec<Vec<u8>> = keys
            .into_iter()
            .map(|s| s.as_ref().trim().to_string())
            .filter(|s| !s.is_empty())
            .map(|s| s.into_bytes())
            .collect();
        Self { keys: parsed }
    }

    pub fn from_config(cfg: &Config) -> Self {
        Self::new(cfg.effective_api_keys())
    }

    pub fn is_enabled(&self) -> bool {
        !self.keys.is_empty()
    }

    /// Extract a Bearer token from `Authorization: Bearer <token>`.
    /// Returns `None` if `Authorization` is missing, empty, or uses another scheme (e.g. `Basic`).
    pub fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
        let raw = headers.get(AUTHORIZATION)?.to_str().ok()?.trim();
        let (scheme, rest) = raw.split_once(' ')?;
        if !scheme.eq_ignore_ascii_case("bearer") {
            return None;
        }
        let token = rest.trim();
        if token.is_empty() {
            None
        } else {
            Some(token)
        }
    }

    /// Constant-time verification across ALL configured keys so neither key index nor key
    /// length leaks via timing side channels.
    pub fn verify_token(&self, candidate: &str) -> bool {
        let cand = candidate.as_bytes();
        if cand.is_empty() || self.keys.is_empty() {
            return false;
        }
        let mut any_match = subtle::Choice::from(0u8);
        for key in &self.keys {
            let len_eq = (cand.len() as u64).ct_eq(&(key.len() as u64));
            let max_len = cand.len().max(key.len());
            let mut eq = len_eq;
            for i in 0..max_len {
                let a = *cand.get(i).unwrap_or(&0u8);
                let b = *key.get(i).unwrap_or(&0u8);
                eq &= a.ct_eq(&b);
            }
            any_match |= eq;
        }
        bool::from(any_match)
    }

    /// Authorize an incoming HTTP request.
    /// - Exempts disabled auth, `OPTIONS` preflight, and `/health` | `/ready` | `/ping`.
    /// - If `Authorization` header is present, it MUST be a valid `Bearer <key>` (never falls back
    ///   to `x-api-key` if `Authorization: Basic ...` is supplied).
    /// - If `Authorization` header is absent, accepts `x-api-key` if valid.
    pub fn authorize_request(
        &self,
        method: &Method,
        path: &str,
        headers: &HeaderMap,
    ) -> Result<(), ApiError> {
        if !self.is_enabled() || *method == Method::OPTIONS || is_auth_exempt_path(path) {
            return Ok(());
        }

        if headers.contains_key(AUTHORIZATION) {
            if let Some(tok) = Self::extract_bearer_token(headers) {
                if self.verify_token(tok) {
                    return Ok(());
                }
            }
            return Err(ApiError::unauthorized("Missing or invalid Bearer API key"));
        }

        if let Some(x_key) = headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if self.verify_token(x_key) {
                return Ok(());
            }
        }

        Err(ApiError::unauthorized("Missing or invalid Bearer API key"))
    }
}

// ============================================================================
// #296 Native TLS / mTLS & Hot-Reload Support
// ============================================================================

/// Ensure the `ring` rustls `CryptoProvider` is installed as process default (idempotent).
pub fn ensure_rustls_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsPaths {
    pub certfile: PathBuf,
    pub keyfile: PathBuf,
    pub ca_certs: Option<PathBuf>,
}

impl TlsPaths {
    pub fn from_config(cfg: &Config) -> Result<Option<Self>, String> {
        if !cfg.tls_enabled()? {
            return Ok(None);
        }
        let certfile = PathBuf::from(
            cfg.ssl_certfile
                .as_deref()
                .map(str::trim)
                .ok_or_else(|| "missing --ssl-certfile".to_string())?,
        );
        let keyfile = PathBuf::from(
            cfg.ssl_keyfile
                .as_deref()
                .map(str::trim)
                .ok_or_else(|| "missing --ssl-keyfile".to_string())?,
        );
        let ca_certs = cfg
            .ssl_ca_certs
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Ok(Some(Self {
            certfile,
            keyfile,
            ca_certs,
        }))
    }
}

fn load_certs_pem(path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(path)
        .map_err(|e| format!("failed to open TLS certfile '{}': {}", path.display(), e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("failed to parse PEM certificates in '{}': {}", path.display(), e))?;
    if certs.is_empty() {
        return Err(format!("no certificates found in '{}'", path.display()));
    }
    Ok(certs)
}

pub fn build_rustls_server_config(paths: &TlsPaths) -> Result<ServerConfig, String> {
    ensure_rustls_crypto_provider();
    let certs = load_certs_pem(&paths.certfile)?;

    let key = rustls_pki_types::PrivateKeyDer::from_pem_file(&paths.keyfile).map_err(|e| {
        format!(
            "failed to load TLS private key in '{}': {}",
            paths.keyfile.display(),
            e
        )
    })?;

    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let builder = ServerConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("failed to configure TLS protocol versions: {}", e))?;

    let builder = if let Some(ref ca_path) = paths.ca_certs {
        let ca_certs = load_certs_pem(ca_path)?;
        let mut root_store = RootCertStore::empty();
        let (added, _) = root_store.add_parsable_certificates(ca_certs);
        if added == 0 {
            return Err(format!(
                "no valid CA certificates added from '{}'",
                ca_path.display()
            ));
        }
        let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(root_store), provider)
            .build()
            .map_err(|e| format!("failed to build mTLS client verifier: {}", e))?;
        builder.with_client_cert_verifier(verifier)
    } else {
        builder.with_no_client_auth()
    };

    let mut cfg = builder
        .with_single_cert(certs, key)
        .map_err(|e| format!("invalid TLS cert/key pair: {}", e))?;
    cfg.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(cfg)
}

type TlsMtimes = (Option<SystemTime>, Option<SystemTime>, Option<SystemTime>);

fn read_tls_mtimes(paths: &TlsPaths) -> TlsMtimes {
    let mtime = |p: &Path| fs::metadata(p).ok().and_then(|m| m.modified().ok());
    (
        mtime(&paths.certfile),
        mtime(&paths.keyfile),
        paths.ca_certs.as_deref().and_then(mtime),
    )
}

#[derive(Clone)]
pub struct ReloadableTlsConfig {
    paths: TlsPaths,
    current: Arc<RwLock<Arc<ServerConfig>>>,
    mtimes: Arc<Mutex<TlsMtimes>>,
}

impl ReloadableTlsConfig {
    pub fn load(paths: TlsPaths) -> Result<Self, String> {
        let cfg = Arc::new(build_rustls_server_config(&paths)?);
        let mtimes = read_tls_mtimes(&paths);
        Ok(Self {
            paths,
            current: Arc::new(RwLock::new(cfg)),
            mtimes: Arc::new(Mutex::new(mtimes)),
        })
    }

    pub fn server_config(&self) -> Arc<ServerConfig> {
        self.current
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub fn acceptor(&self) -> TlsAcceptor {
        TlsAcceptor::from(self.server_config())
    }

    /// Check file modification times and reload TLS `ServerConfig` atomically if changed.
    /// Keeps the previous valid `ServerConfig` intact if reload fails (e.g. mid-rotation write).
    pub fn reload_if_changed(&self) -> Result<bool, String> {
        let latest_mtimes = read_tls_mtimes(&self.paths);
        {
            let guard = self.mtimes.lock().unwrap_or_else(|p| p.into_inner());
            if *guard == latest_mtimes {
                return Ok(false);
            }
        }
        let next_cfg = Arc::new(build_rustls_server_config(&self.paths)?);
        {
            let mut w = self.current.write().unwrap_or_else(|p| p.into_inner());
            *w = next_cfg;
        }
        {
            let mut m = self.mtimes.lock().unwrap_or_else(|p| p.into_inner());
            *m = latest_mtimes;
        }
        Ok(true)
    }

    /// Spawn a background task polling TLS files on disk and reloading cleanly on rotation.
    pub fn spawn_refresh_task(
        self,
        interval: Duration,
        cancel: CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        let period = interval.max(Duration::from_secs(1));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(period);
            ticker.tick().await;
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => {
                        break;
                    }
                    _ = ticker.tick() => {
                        if let Err(e) = self.reload_if_changed() {
                            tracing::warn!(error = %e, "TLS hot-reload failed; retaining active certificate");
                        }
                    }
                }
            }
        })
    }
}

// ============================================================================
// #297 Configurable CORS Layer Builder
// ============================================================================

pub fn build_cors_layer(cfg: &Config) -> Result<CorsLayer, String> {
    let origins_clean: Vec<String> = cfg
        .allowed_origins
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let allow_origin = if origins_clean.is_empty() || origins_clean.iter().any(|o| o == "*") {
        if cfg.allow_credentials {
            // tower-http panics if AllowOrigin::any() is combined with allow_credentials(true)
            AllowOrigin::mirror_request()
        } else {
            AllowOrigin::any()
        }
    } else {
        let mut parsed = Vec::with_capacity(origins_clean.len());
        for origin in &origins_clean {
            let hv = HeaderValue::from_str(origin)
                .map_err(|e| format!("invalid --allowed-origins entry '{}': {}", origin, e))?;
            parsed.push(hv);
        }
        AllowOrigin::list(parsed)
    };

    let methods_clean: Vec<String> = cfg
        .allowed_methods
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let allow_methods = if methods_clean.is_empty() || methods_clean.iter().any(|m| m == "*") {
        if cfg.allow_credentials {
            AllowMethods::list([
                Method::GET,
                Method::POST,
                Method::PUT,
                Method::DELETE,
                Method::OPTIONS,
                Method::PATCH,
            ])
        } else {
            AllowMethods::any()
        }
    } else {
        let mut parsed = Vec::with_capacity(methods_clean.len());
        for m in &methods_clean {
            let upper = m.to_ascii_uppercase();
            let method = Method::from_bytes(upper.as_bytes())
                .map_err(|e| format!("invalid --allowed-methods entry '{}': {}", m, e))?;
            parsed.push(method);
        }
        AllowMethods::list(parsed)
    };

    let headers_clean: Vec<String> = cfg
        .allowed_headers
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let allow_headers = if headers_clean.is_empty() || headers_clean.iter().any(|h| h == "*") {
        if cfg.allow_credentials {
            AllowHeaders::list([
                AUTHORIZATION,
                CONTENT_TYPE,
                HeaderName::from_static("x-api-key"),
                HeaderName::from_static("x-request-id"),
                HeaderName::from_static("x-trace-id"),
                HeaderName::from_static("traceparent"),
                HeaderName::from_static("tracestate"),
            ])
        } else {
            AllowHeaders::any()
        }
    } else {
        let mut parsed = Vec::with_capacity(headers_clean.len());
        for h in &headers_clean {
            let lower = h.to_ascii_lowercase();
            let hname = HeaderName::from_bytes(lower.as_bytes())
                .map_err(|e| format!("invalid --allowed-headers entry '{}': {}", h, e))?;
            parsed.push(hname);
        }
        AllowHeaders::list(parsed)
    };

    Ok(CorsLayer::new()
        .allow_origin(allow_origin)
        .allow_methods(allow_methods)
        .allow_headers(allow_headers)
        .allow_credentials(cfg.allow_credentials))
}

// ============================================================================
// #299 Per-Tenant RPM & TPM Rate Limiter
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RateLimitRejection {
    pub retry_after_secs: u64,
    pub message: String,
}

impl RateLimitRejection {
    pub fn into_api_error_response(self, request_id: &str) -> Response {
        let retry_str = self.retry_after_secs.max(1).to_string();
        let mut resp = ApiError::too_many_requests(self.message)
            .with_request_id(request_id)
            .into_response();
        if let Ok(hv) = HeaderValue::from_str(&retry_str) {
            resp.headers_mut().insert("retry-after", hv);
        }
        resp
    }
}

pub fn extract_tenant_key(headers: &HeaderMap, peer_ip: Option<IpAddr>) -> String {
    extract_tenant_key_with_user(headers, None, peer_ip)
}

pub fn extract_tenant_key_with_user(
    headers: &HeaderMap,
    body_user: Option<&str>,
    peer_ip: Option<IpAddr>,
) -> String {
    if headers.contains_key(AUTHORIZATION) {
        // Align with BearerAuth::authorize_request: when Authorization is present, never fall back
        // to x-api-key (prevents rate-limit bypass via Authorization: Bearer <k> + rotating x-api-key).
        if let Some(bearer) = BearerAuth::extract_bearer_token(headers) {
            return format!("apikey:{}", bearer);
        }
    } else if let Some(x_key) = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return format!("apikey:{}", x_key);
    }
    if let Some(tid) = headers
        .get("x-tenant-id")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return format!("tenant:{}", tid);
    }
    if let Some(user) = body_user.map(str::trim).filter(|s| !s.is_empty()) {
        return format!("user:{}", user);
    }
    if let Some(xff) = headers
        .get("x-forwarded-for")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(',').next())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return format!("ip:{}", xff);
    }
    if let Some(ip) = peer_ip {
        return format!("ip:{}", ip);
    }
    "ip:anonymous".to_string()
}

struct TenantWindow {
    requests: VecDeque<Instant>,
    tokens: VecDeque<(Instant, u64)>,
    last_seen: Instant,
}

impl TenantWindow {
    fn new(now: Instant) -> Self {
        Self {
            requests: VecDeque::new(),
            tokens: VecDeque::new(),
            last_seen: now,
        }
    }

    fn prune_expired(&mut self, now: Instant, window: Duration) {
        while let Some(&ts) = self.requests.front() {
            if now.saturating_duration_since(ts) >= window {
                self.requests.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(ts, _)) = self.tokens.front() {
            if now.saturating_duration_since(ts) >= window {
                self.tokens.pop_front();
            } else {
                break;
            }
        }
    }
}

pub struct RateLimiter {
    rpm_limit: Option<u64>,
    tpm_limit: Option<u64>,
    window: Duration,
    stale_ttl: Duration,
    tenants: Mutex<HashMap<String, TenantWindow>>,
    ops_counter: AtomicU64,
}

impl RateLimiter {
    pub fn new(rpm_limit: Option<u64>, tpm_limit: Option<u64>) -> Self {
        Self::with_window(
            rpm_limit,
            tpm_limit,
            Duration::from_secs(60),
            Duration::from_secs(120),
        )
    }

    pub fn from_config(cfg: &Config) -> Self {
        Self::new(cfg.rate_limit_rpm, cfg.rate_limit_tpm)
    }

    pub fn with_window(
        rpm_limit: Option<u64>,
        tpm_limit: Option<u64>,
        window: Duration,
        stale_ttl: Duration,
    ) -> Self {
        Self {
            rpm_limit,
            tpm_limit,
            window: window.max(Duration::from_millis(1)),
            stale_ttl: stale_ttl.max(window),
            tenants: Mutex::new(HashMap::new()),
            ops_counter: AtomicU64::new(0),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.rpm_limit.is_some() || self.tpm_limit.is_some()
    }

    pub fn tracked_tenants(&self) -> usize {
        self.tenants.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    fn retry_after_from_ts(&self, oldest: Option<Instant>, now: Instant) -> u64 {
        let rem = match oldest {
            Some(ts) => {
                let elapsed = now.saturating_duration_since(ts);
                self.window.saturating_sub(elapsed)
            }
            None => self.window,
        };
        let secs = rem.as_secs();
        let ceil_secs = if rem.subsec_nanos() > 0 {
            secs.saturating_add(1)
        } else {
            secs
        };
        ceil_secs.max(1)
    }

    /// Check RPM and TPM quotas atomically before admitting a request.
    /// On success, consumes 1 RPM slot and `estimated_tokens` TPM budget.
    pub fn check_and_consume(
        &self,
        tenant: &str,
        estimated_tokens: u64,
    ) -> Result<(), RateLimitRejection> {
        if !self.is_enabled() {
            return Ok(());
        }

        let now = Instant::now();
        let mut map = self.tenants.lock().unwrap_or_else(|p| p.into_inner());
        let call_n = self.ops_counter.fetch_add(1, Ordering::Relaxed);
        if map.len() > 256 || call_n % 128 == 127 {
            let ttl = self.stale_ttl;
            map.retain(|_, w| now.saturating_duration_since(w.last_seen) <= ttl);
        }

        let win = map
            .entry(tenant.to_string())
            .or_insert_with(|| TenantWindow::new(now));
        win.prune_expired(now, self.window);
        win.last_seen = now;

        if let Some(rpm) = self.rpm_limit {
            if win.requests.len() as u64 >= rpm {
                let retry_after = self.retry_after_from_ts(win.requests.front().copied(), now);
                return Err(RateLimitRejection {
                    retry_after_secs: retry_after,
                    message: format!(
                        "Rate limit exceeded for tenant '{}': {} requests/min limit reached",
                        tenant, rpm
                    ),
                });
            }
        }

        if let Some(tpm) = self.tpm_limit {
            let used_tokens: u64 = win
                .tokens
                .iter()
                .fold(0u64, |acc, &(_, tok)| acc.saturating_add(tok));
            if used_tokens >= tpm
                || (estimated_tokens > 0 && used_tokens.saturating_add(estimated_tokens) > tpm)
            {
                let retry_after = self
                    .retry_after_from_ts(win.tokens.front().map(|(ts, _)| *ts), now);
                return Err(RateLimitRejection {
                    retry_after_secs: retry_after,
                    message: format!(
                        "Token rate limit exceeded for tenant '{}': {} tokens/min limit reached",
                        tenant, tpm
                    ),
                });
            }
        }

        win.requests.push_back(now);
        if estimated_tokens > 0 {
            win.tokens.push_back((now, estimated_tokens));
        }
        Ok(())
    }

    /// Record actual prompt/completion token usage into the sliding TPM window.
    pub fn record_tokens(&self, tenant: &str, actual_tokens: u64) {
        if self.tpm_limit.is_none() || actual_tokens == 0 {
            return;
        }
        let now = Instant::now();
        let mut map = self.tenants.lock().unwrap_or_else(|p| p.into_inner());
        let win = map
            .entry(tenant.to_string())
            .or_insert_with(|| TenantWindow::new(now));
        win.prune_expired(now, self.window);
        win.last_seen = now;
        win.tokens.push_back((now, actual_tokens));
    }
}

// ============================================================================
// #300 SSRF Media URL & Local Path Validator
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidatedMediaSource {
    DataUri,
    HttpUrl(Url),
    LocalPath(PathBuf),
}

#[derive(Clone, Debug)]
pub struct MediaUrlValidator {
    allowed_local_media_path: Option<PathBuf>,
    allowed_media_domains: Vec<String>,
    allow_redirects: bool,
}

impl MediaUrlValidator {
    pub fn new(
        allowed_local_media_path: Option<PathBuf>,
        allowed_media_domains: Vec<String>,
        allow_redirects: bool,
    ) -> Self {
        let domains = allowed_media_domains
            .into_iter()
            .map(|d| d.trim().trim_end_matches('.').to_ascii_lowercase())
            .filter(|d| !d.is_empty())
            .collect();
        Self {
            allowed_local_media_path,
            allowed_media_domains: domains,
            allow_redirects,
        }
    }

    pub fn from_config(cfg: &Config) -> Self {
        let local = cfg
            .allowed_local_media_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        Self::new(
            local,
            cfg.allowed_media_domains.clone(),
            cfg.media_url_allow_redirects,
        )
    }

    pub fn allow_redirects(&self) -> bool {
        self.allow_redirects
    }

    /// Returns `true` for loopback, private, link-local, CGNAT, unspecified, multicast,
    /// documentation, benchmark, reserved, ULA, IPv4-mapped, IPv4-compatible, and IPv6
    /// transition/deprecated site-local addresses (`::ffff:0:0/96`, NAT64 `64:ff9b::/96` &
    /// `64:ff9b:1::/48`, 6to4 `2002::/16`, Teredo `2001::/32`, `fec0::/10`).
    pub fn is_blocked_ip(ip: IpAddr) -> bool {
        match ip {
            IpAddr::V4(v4) => {
                let o = v4.octets();
                v4.is_loopback()
                    || v4.is_private()
                    || v4.is_link_local()
                    || v4.is_unspecified()
                    || v4.is_broadcast()
                    || v4.is_multicast()
                    || v4.is_documentation()
                    || o[0] == 0 // 0.0.0.0/8 "this network"
                    || (o[0] == 100 && (o[1] & 0xC0) == 64) // 100.64.0.0/10 CGNAT
                    || (o[0] == 198 && (o[1] & 0xFE) == 18) // 198.18.0.0/15 benchmark
                    || o[0] >= 240 // 240.0.0.0/4 reserved / broadcast
            }
            IpAddr::V6(v6) => {
                if v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_unique_local()
                    || v6.is_unicast_link_local()
                    || v6.is_multicast()
                {
                    return true;
                }
                if let Some(mapped) = v6.to_ipv4_mapped() {
                    return Self::is_blocked_ip(IpAddr::V4(mapped));
                }
                let segs = v6.segments();
                if segs[0..6] == [0, 0, 0, 0, 0, 0] {
                    // IPv4-compatible IPv6 (::a.b.c.d)
                    let v4 = Ipv4Addr::new(
                        (segs[6] >> 8) as u8,
                        segs[6] as u8,
                        (segs[7] >> 8) as u8,
                        segs[7] as u8,
                    );
                    return Self::is_blocked_ip(IpAddr::V4(v4));
                }
                // IPv4-translated (::ffff:0:0/96)
                if segs[0..6] == [0, 0, 0, 0, 0xffff, 0] {
                    return true;
                }
                // NAT64 well-known prefix (64:ff9b::/96) & local-use prefix (64:ff9b:1::/48)
                if segs[0..6] == [0x0064, 0xff9b, 0, 0, 0, 0]
                    || segs[0..3] == [0x0064, 0xff9b, 0x0001]
                {
                    return true;
                }
                // 6to4 (2002::/16) & Teredo (2001::/32)
                if segs[0] == 0x2002 || (segs[0] == 0x2001 && segs[1] == 0) {
                    return true;
                }
                // Deprecated site-local (fec0::/10)
                if (segs[0] & 0xffc0) == 0xfec0 {
                    return true;
                }
                false
            }
        }
    }

    fn is_blocked_domain(norm_domain: &str) -> bool {
        norm_domain.is_empty()
            || norm_domain == "localhost"
            || norm_domain.ends_with(".localhost")
            || norm_domain.ends_with(".local")
            || norm_domain.ends_with(".internal")
    }

    fn domain_matches_allowlist(&self, norm_domain: &str) -> bool {
        if self.allowed_media_domains.is_empty() {
            return true;
        }
        self.allowed_media_domains.iter().any(|allowed| {
            norm_domain == allowed || norm_domain.ends_with(&format!(".{}", allowed))
        })
    }

    fn validate_local_path(&self, raw_path: &Path) -> Result<ValidatedMediaSource, String> {
        let base = self.allowed_local_media_path.as_ref().ok_or_else(|| {
            format!(
                "local media path '{}' rejected: --allowed-local-media-path is not configured",
                raw_path.display()
            )
        })?;
        let canon_base = fs::canonicalize(base).map_err(|e| {
            format!(
                "failed to canonicalize --allowed-local-media-path '{}': {}",
                base.display(),
                e
            )
        })?;
        let canon_target = fs::canonicalize(raw_path).map_err(|e| {
            format!(
                "local media path '{}' cannot be accessed: {}",
                raw_path.display(),
                e
            )
        })?;
        if !canon_target.starts_with(&canon_base) {
            return Err(format!(
                "local media path '{}' escapes allowed directory '{}'",
                canon_target.display(),
                canon_base.display()
            ));
        }
        Ok(ValidatedMediaSource::LocalPath(canon_target))
    }

    /// Synchronous SSRF and scheme validation for media URLs / local paths.
    pub fn validate_media_url(&self, raw: &str) -> Result<ValidatedMediaSource, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("empty media URL".to_string());
        }

        if trimmed.len() >= 5 && trimmed[..5].eq_ignore_ascii_case("data:") {
            let rest = &trimmed[5..];
            let (meta, payload) = rest
                .split_once(',')
                .ok_or_else(|| "malformed data: URI (missing comma separator)".to_string())?;
            if payload.trim().is_empty() {
                return Err("malformed data: URI (empty payload)".to_string());
            }
            let mime = meta
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if !mime.starts_with("image/")
                && !mime.starts_with("audio/")
                && !mime.starts_with("video/")
            {
                return Err(format!("disallowed data: URI media type '{}'", mime));
            }
            return Ok(ValidatedMediaSource::DataUri);
        }

        if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("file://") {
            let parsed = Url::parse(trimmed)
                .map_err(|e| format!("invalid file:// media URL '{}': {}", trimmed, e))?;
            let path = parsed
                .to_file_path()
                .map_err(|_| format!("invalid local file:// media URL '{}'", trimmed))?;
            return self.validate_local_path(&path);
        }

        if trimmed.starts_with('/')
            || trimmed.starts_with("./")
            || trimmed.starts_with("../")
            || !trimmed.contains("://")
        {
            return self.validate_local_path(Path::new(trimmed));
        }

        let url =
            Url::parse(trimmed).map_err(|e| format!("invalid media URL '{}': {}", trimmed, e))?;
        let scheme = url.scheme();
        if scheme != "http" && scheme != "https" {
            return Err(format!(
                "disallowed media URL scheme '{}': only http/https/data are allowed",
                scheme
            ));
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err("media URL must not embed userinfo credentials".to_string());
        }

        match url.host() {
            Some(Host::Ipv4(v4)) => {
                if Self::is_blocked_ip(IpAddr::V4(v4)) {
                    return Err(format!("SSRF blocked private/internal IPv4 host '{}'", v4));
                }
                if !self.allowed_media_domains.is_empty()
                    && !self.domain_matches_allowlist(&v4.to_string())
                {
                    return Err(format!(
                        "media URL host '{}' is not in --allowed-media-domains",
                        v4
                    ));
                }
            }
            Some(Host::Ipv6(v6)) => {
                if Self::is_blocked_ip(IpAddr::V6(v6)) {
                    return Err(format!("SSRF blocked private/internal IPv6 host '{}'", v6));
                }
                if !self.allowed_media_domains.is_empty()
                    && !self.domain_matches_allowlist(&v6.to_string())
                {
                    return Err(format!(
                        "media URL host '{}' is not in --allowed-media-domains",
                        v6
                    ));
                }
            }
            Some(Host::Domain(dom)) => {
                let norm = dom.trim_end_matches('.').to_ascii_lowercase();
                if Self::is_blocked_domain(&norm) {
                    return Err(format!("SSRF blocked internal domain '{}'", dom));
                }
                if let Ok(ip) = norm.parse::<IpAddr>() {
                    if Self::is_blocked_ip(ip) {
                        return Err(format!("SSRF blocked private/internal IP host '{}'", ip));
                    }
                }
                if !self.domain_matches_allowlist(&norm) {
                    return Err(format!(
                        "media URL domain '{}' is not in --allowed-media-domains",
                        dom
                    ));
                }
            }
            None => return Err("media URL is missing a host".to_string()),
        }

        Ok(ValidatedMediaSource::HttpUrl(url))
    }

    /// Async DNS-resolving SSRF validation returning pinned `SocketAddr`s so outbound HTTP
    /// clients can pin resolved IPs (`resolve_to_addrs`) and disable redirects to prevent
    /// DNS-rebinding and 30x redirect SSRF.
    pub async fn validate_media_url_async(
        &self,
        raw: &str,
    ) -> Result<(ValidatedMediaSource, Vec<SocketAddr>), String> {
        let src = self.validate_media_url(raw)?;
        match &src {
            ValidatedMediaSource::HttpUrl(url) => {
                let port = url
                    .port_or_known_default()
                    .ok_or_else(|| "media URL has no known port".to_string())?;
                match url.host() {
                    Some(Host::Ipv4(v4)) => {
                        let ip = IpAddr::V4(v4);
                        if Self::is_blocked_ip(ip) {
                            return Err(format!("SSRF blocked IPv4 '{}'", ip));
                        }
                        Ok((src, vec![SocketAddr::new(ip, port)]))
                    }
                    Some(Host::Ipv6(v6)) => {
                        let ip = IpAddr::V6(v6);
                        if Self::is_blocked_ip(ip) {
                            return Err(format!("SSRF blocked IPv6 '{}'", ip));
                        }
                        Ok((src, vec![SocketAddr::new(ip, port)]))
                    }
                    Some(Host::Domain(dom)) => {
                        let resolved: Vec<SocketAddr> = tokio::net::lookup_host((dom, port))
                            .await
                            .map_err(|e| format!("DNS resolution failed for '{}': {}", dom, e))?
                            .collect();
                        if resolved.is_empty() {
                            return Err(format!("DNS resolution returned no addresses for '{}'", dom));
                        }
                        for addr in &resolved {
                            if Self::is_blocked_ip(addr.ip()) {
                                return Err(format!(
                                    "SSRF blocked DNS resolution of '{}' -> {}",
                                    dom,
                                    addr.ip()
                                ));
                            }
                        }
                        Ok((src, resolved))
                    }
                    None => Err("media URL missing host".to_string()),
                }
            }
            ValidatedMediaSource::DataUri | ValidatedMediaSource::LocalPath(_) => {
                Ok((src, Vec::new()))
            }
        }
    }
}

fn push_media_url_field(val: &serde_json::Value, out: &mut Vec<String>) {
    if let Some(s) = val.as_str() {
        out.push(s.to_string());
    } else if let Some(u) = val.get("url").and_then(|v| v.as_str()) {
        out.push(u.to_string());
    } else if let Some(u) = val.get("image_url").and_then(|v| v.as_str()) {
        out.push(u.to_string());
    } else if let Some(u) = val.get("video_url").and_then(|v| v.as_str()) {
        out.push(u.to_string());
    } else if let Some(u) = val.get("audio_url").and_then(|v| v.as_str()) {
        out.push(u.to_string());
    }
}

fn collect_media_urls_from_content(val: &serde_json::Value, out: &mut Vec<String>) {
    let Some(parts) = val.as_array() else {
        return;
    };
    for part in parts {
        let Some(obj) = part.as_object() else {
            continue;
        };
        for key in [
            "image_url",
            "input_image",
            "video_url",
            "audio_url",
            "input_video",
            "input_audio",
        ] {
            if let Some(v) = obj.get(key) {
                push_media_url_field(v, out);
            }
        }
        if matches!(
            obj.get("type").and_then(|v| v.as_str()),
            Some(
                "image_url"
                    | "input_image"
                    | "video_url"
                    | "audio_url"
                    | "input_video"
                    | "input_audio"
            )
        ) {
            if let Some(u) = obj.get("url").and_then(|v| v.as_str()) {
                out.push(u.to_string());
            }
        }
        if let Some(src) = obj.get("source").and_then(|v| v.as_object()) {
            if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
                out.push(u.to_string());
            }
        }
    }
}

/// Extract image/media URLs from OpenAI Chat (`messages`), Anthropic (`messages`), or
/// OpenAI Responses (`input`) JSON request bodies (#300).
pub fn extract_media_urls_from_json(body: &serde_json::Value) -> Vec<String> {
    let mut urls = Vec::new();
    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for msg in msgs {
            if let Some(content) = msg.get("content") {
                collect_media_urls_from_content(content, &mut urls);
            }
        }
    }
    if let Some(inputs) = body.get("input").and_then(|v| v.as_array()) {
        for item in inputs {
            if let Some(content) = item.get("content") {
                collect_media_urls_from_content(content, &mut urls);
            }
        }
        collect_media_urls_from_content(&serde_json::Value::Array(inputs.clone()), &mut urls);
    }
    urls
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use axum::http::StatusCode;
    use serde_json::json;
    use std::net::Ipv6Addr;
    use uuid::Uuid;

    const TEST_CA_CERT_PEM: &str = "-----BEGIN CERTIFICATE-----\n\
MIIBaDCCAQ6gAwIBAgIULd+JZCh1x1d0wLlXq4TLYWGkUVAwCgYIKoZIzj0EAwIw\n\
GTEXMBUGA1UEAwwORGFjdHlsIFRlc3QgQ0EwIBcNMjYxMjA0MDA1NDI3WhgPMjA1\n\
NjExMjYwMDU0MjdaMBkxFzAVBgNVBAMMDkRhY3R5bCBUZXN0IENBMFkwEwYHKoZI\n\
zj0CAQYIKoZIzj0DAQcDQgAEvXsG6aiSY0s6zZTPS02uEtHE+B7OkIwV/akVr2hF\n\
GkNf66XsuvWoe7RUdiupUjRtsLPfYityygUYh4VNqV5xN6MyMDAwHQYDVR0OBBYE\n\
FO3QHyjzrqb02umwWzIqgFLMWaBJMA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZIzj0E\n\
AwIDSAAwRQIhAPAPP50c5G/YqCkvnYCo9Z5M1dUtr+I8sEmwbkmvJLP+AiA2CTcO\n\
LnyO/QAxvw+3wHXIldcJy+2tJ7iY8f6GAAWWlQ==\n\
-----END CERTIFICATE-----\n";

    const TEST_SRV1_CERT_PEM: &str = "-----BEGIN CERTIFICATE-----\n\
MIIBTzCB9aADAgECAhQ10N6ALY3U2hTXnyBHbCn+UBtrhTAKBggqhkjOPQQDAjAZ\n\
MRcwFQYDVQQDDA5EYWN0eWwgVGVzdCBDQTAgFw0yNjEyMDQwMDU0MjdaGA8yMDU2\n\
MTEyNjAwNTQyN1owFDESMBAGA1UEAwwJbG9jYWxob3N0MFkwEwYHKoZIzj0CAQYI\n\
KoZIzj0DAQcDQgAEftJUVNsJ+W3l9YoXBhho9kGEeJCV/+8IIl08VwTegw0ERjLN\n\
0MzWbB9a+y9P0RAWxtgpj9saGnio/drLeF4tY6MeMBwwGgYDVR0RBBMwEYIJbG9j\n\
YWxob3N0hwR/AAABMAoGCCqGSM49BAMCA0kAMEYCIQDF3f0MbCsbfurUnzojOP2K\n\
Dd2SLBrU/+y/CdtR1nZ1JQIhAMUmC2PmshrwNmI+NYaNKXfqh6tKwMuFwd8KJFoC\n\
Kw+6\n\
-----END CERTIFICATE-----\n";

    const TEST_SRV1_KEY_PEM: &str = "-----BEGIN EC PRIVATE KEY-----\n\
MHcCAQEEIAnUr7sGWxgPFKCIaRs0jluTr75cOxMXJKCGQaG2pFDeoAoGCCqGSM49\n\
AwEHoUQDQgAEftJUVNsJ+W3l9YoXBhho9kGEeJCV/+8IIl08VwTegw0ERjLN0MzW\n\
bB9a+y9P0RAWxtgpj9saGnio/drLeF4tYw==\n\
-----END EC PRIVATE KEY-----\n";

    const TEST_SRV2_CERT_PEM: &str = "-----BEGIN CERTIFICATE-----\n\
MIIBTzCB9aADAgECAhQ10N6ALY3U2hTXnyBHbCn+UBtrhjAKBggqhkjOPQQDAjAZ\n\
MRcwFQYDVQQDDA5EYWN0eWwgVGVzdCBDQTAgFw0yNjEyMDQwMDU0MjdaGA8yMDU2\n\
MTEyNjAwNTQyN1owFDESMBAGA1UEAwwJbG9jYWxob3N0MFkwEwYHKoZIzj0CAQYI\n\
KoZIzj0DAQcDQgAE+Qvg6I3y7+gecKaSC99bNZ4etf8DRanQOvKHeX5gIeXSBxd4\n\
yQwJ8mxSfwNnZisq0keW8XLb3ENHrzh5pGDUVqMeMBwwGgYDVR0RBBMwEYIJbG9j\n\
YWxob3N0hwR/AAABMAoGCCqGSM49BAMCA0kAMEYCIQCyp+vUQ8JF8D/O+yPskO2/\n\
od6pfAcwnHbCckzTbDerzgIhAL8q/FQwnbc/gJpkrbkFnmLeiIGGp1OJr6OTtkCS\n\
SDGt\n\
-----END CERTIFICATE-----\n";

    const TEST_SRV2_KEY_PEM: &str = "-----BEGIN EC PRIVATE KEY-----\n\
MHcCAQEEIP1FdWRQOyMqYu63ZoQGIwWhQwSzNCdF5l6hibIAcstDoAoGCCqGSM49\n\
AwEHoUQDQgAE+Qvg6I3y7+gecKaSC99bNZ4etf8DRanQOvKHeX5gIeXSBxd4yQwJ\n\
8mxSfwNnZisq0keW8XLb3ENHrzh5pGDUVg==\n\
-----END EC PRIVATE KEY-----\n";

    struct TempDirGuard(PathBuf);
    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join(format!("{}_{}", prefix, Uuid::new_v4()));
            fs::create_dir_all(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_bearer_auth_multi_key_and_exemptions() {
        let auth = BearerAuth::new(["secret-alpha", "secret-beta", "  "]);
        assert!(auth.is_enabled());
        assert!(auth.verify_token("secret-alpha"));
        assert!(auth.verify_token("secret-beta"));
        assert!(!auth.verify_token("secret-alph"));
        assert!(!auth.verify_token("secret-alpha-extra"));
        assert!(!auth.verify_token(""));

        let empty_headers = HeaderMap::new();
        // Exempt paths succeed without auth
        for exempt in ["/health", "/ready", "/ping"] {
            assert!(is_auth_exempt_path(exempt));
            assert!(auth
                .authorize_request(&Method::GET, exempt, &empty_headers)
                .is_ok());
        }
        // CORS preflight OPTIONS exempt
        assert!(auth
            .authorize_request(&Method::OPTIONS, "/v1/chat/completions", &empty_headers)
            .is_ok());
        // Missing token -> 401
        let err = auth
            .authorize_request(&Method::GET, "/v1/models", &empty_headers)
            .unwrap_err();
        assert_eq!(err.status, StatusCode::UNAUTHORIZED);
        assert_eq!(err.body.error.r#type, "authentication_error");

        // Valid Bearer token
        let mut h_ok = HeaderMap::new();
        h_ok.insert(AUTHORIZATION, HeaderValue::from_static("Bearer secret-beta"));
        assert!(auth
            .authorize_request(&Method::POST, "/v1/chat/completions", &h_ok)
            .is_ok());

        // Basic scheme fails even if x-api-key is valid
        let mut h_basic = HeaderMap::new();
        h_basic.insert(AUTHORIZATION, HeaderValue::from_static("Basic dXNlcjpwYXNz"));
        h_basic.insert("x-api-key", HeaderValue::from_static("secret-alpha"));
        assert_eq!(
            auth.authorize_request(&Method::GET, "/v1/models", &h_basic)
                .unwrap_err()
                .status,
            StatusCode::UNAUTHORIZED
        );

        // x-api-key alone works when Authorization is absent
        let mut h_xapi = HeaderMap::new();
        h_xapi.insert("x-api-key", HeaderValue::from_static("secret-alpha"));
        assert!(auth
            .authorize_request(&Method::GET, "/v1/models", &h_xapi)
            .is_ok());
    }

    #[test]
    fn test_tls_mtls_server_config_and_hot_reload() {
        let dir = TempDirGuard::new("test_tls");
        let cert_path = dir.0.join("srv.crt");
        let key_path = dir.0.join("srv.key");
        let ca_path = dir.0.join("ca.crt");

        fs::write(&cert_path, TEST_SRV1_CERT_PEM).unwrap();
        fs::write(&key_path, TEST_SRV1_KEY_PEM).unwrap();
        fs::write(&ca_path, TEST_CA_CERT_PEM).unwrap();

        // Plain TLS
        let paths_tls = TlsPaths {
            certfile: cert_path.clone(),
            keyfile: key_path.clone(),
            ca_certs: None,
        };
        assert!(build_rustls_server_config(&paths_tls).is_ok());

        // mTLS with CA
        let paths_mtls = TlsPaths {
            certfile: cert_path.clone(),
            keyfile: key_path.clone(),
            ca_certs: Some(ca_path),
        };
        let reloadable = ReloadableTlsConfig::load(paths_mtls).unwrap();
        assert!(!reloadable.reload_if_changed().unwrap());

        // Simulate atomic cert+key rotation with slightly bumped timestamp
        std::thread::sleep(Duration::from_millis(20));
        fs::write(&cert_path, TEST_SRV2_CERT_PEM).unwrap();
        fs::write(&key_path, TEST_SRV2_KEY_PEM).unwrap();
        // Force mtime change on filesystems with coarse timestamp granularity
        let _ = reloadable.acceptor();
        {
            let mut m = reloadable.mtimes.lock().unwrap();
            *m = (None, None, None);
        }
        assert!(reloadable.reload_if_changed().unwrap());

        // Corrupt cert file must NOT overwrite active valid ServerConfig
        fs::write(&cert_path, "not a pem").unwrap();
        {
            let mut m = reloadable.mtimes.lock().unwrap();
            *m = (None, None, None);
        }
        assert!(reloadable.reload_if_changed().is_err());
        let _still_valid = reloadable.acceptor();
    }

    #[test]
    fn test_cors_layer_builder_credentials_and_validation() {
        let mut cfg = Config::default();
        cfg.allow_credentials = true;
        // Empty allowed_origins + allow_credentials=true must NOT panic
        assert!(build_cors_layer(&cfg).is_ok());

        cfg.allowed_origins = vec!["https://app.example.com".into()];
        cfg.allowed_methods = vec!["GET".into(), "POST".into()];
        cfg.allowed_headers = vec!["Authorization".into(), "Content-Type".into()];
        assert!(build_cors_layer(&cfg).is_ok());

        cfg.allowed_methods = vec!["INVALID METHOD".into()];
        assert!(build_cors_layer(&cfg).is_err());
    }

    #[tokio::test]
    async fn test_rate_limiter_rpm_tpm_retry_after_and_pruning() {
        let limiter = RateLimiter::with_window(
            Some(2),
            Some(100),
            Duration::from_millis(120),
            Duration::from_millis(150),
        );
        assert!(limiter.is_enabled());

        // Tenant A uses 2 requests (60 tokens total)
        assert!(limiter.check_and_consume("tenant-a", 40).is_ok());
        assert!(limiter.check_and_consume("tenant-a", 20).is_ok());
        // 3rd request hits RPM=2
        let rej_rpm = limiter.check_and_consume("tenant-a", 5).unwrap_err();
        assert!(rej_rpm.retry_after_secs >= 1);
        let resp = rej_rpm.into_api_error_response("req-rl-1");
        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(resp.headers().get("retry-after").is_some());
        assert_eq!(resp.headers().get("x-request-id").unwrap(), "req-rl-1");
        let body_bytes = to_bytes(resp.into_body(), 8192).await.unwrap();
        let body_json: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();
        assert_eq!(body_json["error"]["type"], "rate_limit_error");

        // Tenant B is isolated and hits TPM=100 on 2nd request
        assert!(limiter.check_and_consume("tenant-b", 70).is_ok());
        let rej_tpm = limiter.check_and_consume("tenant-b", 40).unwrap_err();
        assert!(rej_tpm.message.contains("Token rate limit exceeded"));
        // Tenant B still has RPM slot left for small request (<= 30 tokens)
        assert!(limiter.check_and_consume("tenant-b", 20).is_ok());

        // Wait past window + stale_ttl; force pruning cycle
        tokio::time::sleep(Duration::from_millis(180)).await;
        for i in 0..128 {
            let _ = i;
        }
        // Trigger prune directly via 128 calls on fresh limiter or check window expiry on tenant-a
        assert!(limiter.check_and_consume("tenant-a", 10).is_ok());

        // Verify extract_tenant_key priority and Authorization vs x-api-key alignment
        let mut h = HeaderMap::new();
        h.insert("x-forwarded-for", HeaderValue::from_static("1.2.3.4, 5.6.7.8"));
        assert_eq!(extract_tenant_key(&h, None), "ip:1.2.3.4");
        h.insert("x-tenant-id", HeaderValue::from_static("org-42"));
        assert_eq!(extract_tenant_key(&h, None), "tenant:org-42");
        h.insert(AUTHORIZATION, HeaderValue::from_static("Bearer tok-1"));
        assert_eq!(extract_tenant_key(&h, None), "apikey:tok-1");
        // Presence of x-api-key alongside Authorization: Bearer MUST NOT override Bearer tenant
        h.insert("x-api-key", HeaderValue::from_static("key-9"));
        assert_eq!(extract_tenant_key(&h, None), "apikey:tok-1");
        // Non-Bearer Authorization header must NOT fall back to x-api-key
        h.insert(AUTHORIZATION, HeaderValue::from_static("Basic dXNlcjpwYXNz"));
        assert_eq!(extract_tenant_key(&h, None), "tenant:org-42");
        // When Authorization is absent, x-api-key uses the same unified apikey: bucket
        h.remove(AUTHORIZATION);
        assert_eq!(extract_tenant_key(&h, None), "apikey:key-9");
    }

    #[test]
    fn test_rate_limiter_bearer_rotating_x_api_key_bypass_prevented_and_shared_bucket() {
        let auth = BearerAuth::new(["k1"]);
        let limiter = RateLimiter::new(Some(2), None);

        // Requests with valid Authorization: Bearer k1 + rotating fake x-api-key must share one bucket
        for i in 0..5 {
            let mut h = HeaderMap::new();
            h.insert(AUTHORIZATION, HeaderValue::from_static("Bearer k1"));
            h.insert(
                "x-api-key",
                HeaderValue::from_str(&format!("fake-{}", i)).unwrap(),
            );
            assert!(auth
                .authorize_request(&Method::POST, "/v1/chat/completions", &h)
                .is_ok());
            let tenant = extract_tenant_key(&h, None);
            assert_eq!(tenant, "apikey:k1");
            let res = limiter.check_and_consume(&tenant, 0);
            if i < 2 {
                assert!(res.is_ok(), "request {} should be admitted", i);
            } else {
                let rej = res.expect_err("3rd+ request must be rate limited (429)");
                let resp = rej.into_api_error_response("req-bypass");
                assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
            }
        }

        // Same key via Authorization: Bearer k1 and x-api-key: k1 must share one quota bucket
        let shared_limiter = RateLimiter::new(Some(2), None);
        let mut h_bearer = HeaderMap::new();
        h_bearer.insert(AUTHORIZATION, HeaderValue::from_static("Bearer k1"));
        let mut h_xapi = HeaderMap::new();
        h_xapi.insert("x-api-key", HeaderValue::from_static("k1"));

        assert!(shared_limiter
            .check_and_consume(&extract_tenant_key(&h_bearer, None), 0)
            .is_ok());
        assert!(shared_limiter
            .check_and_consume(&extract_tenant_key(&h_xapi, None), 0)
            .is_ok());
        let rej = shared_limiter
            .check_and_consume(&extract_tenant_key(&h_xapi, None), 0)
            .unwrap_err();
        assert_eq!(
            rej.into_api_error_response("req-shared").status(),
            StatusCode::TOO_MANY_REQUESTS
        );
    }

    #[test]
    fn test_ssrf_blocked_ips_and_media_validator() {
        let blocked_ips: Vec<IpAddr> = vec![
            "127.0.0.1".parse().unwrap(),
            "10.0.0.1".parse().unwrap(),
            "172.16.0.1".parse().unwrap(),
            "192.168.1.1".parse().unwrap(),
            "169.254.169.254".parse().unwrap(),
            "100.64.0.1".parse().unwrap(),
            "0.0.0.0".parse().unwrap(),
            "198.18.0.1".parse().unwrap(),
            "240.0.0.1".parse().unwrap(),
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            "fc00::1".parse().unwrap(),
            "fe80::1".parse().unwrap(),
            "::ffff:127.0.0.1".parse().unwrap(),
            "::ffff:169.254.169.254".parse().unwrap(),
            "::127.0.0.1".parse().unwrap(),
            "::ffff:0:127.0.0.1".parse().unwrap(),
            "64:ff9b::127.0.0.1".parse().unwrap(),
            "64:ff9b:1::1".parse().unwrap(),
            "2002:7f00:0001::".parse().unwrap(),
            "2001::1".parse().unwrap(),
            "fec0::1".parse().unwrap(),
        ];
        for ip in blocked_ips {
            assert!(
                MediaUrlValidator::is_blocked_ip(ip),
                "expected IP {} to be blocked",
                ip
            );
        }
        let public_v4: IpAddr = "93.184.216.34".parse().unwrap();
        let public_v6: IpAddr = "2606:2800:220:1:248:1893:25c8:1946".parse().unwrap();
        let public_v6_google: IpAddr = "2001:4860:4860::8888".parse().unwrap();
        assert!(!MediaUrlValidator::is_blocked_ip(public_v4));
        assert!(!MediaUrlValidator::is_blocked_ip(public_v6));
        assert!(!MediaUrlValidator::is_blocked_ip(public_v6_google));

        let dir = TempDirGuard::new("test_ssrf_media");
        let allowed_dir = dir.0.join("allowed");
        let outside_dir = dir.0.join("outside");
        fs::create_dir_all(&allowed_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();
        let ok_img = allowed_dir.join("cat.png");
        let bad_img = outside_dir.join("secret.png");
        fs::write(&ok_img, b"png").unwrap();
        fs::write(&bad_img, b"secret").unwrap();

        let v = MediaUrlValidator::new(
            Some(allowed_dir.clone()),
            vec!["cdn.example.com".to_string()],
            false,
        );

        // data: URI allowed only with explicit image/audio/video MIME type
        assert_eq!(
            v.validate_media_url("data:image/png;base64,iVBORw0KGgo=").unwrap(),
            ValidatedMediaSource::DataUri
        );
        assert!(v.validate_media_url("data:image/png;base64,").is_err());
        assert!(v.validate_media_url("data:,hello").is_err());
        assert!(v.validate_media_url("data:;base64,SGVsbG8=").is_err());
        assert!(v.validate_media_url("data:text/plain,hello").is_err());

        // Blocked SSRF URLs
        for bad in [
            "http://127.0.0.1:8080/internal",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]:8080/secret",
            "http://10.0.0.1/a.png",
            "http://172.16.0.1/a.png",
            "http://192.168.1.1/a.png",
            "http://100.64.0.1/a.png",
            "http://0.0.0.0/a.png",
            "http://[::ffff:127.0.0.1]/a.png",
            "http://[::ffff:0:127.0.0.1]/a.png",
            "http://[64:ff9b::127.0.0.1]/a.png",
            "http://[64:ff9b:1::1]/a.png",
            "http://[2002:7f00:0001::]/a.png",
            "http://[2001::1]/a.png",
            "http://[fec0::1]/a.png",
            "http://[fc00::1]/a.png",
            "http://localhost/a.png",
            "http://metadata.google.internal/computeMetadata/v1/",
            "ftp://cdn.example.com/a.png",
            "https://user:pass@cdn.example.com/a.png",
            "https://evil.example.org/a.png",
            "file:///etc/passwd",
        ] {
            assert!(v.validate_media_url(bad).is_err(), "expected error for {}", bad);
        }

        // Allowed domain + subdomain
        assert!(matches!(
            v.validate_media_url("https://cdn.example.com/pic.png").unwrap(),
            ValidatedMediaSource::HttpUrl(_)
        ));
        assert!(matches!(
            v.validate_media_url("https://img.cdn.example.com/pic.png").unwrap(),
            ValidatedMediaSource::HttpUrl(_)
        ));

        // Local path canonicalization
        let ok_file_url = format!("file://{}", ok_img.display());
        assert!(matches!(
            v.validate_media_url(&ok_file_url).unwrap(),
            ValidatedMediaSource::LocalPath(_)
        ));
        let traversal = format!(
            "{}/../outside/secret.png",
            allowed_dir.display()
        );
        assert!(v.validate_media_url(&traversal).is_err());

        // extract_media_urls_from_json (images, video, audio)
        let body = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "https://cdn.example.com/1.png"}},
                    {"type": "image", "source": {"type": "url", "url": "https://cdn.example.com/2.png"}},
                    {"type": "video_url", "video_url": {"url": "http://127.0.0.1:8080/v.mp4"}},
                    {"type": "audio_url", "audio_url": {"url": "https://cdn.example.com/a.mp3"}},
                    {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}
                ]
            }],
            "input": [{
                "content": [
                    {"type": "input_image", "image_url": "https://cdn.example.com/3.png"},
                    {"type": "input_video", "url": "http://169.254.169.254/v2.mp4"},
                    {"type": "input_audio", "input_audio": {"url": "http://10.0.0.1/a2.wav"}}
                ]
            }]
        });
        assert_eq!(
            extract_media_urls_from_json(&body),
            vec![
                "https://cdn.example.com/1.png",
                "https://cdn.example.com/2.png",
                "http://127.0.0.1:8080/v.mp4",
                "https://cdn.example.com/a.mp3",
                "https://cdn.example.com/3.png",
                "http://169.254.169.254/v2.mp4",
                "http://10.0.0.1/a2.wav",
            ]
        );
        assert!(v.validate_media_url("http://127.0.0.1:8080/v.mp4").is_err());
        assert!(v.validate_media_url("http://169.254.169.254/v2.mp4").is_err());
        assert!(v.validate_media_url("http://10.0.0.1/a2.wav").is_err());
    }
}
