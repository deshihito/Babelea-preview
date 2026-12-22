//! Zero-dependency pure-Rust `std::net::TcpStream` HTTP/1.1 client for a local
//! RustXNG metasearch instance (`127.0.0.1` / `[::1]` / `localhost`).
//!
//! ## Architectural & Security Guarantees
//! - **Zero external HTTP/TLS crates**: uses only [`std::net::TcpStream`] and
//!   Babelea's built-in [`crate::serve::parse_json`].
//! - **Strict loopback SSRF guard**: by default, only `http://` endpoints resolving
//!   exclusively to loopback addresses (`127.0.0.1`, `[::1]`, `localhost`) are permitted.
//! - **Service verification**: [`RustXngClient::fetch_config`] verifies that `/config`
//!   reports a `version` string starting with `"RustXNG"`, preventing accidental
//!   communication with unrelated localhost services.
//! - **Bounded I/O**: enforces explicit connect/read timeouts, header byte caps, and
//!   response body byte caps across both `Content-Length` and `Transfer-Encoding: chunked`.

use crate::serve::{parse_json, JsonVal};
use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// Default TCP port used by a local RustXNG instance.
pub const DEFAULT_RUSTXNG_PORT: u16 = 29483;

/// Default localhost base URL for RustXNG.
pub const DEFAULT_RUSTXNG_BASE_URL: &str = "http://127.0.0.1:29483";

/// Default TCP connect timeout (3 seconds).
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);

/// Default TCP read/write timeout (15 seconds).
pub const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// Default maximum HTTP response body size in bytes (4 MiB).
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Maximum HTTP response header section size in bytes (64 KiB).
const MAX_HEADER_BYTES: usize = 64 * 1024;

/// Maximum chunk size header line length in bytes.
const MAX_CHUNK_LINE_BYTES: usize = 1024;

/// Maximum number of consecutive 1xx interim responses tolerated before a final response.
const MAX_INTERIM_RESPONSES: usize = 8;

/// Maximum number of chunked trailer header lines tolerated after the terminating `0` chunk.
const MAX_TRAILER_LINES: usize = 64;

/// Errors returned by [`RustXngClient`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RustXngError {
    /// The configured base URL is malformed or contains invalid characters.
    InvalidBaseUrl(String),
    /// A non-`http://` scheme was supplied.
    SchemeNotAllowed(String),
    /// The host is not a loopback address while loopback-only SSRF protection is enabled.
    NonLoopbackForbidden { host: String },
    /// Establishing a TCP connection failed.
    ConnectFailed(String),
    /// Socket read or write timed out.
    Timeout(String),
    /// General socket I/O error.
    IoError(String),
    /// The HTTP response was syntactically invalid or truncated.
    MalformedHttp(String),
    /// The server returned a non-2xx HTTP status code.
    HttpStatus {
        status: u16,
        reason: String,
        body_preview: String,
    },
    /// The response body exceeded [`RustXngConfig::max_response_bytes`].
    ResponseTooLarge { limit: usize },
    /// Parsing the JSON payload failed.
    JsonParseError(String),
    /// `/config` did not report a `version` string starting with `"RustXNG"`.
    WrongService { found_version: Option<String> },
}

impl fmt::Display for RustXngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBaseUrl(msg) => write!(f, "invalid RustXNG base URL: {msg}"),
            Self::SchemeNotAllowed(scheme) => {
                write!(f, "unsupported URL scheme '{scheme}'; only http:// is permitted")
            }
            Self::NonLoopbackForbidden { host } => write!(
                f,
                "SSRF guard blocked non-loopback host '{host}' (only 127.0.0.1, [::1], or localhost are allowed)"
            ),
            Self::ConnectFailed(msg) => write!(f, "TCP connect failed: {msg}"),
            Self::Timeout(msg) => write!(f, "HTTP request timed out: {msg}"),
            Self::IoError(msg) => write!(f, "HTTP I/O error: {msg}"),
            Self::MalformedHttp(msg) => write!(f, "malformed HTTP/1.1 response: {msg}"),
            Self::HttpStatus {
                status,
                reason,
                body_preview,
            } => write!(f, "HTTP {status} {reason}: {body_preview}"),
            Self::ResponseTooLarge { limit } => {
                write!(f, "HTTP response body exceeded max_response_bytes limit ({limit} bytes)")
            }
            Self::JsonParseError(msg) => write!(f, "failed to parse RustXNG JSON response: {msg}"),
            Self::WrongService { found_version } => match found_version {
                Some(v) => write!(
                    f,
                    "service at endpoint is not RustXNG (expected version starting with \"RustXNG\", found \"{v}\")"
                ),
                None => write!(
                    f,
                    "service at endpoint is not RustXNG (missing string field \"version\" in /config)"
                ),
            },
        }
    }
}

impl std::error::Error for RustXngError {}

/// Configuration for [`RustXngClient`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustXngConfig {
    /// Base URL of the RustXNG HTTP server (default: `http://127.0.0.1:29483`).
    pub base_url: String,
    /// TCP connect timeout.
    pub connect_timeout: Duration,
    /// TCP socket read and write timeout.
    pub read_timeout: Duration,
    /// Hard upper bound on response body bytes (applies to both `Content-Length` and chunked responses).
    pub max_response_bytes: usize,
    /// When `false` (default), strictly rejects any non-loopback host or resolved IP address.
    pub allow_non_loopback: bool,
}

impl Default for RustXngConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_RUSTXNG_BASE_URL.to_string(),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            read_timeout: DEFAULT_READ_TIMEOUT,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            allow_non_loopback: false,
        }
    }
}

/// Parsed and validated HTTP endpoint derived from [`RustXngConfig::base_url`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedEndpoint {
    host: String,
    port: u16,
    is_ipv6_literal: bool,
    base_path: String,
}

/// Link-local addresses (`169.254.0.0/16`, `fe80::/10`) include the cloud metadata service.
fn is_forbidden_ipv4(v4: Ipv4Addr) -> bool {
    let oct = v4.octets();
    v4.is_unspecified()
        || oct[0] == 0
        || v4.is_link_local()
        || (oct[0] == 100 && (oct[1] & 0xc0) == 64)
        || (oct[0] == 192 && oct[1] == 0 && oct[2] == 0)
        || (oct[0] == 198 && (oct[1] == 18 || oct[1] == 19))
        || (oct[0] == 192 && oct[1] == 0 && oct[2] == 2)
        || (oct[0] == 198 && oct[1] == 51 && oct[2] == 100)
        || (oct[0] == 203 && oct[1] == 0 && oct[2] == 113)
        || oct[0] >= 240
}

fn is_link_local(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_ipv4(v4),
        IpAddr::V6(v6) => {
            if v6.is_loopback() {
                return false;
            }
            if v6.is_unspecified() {
                return true;
            }
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_forbidden_ipv4(v4);
            }
            let s = v6.segments();
            if s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0 && s[4] == 0 && s[5] == 0 {
                let embedded = Ipv4Addr::new(
                    (s[6] >> 8) as u8,
                    s[6] as u8,
                    (s[7] >> 8) as u8,
                    s[7] as u8,
                );
                return is_forbidden_ipv4(embedded);
            }
            if s[0] & 0xffc0 == 0xfe80 {
                return true;
            }
            if s[0] & 0xfe00 == 0xfc00 {
                return true;
            }
            if (s[0] == 0x0064
                && s[1] == 0xff9b
                && s[2] == 0
                && s[3] == 0
                && s[4] == 0
                && s[5] == 0)
                || (s[0] == 0x0064 && s[1] == 0xff9b && s[2] == 0x0001)
            {
                return true;
            }
            if s[0] == 0x2001 && s[1] == 0x0db8 {
                return true;
            }
            false
        }
    }
}

fn link_local_error(ip: IpAddr) -> RustXngError {
    RustXngError::InvalidBaseUrl(format!(
        "link-local or reserved address {ip} is not permitted"
    ))
}

impl ParsedEndpoint {
    fn host_header(&self) -> String {
        if self.is_ipv6_literal {
            if self.port == 80 {
                format!("[{}]", self.host)
            } else {
                format!("[{}]:{}", self.host, self.port)
            }
        } else if self.port == 80 {
            self.host.clone()
        } else {
            format!("{}:{}", self.host, self.port)
        }
    }

    fn resolve_addrs(&self, allow_non_loopback: bool) -> Result<Vec<SocketAddr>, RustXngError> {
        let lookup = (self.host.as_str(), self.port);
        let addrs: Vec<SocketAddr> = lookup
            .to_socket_addrs()
            .map_err(|e| RustXngError::ConnectFailed(format!("DNS/address resolution failed: {e}")))?
            .collect();
        if addrs.is_empty() {
            return Err(RustXngError::ConnectFailed(format!(
                "no socket addresses resolved for {}:{}",
                self.host, self.port
            )));
        }
        if let Some(addr) = addrs.iter().find(|a| is_link_local(a.ip())) {
            return Err(link_local_error(addr.ip()));
        }
        if !allow_non_loopback {
            for addr in &addrs {
                if !addr.ip().is_loopback() {
                    return Err(RustXngError::NonLoopbackForbidden {
                        host: format!("{} -> {}", self.host, addr.ip()),
                    });
                }
            }
        }
        Ok(addrs)
    }
}

fn parse_and_validate_endpoint(
    base_url: &str,
    allow_non_loopback: bool,
) -> Result<ParsedEndpoint, RustXngError> {
    let trimmed = base_url.trim();
    if trimmed.is_empty() {
        return Err(RustXngError::InvalidBaseUrl("empty URL".to_string()));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(RustXngError::InvalidBaseUrl(
            "URL contains control or whitespace characters".to_string(),
        ));
    }

    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return Err(RustXngError::InvalidBaseUrl(
            "missing http:// scheme".to_string(),
        ));
    };
    if !scheme.eq_ignore_ascii_case("http") {
        return Err(RustXngError::SchemeNotAllowed(scheme.to_string()));
    }

    if rest.contains('?') || rest.contains('#') {
        return Err(RustXngError::InvalidBaseUrl(
            "base URL must not include query or fragment".to_string(),
        ));
    }

    let (authority, raw_path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    if authority.is_empty() {
        return Err(RustXngError::InvalidBaseUrl("missing host".to_string()));
    }
    if authority.contains('@') {
        return Err(RustXngError::InvalidBaseUrl(
            "userinfo (@) is not permitted in base URL".to_string(),
        ));
    }

    let (host, port, is_ipv6_literal) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return Err(RustXngError::InvalidBaseUrl(
                "unclosed IPv6 bracket in host".to_string(),
            ));
        };
        let ipv6_str = &after_open[..close_idx];
        let ipv6: std::net::Ipv6Addr = ipv6_str.parse().map_err(|_| {
            RustXngError::InvalidBaseUrl(format!("invalid IPv6 literal '[{ipv6_str}]'"))
        })?;
        let trailing = &after_open[close_idx + 1..];
        let port = if trailing.is_empty() {
            80
        } else if let Some(port_str) = trailing.strip_prefix(':') {
            port_str.parse::<u16>().map_err(|_| {
                RustXngError::InvalidBaseUrl(format!("invalid port '{port_str}'"))
            })?
        } else {
            return Err(RustXngError::InvalidBaseUrl(format!(
                "unexpected characters after IPv6 host: '{trailing}'"
            )));
        };
        if port == 0 {
            return Err(RustXngError::InvalidBaseUrl("port 0 is invalid".to_string()));
        }
        (ipv6.to_string(), port, true)
    } else {
        let (h, p) = match authority.rsplit_once(':') {
            Some((h_part, p_part)) => {
                let port = p_part.parse::<u16>().map_err(|_| {
                    RustXngError::InvalidBaseUrl(format!("invalid port '{p_part}'"))
                })?;
                (h_part, port)
            }
            None => (authority, 80),
        };
        if h.is_empty() {
            return Err(RustXngError::InvalidBaseUrl("empty host".to_string()));
        }
        if p == 0 {
            return Err(RustXngError::InvalidBaseUrl("port 0 is invalid".to_string()));
        }
        (h.to_string(), p, false)
    };

    if !allow_non_loopback && !is_allowed_loopback_host(&host) {
        return Err(RustXngError::NonLoopbackForbidden { host });
    }
    if let Some(ip) = host.parse().ok().filter(|ip| is_link_local(*ip)) {
        return Err(link_local_error(ip));
    }

    if has_parent_segment(raw_path) {
        return Err(RustXngError::InvalidBaseUrl(
            "base URL path must not contain '..'".to_string(),
        ));
    }
    let base_path = raw_path.trim_end_matches('/').to_string();

    Ok(ParsedEndpoint {
        host,
        port,
        is_ipv6_literal,
        base_path,
    })
}

/// Whether `path` has a `..` segment, with the dots and separators plain or percent-encoded.
fn has_parent_segment(path: &str) -> bool {
    path.to_ascii_lowercase()
        .replace("%2e", ".")
        .replace("%2f", "/")
        .replace("%5c", "/")
        .replace("%3b", ";")
        .split(['/', '\\'])
        .any(|segment| segment.split(';').next().unwrap_or("") == "..")
}

#[cfg(test)]
mod base_path_tests {
    use super::parse_and_validate_endpoint;

    #[test]
    fn parent_segments_are_rejected_in_every_spelling() {
        for path in [
            "/api/../admin",
            "/..",
            "/api/%2e%2E/admin",
            "/api/.%2e",
            "/api%2f..%2Fadmin",
            "/api\\..\\admin",
            "/api%5c%2e%2e%5cadmin",
        ] {
            let url = format!("http://127.0.0.1:8080{path}");
            assert!(parse_and_validate_endpoint(&url, false).is_err(), "{url}");
        }
        for path in ["", "/api", "/v1..2/search", "/a%20b/"] {
            let url = format!("http://127.0.0.1:8080{path}");
            let endpoint = parse_and_validate_endpoint(&url, false).unwrap();
            assert_eq!(endpoint.base_path, path.trim_end_matches('/'));
        }
    }
}

fn is_allowed_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        Ok(ip) => ip.is_loopback(),
        Err(_) => false,
    }
}

/// RFC 3986 percent-encoding for URL query parameter values.
///
/// Unreserved characters (`A-Z`, `a-z`, `0-9`, `-`, `_`, `.`, `~`) are preserved verbatim;
/// all other UTF-8 bytes are emitted as uppercase `%XX` escapes.
pub fn percent_encode(input: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// Response returned by `GET /healthz`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HealthzResponse {
    pub status_code: u16,
    pub body: String,
    pub ok: bool,
}

/// Verified response returned by `GET /config`.
#[derive(Clone, Debug, PartialEq)]
pub struct RustXngServiceConfig {
    /// Service version string verified to start with `"RustXNG"`.
    pub version: String,
    /// Configured engine names reported by `/config`, if present.
    pub engines: Vec<String>,
    /// Full parsed JSON body from `/config`.
    pub raw_json: JsonVal,
}

/// Parameters for `GET /search?format=json&...`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RustXngSearchRequest {
    pub query: String,
    pub max_results: Option<usize>,
    pub include_domains: Vec<String>,
    pub categories: Option<String>,
    pub language: Option<String>,
    pub pageno: Option<u32>,
}

impl RustXngSearchRequest {
    /// Construct a new search request with the given query string.
    pub fn new(query: impl Into<String>) -> Self {
        Self {
            query: query.into(),
            ..Self::default()
        }
    }

    /// Encode this request into a `/search?...` path-and-query string.
    pub fn to_path_and_query(&self) -> String {
        let mut qs = format!("/search?format=json&q={}", percent_encode(&self.query));
        if let Some(max_res) = self.max_results {
            qs.push_str(&format!("&max_results={max_res}"));
        }
        let clean_domains: Vec<&str> = self
            .include_domains
            .iter()
            .map(|d| d.trim())
            .filter(|d| !d.is_empty())
            .collect();
        if !clean_domains.is_empty() {
            qs.push_str("&include_domains=");
            qs.push_str(&percent_encode(&clean_domains.join(",")));
        }
        if let Some(ref cats) = self.categories {
            if !cats.trim().is_empty() {
                qs.push_str("&categories=");
                qs.push_str(&percent_encode(cats.trim()));
            }
        }
        if let Some(ref lang) = self.language {
            if !lang.trim().is_empty() {
                qs.push_str("&language=");
                qs.push_str(&percent_encode(lang.trim()));
            }
        }
        if let Some(page) = self.pageno {
            qs.push_str(&format!("&pageno={page}"));
        }
        qs
    }
}

/// One search result item returned by RustXNG `/search?format=json`.
#[derive(Clone, Debug, PartialEq)]
pub struct RustXngResult {
    pub title: String,
    pub url: String,
    pub content: String,
    pub body: Option<String>,
    pub engine: Option<String>,
    pub engines: Vec<String>,
    pub score: Option<f64>,
    pub published_date: Option<String>,
}

/// Diagnostic record for an engine that failed or timed out during a RustXNG search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustXngUnresponsiveEngine {
    pub engine: String,
    pub reason: String,
}

/// Parsed JSON response from `GET /search?format=json`.
#[derive(Clone, Debug, PartialEq)]
pub struct RustXngSearchResponse {
    pub query: String,
    pub number_of_results: usize,
    pub results: Vec<RustXngResult>,
    pub unresponsive_engines: Vec<RustXngUnresponsiveEngine>,
}

struct RawHttpResponse {
    status_code: u16,
    reason: String,
    body: Vec<u8>,
}

/// Zero-dependency localhost HTTP/1.1 client for RustXNG.
#[derive(Clone, Debug)]
pub struct RustXngClient {
    config: RustXngConfig,
    endpoint: ParsedEndpoint,
}

impl RustXngClient {
    /// Create a client targeting `base_url` with default timeouts, body cap, and loopback SSRF guard.
    pub fn new(base_url: impl Into<String>) -> Result<Self, RustXngError> {
        let cfg = RustXngConfig {
            base_url: base_url.into(),
            ..RustXngConfig::default()
        };
        Self::with_config(cfg)
    }

    /// Create a client with explicit [`RustXngConfig`].
    pub fn with_config(config: RustXngConfig) -> Result<Self, RustXngError> {
        if config.max_response_bytes == 0 {
            return Err(RustXngError::InvalidBaseUrl(
                "max_response_bytes must be > 0".to_string(),
            ));
        }
        let endpoint = parse_and_validate_endpoint(&config.base_url, config.allow_non_loopback)?;
        Ok(Self { config, endpoint })
    }

    /// Return the active [`RustXngConfig`].
    pub fn config(&self) -> &RustXngConfig {
        &self.config
    }

    /// Issue `GET /healthz` against the RustXNG endpoint.
    pub fn healthz(&self) -> Result<HealthzResponse, RustXngError> {
        let raw = self.get_raw("/healthz")?;
        let body = String::from_utf8_lossy(&raw.body).into_owned();
        let ok = (200..300).contains(&raw.status_code);
        if !ok {
            return Err(RustXngError::HttpStatus {
                status: raw.status_code,
                reason: raw.reason,
                body_preview: preview_body(&body),
            });
        }
        Ok(HealthzResponse {
            status_code: raw.status_code,
            body,
            ok,
        })
    }

    /// Issue `GET /config` and verify that the JSON `version` field starts with `"RustXNG"`.
    pub fn fetch_config(&self) -> Result<RustXngServiceConfig, RustXngError> {
        Self::parse_config(self.get_raw("/config")?)
    }

    /// [`Self::search`] on the very addresses at which [`Self::fetch_config`] finds a RustXNG
    /// service, so that a second name lookup cannot redirect the query.
    pub fn search_verified(
        &self,
        req: &RustXngSearchRequest,
    ) -> Result<RustXngSearchResponse, RustXngError> {
        let addrs = self.endpoint.resolve_addrs(self.config.allow_non_loopback)?;
        let (raw, addr) = self.get_raw_at(&addrs, "/config")?;
        Self::parse_config(raw)?;
        let (raw, _) = self.get_raw_at(&[addr], &req.to_path_and_query())?;
        Self::parse_search(raw, &req.query)
    }

    fn parse_config(raw: RawHttpResponse) -> Result<RustXngServiceConfig, RustXngError> {
        if !(200..300).contains(&raw.status_code) {
            let lossy = String::from_utf8_lossy(&raw.body);
            return Err(RustXngError::HttpStatus {
                status: raw.status_code,
                reason: raw.reason,
                body_preview: preview_body(&lossy),
            });
        }
        let body_str = String::from_utf8(raw.body)
            .map_err(|e| RustXngError::MalformedHttp(format!("non-UTF-8 /config body: {e}")))?;
        let json = parse_json(&body_str).map_err(RustXngError::JsonParseError)?;
        let version = json
            .get("version")
            .and_then(JsonVal::as_str)
            .map(str::to_string);
        let Some(ver) = version else {
            return Err(RustXngError::WrongService {
                found_version: None,
            });
        };
        if !ver.starts_with("RustXNG") {
            return Err(RustXngError::WrongService {
                found_version: Some(ver),
            });
        }
        let engines = extract_config_engines(&json);
        Ok(RustXngServiceConfig {
            version: ver,
            engines,
            raw_json: json,
        })
    }

    /// Issue `GET /search?format=json&...` and parse results + `unresponsive_engines`.
    pub fn search(&self, req: &RustXngSearchRequest) -> Result<RustXngSearchResponse, RustXngError> {
        Self::parse_search(self.get_raw(&req.to_path_and_query())?, &req.query)
    }

    fn parse_search(
        raw: RawHttpResponse,
        query: &str,
    ) -> Result<RustXngSearchResponse, RustXngError> {
        if !(200..300).contains(&raw.status_code) {
            let lossy = String::from_utf8_lossy(&raw.body);
            return Err(RustXngError::HttpStatus {
                status: raw.status_code,
                reason: raw.reason,
                body_preview: preview_body(&lossy),
            });
        }
        let body_str = String::from_utf8(raw.body)
            .map_err(|e| RustXngError::MalformedHttp(format!("non-UTF-8 /search body: {e}")))?;
        let json = parse_json(&body_str).map_err(RustXngError::JsonParseError)?;
        parse_search_response(&json, query)
    }

    fn get_raw(&self, path_and_query: &str) -> Result<RawHttpResponse, RustXngError> {
        let addrs = self.endpoint.resolve_addrs(self.config.allow_non_loopback)?;
        self.get_raw_at(&addrs, path_and_query).map(|(raw, _)| raw)
    }

    /// The response of the first of `addrs` that accepts a connection, and that address.
    fn get_raw_at(
        &self,
        addrs: &[SocketAddr],
        path_and_query: &str,
    ) -> Result<(RawHttpResponse, SocketAddr), RustXngError> {
        let mut last_err: Option<io::Error> = None;
        let mut stream_opt: Option<(TcpStream, SocketAddr)> = None;
        for &addr in addrs {
            match TcpStream::connect_timeout(&addr, self.config.connect_timeout) {
                Ok(s) => {
                    stream_opt = Some((s, addr));
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                }
            }
        }
        let (mut stream, addr) = match stream_opt {
            Some(s) => s,
            None => {
                let err = last_err.unwrap_or_else(|| {
                    io::Error::new(io::ErrorKind::NotConnected, "unable to connect")
                });
                return Err(classify_connect_error(err));
            }
        };

        let deadline = Instant::now() + self.config.read_timeout;
        let initial_timeout = remaining_until(deadline)?;
        stream
            .set_read_timeout(Some(initial_timeout))
            .map_err(|e| RustXngError::IoError(e.to_string()))?;
        stream
            .set_write_timeout(Some(initial_timeout))
            .map_err(|e| RustXngError::IoError(e.to_string()))?;

        let full_target = if self.endpoint.base_path.is_empty() {
            path_and_query.to_string()
        } else {
            format!("{}{}", self.endpoint.base_path, path_and_query)
        };

        let request = format!(
            "GET {full_target} HTTP/1.1\r\nHost: {}\r\nUser-Agent: Babelea/{}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
            self.endpoint.host_header(),
            env!("CARGO_PKG_VERSION")
        );
        stream
            .write_all(request.as_bytes())
            .map_err(classify_io_error)?;
        stream.flush().map_err(classify_io_error)?;

        let mut deadline_stream = DeadlineStream {
            stream: &mut stream,
            deadline,
        };
        let raw =
            read_http_response(&mut deadline_stream, self.config.max_response_bytes, deadline)?;
        Ok((raw, addr))
    }
}

fn classify_connect_error(e: io::Error) -> RustXngError {
    match e.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
            RustXngError::Timeout(e.to_string())
        }
        _ => RustXngError::ConnectFailed(e.to_string()),
    }
}

fn classify_io_error(e: io::Error) -> RustXngError {
    match e.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => {
            RustXngError::Timeout(e.to_string())
        }
        _ => RustXngError::IoError(e.to_string()),
    }
}

fn preview_body(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.chars().count() <= 200 {
        trimmed.to_string()
    } else {
        let mut s: String = trimmed.chars().take(200).collect();
        s.push_str("...");
        s
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn remaining_until(deadline: Instant) -> Result<Duration, RustXngError> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(RustXngError::Timeout(
            "overall request deadline exceeded".to_string(),
        ));
    }
    Ok(remaining)
}

fn remaining_timeout(deadline: Instant) -> io::Result<Duration> {
    remaining_until(deadline).map_err(|e| io::Error::new(io::ErrorKind::TimedOut, e.to_string()))
}

struct DeadlineStream<'a> {
    stream: &'a mut TcpStream,
    deadline: Instant,
}

impl Read for DeadlineStream<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let remaining = remaining_timeout(self.deadline)?;
        self.stream.set_read_timeout(Some(remaining))?;
        self.stream.read(buf)
    }
}

fn read_http_response<R: Read>(
    reader: &mut R,
    max_body_bytes: usize,
    deadline: Instant,
) -> Result<RawHttpResponse, RustXngError> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let mut interim_count = 0usize;

    let (status_code, reason, headers, leftover) = loop {
        let header_end = loop {
            if let Some(pos) = find_header_end(&buf) {
                if pos + 4 <= MAX_HEADER_BYTES {
                    break pos;
                }
                return Err(RustXngError::MalformedHttp(
                    "HTTP response headers exceeded 64 KiB limit".to_string(),
                ));
            }
            if buf.len() >= MAX_HEADER_BYTES {
                return Err(RustXngError::MalformedHttp(
                    "HTTP response headers exceeded 64 KiB limit".to_string(),
                ));
            }
            remaining_until(deadline)?;
            let n = reader.read(&mut tmp).map_err(classify_io_error)?;
            if n == 0 {
                return Err(RustXngError::MalformedHttp(
                    "EOF before end of HTTP response headers".to_string(),
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
        };

        let (status_code, reason, headers) = {
            let header_bytes = &buf[..header_end];
            let header_str = std::str::from_utf8(header_bytes).map_err(|e| {
                RustXngError::MalformedHttp(format!("invalid UTF-8 in headers: {e}"))
            })?;
            let mut lines = header_str.split("\r\n");
            let status_line = lines.next().ok_or_else(|| {
                RustXngError::MalformedHttp("missing HTTP status line".to_string())
            })?;
            let (status_code, reason) = parse_status_line(status_line)?;

            let mut headers: BTreeMap<String, String> = BTreeMap::new();
            for line in lines {
                if line.is_empty() {
                    continue;
                }
                let Some((name, val)) = line.split_once(':') else {
                    return Err(RustXngError::MalformedHttp(format!(
                        "malformed header line: '{line}'"
                    )));
                };
                let key = name.trim().to_ascii_lowercase();
                let value = val.trim().to_string();
                headers
                    .entry(key)
                    .and_modify(|existing| {
                        existing.push_str(", ");
                        existing.push_str(&value);
                    })
                    .or_insert(value);
            }
            (status_code, reason, headers)
        };

        buf.drain(..header_end + 4);

        if status_code == 101 {
            return Err(RustXngError::MalformedHttp(
                "HTTP 101 Switching Protocols is not supported".to_string(),
            ));
        }
        if (100..200).contains(&status_code) {
            interim_count += 1;
            if interim_count > MAX_INTERIM_RESPONSES {
                return Err(RustXngError::MalformedHttp(
                    "too many 1xx interim HTTP responses".to_string(),
                ));
            }
            continue;
        }

        break (status_code, reason, headers, buf);
    };

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| {
            v.split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
        })
        .unwrap_or(false);

    let body = if status_code == 204 || status_code == 304 {
        Vec::new()
    } else if is_chunked {
        read_chunked_body(reader, leftover, max_body_bytes, deadline)?
    } else if let Some(cl_val) = headers.get("content-length") {
        let content_len: usize = cl_val.trim().parse().map_err(|_| {
            RustXngError::MalformedHttp(format!("invalid Content-Length '{cl_val}'"))
        })?;
        if content_len > max_body_bytes {
            return Err(RustXngError::ResponseTooLarge {
                limit: max_body_bytes,
            });
        }
        read_exact_bounded(reader, leftover, content_len, deadline)?
    } else {
        read_until_eof_bounded(reader, leftover, max_body_bytes, deadline)?
    };

    Ok(RawHttpResponse {
        status_code,
        reason,
        body,
    })
}

fn parse_status_line(line: &str) -> Result<(u16, String), RustXngError> {
    let mut parts = line.splitn(3, ' ');
    let version = parts
        .next()
        .ok_or_else(|| RustXngError::MalformedHttp("empty status line".to_string()))?;
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(RustXngError::MalformedHttp(format!(
            "unsupported HTTP version '{version}'"
        )));
    }
    let status_str = parts
        .next()
        .ok_or_else(|| RustXngError::MalformedHttp("missing HTTP status code".to_string()))?;
    if status_str.len() != 3 || !status_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(RustXngError::MalformedHttp(format!(
            "invalid HTTP status code '{status_str}'"
        )));
    }
    let status_code = status_str.parse::<u16>().map_err(|_| {
        RustXngError::MalformedHttp(format!("invalid HTTP status code '{status_str}'"))
    })?;
    let reason = parts.next().unwrap_or("").trim().to_string();
    Ok((status_code, reason))
}

fn read_exact_bounded<R: Read>(
    reader: &mut R,
    mut buf: Vec<u8>,
    expected_len: usize,
    deadline: Instant,
) -> Result<Vec<u8>, RustXngError> {
    if buf.len() >= expected_len {
        buf.truncate(expected_len);
        return Ok(buf);
    }
    buf.reserve((expected_len - buf.len()).min(64 * 1024));
    let mut tmp = [0u8; 4096];
    while buf.len() < expected_len {
        remaining_until(deadline)?;
        let remaining = expected_len - buf.len();
        let to_read = remaining.min(tmp.len());
        let n = reader.read(&mut tmp[..to_read]).map_err(classify_io_error)?;
        if n == 0 {
            return Err(RustXngError::MalformedHttp(format!(
                "truncated body: expected {expected_len} bytes, got {}",
                buf.len()
            )));
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    Ok(buf)
}

fn read_until_eof_bounded<R: Read>(
    reader: &mut R,
    mut buf: Vec<u8>,
    max_body_bytes: usize,
    deadline: Instant,
) -> Result<Vec<u8>, RustXngError> {
    if buf.len() > max_body_bytes {
        return Err(RustXngError::ResponseTooLarge {
            limit: max_body_bytes,
        });
    }
    let mut tmp = [0u8; 4096];
    loop {
        remaining_until(deadline)?;
        let n = reader.read(&mut tmp).map_err(classify_io_error)?;
        if n == 0 {
            break;
        }
        if buf.len().saturating_add(n) > max_body_bytes {
            return Err(RustXngError::ResponseTooLarge {
                limit: max_body_bytes,
            });
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    Ok(buf)
}

struct BufferedReader<'a, R: Read> {
    inner: &'a mut R,
    buf: Vec<u8>,
    pos: usize,
    deadline: Instant,
}

impl<'a, R: Read> BufferedReader<'a, R> {
    fn new(inner: &'a mut R, initial: Vec<u8>, deadline: Instant) -> Self {
        Self {
            inner,
            buf: initial,
            pos: 0,
            deadline,
        }
    }

    fn read_line_crlf(&mut self, max_len: usize) -> Result<String, RustXngError> {
        let mut line = Vec::new();
        loop {
            if self.pos < self.buf.len() {
                let b = self.buf[self.pos];
                self.pos += 1;
                line.push(b);
                if line.len() > max_len {
                    return Err(RustXngError::MalformedHttp(
                        "chunked line exceeded maximum length".to_string(),
                    ));
                }
                if line.ends_with(b"\r\n") {
                    line.truncate(line.len() - 2);
                    return String::from_utf8(line).map_err(|e| {
                        RustXngError::MalformedHttp(format!("invalid UTF-8 in chunk header: {e}"))
                    });
                }
            } else {
                self.refill()?;
            }
        }
    }

    fn read_exact_into(&mut self, out: &mut Vec<u8>, mut count: usize) -> Result<(), RustXngError> {
        while count > 0 {
            let avail = self.buf.len().saturating_sub(self.pos);
            if avail > 0 {
                let take = avail.min(count);
                out.extend_from_slice(&self.buf[self.pos..self.pos + take]);
                self.pos += take;
                count -= take;
            } else {
                self.refill()?;
            }
        }
        Ok(())
    }

    fn expect_crlf(&mut self) -> Result<(), RustXngError> {
        let mut crlf = Vec::with_capacity(2);
        self.read_exact_into(&mut crlf, 2)?;
        if crlf != b"\r\n" {
            return Err(RustXngError::MalformedHttp(
                "missing CRLF after chunk payload".to_string(),
            ));
        }
        Ok(())
    }

    fn refill(&mut self) -> Result<(), RustXngError> {
        remaining_until(self.deadline)?;
        self.buf.clear();
        self.pos = 0;
        let mut tmp = [0u8; 4096];
        let n = self.inner.read(&mut tmp).map_err(classify_io_error)?;
        if n == 0 {
            return Err(RustXngError::MalformedHttp(
                "unexpected EOF while decoding chunked body".to_string(),
            ));
        }
        self.buf.extend_from_slice(&tmp[..n]);
        Ok(())
    }
}

fn read_chunked_body<R: Read>(
    reader: &mut R,
    leftover: Vec<u8>,
    max_body_bytes: usize,
    deadline: Instant,
) -> Result<Vec<u8>, RustXngError> {
    let mut br = BufferedReader::new(reader, leftover, deadline);
    let mut decoded = Vec::new();
    loop {
        let size_line = br.read_line_crlf(MAX_CHUNK_LINE_BYTES)?;
        let size_hex = size_line
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if size_hex.is_empty() || !size_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(RustXngError::MalformedHttp(format!(
                "invalid hex chunk size '{size_hex}'"
            )));
        }
        let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|_| {
            RustXngError::MalformedHttp(format!("invalid hex chunk size '{size_hex}'"))
        })?;

        if chunk_size == 0 {
            let mut trailer_lines = 0usize;
            loop {
                let trailer = br.read_line_crlf(MAX_CHUNK_LINE_BYTES)?;
                if trailer.is_empty() {
                    break;
                }
                trailer_lines += 1;
                if trailer_lines > MAX_TRAILER_LINES {
                    return Err(RustXngError::MalformedHttp(
                        "too many chunked trailer header lines".to_string(),
                    ));
                }
            }
            break;
        }

        if decoded.len().saturating_add(chunk_size) > max_body_bytes {
            return Err(RustXngError::ResponseTooLarge {
                limit: max_body_bytes,
            });
        }
        br.read_exact_into(&mut decoded, chunk_size)?;
        br.expect_crlf()?;
    }
    Ok(decoded)
}

fn extract_config_engines(json: &JsonVal) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = json.get("engines").and_then(JsonVal::as_arr) {
        for item in arr {
            if let Some(name) = item.as_str() {
                out.push(name.to_string());
            } else if let Some(name) = item.get("name").and_then(JsonVal::as_str) {
                out.push(name.to_string());
            }
        }
    }
    out
}

fn parse_search_response(
    json: &JsonVal,
    fallback_query: &str,
) -> Result<RustXngSearchResponse, RustXngError> {
    if json.as_obj().is_none() {
        return Err(RustXngError::JsonParseError(
            "expected top-level JSON object from /search".to_string(),
        ));
    }
    let query = json
        .get("query")
        .and_then(JsonVal::as_str)
        .unwrap_or(fallback_query)
        .to_string();

    let mut results = Vec::new();
    if let Some(arr) = json.get("results").and_then(JsonVal::as_arr) {
        for item in arr {
            let title = item
                .get("title")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let url = item
                .get("url")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let content = item
                .get("content")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let body = item
                .get("body")
                .and_then(JsonVal::as_str)
                .map(str::to_string);
            let engine = item
                .get("engine")
                .and_then(JsonVal::as_str)
                .map(str::to_string);
            let engines = item
                .get("engines")
                .and_then(JsonVal::as_arr)
                .map(|vals| {
                    vals.iter()
                        .filter_map(JsonVal::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_else(|| engine.iter().cloned().collect());
            let score = item.get("score").and_then(JsonVal::as_f64);
            let published_date = item
                .get("publishedDate")
                .or_else(|| item.get("published_date"))
                .and_then(JsonVal::as_str)
                .map(str::to_string);

            results.push(RustXngResult {
                title,
                url,
                content,
                body,
                engine,
                engines,
                score,
                published_date,
            });
        }
    }

    let number_of_results = json
        .get("number_of_results")
        .and_then(JsonVal::as_usize)
        .unwrap_or(results.len());

    let mut unresponsive_engines = Vec::new();
    if let Some(arr) = json.get("unresponsive_engines").and_then(JsonVal::as_arr) {
        for item in arr {
            if let Some(pair) = item.as_arr() {
                if let Some(eng) = pair.first().and_then(JsonVal::as_str) {
                    let reason = pair
                        .get(1)
                        .and_then(JsonVal::as_str)
                        .unwrap_or("unresponsive")
                        .to_string();
                    unresponsive_engines.push(RustXngUnresponsiveEngine {
                        engine: eng.to_string(),
                        reason,
                    });
                }
            } else if let Some(eng) = item.as_str() {
                unresponsive_engines.push(RustXngUnresponsiveEngine {
                    engine: eng.to_string(),
                    reason: "unresponsive".to_string(),
                });
            } else if let Some(eng) = item
                .get("engine")
                .or_else(|| item.get("name"))
                .and_then(JsonVal::as_str)
            {
                let reason = item
                    .get("reason")
                    .or_else(|| item.get("error"))
                    .and_then(JsonVal::as_str)
                    .unwrap_or("unresponsive")
                    .to_string();
                unresponsive_engines.push(RustXngUnresponsiveEngine {
                    engine: eng.to_string(),
                    reason,
                });
            }
        }
    }

    Ok(RustXngSearchResponse {
        query,
        number_of_results,
        results,
        unresponsive_engines,
    })
}

#[cfg(test)]
mod link_local_tests {
    use super::{parse_and_validate_endpoint, ParsedEndpoint};

    #[test]
    fn link_local_targets_are_rejected_even_with_non_loopback_allowed() {
        for host in ["169.254.169.254", "[fe80::1]", "[::ffff:169.254.169.254]"] {
            let url = format!("http://{host}/latest/meta-data");
            assert!(parse_and_validate_endpoint(&url, true).is_err(), "{url}");
        }
        for host in ["127.0.0.1", "192.168.1.10", "[2606:2800:220:1:248:1893:25c8:1946]"] {
            let url = format!("http://{host}:8080");
            assert!(parse_and_validate_endpoint(&url, true).is_ok(), "{url}");
        }
        // The address a name resolves to is checked as well.
        let resolved = ParsedEndpoint {
            host: "169.254.169.254".to_string(),
            port: 80,
            is_ipv6_literal: false,
            base_path: String::new(),
        };
        assert!(resolved.resolve_addrs(true).is_err());
    }

    #[test]
    fn issue196_expanded_ssrf_matrix_path_and_overall_deadline() {
        for host in [
            "0.0.0.0",
            "[::]",
            "100.100.100.200",
            "192.0.0.192",
            "[fd00:ec2::254]",
            "[64:ff9b::169.254.169.254]",
            "[2001:db8::1]",
            "[::ffff:100.100.100.200]",
        ] {
            let url = format!("http://{host}/latest/meta-data");
            assert!(parse_and_validate_endpoint(&url, true).is_err(), "{url}");
        }
        for path in [
            "/api/..;param/admin",
            "/api/%2e%2e;v=1/admin",
            "/api/..%3bparam/admin",
        ] {
            let url = format!("http://127.0.0.1:8080{path}");
            assert!(parse_and_validate_endpoint(&url, false).is_err(), "{url}");
        }
        let expired = std::time::Instant::now() - std::time::Duration::from_millis(1);
        struct EmptyReader;
        impl std::io::Read for EmptyReader {
            fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
                Ok(0)
            }
        }
        assert!(matches!(
            super::read_exact_bounded(&mut EmptyReader, Vec::new(), 4, expired),
            Err(super::RustXngError::Timeout(_))
        ));
    }
}
