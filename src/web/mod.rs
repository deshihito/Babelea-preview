//! Phase 13 (v0.4.0): Zero-dependency localhost Web search bridge for Babelea.
//!
//! Communicates strictly over localhost HTTP/1.1 (`127.0.0.1` / `[::1]` / `localhost`)
//! using [`std::net::TcpStream`] and Babelea's built-in JSON parser (`crate::serve::parse_json`),
//! maintaining MIT license isolation and zero additional external crate dependencies.

pub mod cache_pack;
pub mod quarantine;
pub mod rustxng_client;

pub use cache_pack::{
    cache_key_for_context, cache_key_for_request, current_epoch_secs, default_web_cache_dir,
    normalize_endpoint_namespace, verify_packed_bproof, PackedWebSpan, WebCacheConfig,
    WebCacheError, WebCachePacker, WebSearchPackedResult, DEFAULT_WEB_BUDGET_TOKENS,
    DEFAULT_WEB_CACHE_TTL_SECS,
};
pub use quarantine::{
    sanitize_web_text, QuarantineConfig, QuarantineReport, QuarantinedClaim, WebQuarantinePipeline,
};
pub use rustxng_client::{
    percent_encode, HealthzResponse, RustXngClient, RustXngConfig, RustXngError, RustXngResult,
    RustXngSearchRequest, RustXngSearchResponse, RustXngServiceConfig, RustXngUnresponsiveEngine,
    DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_READ_TIMEOUT,
    DEFAULT_RUSTXNG_BASE_URL, DEFAULT_RUSTXNG_PORT,
};
