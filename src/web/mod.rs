//! Phase 13 (v0.4.0): Zero-dependency localhost Web search bridge for Babelea.
//!
//! Communicates strictly over localhost HTTP/1.1 (`127.0.0.1` / `[::1]` / `localhost`)
//! using [`std::net::TcpStream`] and Babelea's built-in JSON parser (`crate::serve::parse_json`),
//! maintaining MIT license isolation and zero additional external crate dependencies.

pub mod quarantine;
pub mod rustxng_client;

pub use quarantine::{
    sanitize_web_text, QuarantineConfig, QuarantineReport, QuarantinedClaim, WebQuarantinePipeline,
};
pub use rustxng_client::{
    percent_encode, HealthzResponse, RustXngClient, RustXngConfig, RustXngError, RustXngResult,
    RustXngSearchRequest, RustXngSearchResponse, RustXngServiceConfig, RustXngUnresponsiveEngine,
    DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_RESPONSE_BYTES, DEFAULT_READ_TIMEOUT,
    DEFAULT_RUSTXNG_BASE_URL, DEFAULT_RUSTXNG_PORT,
};
