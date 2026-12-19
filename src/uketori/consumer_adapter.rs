//! Consumer adapters, L3 HMAC-SHA256 attestation signer, L2 timings adapter,
//! and SSRF loopback endpoint validator (`#186 P22-SW6b`).
//!
//! Zero external crates; compatible with `#![forbid(unsafe_code)]` and `wasm32-unknown-unknown`.

use std::net::{Ipv4Addr, Ipv6Addr};
use std::str::FromStr;

use super::crypto_digest::{
    compute_l2_timings_witness, compute_l3_hmac_witness, compute_token_digest,
};
use super::types::*;

/// Minimum HMAC key length (in bytes) required to issue `L3_ADMITTED` attestations.
const MIN_L3_HMAC_KEY_LEN: usize = 16;

/// Validates that `raw_url` is a safe `http://` or `https://` endpoint URL without
/// embedded userinfo credentials, and that its host is a loopback address unless
/// `allow_authenticated_remote` is explicitly `true`.
///
/// Returns the trimmed base URL without trailing `/` characters.
pub fn validate_loopback_endpoint(
    raw_url: &str,
    allow_authenticated_remote: bool,
) -> Result<String, &'static str> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        return Err("endpoint URL must not be empty");
    }
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err("endpoint URL must not contain whitespace or control characters");
    }

    let rest = if let Some(r) = trimmed
        .get(..7)
        .filter(|s| s.eq_ignore_ascii_case("http://"))
        .and_then(|_| trimmed.get(7..))
    {
        r
    } else if let Some(r) = trimmed
        .get(..8)
        .filter(|s| s.eq_ignore_ascii_case("https://"))
        .and_then(|_| trimmed.get(8..))
    {
        r
    } else {
        return Err("endpoint URL must use http:// or https:// scheme");
    };

    // Extract authority component before any path, query, or fragment.
    let authority_end = rest
        .find(['/', '?', '#'])
        .unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return Err("endpoint URL must include a host");
    }

    // Reject userinfo credentials (`http://user:pass@host`).
    if authority.contains('@') {
        return Err("endpoint URL must not contain userinfo credentials");
    }

    let host = extract_host(authority)?;
    if !allow_authenticated_remote && !is_loopback_host(host) {
        return Err("non-loopback endpoint rejected by SSRF policy");
    }

    let normalized = trimmed.trim_end_matches('/');
    if normalized.is_empty() {
        return Err("endpoint URL must not be empty");
    }
    Ok(normalized.to_string())
}

fn extract_host(authority: &str) -> Result<&str, &'static str> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let close_idx = after_open
            .find(']')
            .ok_or("unterminated IPv6 host literal in endpoint URL")?;
        let host = &after_open[..close_idx];
        if host.is_empty() {
            return Err("empty IPv6 host literal in endpoint URL");
        }
        let remainder = &after_open[close_idx + 1..];
        if !remainder.is_empty() {
            let port = remainder
                .strip_prefix(':')
                .ok_or("invalid characters after IPv6 host literal")?;
            validate_port(port)?;
        }
        Ok(host)
    } else if let Some((host, port)) = authority.split_once(':') {
        if host.is_empty() {
            return Err("endpoint URL must include a host");
        }
        if port.contains(':') {
            return Err("IPv6 host literal must be enclosed in brackets");
        }
        validate_port(port)?;
        Ok(host)
    } else {
        Ok(authority)
    }
}

fn validate_port(port: &str) -> Result<(), &'static str> {
    if port.is_empty() {
        return Err("empty port in endpoint URL");
    }
    let parsed: u16 = port
        .parse()
        .map_err(|_| "invalid port number in endpoint URL")?;
    if parsed == 0 {
        return Err("port 0 is not allowed in endpoint URL");
    }
    Ok(())
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(v4) = Ipv4Addr::from_str(host) {
        return v4.is_loopback();
    }
    if let Ok(v6) = Ipv6Addr::from_str(host) {
        return v6.is_loopback();
    }
    false
}

/// In-engine Babelea consumer capable of issuing HMAC-SHA256 signed `L3_ADMITTED`
/// delivery attestations over post-template, post-truncation accepted token IDs.
pub struct InEngineBabeleaConsumer<T: ExactOrEstimatedTokenizer> {
    pub adapter_id: String,
    pub hmac_key: Vec<u8>,
    pub tokenizer: T,
    pub max_server_context_tokens: usize,
    pub mutate_tokens: Option<fn(&mut Vec<u32>)>,
}

impl<T: ExactOrEstimatedTokenizer> InEngineBabeleaConsumer<T> {
    pub fn new(
        adapter_id: impl Into<String>,
        hmac_key: Vec<u8>,
        tokenizer: T,
        max_server_context_tokens: usize,
    ) -> Self {
        Self {
            adapter_id: adapter_id.into(),
            hmac_key,
            tokenizer,
            max_server_context_tokens,
            mutate_tokens: None,
        }
    }

    /// Tokenizes `final_prompt` using the exact in-engine tokenizer, applies server
    /// context truncation and optional fault-injection hook, and signs an `L3_ADMITTED`
    /// `ConsumerAttestation` with HMAC-SHA256.
    pub fn accept_and_attest(
        &self,
        manifest: &FinalManifest,
        final_prompt: &str,
    ) -> Result<ConsumerAttestation, &'static str> {
        self.check_l3_preconditions()?;

        let tok = self.tokenizer.tokenize_full(final_prompt)?;
        let mut ids = tok.ids;
        let mut server_truncated = false;

        if self.max_server_context_tokens > 0 && ids.len() > self.max_server_context_tokens {
            ids.truncate(self.max_server_context_tokens);
            server_truncated = true;
        }

        let accepted_byte_len = if !server_truncated {
            final_prompt.len()
        } else if ids.is_empty() {
            0
        } else {
            tok.byte_spans
                .get(ids.len() - 1)
                .map(|span| span[1].min(final_prompt.len()))
                .unwrap_or(final_prompt.len())
        };

        if let Some(hook) = self.mutate_tokens {
            hook(&mut ids);
        }

        let tokenizer_id = if tok.tokenizer_id.is_empty() {
            self.tokenizer.tokenizer_id().to_string()
        } else {
            tok.tokenizer_id
        };

        Ok(self.build_and_sign_l3(
            manifest,
            tokenizer_id,
            &ids,
            accepted_byte_len,
            server_truncated,
        ))
    }

    /// Directly attests a pre-tokenized accepted token array (for `Babelea-Minidora`
    /// or C-ABI FFI consumers) and returns an HMAC-SHA256 signed `L3_ADMITTED` attestation.
    pub fn attest_raw_token_ids(
        &self,
        manifest: &FinalManifest,
        accepted_tokens: &[u32],
        accepted_byte_len: usize,
        server_truncated: bool,
    ) -> Result<ConsumerAttestation, &'static str> {
        self.check_l3_preconditions()?;

        let mut ids = accepted_tokens.to_vec();
        let mut truncated = server_truncated;

        if self.max_server_context_tokens > 0 && ids.len() > self.max_server_context_tokens {
            ids.truncate(self.max_server_context_tokens);
            truncated = true;
        }

        if let Some(hook) = self.mutate_tokens {
            hook(&mut ids);
        }

        let tokenizer_id = self.tokenizer.tokenizer_id().to_string();
        Ok(self.build_and_sign_l3(manifest, tokenizer_id, &ids, accepted_byte_len, truncated))
    }

    fn check_l3_preconditions(&self) -> Result<(), &'static str> {
        if self.hmac_key.len() < MIN_L3_HMAC_KEY_LEN {
            return Err("L3 attestation requires hmac_key length >= 16 bytes");
        }
        if !self.tokenizer.is_exact() {
            return Err("L3 attestation requires an exact tokenizer");
        }
        Ok(())
    }

    fn build_and_sign_l3(
        &self,
        manifest: &FinalManifest,
        tokenizer_id: String,
        ids: &[u32],
        accepted_byte_len: usize,
        server_truncated: bool,
    ) -> ConsumerAttestation {
        let accepted_token_digest = compute_token_digest(&tokenizer_id, ids);
        let mut att = ConsumerAttestation {
            adapter_id: self.adapter_id.clone(),
            request_id: manifest.request_id.clone(),
            attempt: manifest.attempt,
            assurance: AssuranceLevel::L3Admitted,
            tokenizer_id,
            accepted_token_digest,
            accepted_token_count: ids.len(),
            accepted_byte_len,
            server_truncated,
            permission_epoch: manifest.permission_epoch,
            context_epoch: manifest.context_epoch,
            witness_digest: String::new(),
        };
        att.witness_digest = compute_l3_hmac_witness(&self.hmac_key, &att);
        att
    }
}

/// Standard `llama.cpp` HTTP adapter. Because HTTP timings expose only token counts
/// (`prompt_n + cache_n`), assurance is strictly capped at `L2_TIMINGS_OBSERVED`.
#[derive(Clone, Debug)]
pub struct LlamaCppStandardAdapter {
    pub adapter_id: String,
    pub base_url: String,
    pub allow_authenticated_remote: bool,
}

impl LlamaCppStandardAdapter {
    pub fn new(adapter_id: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            adapter_id: adapter_id.into(),
            base_url: base_url.into(),
            allow_authenticated_remote: false,
        }
    }

    /// Maximum epistemic assurance attainable by this count-only HTTP adapter.
    #[inline]
    pub fn max_assurance(&self) -> AssuranceLevel {
        AssuranceLevel::L2TimingsObserved
    }

    /// Validates the endpoint URL against SSRF loopback policy and emits an
    /// `L2_TIMINGS_OBSERVED` attestation (never `L3_ADMITTED`).
    pub fn attest_timings(
        &self,
        manifest: &FinalManifest,
        prompt_n: usize,
        cache_n: usize,
        server_truncated: bool,
    ) -> Result<ConsumerAttestation, &'static str> {
        let _normalized =
            validate_loopback_endpoint(&self.base_url, self.allow_authenticated_remote)?;
        let accepted_token_count = prompt_n.saturating_add(cache_n);

        let mut att = ConsumerAttestation {
            adapter_id: self.adapter_id.clone(),
            request_id: manifest.request_id.clone(),
            attempt: manifest.attempt,
            assurance: AssuranceLevel::L2TimingsObserved,
            tokenizer_id: manifest.tokenizer_id.clone(),
            accepted_token_digest: String::new(),
            accepted_token_count,
            accepted_byte_len: 0,
            server_truncated,
            permission_epoch: manifest.permission_epoch,
            context_epoch: manifest.context_epoch,
            witness_digest: String::new(),
        };
        att.witness_digest = compute_l2_timings_witness(&att);
        Ok(att)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockExactTokenizer {
        id: &'static str,
        exact: bool,
    }

    impl ExactOrEstimatedTokenizer for MockExactTokenizer {
        fn tokenizer_id(&self) -> &str {
            self.id
        }

        fn is_exact(&self) -> bool {
            self.exact
        }

        fn tokenize_full(&self, text: &str) -> Result<Tokenization, &'static str> {
            let mut ids = Vec::new();
            let mut byte_spans = Vec::new();
            for (idx, b) in text.bytes().enumerate() {
                ids.push(b as u32);
                byte_spans.push([idx, idx + 1]);
            }
            let complete_token_digest = compute_token_digest(self.id, &ids);
            Ok(Tokenization {
                tokenizer_id: self.id.to_string(),
                exact_model_tokens: self.exact,
                strict_upper_bound: false,
                ids,
                byte_spans,
                complete_token_digest,
            })
        }
    }

    fn sample_manifest() -> FinalManifest {
        FinalManifest {
            request_id: "req-186".to_string(),
            attempt: 1,
            snapshot_seq: 42,
            valid_at: 100,
            scope: "default".to_string(),
            permission_epoch: 3,
            context_epoch: 7,
            model_id: "babelea-test".to_string(),
            backend_revision: "rev-1".to_string(),
            tokenizer_id: "mock-bvocab".to_string(),
            tokenizer_exact: true,
            payload_sha256: "deadbeef".to_string(),
            payload_byte_len: 5,
            total_tokens: 5,
            complete_token_digest: "tok-digest".to_string(),
            group_spans: Vec::new(),
            manifest_digest: "man-digest".to_string(),
        }
    }

    fn test_hmac_key() -> Vec<u8> {
        b"0123456789abcdef0123456789abcdef".to_vec()
    }

    #[allow(clippy::ptr_arg)]
    fn flip_first_token(ids: &mut Vec<u32>) {
        if let Some(first) = ids.first_mut() {
            *first = first.wrapping_add(1);
        }
    }

    #[test]
    fn loopback_accepts_ipv4_ipv6_and_localhost() {
        assert_eq!(
            validate_loopback_endpoint("http://127.0.0.1:8080/", false).unwrap(),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            validate_loopback_endpoint("http://127.42.1.9:9000", false).unwrap(),
            "http://127.42.1.9:9000"
        );
        assert_eq!(
            validate_loopback_endpoint("https://[::1]:8443///", false).unwrap(),
            "https://[::1]:8443"
        );
        assert_eq!(
            validate_loopback_endpoint("  http://LOCALHOST:11434/  ", false).unwrap(),
            "http://LOCALHOST:11434"
        );
    }

    #[test]
    fn loopback_rejects_ssrf_targets_and_userinfo() {
        assert!(validate_loopback_endpoint("", false).is_err());
        assert!(validate_loopback_endpoint("ftp://127.0.0.1:21", false).is_err());
        assert!(validate_loopback_endpoint("http://user:pass@127.0.0.1:8080", false).is_err());
        assert!(validate_loopback_endpoint("http://169.254.169.254/latest/meta-data", false).is_err());
        assert!(validate_loopback_endpoint("http://10.0.0.1:8080", false).is_err());
        assert!(validate_loopback_endpoint("http://0.0.0.0:8080", false).is_err());
        assert!(validate_loopback_endpoint("https://example.com", false).is_err());
        // Allowed when authenticated remote is explicitly enabled.
        assert_eq!(
            validate_loopback_endpoint("https://example.com/", true).unwrap(),
            "https://example.com"
        );
        // Userinfo credentials remain rejected even for remote endpoints.
        assert!(validate_loopback_endpoint("https://user:pass@example.com", true).is_err());
    }

    #[test]
    fn in_engine_consumer_signs_l3_and_enforces_preconditions() {
        let manifest = sample_manifest();
        let short_key = InEngineBabeleaConsumer::new(
            "in-engine",
            b"short".to_vec(),
            MockExactTokenizer {
                id: "mock-bvocab",
                exact: true,
            },
            0,
        );
        assert!(short_key.accept_and_attest(&manifest, "hello").is_err());

        let est_tok = InEngineBabeleaConsumer::new(
            "in-engine",
            test_hmac_key(),
            MockExactTokenizer {
                id: "mock-est",
                exact: false,
            },
            0,
        );
        assert!(est_tok.accept_and_attest(&manifest, "hello").is_err());

        let consumer = InEngineBabeleaConsumer::new(
            "in-engine",
            test_hmac_key(),
            MockExactTokenizer {
                id: "mock-bvocab",
                exact: true,
            },
            0,
        );
        let att = consumer.accept_and_attest(&manifest, "hello").unwrap();
        assert_eq!(att.assurance, AssuranceLevel::L3Admitted);
        assert_eq!(att.accepted_token_count, 5);
        assert_eq!(att.accepted_byte_len, 5);
        assert!(!att.server_truncated);
        assert_eq!(att.permission_epoch, 3);
        assert_eq!(att.context_epoch, 7);
        assert_eq!(
            att.accepted_token_digest,
            compute_token_digest("mock-bvocab", &[104, 101, 108, 108, 111])
        );
        assert_eq!(att.witness_digest, compute_l3_hmac_witness(&consumer.hmac_key, &att));
    }

    #[test]
    fn in_engine_consumer_truncates_and_supports_mutation_hook() {
        let manifest = sample_manifest();
        let mut consumer = InEngineBabeleaConsumer::new(
            "in-engine",
            test_hmac_key(),
            MockExactTokenizer {
                id: "mock-bvocab",
                exact: true,
            },
            3,
        );
        let truncated = consumer.accept_and_attest(&manifest, "hello").unwrap();
        assert!(truncated.server_truncated);
        assert_eq!(truncated.accepted_token_count, 3);
        assert_eq!(truncated.accepted_byte_len, 3);

        consumer.mutate_tokens = Some(flip_first_token);
        let mutated = consumer.accept_and_attest(&manifest, "hello").unwrap();
        assert_eq!(mutated.accepted_token_count, truncated.accepted_token_count);
        assert_ne!(mutated.accepted_token_digest, truncated.accepted_token_digest);
        assert_ne!(mutated.witness_digest, truncated.witness_digest);
    }

    #[test]
    fn in_engine_consumer_attests_raw_token_ids() {
        let manifest = sample_manifest();
        let consumer = InEngineBabeleaConsumer::new(
            "minidora-ffi",
            test_hmac_key(),
            MockExactTokenizer {
                id: "mock-bvocab",
                exact: true,
            },
            4,
        );
        let att = consumer
            .attest_raw_token_ids(&manifest, &[1, 2, 3, 4, 5], 10, false)
            .unwrap();
        assert_eq!(att.assurance, AssuranceLevel::L3Admitted);
        assert!(att.server_truncated);
        assert_eq!(att.accepted_token_count, 4);
        assert_eq!(att.accepted_byte_len, 10);
        assert_eq!(
            att.accepted_token_digest,
            compute_token_digest("mock-bvocab", &[1, 2, 3, 4])
        );
    }

    #[test]
    fn llama_cpp_adapter_caps_at_l2_and_validates_endpoint() {
        let manifest = sample_manifest();
        let adapter = LlamaCppStandardAdapter::new("llama-http", "http://127.0.0.1:8080/");
        assert_eq!(adapter.max_assurance(), AssuranceLevel::L2TimingsObserved);

        let att = adapter.attest_timings(&manifest, 120, 30, false).unwrap();
        assert_eq!(att.assurance, AssuranceLevel::L2TimingsObserved);
        assert_eq!(att.accepted_token_count, 150);
        assert_eq!(att.accepted_byte_len, 0);
        assert_eq!(att.witness_digest, compute_l2_timings_witness(&att));

        let ssrf = LlamaCppStandardAdapter::new("llama-ssrf", "http://169.254.169.254/");
        assert!(ssrf.attest_timings(&manifest, 10, 0, false).is_err());
    }
}
