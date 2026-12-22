//! Local `.bpack` + `.bsrc` TTL cache, strict token-budget packing, `unresponsive_engines`
//! diagnostic reporting, and `Bproof` cryptographic URL/span proof generation for web search.

use crate::bpack::{write_bpack_with_source, Bpack, BsrcStore, BuildOptions};
use crate::fact::{fact_id_for_source, FactId};
use crate::index::Index;
use crate::ingest::biba_manifest::TrustTier;
use crate::ingest::{ingest_raw_facts, RawFact};
use crate::normalize::normalize_text;
use crate::serve::bproof::{
    compute_bsrc_merkle_root, hash256, hex_decode_32, hex_encode_32, verify_bproof_offline,
    BproofCertificate, BproofError, BproofIssueParams, BproofSpanInput, BproofVerifyContext,
    BproofVerifyReport, BsrcMerkleTree, TRUST_TIER_L0_UNTRUSTED, TRUST_TIER_L1_CORROBORATED,
};
use crate::serve::{parse_json, JsonVal};
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use crate::web::quarantine::{QuarantineConfig, QuarantinedClaim, WebQuarantinePipeline};
use crate::web::rustxng_client::{
    RustXngClient, RustXngError, RustXngResult, RustXngSearchRequest, RustXngSearchResponse,
    RustXngUnresponsiveEngine,
};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default TTL for cached `.bpack` + `.bsrc` web search entries (15 minutes).
pub const DEFAULT_WEB_CACHE_TTL_SECS: u64 = 900;

/// Default strict token budget for packed web search context.
pub const DEFAULT_WEB_BUDGET_TOKENS: usize = 500;

/// Monotonic per-process sequence counter for unique generation IDs and temp files.
static CACHE_GEN_SEQ: AtomicU64 = AtomicU64::new(1);

/// Errors returned by [`WebCachePacker`].
#[derive(Debug)]
pub enum WebCacheError {
    /// Upstream RustXNG HTTP client error.
    Client(RustXngError),
    /// Filesystem or `.bpack` / `.bsrc` I/O error.
    Io(io::Error),
    /// `Bproof` issuance or encoding error.
    Bproof(BproofError),
    /// Corrupted or invalid cache metadata.
    Metadata(String),
}

impl fmt::Display for WebCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Client(e) => write!(f, "web search client error: {e}"),
            Self::Io(e) => write!(f, "web cache I/O error: {e}"),
            Self::Bproof(e) => write!(f, "web Bproof error: {e}"),
            Self::Metadata(msg) => write!(f, "web cache metadata error: {msg}"),
        }
    }
}

impl std::error::Error for WebCacheError {}

impl From<RustXngError> for WebCacheError {
    fn from(e: RustXngError) -> Self {
        Self::Client(e)
    }
}

impl From<io::Error> for WebCacheError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<BproofError> for WebCacheError {
    fn from(e: BproofError) -> Self {
        Self::Bproof(e)
    }
}

/// Resolve the default user-private cache directory for web search `.bpack`/`.bsrc` artifacts.
///
/// Prefers `$XDG_CACHE_HOME/babelea/web_cache`, then `$HOME/.cache/babelea/web_cache`,
/// and finally a per-UID private subdirectory under the system temp dir so other local
/// users cannot pre-create or poison the default cache directory.
pub fn default_web_cache_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("babelea").join("web_cache");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("babelea")
                .join("web_cache");
        }
    }
    #[cfg(unix)]
    {
        if let Some(uid) = current_effective_uid() {
            return std::env::temp_dir().join(format!("babelea_web_cache_{uid}"));
        }
    }
    std::env::temp_dir().join("babelea_web_cache_private")
}

/// Configuration for [`WebCachePacker`].
#[derive(Clone, Debug)]
pub struct WebCacheConfig {
    /// Directory where generation-scoped `.bpack`, `.bsrc`, `.bproof`, and `.meta.json` are stored.
    pub cache_dir: PathBuf,
    /// Cache entry time-to-live in seconds.
    pub ttl_secs: u64,
    /// Strict maximum token budget for the packed output text.
    pub budget_tokens: usize,
    /// Phase 6A quarantine pipeline configuration.
    pub quarantine: QuarantineConfig,
    /// Bitemporal `as_of_day` stamped onto `Bproof` certificates (days since Unix epoch).
    pub as_of_day: i32,
    /// Whether directive-flagged prompt-injection claims may enter the packed output (default `false`).
    pub include_quarantined_directives: bool,
    /// Optional upstream provider/endpoint namespace to isolate cache entries across backends.
    pub provider_namespace: Option<String>,
}

impl Default for WebCacheConfig {
    fn default() -> Self {
        Self {
            cache_dir: default_web_cache_dir(),
            ttl_secs: DEFAULT_WEB_CACHE_TTL_SECS,
            budget_tokens: DEFAULT_WEB_BUDGET_TOKENS,
            quarantine: QuarantineConfig::default(),
            as_of_day: 20_804, // 2026-12-16
            include_quarantined_directives: false,
            provider_namespace: None,
        }
    }
}

/// One packed, URL-attributed claim included in a [`WebSearchPackedResult`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedWebSpan {
    pub fact_id: FactId,
    pub url: String,
    pub title: String,
    pub statement: String,
    pub trust_tier: TrustTier,
    /// Byte start offset inside the `.bsrc` verbatim source text covering `[URL: <url>]\n<statement>`.
    pub bsrc_byte_start: usize,
    /// Byte length inside the `.bsrc` verbatim source text.
    pub bsrc_byte_len: usize,
    pub tokens: usize,
}

/// Complete output of a cached, quarantined, budget-packed, and `Bproof`-certified web search.
#[derive(Clone, Debug)]
pub struct WebSearchPackedResult {
    pub query: String,
    pub cache_key: String,
    pub cache_hit: bool,
    pub bpack_path: PathBuf,
    pub bsrc_path: PathBuf,
    /// Path to the persisted `.bproof` certificate matching `bproof` (empty when `bproof` is `None`).
    pub bproof_path: PathBuf,
    pub packed_text: String,
    pub used_tokens: usize,
    pub budget_tokens: usize,
    pub packed_spans: Vec<PackedWebSpan>,
    pub total_quarantined_claims: usize,
    pub promoted_l1_count: usize,
    pub quarantined_injection_count: usize,
    pub unresponsive_engines: Vec<RustXngUnresponsiveEngine>,
    pub bproof: Option<BproofCertificate>,
    pub bsrc_merkle_root_hex: Option<String>,
}

#[derive(Clone, Debug)]
struct CachedClaimRecord {
    fact_id: FactId,
    url: String,
    title: String,
    statement: String,
    tier: TrustTier,
    bsrc_byte_start: usize,
    bsrc_byte_len: usize,
    quarantined_directive: bool,
}

#[derive(Clone, Debug)]
struct CacheMetaFile {
    query: String,
    created_epoch_secs: u64,
    ttl_secs: u64,
    promoted_l1_count: usize,
    quarantined_injection_count: usize,
    bsrc_merkle_root_hex: Option<String>,
    unresponsive_engines: Vec<RustXngUnresponsiveEngine>,
    claims: Vec<CachedClaimRecord>,
}

/// Normalize an HTTP endpoint base URL into a deterministic provider namespace string
/// (scheme, lowercase host, explicit port, trimmed base path).
pub fn normalize_endpoint_namespace(provider: &str, base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("HTTP://"))
        .unwrap_or(trimmed);
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let norm_auth = if let Some(after_open) = authority.strip_prefix('[') {
        if let Some(close) = after_open.find(']') {
            let host = after_open[..close].to_ascii_lowercase();
            let trailing = &after_open[close + 1..];
            if trailing.is_empty() {
                format!("[{host}]:80")
            } else {
                format!("[{host}]{trailing}")
            }
        } else {
            authority.to_ascii_lowercase()
        }
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        format!("{}:{p}", h.to_ascii_lowercase())
    } else {
        format!("{}:80", authority.to_ascii_lowercase())
    };
    let norm_path = path.trim_end_matches('/');
    format!("{provider}://{norm_auth}{norm_path}")
}

/// Compute a deterministic, filesystem-safe cache key for `req` alone.
pub fn cache_key_for_request(req: &RustXngSearchRequest) -> String {
    let canonical = canonical_request_string(req);
    let digest = hash256(canonical.as_bytes());
    hex_encode_32(&digest)[..32].to_string()
}

/// Compute a deterministic cache key incorporating request parameters, provider/endpoint namespace,
/// tokenizer identity, quarantine configuration, and `as_of_day`.
///
/// Output-only parameters (`budget_tokens`, `include_quarantined_directives`) are intentionally
/// excluded so different token budgets reuse the same cached `.bpack` + `.bsrc` generation.
pub fn cache_key_for_context(
    req: &RustXngSearchRequest,
    namespace: &str,
    tokenizer_id: &str,
    config: &WebCacheConfig,
) -> String {
    let req_part = canonical_request_string(req);
    let q = &config.quarantine;
    let sg = &q.surprise_gate;
    let cr = &q.corroboration;
    let canonical = format!(
        "{req_part}|ns={namespace}|tok={tokenizer_id}|day={}|rel={:016x}|blk={}|sg={:016x},{:016x},{:016x},{:016x},{:016x},{:016x},{:016x},{:016x}|cr={},{}",
        config.as_of_day,
        q.default_source_reliability.to_bits(),
        q.block_directive_promotion as u8,
        sg.dedup_threshold.to_bits(),
        sg.min_active_novelty.to_bits(),
        sg.min_active_reliability.to_bits(),
        sg.min_transition_reliability.to_bits(),
        sg.active_score_threshold.to_bits(),
        sg.weight_novelty.to_bits(),
        sg.weight_transition.to_bits(),
        sg.weight_reliability.to_bits(),
        cr.min_independent_domains,
        cr.min_simhash_hamming_distance,
    );
    let digest = hash256(canonical.as_bytes());
    hex_encode_32(&digest)[..32].to_string()
}

fn canonical_request_string(req: &RustXngSearchRequest) -> String {
    let mut domains: Vec<String> = req
        .include_domains
        .iter()
        .map(|d| d.trim().to_ascii_lowercase())
        .filter(|d| !d.is_empty())
        .collect();
    domains.sort();
    domains.dedup();

    format!(
        "q={}|max={}|dom={}|cat={}|lang={}|page={}",
        req.query.trim().to_ascii_lowercase(),
        req.max_results
            .map(|v| v.to_string())
            .unwrap_or_default(),
        domains.join(","),
        req.categories.as_deref().unwrap_or("").trim().to_ascii_lowercase(),
        req.language.as_deref().unwrap_or("").trim().to_ascii_lowercase(),
        req.pageno.map(|v| v.to_string()).unwrap_or_default(),
    )
}

/// Current Unix epoch timestamp in seconds.
pub fn current_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Verify a [`WebSearchPackedResult`]'s [`BproofCertificate`] offline against its persisted `.bsrc`.
pub fn verify_packed_bproof(
    result: &WebSearchPackedResult,
) -> Result<BproofVerifyReport, WebCacheError> {
    let Some(ref cert) = result.bproof else {
        return Err(WebCacheError::Bproof(BproofError::EmptySpanBatch));
    };
    let Some(ref expected_root_hex) = result.bsrc_merkle_root_hex else {
        return Err(WebCacheError::Metadata(
            "missing expected bsrc_merkle_root_hex for packed Bproof verification".to_string(),
        ));
    };
    let expected_root = hex_decode_32(expected_root_hex)?;
    if !result.bproof_path.as_os_str().is_empty() {
        reject_symlink(&result.bproof_path)?;
        let disk_bytes = fs::read(&result.bproof_path)?;
        if disk_bytes != cert.to_bytes() {
            return Err(WebCacheError::Metadata(
                "persisted .bproof file bytes do not match in-memory certificate".to_string(),
            ));
        }
    }
    let bsrc = BsrcStore::open(&result.bsrc_path)?;
    for sp in &result.packed_spans {
        let Some(end) = sp.bsrc_byte_start.checked_add(sp.bsrc_byte_len) else {
            return Err(WebCacheError::Metadata(
                "packed span byte range overflow".to_string(),
            ));
        };
        let expected_entry = format!("[URL: {}]\n{}", sp.url, sp.statement);
        let expected_capped = truncate_utf8_bytes(&expected_entry, u16::MAX as usize);
        if bsrc.excerpt((sp.bsrc_byte_start, end)) != Some(expected_capped) {
            return Err(WebCacheError::Metadata(format!(
                "packed span for fact {} does not match .bsrc payload",
                sp.fact_id
            )));
        }
    }
    let expected_spans: Vec<(FactId, u32, u16)> = result
        .packed_spans
        .iter()
        .map(|sp| (sp.fact_id, sp.bsrc_byte_start as u32, sp.bsrc_byte_len as u16))
        .collect();
    let ctx = BproofVerifyContext {
        expected_merkle_root: Some(expected_root),
        expected_commitment_digest: None,
        expected_fact_spans: &expected_spans,
        required_min_trust_tier: TRUST_TIER_L0_UNTRUSTED,
        full_source_audit: true,
        ..BproofVerifyContext::default()
    };
    let report = verify_bproof_offline(cert, bsrc.as_str().as_bytes(), &ctx);
    if report.valid && !spans_match_certificate(&result.packed_spans, cert) {
        return Err(WebCacheError::Metadata(
            "packed spans do not match the certified spans and trust tiers".to_string(),
        ));
    }
    if report.valid && !packed_text_matches_spans(&result.packed_text, &result.packed_spans) {
        return Err(WebCacheError::Metadata(
            "packed_text does not match the certified spans".to_string(),
        ));
    }
    Ok(report)
}

fn spans_match_certificate(spans: &[PackedWebSpan], cert: &BproofCertificate) -> bool {
    let packed = spans.iter().map(|sp| {
        (
            sp.fact_id,
            sp.bsrc_byte_start as u32,
            sp.bsrc_byte_len as u16,
            trust_tier_to_bproof_u8(sp.trust_tier),
        )
    });
    packed.eq(cert
        .spans
        .iter()
        .map(|sp| (sp.fact_id, sp.byte_start, sp.byte_len, sp.trust_tier)))
}

/// `packed_text` is the packed line of every span in order. Only a single line that exceeds the
/// whole budget is cut, so one span may carry a prefix of its line.
fn packed_text_matches_spans(text: &str, spans: &[PackedWebSpan]) -> bool {
    let lines: Vec<String> = spans
        .iter()
        .map(|sp| packed_line(sp.trust_tier, &sp.statement, &sp.url))
        .collect();
    let full = lines.join("\n");
    text == full || (lines.len() == 1 && !text.is_empty() && full.starts_with(text))
}

fn packed_line(tier: TrustTier, statement: &str, url: &str) -> String {
    let tier_label = match tier {
        TrustTier::L1Corroborated => "L1",
        _ => "L0",
    };
    format!("[{tier_label}] {statement} (source: {url})")
}

/// Persists quarantined web search results into `.bpack` + `.bsrc` with TTL caching,
/// strict token-budget packing, and `Bproof` cryptographic provenance certificates.
#[derive(Clone, Debug)]
pub struct WebCachePacker {
    config: WebCacheConfig,
}

impl WebCachePacker {
    /// Create a new [`WebCachePacker`] with `config`.
    pub fn new(config: WebCacheConfig) -> Self {
        Self { config }
    }

    /// Return the active [`WebCacheConfig`].
    pub fn config(&self) -> &WebCacheConfig {
        &self.config
    }

    /// Execute a cached, quarantined, budget-packed search against `client` using the current wall clock.
    pub fn search_cached<T: Tokenizer>(
        &self,
        client: &RustXngClient,
        req: &RustXngSearchRequest,
        tokenizer: &T,
    ) -> Result<WebSearchPackedResult, WebCacheError> {
        self.search_cached_at(client, req, tokenizer, current_epoch_secs())
    }

    /// Execute a cached search with an explicit `now_epoch_secs` timestamp (ideal for deterministic TTL tests).
    pub fn search_cached_at<T: Tokenizer>(
        &self,
        client: &RustXngClient,
        req: &RustXngSearchRequest,
        tokenizer: &T,
        now_epoch_secs: u64,
    ) -> Result<WebSearchPackedResult, WebCacheError> {
        let ns = self
            .config
            .provider_namespace
            .clone()
            .unwrap_or_else(|| normalize_endpoint_namespace("rustxng", &client.config().base_url));
        self.execute_with_fetcher_namespaced_mode(req, &ns, tokenizer, now_epoch_secs, false, || {
            client.search(req)
        })
    }

    /// Provider-agnostic cache + quarantine + `.bpack`/`.bsrc` + `Bproof` execution entry point.
    ///
    /// On a fresh TTL cache hit, `fetch_fn` is never invoked (0 upstream calls).
    pub fn execute_with_fetcher<T, F>(
        &self,
        req: &RustXngSearchRequest,
        tokenizer: &T,
        now_epoch_secs: u64,
        fetch_fn: F,
    ) -> Result<WebSearchPackedResult, WebCacheError>
    where
        T: Tokenizer,
        F: FnOnce() -> Result<RustXngSearchResponse, RustXngError>,
    {
        self.execute_with_fetcher_mode(req, tokenizer, now_epoch_secs, false, fetch_fn)
    }

    /// Provider-agnostic cache execution with explicit `force_refresh` control (`web-sync` mode).
    pub fn execute_with_fetcher_mode<T, F>(
        &self,
        req: &RustXngSearchRequest,
        tokenizer: &T,
        now_epoch_secs: u64,
        force_refresh: bool,
        fetch_fn: F,
    ) -> Result<WebSearchPackedResult, WebCacheError>
    where
        T: Tokenizer,
        F: FnOnce() -> Result<RustXngSearchResponse, RustXngError>,
    {
        let ns = self
            .config
            .provider_namespace
            .as_deref()
            .unwrap_or("default");
        self.execute_with_fetcher_namespaced_mode(
            req,
            ns,
            tokenizer,
            now_epoch_secs,
            force_refresh,
            fetch_fn,
        )
    }

    /// Provider-agnostic execution entry point with an explicit provider/endpoint namespace.
    pub fn execute_with_fetcher_namespaced<T, F>(
        &self,
        req: &RustXngSearchRequest,
        provider_namespace: &str,
        tokenizer: &T,
        now_epoch_secs: u64,
        fetch_fn: F,
    ) -> Result<WebSearchPackedResult, WebCacheError>
    where
        T: Tokenizer,
        F: FnOnce() -> Result<RustXngSearchResponse, RustXngError>,
    {
        self.execute_with_fetcher_namespaced_mode(
            req,
            provider_namespace,
            tokenizer,
            now_epoch_secs,
            false,
            fetch_fn,
        )
    }

    /// Provider-agnostic execution entry point with explicit namespace and `force_refresh` control.
    pub fn execute_with_fetcher_namespaced_mode<T, F>(
        &self,
        req: &RustXngSearchRequest,
        provider_namespace: &str,
        tokenizer: &T,
        now_epoch_secs: u64,
        force_refresh: bool,
        fetch_fn: F,
    ) -> Result<WebSearchPackedResult, WebCacheError>
    where
        T: Tokenizer,
        F: FnOnce() -> Result<RustXngSearchResponse, RustXngError>,
    {
        ensure_private_cache_dir(&self.config.cache_dir)?;
        let key = cache_key_for_context(req, provider_namespace, tokenizer.id(), &self.config);
        let pointer_path = self.config.cache_dir.join(format!("{key}.current"));

        // 1. Check warm TTL cache via atomic generation pointer unless force_refresh is requested.
        if !force_refresh && self.config.ttl_secs > 0 {
            if let Some(gen_id) = read_generation_pointer(&pointer_path)? {
                let bpack_path = self.config.cache_dir.join(format!("{key}.{gen_id}.bpack"));
                let bsrc_path = self.config.cache_dir.join(format!("{key}.{gen_id}.bsrc"));
                let meta_path = self
                    .config
                    .cache_dir
                    .join(format!("{key}.{gen_id}.meta.json"));

                if bpack_path.exists()
                    && bsrc_path.exists()
                    && meta_path.exists()
                    && reject_symlink(&bpack_path).is_ok()
                    && reject_symlink(&bsrc_path).is_ok()
                    && reject_symlink(&meta_path).is_ok()
                {
                    if let Ok(meta) = load_cache_meta(&meta_path) {
                        let age = now_epoch_secs.saturating_sub(meta.created_epoch_secs);
                        let effective_ttl = self.config.ttl_secs.min(meta.ttl_secs);
                        if age < effective_ttl {
                            if let (Ok(bpack), Ok(bsrc)) =
                                (Bpack::open(&bpack_path), BsrcStore::open(&bsrc_path))
                            {
                                if bpack.verify_tokenizer(tokenizer)
                                    && validate_cached_bsrc_binding(&meta, &bsrc)
                                {
                                    return self.build_packed_output(
                                        &key,
                                        &gen_id,
                                        true,
                                        bpack_path,
                                        bsrc_path,
                                        &meta,
                                        bsrc.as_str(),
                                        tokenizer,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Cache miss or TTL expired: fetch from provider and run Phase 6A quarantine.
        let resp = fetch_fn()?;
        let mut pipeline = WebQuarantinePipeline::new(self.config.quarantine.clone());
        let report = pipeline.ingest_hits(&resp.results);

        // 3. Build verbatim .bsrc source payload and ingest into .bpack v2 shard,
        //    aligning every CachedClaimRecord 1-to-1 with the persisted shard's FactId & span.
        let (source_text, candidate_records, raw_facts) =
            build_bsrc_and_raw_facts(&report.claims, &resp.results);

        let mut store = Store::new();
        let mut index = Index::new();
        let pack_name = format!("web:{key}");
        let mut cached_claims: Vec<CachedClaimRecord> = Vec::with_capacity(candidate_records.len());
        let mut seen_fact_idx: BTreeMap<FactId, usize> = BTreeMap::new();

        for (mut rec, raw_fact) in candidate_records.into_iter().zip(raw_facts) {
            let as_of = self.config.as_of_day as i64;
            let block = tokenizer.encode_fact(&normalize_text(&raw_fact.statement, as_of));
            let same_id = fact_id_for_source(&block, &pack_name, raw_fact.title.as_deref());
            if let Some(&at) = seen_fact_idx.get(&same_id) {
                let existing: &mut CachedClaimRecord = &mut cached_claims[at];
                existing.tier = existing.tier.max(rec.tier);
                existing.quarantined_directive |= rec.quarantined_directive;
                continue;
            }
            let ids = ingest_raw_facts(
                &mut store,
                &mut index,
                tokenizer,
                &[raw_fact],
                &pack_name,
                as_of,
            );
            let Some(&persisted_id) = ids.first() else {
                continue;
            };
            let Some(fact) = store.get(persisted_id) else {
                continue;
            };
            let (span_start, span_end) = fact.source.span;
            let span_len = span_end.saturating_sub(span_start);
            if span_len == 0 || span_len > u16::MAX as usize {
                continue;
            }
            rec.fact_id = persisted_id;
            rec.bsrc_byte_start = span_start;
            rec.bsrc_byte_len = span_len;
            seen_fact_idx.insert(persisted_id, cached_claims.len());
            cached_claims.push(rec);
        }

        // 4. Write all generation files to unique immutable paths, then atomically swap `.current`.
        let gen_id = next_generation_id(now_epoch_secs);
        let bpack_path = self.config.cache_dir.join(format!("{key}.{gen_id}.bpack"));
        let bsrc_path = self.config.cache_dir.join(format!("{key}.{gen_id}.bsrc"));
        let meta_path = self
            .config
            .cache_dir
            .join(format!("{key}.{gen_id}.meta.json"));

        write_bpack_with_source(
            &bpack_path,
            &store,
            &index,
            tokenizer,
            &BuildOptions::default(),
            &source_text,
        )?;
        restrict_file_permissions(&bpack_path)?;
        BsrcStore::write(&bsrc_path, &source_text)?;
        restrict_file_permissions(&bsrc_path)?;

        let source_root_hex = hex_encode_32(&compute_bsrc_merkle_root(source_text.as_bytes()));
        let meta = CacheMetaFile {
            query: req.query.clone(),
            created_epoch_secs: now_epoch_secs,
            ttl_secs: self.config.ttl_secs,
            promoted_l1_count: report.promoted_l1_count,
            quarantined_injection_count: report.quarantined_injection_count,
            bsrc_merkle_root_hex: Some(source_root_hex),
            unresponsive_engines: resp.unresponsive_engines,
            claims: cached_claims,
        };
        save_cache_meta(&self.config.cache_dir, &meta_path, &meta)?;
        atomic_write_new(&self.config.cache_dir, &pointer_path, gen_id.as_bytes())?;

        self.build_packed_output(
            &key,
            &gen_id,
            false,
            bpack_path,
            bsrc_path,
            &meta,
            &source_text,
            tokenizer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_packed_output<T: Tokenizer>(
        &self,
        key: &str,
        gen_id: &str,
        cache_hit: bool,
        bpack_path: PathBuf,
        bsrc_path: PathBuf,
        meta: &CacheMetaFile,
        source_text: &str,
        tokenizer: &T,
    ) -> Result<WebSearchPackedResult, WebCacheError> {
        let (packed_text, used_tokens, packed_spans) = pack_claims_within_budget(
            &meta.query,
            &meta.claims,
            self.config.budget_tokens,
            self.config.include_quarantined_directives,
            tokenizer,
        );

        let (bproof, bsrc_merkle_root_hex, bproof_path) =
            if !packed_spans.is_empty() && !source_text.is_empty() {
                let tree = BsrcMerkleTree::build(source_text.as_bytes());
                let root_hex = hex_encode_32(&tree.root());
                let mut min_tier = TRUST_TIER_L1_CORROBORATED;
                let mut span_inputs = Vec::with_capacity(packed_spans.len());
                for sp in &packed_spans {
                    let tier_u8 = trust_tier_to_bproof_u8(sp.trust_tier);
                    if tier_u8 < min_tier {
                        min_tier = tier_u8;
                    }
                    span_inputs.push(BproofSpanInput {
                        fact_id: sp.fact_id,
                        byte_start: sp.bsrc_byte_start,
                        byte_len: sp.bsrc_byte_len,
                        trust_tier: tier_u8,
                    });
                }
                let params = BproofIssueParams {
                    manifest_gen: 1,
                    as_of_day: self.config.as_of_day,
                    modality: 0,
                    conformal_alpha_q8: 13,
                    min_trust_tier: min_tier,
                    unsat_checked: true,
                };
                let cert = BproofCertificate::issue(&tree, params, &span_inputs)?;
                let commit_hex = hex_encode_32(&cert.commitment_digest());
                let proof_path = self
                    .config
                    .cache_dir
                    .join(format!("{key}.{gen_id}.{}.bproof", &commit_hex[..16]));
                if !proof_path.exists() {
                    atomic_write_new(&self.config.cache_dir, &proof_path, &cert.to_bytes())?;
                } else {
                    reject_symlink(&proof_path)?;
                }
                (Some(cert), Some(root_hex), proof_path)
            } else {
                (None, None, PathBuf::new())
            };

        Ok(WebSearchPackedResult {
            query: meta.query.clone(),
            cache_key: key.to_string(),
            cache_hit,
            bpack_path,
            bsrc_path,
            bproof_path,
            packed_text,
            used_tokens,
            budget_tokens: self.config.budget_tokens,
            packed_spans,
            total_quarantined_claims: meta.claims.len(),
            promoted_l1_count: meta.promoted_l1_count,
            quarantined_injection_count: meta.quarantined_injection_count,
            unresponsive_engines: meta.unresponsive_engines.clone(),
            bproof,
            bsrc_merkle_root_hex,
        })
    }
}

fn next_generation_id(now_epoch_secs: u64) -> String {
    let seq = CACHE_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{now_epoch_secs:016x}_{:08x}_{seq:08x}", std::process::id())
}

fn is_safe_generation_id(gen_id: &str) -> bool {
    !gen_id.is_empty()
        && gen_id.len() <= 64
        && gen_id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() || b == b'_')
}

fn read_generation_pointer(pointer_path: &Path) -> io::Result<Option<String>> {
    if !pointer_path.exists() {
        return Ok(None);
    }
    reject_symlink(pointer_path)?;
    let raw = match fs::read_to_string(pointer_path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let trimmed = raw.trim();
    if is_safe_generation_id(trimmed) {
        Ok(Some(trimmed.to_string()))
    } else {
        Ok(None)
    }
}

#[cfg(unix)]
fn current_effective_uid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata("/proc/self").ok().map(|m| m.uid())
}

fn reject_symlink(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("refusing to follow symlink in web cache: {}", path.display()),
        )),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Whether `name` is one that this cache gives to its files.
#[cfg(unix)]
fn is_cache_file_name(name: &str) -> bool {
    name.starts_with(".tmp.")
        || name.split_once('.').is_some_and(|(key, _)| {
            key.len() == 32 && key.bytes().all(|b| b.is_ascii_hexdigit())
        })
}

fn ensure_private_cache_dir(dir: &Path) -> io::Result<()> {
    if let Ok(meta) = fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("web cache directory must not be a symlink: {}", dir.display()),
            ));
        }
        if !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("web cache path is not a directory: {}", dir.display()),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            if let Some(my_uid) = current_effective_uid() {
                if meta.uid() != my_uid {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "web cache directory {} is owned by uid {}, expected {my_uid}",
                            dir.display(),
                            meta.uid()
                        ),
                    ));
                }
            }
            if (meta.mode() & 0o077) != 0 {
                let mut only_cache_files = true;
                for entry in fs::read_dir(dir)? {
                    only_cache_files &= is_cache_file_name(&entry?.file_name().to_string_lossy());
                }
                if only_cache_files {
                    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
                } else if (meta.mode() & 0o022) != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "web cache directory {} holds other files and is writable by other users",
                            dir.display()
                        ),
                    ));
                }
            }
        }
        return Ok(());
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)?;
    }
    Ok(())
}

fn restrict_file_permissions(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    let _ = path;
    Ok(())
}

fn atomic_write_new(dir: &Path, final_path: &Path, bytes: &[u8]) -> io::Result<()> {
    reject_symlink(final_path)?;
    let seq = CACHE_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".tmp.{}.{seq}", std::process::id()));

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let write_res = (|| -> io::Result<()> {
        let mut f = opts.open(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp_path, final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

fn trust_tier_to_bproof_u8(tier: TrustTier) -> u8 {
    match tier {
        TrustTier::L1Corroborated => TRUST_TIER_L1_CORROBORATED,
        _ => TRUST_TIER_L0_UNTRUSTED,
    }
}

fn build_bsrc_and_raw_facts(
    claims: &[QuarantinedClaim],
    _raw_hits: &[RustXngResult],
) -> (String, Vec<CachedClaimRecord>, Vec<RawFact>) {
    let mut source_text = String::new();
    let mut records = Vec::with_capacity(claims.len());
    let mut raw_facts = Vec::with_capacity(claims.len());

    for claim in claims {
        let start = source_text.len();
        let entry = format!("[URL: {}]\n{}", claim.source_url, claim.statement);
        // BproofSpanDescriptor stores byte_len in u16 (max 65535 bytes per span).
        let capped_entry = truncate_utf8_bytes(&entry, u16::MAX as usize);
        source_text.push_str(capped_entry);
        let end = source_text.len();
        source_text.push_str("\n\n");

        let byte_len = end.saturating_sub(start);
        if byte_len == 0 {
            continue;
        }

        records.push(CachedClaimRecord {
            fact_id: claim.fact_id,
            url: claim.source_url.clone(),
            title: claim.source_title.clone(),
            statement: claim.statement.clone(),
            tier: claim.tier,
            bsrc_byte_start: start,
            bsrc_byte_len: byte_len,
            quarantined_directive: claim.quarantined_directive,
        });

        let scoped_title = if claim.source_title.is_empty() {
            claim.source_url.clone()
        } else {
            format!("{} | {}", claim.source_url, claim.source_title)
        };

        raw_facts.push(RawFact {
            statement: claim.statement.clone(),
            source_span: (start, end),
            aliases: Vec::new(),
            title: Some(scoped_title),
            ..Default::default()
        });
    }

    (source_text, records, raw_facts)
}

fn validate_cached_bsrc_binding(meta: &CacheMetaFile, bsrc: &BsrcStore) -> bool {
    let full = bsrc.as_str();
    if let Some(ref expected_hex) = meta.bsrc_merkle_root_hex {
        let Ok(expected_root) = hex_decode_32(expected_hex) else {
            return false;
        };
        if compute_bsrc_merkle_root(full.as_bytes()) != expected_root {
            return false;
        }
    }
    for claim in &meta.claims {
        let Some(end) = claim.bsrc_byte_start.checked_add(claim.bsrc_byte_len) else {
            return false;
        };
        let expected_entry = format!("[URL: {}]\n{}", claim.url, claim.statement);
        let expected_capped = truncate_utf8_bytes(&expected_entry, u16::MAX as usize);
        if bsrc.excerpt((claim.bsrc_byte_start, end)) != Some(expected_capped) {
            return false;
        }
    }
    true
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn pack_claims_within_budget<T: Tokenizer>(
    query: &str,
    claims: &[CachedClaimRecord],
    budget_tokens: usize,
    include_quarantined_directives: bool,
    tokenizer: &T,
) -> (String, usize, Vec<PackedWebSpan>) {
    if budget_tokens == 0 || claims.is_empty() {
        return (String::new(), 0, Vec::new());
    }

    let query_words: Vec<String> = query
        .to_ascii_lowercase()
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| !w.is_empty())
        .collect();

    let mut indices: Vec<usize> = claims
        .iter()
        .enumerate()
        .filter(|(_, c)| include_quarantined_directives || !c.quarantined_directive)
        .map(|(idx, _)| idx)
        .collect();

    indices.sort_by(|&a, &b| {
        let ca = &claims[a];
        let cb = &claims[b];
        let tier_ord = cb.tier.as_u8().cmp(&ca.tier.as_u8());
        if tier_ord != std::cmp::Ordering::Equal {
            return tier_ord;
        }
        let ov_a = query_overlap_score(&query_words, &ca.statement);
        let ov_b = query_overlap_score(&query_words, &cb.statement);
        ov_b.cmp(&ov_a).then_with(|| a.cmp(&b))
    });

    let mut packed_text = String::new();
    let mut packed_spans = Vec::new();
    let mut used_tokens = 0usize;

    for idx in indices {
        let claim = &claims[idx];
        let line = packed_line(claim.tier, &claim.statement, &claim.url);
        let candidate = if packed_text.is_empty() {
            line.clone()
        } else {
            format!("{packed_text}\n{line}")
        };
        let cand_tokens = tokenizer.encode_text(&candidate).len();
        if cand_tokens <= budget_tokens {
            let line_tokens = cand_tokens.saturating_sub(used_tokens);
            packed_text = candidate;
            used_tokens = cand_tokens;
            packed_spans.push(PackedWebSpan {
                fact_id: claim.fact_id,
                url: claim.url.clone(),
                title: claim.title.clone(),
                statement: claim.statement.clone(),
                trust_tier: claim.tier,
                bsrc_byte_start: claim.bsrc_byte_start,
                bsrc_byte_len: claim.bsrc_byte_len,
                tokens: line_tokens,
            });
            continue;
        }

        // If nothing has been packed yet and the first claim is longer than budget_tokens,
        // binary-search a clean UTF-8 prefix that fits strictly within budget_tokens.
        if packed_spans.is_empty() {
            if let Some((fitted, tok_len)) = fit_line_prefix_to_budget(&line, budget_tokens, tokenizer)
            {
                packed_text = fitted;
                used_tokens = tok_len;
                packed_spans.push(PackedWebSpan {
                    fact_id: claim.fact_id,
                    url: claim.url.clone(),
                    title: claim.title.clone(),
                    statement: claim.statement.clone(),
                    trust_tier: claim.tier,
                    bsrc_byte_start: claim.bsrc_byte_start,
                    bsrc_byte_len: claim.bsrc_byte_len,
                    tokens: tok_len,
                });
            }
            break;
        }
    }

    (packed_text, used_tokens, packed_spans)
}

fn fit_line_prefix_to_budget<T: Tokenizer>(
    line: &str,
    budget_tokens: usize,
    tokenizer: &T,
) -> Option<(String, usize)> {
    let char_offsets: Vec<usize> = line.char_indices().map(|(i, _)| i).collect();
    if char_offsets.is_empty() {
        return None;
    }
    let mut lo = 1usize;
    let mut hi = char_offsets.len();
    let mut best: Option<(String, usize)> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let end_byte = if mid == char_offsets.len() {
            line.len()
        } else {
            char_offsets[mid]
        };
        let slice = line[..end_byte].trim_end();
        let toks = tokenizer.encode_text(slice).len();
        if toks <= budget_tokens {
            if !slice.is_empty() {
                best = Some((slice.to_string(), toks));
            }
            lo = mid + 1;
        } else {
            if mid == 1 {
                break;
            }
            hi = mid - 1;
        }
    }
    best
}

fn query_overlap_score(query_words: &[String], statement: &str) -> usize {
    if query_words.is_empty() {
        return 0;
    }
    let low = statement.to_ascii_lowercase();
    query_words.iter().filter(|w| low.contains(w.as_str())).count()
}

fn save_cache_meta(dir: &Path, path: &Path, meta: &CacheMetaFile) -> io::Result<()> {
    let mut root = BTreeMap::new();
    root.insert("query".to_string(), JsonVal::Str(meta.query.clone()));
    root.insert(
        "created_epoch_secs".to_string(),
        JsonVal::UInt(meta.created_epoch_secs),
    );
    root.insert("ttl_secs".to_string(), JsonVal::UInt(meta.ttl_secs));
    root.insert(
        "promoted_l1_count".to_string(),
        JsonVal::UInt(meta.promoted_l1_count as u64),
    );
    root.insert(
        "quarantined_injection_count".to_string(),
        JsonVal::UInt(meta.quarantined_injection_count as u64),
    );
    if let Some(ref root_hex) = meta.bsrc_merkle_root_hex {
        root.insert(
            "bsrc_merkle_root_hex".to_string(),
            JsonVal::Str(root_hex.clone()),
        );
    }

    let unresp_arr: Vec<JsonVal> = meta
        .unresponsive_engines
        .iter()
        .map(|u| {
            let mut m = BTreeMap::new();
            m.insert("engine".to_string(), JsonVal::Str(u.engine.clone()));
            m.insert("reason".to_string(), JsonVal::Str(u.reason.clone()));
            JsonVal::Obj(m)
        })
        .collect();
    root.insert(
        "unresponsive_engines".to_string(),
        JsonVal::Arr(unresp_arr),
    );

    let claims_arr: Vec<JsonVal> = meta
        .claims
        .iter()
        .map(|c| {
            let mut m = BTreeMap::new();
            m.insert("fact_id".to_string(), JsonVal::UInt(c.fact_id));
            m.insert("url".to_string(), JsonVal::Str(c.url.clone()));
            m.insert("title".to_string(), JsonVal::Str(c.title.clone()));
            m.insert("statement".to_string(), JsonVal::Str(c.statement.clone()));
            m.insert("tier".to_string(), JsonVal::UInt(c.tier.as_u8() as u64));
            m.insert(
                "bsrc_byte_start".to_string(),
                JsonVal::UInt(c.bsrc_byte_start as u64),
            );
            m.insert(
                "bsrc_byte_len".to_string(),
                JsonVal::UInt(c.bsrc_byte_len as u64),
            );
            m.insert(
                "quarantined_directive".to_string(),
                JsonVal::Bool(c.quarantined_directive),
            );
            JsonVal::Obj(m)
        })
        .collect();
    root.insert("claims".to_string(), JsonVal::Arr(claims_arr));

    let json = JsonVal::Obj(root).to_json_string();
    atomic_write_new(dir, path, json.as_bytes())
}

fn load_cache_meta(path: &Path) -> Result<CacheMetaFile, WebCacheError> {
    reject_symlink(path)?;
    let raw = fs::read_to_string(path)?;
    let val = parse_json(&raw).map_err(WebCacheError::Metadata)?;

    let query = val
        .get("query")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| WebCacheError::Metadata("missing query".to_string()))?
        .to_string();
    let created_epoch_secs = val
        .get("created_epoch_secs")
        .and_then(JsonVal::as_u64)
        .ok_or_else(|| WebCacheError::Metadata("missing created_epoch_secs".to_string()))?;
    let ttl_secs = val
        .get("ttl_secs")
        .and_then(JsonVal::as_u64)
        .unwrap_or(DEFAULT_WEB_CACHE_TTL_SECS);
    let promoted_l1_count = val
        .get("promoted_l1_count")
        .and_then(JsonVal::as_usize)
        .unwrap_or(0);
    let quarantined_injection_count = val
        .get("quarantined_injection_count")
        .and_then(JsonVal::as_usize)
        .unwrap_or(0);
    let bsrc_merkle_root_hex = val
        .get("bsrc_merkle_root_hex")
        .and_then(JsonVal::as_str)
        .map(str::to_string);

    let mut unresponsive_engines = Vec::new();
    if let Some(arr) = val.get("unresponsive_engines").and_then(JsonVal::as_arr) {
        for item in arr {
            if let Some(eng) = item.get("engine").and_then(JsonVal::as_str) {
                let reason = item
                    .get("reason")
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

    let mut claims = Vec::new();
    if let Some(arr) = val.get("claims").and_then(JsonVal::as_arr) {
        for item in arr {
            let fact_id = item
                .get("fact_id")
                .and_then(JsonVal::as_u64)
                .ok_or_else(|| WebCacheError::Metadata("missing claim fact_id".to_string()))?;
            let url = item
                .get("url")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let title = item
                .get("title")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let statement = item
                .get("statement")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let tier_u8 = item.get("tier").and_then(JsonVal::as_u64).unwrap_or(1) as u8;
            let tier = TrustTier::from_u8(tier_u8).unwrap_or(TrustTier::L0Staging);
            let bsrc_byte_start = item
                .get("bsrc_byte_start")
                .and_then(JsonVal::as_usize)
                .unwrap_or(0);
            let bsrc_byte_len = item
                .get("bsrc_byte_len")
                .and_then(JsonVal::as_usize)
                .unwrap_or(0);
            let quarantined_directive = item
                .get("quarantined_directive")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);

            claims.push(CachedClaimRecord {
                fact_id,
                url,
                title,
                statement,
                tier,
                bsrc_byte_start,
                bsrc_byte_len,
                quarantined_directive,
            });
        }
    }

    Ok(CacheMetaFile {
        query,
        created_epoch_secs,
        ttl_secs,
        promoted_l1_count,
        quarantined_injection_count,
        bsrc_merkle_root_hex,
        unresponsive_engines,
        claims,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::NaiveTokenizer;

    fn packed(name: &str, budget_tokens: usize) -> (PathBuf, WebSearchPackedResult) {
        let dir = std::env::temp_dir().join(format!("babelea_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let packer = WebCachePacker::new(WebCacheConfig {
            cache_dir: dir.clone(),
            budget_tokens,
            ..WebCacheConfig::default()
        });
        let req = RustXngSearchRequest::new("PostgreSQL vacuum");
        let res = packer
            .execute_with_fetcher(&req, &NaiveTokenizer, 1_700_000_000, || {
                Ok(RustXngSearchResponse {
                    query: req.query.clone(),
                    number_of_results: 1,
                    results: vec![RustXngResult {
                        title: "PG17".to_string(),
                        url: "https://pg.example.org/v17".to_string(),
                        content: "PostgreSQL 17 improves vacuum memory efficiency. \
                                  Logical replication supports failover slots."
                            .to_string(),
                        body: None,
                        engine: None,
                        engines: Vec::new(),
                        score: None,
                        published_date: None,
                    }],
                    unresponsive_engines: Vec::new(),
                })
            })
            .unwrap();
        (dir, res)
    }

    #[test]
    fn packed_text_must_match_the_certified_spans() {
        let (dir, res) = packed("packed_text", 200);
        assert_eq!(res.packed_spans.len(), 2);
        assert!(verify_packed_bproof(&res).unwrap().valid);
        let text = &res.packed_text;
        for forged in [
            text.replacen("[L0]", "[L1]", 1),
            text.replacen("vacuum", "index", 1),
            text.replacen("pg.example.org", "bbc.co.uk", 1),
            format!("{text}\n[L1] Extra claim. (source: https://evil.example/)"),
            text.lines().next().unwrap().to_string(),
            String::new(),
        ] {
            let mut bad = res.clone();
            bad.packed_text = forged;
            assert!(verify_packed_bproof(&bad).is_err(), "{}", bad.packed_text);
        }

        // Raising the span's tier together with its label contradicts the certificate.
        let mut bad = res.clone();
        bad.packed_text = text.replacen("[L0]", "[L1]", 1);
        bad.packed_spans[0].trust_tier = TrustTier::L1Corroborated;
        assert!(verify_packed_bproof(&bad).is_err());

        // A span added to the result but not to the certificate is rejected too.
        let mut bad = res.clone();
        bad.packed_spans.push(res.packed_spans[0].clone());
        bad.packed_text = format!("{text}\n{}", text.lines().next().unwrap());
        assert!(verify_packed_bproof(&bad).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn first_line_cut_to_the_budget_still_verifies() {
        let (dir, res) = packed("packed_text_cut", 4);
        assert_eq!(res.packed_spans.len(), 1);
        assert!(!res.packed_text.ends_with(')'), "{}", res.packed_text);
        assert!(verify_packed_bproof(&res).unwrap().valid);
        let mut bad = res.clone();
        bad.packed_text = res.packed_text.replacen("[L0]", "[L1]", 1);
        assert!(verify_packed_bproof(&bad).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
