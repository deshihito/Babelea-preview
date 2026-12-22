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

use crate::ingest::biba_manifest::TrustTier;
use crate::serve::JsonVal;
use crate::tokenizer::Tokenizer;
use std::collections::BTreeMap;

/// Provider-agnostic normalized web search hit schema shared across search backends
/// (RustXNG today; future Brave / Tavily / SearXNG providers).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchHit {
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub body: Option<String>,
    /// Unix epoch seconds when this hit was fetched.
    pub fetched_at: u64,
    pub engine: String,
}

impl SearchHit {
    /// Convert a provider-agnostic [`SearchHit`] into a [`RustXngResult`] for Phase 6A quarantine.
    pub fn into_rustxng_result(self) -> RustXngResult {
        let engines = if self.engine.is_empty() {
            Vec::new()
        } else {
            vec![self.engine.clone()]
        };
        RustXngResult {
            title: self.title,
            url: self.url,
            content: self.snippet,
            body: self.body,
            engine: if self.engine.is_empty() {
                None
            } else {
                Some(self.engine)
            },
            engines,
            score: None,
            published_date: None,
        }
    }
}

/// Provider-agnostic response bundle returned by [`WebSearchProvider::search_hits`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderSearchResponse {
    pub query: String,
    pub hits: Vec<SearchHit>,
    pub unresponsive_engines: Vec<RustXngUnresponsiveEngine>,
}

/// Pluggable web search backend trait (first-class implementation: [`RustXngClient`]).
pub trait WebSearchProvider {
    /// Short identifier of the provider (e.g. `"rustxng"`).
    fn provider_name(&self) -> &'static str;

    /// Deterministic cache namespace isolating entries across providers and endpoints.
    fn cache_namespace(&self) -> String {
        self.provider_name().to_string()
    }

    /// Execute a search request and return normalized [`SearchHit`] records plus diagnostics.
    fn search_hits(
        &self,
        req: &RustXngSearchRequest,
    ) -> Result<ProviderSearchResponse, RustXngError>;
}

impl WebSearchProvider for RustXngClient {
    fn provider_name(&self) -> &'static str {
        "rustxng"
    }

    fn cache_namespace(&self) -> String {
        normalize_endpoint_namespace(self.provider_name(), &self.config().base_url)
    }

    fn search_hits(
        &self,
        req: &RustXngSearchRequest,
    ) -> Result<ProviderSearchResponse, RustXngError> {
        self.search(req).map(ProviderSearchResponse::from_rustxng)
    }
}

impl ProviderSearchResponse {
    /// The hits of a RustXNG response received just now.
    pub(crate) fn from_rustxng(resp: RustXngSearchResponse) -> Self {
        let fetched_at = current_epoch_secs();
        let hits = resp
            .results
            .into_iter()
            .map(|r| {
                let engine = r
                    .engine
                    .or_else(|| r.engines.first().cloned())
                    .unwrap_or_else(|| "rustxng".to_string());
                SearchHit {
                    url: r.url,
                    title: r.title,
                    snippet: r.content,
                    body: r.body,
                    fetched_at,
                    engine,
                }
            })
            .collect();
        Self {
            query: resp.query,
            hits,
            unresponsive_engines: resp.unresponsive_engines,
        }
    }
}

/// Run a cached, quarantined, budget-packed, and `Bproof`-certified search through any [`WebSearchProvider`].
pub fn search_with_provider<P, T>(
    packer: &WebCachePacker,
    provider: &P,
    req: &RustXngSearchRequest,
    tokenizer: &T,
    now_epoch_secs: u64,
) -> Result<WebSearchPackedResult, WebCacheError>
where
    P: WebSearchProvider + ?Sized,
    T: Tokenizer,
{
    execute_provider_search(packer, provider, req, tokenizer, now_epoch_secs, false)
}

/// Force-refresh (`web-sync`) a query through any [`WebSearchProvider`], updating the local `.bpack` + `.bsrc` cache.
pub fn sync_with_provider<P, T>(
    packer: &WebCachePacker,
    provider: &P,
    req: &RustXngSearchRequest,
    tokenizer: &T,
    now_epoch_secs: u64,
) -> Result<WebSearchPackedResult, WebCacheError>
where
    P: WebSearchProvider + ?Sized,
    T: Tokenizer,
{
    execute_provider_search(packer, provider, req, tokenizer, now_epoch_secs, true)
}

fn execute_provider_search<P, T>(
    packer: &WebCachePacker,
    provider: &P,
    req: &RustXngSearchRequest,
    tokenizer: &T,
    now_epoch_secs: u64,
    force_refresh: bool,
) -> Result<WebSearchPackedResult, WebCacheError>
where
    P: WebSearchProvider + ?Sized,
    T: Tokenizer,
{
    let ns = packer
        .config()
        .provider_namespace
        .clone()
        .unwrap_or_else(|| provider.cache_namespace());
    packer.execute_with_fetcher_namespaced_mode(
        req,
        &ns,
        tokenizer,
        now_epoch_secs,
        force_refresh,
        || {
        let p_resp = provider.search_hits(req)?;
        let results: Vec<RustXngResult> = p_resp
            .hits
            .into_iter()
            .map(SearchHit::into_rustxng_result)
            .collect();
        let number_of_results = results.len();
        Ok(RustXngSearchResponse {
            query: p_resp.query,
            number_of_results,
            results,
            unresponsive_engines: p_resp.unresponsive_engines,
        })
    })
}

/// Serialize a [`WebSearchPackedResult`] into a structured [`JsonVal`] for CLI `--json` and MCP responses.
pub fn web_search_result_to_json(res: &WebSearchPackedResult, provider: &str) -> JsonVal {
    let bproof_valid = res
        .bproof
        .as_ref()
        .map(|_| verify_packed_bproof(res).map(|rep| rep.valid).unwrap_or(false))
        .unwrap_or(false);

    let mut root = BTreeMap::new();
    root.insert("provider".to_string(), JsonVal::Str(provider.to_string()));
    root.insert("query".to_string(), JsonVal::Str(res.query.clone()));
    root.insert("cache_key".to_string(), JsonVal::Str(res.cache_key.clone()));
    root.insert("cache_hit".to_string(), JsonVal::Bool(res.cache_hit));
    root.insert(
        "packed_text".to_string(),
        JsonVal::Str(res.packed_text.clone()),
    );
    root.insert(
        "used_tokens".to_string(),
        JsonVal::UInt(res.used_tokens as u64),
    );
    root.insert(
        "budget_tokens".to_string(),
        JsonVal::UInt(res.budget_tokens as u64),
    );
    root.insert(
        "total_quarantined_claims".to_string(),
        JsonVal::UInt(res.total_quarantined_claims as u64),
    );
    root.insert(
        "promoted_l1_count".to_string(),
        JsonVal::UInt(res.promoted_l1_count as u64),
    );
    root.insert(
        "quarantined_injection_count".to_string(),
        JsonVal::UInt(res.quarantined_injection_count as u64),
    );
    root.insert(
        "bpack_path".to_string(),
        JsonVal::Str(res.bpack_path.to_string_lossy().into_owned()),
    );
    root.insert(
        "bsrc_path".to_string(),
        JsonVal::Str(res.bsrc_path.to_string_lossy().into_owned()),
    );
    root.insert(
        "bproof_path".to_string(),
        if res.bproof.is_some() && !res.bproof_path.as_os_str().is_empty() {
            JsonVal::Str(res.bproof_path.to_string_lossy().into_owned())
        } else {
            JsonVal::Null
        },
    );
    root.insert("bproof_valid".to_string(), JsonVal::Bool(bproof_valid));
    root.insert(
        "bsrc_merkle_root_hex".to_string(),
        match &res.bsrc_merkle_root_hex {
            Some(hex) => JsonVal::Str(hex.clone()),
            None => JsonVal::Null,
        },
    );

    let unresp = res
        .unresponsive_engines
        .iter()
        .map(|u| {
            let mut m = BTreeMap::new();
            m.insert("engine".to_string(), JsonVal::Str(u.engine.clone()));
            m.insert("reason".to_string(), JsonVal::Str(u.reason.clone()));
            JsonVal::Obj(m)
        })
        .collect();
    root.insert("unresponsive_engines".to_string(), JsonVal::Arr(unresp));

    let spans = res
        .packed_spans
        .iter()
        .map(|sp| {
            let mut m = BTreeMap::new();
            m.insert("fact_id".to_string(), JsonVal::Str(sp.fact_id.to_string()));
            m.insert("url".to_string(), JsonVal::Str(sp.url.clone()));
            m.insert("title".to_string(), JsonVal::Str(sp.title.clone()));
            m.insert("statement".to_string(), JsonVal::Str(sp.statement.clone()));
            let tier_str = match sp.trust_tier {
                TrustTier::L1Corroborated => "L1Corroborated",
                TrustTier::L2Verified => "L2Verified",
                TrustTier::L3Axiom => "L3Axiom",
                TrustTier::ColdArchive => "ColdArchive",
                TrustTier::L0Staging => "L0Staging",
            };
            m.insert("trust_tier".to_string(), JsonVal::Str(tier_str.to_string()));
            m.insert(
                "bsrc_byte_start".to_string(),
                JsonVal::UInt(sp.bsrc_byte_start as u64),
            );
            m.insert(
                "bsrc_byte_len".to_string(),
                JsonVal::UInt(sp.bsrc_byte_len as u64),
            );
            m.insert("tokens".to_string(), JsonVal::UInt(sp.tokens as u64));
            JsonVal::Obj(m)
        })
        .collect();
    root.insert("spans".to_string(), JsonVal::Arr(spans));

    JsonVal::Obj(root)
}
