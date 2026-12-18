//! Phase 21 (`#163`): Zero-dependency MCP / JSON-RPC 2.0 Infinite Context & MTP Grafting tools.
//!
//! Exposes three hardened JSON-RPC 2.0 / MCP handlers:
//! - `babelea_expand` / `babelea/expand`: isolated sub-task `.bsrc` verbatim span / summary-node
//!   expansion with strict bound-directory path confinement, fail-closed byte-range fact coverage,
//!   bi-temporal & tombstone checks, Biba trust-floor enforcement, and `.bproof` 4 KiB page Merkle
//!   + span-interval coverage verification.
//! - `babelea_epoch_compact` / `babelea/epoch_compact`: deterministic 3-tier session epoch
//!   compaction (`Frozen` / `EpochWarm` / `AppendTail`) backed by
//!   [`crate::repack::kv_delta::KvMonotonicSessionLedger`], MUC contradiction & bitemporal
//!   expiration auditing, monotonic `[PATCH]` emission on pinned slot supersession, strict caller
//!   token-budget adherence, and fail-closed Biba `L0Staging` non-promotion enforcement.
//! - `babelea_draft_graft` / `babelea/draft_graft`: two-stage MTP × Babelea lookahead
//!   tree-grafting proposer over live verified facts returning topologically ordered draft nodes,
//!   128-bit causal attention masks, and expected acceptance length.

use super::bproof::{
    compute_bsrc_merkle_root, hash256, hex_decode, hex_decode_32, hex_encode, hex_encode_32,
    verify_bproof_offline, BproofCertificate, BproofIssueParams, BproofSpanInput,
    BproofVerifyContext, BsrcMerkleTree, TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L2_VERIFIED,
    TRUST_TIER_L3_SOVEREIGN,
};
use super::{normalize_for_compare, obj, parse_optional_day_arg, tool_schema, JsonVal};
use crate::bpack::{Bpack, Tombstone};
use crate::bpack_compress::open_bpack_auto;
use crate::bsrc_compress::UnifiedBsrcView;
use crate::code::constraint_atoms::compile_constraint_atoms;
use crate::code::muc_trace::{MucStagingGate, WriteTierRoute};
use crate::fact::{FactId, TokenId};
use crate::ffi::{
    build_mtp_grafted_draft_tree_into, verify_greedy_grafted_continuation, BabeleaMtpBranch,
    GraftedDraftTree, BABELEA_MAX_MTP_BRANCHES, BABELEA_MAX_TREE_NODES,
    BABELEA_MTP_BRANCH_MAX_TOKENS, GRAFT_NODE_ORIGIN_ARENA, GRAFT_NODE_ORIGIN_GRAFTED,
    GRAFT_NODE_ORIGIN_MTP,
};
use crate::ingest::biba_manifest::{
    BibaConflictTracker, BmanifestV3, TrustTier, TRUST_MASK_ALL, TRUST_MASK_L0_STAGING,
    TRUST_MASK_VERIFIED_DEFAULT,
};
use crate::normalize::canonical_iso_date;
use crate::overlay::{manifest_path_for, OverlayEngine, OverlaySource};
use crate::repack::kv_delta::{KvDeltaCandidate, KvDeltaConfig, KvMonotonicSessionLedger};
use crate::repack::modal_packer::{
    compute_fact_bloom40_mask, ModalCandidate, TypedVerbatimSkeleton,
};
use crate::serialize::draft_tree::{
    DraftTreeArena, DraftTreeConfig, MAX_DRAFT_BRANCH, MAX_DRAFT_DEPTH, MAX_SUFFIX_TOKENS,
    MIN_SUFFIX_TOKENS,
};
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Hard ceiling (`256 KiB`) on a single isolated `.bsrc` span expansion via `babelea_expand`.
pub const MAX_EXPAND_SPAN_BYTES: usize = 256 * 1024;

/// Maximum `.bsrc` container size (`64 MiB`) read into memory during MCP `.bsrc` expansion.
pub const MAX_EXPAND_BSRC_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum hex-encoded `.bproof` certificate byte payload (`256 KiB`).
pub const MAX_BPROOF_WIRE_BYTES: usize = 256 * 1024;

/// Maximum prefix token length accepted by `babelea_draft_graft`.
pub const MAX_GRAFT_PREFIX_TOKENS: usize = 4_096;

/// Maximum facts indexed into a transient `DraftTreeArena` in `babelea_draft_graft`.
pub const MAX_GRAFT_ARENA_FACTS: usize = 2_048;

/// Maximum explicit candidates passed to `babelea_epoch_compact`.
pub const MAX_EPOCH_CANDIDATES: usize = 512;

/// Default soft token threshold per L1 compacted summary DAG group (`128`).
pub const DEFAULT_DAG_TAU_SOFT: usize = 128;

/// Default hard token ceiling per L1 compacted summary DAG group (`512`).
pub const DEFAULT_DAG_TAU_HARD: usize = 512;

const MAX_INMEM_SESSION_LEDGERS: usize = 64;

fn in_memory_session_ledgers() -> &'static Mutex<BTreeMap<String, KvMonotonicSessionLedger>> {
    static MAP: OnceLock<Mutex<BTreeMap<String, KvMonotonicSessionLedger>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[derive(Clone, Default)]
struct SessionOriginMeta {
    /// Per-fact canonical origin store key (e.g. `"pack::/abs/path/a.bpack"`), persisted alongside
    /// `.bkvl` in `.bkvl.bkvlo` so cold restarts distinguish same-pack compaction from cross-pack
    /// resumption (`#4971704873` & `#4971359060`).
    fact_origins: HashMap<FactId, String>,
    fact_slots: HashMap<FactId, (String, String)>,
}

impl SessionOriginMeta {
    fn encode_bkvlo(&self) -> Vec<u8> {
        let mut fids: Vec<FactId> = self
            .fact_origins
            .keys()
            .chain(self.fact_slots.keys())
            .copied()
            .collect();
        fids.sort_unstable();
        fids.dedup();

        let mut out = String::from("BKVLO1\n");
        for fid in fids {
            let orig_hex = self
                .fact_origins
                .get(&fid)
                .map(|s| hex_encode(s.as_bytes()))
                .unwrap_or_default();
            let (subj_hex, attr_hex) = self
                .fact_slots
                .get(&fid)
                .map(|(s, a)| (hex_encode(s.as_bytes()), hex_encode(a.as_bytes())))
                .unwrap_or_default();
            out.push_str(&format!("{fid}\t{orig_hex}\t{subj_hex}\t{attr_hex}\n"));
        }
        out.into_bytes()
    }

    fn decode_bkvlo(bytes: &[u8]) -> Result<Self, String> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| "invalid UTF-8 in .bkvlo session origin sidecar".to_string())?;
        let mut lines = text.lines();
        let Some(header) = lines.next() else {
            return Err("empty .bkvlo session origin sidecar".to_string());
        };
        if header.trim() != "BKVLO1" {
            return Err("unrecognized .bkvlo session origin sidecar magic".to_string());
        }
        let mut meta = Self::default();
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() != 4 {
                return Err("malformed record in .bkvlo session origin sidecar".to_string());
            }
            let fid = parts[0]
                .parse::<FactId>()
                .map_err(|_| "invalid FactId in .bkvlo session origin sidecar".to_string())?;
            if !parts[1].is_empty() {
                let raw = hex_decode(parts[1])
                    .map_err(|e| format!("invalid origin hex in .bkvlo: {e}"))?;
                let orig = String::from_utf8(raw)
                    .map_err(|_| "invalid UTF-8 origin in .bkvlo".to_string())?;
                meta.fact_origins.insert(fid, orig);
            }
            if !parts[2].is_empty() || !parts[3].is_empty() {
                let raw_s =
                    hex_decode(parts[2]).map_err(|e| format!("invalid slot hex in .bkvlo: {e}"))?;
                let raw_a =
                    hex_decode(parts[3]).map_err(|e| format!("invalid slot hex in .bkvlo: {e}"))?;
                let s = String::from_utf8(raw_s)
                    .map_err(|_| "invalid UTF-8 slot subject in .bkvlo".to_string())?;
                let a = String::from_utf8(raw_a)
                    .map_err(|_| "invalid UTF-8 slot attr in .bkvlo".to_string())?;
                meta.fact_slots.insert(fid, (s, a));
            }
        }
        Ok(meta)
    }
}

fn in_memory_session_origin_meta() -> &'static Mutex<BTreeMap<String, SessionOriginMeta>> {
    static META_MAP: OnceLock<Mutex<BTreeMap<String, SessionOriginMeta>>> = OnceLock::new();
    META_MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Evicts matching process-local in-memory session ledgers and origin metadata (used in integration
/// tests to simulate cold server process restarts without disturbing parallel test sessions).
#[doc(hidden)]
pub fn evict_infinite_session_ram_cache_for_test(key_substring: &str) {
    in_memory_session_ledgers()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|k, _| !k.contains(key_substring));
    in_memory_session_origin_meta()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|k, _| !k.contains(key_substring));
}

fn session_ledger_cache_key(engine: &OverlayEngine, session_id: &str) -> String {
    let scope = engine
        .bpack_path()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("ptr:{:x}", (engine as *const OverlayEngine) as usize));
    format!("{scope}::{session_id}")
}

/// Return JSON-RPC / MCP tool schemas for the 3 Phase 21 Infinite Context & MTP tools.
pub fn infinite_tool_schemas() -> Vec<JsonVal> {
    vec![
        tool_schema(
            "babelea_expand",
            "Expand an isolated sub-task verbatim span or summary/fact node from a confined .bsrc sidecar with optional .bproof 4KiB page Merkle root and inclusion verification.",
            vec![
                (
                    "pack_path",
                    "string",
                    "Optional .bpack path confined under the server's bound workspace directory (defaults to bound .bpack).",
                ),
                (
                    "bsrc_path",
                    "string",
                    "Optional confined .bsrc path under the server's bound workspace directory (defaults to sibling <pack>.bsrc).",
                ),
                (
                    "summary_node_id",
                    "string",
                    "Optional summary node or fact selector (e.g. '0', 'dag:0', '#s42', '@s42', or 64-bit FactId).",
                ),
                (
                    "fact_id",
                    "string",
                    "Optional 64-bit FactId (decimal string or integer) whose .bsrc span should be expanded.",
                ),
                (
                    "fact_dense_id",
                    "integer",
                    "Optional 0-based dense fact ID inside the target .bpack.",
                ),
                (
                    "byte_offset",
                    "integer",
                    "Optional explicit 0-based byte start offset in .bsrc (used with byte_len).",
                ),
                (
                    "byte_len",
                    "integer",
                    "Optional explicit byte length in .bsrc (1..=262144, used with byte_offset).",
                ),
                (
                    "max_bytes",
                    "integer",
                    "Optional isolated expansion byte ceiling (default/max 262144).",
                ),
                (
                    "as_of_day",
                    "integer",
                    "Optional Unix day anchor for bi-temporal [valid_from, valid_to] gating.",
                ),
                (
                    "min_trust_tier",
                    "string",
                    "Optional minimum Biba trust tier required for expansion (L1Corroborated | L2Verified | L3Sovereign).",
                ),
                (
                    "include_bproof",
                    "boolean",
                    "When true, issue and offline-verify a .bproof 4KiB page Merkle inclusion certificate over the expanded span.",
                ),
                (
                    "bproof_path",
                    "string",
                    "Optional confined .bproof certificate file to verify fail-closed against .bsrc before returning text.",
                ),
                (
                    "bproof_hex",
                    "string",
                    "Optional hex-encoded BproofCertificate (alias of certificate_hex) verified fail-closed against .bsrc and the requested span.",
                ),
                (
                    "certificate_hex",
                    "string",
                    "Optional hex-encoded BproofCertificate to verify fail-closed against .bsrc before returning text.",
                ),
                (
                    "expected_merkle_root_hex",
                    "string",
                    "Optional 64-char hex expected 256-bit .bsrc Merkle root enforced fail-closed.",
                ),
            ],
            &[],
        ),
        tool_schema(
            "babelea_epoch_compact",
            "Run deterministic multi-turn 3-tier session epoch compaction (Frozen / EpochWarm / AppendTail) over KvMonotonicSessionLedger with MUC contradiction & bitemporal auditing and strict Biba L0Staging non-promotion enforcement.",
            vec![
                (
                    "session_id",
                    "string",
                    "Session identifier (default 'default').",
                ),
                (
                    "action",
                    "string",
                    "Compaction action: 'compact' (default), 'status', or 'rollover'.",
                ),
                (
                    "query",
                    "string",
                    "Optional turn/epoch focus query used to rank active verified facts.",
                ),
                (
                    "turn1_prefix_budget",
                    "integer",
                    "Frozen Tier-0 Turn-1 prefix token budget (default 250).",
                ),
                (
                    "epoch_warm_budget",
                    "integer",
                    "EpochWarm Tier-1 deterministic skeleton token budget (default 128).",
                ),
                (
                    "delta_budget",
                    "integer",
                    "AppendTail Tier-2 delta frame token budget (default 64).",
                ),
                (
                    "as_of_day",
                    "integer",
                    "Optional Unix day anchor for bitemporal [valid_from, valid_to] filtering.",
                ),
                (
                    "promote_fact_ids",
                    "array",
                    "Optional list of FactId strings requested for pinned prefix promotion (fails closed if any target is Biba L0Staging).",
                ),
                (
                    "ledger_path",
                    "string",
                    "Optional confined .bkvl ledger snapshot path inside the server's bound directory.",
                ),
            ],
            &[],
        ),
        tool_schema(
            "babelea_draft_graft",
            "Propose a zero-allocation two-stage MTP x Babelea grafted speculative continuation draft tree and 128-bit causal masks against live verified facts.",
            vec![
                (
                    "pack_path",
                    "string",
                    "Optional confined .bpack path under the server's bound directory (defaults to resident engine).",
                ),
                (
                    "prefix_tokens",
                    "array",
                    "Active generation prefix BPE u32 token IDs (or omit and pass prefix_text).",
                ),
                (
                    "prefix_text",
                    "string",
                    "Optional UTF-8 generation prefix text tokenized with the server tokenizer when prefix_tokens is omitted.",
                ),
                (
                    "mtp_branches",
                    "array",
                    "Optional MTP lookahead branches ({tokens:[u32,...], score_q8:u16}, 1..=4 tokens per branch).",
                ),
                (
                    "query",
                    "string",
                    "Optional retrieval query scoping which verified facts populate the draft arena.",
                ),
                ("max_depth", "integer", "Max draft tree depth (1..=16, default 16)."),
                ("max_branch", "integer", "Max branching factor per node (1..=4, default 4)."),
                ("max_nodes", "integer", "Max total draft nodes (1..=128, default 64)."),
            ],
            &[],
        ),
    ]
}

/// Whether `method` names one of the Phase 21 Infinite Context / MTP JSON-RPC / MCP methods.
pub fn is_infinite_rpc_method(method: &str) -> bool {
    matches!(
        method,
        "babelea_expand"
            | "babelea/expand"
            | "babelea_epoch_compact"
            | "babelea/epoch_compact"
            | "babelea_draft_graft"
            | "babelea/draft_graft"
    )
}

/// Dispatch helper returning `None` when `method` is not a Phase 21 Infinite Context / MTP tool.
pub fn try_dispatch_infinite_tool<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Option<Result<JsonVal, String>> {
    if !is_infinite_rpc_method(method) {
        return None;
    }
    Some(handle_infinite_rpc_method(engine, tokenizer, method, args))
}

/// Handle a Phase 21 JSON-RPC / MCP method using the bound directory of `engine`
/// as the strict path-confinement root whenever filesystem artifacts are accessed.
pub fn handle_infinite_rpc_method<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    match method {
        "babelea_expand" | "babelea/expand" => {
            let bound_root = resolve_engine_bound_root(engine)?;
            handle_expand_in_root(engine, tokenizer, &bound_root, args)
        }
        "babelea_epoch_compact" | "babelea/epoch_compact" => {
            let bound_root_opt = if engine.bpack_path().is_some() {
                Some(resolve_engine_bound_root(engine)?)
            } else {
                None
            };
            handle_epoch_compact(engine, tokenizer, bound_root_opt.as_deref(), args)
        }
        "babelea_draft_graft" | "babelea/draft_graft" => {
            let bound_root_opt = if engine.bpack_path().is_some() {
                Some(resolve_engine_bound_root(engine)?)
            } else {
                None
            };
            handle_draft_graft(engine, tokenizer, bound_root_opt.as_deref(), args)
        }
        other => Err(format!("unknown infinite-context RPC method '{other}'")),
    }
}

/// Handle a Phase 21 JSON-RPC / MCP method confined under an explicit `allowed_root`.
pub fn handle_infinite_rpc_method_in_root<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    allowed_root: &Path,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    match method {
        "babelea_expand" | "babelea/expand" => {
            handle_expand_in_root(engine, tokenizer, allowed_root, args)
        }
        "babelea_epoch_compact" | "babelea/epoch_compact" => {
            handle_epoch_compact(engine, tokenizer, Some(allowed_root), args)
        }
        "babelea_draft_graft" | "babelea/draft_graft" => {
            handle_draft_graft(engine, tokenizer, Some(allowed_root), args)
        }
        other => Err(format!("unknown infinite-context RPC method '{other}'")),
    }
}

// ---------------------------------------------------------------------------
// Deterministic compacted DAG group builder (shared by CLI & MCP)
// ---------------------------------------------------------------------------

/// One active non-tombstoned, non-superseded leaf fact inside a [`CompactedDagTable`].
#[derive(Clone, Debug)]
pub struct CompactedDagLeaf {
    /// 0-based dense fact ID inside the source `.bpack`.
    pub dense_id: u32,
    /// 64-bit content-derived `FactId`.
    pub fact_id: FactId,
    /// Raw token count of the fact (`>= 1`).
    pub raw_tokens: usize,
    /// Deterministic typed verbatim skeleton rendered for L1 summary nodes.
    pub skeleton: TypedVerbatimSkeleton,
}

/// One L1 compacted summary DAG group (`dag:N`) grouping one or more [`CompactedDagLeaf`] entries.
#[derive(Clone, Debug)]
pub struct CompactedDagGroup {
    /// 0-based DAG group index `N` (`dag:N`).
    pub group_idx: usize,
    /// Ordered leaf indices into [`CompactedDagTable::leaves`].
    pub leaf_indices: Vec<usize>,
    /// Sum of raw leaf token counts in this group.
    pub raw_tokens: usize,
    /// Sum of compacted skeleton token costs in this group.
    pub compacted_tokens: usize,
}

/// Deterministic hierarchical summary DAG table constructed from a `.bpack` and optional `.btomb`.
#[derive(Clone, Debug)]
pub struct CompactedDagTable {
    /// Ordered active leaf facts included in the DAG.
    pub leaves: Vec<CompactedDagLeaf>,
    /// Ordered L1 summary DAG groups (`dag:0`, `dag:1`, ...).
    pub groups: Vec<CompactedDagGroup>,
    /// Total raw tokens across all active leaf facts.
    pub raw_tokens_total: usize,
    /// Total compacted skeleton tokens across all L1 groups.
    pub compacted_tokens_total: usize,
    /// Effective soft token threshold (`>= 1`).
    pub tau_soft: usize,
    /// Effective hard token ceiling (`>= tau_soft`).
    pub tau_hard: usize,
}

fn split_subject_value_for_dag_skeleton(
    statement: &str,
    fallback_idx: u32,
) -> (String, String, String) {
    let trimmed = statement.trim();
    if let Some((lhs, rhs)) = trimmed.split_once('=') {
        let subj = lhs.trim();
        let val = rhs.trim();
        if !subj.is_empty() && !val.is_empty() {
            return (
                subj.chars().take(40).collect(),
                "eq".to_string(),
                val.chars().take(64).collect(),
            );
        }
    }
    if let Some((lhs, rhs)) = trimmed.split_once(':') {
        let subj = lhs.trim();
        let val = rhs.trim();
        if !subj.is_empty() && !val.is_empty() {
            return (
                subj.chars().take(40).collect(),
                "prop".to_string(),
                val.chars().take(64).collect(),
            );
        }
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() >= 3 {
        let subj = words[..2].join(" ");
        let val = words[2..].join(" ");
        return (
            subj.chars().take(40).collect(),
            "stmt".to_string(),
            val.chars().take(64).collect(),
        );
    }
    (
        format!("fact_{fallback_idx}"),
        "stmt".to_string(),
        trimmed.chars().take(64).collect(),
    )
}

/// Reconstruct the deterministic compacted summary DAG group table (`dag:0..dag:K-1`) over active
/// non-superseded, non-tombstoned facts in `pack`.
pub fn build_compacted_dag_table<T: Tokenizer>(
    pack: &Bpack,
    tomb_opt: Option<&Tombstone>,
    bsrc_bytes_opt: Option<&[u8]>,
    tokenizer: &T,
    raw_tau_soft: usize,
    raw_tau_hard: usize,
) -> CompactedDagTable {
    let tau_soft = raw_tau_soft.max(1);
    let tau_hard = raw_tau_hard.max(tau_soft);
    let mut leaves: Vec<CompactedDagLeaf> = Vec::new();
    let mut raw_tokens_total = 0usize;

    for d in 0..pack.num_facts() {
        if pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded()) {
            continue;
        }
        if tomb_opt.is_some_and(|t| t.is_dead(d)) {
            continue;
        }
        let fid = pack.fact_meta_v2(d).map_or(u64::from(d), |m| m.fact_id_hash);
        let ftoks = pack.fact_tokens(d);
        let tok_len = ftoks.len().max(1);
        raw_tokens_total += tok_len;

        let text = bsrc_bytes_opt
            .and_then(|bsrc_bytes| {
                let (s, e) = pack.fact_span(d)?;
                let slice = bsrc_bytes.get(s..e)?;
                std::str::from_utf8(slice).ok().map(str::to_string)
            })
            .unwrap_or_else(|| tokenizer.decode(&ftoks));

        let (subject, attribute_key, value) = split_subject_value_for_dag_skeleton(&text, d);
        let ym = pack
            .fact_meta_v2(d)
            .map(|m| {
                let iso = canonical_iso_date(i64::from(m.valid_from));
                iso.get(..7).unwrap_or("2026-12").to_string()
            })
            .unwrap_or_else(|| "2026-12".to_string());
        let modal = ModalCandidate {
            fact_id: fid,
            relevance: 1.0,
            bloom40: compute_fact_bloom40_mask(&text),
            verbatim_tokens: tok_len,
            skeleton_tokens: None,
            tier: 2,
            source_id: d,
            subject,
            attribute_key,
            value,
            verbatim_span: text,
            year_month: ym,
            valid_from_year: None,
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: None,
        };
        let skeleton = TypedVerbatimSkeleton::from_candidate_with_tokenizer(&modal, tokenizer);
        leaves.push(CompactedDagLeaf {
            dense_id: d,
            fact_id: fid,
            raw_tokens: tok_len,
            skeleton,
        });
    }

    let mut raw_groups: Vec<Vec<usize>> = Vec::new();
    let mut cur_group: Vec<usize> = Vec::new();
    let mut cur_tokens = 0usize;
    for (idx, leaf) in leaves.iter().enumerate() {
        let next_cost = leaf.skeleton.token_cost.max(1);
        if !cur_group.is_empty() && (cur_tokens + next_cost > tau_hard || cur_tokens >= tau_soft) {
            raw_groups.push(std::mem::take(&mut cur_group));
            cur_tokens = 0;
        }
        cur_group.push(idx);
        cur_tokens += next_cost;
    }
    if !cur_group.is_empty() {
        raw_groups.push(cur_group);
    }

    let mut groups = Vec::with_capacity(raw_groups.len());
    let mut compacted_tokens_total = 0usize;
    for (g_idx, leaf_indices) in raw_groups.into_iter().enumerate() {
        let mut group_raw = 0usize;
        let mut group_comp = 0usize;
        for &li in &leaf_indices {
            group_raw += leaves[li].raw_tokens;
            group_comp += leaves[li].skeleton.token_cost;
        }
        compacted_tokens_total += group_comp;
        groups.push(CompactedDagGroup {
            group_idx: g_idx,
            leaf_indices,
            raw_tokens: group_raw,
            compacted_tokens: group_comp,
        });
    }

    CompactedDagTable {
        leaves,
        groups,
        raw_tokens_total,
        compacted_tokens_total,
        tau_soft,
        tau_hard,
    }
}

/// Verify fail-closed that `cert`'s certified spans (at or above `required_min_trust_tier`)
/// cover every requested `(byte_start, byte_end)` interval in `requested_intervals` and satisfy
/// `cert.header.min_trust_tier >= required_min_trust_tier`.
pub fn verify_bproof_covers_intervals(
    cert: &BproofCertificate,
    requested_intervals: &[(usize, usize)],
    expected_primary_fact_id: Option<FactId>,
    required_min_trust_tier: u8,
) -> Result<(), String> {
    if cert.header.min_trust_tier < required_min_trust_tier {
        return Err(format!(
            "certificate min_trust_tier ({}) is below required floor ({required_min_trust_tier})",
            cert.header.min_trust_tier
        ));
    }
    if requested_intervals.is_empty() {
        return Err("no target byte interval to verify against .bproof certificate".to_string());
    }
    if cert.spans.is_empty() {
        return Err("certificate contains zero certified spans".to_string());
    }

    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(cert.spans.len());
    for sp in &cert.spans {
        if sp.byte_len == 0 {
            return Err(format!(
                "certificate contains empty span for fact_id {}",
                sp.fact_id
            ));
        }
        if sp.trust_tier < required_min_trust_tier {
            return Err(format!(
                "certificate span fact_id {} trust_tier ({}) is below required floor ({required_min_trust_tier})",
                sp.fact_id, sp.trust_tier
            ));
        }
        let s = sp.byte_start as usize;
        let e = s
            .checked_add(sp.byte_len as usize)
            .ok_or_else(|| "certificate span byte offset overflow".to_string())?;
        intervals.push((s, e));
    }
    intervals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut coalesced: Vec<(usize, usize)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = coalesced.last_mut() {
            if s <= last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        coalesced.push((s, e));
    }

    for &(req_s, req_e) in requested_intervals {
        if req_e <= req_s {
            return Err(format!("invalid empty requested byte span ({req_s}..{req_e})"));
        }
        let covered = coalesced
            .iter()
            .any(|&(cs, ce)| cs <= req_s && req_e <= ce);
        if !covered {
            return Err(format!(
                "certificate spans do not cover requested .bsrc byte interval [{req_s}, {req_e}) (fact_span_mismatch)"
            ));
        }
    }

    if let Some(exp_fid) = expected_primary_fact_id.filter(|&id| id != 0) {
        let &(req_s, req_e) = &requested_intervals[0];
        let any_matching_fid = cert.spans.iter().any(|sp| {
            let s = sp.byte_start as usize;
            let e = s.saturating_add(sp.byte_len as usize);
            s < req_e && e > req_s && sp.fact_id == exp_fid
        });
        if !any_matching_fid {
            return Err(format!(
                "certificate span fact_id does not match requested fact_id {exp_fid} (fact_span_mismatch)"
            ));
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Strict workspace-root path confinement & Biba pack/tombstone resolution
// ---------------------------------------------------------------------------

fn contains_traversal_or_nul(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') {
        return true;
    }
    if raw.contains("../") || raw.contains("..\\") || raw == ".." {
        return true;
    }
    Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
}

fn resolve_engine_bound_root(engine: &OverlayEngine) -> Result<PathBuf, String> {
    let Some(bound_bpack) = engine.bpack_path() else {
        return Err(
            "server is not bound to a .bpack path; refusing unbound filesystem access"
                .to_string(),
        );
    };
    let bound_abs = normalize_for_compare(bound_bpack)
        .ok_or_else(|| "unable to canonicalize bound .bpack path".to_string())?;
    let Some(parent) = bound_abs.parent() else {
        return Err("bound .bpack path has no parent directory".to_string());
    };
    normalize_for_compare(parent)
        .ok_or_else(|| "unable to canonicalize server bound directory".to_string())
}

fn reject_symlink_in_chain(path: &Path, root: &Path, field_name: &str) -> Result<(), String> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if let Ok(meta) = std::fs::symlink_metadata(p) {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "refusing '{field_name}': symlink paths are forbidden"
                ));
            }
        }
        if p == root {
            break;
        }
        cur = p.parent();
    }
    Ok(())
}

/// Resolve and strictly confine `raw_path` beneath `allowed_root`, rejecting
/// `..` traversal, NUL bytes, symlinks anywhere in the ancestor chain, paths
/// outside `allowed_root`, and mismatched file extensions.
pub fn resolve_confined_infinite_path(
    allowed_root: &Path,
    raw_path: &str,
    field_name: &str,
    expected_ext: &str,
) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if contains_traversal_or_nul(trimmed) {
        return Err(format!(
            "refusing '{field_name}': path traversal or empty path is forbidden"
        ));
    }
    let root = normalize_for_compare(allowed_root)
        .ok_or_else(|| "unable to canonicalize allowed root directory".to_string())?;
    let candidate = if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        root.join(trimmed)
    };

    reject_symlink_in_chain(&candidate, &root, field_name)?;

    let normalized = normalize_for_compare(&candidate)
        .ok_or_else(|| format!("refusing '{field_name}': unable to normalize target path"))?;
    if !normalized.starts_with(&root) || normalized == root {
        return Err(format!(
            "refusing '{field_name}' outside allowed workspace root ({})",
            root.display()
        ));
    }

    reject_symlink_in_chain(&normalized, &root, field_name)?;

    let ext_ok = normalized
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| match expected_ext {
            "bpack" => e.eq_ignore_ascii_case("bpack") || e.eq_ignore_ascii_case("bpackz"),
            "bsrc" => e.eq_ignore_ascii_case("bsrc") || e.eq_ignore_ascii_case("bsrcz"),
            _ => e.eq_ignore_ascii_case(expected_ext),
        });
    if !ext_ok {
        return Err(format!(
            "refusing '{field_name}': expected '.{expected_ext}' extension"
        ));
    }
    Ok(normalized)
}

fn resolve_optional_pack_path(
    engine: &OverlayEngine,
    allowed_root: &Path,
    args: &JsonVal,
) -> Result<Option<PathBuf>, String> {
    if let Some(raw_val) = args.get("pack_path") {
        if !matches!(raw_val, JsonVal::Null) {
            let raw = raw_val
                .as_str()
                .ok_or_else(|| "field 'pack_path' must be a string".to_string())?;
            let p = resolve_confined_infinite_path(allowed_root, raw, "pack_path", "bpack")?;
            return Ok(Some(p));
        }
    }
    if let Some(bound) = engine.bpack_path() {
        let bound_abs = normalize_for_compare(bound)
            .ok_or_else(|| "unable to canonicalize bound .bpack path".to_string())?;
        if bound_abs.is_file() {
            let confined = resolve_confined_infinite_path(
                allowed_root,
                &bound_abs.to_string_lossy(),
                "pack_path",
                "bpack",
            )?;
            return Ok(Some(confined));
        }
    }
    Ok(None)
}

struct ConfinedPackContext {
    pack: Bpack,
    tombstone: Tombstone,
    has_any_tombstone: bool,
    /// `Some(tier)` when `pack_path` is a bound engine shard or listed in a verified `.bmanifest`;
    /// `None` when `pack_path` is an unauthenticated external `.bpack` lacking a `.bmanifest`.
    verified_pack_tier: Option<TrustTier>,
    is_bound_engine_shard: bool,
}

fn merge_tombstone_into(dst: &mut Tombstone, src: &Tombstone, num_facts: u32) -> bool {
    let lim = src.num_facts.min(num_facts);
    let mut any = false;
    for d in 0..lim {
        if src.is_dead(d) {
            dst.mark_dead(d);
            any = true;
        }
    }
    any
}

fn open_confined_pack_context(
    engine: &OverlayEngine,
    allowed_root: &Path,
    pack_path: &Path,
) -> Result<ConfinedPackContext, String> {
    let root_norm = normalize_for_compare(allowed_root)
        .ok_or_else(|| "unable to canonicalize allowed root".to_string())?;
    let pack_norm = normalize_for_compare(pack_path)
        .ok_or_else(|| "unable to normalize confined .bpack path".to_string())?;
    reject_symlink_in_chain(&pack_norm, &root_norm, "pack_path")?;

    let pack =
        open_bpack_auto(&pack_norm).map_err(|e| format!("failed to open confined .bpack: {e}"))?;
    let num_facts = pack.num_facts();
    let mut merged_tomb = Tombstone::new(num_facts);
    let mut has_any_tomb = false;

    // 1. Check whether `pack_norm` matches a bound shard in `engine.shards()`.
    let mut bound_shard_tier: Option<TrustTier> = None;
    let mut is_bound_shard = false;
    for sh in engine.shards() {
        if let Some(sp) = &sh.bpack_path {
            if normalize_for_compare(sp).as_deref() == Some(pack_norm.as_path()) {
                is_bound_shard = true;
                bound_shard_tier = Some(match bound_shard_tier {
                    Some(prev) => prev.min(sh.trust_tier),
                    None => sh.trust_tier,
                });
                if merge_tombstone_into(&mut merged_tomb, &sh.tombstone, num_facts) {
                    has_any_tomb = true;
                }
            }
        }
    }

    // 2. Discover sidecar `.btomb` files (`<file>.bpack.btomb` takes authoritative precedence
    //    over stem-fallback `<stem>.btomb` when `<file>.bpack.btomb` exists on disk).
    let cand1 = PathBuf::from(format!("{}.btomb", pack_norm.display()));
    let cand2 = pack_norm.with_extension("btomb");
    let mut loaded_full_sidecar = false;
    if let Ok(meta1) = std::fs::symlink_metadata(&cand1) {
        if meta1.file_type().is_symlink() {
            return Err("refusing 'tombstone': symlink paths are forbidden".to_string());
        }
        if meta1.is_file() {
            reject_symlink_in_chain(&cand1, &root_norm, "tombstone")?;
            let loaded = Tombstone::load_from_path(&cand1)
                .map_err(|e| format!("failed to load tombstone '{}': {e}", cand1.display()))?;
            has_any_tomb = true;
            loaded_full_sidecar = true;
            let _ = merge_tombstone_into(&mut merged_tomb, &loaded, num_facts);
        }
    }
    if !loaded_full_sidecar {
        if let Ok(meta2) = std::fs::symlink_metadata(&cand2) {
            if meta2.file_type().is_symlink() {
                return Err("refusing 'tombstone': symlink paths are forbidden".to_string());
            }
            if meta2.is_file() {
                reject_symlink_in_chain(&cand2, &root_norm, "tombstone")?;
                let loaded = Tombstone::load_from_path(&cand2)
                    .map_err(|e| format!("failed to load tombstone '{}': {e}", cand2.display()))?;
                has_any_tomb = true;
                let _ = merge_tombstone_into(&mut merged_tomb, &loaded, num_facts);
            }
        }
    }

    // 3. Inspect companion `.bmanifest` (and any sibling `*.bmanifest` in the confined directory)
    //    to resolve Biba `TrustTier` and manifest-referenced `.btomb` sidecars.
    let mut manifest_tier: Option<TrustTier> = None;
    let primary_mpath = manifest_path_for(&pack_norm);
    let mut candidate_manifests: Vec<(PathBuf, bool)> = Vec::new();
    if std::fs::symlink_metadata(&primary_mpath).is_ok() {
        candidate_manifests.push((primary_mpath.clone(), true));
    }
    if let Some(parent_dir) = pack_norm.parent() {
        if let Ok(rd) = std::fs::read_dir(parent_dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                let is_bman = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("bmanifest"));
                if is_bman && p != primary_mpath {
                    candidate_manifests.push((p, false));
                }
            }
        }
    }

    for (mpath, must_parse) in candidate_manifests {
        let Ok(smeta) = std::fs::symlink_metadata(&mpath) else {
            continue;
        };
        if smeta.file_type().is_symlink() {
            if must_parse {
                return Err("refusing '.bmanifest': symlink paths are forbidden".to_string());
            }
            continue;
        }
        if !smeta.is_file() {
            continue;
        }
        if reject_symlink_in_chain(&mpath, &root_norm, "bmanifest").is_err() {
            continue;
        }
        let Some(m_norm) = normalize_for_compare(&mpath) else {
            continue;
        };
        if !m_norm.starts_with(&root_norm) {
            continue;
        }
        let manifest = match BmanifestV3::load_from_path(&m_norm) {
            Ok(m) => m,
            Err(e) => {
                if must_parse {
                    return Err(format!(
                        "failed to verify '.bmanifest' '{}': {e}",
                        m_norm.display()
                    ));
                }
                continue;
            }
        };
        let Some(mdir) = m_norm.parent() else {
            continue;
        };
        for entry in &manifest.entries {
            let entry_bpack = mdir.join(&entry.bpack_rel);
            if normalize_for_compare(&entry_bpack).as_deref() == Some(pack_norm.as_path()) {
                manifest_tier = Some(match manifest_tier {
                    Some(prev) => prev.min(entry.trust_tier),
                    None => entry.trust_tier,
                });
                if !entry.btomb_rel.is_empty() {
                    let tp = mdir.join(&entry.btomb_rel);
                    if let Ok(tmeta) = std::fs::symlink_metadata(&tp) {
                        if tmeta.file_type().is_symlink() {
                            return Err(
                                "refusing manifest '.btomb': symlink paths are forbidden"
                                    .to_string(),
                            );
                        }
                        if tmeta.is_file() {
                            reject_symlink_in_chain(&tp, &root_norm, "tombstone")?;
                            if let Some(tp_norm) = normalize_for_compare(&tp) {
                                if tp_norm.starts_with(&root_norm) {
                                    let loaded = Tombstone::load_from_path(&tp_norm).map_err(|e| {
                                        format!("failed to load manifest tombstone: {e}")
                                    })?;
                                    has_any_tomb = true;
                                    let _ =
                                        merge_tombstone_into(&mut merged_tomb, &loaded, num_facts);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let verified_pack_tier = match (bound_shard_tier, manifest_tier) {
        (Some(bt), Some(mt)) => Some(bt.min(mt)),
        (Some(bt), None) => Some(bt),
        (None, Some(mt)) => Some(mt),
        (None, None) => None,
    };

    Ok(ConfinedPackContext {
        pack,
        tombstone: merged_tomb,
        has_any_tombstone: has_any_tomb,
        verified_pack_tier,
        is_bound_engine_shard: is_bound_shard,
    })
}

fn resolve_pack_fact_trust_tier(
    engine: &OverlayEngine,
    pack_ctx: &ConfinedPackContext,
    dense_id: u32,
    fact_id: FactId,
) -> TrustTier {
    if let Some(pack_tier) = pack_ctx.verified_pack_tier {
        return pack_tier;
    }
    // External unbound `.bpack` without a `.bmanifest`:
    // Only inherit a bound shard's verified tier if `engine` holds the exact same `fact_id`
    // with a 100% bit-identical token sequence (e.g. a compressed `.bpackz` mirror of the
    // bound pack); otherwise classify conservatively as `TrustTier::L0Staging` (SEC_0002).
    if let Some((shard_idx, sh_dense)) = engine.find_shard_location(fact_id) {
        if let Some(sh) = engine.shards().get(shard_idx) {
            if sh.bpack.fact_tokens(sh_dense) == pack_ctx.pack.fact_tokens(dense_id) {
                return sh.trust_tier;
            }
        }
    }
    TrustTier::L0Staging
}

fn engine_contains_fact_anywhere(engine: &OverlayEngine, fact_id: FactId) -> bool {
    engine.delta_store().get(fact_id).is_some()
        || engine
            .shards()
            .iter()
            .any(|sh| sh.bpack.contains_fact_id(fact_id))
}

fn is_fact_dead_in_engine(engine: &OverlayEngine, fact_id: FactId) -> bool {
    engine_contains_fact_anywhere(engine, fact_id) && !engine.is_fact_alive(fact_id)
}

/// Inclusive bi-temporal validity check (`valid_from <= as_of_day <= valid_to` with `valid_from <= valid_to`),
/// matching `pack::valid_at` and `bproof::check_fact_bitemporal_window`.
#[inline]
fn is_bitemporal_window_active(
    valid_from: Option<i64>,
    valid_to: Option<i64>,
    as_of_day: i64,
) -> bool {
    if let (Some(vf), Some(vt)) = (valid_from, valid_to) {
        if vf > vt {
            return false;
        }
    }
    if let Some(vf) = valid_from {
        if as_of_day < vf {
            return false;
        }
    }
    if let Some(vt) = valid_to {
        if as_of_day > vt {
            return false;
        }
    }
    true
}

fn canonical_bsrc_stem(path: &Path) -> Option<String> {
    let fname = path.file_name()?.to_str()?;
    let lower = fname.to_ascii_lowercase();
    let stem = if lower.ends_with(".bsrc") {
        &fname[..fname.len() - 5]
    } else if lower.ends_with(".bsrcz") {
        &fname[..fname.len() - 6]
    } else {
        return None;
    };
    if stem.is_empty() {
        None
    } else {
        Some(stem.to_string())
    }
}

fn bpack_matches_bsrc_stem(
    bpack_path: &Path,
    bsrc_dir_norm: Option<&Path>,
    bsrc_stem: &str,
) -> bool {
    if let Some(bdir) = bsrc_dir_norm {
        let pdir = bpack_path.parent().and_then(normalize_for_compare);
        if pdir.as_deref() != Some(bdir) {
            return false;
        }
    }
    let Some(fname) = bpack_path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = fname.to_ascii_lowercase();
    let pack_stem = if lower.ends_with(".bpack") {
        &fname[..fname.len() - 6]
    } else if lower.ends_with(".bpackz") {
        &fname[..fname.len() - 7]
    } else {
        return false;
    };
    if pack_stem == bsrc_stem {
        return true;
    }
    // Match LSM shard filenames `<bsrc_stem>.s<hex_shard_id>.bpack` (`overlay.rs:203`).
    pack_stem
        .strip_prefix(bsrc_stem)
        .and_then(|rest| rest.strip_prefix(".s"))
        .is_some_and(|hex| !hex.is_empty() && hex.chars().all(|c| c.is_ascii_hexdigit()))
}

fn verify_pack_fact_bsrc_provenance<T: Tokenizer>(
    pack: &Bpack,
    dense_id: u32,
    bsrc_bytes: &[u8],
    fs: usize,
    fe: usize,
    tokenizer: &T,
    fallback_day: i64,
) -> Result<(), String> {
    if fe <= fs || fe > bsrc_bytes.len() {
        return Err(format!(
            "refusing raw byte-range expansion: covering fact span ({fs}..{fe}) is out of bounds for target .bsrc ({} bytes)",
            bsrc_bytes.len()
        ));
    }
    let span_str = std::str::from_utf8(&bsrc_bytes[fs..fe]).map_err(|_| {
        "refusing raw byte-range expansion: covering fact span in target .bsrc is not valid UTF-8"
            .to_string()
    })?;
    let pack_toks = pack.fact_tokens(dense_id);
    let pack_decoded = tokenizer.decode(&pack_toks);

    fn collapse_ws(s: &str) -> String {
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    let raw_collapsed = collapse_ws(span_str);
    let pack_collapsed = collapse_ws(&pack_decoded);
    if raw_collapsed == pack_collapsed {
        return Ok(());
    }

    let rec_day = pack
        .fact_meta_v2(dense_id)
        .map(|m| i64::from(m.recorded_at))
        .or_else(|| pack.fact_meta(dense_id).map(|m| i64::from(m.recorded_at)))
        .unwrap_or(fallback_day);
    let norm_span = crate::normalize::normalize_text(span_str, rec_day);
    if collapse_ws(&norm_span) == pack_collapsed {
        return Ok(());
    }
    if tokenizer.encode_fact(span_str).tokens == pack_toks
        || tokenizer.encode_fact(&norm_span).tokens == pack_toks
    {
        return Ok(());
    }

    Err(
        "refusing raw byte-range expansion: target .bsrc content does not match authorizing .bpack fact provenance"
            .to_string(),
    )
}

fn gather_authorizing_pack_contexts_for_bsrc(
    engine: &OverlayEngine,
    allowed_root: &Path,
    explicit_pack_specified: bool,
    primary_pack_path_opt: Option<&Path>,
    bsrc_path: &Path,
) -> Result<Vec<ConfinedPackContext>, String> {
    fn push_unique_path(candidate_paths: &mut Vec<PathBuf>, cand: PathBuf) {
        if let Some(cn) = normalize_for_compare(&cand) {
            if !candidate_paths
                .iter()
                .any(|existing| normalize_for_compare(existing).as_ref() == Some(&cn))
            {
                candidate_paths.push(cn);
            }
        }
    }

    let bsrc_norm = normalize_for_compare(bsrc_path);
    let bsrc_dir_norm = bsrc_norm
        .as_deref()
        .and_then(Path::parent)
        .map(Path::to_path_buf);
    let bsrc_stem_opt = canonical_bsrc_stem(bsrc_path);
    let mut candidate_paths: Vec<PathBuf> = Vec::new();

    if explicit_pack_specified {
        if let Some(pp) = primary_pack_path_opt {
            if pp.is_file() {
                push_unique_path(&mut candidate_paths, pp.to_path_buf());
            }
        }
    }

    // Always inspect direct sibling `<stem>.bpack` and `<stem>.bpackz` in the same directory
    // so callers cannot pair an L2 `pack_path` with an `L0Staging` or tombstoned `.bsrc`!
    for ext in ["bpack", "bpackz"] {
        let sibling_bpack = bsrc_path.with_extension(ext);
        if std::fs::symlink_metadata(&sibling_bpack).is_ok() {
            let confined_sib = resolve_confined_infinite_path(
                allowed_root,
                &sibling_bpack.to_string_lossy(),
                "pack_path",
                "bpack",
            )?;
            if confined_sib.is_file() {
                push_unique_path(&mut candidate_paths, confined_sib);
            }
        }
    }

    // Include ONLY bound shards in `engine.shards()` (and `engine.bpack_path()`) whose canonical
    // stem matches `bsrc_path` (`<stem>.bpack`, `<stem>.bpackz`, or LSM shard `<stem>.s<hex>.bpack`).
    // NEVER fall back to unrelated bound shards (`#4971359363`)!
    if let Some(bsrc_stem) = &bsrc_stem_opt {
        for sh in engine.shards() {
            if let Some(sp) = &sh.bpack_path {
                if bpack_matches_bsrc_stem(sp, bsrc_dir_norm.as_deref(), bsrc_stem) {
                    if let Ok(confined_sp) = resolve_confined_infinite_path(
                        allowed_root,
                        &sp.to_string_lossy(),
                        "pack_path",
                        "bpack",
                    ) {
                        if confined_sp.is_file() {
                            push_unique_path(&mut candidate_paths, confined_sp);
                        }
                    }
                }
            }
        }
        if !explicit_pack_specified {
            if let Some(pp) = primary_pack_path_opt {
                if pp.is_file() && bpack_matches_bsrc_stem(pp, bsrc_dir_norm.as_deref(), bsrc_stem)
                {
                    push_unique_path(&mut candidate_paths, pp.to_path_buf());
                }
            }
        }
    }

    let mut out = Vec::with_capacity(candidate_paths.len());
    for cp in &candidate_paths {
        out.push(open_confined_pack_context(engine, allowed_root, cp)?);
    }
    Ok(out)
}

fn current_utc_day_safe() -> i64 {
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        20_805
    }
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        super::current_utc_day()
    }
}

fn parse_as_of_day_arg(args: &JsonVal) -> Result<Option<i64>, String> {
    if let Some(d) = parse_optional_day_arg(args, "as_of_day")? {
        return Ok(Some(d));
    }
    parse_optional_day_arg(args, "as_of")
}

fn parse_bool_arg(args: &JsonVal, field: &str, default: bool) -> Result<bool, String> {
    match args.get(field) {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("invalid '{field}': expected boolean")),
    }
}

fn parse_strict_usize_arg(
    args: &JsonVal,
    field: &str,
    default: Option<usize>,
    min_val: usize,
    max_val: usize,
) -> Result<usize, String> {
    let Some(v) = args.get(field) else {
        return default.ok_or_else(|| format!("missing required integer '{field}'"));
    };
    if matches!(v, JsonVal::Null) {
        return default.ok_or_else(|| format!("field '{field}' cannot be null"));
    }
    let u: u64 = match v {
        JsonVal::UInt(u) => *u,
        JsonVal::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 && *n <= (u64::MAX as f64) => {
            *n as u64
        }
        JsonVal::Str(s) => s
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("invalid '{field}': expected non-negative integer"))?,
        _ => {
            return Err(format!(
                "invalid '{field}': expected integer in {min_val}..={max_val}"
            ));
        }
    };
    let val = usize::try_from(u)
        .map_err(|_| format!("invalid '{field}': {u} exceeds platform usize"))?;
    if val < min_val || val > max_val {
        return Err(format!(
            "invalid '{field}' {val}: must be in {min_val}..={max_val}"
        ));
    }
    Ok(val)
}

fn parse_trust_tier_val(val: &JsonVal, field: &str) -> Result<TrustTier, String> {
    if let Some(s) = val.as_str() {
        let trimmed = s.trim();
        if let Ok(num) = trimmed.parse::<u8>() {
            return TrustTier::from_u8(num).ok_or_else(|| {
                format!("invalid '{field}': numeric trust tier {num} out of range 0..=4")
            });
        }
        return TrustTier::parse_str(trimmed).ok_or_else(|| {
            format!(
                "invalid '{field}' '{trimmed}': expected ColdArchive | L0Staging | L1Corroborated | L2Verified | L3Sovereign"
            )
        });
    }
    if let Some(u) = val.as_u64() {
        let byte = u8::try_from(u)
            .map_err(|_| format!("invalid '{field}': numeric trust tier {u} out of range 0..=4"))?;
        return TrustTier::from_u8(byte).ok_or_else(|| {
            format!("invalid '{field}': numeric trust tier {byte} out of range 0..=4")
        });
    }
    Err(format!(
        "invalid '{field}': expected Biba trust tier string or integer 0..=4"
    ))
}

fn trust_tier_to_bproof_u8(tier: TrustTier) -> u8 {
    match tier {
        TrustTier::ColdArchive => 0,
        TrustTier::L0Staging => 1,
        TrustTier::L1Corroborated => TRUST_TIER_L1_CORROBORATED,
        TrustTier::L2Verified => TRUST_TIER_L2_VERIFIED,
        TrustTier::L3Axiom => TRUST_TIER_L3_SOVEREIGN,
    }
}

#[derive(Clone, Debug)]
enum ParsedExpandSelector {
    DagGroup(usize),
    DenseOnly(u32),
    FactOrDense {
        dense_hint: Option<u32>,
        fact_id: FactId,
    },
}

fn parse_expand_selector(val: &JsonVal, field: &str) -> Result<ParsedExpandSelector, String> {
    match val {
        JsonVal::UInt(u) => Ok(ParsedExpandSelector::FactOrDense {
            dense_hint: u32::try_from(*u).ok(),
            fact_id: *u,
        }),
        JsonVal::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 => {
            let u = *n as u64;
            Ok(ParsedExpandSelector::FactOrDense {
                dense_hint: u32::try_from(u).ok(),
                fact_id: u,
            })
        }
        JsonVal::Str(s) => {
            let t = s.trim();
            if t.is_empty() {
                return Err(format!("invalid '{field}': selector must be non-empty"));
            }
            if let Some(rest) = t.strip_prefix("dag:") {
                let g = rest.trim().parse::<usize>().map_err(|_| {
                    format!("invalid '{field}' '{t}': expected 'dag:<unsigned_group_index>'")
                })?;
                return Ok(ParsedExpandSelector::DagGroup(g));
            }
            if let Some(rest) = t
                .strip_prefix("dense:")
                .or_else(|| t.strip_prefix("node:"))
            {
                let d = rest.trim().parse::<u32>().map_err(|_| {
                    format!("invalid '{field}' '{t}': expected unsigned 32-bit node/dense ID")
                })?;
                return Ok(ParsedExpandSelector::DenseOnly(d));
            }
            let digits = t
                .strip_prefix("#s")
                .or_else(|| t.strip_prefix("@s"))
                .or_else(|| t.strip_prefix("fact:"))
                .unwrap_or(t);
            let id = digits.trim().parse::<u64>().map_err(|_| {
                format!(
                    "invalid '{field}' '{t}': expected integer ID, '#s<id>', '@s<id>', or 'dag:<id>'"
                )
            })?;
            Ok(ParsedExpandSelector::FactOrDense {
                dense_hint: u32::try_from(id).ok(),
                fact_id: id,
            })
        }
        _ => Err(format!(
            "invalid '{field}': expected integer or string identifier"
        )),
    }
}

fn parse_fact_id_only(val: &JsonVal, field: &str) -> Result<FactId, String> {
    match parse_expand_selector(val, field)? {
        ParsedExpandSelector::FactOrDense { fact_id, .. } => Ok(fact_id),
        ParsedExpandSelector::DenseOnly(d) => Ok(u64::from(d)),
        ParsedExpandSelector::DagGroup(_) => Err(format!(
            "invalid '{field}': expected 64-bit FactId, not a 'dag:N' group selector"
        )),
    }
}

// ---------------------------------------------------------------------------
// 1. babelea_expand — Isolated sub-task .bsrc span expansion + .bproof verify
// ---------------------------------------------------------------------------

struct ResolvedMemberSpan {
    fact_id: FactId,
    dense_id: Option<u32>,
    byte_start: usize,
    byte_len: usize,
    trust_tier: TrustTier,
}

struct ResolvedExpansionPlan {
    primary_fact_id: FactId,
    primary_dense_id: Option<u32>,
    summary_node_id: Option<String>,
    effective_trust_tier: TrustTier,
    member_spans: Vec<ResolvedMemberSpan>,
    /// Exact `.bsrc` byte intervals `[start, end)` read by this expansion.
    requested_intervals: Vec<(usize, usize)>,
}

fn load_confined_bsrc_bytes(bsrc_path: &Path) -> Result<(Vec<u8>, bool), String> {
    let meta = std::fs::metadata(bsrc_path)
        .map_err(|e| format!("failed to stat confined .bsrc '{}': {e}", bsrc_path.display()))?;
    if meta.len() > MAX_EXPAND_BSRC_BYTES {
        return Err(format!(
            "confined .bsrc size {} exceeds safety cap of {MAX_EXPAND_BSRC_BYTES} bytes",
            meta.len()
        ));
    }
    let raw = std::fs::read(bsrc_path)
        .map_err(|e| format!("failed to read confined .bsrc '{}': {e}", bsrc_path.display()))?;
    let view = UnifiedBsrcView::from_bytes(raw)
        .map_err(|e| format!("invalid .bsrc container: {e}"))?;
    let is_compressed = view.is_compressed();
    if view.total_len() > MAX_EXPAND_BSRC_BYTES {
        return Err(format!(
            "uncompressed .bsrc payload {} exceeds safety cap of {MAX_EXPAND_BSRC_BYTES} bytes",
            view.total_len()
        ));
    }
    let all = view
        .read_all()
        .map_err(|e| format!("failed to decode .bsrc payload: {e}"))?;
    Ok((all, is_compressed))
}

fn validate_pack_fact_for_expansion(
    engine: &OverlayEngine,
    pack_ctx: &ConfinedPackContext,
    dense_id: u32,
    as_of_day: Option<i64>,
    allow_revoked: bool,
) -> Result<ResolvedMemberSpan, String> {
    let pack = &pack_ctx.pack;
    let meta2 = pack.fact_meta_v2(dense_id);
    let meta1 = pack.fact_meta(dense_id);
    let fact_id = meta2.map_or(u64::from(dense_id), |m| m.fact_id_hash);
    let is_superseded = meta2.is_some_and(|m| m.is_superseded());
    let is_tombstoned = (pack_ctx.has_any_tombstone && pack_ctx.tombstone.is_dead(dense_id))
        || is_fact_dead_in_engine(engine, fact_id);
    if (is_superseded || is_tombstoned) && !allow_revoked {
        return Err(format!(
            "refusing expansion of revoked/superseded fact_id {fact_id} (dense_id {dense_id})"
        ));
    }
    if let Some(day) = as_of_day {
        let vf = meta1.and_then(|m| m.valid_from_day());
        let vt = meta1.and_then(|m| m.valid_to_day());
        if !is_bitemporal_window_active(vf, vt, day) && !allow_revoked {
            return Err(format!(
                "refusing expansion of bitemporally expired/inactive fact_id {fact_id} at as_of_day {day}"
            ));
        }
    }
    let (start, end) = pack.fact_span(dense_id).ok_or_else(|| {
        format!("fact_id {fact_id} (dense_id {dense_id}) has no reversible .bsrc byte span")
    })?;
    let byte_len = end.saturating_sub(start);
    if byte_len == 0 {
        return Err(format!(
            "fact_id {fact_id} (dense_id {dense_id}) has an empty .bsrc byte span"
        ));
    }
    let trust_tier = resolve_pack_fact_trust_tier(engine, pack_ctx, dense_id, fact_id);
    Ok(ResolvedMemberSpan {
        fact_id,
        dense_id: Some(dense_id),
        byte_start: start,
        byte_len,
        trust_tier,
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_expansion_plan<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    pack_ctx_opt: Option<&ConfinedPackContext>,
    raw_auth_pack_ctxs: &[ConfinedPackContext],
    bsrc_bytes: &[u8],
    args: &JsonVal,
    max_bytes_cap: usize,
    as_of_day_opt: Option<i64>,
) -> Result<ResolvedExpansionPlan, String> {
    let allow_revoked = parse_bool_arg(args, "allow_revoked", false)?;
    let effective_day = as_of_day_opt.unwrap_or_else(current_utc_day_safe);

    let has_explicit_offset = args
        .get("byte_offset")
        .or_else(|| args.get("byte_start"))
        .is_some_and(|v| !matches!(v, JsonVal::Null));
    let has_explicit_len = args
        .get("byte_len")
        .or_else(|| args.get("byte_end"))
        .is_some_and(|v| !matches!(v, JsonVal::Null));

    if has_explicit_offset || has_explicit_len {
        let start = if args
            .get("byte_offset")
            .is_some_and(|v| !matches!(v, JsonVal::Null))
        {
            parse_strict_usize_arg(args, "byte_offset", None, 0, bsrc_bytes.len())?
        } else if args
            .get("byte_start")
            .is_some_and(|v| !matches!(v, JsonVal::Null))
        {
            parse_strict_usize_arg(args, "byte_start", None, 0, bsrc_bytes.len())?
        } else {
            return Err(
                "missing 'byte_offset' (or 'byte_start') for explicit byte-span expansion"
                    .to_string(),
            );
        };

        let byte_len = if let Some(len_v) = args.get("byte_len") {
            if matches!(len_v, JsonVal::Null) {
                return Err("field 'byte_len' cannot be null".to_string());
            }
            parse_strict_usize_arg(args, "byte_len", None, 1, max_bytes_cap)?
        } else if let Some(end_v) = args.get("byte_end") {
            if matches!(end_v, JsonVal::Null) {
                return Err("field 'byte_end' cannot be null".to_string());
            }
            let end = parse_strict_usize_arg(args, "byte_end", None, 1, bsrc_bytes.len())?;
            if end <= start {
                return Err(format!(
                    "invalid span: byte_end ({end}) must be > byte_start ({start})"
                ));
            }
            let l = end - start;
            if l > max_bytes_cap {
                return Err(format!(
                    "requested span byte_len {l} exceeds isolated expansion limit of {max_bytes_cap} bytes"
                ));
            }
            l
        } else {
            return Err(
                "missing 'byte_len' (or 'byte_end') for explicit byte-span expansion".to_string(),
            );
        };

        let req_end = start
            .checked_add(byte_len)
            .ok_or_else(|| "span byte offset overflow".to_string())?;
        if req_end > bsrc_bytes.len() {
            return Err(format!(
                "span ({start}..{req_end}) exceeds .bsrc payload length {}",
                bsrc_bytes.len()
            ));
        }

        // SEC_0001: Raw byte-range expansion MUST be authorized across ALL governing `.bpack`
        // shards for `bsrc_path` (explicit `pack_path`, sibling `<bsrc>.bpack`, and all bound
        // `OverlayEngine` shards sharing that `.bsrc`). Never fall back to `TrustTier::L2Verified`!
        if raw_auth_pack_ctxs.is_empty() {
            return Err(
                "refusing raw byte-range .bsrc expansion without authorizing .bpack metadata"
                    .to_string(),
            );
        }

        let explicit_fid = match args.get("fact_id") {
            Some(v) if !matches!(v, JsonVal::Null) => Some(parse_fact_id_only(v, "fact_id")?),
            _ => None,
        };

        let mut covering: Vec<ResolvedMemberSpan> = Vec::new();
        let mut active_intervals: Vec<(usize, usize)> = Vec::new();
        for auth_ctx in raw_auth_pack_ctxs {
            for d in 0..auth_ctx.pack.num_facts() {
                let Some((fs, fe)) = auth_ctx.pack.fact_span(d) else {
                    continue;
                };
                if fe <= fs || !(fs < req_end && fe > start) {
                    continue;
                }
                let validated = validate_pack_fact_for_expansion(
                    engine,
                    auth_ctx,
                    d,
                    Some(effective_day),
                    allow_revoked,
                )?;
                verify_pack_fact_bsrc_provenance(
                    &auth_ctx.pack,
                    d,
                    bsrc_bytes,
                    fs,
                    fe,
                    tokenizer,
                    effective_day,
                )?;
                active_intervals.push((fs, fe));
                covering.push(validated);
            }
        }

        // Also check live delta facts in `engine` if any governing shard is a bound engine shard
        // and any delta fact carries an explicit non-empty `source.span` overlapping `[start, req_end)`.
        if raw_auth_pack_ctxs.iter().any(|c| c.is_bound_engine_shard) {
            let l0_delta = collect_engine_l0_delta_ids(engine, tokenizer);
            for df in engine.delta_store().all_facts() {
                let (fs, fe) = df.source.span;
                if fe <= fs || !(fs < req_end && fe > start) {
                    continue;
                }
                if df.superseded_by.is_some() && !allow_revoked {
                    return Err(format!(
                        "refusing raw byte-range expansion overlapping superseded delta fact_id {}",
                        df.id
                    ));
                }
                if !is_bitemporal_window_active(df.valid_from, df.valid_to, effective_day)
                    && !allow_revoked
                {
                    return Err(format!(
                        "refusing raw byte-range expansion overlapping bitemporally expired delta fact_id {} at as_of_day {effective_day}",
                        df.id
                    ));
                }
                if fe > bsrc_bytes.len() {
                    return Err(format!(
                        "refusing raw byte-range expansion: delta fact_id {} span ({fs}..{fe}) exceeds target .bsrc length",
                        df.id
                    ));
                }
                let span_str = std::str::from_utf8(&bsrc_bytes[fs..fe]).map_err(|_| {
                    "refusing raw byte-range expansion: delta fact span in target .bsrc is not valid UTF-8"
                        .to_string()
                })?;
                let txt = tokenizer.decode(&df.block.tokens);
                let norm_span = crate::normalize::normalize_text(span_str, df.recorded_at);
                if span_str.split_whitespace().collect::<Vec<_>>()
                    != txt.split_whitespace().collect::<Vec<_>>()
                    && norm_span.split_whitespace().collect::<Vec<_>>()
                        != txt.split_whitespace().collect::<Vec<_>>()
                {
                    return Err(
                        "refusing raw byte-range expansion: target .bsrc content does not match delta fact provenance"
                            .to_string(),
                    );
                }
                let tier = detect_engine_fact_trust_tier(engine, tokenizer, df.id, &txt, &l0_delta);
                active_intervals.push((fs, fe));
                covering.push(ResolvedMemberSpan {
                    fact_id: df.id,
                    dense_id: None,
                    byte_start: fs,
                    byte_len: fe - fs,
                    trust_tier: tier,
                });
            }
        }

        if covering.is_empty() {
            return Err(format!(
                "refusing raw byte-range expansion [{start}, {req_end}): no active .bpack fact covers the requested .bsrc range"
            ));
        }

        if let Some(efid) = explicit_fid {
            if !covering.iter().any(|c| c.fact_id == efid) {
                return Err(format!(
                    "explicit fact_id {efid} does not cover requested byte span [{start}, {req_end})"
                ));
            }
        }

        // Verify that every byte in `[start, req_end)` is covered by active covering fact spans
        // (allowing only inter-fact '\r'/'\n' line delimiters between adjacent active spans so
        // unindexed prefix/suffix/gap regions in `.bsrc` can never be leaked).
        active_intervals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let min_fs = active_intervals[0].0;
        let max_fe = active_intervals.iter().map(|&(_, e)| e).max().unwrap_or(0);
        if start < min_fs || req_end > max_fe {
            return Err(format!(
                "refusing raw byte-range expansion [{start}, {req_end}): range extends outside covered fact boundaries [{min_fs}, {max_fe})"
            ));
        }
        let mut cursor = start;
        for &(fs, fe) in &active_intervals {
            if fe <= cursor {
                continue;
            }
            if fs > cursor {
                let gap_end = fs.min(req_end);
                let gap = &bsrc_bytes[cursor..gap_end];
                if !gap.iter().all(|&b| matches!(b, b'\n' | b'\r')) {
                    return Err(format!(
                        "refusing raw byte-range expansion [{start}, {req_end}): uncovered unindexed .bsrc bytes in [{cursor}, {gap_end})"
                    ));
                }
            }
            if fe >= req_end {
                cursor = req_end;
                break;
            }
            cursor = cursor.max(fe);
        }
        if cursor < req_end {
            let tail_gap = &bsrc_bytes[cursor..req_end];
            if !tail_gap.iter().all(|&b| matches!(b, b'\n' | b'\r')) {
                return Err(format!(
                    "refusing raw byte-range expansion [{start}, {req_end}): uncovered trailing .bsrc bytes in [{cursor}, {req_end})"
                ));
            }
        }

        // Effective trust tier is the MINIMUM across all covering facts.
        let effective_tier = covering
            .iter()
            .map(|c| c.trust_tier)
            .min()
            .unwrap_or(TrustTier::L0Staging);
        let primary_fid = explicit_fid.unwrap_or_else(|| {
            covering
                .iter()
                .find(|c| c.trust_tier == effective_tier)
                .map_or(covering[0].fact_id, |c| c.fact_id)
        });
        let primary_dense = if covering.len() == 1 {
            covering[0].dense_id
        } else {
            None
        };

        return Ok(ResolvedExpansionPlan {
            primary_fact_id: primary_fid,
            primary_dense_id: primary_dense,
            summary_node_id: None,
            effective_trust_tier: effective_tier,
            member_spans: covering,
            requested_intervals: vec![(start, req_end)],
        });
    }

    let pack_ctx = pack_ctx_opt.ok_or_else(|| {
        "missing target span: provide ('byte_offset' + 'byte_len') or bind/specify a '.bpack' with 'fact_id' / 'fact_dense_id' / 'summary_node_id'".to_string()
    })?;
    let pack = &pack_ctx.pack;

    // Resolve selector: `fact_dense_id`, `fact_id`, or `summary_node_id` (including `dag:N`).
    let mut dag_group_selector: Option<usize> = None;
    let single_dense_id: Option<u32> = if let Some(dv) = args.get("fact_dense_id") {
        if matches!(dv, JsonVal::Null) {
            return Err("field 'fact_dense_id' cannot be null".to_string());
        }
        let d_usize =
            parse_strict_usize_arg(args, "fact_dense_id", None, 0, u32::MAX as usize)?;
        let d = d_usize as u32;
        if d >= pack.num_facts() {
            return Err(format!(
                "fact_dense_id {d} out of bounds (pack has {} facts)",
                pack.num_facts()
            ));
        }
        Some(d)
    } else if let Some(fv) = args.get("fact_id") {
        if matches!(fv, JsonVal::Null) {
            return Err("field 'fact_id' cannot be null".to_string());
        }
        match parse_expand_selector(fv, "fact_id")? {
            ParsedExpandSelector::DagGroup(g) => {
                dag_group_selector = Some(g);
                None
            }
            ParsedExpandSelector::DenseOnly(d) => {
                if d >= pack.num_facts() {
                    return Err(format!(
                        "fact_id dense selector {d} out of bounds (pack has {} facts)",
                        pack.num_facts()
                    ));
                }
                Some(d)
            }
            ParsedExpandSelector::FactOrDense { dense_hint, fact_id } => {
                if let Some(found) = pack.find_dense_id(fact_id) {
                    Some(found)
                } else if let Some(d) = dense_hint.filter(|&d| d < pack.num_facts()) {
                    Some(d)
                } else {
                    return Err(format!("fact_id {fact_id} not found in target .bpack"));
                }
            }
        }
    } else if let Some(sv) = args.get("summary_node_id").or_else(|| args.get("node_id")) {
        if matches!(sv, JsonVal::Null) {
            return Err("field 'summary_node_id' cannot be null".to_string());
        }
        let field_name = if args.get("summary_node_id").is_some() {
            "summary_node_id"
        } else {
            "node_id"
        };
        match parse_expand_selector(sv, field_name)? {
            ParsedExpandSelector::DagGroup(g) => {
                dag_group_selector = Some(g);
                None
            }
            ParsedExpandSelector::DenseOnly(d) => {
                if d >= pack.num_facts() {
                    return Err("summary_node_id out of bounds for target .bpack".to_string());
                }
                Some(d)
            }
            ParsedExpandSelector::FactOrDense { dense_hint, fact_id } => {
                if let Some(found) = pack.find_dense_id(fact_id) {
                    Some(found)
                } else if let Some(d) = dense_hint.filter(|&d| d < pack.num_facts()) {
                    Some(d)
                } else {
                    return Err(format!(
                        "summary_node_id {fact_id} not found in target .bpack"
                    ));
                }
            }
        }
    } else {
        return Err(
            "missing expansion selector: specify 'summary_node_id', 'fact_id', 'fact_dense_id', or ('byte_offset' + 'byte_len')"
                .to_string(),
        );
    };

    // BUG_0001: Reconstruct compacted DAG group table and resolve `dag:N` to ALL member facts.
    if let Some(group_idx) = dag_group_selector {
        let tau_soft =
            parse_strict_usize_arg(args, "tau_soft", Some(DEFAULT_DAG_TAU_SOFT), 1, 1_048_576)?;
        let tau_hard = parse_strict_usize_arg(
            args,
            "tau_hard",
            Some(DEFAULT_DAG_TAU_HARD.max(tau_soft)),
            1,
            1_048_576,
        )?
        .max(tau_soft);

        // Combine `.btomb` + any live engine tombstones when building the DAG table.
        let mut combined_tomb = pack_ctx.tombstone.clone();
        let mut any_tomb = pack_ctx.has_any_tombstone;
        for d in 0..pack.num_facts() {
            let fid = pack.fact_meta_v2(d).map_or(u64::from(d), |m| m.fact_id_hash);
            if is_fact_dead_in_engine(engine, fid) {
                combined_tomb.mark_dead(d);
                any_tomb = true;
            }
        }
        let dag_table = build_compacted_dag_table(
            pack,
            if any_tomb { Some(&combined_tomb) } else { None },
            Some(bsrc_bytes),
            tokenizer,
            tau_soft,
            tau_hard,
        );
        let group = dag_table.groups.get(group_idx).ok_or_else(|| {
            format!(
                "DAG summary group 'dag:{group_idx}' not found (compacted DAG has {} groups)",
                dag_table.groups.len()
            )
        })?;
        if group.leaf_indices.is_empty() {
            return Err(format!("DAG summary group 'dag:{group_idx}' has zero member facts"));
        }

        let mut members = Vec::with_capacity(group.leaf_indices.len());
        let mut req_intervals = Vec::with_capacity(group.leaf_indices.len());
        let mut total_bytes = 0usize;
        for (mi, &leaf_idx) in group.leaf_indices.iter().enumerate() {
            let dense_id = dag_table.leaves[leaf_idx].dense_id;
            let validated = validate_pack_fact_for_expansion(
                engine,
                pack_ctx,
                dense_id,
                as_of_day_opt,
                allow_revoked,
            )?;
            let end = validated
                .byte_start
                .checked_add(validated.byte_len)
                .ok_or_else(|| "span byte offset overflow".to_string())?;
            if end > bsrc_bytes.len() {
                return Err(format!(
                    "fact_id {} span ({}..{}) exceeds .bsrc payload length {}",
                    validated.fact_id,
                    validated.byte_start,
                    end,
                    bsrc_bytes.len()
                ));
            }
            total_bytes = total_bytes
                .saturating_add(validated.byte_len)
                .saturating_add(usize::from(mi > 0));
            if total_bytes > max_bytes_cap {
                return Err(format!(
                    "DAG group 'dag:{group_idx}' expanded byte length {total_bytes} exceeds isolated limit of {max_bytes_cap} bytes"
                ));
            }
            req_intervals.push((validated.byte_start, end));
            members.push(validated);
        }

        let eff_tier = members
            .iter()
            .map(|m| m.trust_tier)
            .min()
            .unwrap_or(TrustTier::L0Staging);
        let first_fid = members[0].fact_id;
        let first_dense = if members.len() == 1 {
            members[0].dense_id
        } else {
            None
        };

        return Ok(ResolvedExpansionPlan {
            primary_fact_id: first_fid,
            primary_dense_id: first_dense,
            summary_node_id: Some(format!("dag:{group_idx}")),
            effective_trust_tier: eff_tier,
            member_spans: members,
            requested_intervals: req_intervals,
        });
    }

    let dense_id = single_dense_id.ok_or_else(|| "missing target dense_id".to_string())?;
    let validated = validate_pack_fact_for_expansion(
        engine,
        pack_ctx,
        dense_id,
        as_of_day_opt,
        allow_revoked,
    )?;
    if validated.byte_len > max_bytes_cap {
        return Err(format!(
            "fact_id {} .bsrc span length {} exceeds isolated expansion limit of {max_bytes_cap} bytes",
            validated.fact_id, validated.byte_len
        ));
    }
    let end = validated
        .byte_start
        .checked_add(validated.byte_len)
        .ok_or_else(|| "span byte offset overflow".to_string())?;
    if end > bsrc_bytes.len() {
        return Err(format!(
            "span ({}..{}) exceeds .bsrc payload length {}",
            validated.byte_start,
            end,
            bsrc_bytes.len()
        ));
    }

    Ok(ResolvedExpansionPlan {
        primary_fact_id: validated.fact_id,
        primary_dense_id: validated.dense_id,
        summary_node_id: None,
        effective_trust_tier: validated.trust_tier,
        requested_intervals: vec![(validated.byte_start, end)],
        member_spans: vec![validated],
    })
}

fn handle_expand_in_root<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    allowed_root: &Path,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let max_bytes_cap = parse_strict_usize_arg(
        args,
        "max_bytes",
        Some(MAX_EXPAND_SPAN_BYTES),
        1,
        MAX_EXPAND_SPAN_BYTES,
    )?;

    let pack_path_opt = resolve_optional_pack_path(engine, allowed_root, args)?;
    let bsrc_path = if let Some(bv) = args.get("bsrc_path") {
        if matches!(bv, JsonVal::Null) {
            return Err("field 'bsrc_path' cannot be null".to_string());
        }
        let raw = bv
            .as_str()
            .ok_or_else(|| "field 'bsrc_path' must be a string".to_string())?;
        resolve_confined_infinite_path(allowed_root, raw, "bsrc_path", "bsrc")?
    } else if let Some(pp) = &pack_path_opt {
        let sibling = pp.with_extension("bsrc");
        resolve_confined_infinite_path(
            allowed_root,
            &sibling.to_string_lossy(),
            "bsrc_path",
            "bsrc",
        )?
    } else {
        return Err("missing 'bsrc_path' (and no bound .bpack to infer sibling .bsrc)".to_string());
    };

    let explicit_bproof_path = if let Some(pv) = args.get("bproof_path") {
        if matches!(pv, JsonVal::Null) {
            return Err("field 'bproof_path' cannot be null".to_string());
        }
        let raw = pv
            .as_str()
            .ok_or_else(|| "field 'bproof_path' must be a string".to_string())?;
        Some(resolve_confined_infinite_path(
            allowed_root,
            raw,
            "bproof_path",
            "bproof",
        )?)
    } else {
        None
    };

    let min_trust_tier = match args.get("min_trust_tier") {
        None | Some(JsonVal::Null) => {
            if parse_bool_arg(args, "reject_l0_staging", true)? {
                TrustTier::L1Corroborated
            } else {
                TrustTier::ColdArchive
            }
        }
        Some(v) => parse_trust_tier_val(v, "min_trust_tier")?,
    };

    let as_of_day_opt = parse_as_of_day_arg(args)?;

    let explicit_pack_specified = args
        .get("pack_path")
        .is_some_and(|v| !matches!(v, JsonVal::Null));
    let pack_ctx_opt = match &pack_path_opt {
        Some(pp) if pp.is_file() => Some(open_confined_pack_context(engine, allowed_root, pp)?),
        _ => None,
    };
    let raw_auth_pack_ctxs = gather_authorizing_pack_contexts_for_bsrc(
        engine,
        allowed_root,
        explicit_pack_specified,
        pack_path_opt.as_deref(),
        &bsrc_path,
    )?;

    let (bsrc_bytes, bsrc_compressed) = load_confined_bsrc_bytes(&bsrc_path)?;

    let plan = resolve_expansion_plan(
        engine,
        tokenizer,
        pack_ctx_opt.as_ref(),
        &raw_auth_pack_ctxs,
        &bsrc_bytes,
        args,
        max_bytes_cap,
        as_of_day_opt,
    )?;

    if plan.effective_trust_tier < min_trust_tier {
        return Err(format!(
            "Biba quarantine policy rejected expansion: target fact_id {} has effective trust tier {} below required floor {}",
            plan.primary_fact_id,
            plan.effective_trust_tier.as_str(),
            min_trust_tier.as_str()
        ));
    }

    let merkle_root = compute_bsrc_merkle_root(&bsrc_bytes);
    if let Some(exp_val) = args.get("expected_merkle_root_hex") {
        if !matches!(exp_val, JsonVal::Null) {
            let exp_str = exp_val
                .as_str()
                .ok_or_else(|| "field 'expected_merkle_root_hex' must be a string".to_string())?;
            let exp_root = hex_decode_32(exp_str)
                .map_err(|e| format!("invalid 'expected_merkle_root_hex': {e}"))?;
            if merkle_root != exp_root {
                return Err(format!(
                    "Merkle root mismatch: .bsrc computed {} != expected {}",
                    hex_encode_32(&merkle_root),
                    hex_encode_32(&exp_root)
                ));
            }
        }
    }

    let excerpt_text = if plan.requested_intervals.len() == 1 {
        let (s, e) = plan.requested_intervals[0];
        std::str::from_utf8(&bsrc_bytes[s..e])
            .map_err(|_| "target .bsrc span is not valid UTF-8 boundary-aligned text".to_string())?
            .to_string()
    } else {
        let mut pieces = Vec::with_capacity(plan.requested_intervals.len());
        for &(s, e) in &plan.requested_intervals {
            let piece = std::str::from_utf8(&bsrc_bytes[s..e]).map_err(|_| {
                "target .bsrc member span is not valid UTF-8 boundary-aligned text".to_string()
            })?;
            pieces.push(piece);
        }
        pieces.join("\n")
    };

    let span_sha256 = hash256(excerpt_text.as_bytes());
    if let Some(exp_sha_val) = args.get("expected_span_sha256_hex") {
        if !matches!(exp_sha_val, JsonVal::Null) {
            let exp_str = exp_sha_val
                .as_str()
                .ok_or_else(|| "field 'expected_span_sha256_hex' must be a string".to_string())?;
            let exp_sha = hex_decode_32(exp_str)
                .map_err(|e| format!("invalid 'expected_span_sha256_hex': {e}"))?;
            if span_sha256 != exp_sha {
                return Err(format!(
                    "span SHA-256 mismatch: computed {} != expected {}",
                    hex_encode_32(&span_sha256),
                    hex_encode_32(&exp_sha)
                ));
            }
        }
    }

    let include_bproof = parse_bool_arg(args, "include_bproof", false)?;
    let cert_hex_arg = match (args.get("certificate_hex"), args.get("bproof_hex")) {
        (Some(JsonVal::Null), _) => {
            return Err("field 'certificate_hex' cannot be null".to_string());
        }
        (_, Some(JsonVal::Null)) => {
            return Err("field 'bproof_hex' cannot be null".to_string());
        }
        (Some(v), _) => Some(("certificate_hex", v)),
        (None, Some(v)) => Some(("bproof_hex", v)),
        (None, None) => None,
    };
    let is_external_proof = explicit_bproof_path.is_some() || cert_hex_arg.is_some();

    let bproof_json = if is_external_proof || include_bproof {
        let required_min_tier_u8 = trust_tier_to_bproof_u8(min_trust_tier);
        let check_ctxs: Vec<&ConfinedPackContext> = if !raw_auth_pack_ctxs.is_empty() {
            raw_auth_pack_ctxs.iter().collect()
        } else {
            pack_ctx_opt.iter().collect()
        };

        let mut revoked_ids: Vec<FactId> = Vec::new();
        let mut live_tier_map: BTreeMap<FactId, u8> = BTreeMap::new();

        for m in &plan.member_spans {
            if m.fact_id != 0 {
                let mut t_u8 = trust_tier_to_bproof_u8(m.trust_tier);
                for pctx in &check_ctxs {
                    if let Some(d) = pctx.pack.find_dense_id(m.fact_id) {
                        t_u8 = t_u8.min(trust_tier_to_bproof_u8(resolve_pack_fact_trust_tier(
                            engine, pctx, d, m.fact_id,
                        )));
                    }
                }
                live_tier_map
                    .entry(m.fact_id)
                    .and_modify(|prev| *prev = (*prev).min(t_u8))
                    .or_insert(t_u8);
                if is_fact_dead_in_engine(engine, m.fact_id) && !revoked_ids.contains(&m.fact_id) {
                    revoked_ids.push(m.fact_id);
                }
            }
        }

        let cert = if let Some((field_name, cert_hex_val)) = cert_hex_arg {
            let s = cert_hex_val
                .as_str()
                .ok_or_else(|| format!("field '{field_name}' must be a string"))?;
            if s.trim().len() > MAX_BPROOF_WIRE_BYTES * 2 {
                return Err(format!(
                    "field '{field_name}' exceeds maximum wire limit ({MAX_BPROOF_WIRE_BYTES} bytes)"
                ));
            }
            let raw = hex_decode(s).map_err(|e| format!("invalid '{field_name}': {e}"))?;
            if raw.len() > MAX_BPROOF_WIRE_BYTES {
                return Err(format!(
                    "field '{field_name}' exceeds maximum wire limit ({MAX_BPROOF_WIRE_BYTES} bytes)"
                ));
            }
            BproofCertificate::from_bytes(&raw)
                .map_err(|e| format!("invalid BproofCertificate: {e}"))?
        } else if let Some(bp) = &explicit_bproof_path {
            let bmeta = std::fs::metadata(bp)
                .map_err(|e| format!("failed to stat confined .bproof: {e}"))?;
            if bmeta.len() > MAX_BPROOF_WIRE_BYTES as u64 {
                return Err(format!(
                    "confined .bproof exceeds maximum wire limit ({MAX_BPROOF_WIRE_BYTES} bytes)"
                ));
            }
            let raw = std::fs::read(bp)
                .map_err(|e| format!("failed to read confined .bproof: {e}"))?;
            if raw.len() > MAX_BPROOF_WIRE_BYTES {
                return Err(format!(
                    "confined .bproof exceeds maximum wire limit ({MAX_BPROOF_WIRE_BYTES} bytes)"
                ));
            }
            BproofCertificate::from_bytes(&raw)
                .map_err(|e| format!("invalid .bproof certificate: {e}"))?
        } else {
            let tree = BsrcMerkleTree::build(&bsrc_bytes);
            let day64 = as_of_day_opt.unwrap_or_else(current_utc_day_safe);
            let as_of_day = i32::try_from(day64)
                .map_err(|_| format!("'as_of_day' {day64} exceeds i32 bounds"))?;

            fn push_chunked_bproof_span(
                out: &mut Vec<BproofSpanInput>,
                fact_id: FactId,
                start: usize,
                end: usize,
                trust_tier: u8,
            ) {
                let max_chunk = usize::from(u16::MAX);
                let mut cur = start;
                while cur < end {
                    let clen = (end - cur).min(max_chunk);
                    let dup = out.iter().any(|x| {
                        x.fact_id == fact_id
                            && x.byte_start == cur
                            && x.byte_len == clen
                            && x.trust_tier == trust_tier
                    });
                    if !dup {
                        out.push(BproofSpanInput {
                            fact_id,
                            byte_start: cur,
                            byte_len: clen,
                            trust_tier,
                        });
                    }
                    cur += clen;
                }
            }

            let mut span_inputs = Vec::new();
            if plan.requested_intervals.len() == 1 && plan.member_spans.len() == 1 {
                let (s, e) = plan.requested_intervals[0];
                let tier_u8 = live_tier_map
                    .get(&plan.primary_fact_id)
                    .copied()
                    .unwrap_or_else(|| trust_tier_to_bproof_u8(plan.effective_trust_tier));
                push_chunked_bproof_span(&mut span_inputs, plan.primary_fact_id, s, e, tier_u8);
            } else if plan.requested_intervals.len() == 1 {
                // Multi-fact raw byte range (`#4971359244` & `#4971705351`):
                // Build ordered `(start, end, fact_id, tier_u8)` segments over `[s, e)`, absorb
                // inter-fact `\r`/`\n` gaps into adjacent same-tier neighbors, and coalesce
                // contiguous same-tier segments (preserving `plan.primary_fact_id` attribution) so
                // dense single-tier ranges (e.g. 1,024 facts in 64 KiB) collapse to 1 descriptor
                // while mixed-tier (`L2` + `L1`) ranges preserve exact per-tier descriptors!
                let (s, e) = plan.requested_intervals[0];
                let mut raw_cov: Vec<(usize, usize, FactId, u8)> = Vec::new();
                for m in &plan.member_spans {
                    let ms = m.byte_start;
                    let me = ms.saturating_add(m.byte_len);
                    let cs = ms.max(s);
                    let ce = me.min(e);
                    if ce > cs {
                        let tier_u8 = live_tier_map
                            .get(&m.fact_id)
                            .copied()
                            .unwrap_or_else(|| trust_tier_to_bproof_u8(m.trust_tier));
                        raw_cov.push((cs, ce, m.fact_id, tier_u8));
                    }
                }
                raw_cov.sort_unstable_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });

                let gap_tier_u8 = trust_tier_to_bproof_u8(plan.effective_trust_tier);
                let mut segments: Vec<(usize, usize, FactId, u8)> = Vec::new();
                let mut cursor = s;
                for (cs, ce, fid, tier_u8) in raw_cov {
                    if cs > cursor {
                        segments.push((cursor, cs.min(e), 0, gap_tier_u8));
                    }
                    segments.push((cs, ce, fid, tier_u8));
                    cursor = cursor.max(ce);
                }
                if cursor < e {
                    segments.push((cursor, e, 0, gap_tier_u8));
                }

                // Absorb `fact_id == 0` `\r`/`\n` delimiter gaps into an adjacent neighbor of the
                // matching `trust_tier` (or into a same-tier pair flanking the gap).
                for idx in 0..segments.len() {
                    if segments[idx].2 == 0 {
                        let left_tier = idx
                            .checked_sub(1)
                            .and_then(|li| (segments[li].1 == segments[idx].0).then_some(segments[li].3));
                        let right_tier = (idx + 1 < segments.len()
                            && segments[idx].1 == segments[idx + 1].0)
                            .then_some(segments[idx + 1].3);
                        if let (Some(lt), Some(rt)) = (left_tier, right_tier) {
                            if lt == rt && lt >= required_min_tier_u8 {
                                segments[idx].3 = lt;
                            }
                        }
                    }
                }

                let mut coalesced_segs: Vec<(usize, usize, FactId, u8)> =
                    Vec::with_capacity(segments.len());
                for (seg_s, seg_e, seg_fid, seg_tier) in segments {
                    if let Some(last) = coalesced_segs.last_mut() {
                        if seg_s <= last.1 && last.3 == seg_tier {
                            last.1 = last.1.max(seg_e);
                            if seg_fid == plan.primary_fact_id {
                                last.2 = plan.primary_fact_id;
                            } else if last.2 == 0 && seg_fid != 0 {
                                last.2 = seg_fid;
                            }
                            continue;
                        }
                    }
                    coalesced_segs.push((seg_s, seg_e, seg_fid, seg_tier));
                }

                for (seg_s, seg_e, seg_fid, seg_tier) in coalesced_segs {
                    push_chunked_bproof_span(&mut span_inputs, seg_fid, seg_s, seg_e, seg_tier);
                }
                span_inputs.sort_by(|a, b| {
                    a.byte_start
                        .cmp(&b.byte_start)
                        .then_with(|| a.byte_len.cmp(&b.byte_len))
                        .then_with(|| a.fact_id.cmp(&b.fact_id))
                });
            } else {
                for m in &plan.member_spans {
                    let tier_u8 = live_tier_map
                        .get(&m.fact_id)
                        .copied()
                        .unwrap_or_else(|| trust_tier_to_bproof_u8(m.trust_tier));
                    push_chunked_bproof_span(
                        &mut span_inputs,
                        m.fact_id,
                        m.byte_start,
                        m.byte_start.saturating_add(m.byte_len),
                        tier_u8,
                    );
                }
            }

            // BUG_0004: Pass `trust_tier_to_bproof_u8(min_trust_tier)` rather than clamping to L1!
            BproofCertificate::issue(
                &tree,
                BproofIssueParams {
                    manifest_gen: engine.manifest_generation(),
                    as_of_day,
                    modality: 0,
                    conformal_alpha_q8: 13,
                    min_trust_tier: required_min_tier_u8,
                    unsat_checked: true,
                },
                &span_inputs,
            )
            .map_err(|e| format!("failed to issue .bproof certificate: {e}"))?
        };

        for sp in &cert.spans {
            let sp_s = sp.byte_start as usize;
            let sp_e = sp_s.saturating_add(sp.byte_len as usize);
            if sp.fact_id != 0 {
                let mut found_in_pack = false;
                for pctx in &check_ctxs {
                    if let Some(d) = pctx.pack.find_dense_id(sp.fact_id) {
                        found_in_pack = true;
                        let dead = pctx.pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
                            || (pctx.has_any_tombstone && pctx.tombstone.is_dead(d))
                            || is_fact_dead_in_engine(engine, sp.fact_id);
                        if dead && !revoked_ids.contains(&sp.fact_id) {
                            revoked_ids.push(sp.fact_id);
                        }
                        let t_u8 = trust_tier_to_bproof_u8(resolve_pack_fact_trust_tier(
                            engine,
                            pctx,
                            d,
                            sp.fact_id,
                        ));
                        live_tier_map
                            .entry(sp.fact_id)
                            .and_modify(|prev| *prev = (*prev).min(t_u8))
                            .or_insert(t_u8);
                    }
                }
                if !found_in_pack
                    && is_fact_dead_in_engine(engine, sp.fact_id)
                    && !revoked_ids.contains(&sp.fact_id)
                {
                    revoked_ids.push(sp.fact_id);
                }
                if is_external_proof {
                    for pctx in &check_ctxs {
                        for d in 0..pctx.pack.num_facts() {
                            let Some((fs, fe)) = pctx.pack.fact_span(d) else {
                                continue;
                            };
                            if fe <= fs || !(fs < sp_e && fe > sp_s) {
                                continue;
                            }
                            let fid = pctx
                                .pack
                                .fact_meta_v2(d)
                                .map_or(u64::from(d), |m| m.fact_id_hash);
                            let dead = pctx.pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
                                || (pctx.has_any_tombstone && pctx.tombstone.is_dead(d))
                                || is_fact_dead_in_engine(engine, fid);
                            if dead {
                                return Err(format!(
                                    "refusing .bsrc expansion: offline .bproof verification failed (revoked_fact {fid})"
                                ));
                            }
                        }
                    }
                }
            } else if is_external_proof {
                // If an external certificate supplies `fact_id == 0`, verify that no overlapping
                // fact across any governing pack is revoked or has lower live trust tier than
                // `sp.trust_tier`, preventing `fact_id == 0` revocation/trust-tier spoofing!
                for pctx in &check_ctxs {
                    for d in 0..pctx.pack.num_facts() {
                        let Some((fs, fe)) = pctx.pack.fact_span(d) else {
                            continue;
                        };
                        if fe <= fs || !(fs < sp_e && fe > sp_s) {
                            continue;
                        }
                        let fid = pctx
                            .pack
                            .fact_meta_v2(d)
                            .map_or(u64::from(d), |m| m.fact_id_hash);
                        let dead = pctx.pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
                            || (pctx.has_any_tombstone && pctx.tombstone.is_dead(d))
                            || is_fact_dead_in_engine(engine, fid);
                        if dead {
                            return Err(format!(
                                "refusing .bsrc expansion: offline .bproof verification failed (revoked_fact {fid})"
                            ));
                        }
                        let live_u8 = trust_tier_to_bproof_u8(resolve_pack_fact_trust_tier(
                            engine, pctx, d, fid,
                        ));
                        if live_u8 < sp.trust_tier || live_u8 < required_min_tier_u8 {
                            return Err(
                                "refusing .bsrc expansion: offline .bproof verification failed (trust_tier_mismatch)"
                                    .to_string(),
                            );
                        }
                    }
                }
            }
        }

        let live_trust_tiers: Vec<(FactId, u8)> = live_tier_map.into_iter().collect();

        let verify_ctx = BproofVerifyContext {
            expected_merkle_root: Some(merkle_root),
            expected_commitment_digest: None,
            expected_manifest_gen: None,
            required_as_of_day: None,
            required_min_trust_tier: required_min_tier_u8,
            require_unsat_checked: false,
            max_conformal_alpha_q8: None,
            engine: None,
            revoked_fact_ids: &revoked_ids,
            live_trust_tiers: &live_trust_tiers,
            expected_fact_spans: &[],
            enforce_bitemporal_window: false,
            full_source_audit: true,
        };
        let report = verify_bproof_offline(&cert, &bsrc_bytes, &verify_ctx);
        if !report.valid {
            let code = report
                .reject_reason
                .as_ref()
                .map_or("verification_failed", |r| r.code());
            return Err(format!(
                "refusing .bsrc expansion: offline .bproof verification failed ({code})"
            ));
        }

        // SEC_0003: Always verify that the certificate's certified spans actually cover EVERY
        // requested `[start, end)` byte interval (whether single-fact, `dag:N`, or raw byte-range
        // without `fact_id`, across 1-span and multi-span certificates alike!).
        let expected_fid_check = if has_explicit_fact_id_selector(args) {
            Some(plan.primary_fact_id)
        } else {
            None
        };
        verify_bproof_covers_intervals(
            &cert,
            &plan.requested_intervals,
            expected_fid_check,
            required_min_tier_u8,
        )
        .map_err(|e| format!("refusing .bsrc expansion: offline .bproof verification failed ({e})"))?;

        let cert_raw = cert.to_bytes();
        if cert_raw.len() > MAX_BPROOF_WIRE_BYTES {
            return Err(format!(
                "issued .bproof certificate size ({} bytes) exceeds maximum wire limit ({MAX_BPROOF_WIRE_BYTES} bytes); request a narrower byte range",
                cert_raw.len()
            ));
        }
        obj(vec![
            ("valid", JsonVal::Bool(true)),
            ("verified_spans", JsonVal::UInt(report.verified_spans as u64)),
            ("within_100us_sla", JsonVal::Bool(report.elapsed_us() < 100.0)),
            (
                "merkle_root_hex",
                JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
            ),
            (
                "digest_hex",
                JsonVal::Str(hex_encode_32(&cert.commitment_digest())),
            ),
            ("certificate_hex", JsonVal::Str(hex_encode(&cert_raw))),
        ])
    } else {
        JsonVal::Null
    };

    let token_count = tokenizer.encode_text(&excerpt_text).len();
    let member_fact_ids: Vec<JsonVal> = plan
        .member_spans
        .iter()
        .map(|m| JsonVal::Str(m.fact_id.to_string()))
        .collect();

    let is_contiguous = plan.requested_intervals.len() == 1;
    let excerpt_byte_len = excerpt_text.len();
    let spans_json: Vec<JsonVal> = plan
        .requested_intervals
        .iter()
        .enumerate()
        .map(|(idx, &(s, e))| {
            let slen = e.saturating_sub(s);
            let s_sha = hash256(&bsrc_bytes[s..e]);
            let (fid_val, dense_val) = if plan.requested_intervals.len() == plan.member_spans.len() {
                let m = &plan.member_spans[idx];
                (
                    JsonVal::Str(m.fact_id.to_string()),
                    match m.dense_id {
                        Some(d) => JsonVal::UInt(u64::from(d)),
                        None => JsonVal::Null,
                    },
                )
            } else {
                (
                    JsonVal::Str(plan.primary_fact_id.to_string()),
                    match plan.primary_dense_id {
                        Some(d) => JsonVal::UInt(u64::from(d)),
                        None => JsonVal::Null,
                    },
                )
            };
            obj(vec![
                ("fact_id", fid_val),
                ("fact_dense_id", dense_val),
                ("bsrc_offset", JsonVal::UInt(s as u64)),
                ("byte_offset", JsonVal::UInt(s as u64)),
                ("byte_len", JsonVal::UInt(slen as u64)),
                ("byte_end", JsonVal::UInt(e as u64)),
                ("sha256_hex", JsonVal::Str(hex_encode_32(&s_sha))),
            ])
        })
        .collect();

    let (bsrc_off_val, byte_off_val, byte_len_val, byte_end_val) = if is_contiguous {
        let (s, e) = plan.requested_intervals[0];
        let l = e.saturating_sub(s);
        (
            JsonVal::UInt(s as u64),
            JsonVal::UInt(s as u64),
            JsonVal::UInt(l as u64),
            JsonVal::UInt(e as u64),
        )
    } else {
        (JsonVal::Null, JsonVal::Null, JsonVal::Null, JsonVal::Null)
    };

    let mut fields = vec![
        ("isolated_subtask", JsonVal::Bool(true)),
        ("fact_id", JsonVal::Str(plan.primary_fact_id.to_string())),
        ("fact_ids", JsonVal::Arr(member_fact_ids)),
        ("member_count", JsonVal::UInt(plan.member_spans.len() as u64)),
        (
            "fact_dense_id",
            match plan.primary_dense_id {
                Some(d) => JsonVal::UInt(u64::from(d)),
                None => JsonVal::Null,
            },
        ),
    ];
    if let Some(sn) = plan.summary_node_id {
        fields.push(("summary_node_id", JsonVal::Str(sn)));
    }
    fields.extend([
        (
            "bsrc_file",
            JsonVal::Str(
                bsrc_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("source.bsrc")
                    .to_string(),
            ),
        ),
        ("bsrc_compressed", JsonVal::Bool(bsrc_compressed)),
        ("contiguous_span", JsonVal::Bool(is_contiguous)),
        ("bsrc_offset", bsrc_off_val),
        ("byte_offset", byte_off_val),
        ("byte_len", byte_len_val),
        ("byte_end", byte_end_val),
        ("excerpt_byte_len", JsonVal::UInt(excerpt_byte_len as u64)),
        ("spans", JsonVal::Arr(spans_json)),
        ("token_count", JsonVal::UInt(token_count as u64)),
        (
            "trust_tier",
            JsonVal::Str(plan.effective_trust_tier.as_str().to_string()),
        ),
        ("span_sha256_hex", JsonVal::Str(hex_encode_32(&span_sha256))),
        (
            "bsrc_merkle_root_hex",
            JsonVal::Str(hex_encode_32(&merkle_root)),
        ),
        ("text", JsonVal::Str(excerpt_text)),
        ("bproof", bproof_json),
    ]);

    Ok(obj(fields))
}

fn has_explicit_fact_id_selector(args: &JsonVal) -> bool {
    let has_byte_range = args
        .get("byte_offset")
        .or_else(|| args.get("byte_start"))
        .is_some_and(|v| !matches!(v, JsonVal::Null));
    if has_byte_range {
        return args
            .get("fact_id")
            .is_some_and(|v| !matches!(v, JsonVal::Null));
    }
    if args
        .get("fact_id")
        .or_else(|| args.get("fact_dense_id"))
        .is_some_and(|v| !matches!(v, JsonVal::Null))
    {
        return true;
    }
    if let Some(sv) = args.get("summary_node_id").or_else(|| args.get("node_id")) {
        if let Some(s) = sv.as_str() {
            return !s.trim().starts_with("dag:");
        }
        return !matches!(sv, JsonVal::Null);
    }
    false
}

// ---------------------------------------------------------------------------
// 2. babelea_epoch_compact — 3-tier session epoch compaction + Biba L0 guard
// ---------------------------------------------------------------------------

struct RawEpochItem {
    fact_id: FactId,
    dense_id: u32,
    text: String,
    trust_tier: TrustTier,
    subject: String,
    attribute_key: String,
    value: String,
    valid_from_day: Option<i64>,
    valid_to_day: Option<i64>,
    is_superseded_or_dead: bool,
    promote_requested: bool,
    has_query_match: bool,
    is_live_delta: bool,
    explicit_supersedes_fact_id: Option<FactId>,
    explicit_version_serial: Option<u64>,
    relevance: f64,
}

fn is_numeric_or_date_token(tok: &str) -> bool {
    let trimmed = tok.trim_matches(|c: char| !c.is_alphanumeric());
    !trimmed.is_empty() && trimmed.chars().all(|c| c.is_ascii_digit())
}

fn canonical_epoch_slot_and_value(
    statement: &str,
    fallback_idx: usize,
) -> (String, String, String) {
    let trimmed = statement.trim().trim_end_matches(['.', '!', '?']);
    // 1. Key-value / copula assignment forms (`"port is 8080"`, `"max_conn = 100"`, `"port: 8443"`):
    //    preserve a stable normalized `(subject, attribute_key)` across value updates even when
    //    `subject` starts lowercase!
    for sep in [" is ", " = ", ": ", " -> ", " has ", " uses "] {
        if let Some((lhs, rhs)) = trimmed.split_once(sep) {
            let subj_norm: String = lhs
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            let val = rhs.trim();
            if !subj_norm.is_empty() && !val.is_empty() && !is_numeric_or_date_token(&subj_norm) {
                return (
                    subj_norm.chars().take(40).collect(),
                    "state".to_string(),
                    val.chars().take(48).collect(),
                );
            }
        }
    }

    // 2. Entity + predicate signature via `BibaConflictTracker::slot_key_for_statement` (matches
    //    `OverlayEngine::kv_delta_session_turn_with_ledger_options`), guarding against numeric-only
    //    first entities so `"timeout runs at 50 ms"` vs `"timeout runs at 90 ms"` share one slot.
    if let Some((subj, pred)) = BibaConflictTracker::slot_key_for_statement(trimmed) {
        if !subj.is_empty() && !pred.is_empty() && !is_numeric_or_date_token(&subj) {
            let val: String = trimmed.chars().take(48).collect();
            return (
                subj.chars().take(40).collect(),
                pred.chars().take(48).collect(),
                val,
            );
        }
    }

    // 3. Fallback: first non-numeric token as subject + remaining non-numeric frame words as attribute.
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() >= 2 {
        let subj = words[0].to_lowercase();
        let frame_words: Vec<String> = words[1..]
            .iter()
            .filter(|w| !is_numeric_or_date_token(w))
            .map(|w| {
                w.trim_matches(|c: char| c.is_ascii_punctuation())
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();
        let attr = if frame_words.is_empty() {
            "fact".to_string()
        } else {
            frame_words.join(" ").chars().take(48).collect()
        };
        (
            subj.chars().take(32).collect(),
            attr,
            words[words.len() - 1].chars().take(32).collect(),
        )
    } else {
        (
            format!("item_{fallback_idx}"),
            "fact".to_string(),
            trimmed.chars().take(32).collect(),
        )
    }
}

fn collect_engine_l0_delta_ids<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
) -> HashSet<FactId> {
    let mut out = HashSet::new();
    for sh in engine.shards() {
        if sh.trust_tier <= TrustTier::L0Staging {
            for d in 0..sh.bpack.num_facts() {
                if let Some(m) = sh.bpack.fact_meta_v2(d) {
                    out.insert(m.fact_id_hash);
                }
            }
        }
    }
    let search_cap = engine.delta_store().len().saturating_add(32).max(64);
    let low_mask = TrustTier::ColdArchive.bit_mask() | TRUST_MASK_L0_STAGING;
    for fact in engine.delta_store().all_facts() {
        if fact.superseded_by.is_none() {
            let txt = tokenizer.decode(&fact.block.tokens);
            if txt.trim().is_empty() {
                out.insert(fact.id);
                continue;
            }
            let (low_hits, _) =
                engine.search_with_trust_mask(tokenizer, &txt, &[], None, low_mask, search_cap);
            if low_hits.iter().any(|h| h.fact_id == fact.id) {
                out.insert(fact.id);
            }
        }
    }
    out
}

fn detect_engine_fact_trust_tier<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    fact_id: FactId,
    fact_text: &str,
    l0_ids_cache: &HashSet<FactId>,
) -> TrustTier {
    if l0_ids_cache.contains(&fact_id) {
        return TrustTier::L0Staging;
    }
    if let Some((shard_idx, _)) = engine.find_shard_location(fact_id) {
        if let Some(sh) = engine.shards().get(shard_idx) {
            return sh.trust_tier;
        }
    }
    if !fact_text.trim().is_empty() {
        let search_cap = engine.delta_store().len().saturating_add(32).max(64);
        for tier in [
            TrustTier::ColdArchive,
            TrustTier::L0Staging,
            TrustTier::L1Corroborated,
            TrustTier::L2Verified,
            TrustTier::L3Axiom,
        ] {
            let (hits, _) = engine.search_with_trust_mask(
                tokenizer,
                fact_text,
                &[],
                None,
                tier.bit_mask(),
                search_cap,
            );
            if hits.iter().any(|h| h.fact_id == fact_id) {
                return tier;
            }
        }
    }
    // Fail closed to `L0Staging` rather than blindly assuming `L2Verified` if unverified!
    TrustTier::L0Staging
}

#[allow(clippy::too_many_arguments)]
fn is_fact_confirmed_invalidated<T: Tokenizer>(
    old_id: FactId,
    candidate_explicit_supersedes: Option<FactId>,
    used_explicit_candidates: bool,
    explicit_pack_ctx_opt: Option<&ConfinedPackContext>,
    same_origin_store: bool,
    raw_items: &[RawEpochItem],
    engine: &OverlayEngine,
    tokenizer: &T,
    l0_ids_cache: &HashSet<FactId>,
    as_of_day: i64,
) -> bool {
    if candidate_explicit_supersedes == Some(old_id) {
        return true;
    }
    if used_explicit_candidates {
        return raw_items
            .iter()
            .find(|it| it.fact_id == old_id)
            .is_some_and(|it| {
                it.is_superseded_or_dead
                    || it.trust_tier <= TrustTier::L0Staging
                    || !is_bitemporal_window_active(it.valid_from_day, it.valid_to_day, as_of_day)
            });
    }
    if let Some(pack_ctx) = explicit_pack_ctx_opt {
        if let Some(d) = pack_ctx.pack.find_dense_id(old_id) {
            // `old_id` IS physically present in `pack_ctx.pack` (even if it fell outside a 512-item
            // query slice in `#4970959403`): check its authoritative validity directly!
            let meta2 = pack_ctx.pack.fact_meta_v2(d);
            let meta1 = pack_ctx.pack.fact_meta(d);
            let dead = meta2.is_some_and(|m| m.is_superseded())
                || (pack_ctx.has_any_tombstone && pack_ctx.tombstone.is_dead(d))
                || is_fact_dead_in_engine(engine, old_id);
            if dead {
                return true;
            }
            let tier = resolve_pack_fact_trust_tier(engine, pack_ctx, d, old_id);
            if tier <= TrustTier::L0Staging {
                return true;
            }
            let vf = meta1.and_then(|m| m.valid_from_day());
            let vt = meta1.and_then(|m| m.valid_to_day());
            return !is_bitemporal_window_active(vf, vt, as_of_day);
        }
        // `old_id` is completely absent from the ENTIRE `pack_ctx.pack`:
        if is_fact_dead_in_engine(engine, old_id) {
            return true;
        }
        if pack_ctx.is_bound_engine_shard && engine_contains_fact_anywhere(engine, old_id) {
            // `old_id` lives in `engine`'s live delta or another bound shard: check `engine`!
            if let Some(df) = engine.delta_store().get(old_id) {
                if df.superseded_by.is_some()
                    || !is_bitemporal_window_active(df.valid_from, df.valid_to, as_of_day)
                {
                    return true;
                }
                let txt = tokenizer.decode(&df.block.tokens);
                let tier =
                    detect_engine_fact_trust_tier(engine, tokenizer, old_id, &txt, l0_ids_cache);
                return tier <= TrustTier::L0Staging;
            }
            if let Some((s_idx, d)) = engine.find_shard_location(old_id) {
                if let Some(sh) = engine.shards().get(s_idx) {
                    if sh.trust_tier <= TrustTier::L0Staging {
                        return true;
                    }
                    let meta1 = sh.bpack.fact_meta(d);
                    let vf = meta1.and_then(|m| m.valid_from_day());
                    let vt = meta1.and_then(|m| m.valid_to_day());
                    return !is_bitemporal_window_active(vf, vt, as_of_day);
                }
            }
            return false;
        }
        // `old_id` is absent from BOTH `pack_ctx.pack` and `engine`: if this turn targets the
        // same origin store/pack (`#4971359060`), `old_id` was physically purged by compaction!
        return same_origin_store;
    }

    // Resident `OverlayEngine` mode: verify directly against all delta + mmap shards (never a 512 slice!).
    if !engine_contains_fact_anywhere(engine, old_id) {
        return same_origin_store;
    }
    if !engine.is_fact_alive(old_id) {
        return true;
    }
    if let Some(df) = engine.delta_store().get(old_id) {
        if df.superseded_by.is_some()
            || !is_bitemporal_window_active(df.valid_from, df.valid_to, as_of_day)
        {
            return true;
        }
        let txt = tokenizer.decode(&df.block.tokens);
        let tier = detect_engine_fact_trust_tier(engine, tokenizer, old_id, &txt, l0_ids_cache);
        return tier <= TrustTier::L0Staging;
    }
    if let Some((s_idx, d)) = engine.find_shard_location(old_id) {
        if let Some(sh) = engine.shards().get(s_idx) {
            if sh.trust_tier <= TrustTier::L0Staging {
                return true;
            }
            let meta1 = sh.bpack.fact_meta(d);
            let vf = meta1.and_then(|m| m.valid_from_day());
            let vt = meta1.and_then(|m| m.valid_to_day());
            return !is_bitemporal_window_active(vf, vt, as_of_day);
        }
    }
    false
}

fn handle_epoch_compact<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    allowed_root: Option<&Path>,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    if parse_bool_arg(args, "allow_l0_promotion", false)? {
        return Err(
            "Biba policy violation: 'allow_l0_promotion=true' is forbidden; L0Staging facts may never promote into pinned prefix".to_string(),
        );
    }
    if let Some(min_pin_val) = args.get("min_pin_trust_tier") {
        if !matches!(min_pin_val, JsonVal::Null) {
            let tier = parse_trust_tier_val(min_pin_val, "min_pin_trust_tier")?;
            if tier <= TrustTier::L0Staging {
                return Err(format!(
                    "Biba policy violation: 'min_pin_trust_tier' ({}) must be >= L1Corroborated",
                    tier.as_str()
                ));
            }
        }
    }

    let ledger_path_opt = if let Some(lv) = args.get("ledger_path") {
        if !matches!(lv, JsonVal::Null) {
            let root = allowed_root.ok_or_else(|| {
                "server is not bound to a workspace root; refusing 'ledger_path' filesystem access"
                    .to_string()
            })?;
            let raw = lv
                .as_str()
                .ok_or_else(|| "field 'ledger_path' must be a string".to_string())?;
            Some(resolve_confined_infinite_path(
                root,
                raw,
                "ledger_path",
                "bkvl",
            )?)
        } else {
            None
        }
    } else {
        None
    };

    let (explicit_pack_path_norm, explicit_pack_ctx_opt) = if let Some(pv) = args.get("pack_path")
    {
        if !matches!(pv, JsonVal::Null) {
            let root = allowed_root.ok_or_else(|| {
                "server is not bound to a workspace root; refusing 'pack_path' filesystem access"
                    .to_string()
            })?;
            let raw = pv
                .as_str()
                .ok_or_else(|| "field 'pack_path' must be a string".to_string())?;
            let p = resolve_confined_infinite_path(root, raw, "pack_path", "bpack")?;
            let p_norm = normalize_for_compare(&p).unwrap_or_else(|| p.clone());
            let ctx = open_confined_pack_context(engine, root, &p)?;
            (Some(p_norm), Some(ctx))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let session_id = args
        .get("session_id")
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("default")
        .to_string();
    let action = args
        .get("action")
        .or_else(|| args.get("mode"))
        .and_then(JsonVal::as_str)
        .unwrap_or("compact")
        .to_ascii_lowercase();
    if !matches!(action.as_str(), "compact" | "status" | "rollover") {
        return Err(format!(
            "invalid 'action' '{action}': expected 'compact', 'status', or 'rollover'"
        ));
    }

    // BUG_0006: Never silently raise small caller budgets (`0..15`) up to `16` or `8`!
    let turn1_budget =
        parse_strict_usize_arg(args, "turn1_prefix_budget", Some(250), 0, 32_768)?;
    let epoch_warm_budget =
        parse_strict_usize_arg(args, "epoch_warm_budget", Some(128), 0, 32_768)?;
    let delta_budget = parse_strict_usize_arg(args, "delta_budget", Some(64), 0, 16_384)?;
    let as_of_day = parse_as_of_day_arg(args)?.unwrap_or_else(current_utc_day_safe);
    let focus_query = args
        .get("query")
        .and_then(JsonVal::as_str)
        .unwrap_or("")
        .to_string();

    let mut requested_promotions = HashSet::new();
    if let Some(prom_val) = args.get("promote_fact_ids") {
        if !matches!(prom_val, JsonVal::Null) {
            let arr = prom_val
                .as_arr()
                .ok_or_else(|| "field 'promote_fact_ids' must be an array".to_string())?;
            if arr.len() > MAX_EPOCH_CANDIDATES {
                return Err(format!(
                    "'promote_fact_ids' exceeds maximum length of {MAX_EPOCH_CANDIDATES}"
                ));
            }
            for item in arr {
                let fid = parse_fact_id_only(item, "promote_fact_ids")?;
                requested_promotions.insert(fid);
            }
        }
    }

    // Load `KvMonotonicSessionLedger` BEFORE building candidates so pinned slot revisions &
    // monotonic version serials (`BUG_0002`) are preserved across turns!
    let cache_key = session_ledger_cache_key(engine, &session_id);
    let session_meta_key = if let Some(lp) = &ledger_path_opt {
        let lp_norm = normalize_for_compare(lp).unwrap_or_else(|| lp.clone());
        format!("ledger::{}", lp_norm.display())
    } else {
        cache_key.clone()
    };
    let ledger_origin_sidecar_opt: Option<PathBuf> = if let Some(lp) = &ledger_path_opt {
        let root = allowed_root
            .and_then(normalize_for_compare)
            .ok_or_else(|| "unable to canonicalize allowed root for ledger sidecar".to_string())?;
        let sidecar = PathBuf::from(format!("{}.bkvlo", lp.display()));
        reject_symlink_in_chain(&sidecar, &root, "ledger_origin_sidecar")?;
        if let Ok(sm) = std::fs::symlink_metadata(&sidecar) {
            if sm.file_type().is_symlink() || !sm.is_file() {
                return Err(
                    "refusing 'ledger_path': companion .bkvlo sidecar is a symlink or non-regular file"
                        .to_string(),
                );
            }
        }
        Some(sidecar)
    } else {
        None
    };

    let (mut working_ledger, mut session_origin_meta) = if let Some(lp) = &ledger_path_opt {
        if lp.is_file() {
            let raw = std::fs::read(lp)
                .map_err(|e| format!("failed to read confined .bkvl ledger: {e}"))?;
            let decoded_ledger = KvMonotonicSessionLedger::decode(&raw)
                .map_err(|e| format!("invalid .bkvl ledger: {e}"))?;
            let loaded_meta = if let Some(sp) = &ledger_origin_sidecar_opt {
                if sp.is_file() {
                    let sraw = std::fs::read(sp).map_err(|e| {
                        format!("failed to read confined .bkvlo session origin sidecar: {e}")
                    })?;
                    SessionOriginMeta::decode_bkvlo(&sraw)?
                } else {
                    // Legacy `.bkvl` without `.bkvlo`: keep `fact_origins` empty so unknown-origin
                    // facts are NEVER treated as compacted on mere absence (`#4971704873`)!
                    in_memory_session_origin_meta()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get(&session_meta_key)
                        .cloned()
                        .unwrap_or_default()
                }
            } else {
                SessionOriginMeta::default()
            };
            (decoded_ledger, loaded_meta)
        } else {
            (KvMonotonicSessionLedger::new(), SessionOriginMeta::default())
        }
    } else {
        let l = in_memory_session_ledgers()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
            .cloned()
            .unwrap_or_default();
        let m = in_memory_session_origin_meta()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&session_meta_key)
            .cloned()
            .unwrap_or_default();
        (l, m)
    };
    if working_ledger.turn_count == 0 {
        session_origin_meta.fact_origins.clear();
        session_origin_meta.fact_slots.clear();
    }

    let l0_ids_cache = collect_engine_l0_delta_ids(engine, tokenizer);
    let mut sorted_delta: Vec<_> = engine.delta_store().all_facts().collect();
    sorted_delta.sort_by_key(|f| f.id);

    let mut raw_items: Vec<RawEpochItem> = Vec::new();
    let mut used_explicit_candidates = false;

    if let Some(cands_val) = args.get("candidates") {
        if !matches!(cands_val, JsonVal::Null) {
            used_explicit_candidates = true;
            let arr = cands_val
                .as_arr()
                .ok_or_else(|| "field 'candidates' must be an array".to_string())?;
            if arr.len() > MAX_EPOCH_CANDIDATES {
                return Err(format!(
                    "'candidates' length {} exceeds limit of {MAX_EPOCH_CANDIDATES}",
                    arr.len()
                ));
            }
            for (idx, c) in arr.iter().enumerate() {
                let text = c
                    .get("text")
                    .or_else(|| c.get("statement"))
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| format!("candidates[{idx}] missing string 'text'"))?
                    .to_string();
                let fid = match c.get("fact_id") {
                    Some(v) if !matches!(v, JsonVal::Null) => {
                        parse_fact_id_only(v, "candidates.fact_id")?
                    }
                    _ => (idx + 1) as u64,
                };
                let tier = match c.get("trust_tier") {
                    Some(v) if !matches!(v, JsonVal::Null) => {
                        parse_trust_tier_val(v, "candidates.trust_tier")?
                    }
                    _ => TrustTier::L0Staging,
                };
                let promote_req = parse_bool_arg(c, "promote_to_pinned", false)?
                    || requested_promotions.contains(&fid);
                if promote_req && tier <= TrustTier::L0Staging {
                    return Err(format!(
                        "Biba policy violation: refusing promotion of {} candidate fact_id {fid} into pinned prefix",
                        tier.as_str()
                    ));
                }
                let (def_s, def_a, def_v) = canonical_epoch_slot_and_value(&text, idx);
                let subject = c
                    .get("subject")
                    .and_then(JsonVal::as_str)
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(def_s);
                let attribute_key = c
                    .get("attribute_key")
                    .and_then(JsonVal::as_str)
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(def_a);
                let value = c
                    .get("value")
                    .and_then(JsonVal::as_str)
                    .map(str::to_string)
                    .unwrap_or(def_v);
                let valid_from_day = parse_optional_day_arg(c, "valid_from_day")?;
                let valid_to_day = parse_optional_day_arg(c, "valid_to_day")?;
                let is_dead = parse_bool_arg(c, "superseded", false)?;
                let explicit_sup = match c.get("supersedes_fact_id") {
                    Some(v) if !matches!(v, JsonVal::Null) => {
                        Some(parse_fact_id_only(v, "candidates.supersedes_fact_id")?)
                    }
                    _ => None,
                };
                let explicit_ver = match c.get("version_serial") {
                    Some(v) if !matches!(v, JsonVal::Null) => Some(
                        v.as_u64()
                            .ok_or_else(|| "invalid 'candidates.version_serial'".to_string())?
                            .max(1),
                    ),
                    _ => None,
                };
                let rel = c
                    .get("relevance")
                    .and_then(JsonVal::as_f64)
                    .unwrap_or(1.0 + 1.0 / ((idx + 1) as f64));
                raw_items.push(RawEpochItem {
                    fact_id: fid,
                    dense_id: idx as u32,
                    text,
                    trust_tier: tier,
                    subject,
                    attribute_key,
                    value,
                    valid_from_day,
                    valid_to_day,
                    is_superseded_or_dead: is_dead,
                    promote_requested: promote_req,
                    has_query_match: true,
                    is_live_delta: false,
                    explicit_supersedes_fact_id: explicit_sup,
                    explicit_version_serial: explicit_ver,
                    relevance: rel,
                });
            }
        }
    }

    if !used_explicit_candidates {
        if let Some(pack_ctx) = &explicit_pack_ctx_opt {
            // SEC_0002 + BUG_0005: Resolve actual shard/manifest trust tier (defaulting external
            // unauthenticated packs to `L0Staging`) and score query-matching facts across the
            // ENTIRE pack before capping to `MAX_EPOCH_CANDIDATES`!
            let pack = &pack_ctx.pack;
            let tomb_ref = if pack_ctx.has_any_tombstone {
                Some(&pack_ctx.tombstone)
            } else {
                None
            };
            let mut rank_scores: HashMap<FactId, f64> = HashMap::new();
            if !focus_query.trim().is_empty() {
                let mut q_toks = tokenizer.encode_text(&focus_query);
                for t in tokenizer.encode_text(&format!(" {}", focus_query.trim())) {
                    if !q_toks.contains(&t) {
                        q_toks.push(t);
                    }
                }
                if !q_toks.is_empty() {
                    let (hits, _) = pack.search_block_max_wand(
                        &q_toks,
                        None,
                        tomb_ref,
                        MAX_EPOCH_CANDIDATES,
                    );
                    for h in hits {
                        rank_scores.insert(h.fact_id, h.score.max(0.1) + 1.0);
                    }
                }
            }

            // Always gather all requested promotions + pinned ledger facts + query matches first,
            // then fill up to cap.
            let nfacts = pack.num_facts();
            let mut selected_dense: Vec<u32> = Vec::new();
            let mut seen_dense: HashSet<u32> = HashSet::new();

            for &prom_fid in &requested_promotions {
                if let Some(d) = pack.find_dense_id(prom_fid) {
                    if seen_dense.insert(d) {
                        selected_dense.push(d);
                    }
                }
            }
            for &pinned_fid in working_ledger
                .pinned_fact_ids
                .iter()
                .chain(working_ledger.fact_version_serials.keys())
            {
                if let Some(d) = pack.find_dense_id(pinned_fid) {
                    if seen_dense.insert(d) {
                        selected_dense.push(d);
                    }
                }
            }
            if !rank_scores.is_empty() {
                let mut scored_dense: Vec<(u32, f64)> = rank_scores
                    .iter()
                    .filter_map(|(&fid, &sc)| pack.find_dense_id(fid).map(|d| (d, sc)))
                    .collect();
                scored_dense.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                for (d, _) in scored_dense {
                    if selected_dense.len() >= MAX_EPOCH_CANDIDATES {
                        break;
                    }
                    if seen_dense.insert(d) {
                        selected_dense.push(d);
                    }
                }
            }
            for d in 0..nfacts {
                if selected_dense.len() >= MAX_EPOCH_CANDIDATES {
                    break;
                }
                if seen_dense.insert(d) {
                    selected_dense.push(d);
                }
            }

            for d in selected_dense {
                let toks = pack.fact_tokens(d);
                let text = tokenizer.decode(&toks);
                let meta2 = pack.fact_meta_v2(d);
                let meta1 = pack.fact_meta(d);
                let fid = meta2.map_or(u64::from(d), |m| m.fact_id_hash);
                let is_dead = meta2.is_some_and(|m| m.is_superseded())
                    || (pack_ctx.has_any_tombstone && pack_ctx.tombstone.is_dead(d))
                    || is_fact_dead_in_engine(engine, fid);
                let vf = meta1.and_then(|m| m.valid_from_day());
                let vt = meta1.and_then(|m| m.valid_to_day());
                let tier = resolve_pack_fact_trust_tier(engine, pack_ctx, d, fid);
                let (s, a, v) = canonical_epoch_slot_and_value(&text, d as usize);
                let q_match = rank_scores.contains_key(&fid);
                let rel = rank_scores.get(&fid).copied().unwrap_or(1.0);
                raw_items.push(RawEpochItem {
                    fact_id: fid,
                    dense_id: d,
                    text,
                    trust_tier: tier,
                    subject: s,
                    attribute_key: a,
                    value: v,
                    valid_from_day: vf,
                    valid_to_day: vt,
                    is_superseded_or_dead: is_dead,
                    promote_requested: requested_promotions.contains(&fid),
                    has_query_match: q_match,
                    is_live_delta: false,
                    explicit_supersedes_fact_id: None,
                    explicit_version_serial: None,
                    relevance: rel,
                });
            }
        } else {
            // BUG_0005: Score query-matching facts across ALL shards + live delta FIRST, and
            // collect live delta facts + query-matching facts + requested promotions BEFORE
            // backfilling remaining base-pack facts up to `MAX_EPOCH_CANDIDATES`!
            let mut rank_scores: HashMap<FactId, f64> = HashMap::new();
            if !focus_query.trim().is_empty() {
                for q_variant in [
                    focus_query.clone(),
                    format!(" {}", focus_query.trim()),
                ] {
                    let (hits, _) = engine.search_with_trust_mask(
                        tokenizer,
                        &q_variant,
                        &[],
                        None,
                        TRUST_MASK_ALL,
                        MAX_EPOCH_CANDIDATES,
                    );
                    for h in hits {
                        let sc = h.score.max(0.1) + 1.0;
                        rank_scores
                            .entry(h.fact_id)
                            .and_modify(|prev| *prev = prev.max(sc))
                            .or_insert(sc);
                    }
                }
            }

            let mut seq_dense = 0u32;
            let mut delta_items: Vec<RawEpochItem> = Vec::with_capacity(sorted_delta.len());
            for fact in &sorted_delta {
                let text = tokenizer.decode(&fact.block.tokens);
                let tier = detect_engine_fact_trust_tier(
                    engine,
                    tokenizer,
                    fact.id,
                    &text,
                    &l0_ids_cache,
                );
                let is_dead = fact.superseded_by.is_some();
                let (s, a, v) = canonical_epoch_slot_and_value(&text, seq_dense as usize);
                let q_match = rank_scores.contains_key(&fact.id);
                let rel = rank_scores.get(&fact.id).copied().unwrap_or(1.25);
                delta_items.push(RawEpochItem {
                    fact_id: fact.id,
                    dense_id: seq_dense,
                    text,
                    trust_tier: tier,
                    subject: s,
                    attribute_key: a,
                    value: v,
                    valid_from_day: fact.valid_from,
                    valid_to_day: fact.valid_to,
                    is_superseded_or_dead: is_dead,
                    promote_requested: requested_promotions.contains(&fact.id),
                    has_query_match: q_match,
                    is_live_delta: true,
                    explicit_supersedes_fact_id: fact.supersedes,
                    explicit_version_serial: None,
                    relevance: rel,
                });
                seq_dense = seq_dense.saturating_add(1);
            }

            // Identify priority shard entries `(shard_idx, dense_id)` (`requested_promotions` +
            // `rank_scores` hits + pinned-prefix facts) across the entire shard stack first so
            // large base packs (>512 facts) never starve hits at high dense IDs!
            let mut chosen_shard_locs: Vec<(usize, u32)> = Vec::new();
            let mut seen_shard_locs: HashSet<(usize, u32)> = HashSet::new();

            for &prom_fid in &requested_promotions {
                for (s_idx, sh) in engine.shards().iter().enumerate() {
                    if let Some(d) = sh.bpack.find_dense_id(prom_fid) {
                        if seen_shard_locs.insert((s_idx, d)) {
                            chosen_shard_locs.push((s_idx, d));
                        }
                    }
                }
            }
            for &pinned_fid in working_ledger
                .pinned_fact_ids
                .iter()
                .chain(working_ledger.fact_version_serials.keys())
            {
                for (s_idx, sh) in engine.shards().iter().enumerate() {
                    if let Some(d) = sh.bpack.find_dense_id(pinned_fid) {
                        if seen_shard_locs.insert((s_idx, d)) {
                            chosen_shard_locs.push((s_idx, d));
                        }
                    }
                }
            }
            if !rank_scores.is_empty() {
                let mut scored_locs: Vec<(usize, u32, f64)> = Vec::new();
                for (&fid, &sc) in &rank_scores {
                    for (s_idx, sh) in engine.shards().iter().enumerate() {
                        if let Some(d) = sh.bpack.find_dense_id(fid) {
                            scored_locs.push((s_idx, d, sc));
                        }
                    }
                }
                scored_locs.sort_by(|a, b| {
                    b.2.partial_cmp(&a.2)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                        .then_with(|| a.1.cmp(&b.1))
                });
                for (s_idx, d, _) in scored_locs {
                    if delta_items.len() + chosen_shard_locs.len() >= MAX_EPOCH_CANDIDATES * 2 {
                        break;
                    }
                    if seen_shard_locs.insert((s_idx, d)) {
                        chosen_shard_locs.push((s_idx, d));
                    }
                }
            }

            // Backfill remaining shard facts sequentially until the working pool reaches capacity,
            // reserving room for all live `delta_items`!
            let shard_budget = MAX_EPOCH_CANDIDATES
                .saturating_sub(delta_items.len())
                .max(chosen_shard_locs.len());
            'shard_fill: for (s_idx, sh) in engine.shards().iter().enumerate() {
                for d in 0..sh.bpack.num_facts() {
                    if chosen_shard_locs.len() >= shard_budget {
                        break 'shard_fill;
                    }
                    if seen_shard_locs.insert((s_idx, d)) {
                        chosen_shard_locs.push((s_idx, d));
                    }
                }
            }

            for (s_idx, d) in chosen_shard_locs {
                let sh = &engine.shards()[s_idx];
                let tier = sh.trust_tier;
                let toks = sh.bpack.fact_tokens(d);
                let text = tokenizer.decode(&toks);
                let meta2 = sh.bpack.fact_meta_v2(d);
                let meta1 = sh.bpack.fact_meta(d);
                let fid = meta2.map_or(u64::from(d), |m| m.fact_id_hash);
                let is_dead = sh.tombstone.is_dead(d)
                    || meta2.is_some_and(|m| m.is_superseded())
                    || !engine.is_fact_alive(fid);
                let vf = meta1.and_then(|m| m.valid_from_day());
                let vt = meta1.and_then(|m| m.valid_to_day());
                let (s, a, v) = canonical_epoch_slot_and_value(&text, seq_dense as usize);
                let q_match = rank_scores.contains_key(&fid);
                let rel = rank_scores.get(&fid).copied().unwrap_or(1.0);
                raw_items.push(RawEpochItem {
                    fact_id: fid,
                    dense_id: seq_dense,
                    text,
                    trust_tier: tier,
                    subject: s,
                    attribute_key: a,
                    value: v,
                    valid_from_day: vf,
                    valid_to_day: vt,
                    is_superseded_or_dead: is_dead,
                    promote_requested: requested_promotions.contains(&fid),
                    has_query_match: q_match,
                    is_live_delta: false,
                    explicit_supersedes_fact_id: None,
                    explicit_version_serial: None,
                    relevance: rel,
                });
                seq_dense = seq_dense.saturating_add(1);
            }

            raw_items.extend(delta_items);
        }
    }

    for &prom_fid in &requested_promotions {
        match raw_items.iter().find(|it| it.fact_id == prom_fid) {
            None => {
                return Err(format!(
                    "promote_fact_ids target {prom_fid} not found in live store"
                ));
            }
            Some(it) if it.trust_tier <= TrustTier::L0Staging => {
                return Err(format!(
                    "Biba policy violation: refusing promotion of {} fact_id {prom_fid} into pinned prefix",
                    it.trust_tier.as_str()
                ));
            }
            Some(it) if it.is_superseded_or_dead => {
                return Err(format!(
                    "refusing promotion of tombstoned/superseded fact_id {prom_fid} into pinned prefix"
                ));
            }
            Some(_) => {}
        }
    }

    let current_origin_key: Option<String> = if used_explicit_candidates {
        None
    } else if let (Some(ep_norm), Some(pctx)) = (&explicit_pack_path_norm, &explicit_pack_ctx_opt) {
        if pctx.is_bound_engine_shard {
            if let Some(bp) = engine.bpack_path().and_then(normalize_for_compare) {
                Some(format!("pack::{}", bp.display()))
            } else {
                Some(format!("pack::{}", ep_norm.display()))
            }
        } else {
            Some(format!("pack::{}", ep_norm.display()))
        }
    } else if let Some(bp) = engine.bpack_path().and_then(normalize_for_compare) {
        Some(format!("pack::{}", bp.display()))
    } else {
        Some(format!(
            "engine::{:x}",
            (engine as *const OverlayEngine) as usize
        ))
    };
    let is_confirmed_same_origin_for_fact = |fid: FactId| -> bool {
        !used_explicit_candidates
            && matches!(
                (
                    session_origin_meta.fact_origins.get(&fid),
                    current_origin_key.as_ref()
                ),
                (Some(recorded), Some(curr)) if recorded == curr
            )
    };

    // Precompute confirmed-invalidated status for any active slot FactId tracked in `working_ledger`
    // directly against the authoritative backing `.bpack` / `OverlayEngine` (NEVER assuming a fact
    // is dead merely because it fell outside a 512-item candidate slice, and NEVER invalidating an
    // unknown-origin or cross-pack fact on mere absence!).
    let mut confirmed_invalidated_cache: HashMap<FactId, bool> = HashMap::new();
    let mut unpatched_invalidated_by_slot: HashMap<(String, String), (FactId, u64)> =
        HashMap::new();
    for &tracked_fid in working_ledger
        .pinned_fact_ids
        .iter()
        .chain(working_ledger.fact_version_serials.keys())
    {
        let fact_same_origin = is_confirmed_same_origin_for_fact(tracked_fid);
        let is_inv = *confirmed_invalidated_cache
            .entry(tracked_fid)
            .or_insert_with(|| {
                is_fact_confirmed_invalidated(
                    tracked_fid,
                    None,
                    used_explicit_candidates,
                    explicit_pack_ctx_opt.as_ref(),
                    fact_same_origin,
                    &raw_items,
                    engine,
                    tokenizer,
                    &l0_ids_cache,
                    as_of_day,
                )
            });
        if is_inv {
            let tracked_slot_opt: Option<(String, String)> = session_origin_meta
                .fact_slots
                .get(&tracked_fid)
                .cloned()
                .or_else(|| {
                    raw_items
                        .iter()
                        .find(|it| it.fact_id == tracked_fid)
                        .map(|it| (it.subject.clone(), it.attribute_key.clone()))
                })
                .or_else(|| {
                    if let Some(pack_ctx) = &explicit_pack_ctx_opt {
                        if let Some(d) = pack_ctx.pack.find_dense_id(tracked_fid) {
                            let txt = tokenizer.decode(&pack_ctx.pack.fact_tokens(d));
                            let (s, a, _) = canonical_epoch_slot_and_value(&txt, d as usize);
                            return Some((s, a));
                        }
                    }
                    if let Some(df) = engine.delta_store().get(tracked_fid) {
                        let txt = tokenizer.decode(&df.block.tokens);
                        let (s, a, _) = canonical_epoch_slot_and_value(&txt, 0);
                        return Some((s, a));
                    }
                    if let Some((s_idx, d)) = engine.find_shard_location(tracked_fid) {
                        if let Some(sh) = engine.shards().get(s_idx) {
                            let txt = tokenizer.decode(&sh.bpack.fact_tokens(d));
                            let (s, a, _) = canonical_epoch_slot_and_value(&txt, d as usize);
                            return Some((s, a));
                        }
                    }
                    None
                });
            if let Some((t_subj, t_attr)) = tracked_slot_opt {
                let tracked_ser = working_ledger
                    .fact_version_serials
                    .get(&tracked_fid)
                    .copied()
                    .unwrap_or(1);
                let curr_slot_ser = working_ledger
                    .slot_active_revision_for(&t_subj, &t_attr)
                    .map_or(tracked_ser, |(_, ser)| ser);
                // Only mark unpatched if the slot's active serial has not yet advanced past `tracked_ser`.
                if curr_slot_ser <= tracked_ser {
                    unpatched_invalidated_by_slot
                        .entry((t_subj, t_attr))
                        .or_insert((tracked_fid, curr_slot_ser));
                }
            }
        }
    }

    // Prioritize promotions, slot replacements of confirmed-invalidated pinned facts,
    // query-matching facts, and live delta facts ahead of unscored base-pack filler.
    raw_items.sort_by(|a, b| {
        let a_patches_slot = working_ledger
            .slot_active_revision_for(&a.subject, &a.attribute_key)
            .is_some_and(|(old_id, _)| {
                old_id != a.fact_id
                    && (a.explicit_supersedes_fact_id == Some(old_id)
                        || confirmed_invalidated_cache
                            .get(&old_id)
                            .copied()
                            .unwrap_or(false))
            })
            || unpatched_invalidated_by_slot
                .get(&(a.subject.clone(), a.attribute_key.clone()))
                .is_some_and(|&(old_id, _)| old_id != a.fact_id);
        let b_patches_slot = working_ledger
            .slot_active_revision_for(&b.subject, &b.attribute_key)
            .is_some_and(|(old_id, _)| {
                old_id != b.fact_id
                    && (b.explicit_supersedes_fact_id == Some(old_id)
                        || confirmed_invalidated_cache
                            .get(&old_id)
                            .copied()
                            .unwrap_or(false))
            })
            || unpatched_invalidated_by_slot
                .get(&(b.subject.clone(), b.attribute_key.clone()))
                .is_some_and(|&(old_id, _)| old_id != b.fact_id);

        b.promote_requested
            .cmp(&a.promote_requested)
            .then_with(|| b_patches_slot.cmp(&a_patches_slot))
            .then_with(|| b.has_query_match.cmp(&a.has_query_match))
            .then_with(|| b.is_live_delta.cmp(&a.is_live_delta))
            .then_with(|| {
                b.relevance
                    .partial_cmp(&a.relevance)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.dense_id.cmp(&b.dense_id))
    });

    let mut superseded_or_tombstoned_count = 0usize;
    let mut bitemporal_expired_count = 0usize;
    let mut quarantined_l0_count = 0usize;
    let mut quarantined_l0_fact_ids: Vec<JsonVal> = Vec::new();
    let mut muc_gate = MucStagingGate::new();
    let mut muc_unsat_count = 0usize;
    let mut muc_traces: Vec<JsonVal> = Vec::new();
    let mut verified_candidates: Vec<KvDeltaCandidate> = Vec::new();
    let mut verified_modals: Vec<ModalCandidate> = Vec::new();

    for item in &raw_items {
        if item.is_superseded_or_dead {
            superseded_or_tombstoned_count += 1;
            continue;
        }
        if !is_bitemporal_window_active(item.valid_from_day, item.valid_to_day, as_of_day) {
            bitemporal_expired_count += 1;
            if item.promote_requested {
                return Err(format!(
                    "refusing promotion of bitemporally inactive fact_id {} at as_of_day {as_of_day}",
                    item.fact_id
                ));
            }
            continue;
        }
        if item.trust_tier <= TrustTier::L0Staging {
            quarantined_l0_count += 1;
            quarantined_l0_fact_ids.push(JsonVal::Str(item.fact_id.to_string()));
            continue;
        }
        if verified_candidates.len() >= MAX_EPOCH_CANDIDATES {
            continue;
        }

        let atoms = compile_constraint_atoms(item.dense_id, &item.text);
        if !atoms.is_empty() {
            let decision = muc_gate.ingest_record(item.dense_id, &atoms, &[]);
            if decision.route == WriteTierRoute::L0Staging {
                muc_unsat_count += 1;
                if let Some(tr) = decision.trace {
                    muc_traces.push(JsonVal::Str(tr));
                }
                if item.promote_requested {
                    return Err(format!(
                        "MUC contradiction gate rejected promotion of conflicting fact_id {}",
                        item.fact_id
                    ));
                }
                continue;
            }
        }

        let v_toks = tokenizer.encode_text(&item.text).len().max(1);
        let tier_num = match item.trust_tier {
            TrustTier::ColdArchive | TrustTier::L0Staging => 0,
            TrustTier::L1Corroborated => 1,
            TrustTier::L2Verified => 2,
            TrustTier::L3Axiom => 3,
        };
        let eff_rel = if item.promote_requested {
            item.relevance + 10.0
        } else {
            item.relevance
        };

        // BUG_0002 + Round-2 #4970959403: Resolve `supersedes_fact_id` and monotonic `version_serial`
        // against `working_ledger` ONLY when `old_id` is authoritatively confirmed invalidated in
        // the backing `.bpack` / `OverlayEngine` (or explicitly superseded)!
        let mut supersedes_fact_id = item.explicit_supersedes_fact_id;
        let mut version_serial = item.explicit_version_serial.unwrap_or(1);
        let mut matched_invalidated_slot = false;
        if let Some((old_id, old_serial)) =
            working_ledger.slot_active_revision_for(&item.subject, &item.attribute_key)
        {
            if old_id != item.fact_id {
                let old_invalidated = confirmed_invalidated_cache
                    .get(&old_id)
                    .copied()
                    .unwrap_or_else(|| {
                        is_fact_confirmed_invalidated(
                            old_id,
                            item.explicit_supersedes_fact_id,
                            used_explicit_candidates,
                            explicit_pack_ctx_opt.as_ref(),
                            is_confirmed_same_origin_for_fact(old_id),
                            &raw_items,
                            engine,
                            tokenizer,
                            &l0_ids_cache,
                            as_of_day,
                        )
                    })
                    || item.explicit_supersedes_fact_id == Some(old_id);
                if old_invalidated {
                    matched_invalidated_slot = true;
                    if supersedes_fact_id.is_none() {
                        supersedes_fact_id = Some(old_id);
                    }
                    version_serial = version_serial.max(old_serial.saturating_add(1));
                }
            }
        }
        if !matched_invalidated_slot {
            if let Some(&(inv_old_id, slot_ser)) =
                unpatched_invalidated_by_slot.get(&(item.subject.clone(), item.attribute_key.clone()))
            {
                if inv_old_id != item.fact_id {
                    if supersedes_fact_id.is_none() {
                        supersedes_fact_id = Some(inv_old_id);
                    }
                    version_serial = version_serial.max(slot_ser.saturating_add(1));
                }
            }
        }
        if let Some(old_id) = supersedes_fact_id {
            if let Some((old_ser, _)) = working_ledger.emitted_record(old_id) {
                version_serial = version_serial.max(old_ser.saturating_add(1));
            }
        }

        let modal = ModalCandidate {
            fact_id: item.fact_id,
            relevance: eff_rel,
            bloom40: compute_fact_bloom40_mask(&item.text),
            verbatim_tokens: v_toks,
            skeleton_tokens: None,
            tier: tier_num,
            source_id: item.dense_id,
            subject: item.subject.clone(),
            attribute_key: item.attribute_key.clone(),
            value: item.value.clone(),
            verbatim_span: item.text.clone(),
            year_month: "2026-12".to_string(),
            valid_from_year: None,
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id,
        };
        verified_candidates.push(KvDeltaCandidate::from_modal(&modal, version_serial));
        verified_modals.push(modal);
    }

    let ledger: &mut KvMonotonicSessionLedger = &mut working_ledger;
    let pre_prefix_snapshot = ledger.pinned_prefix_bytes.clone();
    let pre_fact_serials = ledger.fact_version_serials.clone();
    let had_prior_prefix = ledger.turn_count > 0;

    let kv_cfg = KvDeltaConfig {
        turn1_prefix_budget: turn1_budget,
        delta_budget,
        ..KvDeltaConfig::default()
    };

    let (
        prefix_byte_identical,
        tail_delta_text,
        tail_delta_tokens,
        patch_count,
        suppressed_dup_tokens,
    ) = if action == "status" {
        (
            true,
            String::new(),
            0usize,
            0usize,
            ledger.total_suppressed_duplicate_tokens,
        )
    } else {
        let q = if focus_query.trim().is_empty() {
            "epoch summary"
        } else {
            focus_query.as_str()
        };
        let frame =
            ledger.advance_turn_with_tokenizer(q, &verified_candidates, &kv_cfg, tokenizer);
        let byte_identical = if had_prior_prefix {
            frame.prefix_byte_identical && ledger.pinned_prefix_bytes == pre_prefix_snapshot
        } else {
            frame.prefix_byte_identical
        };
        (
            byte_identical,
            frame.tail_delta_payload,
            frame.delta_tokens,
            frame.patches.len(),
            ledger.total_suppressed_duplicate_tokens,
        )
    };

    if action != "status" {
        for vc in &verified_candidates {
            if let Some(&after_ser) = ledger.fact_version_serials.get(&vc.fact_id) {
                let newly_recorded_or_bumped = pre_fact_serials
                    .get(&vc.fact_id)
                    .is_none_or(|&prev_ser| after_ser > prev_ser);
                if newly_recorded_or_bumped {
                    if let Some(ok) = &current_origin_key {
                        session_origin_meta
                            .fact_origins
                            .insert(vc.fact_id, ok.clone());
                    }
                } else if let Some(ok) = &current_origin_key {
                    session_origin_meta
                        .fact_origins
                        .entry(vc.fact_id)
                        .or_insert_with(|| ok.clone());
                }
                session_origin_meta
                    .fact_slots
                    .insert(vc.fact_id, (vc.subject.clone(), vc.attribute_key.clone()));
            }
        }

        if let Some(lp) = &ledger_path_opt {
            ledger
                .save_atomic(lp)
                .map_err(|e| format!("failed to persist confined .bkvl ledger: {e}"))?;
            if let Some(sp) = &ledger_origin_sidecar_opt {
                if let Ok(sm) = std::fs::symlink_metadata(sp) {
                    if sm.file_type().is_symlink() || !sm.is_file() {
                        return Err(
                            "refusing to write companion .bkvlo sidecar: target is a symlink or non-regular file"
                                .to_string(),
                        );
                    }
                }
                let encoded_meta = session_origin_meta.encode_bkvlo();
                crate::bpack::write_bpack_bytes_atomic(sp, &encoded_meta).map_err(|e| {
                    format!("failed to persist confined .bkvlo session origin sidecar: {e}")
                })?;
            }
            let mut mguard = in_memory_session_origin_meta()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !mguard.contains_key(&session_meta_key) && mguard.len() >= MAX_INMEM_SESSION_LEDGERS
            {
                if let Some(first_key) = mguard.keys().next().cloned() {
                    mguard.remove(&first_key);
                }
            }
            mguard.insert(session_meta_key, session_origin_meta);
        } else {
            {
                let mut mguard = in_memory_session_origin_meta()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if !mguard.contains_key(&session_meta_key)
                    && mguard.len() >= MAX_INMEM_SESSION_LEDGERS
                {
                    if let Some(first_key) = mguard.keys().next().cloned() {
                        mguard.remove(&first_key);
                    }
                }
                mguard.insert(session_meta_key, session_origin_meta);
            }
            let mut guard = in_memory_session_ledgers()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !guard.contains_key(&cache_key) && guard.len() >= MAX_INMEM_SESSION_LEDGERS {
                if let Some(first_key) = guard.keys().next().cloned() {
                    guard.remove(&first_key);
                }
            }
            guard.insert(cache_key, ledger.clone());
        }
    }

    verified_modals.sort_by(|a, b| {
        b.relevance
            .partial_cmp(&a.relevance)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.fact_id.cmp(&b.fact_id))
    });
    let mut epoch_warm_text = String::new();
    let mut warm_tokens = 0usize;
    if epoch_warm_budget > 0 {
        for m in &verified_modals {
            let sk = TypedVerbatimSkeleton::from_candidate_with_tokenizer(m, tokenizer);
            let sep_cost = usize::from(!epoch_warm_text.is_empty());
            let next_est = warm_tokens + sep_cost + sk.token_cost;
            if next_est > epoch_warm_budget {
                continue;
            }
            let cand_text = if epoch_warm_text.is_empty() {
                sk.rendered.clone()
            } else {
                format!("{epoch_warm_text}\n{}", sk.rendered)
            };
            let real_toks = tokenizer.encode_text(&cand_text).len();
            let eff_toks = next_est.max(real_toks);
            if eff_toks > epoch_warm_budget {
                continue;
            }
            epoch_warm_text = cand_text;
            warm_tokens = eff_toks;
        }
    }

    let frozen_sha256 = hash256(&ledger.pinned_prefix_bytes);
    let retention_ratio = ledger.prefix_retention_ratio();
    let retention_bps = (retention_ratio * 10_000.0).round() as u64;
    let epoch_num = if action == "rollover" {
        (ledger.turn_count as u64).max(1)
    } else {
        ledger.turn_count as u64
    };

    Ok(obj(vec![
        ("session_id", JsonVal::Str(session_id)),
        ("action", JsonVal::Str(action)),
        ("epoch", JsonVal::UInt(epoch_num)),
        ("turn_count", JsonVal::UInt(ledger.turn_count as u64)),
        ("prefix_byte_identical", JsonVal::Bool(prefix_byte_identical)),
        ("prefix_retention_bps", JsonVal::UInt(retention_bps)),
        ("prefix_retention_ratio", JsonVal::Num(retention_ratio)),
        (
            "frozen_prefix_text",
            JsonVal::Str(ledger.prefix_text().to_string()),
        ),
        (
            "frozen_prefix_tokens",
            JsonVal::UInt(ledger.pinned_prefix_tokens as u64),
        ),
        (
            "frozen_prefix_sha256_hex",
            JsonVal::Str(hex_encode_32(&frozen_sha256)),
        ),
        ("epoch_warm_text", JsonVal::Str(epoch_warm_text)),
        ("epoch_warm_tokens", JsonVal::UInt(warm_tokens as u64)),
        ("append_tail_text", JsonVal::Str(tail_delta_text)),
        ("append_tail_tokens", JsonVal::UInt(tail_delta_tokens as u64)),
        ("patch_count", JsonVal::UInt(patch_count as u64)),
        (
            "compacted_fact_count",
            JsonVal::UInt(verified_candidates.len() as u64),
        ),
        (
            "pinned_fact_count",
            JsonVal::UInt(ledger.pinned_fact_ids.len() as u64),
        ),
        (
            "quarantined_l0_count",
            JsonVal::UInt(quarantined_l0_count as u64),
        ),
        (
            "quarantined_l0_fact_ids",
            JsonVal::Arr(quarantined_l0_fact_ids),
        ),
        ("l0_promoted_count", JsonVal::UInt(0)),
        (
            "bitemporal_expired_count",
            JsonVal::UInt(bitemporal_expired_count as u64),
        ),
        (
            "superseded_or_tombstoned_count",
            JsonVal::UInt(superseded_or_tombstoned_count as u64),
        ),
        ("muc_unsat_count", JsonVal::UInt(muc_unsat_count as u64)),
        ("muc_traces", JsonVal::Arr(muc_traces)),
        (
            "suppressed_duplicate_tokens",
            JsonVal::UInt(suppressed_dup_tokens as u64),
        ),
    ]))
}

// ---------------------------------------------------------------------------
// 3. babelea_draft_graft — MCP Two-Stage MTP x Babelea Proposer
// ---------------------------------------------------------------------------

fn parse_u32_array_bounded(
    val: &JsonVal,
    field: &str,
    max_len: usize,
) -> Result<Vec<TokenId>, String> {
    let arr = val
        .as_arr()
        .ok_or_else(|| format!("field '{field}' must be an array of unsigned 32-bit integers"))?;
    if arr.is_empty() {
        return Err(format!("field '{field}' must be non-empty"));
    }
    if arr.len() > max_len {
        return Err(format!(
            "field '{field}' length {} exceeds limit of {max_len}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let u = item
            .as_u64()
            .ok_or_else(|| format!("invalid '{field}[{idx}]': expected unsigned integer"))?;
        let tok = u32::try_from(u)
            .map_err(|_| format!("invalid '{field}[{idx}]': value {u} exceeds u32"))?;
        out.push(tok);
    }
    Ok(out)
}

fn parse_mtp_branches_json<T: Tokenizer>(
    val: &JsonVal,
    tokenizer: &T,
) -> Result<Vec<BabeleaMtpBranch>, String> {
    let arr = val
        .as_arr()
        .ok_or_else(|| "field 'mtp_branches' must be an array".to_string())?;
    if arr.len() > BABELEA_MAX_MTP_BRANCHES * 4 {
        return Err(format!(
            "'mtp_branches' length {} exceeds limit of {}",
            arr.len(),
            BABELEA_MAX_MTP_BRANCHES * 4
        ));
    }
    let mut branches = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let (toks, score_q8) = if let Some(tok_arr) = item.as_arr() {
            let parsed = parse_u32_array_bounded(
                &JsonVal::Arr(tok_arr.to_vec()),
                "mtp_branches[].tokens",
                BABELEA_MTP_BRANCH_MAX_TOKENS,
            )?;
            (parsed, 256u16)
        } else if item.as_obj().is_some() {
            let toks = if let Some(tv) = item.get("tokens") {
                parse_u32_array_bounded(
                    tv,
                    "mtp_branches[].tokens",
                    BABELEA_MTP_BRANCH_MAX_TOKENS,
                )?
            } else if let Some(txt) = item.get("text").and_then(JsonVal::as_str) {
                let encoded = tokenizer.encode_text(txt);
                if encoded.is_empty() || encoded.len() > BABELEA_MTP_BRANCH_MAX_TOKENS {
                    return Err(format!(
                        "invalid 'mtp_branches[{idx}].text': encoded token length {} must be in 1..={BABELEA_MTP_BRANCH_MAX_TOKENS}",
                        encoded.len()
                    ));
                }
                encoded
            } else {
                return Err(format!(
                    "mtp_branches[{idx}] missing 'tokens' array (or 'text')"
                ));
            };
            let sq8 = if let Some(sv) = item.get("score_q8") {
                let u = sv.as_u64().ok_or_else(|| {
                    format!("invalid 'mtp_branches[{idx}].score_q8': expected unsigned integer")
                })?;
                u16::try_from(u).map_err(|_| {
                    format!("invalid 'mtp_branches[{idx}].score_q8': {u} exceeds u16")
                })?
            } else if let Some(sf) = item.get("score").and_then(JsonVal::as_f64) {
                (sf.clamp(0.0, 255.0) * 256.0).round().clamp(0.0, 65535.0) as u16
            } else {
                256u16
            };
            (toks, sq8)
        } else {
            return Err(format!(
                "invalid 'mtp_branches[{idx}]': expected branch object or token array"
            ));
        };

        let branch = BabeleaMtpBranch::from_slice(&toks, score_q8).ok_or_else(|| {
            format!(
                "invalid 'mtp_branches[{idx}]': branch token count must be in 1..={BABELEA_MTP_BRANCH_MAX_TOKENS}"
            )
        })?;
        branches.push(branch);
    }
    Ok(branches)
}

fn estimate_grafted_acceptance(grafted: &GraftedDraftTree) -> f64 {
    if grafted.is_empty() {
        return 0.0;
    }
    let nodes = grafted.nodes();
    let origins = grafted.origins();
    let mut path_expected = [0.0f64; BABELEA_MAX_TREE_NODES];
    let mut path_prob = [0.0f64; BABELEA_MAX_TREE_NODES];
    let mut best_expected = 0.0f64;

    for i in 0..nodes.len() {
        let step_p = match origins[i] {
            GRAFT_NODE_ORIGIN_ARENA | GRAFT_NODE_ORIGIN_GRAFTED => {
                let sup = nodes[i].support_count as f64;
                (0.72 + 0.07 * sup.min(4.0)).min(0.96)
            }
            GRAFT_NODE_ORIGIN_MTP => {
                let sup = nodes[i].support_count as f64;
                (0.55 + 0.06 * sup.min(4.0)).min(0.88)
            }
            _ => 0.65,
        };
        let (cum_p, cum_e) = if nodes[i].parent < 0 {
            (step_p, step_p)
        } else {
            let p = nodes[i].parent as usize;
            let cp = path_prob[p] * step_p;
            (cp, path_expected[p] + cp)
        };
        path_prob[i] = cum_p;
        path_expected[i] = cum_e;
        if cum_e > best_expected {
            best_expected = cum_e;
        }
    }
    (best_expected * 10000.0).round() / 10000.0
}

fn handle_draft_graft<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    allowed_root: Option<&Path>,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    if args
        .get("extra_fact_tokens")
        .is_some_and(|v| !matches!(v, JsonVal::Null))
    {
        return Err(
            "Biba policy violation: unverified 'extra_fact_tokens' injection into speculative draft arena is forbidden"
                .to_string(),
        );
    }

    let min_trust_tier = match args.get("min_trust_tier") {
        None | Some(JsonVal::Null) => TrustTier::L1Corroborated,
        Some(v) => {
            let t = parse_trust_tier_val(v, "min_trust_tier")?;
            if t <= TrustTier::L0Staging {
                return Err(format!(
                    "Biba policy violation: 'min_trust_tier' ({}) for speculative draft grafting must be >= L1Corroborated",
                    t.as_str()
                ));
            }
            t
        }
    };
    let as_of_day = parse_as_of_day_arg(args)?.unwrap_or_else(current_utc_day_safe);

    let explicit_pack_ctx_opt = if let Some(pv) = args.get("pack_path") {
        if !matches!(pv, JsonVal::Null) {
            let root = allowed_root.ok_or_else(|| {
                "server is not bound to a workspace root; refusing 'pack_path' filesystem access"
                    .to_string()
            })?;
            let raw = pv
                .as_str()
                .ok_or_else(|| "field 'pack_path' must be a string".to_string())?;
            let p = resolve_confined_infinite_path(root, raw, "pack_path", "bpack")?;
            Some(open_confined_pack_context(engine, root, &p)?)
        } else {
            None
        }
    } else {
        None
    };

    let prefix_tokens: Vec<TokenId> = if let Some(pt) = args.get("prefix_tokens") {
        if matches!(pt, JsonVal::Null) {
            return Err("field 'prefix_tokens' cannot be null".to_string());
        }
        parse_u32_array_bounded(pt, "prefix_tokens", MAX_GRAFT_PREFIX_TOKENS)?
    } else if let Some(txt) = args.get("prefix_text").and_then(JsonVal::as_str) {
        if txt.is_empty() {
            return Err("field 'prefix_text' must be non-empty".to_string());
        }
        let toks = tokenizer.encode_text(txt);
        if toks.is_empty() || toks.len() > MAX_GRAFT_PREFIX_TOKENS {
            return Err(format!(
                "encoded 'prefix_text' token length {} outside 1..={MAX_GRAFT_PREFIX_TOKENS}",
                toks.len()
            ));
        }
        toks
    } else {
        return Err("missing required 'prefix_tokens' (or 'prefix_text')".to_string());
    };

    let mtp_branches: Vec<BabeleaMtpBranch> = match args.get("mtp_branches") {
        None | Some(JsonVal::Null) => Vec::new(),
        Some(v) => parse_mtp_branches_json(v, tokenizer)?,
    };

    let min_suffix = parse_strict_usize_arg(
        args,
        "min_suffix_len",
        Some(MIN_SUFFIX_TOKENS),
        MIN_SUFFIX_TOKENS,
        MAX_SUFFIX_TOKENS,
    )?;
    let max_suffix = parse_strict_usize_arg(
        args,
        "max_suffix_len",
        Some(MAX_SUFFIX_TOKENS),
        min_suffix,
        MAX_SUFFIX_TOKENS,
    )?;
    let max_depth =
        parse_strict_usize_arg(args, "max_depth", Some(MAX_DRAFT_DEPTH), 1, MAX_DRAFT_DEPTH)?;
    let max_branch = parse_strict_usize_arg(
        args,
        "max_branch",
        Some(MAX_DRAFT_BRANCH),
        1,
        MAX_DRAFT_BRANCH,
    )?;
    let max_nodes = parse_strict_usize_arg(
        args,
        "max_nodes",
        Some(64),
        1,
        BABELEA_MAX_TREE_NODES,
    )?;

    let cfg = DraftTreeConfig::default()
        .with_suffix_window(min_suffix, max_suffix)
        .with_max_depth(max_depth)
        .with_max_branch(max_branch)
        .with_max_nodes(max_nodes);

    let mut arena = DraftTreeArena::with_capacity(64, 2048);

    // SEC_0002: Enforce verified Biba trust tier (`>= min_trust_tier`, NEVER `L0Staging`),
    // `.btomb` tombstones, and bi-temporal validity even when `pack_path` is client-supplied!
    if let Some(pack_ctx) = &explicit_pack_ctx_opt {
        let pack = &pack_ctx.pack;
        let tomb_ref = if pack_ctx.has_any_tombstone {
            Some(&pack_ctx.tombstone)
        } else {
            None
        };
        let candidate_dense_ids: Vec<u32> = if let Some(q) = args
            .get("query")
            .and_then(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let q_toks = tokenizer.encode_text(q);
            let (hits, _) = pack.search_block_max_wand(&q_toks, None, tomb_ref, 64);
            hits.into_iter().map(|h| h.dense_id).collect()
        } else {
            (0..pack.num_facts()).collect()
        };

        let mut verified_dense_ids = Vec::new();
        for d in candidate_dense_ids {
            if verified_dense_ids.len() >= MAX_GRAFT_ARENA_FACTS {
                break;
            }
            let meta2 = pack.fact_meta_v2(d);
            let meta1 = pack.fact_meta(d);
            if meta2.is_some_and(|m| m.is_superseded()) {
                continue;
            }
            if pack_ctx.has_any_tombstone && pack_ctx.tombstone.is_dead(d) {
                continue;
            }
            let fid = meta2.map_or(u64::from(d), |m| m.fact_id_hash);
            if is_fact_dead_in_engine(engine, fid) {
                continue;
            }
            if !is_bitemporal_window_active(
                meta1.and_then(|m| m.valid_from_day()),
                meta1.and_then(|m| m.valid_to_day()),
                as_of_day,
            ) {
                continue;
            }
            let tier = resolve_pack_fact_trust_tier(engine, pack_ctx, d, fid);
            if tier < min_trust_tier || tier <= TrustTier::L0Staging {
                continue;
            }
            verified_dense_ids.push(d);
        }
        arena.extend_from_bpack(pack, &verified_dense_ids);
    } else if let Some(q) = args
        .get("query")
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mut allowed_mask = TRUST_MASK_VERIFIED_DEFAULT;
        if min_trust_tier > TrustTier::L1Corroborated {
            allowed_mask &= !TrustTier::L1Corroborated.bit_mask();
        }
        if min_trust_tier > TrustTier::L2Verified {
            allowed_mask &= !TrustTier::L2Verified.bit_mask();
        }
        let (hits, _) = engine.search_with_trust_mask(
            tokenizer,
            q,
            &[],
            None,
            allowed_mask,
            64,
        );
        for h in &hits {
            if arena.num_facts() >= MAX_GRAFT_ARENA_FACTS {
                break;
            }
            let bitemporal_active = match h.source {
                OverlaySource::Base { dense_id } => engine
                    .shards()
                    .first()
                    .and_then(|sh| sh.bpack.fact_meta(dense_id))
                    .is_none_or(|m| {
                        is_bitemporal_window_active(
                            m.valid_from_day(),
                            m.valid_to_day(),
                            as_of_day,
                        )
                    }),
                OverlaySource::Shard {
                    shard_idx,
                    dense_id,
                } => engine
                    .shards()
                    .get(shard_idx as usize)
                    .and_then(|sh| sh.bpack.fact_meta(dense_id))
                    .is_none_or(|m| {
                        is_bitemporal_window_active(
                            m.valid_from_day(),
                            m.valid_to_day(),
                            as_of_day,
                        )
                    }),
                OverlaySource::Delta => engine
                    .delta_store()
                    .get(h.fact_id)
                    .is_none_or(|f| is_bitemporal_window_active(f.valid_from, f.valid_to, as_of_day)),
            };
            if !bitemporal_active {
                continue;
            }
            let toks = engine.hit_tokens(h);
            if !toks.is_empty() {
                arena.push_fact_tokens(&toks);
            }
        }
    } else {
        for sh in engine.shards() {
            if sh.trust_tier <= TrustTier::L0Staging || sh.trust_tier < min_trust_tier {
                continue;
            }
            let mut dense_ids = Vec::new();
            for d in 0..sh.bpack.num_facts() {
                if arena.num_facts() + dense_ids.len() >= MAX_GRAFT_ARENA_FACTS {
                    break;
                }
                if sh.tombstone.is_dead(d)
                    || sh.bpack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
                {
                    continue;
                }
                let meta1 = sh.bpack.fact_meta(d);
                if !is_bitemporal_window_active(
                    meta1.and_then(|m| m.valid_from_day()),
                    meta1.and_then(|m| m.valid_to_day()),
                    as_of_day,
                ) {
                    continue;
                }
                dense_ids.push(d);
            }
            arena.extend_from_bpack(sh.bpack.as_ref(), &dense_ids);
        }
        let l0_delta = collect_engine_l0_delta_ids(engine, tokenizer);
        let mut active_delta: Vec<_> = engine.delta_store().active_facts().collect();
        active_delta.sort_by_key(|f| f.id);
        for fact in active_delta {
            if arena.num_facts() >= MAX_GRAFT_ARENA_FACTS {
                break;
            }
            if fact.superseded_by.is_some() {
                continue;
            }
            if !is_bitemporal_window_active(fact.valid_from, fact.valid_to, as_of_day) {
                continue;
            }
            let txt = tokenizer.decode(&fact.block.tokens);
            let tier = detect_engine_fact_trust_tier(engine, tokenizer, fact.id, &txt, &l0_delta);
            if tier <= TrustTier::L0Staging || tier < min_trust_tier {
                continue;
            }
            arena.push_fact_tokens(&fact.block.tokens);
        }
    }

    let mut grafted = GraftedDraftTree::empty();
    build_mtp_grafted_draft_tree_into(&arena, &prefix_tokens, &mtp_branches, &cfg, &mut grafted)
        .map_err(|code| format!("mtp graft proposal failed with FFI error code {code}"))?;

    let oracle_accepted = if let Some(ov) = args.get("oracle_tokens") {
        if !matches!(ov, JsonVal::Null) {
            let otoks = parse_u32_array_bounded(ov, "oracle_tokens", 1024)?;
            Some(verify_greedy_grafted_continuation(grafted.nodes(), &otoks))
        } else {
            None
        }
    } else if let Some(otxt) = args.get("oracle_text").and_then(JsonVal::as_str) {
        let otoks = tokenizer.encode_text(otxt);
        Some(verify_greedy_grafted_continuation(grafted.nodes(), &otoks))
    } else {
        None
    };

    let est_acceptance = estimate_grafted_acceptance(&grafted);
    let lo_masks = grafted.causal_mask_lo();
    let hi_masks = grafted.causal_mask_hi();
    let origins = grafted.origins();
    let mut nodes_json = Vec::with_capacity(grafted.len());
    for (idx, n) in grafted.nodes().iter().enumerate() {
        let origin_str = match origins[idx] {
            GRAFT_NODE_ORIGIN_MTP => "mtp",
            GRAFT_NODE_ORIGIN_GRAFTED => "grafted",
            _ => "arena",
        };
        nodes_json.push(obj(vec![
            ("index", JsonVal::UInt(idx as u64)),
            ("token", JsonVal::UInt(n.token as u64)),
            ("parent", JsonVal::Num(n.parent as f64)),
            ("depth", JsonVal::UInt(u64::from(n.depth))),
            ("support_count", JsonVal::UInt(u64::from(n.support_count))),
            (
                "source_fact_ord",
                JsonVal::UInt(u64::from(n.source_fact_ord)),
            ),
            ("origin", JsonVal::Str(origin_str.to_string())),
            (
                "causal_mask_lo_hex",
                JsonVal::Str(format!("0x{:016x}", lo_masks[idx])),
            ),
            (
                "causal_mask_hi_hex",
                JsonVal::Str(format!("0x{:016x}", hi_masks[idx])),
            ),
        ]));
    }

    Ok(obj(vec![
        ("node_count", JsonVal::UInt(grafted.len() as u64)),
        (
            "max_depth_reached",
            JsonVal::UInt(grafted.max_depth_reached() as u64),
        ),
        (
            "arena_facts_indexed",
            JsonVal::UInt(arena.num_facts() as u64),
        ),
        (
            "arena_matched_suffix_len",
            JsonVal::UInt(grafted.arena_matched_suffix_len() as u64),
        ),
        ("mtp_branch_count", JsonVal::UInt(mtp_branches.len() as u64)),
        (
            "mtp_seed_nodes",
            JsonVal::UInt(grafted.mtp_seed_nodes() as u64),
        ),
        (
            "grafted_lookahead_nodes",
            JsonVal::UInt(grafted.grafted_lookahead_nodes() as u64),
        ),
        (
            "estimated_acceptance_tokens",
            JsonVal::Num(est_acceptance),
        ),
        (
            "oracle_accepted_tokens",
            match oracle_accepted {
                Some(a) => JsonVal::UInt(a as u64),
                None => JsonVal::Null,
            },
        ),
        ("nodes", JsonVal::Arr(nodes_json)),
    ]))
}
