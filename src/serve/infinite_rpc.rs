//! Phase 21 (`#163`): Zero-dependency MCP / JSON-RPC 2.0 Infinite Context & MTP Grafting tools.
//!
//! Exposes three hardened JSON-RPC 2.0 / MCP handlers:
//! - `babelea_expand` / `babelea/expand`: isolated sub-task `.bsrc` verbatim span / summary-node
//!   expansion with strict bound-directory path confinement and `.bproof` 4 KiB page Merkle
//!   verification.
//! - `babelea_epoch_compact` / `babelea/epoch_compact`: deterministic 3-tier session epoch
//!   compaction (`Frozen` / `EpochWarm` / `AppendTail`) backed by
//!   [`crate::repack::kv_delta::KvMonotonicSessionLedger`], MUC contradiction & bitemporal
//!   expiration auditing, and fail-closed Biba `L0Staging` non-promotion enforcement.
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
    TrustTier, TRUST_MASK_L0_STAGING, TRUST_MASK_VERIFIED_DEFAULT,
};
use crate::overlay::OverlayEngine;
use crate::repack::kv_delta::{
    KvDeltaCandidate, KvDeltaConfig, KvMonotonicSessionLedger,
};
use crate::repack::modal_packer::{
    compute_fact_bloom40_mask, ModalCandidate, TypedVerbatimSkeleton,
};
use crate::serialize::draft_tree::{
    DraftTreeArena, DraftTreeConfig, MAX_DRAFT_BRANCH, MAX_DRAFT_DEPTH, MAX_SUFFIX_TOKENS,
    MIN_SUFFIX_TOKENS,
};
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, HashSet};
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

const MAX_INMEM_SESSION_LEDGERS: usize = 64;

fn in_memory_session_ledgers() -> &'static Mutex<BTreeMap<String, KvMonotonicSessionLedger>> {
    static MAP: OnceLock<Mutex<BTreeMap<String, KvMonotonicSessionLedger>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(BTreeMap::new()))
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
                    "Optional Unix day anchor for bitemporal [valid_from, valid_to) filtering.",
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
// Strict workspace-root path confinement (matching Phase 17 media_rpc.rs)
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
        .is_some_and(|e| e.eq_ignore_ascii_case(expected_ext));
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

fn parse_bool_arg(args: &JsonVal, field: &str, default: bool) -> Result<bool, String> {
    match args.get(field) {
        None | Some(JsonVal::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("invalid '{field}': expected boolean")),
    }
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

fn parse_selector_id(val: &JsonVal, field: &str) -> Result<(Option<u32>, Option<FactId>), String> {
    match val {
        JsonVal::UInt(u) => {
            let dense = u32::try_from(*u).ok();
            Ok((dense, Some(*u)))
        }
        JsonVal::Num(n) if n.is_finite() && n.fract() == 0.0 && *n >= 0.0 => {
            let u = *n as u64;
            Ok((u32::try_from(u).ok(), Some(u)))
        }
        JsonVal::Str(s) => {
            let t = s.trim();
            if t.is_empty() {
                return Err(format!("invalid '{field}': selector must be non-empty"));
            }
            if let Some(rest) = t
                .strip_prefix("dense:")
                .or_else(|| t.strip_prefix("dag:"))
                .or_else(|| t.strip_prefix("node:"))
            {
                let d = rest.parse::<u32>().map_err(|_| {
                    format!("invalid '{field}' '{t}': expected unsigned 32-bit node/dense ID")
                })?;
                return Ok((Some(d), None));
            }
            let digits = t
                .strip_prefix("#s")
                .or_else(|| t.strip_prefix("@s"))
                .unwrap_or(t);
            let id = digits.parse::<u64>().map_err(|_| {
                format!("invalid '{field}' '{t}': expected integer ID, '#s<id>', '@s<id>', or 'dag:<id>'")
            })?;
            Ok((u32::try_from(id).ok(), Some(id)))
        }
        _ => Err(format!(
            "invalid '{field}': expected integer or string identifier"
        )),
    }
}

// ---------------------------------------------------------------------------
// 1. babelea_expand — Isolated sub-task .bsrc span expansion + .bproof verify
// ---------------------------------------------------------------------------

struct ResolvedExpandTarget {
    fact_id: FactId,
    dense_id: Option<u32>,
    byte_start: usize,
    byte_len: usize,
    trust_tier: TrustTier,
}

fn infer_fact_trust_tier(engine: &OverlayEngine, fact_id: FactId) -> TrustTier {
    if let Some((shard_idx, _)) = engine.find_shard_location(fact_id) {
        if let Some(sh) = engine.shards().get(shard_idx) {
            return sh.trust_tier;
        }
    }
    TrustTier::L2Verified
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

fn resolve_expand_target(
    engine: &OverlayEngine,
    pack_opt: Option<&Bpack>,
    tomb_opt: Option<&Tombstone>,
    args: &JsonVal,
    max_bytes_cap: usize,
) -> Result<ResolvedExpandTarget, String> {
    let has_explicit_offset = args
        .get("byte_offset")
        .or_else(|| args.get("byte_start"))
        .is_some_and(|v| !matches!(v, JsonVal::Null));
    let has_explicit_len = args
        .get("byte_len")
        .or_else(|| args.get("byte_end"))
        .is_some_and(|v| !matches!(v, JsonVal::Null));

    if has_explicit_offset || has_explicit_len {
        let start = args
            .get("byte_offset")
            .or_else(|| args.get("byte_start"))
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| {
                "missing or invalid 'byte_offset'/'byte_start' for explicit byte-span expansion"
                    .to_string()
            })?;
        let byte_len = if let Some(len_v) = args.get("byte_len") {
            if matches!(len_v, JsonVal::Null) {
                return Err("field 'byte_len' cannot be null".to_string());
            }
            len_v
                .as_usize()
                .ok_or_else(|| "invalid 'byte_len': expected positive integer".to_string())?
        } else if let Some(end_v) = args.get("byte_end") {
            let end = end_v
                .as_usize()
                .ok_or_else(|| "invalid 'byte_end': expected integer >= byte_start".to_string())?;
            if end <= start {
                return Err(format!(
                    "invalid span: byte_end ({end}) must be > byte_start ({start})"
                ));
            }
            end - start
        } else {
            return Err("missing 'byte_len' (or 'byte_end') for explicit byte-span expansion".to_string());
        };

        if byte_len == 0 {
            return Err("invalid 'byte_len': span length must be >= 1".to_string());
        }
        if byte_len > max_bytes_cap {
            return Err(format!(
                "requested span byte_len {byte_len} exceeds isolated expansion limit of {max_bytes_cap} bytes"
            ));
        }

        let explicit_fid = match args.get("fact_id") {
            Some(v) if !matches!(v, JsonVal::Null) => {
                parse_selector_id(v, "fact_id")?.1.unwrap_or(0)
            }
            _ => 0,
        };
        let tier = if explicit_fid != 0 {
            infer_fact_trust_tier(engine, explicit_fid)
        } else {
            TrustTier::L2Verified
        };
        return Ok(ResolvedExpandTarget {
            fact_id: explicit_fid,
            dense_id: None,
            byte_start: start,
            byte_len,
            trust_tier: tier,
        });
    }

    let pack = pack_opt.ok_or_else(|| {
        "missing target span: provide ('byte_offset' + 'byte_len') or bind/specify a '.bpack' with 'fact_id' / 'fact_dense_id' / 'summary_node_id'".to_string()
    })?;

    let dense_id: u32 = if let Some(dv) = args.get("fact_dense_id") {
        if matches!(dv, JsonVal::Null) {
            return Err("field 'fact_dense_id' cannot be null".to_string());
        }
        let raw = dv
            .as_u64()
            .ok_or_else(|| "invalid 'fact_dense_id': expected unsigned integer".to_string())?;
        let d = u32::try_from(raw)
            .map_err(|_| format!("'fact_dense_id' {raw} exceeds u32 bounds"))?;
        if d >= pack.num_facts() {
            return Err(format!(
                "fact_dense_id {d} out of bounds (pack has {} facts)",
                pack.num_facts()
            ));
        }
        d
    } else if let Some(fv) = args.get("fact_id") {
        if matches!(fv, JsonVal::Null) {
            return Err("field 'fact_id' cannot be null".to_string());
        }
        let (dense_cand, fid_cand) = parse_selector_id(fv, "fact_id")?;
        if let Some(fid) = fid_cand {
            if let Some(found) = pack.find_dense_id(fid) {
                found
            } else if let Some(d) = dense_cand.filter(|&d| d < pack.num_facts()) {
                d
            } else {
                return Err(format!("fact_id {fid} not found in target .bpack"));
            }
        } else if let Some(d) = dense_cand.filter(|&d| d < pack.num_facts()) {
            d
        } else {
            return Err("unable to resolve 'fact_id' in target .bpack".to_string());
        }
    } else if let Some(sv) = args.get("summary_node_id").or_else(|| args.get("node_id")) {
        if matches!(sv, JsonVal::Null) {
            return Err("field 'summary_node_id' cannot be null".to_string());
        }
        let (dense_cand, fid_cand) = parse_selector_id(sv, "summary_node_id")?;
        if let Some(fid) = fid_cand {
            if let Some(found) = pack.find_dense_id(fid) {
                found
            } else if let Some(d) = dense_cand.filter(|&d| d < pack.num_facts()) {
                d
            } else {
                return Err(format!(
                    "summary_node_id {fid} not found in target .bpack"
                ));
            }
        } else if let Some(d) = dense_cand.filter(|&d| d < pack.num_facts()) {
            d
        } else {
            return Err("summary_node_id out of bounds for target .bpack".to_string());
        }
    } else {
        return Err(
            "missing expansion selector: specify 'summary_node_id', 'fact_id', 'fact_dense_id', or ('byte_offset' + 'byte_len')"
                .to_string(),
        );
    };

    let allow_revoked = parse_bool_arg(args, "allow_revoked", false)?;
    let meta = pack.fact_meta_v2(dense_id);
    let fact_id = meta.map_or(dense_id as u64, |m| m.fact_id_hash);
    let is_superseded = meta.is_some_and(|m| m.is_superseded());
    let is_tombstoned = tomb_opt.is_some_and(|t| t.is_dead(dense_id))
        || (engine.find_base_dense_id(fact_id).is_some() && !engine.is_fact_alive(fact_id));
    if (is_superseded || is_tombstoned) && !allow_revoked {
        return Err(format!(
            "refusing expansion of revoked/superseded fact_id {fact_id} (dense_id {dense_id})"
        ));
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
    if byte_len > max_bytes_cap {
        return Err(format!(
            "fact_id {fact_id} .bsrc span length {byte_len} exceeds isolated expansion limit of {max_bytes_cap} bytes"
        ));
    }

    let trust_tier = infer_fact_trust_tier(engine, fact_id);
    Ok(ResolvedExpandTarget {
        fact_id,
        dense_id: Some(dense_id),
        byte_start: start,
        byte_len,
        trust_tier,
    })
}

fn handle_expand_in_root<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    allowed_root: &Path,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let max_bytes_cap = match args.get("max_bytes") {
        None | Some(JsonVal::Null) => MAX_EXPAND_SPAN_BYTES,
        Some(v) => {
            let n = v
                .as_usize()
                .ok_or_else(|| "invalid 'max_bytes': expected positive integer".to_string())?;
            if n == 0 || n > MAX_EXPAND_SPAN_BYTES {
                return Err(format!(
                    "invalid 'max_bytes' {n}: must be in 1..={MAX_EXPAND_SPAN_BYTES}"
                ));
            }
            n
        }
    };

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

    let pack_opt = match &pack_path_opt {
        Some(pp) if pp.is_file() => {
            Some(open_bpack_auto(pp).map_err(|e| format!("failed to open confined .bpack: {e}"))?)
        }
        _ => None,
    };

    let tomb_opt = if let Some(pp) = &pack_path_opt {
        let cand1 = PathBuf::from(format!("{}.btomb", pp.display()));
        let cand2 = pp.with_extension("btomb");
        let root_norm = normalize_for_compare(allowed_root)
            .ok_or_else(|| "unable to canonicalize allowed root".to_string())?;
        if cand1.is_file() {
            reject_symlink_in_chain(&cand1, &root_norm, "tombstone")?;
            Some(
                Tombstone::load_from_path(&cand1)
                    .map_err(|e| format!("failed to load tombstone: {e}"))?,
            )
        } else if cand2.is_file() {
            reject_symlink_in_chain(&cand2, &root_norm, "tombstone")?;
            Some(
                Tombstone::load_from_path(&cand2)
                    .map_err(|e| format!("failed to load tombstone: {e}"))?,
            )
        } else {
            None
        }
    } else {
        None
    };

    let target = resolve_expand_target(
        engine,
        pack_opt.as_ref(),
        tomb_opt.as_ref(),
        args,
        max_bytes_cap,
    )?;

    if target.trust_tier < min_trust_tier {
        return Err(format!(
            "Biba quarantine policy rejected expansion: fact_id {} has trust tier {} below required floor {}",
            target.fact_id,
            target.trust_tier.as_str(),
            min_trust_tier.as_str()
        ));
    }

    let (bsrc_bytes, bsrc_compressed) = load_confined_bsrc_bytes(&bsrc_path)?;
    let span_end = target
        .byte_start
        .checked_add(target.byte_len)
        .ok_or_else(|| "span byte offset overflow".to_string())?;
    if span_end > bsrc_bytes.len() {
        return Err(format!(
            "span ({}..{}) exceeds .bsrc payload length {}",
            target.byte_start,
            span_end,
            bsrc_bytes.len()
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

    let span_slice = &bsrc_bytes[target.byte_start..span_end];
    let span_sha256 = hash256(span_slice);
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

    let excerpt_text = std::str::from_utf8(span_slice)
        .map_err(|_| "target .bsrc span is not valid UTF-8 boundary-aligned text".to_string())?
        .to_string();

    let include_bproof = parse_bool_arg(args, "include_bproof", false)?;
    let has_cert_hex = args
        .get("certificate_hex")
        .is_some_and(|v| !matches!(v, JsonVal::Null));

    let bproof_json = if explicit_bproof_path.is_some() || has_cert_hex || include_bproof {
        let cert = if let Some(cert_hex_val) = args.get("certificate_hex") {
            if matches!(cert_hex_val, JsonVal::Null) {
                return Err("field 'certificate_hex' cannot be null".to_string());
            }
            let s = cert_hex_val
                .as_str()
                .ok_or_else(|| "field 'certificate_hex' must be a string".to_string())?;
            if s.len() > MAX_BPROOF_WIRE_BYTES * 2 {
                return Err("field 'certificate_hex' exceeds maximum size".to_string());
            }
            let raw = hex_decode(s).map_err(|e| format!("invalid 'certificate_hex': {e}"))?;
            BproofCertificate::from_bytes(&raw)
                .map_err(|e| format!("invalid BproofCertificate: {e}"))?
        } else if let Some(bp) = &explicit_bproof_path {
            let raw = std::fs::read(bp)
                .map_err(|e| format!("failed to read confined .bproof: {e}"))?;
            BproofCertificate::from_bytes(&raw)
                .map_err(|e| format!("invalid .bproof certificate: {e}"))?
        } else {
            if target.byte_len > usize::from(u16::MAX) {
                return Err(format!(
                    "span byte_len {} exceeds BproofCertificate u16::MAX (65535) descriptor limit",
                    target.byte_len
                ));
            }
            let tree = BsrcMerkleTree::build(&bsrc_bytes);
            let day64 =
                parse_optional_day_arg(args, "as_of_day")?.unwrap_or_else(current_utc_day_safe);
            let as_of_day = i32::try_from(day64)
                .map_err(|_| format!("'as_of_day' {day64} exceeds i32 bounds"))?;
            let span_tier_u8 = trust_tier_to_bproof_u8(target.trust_tier);
            BproofCertificate::issue(
                &tree,
                BproofIssueParams {
                    manifest_gen: engine.manifest_generation(),
                    as_of_day,
                    modality: 0,
                    conformal_alpha_q8: 13,
                    min_trust_tier: span_tier_u8.min(TRUST_TIER_L1_CORROBORATED),
                    unsat_checked: true,
                },
                &[BproofSpanInput {
                    fact_id: target.fact_id,
                    byte_start: target.byte_start,
                    byte_len: target.byte_len,
                    trust_tier: span_tier_u8,
                }],
            )
            .map_err(|e| format!("failed to issue .bproof certificate: {e}"))?
        };

        let mut revoked_ids = Vec::new();
        if let Some(pack) = &pack_opt {
            for sp in &cert.spans {
                if let Some(d) = pack.find_dense_id(sp.fact_id) {
                    let dead = pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
                        || tomb_opt.as_ref().is_some_and(|t| t.is_dead(d));
                    if dead {
                        revoked_ids.push(sp.fact_id);
                    }
                }
            }
        }
        let expected_spans: Vec<(FactId, u32, u16)> =
            if (explicit_bproof_path.is_some() || has_cert_hex)
                && target.byte_len <= usize::from(u16::MAX)
                && u32::try_from(target.byte_start).is_ok()
                && (target.fact_id != 0 || cert.spans.len() == 1)
            {
                let expected_fid = if target.fact_id != 0 {
                    target.fact_id
                } else {
                    cert.spans[0].fact_id
                };
                vec![(
                    expected_fid,
                    target.byte_start as u32,
                    target.byte_len as u16,
                )]
            } else {
                Vec::new()
            };

        let verify_ctx = BproofVerifyContext {
            expected_merkle_root: None,
            expected_commitment_digest: None,
            expected_manifest_gen: None,
            required_as_of_day: None,
            required_min_trust_tier: trust_tier_to_bproof_u8(min_trust_tier),
            require_unsat_checked: false,
            max_conformal_alpha_q8: None,
            engine: None,
            revoked_fact_ids: &revoked_ids,
            live_trust_tiers: &[],
            expected_fact_spans: &expected_spans,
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

        let cert_raw = cert.to_bytes();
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

    Ok(obj(vec![
        ("isolated_subtask", JsonVal::Bool(true)),
        ("fact_id", JsonVal::Str(target.fact_id.to_string())),
        (
            "fact_dense_id",
            match target.dense_id {
                Some(d) => JsonVal::UInt(d as u64),
                None => JsonVal::Null,
            },
        ),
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
        ("byte_offset", JsonVal::UInt(target.byte_start as u64)),
        ("byte_len", JsonVal::UInt(target.byte_len as u64)),
        ("token_count", JsonVal::UInt(token_count as u64)),
        (
            "trust_tier",
            JsonVal::Str(target.trust_tier.as_str().to_string()),
        ),
        ("span_sha256_hex", JsonVal::Str(hex_encode_32(&span_sha256))),
        (
            "bsrc_merkle_root_hex",
            JsonVal::Str(hex_encode_32(&merkle_root)),
        ),
        ("text", JsonVal::Str(excerpt_text)),
        ("bproof", bproof_json),
    ]))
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
    relevance: f64,
}

fn split_statement_subject_value(statement: &str, fallback_idx: usize) -> (String, String, String) {
    let trimmed = statement.trim().trim_end_matches('.');
    for sep in [" is ", " = ", ": ", " -> ", " has ", " uses "] {
        if let Some((lhs, rhs)) = trimmed.split_once(sep) {
            let subj = lhs.trim();
            let val = rhs.trim();
            if !subj.is_empty() && !val.is_empty() {
                return (
                    subj.chars().take(32).collect(),
                    "state".to_string(),
                    val.chars().take(32).collect(),
                );
            }
        }
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() >= 2 {
        (
            words[0].chars().take(24).collect(),
            "fact".to_string(),
            words[words.len() - 1].chars().take(24).collect(),
        )
    } else {
        (
            format!("item_{fallback_idx}"),
            "fact".to_string(),
            trimmed.chars().take(24).collect(),
        )
    }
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
        let (l0_hits, _) =
            engine.search_with_trust_mask(tokenizer, fact_text, &[], None, TRUST_MASK_L0_STAGING, 64);
        if l0_hits.iter().any(|h| h.fact_id == fact_id) {
            return TrustTier::L0Staging;
        }
        let (ver_hits, _) = engine.search_with_trust_mask(
            tokenizer,
            fact_text,
            &[],
            None,
            TRUST_MASK_VERIFIED_DEFAULT,
            64,
        );
        if ver_hits.iter().any(|h| h.fact_id == fact_id) {
            return TrustTier::L2Verified;
        }
    }
    TrustTier::L2Verified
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

    let explicit_pack_opt = if let Some(pv) = args.get("pack_path") {
        if !matches!(pv, JsonVal::Null) {
            let root = allowed_root.ok_or_else(|| {
                "server is not bound to a workspace root; refusing 'pack_path' filesystem access"
                    .to_string()
            })?;
            let raw = pv
                .as_str()
                .ok_or_else(|| "field 'pack_path' must be a string".to_string())?;
            let p = resolve_confined_infinite_path(root, raw, "pack_path", "bpack")?;
            Some(open_bpack_auto(&p).map_err(|e| format!("failed to open confined .bpack: {e}"))?)
        } else {
            None
        }
    } else {
        None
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

    let turn1_budget = args
        .get("turn1_prefix_budget")
        .and_then(JsonVal::as_usize)
        .unwrap_or(250)
        .clamp(16, 32_768);
    let epoch_warm_budget = args
        .get("epoch_warm_budget")
        .and_then(JsonVal::as_usize)
        .unwrap_or(128)
        .clamp(8, 32_768);
    let delta_budget = args
        .get("delta_budget")
        .and_then(JsonVal::as_usize)
        .unwrap_or(64)
        .clamp(8, 16_384);
    let as_of_day =
        parse_optional_day_arg(args, "as_of_day")?.unwrap_or_else(current_utc_day_safe);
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
                let (_, fid_opt) = parse_selector_id(item, "promote_fact_ids")?;
                let fid = fid_opt.ok_or_else(|| {
                    "invalid 'promote_fact_ids' entry: expected 64-bit FactId".to_string()
                })?;
                requested_promotions.insert(fid);
            }
        }
    }

    let mut l0_ids_cache = HashSet::new();
    for sh in engine.shards() {
        if sh.trust_tier <= TrustTier::L0Staging {
            for d in 0..sh.bpack.num_facts() {
                if let Some(m) = sh.bpack.fact_meta_v2(d) {
                    l0_ids_cache.insert(m.fact_id_hash);
                }
            }
        }
    }
    let mut sorted_delta: Vec<_> = engine.delta_store().all_facts().collect();
    sorted_delta.sort_by_key(|f| f.id);
    for fact in &sorted_delta {
        if fact.superseded_by.is_none() {
            let txt = tokenizer.decode(&fact.block.tokens);
            let (l0_hits, _) =
                engine.search_with_trust_mask(tokenizer, &txt, &[], None, TRUST_MASK_L0_STAGING, 64);
            if l0_hits.iter().any(|h| h.fact_id == fact.id) {
                l0_ids_cache.insert(fact.id);
            }
        }
    }

    let mut raw_items: Vec<RawEpochItem> = Vec::new();

    if let Some(cands_val) = args.get("candidates") {
        if !matches!(cands_val, JsonVal::Null) {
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
                        parse_selector_id(v, "candidates.fact_id")?
                            .1
                            .unwrap_or((idx + 1) as u64)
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
                let (def_s, def_a, def_v) = split_statement_subject_value(&text, idx);
                let subject = c
                    .get("subject")
                    .and_then(JsonVal::as_str)
                    .map(str::to_string)
                    .unwrap_or(def_s);
                let attribute_key = c
                    .get("attribute_key")
                    .and_then(JsonVal::as_str)
                    .map(str::to_string)
                    .unwrap_or(def_a);
                let value = c
                    .get("value")
                    .and_then(JsonVal::as_str)
                    .map(str::to_string)
                    .unwrap_or(def_v);
                let valid_from_day = parse_optional_day_arg(c, "valid_from_day")?;
                let valid_to_day = parse_optional_day_arg(c, "valid_to_day")?;
                let is_dead = parse_bool_arg(c, "superseded", false)?;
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
                    relevance: rel,
                });
            }
        }
    }

    if raw_items.is_empty() {
        if let Some(pack) = &explicit_pack_opt {
            for d in 0..pack.num_facts().min(MAX_EPOCH_CANDIDATES as u32) {
                let toks = pack.fact_tokens(d);
                let text = tokenizer.decode(&toks);
                let meta2 = pack.fact_meta_v2(d);
                let meta1 = pack.fact_meta(d);
                let fid = meta2.map_or(d as u64, |m| m.fact_id_hash);
                let is_dead = meta2.is_some_and(|m| m.is_superseded());
                let vf = meta1.and_then(|m| m.valid_from_day());
                let vt = meta1.and_then(|m| m.valid_to_day());
                let (s, a, v) = split_statement_subject_value(&text, d as usize);
                raw_items.push(RawEpochItem {
                    fact_id: fid,
                    dense_id: d,
                    text,
                    trust_tier: TrustTier::L2Verified,
                    subject: s,
                    attribute_key: a,
                    value: v,
                    valid_from_day: vf,
                    valid_to_day: vt,
                    is_superseded_or_dead: is_dead,
                    promote_requested: requested_promotions.contains(&fid),
                    relevance: 1.0,
                });
            }
        } else {
            let mut rank_scores: BTreeMap<FactId, f64> = BTreeMap::new();
            if !focus_query.trim().is_empty() {
                let (hits, _) = engine.search(tokenizer, &focus_query, &[], None, 64);
                for h in hits {
                    rank_scores.insert(h.fact_id, h.score.max(0.1) + 1.0);
                }
            }
            let mut seq_dense = 0u32;
            for sh in engine.shards() {
                let tier = sh.trust_tier;
                for d in 0..sh.bpack.num_facts() {
                    if raw_items.len() >= MAX_EPOCH_CANDIDATES {
                        break;
                    }
                    let toks = sh.bpack.fact_tokens(d);
                    let text = tokenizer.decode(&toks);
                    let meta2 = sh.bpack.fact_meta_v2(d);
                    let meta1 = sh.bpack.fact_meta(d);
                    let fid = meta2.map_or(d as u64, |m| m.fact_id_hash);
                    let is_dead =
                        sh.tombstone.is_dead(d) || meta2.is_some_and(|m| m.is_superseded());
                    let vf = meta1.and_then(|m| m.valid_from_day());
                    let vt = meta1.and_then(|m| m.valid_to_day());
                    let (s, a, v) = split_statement_subject_value(&text, seq_dense as usize);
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
                        relevance: rel,
                    });
                    seq_dense += 1;
                }
            }
            for fact in &sorted_delta {
                if raw_items.len() >= MAX_EPOCH_CANDIDATES {
                    break;
                }
                let text = tokenizer.decode(&fact.block.tokens);
                let tier = detect_engine_fact_trust_tier(
                    engine,
                    tokenizer,
                    fact.id,
                    &text,
                    &l0_ids_cache,
                );
                let is_dead = fact.superseded_by.is_some();
                let (s, a, v) = split_statement_subject_value(&text, seq_dense as usize);
                let rel = rank_scores.get(&fact.id).copied().unwrap_or(1.0);
                raw_items.push(RawEpochItem {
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
                    relevance: rel,
                });
                seq_dense += 1;
            }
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
        let before_start = item.valid_from_day.is_some_and(|vf| as_of_day < vf);
        let after_end = item.valid_to_day.is_some_and(|vt| as_of_day >= vt);
        if before_start || after_end {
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
            supersedes_fact_id: None,
        };
        verified_candidates.push(KvDeltaCandidate::from_modal(&modal, 1));
        verified_modals.push(modal);
    }

    let cache_key = session_ledger_cache_key(engine, &session_id);
    let mut working_ledger = if let Some(lp) = &ledger_path_opt {
        if lp.is_file() {
            let raw = std::fs::read(lp)
                .map_err(|e| format!("failed to read confined .bkvl ledger: {e}"))?;
            KvMonotonicSessionLedger::decode(&raw)
                .map_err(|e| format!("invalid .bkvl ledger: {e}"))?
        } else {
            KvMonotonicSessionLedger::new()
        }
    } else {
        let guard = in_memory_session_ledgers()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.get(&cache_key).cloned().unwrap_or_default()
    };
    let ledger: &mut KvMonotonicSessionLedger = &mut working_ledger;

    let pre_prefix_snapshot = ledger.pinned_prefix_bytes.clone();
    let had_prior_prefix = ledger.turn_count > 0;

    let kv_cfg = KvDeltaConfig {
        turn1_prefix_budget: turn1_budget,
        delta_budget,
        ..KvDeltaConfig::default()
    };

    let (prefix_byte_identical, tail_delta_text, tail_delta_tokens, suppressed_dup_tokens) =
        if action == "status" {
            (
                true,
                String::new(),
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
                ledger.total_suppressed_duplicate_tokens,
            )
        };

    if action != "status" {
        if let Some(lp) = &ledger_path_opt {
            ledger
                .save_atomic(lp)
                .map_err(|e| format!("failed to persist confined .bkvl ledger: {e}"))?;
        } else {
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
    let mut warm_lines: Vec<String> = Vec::new();
    let mut warm_tokens = 0usize;
    for m in &verified_modals {
        let sk = TypedVerbatimSkeleton::from_candidate_with_tokenizer(m, tokenizer);
        let sep_cost = usize::from(!warm_lines.is_empty());
        if warm_tokens + sep_cost + sk.token_cost > epoch_warm_budget {
            continue;
        }
        warm_tokens += sep_cost + sk.token_cost;
        warm_lines.push(sk.rendered);
    }
    let epoch_warm_text = warm_lines.join("\n");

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
    let explicit_pack_opt = if let Some(pv) = args.get("pack_path") {
        if !matches!(pv, JsonVal::Null) {
            let root = allowed_root.ok_or_else(|| {
                "server is not bound to a workspace root; refusing 'pack_path' filesystem access"
                    .to_string()
            })?;
            let raw = pv
                .as_str()
                .ok_or_else(|| "field 'pack_path' must be a string".to_string())?;
            let p = resolve_confined_infinite_path(root, raw, "pack_path", "bpack")?;
            Some(open_bpack_auto(&p).map_err(|e| format!("failed to open confined .bpack: {e}"))?)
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

    let min_suffix = args
        .get("min_suffix_len")
        .and_then(JsonVal::as_usize)
        .unwrap_or(MIN_SUFFIX_TOKENS)
        .clamp(MIN_SUFFIX_TOKENS, MAX_SUFFIX_TOKENS);
    let max_suffix = args
        .get("max_suffix_len")
        .and_then(JsonVal::as_usize)
        .unwrap_or(MAX_SUFFIX_TOKENS)
        .clamp(min_suffix, MAX_SUFFIX_TOKENS);
    let max_depth = args
        .get("max_depth")
        .and_then(JsonVal::as_usize)
        .unwrap_or(MAX_DRAFT_DEPTH)
        .clamp(1, MAX_DRAFT_DEPTH);
    let max_branch = args
        .get("max_branch")
        .and_then(JsonVal::as_usize)
        .unwrap_or(MAX_DRAFT_BRANCH)
        .clamp(1, MAX_DRAFT_BRANCH);
    let max_nodes = args
        .get("max_nodes")
        .and_then(JsonVal::as_usize)
        .unwrap_or(64)
        .clamp(1, BABELEA_MAX_TREE_NODES);

    let cfg = DraftTreeConfig::default()
        .with_suffix_window(min_suffix, max_suffix)
        .with_max_depth(max_depth)
        .with_max_branch(max_branch)
        .with_max_nodes(max_nodes);

    let mut arena = DraftTreeArena::with_capacity(64, 2048);
    if let Some(extra_val) = args.get("extra_fact_tokens") {
        if let Some(arr) = extra_val.as_arr() {
            for seq_val in arr.iter().take(MAX_GRAFT_ARENA_FACTS) {
                let seq = parse_u32_array_bounded(seq_val, "extra_fact_tokens[]", 4096)?;
                arena.push_fact_tokens(&seq);
            }
        }
    }

    if let Some(pack) = &explicit_pack_opt {
        let mut dense_ids = Vec::new();
        for d in 0..pack.num_facts() {
            if dense_ids.len() >= MAX_GRAFT_ARENA_FACTS {
                break;
            }
            if pack.fact_meta_v2(d).is_some_and(|m| m.is_superseded()) {
                continue;
            }
            dense_ids.push(d);
        }
        arena.extend_from_bpack(pack, &dense_ids);
    } else if let Some(q) = args
        .get("query")
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (hits, _) = engine.search_with_trust_mask(
            tokenizer,
            q,
            &[],
            None,
            TRUST_MASK_VERIFIED_DEFAULT,
            64,
        );
        for h in &hits {
            if arena.num_facts() >= MAX_GRAFT_ARENA_FACTS {
                break;
            }
            let toks = engine.hit_tokens(h);
            if !toks.is_empty() {
                arena.push_fact_tokens(&toks);
            }
        }
    } else {
        for sh in engine.shards() {
            if sh.trust_tier <= TrustTier::L0Staging {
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
                dense_ids.push(d);
            }
            arena.extend_from_bpack(sh.bpack.as_ref(), &dense_ids);
        }
        let mut active_delta: Vec<_> = engine.delta_store().active_facts().collect();
        active_delta.sort_by_key(|f| f.id);
        for fact in active_delta {
            if arena.num_facts() >= MAX_GRAFT_ARENA_FACTS {
                break;
            }
            if fact.superseded_by.is_some() {
                continue;
            }
            let txt = tokenizer.decode(&fact.block.tokens);
            let (l0_hits, _) = engine.search_with_trust_mask(
                tokenizer,
                &txt,
                &[],
                None,
                TRUST_MASK_L0_STAGING,
                32,
            );
            if l0_hits.iter().any(|h| h.fact_id == fact.id) {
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
            ("depth", JsonVal::UInt(n.depth as u64)),
            ("support_count", JsonVal::UInt(n.support_count as u64)),
            ("source_fact_ord", JsonVal::UInt(n.source_fact_ord as u64)),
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
