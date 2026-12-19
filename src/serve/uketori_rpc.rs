//! Phase 22 (`#188 P22-W3a`): Zero-dependency MCP / JSON-RPC 2.0 Uketori RPC tools.
//!
//! Exposes JSON-RPC 2.0 / MCP handlers:
//! - `uketori_prepare` / `babelea/uketori_prepare`
//! - `uketori_admit` / `babelea/uketori_admit`
//! - `uketori_verify_l4` / `babelea/uketori_verify_l4`
//! - `uketori_bench` / `babelea/uketori_bench`
//! - `uketori_precompact` / `babelea/uketori_precompact`

use super::{obj, tool_schema, JsonVal};
use crate::tokenizer::Tokenizer;
use crate::uketori::bench8::run_uketori_falsification_benchmarks;
use crate::uketori::closure_render::{select_and_render_closed, BabeleaTokenizerExactAdapter};
use crate::uketori::context_l4::{verify_context_membership_for_turn, ConversationWindow};
use crate::uketori::crypto_digest::{compute_l2_timings_witness, sha256_hex};
use crate::uketori::factlog::{group_from_revision, AuthoritativeFactLog};
use crate::uketori::receipt_store::{ReceiptStore, MIN_ATTESTATION_KEY_BYTES};
use crate::uketori::types::{
    AssuranceLevel, BudgetSpec, ConsumerAttestation, ContextInvalidationReason, EvidenceCandidate,
    FactEvent, FormatKind, OpKind, Polarity, ReceiptState, RenderRequest, RenderResult,
    RetainedTurn, SelectionPolicy,
};
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

/// Maximum number of facts accepted in a single `uketori_prepare` RPC call.
pub const MAX_UKETORI_PREPARE_FACTS: usize = 512;

/// Environment variable providing the >=16-byte shared HMAC secret for `L3_ADMITTED` verification.
pub const UKETORI_HMAC_KEY_ENV: &str = "BABELEA_UKETORI_HMAC_KEY";

/// Environment variable overriding the directory used for cross-process `PreCompact` epoch markers.
pub const UKETORI_STATE_DIR_ENV: &str = "BABELEA_UKETORI_STATE_DIR";

/// Environment variable pinning a shared workspace root across MCP server and `PreCompact` hooks
/// independently of process or hook subdirectory `cwd`.
pub const UKETORI_WORKSPACE_ENV: &str = "BABELEA_UKETORI_WORKSPACE";

const DEFAULT_UKETORI_BUDGET: usize = 256;
const DEFAULT_UKETORI_SCOPE: &str = "default";
const DEFAULT_UKETORI_SESSION: &str = "default";
const DEFAULT_UKETORI_MODEL_ID: &str = "babelea-local";
const DEFAULT_UKETORI_BACKEND_REV: &str = "p22-w3a";
const DEFAULT_UKETORI_TEMPLATE_DIGEST: &str = "tpl-babelea-uketori-v1";

fn in_process_precompact_epochs() -> &'static Mutex<BTreeMap<String, u64>> {
    static EPOCHS: OnceLock<Mutex<BTreeMap<String, u64>>> = OnceLock::new();
    EPOCHS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[cfg(not(target_arch = "wasm32"))]
fn precompact_state_dir() -> std::path::PathBuf {
    if let Ok(dir) = std::env::var(UKETORI_STATE_DIR_ENV) {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return std::path::PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return std::path::PathBuf::from(trimmed).join(".babelea");
        }
    }
    std::env::temp_dir().join("babelea_uketori")
}

#[cfg(not(target_arch = "wasm32"))]
fn precompact_marker_path(session_id: &str) -> std::path::PathBuf {
    let digest = sha256_hex(session_id.as_bytes());
    let short = &digest[..16];
    precompact_state_dir().join(format!("uketori_precompact_{short}.epoch"))
}

/// Reads the current monotonic `PreCompact` compaction counter for `session_id`,
/// combining in-process state and cross-process disk notifications.
pub fn current_precompact_epoch(session_id: &str) -> u64 {
    let norm = if session_id.trim().is_empty() {
        DEFAULT_UKETORI_SESSION
    } else {
        session_id.trim()
    };
    let mem_ep = in_process_precompact_epochs()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(norm)
        .copied()
        .unwrap_or(0);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let path = precompact_marker_path(norm);
        let disk_ep = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        mem_ep.max(disk_ep)
    }
    #[cfg(target_arch = "wasm32")]
    {
        mem_ep
    }
}

/// Atomically increments the monotonic `PreCompact` compaction counter for `session_id`
/// in memory and on disk so active MCP servers invalidate `L4_CONTEXT_PRESENT` omission.
pub fn record_precompact_notification(session_id: &str) -> Result<u64, String> {
    let norm = if session_id.trim().is_empty() {
        DEFAULT_UKETORI_SESSION
    } else {
        session_id.trim()
    };

    let next_ep = {
        let current = current_precompact_epoch(norm);
        let next = current.saturating_add(1);
        let mut guard = in_process_precompact_epochs()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(norm.to_string(), next);
        next
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let path = precompact_marker_path(norm);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create precompact state dir: {e}"))?;
        }
        let tmp_path = path.with_extension(format!("tmp.{}", std::process::id()));
        std::fs::write(&tmp_path, format!("{next_ep}\n"))
            .map_err(|e| format!("failed to write precompact marker: {e}"))?;
        std::fs::rename(&tmp_path, &path)
            .map_err(|e| format!("failed to commit precompact marker: {e}"))?;
    }

    Ok(next_ep)
}

fn process_workspace_override() -> &'static Mutex<Option<std::path::PathBuf>> {
    static WS_OVERRIDE: OnceLock<Mutex<Option<std::path::PathBuf>>> = OnceLock::new();
    WS_OVERRIDE.get_or_init(|| Mutex::new(None))
}

fn mcp_client_workspace_root() -> &'static Mutex<Option<std::path::PathBuf>> {
    static MCP_WS: OnceLock<Mutex<Option<std::path::PathBuf>>> = OnceLock::new();
    MCP_WS.get_or_init(|| Mutex::new(None))
}

/// Decodes a `file://` URI (including `%XX` percent-encoding) or plain filesystem path.
pub fn decode_file_uri_or_path(raw: &str) -> Option<std::path::PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let path_part = if let Some(rest) = trimmed.strip_prefix("file://") {
        let rest = rest.strip_prefix("localhost").unwrap_or(rest);
        // Handle Windows `file:///C:/...` vs Unix `file:///work/...`
        let bytes = rest.as_bytes();
        if bytes.len() >= 3
            && bytes[0] == b'/'
            && bytes[1].is_ascii_alphabetic()
            && bytes[2] == b':'
        {
            &rest[1..]
        } else {
            rest
        }
    } else {
        trimmed
    };

    let b = path_part.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hi = (b[i + 1] as char).to_digit(16);
            let lo = (b[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    let decoded = String::from_utf8(out).ok()?;
    if decoded.trim().is_empty() {
        None
    } else {
        Some(std::path::PathBuf::from(decoded))
    }
}

/// Records the workspace root advertised by an MCP client during `initialize` (`rootUri` /
/// `workspaceFolders` / `rootPath`). Explicit `--uketori-workspace` or `$BABELEA_UKETORI_WORKSPACE`
/// overrides still take precedence when present.
pub fn set_mcp_client_workspace_root(uri_or_path: &str) {
    let Some(path) = decode_file_uri_or_path(uri_or_path) else {
        return;
    };
    {
        let mut guard = mcp_client_workspace_root()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(path.clone());
    }
    // Rebind the global session if no higher-priority explicit CLI or env pin is active.
    let has_cli_override = process_workspace_override()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some();
    #[cfg(not(target_arch = "wasm32"))]
    let has_env_override = env_workspace_root().is_some();
    #[cfg(target_arch = "wasm32")]
    let has_env_override = false;

    if !has_cli_override && !has_env_override {
        if let Some(gs) = GLOBAL_SESSION_CELL.get() {
            let mut sess = gs.lock().unwrap_or_else(|e| e.into_inner());
            sess.set_workspace_root(&path);
        }
    }
}

/// Expands leading `~/` and any embedded `$VAR` or `${VAR}` references in a configured workspace path.
/// If the raw (or tilde-expanded) path already exists on disk (e.g. `/work/Cost$Center`), it is
/// returned verbatim before variable expansion so literal `$` characters in real directory names work.
pub fn normalize_configured_workspace_path(raw: &str) -> Option<std::path::PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut working = String::new();
    let rest = if trimmed == "~" {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()?;
        let ht = home.trim();
        if ht.is_empty() {
            return None;
        }
        working.push_str(ht);
        ""
    } else if let Some(after_tilde) = trimmed
        .strip_prefix("~/")
        .or_else(|| trimmed.strip_prefix("~\\"))
    {
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()?;
        let ht = home.trim();
        if ht.is_empty() {
            return None;
        }
        working.push_str(ht.trim_end_matches(['/', '\\']));
        working.push(std::path::MAIN_SEPARATOR);
        after_tilde
    } else {
        trimmed
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        let literal_candidate = if working.is_empty() {
            std::path::PathBuf::from(rest)
        } else {
            let mut full = working.clone();
            full.push_str(rest);
            std::path::PathBuf::from(full)
        };
        if literal_candidate.exists() {
            return Some(literal_candidate);
        }
    }

    let bytes = rest.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'$' {
            if i + 1 >= bytes.len() {
                return None;
            }
            if bytes[i + 1] == b'{' {
                let close_rel = rest[i + 2..].find('}')?;
                let expr = rest[i + 2..i + 2 + close_rel].trim();
                if expr.is_empty() {
                    return None;
                }
                let (var_name, fallback_opt) = match expr.split_once(":-") {
                    Some((lhs, rhs)) => (lhs.trim(), Some(rhs)),
                    None => (expr, None),
                };
                if var_name.is_empty() {
                    return None;
                }
                match std::env::var(var_name).ok().filter(|v| !v.trim().is_empty()) {
                    Some(val) => working.push_str(val.trim()),
                    None => {
                        let fb = fallback_opt?;
                        let expanded_fb = normalize_configured_workspace_path(fb)?;
                        working.push_str(&expanded_fb.to_string_lossy());
                    }
                }
                i += 2 + close_rel + 1;
            } else {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_')
                {
                    end += 1;
                }
                if end == start {
                    return None;
                }
                let var_name = &rest[start..end];
                let val = std::env::var(var_name)
                    .ok()
                    .filter(|v| !v.trim().is_empty())?;
                working.push_str(val.trim());
                i = end;
            }
        } else {
            let ch = rest[i..].chars().next()?;
            working.push(ch);
            i += ch.len_utf8();
        }
    }

    let final_trimmed = working.trim();
    if final_trimmed.is_empty() {
        None
    } else {
        Some(std::path::PathBuf::from(final_trimmed))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn workspace_root_registry_marker_path(workspace_key: &str) -> std::path::PathBuf {
    let digest = sha256_hex(workspace_key.as_bytes());
    let short = &digest[..16];
    precompact_state_dir().join(format!("uketori_ws_root_{short}.marker"))
}

#[cfg(not(target_arch = "wasm32"))]
fn register_active_workspace_root(workspace_key: &str) {
    if workspace_key.is_empty() || workspace_key == "/" || workspace_key == "unknown-workspace" {
        return;
    }
    let marker = workspace_root_registry_marker_path(workspace_key);
    if let Some(parent) = marker.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if !marker.exists() {
        let _ = std::fs::write(&marker, workspace_key.as_bytes());
    }
}

#[cfg(target_arch = "wasm32")]
fn register_active_workspace_root(_workspace_key: &str) {}

/// Pins the process-wide workspace root used by `babelea serve --uketori-workspace <DIR>`.
pub fn set_process_workspace_root(dir: &str) {
    let Some(path) = normalize_configured_workspace_path(dir) else {
        return;
    };
    {
        let mut guard = process_workspace_override()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(path.clone());
    }
    if let Some(gs) = GLOBAL_SESSION_CELL.get() {
        let mut sess = gs.lock().unwrap_or_else(|e| e.into_inner());
        sess.set_workspace_root(&path);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn env_workspace_root() -> Option<std::path::PathBuf> {
    for var in [UKETORI_WORKSPACE_ENV, "CLAUDE_PROJECT_DIR"] {
        if let Ok(val) = std::env::var(var) {
            if let Some(p) = normalize_configured_workspace_path(&val) {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn discover_project_root_from_cwd(dir: &std::path::Path) -> std::path::PathBuf {
    let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    // Walk inner-to-outer in a single pass so a nested `.git` / `.claude` boundary stops
    // immediately and never climbs to a parent monorepo's registered workspace marker.
    for anc in canon.ancestors() {
        if anc.join(".git").exists() || anc.join(".claude").exists() {
            return anc.to_path_buf();
        }
        let key = anc.to_string_lossy();
        if key != "/" && workspace_root_registry_marker_path(&key).exists() {
            return anc.to_path_buf();
        }
    }
    canon
}

/// Resolves a deterministic workspace root key independent of subdirectory `cwd` drift:
/// 1. `explicit_workspace` (`--workspace` or `with_hmac_key_in_workspace`),
/// 2. process-wide `--uketori-workspace` override,
/// 3. `$BABELEA_UKETORI_WORKSPACE` or `$CLAUDE_PROJECT_DIR`,
/// 4. nearest `.git` / `.claude` ancestor of `fallback_cwd` (or `std::env::current_dir()`).
pub fn resolve_workspace_precompact_key_with_fallback(
    explicit_workspace: Option<&std::path::Path>,
    fallback_cwd: Option<&std::path::Path>,
) -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(exp) = explicit_workspace {
            let canon = std::fs::canonicalize(exp).unwrap_or_else(|_| exp.to_path_buf());
            return canon.to_string_lossy().into_owned();
        }
        if let Some(proc_ws) = process_workspace_override()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            let canon = std::fs::canonicalize(&proc_ws).unwrap_or(proc_ws);
            return canon.to_string_lossy().into_owned();
        }
        if let Some(env_ws) = env_workspace_root() {
            let canon = std::fs::canonicalize(&env_ws).unwrap_or(env_ws);
            return canon.to_string_lossy().into_owned();
        }
        if let Some(mcp_ws) = mcp_client_workspace_root()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            let canon = std::fs::canonicalize(&mcp_ws).unwrap_or(mcp_ws);
            return canon.to_string_lossy().into_owned();
        }
        let cwd_base = fallback_cwd
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::current_dir().ok());
        if let Some(p) = cwd_base {
            return discover_project_root_from_cwd(&p).to_string_lossy().into_owned();
        }
        String::from("unknown-workspace")
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (explicit_workspace, fallback_cwd);
        String::from("wasm32-workspace")
    }
}

/// Normalizes a workspace directory path into a stable string key for scoping unbound `"default"`
/// MCP sessions and workspace-wide `PreCompact` notifications across shared `~/.babelea` state dirs.
pub fn resolve_workspace_precompact_key(explicit_dir: Option<&std::path::Path>) -> String {
    resolve_workspace_precompact_key_with_fallback(explicit_dir, None)
}

/// Marker key for unbound (`"default"`) MCP calls within `workspace_key`.
pub fn workspace_default_precompact_key(workspace_key: &str) -> String {
    format!("__default_ws__:{workspace_key}")
}

/// Marker key for workspace-wide `PreCompact` notifications within `workspace_key`.
pub fn workspace_all_precompact_key(workspace_key: &str) -> String {
    format!("__all_ws__:{workspace_key}")
}

/// Reads the current `PreCompact` epoch for `session_id` within `workspace_key`.
pub fn current_precompact_epoch_in_workspace(workspace_key: &str, session_id: &str) -> u64 {
    let norm = if session_id.trim().is_empty() {
        DEFAULT_UKETORI_SESSION
    } else {
        session_id.trim()
    };
    if norm == DEFAULT_UKETORI_SESSION {
        current_precompact_epoch(&workspace_default_precompact_key(workspace_key))
    } else {
        current_precompact_epoch(norm)
    }
}

/// Records a `PreCompact` notification for `session_id` scoped to `workspace_key` when
/// `session_id` is `"default"`, or directly on `session_id` when named.
pub fn record_precompact_notification_in_workspace(
    workspace_key: &str,
    session_id: &str,
) -> Result<u64, String> {
    let norm = if session_id.trim().is_empty() {
        DEFAULT_UKETORI_SESSION
    } else {
        session_id.trim()
    };
    if norm == DEFAULT_UKETORI_SESSION {
        record_precompact_notification(&workspace_default_precompact_key(workspace_key))
    } else {
        record_precompact_notification(norm)
    }
}

/// Reads the workspace-wide `PreCompact` compaction counter for `workspace_key`.
pub fn current_workspace_global_precompact_epoch(workspace_key: &str) -> u64 {
    current_precompact_epoch(&workspace_all_precompact_key(workspace_key))
}

/// Increments the workspace-wide `PreCompact` compaction counter for `workspace_key`.
pub fn record_workspace_global_precompact_notification(workspace_key: &str) -> Result<u64, String> {
    record_precompact_notification(&workspace_all_precompact_key(workspace_key))
}

#[derive(Clone)]
struct PreparedRenderEntry {
    session_id: String,
    input_fingerprint: String,
    snapshot_seq: u64,
    scope: String,
    rendered: RenderResult,
}

struct ParsedRpcFact {
    fact_id: String,
    entity: String,
    attribute: String,
    value: String,
    unit: String,
    exception: String,
    scope: String,
}

/// Stateful Uketori JSON-RPC / MCP session engine supporting both isolated unit/E2E
/// sessions and the process-wide MCP server singleton.
pub struct UketoriRpcSession {
    workspace_key: String,
    fact_log: AuthoritativeFactLog,
    receipt_store: ReceiptStore,
    prepared_renders: BTreeMap<(String, u64), PreparedRenderEntry>,
    retained_turns_by_session: BTreeMap<String, Vec<RetainedTurn>>,
    observed_precompact_epochs: BTreeMap<String, (u64, u64)>,
    init_global_precompact_epoch: u64,
    summarized_sessions: BTreeMap<String, bool>,
}

impl Default for UketoriRpcSession {
    fn default() -> Self {
        Self::new_from_env()
    }
}

impl UketoriRpcSession {
    /// Initializes a session using `$BABELEA_UKETORI_HMAC_KEY` when set to `>= 16` bytes,
    /// or an unkeyed `L2`-only `ReceiptStore` otherwise (never embedding a hardcoded L3 secret).
    pub fn new_from_env() -> Self {
        let store = match std::env::var(UKETORI_HMAC_KEY_ENV) {
            Ok(val) if val.len() >= MIN_ATTESTATION_KEY_BYTES => {
                ReceiptStore::new(val.into_bytes()).unwrap_or_else(|_| ReceiptStore::new_unkeyed_l2())
            }
            _ => ReceiptStore::new_unkeyed_l2(),
        };
        Self::from_store(store)
    }

    /// Initializes a keyed session capable of verifying `L3_ADMITTED` HMAC-SHA256 witnesses.
    pub fn with_hmac_key(hmac_key: Vec<u8>) -> Result<Self, &'static str> {
        let store = ReceiptStore::new(hmac_key)?;
        Ok(Self::from_store_and_workspace(
            store,
            resolve_workspace_precompact_key(None),
        ))
    }

    /// Initializes a keyed session bound to an explicit `workspace_dir` (for multi-workspace isolation).
    pub fn with_hmac_key_in_workspace(
        hmac_key: Vec<u8>,
        workspace_dir: &std::path::Path,
    ) -> Result<Self, &'static str> {
        let store = ReceiptStore::new(hmac_key)?;
        Ok(Self::from_store_and_workspace(
            store,
            resolve_workspace_precompact_key(Some(workspace_dir)),
        ))
    }

    /// Initializes an unkeyed session restricted to `prepare` and `L2_TIMINGS_OBSERVED`.
    pub fn new_unkeyed_l2() -> Self {
        Self::from_store_and_workspace(
            ReceiptStore::new_unkeyed_l2(),
            resolve_workspace_precompact_key(None),
        )
    }

    fn from_store(receipt_store: ReceiptStore) -> Self {
        Self::from_store_and_workspace(receipt_store, resolve_workspace_precompact_key(None))
    }

    /// Rebinds this session's workspace root key and refreshes baseline `PreCompact` epoch markers.
    pub fn set_workspace_root(&mut self, workspace_dir: &std::path::Path) {
        let ws_key = resolve_workspace_precompact_key_with_fallback(Some(workspace_dir), None);
        register_active_workspace_root(&ws_key);
        let base_ep = current_precompact_epoch_in_workspace(&ws_key, DEFAULT_UKETORI_SESSION);
        let global_ep = current_workspace_global_precompact_epoch(&ws_key);
        self.workspace_key = ws_key;
        self.init_global_precompact_epoch = global_ep;
        self.observed_precompact_epochs
            .insert(String::from(DEFAULT_UKETORI_SESSION), (base_ep, global_ep));
    }

    fn from_store_and_workspace(receipt_store: ReceiptStore, workspace_key: String) -> Self {
        register_active_workspace_root(&workspace_key);
        let base_ep = current_precompact_epoch_in_workspace(&workspace_key, DEFAULT_UKETORI_SESSION);
        let global_ep = current_workspace_global_precompact_epoch(&workspace_key);
        let mut observed = BTreeMap::new();
        observed.insert(String::from(DEFAULT_UKETORI_SESSION), (base_ep, global_ep));
        Self {
            workspace_key,
            fact_log: AuthoritativeFactLog::new(),
            receipt_store,
            prepared_renders: BTreeMap::new(),
            retained_turns_by_session: BTreeMap::new(),
            observed_precompact_epochs: observed,
            init_global_precompact_epoch: global_ep,
            summarized_sessions: BTreeMap::new(),
        }
    }

    fn sync_session_precompact(&mut self, session_id: &str) {
        let live_sess_ep = current_precompact_epoch_in_workspace(&self.workspace_key, session_id);
        let live_global_ep = current_workspace_global_precompact_epoch(&self.workspace_key);
        let init_global = self.init_global_precompact_epoch;
        let seen = self
            .observed_precompact_epochs
            .entry(session_id.to_string())
            .or_insert((live_sess_ep, init_global));
        if live_sess_ep > seen.0 || live_global_ep > seen.1 {
            *seen = (live_sess_ep, live_global_ep);
            if let Some(turns) = self.retained_turns_by_session.get_mut(session_id) {
                for rt in turns.iter_mut() {
                    rt.summarized = true;
                }
            }
            self.summarized_sessions.insert(session_id.to_string(), true);
        }
    }

    /// Dispatches a Phase 22 Uketori tool call against this session, returning `None`
    /// when `name` is not a Uketori method.
    pub fn dispatch<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        name: &str,
        args: &JsonVal,
    ) -> Option<Result<JsonVal, String>> {
        match name {
            "uketori_prepare" | "babelea/uketori_prepare" => {
                Some(self.handle_prepare(tokenizer, args))
            }
            "uketori_admit" | "babelea/uketori_admit" => Some(self.handle_admit(args)),
            "uketori_verify_l4" | "babelea/uketori_verify_l4" => Some(self.handle_verify_l4(args)),
            "uketori_precompact" | "babelea/uketori_precompact" => {
                Some(self.handle_precompact(args))
            }
            "uketori_bench" | "babelea/uketori_bench" => Some(handle_uketori_bench()),
            _ => None,
        }
    }

    fn handle_precompact(&mut self, args: &JsonVal) -> Result<JsonVal, String> {
        let explicit_sid = args
            .get("session_id")
            .and_then(JsonVal::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let ws_key = self.workspace_key.clone();
        let (reported_sid, epoch) = match explicit_sid {
            Some(sid) => {
                let ep = record_precompact_notification_in_workspace(&ws_key, sid)?;
                self.sync_session_precompact(sid);
                (sid.to_string(), ep)
            }
            None => {
                let ep = record_workspace_global_precompact_notification(&ws_key)?;
                let known_sessions: Vec<String> =
                    self.retained_turns_by_session.keys().cloned().collect();
                for sid in known_sessions {
                    self.sync_session_precompact(&sid);
                }
                self.sync_session_precompact(DEFAULT_UKETORI_SESSION);
                (String::from("*"), ep)
            }
        };
        Ok(obj(vec![
            ("event", JsonVal::Str(String::from("precompact_notify"))),
            ("session_id", JsonVal::Str(reported_sid)),
            ("precompact_epoch", JsonVal::UInt(epoch)),
            ("l4_omission_invalidated", JsonVal::Bool(true)),
        ]))
    }

    fn handle_prepare<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        args: &JsonVal,
    ) -> Result<JsonVal, String> {
        let session_id = extract_session_id(args);
        self.sync_session_precompact(session_id);

        let request_id = args
            .get("request_id")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing non-empty string field 'request_id'".to_string())?;
        let query = args
            .get("query")
            .and_then(JsonVal::as_str)
            .ok_or_else(|| "missing string field 'query'".to_string())?;
        let facts_arr = args
            .get("facts")
            .and_then(JsonVal::as_arr)
            .ok_or_else(|| "missing array field 'facts'".to_string())?;
        if facts_arr.len() > MAX_UKETORI_PREPARE_FACTS {
            return Err(format!(
                "facts count {} exceeds maximum {}",
                facts_arr.len(),
                MAX_UKETORI_PREPARE_FACTS
            ));
        }
        let budget_tokens = args
            .get("budget")
            .and_then(JsonVal::as_usize)
            .unwrap_or(DEFAULT_UKETORI_BUDGET);
        let attempt = args.get("attempt").and_then(JsonVal::as_u64).unwrap_or(1);
        if attempt == 0 {
            return Err("field 'attempt' must be >= 1".to_string());
        }

        let explicit_top_scope = args
            .get("scope")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty());

        // Pass 1: Determine single uniform scope order-independently across request + all facts.
        let mut explicit_scope: Option<&str> = explicit_top_scope;
        for item in facts_arr {
            if let Some(actual) = item
                .get("scope")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.is_empty())
            {
                match explicit_scope {
                    Some(expected) if expected != actual => {
                        return Err(format!(
                            "mixed scopes in single uketori_prepare request are not allowed ('{expected}' vs '{actual}')"
                        ));
                    }
                    None => explicit_scope = Some(actual),
                    Some(_) => {}
                }
            }
        }
        let prepared_scope = explicit_scope.unwrap_or(DEFAULT_UKETORI_SCOPE).to_string();

        // Pass 2: Validate all facts and apply the resolved uniform scope.
        let mut parsed_facts = Vec::with_capacity(facts_arr.len());
        for (idx, item) in facts_arr.iter().enumerate() {
            let fact_id = item
                .get("fact_id")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("facts[{idx}] missing non-empty 'fact_id'"))?;
            let entity = item
                .get("entity")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("entity")
                .to_string();
            let attribute = item
                .get("attribute")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("value")
                .to_string();
            let value = item
                .get("value")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let unit = item
                .get("unit")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let exception = item
                .get("exception")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();

            parsed_facts.push(ParsedRpcFact {
                fact_id: fact_id.to_string(),
                entity,
                attribute,
                value,
                unit,
                exception,
                scope: prepared_scope.clone(),
            });
        }

        let input_fingerprint = compute_prepare_fingerprint(
            session_id,
            tokenizer.id(),
            tokenizer.is_exact_model_bpe(),
            query,
            budget_tokens,
            &prepared_scope,
            &parsed_facts,
        );

        let key = (request_id.to_string(), attempt);
        if let Some(existing_entry) = self.prepared_renders.get(&key).cloned() {
            if existing_entry.session_id != session_id
                || existing_entry.input_fingerprint != input_fingerprint
            {
                return Err(
                    "receipt_store.prepare failed: ErrConflictingPrepare: attempt already prepared with different session or parameters"
                        .to_string(),
                );
            }
            let ctx_epoch = self.receipt_store.context_epoch();
            let receipt = self
                .receipt_store
                .prepare(
                    &self.fact_log,
                    request_id,
                    attempt,
                    existing_entry.snapshot_seq,
                    0,
                    &existing_entry.scope,
                    ctx_epoch,
                    DEFAULT_UKETORI_MODEL_ID,
                    DEFAULT_UKETORI_BACKEND_REV,
                    &existing_entry.rendered,
                )
                .map_err(|e| format!("receipt_store.prepare failed: {e}"))?;
            return Ok(build_prepare_response(
                request_id,
                attempt,
                &receipt,
                &existing_entry.rendered,
            ));
        }

        // Stage all mutations on isolated clones so any validation, budget, or prepare failure
        // leaves `self.fact_log` and `self.receipt_store` completely unchanged.
        let mut staged_log = self.fact_log.clone();
        let mut staged_store = self.receipt_store.clone();

        let mut candidates = Vec::with_capacity(parsed_facts.len());
        if !parsed_facts.is_empty() {
            let perm_epoch = staged_log.scope_epoch(&prepared_scope);
            let mut batch_events = Vec::with_capacity(parsed_facts.len());
            for pf in parsed_facts {
                let raw_source = format!("{} {} = {} {}", pf.entity, pf.attribute, pf.value, pf.unit);
                let byte_len = raw_source.len() as i64;
                batch_events.push(FactEvent {
                    fact_id: pf.fact_id,
                    op: OpKind::Assert,
                    entity: pf.entity,
                    attribute: pf.attribute,
                    value: pf.value.clone(),
                    canonical_decimal: pf.value,
                    unit: pf.unit,
                    polarity: Polarity::Affirmative,
                    exception: pf.exception,
                    byte_span: [0, byte_len],
                    raw_source,
                    scope: pf.scope,
                    permission_epoch: perm_epoch,
                    valid_from: 0,
                    valid_to: 100,
                    ..FactEvent::default()
                });
            }
            let batch_client_id = format!("{request_id}:{attempt}");
            let revs = staged_log
                .append_batch(&batch_client_id, batch_events)
                .map_err(|e| format!("fact_log append_batch failed: {e}"))?;
            for rev in &revs {
                candidates.push(EvidenceCandidate {
                    group: group_from_revision(rev, false),
                    utility: 1.0,
                    valid_from: 0,
                    critical_edge_anchor: false,
                });
            }
        }

        let adapter = BabeleaTokenizerExactAdapter::new(tokenizer);
        let render_req = RenderRequest {
            system_prompt: String::from("You are a grounded assistant."),
            user_query: query.to_string(),
            format: FormatKind::Adaptive,
            budget: BudgetSpec::tokens(budget_tokens),
            notice: String::new(),
            always_include_notice: false,
        };
        let rendered = select_and_render_closed(
            &adapter,
            &render_req,
            &candidates,
            &SelectionPolicy::default(),
        )
        .map_err(|e| format!("select_and_render_closed failed: {e}"))?;

        let snapshot_seq = staged_log.head_seq();
        let ctx_epoch = staged_store.context_epoch();
        let receipt = staged_store
            .prepare(
                &staged_log,
                request_id,
                attempt,
                snapshot_seq,
                0,
                &prepared_scope,
                ctx_epoch,
                DEFAULT_UKETORI_MODEL_ID,
                DEFAULT_UKETORI_BACKEND_REV,
                &rendered,
            )
            .map_err(|e| format!("receipt_store.prepare failed: {e}"))?;

        // Commit atomic transaction.
        self.fact_log = staged_log;
        self.receipt_store = staged_store;
        self.prepared_renders.insert(
            key,
            PreparedRenderEntry {
                session_id: session_id.to_string(),
                input_fingerprint,
                snapshot_seq,
                scope: prepared_scope,
                rendered: rendered.clone(),
            },
        );

        Ok(build_prepare_response(request_id, attempt, &receipt, &rendered))
    }

    fn handle_admit(&mut self, args: &JsonVal) -> Result<JsonVal, String> {
        let explicit_session_id = args
            .get("session_id")
            .filter(|v| !matches!(v, JsonVal::Null))
            .map(|_| extract_session_id(args));

        let request_id = args
            .get("request_id")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing non-empty string field 'request_id'".to_string())?;
        let attempt = args.get("attempt").and_then(JsonVal::as_u64).unwrap_or(1);
        if attempt == 0 {
            return Err("field 'attempt' must be >= 1".to_string());
        }

        // Enforce 1-to-1 session binding: if `session_id` was omitted on `uketori_admit`,
        // inherit the session recorded at `uketori_prepare`; if explicitly provided, it must match.
        let prepared_key = (request_id.to_string(), attempt);
        let bound_session_id = match self.prepared_renders.get(&prepared_key) {
            Some(bound_entry) => {
                if let Some(caller_sid) = explicit_session_id {
                    if caller_sid != bound_entry.session_id {
                        return Err(format!(
                            "session_id mismatch for ({request_id}, {attempt}): prepared for '{}', cannot admit into '{caller_sid}'",
                            bound_entry.session_id
                        ));
                    }
                }
                bound_entry.session_id.clone()
            }
            None => {
                return Err(format!(
                    "receipt_store.admit_with_attestation failed: unknown prepared request ({request_id}, {attempt})"
                ));
            }
        };
        let session_id = bound_session_id.as_str();
        self.sync_session_precompact(session_id);
        let adapter_id = args
            .get("adapter_id")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("mcp-consumer");
        let assurance_str = args
            .get("assurance")
            .and_then(JsonVal::as_str)
            .unwrap_or("L3_ADMITTED");
        let assurance = match assurance_str {
            "L2_TIMINGS_OBSERVED" | "L2" => AssuranceLevel::L2TimingsObserved,
            "L3_ADMITTED" | "L3" => AssuranceLevel::L3Admitted,
            other => {
                return Err(format!(
                    "unsupported assurance '{other}': expected L3_ADMITTED or L2_TIMINGS_OBSERVED"
                ));
            }
        };

        let existing_manifest = self
            .receipt_store
            .get(request_id, attempt)
            .map(|r| r.manifest.clone());

        let tokenizer_id = args
            .get("tokenizer_id")
            .and_then(JsonVal::as_str)
            .map(String::from)
            .or_else(|| existing_manifest.as_ref().map(|m| m.tokenizer_id.clone()))
            .unwrap_or_else(|| String::from("babelea-exact"));
        let server_truncated = args
            .get("server_truncated")
            .and_then(JsonVal::as_bool)
            .unwrap_or(false);
        let permission_epoch = args
            .get("permission_epoch")
            .and_then(JsonVal::as_u64)
            .or_else(|| existing_manifest.as_ref().map(|m| m.permission_epoch))
            .unwrap_or(1);
        let context_epoch = args
            .get("context_epoch")
            .and_then(JsonVal::as_u64)
            .or_else(|| existing_manifest.as_ref().map(|m| m.context_epoch))
            .unwrap_or(1);

        let attestation = match assurance {
            AssuranceLevel::L3Admitted => {
                // Never self-sign or backfill consumer-attested payload fields for L3_ADMITTED.
                let witness_digest = args
                    .get("witness_digest")
                    .and_then(JsonVal::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "missing required non-empty 'witness_digest' for L3_ADMITTED".to_string()
                    })?;
                let accepted_token_digest = args
                    .get("accepted_token_digest")
                    .and_then(JsonVal::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "missing required non-empty 'accepted_token_digest' for L3_ADMITTED"
                            .to_string()
                    })?;
                let accepted_token_count = args
                    .get("accepted_token_count")
                    .and_then(JsonVal::as_usize)
                    .ok_or_else(|| {
                        "missing required integer 'accepted_token_count' for L3_ADMITTED"
                            .to_string()
                    })?;
                let accepted_byte_len = args
                    .get("accepted_byte_len")
                    .and_then(JsonVal::as_usize)
                    .ok_or_else(|| {
                        "missing required integer 'accepted_byte_len' for L3_ADMITTED".to_string()
                    })?;

                ConsumerAttestation {
                    adapter_id: adapter_id.to_string(),
                    request_id: request_id.to_string(),
                    attempt,
                    assurance,
                    tokenizer_id,
                    accepted_token_digest: accepted_token_digest.to_string(),
                    accepted_token_count,
                    accepted_byte_len,
                    server_truncated,
                    permission_epoch,
                    context_epoch,
                    witness_digest: witness_digest.to_string(),
                }
            }
            AssuranceLevel::L2TimingsObserved => {
                // Preserve exact L2 fields (`LlamaCppStandardAdapter` signs empty token digest and byte_len 0).
                let accepted_token_count = args
                    .get("accepted_token_count")
                    .and_then(JsonVal::as_usize)
                    .ok_or_else(|| {
                        "missing required integer 'accepted_token_count' for L2_TIMINGS_OBSERVED"
                            .to_string()
                    })?;
                let accepted_token_digest = args
                    .get("accepted_token_digest")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("")
                    .to_string();
                let accepted_byte_len = args
                    .get("accepted_byte_len")
                    .and_then(JsonVal::as_usize)
                    .unwrap_or(0);
                let explicit_witness = args
                    .get("witness_digest")
                    .and_then(JsonVal::as_str)
                    .filter(|s| !s.is_empty());

                let mut att = ConsumerAttestation {
                    adapter_id: adapter_id.to_string(),
                    request_id: request_id.to_string(),
                    attempt,
                    assurance,
                    tokenizer_id,
                    accepted_token_digest,
                    accepted_token_count,
                    accepted_byte_len,
                    server_truncated,
                    permission_epoch,
                    context_epoch,
                    witness_digest: explicit_witness.unwrap_or("").to_string(),
                };
                if explicit_witness.is_none() {
                    att.witness_digest = compute_l2_timings_witness(&att);
                }
                att
            }
            _ => unreachable!(),
        };

        let require_l3 = assurance == AssuranceLevel::L3Admitted;
        let receipt = self
            .receipt_store
            .admit_with_attestation(&self.fact_log, &attestation, require_l3)
            .map_err(|e| format!("receipt_store.admit_with_attestation failed: {e}"))?;

        // Track both L3 `Admitted` and L2 `UnverifiedSent` turns in the conversation window so L2
        // turns consume sliding-window tokens and evict older L3 facts (while `context_l4` refuses
        // `UnverifiedSent` receipts as L4 proof sources).
        if receipt.state == ReceiptState::Admitted || receipt.state == ReceiptState::UnverifiedSent
        {
            let turns = self
                .retained_turns_by_session
                .entry(session_id.to_string())
                .or_default();
            let existing_pos = turns
                .iter()
                .position(|rt| rt.request_id == request_id && rt.attempt == attempt);

            let (payload, token_ids) = if receipt.state == ReceiptState::Admitted {
                if let Some(entry) = self.prepared_renders.get(&(request_id.to_string(), attempt)) {
                    (
                        entry.rendered.final_prompt.clone(),
                        entry.rendered.tokenization.ids.clone(),
                    )
                } else {
                    (String::new(), vec![0u32; attestation.accepted_token_count])
                }
            } else {
                (String::new(), vec![0u32; attestation.accepted_token_count])
            };

            match existing_pos {
                Some(pos) => {
                    if receipt.state == ReceiptState::Admitted {
                        turns[pos].payload = payload;
                        turns[pos].token_ids = token_ids;
                    }
                }
                None => {
                    let next_turn = turns.len() + 1;
                    turns.push(RetainedTurn {
                        turn_number: next_turn,
                        request_id: request_id.to_string(),
                        attempt,
                        payload,
                        token_ids,
                        template_digest: String::from(DEFAULT_UKETORI_TEMPLATE_DIGEST),
                        summarized: false,
                    });
                }
            }
        }

        Ok(obj(vec![
            ("request_id", JsonVal::Str(receipt.manifest.request_id)),
            ("attempt", JsonVal::UInt(receipt.manifest.attempt)),
            ("state", JsonVal::Str(receipt.state.as_str().to_string())),
            (
                "assurance",
                JsonVal::Str(receipt.assurance.as_str().to_string()),
            ),
            (
                "admitted_count",
                JsonVal::UInt(receipt.admitted_facts.len() as u64),
            ),
            (
                "duplicate_ack_count",
                JsonVal::UInt(receipt.duplicate_ack_count as u64),
            ),
            (
                "invalidation_reason",
                JsonVal::Str(receipt.invalidation_reason),
            ),
        ]))
    }

    fn handle_verify_l4(&mut self, args: &JsonVal) -> Result<JsonVal, String> {
        let session_id = extract_session_id(args);
        self.sync_session_precompact(session_id);

        let fact_id = args
            .get("fact_id")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing non-empty string field 'fact_id'".to_string())?;
        let rev_digest = args
            .get("rev_digest")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "missing non-empty string field 'rev_digest'".to_string())?;
        let proposed_turn_tokens = args
            .get("proposed_turn_tokens")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| "missing integer field 'proposed_turn_tokens'".to_string())?;
        let window_limit_tokens = args
            .get("window_limit_tokens")
            .and_then(JsonVal::as_usize)
            .ok_or_else(|| "missing integer field 'window_limit_tokens'".to_string())?;
        let scope = args
            .get("scope")
            .and_then(JsonVal::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or(DEFAULT_UKETORI_SCOPE);

        let perm_epoch = self.fact_log.scope_epoch(scope);
        let mut window = ConversationWindow::new(
            scope,
            DEFAULT_UKETORI_MODEL_ID,
            DEFAULT_UKETORI_BACKEND_REV,
            DEFAULT_UKETORI_TEMPLATE_DIGEST,
            perm_epoch,
            window_limit_tokens,
        );
        window.context_epoch = self.receipt_store.context_epoch();
        if self
            .summarized_sessions
            .get(session_id)
            .copied()
            .unwrap_or(false)
        {
            window.last_transition_reason = ContextInvalidationReason::HistorySummarization;
        }
        if let Some(turns) = self.retained_turns_by_session.get(session_id) {
            for rt in turns {
                window.append_admitted_turn(rt.clone());
            }
        }

        let proof = verify_context_membership_for_turn(
            &self.receipt_store,
            &self.fact_log,
            0,
            &window,
            fact_id,
            rev_digest,
            proposed_turn_tokens,
        );

        Ok(obj(vec![
            ("fact_id", JsonVal::Str(proof.fact_id)),
            ("rev_digest", JsonVal::Str(proof.rev_digest)),
            ("present", JsonVal::Bool(proof.present)),
            (
                "assurance",
                JsonVal::Str(proof.assurance.as_str().to_string()),
            ),
            (
                "reason",
                JsonVal::Str(proof.reason.as_str().to_string()),
            ),
            (
                "source_request_id",
                JsonVal::Str(proof.source_request_id),
            ),
            ("must_resupply_full", JsonVal::Bool(proof.must_resupply_full)),
        ]))
    }
}

fn extract_session_id(args: &JsonVal) -> &str {
    args.get("session_id")
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_UKETORI_SESSION)
}

fn compute_prepare_fingerprint(
    session_id: &str,
    tokenizer_id: &str,
    tokenizer_exact: bool,
    query: &str,
    budget: usize,
    scope: &str,
    facts: &[ParsedRpcFact],
) -> String {
    let mut buf = Vec::with_capacity(128 + facts.len() * 96);
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u32).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(b"uketori:rpc-prepare:v1\0");
    push_str(&mut buf, session_id);
    push_str(&mut buf, tokenizer_id);
    buf.push(u8::from(tokenizer_exact));
    push_str(&mut buf, query);
    buf.extend_from_slice(&(budget as u64).to_le_bytes());
    push_str(&mut buf, scope);
    buf.extend_from_slice(&(facts.len() as u32).to_le_bytes());
    for f in facts {
        push_str(&mut buf, &f.fact_id);
        push_str(&mut buf, &f.entity);
        push_str(&mut buf, &f.attribute);
        push_str(&mut buf, &f.value);
        push_str(&mut buf, &f.unit);
        push_str(&mut buf, &f.exception);
        push_str(&mut buf, &f.scope);
    }
    sha256_hex(&buf)
}

fn build_prepare_response(
    request_id: &str,
    attempt: u64,
    receipt: &crate::uketori::types::DeliveryReceipt,
    rendered: &RenderResult,
) -> JsonVal {
    let admitted_ids: Vec<JsonVal> = rendered
        .admitted_groups
        .iter()
        .map(|g| JsonVal::Str(g.fact_id.clone()))
        .collect();
    let rev_digests: Vec<JsonVal> = rendered
        .admitted_groups
        .iter()
        .map(|g| JsonVal::Str(g.rev_digest.clone()))
        .collect();

    obj(vec![
        ("request_id", JsonVal::Str(request_id.to_string())),
        ("attempt", JsonVal::UInt(attempt)),
        ("scope", JsonVal::Str(receipt.manifest.scope.clone())),
        (
            "manifest_digest",
            JsonVal::Str(receipt.manifest.manifest_digest.clone()),
        ),
        (
            "token_digest",
            JsonVal::Str(rendered.tokenization.complete_token_digest.clone()),
        ),
        ("total_tokens", JsonVal::UInt(rendered.total_tokens as u64)),
        (
            "payload_byte_len",
            JsonVal::UInt(receipt.manifest.payload_byte_len as u64),
        ),
        (
            "tokenizer_id",
            JsonVal::Str(receipt.manifest.tokenizer_id.clone()),
        ),
        (
            "permission_epoch",
            JsonVal::UInt(receipt.manifest.permission_epoch),
        ),
        (
            "context_epoch",
            JsonVal::UInt(receipt.manifest.context_epoch),
        ),
        (
            "assurance",
            JsonVal::Str(receipt.assurance.as_str().to_string()),
        ),
        ("final_prompt", JsonVal::Str(rendered.final_prompt.clone())),
        ("admitted_fact_ids", JsonVal::Arr(admitted_ids)),
        ("rev_digests", JsonVal::Arr(rev_digests)),
    ])
}

static GLOBAL_SESSION_CELL: OnceLock<Mutex<UketoriRpcSession>> = OnceLock::new();

fn global_session() -> &'static Mutex<UketoriRpcSession> {
    GLOBAL_SESSION_CELL.get_or_init(|| Mutex::new(UketoriRpcSession::new_from_env()))
}

/// Return JSON-RPC / MCP tool schemas for the 4 Phase 22 Uketori delivery-assurance tools.
pub fn uketori_tool_schemas() -> Vec<JsonVal> {
    vec![
        tool_schema(
            "uketori_prepare",
            "Transactionally append single-scope authoritative facts, render a closure-preserving prompt, and prepare an immutable Uketori delivery receipt.",
            vec![
                ("request_id", "string", "Unique delivery request identifier."),
                ("query", "string", "User query string."),
                (
                    "facts",
                    "array",
                    "Array of fact objects (max 512, single scope): {fact_id, entity, attribute, value, unit, exception, scope}.",
                ),
                (
                    "budget",
                    "integer",
                    "Optional added evidence token budget (default 256).",
                ),
                (
                    "scope",
                    "string",
                    "Optional uniform scope name (default 'default').",
                ),
                (
                    "session_id",
                    "string",
                    "Optional session identifier for PreCompact L4 tracking.",
                ),
            ],
            &["request_id", "query", "facts"],
        ),
        tool_schema(
            "uketori_admit",
            "Verify a consumer-signed L3 HMAC-SHA256 delivery witness (or record L2 timings) against a prepared Uketori receipt.",
            vec![
                ("request_id", "string", "Prepared request identifier."),
                ("attempt", "integer", "Attempt number (default 1)."),
                ("adapter_id", "string", "Consumer adapter identifier."),
                (
                    "assurance",
                    "string",
                    "Claimed assurance tier: L3_ADMITTED (requires HMAC witness) or L2_TIMINGS_OBSERVED.",
                ),
                ("tokenizer_id", "string", "Consumer tokenizer identifier."),
                (
                    "accepted_token_digest",
                    "string",
                    "64-char hex digest of accepted post-template tokens (required for L3_ADMITTED; empty for L2).",
                ),
                (
                    "accepted_token_count",
                    "integer",
                    "Number of accepted tokens (required).",
                ),
                (
                    "accepted_byte_len",
                    "integer",
                    "Accepted UTF-8 payload byte length (required for L3_ADMITTED; 0 for L2).",
                ),
                (
                    "server_truncated",
                    "boolean",
                    "Whether the consumer truncated the prompt.",
                ),
                (
                    "permission_epoch",
                    "integer",
                    "Active permission epoch (default 1).",
                ),
                (
                    "context_epoch",
                    "integer",
                    "Active context epoch (default 1).",
                ),
                (
                    "witness_digest",
                    "string",
                    "64-char hex consumer witness digest (mandatory HMAC-SHA256 for L3_ADMITTED).",
                ),
                (
                    "session_id",
                    "string",
                    "Optional session identifier for multi-turn L4 window tracking.",
                ),
            ],
            &["request_id", "accepted_token_count"],
        ),
        tool_schema(
            "uketori_verify_l4",
            "Verify L4_CONTEXT_PRESENT survival membership for a previously admitted fact revision inside the active conversation window.",
            vec![
                ("fact_id", "string", "Fact identifier to verify."),
                ("rev_digest", "string", "Expected committed fact revision digest."),
                (
                    "proposed_turn_tokens",
                    "integer",
                    "Token count of the proposed upcoming turn.",
                ),
                (
                    "window_limit_tokens",
                    "integer",
                    "Context window hard token limit.",
                ),
                (
                    "scope",
                    "string",
                    "Target scope (default 'default').",
                ),
                (
                    "session_id",
                    "string",
                    "Optional session identifier.",
                ),
            ],
            &["fact_id", "rev_digest", "proposed_turn_tokens", "window_limit_tokens"],
        ),
        tool_schema(
            "uketori_bench",
            "Run the 8-suite Phase 22 Uketori falsification benchmark suite and return structured pass/violation metrics.",
            vec![],
            &[],
        ),
    ]
}

/// Whether `method` names one of the Phase 22 Uketori JSON-RPC / MCP methods.
pub fn is_uketori_rpc_method(method: &str) -> bool {
    matches!(
        method,
        "uketori_prepare"
            | "babelea/uketori_prepare"
            | "uketori_admit"
            | "babelea/uketori_admit"
            | "uketori_verify_l4"
            | "babelea/uketori_verify_l4"
            | "uketori_precompact"
            | "babelea/uketori_precompact"
            | "uketori_bench"
            | "babelea/uketori_bench"
    )
}

/// Dispatch helper against the global MCP server session, returning `None` when `name`
/// is not a Phase 22 Uketori tool.
pub fn try_dispatch_uketori_tool<T: Tokenizer>(
    tokenizer: &T,
    name: &str,
    args: &JsonVal,
) -> Option<Result<JsonVal, String>> {
    if !is_uketori_rpc_method(name) {
        return None;
    }
    let mut guard = global_session().lock().unwrap_or_else(|e| e.into_inner());
    guard.dispatch(tokenizer, name, args)
}

fn handle_uketori_bench() -> Result<JsonVal, String> {
    let report = run_uketori_falsification_benchmarks();
    let suites: Vec<JsonVal> = report
        .suites
        .into_iter()
        .map(|s| {
            obj(vec![
                ("suite_id", JsonVal::UInt(s.suite_id as u64)),
                ("name", JsonVal::Str(s.name.to_string())),
                ("passed", JsonVal::Bool(s.passed)),
                (
                    "uketori_violations",
                    JsonVal::UInt(s.uketori_violations as u64),
                ),
                (
                    "baseline_violations",
                    JsonVal::UInt(s.baseline_violations as u64),
                ),
                ("total_cases", JsonVal::UInt(s.total_cases as u64)),
            ])
        })
        .collect();

    Ok(obj(vec![
        ("all_passed", JsonVal::Bool(report.all_passed)),
        ("suite_count", JsonVal::UInt(suites.len() as u64)),
        ("suites", JsonVal::Arr(suites)),
    ]))
}
