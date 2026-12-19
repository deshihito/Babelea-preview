//! `TAG_SUMMARY_DAG = 21` — Zero-LLM Lossless Hierarchical Summary DAG,
//! 3-level deterministic `tau_soft` / `tau_hard` convergence loop, `.bsrc`
//! FIPS 180-4 SHA-256 8-byte reversible span & Merkle commitments, and isolated
//! sub-task drill-down expansion (Phase 20, Issue #155).
//!
//! ## Architecture
//! - **Zero-LLM Skeletal Summary Nodes**: Extracts heading / AST scope prefixes,
//!   bounded entities and code identifiers (`<= 128` bytes, stripping giant inline
//!   Base64 data blobs from summaries while keeping `.bsrc` 100% verbatim),
//!   numeric-group-preserving (`5,000`) relational expressions, and coupled
//!   multilingual negation / conditional-action / temporal / override clauses
//!   directly from raw UTF-8 `.bsrc` spans and [`SpanScopeRecord`] metadata without
//!   any generative LLM call.
//! - **Balanced Binomial Spine & 3-Stage Deterministic Convergence (`tau_soft` / `tau_hard`)**:
//!   Maintains a balanced base-`rollup_fanout` structural spine ($O(\log N)$ height)
//!   decoupled from ephemeral top-level view escalation so DAG depth never exceeds
//!   $O(\log N)$ even across thousands of tight-budget turns:
//!   1. [`EscalationLevel::FullSkeleton`]: Hierarchical multi-resolution roll-up
//!      preserving heading/AST scopes, identifiers, and constraint/numeric clauses.
//!   2. [`EscalationLevel::CompactSignature`]: High-density epistemic guard/override
//!      tags, numbers, and pruned identifier signatures (`<= tau_soft / 2` target).
//!   3. [`EscalationLevel::DeterministicSlice`]: UTF-8 char-boundary binary-searched
//!      head-tail / prefix token truncation guaranteeing active root view tokens
//!      mathematically always terminate `<= tau_hard`.
//! - **$O(1)$ Merkle Parent Commitments & Single-Pass Isolated Expansion**:
//!   Leaf nodes commit directly to their verbatim `.bsrc` slice via 8-byte SHA-256
//!   prefixes (hashing each leaf byte once), while internal summary nodes commit in
//!   $O(\text{children})$ via a domain-separated Merkle digest over child
//!   [`DagSpanCommitment`]s and any uncovered inter-child `.bsrc` gap slices.
//!   Main active context rendering ([`LosslessSummaryDag::render_active_context`])
//!   emits only compact summary lines prefixed by opaque handles (`` `[DAG#N]` ``).
//!   Full lossless source restoration runs exclusively via [`expand_dag_node_isolated`],
//!   verifying every covered leaf slice and Merkle parent invariant in a single linear
//!   pass over `.bsrc` (failing closed on any 1-bit tamper).
//! - **Deterministic Wire Codec (`TAG_SUMMARY_DAG = 21`)**:
//!   Little-endian `SDAG` v1 binary section format protected by IEEE 802.3 CRC-32,
//!   strict topological DAG ordering (`child_id < parent_id`), duplicate-edge
//!   rejection, and symmetric encoder/decoder wire bounds ([`MAX_DAG_NODES`],
//!   [`MAX_CHILDREN_PER_NODE`], [`MAX_NODE_SUMMARY_BYTES`]).

use crate::atomize::span_scope::{
    build_scope_record_from_decoded_fact, extract_span_scopes_batch, parse_heading_line_rel,
    scan_guard_triggers, SpanScopeRecord, SCOPE_CONDITIONAL, SCOPE_DEPRECATED, SCOPE_NEGATED,
    SCOPE_TEMPORAL_BOUND,
};
use crate::bpack::BsrcStore;
use crate::serve::bproof::hash256;
use crate::soa_compress::crc32_ieee;
use crate::tokenizer::Tokenizer;
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// `.bpack` section directory tag for the Zero-LLM Lossless Hierarchical Summary DAG.
pub const TAG_SUMMARY_DAG: u32 = 21;

/// 4-byte magic header at offset `0..4` of every `TAG_SUMMARY_DAG` section payload.
pub const SUMMARY_DAG_MAGIC: [u8; 4] = *b"SDAG";

/// Wire format version for `TAG_SUMMARY_DAG`.
pub const SUMMARY_DAG_VERSION: u8 = 1;

/// Default multi-resolution k-ary roll-up fanout (`4` adjacent sibling nodes per parent).
pub const DEFAULT_ROLLUP_FANOUT: usize = 4;

/// Symmetric hard safety cap on total DAG node count enforced by both encoder and decoder.
pub const MAX_DAG_NODES: usize = 1_000_000;

/// Symmetric hard safety cap on children per summary node enforced by both encoder and decoder.
pub const MAX_CHILDREN_PER_NODE: usize = 65_536;

/// Symmetric hard safety cap (`16 KiB`) on a single node's summary UTF-8 string byte length
/// enforced by skeletal extraction, wire encoding, and wire decoding.
pub const MAX_NODE_SUMMARY_BYTES: usize = 16 * 1024;

/// Maximum UTF-8 byte length of a single identifier extracted into a zero-LLM skeletal summary.
pub const MAX_IDENTIFIER_BYTES: usize = 128;

/// Backward-compatible alias for [`MAX_DAG_NODES`].
pub const MAX_WIRE_NODES: usize = MAX_DAG_NODES;

/// Backward-compatible alias for [`MAX_CHILDREN_PER_NODE`].
pub const MAX_WIRE_CHILDREN_PER_NODE: usize = MAX_CHILDREN_PER_NODE;

/// Backward-compatible alias for [`MAX_NODE_SUMMARY_BYTES`].
pub const MAX_WIRE_SUMMARY_BYTES: usize = MAX_NODE_SUMMARY_BYTES;

const MAX_NUMERIC_TOKEN_BYTES: usize = 64;
const MAX_FALLBACK_WORD_BYTES: usize = 64;

const WIRE_HEADER_BYTES: usize = 40;
const WIRE_CRC_BYTES: usize = 4;
const COMMITMENT_WIRE_BYTES: usize = 28;
const SCOPE_WIRE_BYTES: usize = 16;
const MIN_NODE_WIRE_BYTES: usize =
    4 + 1 + 1 + 2 + 4 + COMMITMENT_WIRE_BYTES + SCOPE_WIRE_BYTES + 4 + 4;

const MERKLE_COMMITMENT_DOMAIN: &[u8] = b"SDAG_MERKLE_V1\0";
const DISCONTIGUOUS_SLICE_JOINER: &str = " … ";

const ASCII_OVERRIDE_WORDS: &[&str] = &[
    "override",
    "overrides",
    "overridden",
    "instead",
    "supersede",
    "supersedes",
    "superseded",
    "correction",
    "corrected",
    "replace",
    "replaced",
    "must",
    "required",
    "mandatory",
    "strictly",
    "hotfix",
    "rollback",
];

const CJK_OVERRIDE_MARKERS: &[&str] = &[
    "訂正",
    "上書き",
    "変更",
    "必須",
    "厳守",
    "撤回",
    "差し替え",
    "更新",
];

const ASCII_STOPWORDS: &[&str] = &[
    "the", "and", "for", "that", "this", "with", "from", "have", "has", "had", "were", "was",
    "are", "been", "being", "into", "onto", "upon", "about", "there", "their", "they", "them",
    "then", "than", "also", "just", "very", "some", "more", "most", "such", "each", "other",
    "which", "while", "where", "what", "who", "whom", "whose", "will", "would", "could", "should",
    "please", "note", "here", "today", "session", "turn",
];

thread_local! {
    static THREAD_SHA256_BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Reset the current thread's cumulative [`sha256_prefix8`] hashed-byte counter to `0`.
#[inline]
pub fn reset_sha256_byte_counter() {
    THREAD_SHA256_BYTES.with(|c| c.set(0));
}

/// Return total input bytes hashed by [`sha256_prefix8`] on the current thread since reset.
#[inline]
pub fn sha256_bytes_hashed() -> u64 {
    THREAD_SHA256_BYTES.with(Cell::get)
}

/// Compute the leading 8-byte (64-bit) FIPS 180-4 SHA-256 digest prefix of `bytes`.
#[inline]
pub fn sha256_prefix8(bytes: &[u8]) -> [u8; 8] {
    THREAD_SHA256_BYTES.with(|c| c.set(c.get().saturating_add(bytes.len() as u64)));
    let full = hash256(bytes);
    let mut out = [0u8; 8];
    out.copy_from_slice(&full[..8]);
    out
}

/// Errors produced during DAG construction, convergence, wire serialization, or isolated expansion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DagError {
    /// Invalid configuration (`tau_soft == 0`, `tau_soft > tau_hard`, or `rollup_fanout < 2`).
    InvalidConfig(&'static str),
    /// Configured `tau_hard` cannot accommodate even the minimal `` `[DAG#N]` `` node handle.
    TauHardTooSmall {
        tau_hard: usize,
        min_required: usize,
    },
    /// Referenced `node_id` does not exist in the DAG.
    UnknownNodeId(u32),
    /// `.bsrc` byte span `(bsrc_offset, byte_len)` overflows or exceeds source buffer length.
    SpanOutOfBounds {
        node_id: u32,
        bsrc_offset: u64,
        byte_len: u32,
        source_len: usize,
    },
    /// Expanded descendant byte total exceeds caller-enforced `max_expand_bytes` isolation cap.
    MaxExpandBytesExceeded {
        node_id: u32,
        requested_bytes: usize,
        max_expand_bytes: usize,
    },
    /// Recomputed 8-byte SHA-256 leaf or Merkle prefix does not match recorded commitment.
    CommitmentMismatch {
        node_id: u32,
        expected: [u8; 8],
        actual: [u8; 8],
    },
    /// Source slice or wire string is not valid UTF-8.
    InvalidUtf8,
    /// Wire payload lacks magic bytes `SDAG`.
    InvalidMagic,
    /// Unsupported wire format version.
    UnsupportedVersion(u8),
    /// Wire header carries unexpected section tag or non-zero reserved flags.
    InvalidHeader(&'static str),
    /// Wire payload ended prematurely.
    TruncatedWire { expected: usize, actual: usize },
    /// Wire payload has unexpected trailing bytes after CRC-32 trailer.
    TrailingBytes(usize),
    /// Wire IEEE 802.3 CRC-32 check failed.
    Crc32Mismatch { expected: u32, actual: u32 },
    /// Invalid node kind / escalation tag byte in wire payload.
    InvalidEscalationTag(u8),
    /// Wire or structural invariant violated (e.g., leaf with children, summary without children).
    StructuralViolation(&'static str),
    /// Cycle or non-topological edge detected (`child_id >= parent_id`).
    TopologicalViolation { parent_id: u32, child_id: u32 },
    /// Duplicate child edge inside a single summary node.
    DuplicateChildEdge { parent_id: u32, child_id: u32 },
    /// Numeric or pre-allocation safety bound exceeded.
    OverflowGuard(&'static str),
}

impl fmt::Display for DagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid DAG config: {msg}"),
            Self::TauHardTooSmall {
                tau_hard,
                min_required,
            } => write!(
                f,
                "tau_hard ({tau_hard}) is smaller than minimum opaque handle token cost ({min_required})"
            ),
            Self::UnknownNodeId(id) => write!(f, "unknown DAG node id: {id}"),
            Self::SpanOutOfBounds {
                node_id,
                bsrc_offset,
                byte_len,
                source_len,
            } => write!(
                f,
                "DAG node {node_id} span ({bsrc_offset}..+{byte_len}) exceeds .bsrc length {source_len}"
            ),
            Self::MaxExpandBytesExceeded {
                node_id,
                requested_bytes,
                max_expand_bytes,
            } => write!(
                f,
                "isolated expansion of DAG node {node_id} requires {requested_bytes} bytes (cap: {max_expand_bytes})"
            ),
            Self::CommitmentMismatch {
                node_id,
                expected,
                actual,
            } => write!(
                f,
                "SHA-256 commitment mismatch on DAG node {node_id}: expected {:02x?}, got {:02x?}",
                expected, actual
            ),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in .bsrc span or wire summary"),
            Self::InvalidMagic => write!(f, "invalid TAG_SUMMARY_DAG magic (expected SDAG)"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported TAG_SUMMARY_DAG wire version: {v}")
            }
            Self::InvalidHeader(msg) => write!(f, "invalid TAG_SUMMARY_DAG header: {msg}"),
            Self::TruncatedWire { expected, actual } => {
                write!(
                    f,
                    "truncated TAG_SUMMARY_DAG payload: needed {expected} bytes, have {actual}"
                )
            }
            Self::TrailingBytes(n) => {
                write!(
                    f,
                    "unexpected {n} trailing bytes in TAG_SUMMARY_DAG payload"
                )
            }
            Self::Crc32Mismatch { expected, actual } => write!(
                f,
                "TAG_SUMMARY_DAG CRC-32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
            Self::InvalidEscalationTag(t) => {
                write!(f, "invalid node escalation tag in wire payload: {t}")
            }
            Self::StructuralViolation(msg) => write!(f, "DAG structural violation: {msg}"),
            Self::TopologicalViolation {
                parent_id,
                child_id,
            } => write!(
                f,
                "DAG topological/cycle violation: parent {parent_id} references child {child_id} (require child_id < parent_id)"
            ),
            Self::DuplicateChildEdge {
                parent_id,
                child_id,
            } => write!(
                f,
                "duplicate child {child_id} in DAG summary node {parent_id}"
            ),
            Self::OverflowGuard(msg) => write!(f, "DAG overflow guard triggered: {msg}"),
        }
    }
}

impl std::error::Error for DagError {}

/// Reversible `.bsrc` byte-span, token-span, and 8-byte SHA-256 commitment recorded on every DAG node.
///
/// - On leaf nodes (`depth == 0`), `sha256_prefix` commits directly to
///   `SHA-256(raw_bsrc[bsrc_offset .. bsrc_offset + byte_len])[0..8]`.
/// - On summary nodes (`depth >= 1`), `sha256_prefix` commits via a deterministic
///   domain-separated Merkle digest over direct child [`DagSpanCommitment`]s and any
///   uncovered inter-child `.bsrc` gap intervals inside `[bsrc_offset .. bsrc_offset + byte_len]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DagSpanCommitment {
    /// Absolute byte offset in the immutable `.bsrc` source buffer.
    pub bsrc_offset: u64,
    /// Verbatim byte length covered in `.bsrc`.
    pub byte_len: u32,
    /// Cumulative ingested token stream start offset.
    pub token_start: u32,
    /// Raw ingested token count covered by this span.
    pub token_len: u32,
    /// Leading 8 bytes of FIPS 180-4 SHA-256 slice digest (leaves) or Merkle digest (summaries).
    pub sha256_prefix: [u8; 8],
}

/// Alias matching Issue #155 lossless pointer terminology.
pub type LosslessSpanPtr = DagSpanCommitment;

impl DagSpanCommitment {
    /// Construct and commit directly to `raw_bsrc_bytes[bsrc_offset .. bsrc_offset + byte_len]`.
    pub fn from_bsrc_slice(
        node_id: u32,
        raw_bsrc_bytes: &[u8],
        bsrc_offset: u64,
        byte_len: u32,
        token_start: u32,
        token_len: u32,
    ) -> Result<Self, DagError> {
        let _ = token_start
            .checked_add(token_len)
            .ok_or(DagError::OverflowGuard("token_start + token_len overflow"))?;
        let slice = Self::slice_bounds(node_id, raw_bsrc_bytes, bsrc_offset, byte_len)?;
        let sha256_prefix = sha256_prefix8(slice);
        Ok(Self {
            bsrc_offset,
            byte_len,
            token_start,
            token_len,
            sha256_prefix,
        })
    }

    #[inline]
    fn slice_bounds(
        node_id: u32,
        raw_bsrc_bytes: &[u8],
        bsrc_offset: u64,
        byte_len: u32,
    ) -> Result<&[u8], DagError> {
        let start = usize::try_from(bsrc_offset).map_err(|_| DagError::SpanOutOfBounds {
            node_id,
            bsrc_offset,
            byte_len,
            source_len: raw_bsrc_bytes.len(),
        })?;
        let len = usize::try_from(byte_len).map_err(|_| DagError::SpanOutOfBounds {
            node_id,
            bsrc_offset,
            byte_len,
            source_len: raw_bsrc_bytes.len(),
        })?;
        let end = start.checked_add(len).ok_or(DagError::SpanOutOfBounds {
            node_id,
            bsrc_offset,
            byte_len,
            source_len: raw_bsrc_bytes.len(),
        })?;
        if end > raw_bsrc_bytes.len() {
            return Err(DagError::SpanOutOfBounds {
                node_id,
                bsrc_offset,
                byte_len,
                source_len: raw_bsrc_bytes.len(),
            });
        }
        Ok(&raw_bsrc_bytes[start..end])
    }

    /// Checked exclusive `.bsrc` end byte offset (`bsrc_offset + byte_len`).
    #[inline]
    pub fn byte_end(&self) -> Option<u64> {
        self.bsrc_offset.checked_add(self.byte_len as u64)
    }

    /// Checked exclusive cumulative token end offset (`token_start + token_len`).
    #[inline]
    pub fn token_end(&self) -> Option<u32> {
        self.token_start.checked_add(self.token_len)
    }

    /// Verify direct slice bounds against `raw_bsrc_bytes` and recompute the 8-byte SHA-256 prefix,
    /// failing closed on out-of-bounds offsets or 1-bit `.bsrc` tampering.
    pub fn verify<'a>(&self, node_id: u32, raw_bsrc_bytes: &'a [u8]) -> Result<&'a [u8], DagError> {
        let slice = Self::slice_bounds(node_id, raw_bsrc_bytes, self.bsrc_offset, self.byte_len)?;
        let actual = sha256_prefix8(slice);
        if actual != self.sha256_prefix {
            return Err(DagError::CommitmentMismatch {
                node_id,
                expected: self.sha256_prefix,
                actual,
            });
        }
        Ok(slice)
    }

    fn to_le_bytes(self) -> [u8; COMMITMENT_WIRE_BYTES] {
        let mut buf = [0u8; COMMITMENT_WIRE_BYTES];
        buf[0..8].copy_from_slice(&self.bsrc_offset.to_le_bytes());
        buf[8..12].copy_from_slice(&self.byte_len.to_le_bytes());
        buf[12..16].copy_from_slice(&self.token_start.to_le_bytes());
        buf[16..20].copy_from_slice(&self.token_len.to_le_bytes());
        buf[20..28].copy_from_slice(&self.sha256_prefix);
        buf
    }

    fn from_le_bytes(buf: [u8; COMMITMENT_WIRE_BYTES]) -> Result<Self, DagError> {
        let bsrc_offset = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let byte_len = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let token_start = u32::from_le_bytes(buf[12..16].try_into().unwrap());
        let token_len = u32::from_le_bytes(buf[16..20].try_into().unwrap());
        let mut sha256_prefix = [0u8; 8];
        sha256_prefix.copy_from_slice(&buf[20..28]);

        let _ = bsrc_offset
            .checked_add(byte_len as u64)
            .ok_or(DagError::OverflowGuard("bsrc_offset + byte_len overflow"))?;
        let _ = token_start
            .checked_add(token_len)
            .ok_or(DagError::OverflowGuard("token_start + token_len overflow"))?;

        Ok(Self {
            bsrc_offset,
            byte_len,
            token_start,
            token_len,
            sha256_prefix,
        })
    }
}

/// Compute uncovered `.bsrc` gap spans `(gap_offset, gap_len)` inside `[min_start .. max_end]`
/// between direct child intervals.
fn collect_uncovered_child_gaps(
    nodes: &[DagNode],
    child_ids: &[u32],
    min_start: u64,
    max_end: u64,
) -> Result<Vec<(u64, u32)>, DagError> {
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(child_ids.len());
    for &cid in child_ids {
        let c = &nodes[cid as usize].commitment;
        let c_end = c
            .byte_end()
            .ok_or(DagError::OverflowGuard("child bsrc byte_end overflow"))?;
        intervals.push((c.bsrc_offset, c_end));
    }
    intervals.sort_unstable();

    let mut gaps = Vec::new();
    let mut cursor = min_start;
    for (s, e) in intervals {
        if s > cursor {
            let gap_len = u32::try_from(s - cursor).map_err(|_| {
                DagError::OverflowGuard("inter-child gap byte_len exceeds u32::MAX")
            })?;
            gaps.push((cursor, gap_len));
        }
        if e > cursor {
            cursor = e;
        }
    }
    if max_end > cursor {
        let gap_len = u32::try_from(max_end - cursor)
            .map_err(|_| DagError::OverflowGuard("trailing gap byte_len exceeds u32::MAX"))?;
        gaps.push((cursor, gap_len));
    }
    Ok(gaps)
}

fn compute_merkle_summary_prefix(
    parent_id: u32,
    nodes: &[DagNode],
    child_ids: &[u32],
    min_bsrc_start: u64,
    max_bsrc_end: u64,
    raw_bsrc_bytes: &[u8],
    mut gap_cache: Option<&mut GapHashCache>,
) -> Result<[u8; 8], DagError> {
    let gaps = collect_uncovered_child_gaps(nodes, child_ids, min_bsrc_start, max_bsrc_end)?;
    let child_count = u32::try_from(child_ids.len())
        .map_err(|_| DagError::OverflowGuard("child_count exceeds u32::MAX"))?;
    let gap_count = u32::try_from(gaps.len())
        .map_err(|_| DagError::OverflowGuard("gap_count exceeds u32::MAX"))?;

    let preimage_cap = MERKLE_COMMITMENT_DOMAIN.len()
        + 4
        + child_ids.len() * COMMITMENT_WIRE_BYTES
        + 4
        + gaps.len() * 20;
    let mut preimage = Vec::with_capacity(preimage_cap);
    preimage.extend_from_slice(MERKLE_COMMITMENT_DOMAIN);
    preimage.extend_from_slice(&child_count.to_le_bytes());
    for &cid in child_ids {
        preimage.extend_from_slice(&nodes[cid as usize].commitment.to_le_bytes());
    }
    preimage.extend_from_slice(&gap_count.to_le_bytes());
    for (gap_off, gap_len) in gaps {
        let gap_slice =
            DagSpanCommitment::slice_bounds(parent_id, raw_bsrc_bytes, gap_off, gap_len)?;
        let gap_hash = if let Some(cache) = gap_cache.as_deref_mut() {
            cache.hash_gap(raw_bsrc_bytes, gap_off, gap_len, gap_slice)
        } else {
            sha256_prefix8(gap_slice)
        };
        preimage.extend_from_slice(&gap_off.to_le_bytes());
        preimage.extend_from_slice(&gap_len.to_le_bytes());
        preimage.extend_from_slice(&gap_hash);
    }
    Ok(sha256_prefix8(&preimage))
}

/// 3-stage deterministic zero-LLM summary compression level.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EscalationLevel {
    /// Level 1: Heading/AST scope prefix + entities/identifiers + constraint/correction/numeric clauses.
    FullSkeleton = 1,
    /// Level 2: High-density identifier signatures, numbers, and negation/override markers only (`<= tau_soft / 2` target).
    CompactSignature = 2,
    /// Level 3: Guaranteed-convergence exact token-budget prefix/head-tail truncation (`<= target_tokens`).
    DeterministicSlice = 3,
}

impl EscalationLevel {
    #[inline]
    fn to_wire_tag(opt: Option<Self>) -> u8 {
        match opt {
            None => 0,
            Some(Self::FullSkeleton) => 1,
            Some(Self::CompactSignature) => 2,
            Some(Self::DeterministicSlice) => 3,
        }
    }

    #[inline]
    fn from_wire_tag(tag: u8) -> Result<Option<Self>, DagError> {
        match tag {
            0 => Ok(None),
            1 => Ok(Some(Self::FullSkeleton)),
            2 => Ok(Some(Self::CompactSignature)),
            3 => Ok(Some(Self::DeterministicSlice)),
            other => Err(DagError::InvalidEscalationTag(other)),
        }
    }
}

/// Convergence & roll-up configuration for [`LosslessSummaryDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DagConfig {
    /// Soft token threshold triggering multi-resolution roll-up and Level-2 signature escalation.
    pub tau_soft: usize,
    /// Hard token ceiling strictly enforced across the rendered active root view (`<= tau_hard`).
    pub tau_hard: usize,
    /// Maximum sibling batch size (`2..=255`) merged per hierarchical roll-up step.
    pub rollup_fanout: usize,
}

impl DagConfig {
    /// Create a validated [`DagConfig`] with [`DEFAULT_ROLLUP_FANOUT`] (`4`).
    pub fn new(tau_soft: usize, tau_hard: usize) -> Result<Self, DagError> {
        let cfg = Self {
            tau_soft,
            tau_hard,
            rollup_fanout: DEFAULT_ROLLUP_FANOUT,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Override `rollup_fanout` (`2..=255`).
    pub fn with_rollup_fanout(mut self, fanout: usize) -> Result<Self, DagError> {
        self.rollup_fanout = fanout;
        self.validate()?;
        Ok(self)
    }

    /// Validate configuration bounds.
    pub fn validate(&self) -> Result<(), DagError> {
        if self.tau_soft == 0 {
            return Err(DagError::InvalidConfig("tau_soft must be >= 1"));
        }
        if self.tau_hard < self.tau_soft {
            return Err(DagError::InvalidConfig("tau_hard must be >= tau_soft"));
        }
        if self.tau_hard > u32::MAX as usize {
            return Err(DagError::InvalidConfig("tau_hard exceeds u32::MAX"));
        }
        if self.rollup_fanout < 2 || self.rollup_fanout > u8::MAX as usize {
            return Err(DagError::InvalidConfig(
                "rollup_fanout must be within 2..=255",
            ));
        }
        Ok(())
    }
}

/// Immutable leaf or multi-resolution summary node inside [`LosslessSummaryDag`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagNode {
    /// Monotonically assigned topological ID (`0..nodes.len()`).
    pub node_id: u32,
    /// DAG depth (`0` for verbatim leaves; `1 + max(child.depth)` for summary nodes).
    pub depth: u16,
    /// `None` for leaf nodes; `Some(level)` for Level 1 / 2 / 3 summary nodes.
    pub escalation: Option<EscalationLevel>,
    /// Child node IDs (`empty` for leaves; strictly `< node_id` for summary nodes).
    pub children: Vec<u32>,
    /// Reversible `.bsrc` byte-span, token-span, and 8-byte SHA-256 slice/Merkle commitment.
    pub commitment: DagSpanCommitment,
    /// 16-byte zero-LLM scope & guard descriptor (`TAG_SPAN_SCOPE` compatible).
    pub scope: SpanScopeRecord,
    /// Zero-LLM skeletal summary text (rendered alongside `` `[DAG#<node_id>]` `` in active context).
    pub summary_text: String,
    /// Cached token length of [`Self::render_active_line`] under the ingestion tokenizer.
    pub rendered_tokens: u32,
}

impl DagNode {
    /// True if this node is a depth-0 leaf pointing directly to a single ingested `.bsrc` span.
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    /// True if this node is an internal/root summary node rolling up `>= 1` child nodes.
    #[inline]
    pub fn is_summary(&self) -> bool {
        !self.children.is_empty()
    }

    /// Opaque handle `` `[DAG#<node_id>]` `` emitted in the main active context view.
    #[inline]
    pub fn opaque_handle(&self) -> String {
        format!("[DAG#{}]", self.node_id)
    }

    /// Format this node's single-line representation for the main active context view.
    #[inline]
    pub fn render_active_line(&self) -> String {
        format_node_active_line(self.node_id, &self.summary_text)
    }
}

#[inline]
fn format_node_active_line(node_id: u32, summary_text: &str) -> String {
    if summary_text.is_empty() {
        format!("[DAG#{node_id}]")
    } else {
        format!("[DAG#{node_id}] {summary_text}")
    }
}

/// Observability counters recording deterministic roll-up and 3-stage escalation activity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompactionStats {
    /// Number of times `active_tokens > tau_soft` (or `> tau_hard`) triggered compaction.
    pub compactions_triggered: u64,
    /// Number of Level-1 ([`EscalationLevel::FullSkeleton`]) summary nodes created.
    pub level1_nodes_created: u64,
    /// Number of escalations to Level-2 ([`EscalationLevel::CompactSignature`]).
    pub level2_escalations: u64,
    /// Number of escalations to Level-3 ([`EscalationLevel::DeterministicSlice`]).
    pub level3_escalations: u64,
    /// Maximum hierarchical DAG depth reached.
    pub max_dag_depth: u16,
}

/// Verified verbatim leaf slice returned by [`expand_dag_node_isolated`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedSpanSlice<'a> {
    /// Leaf DAG node ID that committed to this span.
    pub leaf_node_id: u32,
    /// Verified `.bsrc` byte start offset.
    pub bsrc_offset: u64,
    /// Verified `.bsrc` byte length.
    pub byte_len: u32,
    /// Exact lossless slice borrowed from `raw_bsrc_bytes`.
    pub raw_bytes: &'a [u8],
}

impl<'a> ExpandedSpanSlice<'a> {
    /// Interpret the verified lossless slice as UTF-8 text.
    pub fn as_str(&self) -> Result<&'a str, DagError> {
        std::str::from_utf8(self.raw_bytes).map_err(|_| DagError::InvalidUtf8)
    }
}

/// Result of an isolated sub-task drill-down via [`expand_dag_node_isolated`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IsolatedExpansion<'a> {
    /// Target DAG node ID that was expanded.
    pub target_node_id: u32,
    /// Bounding `.bsrc` start offset of `target_node_id`'s verified commitment.
    pub envelope_bsrc_offset: u64,
    /// Bounding `.bsrc` byte length of `target_node_id`'s verified commitment.
    pub envelope_byte_len: u32,
    /// Exact `.bsrc` slice for `[envelope_bsrc_offset .. +envelope_byte_len]`.
    pub envelope_bytes: &'a [u8],
    /// Chronologically ordered lossless leaf slices across all recursive descendants.
    pub slices: Vec<ExpandedSpanSlice<'a>>,
    /// Sum of `byte_len` across all returned `slices` (guaranteed `<= max_expand_bytes`).
    pub total_slice_bytes: usize,
}

impl<'a> IsolatedExpansion<'a> {
    /// Borrow the full verified `.bsrc` envelope of `target_node_id` as UTF-8.
    pub fn envelope_str(&self) -> Result<&'a str, DagError> {
        std::str::from_utf8(self.envelope_bytes).map_err(|_| DagError::InvalidUtf8)
    }

    /// Join all verified descendant leaf UTF-8 slices with `sep`.
    pub fn joined_utf8(&self, sep: &str) -> Result<String, DagError> {
        if self.slices.is_empty() {
            return Ok(String::new());
        }
        let cap = self.total_slice_bytes.saturating_add(
            sep.len()
                .saturating_mul(self.slices.len().saturating_sub(1)),
        );
        let mut out = String::with_capacity(cap);
        for (idx, slice) in self.slices.iter().enumerate() {
            if idx > 0 {
                out.push_str(sep);
            }
            out.push_str(slice.as_str()?);
        }
        Ok(out)
    }

    /// Concatenate raw descendant leaf bytes in chronological order.
    pub fn concat_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_slice_bytes);
        for slice in &self.slices {
            out.extend_from_slice(slice.raw_bytes);
        }
        out
    }
}

/// Cache of inter-child `.bsrc` gap SHA-256 prefixes ensuring every uncovered gap byte
/// in `.bsrc` is hashed at most once across ephemeral view rebuilds.
#[derive(Clone, Debug, Default)]
struct GapHashCache {
    anchor_bytes: Vec<u8>,
    hashes: BTreeMap<(u64, u32), [u8; 8]>,
}

impl GapHashCache {
    fn hash_gap(
        &mut self,
        raw_bsrc_bytes: &[u8],
        gap_off: u64,
        gap_len: u32,
        gap_slice: &[u8],
    ) -> [u8; 8] {
        let probe_len = raw_bsrc_bytes.len().min(64);
        if !self.anchor_bytes.is_empty()
            && (raw_bsrc_bytes.len() < self.anchor_bytes.len()
                || raw_bsrc_bytes[..self.anchor_bytes.len()] != self.anchor_bytes[..])
        {
            self.hashes.clear();
            self.anchor_bytes.clear();
        }
        if self.anchor_bytes.is_empty() && probe_len > 0 {
            self.anchor_bytes
                .extend_from_slice(&raw_bsrc_bytes[..probe_len]);
        }
        if let Some(&cached) = self.hashes.get(&(gap_off, gap_len)) {
            return cached;
        }
        let h = sha256_prefix8(gap_slice);
        self.hashes.insert((gap_off, gap_len), h);
        h
    }
}

/// Cached partial/current line state for full-line heading boundary resolution during
/// mid-line streaming ingestion.
#[derive(Clone, Copy, Debug)]
struct CachedCurrentLine {
    line_start: usize,
    line_end: usize,
    terminated_by_nl: bool,
    heading: Option<(usize, usize)>,
}

/// Incremental $O(1)$-amortized heading scanner avoiding quadratic `0..e` re-scans
/// while resolving mid-line spans against full newline-terminated lines identically
/// to batch [`extract_span_scopes_batch`].
#[derive(Clone, Debug, Default)]
struct HeadingScanCache {
    scanned_line_end: usize,
    anchor_bytes: Vec<u8>,
    headings: Vec<(usize, usize)>,
    current_line: Option<CachedCurrentLine>,
}

impl HeadingScanCache {
    fn reset(&mut self) {
        self.scanned_line_end = 0;
        self.anchor_bytes.clear();
        self.headings.clear();
        self.current_line = None;
    }

    fn ensure_compatible(&mut self, raw_bsrc_bytes: &[u8], safe_limit: usize) {
        if self.scanned_line_end > 0 {
            let compatible = safe_limit >= self.scanned_line_end
                && raw_bsrc_bytes.get(self.scanned_line_end - 1) == Some(&b'\n')
                && raw_bsrc_bytes.len() >= self.anchor_bytes.len()
                && raw_bsrc_bytes[..self.anchor_bytes.len()] == self.anchor_bytes[..];
            if !compatible {
                self.reset();
            }
        }
    }

    fn sync_up_to(&mut self, raw_bsrc_bytes: &[u8], limit_end: usize) -> Result<(), DagError> {
        let safe_limit = limit_end.min(raw_bsrc_bytes.len());
        self.ensure_compatible(raw_bsrc_bytes, safe_limit);

        let base_start = self.scanned_line_end;
        let mut line_start = base_start;
        if line_start >= safe_limit {
            return Ok(());
        }
        let tail = &raw_bsrc_bytes[base_start..safe_limit];
        for (rel_idx, &b) in tail.iter().enumerate() {
            if b == b'\n' {
                let abs_nl = base_start + rel_idx;
                let line_str = std::str::from_utf8(&raw_bsrc_bytes[line_start..abs_nl])
                    .map_err(|_| DagError::InvalidUtf8)?;
                if let Some((rel_hs, rel_he)) = parse_heading_line_rel(line_str) {
                    self.headings
                        .push((line_start + rel_hs, line_start + rel_he));
                }
                line_start = abs_nl + 1;
            }
        }

        if line_start > self.scanned_line_end {
            self.scanned_line_end = line_start;
            self.current_line = None;
            if self.anchor_bytes.is_empty() {
                let alen = self.scanned_line_end.min(64);
                self.anchor_bytes.extend_from_slice(&raw_bsrc_bytes[..alen]);
            }
        }
        Ok(())
    }

    /// Resolve any preceding heading on the line containing `s` against the FULL line
    /// `[scanned_line_end .. next_newline_or_eof]` so mid-line sentences (e.g.
    /// `"## Limits. Quota is 10.\n"`) match batch heading extraction identically.
    fn resolve_current_line_heading_before(
        &mut self,
        raw_bsrc_bytes: &[u8],
        s: usize,
    ) -> Result<Option<(usize, usize)>, DagError> {
        let line_start = self.scanned_line_end;
        if line_start >= s || line_start >= raw_bsrc_bytes.len() {
            return Ok(None);
        }

        let reuse = match self.current_line {
            Some(c) if c.line_start == line_start => {
                if c.terminated_by_nl {
                    c.line_end < raw_bsrc_bytes.len() && raw_bsrc_bytes[c.line_end] == b'\n'
                } else {
                    c.line_end == raw_bsrc_bytes.len()
                }
            }
            _ => false,
        };

        let cached = if reuse {
            self.current_line.unwrap()
        } else {
            let search_from = match self.current_line {
                Some(c)
                    if c.line_start == line_start
                        && !c.terminated_by_nl
                        && c.line_end <= raw_bsrc_bytes.len() =>
                {
                    c.line_end.max(s)
                }
                _ => s,
            }
            .min(raw_bsrc_bytes.len());
            let (line_end, terminated_by_nl) = match raw_bsrc_bytes[search_from..]
                .iter()
                .position(|&b| b == b'\n')
            {
                Some(rel) => (search_from + rel, true),
                None => (raw_bsrc_bytes.len(), false),
            };
            let line_str = std::str::from_utf8(&raw_bsrc_bytes[line_start..line_end])
                .map_err(|_| DagError::InvalidUtf8)?;
            let heading = parse_heading_line_rel(line_str)
                .map(|(rhs, rhe)| (line_start + rhs, line_start + rhe));
            let entry = CachedCurrentLine {
                line_start,
                line_end,
                terminated_by_nl,
                heading,
            };
            self.current_line = Some(entry);
            entry
        };

        Ok(cached.heading.filter(|&(_, he)| he <= s))
    }
}

/// Reconstruct the unique base-`fanout` structural binomial spine from decoded `nodes` and
/// `active_roots` in $O(\text{nodes})$ non-recursive time.
fn reconstruct_spine_roots(nodes: &[DagNode], active_roots: &[u32], fanout: usize) -> Vec<u32> {
    if active_roots.is_empty() || nodes.is_empty() {
        return Vec::new();
    }
    let mut binomial_rank: Vec<Option<u16>> = Vec::with_capacity(nodes.len());
    for node in nodes {
        if node.is_leaf() {
            binomial_rank.push(Some(0));
        } else if node.escalation == Some(EscalationLevel::FullSkeleton)
            && node.children.len() == fanout
        {
            let first_rank = binomial_rank
                .get(node.children[0] as usize)
                .copied()
                .flatten();
            let uniform = first_rank.is_some_and(|r| {
                r.checked_add(1) == Some(node.depth)
                    && node.children[1..]
                        .iter()
                        .all(|&cid| binomial_rank.get(cid as usize).copied().flatten() == Some(r))
            });
            binomial_rank.push(if uniform { Some(node.depth) } else { None });
        } else {
            binomial_rank.push(None);
        }
    }

    let mut spine = Vec::with_capacity(active_roots.len());
    let mut stack: Vec<u32> = active_roots.iter().copied().rev().collect();
    while let Some(id) = stack.pop() {
        if binomial_rank.get(id as usize).copied().flatten().is_some() {
            spine.push(id);
        } else if let Some(node) = nodes.get(id as usize) {
            for &cid in node.children.iter().rev() {
                stack.push(cid);
            }
        }
    }
    spine
}

/// Zero-LLM Lossless Hierarchical Summary DAG with balanced $O(\log N)$ binomial spine,
/// 3-level deterministic `tau_soft` / `tau_hard` convergence, `.bsrc` SHA-256 slice & Merkle
/// commitments, and isolated sub-task expansion.
#[derive(Clone, Debug)]
pub struct LosslessSummaryDag {
    config: DagConfig,
    nodes: Vec<DagNode>,
    active_roots: Vec<u32>,
    spine_roots: Vec<u32>,
    rollup_cache: BTreeMap<(Vec<u32>, EscalationLevel), u32>,
    gap_cache: GapHashCache,
    total_ingested_tokens: u32,
    stats: CompactionStats,
    heading_cache: HeadingScanCache,
}

impl PartialEq for LosslessSummaryDag {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.nodes == other.nodes
            && self.active_roots == other.active_roots
            && self.total_ingested_tokens == other.total_ingested_tokens
            && self.stats == other.stats
    }
}

impl Eq for LosslessSummaryDag {}

impl LosslessSummaryDag {
    /// Construct an empty [`LosslessSummaryDag`] with `tau_soft`, `tau_hard`, and default fanout `4`.
    pub fn new(tau_soft: usize, tau_hard: usize) -> Result<Self, DagError> {
        Self::with_config(DagConfig::new(tau_soft, tau_hard)?)
    }

    /// Construct an empty [`LosslessSummaryDag`] from an explicit [`DagConfig`].
    pub fn with_config(config: DagConfig) -> Result<Self, DagError> {
        config.validate()?;
        Ok(Self {
            config,
            nodes: Vec::new(),
            active_roots: Vec::new(),
            spine_roots: Vec::new(),
            rollup_cache: BTreeMap::new(),
            gap_cache: GapHashCache::default(),
            total_ingested_tokens: 0,
            stats: CompactionStats::default(),
            heading_cache: HeadingScanCache::default(),
        })
    }

    /// Active convergence configuration.
    #[inline]
    pub fn config(&self) -> DagConfig {
        self.config
    }

    /// All immutable nodes in topological ID order (`0..nodes.len()`).
    #[inline]
    pub fn nodes(&self) -> &[DagNode] {
        &self.nodes
    }

    /// Look up a single node by `node_id` in $O(1)$.
    #[inline]
    pub fn node(&self, node_id: u32) -> Option<&DagNode> {
        self.nodes.get(node_id as usize)
    }

    /// Node IDs currently forming the active root context frontier.
    #[inline]
    pub fn active_root_ids(&self) -> &[u32] {
        &self.active_roots
    }

    /// Total raw tokens ingested across all leaf spans so far.
    #[inline]
    pub fn total_ingested_tokens(&self) -> u32 {
        self.total_ingested_tokens
    }

    /// Cumulative compaction and escalation statistics.
    #[inline]
    pub fn stats(&self) -> CompactionStats {
        self.stats
    }

    /// Maximum hierarchical depth among all nodes in the DAG (`0` when empty or leaf-only).
    #[inline]
    pub fn max_depth(&self) -> u16 {
        self.stats.max_dag_depth
    }

    /// Render the main active context view.
    ///
    /// Emits **only** active root summary/skeleton lines prefixed with opaque handles
    /// (`` `[DAG#N]` ``), preventing raw `.bsrc` history from flooding the main dialogue loop.
    pub fn render_active_context(&self) -> String {
        self.render_roots_context(&self.active_roots)
    }

    fn render_roots_context(&self, roots: &[u32]) -> String {
        if roots.is_empty() {
            return String::new();
        }
        let mut lines = Vec::with_capacity(roots.len());
        for &root_id in roots {
            if let Some(node) = self.nodes.get(root_id as usize) {
                lines.push(node.render_active_line());
            }
        }
        lines.join("\n")
    }

    /// Exact token count of [`Self::render_active_context`] under `tokenizer`.
    pub fn active_view_tokens<T: Tokenizer>(&self, tokenizer: &T) -> usize {
        self.roots_view_tokens(&self.active_roots, tokenizer)
    }

    fn roots_view_tokens<T: Tokenizer>(&self, roots: &[u32], tokenizer: &T) -> usize {
        let rendered = self.render_roots_context(roots);
        if rendered.is_empty() {
            0
        } else {
            tokenizer.encode_text(&rendered).len()
        }
    }

    /// Append a new UTF-8 turn into a streaming `.bsrc`-compatible byte sink (inserting `\n`
    /// between turns when `bsrc_sink` does not already end with `\n`) and ingest its span.
    pub fn append_turn<T: Tokenizer>(
        &mut self,
        bsrc_sink: &mut Vec<u8>,
        turn_text: &str,
        tokenizer: &T,
    ) -> Result<u32, DagError> {
        let orig_len = bsrc_sink.len();
        if !bsrc_sink.is_empty() && !bsrc_sink.ends_with(b"\n") {
            bsrc_sink.push(b'\n');
        }
        let start = bsrc_sink.len();
        bsrc_sink.extend_from_slice(turn_text.as_bytes());
        let end = bsrc_sink.len();
        match self.ingest_span(bsrc_sink, (start, end), tokenizer) {
            Ok(id) => Ok(id),
            Err(e) => {
                bsrc_sink.truncate(orig_len);
                Err(e)
            }
        }
    }

    /// Ingest a single UTF-8 span `(start, end)` from `raw_bsrc_bytes` in amortized
    /// $O(|\text{span}| + \log N)$ time, record its SHA-256 commitment, and run the
    /// balanced 3-level convergence loop if active tokens exceed `tau_soft` or `tau_hard`.
    pub fn ingest_span<T: Tokenizer>(
        &mut self,
        raw_bsrc_bytes: &[u8],
        span: (usize, usize),
        tokenizer: &T,
    ) -> Result<u32, DagError> {
        let (s, e) = span;
        let next_id = u32::try_from(self.nodes.len())
            .map_err(|_| DagError::OverflowGuard("DAG node count exceeds u32::MAX"))?;
        if s > e || e > raw_bsrc_bytes.len() {
            return Err(DagError::SpanOutOfBounds {
                node_id: next_id,
                bsrc_offset: s as u64,
                byte_len: e.saturating_sub(s).min(u32::MAX as usize) as u32,
                source_len: raw_bsrc_bytes.len(),
            });
        }
        let span_str =
            std::str::from_utf8(&raw_bsrc_bytes[s..e]).map_err(|_| DagError::InvalidUtf8)?;
        if s > 0 && s < raw_bsrc_bytes.len() && (raw_bsrc_bytes[s] & 0xC0) == 0x80 {
            return Err(DagError::InvalidUtf8);
        }
        if e < raw_bsrc_bytes.len() && (raw_bsrc_bytes[e] & 0xC0) == 0x80 {
            return Err(DagError::InvalidUtf8);
        }

        self.heading_cache.sync_up_to(raw_bsrc_bytes, s)?;
        let temp_heading = self
            .heading_cache
            .resolve_current_line_heading_before(raw_bsrc_bytes, s)?;

        let scope = if s < e {
            if let Some(th) = temp_heading {
                let mut combined = self.heading_cache.headings.clone();
                combined.push(th);
                build_scope_record_from_decoded_fact(span_str, (s, e), Some(&combined), None)
            } else {
                build_scope_record_from_decoded_fact(
                    span_str,
                    (s, e),
                    Some(&self.heading_cache.headings),
                    None,
                )
            }
        } else {
            SpanScopeRecord::default()
        };

        self.heading_cache.sync_up_to(raw_bsrc_bytes, e)?;

        let prev_nodes_len = self.nodes.len();
        let prev_active_roots = self.active_roots.clone();
        let prev_spine_roots = self.spine_roots.clone();
        let prev_total_tokens = self.total_ingested_tokens;
        let prev_stats = self.stats;

        let leaf_id =
            self.push_leaf_from_span_str(raw_bsrc_bytes, span_str, (s, e), scope, tokenizer)?;
        if let Err(err) = self.compact_to_convergence(raw_bsrc_bytes, tokenizer) {
            self.nodes.truncate(prev_nodes_len);
            self.active_roots = prev_active_roots;
            self.spine_roots = prev_spine_roots;
            self.total_ingested_tokens = prev_total_tokens;
            self.stats = prev_stats;
            self.rollup_cache
                .retain(|_, &mut nid| (nid as usize) < prev_nodes_len);
            self.gap_cache = GapHashCache::default();
            self.heading_cache = HeadingScanCache::default();
            return Err(err);
        }
        Ok(leaf_id)
    }

    /// Batch-ingest multiple UTF-8 spans from `raw_bsrc_bytes` in a single heading-extraction pass,
    /// compacting deterministically as `tau_soft` / `tau_hard` thresholds are crossed.
    pub fn ingest_spans_batch<T: Tokenizer>(
        &mut self,
        raw_bsrc_bytes: &[u8],
        spans: &[(usize, usize)],
        tokenizer: &T,
    ) -> Result<Vec<u32>, DagError> {
        if spans.is_empty() {
            return Ok(Vec::new());
        }
        let full_str = std::str::from_utf8(raw_bsrc_bytes).map_err(|_| DagError::InvalidUtf8)?;
        for &(s, e) in spans {
            let probe_id = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
            if s > e || e > raw_bsrc_bytes.len() {
                return Err(DagError::SpanOutOfBounds {
                    node_id: probe_id,
                    bsrc_offset: s as u64,
                    byte_len: e.saturating_sub(s).min(u32::MAX as usize) as u32,
                    source_len: raw_bsrc_bytes.len(),
                });
            }
            if !full_str.is_char_boundary(s) || !full_str.is_char_boundary(e) {
                return Err(DagError::InvalidUtf8);
            }
        }
        let scopes = extract_span_scopes_batch(full_str, spans, None);
        let mut ids = Vec::with_capacity(spans.len());
        for (idx, &(s, e)) in spans.iter().enumerate() {
            let id = self.push_leaf_from_span_str(
                raw_bsrc_bytes,
                &full_str[s..e],
                (s, e),
                scopes[idx],
                tokenizer,
            )?;
            ids.push(id);
            self.compact_to_convergence(raw_bsrc_bytes, tokenizer)?;
        }
        Ok(ids)
    }

    /// Batch-ingest spans directly from an immutable [`BsrcStore`] sidecar.
    pub fn ingest_bsrc_store<T: Tokenizer>(
        &mut self,
        bsrc: &BsrcStore,
        spans: &[(usize, usize)],
        tokenizer: &T,
    ) -> Result<Vec<u32>, DagError> {
        if bsrc.is_binary_media() {
            return Err(DagError::InvalidUtf8);
        }
        self.ingest_spans_batch(bsrc.raw_bytes(), spans, tokenizer)
    }

    fn push_leaf_from_span_str<T: Tokenizer>(
        &mut self,
        raw_bsrc_bytes: &[u8],
        span_text: &str,
        span: (usize, usize),
        scope: SpanScopeRecord,
        tokenizer: &T,
    ) -> Result<u32, DagError> {
        if self.nodes.len() >= MAX_DAG_NODES {
            return Err(DagError::OverflowGuard("node_count exceeds MAX_DAG_NODES"));
        }
        let (s, e) = span;
        let node_id = u32::try_from(self.nodes.len())
            .map_err(|_| DagError::OverflowGuard("DAG node count exceeds u32::MAX"))?;
        let bsrc_offset = u64::try_from(s)
            .map_err(|_| DagError::OverflowGuard("bsrc_offset exceeds u64::MAX"))?;
        let byte_len = u32::try_from(e - s)
            .map_err(|_| DagError::OverflowGuard("span byte_len exceeds u32::MAX"))?;

        let raw_tokens_len = u32::try_from(tokenizer.encode_text(span_text).len())
            .map_err(|_| DagError::OverflowGuard("span token_len exceeds u32::MAX"))?;
        let token_start = self.total_ingested_tokens;
        let new_total = token_start
            .checked_add(raw_tokens_len)
            .ok_or(DagError::OverflowGuard(
                "total_ingested_tokens exceeds u32::MAX",
            ))?;

        let commitment = DagSpanCommitment::from_bsrc_slice(
            node_id,
            raw_bsrc_bytes,
            bsrc_offset,
            byte_len,
            token_start,
            raw_tokens_len,
        )?;

        let heading_hint = scope
            .heading_span(s)
            .and_then(|(hs, he)| raw_bsrc_bytes.get(hs..he))
            .and_then(|hb| std::str::from_utf8(hb).ok());
        let summary_text = build_full_skeleton_natural(span_text, heading_hint, scope.scope_flags);
        let rendered_line = format_node_active_line(node_id, &summary_text);
        let rendered_tokens = u32::try_from(tokenizer.encode_text(&rendered_line).len())
            .map_err(|_| DagError::OverflowGuard("rendered_tokens exceeds u32::MAX"))?;

        self.nodes.push(DagNode {
            node_id,
            depth: 0,
            escalation: None,
            children: Vec::new(),
            commitment,
            scope,
            summary_text,
            rendered_tokens,
        });
        self.spine_roots.push(node_id);
        self.active_roots.push(node_id);
        self.total_ingested_tokens = new_total;
        Ok(node_id)
    }

    fn roots_trigger_tokens(&self, roots: &[u32]) -> usize {
        let mut sum = 0usize;
        for &id in roots {
            let node = &self.nodes[id as usize];
            let w = if node.is_leaf() {
                (node.commitment.token_len as usize).max(node.rendered_tokens as usize)
            } else {
                node.rendered_tokens as usize
            };
            sum = sum.saturating_add(w);
        }
        sum.saturating_add(roots.len().saturating_sub(1))
    }

    fn roots_estimated_rendered_tokens(&self, roots: &[u32]) -> usize {
        let mut sum = 0usize;
        for &id in roots {
            sum = sum.saturating_add(self.nodes[id as usize].rendered_tokens as usize);
        }
        sum.saturating_add(roots.len().saturating_sub(1))
    }

    fn compact_to_convergence<T: Tokenizer>(
        &mut self,
        raw_bsrc_bytes: &[u8],
        tokenizer: &T,
    ) -> Result<(), DagError> {
        if self.spine_roots.is_empty() {
            return Ok(());
        }

        let spine_trigger_exceeded =
            self.roots_trigger_tokens(&self.spine_roots) > self.config.tau_soft;
        let spine_est_rendered = self.roots_estimated_rendered_tokens(&self.spine_roots);
        if !spine_trigger_exceeded && spine_est_rendered <= self.config.tau_hard {
            self.active_roots.clone_from(&self.spine_roots);
            return Ok(());
        }
        if !spine_trigger_exceeded
            && self.roots_view_tokens(&self.spine_roots, tokenizer) <= self.config.tau_hard
        {
            self.active_roots.clone_from(&self.spine_roots);
            return Ok(());
        }

        self.stats.compactions_triggered += 1;

        // Phase A: Balanced base-`rollup_fanout` binomial carry compaction on `self.spine_roots`.
        // Only merges complete `fanout`-tuples of identical depth `d` -> `d + 1`, guaranteeing
        // every structural spine node of depth `d` covers strictly `fanout^d` leaves (`d <= log_k N`).
        while self.roots_trigger_tokens(&self.spine_roots) > self.config.tau_soft
            || (self.roots_estimated_rendered_tokens(&self.spine_roots) > self.config.tau_hard
                && self.roots_view_tokens(&self.spine_roots, tokenizer) > self.config.tau_hard)
        {
            let Some(start) = self.find_full_equal_depth_spine_run() else {
                break;
            };
            let fanout = self.config.rollup_fanout;
            let child_ids: Vec<u32> = self.spine_roots[start..start + fanout].to_vec();
            let new_id = self.get_or_build_summary_parent(
                raw_bsrc_bytes,
                &child_ids,
                EscalationLevel::FullSkeleton,
                tokenizer,
            )?;
            self.spine_roots
                .splice(start..start + fanout, std::iter::once(new_id));
        }

        // Phase B: Ephemeral view convergence over a scratch copy of `spine_roots`.
        // Summarizes trailing depth-0 leaves first, then reduces left-to-right in balanced
        // `rollup_fanout`-ary layers so unchanged historical prefixes hit `rollup_cache` in O(1)
        // and DAG depth stays strictly O(log N).
        let mut frontier = self.spine_roots.clone();
        let mut layer_cursor = 0usize;

        loop {
            let trig = self.roots_trigger_tokens(&frontier);
            let has_leaf = frontier.iter().any(|&id| self.nodes[id as usize].is_leaf());

            let need_rollup = if trig > self.config.tau_soft {
                has_leaf || frontier.len() > 1
            } else if frontier.len() > 1 {
                self.roots_estimated_rendered_tokens(&frontier) > self.config.tau_soft
                    && self.roots_view_tokens(&frontier, tokenizer) > self.config.tau_soft
            } else {
                false
            };

            if !need_rollup {
                break;
            }

            let (batch_start, batch_len, next_cursor) =
                self.select_frontier_layer_batch(&frontier, layer_cursor);
            let child_ids: Vec<u32> = frontier[batch_start..batch_start + batch_len].to_vec();
            let new_id = self.get_or_build_summary_parent(
                raw_bsrc_bytes,
                &child_ids,
                EscalationLevel::FullSkeleton,
                tokenizer,
            )?;
            frontier.splice(
                batch_start..batch_start + batch_len,
                std::iter::once(new_id),
            );
            layer_cursor = next_cursor;
        }

        while frontier.len() > 1
            && self.roots_view_tokens(&frontier, tokenizer) > self.config.tau_hard
        {
            let (batch_start, batch_len, next_cursor) =
                self.select_frontier_layer_batch(&frontier, layer_cursor);
            let child_ids: Vec<u32> = frontier[batch_start..batch_start + batch_len].to_vec();
            let new_id = self.get_or_build_summary_parent(
                raw_bsrc_bytes,
                &child_ids,
                EscalationLevel::FullSkeleton,
                tokenizer,
            )?;
            frontier.splice(
                batch_start..batch_start + batch_len,
                std::iter::once(new_id),
            );
            layer_cursor = next_cursor;
        }

        // Stage 2: Escalate to Level 2 (EscalationLevel::CompactSignature, <= tau_soft / 2 target)
        let mut cur_view_tokens = self.roots_view_tokens(&frontier, tokenizer);
        if cur_view_tokens > self.config.tau_hard
            || (frontier.len() == 1 && cur_view_tokens > self.config.tau_soft)
        {
            while frontier.len() > 1 {
                let (batch_start, batch_len, next_cursor) =
                    self.select_frontier_layer_batch(&frontier, layer_cursor);
                let child_ids: Vec<u32> = frontier[batch_start..batch_start + batch_len].to_vec();
                let new_id = self.get_or_build_summary_parent(
                    raw_bsrc_bytes,
                    &child_ids,
                    EscalationLevel::FullSkeleton,
                    tokenizer,
                )?;
                frontier.splice(
                    batch_start..batch_start + batch_len,
                    std::iter::once(new_id),
                );
                layer_cursor = next_cursor;
            }
            let l2_id = self.get_or_build_summary_parent(
                raw_bsrc_bytes,
                &frontier,
                EscalationLevel::CompactSignature,
                tokenizer,
            )?;
            frontier.clear();
            frontier.push(l2_id);
            cur_view_tokens = self.roots_view_tokens(&frontier, tokenizer);
        }

        // Stage 3: Escalate to Level 3 (EscalationLevel::DeterministicSlice, <= tau_hard guaranteed)
        if cur_view_tokens > self.config.tau_hard {
            let l3_id = self.get_or_build_summary_parent(
                raw_bsrc_bytes,
                &frontier,
                EscalationLevel::DeterministicSlice,
                tokenizer,
            )?;
            frontier.clear();
            frontier.push(l3_id);
        }

        self.active_roots = frontier;

        debug_assert!(
            self.active_view_tokens(tokenizer) <= self.config.tau_hard,
            "3-level convergence invariant violated"
        );
        Ok(())
    }

    /// Find the leftmost run of `rollup_fanout` identical-depth roots in `self.spine_roots`
    /// having the smallest depth `d`.
    fn find_full_equal_depth_spine_run(&self) -> Option<usize> {
        let fanout = self.config.rollup_fanout;
        let n = self.spine_roots.len();
        if n < fanout {
            return None;
        }
        let mut best: Option<(u16, usize)> = None;
        let mut i = 0usize;
        while i < n {
            let d = self.nodes[self.spine_roots[i] as usize].depth;
            let mut run_end = i + 1;
            while run_end < n && self.nodes[self.spine_roots[run_end] as usize].depth == d {
                run_end += 1;
            }
            if run_end - i >= fanout && best.is_none_or(|(bd, _)| d < bd) {
                best = Some((d, i));
            }
            i = run_end;
        }
        best.map(|(_, start)| start)
    }

    /// Balanced left-to-right `rollup_fanout`-ary layer batch selector over `frontier`.
    ///
    /// Summarizes any raw depth-0 leaves first (up to `fanout` adjacent leaves), then sweeps
    /// left-to-right in balanced layers of `2..=fanout` siblings so historical left subtrees hit
    /// `rollup_cache` in $O(1)$ and total view height over `spine_roots` is $O(\log \log N)$.
    fn select_frontier_layer_batch(
        &self,
        frontier: &[u32],
        layer_cursor: usize,
    ) -> (usize, usize, usize) {
        let fanout = self.config.rollup_fanout;
        let m = frontier.len();
        debug_assert!(m >= 1);
        if m == 1 {
            return (0, 1, 0);
        }

        if let Some(first_leaf) = frontier
            .iter()
            .position(|&id| self.nodes[id as usize].is_leaf())
        {
            let mut end = first_leaf + 1;
            while end < m
                && (end - first_leaf) < fanout
                && self.nodes[frontier[end] as usize].is_leaf()
            {
                end += 1;
            }
            return (first_leaf, end - first_leaf, layer_cursor);
        }

        let start = if layer_cursor + 1 < m {
            layer_cursor
        } else {
            0
        };
        let len = (m - start).min(fanout);
        let next_cursor = if start + len < m { start + 1 } else { 0 };
        (start, len, next_cursor)
    }

    fn get_or_build_summary_parent<T: Tokenizer>(
        &mut self,
        raw_bsrc_bytes: &[u8],
        child_ids: &[u32],
        level: EscalationLevel,
        tokenizer: &T,
    ) -> Result<u32, DagError> {
        let key = (child_ids.to_vec(), level);
        if let Some(&existing_id) = self.rollup_cache.get(&key) {
            return Ok(existing_id);
        }
        let created_id = self.build_summary_parent(raw_bsrc_bytes, child_ids, level, tokenizer)?;
        self.rollup_cache.insert(key, created_id);
        Ok(created_id)
    }

    fn build_summary_parent<T: Tokenizer>(
        &mut self,
        raw_bsrc_bytes: &[u8],
        child_ids: &[u32],
        level: EscalationLevel,
        tokenizer: &T,
    ) -> Result<u32, DagError> {
        if child_ids.is_empty() {
            return Err(DagError::StructuralViolation(
                "summary node must reference at least one child",
            ));
        }
        if child_ids.len() > MAX_CHILDREN_PER_NODE {
            return Err(DagError::OverflowGuard(
                "child_count exceeds MAX_CHILDREN_PER_NODE",
            ));
        }
        if self.nodes.len() >= MAX_DAG_NODES {
            return Err(DagError::OverflowGuard("node_count exceeds MAX_DAG_NODES"));
        }
        let next_id = u32::try_from(self.nodes.len())
            .map_err(|_| DagError::OverflowGuard("DAG node count exceeds u32::MAX"))?;

        let mut min_bsrc_start = u64::MAX;
        let mut max_bsrc_end = 0u64;
        let mut min_tok_start = u32::MAX;
        let mut max_tok_end = 0u32;
        let mut max_child_depth = 0u16;
        let mut combined_flags = 0u16;
        let mut first_subj_hash = 0u32;
        let mut combined_inputs = String::new();

        for (idx, &cid) in child_ids.iter().enumerate() {
            if cid >= next_id {
                return Err(DagError::TopologicalViolation {
                    parent_id: next_id,
                    child_id: cid,
                });
            }
            let child = &self.nodes[cid as usize];
            min_bsrc_start = min_bsrc_start.min(child.commitment.bsrc_offset);
            let c_end = child
                .commitment
                .byte_end()
                .ok_or(DagError::OverflowGuard("child bsrc byte_end overflow"))?;
            max_bsrc_end = max_bsrc_end.max(c_end);

            min_tok_start = min_tok_start.min(child.commitment.token_start);
            let t_end = child
                .commitment
                .token_end()
                .ok_or(DagError::OverflowGuard("child token_end overflow"))?;
            max_tok_end = max_tok_end.max(t_end);

            max_child_depth = max_child_depth.max(child.depth);
            combined_flags |= child.scope.scope_flags;
            if first_subj_hash == 0 && child.scope.subj_entity_hash32 != 0 {
                first_subj_hash = child.scope.subj_entity_hash32;
            }
            if idx > 0 && !combined_inputs.is_empty() && !child.summary_text.is_empty() {
                combined_inputs.push('\n');
            }
            combined_inputs.push_str(&child.summary_text);
        }

        let depth = max_child_depth
            .checked_add(1)
            .ok_or(DagError::OverflowGuard("DAG depth exceeds u16::MAX"))?;
        let env_byte_len = u32::try_from(max_bsrc_end - min_bsrc_start)
            .map_err(|_| DagError::OverflowGuard("summary envelope byte_len exceeds u32::MAX"))?;
        let env_tok_len = max_tok_end.saturating_sub(min_tok_start);
        let _ = min_tok_start
            .checked_add(env_tok_len)
            .ok_or(DagError::OverflowGuard("token_start + token_len overflow"))?;
        let _ =
            DagSpanCommitment::slice_bounds(next_id, raw_bsrc_bytes, min_bsrc_start, env_byte_len)?;

        let sha256_prefix = compute_merkle_summary_prefix(
            next_id,
            &self.nodes,
            child_ids,
            min_bsrc_start,
            max_bsrc_end,
            raw_bsrc_bytes,
            Some(&mut self.gap_cache),
        )?;
        let commitment = DagSpanCommitment {
            bsrc_offset: min_bsrc_start,
            byte_len: env_byte_len,
            token_start: min_tok_start,
            token_len: env_tok_len,
            sha256_prefix,
        };

        let scope = SpanScopeRecord {
            heading_rel_back_off: 0,
            subj_entity_hash32: first_subj_hash,
            heading_span_len: 0,
            guard_rel_off: 0,
            guard_byte_len: 0,
            scope_flags: combined_flags,
        };

        let summary_text = match level {
            EscalationLevel::FullSkeleton => {
                build_full_skeleton_natural(&combined_inputs, None, combined_flags)
            }
            EscalationLevel::CompactSignature => {
                let sig_target = (self.config.tau_soft / 2).max(1);
                build_compact_signature_for_dag(
                    &combined_inputs,
                    combined_flags,
                    sig_target,
                    tokenizer,
                )
            }
            EscalationLevel::DeterministicSlice => {
                let handle_only = format_node_active_line(next_id, "");
                let min_required = tokenizer.encode_text(&handle_only).len();
                if min_required > self.config.tau_hard {
                    return Err(DagError::TauHardTooSmall {
                        tau_hard: self.config.tau_hard,
                        min_required,
                    });
                }
                deterministic_slice_for_rendered_node(
                    next_id,
                    &combined_inputs,
                    self.config.tau_hard,
                    tokenizer,
                )
            }
        };

        let rendered_line = format_node_active_line(next_id, &summary_text);
        let rendered_tokens = u32::try_from(tokenizer.encode_text(&rendered_line).len())
            .map_err(|_| DagError::OverflowGuard("rendered_tokens exceeds u32::MAX"))?;

        self.nodes.push(DagNode {
            node_id: next_id,
            depth,
            escalation: Some(level),
            children: child_ids.to_vec(),
            commitment,
            scope,
            summary_text,
            rendered_tokens,
        });
        match level {
            EscalationLevel::FullSkeleton => self.stats.level1_nodes_created += 1,
            EscalationLevel::CompactSignature => self.stats.level2_escalations += 1,
            EscalationLevel::DeterministicSlice => self.stats.level3_escalations += 1,
        }
        if depth > self.stats.max_dag_depth {
            self.stats.max_dag_depth = depth;
        }
        Ok(next_id)
    }
}

// ============================================================================
// Zero-LLM Deterministic Skeletal Feature Extractor (Levels 1, 2, and 3)
// ============================================================================

#[derive(Default)]
struct SkeletalFeatures {
    scopes: Vec<String>,
    identifiers: Vec<String>,
    numbers: Vec<String>,
    salient_clauses: Vec<String>,
    fallback_clause: Option<String>,
    fallback_words: Vec<String>,
    scope_flags: u16,
    has_override: bool,
}

fn strip_leading_scope_banner(line: &str) -> (Vec<String>, &str) {
    let trimmed = line.trim();
    if let Some(rest_after_open) = trimmed.strip_prefix("[§ ") {
        if let Some(close_pos) = rest_after_open.find(']') {
            let inside = &rest_after_open[..close_pos];
            let scopes: Vec<String> = inside
                .split('|')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| truncate_utf8_chars(s, 48))
                .collect();
            let remainder = rest_after_open[close_pos + 1..].trim();
            return (scopes, remainder);
        }
    }
    (Vec::new(), trimmed)
}

fn strip_leading_id_banner(text: &str) -> (Vec<String>, &str) {
    let trimmed = text.trim();
    if let Some(after_id) = trimmed.strip_prefix("id:") {
        if let Some(pipe_pos) = after_id.find(" | ") {
            let id_csv = &after_id[..pipe_pos];
            let ids: Vec<String> = id_csv
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty() && s.len() <= MAX_IDENTIFIER_BYTES)
                .map(ToOwned::to_owned)
                .collect();
            return (ids, after_id[pipe_pos + 3..].trim());
        } else if !after_id.contains(' ') {
            let ids: Vec<String> = after_id
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty() && s.len() <= MAX_IDENTIFIER_BYTES)
                .map(ToOwned::to_owned)
                .collect();
            return (ids, "");
        }
    }
    (Vec::new(), trimmed)
}

fn detect_ast_or_heading_scope(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('#') {
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ') {
            let title = trimmed[hashes..].trim().trim_end_matches('#').trim();
            if !title.is_empty() {
                return Some(truncate_utf8_chars(title, 48));
            }
        }
    }
    if trimmed.starts_with('[')
        && trimmed.ends_with(']')
        && !trimmed.starts_with("[§ ")
        && !trimmed.starts_with("[DAG#")
        && trimmed.len() <= 64
    {
        let inner = trimmed[1..trimmed.len() - 1].trim();
        if !inner.is_empty() {
            return Some(truncate_utf8_chars(inner, 48));
        }
    }
    if (trimmed.starts_with("Section ")
        || trimmed.starts_with("SECTION ")
        || (trimmed.starts_with('第') && (trimmed.contains('条') || trimmed.contains('章'))))
        && trimmed.len() <= 80
        && !trimmed.ends_with('.')
        && !trimmed.ends_with('。')
    {
        return Some(truncate_utf8_chars(trimmed, 48));
    }

    let decl_stripped = trimmed
        .strip_prefix("pub(crate) ")
        .or_else(|| trimmed.strip_prefix("pub "))
        .or_else(|| trimmed.strip_prefix("async "))
        .or_else(|| trimmed.strip_prefix("export "))
        .unwrap_or(trimmed);
    for kw in [
        "fn ",
        "async fn ",
        "struct ",
        "enum ",
        "trait ",
        "impl ",
        "mod ",
        "class ",
        "def ",
        "interface ",
    ] {
        if let Some(after_kw) = decl_stripped.strip_prefix(kw) {
            let name: String = after_kw
                .chars()
                .take_while(|&c| c.is_alphanumeric() || c == '_' || c == ':')
                .take(40)
                .collect();
            if !name.is_empty() {
                let clean_kw = kw.trim();
                return Some(format!("{clean_kw} {}", truncate_utf8_chars(&name, 36)));
            }
        }
    }
    None
}

fn contains_override_marker(text: &str) -> bool {
    for &pat in CJK_OVERRIDE_MARKERS {
        if text.contains(pat) {
            return true;
        }
    }
    for raw in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        if !raw.is_empty() {
            let low = raw.to_ascii_lowercase();
            if ASCII_OVERRIDE_WORDS.contains(&low.as_str()) {
                return true;
            }
        }
    }
    false
}

fn is_numeric_or_relational_token(tok: &str) -> bool {
    if tok.len() > MAX_NUMERIC_TOKEN_BYTES || !tok.bytes().any(|b| b.is_ascii_digit()) {
        return false;
    }
    let first = tok.chars().next().unwrap_or(' ');
    first.is_ascii_digit()
        || matches!(first, '<' | '>' | '=' | '!' | '+' | '-' | '~' | '$' | '¥')
        || (tok.starts_with('v')
            && tok.len() >= 2
            && tok.as_bytes()[1].is_ascii_digit()
            && tok.contains('.'))
}

fn is_identifier_token(tok: &str) -> bool {
    if !(2..=MAX_IDENTIFIER_BYTES).contains(&tok.len()) || is_numeric_or_relational_token(tok) {
        return false;
    }
    if tok.contains(";base64,") || tok.starts_with("data:") {
        return false;
    }
    if matches!(tok, "!NEG" | "?COND" | "@TEMP" | "~DEPR" | "*OVR") {
        return false;
    }
    let has_alpha = tok.chars().any(char::is_alphabetic);
    if !has_alpha {
        return false;
    }
    if tok.contains('_') || tok.contains("::") || tok.contains('/') {
        return true;
    }
    if tok.starts_with('#') && tok[1..].bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if tok.contains('-')
        && tok
            .bytes()
            .any(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
    {
        return true;
    }
    let upper_count = tok.chars().filter(|c| c.is_ascii_uppercase()).count();
    let lower_count = tok.chars().filter(|c| c.is_ascii_lowercase()).count();
    if upper_count >= 2
        || (upper_count >= 1
            && lower_count >= 1
            && tok.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
    {
        let low = tok.to_ascii_lowercase();
        if !ASCII_STOPWORDS.contains(&low.as_str()) {
            return true;
        }
    }
    tok.bytes().any(|b| b.is_ascii_digit()) && tok.is_ascii()
}

fn clean_token_edges(raw: &str) -> &str {
    raw.trim_matches(|c: char| {
        matches!(
            c,
            ',' | ';'
                | '.'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '"'
                | '\''
                | '`'
                | '。'
                | '、'
                | '，'
                | '「'
                | '」'
                | '『'
                | '』'
        )
    })
}

/// $O(\text{max\_chars})$ UTF-8 truncation that never scans megabytes past `max_chars`.
#[inline]
fn truncate_utf8_chars(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => s[..byte_idx].to_string(),
        None => s.to_string(),
    }
}

/// Word-boundary-aware UTF-8 middle elision (`"<head> … <tail>"` within `max_chars` characters),
/// preserving clause-final outcomes, negations (`"failed"`), and parenthetical numeric limits.
fn truncate_utf8_middle(s: &str, max_chars: usize, min_tail_chars: usize) -> String {
    if s.char_indices().nth(max_chars).is_none() {
        return s.to_string();
    }
    if max_chars <= 12 {
        return truncate_utf8_chars(s, max_chars);
    }
    let boundaries: Vec<usize> = s
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(s.len()))
        .collect();
    let total_chars = boundaries.len() - 1;
    // DISCONTIGUOUS_SLICE_JOINER (" … ") is 3 Unicode scalar values and does not trigger
    // sentence/clause splitting on subsequent DAG parent roll-ups.
    let budget = max_chars - 3;
    let tail_chars = min_tail_chars.clamp(1, (budget * 2) / 3);
    let head_chars = budget - tail_chars;

    let mut head_idx = head_chars;
    let min_head_idx = head_chars.saturating_sub(16).max(1);
    while head_idx > min_head_idx {
        let b_pos = boundaries[head_idx];
        let prev_ch = s[..b_pos].chars().next_back().unwrap_or(' ');
        let next_ch = s[b_pos..].chars().next().unwrap_or(' ');
        if prev_ch.is_whitespace() || next_ch.is_whitespace() || !prev_ch.is_ascii_alphanumeric() {
            break;
        }
        head_idx -= 1;
    }

    let raw_tail_start_idx = total_chars - tail_chars;
    let mut tail_idx = raw_tail_start_idx;
    let max_tail_advance = (raw_tail_start_idx + 14).min(total_chars.saturating_sub(1));
    while tail_idx < max_tail_advance {
        let b_pos = boundaries[tail_idx];
        let prev_ch = s[..b_pos].chars().next_back().unwrap_or(' ');
        let next_ch = s[b_pos..].chars().next().unwrap_or(' ');
        if prev_ch.is_whitespace()
            || !prev_ch.is_ascii_alphanumeric()
            || !next_ch.is_ascii_alphanumeric()
        {
            break;
        }
        tail_idx += 1;
    }

    let head = s[..boundaries[head_idx]].trim_end();
    let tail = s[boundaries[tail_idx]..].trim_start();
    format!("{head}{DISCONTIGUOUS_SLICE_JOINER}{tail}")
}

/// Enforce the hard [`MAX_NODE_SUMMARY_BYTES`] UTF-8 byte cap on any generated node summary.
#[inline]
fn clamp_summary_bytes(mut s: String) -> String {
    if s.len() <= MAX_NODE_SUMMARY_BYTES {
        return s;
    }
    let mut cut = MAX_NODE_SUMMARY_BYTES;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    s.truncate(cut);
    let trimmed_len = s.trim_end().len();
    s.truncate(trimmed_len);
    s
}

#[inline]
fn is_base64_payload_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'_' | b'-' | b'%')
}

#[inline]
fn has_oversized_ascii_run(line: &str, max_run: usize) -> bool {
    if line.len() <= max_run {
        return false;
    }
    let mut run = 0usize;
    for b in line.bytes() {
        if b.is_ascii() && !b.is_ascii_whitespace() {
            run += 1;
            if run > max_run {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

/// Strip giant inline `;base64,<payload>` data-URL blobs and multi-kilobyte unspaced ASCII
/// blobs in $O(|line|)$ during skeletal summary extraction (zero allocation on normal prose),
/// while `.bsrc` retains 100% of the verbatim source bytes.
fn strip_inline_base64_blobs(line: &str) -> Cow<'_, str> {
    const MARKER: &str = ";base64,";
    const MAX_UNSPACED_ASCII_RUN: usize = 512;
    let has_b64 = line.contains(MARKER);
    if !has_b64 && !has_oversized_ascii_run(line, MAX_UNSPACED_ASCII_RUN) {
        return Cow::Borrowed(line);
    }

    let mut stage = String::with_capacity(line.len().min(512));
    if has_b64 {
        let bytes = line.as_bytes();
        let mut cursor = 0usize;
        while let Some(rel) = line[cursor..].find(MARKER) {
            let payload_start = cursor + rel + MARKER.len();
            stage.push_str(&line[cursor..payload_start]);
            let mut payload_end = payload_start;
            while payload_end < bytes.len() && is_base64_payload_byte(bytes[payload_end]) {
                payload_end += 1;
            }
            if payload_end - payload_start > 32 {
                stage.push_str("<base64>");
            } else {
                stage.push_str(&line[payload_start..payload_end]);
            }
            cursor = payload_end;
        }
        stage.push_str(&line[cursor..]);
    } else {
        stage.push_str(line);
    }

    if !has_oversized_ascii_run(&stage, MAX_UNSPACED_ASCII_RUN) {
        return Cow::Owned(stage);
    }

    let mut collapsed = String::with_capacity(stage.len().min(512));
    let mut idx = 0usize;
    let sbytes = stage.as_bytes();
    while idx < sbytes.len() {
        if sbytes[idx].is_ascii() && !sbytes[idx].is_ascii_whitespace() {
            let run_start = idx;
            while idx < sbytes.len() && sbytes[idx].is_ascii() && !sbytes[idx].is_ascii_whitespace()
            {
                idx += 1;
            }
            if idx - run_start > MAX_UNSPACED_ASCII_RUN {
                collapsed.push_str("<blob>");
            } else {
                collapsed.push_str(&stage[run_start..idx]);
            }
        } else {
            let ch = stage[idx..].chars().next().unwrap();
            collapsed.push(ch);
            idx += ch.len_utf8();
        }
    }
    Cow::Owned(collapsed)
}

#[inline]
fn trim_skeletal_clause_bounds(stmt: &str, mut s: usize, mut e: usize) -> (usize, usize) {
    s = s.min(stmt.len());
    e = e.min(stmt.len());
    while s < e && !stmt.is_char_boundary(s) {
        s += 1;
    }
    while e > s && !stmt.is_char_boundary(e) {
        e -= 1;
    }
    while s < e {
        let ch = stmt[s..e].chars().next().unwrap();
        if ch.is_whitespace() || matches!(ch, ',' | ';' | ':' | '、' | '，') {
            s += ch.len_utf8();
        } else {
            break;
        }
    }
    while e > s {
        let ch = stmt[s..e].chars().next_back().unwrap();
        if ch.is_whitespace() {
            e -= ch.len_utf8();
        } else {
            break;
        }
    }
    (s, e)
}

/// Numeric-group-aware and balanced-parenthesis-aware clause splitter for zero-LLM skeletal
/// extraction: preserves balanced parenthetical qualifiers (`(scheduled window)`), digit-grouped
/// numbers (`5,000`, `1,234,567`), timestamps (`09:00`), Rust paths (`::`), and URL schemes (`://`).
fn split_skeletal_clauses(stmt: &str) -> Vec<(usize, usize)> {
    let bytes = stmt.as_bytes();
    let mut clauses: Vec<(usize, usize)> = Vec::new();
    let mut cur_start = 0usize;
    let mut remaining_closers = stmt.chars().filter(|&c| matches!(c, ')' | '）')).count();
    let mut paren_depth = 0usize;

    for (idx, ch) in stmt.char_indices() {
        if matches!(ch, '(' | '（') {
            if remaining_closers > paren_depth {
                paren_depth += 1;
            }
            continue;
        }
        if matches!(ch, ')' | '）') {
            remaining_closers = remaining_closers.saturating_sub(1);
            paren_depth = paren_depth.saturating_sub(1);
            continue;
        }
        if paren_depth > 0 && ch != '\n' {
            continue;
        }

        let is_delim = if ch == ',' {
            let prev_digit = idx
                .checked_sub(1)
                .and_then(|p| bytes.get(p))
                .is_some_and(u8::is_ascii_digit);
            let next_digit = bytes.get(idx + 1).is_some_and(u8::is_ascii_digit);
            !(prev_digit && next_digit)
        } else if ch == ':' {
            let prev_b = idx.checked_sub(1).and_then(|p| bytes.get(p)).copied();
            let next_b = bytes.get(idx + 1).copied();
            let is_time_or_ratio = prev_b.is_some_and(|b| b.is_ascii_digit())
                && next_b.is_some_and(|b| b.is_ascii_digit());
            let is_double_colon = prev_b == Some(b':') || next_b == Some(b':');
            let is_url_scheme = stmt[idx..].starts_with("://");
            !is_time_or_ratio && !is_double_colon && !is_url_scheme
        } else {
            matches!(ch, ';' | '—' | '–' | '、' | '，' | '；' | '：' | '\n')
        };
        if is_delim {
            let (ts, te) = trim_skeletal_clause_bounds(stmt, cur_start, idx);
            if ts < te {
                clauses.push((ts, te));
            }
            cur_start = idx + ch.len_utf8();
        }
    }
    let (ts, te) = trim_skeletal_clause_bounds(stmt, cur_start, stmt.len());
    if ts < te {
        clauses.push((ts, te));
    }
    if clauses.is_empty() && !stmt.is_empty() {
        clauses.push((0, stmt.len()));
    }
    clauses
}

const SUBORDINATE_GUARD_PREFIXES: &[&str] = &[
    "without",
    "except",
    "absent",
    "barring",
    "in case",
    "in the event",
    "on error",
    "on failure",
    "on timeout",
    "otherwise",
    "as long as",
    "so long as",
    "during",
    "while",
    "once",
    "upon",
];

/// Participial/conditional clause openers that act as subordinate guards when paired with
/// a comma-separated main clause (`clause_count >= 2`), e.g. `"Pending approval, keep offline."`,
/// `"Given a valid token, allow access."`, `"Failing verification, abort deployment."`.
const MULTICLAUSE_PARTICIPIAL_GUARD_PREFIXES: &[&str] = &[
    "pending",
    "given",
    "failing",
    "provided",
    "considering",
    "notwithstanding",
];

#[inline]
fn is_hiragana_attributive_before_guard(ch: char) -> bool {
    matches!(
        ch,
        'る' | 'う' | 'く' | 'ぐ' | 'す' | 'つ' | 'ぬ' | 'ぶ' | 'む' | 'い' | 'た' | 'だ' | 'な'
    )
}

#[inline]
fn is_katakana_activity_char(ch: char) -> bool {
    ('\u{30A1}'..='\u{30FA}').contains(&ch) || ch == 'ー'
}

/// Japanese operational/verbal-noun activity stems that form temporal `<activity>中は`
/// ("while <activity> is in progress") guards, avoiding lexical `-中` compounds such as
/// `"一極集中は"`, `"熱中は"`, `"夢中は"`, `"命中は"`, or time/place nouns (`"午前中は"`, `"日中は"`).
const CJK_ACTIVITY_CHU_STEMS: &[&str] = &[
    "作業",
    "処理",
    "実行",
    "移行",
    "起動",
    "再起動",
    "停止",
    "休止",
    "中断",
    "更新",
    "変更",
    "同期",
    "圧縮",
    "展開",
    "検証",
    "確認",
    "調査",
    "検査",
    "監査",
    "工事",
    "保守",
    "点検",
    "修理",
    "改修",
    "復旧",
    "障害",
    "待機",
    "準備",
    "通信",
    "接続",
    "切断",
    "転送",
    "送信",
    "受信",
    "配信",
    "配布",
    "収集",
    "集計",
    "稼働",
    "運用",
    "運転",
    "動作",
    "計算",
    "解析",
    "分析",
    "学習",
    "推論",
    "審査",
    "承認",
    "申請",
    "制限",
    "規制",
    "凍結",
    "閉鎖",
    "封鎖",
    "隔離",
    "避難",
    "充電",
    "放電",
    "給電",
    "停電",
    "録音",
    "録画",
    "放送",
    "通話",
    "会議",
    "交渉",
    "協議",
    "審議",
    "試験",
    "実験",
    "訓練",
    "演習",
    "削除",
    "初期化",
    "復元",
    "構築",
    "編成",
    "移動",
    "搬送",
    "輸送",
    "配送",
    "清掃",
    "消毒",
];

/// Returns `true` when the enclosing Japanese sentence ends in a past-tense observation
/// predicate (`"でした"`, `"だった"`, `"ました"`, `"ていた"`, `"ていました"`, `"なかった"`),
/// regardless of internal commas (e.g. both `"作業中はサーバーが静かでした。"` and
/// `"作業中は、サーバーが静かでした。"`).
fn is_cjk_past_observation_sentence(sentence: &str) -> bool {
    let trimmed = sentence.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '。' | '．' | '.' | '」' | '』' | ')' | '）')
    });
    trimmed.ends_with("でした")
        || trimmed.ends_with("だった")
        || trimmed.ends_with("ました")
        || trimmed.ends_with("ていた")
        || trimmed.ends_with("ていました")
        || trimmed.ends_with("なかった")
}

/// Match Japanese `<activity>中は` temporal guards (`"メンテナンス中は"`, `"作業中は"`, `"移行中は"`)
/// when `"中は"` is preceded by 2+ Katakana characters or an explicit activity stem, while
/// excluding lexical `-中` compounds (`"東京一極集中は"`), `"の中は"` (`"世の中は"`), non-activity
/// nouns (`"日中は"`, `"午前中は"`), and past-tense observation sentences.
fn has_cjk_activity_chu_guard(clause: &str, sentence: &str) -> bool {
    const PAT: &str = "中は";
    if is_cjk_past_observation_sentence(sentence) {
        return false;
    }
    let mut search_from = 0usize;
    while let Some(rel) = clause[search_from..].find(PAT) {
        let hit = search_from + rel;
        let prefix = &clause[..hit];
        let kata_run = prefix
            .chars()
            .rev()
            .take_while(|&c| is_katakana_activity_char(c))
            .count();
        if kata_run >= 2 {
            return true;
        }
        if CJK_ACTIVITY_CHU_STEMS
            .iter()
            .any(|stem| prefix.ends_with(stem))
        {
            return true;
        }
        search_from = hit + PAT.len();
    }
    false
}

/// Match CJK temporal/conditional relational nouns (`"間は"`, `"際は"`, `"時は"`, `"ときは"`)
/// ONLY when preceded by genitive `"の"` (excluding demonstratives `"この"/"その"/"あの"/"どの"`)
/// or a hiragana verb/adjective attributive inflection (e.g. `"続く間は"`, `"動いている間は"`),
/// avoiding kanji compound nouns such as `"所要時間は"`, `"期間は"`, `"実際は"`, or `"日時は"`.
fn has_contextual_cjk_noun_guard(s: &str, suffix: &str) -> bool {
    let mut search_from = 0usize;
    while let Some(rel) = s[search_from..].find(suffix) {
        let hit = search_from + rel;
        let prefix = &s[..hit];
        if let Some(prev) = prefix.chars().next_back() {
            if prev == 'の' {
                let before_no = &prefix[..prefix.len() - prev.len_utf8()];
                let prev2 = before_no.chars().next_back();
                if prev2.is_some() && !matches!(prev2, Some('こ' | 'そ' | 'あ' | 'ど')) {
                    return true;
                }
            } else if is_hiragana_attributive_before_guard(prev) && !prefix.ends_with("ひる") {
                return true;
            }
        }
        search_from = hit + suffix.len();
    }
    false
}

fn has_cjk_nakereba_conditional(s: &str) -> bool {
    const PAT: &str = "なければ";
    let mut search_from = 0usize;
    while let Some(rel) = s[search_from..].find(PAT) {
        let after = &s[search_from + rel + PAT.len()..];
        // Exclude Japanese deontic obligation idioms ("しなければならない" / "なければいけない").
        if !after.starts_with("なら") && !after.starts_with("いけ") {
            return true;
        }
        search_from += rel + PAT.len();
    }
    false
}

const ENGLISH_CLAUSE_AUX_OR_MODAL_WORDS: &[&str] = &[
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "am",
    "must",
    "shall",
    "should",
    "will",
    "would",
    "can",
    "cannot",
    "could",
    "may",
    "might",
    "ought",
    "do",
    "does",
    "did",
    "don't",
    "doesn't",
    "didn't",
    "won't",
    "can't",
    "shouldn't",
    "mustn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "has",
    "have",
    "had",
    "hasn't",
    "haven't",
    "hadn't",
    "not",
    "never",
    "please",
];

const ENGLISH_IMPERATIVE_ACTION_VERBS: &[&str] = &[
    "keep",
    "allow",
    "permit",
    "grant",
    "deny",
    "reject",
    "block",
    "abort",
    "cancel",
    "stop",
    "halt",
    "pause",
    "resume",
    "suspend",
    "defer",
    "delay",
    "hold",
    "wait",
    "retry",
    "skip",
    "omit",
    "bypass",
    "drop",
    "drain",
    "flush",
    "clear",
    "reset",
    "close",
    "shut",
    "kill",
    "terminate",
    "disable",
    "enable",
    "lock",
    "unlock",
    "freeze",
    "unfreeze",
    "route",
    "redirect",
    "forward",
    "switch",
    "fail",
    "fallback",
    "return",
    "send",
    "emit",
    "log",
    "notify",
    "alert",
    "escalate",
    "use",
    "apply",
    "enforce",
    "require",
    "verify",
    "check",
    "validate",
    "run",
    "execute",
    "start",
    "restart",
    "reboot",
    "roll",
    "rollback",
    "revert",
    "restore",
    "purge",
    "evict",
    "throttle",
    "limit",
    "cap",
    "isolate",
    "quarantine",
    "mark",
    "set",
    "leave",
    "stay",
    "remain",
    "continue",
    "proceed",
    "treat",
    "make",
    "put",
    "take",
    "give",
];

const ENGLISH_DECLARATIVE_FINITE_VERBS: &[&str] = &[
    "remains",
    "remain",
    "stays",
    "stay",
    "becomes",
    "become",
    "continues",
    "continue",
    "fails",
    "fail",
    "stops",
    "stop",
    "blocks",
    "block",
    "rejects",
    "reject",
    "allows",
    "allow",
    "denies",
    "deny",
    "drops",
    "drop",
    "returns",
    "return",
    "routes",
    "route",
    "runs",
    "run",
    "uses",
    "use",
    "requires",
    "require",
    "needs",
    "need",
    "holds",
    "hold",
    "waits",
    "wait",
    "applies",
    "apply",
    "takes",
    "take",
];

const ENGLISH_NON_IMPERATIVE_LEADING_WORDS: &[&str] = &[
    "the", "a", "an", "this", "that", "these", "those", "all", "any", "no", "some", "each",
    "every", "both", "many", "few", "more", "most", "other", "such", "old", "new", "open",
    "active", "idle", "stale", "dead", "live", "raw", "bad", "good", "high", "low", "long",
    "short", "full", "empty", "extra", "prior", "recent", "current", "local", "remote",
];

/// Heuristic check confirming that an English span looks like an independent main clause
/// (imperative command or finite subject-predicate clause) rather than a bare coordinate
/// noun-list item such as `"completed jobs"` or `"open sockets"`.
fn is_english_independent_main_clause(raw_clause: &str) -> bool {
    let mut s = raw_clause.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '.' | '!' | '?' | '"' | '\'' | '`' | ')' | '(')
    });
    for conj in ["then ", "but ", "yet "] {
        if s.len() > conj.len() && s[..conj.len()].eq_ignore_ascii_case(conj) {
            s = s[conj.len()..].trim_start();
            break;
        }
    }
    if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
        return false;
    }
    let words: Vec<String> = s
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'' && c != '-')
        .filter(|w| !w.is_empty())
        .take(16)
        .map(str::to_ascii_lowercase)
        .collect();
    if words.len() < 2 {
        return false;
    }
    if words
        .iter()
        .any(|w| ENGLISH_CLAUSE_AUX_OR_MODAL_WORDS.contains(&w.as_str()))
    {
        return true;
    }
    let w0 = words[0].as_str();
    if matches!(w0, "we" | "you" | "they" | "it" | "he" | "she" | "there") {
        return true;
    }
    let verb_idx = if w0.ends_with("ly") && words.len() >= 3 {
        1
    } else {
        0
    };
    let v = words[verb_idx].as_str();
    if ENGLISH_IMPERATIVE_ACTION_VERBS.contains(&v) {
        return true;
    }
    if !v.ends_with("ed")
        && !v.ends_with("ing")
        && (!v.ends_with('s') || v.ends_with("ss"))
        && !ENGLISH_NON_IMPERATIVE_LEADING_WORDS.contains(&v)
        && words
            .get(verb_idx + 1)
            .map(String::as_str)
            .is_some_and(|next_w| {
                matches!(
                    next_w,
                    "the"
                        | "a"
                        | "an"
                        | "this"
                        | "that"
                        | "these"
                        | "those"
                        | "all"
                        | "any"
                        | "it"
                        | "them"
                        | "to"
                        | "from"
                        | "into"
                        | "onto"
                        | "with"
                        | "without"
                ) || next_w.as_bytes()[0].is_ascii_digit()
            })
    {
        return true;
    }
    if matches!(
        w0,
        "the" | "a" | "an" | "this" | "that" | "these" | "those" | "all" | "any" | "each" | "every"
    ) && words.len() >= 3
    {
        if words[1..]
            .iter()
            .any(|w| ENGLISH_DECLARATIVE_FINITE_VERBS.contains(&w.as_str()))
        {
            return true;
        }
        if words.len() >= 4
            && words[2..].iter().any(|w| {
                matches!(
                    w.as_str(),
                    "to" | "from"
                        | "into"
                        | "with"
                        | "without"
                        | "by"
                        | "until"
                        | "the"
                        | "a"
                        | "an"
                )
            })
        {
            return true;
        }
    }
    false
}

/// Confirms that a participial guard candidate (`"Pending ..."`, `"Given ..."`, `"Failing ..."`)
/// is paired via comma/dash punctuation with a genuine independent main clause rather than
/// forming part of a coordinate noun-phrase enumeration (`"Pending requests, completed jobs, and failed tasks total 12."`).
fn has_paired_independent_main_clause(
    sentence: &str,
    raw_spans: &[(usize, usize)],
    clause_idx: usize,
) -> bool {
    let m = raw_spans.len();
    if m < 2 || clause_idx >= m {
        return false;
    }
    let starts_with_coord_conj = |span: (usize, usize)| -> bool {
        let t = sentence[span.0..span.1].trim_start();
        (t.len() > 4 && t[..4].eq_ignore_ascii_case("and "))
            || (t.len() > 3 && t[..3].eq_ignore_ascii_case("or "))
    };
    let is_comma_or_dash_gap = |left_end: usize, right_start: usize| -> bool {
        if left_end > right_start || right_start > sentence.len() {
            return false;
        }
        let gap = &sentence[left_end..right_start];
        (gap.contains(',') || gap.contains('—') || gap.contains('–'))
            && !gap.contains(':')
            && !gap.contains(';')
    };

    if starts_with_coord_conj(raw_spans[clause_idx]) {
        return false;
    }
    if clause_idx == 0 {
        if !is_comma_or_dash_gap(raw_spans[0].1, raw_spans[1].0) {
            return false;
        }
        if starts_with_coord_conj(raw_spans[1]) {
            return false;
        }
        is_english_independent_main_clause(&sentence[raw_spans[1].0..raw_spans[1].1])
    } else {
        if !is_comma_or_dash_gap(raw_spans[clause_idx - 1].1, raw_spans[clause_idx].0) {
            return false;
        }
        let prev = &sentence[raw_spans[clause_idx - 1].0..raw_spans[clause_idx - 1].1];
        let first = &sentence[raw_spans[0].0..raw_spans[0].1];
        if clause_idx + 1 < m && starts_with_coord_conj(raw_spans[m - 1]) {
            return is_english_independent_main_clause(first)
                && is_english_independent_main_clause(prev);
        }
        is_english_independent_main_clause(prev) || is_english_independent_main_clause(first)
    }
}

/// Returns extra scope flags (`SCOPE_CONDITIONAL` and/or `SCOPE_TEMPORAL_BOUND`, or `0` if none)
/// contributed by subordinate guard syntax not covered by `span_scope::scan_guard_triggers`.
fn detect_subordinate_guard_flag(
    clause: &str,
    sentence: &str,
    raw_spans: &[(usize, usize)],
    clause_idx: usize,
) -> u16 {
    let mut flags = 0u16;
    let raw_trimmed = clause.trim_start_matches(|c: char| {
        c.is_whitespace() || matches!(c, '-' | '*' | '"' | '\'' | '`' | '「' | '『')
    });
    let raw_lower: String = raw_trimmed
        .chars()
        .take(24)
        .collect::<String>()
        .to_ascii_lowercase();
    let raw_lb = raw_lower.as_bytes();
    if raw_spans.len() >= 2 {
        for &prefix in MULTICLAUSE_PARTICIPIAL_GUARD_PREFIXES {
            let pb = prefix.as_bytes();
            if raw_lb.starts_with(pb)
                && (raw_lb.len() == pb.len() || !raw_lb[pb.len()].is_ascii_alphanumeric())
                && has_paired_independent_main_clause(sentence, raw_spans, clause_idx)
            {
                flags |= SCOPE_CONDITIONAL;
                break;
            }
        }
    }

    let mut s = raw_trimmed;
    let lower_head: String = s.chars().take(32).collect::<String>().to_ascii_lowercase();
    for conj in ["and ", "or ", "but ", "yet "] {
        if lower_head.starts_with(conj) {
            s = s[conj.len()..].trim_start();
            break;
        }
    }
    let lower: String = s.chars().take(24).collect::<String>().to_ascii_lowercase();
    let lb = lower.as_bytes();
    for &prefix in SUBORDINATE_GUARD_PREFIXES {
        let pb = prefix.as_bytes();
        if lb.starts_with(pb) && (lb.len() == pb.len() || !lb[pb.len()].is_ascii_alphanumeric()) {
            flags |= SCOPE_CONDITIONAL;
            break;
        }
    }
    if s.contains("なしでは") || s.contains("ないとき") || has_cjk_nakereba_conditional(s) {
        flags |= SCOPE_CONDITIONAL;
    } else {
        for suffix in ["間は", "際は", "時は", "ときは"] {
            if has_contextual_cjk_noun_guard(s, suffix) {
                flags |= SCOPE_CONDITIONAL;
                break;
            }
        }
    }
    if has_cjk_activity_chu_guard(s, sentence) {
        flags |= SCOPE_TEMPORAL_BOUND;
    }
    flags
}

fn clause_tail_has_salient_constraint(tail: &str) -> bool {
    if tail
        .bytes()
        .any(|b| b.is_ascii_digit() || matches!(b, b'(' | b')' | b'<' | b'>' | b'=' | b'%' | b'$'))
    {
        return true;
    }
    if tail.contains('（') || tail.contains('）') || tail.contains('¥') {
        return true;
    }
    let (t_flags, _) = scan_guard_triggers(tail);
    t_flags != 0 || contains_override_marker(tail)
}

/// Format a non-conditional salient clause while preserving trailing numeric/parenthetical
/// constraints that appear past char 120 (e.g. `"... (with a maximum of 500 connections)."`).
fn format_non_guard_salient_clause(clause: &str) -> String {
    if clause.char_indices().nth(120).is_none() {
        return clause.to_string();
    }
    let tail_probe_start = clause
        .char_indices()
        .nth(80)
        .map_or(clause.len(), |(idx, _)| idx);
    if !clause_tail_has_salient_constraint(&clause[tail_probe_start..]) {
        return truncate_utf8_chars(clause, 120);
    }
    if clause.char_indices().nth(240).is_none() {
        return clause.to_string();
    }
    let boundaries: Vec<usize> = clause
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(clause.len()))
        .collect();
    let total_chars = boundaries.len() - 1;
    let mut min_tail_chars = 80usize;
    let search_start = total_chars.saturating_sub(120);
    for c_idx in search_start..total_chars {
        let ch = clause[boundaries[c_idx]..].chars().next().unwrap_or(' ');
        if matches!(ch, '(' | '（') {
            min_tail_chars = (total_chars - c_idx).clamp(48, 120);
            break;
        }
    }
    truncate_utf8_middle(clause, 220, min_tail_chars)
}

fn extract_skeletal_features(
    text: &str,
    heading_hint: Option<&str>,
    extra_scope_flags: u16,
) -> SkeletalFeatures {
    let mut feat = SkeletalFeatures {
        scope_flags: extra_scope_flags,
        ..Default::default()
    };

    let mut seen_scopes: BTreeSet<String> = BTreeSet::new();
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();
    let mut seen_nums: BTreeSet<String> = BTreeSet::new();
    let mut seen_clauses: BTreeSet<String> = BTreeSet::new();
    let mut seen_words: BTreeSet<String> = BTreeSet::new();

    if let Some(h) = heading_hint {
        let clean_h = h.trim().trim_start_matches('#').trim();
        if !clean_h.is_empty() {
            let trunc_h = truncate_utf8_chars(clean_h, 48);
            if seen_scopes.insert(trunc_h.clone()) {
                feat.scopes.push(trunc_h);
            }
        }
    }

    for raw_line in text.lines() {
        let trimmed_line = raw_line.trim();
        if trimmed_line.is_empty() {
            continue;
        }
        let sanitized_cow = strip_inline_base64_blobs(trimmed_line);
        let sanitized_line = sanitized_cow.as_ref();

        let (banner_scopes, after_scope) = strip_leading_scope_banner(sanitized_line);
        for sc in banner_scopes {
            if seen_scopes.insert(sc.clone()) && feat.scopes.len() < 6 {
                feat.scopes.push(sc);
            }
        }
        if after_scope.is_empty() {
            continue;
        }

        if let Some(detected_scope) = detect_ast_or_heading_scope(after_scope) {
            if seen_scopes.insert(detected_scope.clone()) && feat.scopes.len() < 6 {
                feat.scopes.push(detected_scope);
            }
            if after_scope.starts_with('#') {
                continue;
            }
        }

        let (banner_ids, body_line) = strip_leading_id_banner(after_scope);
        for bid in banner_ids {
            if bid.len() <= MAX_IDENTIFIER_BYTES
                && seen_ids.insert(bid.clone())
                && feat.identifiers.len() < 64
            {
                feat.identifiers.push(bid);
            }
        }
        if body_line.is_empty() {
            continue;
        }

        for marker in body_line.split_whitespace() {
            match marker {
                "!NEG" => feat.scope_flags |= SCOPE_NEGATED,
                "?COND" => feat.scope_flags |= SCOPE_CONDITIONAL,
                "@TEMP" => feat.scope_flags |= SCOPE_TEMPORAL_BOUND,
                "~DEPR" => feat.scope_flags |= SCOPE_DEPRECATED,
                "*OVR" => feat.has_override = true,
                _ => {}
            }
        }

        let (line_flags, _) = scan_guard_triggers(body_line);
        feat.scope_flags |= line_flags;
        if contains_override_marker(body_line) {
            feat.has_override = true;
        }

        let mut bt_rest = body_line;
        while let Some(open_bt) = bt_rest.find('`') {
            let after_open = &bt_rest[open_bt + 1..];
            if let Some(close_bt) = after_open.find('`') {
                let code_tok = after_open[..close_bt].trim();
                if !code_tok.is_empty()
                    && code_tok.len() <= 40.min(MAX_IDENTIFIER_BYTES)
                    && !code_tok.contains(' ')
                    && seen_ids.insert(code_tok.to_string())
                    && feat.identifiers.len() < 64
                {
                    feat.identifiers.push(code_tok.to_string());
                }
                bt_rest = &after_open[close_bt + 1..];
            } else {
                break;
            }
        }

        for (open_q, close_q) in [('「', '」'), ('『', '』')] {
            let mut q_rest = body_line;
            while let Some(op) = q_rest.find(open_q) {
                let after_op = &q_rest[op + open_q.len_utf8()..];
                if let Some(cl) = after_op.find(close_q) {
                    let inner = after_op[..cl].trim();
                    if !inner.is_empty()
                        && inner.len() <= MAX_IDENTIFIER_BYTES
                        && inner.chars().nth(20).is_none()
                        && seen_ids.insert(inner.to_string())
                        && feat.identifiers.len() < 64
                    {
                        feat.identifiers.push(inner.to_string());
                    }
                    q_rest = &after_op[cl + close_q.len_utf8()..];
                } else {
                    break;
                }
            }
        }
        for particle in ["は", "が"] {
            if let Some(p_idx) = body_line.find(particle) {
                let left = body_line[..p_idx]
                    .rsplit(['。', '、', '，', ' ', '　', ';'])
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c: char| !c.is_alphanumeric() && c < '\u{3000}');
                if left.len() <= MAX_IDENTIFIER_BYTES {
                    let char_cnt = left.chars().take(15).count();
                    if (2..=14).contains(&char_cnt)
                        && !left.ends_with("ですが")
                        && !left.contains("雑談")
                        && seen_ids.insert(left.to_string())
                        && feat.identifiers.len() < 64
                    {
                        feat.identifiers.push(left.to_string());
                    }
                }
            }
        }

        let mut prev_op: Option<&str> = None;
        for raw_tok in body_line.split_whitespace() {
            if matches!(raw_tok, "=" | "==" | "!=" | "<=" | ">=" | "<" | ">") {
                prev_op = Some(raw_tok);
                continue;
            }
            if raw_tok.contains(";base64,") || raw_tok.contains("<base64>") {
                if let Some(alt_open) = raw_tok.strip_prefix("![") {
                    if let Some(alt_close) = alt_open.find("](") {
                        let alt = clean_token_edges(&alt_open[..alt_close]);
                        if is_identifier_token(alt)
                            && seen_ids.insert(alt.to_string())
                            && feat.identifiers.len() < 64
                        {
                            feat.identifiers.push(alt.to_string());
                        }
                    }
                }
                prev_op = None;
                continue;
            }
            let tok = clean_token_edges(raw_tok);
            if tok.is_empty() {
                prev_op = None;
                continue;
            }
            if is_numeric_or_relational_token(tok) {
                let num_expr = if let Some(op) = prev_op.take() {
                    format!("{op}{tok}")
                } else {
                    tok.to_string()
                };
                if num_expr.len() <= MAX_NUMERIC_TOKEN_BYTES
                    && seen_nums.insert(num_expr.clone())
                    && feat.numbers.len() < 512
                {
                    feat.numbers.push(num_expr);
                }
                continue;
            }
            prev_op = None;

            if tok.len() > MAX_IDENTIFIER_BYTES + MAX_NUMERIC_TOKEN_BYTES {
                continue;
            }

            if let Some(eq_idx) = tok.find('=') {
                let lhs = &tok[..eq_idx];
                let rhs = &tok[eq_idx..];
                if !lhs.is_empty()
                    && lhs.len() <= MAX_IDENTIFIER_BYTES
                    && seen_ids.insert(lhs.to_string())
                    && feat.identifiers.len() < 64
                {
                    feat.identifiers.push(lhs.to_string());
                }
                if rhs.len() <= MAX_NUMERIC_TOKEN_BYTES
                    && rhs.bytes().any(|b| b.is_ascii_digit())
                    && seen_nums.insert(rhs.to_string())
                    && feat.numbers.len() < 512
                {
                    feat.numbers.push(rhs.to_string());
                }
                continue;
            }

            if is_identifier_token(tok) {
                if seen_ids.insert(tok.to_string()) && feat.identifiers.len() < 64 {
                    feat.identifiers.push(tok.to_string());
                }
            } else if feat.fallback_words.len() < 4 && tok.len() <= MAX_FALLBACK_WORD_BYTES {
                let low = tok.to_ascii_lowercase();
                if tok.chars().nth(1).is_some()
                    && !ASCII_STOPWORDS.contains(&low.as_str())
                    && seen_words.insert(low)
                {
                    feat.fallback_words.push(tok.to_string());
                }
            }
        }

        for sentence in split_sentences_light(body_line) {
            let raw_spans: Vec<(usize, usize)> = split_skeletal_clauses(sentence)
                .into_iter()
                .filter(|&(cs, ce)| {
                    let c = sentence[cs..ce].trim();
                    !c.is_empty() && !matches!(c, "<base64>" | "<blob>")
                })
                .collect();
            if feat.fallback_clause.is_none() && !raw_spans.is_empty() {
                feat.fallback_clause = Some(truncate_utf8_chars(sentence.trim(), 120));
            }
            let mut clauses: Vec<(usize, usize, bool, bool)> = Vec::with_capacity(raw_spans.len());
            for (clause_idx, &(cs, ce)) in raw_spans.iter().enumerate() {
                let clause = sentence[cs..ce].trim();
                let (c_flags, _) = scan_guard_triggers(clause);
                let sub_guard_flag =
                    detect_subordinate_guard_flag(clause, sentence, &raw_spans, clause_idx);
                if sub_guard_flag != 0 {
                    feat.scope_flags |= sub_guard_flag;
                }
                let c_ovr = contains_override_marker(clause);
                let c_num = clause.bytes().any(|b| b.is_ascii_digit());
                let is_guard = (c_flags & (SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND)) != 0
                    || sub_guard_flag != 0;
                let is_salient = c_flags != 0 || c_ovr || c_num || is_guard;
                clauses.push((cs, ce, is_guard, is_salient));
            }

            let m = clauses.len();
            if m == 0 {
                continue;
            }

            if clauses.iter().any(|c| c.2) {
                // Any guard clause (conditional, temporal, or subordinate prepositional guard)
                // governs the entire rule sentence (`0..m`), keeping all paired action clauses coupled.
                let span_s = clauses[0].0;
                let span_e = clauses[m - 1].1;
                let merged = sentence[span_s..span_e].trim();
                let coupled = if merged.char_indices().nth(512).is_none() {
                    merged.to_string()
                } else if m == 1 {
                    truncate_utf8_middle(merged, 512, 96)
                } else {
                    let action_cap = (360 / m).max(96);
                    let parts: Vec<String> = clauses
                        .iter()
                        .map(|&(cs, ce, is_guard_clause, _)| {
                            let c_trimmed = sentence[cs..ce].trim();
                            if is_guard_clause {
                                // Guard/condition clauses receive priority budget (<= 240 chars intact)
                                // and middle-elide verbose interiors so clause-final outcomes ("failed") survive.
                                truncate_utf8_middle(c_trimmed, 240, 60)
                            } else {
                                truncate_utf8_middle(c_trimmed, action_cap, 45)
                            }
                        })
                        .collect();
                    parts.join(", ")
                };
                if !coupled.is_empty()
                    && seen_clauses.insert(coupled.clone())
                    && feat.salient_clauses.len() < 16
                {
                    feat.salient_clauses.push(coupled);
                }
            } else {
                for &(cs, ce, _, is_salient) in &clauses {
                    if is_salient {
                        let norm_c = format_non_guard_salient_clause(sentence[cs..ce].trim());
                        if seen_clauses.insert(norm_c.clone()) && feat.salient_clauses.len() < 16 {
                            feat.salient_clauses.push(norm_c);
                        }
                    }
                }
            }
        }
    }

    feat
}

fn split_sentences_light(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = line.as_bytes();
    let mut remaining_closers = line.chars().filter(|&c| matches!(c, ')' | '）')).count();
    let mut paren_depth = 0usize;
    for (idx, ch) in line.char_indices() {
        if matches!(ch, '(' | '（') {
            if remaining_closers > paren_depth {
                paren_depth += 1;
            }
            continue;
        }
        if matches!(ch, ')' | '）') {
            remaining_closers = remaining_closers.saturating_sub(1);
            paren_depth = paren_depth.saturating_sub(1);
            continue;
        }
        if paren_depth > 0 {
            continue;
        }
        let is_decimal_dot = ch == '.'
            && idx > 0
            && idx + 1 < bytes.len()
            && (bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_')
            && (bytes[idx + 1].is_ascii_alphanumeric() || bytes[idx + 1] == b'_');
        if matches!(ch, '。' | '．' | '!' | '?' | '！' | '？') || (ch == '.' && !is_decimal_dot)
        {
            let end = idx + ch.len_utf8();
            let seg = line[start..end].trim();
            if !seg.is_empty() {
                out.push(seg);
            }
            start = end;
        }
    }
    if start < line.len() {
        let tail = line[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    if out.is_empty() && !line.trim().is_empty() {
        out.push(line.trim());
    }
    out
}

fn build_full_skeleton_natural(
    text: &str,
    heading_hint: Option<&str>,
    extra_scope_flags: u16,
) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let feat = extract_skeletal_features(trimmed, heading_hint, extra_scope_flags);
    let mut out = String::new();

    if !feat.scopes.is_empty() {
        out.push_str("[§ ");
        out.push_str(&feat.scopes.join(" | "));
        out.push(']');
    }

    if !feat.identifiers.is_empty() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str("id:");
        let cap_ids: Vec<&str> = feat
            .identifiers
            .iter()
            .take(16)
            .map(String::as_str)
            .collect();
        out.push_str(&cap_ids.join(","));
    }

    let clauses_joined = if !feat.salient_clauses.is_empty() {
        feat.salient_clauses.join("; ")
    } else if let Some(fb) = feat.fallback_clause {
        fb
    } else {
        truncate_utf8_chars(&strip_inline_base64_blobs(trimmed), 96)
    };

    if !clauses_joined.is_empty() {
        if !out.is_empty() {
            if feat.identifiers.is_empty() {
                out.push(' ');
            } else {
                out.push_str(" | ");
            }
        }
        out.push_str(&clauses_joined);
    }

    clamp_summary_bytes(out)
}

fn build_compact_signature_for_dag<T: Tokenizer>(
    text: &str,
    extra_scope_flags: u16,
    target_tokens: usize,
    tokenizer: &T,
) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let feat = extract_skeletal_features(trimmed, None, extra_scope_flags);

    let mut core_parts: Vec<String> = Vec::new();
    if (feat.scope_flags & SCOPE_NEGATED) != 0 {
        core_parts.push("!NEG".to_string());
    }
    if (feat.scope_flags & SCOPE_CONDITIONAL) != 0 {
        core_parts.push("?COND".to_string());
    }
    if (feat.scope_flags & SCOPE_TEMPORAL_BOUND) != 0 {
        core_parts.push("@TEMP".to_string());
    }
    if (feat.scope_flags & SCOPE_DEPRECATED) != 0 {
        core_parts.push("~DEPR".to_string());
    }
    if feat.has_override {
        core_parts.push("*OVR".to_string());
    }

    let primary_anchor = feat
        .identifiers
        .first()
        .cloned()
        .or_else(|| feat.scopes.first().cloned())
        .or_else(|| feat.fallback_words.first().cloned());
    if let Some(anchor) = primary_anchor.as_ref() {
        core_parts.push(anchor.clone());
    }
    let mut approx_bytes: usize = core_parts.iter().map(|s| s.len() + 1).sum();
    for num in &feat.numbers {
        if approx_bytes + num.len() > MAX_NODE_SUMMARY_BYTES {
            break;
        }
        approx_bytes += num.len() + 1;
        core_parts.push(num.clone());
    }

    if core_parts.is_empty() {
        for w in &feat.fallback_words {
            core_parts.push(w.clone());
        }
    }
    if core_parts.is_empty() {
        core_parts.push(truncate_utf8_chars(&strip_inline_base64_blobs(trimmed), 24));
    }

    let mut candidate = clamp_summary_bytes(core_parts.join(" "));
    if tokenizer.encode_text(&candidate).len() >= target_tokens {
        return candidate;
    }

    let mut extras: Vec<&str> = Vec::new();
    for id in feat.identifiers.iter().skip(usize::from(
        feat.identifiers.first() == primary_anchor.as_ref(),
    )) {
        extras.push(id.as_str());
    }
    for sc in &feat.scopes {
        if Some(sc) != primary_anchor.as_ref() {
            extras.push(sc.as_str());
        }
    }
    for extra in extras {
        if candidate.len() + 1 + extra.len() > MAX_NODE_SUMMARY_BYTES {
            break;
        }
        let trial = format!("{candidate} {extra}");
        if tokenizer.encode_text(&trial).len() <= target_tokens {
            candidate = trial;
        } else {
            break;
        }
    }
    clamp_summary_bytes(candidate)
}

fn deterministic_slice_for_rendered_node<T: Tokenizer>(
    node_id: u32,
    text: &str,
    max_total_tokens: usize,
    tokenizer: &T,
) -> String {
    let collapsed = clamp_summary_bytes(collapse_whitespace(&strip_inline_base64_blobs(text)));
    if collapsed.is_empty() {
        return String::new();
    }
    if tokenizer
        .encode_text(&format_node_active_line(node_id, &collapsed))
        .len()
        <= max_total_tokens
    {
        return collapsed;
    }

    let boundaries: Vec<usize> = collapsed
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(collapsed.len()))
        .collect();
    let total_chars = boundaries.len() - 1;

    let joiner_trial = format_node_active_line(node_id, DISCONTIGUOUS_SLICE_JOINER.trim());
    if total_chars >= 6 && tokenizer.encode_text(&joiner_trial).len() + 2 <= max_total_tokens {
        let mut lo = 2usize;
        let mut hi = total_chars.saturating_sub(1);
        let mut best_ht: Option<String> = None;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let head_chars = ((mid * 65) / 100).max(1).min(mid - 1);
            let tail_chars = mid - head_chars;
            let head_end = boundaries[head_chars];
            let tail_start = boundaries[total_chars - tail_chars];
            let cand = format!(
                "{}{}{}",
                collapsed[..head_end].trim_end(),
                DISCONTIGUOUS_SLICE_JOINER,
                collapsed[tail_start..].trim_start()
            );
            let full_line = format_node_active_line(node_id, &cand);
            if cand.len() <= MAX_NODE_SUMMARY_BYTES
                && tokenizer.encode_text(&full_line).len() <= max_total_tokens
            {
                best_ht = Some(cand);
                lo = mid + 1;
            } else {
                if mid == 0 {
                    break;
                }
                hi = mid - 1;
            }
        }
        if let Some(ht) = best_ht {
            return ht;
        }
    }

    let mut lo = 0usize;
    let mut hi = total_chars;
    let mut best_prefix_chars = 0usize;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand = collapsed[..boundaries[mid]].trim_end();
        let full_line = format_node_active_line(node_id, cand);
        if cand.len() <= MAX_NODE_SUMMARY_BYTES
            && tokenizer.encode_text(&full_line).len() <= max_total_tokens
        {
            best_prefix_chars = mid;
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    collapsed[..boundaries[best_prefix_chars]]
        .trim_end()
        .to_string()
}

fn deterministic_slice_standalone<T: Tokenizer>(
    text: &str,
    target_tokens: usize,
    tokenizer: &T,
) -> String {
    if target_tokens == 0 {
        return String::new();
    }
    let collapsed = clamp_summary_bytes(collapse_whitespace(&strip_inline_base64_blobs(text)));
    if collapsed.is_empty() {
        return String::new();
    }
    if tokenizer.encode_text(&collapsed).len() <= target_tokens {
        return collapsed;
    }

    let boundaries: Vec<usize> = collapsed
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(collapsed.len()))
        .collect();
    let total_chars = boundaries.len() - 1;

    if total_chars >= 6 && target_tokens >= 5 {
        let mut lo = 2usize;
        let mut hi = total_chars.saturating_sub(1);
        let mut best_ht: Option<String> = None;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let head_chars = ((mid * 65) / 100).max(1).min(mid - 1);
            let tail_chars = mid - head_chars;
            let head_end = boundaries[head_chars];
            let tail_start = boundaries[total_chars - tail_chars];
            let cand = format!(
                "{}{}{}",
                collapsed[..head_end].trim_end(),
                DISCONTIGUOUS_SLICE_JOINER,
                collapsed[tail_start..].trim_start()
            );
            if cand.len() <= MAX_NODE_SUMMARY_BYTES
                && tokenizer.encode_text(&cand).len() <= target_tokens
            {
                best_ht = Some(cand);
                lo = mid + 1;
            } else {
                if mid == 0 {
                    break;
                }
                hi = mid - 1;
            }
        }
        if let Some(ht) = best_ht {
            return ht;
        }
    }

    let mut lo = 0usize;
    let mut hi = total_chars;
    let mut best_chars = 0usize;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand = collapsed[..boundaries[mid]].trim_end();
        if cand.len() <= MAX_NODE_SUMMARY_BYTES
            && tokenizer.encode_text(cand).len() <= target_tokens
        {
            best_chars = mid;
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    collapsed[..boundaries[best_chars]].trim_end().to_string()
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(MAX_NODE_SUMMARY_BYTES + 64));
    let mut prev_ws = false;
    for ch in s.chars() {
        if ch.is_whitespace() {
            if !prev_ws && !out.is_empty() {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Extract a deterministic zero-LLM skeletal representation of `text` at `level`:
/// - [`EscalationLevel::FullSkeleton`]: Heading/AST scope prefix + entities/identifiers + constraint/correction/numeric clauses.
/// - [`EscalationLevel::CompactSignature`]: High-density guard/override markers, numbers, and pruned identifier signature (`<= target_tokens` when possible).
/// - [`EscalationLevel::DeterministicSlice`]: Exact UTF-8 char-boundary head-tail / prefix slice strictly `<= target_tokens`.
pub fn extract_zero_llm_skeleton<T: Tokenizer>(
    text: &str,
    heading_hint: Option<&str>,
    scope: Option<&SpanScopeRecord>,
    level: EscalationLevel,
    target_tokens: usize,
    tokenizer: &T,
) -> String {
    let flags = scope.map_or(0, |s| s.scope_flags);
    match level {
        EscalationLevel::FullSkeleton => build_full_skeleton_natural(text, heading_hint, flags),
        EscalationLevel::CompactSignature => {
            let full = build_full_skeleton_natural(text, heading_hint, flags);
            let sig = build_compact_signature_for_dag(text, flags, target_tokens.max(1), tokenizer);
            if tokenizer.encode_text(&sig).len() <= tokenizer.encode_text(&full).len() {
                sig
            } else {
                full
            }
        }
        EscalationLevel::DeterministicSlice => {
            let base =
                build_compact_signature_for_dag(text, flags, target_tokens.max(1), tokenizer);
            deterministic_slice_standalone(&base, target_tokens, tokenizer)
        }
    }
}

// ============================================================================
// Isolated Sub-Task Expansion (`expand_dag_node_isolated`)
// ============================================================================

fn verify_summary_merkle_node<'a>(
    dag: &LosslessSummaryDag,
    sum_id: u32,
    raw_bsrc_bytes: &'a [u8],
) -> Result<&'a [u8], DagError> {
    let sum_node = &dag.nodes()[sum_id as usize];
    let env_slice = DagSpanCommitment::slice_bounds(
        sum_id,
        raw_bsrc_bytes,
        sum_node.commitment.bsrc_offset,
        sum_node.commitment.byte_len,
    )?;
    if sum_node.children.is_empty() {
        return Err(DagError::StructuralViolation(
            "summary node must reference at least one child",
        ));
    }

    let mut min_bsrc_start = u64::MAX;
    let mut max_bsrc_end = 0u64;
    let mut min_tok_start = u32::MAX;
    let mut max_tok_end = 0u32;
    for &cid in &sum_node.children {
        if cid >= sum_id {
            return Err(DagError::TopologicalViolation {
                parent_id: sum_id,
                child_id: cid,
            });
        }
        let child = dag.node(cid).ok_or(DagError::UnknownNodeId(cid))?;
        min_bsrc_start = min_bsrc_start.min(child.commitment.bsrc_offset);
        let c_end = child
            .commitment
            .byte_end()
            .ok_or(DagError::OverflowGuard("child bsrc byte_end overflow"))?;
        max_bsrc_end = max_bsrc_end.max(c_end);
        min_tok_start = min_tok_start.min(child.commitment.token_start);
        let t_end = child
            .commitment
            .token_end()
            .ok_or(DagError::OverflowGuard("child token_end overflow"))?;
        max_tok_end = max_tok_end.max(t_end);
    }

    let expected_end = sum_node
        .commitment
        .byte_end()
        .ok_or(DagError::OverflowGuard("summary bsrc byte_end overflow"))?;
    let expected_tok_end = sum_node
        .commitment
        .token_end()
        .ok_or(DagError::OverflowGuard("summary token_end overflow"))?;
    if sum_node.commitment.bsrc_offset != min_bsrc_start
        || expected_end != max_bsrc_end
        || sum_node.commitment.token_start != min_tok_start
        || expected_tok_end != max_tok_end
    {
        return Err(DagError::StructuralViolation(
            "summary node envelope does not match child commitment bounds",
        ));
    }

    let actual_merkle = compute_merkle_summary_prefix(
        sum_id,
        dag.nodes(),
        &sum_node.children,
        min_bsrc_start,
        max_bsrc_end,
        raw_bsrc_bytes,
        None,
    )?;
    if actual_merkle != sum_node.commitment.sha256_prefix {
        return Err(DagError::CommitmentMismatch {
            node_id: sum_id,
            expected: sum_node.commitment.sha256_prefix,
            actual: actual_merkle,
        });
    }
    Ok(env_slice)
}

/// Expand a DAG summary or leaf node in an isolated sub-task reader without polluting the main
/// active context loop.
///
/// Performs fail-closed cryptographic and memory-safety checks across `node_id` and every
/// recursive intermediate & leaf descendant in a single linear pass over covered `.bsrc` bytes:
/// 1. Validates `node_id` and strict topological DAG structure (`child_id < parent_id`).
/// 2. Checks `bsrc_offset + byte_len <= raw_bsrc_bytes.len()` with overflow guards.
/// 3. Enforces `total_slice_bytes <= max_expand_bytes` before returning descendant slices.
/// 4. Verifies every leaf descendant's raw `.bsrc` SHA-256 prefix commitment once and every
///    visited summary node's Merkle + inter-child gap commitment once (failing closed on any 1-bit tamper).
pub fn expand_dag_node_isolated<'a>(
    dag: &LosslessSummaryDag,
    node_id: u32,
    raw_bsrc_bytes: &'a [u8],
    max_expand_bytes: usize,
) -> Result<IsolatedExpansion<'a>, DagError> {
    let target = dag.node(node_id).ok_or(DagError::UnknownNodeId(node_id))?;

    let mut stack: Vec<u32> = vec![node_id];
    let mut visited_summaries: BTreeSet<u32> = BTreeSet::new();
    let mut visited_leaves: BTreeSet<u32> = BTreeSet::new();
    let mut leaf_ids: Vec<u32> = Vec::new();
    let mut total_slice_bytes = 0usize;

    while let Some(cur_id) = stack.pop() {
        let cur = dag.node(cur_id).ok_or(DagError::UnknownNodeId(cur_id))?;
        let cur_slice = DagSpanCommitment::slice_bounds(
            cur_id,
            raw_bsrc_bytes,
            cur.commitment.bsrc_offset,
            cur.commitment.byte_len,
        )?;

        if cur.is_leaf() {
            if !visited_leaves.insert(cur_id) {
                continue;
            }
            total_slice_bytes = total_slice_bytes
                .checked_add(cur_slice.len())
                .ok_or(DagError::OverflowGuard("expanded leaf byte total overflow"))?;
            if total_slice_bytes > max_expand_bytes {
                return Err(DagError::MaxExpandBytesExceeded {
                    node_id,
                    requested_bytes: total_slice_bytes,
                    max_expand_bytes,
                });
            }
            leaf_ids.push(cur_id);
        } else {
            if !visited_summaries.insert(cur_id) {
                continue;
            }
            for &child_id in cur.children.iter().rev() {
                if child_id >= cur_id {
                    return Err(DagError::TopologicalViolation {
                        parent_id: cur_id,
                        child_id,
                    });
                }
                stack.push(child_id);
            }
        }
    }

    for &sum_id in &visited_summaries {
        let _ = verify_summary_merkle_node(dag, sum_id, raw_bsrc_bytes)?;
    }

    let mut verified_leaves: BTreeMap<u32, &'a [u8]> = BTreeMap::new();
    let mut slices = Vec::with_capacity(leaf_ids.len());
    for leaf_id in leaf_ids {
        let leaf = &dag.nodes()[leaf_id as usize];
        let raw_bytes = if let Some(&cached) = verified_leaves.get(&leaf_id) {
            cached
        } else {
            let verified = leaf.commitment.verify(leaf_id, raw_bsrc_bytes)?;
            verified_leaves.insert(leaf_id, verified);
            verified
        };
        slices.push(ExpandedSpanSlice {
            leaf_node_id: leaf_id,
            bsrc_offset: leaf.commitment.bsrc_offset,
            byte_len: leaf.commitment.byte_len,
            raw_bytes,
        });
    }

    let envelope_bytes = DagSpanCommitment::slice_bounds(
        node_id,
        raw_bsrc_bytes,
        target.commitment.bsrc_offset,
        target.commitment.byte_len,
    )?;

    Ok(IsolatedExpansion {
        target_node_id: node_id,
        envelope_bsrc_offset: target.commitment.bsrc_offset,
        envelope_byte_len: target.commitment.byte_len,
        envelope_bytes,
        slices,
        total_slice_bytes,
    })
}

/// Convenience wrapper running [`expand_dag_node_isolated`] against a [`BsrcStore`] sidecar.
pub fn expand_dag_node_from_bsrc<'a>(
    dag: &LosslessSummaryDag,
    node_id: u32,
    bsrc: &'a BsrcStore,
    max_expand_bytes: usize,
) -> Result<IsolatedExpansion<'a>, DagError> {
    expand_dag_node_isolated(dag, node_id, bsrc.raw_bytes(), max_expand_bytes)
}

// ============================================================================
// Binary Wire Codec (`TAG_SUMMARY_DAG = 21`)
// ============================================================================

/// Encode a [`LosslessSummaryDag`] into a deterministic `TAG_SUMMARY_DAG = 21` binary section
/// payload (`SDAG` v1 + topological node table + IEEE 802.3 CRC-32 trailer), enforcing
/// symmetric wire safety caps ([`MAX_DAG_NODES`], [`MAX_CHILDREN_PER_NODE`], [`MAX_NODE_SUMMARY_BYTES`]).
pub fn encode_summary_dag_section(dag: &LosslessSummaryDag) -> Result<Vec<u8>, DagError> {
    dag.config.validate()?;
    if dag.nodes.len() > MAX_DAG_NODES {
        return Err(DagError::OverflowGuard("node_count exceeds MAX_DAG_NODES"));
    }
    let node_count = u32::try_from(dag.nodes.len())
        .map_err(|_| DagError::OverflowGuard("node_count exceeds u32::MAX"))?;
    if dag.active_roots.len() > dag.nodes.len() {
        return Err(DagError::StructuralViolation(
            "active_root_count exceeds node_count",
        ));
    }
    if !dag.nodes.is_empty() && dag.active_roots.is_empty() {
        return Err(DagError::StructuralViolation(
            "non-empty DAG must have at least one active root",
        ));
    }
    let active_root_count = u32::try_from(dag.active_roots.len())
        .map_err(|_| DagError::OverflowGuard("active_root_count exceeds u32::MAX"))?;
    let tau_soft_u32 = u32::try_from(dag.config.tau_soft)
        .map_err(|_| DagError::OverflowGuard("tau_soft exceeds u32::MAX"))?;
    let tau_hard_u32 = u32::try_from(dag.config.tau_hard)
        .map_err(|_| DagError::OverflowGuard("tau_hard exceeds u32::MAX"))?;
    let fanout_u8 = u8::try_from(dag.config.rollup_fanout)
        .map_err(|_| DagError::OverflowGuard("rollup_fanout exceeds u8::MAX"))?;

    let approx_cap = WIRE_HEADER_BYTES
        .saturating_add(dag.active_roots.len().saturating_mul(4))
        .saturating_add(dag.nodes.len().saturating_mul(MIN_NODE_WIRE_BYTES + 32))
        .saturating_add(WIRE_CRC_BYTES);
    let mut buf = Vec::with_capacity(approx_cap);

    buf.extend_from_slice(&SUMMARY_DAG_MAGIC);
    buf.push(SUMMARY_DAG_VERSION);
    buf.push(fanout_u8);
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&TAG_SUMMARY_DAG.to_le_bytes());
    buf.extend_from_slice(&tau_soft_u32.to_le_bytes());
    buf.extend_from_slice(&tau_hard_u32.to_le_bytes());
    buf.extend_from_slice(&node_count.to_le_bytes());
    buf.extend_from_slice(&active_root_count.to_le_bytes());
    buf.extend_from_slice(&dag.total_ingested_tokens.to_le_bytes());
    buf.extend_from_slice(&dag.stats.compactions_triggered.to_le_bytes());
    debug_assert_eq!(buf.len(), WIRE_HEADER_BYTES);

    let mut seen_roots = BTreeSet::new();
    for &root_id in &dag.active_roots {
        if root_id >= node_count {
            return Err(DagError::UnknownNodeId(root_id));
        }
        if !seen_roots.insert(root_id) {
            return Err(DagError::StructuralViolation("duplicate active root ID"));
        }
        buf.extend_from_slice(&root_id.to_le_bytes());
    }

    for (idx, node) in dag.nodes.iter().enumerate() {
        let expected_id = idx as u32;
        if node.node_id != expected_id {
            return Err(DagError::StructuralViolation(
                "non-contiguous node_id in DAG table",
            ));
        }
        if node.children.is_empty() {
            if node.escalation.is_some() || node.depth != 0 {
                return Err(DagError::StructuralViolation(
                    "leaf node must have depth == 0 and escalation == None",
                ));
            }
        } else if node.escalation.is_none() || node.depth == 0 {
            return Err(DagError::StructuralViolation(
                "summary node must have depth >= 1 and escalation != None",
            ));
        }

        if node.children.len() > MAX_CHILDREN_PER_NODE {
            return Err(DagError::OverflowGuard(
                "child_count exceeds MAX_CHILDREN_PER_NODE",
            ));
        }
        let child_count = u32::try_from(node.children.len())
            .map_err(|_| DagError::OverflowGuard("child_count exceeds u32::MAX"))?;
        let summary_bytes = node.summary_text.as_bytes();
        if summary_bytes.len() > MAX_NODE_SUMMARY_BYTES {
            return Err(DagError::OverflowGuard(
                "summary_len exceeds MAX_NODE_SUMMARY_BYTES",
            ));
        }
        let summary_len = u32::try_from(summary_bytes.len())
            .map_err(|_| DagError::OverflowGuard("summary_text byte length exceeds u32::MAX"))?;

        buf.extend_from_slice(&node.node_id.to_le_bytes());
        buf.push(EscalationLevel::to_wire_tag(node.escalation));
        buf.push(0u8);
        buf.extend_from_slice(&node.depth.to_le_bytes());
        buf.extend_from_slice(&node.rendered_tokens.to_le_bytes());
        buf.extend_from_slice(&node.commitment.to_le_bytes());
        buf.extend_from_slice(&node.scope.to_le_bytes());
        buf.extend_from_slice(&child_count.to_le_bytes());

        let mut seen_children = BTreeSet::new();
        let mut max_child_depth = 0u16;
        for &cid in &node.children {
            if cid >= node.node_id {
                return Err(DagError::TopologicalViolation {
                    parent_id: node.node_id,
                    child_id: cid,
                });
            }
            if !seen_children.insert(cid) {
                return Err(DagError::DuplicateChildEdge {
                    parent_id: node.node_id,
                    child_id: cid,
                });
            }
            max_child_depth = max_child_depth.max(dag.nodes[cid as usize].depth);
            buf.extend_from_slice(&cid.to_le_bytes());
        }
        if !node.children.is_empty() {
            let expected_depth = max_child_depth
                .checked_add(1)
                .ok_or(DagError::OverflowGuard("encoded depth overflow"))?;
            if node.depth != expected_depth {
                return Err(DagError::StructuralViolation(
                    "summary node depth != 1 + max(child.depth)",
                ));
            }
        }

        buf.extend_from_slice(&summary_len.to_le_bytes());
        buf.extend_from_slice(summary_bytes);
    }

    let crc = crc32_ieee(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    Ok(buf)
}

struct WireReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], DagError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(DagError::OverflowGuard("wire reader cursor overflow"))?;
        if end > self.data.len() {
            return Err(DagError::TruncatedWire {
                expected: n,
                actual: self.remaining(),
            });
        }
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn read_u8(&mut self) -> Result<u8, DagError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16_le(&mut self) -> Result<u16, DagError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32_le(&mut self) -> Result<u32, DagError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_le(&mut self) -> Result<u64, DagError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Decode and validate a `TAG_SUMMARY_DAG = 21` binary section payload back into a
/// [`LosslessSummaryDag`], failing closed on bad magic/version, CRC-32 corruption,
/// topological cycles (`child_id >= parent_id`), duplicate edges, or overflow bombs.
pub fn decode_summary_dag_section(bytes: &[u8]) -> Result<LosslessSummaryDag, DagError> {
    if bytes.len() < WIRE_HEADER_BYTES + WIRE_CRC_BYTES {
        return Err(DagError::TruncatedWire {
            expected: WIRE_HEADER_BYTES + WIRE_CRC_BYTES,
            actual: bytes.len(),
        });
    }
    if bytes[0..4] != SUMMARY_DAG_MAGIC {
        return Err(DagError::InvalidMagic);
    }
    let version = bytes[4];
    if version != SUMMARY_DAG_VERSION {
        return Err(DagError::UnsupportedVersion(version));
    }

    let body_end = bytes.len() - WIRE_CRC_BYTES;
    let expected_crc = u32::from_le_bytes(bytes[body_end..].try_into().unwrap());
    let actual_crc = crc32_ieee(&bytes[..body_end]);
    if actual_crc != expected_crc {
        return Err(DagError::Crc32Mismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mut r = WireReader::new(&bytes[..body_end]);
    let _magic = r.read_bytes(4)?;
    let _ver = r.read_u8()?;
    let rollup_fanout = r.read_u8()? as usize;
    let flags = r.read_u16_le()?;
    if flags != 0 {
        return Err(DagError::InvalidHeader("non-zero reserved flags"));
    }
    let tag = r.read_u32_le()?;
    if tag != TAG_SUMMARY_DAG {
        return Err(DagError::InvalidHeader(
            "section tag != TAG_SUMMARY_DAG (21)",
        ));
    }
    let tau_soft = usize::try_from(r.read_u32_le()?)
        .map_err(|_| DagError::OverflowGuard("tau_soft usize overflow"))?;
    let tau_hard = usize::try_from(r.read_u32_le()?)
        .map_err(|_| DagError::OverflowGuard("tau_hard usize overflow"))?;
    let config = DagConfig::new(tau_soft, tau_hard)?.with_rollup_fanout(rollup_fanout)?;

    let node_count_u32 = r.read_u32_le()?;
    let active_root_count_u32 = r.read_u32_le()?;
    let total_ingested_tokens = r.read_u32_le()?;
    let compactions_triggered = r.read_u64_le()?;

    let node_count = usize::try_from(node_count_u32)
        .map_err(|_| DagError::OverflowGuard("node_count usize overflow"))?;
    if node_count > MAX_DAG_NODES {
        return Err(DagError::OverflowGuard("node_count exceeds MAX_DAG_NODES"));
    }
    let active_root_count = usize::try_from(active_root_count_u32)
        .map_err(|_| DagError::OverflowGuard("active_root_count usize overflow"))?;
    if active_root_count > node_count {
        return Err(DagError::StructuralViolation(
            "active_root_count exceeds node_count",
        ));
    }

    let min_roots_bytes = active_root_count
        .checked_mul(4)
        .ok_or(DagError::OverflowGuard("active_root_count byte overflow"))?;
    let min_nodes_bytes = node_count
        .checked_mul(MIN_NODE_WIRE_BYTES)
        .ok_or(DagError::OverflowGuard("node_count byte overflow"))?;
    let min_total_remaining = min_roots_bytes
        .checked_add(min_nodes_bytes)
        .ok_or(DagError::OverflowGuard("wire body minimum size overflow"))?;
    if r.remaining() < min_total_remaining {
        return Err(DagError::TruncatedWire {
            expected: min_total_remaining,
            actual: r.remaining(),
        });
    }

    let mut active_roots = Vec::with_capacity(active_root_count);
    let mut seen_roots = BTreeSet::new();
    for _ in 0..active_root_count {
        let rid = r.read_u32_le()?;
        if rid >= node_count_u32 {
            return Err(DagError::UnknownNodeId(rid));
        }
        if !seen_roots.insert(rid) {
            return Err(DagError::StructuralViolation("duplicate active root ID"));
        }
        active_roots.push(rid);
    }

    if node_count > 0 && active_roots.is_empty() {
        return Err(DagError::StructuralViolation(
            "non-empty DAG must have at least one active root",
        ));
    }

    let mut nodes: Vec<DagNode> = Vec::with_capacity(node_count);
    let mut rollup_cache: BTreeMap<(Vec<u32>, EscalationLevel), u32> = BTreeMap::new();
    let mut stats = CompactionStats {
        compactions_triggered,
        ..Default::default()
    };

    for idx in 0..node_count {
        let expected_id = idx as u32;
        let node_id = r.read_u32_le()?;
        if node_id != expected_id {
            return Err(DagError::StructuralViolation(
                "node_id does not match topological table index",
            ));
        }
        let esc_tag = r.read_u8()?;
        let escalation = EscalationLevel::from_wire_tag(esc_tag)?;
        let reserved_u8 = r.read_u8()?;
        if reserved_u8 != 0 {
            return Err(DagError::InvalidHeader("non-zero node reserved byte"));
        }
        let depth = r.read_u16_le()?;
        let rendered_tokens = r.read_u32_le()?;

        let mut comm_arr = [0u8; COMMITMENT_WIRE_BYTES];
        comm_arr.copy_from_slice(r.read_bytes(COMMITMENT_WIRE_BYTES)?);
        let commitment = DagSpanCommitment::from_le_bytes(comm_arr)?;

        let mut scope_arr = [0u8; SCOPE_WIRE_BYTES];
        scope_arr.copy_from_slice(r.read_bytes(SCOPE_WIRE_BYTES)?);
        let scope = SpanScopeRecord::from_le_bytes(scope_arr);

        let child_count_u32 = r.read_u32_le()?;
        let child_count = usize::try_from(child_count_u32)
            .map_err(|_| DagError::OverflowGuard("child_count usize overflow"))?;
        if child_count > MAX_CHILDREN_PER_NODE {
            return Err(DagError::OverflowGuard(
                "child_count exceeds MAX_CHILDREN_PER_NODE",
            ));
        }
        let child_bytes_needed = child_count
            .checked_mul(4)
            .ok_or(DagError::OverflowGuard("child_count * 4 overflow"))?;
        if r.remaining() < child_bytes_needed.saturating_add(4) {
            return Err(DagError::TruncatedWire {
                expected: child_bytes_needed.saturating_add(4),
                actual: r.remaining(),
            });
        }

        let mut children = Vec::with_capacity(child_count);
        let mut seen_children = BTreeSet::new();
        let mut max_child_depth = 0u16;
        for _ in 0..child_count {
            let cid = r.read_u32_le()?;
            if cid >= node_id {
                return Err(DagError::TopologicalViolation {
                    parent_id: node_id,
                    child_id: cid,
                });
            }
            if !seen_children.insert(cid) {
                return Err(DagError::DuplicateChildEdge {
                    parent_id: node_id,
                    child_id: cid,
                });
            }
            max_child_depth = max_child_depth.max(nodes[cid as usize].depth);
            children.push(cid);
        }

        if children.is_empty() {
            if escalation.is_some() || depth != 0 {
                return Err(DagError::StructuralViolation(
                    "leaf node must have depth == 0 and escalation == None",
                ));
            }
        } else {
            if escalation.is_none() || depth == 0 {
                return Err(DagError::StructuralViolation(
                    "summary node must have depth >= 1 and escalation != None",
                ));
            }
            let expected_depth = max_child_depth
                .checked_add(1)
                .ok_or(DagError::OverflowGuard("decoded depth overflow"))?;
            if depth != expected_depth {
                return Err(DagError::StructuralViolation(
                    "summary node depth != 1 + max(child.depth)",
                ));
            }
        }

        let summary_len_u32 = r.read_u32_le()?;
        let summary_len = usize::try_from(summary_len_u32)
            .map_err(|_| DagError::OverflowGuard("summary_len usize overflow"))?;
        if summary_len > MAX_NODE_SUMMARY_BYTES {
            return Err(DagError::OverflowGuard(
                "summary_len exceeds MAX_NODE_SUMMARY_BYTES",
            ));
        }
        let summary_raw = r.read_bytes(summary_len)?;
        let summary_text = std::str::from_utf8(summary_raw)
            .map_err(|_| DagError::InvalidUtf8)?
            .to_string();

        match escalation {
            Some(EscalationLevel::FullSkeleton) => stats.level1_nodes_created += 1,
            Some(EscalationLevel::CompactSignature) => stats.level2_escalations += 1,
            Some(EscalationLevel::DeterministicSlice) => stats.level3_escalations += 1,
            None => {}
        }
        if depth > stats.max_dag_depth {
            stats.max_dag_depth = depth;
        }
        if let Some(esc) = escalation {
            rollup_cache.insert((children.clone(), esc), node_id);
        }

        nodes.push(DagNode {
            node_id,
            depth,
            escalation,
            children,
            commitment,
            scope,
            summary_text,
            rendered_tokens,
        });
    }

    if r.remaining() != 0 {
        return Err(DagError::TrailingBytes(r.remaining()));
    }

    let spine_roots = reconstruct_spine_roots(&nodes, &active_roots, config.rollup_fanout);

    Ok(LosslessSummaryDag {
        config,
        nodes,
        active_roots,
        spine_roots,
        rollup_cache,
        gap_cache: GapHashCache::default(),
        total_ingested_tokens,
        stats,
        heading_cache: HeadingScanCache::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomize::SentenceAtomizer;
    use crate::ingest::Atomizer;
    use crate::tokenizer::{NaiveTokenizer, O200kTokenizer};

    #[test]
    fn fips_180_4_sha256_prefix8_matches_nist_vectors() {
        assert_eq!(TAG_SUMMARY_DAG, 21);
        assert_eq!(
            sha256_prefix8(b""),
            [0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14]
        );
        assert_eq!(
            sha256_prefix8(b"abc"),
            [0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea]
        );
    }

    #[test]
    fn zero_llm_skeleton_levels_monotonically_compress() {
        let tok = O200kTokenizer::new();
        let src = "## Quorum Policy\npub fn check_quorum(nodes: usize) -> bool\nUnless emergency failover is active, cluster_quorum must never drop below min_nodes = 5 prior to 2027-01-01. Casual side chat about lunch options today.";
        let scope = build_scope_record_from_decoded_fact(src, (0, src.len()), None, None);

        let l1 = extract_zero_llm_skeleton(
            src,
            Some("Quorum Policy"),
            Some(&scope),
            EscalationLevel::FullSkeleton,
            64,
            &tok,
        );
        let l2 = extract_zero_llm_skeleton(
            src,
            Some("Quorum Policy"),
            Some(&scope),
            EscalationLevel::CompactSignature,
            16,
            &tok,
        );
        let l3 = extract_zero_llm_skeleton(
            src,
            Some("Quorum Policy"),
            Some(&scope),
            EscalationLevel::DeterministicSlice,
            6,
            &tok,
        );

        assert!(l1.contains("Quorum Policy"));
        assert!(!l1.contains("lunch options"));
        assert!(l2.contains("!NEG") && l2.contains("?COND") && l2.contains("@TEMP"));
        assert!(tok.encode_text(&l2).len() <= tok.encode_text(&l1).len());
        assert!(tok.encode_text(&l3).len() <= 6);
    }

    #[test]
    fn rollup_isolated_expansion_and_tamper_rejection() {
        let tok = NaiveTokenizer;
        let mut dag = LosslessSummaryDag::new(20, 32).unwrap();
        let mut bsrc = Vec::new();
        let mut originals = Vec::new();

        for i in 0..12 {
            let turn = format!(
                "## Turn {i}\nService shard_{i} sets max_timeout_ms = {} and must not retry on 403.",
                100 + i * 25
            );
            dag.append_turn(&mut bsrc, &turn, &tok).unwrap();
            originals.push(turn);
            assert!(dag.active_view_tokens(&tok) <= 32);
        }

        let active_ctx = dag.render_active_context();
        assert!(active_ctx.contains("[DAG#"));
        assert!(dag.max_depth() >= 1);

        let root_id = dag.active_root_ids()[0];
        let exp = expand_dag_node_isolated(&dag, root_id, &bsrc, bsrc.len()).unwrap();
        for (idx, slice) in exp.slices.iter().enumerate() {
            assert_eq!(slice.as_str().unwrap(), originals[idx]);
        }

        let mut tampered = bsrc.clone();
        tampered[10] ^= 0x01;
        let err = expand_dag_node_isolated(&dag, root_id, &tampered, tampered.len()).unwrap_err();
        assert!(matches!(err, DagError::CommitmentMismatch { .. }));
    }

    #[test]
    fn streaming_ingest_matches_batch_ingest_bit_for_bit() {
        let tok = O200kTokenizer::new();
        let doc = "## Section Alpha\nTurn 1: set quota_limit = 500 unless maintenance_mode.\nTurn 2: never bypass tls_verify prior to 2027-06-01.\n## Section Beta\nTurn 3: override max_batch = 64 for worker_pool_02.\n";
        let bytes = doc.as_bytes();
        let s1 = (doc.find("Turn 1").unwrap(), doc.find("\nTurn 2").unwrap());
        let s2 = (
            doc.find("Turn 2").unwrap(),
            doc.find("\n## Section Beta").unwrap(),
        );
        let s3 = (doc.find("Turn 3").unwrap(), doc.len() - 1);
        let spans = [s1, s2, s3];

        let mut dag_stream = LosslessSummaryDag::new(32, 48).unwrap();
        for &sp in &spans {
            dag_stream.ingest_span(bytes, sp, &tok).unwrap();
        }

        let mut dag_batch = LosslessSummaryDag::new(32, 48).unwrap();
        dag_batch.ingest_spans_batch(bytes, &spans, &tok).unwrap();

        assert_eq!(
            encode_summary_dag_section(&dag_stream).unwrap(),
            encode_summary_dag_section(&dag_batch).unwrap()
        );
    }

    #[test]
    fn mid_line_heading_sentence_streaming_matches_batch_identically() {
        let tok = O200kTokenizer::new();
        let doc = "## Limits. Quota is 10.\n";
        let spans: Vec<(usize, usize)> = SentenceAtomizer
            .atomize(doc)
            .into_iter()
            .map(|f| f.source_span)
            .collect();
        assert_eq!(spans.len(), 2);

        let mut dag_stream = LosslessSummaryDag::new(32, 48).unwrap();
        for &sp in &spans {
            dag_stream.ingest_span(doc.as_bytes(), sp, &tok).unwrap();
        }
        let mut dag_batch = LosslessSummaryDag::new(32, 48).unwrap();
        dag_batch
            .ingest_spans_batch(doc.as_bytes(), &spans, &tok)
            .unwrap();

        assert_eq!(
            dag_stream.node(1).unwrap().scope,
            dag_batch.node(1).unwrap().scope
        );
        assert_eq!(dag_stream.node(1).unwrap().scope.heading_span_len, 0);
        assert_eq!(
            encode_summary_dag_section(&dag_stream).unwrap(),
            encode_summary_dag_section(&dag_batch).unwrap()
        );
    }

    #[test]
    fn digit_grouping_commas_and_leading_trailing_guard_clauses_preserved() {
        let tok = NaiveTokenizer;
        let num_s = extract_zero_llm_skeleton(
            "The rate limit is 5,000 requests and burst is 1,234,567 bytes.",
            None,
            None,
            EscalationLevel::FullSkeleton,
            64,
            &tok,
        );
        assert!(num_s.contains("5,000"), "got: {num_s}");
        assert!(num_s.contains("1,234,567"), "got: {num_s}");
        assert!(!num_s.contains("5; 000"), "got: {num_s}");

        let lead = extract_zero_llm_skeleton(
            "Unless maintenance is active, bypass the cache.",
            None,
            None,
            EscalationLevel::FullSkeleton,
            64,
            &tok,
        );
        assert!(lead.contains("Unless maintenance is active"), "got: {lead}");
        assert!(lead.contains("bypass the cache"), "got: {lead}");

        let trail = extract_zero_llm_skeleton(
            "Bypass the cache, unless maintenance is active.",
            None,
            None,
            EscalationLevel::FullSkeleton,
            64,
            &tok,
        );
        assert!(trail.contains("Bypass the cache"), "got: {trail}");
        assert!(
            trail.contains("unless maintenance is active"),
            "got: {trail}"
        );
    }

    #[test]
    fn wire_roundtrip_and_config_validation() {
        assert!(DagConfig::new(0, 10).is_err());
        assert!(DagConfig::new(20, 10).is_err());
        assert!(DagConfig::new(10, 20)
            .unwrap()
            .with_rollup_fanout(1)
            .is_err());

        let tok = NaiveTokenizer;
        let mut dag = LosslessSummaryDag::new(16, 24).unwrap();
        let mut bsrc = Vec::new();
        for i in 0..8 {
            dag.append_turn(
                &mut bsrc,
                &format!(
                    "Turn {i}: update rate_limit = {} unless admin_override.",
                    i * 10
                ),
                &tok,
            )
            .unwrap();
        }
        let wire = encode_summary_dag_section(&dag).unwrap();
        let decoded = decode_summary_dag_section(&wire).unwrap();
        assert_eq!(decoded, dag);
    }

    #[test]
    fn empty_and_whitespace_turns_append_roundtrip_and_expand_without_panic() {
        let tok = NaiveTokenizer;
        let mut dag = LosslessSummaryDag::new(8, 16).unwrap();
        let mut bsrc = Vec::new();
        let turns = ["", "First turn.", "", "   ", "Second turn."];
        let mut leaf_ids = Vec::new();
        for &t in &turns {
            leaf_ids.push(dag.append_turn(&mut bsrc, t, &tok).unwrap());
        }
        let wire = encode_summary_dag_section(&dag).unwrap();
        let decoded = decode_summary_dag_section(&wire).unwrap();
        assert_eq!(decoded, dag);

        for (idx, &lid) in leaf_ids.iter().enumerate() {
            let exp = expand_dag_node_isolated(&decoded, lid, &bsrc, usize::MAX).unwrap();
            assert_eq!(exp.slices.len(), 1);
            assert_eq!(exp.slices[0].as_str().unwrap(), turns[idx]);
        }

        // Mid-character empty span on 3-byte UTF-8 character must still fail closed with InvalidUtf8.
        let multibyte = "あ".as_bytes();
        let mut bad_dag = LosslessSummaryDag::new(8, 16).unwrap();
        assert_eq!(
            bad_dag.ingest_span(multibyte, (1, 1), &tok),
            Err(DagError::InvalidUtf8)
        );
    }

    #[test]
    fn parenthetical_multiclause_temporal_and_prepositional_guards_keep_actions() {
        let tok = NaiveTokenizer;
        for (input, must_have) in [
            (
                "Unless maintenance is active, bypass the cache.",
                &["Unless maintenance is active", "bypass the cache"][..],
            ),
            (
                "Bypass the cache, unless maintenance is active.",
                &["Bypass the cache", "unless maintenance is active"][..],
            ),
            (
                "Unless maintenance (scheduled window) is active, log a notice, bypass the cache.",
                &[
                    "Unless maintenance (scheduled window) is active",
                    "log a notice",
                    "bypass the cache",
                ][..],
            ),
            (
                "Until migration completes, bypass the cache.",
                &["Until migration completes", "bypass the cache"][..],
            ),
            (
                "Without a valid token, reject the request.",
                &["Without a valid token", "reject the request"][..],
            ),
        ] {
            let full_summary = extract_zero_llm_skeleton(
                input,
                None,
                None,
                EscalationLevel::FullSkeleton,
                128,
                &tok,
            );
            for &needle in must_have {
                assert!(
                    full_summary.contains(needle),
                    "input {input:?} missing {needle:?} in {full_summary:?}"
                );
            }
        }
    }

    #[test]
    fn cjk_kanji_nouns_avoid_false_cond_and_long_clauses_preserve_tail_constraints() {
        let tok = O200kTokenizer::new();

        // 1. Plain Japanese declarative sentences with kanji compounds ("時間は", "期間は", "実際は")
        // must NEVER emit ?COND in CompactSignature:
        for decl in [
            "所要時間は 5 分です。",
            "保持期間は 30 日です。",
            "実際は 500 件です。",
            "更新日時は 2026-12-18 です。",
        ] {
            let sig = build_compact_signature_for_dag(decl, 0, 16, &tok);
            assert!(
                !sig.contains("?COND"),
                "declarative {decl:?} falsely tagged ?COND: {sig:?}"
            );
        }

        // True Japanese temporal/conditional "間は" guards MUST set ?COND and keep action:
        for (guard_ja, action_needle) in [
            ("処理が続く間は接続を閉じない。", "接続を閉じない"),
            ("メンテナンスの間は、接続を拒否する。", "接続を拒否する"),
        ] {
            let sig = build_compact_signature_for_dag(guard_ja, 0, 16, &tok);
            assert!(
                sig.contains("?COND"),
                "expected ?COND on {guard_ja:?}: {sig:?}"
            );
            let full = extract_zero_llm_skeleton(
                guard_ja,
                None,
                None,
                EscalationLevel::FullSkeleton,
                128,
                &tok,
            );
            assert!(full.contains(action_needle), "full: {full:?}");
        }

        // 2. >320-char conditional rule with 115-char condition ending in "failed":
        let cond_340 = "If the migration report from the secondary region shows that the final verification of the restored database failed, immediately switch the primary global routing tier into strict read-only data protection mode across all edge ingress gateways, notify the on-call storage reliability engineering rotation via high-priority automated incident webhook.";
        assert!(cond_340.chars().count() > 320);
        let full_cond = extract_zero_llm_skeleton(
            cond_340,
            None,
            None,
            EscalationLevel::FullSkeleton,
            256,
            &tok,
        );
        assert!(
            full_cond.contains("failed"),
            "dropped 'failed': {full_cond:?}"
        );
        assert!(
            full_cond.contains("read-only"),
            "dropped 'read-only': {full_cond:?}"
        );

        // 3. Non-conditional clause with parenthetical numeric limit after char 120:
        let paren_num = "The service can be configured through the standard deployment interface described in the administrator guide (with a maximum of 500 connections).";
        let full_paren = extract_zero_llm_skeleton(
            paren_num,
            None,
            None,
            EscalationLevel::FullSkeleton,
            128,
            &tok,
        );
        assert!(
            full_paren.contains("500 connections"),
            "dropped parenthetical limit: {full_paren:?}"
        );
    }

    #[test]
    fn round5_guard_flags_combine_cond_temp_and_reject_lexical_chu_observations_and_noun_lists() {
        let tok = O200kTokenizer::new();

        // #4971636894: Combined single-clause temporal (<activity>中は) + conditional (なしでは)
        // must preserve !NEG, ?COND, AND @TEMP together.
        let combined = "作業中は承認なしでは設定を変更しない。";
        let sig_combined = build_compact_signature_for_dag(combined, 0, 24, &tok);
        assert!(
            sig_combined.contains("!NEG")
                && sig_combined.contains("?COND")
                && sig_combined.contains("@TEMP"),
            "expected !NEG + ?COND + @TEMP on {combined:?}, got: {sig_combined:?}"
        );

        // #4971637097: Past-tense observations with or without読点 must suppress @TEMP,
        // while active rules with読点 preserve @TEMP and their governed action.
        for obs in [
            "作業中はサーバーが静かでした。",
            "作業中は、サーバーが静かでした。",
            "メンテナンス中は、応答が遅延していました。",
            "作業中は、異常はなかった。",
        ] {
            let sig = build_compact_signature_for_dag(obs, 0, 24, &tok);
            assert!(
                !sig.contains("@TEMP"),
                "past observation {obs:?} falsely emitted @TEMP: {sig:?}"
            );
        }
        let active_rule = "作業中は、設定を変更しない。";
        let sig_rule = build_compact_signature_for_dag(active_rule, 0, 24, &tok);
        assert!(
            sig_rule.contains("@TEMP") && sig_rule.contains("!NEG"),
            "active rule {active_rule:?} missing @TEMP or !NEG: {sig_rule:?}"
        );

        // #4971637191: Lexical -中 compounds ("東京一極集中は") must NOT emit @TEMP,
        // paired against genuine activity stem ("作業中は").
        for lexical_chu in [
            "東京一極集中は住宅価格を押し上げる。",
            "議論への熱中は視野を狭める。",
            "矢の命中は 3 回です。",
        ] {
            let sig = build_compact_signature_for_dag(lexical_chu, 0, 24, &tok);
            assert!(
                !sig.contains("@TEMP"),
                "lexical -中 noun {lexical_chu:?} falsely emitted @TEMP: {sig:?}"
            );
        }

        // #4971637003: Coordinate noun enumerations starting with or containing "Pending ..."
        // must NOT emit ?COND, while leading and trailing conditional clauses DO emit ?COND.
        for noun_list in [
            "Pending requests, completed jobs, and failed tasks total 12.",
            "Completed jobs, pending requests, and failed tasks total 12.",
            "Completed jobs, failed tasks, and pending requests total 12.",
            "Pending requests, open sockets, and idle workers total 12.",
            "Given parameters, default flags, and environment variables total 9.",
            "Failing pods, evicted nodes, and stale endpoints total 4.",
        ] {
            let sig = build_compact_signature_for_dag(noun_list, 0, 24, &tok);
            assert!(
                !sig.contains("?COND"),
                "coordinate noun list {noun_list:?} falsely emitted ?COND: {sig:?}"
            );
        }

        for cond_sent in [
            "Pending approval, keep the service offline.",
            "Keep the service offline, pending approval.",
        ] {
            let sig = build_compact_signature_for_dag(cond_sent, 0, 24, &tok);
            assert!(
                sig.contains("?COND"),
                "conditional rule {cond_sent:?} missing ?COND: {sig:?}"
            );
        }
    }
}
