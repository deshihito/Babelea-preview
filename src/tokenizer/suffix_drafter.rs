//! Phase 20 (Issue #159 / P20-SW5): Bi-Temporal & Biba-Quarantine-Masked Infinite-Context
//! Suffix Drafter over packed `u24` `TokenArena` indices (`TAG_SUFFIX_AUTOMATON = 24`).
//!
//! Upgrades model-free suffix speculative decoding (inspired by NeurIPS 2025 SuffixDecoding)
//! for Babelea's deterministic token-space architecture:
//! 1. **Dual Suffix Index**:
//!    - [`GlobalSuffixIndex`]: Linear-space packed `u24` (`3 B/token`) corpus arena paired with
//!      an offline $O(N \log N)$ Reversed-Context Suffix Array (`RSA`), `u8`-clamped LCP array
//!      (`RLCP`), 64-entry block-skip validity summaries, and `TAG_SUFFIX_AUTOMATON = 24`
//!      CRC-32 wire serialization with fail-closed bounds checks.
//!    - [`SessionSuffixRing`]: Zero-rebuild $O(1)$-per-token online ring index for ongoing
//!      session generation and dynamically ingested turns.
//! 2. **Zero-Heap-Alloc Hot-Path Query ([`InfiniteSuffixDrafter::propose_into_scratch`])**:
//!    - Reuses caller-owned [`SuffixDraftScratch`] fixed buffers (`0` heap allocations on query)
//!      and emits a flat, topologically ordered (`parent < child`) [`SuffixDraftTree`]
//!      (`<= 128` nodes, `<= 64` depth) directly compatible with
//!      [`crate::serialize::draft_tree::ContinuationDraftTree`] and [`DraftNode`].
//! 3. **Bi-Temporal & Biba `L0Staging` Hard Masking**:
//!    - Deterministically skips any occurrence whose span fails
//!      `valid_from <= current_epoch && current_epoch < invalid_at` or carries
//!      [`TrustTier::L0Staging`] when `quarantine_l0 == true`, preventing deprecated refactored
//!      signatures or uncorroborated `L0Staging` payloads from ever polluting draft trees.
//! 4. **Empirical Entropy Adaptive Speculation Depth**:
//!    - Computes fixed-point `Q16.16` empirical Shannon branching entropy and top-1 transition
//!      probability to expand deeply (`32..=64` tokens) on deterministic code, SQL, and JSON
//!      continuations while shrinking depth and node budget automatically on high-entropy forks.

use crate::bpack::{Bpack, FactMeta, Tombstone, FLAG_EXPLICIT_VALIDITY};
use crate::entities::extract_entities_with_spans;
use crate::fact::{
    fnv1a, Day, Entity, EpistemicProofEdgeKind, FactId, RelationEdge, RelationKind, TokenId,
};
use crate::ingest::{parse_validity_clause, ValidityClause};
use crate::resolve::find_dates;
use crate::text_norm::light_stem;
use crate::tokenizer::{
    BvocabTokenizer, O200kTokenizer, PluggableBpeTokenizer, Tokenizer as BabeleaTokenizer,
};
use crate::federated::epistemic_diff::TrustTier as EpistemicDiffTrustTier;
pub use crate::ingest::biba_manifest::TrustTier;
use crate::ingest::biba_manifest::{
    TRUST_MASK_ACTIVE_ALL, TRUST_MASK_L0_STAGING, TRUST_MASK_VERIFIED_DEFAULT,
};
use crate::ingest::media_deflate::crc32;
use crate::serialize::draft_tree::{DraftNode, MAX_TREE_NODES};
use crate::store::Store;
use std::collections::HashMap;
use std::fmt;

/// `.bpack` v0.6.0 wire section tag for serialized [`GlobalSuffixIndex`] payloads.
pub const TAG_SUFFIX_AUTOMATON: u32 = 24;

/// Maximum suffix match length (`p <= 64` `u24` tokens) queried across global and session indices.
pub const MAX_INFINITE_SUFFIX_MATCH: usize = 64;

/// Maximum speculative continuation depth (`1..=64` tokens) emitted into [`SuffixDraftTree`].
pub const MAX_INFINITE_DRAFT_DEPTH: usize = 64;

/// Maximum candidate nodes (`1..=128`, matching 128-bit causal tree-attention masks).
pub const MAX_INFINITE_DRAFT_NODES: usize = MAX_TREE_NODES;

/// 24-bit token mask (`0x00FF_FFFF`, `16,777,216` multimodal + text BPE vocabulary space).
pub const U24_TOKEN_MASK: u32 = 0x00FF_FFFF;

/// Fixed-point `1.0` in `Q16.16` arithmetic (`65,536`).
pub const Q16_ONE: u32 = 1 << 16;

const SUFFIX_WIRE_MAGIC: [u8; 8] = *b"BSAU\x00\x01\x00\x00";
const SUFFIX_WIRE_VERSION: u32 = 1;
const SUFFIX_WIRE_FLAG_U24_PACKED: u32 = 1 << 0;
const SUFFIX_WIRE_HEADER_BYTES: usize = 48;
const SUFFIX_WIRE_SPAN_RECORD_BYTES: usize = 36;
const MAX_WIRE_TOKENS: usize = 64 * 1024 * 1024;

const RSA_BLOCK_STRIDE: usize = 64;
const MAX_SCRATCH_OCCURRENCES: usize = 128;
const MAX_FRONTIER_CANDIDATES: usize = 256;
const MAX_BRANCH_CAP: usize = 16;

const SESSION_HASH_BITS: u32 = 13;
const SESSION_HASH_BUCKETS: usize = 1 << SESSION_HASH_BITS; // 8,192 buckets
const SESSION_HASH_MASK: usize = SESSION_HASH_BUCKETS - 1;
const DEFAULT_SESSION_RING_CAPACITY: usize = 16_384;
const NO_SEQ: u64 = u64::MAX;

/// Convert a [`crate::federated::epistemic_diff::TrustTier`] into the canonical BMAN v3 [`TrustTier`].
#[inline]
pub const fn from_epistemic_diff_trust_tier(tier: EpistemicDiffTrustTier) -> TrustTier {
    match tier {
        EpistemicDiffTrustTier::ColdArchive => TrustTier::ColdArchive,
        EpistemicDiffTrustTier::L0 => TrustTier::L0Staging,
        EpistemicDiffTrustTier::L1 => TrustTier::L1Corroborated,
        EpistemicDiffTrustTier::L2 => TrustTier::L2Verified,
        EpistemicDiffTrustTier::L3 => TrustTier::L3Axiom,
    }
}

/// Exact deterministic integer `log2(x)` in `Q16.16` fixed-point bits (`0` for `x <= 1`).
#[inline]
pub const fn ulog2_q16(x: u32) -> u32 {
    if x <= 1 {
        return 0;
    }
    let int_part = 31 - x.leading_zeros();
    let mut m: u64 = if int_part >= 30 {
        (x as u64) >> (int_part - 30)
    } else {
        (x as u64) << (30 - int_part)
    };
    let mut frac: u32 = 0;
    let mut bit: u32 = 1 << 15;
    while bit > 0 {
        m = (m * m) >> 30;
        if m >= (1u64 << 31) {
            m >>= 1;
            frac |= bit;
        }
        bit >>= 1;
    }
    (int_part << 16) | frac
}

/// Compute empirical Shannon entropy (`Q16.16` bits) and top-1 branch probability (`Q16.16`)
/// from branch frequency counts summing to `total_count`.
#[inline]
pub fn empirical_entropy_and_top_prob_q16(counts: &[u32], total_count: u32) -> (u32, u32) {
    if counts.is_empty() || total_count == 0 {
        return (0, 0);
    }
    let mut max_c = 0u32;
    let mut weighted_log_sum: u64 = 0;
    for &c in counts {
        if c == 0 {
            continue;
        }
        if c > max_c {
            max_c = c;
        }
        weighted_log_sum += (c as u64) * (ulog2_q16(c) as u64);
    }
    let top_prob_q16 = (((max_c as u64) << 16) / (total_count as u64)).min(Q16_ONE as u64) as u32;
    if max_c == total_count {
        return (0, Q16_ONE);
    }
    let log_total = ulog2_q16(total_count) as u64;
    let mean_log_c = weighted_log_sum / (total_count as u64);
    let entropy_q16 = log_total.saturating_sub(mean_log_c) as u32;
    (entropy_q16, top_prob_q16)
}

/// Bi-temporal validity interval `[valid_from, invalid_at)` and Biba [`TrustTier`] attached to an indexed token span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanValidityMeta {
    /// Logical identifier of the originating fact or document span.
    pub fact_id: FactId,
    /// Inclusive epoch at which this span becomes valid (`valid_from <= current_epoch`).
    pub valid_from: i64,
    /// Exclusive epoch at which this span expires (`current_epoch < invalid_at`).
    pub invalid_at: i64,
    /// Biba integrity trust tier (`ColdArchive..=L3Axiom`).
    pub trust_tier: TrustTier,
}

impl Default for SpanValidityMeta {
    fn default() -> Self {
        Self::active_verified(0)
    }
}

impl SpanValidityMeta {
    /// Construct explicit bi-temporal and Biba validity metadata for a token span.
    #[inline]
    pub const fn new(
        fact_id: FactId,
        valid_from: i64,
        invalid_at: i64,
        trust_tier: TrustTier,
    ) -> Self {
        Self {
            fact_id,
            valid_from,
            invalid_at,
            trust_tier,
        }
    }

    /// Construct an always-active [`TrustTier::L2Verified`] span metadata descriptor.
    #[inline]
    pub const fn active_verified(fact_id: FactId) -> Self {
        Self {
            fact_id,
            valid_from: i64::MIN,
            invalid_at: i64::MAX,
            trust_tier: TrustTier::L2Verified,
        }
    }

    /// Construct a quarantined [`TrustTier::L0Staging`] span metadata descriptor.
    #[inline]
    pub const fn l0_staging(fact_id: FactId, valid_from: i64, invalid_at: i64) -> Self {
        Self {
            fact_id,
            valid_from,
            invalid_at,
            trust_tier: TrustTier::L0Staging,
        }
    }

    /// Construct metadata using [`crate::federated::epistemic_diff::TrustTier`].
    #[inline]
    pub const fn from_epistemic_diff(
        fact_id: FactId,
        valid_from: i64,
        invalid_at: i64,
        tier: EpistemicDiffTrustTier,
    ) -> Self {
        Self {
            fact_id,
            valid_from,
            invalid_at,
            trust_tier: from_epistemic_diff_trust_tier(tier),
        }
    }

    /// Returns `true` iff this span is temporally active at `filter.current_epoch` and permitted
    /// by the Biba `L0Staging` quarantine and `allowed_trust_mask` policy.
    #[inline]
    pub const fn is_active_at(&self, filter: &ActiveEpochFilter) -> bool {
        if !(self.valid_from <= filter.current_epoch && filter.current_epoch < self.invalid_at) {
            return false;
        }
        if filter.quarantine_l0 && matches!(self.trust_tier, TrustTier::L0Staging) {
            return false;
        }
        (self.trust_tier.bit_mask() & filter.allowed_trust_mask) != 0
    }
}

/// Query-time bi-temporal epoch and Biba trust filter applied during suffix search and tree expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveEpochFilter {
    /// Active query epoch (`valid_from <= current_epoch && current_epoch < invalid_at`).
    pub current_epoch: i64,
    /// When `true` (default), hard-masks all [`TrustTier::L0Staging`] spans out of draft proposals.
    pub quarantine_l0: bool,
    /// Bitmask of permitted [`TrustTier`] discriminants.
    pub allowed_trust_mask: u8,
}

impl Default for ActiveEpochFilter {
    fn default() -> Self {
        Self::new(0)
    }
}

impl ActiveEpochFilter {
    /// Create a default filter at `current_epoch` with `quarantine_l0 = true` and
    /// `allowed_trust_mask = TRUST_MASK_VERIFIED_DEFAULT` (`L1Corroborated | L2Verified | L3Axiom`).
    #[inline]
    pub const fn new(current_epoch: i64) -> Self {
        Self {
            current_epoch,
            quarantine_l0: true,
            allowed_trust_mask: TRUST_MASK_VERIFIED_DEFAULT,
        }
    }

    /// Create an unquarantined filter at `current_epoch` permitting all active tiers
    /// (`L0Staging..=L3Axiom`, still excluding `ColdArchive`).
    #[inline]
    pub const fn allow_active_including_l0(current_epoch: i64) -> Self {
        Self {
            current_epoch,
            quarantine_l0: false,
            allowed_trust_mask: TRUST_MASK_ACTIVE_ALL,
        }
    }

    /// Toggle hard quarantine of [`TrustTier::L0Staging`] spans.
    #[inline]
    pub const fn with_quarantine_l0(mut self, quarantine_l0: bool) -> Self {
        self.quarantine_l0 = quarantine_l0;
        if quarantine_l0 {
            self.allowed_trust_mask &= !TRUST_MASK_L0_STAGING;
        } else {
            self.allowed_trust_mask |= TRUST_MASK_L0_STAGING;
        }
        self
    }

    /// Override the permitted Biba trust bitmask (`quarantine_l0 = true` still enforces `L0Staging` exclusion).
    #[inline]
    pub const fn with_allowed_trust_mask(mut self, mask: u8) -> Self {
        self.allowed_trust_mask = if self.quarantine_l0 {
            mask & !TRUST_MASK_L0_STAGING
        } else {
            mask
        };
        self
    }

    /// Effective bitmask of allowed [`TrustTier`]s after applying `quarantine_l0`.
    #[inline]
    pub const fn effective_trust_mask(&self) -> u8 {
        if self.quarantine_l0 {
            self.allowed_trust_mask & !TRUST_MASK_L0_STAGING
        } else {
            self.allowed_trust_mask
        }
    }
}

/// Borrowed input span passed to [`GlobalSuffixIndex::build_from_spans`].
#[derive(Clone, Copy, Debug)]
pub struct CorpusSpan<'a> {
    /// Token sequence for this span (valid `u24` tokens `0..=0xFF_FFFF`; out-of-range `> 0xFF_FFFF` tokens act as non-indexable span boundaries rather than truncating).
    pub tokens: &'a [TokenId],
    /// Bi-temporal and Biba trust metadata for this span.
    pub meta: SpanValidityMeta,
}

impl<'a> CorpusSpan<'a> {
    /// Construct a borrowed corpus span with explicit validity metadata.
    #[inline]
    pub const fn new(tokens: &'a [TokenId], meta: SpanValidityMeta) -> Self {
        Self { tokens, meta }
    }

    /// Construct an always-active [`TrustTier::L2Verified`] corpus span.
    #[inline]
    pub const fn active_verified(fact_id: FactId, tokens: &'a [TokenId]) -> Self {
        Self {
            tokens,
            meta: SpanValidityMeta::active_verified(fact_id),
        }
    }
}

/// Configuration controlling [`InfiniteSuffixDrafter`] suffix matching and adaptive tree speculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixDrafterConfig {
    /// Minimum suffix match length (`1..=64`, default `2`).
    pub min_suffix_len: usize,
    /// Maximum suffix match length (`min_suffix_len..=64`, default `64`).
    pub max_suffix_len: usize,
    /// Hard ceiling on speculative draft depth (`1..=64`, default `64`).
    pub max_depth: usize,
    /// Maximum outgoing branches expanded at any single node (`1..=16`, default `4`).
    pub max_branch: usize,
    /// Hard ceiling on total candidate nodes in [`SuffixDraftTree`] (`1..=128`, default `128`).
    pub max_nodes: usize,
    /// Linear scaling factor `alpha` in `Q16.16` mapping matched suffix length `p` to
    /// `base_depth = min(max_depth, alpha * p)` (default `8.0` = `8 << 16`).
    pub depth_alpha_q16: u32,
    /// Minimum continuation depth budget when an active match is found under high entropy (`1..=max_depth`, default `2`).
    pub min_adaptive_depth: usize,
    /// Minimum cumulative empirical path probability in `Q16.16` (`0..=65536`, default `2048` = `3.125%`).
    pub min_path_prob_q16: u32,
    /// Enable empirical Shannon entropy adaptive depth and node budget scaling (default `true`).
    pub adaptive_entropy_control: bool,
}

impl Default for SuffixDrafterConfig {
    fn default() -> Self {
        Self {
            min_suffix_len: 2,
            max_suffix_len: MAX_INFINITE_SUFFIX_MATCH,
            max_depth: MAX_INFINITE_DRAFT_DEPTH,
            max_branch: 4,
            max_nodes: MAX_INFINITE_DRAFT_NODES,
            depth_alpha_q16: 8 * Q16_ONE,
            min_adaptive_depth: 2,
            min_path_prob_q16: 2048,
            adaptive_entropy_control: true,
        }
    }
}

impl SuffixDrafterConfig {
    /// Configure `[min_len, max_len]` suffix match window (`1..=64`).
    #[inline]
    pub fn with_suffix_window(mut self, min_len: usize, max_len: usize) -> Self {
        let lo = min_len.clamp(1, MAX_INFINITE_SUFFIX_MATCH);
        let hi = max_len.clamp(lo, MAX_INFINITE_SUFFIX_MATCH);
        self.min_suffix_len = lo;
        self.max_suffix_len = hi;
        self
    }

    /// Configure maximum speculative depth (`1..=64`).
    #[inline]
    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth.clamp(1, MAX_INFINITE_DRAFT_DEPTH);
        self
    }

    /// Configure maximum per-node branching factor (`1..=16`).
    #[inline]
    pub fn with_max_branch(mut self, max_branch: usize) -> Self {
        self.max_branch = max_branch.clamp(1, MAX_BRANCH_CAP);
        self
    }

    /// Configure maximum total candidate nodes (`1..=128`).
    #[inline]
    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes.clamp(1, MAX_INFINITE_DRAFT_NODES);
        self
    }

    /// Configure `Q16.16` minimum cumulative empirical path probability (`0..=65536`).
    #[inline]
    pub fn with_min_path_prob_q16(mut self, min_path_prob_q16: u32) -> Self {
        self.min_path_prob_q16 = min_path_prob_q16.min(Q16_ONE);
        self
    }

    /// Enable or disable empirical entropy adaptive speculation scaling.
    #[inline]
    pub fn with_adaptive_entropy_control(mut self, enabled: bool) -> Self {
        self.adaptive_entropy_control = enabled;
        self
    }

    #[inline]
    fn sanitized(self) -> Self {
        let min_s = self.min_suffix_len.clamp(1, MAX_INFINITE_SUFFIX_MATCH);
        let max_s = self.max_suffix_len.clamp(min_s, MAX_INFINITE_SUFFIX_MATCH);
        let max_d = self.max_depth.clamp(1, MAX_INFINITE_DRAFT_DEPTH);
        let min_ad = self.min_adaptive_depth.clamp(1, max_d);
        Self {
            min_suffix_len: min_s,
            max_suffix_len: max_s,
            max_depth: max_d,
            max_branch: self.max_branch.clamp(1, MAX_BRANCH_CAP),
            max_nodes: self.max_nodes.clamp(1, MAX_INFINITE_DRAFT_NODES),
            depth_alpha_q16: self.depth_alpha_q16.max(Q16_ONE),
            min_adaptive_depth: min_ad,
            min_path_prob_q16: self.min_path_prob_q16.min(Q16_ONE),
            adaptive_entropy_control: self.adaptive_entropy_control,
        }
    }
}

/// One candidate `u24` token node in a topologically ordered [`SuffixDraftTree`].
///
/// Layout and parent-indexing (`parent == -1` for depth-1 root children, `0 <= parent < idx`
/// for deeper nodes) match [`crate::serialize::draft_tree::DraftNode`] 1-to-1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SuffixDraftNode {
    /// Proposed `u24` token ID (`0..=0xFF_FFFF`).
    pub token: TokenId,
    /// Parent node index in [`SuffixDraftTree::nodes`], or `-1` for depth-1 root children.
    pub parent: i16,
    /// 1-based speculative depth (`1..=64`).
    pub depth: u8,
    /// Number of active (non-expired, Biba-permitted) occurrences supporting this node.
    pub support_count: u16,
    /// 0-based span ordinal in the originating index (truncated to `u16` for [`DraftNode`] parity).
    pub source_fact_ord: u16,
    /// Cumulative empirical path probability in `Q16.16` (`0..=65536`).
    pub empirical_prob_q16: u32,
    /// Primary supporting [`FactId`] from active span metadata.
    pub source_fact_id: FactId,
}

impl SuffixDraftNode {
    /// Convert directly into a [`crate::serialize::draft_tree::DraftNode`].
    #[inline]
    pub const fn to_draft_node(self) -> DraftNode {
        DraftNode {
            token: self.token,
            parent: self.parent,
            depth: self.depth,
            support_count: self.support_count,
            source_fact_ord: self.source_fact_ord,
        }
    }
}

impl From<SuffixDraftNode> for DraftNode {
    #[inline]
    fn from(node: SuffixDraftNode) -> Self {
        node.to_draft_node()
    }
}

/// Stack-resident, zero-heap-allocation flat candidate continuation tree (`<= 128` nodes, `<= 64` depth)
/// compatible with [`crate::serialize::draft_tree::ContinuationDraftTree`].
#[derive(Clone, Debug)]
pub struct SuffixDraftTree {
    nodes: [SuffixDraftNode; MAX_INFINITE_DRAFT_NODES],
    len: u16,
    matched_suffix_len: u8,
    max_depth_reached: u8,
    effective_max_depth: u8,
    effective_max_nodes: u8,
    active_match_count: u16,
    root_entropy_q16: u32,
    root_top_prob_q16: u32,
}

impl Default for SuffixDraftTree {
    fn default() -> Self {
        Self::empty()
    }
}

impl SuffixDraftTree {
    /// Construct an empty stack-resident draft tree (`0` heap allocations).
    #[inline]
    pub const fn empty() -> Self {
        Self {
            nodes: [SuffixDraftNode {
                token: 0,
                parent: -1,
                depth: 0,
                support_count: 0,
                source_fact_ord: 0,
                empirical_prob_q16: 0,
                source_fact_id: 0,
            }; MAX_INFINITE_DRAFT_NODES],
            len: 0,
            matched_suffix_len: 0,
            max_depth_reached: 0,
            effective_max_depth: 0,
            effective_max_nodes: 0,
            active_match_count: 0,
            root_entropy_q16: 0,
            root_top_prob_q16: 0,
        }
    }

    /// Reset the tree in $O(1)$ time without zeroing backing node storage.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.matched_suffix_len = 0;
        self.max_depth_reached = 0;
        self.effective_max_depth = 0;
        self.effective_max_nodes = 0;
        self.active_match_count = 0;
        self.root_entropy_q16 = 0;
        self.root_top_prob_q16 = 0;
    }

    /// Active slice of topologically ordered candidate nodes (`parent < index as i16`).
    #[inline]
    pub fn nodes(&self) -> &[SuffixDraftNode] {
        &self.nodes[..self.len as usize]
    }

    /// Number of candidate nodes currently emitted (`0..=128`).
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` when no candidate nodes were emitted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Length (`0..=64`) of the longest active prefix suffix matched across Global and Session indices.
    #[inline]
    pub fn matched_suffix_len(&self) -> usize {
        self.matched_suffix_len as usize
    }

    /// Maximum continuation depth (`0..=64`) reached among emitted candidate nodes.
    #[inline]
    pub fn max_depth_reached(&self) -> usize {
        self.max_depth_reached as usize
    }

    /// Adaptive maximum continuation depth budget (`0..=64`) selected from suffix length and entropy.
    #[inline]
    pub fn effective_max_depth(&self) -> usize {
        self.effective_max_depth as usize
    }

    /// Adaptive node expansion budget (`0..=128`) selected from empirical branching entropy.
    #[inline]
    pub fn effective_max_nodes(&self) -> usize {
        self.effective_max_nodes as usize
    }

    /// Total number of active, Biba-permitted suffix occurrences aggregated at the root.
    #[inline]
    pub fn active_match_count(&self) -> usize {
        self.active_match_count as usize
    }

    /// Empirical root branching Shannon entropy in `Q16.16` bits (`0` for deterministic single-branch).
    #[inline]
    pub fn root_entropy_q16(&self) -> u32 {
        self.root_entropy_q16
    }

    /// Top-1 root branch empirical probability in `Q16.16` (`65536 = 1.0`).
    #[inline]
    pub fn root_top_prob_q16(&self) -> u32 {
        self.root_top_prob_q16
    }

    /// Iterate `(node_index, &SuffixDraftNode)` for direct children of `parent_idx` (`-1` for root).
    pub fn children_of(&self, parent_idx: i16) -> impl Iterator<Item = (usize, &SuffixDraftNode)> {
        self.nodes()
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.parent == parent_idx)
    }

    /// Build a 128-bit causal ancestor bitmask for `node_idx` in parallel tree attention
    /// (identical contract to [`crate::serialize::draft_tree::ContinuationDraftTree::attention_ancestor_mask`]).
    #[inline]
    pub fn attention_ancestor_mask(&self, node_idx: usize) -> u128 {
        if node_idx >= self.len() {
            return 0;
        }
        let mut mask = 0u128;
        let mut cur = node_idx as i16;
        while cur >= 0 {
            let idx = cur as usize;
            mask |= 1u128 << idx;
            cur = self.nodes[idx].parent;
        }
        mask
    }

    /// Lossless greedy tree-verification oracle matching `oracle_continuation` from `parent = -1`,
    /// returning the number of consecutively accepted draft tokens (`0..=64`).
    pub fn verify_greedy_continuation(&self, oracle_continuation: &[TokenId]) -> usize {
        let active = self.nodes();
        if active.is_empty() || oracle_continuation.is_empty() {
            return 0;
        }
        let mut cur_parent: i16 = -1;
        let mut accepted = 0usize;
        for &raw_target in oracle_continuation {
            if raw_target > U24_TOKEN_MASK {
                break;
            }
            let mut next_parent: Option<i16> = None;
            for (idx, node) in active.iter().enumerate() {
                if node.parent == cur_parent && node.token == raw_target {
                    next_parent = Some(idx as i16);
                    break;
                }
            }
            match next_parent {
                Some(p) => {
                    cur_parent = p;
                    accepted += 1;
                }
                None => break,
            }
        }
        accepted
    }

    /// Extract the highest-empirical-probability draft chain into a caller-provided stack buffer
    /// with zero heap allocations, returning the chain length (`0..=64`).
    pub fn greedy_best_path_into(
        &self,
        out_tokens: &mut [TokenId; MAX_INFINITE_DRAFT_DEPTH],
    ) -> usize {
        let active = self.nodes();
        let mut cur_parent: i16 = -1;
        let mut depth = 0usize;
        while depth < MAX_INFINITE_DRAFT_DEPTH {
            let mut best_child: Option<(usize, &SuffixDraftNode)> = None;
            for (idx, node) in active.iter().enumerate() {
                if node.parent == cur_parent {
                    let take = match best_child {
                        None => true,
                        Some((_, prev)) => {
                            node.empirical_prob_q16 > prev.empirical_prob_q16
                                || (node.empirical_prob_q16 == prev.empirical_prob_q16
                                    && node.support_count > prev.support_count)
                        }
                    };
                    if take {
                        best_child = Some((idx, node));
                    }
                }
            }
            match best_child {
                Some((idx, node)) => {
                    out_tokens[depth] = node.token;
                    depth += 1;
                    cur_parent = idx as i16;
                }
                None => break,
            }
        }
        depth
    }

    /// Zero-allocation export into a flat parent-indexed [`DraftNode`] array matching
    /// [`crate::serialize::draft_tree::ContinuationDraftTree::nodes`].
    #[inline]
    pub fn export_draft_nodes_into(&self, out: &mut [DraftNode; MAX_TREE_NODES]) -> usize {
        let n = self.len();
        for (dst, src) in out[..n].iter_mut().zip(self.nodes().iter()) {
            *dst = src.to_draft_node();
        }
        n
    }

    /// Convenience conversion returning an owned `Vec<DraftNode>` in topological parent order.
    pub fn to_draft_nodes(&self) -> Vec<DraftNode> {
        self.nodes().iter().map(|n| n.to_draft_node()).collect()
    }
}

/// Model-free external multi-token draft proposer interface (operating orthogonally to MTP heads).
pub trait ExternalDraftProposal {
    /// Populate `out_tree` with speculative continuation candidates for `prefix_tokens`
    /// under `filter`, performing zero heap allocations by reusing `scratch`.
    fn propose_draft_into(
        &self,
        prefix_tokens: &[TokenId],
        filter: &ActiveEpochFilter,
        scratch: &mut SuffixDraftScratch,
        out_tree: &mut SuffixDraftTree,
    );
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OccurrenceSource {
    #[default]
    Global,
    Session,
}

#[derive(Clone, Copy, Debug, Default)]
struct OccurrenceRef {
    source: OccurrenceSource,
    /// In `Global`: `u32` token position of `depth = 1` continuation token.
    /// In `Session`: `u32` low bits (`seq as u32`) alongside `session_base_seq` offset, stored via `seq64`.
    cont_pos: u32,
    cont_seq: u64,
    avail_len: u8,
    first_tok: TokenId,
    fact_ord: u16,
    fact_id: FactId,
}

#[derive(Clone, Copy, Debug, Default)]
struct ChildTally {
    token: TokenId,
    count: u32,
    occ_mask: u128,
    min_fact_ord: u16,
    primary_fact_id: FactId,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrontierCandidate {
    parent_idx: i16,
    depth: u8,
    depth_cap: u8,
    token: TokenId,
    support_count: u16,
    prob_q16: u32,
    occ_mask: u128,
    fact_ord: u16,
    fact_id: FactId,
}

/// Caller-owned pre-allocated scratch buffers enabling zero-heap-allocation execution in
/// [`InfiniteSuffixDrafter::propose_into_scratch`].
#[derive(Clone)]
pub struct SuffixDraftScratch {
    rev_query: [TokenId; MAX_INFINITE_SUFFIX_MATCH],
    occurrences: [OccurrenceRef; MAX_SCRATCH_OCCURRENCES],
    occ_len: usize,
    tallies: [ChildTally; MAX_SCRATCH_OCCURRENCES],
    frontier: [FrontierCandidate; MAX_FRONTIER_CANDIDATES],
    frontier_len: usize,
    root_counts: [u32; MAX_SCRATCH_OCCURRENCES],
}

impl fmt::Debug for SuffixDraftScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SuffixDraftScratch")
            .field("occ_len", &self.occ_len)
            .field("frontier_len", &self.frontier_len)
            .finish()
    }
}

impl Default for SuffixDraftScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixDraftScratch {
    /// Allocate a reusable scratch buffer once ahead of the generation loop.
    pub const fn new() -> Self {
        Self {
            rev_query: [0; MAX_INFINITE_SUFFIX_MATCH],
            occurrences: [OccurrenceRef {
                source: OccurrenceSource::Global,
                cont_pos: 0,
                cont_seq: 0,
                avail_len: 0,
                first_tok: 0,
                fact_ord: 0,
                fact_id: 0,
            }; MAX_SCRATCH_OCCURRENCES],
            occ_len: 0,
            tallies: [ChildTally {
                token: 0,
                count: 0,
                occ_mask: 0,
                min_fact_ord: 0,
                primary_fact_id: 0,
            }; MAX_SCRATCH_OCCURRENCES],
            frontier: [FrontierCandidate {
                parent_idx: -1,
                depth: 0,
                depth_cap: 0,
                token: 0,
                support_count: 0,
                prob_q16: 0,
                occ_mask: 0,
                fact_ord: 0,
                fact_id: 0,
            }; MAX_FRONTIER_CANDIDATES],
            frontier_len: 0,
            root_counts: [0; MAX_SCRATCH_OCCURRENCES],
        }
    }

    /// Reset active counters in $O(1)$ time with zero deallocation.
    #[inline]
    pub fn clear(&mut self) {
        self.occ_len = 0;
        self.frontier_len = 0;
    }

    #[inline]
    fn push_occurrence(&mut self, occ: OccurrenceRef) {
        if self.occ_len < MAX_SCRATCH_OCCURRENCES {
            self.occurrences[self.occ_len] = occ;
            self.occ_len += 1;
        }
    }

    #[inline]
    fn push_frontier(&mut self, cand: FrontierCandidate) {
        if self.frontier_len < MAX_FRONTIER_CANDIDATES {
            self.frontier[self.frontier_len] = cand;
            self.frontier_len += 1;
            return;
        }
        // Evict the lowest-priority frontier slot if the incoming candidate outranks it.
        let mut worst_idx = 0usize;
        for i in 1..MAX_FRONTIER_CANDIDATES {
            if frontier_outranks(&self.frontier[worst_idx], &self.frontier[i]) {
                worst_idx = i;
            }
        }
        if frontier_outranks(&cand, &self.frontier[worst_idx]) {
            self.frontier[worst_idx] = cand;
        }
    }

    #[inline]
    fn pop_best_frontier(&mut self) -> Option<FrontierCandidate> {
        if self.frontier_len == 0 {
            return None;
        }
        let mut best_idx = 0usize;
        for i in 1..self.frontier_len {
            if frontier_outranks(&self.frontier[i], &self.frontier[best_idx]) {
                best_idx = i;
            }
        }
        let chosen = self.frontier[best_idx];
        self.frontier_len -= 1;
        if best_idx < self.frontier_len {
            self.frontier[best_idx] = self.frontier[self.frontier_len];
        }
        Some(chosen)
    }
}

#[inline]
fn frontier_outranks(a: &FrontierCandidate, b: &FrontierCandidate) -> bool {
    if a.prob_q16 != b.prob_q16 {
        return a.prob_q16 > b.prob_q16;
    }
    if a.support_count != b.support_count {
        return a.support_count > b.support_count;
    }
    if a.depth != b.depth {
        return a.depth < b.depth;
    }
    if a.fact_ord != b.fact_ord {
        return a.fact_ord < b.fact_ord;
    }
    a.token < b.token
}

/// Wire deserialization error for `TAG_SUFFIX_AUTOMATON = 24`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SuffixWireError {
    /// Input buffer is shorter than the 48-byte `TAG_SUFFIX_AUTOMATON` header.
    TruncatedHeader { actual: usize },
    /// Header magic bytes do not match `BSAU\0\x01\0\0`.
    InvalidMagic,
    /// Section tag field is not [`TAG_SUFFIX_AUTOMATON`] (`24`).
    InvalidTag(u32),
    /// Unsupported wire format version.
    UnsupportedVersion(u32),
    /// Unknown or unsupported header flags or non-zero reserved field.
    InvalidHeaderFields(&'static str),
    /// Header IEEE CRC-32 checksum mismatch.
    HeaderCrcMismatch { expected: u32, actual: u32 },
    /// Payload IEEE CRC-32 checksum mismatch.
    PayloadCrcMismatch { expected: u32, actual: u32 },
    /// Wire byte length does not match exact header-declared table sizes.
    LengthMismatch { expected: usize, actual: usize },
    /// Declared token or span count exceeds fail-closed safety bounds.
    ResourceLimitExceeded(&'static str),
    /// Span descriptor, `u24` bound, `RSA` position, or `RLCP` invariant failed validation.
    CorruptStructure(&'static str),
}

impl fmt::Display for SuffixWireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { actual } => {
                write!(f, "truncated TAG_SUFFIX_AUTOMATON header ({actual} < 48 bytes)")
            }
            Self::InvalidMagic => write!(f, "invalid TAG_SUFFIX_AUTOMATON wire magic"),
            Self::InvalidTag(tag) => {
                write!(f, "invalid section tag {tag} (expected {TAG_SUFFIX_AUTOMATON})")
            }
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported TAG_SUFFIX_AUTOMATON wire version {v}")
            }
            Self::InvalidHeaderFields(msg) => write!(f, "invalid header field: {msg}"),
            Self::HeaderCrcMismatch { expected, actual } => write!(
                f,
                "TAG_SUFFIX_AUTOMATON header CRC32 mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
            ),
            Self::PayloadCrcMismatch { expected, actual } => write!(
                f,
                "TAG_SUFFIX_AUTOMATON payload CRC32 mismatch (expected 0x{expected:08x}, got 0x{actual:08x})"
            ),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "TAG_SUFFIX_AUTOMATON byte length mismatch (expected {expected}, got {actual})"
            ),
            Self::ResourceLimitExceeded(msg) => write!(f, "resource limit exceeded: {msg}"),
            Self::CorruptStructure(msg) => {
                write!(f, "corrupt TAG_SUFFIX_AUTOMATON structure: {msg}")
            }
        }
    }
}

impl std::error::Error for SuffixWireError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GlobalSpanRecord {
    start_pos: u32,
    token_len: u32,
    meta: SpanValidityMeta,
}

impl GlobalSpanRecord {
    #[inline]
    const fn end_pos(&self) -> u32 {
        self.start_pos + self.token_len
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RsaBlockSummary {
    min_valid_from: i64,
    max_invalid_at: i64,
    trust_mask_or: u8,
    min_rlcp_interior: u8,
}

impl RsaBlockSummary {
    #[inline]
    const fn may_contain_active(&self, filter: &ActiveEpochFilter) -> bool {
        if self.min_valid_from > filter.current_epoch || self.max_invalid_at <= filter.current_epoch
        {
            return false;
        }
        (self.trust_mask_or & filter.effective_trust_mask()) != 0
    }
}

/// Offline linear-space Global Corpus Suffix Index over packed `u24` (`3 B/token`) token spans,
/// serializable to `TAG_SUFFIX_AUTOMATON = 24`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalSuffixIndex {
    /// Packed `u24` little-endian token arena (`3 * num_tokens` bytes).
    arena_u24: Vec<u8>,
    num_tokens: u32,
    spans: Vec<GlobalSpanRecord>,
    /// Reversed-context Suffix Array of continuation-bearing token positions (`pos + 1 < span_end`).
    rsa: Vec<u32>,
    /// Clamped adjacent LCP values (`0..=MAX_INFINITE_SUFFIX_MATCH`, `rlcp[0] == 0`).
    rlcp: Vec<u8>,
    /// Precomputed 1-to-1 span index for each `RSA[rank]` entry (eliminates random lookup misses).
    rsa_span_idx: Vec<u32>,
    /// 64-entry block-skip summaries over `RSA` for $O(1)$ skipping of expired/quarantined blocks.
    blocks: Vec<RsaBlockSummary>,
    max_suffix_match: u8,
}

impl Default for GlobalSuffixIndex {
    fn default() -> Self {
        Self::empty()
    }
}

impl GlobalSuffixIndex {
    /// Create an empty global corpus suffix index.
    pub fn empty() -> Self {
        Self {
            arena_u24: Vec::new(),
            num_tokens: 0,
            spans: Vec::new(),
            rsa: Vec::new(),
            rlcp: Vec::new(),
            rsa_span_idx: Vec::new(),
            blocks: Vec::new(),
            max_suffix_match: MAX_INFINITE_SUFFIX_MATCH as u8,
        }
    }

    /// Total number of `u24` tokens stored across all indexed corpus spans.
    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.num_tokens as usize
    }

    /// Number of distinct bi-temporal / Biba metadata spans in the global corpus.
    #[inline]
    pub fn num_spans(&self) -> usize {
        self.spans.len()
    }

    /// Number of continuation-bearing positions indexed in the Suffix Array.
    #[inline]
    pub fn num_indexed_positions(&self) -> usize {
        self.rsa.len()
    }

    /// Raw packed `u24` (`3 B/token`) token arena bytes.
    #[inline]
    pub fn packed_arena_bytes(&self) -> &[u8] {
        &self.arena_u24[..(self.num_tokens as usize) * 3]
    }

    /// Read the `u24` token at `pos` (`0..num_tokens`).
    #[inline]
    pub fn token_at(&self, pos: usize) -> Option<TokenId> {
        if pos >= self.num_tokens as usize {
            return None;
        }
        Some(self.get_u24_unchecked_bounds(pos))
    }

    #[inline]
    fn get_u24_unchecked_bounds(&self, pos: usize) -> TokenId {
        let off = pos * 3;
        (self.arena_u24[off] as u32)
            | ((self.arena_u24[off + 1] as u32) << 8)
            | ((self.arena_u24[off + 2] as u32) << 16)
    }

    /// Build a linear-space [`GlobalSuffixIndex`] in $O(N \log N)$ over `u24` (`0..=0xFF_FFFF`) token spans.
    ///
    /// Any out-of-range token ID (`> 0xFF_FFFF`) acts as a non-indexable span boundary rather than
    /// truncating to 24 bits, preventing false token aliasing in proposed drafts.
    pub fn build_from_spans(input_spans: &[CorpusSpan<'_>]) -> Self {
        let mut total_tokens_u64 = 0u64;
        let mut subspan_count = 0usize;
        for sp in input_spans {
            for seg in sp.tokens.split(|&t| t > U24_TOKEN_MASK) {
                if !seg.is_empty() {
                    total_tokens_u64 = total_tokens_u64.saturating_add(seg.len() as u64);
                    subspan_count = subspan_count.saturating_add(1);
                }
            }
        }
        if total_tokens_u64 == 0 || total_tokens_u64 > (MAX_WIRE_TOKENS as u64) {
            return Self::empty();
        }
        let total_tokens = total_tokens_u64 as usize;

        let mut arena_u24 = Vec::with_capacity(total_tokens * 3);
        let mut unpacked = Vec::with_capacity(total_tokens);
        let mut spans = Vec::with_capacity(subspan_count);
        let mut continuation_count = 0usize;

        for sp in input_spans {
            for seg in sp.tokens.split(|&t| t > U24_TOKEN_MASK) {
                if seg.is_empty() {
                    continue;
                }
                let start_pos = unpacked.len() as u32;
                let len = seg.len() as u32;
                for &u24_tok in seg {
                    arena_u24.push((u24_tok & 0xFF) as u8);
                    arena_u24.push(((u24_tok >> 8) & 0xFF) as u8);
                    arena_u24.push(((u24_tok >> 16) & 0xFF) as u8);
                    unpacked.push(u24_tok);
                }
                if seg.len() >= 2 {
                    continuation_count += seg.len() - 1;
                }
                spans.push(GlobalSpanRecord {
                    start_pos,
                    token_len: len,
                    meta: sp.meta,
                });
            }
        }

        // Build packed 64-bit sort keys `(t0:24 | has_t1:1 | t1:24 | has_t2:1 | t2_hi:14)` for
        // continuation-bearing positions (`pos + 1 < span_end`).
        #[derive(Clone, Copy)]
        struct SortEntry {
            key64: u64,
            pos: u32,
            span_idx: u32,
            span_start: u32,
        }

        let mut entries = Vec::with_capacity(continuation_count);
        for (span_idx, sp) in spans.iter().enumerate() {
            if sp.token_len < 2 {
                continue;
            }
            let s_start = sp.start_pos as usize;
            let s_last_cont = (sp.end_pos() - 1) as usize;
            let span_idx_u32 = span_idx as u32;
            for pos in s_start..s_last_cont {
                let t0 = unpacked[pos] as u64;
                let (has_t1, t1) = if pos > s_start {
                    (1u64, unpacked[pos - 1] as u64)
                } else {
                    (0u64, 0u64)
                };
                let (has_t2, t2_hi) = if pos >= s_start + 2 {
                    (1u64, (unpacked[pos - 2] as u64) >> 10)
                } else {
                    (0u64, 0u64)
                };
                let key64 = (t0 << 40) | (has_t1 << 39) | (t1 << 15) | (has_t2 << 14) | t2_hi;
                entries.push(SortEntry {
                    key64,
                    pos: pos as u32,
                    span_idx: span_idx_u32,
                    span_start: sp.start_pos,
                });
            }
        }

        entries.sort_unstable_by(|a, b| {
            match a.key64.cmp(&b.key64) {
                std::cmp::Ordering::Equal => {}
                ord => return ord,
            }
            let pa = a.pos as usize;
            let pb = b.pos as usize;
            let max_a = (pa - a.span_start as usize + 1).min(MAX_INFINITE_SUFFIX_MATCH);
            let max_b = (pb - b.span_start as usize + 1).min(MAX_INFINITE_SUFFIX_MATCH);
            let common = max_a.min(max_b);
            for k in 2..common {
                match unpacked[pa - k].cmp(&unpacked[pb - k]) {
                    std::cmp::Ordering::Equal => {}
                    ord => return ord,
                }
            }
            match max_a.cmp(&max_b) {
                std::cmp::Ordering::Equal => a.pos.cmp(&b.pos),
                ord => ord,
            }
        });

        let m = entries.len();
        let mut rsa = Vec::with_capacity(m);
        let mut rsa_span_idx = Vec::with_capacity(m);
        let mut rlcp = vec![0u8; m];

        for (rank, e) in entries.iter().enumerate() {
            rsa.push(e.pos);
            rsa_span_idx.push(e.span_idx);
            if rank > 0 {
                let prev = entries[rank - 1];
                let pa = prev.pos as usize;
                let pb = e.pos as usize;
                let max_a = (pa - prev.span_start as usize + 1).min(MAX_INFINITE_SUFFIX_MATCH);
                let max_b = (pb - e.span_start as usize + 1).min(MAX_INFINITE_SUFFIX_MATCH);
                let limit = max_a.min(max_b);
                let mut k = 0usize;
                while k < limit && unpacked[pa - k] == unpacked[pb - k] {
                    k += 1;
                }
                rlcp[rank] = k as u8;
            }
        }

        let mut idx = Self {
            arena_u24,
            num_tokens: total_tokens as u32,
            spans,
            rsa,
            rlcp,
            rsa_span_idx,
            blocks: Vec::new(),
            max_suffix_match: MAX_INFINITE_SUFFIX_MATCH as u8,
        };
        idx.rebuild_block_summaries();
        idx
    }

    /// Build a [`GlobalSuffixIndex`] from all facts in an in-memory [`Store`], converting inclusive
    /// explicit `Fact::valid_to` days (`[valid_from, valid_to]`) to half-open `[valid_from, valid_to + 1)`
    /// epochs while keeping `Store::apply_supersession` handover days (`old.valid_to = new.valid_from`)
    /// exclusive so superseded facts never revive on the handover day.
    pub fn build_from_store(store: &Store, default_tier: TrustTier) -> Self {
        let mut owned_spans: Vec<(Vec<TokenId>, SpanValidityMeta)> = Vec::with_capacity(store.len());
        for fact in store.all_facts() {
            if fact.block.tokens.is_empty() {
                continue;
            }
            let superseder_vf = fact
                .superseded_by
                .and_then(|sup_id| store.get(sup_id))
                .map(|sup_fact| sup_fact.valid_from.unwrap_or(i64::MIN));
            let (valid_from, invalid_at) = resolve_fact_validity_bounds(
                fact.valid_from,
                fact.valid_to,
                fact.superseded_by.is_some(),
                superseder_vf,
            );
            let meta = SpanValidityMeta::new(fact.id, valid_from, invalid_at, default_tier);
            owned_spans.push((fact.block.tokens.clone(), meta));
        }
        owned_spans.sort_unstable_by_key(|(_, m)| m.fact_id);
        let borrowed: Vec<CorpusSpan<'_>> = owned_spans
            .iter()
            .map(|(toks, meta)| CorpusSpan::new(toks.as_slice(), *meta))
            .collect();
        Self::build_from_spans(&borrowed)
    }

    /// Build a [`GlobalSuffixIndex`] directly from a `.bpack` `u24` `TokenArena` and `FactMeta` table,
    /// converting inclusive explicit `valid_to` bounds to half-open `[valid_from, valid_to + 1)` and
    /// automatically recovering exact supersession handover cutoffs for `FLAG_SUPERSEDED` facts
    /// (matching [`Self::build_from_store`] even when an explicit future `valid_to` survived
    /// `Store::apply_supersession`).
    pub fn build_from_bpack(
        bpack: &Bpack,
        tombstones: Option<&Tombstone>,
        default_tier: TrustTier,
    ) -> Self {
        Self::build_from_bpack_with_cutoffs(bpack, tombstones, default_tier, &[])
    }

    /// Build a [`GlobalSuffixIndex`] from a `.bpack` with optional explicit `(FactId, invalid_at)`
    /// exclusive cutoff overrides layered on top of automatic `FLAG_SUPERSEDED` cutoff inference.
    pub fn build_from_bpack_with_cutoffs(
        bpack: &Bpack,
        tombstones: Option<&Tombstone>,
        default_tier: TrustTier,
        explicit_cutoffs: &[(FactId, i64)],
    ) -> Self {
        let explicit_map: HashMap<FactId, i64> = if explicit_cutoffs.is_empty() {
            HashMap::new()
        } else {
            let mut m = HashMap::with_capacity(explicit_cutoffs.len());
            for &(fid, cutoff) in explicit_cutoffs {
                m.insert(fid, cutoff);
            }
            m
        };

        let n = bpack.num_facts();
        let mut raw_entries: Vec<RawBpackFact> = Vec::with_capacity(n as usize);
        let mut any_unresolved_superseded = false;
        for dense_id in 0..n {
            if let Some(tomb) = tombstones {
                if tomb.is_dead(dense_id) {
                    continue;
                }
            }
            let meta_rec = match bpack.fact_meta(dense_id) {
                Some(m) => m,
                None => continue,
            };
            let mut toks = Vec::new();
            bpack.fact_tokens_into(dense_id, &mut toks);
            if toks.is_empty() {
                continue;
            }
            if meta_rec.is_superseded() && !explicit_map.contains_key(&meta_rec.fact_id_hash) {
                any_unresolved_superseded = true;
            }
            let recorded_at = if meta_rec.recorded_at == i32::MIN {
                0
            } else {
                meta_rec.recorded_at as Day
            };
            raw_entries.push(RawBpackFact {
                dense_id,
                meta: meta_rec,
                recorded_at,
                tokens: toks,
            });
        }

        let inferred_cutoffs = if any_unresolved_superseded {
            infer_bpack_superseder_cutoffs(bpack, tombstones, &raw_entries, &explicit_map)
        } else {
            Vec::new()
        };

        let mut owned_spans: Vec<(Vec<TokenId>, SpanValidityMeta)> =
            Vec::with_capacity(raw_entries.len());
        for (idx, entry) in raw_entries.into_iter().enumerate() {
            let meta_rec = entry.meta;
            let valid_from = meta_rec.valid_from_day().unwrap_or(i64::MIN);
            let explicit_override = explicit_map.get(&meta_rec.fact_id_hash).copied();

            let invalid_at = if let Some(cutoff) = explicit_override {
                cutoff
            } else {
                let bpack_valid_to = match meta_rec.valid_to_day() {
                    Some(vt) if !meta_rec.is_superseded() && vt >= (i32::MAX as i64) => {
                        Some(i64::MAX)
                    }
                    other => other,
                };
                let sup_vf = inferred_cutoffs.get(idx).copied().flatten();
                let (_, resolved_end) = resolve_fact_validity_bounds(
                    meta_rec.valid_from_day(),
                    bpack_valid_to,
                    meta_rec.is_superseded(),
                    sup_vf,
                );
                resolved_end
            };

            let span_meta = SpanValidityMeta::new(
                meta_rec.fact_id_hash,
                valid_from,
                invalid_at,
                default_tier,
            );
            owned_spans.push((entry.tokens, span_meta));
        }

        let borrowed: Vec<CorpusSpan<'_>> = owned_spans
            .iter()
            .map(|(toks, meta)| CorpusSpan::new(toks.as_slice(), *meta))
            .collect();
        Self::build_from_spans(&borrowed)
    }

    /// Dynamically update `invalid_at` for all global spans matching `fact_id` without rebuilding `RSA`,
    /// returning the number of spans updated.
    pub fn invalidate_fact(&mut self, fact_id: FactId, invalid_at: i64) -> usize {
        let mut updated = 0usize;
        for sp in &mut self.spans {
            if sp.meta.fact_id == fact_id && invalid_at < sp.meta.invalid_at {
                sp.meta.invalid_at = invalid_at;
                updated += 1;
            }
        }
        if updated > 0 {
            self.rebuild_block_summaries();
        }
        updated
    }

    fn rebuild_block_summaries(&mut self) {
        let m = self.rsa.len();
        if m == 0 {
            self.blocks.clear();
            return;
        }
        let num_blocks = m.div_ceil(RSA_BLOCK_STRIDE);
        self.blocks.clear();
        self.blocks.reserve(num_blocks);

        for b in 0..num_blocks {
            let start = b * RSA_BLOCK_STRIDE;
            let end = ((b + 1) * RSA_BLOCK_STRIDE).min(m);
            let mut min_vf = i64::MAX;
            let mut max_ia = i64::MIN;
            let mut mask_or = 0u8;
            let mut min_lcp = u8::MAX;

            for rank in start..end {
                let sp = &self.spans[self.rsa_span_idx[rank] as usize];
                if sp.meta.valid_from < min_vf {
                    min_vf = sp.meta.valid_from;
                }
                if sp.meta.invalid_at > max_ia {
                    max_ia = sp.meta.invalid_at;
                }
                mask_or |= sp.meta.trust_tier.bit_mask();
                if rank > start && self.rlcp[rank] < min_lcp {
                    min_lcp = self.rlcp[rank];
                }
            }
            self.blocks.push(RsaBlockSummary {
                min_valid_from: min_vf,
                max_invalid_at: max_ia,
                trust_mask_or: mask_or,
                min_rlcp_interior: min_lcp,
            });
        }
    }

    /// Serialize this index into a `TAG_SUFFIX_AUTOMATON = 24` binary payload with header & payload IEEE CRC-32.
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let s = self.spans.len();
        let n = self.num_tokens as usize;
        let m = self.rsa.len();
        let payload_len = s * SUFFIX_WIRE_SPAN_RECORD_BYTES + n * 3 + m * 4 + m;
        let mut out = Vec::with_capacity(SUFFIX_WIRE_HEADER_BYTES + payload_len);

        // 1. Header placeholder (`0..48`)
        out.extend_from_slice(&SUFFIX_WIRE_MAGIC);
        out.extend_from_slice(&TAG_SUFFIX_AUTOMATON.to_le_bytes());
        out.extend_from_slice(&SUFFIX_WIRE_VERSION.to_le_bytes());
        out.extend_from_slice(&SUFFIX_WIRE_FLAG_U24_PACKED.to_le_bytes());
        out.extend_from_slice(&(s as u32).to_le_bytes());
        out.extend_from_slice(&self.num_tokens.to_le_bytes());
        out.extend_from_slice(&(m as u32).to_le_bytes());
        out.extend_from_slice(&(self.max_suffix_match as u32).to_le_bytes());
        let header_crc = crc32(&out[..36]);
        out.extend_from_slice(&header_crc.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // payload_crc32 slot at 40..44
        out.extend_from_slice(&0u32.to_le_bytes()); // reserved = 0 at 44..48

        // 2. Span table (`s * 36` bytes)
        for sp in &self.spans {
            out.extend_from_slice(&sp.start_pos.to_le_bytes());
            out.extend_from_slice(&sp.token_len.to_le_bytes());
            out.extend_from_slice(&sp.meta.fact_id.to_le_bytes());
            out.extend_from_slice(&sp.meta.valid_from.to_le_bytes());
            out.extend_from_slice(&sp.meta.invalid_at.to_le_bytes());
            out.push(sp.meta.trust_tier.as_u8());
            out.extend_from_slice(&[0u8; 3]);
        }

        // 3. Packed u24 TokenArena (`n * 3` bytes)
        out.extend_from_slice(&self.arena_u24[..n * 3]);

        // 4. Reversed-Context Suffix Array (`m * 4` bytes)
        for &pos in &self.rsa {
            out.extend_from_slice(&pos.to_le_bytes());
        }

        // 5. Clamped LCP Array (`m` bytes)
        out.extend_from_slice(&self.rlcp[..m]);

        let payload_crc = crc32(&out[SUFFIX_WIRE_HEADER_BYTES..]);
        out[40..44].copy_from_slice(&payload_crc.to_le_bytes());
        out
    }

    /// Deserialize and validate a `TAG_SUFFIX_AUTOMATON = 24` binary section fail-closed.
    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, SuffixWireError> {
        if bytes.len() < SUFFIX_WIRE_HEADER_BYTES {
            return Err(SuffixWireError::TruncatedHeader {
                actual: bytes.len(),
            });
        }
        if bytes[..8] != SUFFIX_WIRE_MAGIC {
            return Err(SuffixWireError::InvalidMagic);
        }
        let tag = read_u32_le(bytes, 8);
        if tag != TAG_SUFFIX_AUTOMATON {
            return Err(SuffixWireError::InvalidTag(tag));
        }
        let version = read_u32_le(bytes, 12);
        if version != SUFFIX_WIRE_VERSION {
            return Err(SuffixWireError::UnsupportedVersion(version));
        }

        // Verify header CRC32 BEFORE reading untrusted length counts to prevent OOM allocations.
        let expected_hdr_crc = read_u32_le(bytes, 36);
        let actual_hdr_crc = crc32(&bytes[..36]);
        if expected_hdr_crc != actual_hdr_crc {
            return Err(SuffixWireError::HeaderCrcMismatch {
                expected: expected_hdr_crc,
                actual: actual_hdr_crc,
            });
        }

        let flags = read_u32_le(bytes, 16);
        if flags != SUFFIX_WIRE_FLAG_U24_PACKED {
            return Err(SuffixWireError::InvalidHeaderFields(
                "unsupported flags bitmask",
            ));
        }
        let reserved = read_u32_le(bytes, 44);
        if reserved != 0 {
            return Err(SuffixWireError::InvalidHeaderFields(
                "non-zero reserved header field",
            ));
        }

        let num_spans_u64 = read_u32_le(bytes, 20) as u64;
        let num_tokens_u64 = read_u32_le(bytes, 24) as u64;
        let num_sa_u64 = read_u32_le(bytes, 28) as u64;
        let max_suffix_match_u32 = read_u32_le(bytes, 32);
        if max_suffix_match_u32 == 0 || (max_suffix_match_u32 as usize) > MAX_INFINITE_SUFFIX_MATCH
        {
            return Err(SuffixWireError::InvalidHeaderFields(
                "max_suffix_match out of 1..=64 bounds",
            ));
        }
        let max_suffix_match = max_suffix_match_u32 as usize;
        if num_tokens_u64 > (MAX_WIRE_TOKENS as u64) {
            return Err(SuffixWireError::ResourceLimitExceeded(
                "num_tokens exceeds MAX_WIRE_TOKENS",
            ));
        }
        if num_spans_u64 > num_tokens_u64 || num_sa_u64 > num_tokens_u64 {
            return Err(SuffixWireError::CorruptStructure(
                "num_spans or num_sa_entries exceeds num_tokens",
            ));
        }
        if num_tokens_u64 > 0 && num_spans_u64 == 0 {
            return Err(SuffixWireError::CorruptStructure(
                "non-empty token arena with zero spans",
            ));
        }

        // Compute total wire byte length in 64-bit arithmetic and validate against target
        // `isize::MAX` so crafted headers cannot overflow 32-bit `wasm32` `usize` arithmetic.
        let spans_bytes_u64 = num_spans_u64
            .checked_mul(SUFFIX_WIRE_SPAN_RECORD_BYTES as u64)
            .ok_or(SuffixWireError::ResourceLimitExceeded("span table overflow"))?;
        let arena_bytes_u64 = num_tokens_u64
            .checked_mul(3)
            .ok_or(SuffixWireError::ResourceLimitExceeded("arena bytes overflow"))?;
        let sa_bytes_u64 = num_sa_u64
            .checked_mul(4)
            .ok_or(SuffixWireError::ResourceLimitExceeded("SA bytes overflow"))?;
        let expected_total_u64 = (SUFFIX_WIRE_HEADER_BYTES as u64)
            .checked_add(spans_bytes_u64)
            .and_then(|v| v.checked_add(arena_bytes_u64))
            .and_then(|v| v.checked_add(sa_bytes_u64))
            .and_then(|v| v.checked_add(num_sa_u64))
            .ok_or(SuffixWireError::ResourceLimitExceeded("total length overflow"))?;
        let expected_total = usize::try_from(expected_total_u64).map_err(|_| {
            SuffixWireError::ResourceLimitExceeded("total length exceeds target address space")
        })?;
        if expected_total > (isize::MAX as usize) {
            return Err(SuffixWireError::ResourceLimitExceeded(
                "total length exceeds target allocation bound",
            ));
        }

        if bytes.len() != expected_total {
            return Err(SuffixWireError::LengthMismatch {
                expected: expected_total,
                actual: bytes.len(),
            });
        }

        let num_spans = num_spans_u64 as usize;
        let num_tokens = num_tokens_u64 as usize;
        let num_sa = num_sa_u64 as usize;
        let arena_bytes = arena_bytes_u64 as usize;

        let expected_payload_crc = read_u32_le(bytes, 40);
        let actual_payload_crc = crc32(&bytes[SUFFIX_WIRE_HEADER_BYTES..]);
        if expected_payload_crc != actual_payload_crc {
            return Err(SuffixWireError::PayloadCrcMismatch {
                expected: expected_payload_crc,
                actual: actual_payload_crc,
            });
        }

        // Decode and verify monotonic partitioning of Span Table.
        let mut cursor_pos = 0u32;
        let mut spans = Vec::with_capacity(num_spans);
        let mut expected_cont_positions = 0usize;
        let mut off = SUFFIX_WIRE_HEADER_BYTES;

        for _ in 0..num_spans {
            let start_pos = read_u32_le(bytes, off);
            let token_len = read_u32_le(bytes, off + 4);
            let fact_id = read_u64_le(bytes, off + 8);
            let valid_from = read_i64_le(bytes, off + 16);
            let invalid_at = read_i64_le(bytes, off + 24);
            let tier_raw = bytes[off + 32];
            if bytes[off + 33] != 0 || bytes[off + 34] != 0 || bytes[off + 35] != 0 {
                return Err(SuffixWireError::CorruptStructure(
                    "non-zero padding bytes in span record",
                ));
            }
            let trust_tier = TrustTier::from_u8(tier_raw).ok_or(
                SuffixWireError::CorruptStructure("invalid TrustTier discriminant in span record"),
            )?;
            if start_pos != cursor_pos || token_len == 0 {
                return Err(SuffixWireError::CorruptStructure(
                    "non-contiguous or empty span range",
                ));
            }
            cursor_pos = cursor_pos
                .checked_add(token_len)
                .ok_or(SuffixWireError::CorruptStructure("span end overflow"))?;
            if cursor_pos as usize > num_tokens {
                return Err(SuffixWireError::CorruptStructure(
                    "span range exceeds num_tokens",
                ));
            }
            expected_cont_positions += (token_len as usize) - 1;
            spans.push(GlobalSpanRecord {
                start_pos,
                token_len,
                meta: SpanValidityMeta::new(fact_id, valid_from, invalid_at, trust_tier),
            });
            off += SUFFIX_WIRE_SPAN_RECORD_BYTES;
        }

        if cursor_pos as usize != num_tokens {
            return Err(SuffixWireError::CorruptStructure(
                "spans do not cover entire u24 token arena",
            ));
        }
        if num_sa != expected_cont_positions {
            return Err(SuffixWireError::CorruptStructure(
                "num_sa_entries does not match continuation-bearing span positions",
            ));
        }

        let arena_u24 = bytes[off..off + arena_bytes].to_vec();
        off += arena_bytes;

        // Build `pos -> span_idx` lookup once during load to validate every RSA position in O(1).
        let mut pos_to_span = vec![0u32; num_tokens];
        for (s_idx, sp) in spans.iter().enumerate() {
            let s_u32 = s_idx as u32;
            for slot in &mut pos_to_span[sp.start_pos as usize..sp.end_pos() as usize] {
                *slot = s_u32;
            }
        }
        let mut seen_bits = vec![0u64; num_tokens.div_ceil(64)];

        let mut rsa = Vec::with_capacity(num_sa);
        let mut rsa_span_idx = Vec::with_capacity(num_sa);
        for _ in 0..num_sa {
            let pos = read_u32_le(bytes, off);
            off += 4;
            let p_usize = pos as usize;
            if p_usize >= num_tokens {
                return Err(SuffixWireError::CorruptStructure(
                    "RSA position out of num_tokens bounds",
                ));
            }
            let word_idx = p_usize >> 6;
            let bit_mask = 1u64 << (p_usize & 63);
            if (seen_bits[word_idx] & bit_mask) != 0 {
                return Err(SuffixWireError::CorruptStructure(
                    "duplicate position in RSA table",
                ));
            }
            seen_bits[word_idx] |= bit_mask;

            let s_idx = pos_to_span[p_usize];
            let sp = &spans[s_idx as usize];
            if pos + 1 >= sp.end_pos() {
                return Err(SuffixWireError::CorruptStructure(
                    "RSA contains span-terminal position without continuation",
                ));
            }
            rsa.push(pos);
            rsa_span_idx.push(s_idx);
        }

        let rlcp = bytes[off..off + num_sa].to_vec();
        if !rlcp.is_empty() && rlcp[0] != 0 {
            return Err(SuffixWireError::CorruptStructure("RLCP[0] must be 0"));
        }
        for (rank, &lcp_val) in rlcp.iter().enumerate() {
            if (lcp_val as usize) > max_suffix_match {
                return Err(SuffixWireError::CorruptStructure(
                    "RLCP entry exceeds max_suffix_match",
                ));
            }
            if rank > 0 {
                let pos_prev = rsa[rank - 1];
                let sp_prev = &spans[rsa_span_idx[rank - 1] as usize];
                let pos_cur = rsa[rank];
                let sp_cur = &spans[rsa_span_idx[rank] as usize];
                let avail_prev = (pos_prev - sp_prev.start_pos + 1) as usize;
                let avail_cur = (pos_cur - sp_cur.start_pos + 1) as usize;
                let max_prev = avail_prev.min(max_suffix_match);
                let max_cur = avail_cur.min(max_suffix_match);
                let common = max_prev.min(max_cur);
                if (lcp_val as usize) > common {
                    return Err(SuffixWireError::CorruptStructure(
                        "RLCP entry exceeds span left-context bound",
                    ));
                }
                let read_u24 = |p: usize| -> u32 {
                    let o = p * 3;
                    (arena_u24[o] as u32)
                        | ((arena_u24[o + 1] as u32) << 8)
                        | ((arena_u24[o + 2] as u32) << 16)
                };
                let mut exact_k = 0usize;
                while exact_k < common
                    && read_u24((pos_prev as usize) - exact_k)
                        == read_u24((pos_cur as usize) - exact_k)
                {
                    exact_k += 1;
                }
                if exact_k != (lcp_val as usize) {
                    return Err(SuffixWireError::CorruptStructure(
                        "RLCP value does not match actual adjacent suffix LCP",
                    ));
                }
                let ord_ok = if exact_k < common {
                    read_u24((pos_prev as usize) - exact_k)
                        < read_u24((pos_cur as usize) - exact_k)
                } else {
                    match max_prev.cmp(&max_cur) {
                        std::cmp::Ordering::Less => true,
                        std::cmp::Ordering::Equal => pos_prev < pos_cur,
                        std::cmp::Ordering::Greater => false,
                    }
                };
                if !ord_ok {
                    return Err(SuffixWireError::CorruptStructure(
                        "RSA positions are not in strict canonical suffix order",
                    ));
                }
            }
        }

        let mut idx = Self {
            arena_u24,
            num_tokens: num_tokens as u32,
            spans,
            rsa,
            rlcp,
            rsa_span_idx,
            blocks: Vec::new(),
            max_suffix_match: max_suffix_match as u8,
        };
        idx.rebuild_block_summaries();
        Ok(idx)
    }

    /// Compare `rev_ctx(rsa[rank])` against `rev_query[..qlen]`, starting from already-verified
    /// prefix offset `start_k`, returning `(ordering, exact_lcp)`.
    #[inline]
    fn cmp_rank_with_query(
        &self,
        rank: usize,
        rev_query: &[TokenId],
        start_k: usize,
    ) -> (std::cmp::Ordering, usize) {
        let pos = self.rsa[rank] as usize;
        let sp = &self.spans[self.rsa_span_idx[rank] as usize];
        let avail = (pos - (sp.start_pos as usize) + 1).min(rev_query.len());
        let mut k = start_k.min(avail);
        while k < avail {
            let tok = self.get_u24_unchecked_bounds(pos - k);
            let q = rev_query[k];
            if tok < q {
                return (std::cmp::Ordering::Less, k);
            }
            if tok > q {
                return (std::cmp::Ordering::Greater, k);
            }
            k += 1;
        }
        if k == rev_query.len() {
            // Corpus suffix matches all `qlen` tokens of `rev_query` (and may continue further),
            // so `rev_query <= rev_ctx(rsa[rank])`.
            (std::cmp::Ordering::Greater, k)
        } else {
            // Corpus span reached `start_pos` before `qlen`: `rev_ctx` is shorter than `rev_query`.
            (std::cmp::Ordering::Less, k)
        }
    }

    /// Binary-search longest active matching suffix in `RSA` (`O(log N)` with LCP-skipping + 64-entry
    /// block skipping over expired/quarantined spans) and collect active occurrences at `best_len`.
    fn query_longest_active(
        &self,
        rev_query: &[TokenId],
        min_needed: usize,
        filter: &ActiveEpochFilter,
        current_best_len: &mut usize,
        scratch: &mut SuffixDraftScratch,
    ) {
        let m = self.rsa.len();
        if m == 0 || rev_query.len() < min_needed {
            return;
        }

        // LCP-accelerated `lower_bound` over `RSA[0..m]`.
        let mut lo = 0usize;
        let mut hi = m;
        let mut lcp_lo = 0usize;
        let mut lcp_hi = 0usize;

        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let skip = lcp_lo.min(lcp_hi);
            let (ord, k) = self.cmp_rank_with_query(mid, rev_query, skip);
            if ord == std::cmp::Ordering::Less {
                lo = mid + 1;
                lcp_lo = k;
            } else {
                hi = mid;
                lcp_hi = k;
            }
        }

        let mut left: Option<usize> = lo.checked_sub(1);
        let mut l_lcp: usize = if left.is_some() { lcp_lo } else { 0 };
        let mut right: usize = lo;
        let mut r_lcp: usize = if right < m { lcp_hi } else { 0 };

        loop {
            let floor_len = min_needed.max(*current_best_len);
            let r_valid = right < m && r_lcp >= floor_len;
            let l_valid = left.is_some() && l_lcp >= floor_len;
            if !r_valid && !l_valid {
                break;
            }

            let choose_right = if r_valid && l_valid {
                r_lcp >= l_lcp
            } else {
                r_valid
            };

            if choose_right {
                // Fast O(1) 64-entry block skip if at block boundary and entire block is inactive.
                if (right & (RSA_BLOCK_STRIDE - 1)) == 0 {
                    let b = right / RSA_BLOCK_STRIDE;
                    if !self.blocks[b].may_contain_active(filter) {
                        let next_r = ((b + 1) * RSA_BLOCK_STRIDE).min(m);
                        if next_r < m {
                            r_lcp = r_lcp
                                .min(self.blocks[b].min_rlcp_interior as usize)
                                .min(self.rlcp[next_r] as usize);
                            right = next_r;
                        } else {
                            right = m;
                            r_lcp = 0;
                        }
                        continue;
                    }
                }

                let cur_rank = right;
                let cur_match = r_lcp;
                right += 1;
                if right < m {
                    r_lcp = r_lcp.min(self.rlcp[right] as usize);
                } else {
                    r_lcp = 0;
                }

                if !self.try_record_global_hit(cur_rank, cur_match, filter, current_best_len, scratch)
                {
                    break;
                }
            } else if let Some(cur_rank) = left {
                let b = cur_rank / RSA_BLOCK_STRIDE;
                let block_start = b * RSA_BLOCK_STRIDE;
                let block_end = ((b + 1) * RSA_BLOCK_STRIDE).min(m);
                if cur_rank + 1 == block_end && !self.blocks[b].may_contain_active(filter) {
                    if block_start > 0 {
                        l_lcp = l_lcp
                            .min(self.blocks[b].min_rlcp_interior as usize)
                            .min(self.rlcp[block_start] as usize);
                        left = Some(block_start - 1);
                    } else {
                        left = None;
                        l_lcp = 0;
                    }
                    continue;
                }

                let cur_match = l_lcp;
                if cur_rank > 0 {
                    l_lcp = l_lcp.min(self.rlcp[cur_rank] as usize);
                    left = Some(cur_rank - 1);
                } else {
                    left = None;
                    l_lcp = 0;
                }

                if !self.try_record_global_hit(cur_rank, cur_match, filter, current_best_len, scratch)
                {
                    break;
                }
            }
        }
    }

    /// Attempt to record `rsa[rank]` at `match_len`. Returns `false` once the match window drops
    /// below `*current_best_len` or `scratch.occurrences` reaches full capacity at `*current_best_len`.
    #[inline]
    fn try_record_global_hit(
        &self,
        rank: usize,
        match_len: usize,
        filter: &ActiveEpochFilter,
        current_best_len: &mut usize,
        scratch: &mut SuffixDraftScratch,
    ) -> bool {
        if match_len < *current_best_len {
            return false;
        }
        let s_idx = self.rsa_span_idx[rank] as usize;
        let sp = &self.spans[s_idx];
        if !sp.meta.is_active_at(filter) {
            return true;
        }

        let pos = self.rsa[rank];
        let cont_pos = pos + 1;
        let span_end = sp.end_pos();
        if cont_pos >= span_end {
            return true;
        }

        if match_len > *current_best_len {
            *current_best_len = match_len;
            scratch.occ_len = 0;
        }

        let avail = ((span_end - cont_pos) as usize).min(MAX_INFINITE_DRAFT_DEPTH) as u8;
        let first_tok = self.get_u24_unchecked_bounds(cont_pos as usize);
        scratch.push_occurrence(OccurrenceRef {
            source: OccurrenceSource::Global,
            cont_pos,
            cont_seq: 0,
            avail_len: avail,
            first_tok,
            fact_ord: (s_idx.min(u16::MAX as usize)) as u16,
            fact_id: sp.meta.fact_id,
        });

        scratch.occ_len < MAX_SCRATCH_OCCURRENCES
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct SessionSpanEntry {
    generation: u32,
    start_seq: u64,
    end_seq: u64,
    meta: SpanValidityMeta,
    is_default_stream: bool,
}

#[derive(Clone, Copy, Debug)]
struct SessionTokenSlot {
    token: TokenId,
    seq: u64,
    span_slot: u32,
    span_gen: u32,
    prev_seq1: u64,
    prev_seq2: u64,
    prev_seq4: u64,
}

impl Default for SessionTokenSlot {
    fn default() -> Self {
        Self {
            token: 0,
            seq: NO_SEQ,
            span_slot: 0,
            span_gen: 0,
            prev_seq1: NO_SEQ,
            prev_seq2: NO_SEQ,
            prev_seq4: NO_SEQ,
        }
    }
}

/// Fast incremental per-session online token ring & multi-order hash suffix index.
///
/// Supports $O(1)$-per-token appends without rebuilding [`GlobalSuffixIndex`], while preserving
/// identical bi-temporal `[valid_from, invalid_at)` and Biba `L0Staging` isolation per session span.
#[derive(Clone, Debug)]
pub struct SessionSuffixRing {
    slots: Vec<SessionTokenSlot>,
    cap_mask: usize,
    write_seq: u64,
    spans: Vec<SessionSpanEntry>,
    span_mask: usize,
    span_cursor: usize,
    span_gen_counter: u32,
    has_active_span: bool,
    head1: Vec<u64>,
    head2: Vec<u64>,
    head4: Vec<u64>,
}

impl Default for SessionSuffixRing {
    fn default() -> Self {
        Self::new(DEFAULT_SESSION_RING_CAPACITY)
    }
}

impl SessionSuffixRing {
    /// Construct a pre-allocated session ring buffer (capacity rounded up to a power of two `>= 64`).
    ///
    /// Couples span metadata ring capacity 1-to-1 with token capacity (`span_capacity == capacity`),
    /// guaranteeing that even a stream of 1-token spans can never overwrite metadata for any token
    /// still resident in the token ring.
    pub fn new(capacity_tokens: usize) -> Self {
        let cap = capacity_tokens
            .max(64)
            .checked_next_power_of_two()
            .unwrap_or(1 << 24);
        Self {
            slots: vec![SessionTokenSlot::default(); cap],
            cap_mask: cap - 1,
            write_seq: 0,
            spans: vec![SessionSpanEntry::default(); cap],
            span_mask: cap - 1,
            span_cursor: 0,
            span_gen_counter: 1,
            has_active_span: false,
            head1: vec![NO_SEQ; SESSION_HASH_BUCKETS],
            head2: vec![NO_SEQ; SESSION_HASH_BUCKETS],
            head4: vec![NO_SEQ; SESSION_HASH_BUCKETS],
        }
    }

    /// Ring capacity in tokens.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Span metadata ring capacity (coupled 1-to-1 with [`Self::capacity`]).
    #[inline]
    pub fn span_capacity(&self) -> usize {
        self.spans.len()
    }

    /// Number of currently resident tokens in the ring (`0..=capacity()`).
    #[inline]
    pub fn active_tokens_len(&self) -> usize {
        (self.write_seq.min(self.slots.len() as u64)) as usize
    }

    /// Reset the session ring without deallocating backing storage.
    pub fn clear(&mut self) {
        self.write_seq = 0;
        self.span_cursor = 0;
        self.has_active_span = false;
        self.spans.fill(SessionSpanEntry::default());
        self.head1.fill(NO_SEQ);
        self.head2.fill(NO_SEQ);
        self.head4.fill(NO_SEQ);
    }

    /// Append ongoing verified session tokens into the active continuous session stream (`O(1)` per token).
    ///
    /// Empty slices are a no-op; out-of-range tokens (`> 0xFF_FFFF`) split contiguous segments
    /// rather than truncating to 24 bits.
    pub fn append_tokens(&mut self, tokens: &[TokenId]) {
        if tokens.is_empty() {
            return;
        }
        if tokens.iter().all(|&t| t <= U24_TOKEN_MASK) {
            let need_new_span =
                !self.has_active_span || !self.spans[self.span_cursor].is_default_stream;
            if need_new_span {
                self.open_span(SpanValidityMeta::active_verified(0), true);
            }
            self.push_tokens_into_current_span(tokens, true);
            return;
        }
        let mut iter = tokens.split(|&t| t > U24_TOKEN_MASK).peekable();
        let mut seg_idx = 0usize;
        while let Some(seg) = iter.next() {
            let is_last_seg = iter.peek().is_none();
            if seg_idx > 0 && self.has_active_span {
                self.spans[self.span_cursor].is_default_stream = false;
            }
            seg_idx += 1;
            if seg.is_empty() {
                continue;
            }
            let need_new_span =
                !self.has_active_span || !self.spans[self.span_cursor].is_default_stream;
            if need_new_span {
                self.open_span(SpanValidityMeta::active_verified(0), is_last_seg);
            } else if !is_last_seg {
                self.spans[self.span_cursor].is_default_stream = false;
            }
            self.push_tokens_into_current_span(seg, is_last_seg);
        }
    }

    /// Append an isolated session span carrying explicit bi-temporal & Biba [`SpanValidityMeta`]
    /// (e.g. a quarantined [`TrustTier::L0Staging`] tool output or versioned turn).
    pub fn append_span(&mut self, tokens: &[TokenId], meta: SpanValidityMeta) {
        if tokens.is_empty() {
            return;
        }
        if tokens.iter().all(|&t| t <= U24_TOKEN_MASK) {
            self.open_span(meta, false);
            self.push_tokens_into_current_span(tokens, false);
            return;
        }
        for seg in tokens.split(|&t| t > U24_TOKEN_MASK) {
            if seg.is_empty() {
                continue;
            }
            self.open_span(meta, false);
            self.push_tokens_into_current_span(seg, false);
        }
    }

    /// Dynamically expire all resident session spans matching `fact_id`.
    pub fn invalidate_fact(&mut self, fact_id: FactId, invalid_at: i64) -> usize {
        if !self.has_active_span {
            return 0;
        }
        let min_live = self.min_live_seq();
        let mut count = 0usize;
        for sp in &mut self.spans {
            if sp.generation != 0
                && sp.end_seq > min_live
                && sp.meta.fact_id == fact_id
                && invalid_at < sp.meta.invalid_at
            {
                sp.meta.invalid_at = invalid_at;
                count += 1;
            }
        }
        count
    }

    fn open_span(&mut self, meta: SpanValidityMeta, is_default_stream: bool) {
        if self.has_active_span {
            let cur_sp = &self.spans[self.span_cursor];
            if cur_sp.start_seq != cur_sp.end_seq {
                self.span_cursor = (self.span_cursor + 1) & self.span_mask;
            }
        } else {
            self.has_active_span = true;
        }
        self.span_gen_counter = self.span_gen_counter.wrapping_add(1).max(1);
        self.spans[self.span_cursor] = SessionSpanEntry {
            generation: self.span_gen_counter,
            start_seq: self.write_seq,
            end_seq: self.write_seq,
            meta,
            is_default_stream,
        };
    }

    fn push_tokens_into_current_span(&mut self, tokens: &[TokenId], link_final_token: bool) {
        let span_slot = self.span_cursor as u32;
        let span_gen = self.spans[self.span_cursor].generation;
        let span_start = self.spans[self.span_cursor].start_seq;
        let last_idx = tokens.len().saturating_sub(1);

        for (idx, &tok) in tokens.iter().enumerate() {
            let seq = self.write_seq;
            let slot_idx = (seq as usize) & self.cap_mask;
            // Closed isolated spans (`append_span`) can never produce a continuation past their
            // terminal token (`cont_seq == end_seq`), so skipping hash-chain insertion for that
            // dead-end slot keeps `head1/head2/head4` completely free of non-continuable tails
            // while still storing the token in `self.slots` as the continuation of `idx - 1`.
            let link_in_hash = link_final_token || idx < last_idx;

            let mut prev1 = NO_SEQ;
            let mut prev2 = NO_SEQ;
            let mut prev4 = NO_SEQ;
            if link_in_hash {
                let b1 = session_hash1(tok);
                prev1 = self.head1[b1];
                self.head1[b1] = seq;

                if seq > span_start {
                    let t_m1 = self.token_at_seq_unchecked(seq - 1);
                    let b2 = session_hash2(t_m1, tok);
                    prev2 = self.head2[b2];
                    self.head2[b2] = seq;
                }

                if seq >= span_start + 3 {
                    let t_m1 = self.token_at_seq_unchecked(seq - 1);
                    let t_m2 = self.token_at_seq_unchecked(seq - 2);
                    let t_m3 = self.token_at_seq_unchecked(seq - 3);
                    let b4 = session_hash4(t_m3, t_m2, t_m1, tok);
                    prev4 = self.head4[b4];
                    self.head4[b4] = seq;
                }
            }

            self.slots[slot_idx] = SessionTokenSlot {
                token: tok,
                seq,
                span_slot,
                span_gen,
                prev_seq1: prev1,
                prev_seq2: prev2,
                prev_seq4: prev4,
            };

            self.write_seq += 1;
            self.spans[self.span_cursor].end_seq = self.write_seq;
        }
    }

    #[inline]
    fn min_live_seq(&self) -> u64 {
        self.write_seq.saturating_sub(self.slots.len() as u64)
    }

    #[inline]
    fn token_at_seq_unchecked(&self, seq: u64) -> TokenId {
        self.slots[(seq as usize) & self.cap_mask].token
    }

    #[inline]
    fn live_span_for_slot(&self, slot: &SessionTokenSlot) -> Option<&SessionSpanEntry> {
        let sp = &self.spans[slot.span_slot as usize];
        if sp.generation == slot.span_gen && sp.generation != 0 {
            Some(sp)
        } else {
            None
        }
    }

    fn query_longest_active(
        &self,
        rev_query: &[TokenId],
        min_needed: usize,
        filter: &ActiveEpochFilter,
        current_best_len: &mut usize,
        scratch: &mut SuffixDraftScratch,
    ) {
        if self.write_seq < 2 || rev_query.len() < min_needed {
            return;
        }
        let min_live = self.min_live_seq();
        let qlen = rev_query.len();

        // 1) Probe 4-gram LIFO chain for matches of length `m >= 4`.
        if qlen >= 4 {
            let b4 = session_hash4(rev_query[3], rev_query[2], rev_query[1], rev_query[0]);
            self.walk_chain(
                self.head4[b4],
                4,
                min_live,
                rev_query,
                min_needed,
                filter,
                current_best_len,
                scratch,
            );
        }

        // 2) If no active match `>= 4` has beaten `[2..=3]` yet, probe 2-gram LIFO chain.
        if *current_best_len < 4 && qlen >= 2 && min_needed <= 3 {
            let b2 = session_hash2(rev_query[1], rev_query[0]);
            self.walk_chain(
                self.head2[b2],
                2,
                min_live,
                rev_query,
                min_needed,
                filter,
                current_best_len,
                scratch,
            );
        }

        // 3) Optional 1-token suffix fallback only when `min_suffix_len == 1` and nothing `>= 2` matched.
        if *current_best_len < 2 && min_needed == 1 {
            let b1 = session_hash1(rev_query[0]);
            self.walk_chain(
                self.head1[b1],
                1,
                min_live,
                rev_query,
                1,
                filter,
                current_best_len,
                scratch,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_chain(
        &self,
        head_seq: u64,
        order: usize,
        min_live: u64,
        rev_query: &[TokenId],
        min_needed: usize,
        filter: &ActiveEpochFilter,
        current_best_len: &mut usize,
        scratch: &mut SuffixDraftScratch,
    ) {
        let mut cur = head_seq;
        let mut probes = 0usize;
        let max_probes = self.slots.len();
        let qlen = rev_query.len();

        while cur != NO_SEQ && cur >= min_live && probes < max_probes {
            probes += 1;
            let slot = self.slots[(cur as usize) & self.cap_mask];
            if slot.seq != cur {
                break;
            }
            let next_cur = match order {
                4 => slot.prev_seq4,
                2 => slot.prev_seq2,
                _ => slot.prev_seq1,
            };
            cur = if next_cur != NO_SEQ && next_cur >= slot.seq {
                NO_SEQ
            } else {
                next_cur
            };

            let sp = match self.live_span_for_slot(&slot) {
                Some(s) => s,
                None => continue,
            };
            if !sp.meta.is_active_at(filter) {
                continue;
            }

            let cont_seq = slot.seq + 1;
            if cont_seq >= sp.end_seq || cont_seq >= self.write_seq {
                continue;
            }

            let eff_start = sp.start_seq.max(min_live);
            let max_back = ((slot.seq - eff_start + 1) as usize).min(qlen);
            if max_back < min_needed.max(*current_best_len).max(order) {
                continue;
            }

            let mut k = 0usize;
            while k < max_back && self.token_at_seq_unchecked(slot.seq - (k as u64)) == rev_query[k]
            {
                k += 1;
            }
            // Prevent lower-order fallback chains from double-counting matches already visited by `head4` / `head2`.
            if order == 2 && k >= 4 && qlen >= 4 {
                continue;
            }
            if order == 1 && k >= 2 && qlen >= 2 {
                continue;
            }
            if k < min_needed || k < *current_best_len {
                continue;
            }

            if k > *current_best_len {
                *current_best_len = k;
                scratch.occ_len = 0;
            }

            if scratch.occ_len < MAX_SCRATCH_OCCURRENCES {
                let avail_end = sp.end_seq.min(self.write_seq);
                let avail = ((avail_end - cont_seq) as usize).min(MAX_INFINITE_DRAFT_DEPTH) as u8;
                let first_tok = self.token_at_seq_unchecked(cont_seq);
                scratch.push_occurrence(OccurrenceRef {
                    source: OccurrenceSource::Session,
                    cont_pos: 0,
                    cont_seq,
                    avail_len: avail,
                    first_tok,
                    fact_ord: (slot.span_slot.min(u16::MAX as u32)) as u16,
                    fact_id: sp.meta.fact_id,
                });
            }
        }
    }
}

#[inline]
fn session_hash1(t0: TokenId) -> usize {
    let h = (t0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> (64 - SESSION_HASH_BITS)) as usize) & SESSION_HASH_MASK
}

#[inline]
fn session_hash2(t0: TokenId, t1: TokenId) -> usize {
    let packed = ((t0 as u64) << 24) ^ (t1 as u64);
    let h = packed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h >> (64 - SESSION_HASH_BITS)) as usize) & SESSION_HASH_MASK
}

#[inline]
fn session_hash4(t0: TokenId, t1: TokenId, t2: TokenId, t3: TokenId) -> usize {
    let lo = ((t0 as u64) << 24) | (t1 as u64);
    let hi = ((t2 as u64) << 24) | (t3 as u64);
    let mixed = lo.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ hi.wrapping_mul(0x94D0_49BB_1331_11EB);
    let fin = mixed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((fin >> (64 - SESSION_HASH_BITS)) as usize) & SESSION_HASH_MASK
}

/// Infinite-Context Bi-Temporal & Biba-Quarantined Dual Suffix Drafter (`u24` token space).
#[derive(Clone, Debug)]
pub struct InfiniteSuffixDrafter {
    global: GlobalSuffixIndex,
    session: SessionSuffixRing,
    cfg: SuffixDrafterConfig,
}

impl Default for InfiniteSuffixDrafter {
    fn default() -> Self {
        Self::from_global(GlobalSuffixIndex::empty())
    }
}

impl InfiniteSuffixDrafter {
    /// Construct a dual suffix drafter combining an offline [`GlobalSuffixIndex`] and an online
    /// [`SessionSuffixRing`] of `session_capacity` tokens.
    pub fn new(
        global: GlobalSuffixIndex,
        session_capacity: usize,
        cfg: SuffixDrafterConfig,
    ) -> Self {
        Self {
            global,
            session: SessionSuffixRing::new(session_capacity),
            cfg: cfg.sanitized(),
        }
    }

    /// Construct a drafter from a [`GlobalSuffixIndex`] with default session ring capacity (`16,384`)
    /// and default [`SuffixDrafterConfig`].
    pub fn from_global(global: GlobalSuffixIndex) -> Self {
        Self::new(
            global,
            DEFAULT_SESSION_RING_CAPACITY,
            SuffixDrafterConfig::default(),
        )
    }

    /// Construct a drafter directly from an in-memory [`Store`] with default session capacity and config.
    pub fn from_store(store: &Store, default_tier: TrustTier) -> Self {
        Self::from_global(GlobalSuffixIndex::build_from_store(store, default_tier))
    }

    /// Construct a drafter directly from a `.bpack` with automatic `FLAG_SUPERSEDED` handover cutoff recovery.
    pub fn from_bpack(
        bpack: &Bpack,
        tombstones: Option<&Tombstone>,
        default_tier: TrustTier,
    ) -> Self {
        Self::from_global(GlobalSuffixIndex::build_from_bpack(
            bpack,
            tombstones,
            default_tier,
        ))
    }

    /// Construct a drafter from a `.bpack` with explicit `(FactId, invalid_at)` exclusive cutoff overrides.
    pub fn from_bpack_with_cutoffs(
        bpack: &Bpack,
        tombstones: Option<&Tombstone>,
        default_tier: TrustTier,
        explicit_cutoffs: &[(FactId, i64)],
    ) -> Self {
        Self::from_global(GlobalSuffixIndex::build_from_bpack_with_cutoffs(
            bpack,
            tombstones,
            default_tier,
            explicit_cutoffs,
        ))
    }

    /// Update configuration builder-style.
    #[inline]
    pub fn with_config(mut self, cfg: SuffixDrafterConfig) -> Self {
        self.cfg = cfg.sanitized();
        self
    }

    /// Immutable reference to the offline [`GlobalSuffixIndex`].
    #[inline]
    pub fn global_index(&self) -> &GlobalSuffixIndex {
        &self.global
    }

    /// Immutable reference to the online [`SessionSuffixRing`].
    #[inline]
    pub fn session_ring(&self) -> &SessionSuffixRing {
        &self.session
    }

    /// Active sanitized [`SuffixDrafterConfig`].
    #[inline]
    pub fn config(&self) -> &SuffixDrafterConfig {
        &self.cfg
    }

    /// Append ongoing verified tokens to the per-session ring index without touching the global index.
    #[inline]
    pub fn append_session_tokens(&mut self, tokens: &[TokenId]) {
        self.session.append_tokens(tokens);
    }

    /// Append a distinct bi-temporal / Biba-tagged span to the per-session ring index.
    #[inline]
    pub fn append_session_span(&mut self, tokens: &[TokenId], meta: SpanValidityMeta) {
        self.session.append_span(tokens, meta);
    }

    /// Reset the per-session ring buffer without modifying the global index.
    #[inline]
    pub fn clear_session(&mut self) {
        self.session.clear();
    }

    /// Dynamically expire `fact_id` at `invalid_at` across both Global and Session indices.
    pub fn invalidate_fact(&mut self, fact_id: FactId, invalid_at: i64) -> usize {
        self.global.invalidate_fact(fact_id, invalid_at)
            + self.session.invalidate_fact(fact_id, invalid_at)
    }

    /// Convenience wrapper around [`Self::propose_into_scratch`] allocating stack scratch/output.
    pub fn propose(&self, prefix_tokens: &[TokenId], filter: &ActiveEpochFilter) -> SuffixDraftTree {
        let mut scratch = SuffixDraftScratch::new();
        let mut tree = SuffixDraftTree::empty();
        self.propose_into_scratch(prefix_tokens, filter, &mut scratch, &mut tree);
        tree
    }

    /// Zero-heap-allocation hot-path draft tree generator.
    ///
    /// Binary-searches the longest active suffix `p in [min_suffix_len, 64]` across both Global
    /// and Session indices (hard-masking expired and `L0Staging`-quarantined spans), computes
    /// fixed-point `Q16.16` empirical Shannon branching entropy, adapts `effective_max_depth` and
    /// `effective_max_nodes`, and greedily expands highest-empirical-probability leaves in strict
    /// topological order (`parent < child`).
    pub fn propose_into_scratch(
        &self,
        prefix_tokens: &[TokenId],
        filter: &ActiveEpochFilter,
        scratch: &mut SuffixDraftScratch,
        out_tree: &mut SuffixDraftTree,
    ) {
        out_tree.clear();
        scratch.clear();

        let cfg = self.cfg;
        let plen = prefix_tokens.len();
        if plen < cfg.min_suffix_len {
            return;
        }

        let max_qlen = plen.min(cfg.max_suffix_len);
        let mut qlen = 0usize;
        while qlen < max_qlen {
            let raw_tok = prefix_tokens[plen - 1 - qlen];
            if raw_tok > U24_TOKEN_MASK {
                break;
            }
            scratch.rev_query[qlen] = raw_tok;
            qlen += 1;
        }
        if qlen < cfg.min_suffix_len {
            return;
        }

        let mut best_len = 0usize;
        // Copy query slice on stack (256 B) so `scratch` can be mutated cleanly during occurrence collection.
        let rev_q = scratch.rev_query;
        let query_slice = &rev_q[..qlen];

        // 1. Search Per-Session Online Ring first so recent in-context session occurrences are
        // never starved on equal-length suffix ties and raise `best_len` floor for Global search.
        self.session.query_longest_active(
            query_slice,
            cfg.min_suffix_len,
            filter,
            &mut best_len,
            scratch,
        );

        // 2. Search Global Suffix Index (`O(log N)` binary search + block-skip validity filtering;
        // replaces session occurrences if a strictly longer global suffix exists, or aggregates on ties).
        self.global.query_longest_active(
            query_slice,
            cfg.min_suffix_len,
            filter,
            &mut best_len,
            scratch,
        );

        if best_len < cfg.min_suffix_len || scratch.occ_len == 0 {
            return;
        }

        let occ_count = scratch.occ_len;
        let root_mask: u128 = if occ_count >= 128 {
            u128::MAX
        } else {
            (1u128 << occ_count) - 1
        };

        // 3. Tally root continuation distribution (`depth = 1`) and compute Q16.16 empirical entropy.
        let (num_root_groups, total_root_cont) = self.tally_children_at_step(root_mask, 0, scratch);
        if num_root_groups == 0 || total_root_cont == 0 {
            return;
        }

        for (dst, src_t) in scratch.root_counts[..num_root_groups]
            .iter_mut()
            .zip(scratch.tallies[..num_root_groups].iter())
        {
            *dst = src_t.count;
        }
        let (root_entropy_q16, root_top_prob_q16) =
            empirical_entropy_and_top_prob_q16(&scratch.root_counts[..num_root_groups], total_root_cont);

        let (eff_max_depth, eff_max_nodes) =
            compute_adaptive_budgets(&cfg, best_len, root_entropy_q16, root_top_prob_q16);

        out_tree.matched_suffix_len = best_len as u8;
        out_tree.effective_max_depth = eff_max_depth as u8;
        out_tree.effective_max_nodes = eff_max_nodes as u8;
        out_tree.active_match_count = (total_root_cont.min(u16::MAX as u32)) as u16;
        out_tree.root_entropy_q16 = root_entropy_q16;
        out_tree.root_top_prob_q16 = root_top_prob_q16;

        // 4. Seed frontier with top `cfg.max_branch` root continuation branches.
        let root_take = num_root_groups.min(cfg.max_branch);
        for g in 0..root_take {
            let t = scratch.tallies[g];
            let prob_q16 = (((t.count as u64) << 16) / (total_root_cont as u64))
                .min(Q16_ONE as u64) as u32;
            if g > 0 && prob_q16 < cfg.min_path_prob_q16 {
                break;
            }
            scratch.push_frontier(FrontierCandidate {
                parent_idx: -1,
                depth: 1,
                depth_cap: eff_max_depth as u8,
                token: t.token,
                support_count: (t.count.min(u16::MAX as u32)) as u16,
                prob_q16: prob_q16.max(1),
                occ_mask: t.occ_mask,
                fact_ord: t.min_fact_ord,
                fact_id: t.primary_fact_id,
            });
        }

        // 5. Greedily expand highest-empirical-probability leaves in strict topological order (`parent < child`).
        while (out_tree.len as usize) < eff_max_nodes {
            let cand = match scratch.pop_best_frontier() {
                Some(c) => c,
                None => break,
            };

            let node_idx = out_tree.len as usize;
            out_tree.nodes[node_idx] = SuffixDraftNode {
                token: cand.token,
                parent: cand.parent_idx,
                depth: cand.depth,
                support_count: cand.support_count,
                source_fact_ord: cand.fact_ord,
                empirical_prob_q16: cand.prob_q16,
                source_fact_id: cand.fact_id,
            };
            out_tree.len += 1;
            if cand.depth > out_tree.max_depth_reached {
                out_tree.max_depth_reached = cand.depth;
            }

            if (out_tree.len as usize) >= eff_max_nodes || cand.depth >= cand.depth_cap {
                continue;
            }

            let step = cand.depth as usize; // 0-based continuation offset for `depth + 1`
            let (num_children, total_cont) =
                self.tally_children_at_step(cand.occ_mask, step, scratch);
            if num_children == 0 || total_cont == 0 {
                continue;
            }

            // Compute local internal-node predictability so sudden internal high-entropy splits
            // also tighten local remaining depth instead of chasing arbitrary singletons to depth 64.
            let next_depth_cap = if cfg.adaptive_entropy_control && num_children > 1 {
                for (dst, src_t) in scratch.root_counts[..num_children]
                    .iter_mut()
                    .zip(scratch.tallies[..num_children].iter())
                {
                    *dst = src_t.count;
                }
                let (local_h_q16, local_top_q16) = empirical_entropy_and_top_prob_q16(
                    &scratch.root_counts[..num_children],
                    total_cont,
                );
                let local_pred_q16 = (((local_top_q16 as u64) << 16)
                    / ((Q16_ONE as u64) + (local_h_q16 as u64)))
                    .min(Q16_ONE as u64);
                let rem = (cand.depth_cap - cand.depth) as u64;
                let scaled_rem = ((rem * local_pred_q16 + 32768) >> 16).max(1);
                (cand.depth as u64 + scaled_rem).min(cand.depth_cap as u64) as u8
            } else {
                cand.depth_cap
            };

            let take = num_children.min(cfg.max_branch);
            for g in 0..take {
                let t = scratch.tallies[g];
                let child_prob_q16 = (((cand.prob_q16 as u64) * (t.count as u64))
                    / (total_cont as u64))
                    .min(Q16_ONE as u64) as u32;
                if child_prob_q16 < cfg.min_path_prob_q16 {
                    break;
                }
                scratch.push_frontier(FrontierCandidate {
                    parent_idx: node_idx as i16,
                    depth: cand.depth + 1,
                    depth_cap: next_depth_cap,
                    token: t.token,
                    support_count: (t.count.min(u16::MAX as u32)) as u16,
                    prob_q16: child_prob_q16.max(1),
                    occ_mask: t.occ_mask,
                    fact_ord: t.min_fact_ord,
                    fact_id: t.primary_fact_id,
                });
            }
        }
    }

    #[inline]
    fn continuation_token(&self, occ: &OccurrenceRef, step: usize) -> Option<TokenId> {
        if step >= occ.avail_len as usize {
            return None;
        }
        if step == 0 {
            return Some(occ.first_tok);
        }
        match occ.source {
            OccurrenceSource::Global => {
                let pos = (occ.cont_pos as usize) + step;
                self.global.token_at(pos)
            }
            OccurrenceSource::Session => {
                let seq = occ.cont_seq + (step as u64);
                if seq < self.session.write_seq && seq >= self.session.min_live_seq() {
                    Some(self.session.token_at_seq_unchecked(seq))
                } else {
                    None
                }
            }
        }
    }

    /// Group active occurrences in `occ_mask` by their continuation token at `step`, sorting
    /// `scratch.tallies[..groups_len]` descending by `(count DESC, min_fact_ord ASC, token ASC)`.
    fn tally_children_at_step(
        &self,
        occ_mask: u128,
        step: usize,
        scratch: &mut SuffixDraftScratch,
    ) -> (usize, u32) {
        let mut groups_len = 0usize;
        let mut total_cont = 0u32;
        let mut mask = occ_mask;

        while mask != 0 {
            let occ_idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;

            let occ = scratch.occurrences[occ_idx];
            let tok = match self.continuation_token(&occ, step) {
                Some(t) => t,
                None => continue,
            };
            total_cont += 1;
            let bit = 1u128 << occ_idx;

            let mut found = false;
            for entry in &mut scratch.tallies[..groups_len] {
                if entry.token == tok {
                    entry.count += 1;
                    entry.occ_mask |= bit;
                    if occ.fact_ord < entry.min_fact_ord {
                        entry.min_fact_ord = occ.fact_ord;
                        entry.primary_fact_id = occ.fact_id;
                    }
                    found = true;
                    break;
                }
            }
            if !found && groups_len < MAX_SCRATCH_OCCURRENCES {
                scratch.tallies[groups_len] = ChildTally {
                    token: tok,
                    count: 1,
                    occ_mask: bit,
                    min_fact_ord: occ.fact_ord,
                    primary_fact_id: occ.fact_id,
                };
                groups_len += 1;
            }
        }

        // Insertion-sort `tallies[..groups_len]` by `(count DESC, min_fact_ord ASC, token ASC)`.
        for i in 1..groups_len {
            let key = scratch.tallies[i];
            let mut j = i;
            while j > 0 && tally_outranks(&key, &scratch.tallies[j - 1]) {
                scratch.tallies[j] = scratch.tallies[j - 1];
                j -= 1;
            }
            scratch.tallies[j] = key;
        }

        (groups_len, total_cont)
    }
}

impl ExternalDraftProposal for InfiniteSuffixDrafter {
    #[inline]
    fn propose_draft_into(
        &self,
        prefix_tokens: &[TokenId],
        filter: &ActiveEpochFilter,
        scratch: &mut SuffixDraftScratch,
        out_tree: &mut SuffixDraftTree,
    ) {
        self.propose_into_scratch(prefix_tokens, filter, scratch, out_tree);
    }
}

#[inline]
fn tally_outranks(a: &ChildTally, b: &ChildTally) -> bool {
    if a.count != b.count {
        return a.count > b.count;
    }
    if a.min_fact_ord != b.min_fact_ord {
        return a.min_fact_ord < b.min_fact_ord;
    }
    a.token < b.token
}

#[inline]
fn compute_adaptive_budgets(
    cfg: &SuffixDrafterConfig,
    matched_suffix_len: usize,
    root_entropy_q16: u32,
    root_top_prob_q16: u32,
) -> (usize, usize) {
    let alpha_scaled_p = (((cfg.depth_alpha_q16 as u64) * (matched_suffix_len as u64)) >> 16)
        .min(cfg.max_depth as u64)
        .max(cfg.min_adaptive_depth as u64) as usize;

    if !cfg.adaptive_entropy_control {
        return (alpha_scaled_p, cfg.max_nodes);
    }

    // Predictability factor `pred_q16 = P_top1 / (1.0 + H_bits)` in `Q16.16` (`0..=65536`):
    // - `H = 0, P_top1 = 1.0` -> `pred = 1.0` (`effective_max_depth = min(64, alpha * p)`).
    // - `H = 1.0 bit, P_top1 = 0.5` -> `pred = 0.25`.
    // - `H = 3.0 bits (8-way), P_top1 = 0.125` -> `pred = 0.03125` (shrinks depth to `min_adaptive_depth`).
    let pred_q16 = (((root_top_prob_q16 as u64) << 16)
        / ((Q16_ONE as u64) + (root_entropy_q16 as u64)))
        .min(Q16_ONE as u64);

    let eff_depth = (((alpha_scaled_p as u64) * pred_q16 + 32768) >> 16)
        .clamp(cfg.min_adaptive_depth as u64, cfg.max_depth as u64) as usize;

    // Node budget shrinks smoothly when branching entropy is high (`H >= 2.0 bits`) so noisy
    // multi-way forks do not waste parallel tree-attention verification capacity.
    let eff_nodes = if root_entropy_q16 == 0 {
        cfg.max_nodes
    } else {
        // Scale between `[max_branch * min_adaptive_depth .. max_nodes]` using `(1 + pred_q16) / (1 + H/2)`.
        let node_scale_q16 = (((Q16_ONE as u64) + pred_q16) << 15)
            / ((Q16_ONE as u64) + ((root_entropy_q16 as u64) >> 1));
        let min_nodes = (cfg.max_branch * cfg.min_adaptive_depth)
            .clamp(1, cfg.max_nodes) as u64;
        (((cfg.max_nodes as u64) * node_scale_q16.min(Q16_ONE as u64) + 32768) >> 16)
            .clamp(min_nodes, cfg.max_nodes as u64) as usize
    };

    (eff_depth, eff_nodes)
}

struct RawBpackFact {
    dense_id: u32,
    meta: FactMeta,
    recorded_at: Day,
    tokens: Vec<TokenId>,
}

enum BpackTextDecoder {
    O200k(Box<O200kTokenizer>),
    Bvocab(Box<BvocabTokenizer>),
    Pluggable(Box<PluggableBpeTokenizer>),
}

impl BabeleaTokenizer for BpackTextDecoder {
    fn id(&self) -> &str {
        match self {
            Self::O200k(t) => t.id(),
            Self::Bvocab(t) => t.id(),
            Self::Pluggable(t) => t.id(),
        }
    }

    fn encode_fact(&self, text: &str) -> crate::fact::TokenBlock {
        match self {
            Self::O200k(t) => t.encode_fact(text),
            Self::Bvocab(t) => t.encode_fact(text),
            Self::Pluggable(t) => t.encode_fact(text),
        }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        match self {
            Self::O200k(t) => t.encode_text(text),
            Self::Bvocab(t) => t.encode_text(text),
            Self::Pluggable(t) => t.encode_text(text),
        }
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        match self {
            Self::O200k(t) => t.decode(tokens),
            Self::Bvocab(t) => t.decode(tokens),
            Self::Pluggable(t) => t.decode(tokens),
        }
    }

    fn delimiter(&self) -> TokenId {
        match self {
            Self::O200k(t) => t.delimiter(),
            Self::Bvocab(t) => t.delimiter(),
            Self::Pluggable(t) => t.delimiter(),
        }
    }
}

fn resolve_bpack_decoder(bpack: &Bpack) -> Option<BpackTextDecoder> {
    let tok_hash = bpack.header().tokenizer_hash;
    if tok_hash == fnv1a(b"naive-fnv:0") {
        return None;
    }
    if let Some(o200k) = O200kTokenizer::try_new() {
        if bpack.verify_tokenizer(&o200k) {
            return Some(BpackTextDecoder::O200k(Box::new(o200k)));
        }
    }
    if let Ok(Some(env_tok)) = BvocabTokenizer::load_from_env() {
        if bpack.verify_tokenizer(&env_tok) {
            return Some(BpackTextDecoder::Bvocab(Box::new(env_tok)));
        }
    }
    if let Some(cl_tok) = BvocabTokenizer::discover_cl100k() {
        if bpack.verify_tokenizer(&cl_tok) {
            return Some(BpackTextDecoder::Bvocab(Box::new(cl_tok)));
        }
    }
    if let Ok(cl_bpe) = PluggableBpeTokenizer::cl100k_base() {
        if bpack.verify_tokenizer(&cl_bpe) {
            return Some(BpackTextDecoder::Pluggable(Box::new(cl_bpe)));
        }
    }
    None
}

struct DecodedSupersessionSlot {
    subject: Option<String>,
    subject_lower: Option<String>,
    predicate: Option<String>,
    relation: Option<RelationEdge>,
}

#[inline]
fn fact_kind_discriminant(kind: crate::fact::FactKind) -> u8 {
    match kind {
        crate::fact::FactKind::Assertion => 0,
        crate::fact::FactKind::Event => 1,
        crate::fact::FactKind::Preference => 2,
        crate::fact::FactKind::Instruction => 3,
    }
}

fn is_temporal_or_frame_preposition(word: &str) -> bool {
    matches!(
        word,
        "from"
            | "to"
            | "since"
            | "until"
            | "till"
            | "on"
            | "in"
            | "at"
            | "by"
            | "for"
            | "during"
            | "between"
            | "after"
            | "before"
            | "through"
            | "as"
            | "of"
    )
}

fn compute_stemmed_predicate_words(predicate: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(pred) = predicate {
        for w in pred.split_whitespace() {
            if is_temporal_or_frame_preposition(w) {
                continue;
            }
            let stem = light_stem(w);
            if !stem.is_empty() && !out.contains(&stem) {
                out.push(stem);
            }
        }
    }
    out
}

fn extract_bpack_predicate_signature(
    statement: &str,
    entity_spans: &[(usize, usize)],
    date_spans: &[(usize, usize)],
) -> Option<String> {
    let mut spans: Vec<(usize, usize)> =
        entity_spans.iter().chain(date_spans.iter()).copied().collect();
    spans.sort_unstable();
    let mut frame = String::new();
    let mut cursor = 0usize;
    for (start, end) in spans {
        if start > cursor && start <= statement.len() {
            frame.push_str(&statement[cursor..start]);
            frame.push(' ');
        }
        cursor = cursor.max(end.min(statement.len()));
    }
    if cursor < statement.len() {
        frame.push_str(&statement[cursor..]);
    }
    let words: Vec<String> = frame
        .to_lowercase()
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        None
    } else {
        Some(words.join(" "))
    }
}

fn parse_bpack_relation(
    statement: &str,
    clause: Option<&ValidityClause>,
) -> Option<RelationEdge> {
    let mut core = statement.trim_end();
    if let Some(c) = clause {
        if c.span.0 <= core.len() {
            core = core[..c.span.0].trim_end();
        }
    }
    let core = core.strip_suffix('.').unwrap_or(core);
    for kind in [
        RelationKind::LocatedIn,
        RelationKind::BornIn,
        RelationKind::DiedIn,
        RelationKind::HeadquarteredIn,
        RelationKind::CitizenOf,
        RelationKind::CreatedBy,
    ] {
        let Some(pos) = core.find(kind.frame()) else {
            continue;
        };
        let subject = core[..pos].trim();
        let object = core[pos + kind.frame().len()..].trim();
        if subject.is_empty()
            || object.is_empty()
            || object.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    for (kind, prefix, last) in [
        (RelationKind::Capital, "The capital of ", false),
        (RelationKind::CountryOfOrigin, "The country of origin of ", true),
    ] {
        let Some(rest) = core.strip_prefix(prefix) else {
            continue;
        };
        let split = if last {
            rest.rsplit_once(" is ")
        } else {
            rest.split_once(" is ")
        };
        let Some((subject, object)) = split else {
            continue;
        };
        let (subject, object) = (subject.trim(), object.trim());
        if subject.is_empty()
            || object.is_empty()
            || object.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    None
}

struct NoopEntityTokenizer;

impl BabeleaTokenizer for NoopEntityTokenizer {
    fn id(&self) -> &str {
        "noop:0"
    }
    fn encode_fact(&self, _text: &str) -> crate::fact::TokenBlock {
        crate::fact::TokenBlock { tokens: Vec::new() }
    }
    fn encode_text(&self, _text: &str) -> Vec<TokenId> {
        Vec::new()
    }
    fn decode(&self, _tokens: &[TokenId]) -> String {
        String::new()
    }
    fn delimiter(&self) -> TokenId {
        0
    }
}

const FAST_ASCII_FUNCTION_WORDS: [&str; 74] = [
    "The", "A", "An", "This", "That", "These", "Those", "It", "Its", "He", "She", "They", "We",
    "You", "His", "Her", "Their", "Our", "My", "Your", "In", "On", "At", "By", "For", "With",
    "From", "To", "Of", "And", "But", "Or", "If", "When", "While", "As", "After", "Before",
    "During", "However", "Then", "There", "Here", "Not", "No", "Do", "Does", "Did", "Is", "Are",
    "Was", "Were", "Be", "Been", "Has", "Have", "Had", "Will", "Would", "Can", "Could", "May",
    "Might", "Must", "Shall", "Should", "Who", "Whom", "Whose", "What", "Where", "Why", "How",
    "Which",
];

const FAST_ASCII_RUN_TRIM_WORDS: [&str; 36] = [
    "The", "A", "An", "This", "That", "It", "He", "She", "They", "We", "Is", "Are", "Was", "Were",
    "Do", "Does", "Did", "Has", "Have", "Had", "Been", "Can", "Could", "Would", "Should", "Must",
    "Might", "Shall", "Who", "Whom", "Whose", "What", "Where", "Why", "How", "Which",
];

const FAST_ASCII_MONTH_WORDS: [&str; 23] = [
    "Jan", "January", "Feb", "February", "Mar", "March", "Apr", "April", "May", "Jun", "June",
    "Jul", "July", "Aug", "August", "Sep", "September", "Oct", "October", "Nov", "November",
    "Dec", "December",
];

fn analyze_decoded_statement_full(
    statement: &str,
    recorded_at: Day,
) -> DecodedSupersessionSlot {
    let with_spans = extract_entities_with_spans(statement, &NoopEntityTokenizer);
    let entity_spans: Vec<(usize, usize)> = with_spans.iter().map(|(_, sp)| *sp).collect();
    let entities: Vec<Entity> = with_spans.into_iter().map(|(e, _)| e).collect();
    let subject = entities
        .first()
        .map(|e| e.surface.clone())
        .or_else(|| statement.split_whitespace().next().map(|s| s.to_string()));
    let subject_lower = subject.as_deref().map(|s| s.to_lowercase());

    let date_matches = find_dates(statement, recorded_at);
    let clause = parse_validity_clause(statement);
    let mut date_spans: Vec<(usize, usize)> =
        date_matches.iter().map(|m| (m.start, m.end)).collect();
    if let Some(c) = &clause {
        date_spans.push(c.span);
    }
    let predicate = extract_bpack_predicate_signature(statement, &entity_spans, &date_spans);
    let relation = if crate::derive::derivation_enabled() {
        parse_bpack_relation(statement, clause.as_ref())
    } else {
        None
    };

    DecodedSupersessionSlot {
        subject,
        subject_lower,
        predicate,
        relation,
    }
}

/// Zero-regex $O(|s|)$ ASCII fast path reproducing [`analyze_decoded_statement_full`] bit-for-bit
/// on standard ASCII prose statements while falling back (`None`) on non-ASCII text, `::` paths,
/// month/relative-date expressions, mixed letter-digit identifiers, or leading numeric subjects.
fn try_fast_ascii_analyze_decoded_statement(statement: &str) -> Option<DecodedSupersessionSlot> {
    if !statement.is_ascii() || statement.contains("::") {
        return None;
    }
    let clause = parse_validity_clause(statement);
    let body_end = clause.as_ref().map(|c| c.span.0).unwrap_or(statement.len());
    let body = &statement[..body_end];

    let bytes = body.as_bytes();
    let mut words: Vec<(usize, usize)> = Vec::with_capacity(12);
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let s = i;
        if bytes[s] == b'"' || bytes[s] == b'\'' {
            return None;
        }
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            if bytes[i] == b'/' || bytes[i] == b'(' || bytes[i] == b')' || bytes[i] == b'"' {
                return None;
            }
            i += 1;
        }
        words.push((s, i));
    }
    if words.is_empty() {
        return None;
    }

    // Qualify each word for proper-noun runs (`src/entities.rs:354-379`) and check for relative dates / months.
    let mut qualifies: Vec<Option<&str>> = Vec::with_capacity(words.len());
    for &(ws, we) in &words {
        let raw = &body[ws..we];
        let trimmed_alpha = raw.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if trimmed_alpha.eq_ignore_ascii_case("today")
            || trimmed_alpha.eq_ignore_ascii_case("yesterday")
            || trimmed_alpha.eq_ignore_ascii_case("tomorrow")
            || trimmed_alpha.eq_ignore_ascii_case("ago")
            || trimmed_alpha.eq_ignore_ascii_case("next")
            || trimmed_alpha.eq_ignore_ascii_case("last")
        {
            return None;
        }
        let core = raw.trim_end_matches(['.', ',', ';', ':', '!', '?', ')', '"']);
        let core = core.strip_suffix("'s").unwrap_or(core);
        if FAST_ASCII_MONTH_WORDS
            .iter()
            .any(|m| m.eq_ignore_ascii_case(core) || m.eq_ignore_ascii_case(trimmed_alpha))
        {
            return None;
        }
        if core.len() >= 2
            && core.as_bytes()[0].is_ascii_uppercase()
            && core.bytes().any(|b| b.is_ascii_alphabetic())
            && core
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'\'')
        {
            qualifies.push(Some(core));
        } else {
            qualifies.push(None);
        }
    }

    let mut removed_spans: Vec<(usize, usize)> = Vec::with_capacity(8);
    let mut seen_proper_surfaces: Vec<String> = Vec::with_capacity(8);
    let mut first_proper: Option<(usize, String)> = None;
    let mut wi = 0usize;
    while wi < words.len() {
        if qualifies[wi].is_none() {
            wi += 1;
            continue;
        }
        let mut wj = wi;
        while wj + 1 < words.len()
            && qualifies[wj + 1].is_some()
            && !body[words[wj].0..words[wj].1].ends_with([',', ';', '.', '!', '?'])
        {
            wj += 1;
        }
        let mut start = wi;
        while start < wj
            && FAST_ASCII_RUN_TRIM_WORDS.contains(&qualifies[start].unwrap_or(""))
        {
            start += 1;
        }
        let run_len = wj - start + 1;
        let first_w = qualifies[start].unwrap_or("");
        let lone_ok = first_w == "Will" || !FAST_ASCII_FUNCTION_WORDS.contains(&first_w);
        if run_len >= 2 || lone_ok {
            if run_len >= 2 {
                for &(kws, kwe) in &words[start..wj] {
                    if body[kws..kwe].contains("'s") {
                        return None;
                    }
                }
            }
            let ent_start = words[start].0;
            let last_part = qualifies[wj].unwrap();
            let ent_end = words[wj].0 + last_part.len();
            let surface = if run_len == 1 {
                last_part.to_string()
            } else {
                let mut joined = String::with_capacity(ent_end - ent_start);
                for (idx_k, item) in qualifies[start..=wj].iter().enumerate() {
                    if idx_k > 0 {
                        joined.push(' ');
                    }
                    joined.push_str(item.unwrap());
                }
                joined
            };
            // `entities::extract_entities_with_spans` deduplicates by `(surface, kind)` and keeps
            // ONLY the first occurrence's span. Delegate repeated entity surfaces to full analysis
            // so later occurrences remain in the predicate signature bit-for-bit identically.
            if seen_proper_surfaces
                .iter()
                .any(|prev| prev.eq_ignore_ascii_case(&surface))
            {
                return None;
            }
            removed_spans.push((ent_start, ent_end));
            if first_proper.is_none() {
                first_proper = Some((ent_start, surface.clone()));
            }
            seen_proper_surfaces.push(surface);
        }
        wi = wj + 1;
    }

    let (first_ent_start, subject_str) = first_proper?;

    // Inspect non-claimed digit runs in `body`: if any digit precedes `first_ent_start`, repeats
    // an earlier number surface, or contains hyphens/separators/letters, fall back to full analysis.
    let mut seen_digit_surfaces: Vec<&str> = Vec::with_capacity(4);
    for &(ws, we) in &words {
        let raw = &body[ws..we];
        if !raw.bytes().any(|b| b.is_ascii_digit()) {
            continue;
        }
        let claimed_by_proper = removed_spans.iter().any(|&(rs, re)| ws >= rs && ws < re);
        if claimed_by_proper {
            let proper_end = removed_spans
                .iter()
                .find(|&&(rs, re)| ws >= rs && ws < re)
                .map(|&(_, re)| re)
                .unwrap_or(we);
            if proper_end < we && body[proper_end..we].bytes().any(|b| b.is_ascii_digit()) {
                return None;
            }
            continue;
        }
        if ws < first_ent_start {
            return None;
        }
        let clean = raw.trim_end_matches(['.', ',', ';', ':', '!', '?', '"']);
        if !clean.is_empty() && clean.bytes().all(|b| b.is_ascii_digit()) {
            if seen_digit_surfaces.contains(&clean) {
                return None;
            }
            seen_digit_surfaces.push(clean);
            removed_spans.push((ws, ws + clean.len()));
        } else {
            return None;
        }
    }

    if let Some(c) = &clause {
        removed_spans.push(c.span);
    }
    let predicate = extract_bpack_predicate_signature(statement, &removed_spans, &[]);
    let subject_lower = Some(subject_str.to_ascii_lowercase());
    let relation = if crate::derive::derivation_enabled() {
        parse_bpack_relation(statement, clause.as_ref())
    } else {
        None
    };

    Some(DecodedSupersessionSlot {
        subject: Some(subject_str),
        subject_lower,
        predicate,
        relation,
    })
}

#[inline]
fn analyze_decoded_statement(
    statement: &str,
    recorded_at: Day,
) -> DecodedSupersessionSlot {
    if let Some(fast) = try_fast_ascii_analyze_decoded_statement(statement) {
        return fast;
    }
    analyze_decoded_statement_full(statement, recorded_at)
}

#[inline]
fn bpack_intervals_disjoint(
    a_from: Option<Day>,
    a_to: Option<Day>,
    b_from: Option<Day>,
    b_to: Option<Day>,
) -> bool {
    if let (Some(f), Some(t)) = (a_from, b_to) {
        if f > t {
            return true;
        }
    }
    if let (Some(f), Some(t)) = (b_from, a_to) {
        if f > t {
            return true;
        }
    }
    false
}

#[inline]
fn bpack_interval_contains_exception(
    outer_from: Option<Day>,
    outer_to: Option<Day>,
    inner_from: Option<Day>,
    inner_to: Option<Day>,
) -> bool {
    let Some(inner_to) = inner_to else {
        return false;
    };
    let from_ok = match (outer_from, inner_from) {
        (None, _) => true,
        (Some(o), Some(i)) => o <= i,
        (Some(_), None) => false,
    };
    let to_ok = match outer_to {
        None => true,
        Some(o) => inner_to <= o,
    };
    from_ok && to_ok && !(outer_from == inner_from && outer_to == Some(inner_to))
}

#[inline]
fn bpack_validity_explicit(meta: &FactMeta) -> bool {
    (meta.kind_flags & FLAG_EXPLICIT_VALIDITY) != 0
}

fn bpack_should_supersede_exact(
    newer: &RawBpackFact,
    newer_slot: &DecodedSupersessionSlot,
    older: &RawBpackFact,
    older_slot: &DecodedSupersessionSlot,
) -> bool {
    if newer.meta.fact_id_hash == older.meta.fact_id_hash
        || newer_slot.subject.is_none()
        || newer_slot.subject != older_slot.subject
        || newer_slot.predicate != older_slot.predicate
        || newer.meta.kind() != older.meta.kind()
    {
        return false;
    }
    let (Some(new_vf), Some(old_vf)) = (newer.meta.valid_from_day(), older.meta.valid_from_day())
    else {
        return false;
    };
    let date_ok = if new_vf > old_vf {
        true
    } else if new_vf == old_vf {
        newer.recorded_at > older.recorded_at
            || (newer.recorded_at == older.recorded_at
                && newer.meta.fact_id_hash > older.meta.fact_id_hash)
    } else {
        false
    };
    if !date_ok {
        return false;
    }
    if (bpack_validity_explicit(&newer.meta) || bpack_validity_explicit(&older.meta))
        && (bpack_intervals_disjoint(
            newer.meta.valid_from_day(),
            newer.meta.valid_to_day(),
            older.meta.valid_from_day(),
            older.meta.valid_to_day(),
        ) || bpack_interval_contains_exception(
            older.meta.valid_from_day(),
            older.meta.valid_to_day(),
            newer.meta.valid_from_day(),
            newer.meta.valid_to_day(),
        ))
    {
        return false;
    }
    if crate::derive::derivation_enabled() {
        if let (Some(new_rel), Some(old_rel)) = (&newer_slot.relation, &older_slot.relation) {
            if new_rel.kind.is_multi_valued()
                && new_rel.kind == old_rel.kind
                && new_rel.object != old_rel.object
            {
                return false;
            }
        }
    }
    true
}

#[inline]
fn shared_leading_tokens(a: &[TokenId], b: &[TokenId]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Infer the superseder's effective `valid_from` cutoff (`Some(sup_vf)`, or `Some(i64::MIN)` for
/// a timeless replacement) in $O(N)$ expected time for every unresolved `FLAG_SUPERSEDED` fact.
///
/// Candidate grouping relies strictly on decoded statement subjects/predicates (or leading token
/// prefixes for non-invertible vocabularies), never excluding candidates via `TAG_SPAN_SCOPE`
/// `subj_hash32` so mixed subject-hint and unhinted facts always pair consistently with [`Store`].
fn infer_bpack_superseder_cutoffs(
    bpack: &Bpack,
    tombstones: Option<&Tombstone>,
    entries: &[RawBpackFact],
    explicit_map: &HashMap<FactId, i64>,
) -> Vec<Option<Day>> {
    let mut out = vec![None; entries.len()];
    if entries.is_empty() {
        return out;
    }

    // Collect indices of `FLAG_SUPERSEDED` facts not already overridden by `explicit_map`.
    let mut unresolved: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter(|(_, e)| e.meta.is_superseded() && !explicit_map.contains_key(&e.meta.fact_id_hash))
        .map(|(i, _)| i)
        .collect();
    if unresolved.is_empty() {
        return out;
    }

    // Tier 1: O(E) HashMap lookup over explicit `TAG_RELATION_CSR` `EpistemicProofEdgeKind::Supersedes` edges.
    let supersedes_rel_code = EpistemicProofEdgeKind::Supersedes.as_u8();
    let mut edge_cutoffs_by_dst: HashMap<u64, Vec<(u32, Day)>> = HashMap::new();
    for edge in bpack.all_relation_edges(tombstones) {
        if edge.rel_kind == supersedes_rel_code && edge.direction == 0 {
            if let Some(sup_meta) = bpack.fact_meta(edge.fact_dense_id) {
                let c = sup_meta.valid_from_day().unwrap_or(i64::MIN);
                edge_cutoffs_by_dst
                    .entry(edge.dst_entity_hash)
                    .or_default()
                    .push((edge.fact_dense_id, c));
            }
        }
    }
    if !edge_cutoffs_by_dst.is_empty() {
        let mut next_unresolved = Vec::with_capacity(unresolved.len());
        for old_idx in unresolved {
            let old_entry = &entries[old_idx];
            let old_fid = old_entry.meta.fact_id_hash;
            let probe_keys = [
                old_fid,
                fnv1a(old_fid.to_string().as_bytes()),
                fnv1a(format!("0x{old_fid:016x}").as_bytes()),
                fnv1a(&old_fid.to_le_bytes()),
            ];
            let mut best_edge_cutoff: Option<Day> = None;
            for key in probe_keys {
                if let Some(list) = edge_cutoffs_by_dst.get(&key) {
                    for &(sup_dense, c) in list {
                        if sup_dense != old_entry.dense_id {
                            best_edge_cutoff = Some(match best_edge_cutoff {
                                Some(prev) => prev.min(c),
                                None => c,
                            });
                        }
                    }
                }
            }
            if let Some(c) = best_edge_cutoff {
                out[old_idx] = Some(c);
            } else {
                next_unresolved.push(old_idx);
            }
        }
        unresolved = next_unresolved;
        if unresolved.is_empty() {
            return out;
        }
    }

    // Tier 2: Single-pass O(N) decoded-statement indexing across ALL entries (no `subj_hash32` gating).
    if let Some(dec) = resolve_bpack_decoder(bpack) {
        let slots: Vec<DecodedSupersessionSlot> = entries
            .iter()
            .map(|e| {
                let stmt = dec.decode(&e.tokens);
                analyze_decoded_statement(&stmt, e.recorded_at)
            })
            .collect();

        // Build `by_exact_slot: (subject, predicate_sig, kind_u8) -> Vec<u32>` across all entries in O(N).
        let mut by_exact_slot: HashMap<(&str, Option<&str>, u8), Vec<u32>> =
            HashMap::with_capacity(entries.len());
        for (idx, entry) in entries.iter().enumerate() {
            if let Some(ref subj) = slots[idx].subject {
                let key = (
                    subj.as_str(),
                    slots[idx].predicate.as_deref(),
                    fact_kind_discriminant(entry.meta.kind()),
                );
                by_exact_slot.entry(key).or_default().push(idx as u32);
            }
        }

        // Tier 2A: Exact `ingest::should_supersede_fact` lookup restricted to matching slot bucket.
        let mut after_exact = Vec::new();
        for old_idx in unresolved {
            let old_entry = &entries[old_idx];
            let old_slot = &slots[old_idx];
            let mut best_exact: Option<(Day, FactId)> = None;
            if let Some(ref subj) = old_slot.subject {
                let key = (
                    subj.as_str(),
                    old_slot.predicate.as_deref(),
                    fact_kind_discriminant(old_entry.meta.kind()),
                );
                if let Some(bucket) = by_exact_slot.get(&key) {
                    for &cand_u32 in bucket {
                        let cand_idx = cand_u32 as usize;
                        if cand_idx == old_idx {
                            continue;
                        }
                        let cand_entry = &entries[cand_idx];
                        if bpack_should_supersede_exact(
                            cand_entry,
                            &slots[cand_idx],
                            old_entry,
                            old_slot,
                        ) {
                            if let Some(cvf) = cand_entry.meta.valid_from_day() {
                                let ord_key = (cvf, cand_entry.meta.fact_id_hash);
                                if best_exact.is_none_or(|prev| ord_key < prev) {
                                    best_exact = Some(ord_key);
                                }
                            }
                        }
                    }
                }
            }
            if let Some((cvf, _)) = best_exact {
                out[old_idx] = Some(cvf);
            } else {
                after_exact.push(old_idx);
            }
        }
        drop(by_exact_slot);
        unresolved = after_exact;
        if unresolved.is_empty() {
            return out;
        }

        // Tier 2B (lazy): Build `by_subject_kind: (subject_lower, kind_u8) -> Vec<u32>` across all entries.
        let mut by_subject_kind: HashMap<(&str, u8), Vec<u32>> =
            HashMap::with_capacity(entries.len());
        for (idx, entry) in entries.iter().enumerate() {
            if let Some(ref subj_lc) = slots[idx].subject_lower {
                let key = (subj_lc.as_str(), fact_kind_discriminant(entry.meta.kind()));
                by_subject_kind.entry(key).or_default().push(idx as u32);
            }
        }
        let mut stem_cache: HashMap<usize, Vec<String>> = HashMap::new();

        let mut after_stemmed = Vec::new();
        for old_idx in unresolved {
            let old_entry = &entries[old_idx];
            let old_slot = &slots[old_idx];
            let mut resolved_cutoff: Option<Day> = None;

            if let Some(ref old_subj_lc) = old_slot.subject_lower {
                let key = (
                    old_subj_lc.as_str(),
                    fact_kind_discriminant(old_entry.meta.kind()),
                );
                if let Some(bucket) = by_subject_kind.get(&key) {
                    let old_vf = old_entry.meta.valid_from_day();
                    let old_vt = old_entry.meta.valid_to_day();
                    let has_exact_vt_stamp = old_vt.is_some_and(|vt| {
                        bucket.iter().any(|&ci_u32| {
                            let ci = ci_u32 as usize;
                            ci != old_idx && entries[ci].meta.valid_from_day() == Some(vt)
                        })
                    });

                    let old_stems = stem_cache
                        .entry(old_idx)
                        .or_insert_with(|| {
                            compute_stemmed_predicate_words(old_slot.predicate.as_deref())
                        })
                        .clone();

                    let mut best_stemmed_dated: Option<(usize, Day, FactId)> = None;
                    let mut best_subj_only_dated: Option<(Day, FactId)> = None;
                    let mut has_stemmed_timeless = false;
                    let mut has_subj_only_timeless = false;

                    for &cand_u32 in bucket {
                        let cand_idx = cand_u32 as usize;
                        if cand_idx == old_idx {
                            continue;
                        }
                        let cand_entry = &entries[cand_idx];
                        let cand_stems = stem_cache.entry(cand_idx).or_insert_with(|| {
                            compute_stemmed_predicate_words(slots[cand_idx].predicate.as_deref())
                        });
                        let shared_stems = if old_stems.is_empty() && cand_stems.is_empty() {
                            1usize
                        } else {
                            old_stems
                                .iter()
                                .filter(|w| cand_stems.contains(w))
                                .count()
                        };

                        match cand_entry.meta.valid_from_day() {
                            Some(cvf) => {
                                let order_ok = match old_vf {
                                    Some(ovf) => {
                                        cvf > ovf
                                            || (cvf == ovf
                                                && (!cand_entry.meta.is_superseded()
                                                    || cand_entry.recorded_at
                                                        > old_entry.recorded_at))
                                    }
                                    None => !cand_entry.meta.is_superseded(),
                                };
                                if !order_ok {
                                    continue;
                                }
                                if let (Some(ovf), Some(cvt)) =
                                    (old_vf, cand_entry.meta.valid_to_day())
                                {
                                    if cvt < ovf {
                                        continue;
                                    }
                                }
                                if bpack_validity_explicit(&old_entry.meta)
                                    && bpack_validity_explicit(&cand_entry.meta)
                                    && (bpack_intervals_disjoint(
                                        cand_entry.meta.valid_from_day(),
                                        cand_entry.meta.valid_to_day(),
                                        old_vf,
                                        old_vt,
                                    ) || bpack_interval_contains_exception(
                                        old_vf,
                                        old_vt,
                                        cand_entry.meta.valid_from_day(),
                                        cand_entry.meta.valid_to_day(),
                                    ))
                                {
                                    continue;
                                }

                                if shared_stems > 0 {
                                    let take = match best_stemmed_dated {
                                        None => true,
                                        Some((prev_stems, prev_vf, prev_fid)) => {
                                            (
                                                cvf,
                                                std::cmp::Reverse(shared_stems),
                                                cand_entry.meta.fact_id_hash,
                                            ) < (
                                                prev_vf,
                                                std::cmp::Reverse(prev_stems),
                                                prev_fid,
                                            )
                                        }
                                    };
                                    if take {
                                        best_stemmed_dated = Some((
                                            shared_stems,
                                            cvf,
                                            cand_entry.meta.fact_id_hash,
                                        ));
                                    }
                                } else if !has_exact_vt_stamp {
                                    let ord_key = (cvf, cand_entry.meta.fact_id_hash);
                                    if best_subj_only_dated.is_none_or(|prev| ord_key < prev) {
                                        best_subj_only_dated = Some(ord_key);
                                    }
                                }
                            }
                            None => {
                                if !cand_entry.meta.is_superseded()
                                    && cand_entry.meta.valid_to_day().is_none()
                                {
                                    if shared_stems > 0 {
                                        has_stemmed_timeless = true;
                                    } else if !has_exact_vt_stamp {
                                        has_subj_only_timeless = true;
                                    }
                                }
                            }
                        }
                    }

                    resolved_cutoff = if let Some((_, cvf, _)) = best_stemmed_dated {
                        Some(cvf)
                    } else if has_stemmed_timeless {
                        Some(i64::MIN)
                    } else if let Some((cvf, _)) = best_subj_only_dated {
                        Some(cvf)
                    } else if has_subj_only_timeless {
                        Some(i64::MIN)
                    } else {
                        None
                    };
                }
            }

            if let Some(c) = resolved_cutoff {
                out[old_idx] = Some(c);
            } else {
                after_stemmed.push(old_idx);
            }
        }
        unresolved = after_stemmed;
        if unresolved.is_empty() {
            return out;
        }
    }

    // Tier 3 (lazy): O(N) hash-bucketed token-prefix fallback for non-invertible vocabularies.
    // Prioritizes matching non-zero `TAG_SPAN_SCOPE` `subj_entity_hash32` ahead of differing
    // hashes, and requires at least 2 shared prefix tokens (`lcp >= 2`) whenever both `old` and
    // `cand` carry differing non-zero subject hashes (preventing 1-token prefix collisions like
    // `"Alice"` vs `"Alice Smith"` while preserving multi-token mixed-hint prefixes like
    // `"She told Alice to work in ..."`).
    let subj_hashes: Vec<u32> = entries
        .iter()
        .map(|e| {
            bpack
                .fact_span_scope(e.dense_id)
                .map(|r| r.subj_entity_hash32)
                .unwrap_or(0)
        })
        .collect();
    let is_naive_tok = bpack.header().tokenizer_hash == fnv1a(b"naive-fnv:0");
    let naive_tok_placeholder = crate::atomize::span_scope::fnv1a_hash32(b"tok");
    let naive_delim_placeholder = crate::atomize::span_scope::fnv1a_hash32(b"delimiter");

    let mut by_prefix2: HashMap<(u8, TokenId, TokenId), Vec<u32>> =
        HashMap::with_capacity(entries.len());
    let mut by_prefix1: HashMap<(u8, TokenId), Vec<u32>> = HashMap::with_capacity(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        let kind_u8 = fact_kind_discriminant(entry.meta.kind());
        let t0 = entry.tokens[0];
        by_prefix1.entry((kind_u8, t0)).or_default().push(idx as u32);
        if entry.tokens.len() >= 2 {
            by_prefix2
                .entry((kind_u8, t0, entry.tokens[1]))
                .or_default()
                .push(idx as u32);
        }
    }

    for old_idx in unresolved {
        let old_entry = &entries[old_idx];
        let old_sh = subj_hashes[old_idx];
        let kind_u8 = fact_kind_discriminant(old_entry.meta.kind());
        let old_vf = old_entry.meta.valid_from_day();
        let old_vt = old_entry.meta.valid_to_day();
        let mut best_tok_dated: Option<(bool, usize, Day, FactId)> = None;
        let mut best_tok_timeless: Option<(bool, usize)> = None;

        let evaluate_bucket = |bucket: &[u32],
                               require_lcp_eq_1: bool,
                               best_dated: &mut Option<(bool, usize, Day, FactId)>,
                               best_timeless: &mut Option<(bool, usize)>| {
            for &cand_u32 in bucket {
                let cand_idx = cand_u32 as usize;
                if cand_idx == old_idx {
                    continue;
                }
                let cand_entry = &entries[cand_idx];
                let lcp = shared_leading_tokens(&old_entry.tokens, &cand_entry.tokens);
                if lcp == 0 || (require_lcp_eq_1 && lcp >= 2) {
                    continue;
                }

                let cand_sh = subj_hashes[cand_idx];
                let both_nonzero_sh = old_sh != 0 && cand_sh != 0;
                let same_subj_hash = both_nonzero_sh && old_sh == cand_sh;
                if both_nonzero_sh && !same_subj_hash {
                    if lcp < 2 {
                        continue;
                    }
                    if is_naive_tok
                        && old_sh != naive_tok_placeholder
                        && old_sh != naive_delim_placeholder
                        && cand_sh != naive_tok_placeholder
                        && cand_sh != naive_delim_placeholder
                    {
                        continue;
                    }
                }

                match cand_entry.meta.valid_from_day() {
                    Some(cvf) => {
                        let order_ok = match old_vf {
                            Some(ovf) => {
                                cvf > ovf
                                    || (cvf == ovf
                                        && (!cand_entry.meta.is_superseded()
                                            || cand_entry.recorded_at > old_entry.recorded_at
                                            || (cand_entry.recorded_at == old_entry.recorded_at
                                                && cand_entry.meta.fact_id_hash
                                                    > old_entry.meta.fact_id_hash)))
                            }
                            None => !cand_entry.meta.is_superseded(),
                        };
                        if !order_ok {
                            continue;
                        }
                        if (bpack_validity_explicit(&old_entry.meta)
                            || bpack_validity_explicit(&cand_entry.meta))
                            && (bpack_intervals_disjoint(
                                cand_entry.meta.valid_from_day(),
                                cand_entry.meta.valid_to_day(),
                                old_vf,
                                old_vt,
                            ) || bpack_interval_contains_exception(
                                old_vf,
                                old_vt,
                                cand_entry.meta.valid_from_day(),
                                cand_entry.meta.valid_to_day(),
                            ))
                        {
                            continue;
                        }
                        let cand_key = (
                            std::cmp::Reverse(same_subj_hash),
                            std::cmp::Reverse(lcp),
                            cvf,
                            cand_entry.meta.fact_id_hash,
                        );
                        let take = match *best_dated {
                            None => true,
                            Some((prev_sh, prev_lcp, prev_vf, prev_fid)) => {
                                cand_key
                                    < (
                                        std::cmp::Reverse(prev_sh),
                                        std::cmp::Reverse(prev_lcp),
                                        prev_vf,
                                        prev_fid,
                                    )
                            }
                        };
                        if take {
                            *best_dated = Some((
                                same_subj_hash,
                                lcp,
                                cvf,
                                cand_entry.meta.fact_id_hash,
                            ));
                        }
                    }
                    None => {
                        if !cand_entry.meta.is_superseded()
                            && cand_entry.meta.valid_to_day().is_none()
                        {
                            let cand_tl = (same_subj_hash, lcp);
                            if best_timeless.is_none_or(|prev| cand_tl > prev) {
                                *best_timeless = Some(cand_tl);
                            }
                        }
                    }
                }
            }
        };

        let t0 = old_entry.tokens[0];
        if old_entry.tokens.len() >= 2 {
            if let Some(b2) = by_prefix2.get(&(kind_u8, t0, old_entry.tokens[1])) {
                evaluate_bucket(b2, false, &mut best_tok_dated, &mut best_tok_timeless);
            }
        }
        if !best_tok_dated.is_some_and(|(sh, _, _, _)| sh) {
            if let Some(b1) = by_prefix1.get(&(kind_u8, t0)) {
                evaluate_bucket(
                    b1,
                    old_entry.tokens.len() >= 2,
                    &mut best_tok_dated,
                    &mut best_tok_timeless,
                );
            }
        }

        out[old_idx] = match (best_tok_dated, best_tok_timeless) {
            (Some((true, _, cvf, _)), _) => Some(cvf),
            (_, Some((true, _))) => Some(i64::MIN),
            (Some((false, _, cvf, _)), _) => Some(cvf),
            (None, Some((false, _))) => Some(i64::MIN),
            (None, None) => None,
        };
    }

    out
}

/// Convert `Store` / `Bpack` inclusive `[valid_from, valid_to]` validity bounds into half-open
/// `[valid_from, invalid_at)` drafter epochs while keeping `Store::apply_supersession` handover
/// days (`old.valid_to = new.valid_from`) exclusive so superseded facts never revive on handover.
#[inline]
fn resolve_fact_validity_bounds(
    valid_from: Option<crate::fact::Day>,
    valid_to: Option<crate::fact::Day>,
    is_superseded: bool,
    superseder_valid_from: Option<crate::fact::Day>,
) -> (i64, i64) {
    let vf = valid_from.unwrap_or(i64::MIN);
    let invalid_at = if is_superseded {
        match (valid_to, superseder_valid_from) {
            (Some(vt), Some(sup_vf)) => vt.saturating_add(1).min(sup_vf),
            (Some(vt), None) => vt,
            (None, Some(sup_vf)) => sup_vf,
            (None, None) => vf,
        }
    } else {
        match valid_to {
            Some(vt) => vt.saturating_add(1),
            None => i64::MAX,
        }
    };
    (vf, invalid_at)
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[inline]
fn read_i64_le(bytes: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ulog2_q16_exact_on_powers_of_two_and_monotonic() {
        assert_eq!(ulog2_q16(0), 0);
        assert_eq!(ulog2_q16(1), 0);
        assert_eq!(ulog2_q16(2), Q16_ONE);
        assert_eq!(ulog2_q16(4), 2 * Q16_ONE);
        assert_eq!(ulog2_q16(8), 3 * Q16_ONE);
        assert_eq!(ulog2_q16(64), 6 * Q16_ONE);
        for x in 1..256u32 {
            assert!(ulog2_q16(x) <= ulog2_q16(x + 1));
        }
    }

    #[test]
    fn active_epoch_filter_enforces_bi_temporal_and_biba_l0_mask() {
        let f = ActiveEpochFilter::new(100);
        assert!(SpanValidityMeta::new(1, 0, 101, TrustTier::L2Verified).is_active_at(&f));
        assert!(SpanValidityMeta::new(2, 100, 200, TrustTier::L1Corroborated).is_active_at(&f));
        assert!(!SpanValidityMeta::new(3, 0, 100, TrustTier::L2Verified).is_active_at(&f));
        assert!(!SpanValidityMeta::new(4, 101, 200, TrustTier::L2Verified).is_active_at(&f));
        assert!(!SpanValidityMeta::new(5, 0, 200, TrustTier::L0Staging).is_active_at(&f));
        assert!(!SpanValidityMeta::new(6, 0, 200, TrustTier::ColdArchive).is_active_at(&f));

        let unquarantined = f.with_quarantine_l0(false);
        assert!(SpanValidityMeta::new(5, 0, 200, TrustTier::L0Staging).is_active_at(&unquarantined));
        assert!(
            !SpanValidityMeta::new(5, 0, 100, TrustTier::L0Staging).is_active_at(&unquarantined),
            "expired L0Staging must still be rejected even when quarantine_l0 is false"
        );
    }

    #[test]
    fn fast_ascii_slot_analyzer_matches_full_analyzer_exact_parity() {
        let samples = [
            "She told Alice to work in Kyoto (from 2020 to 2030).",
            "She told Alice to work in Osaka (from 2025).",
            "Worker0000x works in Kyoto (from 2020 to 2030).",
            "Worker0000x worked in Kyoto from 2020 to 2030.",
            "Worker0000x works in Osaka since 2025.",
            "Alice Smith works in Tokyo on 2026-05-02.",
            "Will Smith works at Kyoto University (from 2020).",
            "Is Carol working in Osaka on 2026-05-01?",
            "The capital of France is Paris (from 1945).",
            "Newton's laboratory moved to Cambridge (on 1661).",
            "In 2020 Alice worked in Kyoto.",
            "Store::insert supersedes old fact.",
            "Eiffel Tower opened (on 1889, May 6).",
            "Alice filed a report on Alice (from 2020 to 2030).",
            "Alice filed a report on Bob (from 2023).",
            "Alice transferred 100 units of 100 (from 2020 to 2030).",
        ];
        for s in samples {
            let got = analyze_decoded_statement(s, 20_000);
            let expected = analyze_decoded_statement_full(s, 20_000);
            assert_eq!(got.subject, expected.subject, "subject mismatch on {s:?}");
            assert_eq!(
                got.subject_lower, expected.subject_lower,
                "subject_lower mismatch on {s:?}"
            );
            assert_eq!(got.predicate, expected.predicate, "predicate mismatch on {s:?}");
        }
    }
}
